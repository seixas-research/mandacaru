//! Shared by the periodic derivative tests (stress terms, strain spheres, the library entry): a
//! crystal the Rust setup builds in the test (the skew LiH cell on `lda-sr`, and on `pbe-sr` with
//! HSE06), the SCF crystal's own solve, and the derivative inputs the engine takes: the atoms,
//! shells, projectors, local potentials, shapes and the `q` and `D_ion` operators in the raw
//! projector basis (`B^-1 X B^-T`, as the setup assembles them).
#![allow(dead_code)]

use mandacaru_math::{storage::MatrixSource, Context};
use mandacaru_paw::{local_split::grid_spacing, record::PawDataset};
use mandacaru_periodic::{
    gradient::scf, gradient::Bands, gradient::Layout, gradient::State,
    setup::basis_gradient::short_range_cross, setup::basis_gradient::ShortRange,
    setup::electrostatics::max_wavenumber, setup::ions::LocalPotential, setup::provider::Core,
    setup::provider::Inputs, setup::provider::Operators, setup::provider::SetupDerivatives,
    setup::pulay::Matrix, setup::shapes::Atom, setup::shapes::Channel, setup::shapes::Shapes,
    setup::shapes::Sites, setup::shapes::COMPENSATION_CUTOFF, setup::shells::Shells,
    setup::spheres::Projector, Crystal, Options, PeriodicResult,
};
use nalgebra::Matrix3;
use std::path::PathBuf;

pub(crate) use crate::setup_support as support;

/// The Gaussian ion width over the grid's coarsest spacing, the default of
/// `periodic::setup::parse` (checked against the setup's sigma).
pub const SIGMA_FACTOR: f64 = 1.4;

pub mod build;

pub fn paw_root() -> PathBuf {
    support::paw_root()
}

pub fn reals(v: &serde_json::Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// The skew LiH cell of the derivative tests (one Gamma point): `lih` on LDA (`lda-sr`) and
/// `lih_hse06` on HSE06 (`pbe-sr`).
pub fn spec_of(case: &str) -> support::Spec {
    let mut spec = support::Spec {
        library: "lda-sr",
        symbols: vec!["Li", "H"],
        lattice: Matrix3::from_row_slice(&[8., 1., 0.5, 0., 9., 1., 0., 0., 10.]),
        grid: [8, 9, 10],
        fractional: vec![[0.1, 0.2, 0.3], [0.55, 0.6, 0.7]],
        moments: vec![0., 0.],
        functional: "lda",
        basis: "SZ",
        spin: false,
        spinor: false,
        mesh: [1, 1, 1],
        reduce: false,
        hubbard: None,
    };
    match case {
        "lih" => {}
        "lih_hse06" => {
            spec.library = "pbe-sr";
            spec.functional = "hse06";
        }
        "si" => {
            let mut si = support::silicon();
            si.fractional[1] = [0.25 + 0.011, 0.25 - 0.006, 0.25 + 0.009];
            si.grid = [6, 6, 6];
            return si;
        }
        "al2" => {
            let a = 7.65;
            return support::Spec {
                library: "lda-sr",
                symbols: vec!["Al", "Al"],
                lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(a, a, a)),
                grid: [6, 6, 6],
                fractional: vec![[0.; 3], [0.5, 0.5, 0.45]],
                moments: vec![0.; 2],
                functional: "lda",
                basis: "SZ",
                spin: false,
                spinor: false,
                mesh: [1, 1, 1],
                reduce: false,
                hubbard: None,
            };
        }
        other => panic!("no derivative case named {other}"),
    }
    spec
}

/// Everything about one case that does not borrow from itself.
pub struct Data {
    pub case: &'static str,
    pub crystal: Crystal,
    pub options: Options,
    pub kpoints: Vec<[f64; 3]>,
    pub atoms: Vec<Atom>,
    pub channels: Vec<Channel>,
    pub lattice: Matrix3<f64>,
    pub sigma: f64,
    pub datasets: Vec<PawDataset>,
    pub owner: Vec<usize>,
    pub shells: Shells,
    pub projectors: Vec<Projector>,
    pub potentials: Vec<LocalPotential>,
    pub shapes: Shapes,
    pub blocks: Vec<Matrix>,
    pub augmentation: Matrix,
    pub ion_operator: Matrix,
}

impl Data {
    pub fn load(case: &'static str) -> Self {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let spec = spec_of(case);
        let setup = spec.setup(&ctx);
        let crystal = setup.build(&ctx).unwrap();
        let options = Options {
            max_iterations: 200,
            tolerance: 1e-11,
            density_tolerance: 1e-9,
            ..Options::default()
        };
        let kpoints = crystal.points.iter().map(|p| p.k).collect();
        let centers = setup.centers.clone();
        let datasets: Vec<PawDataset> = spec
            .symbols
            .iter()
            .map(|symbol| {
                let file = paw_root().join(format!("{}/{symbol}.parquet", spec.library));
                PawDataset::read(&crystal.context, &file).unwrap()
            })
            .collect();
        let atoms: Vec<Atom> = centers
            .iter()
            .zip(&datasets)
            .map(|(center, d)| Atom {
                center: *center,
                charge: d.valence_charge,
                compensation_radius: d.compensation_radius,
            })
            .collect();
        let channels: Vec<Channel> = setup.channels.clone();
        let mut step = [0.; 9];
        for (i, value) in step.iter_mut().enumerate() {
            *value = crystal.grid.step[(i / 3, i % 3)];
        }
        let sigma = SIGMA_FACTOR * grid_spacing(&step);
        assert_eq!(sigma, setup.sigma, "the ion width");
        let lattice = setup.lattice;
        let mut owner = vec![0; setup.shells.functions()];
        for shell in setup.shells.shells() {
            let atom = centers
                .iter()
                .position(|c| *c == shell.center)
                .expect("a shell sits on an atom");
            for &row in &shell.rows {
                owner[row] = atom;
            }
        }
        let shells = setup.shells.clone();
        let mut projectors = Vec::new();
        for (atom, center) in centers.iter().enumerate() {
            for mut p in build::projector_list(&crystal.context, &datasets[atom], *center) {
                p.atom = atom;
                projectors.push(p);
            }
        }
        let potentials = datasets
            .iter()
            .map(|ds| LocalPotential::from_dataset(&crystal.context, ds).unwrap())
            .collect();
        let sites = Sites {
            atoms: &atoms,
            channels: &channels,
            lattice,
            sigma,
        };
        let q_max = max_wavenumber(&crystal.context, &crystal.grid).unwrap();
        let shapes = Shapes::new(&crystal.context, &sites, q_max).unwrap();
        let p = projectors.len();
        let blocks = (0..crystal.channels)
            .map(|a| Matrix::from_fn(p, p, |i, j| crystal.blocks.as_slice()[(a * p + i) * p + j]))
            .collect();
        let augmentation = build::assemble(&projectors, &datasets, |c| c.overlap_correction.data());
        let ion_operator = build::assemble(&projectors, &datasets, |c| c.coupling.data());
        Self {
            case,
            crystal,
            options,
            kpoints,
            atoms,
            channels,
            lattice,
            sigma,
            datasets,
            owner,
            shells,
            projectors,
            potentials,
            shapes,
            blocks,
            augmentation,
            ion_operator,
        }
    }

    /// The atom centers (Bohr).
    pub fn centers(&self) -> Vec<[f64; 3]> {
        self.atoms.iter().map(|a| a.center).collect()
    }

    pub fn sites(&self) -> Sites<'_> {
        Sites {
            atoms: &self.atoms,
            channels: &self.channels,
            lattice: self.lattice,
            sigma: self.sigma,
        }
    }

    pub fn solve(&self) -> PeriodicResult {
        let result = self.crystal.solve(&self.options).unwrap();
        assert!(result.converged, "the SCF must converge");
        result
    }

    /// The converged bands as the engine's state: all `m` bands of every `(spin, k)`, occupations
    /// per spin channel.
    pub fn state(&self, r: &PeriodicResult) -> State {
        let nk = self.crystal.points.len();
        let degeneracy = self.crystal.degeneracy();
        State {
            bands: (0..self.crystal.spins)
                .map(|s| {
                    (0..nk)
                        .map(|k| Bands {
                            coefficients: (*r.coefficients[s * nk + k]
                                .matrix(&self.crystal.context)
                                .unwrap())
                            .clone(),
                            eigenvalues: r.eigenvalues[s * nk + k].clone(),
                            occupations: r.occupations[s * nk + k]
                                .iter()
                                .map(|f| f / degeneracy)
                                .collect(),
                        })
                        .collect()
                })
                .collect(),
        }
    }

    pub fn layout(&self) -> Layout {
        Layout {
            atoms: self.atoms.len(),
            m: self.crystal.m,
            p: self.crystal.p,
            spins: self.crystal.spins,
            degeneracy: self.crystal.degeneracy(),
            weights: self.crystal.points.iter().map(|p| p.weight).collect(),
            row_owner: self.owner.clone(),
            projector_owner: self.projectors.iter().map(|p| p.atom).collect(),
            reference: self.crystal.reference,
            request: scf::request(&self.crystal),
        }
    }

    pub fn operators(&self) -> Operators {
        Operators {
            blocks: self.blocks.clone(),
            augmentation: self.augmentation.clone(),
            ion_operator: self.ion_operator.clone(),
        }
    }

    /// The smooth core tables the datasets were unscreened with, per atom.
    pub fn cores(&self) -> Vec<Option<Core<'_>>> {
        self.datasets
            .iter()
            .map(|ds| {
                let smooth = ds.smooth_core_density.as_slice();
                mandacaru_periodic::setup::fields::core_table(
                    ds.nlcc.applied,
                    ds.nlcc.source.as_deref().unwrap_or(""),
                    smooth,
                )
                .unwrap()
                .map(|values| Core {
                    radius: ds.r.as_slice(),
                    values,
                    kinetic: ds.smooth_core_tau.as_ref().map(|t| t.as_slice()),
                })
            })
            .collect()
    }
}

/// The plain inputs of the geometry of `data`; `cores` must outlive them.
pub fn inputs<'a>(data: &'a Data, cores: &'a [Option<Core<'a>>]) -> Inputs<'a> {
    Inputs {
        grid: &data.crystal.grid,
        shells: &data.shells,
        projectors: &data.projectors,
        kpoints: &data.kpoints,
        sites: data.sites(),
        shapes: &data.shapes,
        potentials: &data.potentials,
        cores,
        dense_cutoff: COMPENSATION_CUTOFF,
        truncation: None,
    }
}

/// The provider for `data`, tied to its SCF crystal. `cores` must outlive it.
pub fn provider<'a>(data: &'a Data, cores: &'a [Option<Core<'a>>]) -> SetupDerivatives<'a> {
    SetupDerivatives::new(
        &data.crystal.context,
        inputs(data, cores),
        data.layout(),
        data.operators(),
    )
    .unwrap()
    .with_scf(&data.crystal, data.options.clone())
    .unwrap()
}

/// The short-range matrix of every atom's sphere summed, at `k`.
pub fn short_range_total(data: &Data, k: [f64; 3]) -> Matrix {
    let ctx = &data.crystal.context;
    let m = data.crystal.m;
    let mut total = Matrix::zeros(m, m);
    for (atom, a) in data.atoms.iter().enumerate() {
        let sphere = ShortRange {
            center: a.center,
            potential: &data.potentials[atom],
            sigma: data.sigma,
        };
        let block = short_range_cross(
            ctx,
            &data.lattice,
            &[k],
            &sphere,
            &data.shells,
            None,
            &data.shells,
        )
        .unwrap();
        total += Matrix::from_row_slice(m, m, block.as_slice());
    }
    total
}

/// Largest entry of `a - b` over the largest entry of `b`.
pub fn gap(a: &Matrix, b: &Matrix) -> f64 {
    let peak = |m: &Matrix| m.iter().map(|x| x.norm()).fold(0., f64::max);
    peak(&(a - b)) / peak(b).max(1e-300)
}
