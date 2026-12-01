//! Shared by the `setup_*` tests and the periodic tests that need a small crystal: the cells the
//! Rust setup builds in the test from an inline request (`Spec`), the Si cell as the plain inputs
//! of `periodic::setup` (`Silicon`), and the shipped `lda-sr` tables read straight from their
//! Parquet files. Every crystal is built here from `MANDACARU_PAW_PATH`; no file of the repository
//! is read.
#![allow(dead_code)]

use mandacaru_math::{Context, SpatialGrid};
use mandacaru_models::hubbard_request::Request;
use mandacaru_parquet::read_table;
use mandacaru_paw::{digest::dataset_content_sha256, record::PawDataset};
use mandacaru_periodic::{
    setup::parse::create_setup, setup::parse::AtomSpec, setup::parse::SetupInput,
    setup::shapes::Atom, setup::shapes::Channel, setup::PeriodicSetup, wannier::sampling, Crystal,
};
use nalgebra::Matrix3;
use num_complex::Complex64;
use serde_json::Value;
use std::{path::PathBuf, sync::Arc};

/// The Gaussian width factor of the local-potential split.
pub const SIGMA_FACTOR: f64 = 1.4;

pub fn reals(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
/// A list of `[re, im]` pairs.
pub fn complexes(v: &Value) -> Vec<Complex64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|p| Complex64::new(p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
        .collect()
}
/// Largest difference over the largest magnitude of the reference (T1).
pub fn relative<T: Copy + Into<Complex64>>(got: &[T], want: &[T]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().map(|w| (*w).into().norm()).fold(0., f64::max);
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| ((*g).into() - (*w).into()).norm())
        .fold(0., f64::max);
    worst / scale.max(1e-300)
}

pub fn paw_root() -> PathBuf {
    std::env::var_os("MANDACARU_PAW_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("MANDACARU_PAW_PATH is unset: the setup tests read the shipped datasets")
}

pub struct Shipped {
    pub radius: Vec<f64>,
    pub v_local: Vec<f64>,
    pub valence_density: Vec<f64>,
    pub smooth_core: Vec<f64>,
    pub charge: f64,
    pub compensation_radius: f64,
    pub compensation_charge: f64,
    pub local_cutoff: f64,
    pub nlcc_applied: bool,
    pub nlcc_source: String,
}
impl Shipped {
    /// `$MANDACARU_PAW_PATH/<library>/<symbol>.parquet`; fails loudly when the variable is unset.
    pub fn read(library: &str, symbol: &str) -> Self {
        let path = paw_root().join(format!("{library}/{symbol}.parquet"));
        let ctx = Context::new(Some(1), 256 << 20).unwrap();
        let table = read_table(&ctx, &path).unwrap_or_else(|e| panic!("{symbol}: {e}"));
        let meta: Value =
            serde_json::from_str(&table.metadata["mandacaru.pseudopotential"]).unwrap();
        let column = |name: &str| -> Vec<f64> {
            table
                .column(name)
                .and_then(|c| c.as_f64())
                .unwrap()
                .to_vec()
        };
        Self {
            radius: column("r"),
            v_local: column("v_local"),
            valence_density: column("valence_density"),
            smooth_core: column("smooth_core_density"),
            charge: meta["valence_charge"].as_f64().unwrap(),
            compensation_radius: meta["compensation_radius"].as_f64().unwrap(),
            compensation_charge: meta["compensation_charge"].as_f64().unwrap(),
            local_cutoff: meta["r_cut_local"].as_f64().unwrap(),
            nlcc_applied: meta["nlcc"]["applied"].as_bool().unwrap_or(false),
            nlcc_source: meta["nlcc"]["source"].as_str().unwrap_or("").to_owned(),
        }
    }
}

/// A cell the Rust setup builds from an inline request: PAW-LCAO `basis` on `library`, the
/// k-points of the Gamma-centered `mesh` (whole, or reduced by the setup when `reduce`).
#[derive(Clone)]
pub struct Spec {
    pub library: &'static str,
    pub symbols: Vec<&'static str>,
    /// Bohr; the columns are the lattice vectors.
    pub lattice: Matrix3<f64>,
    pub grid: [usize; 3],
    pub fractional: Vec<[f64; 3]>,
    pub moments: Vec<f64>,
    pub functional: &'static str,
    pub basis: &'static str,
    pub spin: bool,
    pub spinor: bool,
    pub mesh: [usize; 3],
    /// The setup reduces the mesh itself, by the symmetry of the cell and time reversal.
    pub reduce: bool,
    /// The DFT+U request (JSON, eV) of the correlated shells, if any.
    pub hubbard: Option<&'static str>,
}
impl Spec {
    /// The request and the datasets of the cell (one per species, in order of first appearance).
    pub fn input(&self, ctx: &Context) -> (SetupInput, Vec<Arc<PawDataset>>) {
        let mut species: Vec<&str> = vec![];
        for symbol in &self.symbols {
            if !species.contains(symbol) {
                species.push(symbol);
            }
        }
        let root = paw_root().join(self.library);
        let files = species
            .iter()
            .map(|symbol| {
                let path = root.join(format!("{symbol}.parquet"));
                (
                    path.to_string_lossy().into_owned(),
                    dataset_content_sha256(ctx, &path).unwrap(),
                )
            })
            .collect();
        let datasets = species
            .iter()
            .map(|symbol| {
                let path = root.join(format!("{symbol}.parquet"));
                Arc::new(PawDataset::read(ctx, &path).unwrap_or_else(|e| panic!("{symbol}: {e}")))
            })
            .collect();
        let count: usize = self.mesh.iter().product();
        let (mesh, kpoints_frac, weights) = if self.reduce {
            (Some((self.mesh, true)), vec![], vec![])
        } else {
            (
                None,
                (0..count)
                    .map(|k| sampling::mesh_point(self.mesh, k).unwrap())
                    .collect(),
                vec![1. / count as f64; count],
            )
        };
        let input = SetupInput {
            mesh,
            recipes: None,
            projector_basis: "raw".into(),
            lattice: self.lattice,
            grid_shape: self.grid,
            atoms: self
                .symbols
                .iter()
                .zip(&self.fractional)
                .zip(&self.moments)
                .map(|((symbol, fractional), moment)| AtomSpec {
                    species: species.iter().position(|s| s == symbol).unwrap(),
                    symbol: (*symbol).into(),
                    fractional: *fractional,
                    moment: *moment,
                })
                .collect(),
            kpoints_frac,
            weights,
            functional: self.functional.into(),
            precision: "float64".into(),
            basis_size: self.basis.into(),
            spinor: self.spinor,
            spin: self.spin,
            symmetry: self.reduce,
            collinear: Default::default(),
            filter_cutoff: None,
            sigma: None,
            dataset_files: Some(files),
            hubbard_u: self.hubbard.map(|text| Request::parse(text).unwrap()),
            charge: None,
        };
        (input, datasets)
    }

    pub fn setup(&self, ctx: &Context) -> PeriodicSetup {
        let (input, datasets) = self.input(ctx);
        create_setup(ctx, input, datasets).unwrap()
    }

    pub fn crystal(&self, ctx: &Context) -> Crystal {
        self.setup(ctx).build(ctx).unwrap()
    }
}

/// Silicon: two atoms of the fcc primitive cell (a = 10.26 Bohr), SZ on `lda-sr`, a 10^3 grid, the
/// 2 x 2 x 2 mesh reduced by the setup.
pub fn silicon() -> Spec {
    let a = 10.26 / 2.;
    Spec {
        library: "lda-sr",
        symbols: vec!["Si", "Si"],
        lattice: Matrix3::from_columns(&[
            nalgebra::Vector3::new(0., a, a),
            nalgebra::Vector3::new(a, 0., a),
            nalgebra::Vector3::new(a, a, 0.),
        ]),
        grid: [10, 10, 10],
        fractional: vec![[0.; 3], [0.25; 3]],
        moments: vec![0.; 2],
        functional: "lda",
        basis: "SZ",
        spin: false,
        spinor: false,
        mesh: [2, 2, 2],
        reduce: true,
        hubbard: None,
    }
}

/// The small crystals the mechanics gates of the hybrid and layout tests share, built by the
/// setup (a `.json` suffix is ignored): `si_crystal` (Si on the 2 x 2 x 2 wedge, LDA),
/// `al_fcc_gamma` (fcc Al on the 2 x 2 x 2 wedge), `h2_skew_pbe` (two H atoms in a skew cell on
/// a 2 x 1 x 1 mesh, PBE), `h_spin_lda` (a spin-polarized H atom in a 7 Bohr box on a 2 x 1 x 1
/// mesh) and `si_so` (spinor Si on `lda-fr`, 2 x 1 x 1).
pub fn fixture_spec(name: &str) -> Spec {
    let mut spec = silicon();
    match name.trim_end_matches(".json") {
        "si_crystal" => {}
        "al_fcc_gamma" => {
            let a = 7.65 / 2.;
            spec.symbols = vec!["Al"];
            spec.fractional = vec![[0.; 3]];
            spec.moments = vec![0.];
            spec.lattice = Matrix3::from_columns(&[
                nalgebra::Vector3::new(0., a, a),
                nalgebra::Vector3::new(a, 0., a),
                nalgebra::Vector3::new(a, a, 0.),
            ]);
            spec.grid = [8, 8, 8];
        }
        "h2_skew_pbe" => {
            spec.library = "pbe-sr";
            spec.functional = "pbe";
            spec.symbols = vec!["H", "H"];
            spec.fractional = vec![[0.1, 0.2, 0.3], [0.45, 0.5, 0.55]];
            spec.lattice = Matrix3::from_row_slice(&[8., 1., 0.5, 0., 9., 1., 0., 0., 10.]);
            spec.grid = [8, 9, 10];
            spec.mesh = [2, 1, 1];
            spec.reduce = false;
        }
        "h_spin_lda" => {
            spec.symbols = vec!["H"];
            spec.fractional = vec![[0.; 3]];
            spec.moments = vec![1.];
            spec.spin = true;
            spec.lattice = Matrix3::from_diagonal(&nalgebra::Vector3::new(7., 7., 7.));
            spec.mesh = [2, 1, 1];
            spec.reduce = false;
        }
        "si_so" => {
            spec.library = "lda-fr";
            spec.spinor = true;
            spec.mesh = [2, 1, 1];
            spec.reduce = false;
        }
        other => panic!("no fixture crystal named {other}"),
    }
    spec
}

/// The snapshot of `crystal` as JSON, to edit and reload (`Crystal::from_json`).
pub fn snapshot_json(crystal: &Crystal) -> Value {
    let path = std::env::temp_dir().join(format!(
        "mandacaru-setup-support-{}-{:?}.json",
        std::process::id(),
        std::thread::current().id()
    ));
    crystal.save(path.to_str().unwrap()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    serde_json::from_str(&text).unwrap()
}

/// The Si crystal of [`silicon`] saved at `path` (a snapshot file the test loads under other
/// contexts and deletes).
pub fn save_silicon(path: &std::path::Path) {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    silicon()
        .crystal(&ctx)
        .save(path.to_str().unwrap())
        .unwrap();
}

/// The Si cell as the plain inputs of `periodic::setup`, from the setup of [`silicon`].
pub struct Silicon {
    pub grid: SpatialGrid,
    pub atoms: Vec<Atom>,
    pub channels: Vec<Channel>,
    pub lattice: Matrix3<f64>,
    pub sigma: f64,
    pub centers: Vec<[f64; 3]>,
}
impl Silicon {
    pub fn load() -> Self {
        let ctx = Context::new(Some(1), 1 << 30).unwrap();
        let setup = silicon().setup(&ctx);
        let atoms = setup
            .centers
            .iter()
            .zip(&setup.atoms_species)
            .map(|(&center, &species)| Atom {
                center,
                charge: setup.datasets[species].valence_charge,
                compensation_radius: setup.datasets[species].compensation_radius,
            })
            .collect();
        Self {
            grid: setup.grid.clone(),
            atoms,
            channels: setup.channels.clone(),
            lattice: setup.lattice,
            sigma: setup.sigma,
            centers: setup.centers.clone(),
        }
    }
}
