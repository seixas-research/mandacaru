//! Shared by the `setup_gradients*`, `setup_basis_gradient` and `setup_remainder` tests, and by the
//! `setup_pulay*` and `strain_*` fixtures: the cells (Si, Al2 or Al, SZ, `lda-sr`) the Rust setup
//! builds in the test, with their datasets, local potentials, basis and lattice-sum inputs.
//! Needs `MANDACARU_PAW_PATH`.
#![allow(dead_code)]

#[path = "../setup_support/mod.rs"]
mod support;

use mandacaru_math::Context;
use mandacaru_paw::record::PawDataset;
use mandacaru_periodic::{
    setup::ions::LocalPotential, setup::shapes::Atom, setup::shapes::Channel, setup::shapes::Sites,
    setup::shells::Shells, setup::PeriodicSetup,
};
use nalgebra::Matrix3;
use num_complex::Complex64;
use serde_json::Value;
use support::{paw_root, Spec};

pub fn context() -> Context {
    Context::new(Some(1), 1 << 30).unwrap()
}

pub fn reals(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

pub fn triples(v: &[f64]) -> Vec<[f64; 3]> {
    v.chunks(3).map(|c| [c[0], c[1], c[2]]).collect()
}

/// Largest difference over the largest magnitude of the reference (absolute when the reference
/// is zero).
pub fn relative(got: &[Complex64], want: &[Complex64]) -> f64 {
    assert_eq!(got.len(), want.len(), "lengths differ");
    let scale = want.iter().map(|w| w.norm()).fold(0., f64::max);
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).norm())
        .fold(0., f64::max);
    if scale == 0. {
        worst
    } else {
        worst / scale
    }
}
pub fn relative_real(got: &[f64], want: &[f64]) -> f64 {
    let c = |v: &[f64]| v.iter().map(|x| Complex64::new(*x, 0.)).collect::<Vec<_>>();
    relative(&c(got), &c(want))
}

/// One cell: `si` (the Si cell on a 10^3 grid with its second atom off the ideal site), `si_sym`
/// (the ideal diamond cell), `al` (fcc Al, one atom, 8^3), `al2` (Al, two atoms in a cubic cell,
/// 10^3) or `lih` (the skew LiH cell, 8 x 9 x 10).
pub struct Case {
    pub name: &'static str,
    spec: Spec,
}
impl Case {
    pub fn load(name: &'static str) -> Self {
        let a = 7.65;
        let spec = match name {
            "si_sym" => support::silicon(),
            // The second atom is off its ideal site by a generic vector, so nothing is symmetric.
            "si" => {
                let mut si = support::silicon();
                si.fractional[1] = [0.25 + 0.011, 0.25 - 0.006, 0.25 + 0.009];
                si
            }
            "al" => Spec {
                library: "lda-sr",
                symbols: vec!["Al"],
                lattice: Matrix3::from_columns(&[
                    nalgebra::Vector3::new(0., a / 2., a / 2.),
                    nalgebra::Vector3::new(a / 2., 0., a / 2.),
                    nalgebra::Vector3::new(a / 2., a / 2., 0.),
                ]),
                grid: [8, 8, 8],
                fractional: vec![[0.; 3]],
                moments: vec![0.],
                functional: "lda",
                basis: "SZ",
                spin: false,
                spinor: false,
                mesh: [1, 1, 1],
                reduce: false,
                hubbard: None,
            },
            "al2" => Spec {
                library: "lda-sr",
                symbols: vec!["Al", "Al"],
                lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(a, a, a)),
                grid: [10, 10, 10],
                fractional: vec![[0.; 3], [0.5, 0.5, 0.45]],
                moments: vec![0.; 2],
                functional: "lda",
                basis: "SZ",
                spin: false,
                spinor: false,
                mesh: [1, 1, 1],
                reduce: false,
                hubbard: None,
            },
            "lih" => Spec {
                library: "lda-sr",
                symbols: vec!["Li", "H"],
                lattice: Matrix3::from_row_slice(&[8., 1., 0.5, 0., 9., 1., 0., 0., 10.]),
                grid: [8, 9, 10],
                fractional: vec![[0.1, 0.2, 0.3], [0.55, 0.6, 0.7]],
                moments: vec![0.; 2],
                functional: "lda",
                basis: "SZ",
                spin: false,
                spinor: false,
                mesh: [1, 1, 1],
                reduce: false,
                hubbard: None,
            },
            other => panic!("no setup case named {other}"),
        };
        Self { name, spec }
    }
    pub fn spec(&self) -> &Spec {
        &self.spec
    }
    pub fn setup(&self, ctx: &Context) -> PeriodicSetup {
        self.spec.setup(ctx)
    }
    pub fn grid_shape(&self) -> [usize; 3] {
        self.spec.grid
    }
    pub fn atoms(&self) -> usize {
        self.spec.symbols.len()
    }
    pub fn dataset(&self, ctx: &Context, atom: usize) -> PawDataset {
        let symbol = self.spec.symbols[atom];
        let name = format!("{}/{symbol}.parquet", self.spec.library);
        PawDataset::read(ctx, &paw_root().join(&name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }
    pub fn potentials(&self, ctx: &Context) -> Vec<LocalPotential> {
        (0..self.atoms())
            .map(|a| {
                let ds = self.dataset(ctx, a);
                LocalPotential::from_dataset(ctx, &ds).unwrap()
            })
            .collect()
    }
    pub fn cell(&self) -> Cell {
        let ctx = context();
        let setup = self.setup(&ctx);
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
        Cell {
            atoms,
            channels: setup.channels.clone(),
            lattice: setup.lattice,
            sigma: setup.sigma,
        }
    }
    /// The basis of the case as shells (one per atom and table) and the function list
    /// `(atom, l, m, center)` in crystal order.
    pub fn basis(&self, _ctx: &Context) -> (Shells, Vec<(usize, usize, i32, [f64; 3])>) {
        let ctx = context();
        let setup = self.setup(&ctx);
        let mut list = vec![(0, 0, 0, [0.; 3]); setup.shells.functions()];
        for shell in setup.shells.shells() {
            let atom = setup
                .centers
                .iter()
                .position(|c| *c == shell.center)
                .expect("a shell sits on an atom");
            for (&row, &m) in shell.rows.iter().zip(&shell.ms) {
                list[row] = (atom, shell.l, m, shell.center);
            }
        }
        (setup.shells.clone(), list)
    }
}

/// The plain inputs of the lattice sums, owned so a test can move an atom.
#[derive(Clone)]
pub struct Cell {
    pub atoms: Vec<Atom>,
    pub channels: Vec<Channel>,
    pub lattice: Matrix3<f64>,
    pub sigma: f64,
}
impl Cell {
    pub fn sites(&self) -> Sites<'_> {
        Sites {
            atoms: &self.atoms,
            channels: &self.channels,
            lattice: self.lattice,
            sigma: self.sigma,
        }
    }
    pub fn moved(&self, atom: usize, axis: usize, delta: f64) -> Self {
        let mut out = self.clone();
        out.atoms[atom].center[axis] += delta;
        out
    }
    /// The cell and its atoms carried by `x -> (1 + eps) x`.
    pub fn strained(&self, eps: [[f64; 3]; 3]) -> Self {
        let map = Matrix3::identity() + Matrix3::from_fn(|a, b| eps[a][b]);
        let mut out = self.clone();
        out.lattice = map * self.lattice;
        for a in &mut out.atoms {
            a.center = (map * nalgebra::Vector3::from(a.center)).into();
        }
        out
    }
    pub fn translated(&self, by: [f64; 3]) -> Self {
        let mut out = self.clone();
        for a in &mut out.atoms {
            for k in 0..3 {
                a.center[k] += by[k];
            }
        }
        out
    }
}
