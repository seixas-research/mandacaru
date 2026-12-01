//! Shared by the `periodic_*_reduced_mesh` tests (SH-5): crystals built by the Rust setup from a
//! cell, so one cell is solved on its whole mesh (listed point by point), on the mesh the setup
//! reduces by the space group, and, displaced, on the whole mesh again for the reconverged finite
//! differences. The filter cutoff and the ion width come from the UNdisplaced cell's grid spacing,
//! so a displaced build keeps the pins the derivatives hold fixed.
#![allow(dead_code)]

use mandacaru_math::{Context, C64};
use mandacaru_models::hubbard_request::Request;
use mandacaru_periodic::{
    hubbard::Seed, response::Response, setup::parse::create_setup, setup::parse::AtomSpec,
    setup::parse::CollinearReduction, setup::parse::SetupInput, setup::PeriodicSetup,
    solver::Options, spectrum, Crystal, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};
use std::sync::Arc;

use crate::setup_shells_support as shells;

pub const HARTREE_EV: f64 = 27.211386245988;

/// A cell for the Rust setup (PAW-LCAO SZ, raw projectors).
#[derive(Clone)]
pub struct Cell {
    pub library: &'static str,
    pub functional: &'static str,
    pub symbols: Vec<&'static str>,
    /// Lattice vectors as columns (Bohr).
    pub lattice: Matrix3<f64>,
    pub grid: [usize; 3],
    pub fractional: Vec<[f64; 3]>,
    pub spinor: bool,
    /// Two collinear spin channels, with the initial moment of each atom (`None`: zero moments).
    pub spin: bool,
    pub moments: Option<Vec<f64>>,
    pub charge: Option<f64>,
    /// The `hubbard_u` request (JSON, eV) of a DFT+U cell, with the occupation per orbital that
    /// seeds each of its shells, `[first channel, second channel]` in the order of the shells
    /// (each seed is the identity times its number): an explicit seed keeps the sweep of integer
    /// starts out of the gates.
    pub hubbard_u: Option<(&'static str, Vec<[f64; 2]>)>,
    /// The k mesh of the whole listing: `(size, gamma)`.
    pub mesh: ([usize; 3], bool),
}

/// Where the k-points come from: the whole mesh listed point by point, or the mesh the setup
/// reduces (with the space group when `symmetry`).
#[derive(Clone, Copy, PartialEq)]
pub enum Points {
    Whole,
    Reduced {
        symmetry: bool,
    },
    /// The whole mesh listed point by point, with the space group kept (a list the setup does not
    /// reduce, as a request with explicit k points).
    Listed,
}

pub fn context() -> Context {
    Context::new(Some(3), 1 << 30).unwrap()
}

pub fn build(ctx: &Context, reference: &Matrix3<f64>, cell: &Cell, points: Points) -> Crystal {
    build_with_setup(ctx, reference, cell, points).1
}

pub fn build_with_setup(
    ctx: &Context,
    reference: &Matrix3<f64>,
    cell: &Cell,
    points: Points,
) -> (PeriodicSetup, Crystal) {
    build_confined(ctx, reference, cell, points, None)
}

/// [`build`] with the single-zeta basis of every element confined by `energy_shift` (eV; `None`:
/// the default of `basis_size`, 0.1 eV). A larger shift is a shorter basis, which makes the force
/// and the stress of a small cell cheap: the engine's cost grows with the number of basis function
/// images that reach an atom's sphere.
pub fn build_confined(
    ctx: &Context,
    reference: &Matrix3<f64>,
    cell: &Cell,
    points: Points,
    energy_shift: Option<f64>,
) -> (PeriodicSetup, Crystal) {
    build_collinear(
        ctx,
        reference,
        cell,
        points,
        energy_shift,
        CollinearReduction::default(),
    )
}

/// [`build_confined`] with what a collinear magnet may use beyond the operations that keep each
/// moment (the spin flips, time reversal on a mesh without symmetry).
pub fn build_collinear(
    ctx: &Context,
    reference: &Matrix3<f64>,
    cell: &Cell,
    points: Points,
    energy_shift: Option<f64>,
    collinear: CollinearReduction,
) -> (PeriodicSetup, Crystal) {
    let (mesh, kpoints, weights, symmetry) = match points {
        Points::Whole => {
            // The mesh point by point, as the setup lists it before any reduction.
            let whole = spectrum::mesh(ctx, cell.mesh.0, cell.mesh.1, &[], false).unwrap();
            (None, whole.points, whole.weights, false)
        }
        Points::Reduced { symmetry } => (Some(cell.mesh), vec![], vec![], symmetry),
        Points::Listed => {
            let whole = spectrum::mesh(ctx, cell.mesh.0, cell.mesh.1, &[], false).unwrap();
            (None, whole.points, whole.weights, true)
        }
    };
    let mut species: Vec<&str> = vec![];
    for symbol in &cell.symbols {
        if !species.contains(symbol) {
            species.push(symbol);
        }
    }
    let datasets = species
        .iter()
        .map(|symbol| Arc::new(shells::dataset(ctx, cell.library, symbol)))
        .collect();
    let root = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap())
        .join(cell.library);
    let files = species
        .iter()
        .map(|symbol| {
            let path = root.join(format!("{symbol}.parquet"));
            let digest = mandacaru_paw::digest::dataset_content_sha256(
                &Context::new(Some(1), 1 << 30).unwrap(),
                &path,
            )
            .unwrap();
            (path.to_string_lossy().into_owned(), digest)
        })
        .collect();
    let spacing = (0..3)
        .map(|a| reference.column(a).norm() / cell.grid[a] as f64)
        .fold(0f64, f64::max);
    let input = SetupInput {
        mesh,
        recipes: energy_shift.map(|shift| {
            species
                .iter()
                .map(|symbol| {
                    (
                        symbol.to_string(),
                        serde_json::json!({
                            "zetas": 1,
                            "polarizations": 0,
                            "cutoff": "auto",
                            "energy_shift": shift,
                        }),
                    )
                })
                .collect()
        }),
        projector_basis: "raw".into(),
        lattice: cell.lattice,
        grid_shape: cell.grid,
        atoms: cell
            .symbols
            .iter()
            .zip(&cell.fractional)
            .enumerate()
            .map(|(i, (symbol, fractional))| AtomSpec {
                species: species.iter().position(|s| s == symbol).unwrap(),
                symbol: (*symbol).into(),
                fractional: *fractional,
                moment: cell.moments.as_ref().map_or(0., |m| m[i]),
            })
            .collect(),
        kpoints_frac: kpoints,
        weights,
        functional: cell.functional.into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: cell.spinor,
        spin: cell.spin,
        symmetry,
        collinear,
        filter_cutoff: Some(std::f64::consts::PI / spacing),
        sigma: Some(1.4 * spacing),
        dataset_files: Some(files),
        hubbard_u: cell
            .hubbard_u
            .as_ref()
            .map(|(request, _)| Request::parse(request).unwrap()),
        charge: cell.charge,
    };
    let setup = create_setup(ctx, input, datasets).unwrap();
    let mut crystal = setup.build(ctx).unwrap();
    let spins = crystal.spins;
    if let (Some(spec), Some((_, seeds))) = (crystal.hubbard.as_mut(), cell.hubbard_u.as_ref()) {
        assert_eq!(spec.shells.len(), seeds.len(), "one seed per Hubbard shell");
        for (shell, seed) in spec.shells.iter_mut().zip(seeds) {
            let size = 2 * shell.l + 1;
            let diagonal = |n: f64| -> Vec<C64> {
                (0..size * size)
                    .map(|i| C64::new(if i / size == i % size { n } else { 0. }, 0.))
                    .collect()
            };
            shell.seed = Seed::Occupations(seed.iter().take(spins).map(|&n| diagonal(n)).collect());
        }
    }
    (setup, crystal)
}

pub fn solve(c: &Crystal, options: &Options) -> PeriodicResult {
    let r = c.solve(options).unwrap();
    assert!(r.converged, "not converged");
    r
}

/// Tight enough that a force, or a central difference at a 1e-3 step, is limited by the model.
pub fn tight() -> Options {
    Options {
        width: 0.01 / HARTREE_EV,
        tolerance: 1e-12,
        density_tolerance: 1e-10,
        max_iterations: 300,
        ..Default::default()
    }
}

/// Silicon (fcc, 10.26 Bohr) on `grid^3` points with the second atom moved `shift` Bohr along the
/// cubic z axis (the point group keeps the operations that fix z: four on an isotropic grid).
pub fn silicon(
    library: &'static str,
    functional: &'static str,
    spinor: bool,
    grid: usize,
    shift: f64,
) -> Cell {
    let a = 10.26 / 2.;
    let lattice = Matrix3::from_columns(&[
        Vector3::new(0., a, a),
        Vector3::new(a, 0., a),
        Vector3::new(a, a, 0.),
    ]);
    let mut cell = Cell {
        library,
        functional,
        symbols: vec!["Si", "Si"],
        lattice,
        grid: [grid; 3],
        fractional: vec![[0.; 3], [0.25; 3]],
        spinor,
        spin: false,
        moments: None,
        charge: None,
        hubbard_u: None,
        mesh: ([2, 2, 2], true),
    };
    cell.move_atom(1, Vector3::new(0., 0., shift));
    cell
}

impl Cell {
    /// Moves `atom` by the Cartesian vector `by` (Bohr).
    pub fn move_atom(&mut self, atom: usize, by: Vector3<f64>) {
        let shift = self.lattice.try_inverse().unwrap() * by;
        for a in 0..3 {
            self.fractional[atom][a] += shift[a];
        }
    }
}

/// A Hubbard shell whose moment is below this is not a polarized shell (mu_B). The itinerant
/// moment of fcc Ni on this model is 0.3, a flipped or collapsed state is below 0.1.
pub const LEAST_MOMENT: f64 = 0.1;

/// Which magnetic order a DFT+U state must have at every SCF of a gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Order {
    /// Every Hubbard shell moment positive.
    Ferro,
    /// The two shell moments opposite (the first positive) and the cell moment zero.
    Anti,
}

/// The moment of every Hubbard shell, `tr n_up - tr n_down` (mu_B).
pub fn shell_moments(c: &Crystal, r: &PeriodicResult) -> Vec<f64> {
    let report = r.hubbard.as_ref().expect("a +U result");
    c.hubbard
        .as_ref()
        .expect("a +U crystal")
        .shells
        .iter()
        .enumerate()
        .map(|(index, shell)| {
            report.occupation_trace(0, index, shell.size())
                - report.occupation_trace(1, index, shell.size())
        })
        .collect()
}

/// Panics unless the state of `r` has the magnetic `order`, so a flip of the state cannot corrupt
/// a difference unseen.
pub fn require_order(c: &Crystal, r: &PeriodicResult, order: Order) {
    let moments = shell_moments(c, r);
    let ok = match order {
        Order::Ferro => moments.iter().all(|m| *m > LEAST_MOMENT),
        Order::Anti => {
            moments.len() == 2
                && moments[0] > LEAST_MOMENT
                && moments[1] < -LEAST_MOMENT
                && r.magnetization.abs() < 0.1
        }
    };
    assert!(
        ok,
        "the state lost its {order:?} order: shell moments {moments:?}"
    );
}

/// The gates of the collinear-magnet tests (`periodic_spin_flip_symmetry`,
/// `periodic_time_reversal_mesh`). Free energy, Ha.
pub const ENERGY_GATE: f64 = 1e-10;
/// Forces, Ha/Bohr, and every entry of the stress gradient, Ha.
pub const DERIVATIVE_GATE: f64 = 1e-9;
/// The staggering and the cell moment (mu_B).
pub const MOMENT_GATE: f64 = 1e-6;

/// H at `(+-u, 0, 0)` and `(0, +-u, 0)` in a cubic cell of 7 Bohr (`u` = 1.75 Bohr), with the
/// moments `[x+, x-, y+, y-]`.
pub fn plaquette(moments: [f64; 4]) -> Cell {
    let side = 7.;
    let u = 1.75 / side;
    Cell {
        library: "lda-sr",
        functional: "lda",
        symbols: vec!["H"; 4],
        lattice: Matrix3::from_diagonal(&Vector3::new(side, side, side)),
        grid: [12; 3],
        fractional: vec![[u, 0., 0.], [-u, 0., 0.], [0., u, 0.], [0., -u, 0.]],
        spinor: false,
        spin: true,
        moments: Some(moments.to_vec()),
        charge: None,
        hubbard_u: None,
        mesh: ([3, 3, 3], true),
    }
}

pub const ANTIFERROMAGNET: [f64; 4] = [0.8, 0.8, -0.8, -0.8];
pub const FERROMAGNET: [f64; 4] = [0.8, 0.8, 0.8, 0.8];

/// `worst` entry of a difference.
pub fn miss(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0f64, |m, (x, y)| m.max((x - y).abs()))
}

/// The staggering `integral |rho_up - rho_down|`.
pub fn staggering(c: &Crystal, r: &PeriodicResult) -> f64 {
    let n = c.grid.index.points();
    let rho = r.density.as_slice();
    (0..n).map(|i| (rho[i] - rho[n + i]).abs()).sum::<f64>() * c.grid.index.dv()
}

/// The analytic forces and the stress gradient of a solved crystal.
pub fn derivatives(c: &Crystal, r: &PeriodicResult) -> (Vec<[f64; 3]>, [[f64; 3]; 3]) {
    let engine = Response::new(c).expect("engine");
    let forces = engine.forces(c, r).expect("forces");
    let stress = engine.stress(c, r).expect("stress").gradient;
    (forces, stress)
}
