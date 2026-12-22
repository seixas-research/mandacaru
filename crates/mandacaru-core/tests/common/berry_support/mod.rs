//! Shared by `berry_crystal` and `berry_functionals`: small PAW-LCAO SZ cells built by the Rust
//! setup and solved, with the setup kept (Berry phases need states off the SCF mesh). Needs
//! `MANDACARU_PAW_PATH`.
#![allow(dead_code)]
use crate::setup_shells_support::dataset;
use mandacaru_math::Context;
use mandacaru_models::hubbard_request::Request;
use mandacaru_periodic::{
    bloch_mesh::Sampler, real::PeriodicReal, setup::parse::create_setup,
    setup::parse::create_setup_directed, setup::parse::AtomSpec, setup::parse::SetupInput,
    setup::PeriodicSetup, solver::Options, wannier::sampling, Crystal, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};
use std::sync::Arc;

#[derive(Clone)]
pub struct Cell {
    pub library: &'static str,
    pub symbols: Vec<&'static str>,
    /// Lattice vectors as columns, Bohr.
    pub lattice: Matrix3<f64>,
    pub grid: [usize; 3],
    pub fractional: Vec<[f64; 3]>,
    pub moments: Vec<f64>,
    pub spin: bool,
    pub spinor: bool,
    pub functional: &'static str,
    /// The full Gamma-anchored SCF mesh.
    pub mesh: [usize; 3],
    /// A `hubbard_u` request, JSON text.
    pub hubbard: Option<&'static str>,
    /// Fermi-Dirac width, Hartree.
    pub width: f64,
}

/// A converged crystal at its scalar: `Solved` is float64, `Solved<f32>` the float32 calculation.
pub struct Solved<R: PeriodicReal = f64> {
    pub ctx: Context,
    pub setup: Arc<PeriodicSetup>,
    pub crystal: Arc<Crystal<R>>,
    pub state: Arc<PeriodicResult<R>>,
}

impl<R: PeriodicReal> Solved<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    pub fn sampler(&self) -> Sampler<'_, R> {
        Sampler::new(&self.crystal, &self.state, &self.setup).unwrap()
    }
}

pub fn solve(cell: &Cell) -> Solved {
    solve_in(cell, "raw")
}

/// The LiH crystal of [`lih`] on the `lda-sr` library, solved once for the whole test process.
/// The tests that only read it (a sampler, a response, a propagation) share it instead of each
/// solving the same self-consistent cell. A test that needs a context of its own (memory
/// accounting, a layout, a thread count) or a changed cell calls [`solve`].
pub fn lih_solved() -> &'static Solved {
    static SOLVED: std::sync::OnceLock<Solved> = std::sync::OnceLock::new();
    SOLVED.get_or_init(|| solve(&lih("lda-sr")))
}

/// [`solve`] with the projectors and operator blocks in `projector_basis` (`"raw"` or `"dual"`).
pub fn solve_in(cell: &Cell, projector_basis: &str) -> Solved {
    solve_sized(cell, projector_basis, "SZ")
}

/// [`solve_in`] with the PAW-LCAO basis `size` (`"SZ"`, `"DZP"`, `"QZ2P"`, ...).
pub fn solve_sized(cell: &Cell, projector_basis: &str, size: &str) -> Solved {
    solve_on(
        cell,
        projector_basis,
        size,
        Context::new(Some(2), 1 << 30).unwrap(),
    )
}

/// [`solve_sized`] on the context `ctx` (a parallel layout of its own).
pub fn solve_on(cell: &Cell, projector_basis: &str, size: &str, ctx: Context) -> Solved {
    solve_edited(cell, projector_basis, size, ctx, false, |_| {})
}

/// [`solve`] of a `-fr` `cell` without its spin-orbit coupling: a spinor cell with the couplings
/// scaled to zero in the setup (two-component states; a spinor setup needs the datasets'
/// spin-orbit projectors, and the term's matrix and velocity both vanish), a collinear one on
/// the same datasets with their spin-orbit tables removed (the scalar part the spinor setup holds
/// twice).
pub fn solve_without_spin_orbit(cell: &Cell) -> Solved {
    if cell.spinor {
        return solve_scaled_spin_orbit(cell, "SZ", 0.);
    }
    solve_edited(
        cell,
        "raw",
        "SZ",
        Context::new(Some(2), 1 << 30).unwrap(),
        true,
        |_| {},
    )
}

/// [`solve_sized`] of a spinor `-fr` `cell` with its spin-orbit couplings scaled by `scale` in the
/// setup, so the term's matrix and its velocity scale together (0 is the zero-coupling limit).
pub fn solve_scaled_spin_orbit(cell: &Cell, size: &str, scale: f64) -> Solved {
    solve_set(
        cell,
        "raw",
        size,
        Context::new(Some(2), 1 << 30).unwrap(),
        false,
        |setup| {
            for coupling in setup.spin_orbit_couplings.values_mut() {
                coupling.values.iter_mut().for_each(|v| *v *= scale);
            }
        },
        |_| {},
    )
}

/// [`solve_scaled_spin_orbit`] with the atoms' initial moments (sizes from `cell.moments`) along the
/// unit `directions`, one per atom: the noncollinear start of a spinor cell.
pub fn solve_scaled_directed(
    cell: &Cell,
    size: &str,
    scale: f64,
    directions: Vec<[f64; 3]>,
) -> Solved {
    solve_set(
        cell,
        "raw",
        size,
        Context::new(Some(2), 1 << 30).unwrap(),
        false,
        |setup| {
            for coupling in setup.spin_orbit_couplings.values_mut() {
                coupling.values.iter_mut().for_each(|v| *v *= scale);
            }
            setup.directions = directions;
        },
        |_| {},
    )
}

/// [`solve_on`] with the datasets' spin-orbit tables removed when `scalar`, and `edit` applied to
/// the built crystal before its SCF.
pub fn solve_edited(
    cell: &Cell,
    projector_basis: &str,
    size: &str,
    ctx: Context,
    scalar: bool,
    edit: impl FnOnce(&mut Crystal),
) -> Solved {
    solve_set(cell, projector_basis, size, ctx, scalar, |_| {}, edit)
}

/// [`solve`] of `cell` in float32 arithmetic throughout: the float32 SCF stops at the default
/// tolerances, which its arithmetic reaches.
pub fn solve_in_precision_f32(cell: &Cell) -> Solved<f32> {
    solve_in_precision_basis_f32(cell, "raw")
}

/// [`solve_in_precision_f32`] in the projector basis `basis` (`"raw"`, the default, or `"dual"`).
pub fn solve_in_precision_basis_f32(cell: &Cell, basis: &str) -> Solved<f32> {
    solve_in_precision_edited_f32(cell, basis, |_| {})
}

/// [`solve_in_precision_basis_f32`] with `edit` applied to the built crystal before its SCF.
pub fn solve_in_precision_edited_f32(
    cell: &Cell,
    basis: &str,
    edit: impl FnOnce(&mut Crystal<f32>),
) -> Solved<f32> {
    solve_set_f32(
        cell,
        basis,
        "SZ",
        Context::new(Some(2), 1 << 30).unwrap(),
        false,
        |_| {},
        edit,
    )
}

/// [`solve_in_precision_basis_f32`] at float64 (the reference of the float32 comparisons).
pub fn solve_in_precision_basis(cell: &Cell, basis: &str) -> Solved {
    solve_sized(cell, basis, "SZ")
}

/// [`solve_in_precision_basis`] with `edit` applied to the built crystal before its SCF.
pub fn solve_in_precision_edited(
    cell: &Cell,
    basis: &str,
    edit: impl FnOnce(&mut Crystal),
) -> Solved {
    solve_edited(
        cell,
        basis,
        "SZ",
        Context::new(Some(2), 1 << 30).unwrap(),
        false,
        edit,
    )
}

macro_rules! solve_set_in {
    ($name:ident, $r:ty, $precision:expr) => {
        /// [`solve_edited`] with `prepare` applied to the setup before the crystal is built.
        fn $name(
            cell: &Cell,
            projector_basis: &str,
            size: &str,
            ctx: Context,
            scalar: bool,
            prepare: impl FnOnce(&mut PeriodicSetup),
            edit: impl FnOnce(&mut Crystal<$r>),
        ) -> Solved<$r> {
            let precision = $precision;
            let mut species: Vec<&str> = vec![];
            for symbol in &cell.symbols {
                if !species.contains(symbol) {
                    species.push(symbol);
                }
            }
            let root = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap())
                .join(cell.library);
            let files = species
                .iter()
                .map(|symbol| {
                    let path = root.join(format!("{symbol}.parquet"));
                    (
                        path.to_string_lossy().into_owned(),
                        mandacaru_paw::digest::dataset_content_sha256(
                            &mandacaru_math::Context::new(Some(1), 1 << 30).unwrap(),
                            &path,
                        )
                        .unwrap(),
                    )
                })
                .collect();
            let datasets = species
                .iter()
                .map(|symbol| {
                    let mut record = dataset(&ctx, cell.library, symbol);
                    if scalar {
                        record.spin_orbit.clear();
                    }
                    Arc::new(record)
                })
                .collect();
            let count: usize = cell.mesh.iter().product();
            let input = SetupInput {
                mesh: None,
                recipes: None,
                projector_basis: projector_basis.into(),
                lattice: cell.lattice,
                grid_shape: cell.grid,
                atoms: cell
                    .symbols
                    .iter()
                    .zip(&cell.fractional)
                    .zip(&cell.moments)
                    .map(|((symbol, fractional), moment)| AtomSpec {
                        species: species.iter().position(|s| s == symbol).unwrap(),
                        symbol: (*symbol).into(),
                        fractional: *fractional,
                        moment: *moment,
                    })
                    .collect(),
                kpoints_frac: (0..count)
                    .map(|k| sampling::mesh_point(cell.mesh, k).unwrap())
                    .collect(),
                weights: vec![1. / count as f64; count],
                functional: cell.functional.into(),
                precision: precision.into(),
                basis_size: size.into(),
                spinor: cell.spinor,
                spin: cell.spin,
                symmetry: false,
                collinear: Default::default(),
                filter_cutoff: None,
                sigma: None,
                dataset_files: Some(files),
                hubbard_u: cell.hubbard.map(|text| Request::parse(text).unwrap()),
                charge: None,
            };
            let mut setup = create_setup(&ctx, input, datasets).unwrap();
            prepare(&mut setup);
            let setup = Arc::new(setup);
            let mut crystal = setup.build_in::<$r>(&ctx).unwrap();
            edit(&mut crystal);
            let crystal = Arc::new(crystal);
            let state = Arc::new(
                crystal
                    .solve(&if precision == "float32" {
                        Options {
                            width: cell.width,
                            ..Options::default()
                        }
                    } else {
                        Options {
                            tolerance: 1e-10,
                            density_tolerance: 1e-8,
                            width: cell.width,
                            ..Options::default()
                        }
                    })
                    .unwrap(),
            );
            assert!(state.converged, "the SCF of the test cell did not converge");
            Solved {
                ctx,
                setup,
                crystal,
                state,
            }
        }
    };
}
solve_set_in!(solve_set, f64, "float64");
solve_set_in!(solve_set_f32, f32, "float32");

/// The SCF tolerances of [`solve_directed`]: the energy and the density.
#[derive(Clone, Copy, Debug)]
pub struct ScfTolerance {
    pub energy: f64,
    pub density: f64,
}

macro_rules! solve_directed_in {
    ($name:ident, $input:ident, $r:ty) => {
        /// The SCF of `input` (its datasets `datasets`) to `tolerance`, with the setup kept for
        /// the propagations and the Berry quantities that follow; the initial moment of atom `a`
        /// points along the unit vector `directions[a]`.
        pub fn $name(
            ctx: &Context,
            input: SetupInput,
            datasets: Vec<Arc<mandacaru_paw::record::PawDataset>>,
            directions: Vec<[f64; 3]>,
            tolerance: ScfTolerance,
        ) -> (Arc<PeriodicSetup>, Solved<$r>) {
            let setup = Arc::new(create_setup_directed(ctx, input, directions, datasets).unwrap());
            let crystal = Arc::new(setup.build_in::<$r>(ctx).unwrap());
            let state = Arc::new(
                crystal
                    .solve(&Options {
                        tolerance: tolerance.energy,
                        density_tolerance: tolerance.density,
                        width: 1e-3,
                        ..Options::default()
                    })
                    .unwrap(),
            );
            assert!(state.converged, "the SCF did not converge");
            (
                setup.clone(),
                Solved {
                    ctx: ctx.clone(),
                    setup,
                    crystal,
                    state,
                },
            )
        }

        /// The SCF of `input` with every initial moment along `+z`.
        pub fn $input(
            ctx: &Context,
            input: SetupInput,
            datasets: Vec<Arc<mandacaru_paw::record::PawDataset>>,
            tolerance: ScfTolerance,
        ) -> (Arc<PeriodicSetup>, Solved<$r>) {
            let directions = vec![[0., 0., 1.]; input.atoms.len()];
            $name(ctx, input, datasets, directions, tolerance)
        }
    };
}
solve_directed_in!(solve_directed, solve_input, f64);
solve_directed_in!(solve_directed_f32, solve_input_f32, f32);

/// Silicon (fcc, 10.26 Bohr, SZ, `lda-sr` datasets, a 16^3 grid) of `functional` (with the
/// `hubbard_u` request `hubbard`, JSON text) on the Gamma-centered k `mesh`, solved with its
/// symmetry or without.
pub fn silicon_scf(
    ctx: &Context,
    mesh: [usize; 3],
    symmetry: bool,
    functional: &'static str,
    hubbard: Option<&str>,
    tolerance: ScfTolerance,
) -> (Arc<PeriodicSetup>, Solved) {
    let (input, datasets) = silicon_input(ctx, mesh, symmetry, functional, hubbard, "float64");
    solve_input(ctx, input, datasets, tolerance)
}

/// [`silicon_scf`] in float32 arithmetic throughout.
pub fn silicon_scf_f32(
    ctx: &Context,
    mesh: [usize; 3],
    symmetry: bool,
    functional: &'static str,
    hubbard: Option<&str>,
    tolerance: ScfTolerance,
) -> (Arc<PeriodicSetup>, Solved<f32>) {
    let (input, datasets) = silicon_input(ctx, mesh, symmetry, functional, hubbard, "float32");
    solve_input_f32(ctx, input, datasets, tolerance)
}

fn silicon_input(
    ctx: &Context,
    mesh: [usize; 3],
    symmetry: bool,
    functional: &'static str,
    hubbard: Option<&str>,
    precision: &str,
) -> (SetupInput, Vec<Arc<mandacaru_paw::record::PawDataset>>) {
    let a = 10.26 / 2.;
    let datasets = vec![Arc::new(dataset(ctx, "lda-sr", "Si"))];
    let input = SetupInput {
        mesh: Some((mesh, true)),
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_columns(&[
            Vector3::new(0., a, a),
            Vector3::new(a, 0., a),
            Vector3::new(a, a, 0.),
        ]),
        grid_shape: [16, 16, 16],
        atoms: [[0.; 3], [0.25; 3]]
            .iter()
            .map(|f| AtomSpec {
                species: 0,
                symbol: "Si".into(),
                fractional: *f,
                moment: 0.,
            })
            .collect(),
        kpoints_frac: vec![],
        weights: vec![],
        functional: functional.into(),
        precision: precision.into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: None,
        hubbard_u: hubbard.map(|text| Request::parse(text).unwrap()),
        charge: None,
    };
    (input, datasets)
}

/// `cell` with the PAW-LCAO basis `size`, solved on its Gamma-centered `mesh` reduced by its
/// space group (the datasets are `cell.library`'s, a spinor crystal on a spin-orbit library), to
/// `tolerance`.
pub fn symmetric_cell_scf(
    ctx: &Context,
    cell: &Cell,
    size: &str,
    tolerance: ScfTolerance,
) -> (Arc<PeriodicSetup>, Solved) {
    let mut species: Vec<&str> = vec![];
    for symbol in &cell.symbols {
        if !species.contains(symbol) {
            species.push(symbol);
        }
    }
    let datasets = species
        .iter()
        .map(|symbol| Arc::new(dataset(ctx, cell.library, symbol)))
        .collect();
    let input = SetupInput {
        mesh: Some((cell.mesh, true)),
        recipes: None,
        projector_basis: "raw".into(),
        lattice: cell.lattice,
        grid_shape: cell.grid,
        atoms: cell
            .symbols
            .iter()
            .zip(&cell.fractional)
            .zip(&cell.moments)
            .map(|((symbol, fractional), moment)| AtomSpec {
                species: species.iter().position(|s| s == symbol).unwrap(),
                symbol: (*symbol).into(),
                fractional: *fractional,
                moment: *moment,
            })
            .collect(),
        kpoints_frac: vec![],
        weights: vec![],
        functional: cell.functional.into(),
        precision: "float64".into(),
        basis_size: size.into(),
        spinor: cell.spinor,
        spin: cell.spin,
        symmetry: true,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: None,
        hubbard_u: cell.hubbard.map(|text| Request::parse(text).unwrap()),
        charge: None,
    };
    solve_input(ctx, input, datasets, tolerance)
}

/// H2 (1.4 Bohr bond along x) centered in a 6 x 8 x 8 Bohr cell: a centrosymmetric insulator.
pub fn h2_chain(library: &'static str, functional: &'static str) -> Cell {
    Cell {
        library,
        symbols: vec!["H", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(6., 8., 8.)),
        grid: [15, 20, 20],
        fractional: vec![[2.3 / 6., 0.5, 0.5], [3.7 / 6., 0.5, 0.5]],
        moments: vec![0., 0.],
        spin: false,
        spinor: false,
        functional,
        mesh: [1, 1, 1],
        hubbard: None,
        width: 1e-3,
    }
}

/// LiH (3 Bohr bond along a_1) in a skew cell with 4 Bohr to the next Li along a_1: polar, no
/// inversion, and dispersive along a_1, so its curvature is not zero.
pub fn lih(library: &'static str) -> Cell {
    Cell {
        library,
        symbols: vec!["Li", "H"],
        // Columns a_1 = (7, 0, 0), a_2 = (0.8, 6.5, 0), a_3 = (0.4, 0.6, 7.5).
        lattice: Matrix3::new(7., 0.8, 0.4, 0., 6.5, 0.6, 0., 0., 7.5),
        grid: [20, 19, 22],
        fractional: vec![[0.1, 0.2, 0.15], [0.1 + 3. / 7., 0.2, 0.15]],
        moments: vec![0., 0.],
        spin: false,
        spinor: false,
        functional: "lda",
        mesh: [2, 1, 1],
        hubbard: None,
        width: 1e-3,
    }
}

/// Solid xenon, fcc (a = 6.13 Angstrom, one atom), solved at Gamma: a closed-shell heavy-atom
/// insulator whose 5p valence band carries a large spin-orbit splitting (1.36 eV at Gamma, SZP).
pub fn xenon(library: &'static str, spinor: bool) -> Cell {
    let half = 6.13 / 2.;
    let lattice = angstrom_cell([[0., half, half], [half, 0., half], [half, half, 0.]]);
    Cell {
        library,
        symbols: vec!["Xe"],
        lattice,
        grid: grid_of(&lattice, 0.19),
        fractional: vec![[0.; 3]],
        moments: vec![0.],
        spin: false,
        spinor,
        functional: "lda",
        mesh: [1, 1, 1],
        hubbard: None,
        width: 1e-3,
    }
}

/// Zn with a closed 3d shell (`U = 3 eV`) and an H2 molecule in an 8 Bohr cube.
pub fn zinc_dihydrogen() -> Cell {
    Cell {
        library: "lda-sr",
        symbols: vec!["Zn", "H", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(8., 8., 8.)),
        grid: [32, 32, 32],
        fractional: vec![
            [0.5, 0.5, 0.5],
            [0.25 - 0.0875, 0.28, 0.31],
            [0.25 + 0.0875, 0.28, 0.31],
        ],
        moments: vec![0.; 3],
        spin: false,
        spinor: false,
        functional: "lda",
        mesh: [1, 1, 1],
        hubbard: Some(r#"{"Zn": {"l": "d", "U": 3.0}}"#),
        width: 1e-3,
    }
}

/// `cell` with every atom moved by `steps` grid steps along the three lattice vectors.
pub fn shifted(cell: &Cell, steps: [i64; 3]) -> Cell {
    let mut out = cell.clone();
    for f in &mut out.fractional {
        for a in 0..3 {
            f[a] += steps[a] as f64 / cell.grid[a] as f64;
        }
    }
    out
}

const ANGSTROM_TO_BOHR: f64 = 1. / 0.529177210903;

/// Lattice vectors given as rows in Angstrom, returned as columns in Bohr.
pub fn angstrom_cell(rows: [[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::from_fn(|i, j| rows[j][i] * ANGSTROM_TO_BOHR)
}

/// The grid of at most `spacing` Angstrom along every lattice vector.
pub fn grid_of(lattice: &Matrix3<f64>, spacing: f64) -> [usize; 3] {
    std::array::from_fn(|j| {
        (lattice.column(j).norm() / (spacing * ANGSTROM_TO_BOHR)).ceil() as usize
    })
}

/// An eV smearing width in Hartree.
pub fn ev(width: f64) -> f64 {
    width / 27.211386245988
}

/// `cell` with its first two lattice vectors swapped (a left-handed relabeling of one crystal).
pub fn swapped(cell: &Cell) -> Cell {
    let mut out = cell.clone();
    out.lattice.swap_columns(0, 1);
    out.grid.swap(0, 1);
    for f in &mut out.fractional {
        f.swap(0, 1);
    }
    out.mesh.swap(0, 1);
    out
}
