//! The exact exchange of a hybrid on a k mesh as a loop over the irreducible k-points against the
//! whole mesh (no supercell): the energy, forces and stress on the space group (or double or
//! magnetic group) are those without it and those of the folded supercell, in less time.
use mandacaru_math::Context;
use mandacaru_models::hubbard_request::Request;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{excitations, real_time, solve_with_forces, Problem},
    response::{Kernel, Request as Spectrum},
    solid::{realtime::Request as Kick, StateBlocks},
    Options,
};
use std::time::Instant;

/// One function per occupied shell (SZ), its wall at 4.5 Bohr: the basis is confined tightly so
/// that each comparison of two routes stays short.
fn spec(relativity: &str) -> String {
    format!(
        r#"{{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":3.0,"width":1.5,"wall_radius":4.5,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"{relativity}"}}"#
    )
}

#[derive(Clone, Copy, PartialEq)]
pub enum Route {
    /// The pair loop on the irreducible points of the group.
    Group,
    /// The pair loop without a space group (time reversal only).
    Plain,
    /// The mesh folded into its supercell, without a group.
    Folded,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Closed,
    Polarized,
    Spinor,
    Magnetized,
}

pub struct Run {
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    pub stress: [[f64; 3]; 3],
    pub seconds: f64,
    pub operations: usize,
    pub antiunitary: usize,
    pub hubbard_energy: f64,
    pub second_order: f64,
}

pub struct Case {
    pub positions: Vec<[f64; 3]>,
    /// The edges of the orthorhombic cell (Bohr).
    pub cell: [f64; 3],
    /// The non-periodic axes of a chain or a layer (the truncated Coulomb kernel).
    pub isolated: [bool; 3],
    /// A `+U` of 4 eV on the hydrogen s shell.
    pub hubbard: bool,
    pub mesh: [usize; 3],
    pub kind: Kind,
    pub functional: &'static str,
    /// The mesh is shifted by half a spacing along its first axis (no supercell to fold into).
    pub shifted: bool,
}

fn problem<R>(case: &Case, route: Route) -> Problem {
    let spinor = matches!(case.kind, Kind::Spinor | Kind::Magnetized);
    let narrow = std::mem::size_of::<R>() == 4;
    let [a, b, c] = case.cell;
    Problem {
        // One atom per cell is helium: every case is closed shell.
        numbers: vec![if case.positions.len() == 1 { 2 } else { 1 }; case.positions.len()],
        ghosts: vec![],
        positions: case.positions.clone(),
        cell: [[a, 0., 0.], [0., b, 0.], [0., 0., c]],
        spec: spec(if spinor { "scalar" } else { "none" }),
        options: Options {
            functional: case.functional.into(),
            isolated: case.isolated,
            hubbard: case
                .hubbard
                .then(|| Request::parse(r#"{"H": {"l": "s", "U": 4.0}}"#).unwrap()),
            mesh: case.mesh,
            shifted: [case.shifted, false, false],
            symmetry: route == Route::Group,
            fold_mesh: route == Route::Folded,
            spinor,
            spinor_starts: if case.kind == Kind::Magnetized {
                vec![[0., 0., 1.]; case.positions.len()]
            } else if spinor {
                vec![[0.; 3]; case.positions.len()]
            } else {
                vec![]
            },
            moment: (case.kind == Kind::Polarized).then_some(2.),
            starts: if case.kind == Kind::Polarized {
                vec![1.; case.positions.len()]
            } else {
                vec![]
            },
            // Set per type: float32 does not reach the float64 tolerance.
            tolerance: if narrow { 1e-5 } else { 1e-9 },
            max_iterations: 100,
            ..Default::default()
        },
    }
}

pub fn run<R: mandacaru_molecular::real::MolecularReal>(
    case: &Case,
    route: Route,
    derivatives: bool,
) -> Run {
    run_of::<R>(case, route, derivatives, derivatives)
}

/// [`run`] with the forces and the stress asked for one at a time.
fn run_of<R: mandacaru_molecular::real::MolecularReal>(
    case: &Case,
    route: Route,
    forces: bool,
    stress: bool,
) -> Run {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = problem::<R>(case, route);
    let started = Instant::now();
    let (out, derived) = solve_with_forces::<R>(&ctx, &problem, forces, stress).unwrap();
    let seconds = started.elapsed().as_secs_f64();
    assert!(out.converged);
    let (forces, stress) = derived.map_or((vec![], [[0.; 3]; 3]), |d| {
        (d.0, d.1.unwrap_or([[0.; 3]; 3]))
    });
    Run {
        energy: out.energy,
        forces,
        stress,
        seconds,
        operations: out.symmetry_operations,
        antiunitary: out.antiunitary_operations,
        hubbard_energy: out.hubbard_energy,
        second_order: out.second_order,
    }
}

/// The differences of the energy, the forces and the stress.
pub fn gaps(a: &Run, b: &Run) -> (f64, f64, f64) {
    let forces = a
        .forces
        .iter()
        .zip(&b.forces)
        .flat_map(|(x, y)| (0..3).map(move |k| (x[k] - y[k]).abs()))
        .fold(0., f64::max);
    let stress = (0..9)
        .map(|i| (a.stress[i / 3][i % 3] - b.stress[i / 3][i % 3]).abs())
        .fold(0., f64::max);
    ((a.energy - b.energy).abs(), forces, stress)
}

pub fn show(label: &str, group: &Run, other: &Run) {
    let (e, f, s) = gaps(group, other);
    println!(
        "{label}: group {} + {} ops E {:.12} ({:.2} s), other {:.12} ({:.2} s), dE {e:.2e} dF {f:.2e} dS {s:.2e}",
        group.operations, group.antiunitary, group.energy, group.seconds, other.energy, other.seconds
    );
}

fn dimer(kind: Kind, functional: &'static str) -> Case {
    Case {
        positions: vec![[1.7, 1.7, 0.95], [1.7, 1.7, 2.55]],
        cell: [3.4; 3],
        isolated: [false; 3],
        hubbard: false,
        mesh: [2, 1, 1],
        kind,
        functional,
        shifted: false,
    }
}

/// A chain of helium atoms along z, the Coulomb interaction truncated across the chain.
fn chain() -> Case {
    Case {
        positions: vec![[1.5, 1.5, 1.4]],
        cell: [3., 3., 2.8],
        isolated: [true, true, false],
        mesh: [1, 1, 2],
        ..dimer(Kind::Closed, "pbe0")
    }
}

/// A layer of helium atoms in the xy plane, truncated across z.
fn layer() -> Case {
    Case {
        positions: vec![[1.4, 1.4, 2.]],
        cell: [2.8, 2.8, 4.],
        isolated: [false, false, true],
        ..dimer(Kind::Closed, "pbe0")
    }
}

#[test]
fn a_hubbard_hybrid_mesh_is_the_folded_supercell_without_folding() {
    let case = Case {
        hubbard: true,
        ..dimer(Kind::Closed, "pbe0")
    };
    let group = energies(&case, "+U plain", false);
    energies(&case, "+U folded", true);
    assert!(group.hubbard_energy > 1e-3);
}

/// A chain or a layer has no space group, so its mesh is compared with the folded supercell.
/// Measured under load, mesh against folded: H2 chain 24.6 s against 32.9 s (energy) and 72 s
/// against 83 s (forces and stress); hydrogen-dimer layer 25 s against 54 s (energy).
fn mesh_against_folded(case: &Case, label: &str) {
    let mesh = run::<f64>(case, Route::Plain, false);
    let folded = run::<f64>(case, Route::Folded, false);
    show(label, &mesh, &folded);
    assert!(gaps(&mesh, &folded).0 < 1e-5);
}

#[test]
fn a_hybrid_chain_takes_the_exchange_of_its_mesh_without_a_supercell() {
    mesh_against_folded(&chain(), "chain folded");
}

#[test]
fn a_hybrid_layer_takes_the_exchange_of_its_mesh_without_a_supercell() {
    mesh_against_folded(&layer(), "layer folded");
}

#[test]
fn a_double_hybrid_mesh_is_the_folded_supercell_without_folding() {
    let case = dimer(Kind::Closed, "pbe0-dh");
    let group = energies(&case, "double hybrid plain", false);
    let folded = run::<f64>(&case, Route::Folded, false);
    show("double hybrid folded", &group, &folded);
    println!(
        "second order: mesh {:.12}, folded {:.12}",
        group.second_order, folded.second_order
    );
    assert!(gaps(&group, &folded).0 < 1e-5);
    assert!(group.second_order < -1e-4);
    assert!((group.second_order - folded.second_order).abs() < 1e-5);
}

#[test]
fn the_forces_and_stress_of_a_hubbard_hybrid_mesh_are_those_of_the_group() {
    derivative_equality(&Case {
        hubbard: true,
        ..dimer(Kind::Closed, "pbe0")
    });
}

fn derivative_equality(case: &Case) {
    let group = run::<f64>(case, Route::Group, true);
    let plain = run::<f64>(case, Route::Plain, true);
    show("derivatives plain", &group, &plain);
    let (energy, force, stress) = gaps(&group, &plain);
    assert!(energy < 1e-10 && force < 1e-9 && stress < 1e-9);
    assert!(group.operations > 1 && group.forces[0][2].abs() > 1e-4);
}

#[test]
fn a_shifted_mesh_takes_the_exchange_without_a_supercell() {
    let case = Case {
        shifted: true,
        ..dimer(Kind::Closed, "pbe0")
    };
    let group = energies(&case, "shifted plain", false);
    // The shifted points sample another part of the zone than the centered ones.
    let centered = run::<f64>(&dimer(Kind::Closed, "pbe0"), Route::Group, false);
    assert!((group.energy - centered.energy).abs() > 1e-4);
}

/// The energy of the group against the pair loop without it (roundoff) and against the folded
/// supercell (the two routes integrate over different grids, one cell against the supercell:
/// 2.4e-6 Ha at integration level 0).
fn energies(case: &Case, label: &str, folded: bool) -> Run {
    let group = run::<f64>(case, Route::Group, false);
    let route = if folded { Route::Folded } else { Route::Plain };
    let other = run::<f64>(case, route, false);
    show(label, &group, &other);
    let bound = if folded { 1e-5 } else { 1e-10 };
    assert!(gaps(&group, &other).0 < bound);
    assert!(folded || group.operations > 1);
    group
}

/// Measured at two threads under load: group 4.5 s, plain 4.6 s, folded 10.1 s (ratio 2.2;
/// 4.7 on 3x1x1: 6.7 s against 31.1 s).
#[test]
fn a_closed_shell_pbe0_mesh_is_the_folded_supercell_without_folding() {
    let case = dimer(Kind::Closed, "pbe0");
    energies(&case, "closed plain", false);
    energies(&case, "closed folded", true);
}

/// Measured under load: group 4.5 s, folded 19.3 s (ratio 4.3).
#[test]
fn a_spin_polarized_pbe0_mesh_is_the_folded_supercell_without_folding() {
    let case = dimer(Kind::Polarized, "pbe0");
    energies(&case, "polarized plain", false);
    energies(&case, "polarized folded", true);
}

/// Measured under load: group 5.9 s, folded 40.5 s (ratio 6.9).
#[test]
fn a_spinor_pbe0_mesh_is_the_folded_supercell_without_folding() {
    energies(&dimer(Kind::Spinor, "pbe0"), "spinor folded", true);
}

#[test]
fn spinor_crystals_on_the_double_and_magnetic_groups_take_the_exchange_of_the_whole_mesh() {
    let spinor = energies(&dimer(Kind::Spinor, "pbe0"), "spinor plain", false);
    let magnet = energies(&dimer(Kind::Magnetized, "pbe0"), "magnetized plain", false);
    assert!(magnet.antiunitary > 0);
    // No magnetic moment develops in the closed-shell dimer: both states are the same.
    assert!((spinor.energy - magnet.energy).abs() < 1e-8);
}

/// Measured under load: group 7.0 s, folded 14.7 s (ratio 2.1).
#[test]
fn a_screened_hse06_mesh_is_the_folded_supercell_without_folding() {
    energies(&dimer(Kind::Closed, "hse06"), "hse06 folded", true);
}

/// The forces and the stress are checked one at a time, to keep each test short.
fn group_against_plain(forces: bool) {
    let case = dimer(Kind::Closed, "pbe0");
    let group = run_of::<f64>(&case, Route::Group, forces, !forces);
    let plain = run_of::<f64>(&case, Route::Plain, forces, !forces);
    show("derivatives plain", &group, &plain);
    let (energy, force, stress) = gaps(&group, &plain);
    assert!(energy < 1e-10 && force < 1e-9 && stress < 1e-9);
    if forces {
        assert!(group.forces[0][2].abs() > 1e-4);
    } else {
        assert!(group.stress[2][2].abs() > 1e-5);
    }
}

#[test]
fn the_forces_of_the_group_are_those_of_the_whole_mesh() {
    group_against_plain(true);
}

#[test]
fn the_stress_of_the_group_is_that_of_the_whole_mesh() {
    group_against_plain(false);
}

fn mesh_derivative_against_folded(forces: bool) {
    // The stress of one helium atom per cell is finite (its forces vanish) and needs half the
    // atoms of the dimer's supercell.
    let case = if forces {
        dimer(Kind::Closed, "pbe0")
    } else {
        Case {
            positions: vec![[1.4; 3]],
            cell: [2.8; 3],
            ..dimer(Kind::Closed, "pbe0")
        }
    };
    let group = run_of::<f64>(&case, Route::Group, forces, !forces);
    let folded = run_of::<f64>(&case, Route::Folded, forces, !forces);
    show("derivative folded", &group, &folded);
    let (energy, force, stress) = gaps(&group, &folded);
    // The grid of one cell against that of the supercell.
    assert!(energy < 1e-5 && force < 1e-5 && stress < 1e-5);
}

#[test]
fn the_forces_on_the_mesh_are_those_of_the_folded_supercell() {
    mesh_derivative_against_folded(true);
}

#[test]
fn the_stress_on_the_mesh_is_that_of_the_folded_supercell() {
    mesh_derivative_against_folded(false);
}

#[test]
fn the_float32_exchange_on_the_mesh_follows_the_float64_one() {
    let case = dimer(Kind::Closed, "pbe0");
    let wide = run::<f64>(&case, Route::Group, true);
    let narrow = run::<f32>(&case, Route::Group, true);
    show("float32", &wide, &narrow);
    let (energy, force, stress) = gaps(&wide, &narrow);
    assert!(energy < 1e-4 && force < 1e-3 && stress < 1e-3);
}

/// The excitation energies of a problem (Hartree, ascending) and the seconds they took.
fn roots(problem: &Problem, tda: bool, triplet: bool) -> (Vec<f64>, f64) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let request = Spectrum {
        tda,
        kernel: Kernel::Adiabatic,
        triplet,
        roots: 16,
        bands: 0,
        mesh_points: 0,
    };
    let started = Instant::now();
    let (_, response) = excitations::<f64>(&ctx, problem, &request).unwrap();
    let energies = response.roots.iter().map(|r| r.energy).collect();
    (energies, started.elapsed().as_secs_f64())
}

/// Every one of `some` is one of `all`, within `bound`.
fn among(some: &[f64], all: &[f64], bound: f64) {
    for x in some {
        let near = all.iter().map(|y| (x - y).abs()).fold(1., f64::min);
        println!(" {x:.9}: nearest {near:.2e}");
        assert!(near < bound);
    }
}

/// The excitations of a mesh are those of its folded supercell, at every momentum of the mesh:
/// the same roots, one by one.
fn same_roots(mesh: &[f64], folded: &[f64], bound: f64) {
    assert_eq!(mesh.len(), folded.len());
    assert!(!mesh.is_empty());
    for (x, y) in mesh.iter().zip(folded) {
        println!(" mesh {x:.9} - folded {:.2e}", x - y);
        assert!((x - y).abs() < bound);
    }
}

fn mesh_excitations(case: &Case, label: &str, tda: bool) {
    let (mesh, t_mesh) = roots(&problem::<f64>(case, Route::Group), tda, false);
    let (folded, t_folded) = roots(&problem::<f64>(case, Route::Folded), tda, false);
    println!("{label} tda={tda} times {t_mesh:.2} {t_folded:.2} s");
    same_roots(&mesh, &folded, 2e-5);
}

#[test]
fn the_hybrid_excitations_of_a_mesh_are_those_of_the_folded_supercell() {
    mesh_excitations(&dimer(Kind::Closed, "pbe0"), "closed", true);
}

#[test]
fn the_coupled_hybrid_excitations_of_a_mesh_are_those_of_the_folded_supercell() {
    mesh_excitations(&dimer(Kind::Closed, "pbe0"), "closed", false);
}

/// The Fock matrix of the supercell a mesh along x folds into, as the Bloch sum of the Fock
/// matrices of its points (interleaved real and imaginary parts, column-major):
/// `F[R mu, R' nu] = (1/N) sum_k e^{2 pi i f_k (R - R')} F_k[mu, nu]`.
fn unfolded(fock: &StateBlocks, kpoints: &[([f64; 3], f64)]) -> StateBlocks {
    let StateBlocks::F64(blocks) = fock else {
        panic!("a float64 state");
    };
    let count = kpoints.len();
    assert_eq!(blocks.len(), count, "every point of the mesh is solved");
    let m = (blocks[0].len() / 2).isqrt();
    let size = count * m;
    let mut big = vec![0.; 2 * size * size];
    for (block, (fraction, _)) in blocks.iter().zip(kpoints) {
        for column in 0..size {
            for row in 0..size {
                let apart = (row / m) as f64 - (column / m) as f64;
                let angle = 2. * std::f64::consts::PI * fraction[0] * apart;
                let (sin, cos) = angle.sin_cos();
                let at = 2 * (column % m * m + row % m);
                let (re, im) = (block[at], block[at + 1]);
                let to = 2 * (column * size + row);
                big[to] += (re * cos - im * sin) / count as f64;
                big[to + 1] += (re * sin + im * cos) / count as f64;
            }
        }
    }
    StateBlocks::F64(vec![big])
}

/// Three points along x, where `q` and `-q` differ, so the orbitals of the supercell are complex:
/// helium with two s functions, confined at 3 Bohr, in a 3 Bohr cube. The self-consistency of the
/// supercell starts from the Bloch sum of the mesh state, which is its fixed point when the two
/// routes agree: it has nothing left to iterate.
#[test]
fn the_hybrid_excitations_of_a_three_point_mesh_are_those_of_the_folded_supercell() {
    let case = Case {
        positions: vec![[1.5; 3]],
        cell: [3.0; 3],
        mesh: [3, 1, 1],
        ..dimer(Kind::Closed, "pbe0")
    };
    let of = |route: Route, guess: StateBlocks| {
        let mut problem = problem::<f64>(&case, route);
        // Two functions.
        problem.spec = spec("none")
            .replace("\"n_zeta\":1", "\"n_zeta\":2")
            .replace(
                "\"onset\":3.0,\"width\":1.5,\"wall_radius\":4.5",
                "\"onset\":1.9,\"width\":1.1,\"wall_radius\":3.0",
            );
        // This cell iterates (the dimer does not): the roots follow the orbitals to this.
        problem.options.tolerance = 1e-8;
        problem.options.guess = guess;
        let ctx = Context::new(Some(2), 2 << 30).unwrap();
        let request = Spectrum {
            tda: true,
            kernel: Kernel::Adiabatic,
            triplet: false,
            roots: 16,
            bands: 0,
            mesh_points: 0,
        };
        let started = Instant::now();
        let (output, response) = excitations::<f64>(&ctx, &problem, &request).unwrap();
        let roots: Vec<f64> = response.roots.iter().map(|r| r.energy).collect();
        println!(
            "{} iterations, {:.2} s",
            output.iterations,
            started.elapsed().as_secs_f64()
        );
        (roots, output)
    };
    let (mesh, state) = of(Route::Plain, StateBlocks::default());
    let start = unfolded(&state.fock, &state.kpoints);
    let (folded, supercell) = of(Route::Folded, start);
    assert!(
        supercell.iterations <= 3 && state.iterations > 5,
        "the unfolded state is the supercell's: {} iterations against {}",
        supercell.iterations,
        state.iterations
    );
    // The supercell holds the three cells.
    assert!((supercell.energy / 3. - state.energy).abs() < 1e-6);
    same_roots(&mesh, &folded, 1e-5);
}

/// A cell much smaller than the reach of the atoms' grids: the images that share each point are
/// all there, so the mesh and the explicit supercell integrate alike.
#[test]
fn a_small_cell_mesh_is_its_supercell() {
    let atom = Case {
        positions: vec![[1.4; 3]],
        cell: [2.8; 3],
        ..dimer(Kind::Closed, "pbe")
    };
    let pair = Case {
        positions: vec![[1.4; 3], [4.2, 1.4, 1.4]],
        cell: [5.6, 2.8, 2.8],
        mesh: [1, 1, 1],
        ..dimer(Kind::Closed, "pbe")
    };
    let mesh = run::<f64>(&atom, Route::Plain, false);
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut explicit = problem::<f64>(&pair, Route::Plain);
    // One atom per cell of `problem` is helium, two are hydrogens: the supercell is two heliums.
    explicit.numbers = vec![2, 2];
    let (supercell, _) = solve_with_forces::<f64>(&ctx, &explicit, false, false).unwrap();
    println!(
        "mesh {:.12}, supercell {:.12}",
        mesh.energy,
        supercell.energy / 2.
    );
    assert!((mesh.energy - supercell.energy / 2.).abs() < 1e-9);
}

/// Body-centred H2, whose second atom is away from the origin the images are listed about: every
/// image that shares a point is there for both atoms, so symmetry-equivalent directions have the
/// same shares and the run on the group is the run without it.
#[test]
fn an_off_origin_atom_shares_its_points_as_the_group_says() {
    let case = Case {
        positions: vec![[0.; 3], [2.5; 3]],
        cell: [5.; 3],
        mesh: [1, 1, 1],
        ..dimer(Kind::Closed, "pbe")
    };
    let plain = run::<f64>(&case, Route::Plain, false);
    let group = run::<f64>(&case, Route::Group, false);
    println!("plain {:.12}, group {:.12}", plain.energy, group.energy);
    assert!((plain.energy - group.energy).abs() < 1e-13);
}

/// A half-filled cell (one hydrogen atom): the bands of the mesh are filled over all its points,
/// as the supercell fills them, not point by point (which left a moment on every cell and 75 mHa
/// more energy).
#[test]
fn an_unsmeared_hybrid_mesh_fills_its_bands_as_its_supercell() {
    let case = Case {
        positions: vec![[1.8; 3]],
        cell: [3.6; 3],
        ..dimer(Kind::Magnetized, "pbe0")
    };
    let of = |route: Route| {
        let ctx = Context::new(Some(2), 2 << 30).unwrap();
        let mut problem = problem::<f64>(&case, route);
        problem.numbers = vec![1];
        solve_with_forces::<f64>(&ctx, &problem, false, false)
            .unwrap()
            .0
    };
    let mesh = of(Route::Plain);
    let folded = of(Route::Folded);
    println!("mesh {:.12}, folded {:.12}", mesh.energy, folded.energy);
    assert!((mesh.energy - folded.energy).abs() < 1e-8);
    assert!(mesh.magnetic_moment.abs() < 1e-6);
}

/// The closed-shell dimer in the scalar-relativistic basis, collinear or two-component.
fn scalar(kind: Kind) -> Problem {
    let mut problem = problem::<f64>(&dimer(kind, "pbe0"), Route::Plain);
    problem.spec = problem.spec.replace("\"none\"", "\"scalar\"");
    problem
}

#[test]
fn the_spinor_hybrid_excitations_of_a_mesh_hold_the_singlets_and_the_triplets() {
    let collinear = scalar(Kind::Closed);
    let (singlets, a) = roots(&collinear, true, false);
    let (triplets, b) = roots(&collinear, true, true);
    let (spinor, c) = roots(&scalar(Kind::Spinor), true, false);
    println!("times {a:.2} {b:.2} {c:.2} s");
    among(&singlets, &spinor, 1e-6);
    among(&triplets, &spinor, 1e-6);
    among(&spinor, &[singlets, triplets].concat(), 1e-6);
}

#[test]
fn the_spinor_meta_gga_excitations_of_a_mesh_hold_the_singlets_and_the_triplets() {
    let solved = |kind: Kind, triplet: bool| {
        let mut problem = scalar(kind);
        problem.options.functional = "r2scan".into();
        roots(&problem, true, triplet)
    };
    let (singlets, a) = solved(Kind::Closed, false);
    let (triplets, b) = solved(Kind::Closed, true);
    let (spinor, c) = solved(Kind::Spinor, false);
    println!("times {a:.2} {b:.2} {c:.2} s\n{singlets:?}\n{triplets:?}\n{spinor:?}");
    among(&singlets, &spinor, 1e-5);
    among(&triplets, &spinor, 1e-5);
    among(&spinor, &[singlets, triplets].concat(), 1e-5);
}

/// The singlet and triplet excitations of the collinear closed shell are, together, those of its
/// two-component state.
fn spinor_holds_both(set: impl Fn(Kind) -> Problem) {
    let (singlets, a) = roots(&set(Kind::Closed), true, false);
    let (triplets, b) = roots(&set(Kind::Closed), true, true);
    let (spinor, c) = roots(&set(Kind::Spinor), true, false);
    println!("times {a:.2} {b:.2} {c:.2} s\n{singlets:?}\n{triplets:?}\n{spinor:?}");
    among(&singlets, &spinor, 1e-5);
    among(&triplets, &spinor, 1e-5);
    among(&spinor, &[singlets, triplets].concat(), 1e-5);
}

#[test]
fn the_spinor_hubbard_excitations_of_a_mesh_hold_the_singlets_and_the_triplets() {
    spinor_holds_both(|kind| {
        let case = Case {
            hubbard: true,
            ..dimer(kind, "pbe")
        };
        let mut problem = problem::<f64>(&case, Route::Plain);
        problem.spec = problem.spec.replace("\"none\"", "\"scalar\"");
        problem
    });
}

#[test]
fn the_spinor_rvv10_excitations_of_a_mesh_hold_the_singlets_and_the_triplets() {
    spinor_holds_both(|kind| {
        // Each column of the kernel is a pair sum over the grid, whose points are those of
        // the atoms: one k-point, a short reach and a roomy cube (fewer points within reach)
        // keep it small.
        let case = Case {
            mesh: [1, 1, 1],
            positions: vec![[2.5, 2.5, 1.7], [2.5, 2.5, 3.3]],
            cell: [5.; 3],
            ..dimer(kind, "pbe")
        };
        let mut problem = problem::<f64>(&case, Route::Plain);
        problem.spec = problem.spec.replace("\"none\"", "\"scalar\"");
        problem.options.functional = "pbe+rvv10".into();
        problem.options.nonlocal_reach = 3.;
        problem
    });
}

fn current(problem: &Problem) -> (Vec<[f64; 3]>, f64) {
    let kick = Kick {
        direction: [0., 0., 1.],
        strength: 0.01,
        time_step: 0.1,
        steps: 2,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let started = Instant::now();
    let solved = real_time::<f64>(&ctx, problem, &kick);
    (solved.unwrap().1.current, started.elapsed().as_secs_f64())
}

/// Two routes to one current (per volume), relative to its size along the field.
fn same_current(a: &[[f64; 3]], b: &[[f64; 3]], label: &str) {
    let mut worst: f64 = 0.;
    for (x, y) in a.iter().zip(b) {
        for k in 0..3 {
            worst = worst.max((x[k] - y[k]).abs());
        }
    }
    let size = a.iter().fold(0., |m: f64, v| m.max(v[2].abs()));
    println!("{label}: current {size:.3e}, difference {worst:.2e}");
    assert!(size > 1e-6);
    assert!(worst < 1e-3 * size);
}

/// The propagation on the irreducible points of the little group of the field against the whole
/// mesh: the dimer along z keeps the group of the square under a kick along z, and a mirror under
/// one in the xz plane.
#[test]
fn the_real_time_of_the_irreducible_mesh_is_that_of_the_whole_mesh() {
    for (kind, direction) in [
        (Kind::Closed, [0., 0., 1.]),
        (Kind::Closed, [1., 0., 1.]),
        (Kind::Spinor, [0., 0., 1.]),
    ] {
        let case = Case {
            mesh: [3, 3, 1],
            ..dimer(kind, "pbe")
        };
        let kick = Kick {
            direction,
            strength: 0.01,
            time_step: 0.1,
            steps: 2,
        };
        let solve = |route: Route| {
            let ctx = Context::new(Some(2), 2 << 30).unwrap();
            let started = Instant::now();
            let solved = real_time::<f64>(&ctx, &problem::<f64>(&case, route), &kick).unwrap();
            (solved, started.elapsed().as_secs_f64())
        };
        let (group, a) = solve(Route::Group);
        let (plain, b) = solve(Route::Plain);
        let mut worst: f64 = 0.;
        for (x, y) in group.1.current.iter().zip(&plain.1.current) {
            for k in 0..3 {
                worst = worst.max((x[k] - y[k]).abs());
            }
        }
        let size = plain.1.current[2]
            .iter()
            .fold(0., |m: f64, v| m.max(v.abs()));
        println!(
            "irreducible {a:.2} s, whole {b:.2} s ({} operations): current {size:.3e}, difference {worst:.2e}",
            group.0.symmetry_operations
        );
        assert!(group.0.symmetry_operations > 1);
        assert!(size > 1e-6);
        assert!(worst < 1e-4 * size);
    }
}

#[test]
fn the_hybrid_real_time_of_a_mesh_is_that_of_the_folded_supercell() {
    let case = dimer(Kind::Closed, "pbe0");
    let (mesh, a) = current(&problem::<f64>(&case, Route::Plain));
    let (folded, b) = current(&problem::<f64>(&case, Route::Folded));
    println!("times {a:.2} {b:.2} s");
    same_current(&mesh, &folded, "closed, mesh and folded");
}

#[test]
fn the_spinor_hybrid_real_time_of_a_mesh_is_the_collinear_one() {
    let (collinear, a) = current(&scalar(Kind::Closed));
    let (spinor, b) = current(&scalar(Kind::Spinor));
    println!("times {a:.2} {b:.2} s");
    same_current(&collinear, &spinor, "collinear and spinor");
}
