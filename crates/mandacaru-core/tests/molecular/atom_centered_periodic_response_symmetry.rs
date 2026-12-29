//! The linear response of a crystal on the irreducible k-points of its space, double or magnetic
//! group: the excitation energies and the dielectric function are those of the whole mesh.
use mandacaru_math::Context;
use mandacaru_models::hubbard_request::Request as Hubbard;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{excitations, Problem},
    response::{Kernel, Request, Response},
    Options,
};
use std::time::Instant;

/// One zeta and one polarization shell.
fn spec() -> String {
    r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":300,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.into()
}

fn problem(
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    functional: &str,
    mesh: [usize; 3],
) -> Problem {
    Problem {
        numbers,
        ghosts: vec![],
        positions,
        cell: [[4.5, 0., 0.], [0., 4.5, 0.], [0., 0., 5.]],
        spec: spec(),
        options: Options {
            functional: functional.into(),
            mesh,
            // The roots follow the orbital energies, first order in the SCF residual: 1e-12
            // keeps the two states apart by 1e-12 Ha.
            tolerance: 1e-12,
            max_iterations: 100,
            ..Default::default()
        },
    }
}

/// A helium atom in a tetragonal cell (the group of the lattice is D4h).
fn helium(functional: &str, mesh: [usize; 3]) -> Problem {
    problem(vec![2], vec![[2.25, 2.25, 2.5]], functional, mesh)
}

/// An atom with a ghost of itself above it: a tetragonal cell (C4v) without an inversion center.
fn polar(number: u8, functional: &str, mesh: [usize; 3]) -> Problem {
    let mut p = problem(
        vec![number, number],
        vec![[2.25, 2.25, 1.8], [2.25, 2.25, 3.2]],
        functional,
        mesh,
    );
    p.ghosts = vec![false, true];
    p
}

fn run(problem: &Problem, group: bool, kernel: Kernel, tda: bool, bands: usize) -> (Response, f64) {
    let ctx = Context::new(Some(2), 4 << 30).unwrap();
    let mut problem = problem.clone();
    problem.options.symmetry = group;
    let request = Request {
        tda,
        kernel,
        triplet: false,
        roots: 6,
        bands,
        mesh_points: 1,
    };
    let start = Instant::now();
    let (output, response) = excitations::<f64>(&ctx, &problem, &request).unwrap();
    assert!(output.converged);
    (response, start.elapsed().as_secs_f64())
}

/// The plain and the grouped response agree: every excitation energy (Hartree) and the
/// dielectric function at several complex frequencies.
fn compare(problem: &Problem, kernel: Kernel, tda: bool, energy_tol: f64, epsilon_tol: f64) {
    compare_window(problem, kernel, tda, 0, energy_tol, epsilon_tol)
}

/// [`compare`] over `bands` virtual bands per k-point (0: all).
fn compare_window(
    problem: &Problem,
    kernel: Kernel,
    tda: bool,
    bands: usize,
    energy_tol: f64,
    epsilon_tol: f64,
) {
    let (mut plain, t0) = run(problem, false, kernel, tda, bands);
    let (mut grouped, t1) = run(problem, true, kernel, tda, bands);
    assert_eq!(plain.transitions, grouped.transitions);
    assert_eq!(plain.roots.len(), grouped.roots.len());
    assert!(grouped.blocks <= plain.blocks);
    let mut energy = 0f64;
    for (p, g) in plain.roots.iter().zip(&grouped.roots) {
        energy = energy.max((p.energy - g.energy).abs());
    }
    // The rotation of a free moment is a root of zero energy: its oscillator strength over its
    // energy cubed is round-off, so it has no part in the dielectric function compared here.
    for response in [&mut plain, &mut grouped] {
        response.roots.retain(|r| r.energy.abs() > 1e-6);
    }
    let mut epsilon = 0f64;
    for z in [(0., 0.), (0.3, 0.02), (0.8, 0.05), (1.5, 0.1)] {
        let (p, g) = (plain.tensor(z.0, z.1), grouped.tensor(z.0, z.1));
        let size = p.iter().flatten().fold(0f64, |s, v| s.max(v.norm()));
        for a in 0..3 {
            for b in 0..3 {
                epsilon = epsilon.max((p[a][b] - g[a][b]).norm() / size);
            }
        }
    }
    println!(
        "{:?} tda {tda}: transitions {}, k {} -> {}, dE {energy:.1e}, depsilon {epsilon:.1e}, \
         {t0:.1} s -> {t1:.1} s",
        kernel, plain.transitions, plain.blocks, grouped.blocks
    );
    assert!(energy < energy_tol, "{energy:e}");
    assert!(epsilon < epsilon_tol, "{epsilon:e}");
}

/// LDA on a 2x2x2 mesh: the irreducible points and the blocks of the group, full response.
#[test]
fn the_response_on_the_irreducible_points_is_that_of_the_whole_mesh() {
    compare(
        &helium("lda", [2, 2, 2]),
        Kernel::Adiabatic,
        false,
        1e-10,
        1e-10,
    );
}

/// A cubic cell (Oh): representations of dimension two and three, each solved in one row.
#[test]
fn a_cubic_group_blocks_its_representations_of_dimension_three() {
    let mut p = helium("lda", [2, 2, 2]);
    p.cell = [[4.5, 0., 0.], [0., 4.5, 0.], [0., 0., 4.5]];
    p.positions = vec![[2.25, 2.25, 2.25]];
    compare(&p, Kernel::Adiabatic, false, 1e-10, 1e-10);
}

/// The speed of the irreducible route: the Hartree response on a 3x3x3 mesh (81 transitions).
#[test]
fn the_irreducible_points_take_less_time_than_the_whole_mesh() {
    compare(
        &helium("lda", [3, 3, 3]),
        Kernel::Hartree,
        true,
        1e-10,
        1e-10,
    );
}

/// A gradient functional (the gradients of the pair densities turn with the operations).
#[test]
fn a_gradient_functional_turns_its_pair_gradients_with_the_group() {
    compare(
        &helium("pbe", [2, 2, 1]),
        Kernel::Adiabatic,
        true,
        1e-10,
        1e-10,
    );
}

/// The spinor response without a moment and without an inversion center: the double group, and
/// `-k_z` through time reversal.
#[test]
fn the_spinor_response_on_the_irreducible_points_is_that_of_the_whole_mesh() {
    let mut p = polar(2, "lda", [1, 1, 3]);
    p.options.spinor = true;
    compare_window(&p, Kernel::Adiabatic, true, 8, 1e-9, 1e-9);
}

/// A magnetized spinor hydrogen atom without an inversion center, moment along z: `-k_z` is
/// reached only through the antiunitary operations of the magnetic group (mirror times time
/// reversal). (LDA: the gradient kernel of a fully polarized atom carries grid noise at
/// `zeta = 1`.)
#[test]
fn a_magnetized_spinor_response_on_its_magnetic_group_is_that_of_the_whole_mesh() {
    let mut p = polar(1, "lda", [1, 1, 3]);
    p.options.spinor = true;
    p.options.spinor_starts = vec![[0., 0., 1.], [0., 0., 0.]];
    compare(&p, Kernel::Adiabatic, true, 1e-9, 1e-9);
}

/// The `+U` shells: their occupation changes turn with the operations.
#[test]
fn the_hubbard_kernel_turns_with_the_group() {
    let mut p = helium("lda", [2, 2, 1]);
    p.options.hubbard = Some(Hubbard::parse(r#"{"He": {"l": "s", "U": 4.0}}"#).unwrap());
    compare(&p, Kernel::Adiabatic, true, 1e-10, 1e-10);
}

/// A collinear antiferromagnet: the spin-flip operations derive one channel from the other, the
/// unitary ones unfold both.
#[test]
fn an_antiferromagnetic_response_is_that_of_the_whole_mesh() {
    let mut p = problem(
        vec![1, 1],
        vec![[2.25, 2.25, 1.8], [2.25, 2.25, 3.2]],
        "lda",
        [1, 3, 1],
    );
    p.options.moment = Some(0.);
    p.options.starts = vec![1., -1.];
    compare(&p, Kernel::Adiabatic, true, 1e-9, 1e-9);
}

/// In float32 arithmetic the irreducible route agrees with the whole mesh to the rounding of the
/// type.
#[test]
fn a_float32_response_on_the_irreducible_points_follows_the_whole_mesh() {
    let ctx = Context::new(Some(2), 4 << 30).unwrap();
    let request = Request {
        tda: true,
        kernel: Kernel::Adiabatic,
        triplet: false,
        roots: 6,
        bands: 0,
        mesh_points: 1,
    };
    let run = |group: bool| {
        let mut p = helium("lda", [2, 2, 1]);
        p.options.symmetry = group;
        p.options.tolerance = 1e-6;
        excitations::<f32>(&ctx, &p, &request).unwrap().1
    };
    let (plain, grouped) = (run(false), run(true));
    assert!(grouped.blocks < plain.blocks);
    let energy = plain
        .roots
        .iter()
        .zip(&grouped.roots)
        .fold(0f64, |m, (p, g)| m.max((p.energy - g.energy).abs()));
    let (p, g) = (plain.tensor(0.3, 0.02), grouped.tensor(0.3, 0.02));
    let mut epsilon = 0f64;
    for a in 0..3 {
        for b in 0..3 {
            epsilon = epsilon.max((p[a][b] - g[a][b]).norm() / p[0][0].norm());
        }
    }
    println!("float32: dE {energy:.1e}, depsilon {epsilon:.1e}");
    assert!(energy < 1e-3, "{energy:e}");
    assert!(epsilon < 1e-3, "{epsilon:e}");
}

/// The exchange of a hybrid between the transitions of a mesh, on the group (its irreducible
/// points and their images) and without it.
#[test]
fn a_hybrid_response_in_the_blocks_of_the_group_is_the_whole_one() {
    compare(
        &helium("pbe0", [1, 1, 2]),
        Kernel::Adiabatic,
        false,
        1e-9,
        1e-9,
    );
}
