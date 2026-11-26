//! A downfolded spin-orbit fragment as a quantum problem: the H 1s + Cl 3p spinors of an HCl cell on
//! the `lda-fr` PAW set (8 spinors, 6 electrons, 8 qubits, 28 determinants), taken in the natural
//! spinors the way `Wannier.as_quantum_problem()` takes them, handed over as an operator (the route
//! of a supplied Hamiltonian) and solved by ADAPT-VQE. The oracle is the exact diagonalization of the
//! same qubit Hamiltonian in the total-number sector. Needs `MANDACARU_PAW_PATH`.
mod setup_shells_support;
mod wannier_downfold_support;

use mandacaru_algebra::Encoding;
use mandacaru_math::{linalg::eigen, C64};
use mandacaru_molecular::transform::Model;
use mandacaru_quantum::{optimizer, QuantumProblem, SolveOptions, Space};
use nalgebra::DMatrix;
use wannier_downfold_support::{hcl_spinor, request};

#[test]
fn a_downfolded_spin_orbit_fragment_reaches_its_exact_ground_state_through_the_supplied_route() {
    let (ctx, hcl) = hcl_spinor([2, 1, 1]);
    let fragment = hcl
        .downfold(&mandacaru_periodic::wannier::downfold::Request {
            num_particles: Some([3, 3]),
            ..request(None)
        })
        .unwrap()
        .problem;
    assert!(fragment.spinor && fragment.n == 8);
    let n = fragment.n;
    // the reference determinant fills slots 0..3 and 4..7: those must hold the six most occupied
    // natural spinors, which the slot order of a spinor fragment guarantees
    let occupations = &fragment.occupations[0];
    for (slot, occupation) in occupations.iter().enumerate() {
        let reference = slot < 3 || (4..7).contains(&slot);
        assert!(
            if reference {
                *occupation > 0.9
            } else {
                *occupation < 0.1
            },
            "slot {slot} holds {occupation}"
        );
    }
    let mut one = ctx.allocate::<C64>(n * n).unwrap();
    for p in 0..n {
        for q in 0..n {
            one.as_mut_slice()[p * n + q] = fragment.natural.one_body[0][(p, q)];
        }
    }
    let mut two = ctx.allocate::<C64>(n * n * n * n).unwrap();
    two.as_mut_slice()
        .copy_from_slice(&fragment.natural.two_body[0]);
    let model = Model::new(&ctx, n / 2, [3, 3], one, two, 0., true).unwrap();
    let operator = model.operator(&ctx, "jordan_wigner").unwrap();
    assert!(
        QuantumProblem::spin_mixed(
            &ctx,
            &Encoding::new("jordan_wigner", n, [3, 3]).unwrap(),
            &operator
        )
        .unwrap(),
        "the spin-orbit term of Cl mixes the spinors"
    );
    let problem = QuantumProblem::from_operator_in(
        &ctx,
        Encoding::new("jordan_wigner", n, [3, 3]).unwrap(),
        operator,
        Space::Sector,
        true,
        true,
    )
    .unwrap();
    assert!(problem.total_number);
    let dimension = problem.basis.as_ref().unwrap().len();
    assert_eq!(dimension, 28, "C(8, 6) determinants");
    let dense = problem.dense.as_ref().unwrap();
    let (levels, _) = eigen(DMatrix::from_row_slice(
        dimension,
        dimension,
        dense.as_slice(),
    ))
    .unwrap();
    let exact = levels.iter().copied().fold(f64::INFINITY, f64::min);
    let reference = problem
        .hamiltonian
        .expectation_at(problem.register_reference())
        .re;
    let options = SolveOptions {
        adapt: true,
        max_growth: 80,
        gradient_tolerance: Some(1e-8),
        optimizer: optimizer::Options {
            tolerance: Some(1e-11),
            ..Default::default()
        },
        ..Default::default()
    };
    let energy = problem.solve(&options, None).unwrap().energy;
    println!(
        "HCl spinor fragment: exact {exact:.12} Ha, reference determinant {reference:.9} Ha, ADAPT {energy:.12} Ha, miss {:.2e}",
        energy - exact
    );
    assert!(
        reference > exact + 1e-6,
        "the reference is not the ground state"
    );
    assert!(energy - exact > -1e-9 && energy - exact < 1e-6);
}
