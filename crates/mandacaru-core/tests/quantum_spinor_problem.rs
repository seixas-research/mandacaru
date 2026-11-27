//! The problem of a spinor (generalized-orbital) model: its spin slots are not spins, so only the
//! total electron count is conserved, only the spin-orbit pool (and the individual Pauli one) is
//! allowed, and a subspace calculation takes its determinant references from the total-number
//! sector on the generalized spin-orbit pool. A collinear problem keeps all of its behavior.

use mandacaru_algebra::{Encoding, Operator};
use mandacaru_math::{Context, Error, C64};
use mandacaru_quantum::{QuantumProblem, Space};

fn context() -> Context {
    Context::new(Some(1), 64 << 20).unwrap()
}

/// Four qubits (two spatial orbitals, one electron per slot set): a spin-mixing hopping between
/// the first alpha and the first beta slot, which conserves the total electron count only.
fn spin_mixing(ctx: &Context) -> Operator {
    let terms = [
        ("ZIII", 0.3, 0.),
        ("IIZI", 0.1, 0.),
        ("XIXI", 0.2, 0.),
        ("YIYI", 0.2, 0.),
    ];
    Operator::new(
        ctx,
        4,
        &terms
            .iter()
            .map(|(label, re, im)| (label.to_string(), C64::new(*re, *im)))
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

fn encoding() -> Encoding {
    Encoding::new("jordan_wigner", 4, [1, 1]).unwrap()
}

fn refusal(error: Error) -> String {
    match error {
        Error::Unsupported(message) => message,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

#[test]
fn a_spinor_problem_conserves_the_total_number_and_takes_the_spin_orbit_pools() {
    let ctx = context();
    let mut problem = QuantumProblem::spinor_in(
        &ctx,
        encoding(),
        spin_mixing(&ctx),
        Space::Sector,
        false,
        true,
    )
    .unwrap();
    assert!(problem.total_number);
    assert_eq!(problem.pool_name, "spin-orbit");
    for name in ["fermionic", "qeb", "ceo", "ceo-ovp"] {
        let message = refusal(problem.use_pool(name, true).unwrap_err());
        assert!(
            message.contains(name) && message.contains("spin-orbit"),
            "{message}"
        );
    }
    problem.use_pool("spin-orbit", true).unwrap();
    problem.use_pool("spin-orbit-generalized", true).unwrap();
    let mut register = QuantumProblem::spinor_in(
        &ctx,
        encoding(),
        spin_mixing(&ctx),
        Space::Register,
        false,
        true,
    )
    .unwrap();
    register.use_pool("qubit", true).unwrap();
    assert_eq!(register.pool_name, "qubit");
}

#[test]
fn a_collinear_problem_keeps_both_counts_and_every_pool() {
    let ctx = context();
    let mut problem = QuantumProblem::new_in(
        &ctx,
        encoding(),
        spin_mixing(&ctx),
        Space::Register,
        false,
        true,
    )
    .unwrap();
    assert!(!problem.total_number);
    for name in ["fermionic", "qeb", "ceo", "ceo-ovp"] {
        problem.use_pool(name, true).unwrap();
    }
}

/// The references of a spinor subspace calculation are determinants of the total-number sector
/// (all six of two electrons in four slots, not the one of the per-spin split); the pool of the
/// first reference's excitations is refused by name for a subspace, the generalized one is taken.
/// (`quantum_spinor_files` runs the subspace to the exact levels of a generic spinor model.)
#[test]
fn a_spinor_subspace_takes_total_number_references_and_the_generalized_pool() {
    let ctx = context();
    let mut spinor = QuantumProblem::spinor_in(
        &ctx,
        encoding(),
        spin_mixing(&ctx),
        Space::Sector,
        false,
        true,
    )
    .unwrap();
    let message = refusal(spinor.subspace_ref_rows(2).unwrap_err());
    assert!(message.contains("spin-orbit-generalized"), "{message}");
    spinor.use_pool("spin-orbit-generalized", true).unwrap();
    let rows = spinor.subspace_ref_rows(6).unwrap();
    let mut distinct = rows.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 6, "{rows:?}");
    let collinear = QuantumProblem::new_in(
        &ctx,
        encoding(),
        Operator::new(&ctx, 4, &[("ZIII".to_string(), C64::new(0.3, 0.))]).unwrap(),
        Space::Sector,
        false,
        true,
    )
    .unwrap();
    assert_eq!(collinear.subspace_ref_rows(2).unwrap().len(), 2);
}
