//! CF-6: the force and the stress on a k mesh reduced by the cell's space group equal those of
//! the whole mesh. The pairs of crystals are built by the setup in the test: the same crystal on
//! the whole mesh and on the irreducible one, each carrying its `setup` block (the reduced one
//! lists the kept operations). Controls: the unaveraged reduced-mesh k-sum (the symmetrizer is
//! not vacuous), a wrong atom map, and a snapshot that lists no operations (raises). Needs
//! `MANDACARU_PAW_PATH`.
//!
//! The tests that run the engines of a whole and a reduced mesh are `#[ignore]`d with their
//! time; run each alone: `MANDACARU_PAW_PATH=... cargo test --profile release-test -p
//! mandacaru-core --test periodic_response_symmetry -- --ignored --exact NAME`.
mod periodic_gradient_crystals_support;
mod periodic_response_support;

use mandacaru_math::{units::BOHR_TO_ANGSTROM, units::HARTREE_TO_EV};
use mandacaru_periodic::{response::forces, response::stress};
use periodic_response_support::{scf_options, solve_snapshot, worst, Pair};

/// The crystal force gate of the plan, 1e-5 eV/Angstrom, in Hartree/Bohr.
const PLAN_GATE: f64 = 1e-5 / 51.4220674763;

/// The plan's stress gate on `g_ab` (Hartree), 3e-6 eV/A^3 of the diagonal and 5e-8 of a shear.
fn stress_gate(a: usize, b: usize, volume: f64) -> f64 {
    let sigma = if a == b { 3e-6 } else { 5e-8 };
    sigma * BOHR_TO_ANGSTROM.powi(3) / HARTREE_TO_EV * volume
}

fn worst_force(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    worst(
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| (0..3).map(move |i| (x[i] - y[i]).abs())),
    )
}

/// The worst entry of `g(reduced) - g(full)` in units of its gate.
fn worst_stress(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3], volume: f64) -> f64 {
    worst(
        (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| (a[i][j] - b[i][j]).abs() / stress_gate(i, j, volume)),
    )
}

/// The cause a force raises with, for a reduced-mesh snapshot whose `setup` block `edit` changed.
fn refused_cause(edit: &dyn Fn(&mut serde_json::Value)) -> String {
    let mut reduced = Pair::reduced("si111");
    edit(&mut reduced);
    // The energy stands: the crystal loads and solves whatever its block says.
    let manifest = serde_json::json!({"scf": scf_options()});
    let (crystal, result) = solve_snapshot(&reduced, &manifest);
    assert!(result.converged);
    let message = forces(&crystal, &result).unwrap_err().to_string();
    assert!(stress(&crystal, &result).is_err());
    message
}

#[test]
fn a_reduced_mesh_without_its_operations_raises_with_the_cause() {
    // The block lists none although the snapshot symmetrizes with six: refused naming the operations.
    let listed_none = refused_cause(&|s| s["setup"]["operations"] = serde_json::Value::Null);
    assert!(
        listed_none.contains("space-group operations"),
        "{listed_none}"
    );
    // An old snapshot (no setup block at all).
    let old = refused_cause(&|s| {
        s.as_object_mut().unwrap().remove("setup");
    });
    assert!(old.contains("space-group symmetry"), "{old}");
}

#[test]
fn operations_that_do_not_reproduce_the_node_permutations_are_refused() {
    // A translation the grid cannot carry: the node permutation no longer matches.
    let message = refused_cause(&|s| {
        s["setup"]["operations"]["translations"][1] = serde_json::json!([0.5, 0.0, 0.0])
    });
    assert!(message.contains("operation 1"), "{message}");
}

/// The folds do not swallow a NaN: a miss that is not a number fails every gate that follows
/// (`f64::max` would have returned the other operand and passed).
#[test]
fn a_miss_that_is_not_a_number_is_the_worst_one() {
    let a = [[0.; 3], [0.; 3]];
    let mut b = a;
    b[1][2] = f64::NAN;
    assert!(worst_force(&a, &b).is_nan());
    assert!(!(worst_force(&a, &b) < PLAN_GATE));
    let g = [[0.; 3]; 3];
    let mut h = g;
    h[2][0] = f64::NAN;
    assert!(worst_stress(&g, &h, 100.).is_nan());
    assert!(!(worst_stress(&g, &h, 100.) < 1.));
    // The wrong variant (`f64::max`) passes the same input: the control bites.
    let swallowed = [0.0f64, f64::NAN, 0.0]
        .iter()
        .fold(0., |m: f64, x| m.max(*x));
    assert!(swallowed < PLAN_GATE);
}
