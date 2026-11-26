//! CF-7 / AS-11 at the library entry: `periodic::response::{forces, stress}` build the Rust setup
//! from the crystal's own `setup` block and `sites` block, with no sidecar (the force gates
//! against reconverged finite differences are `periodic_gradient_xc.rs`). A snapshot without the
//! block raises naming it; a block that disagrees with the snapshot is refused. Needs
//! `MANDACARU_PAW_PATH`.
mod periodic_gradient_crystals_support;
mod periodic_response_support;

use mandacaru_periodic::{response::forces, response::stress};
use periodic_response_support::{solve_snapshot, ForceCase};
use serde_json::Value;

#[test]
fn a_crystal_with_its_setup_block_has_forces_and_stress_through_the_library() {
    let c = ForceCase::load("lih");
    let (crystal, result) = solve_snapshot(&c.snapshot, &c.manifest);
    let f = forces(&crystal, &result).unwrap();
    assert_eq!(f.len(), 2);
    assert!(f.iter().flatten().all(|x| x.is_finite()));
    assert!(stress(&crystal, &result).unwrap().volume > 0.);
}

#[test]
fn a_snapshot_without_the_setup_block_raises_naming_it() {
    let c = ForceCase::load("lih");
    let mut old = c.snapshot.clone();
    old.as_object_mut().unwrap().remove("setup");
    let (crystal, result) = solve_snapshot(&old, &c.manifest);
    assert!(result.converged);
    for message in [
        forces(&crystal, &result).unwrap_err().to_string(),
        stress(&crystal, &result).unwrap_err().to_string(),
    ] {
        assert!(message.contains("'setup' block"), "{message}");
    }
}

/// A block the snapshot contradicts does not stop the energy: the crystal loads, solves, and the
/// force and the stress raise with the cause.
#[test]
fn an_inconsistent_block_is_refused_at_force_time_and_the_energy_stands() {
    let c = ForceCase::load("lih");
    let (crystal, result) = solve_snapshot(&c.snapshot, &c.manifest);
    forces(&crystal, &result).expect("the snapshot's own block is consistent");
    let refused = |edit: &dyn Fn(&mut Value)| -> String {
        let mut snapshot = c.snapshot.clone();
        edit(&mut snapshot["setup"]);
        let (crystal, result) = solve_snapshot(&snapshot, &c.manifest);
        assert!(result.converged);
        let message = forces(&crystal, &result).unwrap_err().to_string();
        assert_eq!(message, stress(&crystal, &result).unwrap_err().to_string());
        message
    };
    // One basis function too few, a table index past the list, a projector list of the wrong
    // size, a negative ion width and another version each raise naming the block.
    assert!(refused(&|b| {
        b["functions"]["atom"].as_array_mut().unwrap().pop();
    })
    .contains("basis functions"));
    assert!(refused(&|b| b["functions"]["table"][0] = 99.into()).contains("table"));
    assert!(refused(&|b| {
        b["projectors"].as_array_mut().unwrap().pop();
    })
    .contains("projectors"));
    assert!(refused(&|b| b["sigma_bohr"] = (-1.).into()).contains("ion width"));
    // Every angular momentum and index is bounded before a shell or a shape reads it.
    assert!(refused(&|b| b["tables"][0]["l"] = 9.into()).contains("l <= 8"));
    assert!(refused(&|b| b["projectors"][0] = serde_json::json!([0, 9, 0, 0])).contains("l <= 8"));
    assert!(
        refused(&|b| b["projectors"][0] = serde_json::json!([99, 0, 0, 0])).contains("outside the")
    );
    assert!(refused(&|b| {
        b["tables"][0]["values"].as_array_mut().unwrap().pop();
    })
    .contains("matching, strictly increasing"));
    assert!(refused(&|b| b["version"] = 2.into()).contains("version 1"));
    // A basis the setup could not describe says why.
    let message = refused(
        &|b| *b = serde_json::json!({"version": 1, "unavailable": "the basis function Gaussian has no radial table"}),
    );
    assert!(
        message.contains("Gaussian has no radial table"),
        "{message}"
    );
}

#[test]
fn a_wrong_projector_list_is_refused_at_force_time() {
    let c = ForceCase::load("lih");
    let mut snapshot = c.snapshot.clone();
    // Swap the radial indices of the first two projectors: the datasets give another order.
    let list = snapshot["setup"]["projectors"].as_array_mut().unwrap();
    let (a, b) = (list[0].clone(), list[1].clone());
    list[0] = b;
    list[1] = a;
    let (crystal, result) = solve_snapshot(&snapshot, &c.manifest);
    let message = forces(&crystal, &result).unwrap_err().to_string();
    assert!(message.contains("projector list"), "{message}");
}
