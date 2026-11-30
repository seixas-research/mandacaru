//! What `periodic::response::{forces, stress}` refuse, each with its cause: a dataset file whose
//! SHA-256 is not the one the snapshot was built from, a dataset that was not read from a file, a
//! dual projector basis, a state that did not converge, a hybrid or a spin-orbit crystal on a mesh
//! reduced by symmetry operations. Every refusal asserts the exception kind AND its cause text, and
//! the energy of the same snapshot stands. Needs `MANDACARU_PAW_PATH`.
use crate::periodic_gradient_crystals_support;
use crate::periodic_response_support;

use mandacaru_math::{Context, Error, Result};
use mandacaru_periodic::{response::forces, response::stress, scope, Crystal};
use periodic_gradient_crystals_support::{support, Data};
use periodic_response_support::{options_of, solve_snapshot, ForceCase};
use serde_json::Value;

fn refusal<T>(r: Result<T>) -> Error {
    match r {
        Err(e) => e,
        Ok(_) => panic!("expected a refusal"),
    }
}

/// The forces' and the stress' refusal of a crystal solved from `snapshot`: the same error kind and
/// message for both, the kind returned for the test to assert.
fn refused(snapshot: &Value, manifest: &Value) -> Error {
    let (crystal, result) = solve_snapshot(snapshot, manifest);
    assert!(result.converged);
    let (f, s) = (
        refusal(forces(&crystal, &result)),
        refusal(stress(&crystal, &result)),
    );
    assert_eq!(
        f.to_string(),
        s.to_string(),
        "forces and stress word it alike"
    );
    f
}

/// The control of the file/digest/basis refusals below: the snapshot they edit has forces and a
/// stress, so each edit alone is the cause.
#[test]
fn the_unedited_snapshot_has_forces_and_stress() {
    let c = ForceCase::load("lih");
    let (crystal, result) = solve_snapshot(&c.snapshot, &c.manifest);
    assert_eq!(forces(&crystal, &result).unwrap().len(), 2);
    assert!(stress(&crystal, &result).unwrap().volume > 0.);
}

#[test]
fn a_dataset_file_that_is_not_the_one_the_snapshot_was_built_from_is_refused() {
    let c = ForceCase::load("lih");
    let mut edited = c.snapshot.clone();
    edited["sites"]["datasets"][0]["content_sha256"] = "0".repeat(64).into();
    let error = refused(&edited, &c.manifest);
    assert!(matches!(error, Error::Invalid(_)), "{error:?}");
    let message = error.to_string();
    assert!(message.contains("SHA-256 differs"), "{message}");
    assert!(
        message.contains("is not the dataset file the snapshot was built from"),
        "{message}"
    );
}

#[test]
fn a_dataset_that_was_not_read_from_a_file_is_refused() {
    let c = ForceCase::load("lih");
    let mut edited = c.snapshot.clone();
    edited["sites"]["datasets"][0]["file"] = "".into();
    edited["sites"]["datasets"][0]["content_sha256"] = "".into();
    let error = refused(&edited, &c.manifest);
    assert!(matches!(error, Error::Unsupported(_)), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("was not recorded with a file path"),
        "{message}"
    );
}

#[test]
fn a_dual_projector_basis_is_refused() {
    let c = ForceCase::load("lih");
    let mut edited = c.snapshot.clone();
    edited["sites"]["projector_basis"] = "dual".into();
    let error = refused(&edited, &c.manifest);
    assert!(matches!(error, Error::Unsupported(_)), "{error:?}");
    let message = error.to_string();
    assert!(
        message.contains("differentiate the raw projector basis") && message.contains("\"dual\""),
        "{message}"
    );
}

#[test]
fn a_state_that_did_not_converge_is_refused() {
    let c = ForceCase::load("lih");
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let crystal = Crystal::from_json(&ctx, &c.snapshot.to_string()).unwrap();
    let mut options = options_of(&c.manifest["scf"]);
    options.max_iterations = 2;
    let result = crystal.solve(&options).unwrap();
    assert!(!result.converged, "two iterations must not converge");
    for error in [
        refusal(forces(&crystal, &result)),
        refusal(stress(&crystal, &result)),
    ] {
        assert!(matches!(error, Error::Unsupported(_)), "{error:?}");
        let message = error.to_string();
        assert!(
            message.contains("need a converged SCF") && message.contains("first order"),
            "{message}"
        );
    }
}

/// A hybrid with the symmetry table of a reduced mesh but no operations in its setup block (a
/// snapshot from another source): the derivative engines name the missing operations instead of
/// averaging a k-sum they cannot average (SH-5b: with the operations a collinear hybrid is reduced,
/// its states rotated to the stars).
#[test]
fn a_hybrid_with_a_symmetry_table_and_no_operations_is_refused() {
    let mut data = Data::load("lih_hse06");
    assert_eq!(data.crystal.points.len(), 1, "a Gamma-only mesh");
    scope::forces(&data.crystal).expect("the plain hybrid is differentiated");
    data.crystal.permutations =
        vec![
            mandacaru_periodic::node_map::NodeMap::identity(data.crystal.grid.index.shape())
                .unwrap(),
        ];
    let forces_cause = refusal(scope::forces(&data.crystal)).to_string();
    let stress_cause = refusal(scope::stress(&data.crystal)).to_string();
    for message in [&forces_cause, &stress_cause] {
        assert!(
            message.contains("a k mesh reduced by space-group symmetry")
                && message.contains("'setup' block"),
            "{message}"
        );
    }
}

/// A time-reversal-symmetric spinor crystal may list node permutations (SH-5a: it carries the charge
/// alone, a scalar under the spin rotation), a magnetic one may not, so the only magnetic spinor
/// crystal the derivative engines can meet on a reduced mesh carries a moment symmetrization that
/// is not the identity (a hand-edited snapshot); it is refused with the cause.
#[test]
fn a_magnetic_spin_orbit_crystal_on_a_reduced_mesh_is_refused() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut spec = support::silicon();
    spec.library = "lda-fr";
    spec.spinor = true;
    spec.reduce = false;
    let mut spinor = spec.crystal(&ctx);
    let crystal = &mut spinor;
    scope::forces(crystal).expect("the spinor crystal on a whole mesh is differentiated");
    scope::stress(crystal).expect("and so is its stress");
    crystal.time_reversal = false;
    crystal.qsym.as_mut_slice()[1] = num_complex::Complex64::new(0.5, 0.);
    let forces_cause = refusal(scope::forces(crystal)).to_string();
    let stress_cause = refusal(scope::stress(crystal)).to_string();
    for message in [&forces_cause, &stress_cause] {
        assert!(
            message.contains("a spin-orbit crystal on a k mesh reduced by space-group symmetry")
                && message.contains("spin rotation")
                && message.contains("symmetry=False"),
            "{message}"
        );
    }
}

#[test]
fn a_snapshot_that_pins_its_datasets_by_file_bytes_is_refused_with_the_remedy() {
    // A crystal saved before datasets were pinned by their content carries `sha256` (the file's
    // bytes) where a snapshot now has `content_sha256`. Its energy needs no dataset file and
    // stands; what reads the files again (forces, stress, hybrid spheres) refuses it, saying how
    // to get a crystal that works.
    let c = ForceCase::load("lih");
    let mut edited = c.snapshot.clone();
    for entry in edited["sites"]["datasets"].as_array_mut().unwrap() {
        let digest = entry
            .as_object_mut()
            .unwrap()
            .remove("content_sha256")
            .unwrap();
        entry["sha256"] = digest;
    }
    let message = refused(&edited, &c.manifest).to_string();
    assert!(message.contains("save it again"), "{message}");
    assert!(message.contains("content_sha256"), "{message}");
}
