//! The options of the request that are checked against each other: the integration method of a
//! density of states, and the files that keep the converged state of a crystal.
use mandacaru_engine::request::dos_integration;

#[test]
fn both_methods_are_accepted() {
    assert!(dos_integration("gaussian", false).is_ok());
    assert!(dos_integration("tetrahedron", false).is_ok());
    assert!(dos_integration("tetrahedron", true).is_ok());
}

#[test]
fn an_unknown_method_and_a_gaussian_irreducible_zone_are_refused() {
    let text = dos_integration("cubic", false).unwrap_err().to_string();
    assert_eq!(text, "integration must be 'gaussian' or 'tetrahedron'");
    let text = dos_integration("gaussian", true).unwrap_err().to_string();
    assert_eq!(text, "irreducible needs integration='tetrahedron'");
}

#[test]
fn a_state_is_saved_or_loaded_and_a_loaded_one_has_no_checkpoint() {
    use mandacaru_engine::request::state_files;
    assert!(state_files(true, false, true, true).is_ok());
    assert!(state_files(false, true, false, false).is_ok());
    let both = state_files(true, true, false, false)
        .unwrap_err()
        .to_string();
    assert!(both.contains("two directions of one file"));
    let resumed = state_files(false, true, false, true)
        .unwrap_err()
        .to_string();
    assert!(resumed.contains("cannot be combined with checkpoint or resume"));
}
