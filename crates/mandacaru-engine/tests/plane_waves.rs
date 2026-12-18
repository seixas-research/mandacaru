//! The plane-wave basis option: what it refuses by name, the family and the cell it solves.

use mandacaru_engine::plane_waves::{cluster, family, refusals, Options};
use mandacaru_engine::RequestError;

fn plain() -> Options<'static> {
    Options {
        method: "dft",
        xc: "pbe",
        vdw: None,
        solvent: false,
        electric_field: false,
        charged: false,
        eigensolver: None,
        given: Vec::new(),
        scf_keys: vec!["mixing", "history"],
    }
}

fn message(error: RequestError) -> String {
    error.to_string()
}

#[test]
fn a_plain_kohn_sham_request_is_built() {
    assert!(refusals(&plain()).is_ok());
    let rvv10 = Options {
        vdw: Some("rvv10"),
        eigensolver: Some("RMM_DIIS"),
        ..plain()
    };
    assert!(refusals(&rvv10).is_ok());
}

#[test]
fn every_option_the_route_does_not_build_is_named_together() {
    let options = Options {
        method: "rhf",
        xc: "b3lyp",
        vdw: Some("ts"),
        solvent: true,
        charged: true,
        eigensolver: Some("direct"),
        given: vec!["checkpoint", "mapping"],
        scf_keys: vec!["mixing", "level_shift"],
        ..plain()
    };
    let text = message(refusals(&options).unwrap_err());
    for named in [
        "the plane-wave basis is not built for method='rhf'",
        "xc='b3lyp'",
        "; vdw; solvent; n_electrons and charge; ",
        "eigensolver='direct'",
        "; checkpoint; mapping; ",
        "periodic_scf_options ['level_shift']",
    ] {
        assert!(text.contains(named), "{named} is missing from {text}");
    }
}

#[test]
fn the_family_is_one_the_route_reads() {
    assert_eq!(
        family(Some("upaw-lcao"), "'UPAW-LCAO'").unwrap(),
        "upaw-lcao"
    );
    let text = message(family(Some("sto-3g"), "'sto'").unwrap_err());
    assert!(
        text.ends_with("paw-lcao or upaw-lcao, not family='sto'"),
        "{text}"
    );
    assert!(family(None, "'none'").is_err());
}

#[test]
fn a_cell_is_a_crystal_or_a_molecule_in_a_box() {
    assert!(!cluster(Some(([true; 3], true))).unwrap());
    assert!(cluster(Some(([false; 3], true))).unwrap());
    for refused in [
        None,
        Some(([true, true, false], true)),
        Some(([false; 3], false)),
    ] {
        assert!(matches!(
            cluster(refused),
            Err(RequestError::Engine(mandacaru_math::Error::Unsupported(_)))
        ));
    }
}
