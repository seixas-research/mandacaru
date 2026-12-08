//! A calculation on the ranks of a launch (`ranks`): what the launcher says, which runs have a
//! distributed route, and what a refusal names. Plain values only: no MPI and no calculation.

use mandacaru_engine::methods;
use mandacaru_engine::ranks::{
    refuse_unrouted, refuse_unrouted_derivatives, refuse_unserved_launch, Launch, RankRoute,
};
use mandacaru_engine::session::lifecycle::RunRoute;
use std::collections::HashMap;

fn launch(pairs: &[(&str, &str)]) -> Launch {
    let environment: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    Launch::read(|name| environment.get(name).cloned())
}

fn run(method: &str, route: RunRoute, ranks: usize, shots: f64) -> RankRoute<'static> {
    let capability = methods::resolve(method).expect("a known method");
    RankRoute {
        ranks,
        route,
        method: capability.name,
        solver: capability.solver,
        quantum: capability.quantum,
        objective: capability.objective,
        kpts_workers: 1,
        bands_workers: 1,
        shots,
    }
}

fn message(result: Result<(), mandacaru_engine::RequestError>) -> String {
    result.expect_err("a refusal").to_string()
}

#[test]
fn the_launcher_environment_is_read_at_the_call() {
    assert_eq!(launch(&[]), Launch::default());
    let open = launch(&[("OMPI_COMM_WORLD_SIZE", "4")]);
    assert_eq!(open.size, Some(4));
    assert!(open.is_group());
    let pmi = launch(&[("PMI_SIZE", " 2 ")]);
    assert_eq!(pmi.size, Some(2));
    // A launch of one rank is not a group, and neither is text that is not a number.
    assert!(!launch(&[("OMPI_COMM_WORLD_SIZE", "1")]).is_group());
    assert!(!launch(&[("OMPI_COMM_WORLD_SIZE", "many")]).is_group());
}

#[test]
fn a_pmix_rank_without_a_size_proves_a_group_only_above_zero() {
    let first = launch(&[("PMIX_RANK", "0")]);
    assert_eq!((first.size, first.rank), (None, Some(0)));
    assert!(!first.is_group());
    assert!(launch(&[("PMIX_RANK", "3")]).is_group());
}

#[test]
fn a_build_without_the_backend_refuses_a_group_by_naming_the_rebuild() {
    assert!(refuse_unserved_launch(&Launch::default()).is_ok());
    assert!(refuse_unserved_launch(&launch(&[("OMPI_COMM_WORLD_SIZE", "1")])).is_ok());
    let text = refuse_unserved_launch(&launch(&[("OMPI_COMM_WORLD_SIZE", "2")]))
        .expect_err("two ranks")
        .to_string();
    for word in [
        "OMPI_COMM_WORLD_SIZE",
        "2 ranks",
        "no MPI backend",
        "MANDACARU_MPI",
    ] {
        assert!(text.contains(word), "{word:?} missing from {text:?}");
    }
    let rank = refuse_unserved_launch(&launch(&[("PMIX_RANK", "2")]))
        .expect_err("a rank above zero")
        .to_string();
    assert!(rank.contains("PMIX_RANK"), "{rank}");
}

#[test]
fn one_process_has_every_route() {
    for (method, route) in [
        ("dft", RunRoute::MolecularMeanField),
        ("ghf", RunRoute::MolecularMeanField),
        ("subspace-vqe", RunRoute::MolecularQuantum),
        ("adapt-vqe", RunRoute::PeriodicQuantum),
        ("valsqa", RunRoute::MolecularQuantum),
    ] {
        assert!(
            refuse_unrouted(&run(method, route, 1, 100.0)).is_ok(),
            "{method}"
        );
    }
    assert!(refuse_unrouted_derivatives(1, false, "rhf", true, true).is_ok());
}

#[test]
fn the_routes_that_run_on_a_group_pass() {
    for (method, route) in [
        ("dft", RunRoute::PeriodicDft),
        ("rhf", RunRoute::MolecularMeanField),
        ("uhf", RunRoute::MolecularMeanField),
        ("vqe", RunRoute::MolecularQuantum),
        ("adapt-vqe", RunRoute::MolecularQuantum),
        ("adapt-vqe", RunRoute::SuppliedQuantum),
    ] {
        assert!(
            refuse_unrouted(&run(method, route, 4, 0.0)).is_ok(),
            "{method}"
        );
    }
}

#[test]
fn every_other_run_is_refused_by_name_with_the_routes_listed() {
    for (method, route, shots) in [
        ("dft", RunRoute::MolecularMeanField, 0.0),
        ("ghf", RunRoute::MolecularMeanField, 0.0),
        ("rhf", RunRoute::PeriodicDft, 0.0),
        ("adapt-vqe", RunRoute::PeriodicQuantum, 0.0),
        ("adapt-vqe", RunRoute::MolecularQuantum, 1000.0),
        ("subspace-vqe", RunRoute::MolecularQuantum, 0.0),
        ("subspace-adapt-vqe", RunRoute::MolecularQuantum, 0.0),
        ("vasqa", RunRoute::MolecularQuantum, 0.0),
        ("valsqa", RunRoute::SuppliedQuantum, 0.0),
    ] {
        let text = message(refuse_unrouted(&run(method, route, 3, shots)));
        assert!(text.contains("3 ranks"), "{method}: {text}");
        assert!(
            text.contains(&format!("method='{method}'")),
            "{method}: {text}"
        );
        assert!(
            text.contains("never repeats a calculation"),
            "{method}: {text}"
        );
        for routed in [
            "k-points are split",
            "Cholesky vectors",
            "amplitudes are split",
        ] {
            assert!(text.contains(routed), "{method}: {text}");
        }
    }
}

#[test]
fn the_workers_of_a_launch_are_not_a_second_distribution() {
    for (kpts, bands, level) in [(2, 1, "kpts=2"), (1, 3, "bands=3")] {
        let mut crystal = run("dft", RunRoute::PeriodicDft, 2, 0.0);
        crystal.kpts_workers = kpts;
        crystal.bands_workers = bands;
        let text = message(refuse_unrouted(&crystal));
        assert!(text.contains(level) && text.contains("'threads'"), "{text}");
    }
}

#[test]
fn only_a_crystals_forces_and_stress_are_split() {
    assert!(refuse_unrouted_derivatives(2, true, "dft", true, true).is_ok());
    assert!(refuse_unrouted_derivatives(2, false, "rhf", false, false).is_ok());
    for (crystal, method, forces, stress) in [
        (false, "rhf", true, false),
        (false, "adapt-vqe", true, false),
        (true, "adapt-vqe", true, true),
        (false, "rhf", false, true),
    ] {
        let text = message(refuse_unrouted_derivatives(
            2, crystal, method, forces, stress,
        ));
        assert!(text.contains("2 ranks") && text.contains(method), "{text}");
    }
}
