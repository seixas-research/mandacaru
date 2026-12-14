//! The G15 geometry gate (`validate::geometry`): the scan it plans, the minimum it reads from
//! energies, and the finding it reports; a miss is never a refusal.
use mandacaru_paw::validate::geometry::{
    self, Kind, CRYSTAL_TOLERANCE, GATE_BASIS, MOLECULE_TOLERANCE, REFERENCES,
};
use mandacaru_paw::validate::Status;

/// A parabola of curvature `k` with its minimum at `at`, sampled on the plan of `system`.
fn parabola(system: &str, at: f64, k: f64) -> Vec<(f64, f64)> {
    let plan = geometry::plan(system, 0.2).unwrap();
    plan.scales
        .iter()
        .map(|&s| (s, -3. + k * (s - at) * (s - at)))
        .collect()
}

#[test]
fn a_scan_runs_from_the_largest_cell_and_a_crystal_pins_the_filter_of_that_cell() {
    let plan = geometry::plan("Si", 0.2).unwrap();
    assert_eq!(plan.scales.len(), geometry::SCAN_POINTS);
    assert!(plan.scales.windows(2).all(|w| w[0] > w[1]));
    let pin = plan.pin_ev.expect("a crystal pins its filter");
    // The Nyquist energy of the coarsest spacing, 0.2 A * 1.03: 0.5 (pi / h)^2 in eV.
    let h = 0.2 * plan.scales[0] / 0.529177210903;
    let expected = 0.5 * (std::f64::consts::PI / h).powi(2) * 27.211386245988;
    assert!((pin - expected).abs() < 1e-9 * expected, "{pin} {expected}");
    // A finer grid has a higher cutoff, and a molecule pins nothing.
    assert!(geometry::plan("Si", 0.1).unwrap().pin_ev.unwrap() > pin);
    assert!(geometry::plan("N2", 0.2).unwrap().pin_ev.is_none());
    assert!(geometry::plan("Unobtainium", 0.2).is_err());
}

#[test]
fn the_minimum_of_a_parabola_is_read_back_and_a_scan_without_one_is_refused_by_name() {
    let points = parabola("N2", 1.012, 40.);
    let at = geometry::minimum(&points).unwrap();
    assert!((at - 1.012).abs() < 1e-12, "{at}");
    // Upside down, outside the range, and too few points.
    let flipped: Vec<_> = points.iter().map(|&(s, e)| (s, -e)).collect();
    assert!(geometry::minimum(&flipped)
        .unwrap_err()
        .to_string()
        .contains("upward"));
    let outside = parabola("N2", 1.2, 40.);
    assert!(geometry::minimum(&outside)
        .unwrap_err()
        .to_string()
        .contains("outside"));
    assert!(geometry::minimum(&points[..2]).is_err());
}

#[test]
fn a_length_inside_its_tolerance_passes_and_one_outside_is_a_finding_never_a_refusal() {
    let n2 = geometry::reference("N2").unwrap();
    // Bond 0.004 A past the all-electron one: inside 0.010 A.
    let near = geometry::row(
        "N2",
        GATE_BASIS,
        &parabola("N2", 1. + 0.004 / n2.length, 40.),
    )
    .unwrap();
    assert_eq!(near.status, Status::Pass, "{}", near.detail);
    assert!(!near.finding);
    assert!(near.value.unwrap() < MOLECULE_TOLERANCE);
    // 0.021 A past: a finding, reported, not a refusal, and the numbers are in the row.
    let far = geometry::row(
        "N2",
        GATE_BASIS,
        &parabola("N2", 1. + 0.021 / n2.length, 40.),
    )
    .unwrap();
    assert_eq!(far.status, Status::Reported);
    assert!(far.finding && !far.status.refuses());
    assert!((far.value.unwrap() - 0.021).abs() < 1e-9);
    assert!(far.detail.contains("1.1014") && far.detail.contains("signed +0.0210"));
    // A crystal is held to 0.5 percent of its own length: Cu 1.7 percent long is a finding.
    let cu = geometry::reference("Cu").unwrap();
    assert_eq!(cu.kind, Kind::Crystal);
    let long = geometry::row("Cu", GATE_BASIS, &parabola("Cu", 1.017, 40.)).unwrap();
    assert!(long.finding);
    assert!((long.threshold.unwrap() - CRYSTAL_TOLERANCE * cu.length).abs() < 1e-12);
    let close = geometry::row("Cu", GATE_BASIS, &parabola("Cu", 1.003, 40.)).unwrap();
    assert_eq!(close.status, Status::Pass);
}

#[test]
fn only_the_largest_basis_is_held_to_the_target_and_a_scan_with_no_minimum_is_a_finding() {
    let dzp = geometry::row("N2", "DZP", &parabola("N2", 1.03, 40.)).unwrap();
    assert_eq!(dzp.status, Status::Reported);
    assert!(!dzp.finding && dzp.threshold.is_none() && dzp.detail.contains("not a gate at DZP"));
    let outside = geometry::row("N2", GATE_BASIS, &parabola("N2", 1.2, 40.)).unwrap();
    assert_eq!(outside.status, Status::Reported);
    assert!(outside.detail.contains("no length could be read"));
    assert!(geometry::row("Unobtainium", GATE_BASIS, &[]).is_err());
}

#[test]
fn every_reference_names_its_source_and_a_known_builder() {
    for r in REFERENCES {
        assert!(r.length > 0. && !r.source.is_empty(), "{}", r.system);
        assert_eq!(
            r.kind == Kind::Crystal,
            !r.structure.is_empty(),
            "{}",
            r.system
        );
        assert!(geometry::tolerance(&geometry::reference(r.system).unwrap()) > 0.);
    }
    let mut names: Vec<_> = REFERENCES.iter().map(|r| r.system).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), REFERENCES.len());
}
