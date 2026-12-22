//! The default filter cutoff: the Nyquist cutoff of the default grid, capped by the grid in use.
use mandacaru_basis::filter::{
    default_cutoff, resolve, Spec, CAP_WARN_RATIO, DEFAULT_SPACING_ANGSTROM, NYQUIST_FRACTION,
};
use mandacaru_math::{derived::nyquist_wavevector, units::ANGSTROM_TO_BOHR};

#[test]
fn the_default_grid_has_the_automatic_cutoff_and_a_finer_grid_keeps_it() {
    let h = DEFAULT_SPACING_ANGSTROM * ANGSTROM_TO_BOHR;
    let auto = nyquist_wavevector(NYQUIST_FRACTION, h).unwrap();
    let at_default = default_cutoff(h).unwrap();
    assert_eq!(at_default.k_c, auto);
    assert!(!at_default.capped && !at_default.clearly_coarser);
    for finer in [0.8, 0.5, 0.25] {
        let d = default_cutoff(finer * h).unwrap();
        assert_eq!(d.k_c, auto, "a finer grid keeps the default cutoff");
        assert!(!d.capped);
    }
}

#[test]
fn a_coarser_grid_caps_the_cutoff_and_warns_beyond_the_rounding_of_a_node_count() {
    let h = DEFAULT_SPACING_ANGSTROM * ANGSTROM_TO_BOHR;
    let slightly = default_cutoff(1.05 * h).unwrap();
    assert!(slightly.capped && !slightly.clearly_coarser);
    assert_eq!(
        slightly.k_c,
        nyquist_wavevector(NYQUIST_FRACTION, 1.05 * h).unwrap()
    );
    let coarse = default_cutoff(1.5 * h).unwrap();
    assert!(coarse.capped && coarse.clearly_coarser && 1.5 > CAP_WARN_RATIO);
    assert!(coarse.k_c < slightly.k_c);
    assert!(default_cutoff(0.0).is_err());
}

#[test]
fn the_option_resolves_to_a_request_cutoff_only_when_it_does_not_follow_the_grid() {
    let h = DEFAULT_SPACING_ANGSTROM * ANGSTROM_TO_BOHR;
    let at_default = resolve(Spec::Default, Some(h)).unwrap();
    assert_eq!(at_default.request, Some(at_default.k_c));
    // A cell whose spacing is the default's up to rounding of its last digits is the default grid.
    assert!(
        !resolve(Spec::Default, Some(h * (1.0 + 1e-12)))
            .unwrap()
            .capped
    );
    let coarse = resolve(Spec::Default, Some(2.0 * h)).unwrap();
    assert!(coarse.capped && coarse.clearly_coarser && coarse.request.is_none());
    assert_eq!(coarse.k_c, resolve(Spec::Auto, Some(2.0 * h)).unwrap().k_c);
    assert!(resolve(Spec::Auto, Some(0.5 * h))
        .unwrap()
        .request
        .is_none());
    let energy = resolve(Spec::EnergyEv(500.0), None).unwrap();
    assert_eq!(energy.request, Some(energy.k_c));
    assert!(resolve(Spec::Auto, None).is_err() && resolve(Spec::Default, Some(-1.0)).is_err());
}
