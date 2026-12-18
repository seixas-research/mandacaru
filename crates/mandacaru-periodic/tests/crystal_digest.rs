//! The float64 crystals the generic scalar of `Crystal<R>` must leave exactly as they were: the
//! energy, Fermi level, eigenvalues, density, potential and moments of a small unpolarized, a
//! spin-polarized and a spinor crystal, as the bit patterns of their sums. Needs
//! `MANDACARU_PAW_PATH`.
//!
//! Recorded on the working tree of 2026-12-07 before `Crystal` took a scalar parameter. The
//! release at that tree's parent commit gave the same spin-polarized digest and, for the other two,
//! the same iteration counts with sums that differ in their last two hexadecimal digits (the
//! float64 products and transforms changed beneath it); the digests below are the pin.
#[path = "../../mandacaru-core/tests/common/setup_support/mod.rs"]
mod setup_support;

use mandacaru_math::Context;
use mandacaru_periodic::{setup::parse::create_setup, Options};
use setup_support::Spec;

fn bits(values: impl Iterator<Item = f64>) -> u64 {
    values.fold(0., |sum, v| sum + v).to_bits()
}

/// The digest of the SCF of the fixture `name`.
fn digest(name: &str) -> String {
    digest_of(name, setup_support::fixture_spec(name), "float64").0
}

/// The digest of the SCF of `spec` at `precision`, and its energy.
fn digest_of(name: &str, spec: Spec, precision: &str) -> (String, f64) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let found = {
        let (mut input, datasets) = spec.input(&ctx);
        input.precision = precision.into();
        let crystal = create_setup(&ctx, input, datasets)
            .unwrap()
            .build(&ctx)
            .unwrap();
        let state = crystal.solve(&Options::default()).unwrap();
        assert!(state.converged, "{name}");
        let digest = format!(
            "energy {:016x} free {:016x} fermi {:016x} iterations {} eigenvalues {:016x} \
             density {:016x} potential {:016x} moments {:016x} {:016x} magnetization {:016x}",
            state.energy.to_bits(),
            state.free_energy.to_bits(),
            state.fermi.to_bits(),
            state.history.len(),
            bits(state.eigenvalues.iter().flatten().copied()),
            bits(state.density.as_slice().iter().copied()),
            bits(state.potential.as_slice().iter().copied()),
            bits(state.moments.as_slice().iter().map(|v| v.re)),
            bits(state.moments.as_slice().iter().map(|v| v.im)),
            state.magnetization.to_bits(),
        );
        (digest, state.energy)
    };
    assert_eq!(ctx.memory_used(), 0);
    found
}

/// A magnetic spinor crystal (no time reversal): a hydrogen atom with a moment in a box, on the
/// fully relativistic datasets, so the Pauli channels carry the magnetization.
fn hydrogen_spinor_magnet() -> Spec {
    let mut spec = setup_support::fixture_spec("h_spin_lda");
    spec.library = "lda-fr";
    spec.spin = false;
    spec.spinor = true;
    spec
}

/// A meta-GGA silicon: the fixture cell on the `pbe-sr` datasets with the r2SCAN functional.
fn silicon_r2scan() -> Spec {
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "r2scan";
    spec
}

#[test]
fn the_float64_unpolarized_crystal_has_its_recorded_digest() {
    assert_eq!(
        digest("si_crystal"),
        "energy c01f20114abaa638 free c01f2011cee7fd8a fermi 3fd18a649ff952f2 iterations 9 \
         eigenvalues 4017c8e58a41c148 density 403da13006f02812 potential c0752b8a9c2f1ec4 \
         moments bf192775ded318a8 bc00781634e48545 magnetization 0000000000000000"
    );
}

#[test]
fn the_float64_spin_polarized_crystal_has_its_recorded_digest() {
    assert_eq!(
        digest("h_spin_lda"),
        "energy bfdf47f26ef3d4f5 free bfdf47f26ef3d4f7 fermi bfc10b7d2e5da8d0 iterations 19 \
         eigenvalues bfe0c4f9e5587637 density 400700b1457a36f5 potential c0659b4c8211261d \
         moments 3f6fcbc7987a3cdf 3c428bff2cf36938 magnetization 3feffffffffffff7"
    );
}

#[test]
fn the_float64_spinor_crystal_has_its_recorded_digest() {
    assert_eq!(
        digest("si_so"),
        "energy c01df569048b6bf4 free c01df56c4fa84054 fermi 3fd2abb62e18cf86 iterations 12 \
         eigenvalues 4020b601e7af5f79 density 403da136dbc68915 potential c074cd99c273dfaa \
         moments bf1b4326fc1878a4 3f69dae421e16721 magnetization 0000000000000000"
    );
}

#[test]
fn the_float64_gradient_crystal_has_its_recorded_digest() {
    assert_eq!(
        digest("h2_skew_pbe"),
        "energy bfed91b8a0dd7ce0 free bfed957ce2b30c5a fermi bfc992c018d32619 iterations 18 \
         eigenvalues bfe9d55c11f93f62 density 3fff9b448fb30a0b potential c055597ab35995d9 \
         moments 3f7c6a8099e77676 be3d37112825039c magnetization 0000000000000000"
    );
}

#[test]
fn the_float64_meta_gradient_crystal_has_its_recorded_digest() {
    // Re-pinned 2026-12-15 on purpose: an r2SCAN crystal on the `pbe-sr` record reads its one-center
    // terms as r2SCAN (`mandacaru_paw::meta_sphere`); the other digests here did not move.
    assert_eq!(
        digest_of("si_r2scan", silicon_r2scan(), "float64").0,
        "energy c01ed366102c10c8 free c01ed36625c65681 fermi 3fd270a79df59fe6 iterations 10 \
         eigenvalues 4018c8a395597075 density 403da12e9d940181 potential c0762a49db43c889 \
         moments bf18b95ced9a0374 bc00490527ac26be magnetization 0000000000000000"
    );
}

/// The float32 crystals of the runtime-twin path (float64 buffers, float32 transforms), measured
/// against float64: the baseline the generic `Crystal<f32>` is compared to. Fails only on a
/// crash, a non-finite energy or no convergence.
#[test]
fn the_float32_crystals_converge_and_report_their_distance_from_float64() {
    for (name, spec) in [
        ("si_crystal", setup_support::fixture_spec("si_crystal")),
        ("h2_skew_pbe", setup_support::fixture_spec("h2_skew_pbe")),
        ("h_spin_lda", setup_support::fixture_spec("h_spin_lda")),
        ("si_r2scan", silicon_r2scan()),
        ("h_spinor_magnet", hydrogen_spinor_magnet()),
    ] {
        let (_, reference) = digest_of(name, spec.clone(), "float64");
        let (found, energy) = digest_of(name, spec, "float32");
        assert!(energy.is_finite() && energy < 0., "{name}");
        println!("FLOAT32 {name}: dE {:.3e} Ha ({found})", energy - reference);
    }
}

#[test]
fn the_float64_magnetic_spinor_crystal_has_its_recorded_digest() {
    assert_eq!(
        digest_of("h_spinor_magnet", hydrogen_spinor_magnet(), "float64").0,
        "energy bfdf47f26ee43182 free bfdf47f26ee43184 fermi bfc0d3018a203188 iterations 9 \
         eigenvalues bfe085266492330a density 401700b145766c2c potential c061dd5877672b01 \
         moments 3f6fcbc799f20888 bc5515903e285d32 magnetization 3feffffffffffffb"
    );
}
