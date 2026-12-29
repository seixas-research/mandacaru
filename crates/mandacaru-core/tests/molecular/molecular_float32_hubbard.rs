//! The DFT+U linear response of a float32 reference, solved in float32 arithmetic
//! (`excitations::<f32>`: the shell occupations, the Hubbard kernel and the Davidson search are
//! `f32`), against the excitations of the float64 reference of the same copper hydride.
//!
//! The two references are different SCF states (each converged in its own arithmetic), so each
//! quantity differs by the rounding of the orbitals as well as of the response. Each has its
//! bound in float32 epsilons times the largest float64 value of the quantity; the case prints
//! every measurement beside its bound.
use crate::paw_molecular_support;

use mandacaru_math::Context;
use mandacaru_models::realtime::Kernel;
use mandacaru_molecular::excitations::{excitations, Approximation, Blocking, Request, Spin};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use paw_molecular_support::{analytic_shells, dataset, molecule_float32_with, molecule_with};
use serde_json::json;

/// The bound of the excitation energies in float32 epsilons of the largest float64 energy.
/// Measured on this molecule: 32.3 epsilons for the lowest two singlet roots (6.6 before the
/// PAW corrections of a float32 molecule were formed in float32); the bound is twice it.
const ENERGY_ULPS: f64 = 64.;

fn bound(ulps: f64, scale: f64) -> f64 {
    ulps * f64::from(f32::EPSILON) * scale
}

fn copper_hydride_pieces(
    ctx: &Context,
    spec: &str,
) -> (
    (
        Vec<serde_json::Value>,
        Vec<usize>,
        mandacaru_molecular::paw::Arrays,
    ),
    Vec<(&'static str, serde_json::Value)>,
) {
    let cu = dataset::read(ctx, "lda-sr", "Cu");
    let h = dataset::read(ctx, "lda-sr", "H");
    let mut arrays = mandacaru_molecular::paw::Arrays::new();
    let species = vec![
        dataset::species(ctx, &mut arrays, &cu),
        dataset::species(ctx, &mut arrays, &h),
    ];
    (
        (species, vec![0, 1], arrays),
        vec![("hubbard", json!(spec))],
    )
}

fn build_wide(ctx: &Context, spec: &str) -> MolecularIntegrals {
    let (parts, extra) = copper_hydride_pieces(ctx, spec);
    molecule_with(
        ctx,
        &[29, 1],
        &[[7.0, 7.0, 5.62], [7.0, 7.0, 8.38]],
        14.0,
        0.5,
        parts,
        "raw",
        &analytic_shells(&[0, 1, 2]),
        &extra,
    )
}

fn build_narrow(ctx: &Context, spec: &str) -> MolecularIntegrals<f32> {
    let (parts, extra) = copper_hydride_pieces(ctx, spec);
    molecule_float32_with(
        ctx,
        &[29, 1],
        &[[7.0, 7.0, 5.62], [7.0, 7.0, 8.38]],
        14.0,
        0.5,
        parts,
        "raw",
        &analytic_shells(&[0, 1, 2]),
        &extra,
    )
}

/// The shifts of the finite-difference reference (the float64 default pair), in eV.
const REFERENCE_SHIFTS_EV: [f64; 2] = [0.05, 0.1];
const HARTREE_EV: f64 = 27.211_386_245_988;

/// The two copper hydrides the response is measured on: without a Hubbard term, and with
/// `U = 4 eV` (whose potential the shifted SCF re-converges and the analytic kernel carries).
const SPECS: [&str; 2] = [
    r#"{"Cu": {"l": "d", "U": 0.0}}"#,
    r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "dudarev"}}"#,
];

/// The relative difference of the analytic float64 `U` from the finite-difference one, which
/// carries the truncation of its own shift pair. Measured 2.8e-7 on both hydrides before the
/// spheres' exact Hartree remainder entered the energy and the kernel; with it 3.4e-6 on the
/// plain hydride (chi 1.4e-7, from a `U` that is 28 percent larger, 3.848 Ha against 3.008, so
/// the same chi error is amplified in `U = 1/chi0 - 1/chi`; halving the shifts moves the finite
/// difference by 5e-8 and leaves that difference, so it is not the pair's truncation). The bound is
/// about four times the larger.
const ANALYTIC_U_RELATIVE: f64 = 1.4e-5;

/// The relative difference of the analytic float64 `chi0` from the sum over states (no shift, no
/// smearing slope that a gap leaves). Measured 3.9e-12; the bound is a small multiple.
const SUM_OVER_STATES_RELATIVE: f64 = 1e-10;

/// The relative difference of the float32 analytic `U` from the float64 finite-difference one.
/// With the v4 datasets the largest measured is 6.2e-6 (52 epsilons, no Hubbard term; 6.5e-8
/// with `U = 4 eV`). It is conditioning times the float32 rounding (the overlap raises the
/// rounding of the matrix elements, and `U = 1/chi0 - 1/chi` is a small difference of two large
/// numbers), so the bound is not tighter than this; the reference also carries a few 1e-6 of its
/// own finite difference.
const FLOAT32_U_RELATIVE: f64 = 1e-5;

fn relative(wide: f64, narrow: f64) -> f64 {
    (wide - narrow).abs() / wide.abs()
}

fn ground_options() -> ScfOptions {
    ScfOptions {
        max_iterations: 200,
        tolerance: 1e-12,
        ..ScfOptions::default()
    }
}

#[test]
fn the_analytic_hubbard_response_is_the_float64_finite_difference_response() {
    use mandacaru_molecular::hubbard_response::{
        hubbard_response, hubbard_response_analytic, sum_over_states_chi0,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let alphas = REFERENCE_SHIFTS_EV.map(|s| s / HARTREE_EV);
    for spec in SPECS {
        let wide = build_wide(&ctx, spec);
        let pair = [wide.neutral_electrons() / 2; 2];
        let ks64 = wide
            .kohn_sham("lda", pair, false, &ground_options())
            .unwrap();
        assert!(ks64.converged);
        let difference = hubbard_response(&wide, &ks64, "lda", &alphas).unwrap();
        let analytic = hubbard_response_analytic(&wide, &ks64, "lda", &alphas).unwrap();
        let sos =
            sum_over_states_chi0(&wide, &ks64, mandacaru_molecular::occupation::DEFAULT_WIDTH)
                .unwrap();
        let (u, chi0, chi) = (
            relative(difference.u_matrix[(0, 0)], analytic.u_matrix[(0, 0)]),
            relative(difference.chi0[(0, 0)], analytic.chi0[(0, 0)]),
            relative(difference.chi[(0, 0)], analytic.chi[(0, 0)]),
        );
        let frozen = relative(sos[(0, 0)], analytic.chi0[(0, 0)]);
        println!(
            "analytic against finite difference {spec}: U {:.6} against {:.6} Ha (relative {u:.2e}, \
             bound {ANALYTIC_U_RELATIVE:e}); chi0 relative {chi0:.2e}, chi relative {chi:.2e}; \
             analytic chi0 against the sum over states {frozen:.2e}",
            analytic.u_matrix[(0, 0)],
            difference.u_matrix[(0, 0)],
        );
        assert!(u <= ANALYTIC_U_RELATIVE, "{spec}: U {u:e}");
        assert!(
            frozen <= SUM_OVER_STATES_RELATIVE,
            "{spec}: chi0 against the sum over states {frozen:e}"
        );
    }
}

/// The relative differences of the unrestricted analytic response (float64 and float32) from the
/// float64 finite-difference one, over the spin-resolved `U` matrix. Measured 3.5e-7 (float64)
/// and 1.7e-6 (float32) on the spin-polarized closed shell, 3.1e-7 and 3.0e-6 on the open-shell
/// cation; the bound is about four times the largest. Since the Hubbard-response kernel runs in
/// float32 (the inversions of chi0 and chi included) the float32 analytic response measured
/// 1.29e-5 and 1.47e-5 on the two cases: its bound is set per type to 4e-5.
const UNRESTRICTED_RELATIVE: f64 = 1.2e-5;
/// The float32 bound of the same comparison.
const UNRESTRICTED_RELATIVE_F32: f64 = 4e-5;

#[test]
fn the_unrestricted_analytic_hubbard_response_is_the_finite_difference_one_at_both_precisions() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let half = build_wide(&ctx, SPECS[1]).neutral_electrons() / 2;
    unrestricted_case(&ctx, [half; 2]);
}

/// The copper hydride cation (one electron fewer: a doublet, so the two spins differ in every
/// orbital count) against the same finite difference.
#[test]
fn the_open_shell_analytic_hubbard_response_is_the_finite_difference_one_at_both_precisions() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let half = build_wide(&ctx, SPECS[1]).neutral_electrons() / 2;
    unrestricted_case(&ctx, [half, half - 1]);
}

fn unrestricted_case(ctx: &Context, pair: [usize; 2]) {
    use mandacaru_molecular::hubbard_response::{hubbard_response, hubbard_response_analytic};
    let alphas = REFERENCE_SHIFTS_EV.map(|s| s / HARTREE_EV);
    let spec = SPECS[1];
    let wide = build_wide(ctx, spec);
    let narrow = build_narrow(ctx, spec);
    let ks64 = wide
        .kohn_sham("lda", pair, true, &ground_options())
        .unwrap();
    let ks32 = narrow
        .kohn_sham("lda", pair, true, &ground_options())
        .unwrap();
    assert!(ks64.converged && ks32.converged);
    let difference = hubbard_response(&wide, &ks64, "lda", &alphas).unwrap();
    let analytic = hubbard_response_analytic(&wide, &ks64, "lda", &alphas).unwrap();
    let single = hubbard_response(&narrow, &ks32, "lda", &alphas).unwrap();
    assert_eq!(difference.u_matrix.shape(), (2, 2));
    for (label, other, bound) in [
        ("float64 analytic", &analytic, UNRESTRICTED_RELATIVE),
        ("float32 analytic", &single, UNRESTRICTED_RELATIVE_F32),
    ] {
        let scale = difference.u_matrix.iter().fold(0f64, |s, v| s.max(v.abs()));
        let worst = (&difference.u_matrix - &other.u_matrix)
            .iter()
            .fold(0f64, |d, v| d.max(v.abs()));
        let chi = (&difference.chi - &other.chi)
            .iter()
            .fold(0f64, |d, v| d.max(v.abs()))
            / difference.chi.iter().fold(0f64, |s, v| s.max(v.abs()));
        println!(
            "{label} against the float64 finite difference, unrestricted CuH: U matrix {worst:.3e} \
             over {scale:.3e} (relative {:.2e}, bound {bound:e}); chi relative \
             {chi:.2e}",
            worst / scale
        );
        assert!(worst / scale <= bound, "{label}");
    }
}

#[test]
fn the_float32_hubbard_response_is_the_float64_response_to_float32_accuracy() {
    use mandacaru_molecular::hubbard_response::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let alphas = REFERENCE_SHIFTS_EV.map(|s| s / HARTREE_EV);
    for spec in SPECS {
        let wide = build_wide(&ctx, spec);
        let narrow = build_narrow(&ctx, spec);
        let pair = [wide.neutral_electrons() / 2; 2];
        let ks64 = wide
            .kohn_sham("lda", pair, false, &ground_options())
            .unwrap();
        let ks32 = narrow
            .kohn_sham("lda", pair, false, &ground_options())
            .unwrap();
        assert!(ks64.converged && ks32.converged);
        let a = hubbard_response(&wide, &ks64, "lda", &alphas).unwrap();
        let b = hubbard_response(&narrow, &ks32, "lda", &alphas).unwrap();
        let (u, chi0, chi) = (
            relative(a.u_matrix[(0, 0)], b.u_matrix[(0, 0)]),
            relative(a.chi0[(0, 0)], b.chi0[(0, 0)]),
            relative(a.chi[(0, 0)], b.chi[(0, 0)]),
        );
        println!(
            "float32 against float64 CuH {spec}: U {:.6} against {:.6} Ha (relative {u:.2e}, \
             {:.1} epsilons, bound {FLOAT32_U_RELATIVE:e}); chi0 relative {chi0:.2e}, chi relative \
             {chi:.2e}",
            b.u_matrix[(0, 0)],
            a.u_matrix[(0, 0)],
            u / f64::from(f32::EPSILON),
        );
        assert!(u <= FLOAT32_U_RELATIVE, "{spec}: U {u:e}");
    }
}

#[test]
fn float32_dft_plus_u_excitations_are_the_float64_ones_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let spec = r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "dudarev"}}"#;
    let wide = build_wide(&ctx, spec);
    let narrow = build_narrow(&ctx, spec);
    let options = ScfOptions {
        max_iterations: 200,
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let electrons = wide.neutral_electrons();
    let pair = [electrons / 2, electrons / 2];
    let ks64 = wide.kohn_sham("lda", pair, false, &options).unwrap();
    let ks32 = narrow.kohn_sham("lda", pair, false, &options).unwrap();
    assert!(ks64.converged && ks32.converged);
    let request = Request {
        num_states: 2,
        approximation: Approximation::TammDancoff,
        spin: Some(Spin::Singlet),
        coupling: Kernel::Adiabatic,
        tolerance: 1e-6,
        max_iterations: 100,
        irrep_blocks: Blocking::Auto,
    };
    let a = excitations(&wide, &ks64, &request).unwrap();
    let b = excitations(&narrow, &ks32, &request).unwrap();
    assert_eq!(a.energies.len(), b.energies.len());
    let scale = a.energies.iter().fold(0f64, |s, e| s.max(e.abs()));
    let worst = a
        .energies
        .iter()
        .zip(&b.energies)
        .fold(0f64, |d, (x, y)| d.max((x - f64::from(*y)).abs()));
    let limit = bound(ENERGY_ULPS, scale);
    println!(
        "float32 against float64 CuH +U singlet TDA: energies {worst:.3e} Ha over {scale:.3e} \
         ({:.1} epsilons), bound {limit:.3e} ({ENERGY_ULPS} epsilons)",
        worst / (f64::from(f32::EPSILON) * scale)
    );
    assert!(worst <= limit, "{worst:e} > {limit:e}");
}
