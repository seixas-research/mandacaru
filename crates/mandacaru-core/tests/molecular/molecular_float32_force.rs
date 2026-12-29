//! The analytic force of a Hartree-Fock state computed in float32 arithmetic from end to end
//! (`MolecularIntegrals::<f32>`: the state, the grid densities, the Poisson solves, the
//! contractions, the sums and the returned gradient are float32), against the float64 force of the
//! same molecule.
//!
//! Each case has its bound, `ULPS` float32 epsilons times the largest component of the float64
//! force ([`bound`]), the form of the energy rule (`SCF_ENERGY_ULPS * EPS * energy scale`). A force
//! is a sum over the grid of products of float32 fields, so its error is a few hundred epsilons
//! of the scale, not the few of one rounded number; each case pins its own count at about twice
//! the one measured, and prints the measurement beside the bound. A case also fails on a state
//! that did not converge, a number that is not finite, or a component of the wrong sign.
use crate::paw_forces_support;
use crate::paw_supercell_support;

use mandacaru_basis::Basis;
use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::variational_gradient::FixedDensities;
use mandacaru_molecular::{real::MolecularReal, MolecularIntegrals, ScfOptions};
use nalgebra::DMatrix;
use paw_forces_support::synthetic::{integrals, integrals_float32, options, solve, Method};
use paw_supercell_support::{cells_with_pins_in, hydrogen_chain_cell};
use std::sync::Arc;

/// The float32 epsilon counts of the cases, each between two and four times the measured one
/// (printed by the case, in Ha/Bohr over the largest component of the float64 force): the
/// all-electron water 1.106e-4 over 0.972 (956 epsilons, bound 2048); the PAW H2 1.098e-5 over
/// 0.167 (552 epsilons, bound 1024). The PAW supercell contracts its force in the float64 engine
/// from the float32 state, widened exactly, so only the state carries float32 rounding: 1.79e-7
/// over 0.174 (8.6 epsilons) for the force and 1.48e-8 over 0.158 (0.8 epsilons) for the
/// energy-weighted density's terms, bound 32. The PAW H2 fixed-density gradient of the occupied
/// orbitals (one-body and energy-weighted densities, each scalar's own state) differs by 1.15e-6
/// over 0.559 (17 epsilons), bound 40.
const WATER_ULPS: f64 = 2048.;
const PAW_ULPS: f64 = 1024.;
/// The PAW H2 r2SCAN Kohn-Sham force: 9.03e-6 over 0.147 (514 epsilons), bound 1024.
const R2SCAN_ULPS: f64 = 1024.;
/// The spinor PAW H2 cases, each pinned at about twice the measured count (printed by the case):
/// the energy bound in epsilons of the state's size (53 measured for LDA, 3 for Hartree-Fock),
/// and the force bounds: LDA 7.83e-6 over 0.1416 (464 epsilons), r2SCAN 1.13e-5 over 0.1473 (645),
/// Hartree-Fock 1.04e-5 over 0.1668 (525), HSE06 1.25e-5 over 0.1466 (716; energy 59 epsilons).
const ENERGY_ULPS: f64 = 128.;
const SPINOR_LDA_ULPS: f64 = 1024.;
const SPINOR_R2SCAN_ULPS: f64 = 1280.;
const SPINOR_HSE06_ULPS: f64 = 1536.;
const SPINOR_HF_ULPS: f64 = 1024.;
const FIXED_DENSITY_ULPS: f64 = 40.;
/// Native float32 supercell engine (state converged to 1e-6): 3.545e-6 over 0.1740 (171 epsilons);
/// the earlier 32 was the float64 engine's result rounded once. The float32 setup generates its
/// radial basis in float32: its confinement radius is float64's to about the radius tolerance
/// (1e-4 Bohr), and the force moves 5.0e-5 of 0.199 Ha/Bohr (2100 epsilons; 7.6e-7 with the same
/// basis on both sides).
const SUPERCELL_ULPS: f64 = 4096.;

/// `ulps` float32 epsilons times the force `scale`.
fn bound(ulps: f64, scale: f64) -> f64 {
    ulps * f64::from(f32::EPSILON) * scale
}

/// The largest component of a force.
fn largest(force: &[f64]) -> f64 {
    force.iter().fold(0f64, |a, v| a.max(v.abs()))
}

/// The largest difference of two forces and the components whose float64 value is above `floor`
/// but whose float32 value has the other sign.
fn compare(narrow: &[f32], wide: &[f64], floor: f64) -> (f64, usize) {
    let worst = narrow
        .iter()
        .zip(wide)
        .fold(0f64, |a, (x, y)| a.max((f64::from(*x) - y).abs()));
    let flipped = narrow
        .iter()
        .zip(wide)
        .filter(|(x, y)| y.abs() > floor && (f64::from(**x) > 0.) != (**y > 0.))
        .count();
    (worst, flipped)
}

#[test]
fn a_float32_all_electron_water_force_is_the_float64_force_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let geometry = Geometry::new(
            vec![8, 1, 1],
            vec![[4., 4., 4.], [4.757, 4., 4.586], [3.243, 4., 4.586]],
            [[8., 0., 0.], [0., 8., 0.], [0., 0., 8.]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.4 / 0.529177210903; 3], false, false).unwrap();
        let spec = crate::basis_specs::GTO_MINIMAL;
        let wide =
            MolecularIntegrals::new(&ctx, geometry.clone(), grid.clone(), spec, "spectral", None)
                .unwrap();
        let basis = Basis::build(&ctx, &geometry, spec).unwrap();
        let samples = basis.sample(&ctx, &grid, Precision::Float32).unwrap();
        let narrow = MolecularIntegrals::<f32>::build(
            &ctx,
            (geometry, grid, basis),
            samples,
            ("spectral", None),
        )
        .unwrap();
        let options = ScfOptions::default();
        let state64 = wide.mean_field("rhf", [5, 5], &options).unwrap();
        let state32 = narrow.mean_field("rhf", [5, 5], &options).unwrap();
        assert!(state32.converged);
        let g64 = wide.gradient(&state64).unwrap();
        let g32 = narrow.gradient(&state32).unwrap();
        let (worst, flipped) = compare(g32.total.as_slice(), g64.total.as_slice(), 1e-3);
        let scale = largest(g64.total.as_slice());
        let limit = bound(WATER_ULPS, scale);
        println!(
            "float32 against float64 all-electron water HF force: {worst:.3e} Ha/Bohr, bound \
             {limit:.3e} ({WATER_ULPS} epsilons of the largest component {scale:.3e}), \
             {flipped} components of the other sign"
        );
        assert!(g32.total.as_slice().iter().all(|v| v.is_finite()));
        assert_eq!(flipped, 0);
        assert!(worst <= limit, "{worst:e} > {limit:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_float32_paw_hartree_fock_force_is_the_float64_force_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let positions = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let wide = integrals(&ctx, &positions, "lda");
        let narrow = integrals_float32(&ctx, &positions, "lda", 1);
        let state64 = solve(&wide, Method::Hf("rhf"), [1, 1]);
        let state32 = {
            let mut o = options();
            o.tolerance = 1e-6;
            narrow.mean_field("rhf", [1, 1], &o).unwrap()
        };
        assert!(state32.converged);
        let g64 = wide.gradient(&state64).unwrap();
        let g32 = narrow.gradient(&state32).unwrap();
        let (worst, flipped) = compare(g32.total.as_slice(), g64.total.as_slice(), 1e-3);
        let scale = largest(g64.total.as_slice());
        let limit = bound(PAW_ULPS, scale);
        println!(
            "float32 against float64 PAW H2 HF force: {worst:.3e} Ha/Bohr, bound {limit:.3e} \
             ({PAW_ULPS} epsilons of the largest component {scale:.3e}), float32 stationarity \
             {:.2e}, {flipped} components of the other sign, {} named terms",
            g32.stationarity.unwrap(),
            g32.terms.len()
        );
        assert!(g32.total.as_slice().iter().all(|v| v.is_finite()));
        assert_eq!(g32.terms.len(), g64.terms.len());
        assert_eq!(flipped, 0);
        assert!(worst <= limit, "{worst:e} > {limit:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The Kohn-Sham force of the PAW H2 molecule in float32 arithmetic from end to end (the
/// Kohn-Sham driver, the grid densities, the kinetic and gradient fields of the meta-GGA, the
/// Poisson solves and the contractions are `f32`), against the float64 force.
#[test]
fn a_float32_paw_r2scan_force_is_the_float64_force_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        // The dataset is the PBE one, as for every meta-GGA reference.
        let positions = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let wide = integrals(&ctx, &positions, "pbe");
        let narrow = integrals_float32(&ctx, &positions, "pbe", 1);
        let state64 = solve(&wide, Method::Ks("r2scan"), [1, 1]);
        let state32 = {
            let mut o = options();
            o.tolerance = 1e-6;
            narrow.kohn_sham("r2scan", [1, 1], false, &o).unwrap()
        };
        assert!(state32.converged);
        let g64 = wide.gradient(&state64).unwrap();
        let g32 = narrow.gradient(&state32).unwrap();
        let (worst, flipped) = compare(g32.total.as_slice(), g64.total.as_slice(), 1e-3);
        let scale = largest(g64.total.as_slice());
        let limit = bound(R2SCAN_ULPS, scale);
        println!(
            "float32 against float64 PAW H2 r2SCAN force: {worst:.3e} Ha/Bohr, bound {limit:.3e} \
             ({R2SCAN_ULPS} epsilons of the largest component {scale:.3e}), {flipped} components \
             of the other sign, {} named terms",
            g32.terms.len()
        );
        assert!(g32.total.as_slice().iter().all(|v| v.is_finite()));
        assert_eq!(g32.terms.len(), g64.terms.len());
        assert_eq!(flipped, 0);
        assert!(worst <= limit, "{worst:e} > {limit:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The spinor Kohn-Sham or Hartree-Fock force of the PAW H2 molecule in float32 arithmetic (the
/// spinor driver, the Pauli-channel fields and potentials, the magnetization term, the Poisson
/// solves and the contractions are `f32`), against the float64 force of the same molecule: the
/// two states' energies agree to `ENERGY_ULPS` epsilons of their size, the force to `ulps`
/// epsilons of its largest component. Prints the measurements beside the bounds.
fn spinor_force_case(label: &str, functional: Option<&str>, ulps: f64) {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let positions = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        // The dataset is the PBE one for a meta-GGA or a hybrid, as for every such reference.
        let dataset = functional.map_or("lda", |name| match name {
            "r2scan" | "hse06" => "pbe",
            other => other,
        });
        let wide = integrals(&ctx, &positions, dataset);
        let narrow = integrals_float32(&ctx, &positions, dataset, 1);
        let mut o = options();
        let state64 = match functional {
            Some(name) => wide.spinor_kohn_sham(name, 2, &o).unwrap(),
            None => wide.mean_field("ghf", [2, 0], &o).unwrap(),
        };
        o.tolerance = 1e-6;
        let state32 = match functional {
            Some(name) => narrow.spinor_kohn_sham(name, 2, &o).unwrap(),
            None => narrow.mean_field("ghf", [2, 0], &o).unwrap(),
        };
        assert!(
            state64.converged && state32.converged,
            "{label}: no convergence"
        );
        let (e64, e32) = (
            state64.electronic_energy,
            f64::from(state32.electronic_energy),
        );
        let energy_bound = ENERGY_ULPS * f64::from(f32::EPSILON) * e64.abs();
        println!(
            "float32 against float64 PAW H2 {label} energy: {:.3e} Ha, bound {energy_bound:.3e} \
             ({ENERGY_ULPS} epsilons of {e64:.6})",
            (e32 - e64).abs()
        );
        assert!((e32 - e64).abs() <= energy_bound);
        let g64 = wide.gradient(&state64).unwrap();
        let g32 = narrow.gradient(&state32).unwrap();
        let (worst, flipped) = compare(g32.total.as_slice(), g64.total.as_slice(), 1e-3);
        let scale = largest(g64.total.as_slice());
        let limit = bound(ulps, scale);
        println!(
            "float32 against float64 PAW H2 {label} force: {worst:.3e} Ha/Bohr, bound {limit:.3e} \
             ({ulps} epsilons of the largest component {scale:.3e}), {flipped} components of the \
             other sign, {} named terms",
            g32.terms.len()
        );
        assert!(g32.total.as_slice().iter().all(|v| v.is_finite()));
        assert_eq!(g32.terms.len(), g64.terms.len());
        assert_eq!(flipped, 0);
        assert!(worst <= limit, "{worst:e} > {limit:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The float32 spinor LDA force.
#[test]
fn a_float32_spinor_lda_force_is_the_float64_force_to_float32_accuracy() {
    spinor_force_case("spinor LDA", Some("lda"), SPINOR_LDA_ULPS);
}

/// The float32 spinor r2SCAN force (the four-branch meta-GGA channels).
#[test]
fn a_float32_spinor_r2scan_force_is_the_float64_force_to_float32_accuracy() {
    spinor_force_case("spinor r2SCAN", Some("r2scan"), SPINOR_R2SCAN_ULPS);
}

/// The float32 spinor HSE06 force: the exact exchange of the spinors' gradient crosses the seam
/// (`MolecularReal::spinor_exchange`) until `Setup::spinor_hybrid` is generic in the scalar.
#[test]
fn a_float32_spinor_hse06_force_is_the_float64_force_to_float32_accuracy() {
    spinor_force_case("spinor HSE06", Some("hse06"), SPINOR_HSE06_ULPS);
}

/// The float32 spinor Hartree-Fock force.
#[test]
fn a_float32_spinor_hartree_fock_force_is_the_float64_force_to_float32_accuracy() {
    spinor_force_case("spinor Hartree-Fock", None, SPINOR_HF_ULPS);
}

/// The one-body and energy-weighted densities (raw atomic orbitals) of the doubly occupied
/// orbitals of a restricted state, with no two-body forms: the input of the fixed-density
/// gradient in the scalar of the calculation.
fn occupied_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &mandacaru_molecular::MeanField<R>,
) -> FixedDensities<R> {
    let m = integrals.m();
    let occupied = state.particles[0];
    let all = &integrals.lowdin * state.model_orbitals.map(|v| v.re);
    let frame = all.columns(0, occupied).into_owned();
    let two = R::constant(2.);
    let mut weighted = DMatrix::zeros(m, m);
    for i in 0..occupied {
        let column = frame.column(i);
        weighted += (column * column.transpose()) * (two * state.energies[0][i]);
    }
    FixedDensities {
        one: (&frame * frame.transpose()) * two,
        weighted,
        frame: DMatrix::zeros(m, 0),
        two: Vec::new(),
        cluster_frame: None,
    }
}

/// The fixed-density gradient of the PAW-LCAO molecule (the contraction `gradient` and the
/// variational force share) at `R`: the wrapper that prepares the model and contracts the
/// densities is the scalar's own, and its float32 gradient is the float64 one to float32
/// accuracy (the densities of each scalar come from its own converged state).
#[test]
fn a_float32_fixed_density_gradient_is_the_float64_one_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let positions = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let wide = integrals(&ctx, &positions, "lda");
        let narrow = integrals_float32(&ctx, &positions, "lda", 1);
        let state64 = solve(&wide, Method::Hf("rhf"), [1, 1]);
        let state32 = {
            let mut o = options();
            o.tolerance = 1e-6;
            narrow.mean_field("rhf", [1, 1], &o).unwrap()
        };
        assert!(state32.converged);
        let g64 = wide
            .fixed_density_gradient(&occupied_densities(&wide, &state64))
            .unwrap();
        let g32 = narrow
            .fixed_density_gradient(&occupied_densities(&narrow, &state32))
            .unwrap();
        let (worst, flipped) = compare(g32.total.as_slice(), g64.total.as_slice(), 1e-3);
        let scale = largest(g64.total.as_slice());
        let limit = bound(FIXED_DENSITY_ULPS, scale);
        println!(
            "float32 against float64 PAW H2 fixed-density gradient: {worst:.3e} Ha/Bohr, bound \
             {limit:.3e} ({FIXED_DENSITY_ULPS} epsilons of the largest component {scale:.3e}), {flipped} \
             components of the other sign, {} named terms",
            g32.terms.len()
        );
        assert!(g32.total.as_slice().iter().all(|v| v.is_finite()));
        assert_eq!(g32.terms.len(), g64.terms.len());
        assert_eq!(flipped, 0);
        assert!(worst <= limit, "{worst:e} > {limit:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The force of a PAW-LCAO supercell, whose engine is generic in the scalar: a float32 supercell
/// (its blocks, columns, one-body matrices, frame, Hartree-Fock state and force all float32) gives
/// the float64 force to float32 accuracy.
#[test]
fn a_float32_paw_supercell_force_is_the_float64_force_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let cell = hydrogen_chain_cell();
        let spacing = (0..3)
            .map(|a| cell.lattice.column(a).norm() / cell.shape[a] as f64)
            .fold(0f64, f64::max);
        let setup = |precision: &str| {
            Arc::new(cells_with_pins_in(
                &ctx, "lda-sr", false, &cell, 1, [0.; 3], "SZ", spacing, precision,
            ))
        };
        let mesh = [1, 1, 1];
        let wide = MolecularIntegrals::paw_supercell(&ctx, setup("float64"), mesh, None).unwrap();
        let narrow =
            MolecularIntegrals::<f32>::paw_supercell_as(&ctx, setup("float32"), mesh, None)
                .unwrap();
        let n = wide.neutral_electrons();
        // The float64 reference is converged tightly; the float32 state at the tolerance its
        // arithmetic can reach.
        let state64 = wide
            .mean_field(
                "rhf",
                [n / 2, n / 2],
                &ScfOptions {
                    tolerance: 1e-10,
                    ..ScfOptions::default()
                },
            )
            .unwrap();
        let state32 = narrow
            .mean_field(
                "rhf",
                [n / 2, n / 2],
                &ScfOptions {
                    tolerance: 1e-6,
                    ..ScfOptions::default()
                },
            )
            .unwrap();
        assert!(state32.converged);
        let g64 = wide.gradient(&state64).unwrap();
        let g32 = narrow.gradient(&state32).unwrap();
        let (worst, flipped) = compare(g32.total.as_slice(), g64.total.as_slice(), 1e-3);
        let scale = largest(g64.total.as_slice());
        let limit = bound(SUPERCELL_ULPS, scale);
        println!(
            "float32 against float64 PAW supercell H2 chain HF force: {worst:.3e} Ha/Bohr, bound \
             {limit:.3e} ({SUPERCELL_ULPS} epsilons of the largest component {scale:.3e}), \
             {flipped} components of the other sign"
        );
        assert!(g32.total.as_slice().iter().all(|v| v.is_finite()));
        assert_eq!(flipped, 0);
        assert!(worst <= limit, "{worst:e} > {limit:e}");

        // The energy-weighted density's terms, the seam of the double-factorized force: the
        // density of the state as the weight, float32 against float64.
        let weight64 = state64.densities[0].map(|v| v.re);
        let weight32 = state32.densities[0].map(|v| v.re);
        let terms64 =
            <f64 as MolecularReal>::supercell_weighted_density_gradient(&wide, &weight64).unwrap();
        let terms32 =
            <f32 as MolecularReal>::supercell_weighted_density_gradient(&narrow, &weight32)
                .unwrap();
        let (worst, flipped) = compare(&terms32, &terms64, 1e-3);
        let scale = largest(&terms64);
        let limit = bound(SUPERCELL_ULPS, scale);
        println!(
            "float32 against float64 supercell energy-weighted density terms: {worst:.3e} \
             Ha/Bohr, bound {limit:.3e} ({SUPERCELL_ULPS} epsilons of {scale:.3e}), \
             {flipped} components of the other sign"
        );
        assert_eq!(flipped, 0);
        assert!(worst <= limit, "{worst:e} > {limit:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A float32 molecule on a periodic supercell runs end to end in float32 (the supercell is no
/// longer a float64-only calculation): its analytic crystal stress is formed in the scalar of the
/// calculation and agrees with the float64 stress to float32 accuracy.
#[test]
fn a_float32_molecule_on_a_paw_supercell_runs_and_its_stress_is_the_float64_stress() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let cell = hydrogen_chain_cell();
        let spacing = (0..3)
            .map(|a| cell.lattice.column(a).norm() / cell.shape[a] as f64)
            .fold(0f64, f64::max);
        let setup = |precision: &str| {
            Arc::new(cells_with_pins_in(
                &ctx, "lda-sr", false, &cell, 1, [0.; 3], "SZ", spacing, precision,
            ))
        };
        let mesh = [1, 1, 1];
        let wide = MolecularIntegrals::paw_supercell(&ctx, setup("float64"), mesh, None).unwrap();
        let narrow =
            MolecularIntegrals::<f32>::paw_supercell_as(&ctx, setup("float32"), mesh, None)
                .unwrap();
        let n = wide.neutral_electrons();
        let run = |tolerance: f64| ScfOptions {
            tolerance,
            ..ScfOptions::default()
        };
        let state64 = wide.mean_field("rhf", [n / 2, n / 2], &run(1e-10)).unwrap();
        let state32 = narrow
            .mean_field("rhf", [n / 2, n / 2], &run(1e-6))
            .unwrap();
        assert!(state32.converged);
        let s64 = wide.stress(&state64).unwrap().voigt();
        let s32 = narrow.stress(&state32).unwrap().voigt();
        let scale = largest(&s64);
        for (a, b) in s32.iter().zip(&s64) {
            assert!(a.is_finite());
            // The comparison of the two precisions is the test's own arithmetic.
            assert!(
                (f64::from(*a) - b).abs() <= 1e-3 * scale,
                "float32 stress {a:e} against float64 {b:e} (largest {scale:e})"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
