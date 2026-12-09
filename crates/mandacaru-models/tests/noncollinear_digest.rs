//! The float64 noncollinear exchange-correlation on a small grid, as the bit patterns of its
//! energy and of the sums of its potentials, gradients and fluxes, for LDA, PBE, PBE with rVV10
//! and r2SCAN: the numbers the generic scalar of the grid layer must leave exactly as they were.
use mandacaru_math::{Context, SpatialGrid};
use mandacaru_models::grid_xc::Stencil;
use mandacaru_models::noncollinear_xc::{evaluate_meta_on, evaluate_on};

const SHAPE: [usize; 3] = [10, 9, 8];

/// The seven-digit value of 2 pi the pinned digests were recorded with. It is deliberately not
/// `TAU`: the fields are fixtures whose bits the digests fix, so the literal must not change.
#[allow(clippy::approx_constant)]
const TWO_PI_FIXTURE: f64 = 6.2831853;

/// Smooth fields `[n | m_x | m_y | m_z]` with a magnetization that exceeds the charge in places
/// (so a frame density clamps) and a charge that is nowhere negative.
fn pauli() -> Vec<f64> {
    let n = SHAPE.iter().product::<usize>();
    let mut out = vec![0.; 4 * n];
    for k in 0..n {
        let (i, j, l) = (
            k / (SHAPE[1] * SHAPE[2]),
            (k / SHAPE[2]) % SHAPE[1],
            k % SHAPE[2],
        );
        let (x, y, z) = (i as f64 / 10., j as f64 / 9., l as f64 / 8.);
        let phase = TWO_PI_FIXTURE * (x + 0.7 * y - 0.3 * z);
        out[k] = 0.06 * (1.2 + phase.sin() * (TWO_PI_FIXTURE * y).cos());
        out[n + k] = 0.05 * (phase + 0.4).cos();
        out[2 * n + k] = 0.04 * (TWO_PI_FIXTURE * (z + x)).sin();
        out[3 * n + k] = 0.03 * (1. + (TWO_PI_FIXTURE * y).sin());
    }
    out
}

fn tau() -> Vec<f64> {
    let n = SHAPE.iter().product::<usize>();
    let fields = pauli();
    let mut out = vec![0.; 4 * n];
    for k in 0..n {
        out[k] = 0.4 * fields[k] + 0.01;
        for a in 1..4 {
            out[a * n + k] = 0.02 * fields[a * n + k];
        }
    }
    out
}

fn bits(values: &[f64]) -> u64 {
    values.iter().fold(0., |sum, v| sum + v).to_bits()
}

fn grid() -> SpatialGrid {
    SpatialGrid::new(
        SHAPE,
        [0.; 3],
        [0.6, 0., 0., 0., 0.6, 0., 0., 0., 0.6],
        false,
    )
    .unwrap()
}

fn lifted(name: &str) -> String {
    let ctx = Context::new(Some(2), 1 << 28).unwrap();
    let grid = grid();
    let fields = pauli();
    let found = {
        let lifted =
            evaluate_on(&ctx, &grid, &mut Stencil(&grid), &fields, name, false, true).unwrap();
        format!(
            "energy {:016x} potentials {:016x} gradients {:016x} flux {:016x} source {:016x}",
            lifted.energy.to_bits(),
            bits(lifted.potentials.as_slice()),
            lifted.gradients.as_ref().map_or(0, |g| bits(g.as_slice())),
            lifted.flux.as_ref().map_or(0, |g| bits(g.as_slice())),
            lifted
                .nonlocal_source
                .as_ref()
                .map_or(0, |s| bits(s.density.as_slice()) ^ bits(s.sigma.as_slice())),
        )
    };
    assert_eq!(ctx.memory_used(), 0);
    found
}

fn meta(name: &str) -> String {
    let ctx = Context::new(Some(2), 1 << 28).unwrap();
    let grid = grid();
    let (fields, tau) = (pauli(), tau());
    let found = {
        let lifted = evaluate_meta_on(
            &ctx,
            &grid,
            &mut Stencil(&grid),
            (&fields, &tau, None),
            name,
            (false, true),
        )
        .unwrap();
        format!(
            "energy {:016x} potentials {:016x} kinetic {:016x} gradients {:016x} flux {:016x} \
             source {:016x}",
            lifted.energy.to_bits(),
            bits(lifted.potentials.as_slice()),
            bits(lifted.kinetic.as_slice()),
            bits(lifted.gradients.as_slice()),
            bits(lifted.flux.as_slice()),
            lifted
                .nonlocal_source
                .as_ref()
                .map_or(0, |s| bits(s.density.as_slice()) ^ bits(s.sigma.as_slice())),
        )
    };
    assert_eq!(ctx.memory_used(), 0);
    found
}

#[test]
fn the_float64_lda_lift_has_its_recorded_digest() {
    assert_eq!(
        lifted("lda"),
        "energy c012d49bd359c3cc potentials c074ff1ad948d78e gradients \
         0000000000000000 flux 0000000000000000 source 0000000000000000"
    );
}

#[test]
fn the_float64_pbe_lift_has_its_recorded_digest() {
    assert_eq!(
        lifted("pbe"),
        "energy c0133308a1bcef1d potentials c0750cbfa9b00185 gradients \
         bcd7a00000000000 flux 3fe3fb142632062a source 0000000000000000"
    );
}

#[test]
fn the_float64_rvv10_lift_has_its_recorded_digest() {
    assert_eq!(
        lifted("pbe+rvv10"),
        "energy c01309a9c71b119f potentials c074eba0b839d23a gradients \
         bcf6d80000000000 flux 3fe40ca8aacdcf8b source 004e662c5390095d"
    );
}

#[test]
fn the_float64_meta_lift_has_its_recorded_digest() {
    assert_eq!(
        meta("r2scan"),
        "energy c0144e2a5e7e2be4 potentials c076d8ae01ba4209 kinetic 40368ca04dfc9451 \
         gradients bcd7a00000000000 flux 3ff5f6928cf9fc47 source 0000000000000000"
    );
}

#[test]
fn the_float64_meta_rvv10_lift_has_its_recorded_digest() {
    assert_eq!(
        meta("r2scan+rvv10"),
        "energy c0143cf30c7b4120 potentials c076ca689b14ede1 kinetic 40368ca04dfc9451 \
         gradients bcf6d80000000000 flux 3ff5f9203bc68e66 source 004e662c5390095d"
    );
}

/// The float32 instance of the grid layer against float64 on the same fields: the distances are
/// printed, and the test fails only on an error, a non-finite number or a wrong sign.
#[test]
fn the_float32_lift_runs_and_reports_its_distance_from_float64() {
    let ctx = Context::new(Some(2), 1 << 28).unwrap();
    let grid = grid();
    let (fields, tau) = (pauli(), tau());
    let narrow = |values: &[f64]| values.iter().map(|v| *v as f32).collect::<Vec<_>>();
    let (fields32, tau32) = (narrow(&fields), narrow(&tau));
    for name in ["lda", "pbe", "pbe+rvv10"] {
        let wide = evaluate_on(
            &ctx,
            &grid,
            &mut Stencil(&grid),
            &fields,
            name,
            false,
            false,
        )
        .unwrap();
        let low = evaluate_on(
            &ctx,
            &grid,
            &mut Stencil(&grid),
            &fields32,
            name,
            false,
            false,
        )
        .unwrap();
        let worst = wide
            .potentials
            .as_slice()
            .iter()
            .zip(low.potentials.as_slice())
            .map(|(a, b)| (a - f64::from(*b)).abs())
            .fold(0., f64::max);
        println!(
            "FLOAT32 {name}: dE {:.3e} Ha, largest potential difference {worst:.3e}",
            f64::from(low.energy) - wide.energy
        );
        assert!(low.energy.is_finite() && low.energy < 0.);
    }
    for name in ["r2scan", "r2scan+rvv10"] {
        let wide = evaluate_meta_on(
            &ctx,
            &grid,
            &mut Stencil(&grid),
            (&fields, &tau, None),
            name,
            (false, true),
        )
        .unwrap();
        let low = evaluate_meta_on(
            &ctx,
            &grid,
            &mut Stencil(&grid),
            (&fields32, &tau32, None),
            name,
            (false, true),
        )
        .unwrap();
        println!(
            "FLOAT32 {name}: dE {:.3e} Ha",
            f64::from(low.energy) - wide.energy
        );
        assert!(low.energy.is_finite() && low.energy < 0.);
    }
    assert_eq!(ctx.memory_used(), 0);
}
