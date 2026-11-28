//! The center derivative of the projections (`G_C = dC/dc`) and of the short-range local
//! matrices of the periodic setup, and the analytic slope of a smooth core
//! (`periodic::setup::pulay`). The gates are central differences of the quantities themselves
//! with the atom's functions, projectors and quadrature spheres moved together (the identities
//! the force engine uses), and the end-to-end derivative of a trace against a random density.
//! Needs `MANDACARU_PAW_PATH`.
use crate::setup_gradients_support;
use crate::setup_pulay_support;
use crate::setup_shells_support;

use mandacaru_math::spline::Cubic;
use mandacaru_paw::fields::place;
use mandacaru_periodic::{
    setup::fields::core_table, setup::pulay::core_gradient, setup::pulay::mesh_dot,
    setup::pulay::Matrix,
};
use num_complex::Complex64;
use setup_gradients_support::context;
use setup_pulay_support::*;
use setup_shells_support::dataset;

const GATE: f64 = 1e-8;
const H: f64 = 2e-4;
/// The step of the core's central differences. A real table has a knot every 0.006 Bohr and its
/// spline has third-derivative jumps (the ten digits of the data), so the difference of the placed
/// core has an error that falls as the step squared: a smaller step than the others'.
const CORE_STEP: f64 = 5e-5;

#[test]
fn the_core_gradient_equals_the_center_derivative_of_the_placed_core() {
    let ctx = context();
    let fx = Fixture::new(&ctx, "si");
    // A smooth, non-spherically-trivial radial core on a table that starts at the first node.
    let r: Vec<f64> = (0..400).map(|i| 0.01 + 0.015 * i as f64).collect();
    let core: Vec<f64> = r
        .iter()
        .map(|x| (1. + 0.3 * x) * (-x * x / 0.8).exp())
        .collect();
    // The table's slope: the spline against the analytic derivative of the function it holds.
    let profile = Cubic::new(
        &ctx,
        ctx.copy_slice(&r).unwrap(),
        ctx.copy_slice(&core).unwrap(),
    )
    .unwrap();
    for &x in &[0.3f64, 1.1, 2.7, 4.2] {
        let analytic = (0.3 - 2. * x * (1. + 0.3 * x) / 0.8) * (-x * x / 0.8).exp();
        assert!((profile.value_slope(x).1 - analytic).abs() < 1e-6);
    }
    check_core(&ctx, &fx, &r, &core);
}

/// E5 on a real table: the smooth core a shipped dataset was unscreened with, for the first of
/// these species that carries one (a species without a core contributes nothing to E5).
#[test]
fn the_core_gradient_of_a_shipped_dataset_core_equals_the_center_derivative() {
    let ctx = context();
    // A core is compact: a finer grid than the recorded one puts nodes inside it.
    let fx = Fixture::with_shape(&ctx, "si", Some([48, 48, 48]));
    let mut checked = Vec::new();
    for symbol in ["Si", "Al", "Cu", "Ni", "Fe", "Zn", "Ge", "Ga"] {
        let ds = dataset(&ctx, "lda-sr", symbol);
        let source = ds.nlcc.source.clone().unwrap_or_default();
        let Some(smooth) =
            core_table(ds.nlcc.applied, &source, ds.smooth_core_density.as_slice()).unwrap()
        else {
            continue;
        };
        let top = smooth.iter().fold(0f64, |a, v| a.max(v.abs()));
        let reach = ds.r.as_slice()[smooth.iter().rposition(|v| v.abs() > 1e-8 * top).unwrap()];
        println!(
            "{symbol}: smooth core max {top:.3e}, reach {reach:.2} Bohr, r_nlcc {:?}",
            ds.nlcc.r_nlcc
        );
        check_core(&ctx, &fx, ds.r.as_slice(), smooth);
        checked.push(symbol);
    }
    println!("shipped smooth cores checked: {checked:?}");
    assert!(
        !checked.is_empty(),
        "no shipped species of the list carries a smooth core"
    );
}

/// `core_gradient` of the radial table `(r, core)` against the central difference of the placed
/// core with the center moved, on the Si grid, for every axis.
fn check_core(ctx: &mandacaru_math::Context, fx: &Fixture, r: &[f64], core: &[f64]) {
    let mesh = fx.mesh(ctx);
    let profile = Cubic::new(
        ctx,
        ctx.copy_slice(r).unwrap(),
        ctx.copy_slice(core).unwrap(),
    )
    .unwrap();
    let center = [1.7, 2.3, 0.9];
    for axis in 0..3 {
        let field = |d: f64| {
            let mut c = center;
            c[axis] += d;
            Matrix::from_column_slice(
                mesh.len(),
                1,
                &place(ctx, &fx.grid, &profile, &[c])
                    .unwrap()
                    .as_slice()
                    .iter()
                    .map(|v| Complex64::new(*v, 0.))
                    .collect::<Vec<_>>(),
            )
        };
        let fd = central(CORE_STEP, &mut |d| field(d));
        let got = core_gradient(ctx, &fx.grid, r, core, center, axis).unwrap();
        let want = Matrix::from_column_slice(
            mesh.len(),
            1,
            &got.as_slice()
                .iter()
                .map(|v| Complex64::new(*v, 0.))
                .collect::<Vec<_>>(),
        );
        let error = gap(&fd, &want);
        println!(
            "core gradient axis {axis}: {error:.2e} (peak {:.2e})",
            peak(&want)
        );
        assert!(error < GATE, "axis {axis}: {error:.2e}");
        // Non-vacuous: the sampled gradient is a fraction of the table's own scale.
        let scale = core.iter().fold(0f64, |a, v| a.max(v.abs()));
        assert!(
            peak(&want) > 1e-3 * scale,
            "axis {axis}: {:.2e}",
            peak(&want)
        );
        // Controls: the opposite sign, and another axis' field.
        assert!(gap(&fd, &(-&want)) > 100. * GATE);
        let other = core_gradient(ctx, &fx.grid, r, core, center, (axis + 1) % 3).unwrap();
        let other = Matrix::from_column_slice(
            mesh.len(),
            1,
            &other
                .as_slice()
                .iter()
                .map(|v| Complex64::new(*v, 0.))
                .collect::<Vec<_>>(),
        );
        assert!(gap(&fd, &other) > 100. * GATE);
        // A center one lattice vector away is the same atom.
        let shifted = [
            center[0] + fx.lattice[(0, 0)],
            center[1] + fx.lattice[(1, 0)],
            center[2] + fx.lattice[(2, 0)],
        ];
        let again = core_gradient(ctx, &fx.grid, r, core, shifted, axis).unwrap();
        let worst = got
            .as_slice()
            .iter()
            .zip(again.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(worst < 1e-12 * peak(&want), "periodic image: {worst:.2e}");
        // `<v|d rho>` is the mesh dot product, and the derivative of `<v|rho>` for a fixed v.
        let v = rough_potential(mesh.len());
        let dot = mesh_dot(&mesh, &v, got.as_slice()).unwrap();
        let energy = |d: f64| {
            let mut c = center;
            c[axis] += d;
            let rho = place(ctx, &fx.grid, &profile, &[c]).unwrap();
            Matrix::from_element(
                1,
                1,
                Complex64::new(mesh_dot(&mesh, &v, rho.as_slice()).unwrap(), 0.),
            )
        };
        let fd_dot = central(H, &mut |d| energy(d))[(0, 0)].re;
        assert!(
            (dot - fd_dot).abs() < GATE * dot.abs().max(1e-3),
            "axis {axis}"
        );
    }
}
