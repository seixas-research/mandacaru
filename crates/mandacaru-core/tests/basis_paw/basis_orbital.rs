//! A tabulated orbital sharing the spline sample of its point with the orbitals asked after it:
//! the value and the gradient are bit for bit the unshared ones.
use mandacaru_basis::{Orbital, Radial, RadialMemo};
use mandacaru_math::{spline::Cubic, Context};
use std::sync::Arc;

fn table(ctx: &Context, first: f64, last: f64, n: usize, l: i32) -> Arc<Cubic> {
    // A table stored to ten digits, as the datasets are: the knots are almost, not exactly, uniform.
    let knots: Vec<f64> = (0..n)
        .map(|i| ((first + (last - first) * i as f64 / (n - 1) as f64) * 1e10).round() / 1e10)
        .collect();
    let values: Vec<f64> = knots
        .iter()
        .map(|r| r.powi(l) * (-(0.7 + 0.1 * l as f64) * r).exp() + 0.01 * (3. * r).sin())
        .collect();
    Arc::new(
        Cubic::new(
            ctx,
            ctx.copy_slice(&knots).unwrap(),
            ctx.copy_slice(&values).unwrap(),
        )
        .unwrap(),
    )
}

/// The orbitals of two atoms: per atom an s shell, two p shells (two tables) and a d shell, every
/// `m` of each, the shells of one atom on one center and sharing one table.
fn orbitals(ctx: &Context) -> Vec<Orbital> {
    let shells = [
        (0, table(ctx, 0.01, 6., 600, 0)),
        (1, table(ctx, 0.01, 6., 600, 1)),
        (1, table(ctx, 0.5, 4., 400, 1)),
        (2, table(ctx, 0.01, 5., 500, 2)),
    ];
    let mut out = Vec::new();
    for (atom, center) in [[0.1, -0.2, 0.3], [1.4, 0.5, -0.6]].into_iter().enumerate() {
        for (l, radial) in &shells {
            for m in -(*l as i32)..=*l as i32 {
                out.push(Orbital {
                    atom,
                    l: *l,
                    m,
                    center,
                    radial: Radial::Tabulated(radial.clone()),
                });
            }
        }
    }
    out
}

/// Points on the centers, inside the first node of a table, on a node, between nodes, at the
/// cutoff of the short table and beyond the others.
fn points() -> Vec<[f64; 3]> {
    let mut points = vec![
        [0.1, -0.2, 0.3],
        [1.4, 0.5, -0.6],
        [0.1 + 1e-14, -0.2, 0.3],
        [0.1 + 0.004, -0.2 + 0.003, 0.3],
        [0.1 + 0.3, -0.2, 0.3 - 0.4],
        [0.1 + 0.5, -0.2, 0.3],
        [0.1, -0.2 + 4., 0.3],
        [0.1, -0.2 + 4. + 1e-9, 0.3],
        [0.1 + 5., -0.2, 0.3],
        [0.1 + 7., -0.2, 0.3],
        [1.4 - 1.2, 0.5 + 0.9, -0.6 + 0.2],
    ];
    for k in 0..40 {
        let t = k as f64;
        points.push([
            0.3 * t.sin() * 6.,
            0.2 * (1.7 * t).cos() * 7.,
            0.1 * (0.9 * t).sin() * 9.,
        ]);
    }
    points
}

#[test]
fn a_shared_spline_sample_gives_the_bits_of_an_unshared_one() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let orbitals = orbitals(&ctx);
    let mut memo = RadialMemo::default();
    for point in points() {
        // The orbitals of a point in turn, as a task visits them: the value pass, the gradient
        // pass, then each orbital's value and gradient together.
        for orbital in &orbitals {
            assert_eq!(
                orbital.evaluate_with(point, &mut memo).to_bits(),
                orbital.evaluate(point).to_bits(),
                "value of l = {}, m = {} at {point:?}",
                orbital.l,
                orbital.m
            );
        }
        for orbital in &orbitals {
            let shared = orbital.gradient_with(point, &mut memo).map(f64::to_bits);
            let alone = orbital.gradient(point).map(f64::to_bits);
            assert_eq!(
                shared, alone,
                "gradient of l = {}, m = {} at {point:?}",
                orbital.l, orbital.m
            );
        }
        for orbital in &orbitals {
            let value = orbital.evaluate_with(point, &mut memo);
            let gradient = orbital.gradient_with(point, &mut memo);
            assert_eq!(value.to_bits(), orbital.evaluate(point).to_bits());
            assert_eq!(
                gradient.map(f64::to_bits),
                orbital.gradient(point).map(f64::to_bits)
            );
        }
    }
}
