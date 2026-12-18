//! The generator's reference atom retries a step that does not converge
//! (`paw::generate::reference::solve_with_retries`): protactinium PBE sloshes charge between its
//! near-degenerate 5f and 6d at the generator's mixing and never converges in 600 iterations,
//! while a smaller step converges it. The test uses a light atom whose first step is too small to
//! settle in the iteration cap, so the retry is the one that converges.
use mandacaru_math::Context;
use mandacaru_models::{
    atom::{solve_model, Atom, AtomModel, AtomOptions},
    configuration::JShares,
    relativity::Treatment,
};
use mandacaru_paw::generate::reference::solve_with_retries;
use std::cell::Cell;

fn neon(ctx: &Context, mixing: f64, cap: usize) -> Atom {
    let options = AtomOptions {
        points: 2000,
        r_max: 18.,
        max_iterations: cap,
        tolerance: 1e-7,
        mixing,
    };
    let model = AtomModel {
        functional: "lda".to_string(),
        relativity: Treatment::Scalar,
        j_shares: JShares::Proportional,
    };
    solve_model(ctx, 10, &options, &model, None, None).unwrap()
}

#[test]
fn a_step_that_does_not_converge_is_retried_with_the_next_and_a_converged_one_is_kept() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cap = 60;
    let calls = Cell::new(0);
    let solve = |mixing: f64| {
        calls.set(calls.get() + 1);
        Ok(neon(&ctx, mixing, cap))
    };
    // A step of 0.005 does not settle in 60 iterations; 0.4 does.
    let slow = neon(&ctx, 0.005, cap);
    assert!(
        !slow.converged,
        "the first step must fail for the retry to matter"
    );
    let fast = neon(&ctx, 0.4, cap);
    assert!(fast.converged, "the retry step must converge in the cap");
    let retried = solve_with_retries(0.005, &[0.001, 0.4], &solve).unwrap();
    assert!(retried.converged);
    assert_eq!(
        calls.get(),
        3,
        "first, the retry that fails, the retry that converges"
    );
    assert_eq!(retried.energy, fast.energy);

    // A first step that converges is returned as it was, with no retry.
    calls.set(0);
    let kept = solve_with_retries(0.4, &[0.1], &solve).unwrap();
    assert_eq!(calls.get(), 1);
    assert_eq!(kept.energy, fast.energy);

    // When none converges the first atom comes back, unconverged, so the caller refuses it (a
    // cap of three iterations settles no step).
    let starved = |mixing: f64| Ok(neon(&ctx, mixing, 3));
    let none = solve_with_retries(0.005, &[0.002, 0.4], &starved).unwrap();
    assert!(!none.converged);
    assert_eq!(none.energy, neon(&ctx, 0.005, 3).energy);
}
