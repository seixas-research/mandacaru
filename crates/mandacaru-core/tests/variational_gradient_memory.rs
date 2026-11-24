//! The memory of the analytic variational force (FF-2): the force adds no stored object above
//! the factors the energy calculation already holds.
//!
//! * `water_energy_peak_rss` and `water_energy_and_force_peak_rss` are the two halves of the 1.3x
//!   rule: run each alone in a fresh process under `/usr/bin/time -l` on the test binary (not on
//!   `cargo`), and compare the two `maximum resident set size` lines. The energy half is the SCF
//!   and the active-space solve of the water test of `variational_forces`; the force half adds
//!   the analytic gradient of the solved state. Measured after FF-2b (two runs each, `/usr/bin/time
//!   -l`): energy 36.0 and 36.3 MB, energy and force 44.7 and 44.5 MB, 1.24 and 1.23 (the 1.3x
//!   rule met; FF-2 left it at 1.46).
//! * Needs `MANDACARU_PAW_PATH` (the shipped `lda-sr` set).
mod paw_forces_support;
mod paw_molecular_support;

use mandacaru_core::{
    molecular::response,
    paw::molecular::Arrays,
    quantum::{lagrangian::Ansatz, SolveOptions},
    Context,
};
use paw_forces_support::synthetic::{solve, Method};
use paw_molecular_support::{analytic_shells, dataset, molecule};

/// Water on the shipped `lda-sr` set with six MP2 active orbitals: the SCF, the active model and
/// the ADAPT solve; with `force`, also the analytic gradient of the solved state.
fn water(force: bool) {
    let ctx = Context::new(Some(4), 1536 << 20).unwrap();
    {
        let mut arrays = Arrays::new();
        let mut species = Vec::new();
        for element in ["O", "H"] {
            let data = dataset::read(&ctx, "lda-sr", element);
            species.push(dataset::species(&ctx, &mut arrays, &data));
        }
        let particles = dataset::neutral(&ctx, "lda-sr", &["O", "H", "H"], [4, 4]);
        let positions = [
            [0.11, 0.07, 0.12],
            [1.55, 0.04, -0.93],
            [-1.43, -0.05, -0.97],
        ];
        let base = molecule(
            &ctx,
            &[8, 1, 1],
            &positions,
            12.,
            0.5,
            (species, vec![0, 1, 1], arrays),
            "raw",
            &analytic_shells(&[0, 1, 2]),
        );
        let state = solve(&base, Method::Hf("rhf"), particles);
        let model = std::sync::Arc::new(
            state
                .active_model(
                    &base,
                    r#"{"orbitals": 6, "method": "mp2", "frozen": "auto"}"#,
                )
                .unwrap(),
        );
        let problem = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let solved = problem
            .solve(
                &SolveOptions {
                    adapt: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        println!(
            "energy {:.12} Ha, reserved peak after the solve {:.1} MB, basis {}",
            solved.energy,
            ctx.memory_peak() as f64 / 1048576.,
            base.m()
        );
        if force {
            let theta: Vec<f64> = solved
                .parameters
                .iter()
                .enumerate()
                .map(|(k, t)| t + 0.01 * ((k + 1) as f64).cos())
                .collect();
            let prepared = problem
                .prepare_state(&solved.indices, &theta, true)
                .unwrap();
            let ansatz = Ansatz {
                indices: &solved.indices,
                parameters: &theta,
                product_form: true,
            };
            let analytic = response::gradient(
                &base,
                &state,
                &model,
                &problem,
                prepared.complex128().unwrap(),
                &response::Options {
                    ansatz: Some(ansatz),
                    ..Default::default()
                },
            )
            .unwrap();
            println!(
                "force on {} components, {} forms, reserved peak after the force {:.1} MB",
                analytic.gradient.as_slice().len(),
                analytic.forms,
                ctx.memory_peak() as f64 / 1048576.
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "needs MANDACARU_PAW_PATH; run alone in a fresh process under /usr/bin/time -l on the test binary: variational_gradient_memory --ignored --exact water_energy_peak_rss"]
fn water_energy_peak_rss() {
    water(false);
}

#[test]
#[ignore = "needs MANDACARU_PAW_PATH; run alone in a fresh process under /usr/bin/time -l on the test binary: variational_gradient_memory --ignored --exact water_energy_and_force_peak_rss"]
fn water_energy_and_force_peak_rss() {
    water(true);
}
