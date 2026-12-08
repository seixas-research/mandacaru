//! The generic leaves of `Crystal<R>` at float32: a crystal built in `f32` from the float64
//! setup ([`PeriodicSetup::build_in`]) evaluates its exchange-correlation terms on its own
//! initial density, and the energy and potential are compared with the float64 crystal's. The
//! distances are printed; the test fails only on an error, a non-finite number or a wrong sign.
//! Needs `MANDACARU_PAW_PATH`.
#[path = "../../mandacaru-core/tests/common/setup_support/mod.rs"]
mod setup_support;

use mandacaru_math::{fft::Fft3, Context};
use mandacaru_periodic::{fields, setup::parse::create_setup};

#[test]
fn a_float32_crystal_evaluates_its_exchange_correlation_near_the_float64_one() {
    for name in ["si_crystal", "h2_skew_pbe", "h_spin_lda"] {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        {
            let (input, datasets) = setup_support::fixture_spec(name).input(&ctx);
            let setup = create_setup(&ctx, input, datasets).unwrap();
            let wide = setup.build(&ctx).unwrap();
            let low = setup.build_in::<f32>(&ctx).unwrap();
            let shape = wide.grid.index.shape();
            let spins = wide.field_channels();
            // The charge split between the spin channels, 60 and 40 percent, where there are two.
            let rho: Vec<f64> = match spins {
                2 => wide
                    .initial
                    .as_slice()
                    .iter()
                    .map(|v| 0.6 * v)
                    .chain(wide.initial.as_slice().iter().map(|v| 0.4 * v))
                    .collect(),
                _ => wide.initial.as_slice().to_vec(),
            };
            let rho32: Vec<f32> = rho.iter().map(|v| *v as f32).collect();
            let one = fields::evaluate(
                &wide,
                &mut Fft3::<f64>::new(&ctx, shape).unwrap(),
                &rho,
                None,
                spins,
            )
            .unwrap();
            let two = fields::evaluate_in(
                &low,
                &mut Fft3::<f32>::new(&ctx, shape).unwrap(),
                &rho32,
                None,
                spins,
            )
            .unwrap();
            let worst = one
                .potential
                .as_slice()
                .iter()
                .zip(two.potential.as_slice())
                .map(|(a, b)| (a - f64::from(*b)).abs())
                .fold(0., f64::max);
            println!(
                "FLOAT32 {name}: dExc {:.3e} Ha, largest potential difference {worst:.3e}",
                f64::from(two.energy) - one.energy
            );
            assert!(two.energy.is_finite() && two.energy < 0., "{name}");
            assert!(two.potential.as_slice().iter().all(|v| v.is_finite()));
        }
        assert_eq!(ctx.memory_used(), 0, "{name}");
    }
}
