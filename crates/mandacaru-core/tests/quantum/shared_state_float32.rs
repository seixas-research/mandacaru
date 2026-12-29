//! A float32 state split across ranks: the growth run of one process, to float32 rounding.
use crate::shared_state_support::{adapt, group, FREE};
use mandacaru_algebra::{Encoding, Operator};
use mandacaru_communications::{Ranks, Transport};
use mandacaru_math::Context;
use mandacaru_quantum::{shared::SharedProblem, solver::Space, QuantumProblem, SolveOptions};
use num_complex::Complex;

/// A half-filled four-site Hubbard chain (t = 1, U = 2) in float32.
fn hubbard(ctx: &Context, space: Space) -> QuantumProblem<f32> {
    let encoding = Encoding::new("jordan_wigner", 8, [2, 2]).unwrap();
    let mut h = Operator::<f32>::new(ctx, 8, &[]).unwrap();
    let mut add = |ladders: &[(usize, bool)], value: f32| {
        let term = encoding.monomial::<f32>(ctx, ladders).unwrap();
        h = h.add(ctx, &term, Complex::new(value, 0.)).unwrap();
    };
    for spin in 0..2 {
        for i in 0..3 {
            let (a, b) = (i + spin * 4, i + 1 + spin * 4);
            add(&[(a, true), (b, false)], -1.);
            add(&[(b, true), (a, false)], -1.);
        }
    }
    for i in 0..4 {
        add(&[(i, true), (i, false), (i + 4, true), (i + 4, false)], 2.);
    }
    QuantumProblem::new_in(ctx, encoding, h, space, false, true).unwrap()
}

#[test]
fn a_float32_state_on_two_ranks_ends_with_the_bits_of_one_process() {
    let base = adapt(3);
    let options = SolveOptions::<f32> {
        adapt: true,
        trotter: true,
        max_growth: base.max_growth,
        gradient_tolerance: Some(1e-3),
        sparse_kernels: false,
        ..Default::default()
    };
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let whole = hubbard(&ctx, Space::Register)
        .solve(&options, None)
        .unwrap();
    let runs = group(2)
        .run(|rank| {
            let built = hubbard(rank.context(), FREE);
            let run = SharedProblem::new(&built, Ranks::on(rank))?.solve(&options)?;
            Ok((run.energy, run.indices))
        })
        .unwrap();
    // Every rank ends with the same bits; against one process the float32 sums may round
    // differently, by a few epsilons of the Hamiltonian's largest energies (4 t here).
    for (energy, indices) in &runs {
        println!("rank {energy} against whole {}", whole.energy);
        assert_eq!(indices, &whole.indices);
        assert_eq!(energy.to_bits(), runs[0].0.to_bits());
        assert!((energy - whole.energy).abs() <= 16. * f32::EPSILON * 4.);
    }
}
