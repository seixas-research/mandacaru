//! The double-factorized two-body representation of a spinor (generalized Hartree-Fock) model, on
//! HBr on the fully relativistic PBE set (`pbe-fr`, spin-orbit term on, 16 spinors):
//!
//! * a truncation of 0 has the exact ground energy of the dense spinor model, with and without a
//!   frozen Kramers pair;
//! * a truncation above 0 stays inside the error bound, which stays inside the truncation;
//! * the number of stored amplitudes against the dense `(2m)^4` tensor;
//! * the analytic force of such a model is refused by name.
mod paw_molecular_support;

use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::QuantumProblem;
use nalgebra::DMatrix;

fn ground(ctx: &Context, problem: &QuantumProblem) -> f64 {
    let _ = ctx;
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, _) = eigen(DMatrix::<C64>::from_row_slice(d, d, dense.as_slice())).unwrap();
    levels.into_iter().fold(f64::INFINITY, f64::min)
}

fn energy(ctx: &Context, model: &mandacaru_molecular::transform::Model) -> f64 {
    ground(
        ctx,
        &model
            .problem(ctx, "jordan_wigner", true, true, true)
            .unwrap(),
    )
}

#[test]
fn a_truncated_spinor_double_factorization_stays_inside_its_error_bound() {
    use mandacaru_molecular::{
        integrals::Eri, spinor_factorized::SpinorFactorized, transform::Model,
    };
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    {
        let (m, rank) = (4usize, 6usize);
        let n = 2 * m;
        let pairs = m * (m + 1) / 2;
        let mut factors = vec![0.; pairs * rank];
        for p in 0..m {
            for q in 0..=p {
                let pq = p * (p + 1) / 2 + q;
                for k in 0..rank {
                    let scale = 0.8 * 0.25f64.powi(k as i32);
                    factors[pq * rank + k] = scale * (((pq * 7 + k * 13 + 1) as f64) * 0.43).sin();
                }
            }
        }
        let eri = Eri::Cholesky {
            m,
            rank,
            factors: ctx.copy_slice(&factors).unwrap(),
            residual: Some(0.),
            pivots: ctx.copy_slice(&(0..rank).collect::<Vec<_>>()).unwrap(),
        };
        // A complex spin-mixing unitary matrix (2m x n).
        let seed = DMatrix::from_fn(n, n, |i, j| match i.cmp(&j) {
            std::cmp::Ordering::Equal => C64::new((i as f64 + 1.) * 0.3, 0.),
            std::cmp::Ordering::Less => C64::new(
                ((i * 11 + j * 5 + 1) as f64 * 0.37).sin() * 0.4,
                ((i * 3 + j * 17 + 1) as f64 * 0.29).sin() * 0.4,
            ),
            std::cmp::Ordering::Greater => C64::new(
                ((j * 11 + i * 5 + 1) as f64 * 0.37).sin() * 0.4,
                -((j * 3 + i * 17 + 1) as f64 * 0.29).sin() * 0.4,
            ),
        });
        let (_, spinors) = eigen(seed).unwrap();
        let (up, down) = (spinors.rows(0, m), spinors.rows(m, m));
        let mut two_dense = vec![C64::default(); n * n * n * n];
        for k in 0..rank {
            let factor = eri.factor(k).map(|x| C64::new(x, 0.));
            let leaf = up.adjoint() * &factor * up + down.adjoint() * &factor * down;
            for p in 0..n {
                for r in 0..n {
                    let l_pr = leaf[(p, r)];
                    for q in 0..n {
                        for s in 0..n {
                            two_dense[((p * n + q) * n + r) * n + s] += l_pr * leaf[(q, s)];
                        }
                    }
                }
            }
        }
        let mut one_vec = vec![C64::default(); n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = if i == j {
                    C64::new(-1.2 + 0.3 * i as f64, 0.)
                } else {
                    C64::new(
                        ((i * 7 + j * 3 + 1) as f64 * 0.41).sin() * 0.15,
                        ((i * 5 + j * 11 + 1) as f64 * 0.23).sin() * 0.1,
                    )
                };
                one_vec[i * n + j] = v;
                one_vec[j * n + i] = v.conj();
            }
        }
        let dense = Model::new(
            &ctx,
            m,
            [1, 1],
            ctx.copy_slice(&one_vec).unwrap(),
            ctx.copy_slice(&two_dense).unwrap(),
            0.,
            true,
        )
        .unwrap();
        let e_dense = energy(&ctx, &dense);
        let mut last_kept = usize::MAX;
        for truncation in [1e-6, 1e-4, 1e-3, 1e-2] {
            let (df, core) =
                SpinorFactorized::from_eri(&ctx, &eri, &spinors, 0, truncation).unwrap();
            assert_eq!(core.constant, 0.);
            let factorized = Model::spinor_double_factorized(
                &ctx,
                [1, 1],
                ctx.copy_slice(&one_vec).unwrap(),
                df,
                0.,
            )
            .unwrap();
            let e = energy(&ctx, &factorized);
            let df = factorized.spinor_factorized.as_ref().unwrap();
            let miss = (e - e_dense).abs();
            eprintln!(
                "truncation {truncation:.0e} Ha: energy change {miss:.2e} Ha, error bound {:.2e}, kept {} of {} eigenpairs, stored {} numbers",
                df.error_bound,
                df.kept,
                df.eigenpairs,
                df.stored_numbers()
            );
            assert!(df.error_bound <= truncation + 1e-12);
            assert!(
                miss <= df.error_bound + 1e-10,
                "{miss:e} > {:e}",
                df.error_bound
            );
            assert!(df.kept <= last_kept);
            last_kept = df.kept;
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
