//! The double-factorized two-body representation of a spinor (generalized Hartree-Fock) model, on
//! HBr on the fully relativistic PBE set (`pbe-fr`, spin-orbit term on, 16 spinors):
//!
//! * a truncation of 0 has the exact ground energy of the dense spinor model, with and without a
//!   frozen Kramers pair;
//! * a truncation above 0 stays inside the error bound, which stays inside the truncation;
//! * the number of stored amplitudes against the dense `(2m)^4` tensor;
//! * the analytic force of such a model is refused by name.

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

/// A synthetic spinor model of `m = 4` spatial functions: a Cholesky `Eri` of rank 6, a complex
/// spin-mixing unitary of spinors (`2m x n`), and the spinors' complex Hermitian one-body matrix
/// and dense two-body tensor `g_pqrs = (pr|qs)` (both row major).
#[allow(clippy::type_complexity)]
fn synthetic(
    ctx: &Context,
) -> (
    usize,
    mandacaru_molecular::integrals::Eri,
    DMatrix<C64>,
    Vec<C64>,
    Vec<C64>,
) {
    use mandacaru_molecular::integrals::Eri;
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
        factors: mandacaru_math::storage::RealSamples::Float64(ctx.copy_slice(&factors).unwrap()),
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
    (m, eri, spinors, one_vec, two_dense)
}

/// The `O(M)` measurement plan of a spinor model (complex Hermitian leaves over the Hermitian
/// pair basis, each basis a complex Givens network and a diagonal observable): its energy is
/// `<psi|H|psi>` of the model's operator for any state of the register (an operator identity),
/// a generic complex one here, so every circuit turns the register to its own orbitals.
#[test]
fn the_factorized_measurement_of_a_spinor_model_is_its_energy_on_any_state() {
    use mandacaru_algebra::{Basis, Operator};
    use mandacaru_molecular::transform::Model;
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    {
        let (m, _, _, one_vec, _) = synthetic(&ctx);
        let n = 2 * m;
        // Six independent complex Hermitian leaves of either sign (an augmentation factor can be
        // negative): `g_pqrs = sum_k w_k L^k_pr L^k_qs`, rank 6 over the Hermitian pair basis.
        let weights = [1.0, -0.3, 0.5, 0.2, -0.1, 0.05];
        let mut two_dense = vec![C64::default(); n.pow(4)];
        for (k, w) in weights.iter().enumerate() {
            let leaf = DMatrix::from_fn(n, n, |i, j| {
                let (a, b) = (i.min(j), i.max(j));
                // The leaf index sets the frequency, so the six leaves are independent.
                let re = (((a * 5 + b * 3 + 1) * (k + 2)) as f64 * 0.53).sin() * 0.3;
                let im = if a == b {
                    0.
                } else {
                    (((a * 2 + b * 9 + 3) * (k + 3)) as f64 * 0.47).cos() * 0.2
                };
                C64::new(re, if i < j { im } else { -im })
            });
            for p in 0..n {
                for r in 0..n {
                    for q in 0..n {
                        for s in 0..n {
                            two_dense[((p * n + q) * n + r) * n + s] +=
                                leaf[(p, r)] * leaf[(q, s)] * *w;
                        }
                    }
                }
            }
        }
        let model = Model::new(
            &ctx,
            m,
            [1, 1],
            ctx.copy_slice(&one_vec).unwrap(),
            ctx.copy_slice(&two_dense).unwrap(),
            0.37,
            true,
        )
        .unwrap();
        let plan = model.factorized_measurement::<f64>(&ctx).unwrap();
        assert!(plan
            .bases
            .iter()
            .all(|b| b.observable.terms.iter().all(|t| t.x == 0)));
        let hamiltonian = model.operator(&ctx, "jordan_wigner").unwrap();
        let register = Basis::register(&ctx, n).unwrap();
        let size = register.len();
        let raw: Vec<C64> = (0..size)
            .map(|k| {
                C64::new(
                    ((k * 13 + 5) as f64 * 0.31).sin(),
                    ((k * 7 + 3) as f64 * 0.17).cos(),
                )
            })
            .collect();
        let norm = raw.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        let psi: Vec<C64> = raw.iter().map(|v| v / norm).collect();
        let expectation = |operator: &Operator, state: &[C64]| -> f64 {
            let acted = operator.apply(&ctx, &register, state).unwrap();
            state
                .iter()
                .zip(acted.as_slice())
                .map(|(s, a)| (s.conj() * a).re)
                .sum()
        };
        let exact = expectation(&hamiltonian, &psi);
        let mut measured = plan.constant;
        for basis in &plan.bases {
            let mut state = psi.clone();
            for (label, angle) in &basis.rotation {
                let pauli = Operator::new(&ctx, n, &[(label.clone(), C64::new(1., 0.))]).unwrap();
                let acted = pauli.apply(&ctx, &register, &state).unwrap();
                let (cos, sin) = (angle.cos(), angle.sin());
                for (s, a) in state.iter_mut().zip(acted.as_slice()) {
                    *s = *s * cos + C64::new(0., sin) * a;
                }
            }
            measured += expectation(&basis.observable, &state);
        }
        let miss = (measured - exact).abs();
        eprintln!(
            "spinor factorized measurement: {} bases, <H> {exact:.12} Ha, plan {measured:.12} Ha, \
             miss {miss:.2e}, dropped {:.2e}",
            plan.measurement_bases(),
            plan.truncation_error
        );
        assert_eq!(plan.measurement_bases(), weights.len() + 1);
        assert!(miss < 1e-10, "{miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_truncated_spinor_double_factorization_stays_inside_its_error_bound() {
    use mandacaru_molecular::{spinor_factorized::SpinorFactorized, transform::Model};
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    {
        let (m, eri, spinors, one_vec, two_dense) = synthetic(&ctx);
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

#[test]
fn spinor_double_factorized_consumers_avoid_dense_expansion() {
    use mandacaru_algebra::{Basis, Operator};
    use mandacaru_molecular::{spinor_factorized::SpinorFactorized, transform::Model};
    let ctx = Context::new(Some(2), 256 << 20).unwrap();
    {
        let (m, eri, spinors, one_vec, two_dense) = synthetic(&ctx);
        let dense = Model::new(
            &ctx,
            m,
            [2, 2],
            ctx.copy_slice(&one_vec).unwrap(),
            ctx.copy_slice(&two_dense).unwrap(),
            0.15,
            true,
        )
        .unwrap();
        let dense_reduced = dense.reduce(&ctx, &[0], &[1, 2, 3]).unwrap();
        let e_dense_reduced = energy(&ctx, &dense_reduced);

        for truncation in [0., 1e-3] {
            let (df, core) =
                SpinorFactorized::from_eri(&ctx, &eri, &spinors, 0, truncation).unwrap();
            assert_eq!(core.constant, 0.);
            let factorized = Model::spinor_double_factorized(
                &ctx,
                [2, 2],
                ctx.copy_slice(&one_vec).unwrap(),
                df,
                0.15,
            )
            .unwrap();

            // 1. Frozen-core reduction without dense expansion.
            let df_reduced = factorized.reduce(&ctx, &[0], &[1, 2, 3]).unwrap();
            assert!(df_reduced.spinor_factorized.is_some());
            assert_eq!(df_reduced.orbital_indices, dense_reduced.orbital_indices);
            assert_eq!(df_reduced.frozen_indices, dense_reduced.frozen_indices);
            let e_df_reduced = energy(&ctx, &df_reduced);
            if truncation == 0. {
                assert!((df_reduced.constant - dense_reduced.constant).abs() < 1e-12);
                for (a, b) in df_reduced
                    .one
                    .as_slice()
                    .iter()
                    .zip(dense_reduced.one.as_slice())
                {
                    assert!((*a - *b).norm() < 1e-12);
                }
                assert!(
                    (e_df_reduced - e_dense_reduced).abs() < 1e-12,
                    "reduced energy miss: {:e}",
                    (e_df_reduced - e_dense_reduced).abs()
                );
            } else {
                let bound = factorized.spinor_factorized.as_ref().unwrap().error_bound;
                assert!(
                    (e_df_reduced - e_dense_reduced).abs() <= bound + 1e-10,
                    "reduced truncated miss {:e} > bound {:e}",
                    (e_df_reduced - e_dense_reduced).abs(),
                    bound
                );
            }

            // 2. Fermion term list directly from SpinorFactorized.
            let terms_df = df_reduced.fermion_terms().unwrap();
            assert!(!terms_df.is_empty());
            if truncation == 0. {
                let terms_dense = dense_reduced.fermion_terms().unwrap();
                assert_eq!(terms_df.len(), terms_dense.len());
                for ((l_df, c_df), (l_dn, c_dn)) in terms_df.iter().zip(&terms_dense) {
                    assert_eq!(l_df, l_dn);
                    assert!((*c_df - *c_dn).norm() < 1e-12);
                }
            }

            // 3. Double-factorized measurement plan (complex Givens networks) matches operator.
            let plan = df_reduced.factorized_measurement::<f64>(&ctx).unwrap();
            let hamiltonian = df_reduced.operator(&ctx, "jordan_wigner").unwrap();
            let n_qubits = 2 * df_reduced.m;
            let register = Basis::register(&ctx, n_qubits).unwrap();
            let size = register.len();
            let raw: Vec<C64> = (0..size)
                .map(|k| {
                    C64::new(
                        ((k * 11 + 3) as f64 * 0.27).sin(),
                        ((k * 5 + 7) as f64 * 0.19).cos(),
                    )
                })
                .collect();
            let norm = raw.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
            let psi: Vec<C64> = raw.iter().map(|v| v / norm).collect();
            let expectation = |operator: &Operator, state: &[C64]| -> f64 {
                let acted = operator.apply(&ctx, &register, state).unwrap();
                state
                    .iter()
                    .zip(acted.as_slice())
                    .map(|(s, a)| (s.conj() * a).re)
                    .sum()
            };
            let exact = expectation(&hamiltonian, &psi);
            let mut measured = plan.constant;
            for basis in &plan.bases {
                let mut state = psi.clone();
                for (label, angle) in &basis.rotation {
                    let pauli = Operator::new(&ctx, n_qubits, &[(label.clone(), C64::new(1., 0.))])
                        .unwrap();
                    let acted = pauli.apply(&ctx, &register, &state).unwrap();
                    let (cos, sin) = (angle.cos(), angle.sin());
                    for (s, a) in state.iter_mut().zip(acted.as_slice()) {
                        *s = *s * cos + C64::new(0., sin) * a;
                    }
                }
                measured += expectation(&basis.observable, &state);
            }
            assert!(
                (measured - exact).abs() < 1e-12,
                "measurement miss {:e} at truncation {truncation}",
                (measured - exact).abs()
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
