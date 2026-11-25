//! The double-factorized two-body representation of a spinor (generalized Hartree-Fock) model, on
//! HBr on the fully relativistic PBE set (`pbe-fr`, spin-orbit term on, 16 spinors):
//!
//! * a truncation of 0 has the exact ground energy of the dense spinor model, with and without a
//!   frozen Kramers pair;
//! * a truncation above 0 stays inside the error bound, which stays inside the truncation;
//! * the number of stored amplitudes against the dense `(2m)^4` tensor;
//! * the analytic force of such a model is refused by name.
mod paw_molecular_support;

use mandacaru_core::{
    math::linalg::eigen,
    molecular::{double_factorized::Representation, MeanField, MolecularIntegrals, ScfOptions},
    paw::molecular::Arrays,
    quantum::{QuantumProblem, C64},
    Context,
};
use nalgebra::DMatrix;
use paw_molecular_support::{analytic_shells, molecule_with};

/// The energy miss gate of the 8-spinor model (measured 3.9e-14 Ha) and of the 16-spinor one
/// (measured 6.0e-12 Ha, the same with the factorization's own Pauli cutoff removed, so it is not that
/// cutoff: 562 roundoff eigenpairs bounded by 2.4e-13 and the dense route's own 1e-12 cutoff of each
/// of its 65536 tensor elements are what remain).
const FLOOR: f64 = 1e-12;
const FULL_FLOOR: f64 = 1e-11;
const POSITIONS: [[f64; 3]; 2] = [[0.03, -0.02, 0.01], [0.21, 0.14, 2.75]];

fn hbr(ctx: &Context) -> MolecularIntegrals {
    let root = std::path::PathBuf::from(
        std::env::var_os("MANDACARU_PAW_PATH").expect("MANDACARU_PAW_PATH"),
    );
    let file = |e: &str| {
        root.join("pbe-fr")
            .join(format!("{e}.parquet"))
            .to_string_lossy()
            .into_owned()
    };
    molecule_with(
        ctx,
        &[35, 1],
        &POSITIONS,
        12.,
        0.5,
        (
            vec![
                serde_json::json!({ "file": file("Br") }),
                serde_json::json!({ "file": file("H") }),
            ],
            vec![0, 1],
            Arrays::new(),
        ),
        "raw",
        &analytic_shells(&[0, 1]),
        &[("spin_orbit", serde_json::json!(true))],
    )
}

fn ground(ctx: &Context, problem: &QuantumProblem) -> f64 {
    let _ = ctx;
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, _) = eigen(DMatrix::<C64>::from_row_slice(d, d, dense.as_slice())).unwrap();
    levels.into_iter().fold(f64::INFINITY, f64::min)
}

fn energy(ctx: &Context, model: &mandacaru_core::molecular::transform::Model) -> f64 {
    ground(
        ctx,
        &model
            .problem(ctx, "jordan_wigner", true, true, true)
            .unwrap(),
    )
}

fn state(base: &MolecularIntegrals) -> MeanField {
    let options = ScfOptions {
        tolerance: 1e-11,
        max_iterations: 400,
        ..Default::default()
    };
    let state = base.mean_field("ghf", [2, 2], &options).unwrap();
    assert!(state.converged);
    state
}

/// Untruncated, the factorization has the exact ground energy of the dense model of the same
/// spinors (`spec` selects the Kramers pairs).
fn untruncated_gate(spec: &str, tolerance: f64) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx);
        let reference = state(&base);
        let dense = reference.active_model(&base, spec).unwrap();
        let factorized = reference
            .active_model_with(
                &base,
                spec,
                Representation::DoubleFactorized { truncation: 0. },
            )
            .unwrap();
        assert_eq!(factorized.representation(), "double-factorized");
        assert!(factorized.spinor && factorized.two.as_slice().is_empty());
        assert_eq!(factorized.particles, dense.particles);
        let (e_dense, e_factorized) = (energy(&ctx, &dense), energy(&ctx, &factorized));
        let df = factorized.spinor_factorized.as_ref().unwrap();
        let n = factorized.orbital_indices.len();
        let terms = |model: &mandacaru_core::molecular::transform::Model| {
            model.operator(&ctx, "jordan_wigner").unwrap().terms.len()
        };
        eprintln!(
            "{spec}: dense {e_dense:.14} Ha, factorized {e_factorized:.14} Ha, miss {:.2e}; \
             {} leaves ({} augmentation), {} of {} eigenpairs kept, error bound {:.2e}, stored {} numbers against 2 n^4 = {}; Pauli terms {} (dense) and {} (factorized)",
            (e_dense - e_factorized).abs(),
            df.candidates,
            df.augmentation,
            df.kept,
            df.eigenpairs,
            df.error_bound,
            df.stored_numbers(),
            2 * n.pow(4),
            terms(&dense),
            terms(&factorized),
        );
        assert!((e_dense - e_factorized).abs() < tolerance);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 77 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_factorized -- --ignored --exact a_spinor_double_factorization_without_truncation_is_the_dense_model_with_a_frozen_pair"]
fn a_spinor_double_factorization_without_truncation_is_the_dense_model_with_a_frozen_pair() {
    untruncated_gate(r#"{"frozen":[0],"orbitals":[1,2,3,4]}"#, FLOOR);
}

#[test]
#[ignore = "slow: 429 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_factorized -- --ignored --exact a_spinor_double_factorization_without_truncation_is_the_dense_model"]
fn a_spinor_double_factorization_without_truncation_is_the_dense_model() {
    untruncated_gate("{}", FULL_FLOOR);
}

#[test]
fn a_truncated_spinor_double_factorization_stays_inside_its_error_bound() {
    use mandacaru_core::molecular::{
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
            let leaf = up.adjoint() * &factor * &up + down.adjoint() * &factor * &down;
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

#[test]
#[ignore = "slow: 74 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_factorized -- --ignored --exact the_force_of_a_spinor_double_factorization_is_refused_by_name"]
fn the_force_of_a_spinor_double_factorization_is_refused_by_name() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx);
        let reference = state(&base);
        let model = reference
            .active_model_with(
                &base,
                "{}",
                Representation::DoubleFactorized { truncation: 1e-4 },
            )
            .unwrap();
        let n = 2 * base.m();
        let refused = mandacaru_core::molecular::variational_gradient::relaxed_spinor_densities(
            &base,
            &reference,
            &model,
            &vec![C64::default(); n * n],
            &vec![C64::default(); n.pow(4)],
        );
        match refused {
            Err(mandacaru_core::Error::Unsupported(message)) => {
                eprintln!("{message}");
                assert!(
                    message.contains("double-factorized spinor model"),
                    "{message}"
                );
            }
            Err(other) => panic!("expected a refusal by name, got {other:?}"),
            Ok(_) => panic!("a double-factorized spinor model has a force"),
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
