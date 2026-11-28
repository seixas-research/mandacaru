//! The analytic force of a variational state on a spinor (generalized Hartree-Fock) reference,
//! `response::gradient` on a spinor model (`variational_gradient::spinor`). Two physical checks,
//! each against another route to the same number:
//!
//! * the collinear twin: without spin-orbit coupling the exact state of the spinor model has the
//!   energy and the force of the exact state of the unrestricted model (the same one-particle
//!   space in another frame), whatever spin direction the spinor SCF settled on;
//! * the reference determinant of HBr on the fully relativistic PBE set (`pbe-fr`, spin-orbit term
//!   on), as a state of its model, has through the variational route the mean-field spinor force:
//!   it is orbital-stationary, so there is no response and the energy-weighted density is the
//!   Fock one.
use crate::paw_molecular_support;

use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_molecular::{paw::Arrays, MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_quantum::{response, ModelProblem, QuantumProblem};
use nalgebra::DMatrix;
use paw_molecular_support::{analytic_shells, integrals, molecule_with};

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}

fn gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max)
}

/// The exact ground state of `problem`'s dense sector and its energy (Hartree).
fn exact_ground(problem: &QuantumProblem) -> (f64, Vec<C64>) {
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, vectors) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
    let lowest = (0..d)
        .min_by(|&a, &b| levels[a].total_cmp(&levels[b]))
        .unwrap();
    (
        levels[lowest],
        vectors.column(lowest).iter().copied().collect(),
    )
}

/// The exact state of `method`'s model of `base` and its analytic force.
fn exact_force(base: &MolecularIntegrals, method: &str, particles: [usize; 2]) -> (f64, Vec<f64>) {
    let state = base.mean_field(method, particles, &options()).unwrap();
    assert!(state.converged, "{method} {particles:?}");
    let model = state.model(base).unwrap();
    let problem = model
        .problem(&base.context, "jordan_wigner", true, true, true)
        .unwrap();
    let (energy, psi) = exact_ground(&problem);
    let gradient = response::gradient(
        base,
        &state,
        &model,
        &problem,
        &psi,
        &response::Options::default(),
    )
    .unwrap();
    (energy, gradient.gradient.as_slice().to_vec())
}

#[test]
fn the_exact_state_of_a_spinor_model_without_spin_orbit_has_the_unrestricted_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &[[0., 0.1, -0.8], [0.05, 0., 0.8]], "dual");
        for particles in [[1, 1], [2, 1]] {
            let (e_uhf, f_uhf) = exact_force(&base, "uhf", particles);
            let (e_ghf, f_ghf) = exact_force(&base, "ghf", particles);
            let (energy, force) = ((e_uhf - e_ghf).abs(), gap(&f_uhf, &f_ghf));
            let size = f_uhf.iter().fold(0f64, |m, v| m.max(v.abs()));
            eprintln!(
                "{particles:?}: spinor - unrestricted: energy {energy:.2e} Ha, force {force:.2e} Ha/Bohr (force {size:.3e})"
            );
            assert!(size > 1e-3, "{particles:?}: no force");
            assert!(energy < 1e-9, "{particles:?}: energy {energy:e}");
            assert!(force < 1e-10, "{particles:?}: force {force:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// HBr on `pbe-fr` with the spin-orbit term, analytic s and p shells, in a 12 Bohr box.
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
        &[[0.03, -0.02, 0.01], [0.21, 0.14, 2.75]],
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

#[test]
fn the_determinant_of_a_closed_shell_spinor_reference_has_the_mean_field_force() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx);
        let state: MeanField = base.mean_field("ghf", [4, 4], &options()).unwrap();
        assert!(state.converged);
        let model = state.model(&base).unwrap();
        let problem = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let reference = problem.prepare_state(&[], &[], true).unwrap();
        let analytic = response::gradient(
            &base,
            &state,
            &model,
            &problem,
            reference.complex128().unwrap(),
            &response::Options::default(),
        )
        .unwrap();
        let mean_field = base.spinor_hartree_fock_gradient(&state).unwrap();
        let miss = gap(analytic.gradient.as_slice(), mean_field.total.as_slice());
        let size = mean_field
            .total
            .as_slice()
            .iter()
            .fold(0f64, |m, v| m.max(v.abs()));
        eprintln!(
            "HBr [4, 4]: determinant, variational - mean field = {miss:.3e} Ha/Bohr (force {size:.3e}, forms {})",
            analytic.forms
        );
        assert!((analytic.energy - (state.electronic_energy + base.nuclear)).abs() < 1e-9);
        assert!(size > 1e-3, "no force");
        assert!(miss < 1e-10, "{miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// An untruncated spinor double factorization is the dense Hamiltonian (only roundoff pairs
/// dropped): the exact state of the factorized model has the dense model's energy and analytic
/// force, the force taking the dense route on the reference's own model; the force of a truncated
/// factorization (the derivative of its dropped leaf pairs) is refused by name.
#[test]
fn an_untruncated_spinor_double_factorization_has_the_dense_force() {
    use mandacaru_molecular::{double_factorized::Representation, transform::Model};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &[[0., 0.1, -0.8], [0.05, 0., 0.8]], "dual");
        let state = base.mean_field("ghf", [1, 1], &options()).unwrap();
        assert!(state.converged);
        let exact = |model: &Model| {
            let problem = model
                .problem(&ctx, "jordan_wigner", true, true, true)
                .unwrap();
            let (energy, psi) = exact_ground(&problem);
            let gradient = response::gradient(
                &base,
                &state,
                model,
                &problem,
                &psi,
                &response::Options::default(),
            );
            (energy, gradient)
        };
        let spec = format!(r#"{{"orbitals": {}}}"#, base.m());
        let factorized = |truncation: f64| {
            state
                .active_model_with(
                    &base,
                    &spec,
                    Representation::DoubleFactorized { truncation },
                )
                .unwrap()
        };
        let dense = state.model(&base).unwrap();
        let (e_dense, f_dense) = exact(&dense);
        let f_dense = f_dense.unwrap().gradient.as_slice().to_vec();
        let untruncated = factorized(0.);
        assert!(untruncated.spinor_factorized.is_some());
        let (e_factorized, f_factorized) = exact(&untruncated);
        let f_factorized = f_factorized.unwrap().gradient.as_slice().to_vec();
        let (energy, force) = ((e_dense - e_factorized).abs(), gap(&f_dense, &f_factorized));
        let size = f_dense.iter().fold(0f64, |m, v| m.max(v.abs()));
        let refused = exact(&factorized(1e-3))
            .1
            .err()
            .expect("a truncated spinor factorization's force must be refused")
            .to_string();
        eprintln!(
            "untruncated spinor double factorization - dense: energy {energy:.2e} Ha, force \
             {force:.2e} Ha/Bohr (force {size:.3e})"
        );
        assert!(size > 1e-3, "no force");
        assert!(energy < 1e-10, "{energy:e}");
        assert!(force < 1e-9, "{force:e}");
        assert!(refused.contains("truncated double-factorized"), "{refused}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
