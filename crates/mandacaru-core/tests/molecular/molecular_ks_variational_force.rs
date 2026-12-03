//! Analytic variational forces on Kohn-Sham references (`NI-6.1`):
//! * Closed-shell RKS (`lda`, `pbe`, `pbe` + MP2 active space, `r2scan`, `hse06`) vs central FD;
//! * Open-shell UKS (`pbe`, full and active space) vs central FD;
//! * Spinor KS (`lda`, `pbe`) zero-SOC parity with UKS and active-space force vs central FD;
//! * Spinor KS with spin-orbit coupling (`pbe-fr`, HBr) vs mean-field spinor force;
//! * §1 freeze: spinor KS with `hse06` remains refused.
use crate::paw_molecular_support;
use std::sync::Arc;

use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_molecular::{
    double_factorized::Representation, paw::Arrays, MolecularIntegrals, ScfOptions,
};
use mandacaru_quantum::{response, ModelProblem, QuantumProblem};
use nalgebra::DMatrix;
use paw_molecular_support::{analytic_shells, molecule, molecule_with, species};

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

fn solve_ks(
    base: &MolecularIntegrals,
    method: &str,
    particles: [usize; 2],
) -> mandacaru_molecular::MeanField {
    let state = if let Some(xc) = method.strip_prefix("spinor:") {
        base.spinor_kohn_sham(xc, particles[0] + particles[1], &options())
            .unwrap()
    } else if let Some(xc) = method.strip_prefix("uks:") {
        base.kohn_sham(xc, particles, true, &options()).unwrap()
    } else {
        base.kohn_sham(method, particles, false, &options())
            .unwrap()
    };
    assert!(state.converged, "{method} {particles:?}");
    state
}

fn exact_energy_and_force(
    base: &MolecularIntegrals,
    method: &str,
    particles: [usize; 2],
    active_spec: Option<&str>,
) -> (f64, Vec<f64>) {
    let state = solve_ks(base, method, particles);
    let model = match active_spec {
        Some(spec) => Arc::new(
            state
                .active_model_with(base, spec, Representation::Dense)
                .unwrap(),
        ),
        None => state.model(base).unwrap(),
    };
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

fn exact_energy_only(
    base: &MolecularIntegrals,
    method: &str,
    particles: [usize; 2],
    active_spec: Option<&str>,
) -> f64 {
    let state = solve_ks(base, method, particles);
    let model = match active_spec {
        Some(spec) => Arc::new(
            state
                .active_model_with(base, spec, Representation::Dense)
                .unwrap(),
        ),
        None => state.model(base).unwrap(),
    };
    let problem = model
        .problem(&base.context, "jordan_wigner", true, true, true)
        .unwrap();
    exact_ground(&problem).0
}

fn synthetic_h2(ctx: &Context, pos: &[[f64; 3]; 2]) -> MolecularIntegrals {
    let mut arrays = Arrays::new();
    let sp = species(ctx, &mut arrays);
    molecule(
        ctx,
        &[1, 1],
        pos,
        12.0,
        0.3,
        (vec![sp], vec![0, 0], arrays),
        "dual",
        &analytic_shells(&[0, 1]),
    )
}

#[test]
fn closed_shell_rks_variational_force_matches_finite_differences() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let h2 = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let base = synthetic_h2(&ctx, &h2);
        let delta = 1e-4;
        for (xc, active_spec) in [
            ("lda", None),
            ("pbe", None),
            ("pbe", Some(r#"{"orbitals": 2, "method": "mp2"}"#)),
            ("r2scan", None),
            ("hse06", None),
        ] {
            let (_, analytic) = exact_energy_and_force(&base, xc, [1, 1], active_spec);
            let mut p = h2;
            let mut m = h2;
            p[0][2] += delta;
            m[0][2] -= delta;
            let ep = exact_energy_only(&synthetic_h2(&ctx, &p), xc, [1, 1], active_spec);
            let em = exact_energy_only(&synthetic_h2(&ctx, &m), xc, [1, 1], active_spec);
            let fd = (ep - em) / (2. * delta);
            let err = (analytic[2] - fd).abs();
            eprintln!(
                "RKS {xc} ({active_spec:?}): analytic[2]={:.8e}, FD={:.8e}, |diff|={err:.3e}",
                analytic[2], fd
            );
            assert!(analytic[2].abs() > 1e-3, "{xc}: force too small");
            assert!(err < 1e-6, "{xc} ({active_spec:?}): FD mismatch {err:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn open_shell_uks_variational_force_matches_finite_differences() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let h2 = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let base = synthetic_h2(&ctx, &h2);
        let delta = 1e-4;
        for active_spec in [None, Some(r#"{"orbitals": 3}"#)] {
            let (_, analytic) = exact_energy_and_force(&base, "uks:pbe", [2, 1], active_spec);
            let mut p = h2;
            let mut m = h2;
            p[0][2] += delta;
            m[0][2] -= delta;
            let ep = exact_energy_only(&synthetic_h2(&ctx, &p), "uks:pbe", [2, 1], active_spec);
            let em = exact_energy_only(&synthetic_h2(&ctx, &m), "uks:pbe", [2, 1], active_spec);
            let fd = (ep - em) / (2. * delta);
            let err = (analytic[2] - fd).abs();
            eprintln!(
                "UKS pbe [2, 1] ({active_spec:?}): analytic[2]={:.8e}, FD={:.8e}, |diff|={err:.3e}",
                analytic[2], fd
            );
            assert!(analytic[2].abs() > 1e-3, "no force");
            assert!(err < 1e-6, "UKS pbe ({active_spec:?}) FD mismatch {err:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn spinor_ks_zero_soc_parity_and_finite_differences() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let h2 = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let base = synthetic_h2(&ctx, &h2);
        let delta = 1e-4;
        for (uks_method, spinor_method, particles) in [
            ("uks:lda", "spinor:lda", [1, 1]),
            ("uks:pbe", "spinor:pbe", [1, 1]),
            ("uks:pbe", "spinor:pbe", [2, 1]),
        ] {
            let (e_uks, f_uks) = exact_energy_and_force(&base, uks_method, particles, None);
            let (e_sp, f_sp) = exact_energy_and_force(&base, spinor_method, particles, None);
            let e_diff = (e_uks - e_sp).abs();
            let f_diff = gap(&f_uks, &f_sp);
            eprintln!(
                "{spinor_method} {particles:?}: |E_spinor - E_uks|={e_diff:.2e}, |F_spinor - F_uks|={f_diff:.2e}"
            );
            assert!(e_diff < 1e-9, "{spinor_method}: energy parity {e_diff:e}");
            assert!(f_diff < 1e-9, "{spinor_method}: force parity {f_diff:e}");
        }

        // Active-space spinor KS (non-zero orbital response) vs central FD.
        let spec = Some(r#"{"orbitals": 2}"#);
        let (_, analytic) = exact_energy_and_force(&base, "spinor:pbe", [1, 1], spec);
        let mut p = h2;
        let mut m = h2;
        p[0][2] += delta;
        m[0][2] -= delta;
        let ep = exact_energy_only(&synthetic_h2(&ctx, &p), "spinor:pbe", [1, 1], spec);
        let em = exact_energy_only(&synthetic_h2(&ctx, &m), "spinor:pbe", [1, 1], spec);
        let fd = (ep - em) / (2. * delta);
        let err = (analytic[2] - fd).abs();
        eprintln!(
            "spinor:pbe [1, 1] active: analytic[2]={:.8e}, FD={:.8e}, |diff|={err:.3e}",
            analytic[2], fd
        );
        assert!(err < 1e-6, "spinor:pbe active FD mismatch {err:e}");

        // §1 freeze: spinor HSE06 variational force remains refused.
        let hse_spinor = solve_ks(&base, "spinor:hse06", [1, 1]);
        let model = hse_spinor.model(&base).unwrap();
        let problem = model
            .problem(&ctx, "jordan_wigner", true, true, true)
            .unwrap();
        let (_, psi) = exact_ground(&problem);
        let err = response::gradient(
            &base,
            &hse_spinor,
            &model,
            &problem,
            &psi,
            &response::Options::default(),
        )
        .err()
        .expect("spinor:hse06 variational force must be refused");
        assert!(
            matches!(err, mandacaru_math::Error::Unsupported(_)),
            "expected Unsupported for spinor:hse06, got {err:?}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn spinor_ks_with_spin_orbit_matches_finite_differences() {
    let Ok(root) = std::env::var("MANDACARU_PAW_PATH") else {
        return;
    };
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let file = |e: &str| {
            std::path::PathBuf::from(&root)
                .join("pbe-fr")
                .join(format!("{e}.parquet"))
                .to_string_lossy()
                .into_owned()
        };
        let base_pos = [[0., 0., -0.5], [0., 0., 2.25]];
        let base = molecule_with(
            &ctx,
            &[35, 1],
            &base_pos,
            8.,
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
        );
        let at = |dz: f64| {
            let mut pos = base_pos;
            pos[1][2] += dz;
            let g = mandacaru_math::Geometry::new(
                base.geometry.numbers().to_vec(),
                pos.to_vec(),
                *base.geometry.cell(),
                base.geometry.pbc(),
                mandacaru_math::LengthUnit::Bohr,
            )
            .unwrap();
            base.at_geometry_with_fixed_pivots(g).unwrap()
        };
        let state = solve_ks(&base, "spinor:pbe", [4, 4]);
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
        let energy_at = |dz: f64| {
            let b = at(dz);
            let s = solve_ks(&b, "spinor:pbe", [4, 4]);
            let m = s.model(&b).unwrap();
            let p = m.problem(&ctx, "jordan_wigner", true, false, true).unwrap();
            let r = p.prepare_state(&[], &[], true).unwrap();
            response::gradient(
                &b,
                &s,
                &m,
                &p,
                r.complex128().unwrap(),
                &response::Options::default(),
            )
            .unwrap()
            .energy
        };
        let delta = 2e-4;
        let fd_z = (energy_at(delta) - energy_at(-delta)) / (2. * delta);
        let err = (analytic.gradient.as_slice()[5] - fd_z).abs();
        eprintln!(
            "HBr spinor:pbe (pbe-fr SOC): analytic F_H,z={:.8e}, FD={:.8e}, |diff|={err:.3e}",
            analytic.gradient.as_slice()[5],
            fd_z
        );
        assert!(analytic.gradient.as_slice()[5].abs() > 1e-3, "no force");
        assert!(err < 1e-6, "HBr spinor:pbe SOC FD mismatch {err:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
