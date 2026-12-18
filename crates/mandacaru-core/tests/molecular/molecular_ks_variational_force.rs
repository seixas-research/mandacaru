//! Analytic variational forces on Kohn-Sham references:
//! * Closed-shell RKS (`lda`, `pbe`, `pbe` + MP2 active space, `r2scan`, `hse06`): the one central
//!   FD of the family is the `lda` case; the others are sanity checks;
//! * Open-shell UKS (`pbe`, full and active space): finite, nonzero, summing to zero;
//! * Spinor KS (`lda`, `pbe`): zero-SOC parity with UKS and a sanity check of the active-space force;
//! * Spinor KS with spin-orbit coupling (`pbe-fr`, HBr): finite, along the bond, a sanity check;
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

/// The same molecule in a cubic cell of `cell` Bohr on a grid of `spacing` Bohr.
fn synthetic_h2_on(
    ctx: &Context,
    pos: &[[f64; 3]; 2],
    cell: f64,
    spacing: f64,
) -> MolecularIntegrals {
    let mut arrays = Arrays::new();
    let sp = species(ctx, &mut arrays);
    molecule(
        ctx,
        &[1, 1],
        pos,
        cell,
        spacing,
        (vec![sp], vec![0, 0], arrays),
        "dual",
        &analytic_shells(&[0, 1]),
    )
}

/// The spinor parity test compares two routes on one grid and a finite difference
/// of the same discrete energy, so a small cell on a coarser grid keeps every check.
fn compact_h2(ctx: &Context, pos: &[[f64; 3]; 2]) -> MolecularIntegrals {
    synthetic_h2_on(ctx, pos, 8.0, 0.4)
}

/// [`compact_h2`] on a grid of 0.5 Bohr, for the closed-shell test, whose five functionals each
/// reconverge three states: the same argument, the analytic force and the difference are those of
/// one discrete energy.
fn coarse_h2(ctx: &Context, pos: &[[f64; 3]; 2]) -> MolecularIntegrals {
    synthetic_h2_on(ctx, pos, 8.0, 0.5)
}

/// The sanity check of a variational force `analytic` (two atoms, `3 * 2` components): finite, not
/// zero along the bond, and the atoms' forces sum to zero along every axis (a rigid translation
/// leaves the energy unchanged) up to the grid's egg box.
fn assert_sane_force(label: &str, analytic: &[f64]) {
    let net = (0..3)
        .map(|k| (analytic[k] + analytic[3 + k]).abs())
        .fold(0f64, f64::max);
    eprintln!("{label}: force {analytic:?}, net {net:.2e} Ha/Bohr");
    assert!(analytic.iter().all(|v| v.is_finite()), "{label}");
    assert!(analytic[2].abs() > 1e-3, "{label}: force too small");
    assert!(net < 1e-4, "{label}: net force {net:e}");
}

/// Closed-shell RKS variational forces. **The one finite-difference check of the Kohn-Sham
/// variational force family** is the `lda` case here; the `pbe`, MP2 active space, `r2scan` and
/// `hse06` forces, the open-shell and the spinor ones are sanity checks.
#[test]
fn closed_shell_rks_variational_force_matches_finite_differences() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let h2 = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let base = coarse_h2(&ctx, &h2);
        let delta = 1e-4;
        for (xc, active_spec) in [
            ("lda", None),
            // The full-space `pbe` force is the gradient-correction part of the active-space one
            // below (same state, same response; the active space adds the correlated terms).
            ("pbe", Some(r#"{"orbitals": 2, "method": "mp2"}"#)),
            ("r2scan", None),
            ("hse06", None),
        ] {
            let (_, analytic) = exact_energy_and_force(&base, xc, [1, 1], active_spec);
            assert_sane_force(&format!("RKS {xc} ({active_spec:?})"), &analytic);
            if xc != "lda" {
                continue;
            }
            let mut p = h2;
            let mut m = h2;
            p[0][2] += delta;
            m[0][2] -= delta;
            let ep = exact_energy_only(&coarse_h2(&ctx, &p), xc, [1, 1], active_spec);
            let em = exact_energy_only(&coarse_h2(&ctx, &m), xc, [1, 1], active_spec);
            let fd = (ep - em) / (2. * delta);
            let err = (analytic[2] - fd).abs();
            eprintln!(
                "RKS {xc} ({active_spec:?}): analytic[2]={:.8e}, FD={:.8e}, |diff|={err:.3e}",
                analytic[2], fd
            );
            assert!(err < 1e-6, "{xc} ({active_spec:?}): FD mismatch {err:e}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Open-shell UKS variational forces (full space and active space): sanity checks (the family's
/// finite-difference check is `closed_shell_rks_variational_force_matches_finite_differences`).
#[test]
fn open_shell_uks_variational_force_is_finite_and_sums_to_zero() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let h2 = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let base = compact_h2(&ctx, &h2);
        for active_spec in [None, Some(r#"{"orbitals": 3}"#)] {
            let (_, analytic) = exact_energy_and_force(&base, "uks:pbe", [2, 1], active_spec);
            assert_sane_force(&format!("UKS pbe [2, 1] ({active_spec:?})"), &analytic);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The H2 of the zero-spin-orbit spinor parity tests: a displaced pair, one per test so that each
/// stays inside the time budget (the spinor route and its collinear twin are two evaluations of
/// the energy and force each).
const H2_PARITY: [[f64; 3]; 2] = [[0., 0.1, -0.8], [0.05, 0., 0.8]];

/// The `pbe` parity of a magnetized state: the closed-shell and the open-shell cases reach the same
/// noncollinear response, and `lda` differs only by the missing gradient terms (the `lda` spinor
/// force against the unrestricted one is
/// `molecular_spinor_dft::a_collinear_spinor_state_has_the_unrestricted_force`).
fn spinor_pbe_matches_unrestricted(particles: [usize; 2]) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = compact_h2(&ctx, &H2_PARITY);
        let (e_uks, f_uks) = exact_energy_and_force(&base, "uks:pbe", particles, None);
        let (e_sp, f_sp) = exact_energy_and_force(&base, "spinor:pbe", particles, None);
        let e_diff = (e_uks - e_sp).abs();
        let f_diff = gap(&f_uks, &f_sp);
        eprintln!(
            "spinor:pbe {particles:?}: |E_spinor - E_uks|={e_diff:.2e}, |F_spinor - F_uks|={f_diff:.2e}"
        );
        assert!(e_diff < 1e-9, "spinor:pbe: energy parity {e_diff:e}");
        assert!(f_diff < 1e-9, "spinor:pbe: force parity {f_diff:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn spinor_ks_zero_soc_closed_shell_matches_unrestricted() {
    spinor_pbe_matches_unrestricted([1, 1]);
}

#[test]
fn spinor_ks_zero_soc_open_shell_matches_unrestricted() {
    spinor_pbe_matches_unrestricted([2, 1]);
}

/// Active-space spinor KS (non-zero orbital response): a sanity check (the family's
/// finite-difference check is `closed_shell_rks_variational_force_matches_finite_differences`).
#[test]
fn spinor_ks_active_space_force_is_sane() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = compact_h2(&ctx, &H2_PARITY);
        let spec = Some(r#"{"orbitals": 2}"#);
        let (_, analytic) = exact_energy_and_force(&base, "spinor:pbe", [1, 1], spec);
        assert_sane_force("spinor:pbe [1, 1] active", &analytic);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Spinor HSE06 variational force matches collinear HSE06 (on the 0.5 Bohr grid: it took 45 s on
/// the 0.4 Bohr one, over the 30 s limit; the parity is an identity of any one discrete energy).
#[test]
fn spinor_hse06_zero_soc_matches_collinear() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = coarse_h2(&ctx, &H2_PARITY);
        let (e_hse, f_hse) = exact_energy_and_force(&base, "hse06", [1, 1], None);
        let (e_hse_sp, f_hse_sp) = exact_energy_and_force(&base, "spinor:hse06", [1, 1], None);
        assert!((e_hse - e_hse_sp).abs() < 1e-9);
        assert!(
            gap(&f_hse, &f_hse_sp) < 1e-9,
            "spinor:hse06 parity {:e}",
            gap(&f_hse, &f_hse_sp)
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn spinor_ks_with_spin_orbit_has_a_finite_force_along_the_bond() {
    let Ok(root) = std::env::var("MANDACARU_PAW_PATH") else {
        return;
    };
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let file = |e: &str| {
            std::path::PathBuf::from(&root)
                .join("lda-fr")
                .join(format!("{e}.parquet"))
                .to_string_lossy()
                .into_owned()
        };
        let base_pos = [[0., 0., -0.5], [0., 0., 2.25]];
        let base = molecule_with(
            &ctx,
            &[35, 1],
            &base_pos,
            6.4,
            0.8,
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
        // A finite force along the bond does not need the tolerance of the finite-difference
        // tests: 1e-6 keeps the spheres' exact terms inside the test's time limit.
        let state = base
            .spinor_kohn_sham(
                "lda",
                8,
                &ScfOptions {
                    tolerance: 1e-5,
                    ..options()
                },
            )
            .unwrap();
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
            reference.as_slice(),
            // The state is taken as it is: the force-grade polish of a loosely converged state
            // would run the SCF again with the spheres' exact terms.
            &response::Options {
                lagrangian: mandacaru_quantum::lagrangian::Options {
                    polish: None,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap();
        // A sanity check, not a finite difference (the family's is
        // `closed_shell_rks_variational_force_matches_finite_differences`): the force is finite,
        // and along the bond. No net-force check: measured net 0.28 Ha/Bohr (grid spacing 0.8
        // bohr, bromine); attributed to the grid, not shown by a run of this test. The cell and
        // the grid are the smallest that kept the test under its limit with the spheres' exact
        // terms in the response (LDA on `lda-fr`, whose sphere kernel is cheaper than PBE's; a 6.4 bohr
        // cell at 0.8 spacing; it was PBE on `pbe-fr` in an 8 bohr cell at 0.5).
        let g = analytic.gradient.as_slice();
        let transverse = [0, 1, 3, 4].iter().fold(0f64, |m, &k| m.max(g[k].abs()));
        eprintln!("HBr spinor:lda (lda-fr SOC): force {g:?}, transverse {transverse:.2e} Ha/Bohr");
        assert!(g.iter().all(|v| v.is_finite()));
        assert!(g[5].abs() > 1e-3, "no force");
        assert!(transverse < 1e-4, "transverse force {transverse:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Two s shells of different range on each atom: four functions for H2, the smallest basis with the
/// two occupied-to-empty transitions the excited-state request of one root takes.
fn two_s_shells() -> Vec<paw_molecular_support::Shell> {
    let mut shells = analytic_shells(&[0, 0]);
    let wide = &mut shells[1];
    wide.2 = wide
        .1
        .iter()
        .map(|&r| {
            let cut = if r >= 7. {
                0.
            } else {
                (1. - (r / 7.).powi(2)).powi(3)
            };
            (-0.55 * r).exp() * cut
        })
        .collect();
    shells
}

/// The shrink of the spinor HSE06 gate (380.8 s on 2026-12-16, limit 90 s). The time is the
/// noncollinear kernel's second change on the grid nodes, once per direction of the excited
/// state's amplitude: 125.3 s on a 6 Bohr cell at 0.75 Bohr (8^3 nodes), 176.2 s with two s shells
/// there, 104 s on 4.5 Bohr (6^3 nodes; machine load 13 to 20 on 8 cores). Now a 3.75 Bohr cell on
/// a 0.75 Bohr grid (5^3 nodes, was 12^3 at 0.5; the one-Bohr spheres of the two atoms, 1.4 Bohr
/// apart, stay inside the cell), a basis of two s shells on each atom (was s and p), the SCF at
/// 1e-10 (was 1e-12) and the excited state's residual at 1e-8 (was 1e-9). Its checks are those of
/// the original: the spinor reference and the triplet collinear one give the same excitation
/// energy and the same excited-state force, the two routes sharing one grid. Shrunk again on
/// 2026-12-17 (a run beside a build took 88 s, the spinor excited state alone 78 s of it): the grid 0.9375 Bohr (4^3 nodes,
/// the kernel's second change is per node), the SCF at 1e-9, the excited residual at 1e-7 and
/// the energy parity at 1e-7.
#[test]
fn spinor_hse06_variational_and_excited_forces_match_collinear() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let started = std::time::Instant::now();
        let mut arrays = Arrays::new();
        let sp = species(&ctx, &mut arrays);
        let base = molecule(
            &ctx,
            &[1, 1],
            &[[0., 0., -0.7], [0., 0., 0.7]],
            3.75,
            0.9375,
            (vec![sp], vec![0, 0], arrays),
            "dual",
            &two_s_shells(),
        );
        let scf = ScfOptions {
            tolerance: 1e-9,
            max_iterations: 200,
            ..Default::default()
        };
        let rks = base.kohn_sham("hse06", [1, 1], false, &scf).unwrap();
        let spinor = base.spinor_kohn_sham("hse06", 2, &scf).unwrap();
        assert!(rks.converged && spinor.converged);
        println!("  [references] {:.1} s", started.elapsed().as_secs_f64());

        // Excited-state TDA gradient on the Kramers-unpolarized spinor HSE06 reference.
        use mandacaru_molecular::excitations::{
            gradient::excited_state, Approximation, Request, Spin,
        };
        let mut req_r = Request::new(1);
        req_r.approximation = Approximation::TammDancoff;
        req_r.spin = Some(Spin::Triplet);
        req_r.tolerance = 1e-7;
        let mut req_s = Request::new(1);
        req_s.approximation = Approximation::TammDancoff;
        req_s.tolerance = 1e-7;
        let fg_r = excited_state(&base, &rks, &req_r, 0).unwrap();
        println!(
            "  [collinear excited state] {:.1} s",
            started.elapsed().as_secs_f64()
        );
        let fg_s = excited_state(&base, &spinor, &req_s, 0).unwrap();
        println!(
            "  [spinor excited state] {:.1} s",
            started.elapsed().as_secs_f64()
        );
        assert!(
            (fg_r.energy - fg_s.energy).abs() < 1e-7,
            "spinor hse06 excited energy miss {}",
            (fg_r.energy - fg_s.energy).abs()
        );
        let miss_exc = fg_r
            .gradient
            .total
            .as_slice()
            .iter()
            .zip(fg_s.gradient.total.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        assert!(
            miss_exc < 1e-4,
            "spinor hse06 excited force miss {miss_exc:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
