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
        let small = factorized(1e-12);
        let (e_small, f_small) = exact(&small);
        let f_small = f_small.unwrap().gradient.as_slice().to_vec();
        let small_force_miss = gap(&f_dense, &f_small);
        eprintln!(
            "untruncated spinor double factorization - dense: energy {energy:.2e} Ha, force \
             {force:.2e} Ha/Bohr; small truncation 1e-12: force miss {small_force_miss:.2e} \
             (force {size:.3e})"
        );
        assert!(size > 1e-3, "no force");
        assert!(energy < 1e-10, "{energy:e}");
        assert!(force < 1e-9, "{force:e}");
        assert!((e_dense - e_small).abs() < 1e-10);
        assert!(small_force_miss < 1e-8, "{small_force_miss:e}");

        // Significant truncation: compare spinor DF force against closed-shell DF on the same
        // integrals, and against central finite differences on a fine (0.3 Bohr) grid.
        let trunc = 1e-2;
        let cut_model = factorized(trunc);
        let df = cut_model.spinor_factorized.as_ref().unwrap();
        assert!(
            df.kept < df.eigenpairs,
            "expected truncation 1e-2 to drop eigenpairs"
        );
        let (_, f_cut_res) = exact(&cut_model);
        let f_cut = f_cut_res.unwrap().gradient.as_slice().to_vec();
        let rhf = base.mean_field("rhf", [1, 1], &options()).unwrap();
        let m_rhf = rhf
            .active_model_with(
                &base,
                &format!(r#"{{"orbitals": {}}}"#, base.m()),
                Representation::DoubleFactorized { truncation: trunc },
            )
            .unwrap();
        let p_rhf = m_rhf
            .problem(&ctx, "jordan_wigner", true, true, true)
            .unwrap();
        let (_, psi_rhf) = exact_ground(&p_rhf);
        let g_rhf = response::gradient(
            &base,
            &rhf,
            &m_rhf,
            &p_rhf,
            &psi_rhf,
            &response::Options::default(),
        )
        .unwrap();
        let rhf_miss = gap(&f_cut, g_rhf.gradient.as_slice());
        assert!(rhf_miss < 1e-10, "spinor DF vs RHF DF miss: {rhf_miss:e}");

        let fine_at = |pos: &[[f64; 3]; 2]| {
            let mut arrays = Arrays::new();
            let sp = paw_molecular_support::species(&ctx, &mut arrays);
            paw_molecular_support::molecule(
                &ctx,
                &[1, 1],
                pos,
                16.0,
                0.3,
                (vec![sp], vec![0, 0], arrays),
                "dual",
                &analytic_shells(&[0, 1]),
            )
        };
        let pos0 = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let fine_base = fine_at(&pos0);
        let fine_state = fine_base.mean_field("ghf", [1, 1], &options()).unwrap();
        let fine_cut = fine_state
            .active_model_with(
                &fine_base,
                &format!(r#"{{"orbitals": {}}}"#, fine_base.m()),
                Representation::DoubleFactorized { truncation: trunc },
            )
            .unwrap();
        let fine_prob = fine_cut
            .problem(&ctx, "jordan_wigner", true, true, true)
            .unwrap();
        let (_, fine_psi) = exact_ground(&fine_prob);
        let fine_grad = response::gradient(
            &fine_base,
            &fine_state,
            &fine_cut,
            &fine_prob,
            &fine_psi,
            &response::Options::default(),
        )
        .unwrap();
        let f_fine = fine_grad.gradient.as_slice();
        let h = 1e-4;
        let energy_at = |delta: f64| {
            let mut pos = pos0;
            pos[1][2] += delta;
            let geometry = mandacaru_math::Geometry::new(
                fine_base.geometry.numbers().to_vec(),
                pos.to_vec(),
                *fine_base.geometry.cell(),
                fine_base.geometry.pbc(),
                mandacaru_math::LengthUnit::Bohr,
            )
            .unwrap();
            let b = fine_base.at_geometry(geometry).unwrap();
            let s = b.mean_field("ghf", [1, 1], &options()).unwrap();
            let m_cut = s
                .active_model_with(
                    &b,
                    &format!(r#"{{"orbitals": {}}}"#, b.m()),
                    Representation::DoubleFactorized { truncation: trunc },
                )
                .unwrap();
            let prob = m_cut
                .problem(&ctx, "jordan_wigner", true, true, true)
                .unwrap();
            exact_ground(&prob).0
        };
        let fd = (energy_at(h) - energy_at(-h)) / (2. * h);
        let fd_miss = (f_fine[5] - fd).abs();
        eprintln!(
            "truncated spinor DF (1e-2 Ha): vs RHF DF {rhf_miss:.2e}, vs FD (0.3 Bohr grid) {fd_miss:.2e} Ha/Bohr"
        );
        assert!(fd_miss < 1e-6, "{fd_miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn spinor_subspace_force_matches_collinear_and_fd() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let pos0 = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let base = integrals(&ctx, &pos0, "dual");
        let exact_root = |method: &str, root: usize| {
            let state = base.mean_field(method, [1, 1], &options()).unwrap();
            let model = state.model(&base).unwrap();
            let problem = model
                .problem(&ctx, "jordan_wigner", true, true, true)
                .unwrap();
            let dense = problem.dense.as_ref().unwrap();
            let d = problem.basis.as_ref().unwrap().len();
            let (levels, vectors) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
            let mut order: Vec<usize> = (0..d).collect();
            order.sort_by(|&a, &b| levels[a].total_cmp(&levels[b]));
            let k = order[root];
            let psi: Vec<C64> = vectors.column(k).iter().copied().collect();
            let grad = response::subspace_gradient(
                &base,
                &state,
                &model,
                &problem,
                &psi,
                &response::SubspaceOptions {
                    weights: &[0.6, 0.4],
                    ansatz: None,
                    lagrangian: Default::default(),
                    internal: false,
                },
            )
            .unwrap();
            (levels[k], grad.gradient.as_slice().to_vec())
        };
        for root in [0, 1] {
            let (e_uhf, f_uhf) = exact_root("uhf", root);
            let (e_ghf, f_ghf) = exact_root("ghf", root);
            assert!(
                (e_uhf - e_ghf).abs() < 1e-9,
                "root {root}: energy miss {:e}",
                (e_uhf - e_ghf).abs()
            );
            let miss = gap(&f_uhf, &f_ghf);
            assert!(miss < 1e-10, "root {root}: subspace force miss {miss:e}");
        }

        // Central FD check of spinor subspace_gradient on root 1.
        let (_, f_sub) = exact_root("ghf", 1);
        let h = 1e-4;
        let energy_at = |delta: f64| {
            let mut pos = pos0;
            pos[1][2] += delta;
            let b = integrals(&ctx, &pos, "dual");
            let s = b.mean_field("ghf", [1, 1], &options()).unwrap();
            let m = s.model(&b).unwrap();
            let p = m.problem(&ctx, "jordan_wigner", true, true, true).unwrap();
            let dense = p.dense.as_ref().unwrap();
            let d = p.basis.as_ref().unwrap().len();
            let (levels, _) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
            let mut sorted = levels.as_slice().to_vec();
            sorted.sort_by(|a, b| a.total_cmp(b));
            sorted[1]
        };
        let fd = (energy_at(h) - energy_at(-h)) / (2. * h);
        let fd_miss = (f_sub[5] - fd).abs();
        assert!(fd_miss < 1e-6, "spinor subspace FD miss: {fd_miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn spinor_device_gradient_and_transfer_work_end_to_end() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let pos0 = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
        let base = integrals(&ctx, &pos0, "dual");
        let state = base.mean_field("ghf", [1, 1], &options()).unwrap();
        let model = state.model(&base).unwrap();
        let problem = model
            .problem(&ctx, "jordan_wigner", true, true, true)
            .unwrap();
        let (_, psi) = exact_ground(&problem);
        let exact = response::gradient(
            &base,
            &state,
            &model,
            &problem,
            &psi,
            &response::Options::default(),
        )
        .unwrap();
        let rdm = mandacaru_quantum::properties::spin_orbital_transition_rdms(
            &ctx,
            &problem.encoding,
            problem.register("spinor device test").unwrap(),
            &psi,
            &psi,
        )
        .unwrap();
        let two = rdm.two.unwrap();
        let measured = response::MeasuredSpinorDensities {
            one: rdm.one.as_slice(),
            two: two.as_slice(),
            one_error: None,
            two_error: None,
        };
        let dev = response::spinor_device_gradient(&base, &state, &model, &measured, None, false)
            .unwrap();
        let miss = gap(exact.gradient.as_slice(), dev.gradient.as_slice());
        assert!(miss < 1e-10, "spinor device vs variational miss: {miss:e}");

        // Spinor transfer=True handover across a small geometry displacement.
        let indices: Vec<usize> = (0..problem.pool.len().min(2)).collect();
        let params = vec![0.05; indices.len()];
        let handover = mandacaru_quantum::transfer::capture(
            mandacaru_quantum::transfer::Frame {
                integrals: &base,
                reference: &state,
                model: &model,
                problem: &problem,
            },
            &indices,
            &params,
        )
        .unwrap();
        let mut pos1 = pos0;
        pos1[1][2] += 0.02;
        let base1 = integrals(&ctx, &pos1, "dual");
        let state1 = base1.mean_field("ghf", [1, 1], &options()).unwrap();
        let model1 = state1.model(&base1).unwrap();
        let problem1 = model1
            .problem(&ctx, "jordan_wigner", true, true, true)
            .unwrap();
        let seed = mandacaru_quantum::transfer::carry(
            &handover,
            mandacaru_quantum::transfer::Frame {
                integrals: &base1,
                reference: &state1,
                model: &model1,
                problem: &problem1,
            },
            0.9,
        )
        .unwrap();
        assert!(seed.accepted, "spinor transfer refused: {}", seed.reason);
        assert!(seed.confidence > 0.9);
        assert!(!seed.indices.is_empty());
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn device_gradient_past_256_rdm_elements_propagates_bounded_error() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let mut arrays = Arrays::new();
        let sp = paw_molecular_support::species(&ctx, &mut arrays);
        let base = paw_molecular_support::molecule(
            &ctx,
            &[1, 1],
            &[[0., 0.1, -0.8], [0.05, 0., 0.8]],
            8.0,
            0.6,
            (vec![sp], vec![0, 0], arrays),
            "dual",
            &analytic_shells(&[0, 1]),
        );
        let reference = base.mean_field("rhf", [1, 1], &options()).unwrap();
        let model = reference
            .active_model_with(
                &base,
                r#"{"orbitals": 6}"#,
                mandacaru_molecular::double_factorized::Representation::Dense,
            )
            .unwrap();
        let m = model.m;
        assert!(
            m >= 6,
            "need m >= 6 so unique 2-RDM orbits exceed 256, got m={m}"
        );
        let mut one = vec![0.0; m * m];
        one[0] = 2.0;
        let two = vec![0.0; m.pow(4)];
        let one_err = vec![1e-4; m * m];
        let two_err = vec![1e-4; m.pow(4)];
        let exact = response::device_gradient(
            &base,
            &reference,
            &model,
            &response::MeasuredDensities {
                one: &one,
                two: &two,
                one_error: None,
                two_error: None,
            },
            None,
            false,
        )
        .unwrap();
        let noisy = response::device_gradient(
            &base,
            &reference,
            &model,
            &response::MeasuredDensities {
                one: &one,
                two: &two,
                one_error: Some(&one_err),
                two_error: Some(&two_err),
            },
            None,
            false,
        )
        .unwrap();
        assert!(
            noisy.elements > response::DEVICE_ERROR_ELEMENTS,
            "expected > {} orbits, got {}",
            response::DEVICE_ERROR_ELEMENTS,
            noisy.elements
        );
        let miss = gap(exact.gradient.as_slice(), noisy.gradient.as_slice());
        assert!(miss < 1e-12, "gradient changed with error: {miss:e}");
        let max_err = noisy.error.as_slice().iter().copied().fold(0f64, f64::max);
        assert!(
            max_err.is_finite() && max_err > 0. && max_err < 0.1,
            "err={max_err:e}"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
