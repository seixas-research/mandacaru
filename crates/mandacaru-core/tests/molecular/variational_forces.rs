//! The analytic gradient of a variational state on a PAW-LCAO reference
//! (`molecular::variational_gradient`), gated step by step against independent derivatives on
//! the synthetic PAW hydrogen molecule of `paw_forces_support` (no dataset files).
use crate::paw_forces_support;
use crate::variational_forces_support;

use mandacaru_math::{Context, Geometry, LengthUnit, C64};
use mandacaru_molecular::{
    transform, variational_gradient::extended_rdms, variational_gradient::two_body_forms,
    variational_gradient::FixedDensities, MeanField, MolecularIntegrals,
};
use mandacaru_quantum::ModelProblem;
use mandacaru_quantum::{properties, SolveOptions};
use nalgebra::DMatrix;
use paw_forces_support::synthetic::{integrals, solve, Method, H2};

fn real(matrix: &DMatrix<C64>) -> DMatrix<f64> {
    assert!(matrix.iter().all(|v| v.im.abs() < 1e-12));
    matrix.map(|v| v.re)
}

/// The raw-AO coefficients of the model orbitals of a mean-field state.
fn raw_orbitals(base: &MolecularIntegrals, state: &MeanField) -> DMatrix<f64> {
    &base.lowdin * real(&state.model_orbitals)
}

fn moved(base: &MolecularIntegrals, atom: usize, axis: usize, delta: f64) -> MolecularIntegrals {
    let mut positions = base.geometry.positions().to_vec();
    positions[atom][axis] += delta;
    let geometry = Geometry::new(
        base.geometry.numbers().to_vec(),
        positions,
        *base.geometry.cell(),
        base.geometry.pbc(),
        LengthUnit::Bohr,
    )
    .unwrap();
    base.at_geometry_with_fixed_pivots(geometry).unwrap()
}

/// `sum gamma h + 1/2 sum Gamma <pq|rs> + E_nn` of the raw-AO orbitals `a` on `integrals`.
fn energy_at_fixed_orbitals(
    integrals: &MolecularIntegrals,
    a: &DMatrix<f64>,
    one: &[f64],
    two: &[f64],
) -> f64 {
    let ctx = &integrals.context;
    let m = integrals.m();
    let t = a.ncols();
    let c = integrals.lowdin.clone().try_inverse().unwrap() * a;
    let c = c.map(|v| C64::new(v, 0.));
    let h = DMatrix::from_row_slice(m, m, integrals.one.as_slice()).map(|v| C64::new(v, 0.));
    let h = c.adjoint() * h * &c;
    let eri = integrals.eri().unwrap();
    let g = transform::four(ctx, &eri, [&c, &c, &c, &c]).unwrap();
    let mut energy = integrals.nuclear;
    for p in 0..t {
        for q in 0..t {
            energy += one[p * t + q] * h[(p, q)].re;
        }
    }
    for (d, v) in two.iter().zip(g.as_slice()) {
        energy += 0.5 * d * v.re;
    }
    energy
}

#[test]
fn the_fixed_density_gradient_of_the_hartree_fock_determinant_is_the_analytic_force() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let state = solve(&base, Method::Hf("rhf"), [1, 1]);
        let reference = base.gradient(&state).unwrap();
        let all = raw_orbitals(&base, &state);
        let occupied = all.columns(0, 1).into_owned();
        // The determinant as one doubly occupied "frozen" orbital: gamma = 2, Gamma = 4 - 2.
        let (one, two) = extended_rdms(1, &[], &[]).unwrap();
        let p = &occupied * DMatrix::from_row_slice(1, 1, &one) * occupied.transpose();
        let w = &occupied * occupied.transpose() * (2. * state.energies[0][0]);
        let densities = FixedDensities {
            one: p,
            weighted: w,
            frame: occupied,
            two: two_body_forms(&two, 1).unwrap(),
            cluster_frame: None,
        };
        let gradient = base.fixed_density_gradient(&densities).unwrap();
        let worst = gradient
            .total
            .as_slice()
            .iter()
            .zip(reference.total.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max);
        for (k, v) in gradient.total.as_slice().iter().enumerate() {
            println!("HF determinant component {k}: analytic {v:.16e} Ha/Bohr");
        }
        println!("HF determinant: max |dE - paw_gradient| = {worst:.3e} Ha/Bohr");
        assert!(worst < 1e-10, "{worst:.3e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_fixed_density_gradient_of_an_adapt_state_is_the_derivative_at_fixed_orbitals() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let state = solve(&base, Method::Hf("rhf"), [1, 1]);
        let model = state.model(&base).unwrap();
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
        let rdm = properties::spatial_rdms(
            &ctx,
            &problem.encoding,
            problem.register("test").unwrap(),
            solved.state.as_slice(),
        )
        .unwrap();
        let t = rdm.m;
        let one: Vec<f64> = rdm.one.as_slice().iter().map(|v| v.re).collect();
        let two: Vec<f64> = rdm.two.as_slice().iter().map(|v| v.re).collect();
        let a = raw_orbitals(&base, &state);
        assert_eq!(a.ncols(), t);
        let p = &a * DMatrix::from_row_slice(t, t, &one) * a.transpose();
        let m = base.m();
        let densities = FixedDensities {
            one: p,
            weighted: DMatrix::zeros(m, m),
            frame: a.clone(),
            two: two_body_forms(&two, t).unwrap(),
            cluster_frame: None,
        };
        assert!((energy_at_fixed_orbitals(&base, &a, &one, &two) - solved.energy).abs() < 1e-9);
        let gradient = base.fixed_density_gradient(&densities).unwrap();
        // A sanity check, not a finite difference (the family's one is
        // `the_analytic_force_of_a_full_space_adapt_state_matches_the_finite_difference_oracle`).
        // H2 lies along z: the gradient is finite, across the bond zero, along it not zero and
        // equal and opposite on the two atoms (the energy at fixed orbitals is a rigid-motion
        // invariant).
        let g = gradient.total.as_slice();
        println!("ADAPT state at fixed orbitals: gradient {g:?}");
        assert!(g.iter().all(|v| v.is_finite()));
        let transverse = [0, 1, 3, 4].iter().fold(0f64, |m, &k| m.max(g[k].abs()));
        assert!(transverse < 1e-8, "transverse {transverse:e}");
        assert!((g[2] + g[5]).abs() < 1e-8, "net force {:e}", g[2] + g[5]);
        assert!(g[2].abs() > 1e-4, "no force along the bond");
    }
    assert_eq!(ctx.memory_used(), 0);
}

const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = 27.211386245988 / 0.529177210903;

/// How a variational force is checked: against the finite-difference oracle (displaced SCF,
/// selector and Hamiltonian, Richardson steps of 1e-3 Bohr) along the one internal coordinate of
/// the diatomic (the family's single oracle check, `the_analytic_force_of_a_full_space_adapt_state_matches_the_finite_difference_oracle`),
/// or by sanity: finite, nonzero along the bond, zero across it, summing to zero over the atoms.
#[derive(Clone, Copy)]
enum Check {
    Oracle,
    Sanity,
}

/// The analytic force of an ADAPT state of the H2 molecule, checked as `check` says. `shift` moves
/// the parameters off the optimum, so the Z-vector correction enters the force.
fn parity(
    positions: &[[f64; 3]],
    particles: [usize; 2],
    active: Option<&str>,
    shift: f64,
    check: Check,
) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, positions, "lda");
        parity_with(&base, "rhf", particles, active, shift, check);
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn parity_with(
    base: &MolecularIntegrals,
    kind: &'static str,
    particles: [usize; 2],
    active: Option<&str>,
    shift: f64,
    check: Check,
) {
    use mandacaru_quantum::lagrangian::Ansatz;
    use mandacaru_quantum::response;
    use variational_forces_support::oracle;
    let ctx = &base.context;
    {
        let state = solve(base, Method::Hf(kind), particles);
        let model = match active {
            Some(spec) => std::sync::Arc::new(state.active_model(base, spec).unwrap()),
            None => state.model(base).unwrap(),
        };
        let problem = model
            .problem(ctx, "jordan_wigner", true, false, true)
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
        // The solver's last point, continued to a force-grade gradient when it stopped loosely
        // (`lagrangian::Polishing`): the oracle differentiates the state it is given, so it gets
        // the polished state the analytic force is taken at.
        let optimum = problem
            .polish(
                &Ansatz {
                    indices: &solved.indices,
                    parameters: &solved.parameters,
                    product_form: true,
                },
                problem
                    .prepare_state(&solved.indices, &solved.parameters, true)
                    .unwrap()
                    .as_slice(),
                &Default::default(),
            )
            .unwrap()
            .map_or_else(|| solved.parameters.clone(), |p| p.parameters);
        let theta: Vec<f64> = optimum
            .iter()
            .enumerate()
            .map(|(k, t)| t + shift * ((k + 1) as f64).cos())
            .collect();
        let prepared = problem
            .prepare_state(&solved.indices, &theta, true)
            .unwrap();
        let psi = prepared.as_slice();
        let ansatz = Ansatz {
            indices: &solved.indices,
            parameters: &theta,
            product_form: true,
        };
        let internal = matches!(check, Check::Oracle);
        let analytic = response::gradient(
            base,
            &state,
            &model,
            &problem,
            psi,
            &response::Options {
                ansatz: Some(ansatz),
                internal,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(analytic.scheme, "analytic");
        println!("{active:?} energy {:.16e}", analytic.energy);
        if matches!(check, Check::Sanity) {
            // H2 lies along z: the transverse components vanish, the two atoms' z components
            // cancel, and the bond is stretched past its equilibrium so the force is not zero.
            let g = analytic.gradient.as_slice();
            println!("{active:?} sanity: gradient {g:?}");
            assert_eq!(g.len(), 6);
            assert!(g.iter().all(|v| v.is_finite()));
            let transverse = [0, 1, 3, 4].iter().fold(0f64, |m, &k| m.max(g[k].abs()));
            assert!(transverse < 1e-6, "transverse {transverse:e}");
            assert!((g[2] + g[5]).abs() < 1e-6, "net force {:e}", g[2] + g[5]);
            assert!(g[2].abs() > 1e-4, "no force along the bond");
            assert!(
                analytic.cphf_residual < 1e-6,
                "{:e}",
                analytic.cphf_residual
            );
            return;
        }
        let reference = oracle::gradient(
            base,
            &state,
            &model,
            &problem,
            psi,
            &oracle::Options {
                active_spec: active,
                ansatz: Some(ansatz),
                internal,
                ..Default::default()
            },
        )
        .unwrap();
        assert!((analytic.energy - reference.energy).abs() < 1e-10);
        let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
        let mut worst = 0f64;
        for (k, (a, b)) in analytic
            .gradient
            .as_slice()
            .iter()
            .zip(reference.gradient.as_slice())
            .enumerate()
        {
            println!("{active:?} component {k}: analytic {a:.16e} oracle {b:.10e} Ha/Bohr");
            worst = worst.max((a - b).abs() * to_ev);
        }
        let estimate = reference.estimate.unwrap() * to_ev;
        println!(
            "{active:?} shift {shift}: max |F - F_oracle| = {worst:.3e} eV/A \
             (oracle estimate {estimate:.3e} eV/A), reference stationarity {:.2e}, CPHF residual {:.2e}, forms {}",
            analytic.reference_stationarity, analytic.cphf_residual, analytic.forms
        );
        assert!(worst < estimate.max(1e-6), "{worst:.3e} eV/A");
    }
}

/// The one finite-difference check of the variational force family (and of the double-factorized
/// force family, whose truncated oracle was dropped): the full-space ADAPT state of H2 against the
/// oracle along the bond.
#[test]
fn the_analytic_force_of_a_full_space_adapt_state_matches_the_finite_difference_oracle() {
    parity(&H2, [1, 1], None, 0., Check::Oracle);
}

/// A sanity check (the family's finite-difference oracle is
/// `the_analytic_force_of_a_full_space_adapt_state_matches_the_finite_difference_oracle`): the
/// force of an MP2 active-space ADAPT state off its optimum is finite, along the bond only, and
/// sums to zero over the atoms.
#[test]
fn the_analytic_force_of_an_mp2_active_space_adapt_state_is_a_force_along_the_bond() {
    parity(
        &H2,
        [1, 1],
        Some(r#"{"orbitals": 4, "method": "mp2"}"#),
        0.02,
        Check::Sanity,
    );
}

/// Linear H4: two occupied orbitals, degenerate pi pairs, a frozen orbital.
const H4: [[f64; 3]; 4] = [[0., 0., -2.5], [0., 0., -0.8], [0., 0., 0.9], [0., 0., 2.6]];

/// A state the solver left loosely converged (a short optimizer budget from a displaced start,
/// the stop the ADAPT growth steps of the 6-orbital H4 case end on) is refused without the polish
/// when its Hessian has a negative curvature beyond the noise cutoff, and with it is continued to
/// a stationary state of lower energy that the Lagrangian correction accepts.
#[test]
fn a_loosely_stopped_h4_state_is_polished_to_a_stationary_one_before_its_force() {
    use mandacaru_quantum::{
        lagrangian::Ansatz, lagrangian::Options, lagrangian::Polishing, lagrangian::Residual,
        optimizer,
    };
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H4, "lda");
        let state = solve(&base, Method::Hf("rhf"), [2, 2]);
        let model = std::sync::Arc::new(
            state
                .active_model(&base, r#"{"orbitals": 6, "method": "mp2"}"#)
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
        let objective = |theta: &[f64]| {
            let at = problem.evaluate(&solved.indices, theta, true)?;
            Ok((at.energy, at.gradient))
        };
        let off = Options {
            polish: None,
            ..Default::default()
        };
        let (mut in_band, mut refused) = (0, 0);
        for budget in [60usize, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160] {
            let start: Vec<f64> = solved
                .parameters
                .iter()
                .enumerate()
                .map(|(k, t)| t + 0.05 * ((k + 1) as f64).cos())
                .collect();
            let stop = optimizer::minimize(
                &ctx,
                &start,
                &optimizer::Options {
                    tolerance: Some(1e-9),
                    max_iterations: budget,
                    ..Default::default()
                },
                objective,
            )
            .unwrap();
            let ansatz = Ansatz {
                indices: &solved.indices,
                parameters: &stop.parameters,
                product_form: true,
            };
            let held = problem
                .prepare_state(&solved.indices, &stop.parameters, true)
                .unwrap();
            let held = held.as_slice();
            // The ceiling of the polish band is raised so that every short budget qualifies; the
            // default (1e-6) is the production band.
            let defaults = Options {
                polish: Some(Polishing {
                    ceiling: 1e-4,
                    ..Default::default()
                }),
                ..Default::default()
            };
            let Some(polished) = problem.polish(&ansatz, held, &defaults).unwrap() else {
                continue; // stationary already, or off the optimum on purpose (above the ceiling)
            };
            in_band += 1;
            let report = &polished.report;
            println!(
                "budget {budget}: |g| {:.3e} -> {:.3e} (largest {:.3e}), dE {:.3e}, moved {:.3e}, {} steps, {}",
                report.gradient_before,
                report.gradient_after,
                report.max_gradient_after,
                report.energy_change,
                report.distance,
                report.steps,
                report.message
            );
            assert!(report.converged, "{}", report.message);
            assert!(report.max_gradient_after <= 1e-11);
            assert!(
                report.energy_change <= 1e-13,
                "{:.3e}",
                report.energy_change
            );
            let polished_ansatz = Ansatz {
                parameters: &polished.parameters,
                ..ansatz
            };
            let residual = problem
                .lagrangian(&polished_ansatz, polished.state.as_slice(), &defaults)
                .unwrap();
            assert!(
                matches!(residual, Residual::Stationary { .. }),
                "|g| {:.3e}",
                residual.gradient_norm()
            );
            if let Err(error) = problem.lagrangian(&ansatz, held, &off) {
                refused += 1;
                assert!(error.to_string().contains("negative curvature"), "{error}");
            }
        }
        assert!(
            in_band >= 4,
            "only {in_band} budgets stopped inside the polish band"
        );
        assert!(
            refused >= 3,
            "only {refused} loose stops were refused without the polish"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_degenerate_pair_is_aligned_by_rotation_and_a_split_pair_keeps_its_own() {
    // Four orbitals, one occupied; orbitals 1 and 2 are an exactly degenerate empty pair (as the
    // pi virtuals of LiH). The displaced SCF returns that pair rotated by 0.9 rad, which an
    // assignment cannot undo: the aligned frame must be the reference one. When the pair is split,
    // its rotation is physical and stays (only the order and phase are matched).
    let context = Context::new(Some(1), 32 << 20).unwrap();
    let identity = DMatrix::identity(4, 4).map(|v| C64::new(v, 0.));
    let (c, s) = (0.9f64.cos(), 0.9f64.sin());
    let mut rotated = identity.clone();
    rotated[(1, 1)] = C64::new(c, 0.);
    rotated[(2, 1)] = C64::new(s, 0.);
    rotated[(1, 2)] = C64::new(-s, 0.);
    rotated[(2, 2)] = C64::new(c, 0.);
    let aligned = |labels: &[f64]| {
        let alignment = variational_forces_support::oracle::align_orbitals(
            &context,
            &identity,
            &rotated,
            [1, 1],
            0.5,
            Some(labels),
            Some(labels),
        )
        .unwrap();
        // The aligned frame: column p is sum_a rotated_a W[a, p].
        DMatrix::from_fn(4, 4, |row, p| {
            alignment.columns[p]
                .iter()
                .map(|&(a, w)| rotated[(row, a)] * w)
                .sum::<C64>()
        })
    };
    let degenerate = aligned(&[-0.5, 0.26, 0.26, 1.2]);
    assert!((&degenerate - &identity).norm() < 1e-12, "{degenerate}");
    let split = aligned(&[-0.5, 0.20, 0.26, 1.2]);
    assert!(
        (&split - &identity).norm() > 0.5,
        "a split pair keeps its physical rotation"
    );
    // Without labels the frame is matched by order and phase only, as before.
    let unlabeled = variational_forces_support::oracle::align_orbitals(
        &context,
        &identity,
        &rotated,
        [1, 1],
        0.5,
        None,
        None,
    )
    .unwrap();
    assert!(unlabeled.columns.iter().all(|column| column.len() == 1));
    // An occupied and an empty orbital of equal energy are never mixed.
    let crossing = variational_forces_support::oracle::align_orbitals(
        &context,
        &identity,
        &identity,
        [1, 1],
        0.5,
        Some(&[0.3, 0.3, 0.5, 0.7]),
        Some(&[0.3, 0.3, 0.5, 0.7]),
    )
    .unwrap();
    assert!(crossing.columns.iter().all(|column| column.len() == 1));
    assert_eq!(context.memory_used(), 0);
}

/// A triplet H2: the two active natural orbitals are an exactly degenerate pair (both singly
/// occupied), so the whole response inside the active space is the Lowdin gauge.
/// A sanity check, not an oracle (see
/// `the_analytic_force_of_a_full_space_adapt_state_matches_the_finite_difference_oracle`).
#[test]
fn a_triplet_with_a_degenerate_active_pair_has_a_force_along_the_bond() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        parity_with(
            &base,
            "uhf",
            [2, 0],
            Some(r#"{"orbitals": 2}"#),
            0.,
            Check::Sanity,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A triplet H2 with an MP2 active space on its unrestricted reference: the open-shell MP2 has
/// alpha electrons only (singles and same-spin pairs), and the third and fourth active orbitals are
/// the most occupied virtual natural orbitals, an exactly degenerate pair (n = 3.5e-4 twice) kept
/// whole: an active space that cuts it has no continuous frame for a displaced calculation to
/// follow. A sanity check, not an oracle (see
/// `the_analytic_force_of_a_full_space_adapt_state_matches_the_finite_difference_oracle`).
#[test]
fn a_triplet_with_an_mp2_active_space_has_a_force_along_the_bond() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        parity_with(
            &base,
            "uhf",
            [2, 0],
            Some(r#"{"orbitals": 4, "method": "mp2"}"#),
            0.01,
            Check::Sanity,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The subspace (ensemble) force of a variational search: **two finite differences** of the
/// subspace family are kept, the converged ensemble's ground root and the shifted Lagrangian's
/// Z-vector branch at the first excited root that takes it; every other root is a sanity check.
#[test]
fn subspace_vasqa_ground_and_excited_analytic_forces_match_finite_differences() {
    use mandacaru_quantum::{
        lagrangian::Ansatz, optimizer, response, response::SubspaceOptions,
        search::vasqa::SearchOptions,
    };

    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let state = solve(&base, Method::Hf("rhf"), [1, 1]);
        let active = r#"{"orbitals": 2, "method": "energy"}"#;
        let model = std::sync::Arc::new(state.active_model(&base, active).unwrap());
        let problem = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        // Four weights span all four determinants of H2's (1,1) active sector so both
        // ground (root 0) and doubly-excited (root 3) eigenstates couple to the ansatz.
        let weights = [0.6, 0.25, 0.1, 0.05];
        let search = SearchOptions {
            max_steps: 24,
            max_length: 2,
            move_weights: [1., 0.5, 0.5],
            temperatures: [0.02, 0.0005],
            length_penalty: 0.,
            proposal_temperature: 0.1,
            uniform: false,
            warm_start: true,
            ..Default::default()
        };
        let found = problem
            .search_subspace(&search, &weights, &[], &[])
            .unwrap();
        assert!(!found.solution.indices.is_empty());
        let indices = found.solution.indices.clone();
        let solve_opts = SolveOptions {
            adapt: true,
            max_growth: indices.len(),
            optimizer: optimizer::Options {
                tolerance: Some(1e-12),
                ..Default::default()
            },
            ..Default::default()
        };
        let solved = problem
            .solve_subspace_sequence(
                &solve_opts,
                &weights,
                Some(&found.solution.parameters),
                Some(&indices),
            )
            .unwrap();
        let states = solved.states.as_slice();
        let d = states.len() / weights.len();
        let ansatz = Ansatz {
            indices: &solved.indices,
            parameters: &solved.parameters,
            product_form: true,
        };
        let h = 2e-4;
        let mut excited_lagrangian_tested = false;
        for root in 0..weights.len() {
            let psi_root = &states[root * d..(root + 1) * d];
            let analytic = response::subspace_gradient(
                &base,
                &state,
                &model,
                &problem,
                psi_root,
                &SubspaceOptions {
                    weights: &weights,
                    ansatz: Some(ansatz),
                    lagrangian: Default::default(),
                    internal: false,
                },
            )
            .unwrap();
            assert_eq!(analytic.scheme, "analytic");
            assert!((analytic.energy - solved.energies[root]).abs() < 1e-10);
            // The converged ensemble is left as it is (`lagrangian::Polishing`): the force is the
            // one of the state the solver stopped at.
            println!(
                "subspace root {root}: polish {:?}, skipped {:?}",
                analytic.polish.as_ref().map(|p| p.gradient_before),
                analytic.polish_skipped
            );
            let analytic_z = analytic.gradient.as_slice()[5];
            println!("subspace root {root} analytic dE/dz {analytic_z:.16e}");
            // The finite difference of the converged ensemble is held at the ground root; the
            // excited roots' force is a sanity check (finite, atoms summing to zero up to the
            // egg box) and their Z-vector branch is held below by the shifted Lagrangian.
            if root == 0 {
                let eval_at = |delta: f64| -> f64 {
                    let disp = moved(&base, 1, 2, delta);
                    let disp_scf = solve(&disp, Method::Hf("rhf"), [1, 1]);
                    let disp_model = disp_scf.active_model(&disp, active).unwrap();
                    let disp_problem = disp_model
                        .problem(&ctx, "jordan_wigner", true, false, true)
                        .unwrap();
                    let disp_solved = disp_problem
                        .solve_subspace_sequence(
                            &solve_opts,
                            &weights,
                            Some(&solved.parameters),
                            Some(&solved.indices),
                        )
                        .unwrap();
                    disp_solved.energies[root]
                };
                let fd_z = (eval_at(h) - eval_at(-h)) / (2. * h);
                assert!(
                    (analytic_z - fd_z).abs() < 5e-7,
                    "root {root} converged dE/dz mismatch: analytic={analytic_z:.10} fd={fd_z:.10}"
                );
            } else {
                let g = analytic.gradient.as_slice();
                assert!(g.iter().all(|v| v.is_finite()));
                assert!(
                    (g[2] + g[5]).abs() < 1e-4,
                    "root {root}: net force {:e}",
                    g[2] + g[5]
                );
            }

            let shifted_params: Vec<f64> = solved
                .parameters
                .iter()
                .enumerate()
                .map(|(k, t)| t + 0.04 * ((k + 1) as f64).cos())
                .collect();
            let shifted_ansatz = Ansatz {
                indices: &solved.indices,
                parameters: &shifted_params,
                product_form: true,
            };
            let shifted_res = problem
                .solve_subspace_sequence(
                    &SolveOptions {
                        adapt: true,
                        max_growth: solved.indices.len(),
                        optimizer: optimizer::Options {
                            max_iterations: 0,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    &weights,
                    Some(&shifted_params),
                    Some(&solved.indices),
                )
                .unwrap();
            assert_eq!(shifted_res.parameters, shifted_params);
            let shifted_states = shifted_res.states.as_slice();
            let shifted_root = &shifted_states[root * d..(root + 1) * d];
            let lagrangian = response::subspace_gradient(
                &base,
                &state,
                &model,
                &problem,
                shifted_root,
                &SubspaceOptions {
                    weights: &weights,
                    ansatz: Some(shifted_ansatz),
                    lagrangian: Default::default(),
                    internal: false,
                },
            )
            .unwrap();
            if let mandacaru_quantum::lagrangian::SubspaceResidual::Corrected {
                z: fixed_z, ..
            } = problem
                .subspace_lagrangian(&shifted_ansatz, &weights, shifted_root, &Default::default())
                .unwrap()
            {
                // One finite difference of the Z-vector branch, at the first excited root that
                // takes it; the others are sanity checks.
                let hold_fd = root > 0 && !excited_lagrangian_tested;
                if root > 0 {
                    excited_lagrangian_tested = true;
                }
                let shifted_surface_at = |delta: f64| -> f64 {
                    let disp = moved(&base, 1, 2, delta);
                    let disp_scf = solve(&disp, Method::Hf("rhf"), [1, 1]);
                    let disp_model = disp_scf.active_model(&disp, active).unwrap();
                    let disp_problem = disp_model
                        .problem(&ctx, "jordan_wigner", true, false, true)
                        .unwrap();
                    let d_sub = disp_problem.register("sub").unwrap().len();
                    let disp_res = disp_problem
                        .solve_subspace_sequence(
                            &SolveOptions {
                                adapt: true,
                                max_growth: solved.indices.len(),
                                optimizer: optimizer::Options {
                                    max_iterations: 0,
                                    ..Default::default()
                                },
                                ..Default::default()
                            },
                            &weights,
                            Some(&shifted_params),
                            Some(&solved.indices),
                        )
                        .unwrap();
                    let ref_rows = disp_problem.subspace_ref_rows(weights.len()).unwrap();
                    let mut g_ens = vec![0.; solved.indices.len()];
                    for (&row, &w) in ref_rows.iter().zip(&weights) {
                        let mut seed = vec![C64::new(0., 0.); d_sub];
                        seed[row] = C64::new(1., 0.);
                        let ev = disp_problem
                            .evaluate_from_state(&solved.indices, &shifted_params, true, &seed)
                            .unwrap();
                        for (acc, &g) in g_ens.iter_mut().zip(&ev.gradient) {
                            *acc += w * g;
                        }
                    }
                    let z_dot_g: f64 = fixed_z.iter().zip(&g_ens).map(|(a, b)| a * b).sum();
                    disp_res.energies[root] - z_dot_g
                };
                let shifted_z = lagrangian.gradient.as_slice()[5];
                println!("subspace root {root} shifted analytic dE/dz {shifted_z:.16e}");
                if hold_fd {
                    let shifted_fd_z = (shifted_surface_at(h) - shifted_surface_at(-h)) / (2. * h);
                    assert!(
                        (shifted_z - shifted_fd_z).abs() < 5e-7,
                        "root {root} shifted Lagrangian d(E - z.g_ens)/dz mismatch: analytic={shifted_z:.10} fd={shifted_fd_z:.10}"
                    );
                } else {
                    let g = lagrangian.gradient.as_slice();
                    assert!(g.iter().all(|v| v.is_finite()));
                }
            }
        }
        assert!(
            excited_lagrangian_tested,
            "at least one excited eigenstate should test the active Lagrangian Z-vector branch"
        );

        // Verify K=1 exact parity with single-state response::gradient
        let ss = problem
            .solve(
                &SolveOptions {
                    adapt: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        let ss_p: Vec<f64> = ss.parameters.iter().map(|t| t + 0.04).collect();
        let ss_eval = problem.prepare_state(&ss.indices, &ss_p, true).unwrap();
        let ss_psi = ss_eval.as_slice();
        let ss_ansatz = Ansatz {
            indices: &ss.indices,
            parameters: &ss_p,
            product_form: true,
        };
        let g_single = response::gradient(
            &base,
            &state,
            &model,
            &problem,
            ss_psi,
            &response::Options {
                ansatz: Some(ss_ansatz),
                ..Default::default()
            },
        )
        .unwrap();
        let g_sub1 = response::subspace_gradient(
            &base,
            &state,
            &model,
            &problem,
            ss_psi,
            &SubspaceOptions {
                weights: &[1.0],
                ansatz: Some(ss_ansatz),
                lagrangian: Default::default(),
                internal: false,
            },
        )
        .unwrap();
        assert!((g_single.gradient.as_slice()[5] - g_sub1.gradient.as_slice()[5]).abs() < 1e-13);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The ensemble of a Subspace-ADAPT state the optimizer stopped loosely at (a short budget from a
/// displaced start) is polished with the objective the subspace was minimized under: to a
/// force-grade ensemble gradient, at the operator sequence, with the root the force
/// differentiates followed by overlap. The force at the polished state is that of the tightly
/// converged one, a state displaced farther than the ceiling is left as it is, and the weight
/// `[1.0]` is the single-state polish.
#[test]
fn a_loosely_stopped_subspace_ensemble_is_polished_to_a_stationary_one_before_its_force() {
    use mandacaru_quantum::{
        lagrangian::Ansatz, lagrangian::Options, lagrangian::Polishing, lagrangian::Skip,
        lagrangian::Verdict, optimizer, response, response::SubspaceOptions,
    };
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        let state = solve(&base, Method::Hf("rhf"), [1, 1]);
        let active = r#"{"orbitals": 2, "method": "energy"}"#;
        let model = std::sync::Arc::new(state.active_model(&base, active).unwrap());
        let problem = model
            .problem(&ctx, "jordan_wigner", true, false, true)
            .unwrap();
        let weights = [0.6, 0.25, 0.1, 0.05];
        let tight = SolveOptions {
            adapt: true,
            optimizer: optimizer::Options {
                tolerance: Some(1e-13),
                ..Default::default()
            },
            ..Default::default()
        };
        let grown = problem.solve_subspace(&tight, &weights, None).unwrap();
        let indices = grown.indices.clone();
        let tight = SolveOptions {
            max_growth: indices.len(),
            ..tight
        };
        let d = problem.register("sub").unwrap().len();
        let at_tight = |root: usize| {
            let states = grown.states.as_slice();
            response::subspace_gradient(
                &base,
                &state,
                &model,
                &problem,
                &states[root * d..(root + 1) * d],
                &SubspaceOptions {
                    weights: &weights,
                    ansatz: Some(Ansatz {
                        indices: &indices,
                        parameters: &grown.parameters,
                        product_form: true,
                    }),
                    lagrangian: Options {
                        polish: None,
                        ..Default::default()
                    },
                    internal: false,
                },
            )
            .unwrap()
        };
        let reference: Vec<_> = (0..weights.len()).map(at_tight).collect();
        // The ceiling of the polish band is raised so that every short budget qualifies; the
        // default (1e-6) is the production band.
        let banded = Options {
            polish: Some(Polishing {
                ceiling: 1e-3,
                ..Default::default()
            }),
            ..Default::default()
        };
        let off = Options {
            polish: None,
            ..Default::default()
        };
        let mut in_band = 0;
        for (budget, amplitude) in (2..=3usize).flat_map(|b| [0.02, 0.05, 0.1].map(|a| (b, a))) {
            let start: Vec<f64> = grown
                .parameters
                .iter()
                .enumerate()
                .map(|(k, t)| t + amplitude * ((k + 1) as f64).cos())
                .collect();
            let stop = problem
                .solve_subspace_sequence(
                    &SolveOptions {
                        optimizer: optimizer::Options {
                            tolerance: Some(1e-9),
                            max_iterations: budget,
                            ..Default::default()
                        },
                        ..tight.clone()
                    },
                    &weights,
                    Some(&start),
                    Some(&indices),
                )
                .unwrap();
            let ansatz = Ansatz {
                indices: &indices,
                parameters: &stop.parameters,
                product_form: true,
            };
            let roots = stop.states.as_slice();
            let mut band = false;
            for root in 0..weights.len() {
                let held = &roots[root * d..(root + 1) * d];
                let verdict = problem
                    .subspace_polish_verdict(&ansatz, &weights, held, &banded)
                    .unwrap();
                let Verdict::Polished(polished) = verdict else {
                    continue;
                };
                band = true;
                let report = &polished.report;
                println!(
                    "budget {budget} start {amplitude} root {root}: ensemble |g| {:.3e} -> {:.3e} (largest {:.3e}), \
                     ensemble dE {:.3e}, root dE {:.3e}, moved {:.3e}, {} steps, {}",
                    report.gradient_before,
                    report.gradient_after,
                    report.max_gradient_after,
                    report.ensemble_change.unwrap(),
                    report.energy_change,
                    report.distance,
                    report.steps,
                    report.message
                );
                assert!(report.converged && report.kept, "{}", report.message);
                assert!(report.max_gradient_after <= 1e-11);
                assert!(report.ensemble_change.unwrap() <= 1e-13);
                // The polished ensemble is the tightly converged one: the same bare energies.
                assert!(
                    (polished.energy - grown.energies[root]).abs() < 1e-9,
                    "root {root}: {:.12e} against {:.12e}",
                    polished.energy,
                    grown.energies[root]
                );
                // The force of the polished root (the ground and the highest one) is the converged
                // force.
                if root != 0 && root + 1 != weights.len() {
                    continue;
                }
                let force = response::subspace_gradient(
                    &base,
                    &state,
                    &model,
                    &problem,
                    held,
                    &SubspaceOptions {
                        weights: &weights,
                        ansatz: Some(ansatz),
                        lagrangian: banded,
                        internal: false,
                    },
                )
                .unwrap();
                let worst = force
                    .gradient
                    .as_slice()
                    .iter()
                    .zip(reference[root].gradient.as_slice())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f64, f64::max);
                println!("budget {budget} start {amplitude} root {root}: force - converged force {worst:.3e}");
                assert!(worst < 1e-8, "{worst:.3e}");
                assert!(force.polish.as_ref().is_some_and(|p| p.converged));
                assert!((force.energy - polished.energy).abs() < 1e-12);
            }
            in_band += usize::from(band);
        }
        assert!(
            in_band >= 3,
            "only {in_band} stops fell inside the polish band"
        );

        // A state displaced farther than the ceiling is left off the optimum on purpose.
        let displaced: Vec<f64> = grown.parameters.iter().map(|t| t + 0.04).collect();
        let far = problem
            .solve_subspace_sequence(
                &SolveOptions {
                    optimizer: optimizer::Options {
                        max_iterations: 0,
                        ..Default::default()
                    },
                    ..tight.clone()
                },
                &weights,
                Some(&displaced),
                Some(&indices),
            )
            .unwrap();
        let root = &far.states.as_slice()[..d];
        let far_ansatz = Ansatz {
            indices: &indices,
            parameters: &displaced,
            product_form: true,
        };
        assert!(matches!(
            problem
                .subspace_polish_verdict(&far_ansatz, &weights, root, &Default::default())
                .unwrap(),
            Verdict::Skipped(Skip::Displaced)
        ));
        assert!(matches!(
            problem
                .subspace_polish_verdict(&far_ansatz, &weights, root, &off)
                .unwrap(),
            Verdict::Skipped(Skip::Off)
        ));
        // The converged ensemble needs no polish.
        let converged = Ansatz {
            indices: &indices,
            parameters: &grown.parameters,
            product_form: true,
        };
        assert!(matches!(
            problem
                .subspace_polish_verdict(
                    &converged,
                    &weights,
                    &grown.states.as_slice()[..d],
                    &banded
                )
                .unwrap(),
            Verdict::Skipped(Skip::Stationary | Skip::ForceGrade)
        ));

        // One weight is the single-state polish: the same continuation of the same objective.
        let single = problem
            .solve(
                &SolveOptions {
                    adapt: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        let theta: Vec<f64> = single
            .parameters
            .iter()
            .enumerate()
            .map(|(k, t)| t + 2e-4 * ((k + 1) as f64).cos())
            .collect();
        let ansatz = Ansatz {
            indices: &single.indices,
            parameters: &theta,
            product_form: true,
        };
        let prepared = problem
            .prepare_state(&single.indices, &theta, true)
            .unwrap();
        let psi = prepared.as_slice();
        let Verdict::Polished(alone) = problem.polish_verdict(&ansatz, psi, &banded).unwrap()
        else {
            panic!("the displaced single state was not polished");
        };
        let Verdict::Polished(ensemble) = problem
            .subspace_polish_verdict(&ansatz, &[1.0], psi, &banded)
            .unwrap()
        else {
            panic!("the displaced one-root ensemble was not polished");
        };
        println!(
            "one weight: |g| {:.3e} -> {:.3e} / {:.3e}, dE {:.3e} / {:.3e}, moved {:.3e} / {:.3e}",
            alone.report.gradient_before,
            alone.report.gradient_after,
            ensemble.report.gradient_after,
            alone.report.energy_change,
            ensemble.report.energy_change,
            alone.report.distance,
            ensemble.report.distance
        );
        assert!(alone.report.converged && ensemble.report.converged);
        assert!((alone.report.gradient_before - ensemble.report.gradient_before).abs() < 1e-12);
        assert!((alone.energy - ensemble.energy).abs() < 1e-12);
        assert!(
            (ensemble.report.ensemble_change.unwrap() - ensemble.report.energy_change).abs()
                < 1e-12
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
