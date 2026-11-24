//! The analytic force of a variational state on a spinor (generalized Hartree-Fock) reference,
//! `response::gradient` on a spinor model, gated on HBr on the fully relativistic PBE set
//! (`pbe-fr`, spin-orbit term on):
//!
//! * the reference determinant through the variational route equals the mean-field spinor force;
//! * the exact ground state of the model, against the central difference of the reconverged
//!   exact energy (two Richardson levels);
//! * a fixed (not stationary) pair of density matrices, which exercises the orbital response, against
//!   the central difference of its energy on the reconverged model whose orbitals are aligned to
//!   the original ones (the phase and the order of each spinor).
mod paw_molecular_support;

use mandacaru_core::{
    math::linalg::eigen,
    molecular::{response, MeanField, MolecularIntegrals, ScfOptions},
    paw::molecular::Arrays,
    quantum::C64,
    Context, Geometry, LengthUnit,
};
use nalgebra::DMatrix;
use paw_molecular_support::{analytic_shells, molecule_with};

type Matrix = DMatrix<C64>;

const TO_EV: f64 = 27.211386245988 / 0.529177210903;
const POSITIONS: [[f64; 3]; 2] = [[0.03, -0.02, 0.01], [0.21, 0.14, 2.75]];

fn hbr(ctx: &Context, positions: &[[f64; 3]; 2]) -> MolecularIntegrals {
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
        positions,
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

fn converge(base: &MolecularIntegrals, particles: [usize; 2]) -> MeanField {
    converge_to(base, particles, 1e-12)
}

fn converge_to(base: &MolecularIntegrals, particles: [usize; 2], tolerance: f64) -> MeanField {
    let options = ScfOptions {
        tolerance,
        max_iterations: 400,
        ..Default::default()
    };
    let state = base.mean_field("ghf", particles, &options).unwrap();
    assert!(state.converged, "GHF {particles:?}");
    state
}

fn moved(base: &MolecularIntegrals, atom: usize, axis: usize, step: f64) -> MolecularIntegrals {
    let mut positions = base.geometry.positions().to_vec();
    positions[atom][axis] += step;
    let geometry = Geometry::new(
        base.geometry.numbers().to_vec(),
        positions,
        *base.geometry.cell(),
        base.geometry.pbc(),
        LengthUnit::Bohr,
    )
    .unwrap();
    base.at_geometry(geometry).unwrap()
}

/// The exact ground state of the model's total-number sector and its energy (Hartree).
fn exact_ground(
    base: &MolecularIntegrals,
    state: &MeanField,
) -> (f64, Vec<C64>, mandacaru_core::quantum::QuantumProblem) {
    let model = state.model(base).unwrap();
    let problem = model
        .problem(&base.context, "jordan_wigner", true, true, true)
        .unwrap();
    let dense = problem.dense.as_ref().expect("a dense problem");
    let d = problem.basis.as_ref().unwrap().len();
    let (levels, vectors) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
    let lowest = (0..d)
        .min_by(|&a, &b| levels[a].partial_cmp(&levels[b]).unwrap())
        .unwrap();
    (
        levels[lowest],
        vectors.column(lowest).iter().copied().collect(),
        problem,
    )
}

/// Richardson of three central differences at `steps` (Hartree per Bohr) and its truncation
/// estimate, the distance of the two first-level extrapolations over 15.
fn richardson(mut energy: impl FnMut(f64) -> f64, steps: [f64; 3]) -> (f64, f64) {
    let central: Vec<f64> = steps
        .iter()
        .map(|&h| (energy(h) - energy(-h)) / (2. * h))
        .collect();
    let first: Vec<f64> = central
        .windows(2)
        .map(|w| (4. * w[1] - w[0]) / 3.)
        .collect();
    (
        (16. * first[1] - first[0]) / 15.,
        (first[1] - first[0]).abs() / 15.,
    )
}

fn gap(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max)
}

/// The reference determinant, as a state of the model, through the variational route is the mean-field
/// spinor force: no response (the determinant is orbital-stationary), the energy-weighted density
/// is the Fock one.
fn determinant_gate(particles: [usize; 2]) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx, &POSITIONS);
        let state = converge(&base, particles);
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
        // The explicit part of the same determinant, term by term (the names the two routes share).
        let (m, electrons) = (base.m(), particles[0] + particles[1]);
        let n = 2 * m;
        let occupied: Vec<usize> = (0..n)
            .filter(|&j| (if j < m { 2 * j } else { 2 * (j - m) + 1 }) < electrons)
            .collect();
        let mut one = vec![C64::default(); n * n];
        let mut two = vec![C64::default(); n.pow(4)];
        for &i in &occupied {
            one[i * n + i] = C64::new(1., 0.);
            for &j in &occupied {
                two[((i * n + j) * n + i) * n + j] += C64::new(1., 0.);
                two[((i * n + j) * n + j) * n + i] -= C64::new(1., 0.);
            }
        }
        let relaxed = mandacaru_core::molecular::variational_gradient::relaxed_spinor_densities(
            &base, &state, &model, &one, &two,
        )
        .unwrap();
        let explicit = base.fixed_density_gradient(&relaxed.densities).unwrap();
        for (name, values) in explicit.terms.iter() {
            let other = mean_field
                .terms
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, b)| gap(values.as_slice(), b.as_slice()));
            eprintln!("  {name}: variational - mean field {other:?}");
        }
        // The terms only one route names are the two-body ones: their sums must agree.
        let leftover =
            |terms: &[(&'static str, mandacaru_core::Buffer<f64>)],
             other: &[(&'static str, mandacaru_core::Buffer<f64>)]| {
                let mut sum = vec![0.; 3 * base.geometry.numbers().len()];
                for (name, values) in terms {
                    if !other.iter().any(|(n, _)| n == name) {
                        for (s, v) in sum.iter_mut().zip(values.as_slice()) {
                            *s += v;
                        }
                    }
                }
                sum
            };
        let (only_variational, only_mean_field) = (
            leftover(&explicit.terms, &mean_field.terms),
            leftover(&mean_field.terms, &explicit.terms),
        );
        eprintln!(
            "  two-body sums: variational {:?}\n                 mean field  {:?}",
            only_variational, only_mean_field
        );
        eprintln!(
            "  mean-field terms: {:?}",
            mean_field
                .terms
                .iter()
                .map(|(n, v)| (*n, v.as_slice().iter().fold(0f64, |a, x| a.max(x.abs()))))
                .collect::<Vec<_>>()
        );
        let miss = gap(analytic.gradient.as_slice(), mean_field.total.as_slice());
        eprintln!(
            "HBr {particles:?}: determinant, variational - mean field = {miss:.3e} Ha/Bohr (reference stationarity {:.2e}, CPHF residual {:.2e}, forms {})",
            analytic.reference_stationarity, analytic.cphf_residual, analytic.forms
        );
        assert!((analytic.energy - (state.electronic_energy + base.nuclear)).abs() < 1e-9);
        assert!(miss < 1e-10, "{particles:?}: {miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 21 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_variational_force -- --ignored --exact the_determinant_of_a_closed_shell_spinor_reference_has_the_mean_field_force"]
fn the_determinant_of_a_closed_shell_spinor_reference_has_the_mean_field_force() {
    determinant_gate([4, 4]);
}

#[test]
#[ignore = "slow: 69 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_variational_force -- --ignored --exact the_determinant_of_a_magnetized_spinor_reference_has_the_mean_field_force"]
fn the_determinant_of_a_magnetized_spinor_reference_has_the_mean_field_force() {
    determinant_gate([4, 3]);
}

/// The exact ground state of the spinor model: its force against the central difference of the
/// reconverged exact energy (the exact state is invariant under orbital rotations, so the response
/// vanishes and the frame of the displaced models does not matter).
fn exact_state_gate(particles: [usize; 2], tolerance: f64) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx, &POSITIONS);
        let state = converge(&base, particles);
        let (energy, psi, problem) = exact_ground(&base, &state);
        let model = state.model(&base).unwrap();
        let analytic = response::gradient(
            &base,
            &state,
            &model,
            &problem,
            &psi,
            &response::Options::default(),
        )
        .unwrap();
        assert!((analytic.energy - energy).abs() < 1e-9);
        let mut worst = 0f64;
        for (atom, axis) in [(1usize, 0usize), (0, 2)] {
            let (oracle, _) = richardson(
                |h| {
                    let displaced = moved(&base, atom, axis, h);
                    let relaxed = converge(&displaced, particles);
                    exact_ground(&displaced, &relaxed).0
                },
                [4e-3, 2e-3, 1e-3],
            );
            let value = analytic.gradient.as_slice()[3 * atom + axis];
            let miss = (value - oracle).abs() * TO_EV;
            eprintln!(
                "HBr {particles:?} exact state, atom {atom} axis {axis}: analytic {value:+.12e}, oracle {oracle:+.12e}, miss {miss:.2e} eV/A (stationarity {:.2e}, CPHF {:.2e})",
                analytic.reference_stationarity, analytic.cphf_residual
            );
            worst = worst.max(miss);
        }
        assert!(
            worst < tolerance,
            "{particles:?}: worst miss {worst:.2e} eV/A"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 195 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_variational_force -- --ignored --exact the_exact_state_of_a_closed_shell_spinor_model_has_the_finite_difference_force"]
fn the_exact_state_of_a_closed_shell_spinor_model_has_the_finite_difference_force() {
    // Two electrons: a 120-determinant sector in the 16 spinors of the model (the dense matrix of
    // the eight valence electrons would be 12870 x 12870).
    exact_state_gate([1, 1], 1e-6);
}

#[test]
#[ignore = "slow: 434 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_variational_force -- --ignored --exact the_exact_state_of_a_magnetized_spinor_model_has_the_finite_difference_force"]
fn the_exact_state_of_a_magnetized_spinor_model_has_the_finite_difference_force() {
    exact_state_gate([2, 1], 1e-6);
}

/// A Hermitian `gamma` and a `Gamma` with the symmetries of a two-body density
/// (`Gamma_pqrs = Gamma_qpsr`, `conj Gamma_pqrs = Gamma_rspq`), pseudo-random and not stationary.
fn arbitrary_densities(n: usize, scale: f64) -> (Vec<C64>, Vec<C64>) {
    let mut seed = 0x9e3779b97f4a7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let raw: Vec<C64> = (0..n * n).map(|_| C64::new(next(), next())).collect();
    let one: Vec<C64> = (0..n * n)
        .map(|k| {
            let (p, q) = (k / n, k % n);
            scale * (raw[k] + raw[q * n + p].conj()) * 0.5
        })
        .collect();
    let x: Vec<C64> = (0..n.pow(4)).map(|_| C64::new(next(), next())).collect();
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    let mut two = vec![C64::default(); n.pow(4)];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    two[at(p, q, r, s)] = scale
                        * 0.25
                        * (x[at(p, q, r, s)]
                            + x[at(q, p, s, r)]
                            + x[at(r, s, p, q)].conj()
                            + x[at(s, r, q, p)].conj());
                }
            }
        }
    }
    (one, two)
}

/// `constant + sum gamma h + 1/2 sum Gamma g` of the densities on the model of `state`.
fn fixed_density_energy(
    base: &MolecularIntegrals,
    state: &MeanField,
    one: &[C64],
    two: &[C64],
) -> f64 {
    let model = state.model(base).unwrap();
    let mut energy = model.constant;
    for (h, d) in model.one.as_slice().iter().zip(one) {
        energy += (h * d).re;
    }
    for (g, d) in model.two.as_slice().iter().zip(two) {
        energy += 0.5 * (g * d).re;
    }
    energy
}

/// The orbital response: arbitrary densities (not stationary under orbital rotations) on the
/// magnetized HBr reference, whose spinors are not degenerate. The displaced reference's spinors are
/// ordered and phased like the original: the phase makes the overlap of each spinor with its
/// displaced self, in the metric of the original overlap matrix, real and positive (the gauge the
/// analytic response differentiates).
#[test]
#[ignore = "slow: 335 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_variational_force -- --ignored --exact the_orbital_response_of_arbitrary_spinor_densities_is_the_finite_difference"]
fn the_orbital_response_of_arbitrary_spinor_densities_is_the_finite_difference() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx, &POSITIONS);
        let state = converge_to(&base, [2, 1], 1e-14);
        let m = base.m();
        let n = 2 * m;
        let (one, two) = arbitrary_densities(n, 0.05);
        let mut relaxed =
            mandacaru_core::molecular::variational_gradient::relaxed_spinor_densities(
                &base,
                &state,
                &state.model(&base).unwrap(),
                &one,
                &two,
            )
            .unwrap();
        eprintln!(
            "arbitrary densities: stationarity {:.2e}, CPHF residual {:.2e}, orbital response {:.2e}, forms {}",
            relaxed.stationarity,
            relaxed.cphf_residual,
            relaxed.orbital_response.unwrap(),
            relaxed.densities.two.len()
        );
        let total = response::relaxed_gradient(&base, &mut relaxed).unwrap();
        let overlap =
            DMatrix::from_row_slice(m, m, base.overlap.as_slice()).map(|v| C64::new(v, 0.));
        // The raw-AO coefficients of spinors given in a Lowdin frame (spin-blocked rows).
        let raw = |lowdin: &DMatrix<f64>, orbitals: &Matrix| {
            let lowdin = lowdin.map(|v| C64::new(v, 0.));
            let mut a = Matrix::zeros(n, n);
            a.view_mut((0, 0), (m, n))
                .copy_from(&(&lowdin * orbitals.rows(0, m)));
            a.view_mut((m, 0), (m, n))
                .copy_from(&(&lowdin * orbitals.rows(m, m)));
            a
        };
        let original = raw(&base.lowdin, &state.model_orbitals);
        // The time reversal of spinors: (up, down) -> (-conj down, conj up). The Hamiltonian is
        // invariant, so the reconverged state may be either of the two partners.
        let reversed = |orbitals: &Matrix| {
            let mut out = orbitals.clone();
            out.view_mut((0, 0), (m, n))
                .copy_from(&(-orbitals.rows(m, m).map(|v| v.conj())));
            out.view_mut((m, 0), (m, n))
                .copy_from(&orbitals.rows(0, m).map(|v| v.conj()));
            out
        };
        // The spinors of `orbitals` phased so that each one's overlap with the original (in the
        // original overlap matrix) is real and positive, and the smallest such overlap.
        let follow = |lowdin: &DMatrix<f64>, orbitals: &Matrix| -> (Matrix, f64) {
            let moved_raw = raw(lowdin, orbitals);
            let mut aligned = orbitals.clone();
            let mut smallest = 1f64;
            for p in 0..n {
                let mut value = C64::default();
                for s in 0..2 {
                    let left = original.view((s * m, p), (m, 1));
                    let right = moved_raw.view((s * m, p), (m, 1));
                    value += (left.adjoint() * &overlap * right)[(0, 0)];
                }
                smallest = smallest.min(value.norm());
                let phase = value.conj() / value.norm().max(1e-300);
                for r in 0..n {
                    aligned[(r, p)] *= phase;
                }
            }
            (aligned, smallest)
        };
        let mut worst = 0f64;
        for (atom, axis) in [(1usize, 0usize), (0, 2)] {
            let (oracle, estimate) = richardson(
                |h| {
                    let displaced = moved(&base, atom, axis, h);
                    let mut other = converge_to(&displaced, [2, 1], 1e-14);
                    let same = follow(&displaced.lowdin, &other.model_orbitals);
                    let partner = follow(&displaced.lowdin, &reversed(&other.model_orbitals));
                    let (aligned, smallest) = if same.1 >= partner.1 { same } else { partner };
                    assert!(smallest > 0.9, "a spinor did not follow: {smallest:.3}");
                    other.model_orbitals = aligned;
                    fixed_density_energy(&displaced, &other, &one, &two)
                },
                [2e-3, 1e-3, 5e-4],
            );
            let value = total[3 * atom + axis];
            let miss = (value - oracle).abs() * TO_EV;
            eprintln!(
                "arbitrary densities, atom {atom} axis {axis}: analytic {value:+.12e}, oracle {oracle:+.12e}, miss {miss:.2e} eV/A (oracle truncation estimate {:.2e})",
                estimate * TO_EV
            );
            worst = worst.max(miss - estimate * TO_EV);
        }
        // The oracle's own truncation estimate (a surface with this much curvature) is the floor.
        assert!(
            worst < 1e-6,
            "worst miss beyond the oracle estimate {worst:.2e} eV/A"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The collinear limit: without spin-orbit coupling the exact state of the spinor model has the
/// energy and the force of the exact state of the unrestricted model (the same one-particle
/// space, only a different frame), whatever the spin direction the spinor SCF settled on.
fn collinear_twin(particles: [usize; 2]) {
    use paw_molecular_support::integrals;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = integrals(&ctx, &[[0., 0.1, -0.8], [0.05, 0., 0.8]], "dual");
        let options = ScfOptions {
            tolerance: 1e-12,
            max_iterations: 400,
            ..Default::default()
        };
        let mut forces = Vec::new();
        for method in ["uhf", "ghf"] {
            let state = base.mean_field(method, particles, &options).unwrap();
            assert!(state.converged, "{method} {particles:?}");
            let model = state.model(&base).unwrap();
            let problem = model
                .problem(&ctx, "jordan_wigner", true, true, true)
                .unwrap();
            let dense = problem.dense.as_ref().expect("a dense problem");
            let d = problem.basis.as_ref().unwrap().len();
            let (levels, vectors) = eigen(DMatrix::from_row_slice(d, d, dense.as_slice())).unwrap();
            let lowest = (0..d)
                .min_by(|&a, &b| levels[a].partial_cmp(&levels[b]).unwrap())
                .unwrap();
            let psi: Vec<C64> = vectors.column(lowest).iter().copied().collect();
            let gradient = response::gradient(
                &base,
                &state,
                &model,
                &problem,
                &psi,
                &response::Options::default(),
            )
            .unwrap();
            eprintln!(
                "{method} {particles:?}: exact energy {:.12}, force {:?}",
                levels[lowest],
                gradient.gradient.as_slice()
            );
            forces.push((levels[lowest], gradient.gradient.as_slice().to_vec()));
        }
        let energy_gap = (forces[0].0 - forces[1].0).abs();
        let force_gap = gap(&forces[0].1, &forces[1].1);
        eprintln!("{particles:?}: spinor - unrestricted: energy {energy_gap:.2e} Ha, force {force_gap:.2e} Ha/Bohr");
        assert!(energy_gap < 1e-9, "{particles:?}: energy {energy_gap:e}");
        assert!(force_gap < 1e-10, "{particles:?}: force {force_gap:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 11 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_variational_force -- --ignored --exact the_exact_state_of_a_spinor_model_without_spin_orbit_has_the_unrestricted_force"]
fn the_exact_state_of_a_spinor_model_without_spin_orbit_has_the_unrestricted_force() {
    collinear_twin([1, 1]);
    collinear_twin([2, 1]);
}

/// The ADAPT-VQE state of the spinor model (its Lagrangian correction and its polish run on the
/// spinor densities) has the force of the exact state it converges to.
fn adapt_gate(particles: [usize; 2]) {
    use mandacaru_core::quantum::{lagrangian::Ansatz, optimizer, SolveOptions};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx, &POSITIONS);
        let state = converge(&base, particles);
        let (energy, psi, problem) = exact_ground(&base, &state);
        let model = state.model(&base).unwrap();
        let options = response::Options::default();
        let exact = response::gradient(&base, &state, &model, &problem, &psi, &options).unwrap();
        let solved = problem
            .solve(
                &SolveOptions {
                    adapt: true,
                    max_growth: 400,
                    gradient_tolerance: Some(1e-8),
                    optimizer: optimizer::Options {
                        tolerance: Some(1e-11),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                None,
            )
            .unwrap();
        let prepared = problem
            .prepare_state(&solved.indices, &solved.parameters, true)
            .unwrap();
        let adapt = response::gradient(
            &base,
            &state,
            &model,
            &problem,
            prepared.complex128().unwrap(),
            &response::Options {
                ansatz: Some(Ansatz {
                    indices: &solved.indices,
                    parameters: &solved.parameters,
                    product_form: true,
                }),
                ..Default::default()
            },
        )
        .unwrap();
        let miss = gap(adapt.gradient.as_slice(), exact.gradient.as_slice());
        eprintln!(
            "HBr {particles:?} ADAPT-VQE ({} operators, energy miss {:.2e} Ha, polish {:?}): force minus the exact state's {miss:.2e} Ha/Bohr",
            solved.indices.len(),
            (adapt.energy - energy).abs(),
            adapt.polish.as_ref().map(|p| p.converged)
        );
        assert!(miss < 1e-8, "{particles:?}: ADAPT force {miss:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 35 s (measured 2026-11-24; the three-electron model does not converge within 400 operators, so only two electrons are gated); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_variational_force -- --ignored --exact an_adapt_state_of_a_spinor_model_has_the_force_of_its_exact_state"]
fn an_adapt_state_of_a_spinor_model_has_the_force_of_its_exact_state() {
    adapt_gate([1, 1]);
}

/// The spinors of `orbitals` (over the Lowdin frame of `displaced`) phased so that each one's overlap
/// with the original `model_orbitals` of `base` (in the original overlap matrix) is real and
/// positive, and the smallest such overlap. Only the phase is chosen here: the rotation inside a
/// Kramers pair is the frame the self-consistent field returned.
fn phased_like(
    base: &MolecularIntegrals,
    original: &Matrix,
    displaced: &MolecularIntegrals,
    orbitals: &Matrix,
) -> (Matrix, f64) {
    let m = base.m();
    let n = 2 * m;
    let overlap = DMatrix::from_row_slice(m, m, base.overlap.as_slice()).map(|v| C64::new(v, 0.));
    let raw = |lowdin: &DMatrix<f64>, orbitals: &Matrix| {
        let lowdin = lowdin.map(|v| C64::new(v, 0.));
        let mut a = Matrix::zeros(n, n);
        a.view_mut((0, 0), (m, n))
            .copy_from(&(&lowdin * orbitals.rows(0, m)));
        a.view_mut((m, 0), (m, n))
            .copy_from(&(&lowdin * orbitals.rows(m, m)));
        a
    };
    let before = raw(&base.lowdin, original);
    let after = raw(&displaced.lowdin, orbitals);
    let mut aligned = orbitals.clone();
    let mut smallest = 1f64;
    for p in 0..n {
        let mut value = C64::default();
        for s in 0..2 {
            let left = before.view((s * m, p), (m, 1));
            let right = after.view((s * m, p), (m, 1));
            value += (left.adjoint() * &overlap * right)[(0, 0)];
        }
        smallest = smallest.min(value.norm());
        let phase = value.conj() / value.norm().max(1e-300);
        for r in 0..n {
            aligned[(r, p)] *= phase;
        }
    }
    (aligned, smallest)
}

/// A closed-shell reference pairs its spinors (Kramers) exactly. A state that is not invariant
/// under the rotation of a pair has a force once the pair's frame is deterministic: arbitrary
/// densities (the generalized-Fock element inside a pair is of order 1e-2 Ha) against the central
/// difference of their energy on the reconverged model, whose pairs are in the deterministic frame
/// the SCF puts them in; only the phase of each spinor is aligned to the original.
#[test]
#[ignore = "slow: 62 s (measured 2026-11-24); run: cargo test --profile release-test -p mandacaru-core --test molecular_spinor_variational_force -- --ignored --exact the_rotation_of_a_kramers_pair_is_followed_by_the_force_of_a_state_that_is_not_invariant"]
fn the_rotation_of_a_kramers_pair_is_followed_by_the_force_of_a_state_that_is_not_invariant() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let base = hbr(&ctx, &POSITIONS);
        let state = converge_to(&base, [4, 4], 1e-14);
        let n = 2 * base.m();
        let splitting = (0..n / 2)
            .map(|k| (state.energies[0][2 * k + 1] - state.energies[0][2 * k]).abs())
            .fold(0f64, f64::max);
        eprintln!("largest splitting inside a pair of the reference {splitting:.2e} Ha");
        let (one, two) = arbitrary_densities(n, 0.05);
        let mut relaxed =
            mandacaru_core::molecular::variational_gradient::relaxed_spinor_densities(
                &base,
                &state,
                &state.model(&base).unwrap(),
                &one,
                &two,
            )
            .unwrap();
        eprintln!(
            "arbitrary densities: stationarity {:.2e}, CPHF residual {:.2e}, orbital response {:.2e}",
            relaxed.stationarity,
            relaxed.cphf_residual,
            relaxed.orbital_response.unwrap(),
        );
        let total = response::relaxed_gradient(&base, &mut relaxed).unwrap();
        let mut worst = 0f64;
        for (atom, axis) in [(1usize, 0usize), (0, 2)] {
            let (oracle, estimate) = richardson(
                |h| {
                    let displaced = moved(&base, atom, axis, h);
                    let mut other = converge_to(&displaced, [4, 4], 1e-14);
                    let (aligned, smallest) =
                        phased_like(&base, &state.model_orbitals, &displaced, &other.model_orbitals);
                    assert!(smallest > 0.9, "a spinor did not follow: {smallest:.3}");
                    other.model_orbitals = aligned;
                    fixed_density_energy(&displaced, &other, &one, &two)
                },
                [2e-3, 1e-3, 5e-4],
            );
            let value = total[3 * atom + axis];
            let miss = (value - oracle).abs() * TO_EV;
            eprintln!(
                "closed-shell pairs, atom {atom} axis {axis}: analytic {value:+.12e}, oracle {oracle:+.12e}, miss {miss:.2e} eV/A (oracle truncation estimate {:.2e})",
                estimate * TO_EV
            );
            worst = worst.max(miss - estimate * TO_EV);
        }
        assert!(
            worst < 1e-6,
            "worst miss beyond the oracle estimate {worst:.2e} eV/A"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
