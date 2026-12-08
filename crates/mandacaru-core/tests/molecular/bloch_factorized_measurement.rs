//! The shot-path measurement plan of a double-factorized k-space Bloch model, built from the
//! model's own momentum-split leaves (`pairings`): the groups' operators add up to the model's
//! classical `operator()`, the plan's energy is the model's energy, and the plan inherits the
//! model's truncation and its crystal-momentum selection instead of factorizing the dense tensor
//! again. The 2-cell chain (real orbitals) takes the spin-free route; the 3- and 4-cell chains
//! (complex orbitals, umklapp) take the spinor route, whose complex Hermitian parts are rotated
//! by the complex Givens network.
use super::bloch_double_factorized::{chain_blocks, ground};
use super::bloch_momentum_blocks::{chain, PLAIN};
use mandacaru_algebra::{Basis, CrystalMomentum, CrystalPointSymmetry, Encoding, Operator};
use mandacaru_math::{linalg::real_eigen, storage::Precision, Context, Error, C64};
use mandacaru_molecular::{
    double_factorized::Representation, spinor_factorized::SpinorFactorized, transform::Model,
};
use mandacaru_quantum::{
    factorized_measurement::FactorizedMeasurement,
    model::{Measurement, ProblemOptions},
    ModelProblem,
};
use nalgebra::DMatrix;
use std::sync::Arc;

fn context() -> Context {
    Context::new(Some(2), 1 << 30).unwrap()
}

/// The dense model and the model that holds its own double factorization of a 2-cell chain
/// (spin-free route, real Bloch orbitals).
fn two_cell_models(ctx: &Context, truncation: f64) -> (Arc<Model>, Arc<Model>) {
    let (integrals, rhf) = chain(ctx, 2, PLAIN);
    let (dense, _) = rhf
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let (factorized, _) = rhf
        .bloch_model(
            &integrals,
            None,
            Representation::DoubleFactorized { truncation },
        )
        .unwrap();
    (dense, factorized)
}

/// The dense spinor model and the spinor model that holds its own double factorization of a chain
/// of `cells` cells (complex orbitals, the spinor route), each spin-free Bloch orbital embedded as
/// an up and a down spinor at its momentum; the third value is the crystal momentum of the
/// spinors (the labels of the orbitals, twice).
fn spinor_models(ctx: &Context, cells: usize, truncation: f64) -> (Model, Model, CrystalMomentum) {
    let (integrals, rhf) = chain(ctx, cells, PLAIN);
    let (spin_free, momentum) = rhf
        .bloch_model(&integrals, None, Representation::Dense)
        .unwrap();
    let c = spin_free.bloch_orbitals.as_ref().unwrap();
    let (m, n) = c.shape();
    let eri = integrals.eri().unwrap();
    let spinors = DMatrix::from_fn(2 * m, 2 * n, |r, col| {
        if (r < m) == (col < n) {
            c[(r % m, col % n)]
        } else {
            C64::default()
        }
    });
    let labels = [momentum.orbital_k.clone(), momentum.orbital_k.clone()].concat();
    let blocks = chain_blocks(cells, &labels);
    let one: Vec<C64> = (0..4 * n * n)
        .map(|k| {
            let (r, col) = (k / (2 * n), k % (2 * n));
            if (r < n) == (col < n) {
                spin_free.one.as_slice()[(r % n) * n + col % n]
            } else {
                C64::default()
            }
        })
        .collect();
    // <PQ|RS> = delta(spin P, spin R) delta(spin Q, spin S) <pq|rs>.
    let two = spin_free.two_body("the dense spinor reference").unwrap();
    let size = 2 * n;
    let mut tensor = vec![C64::default(); size.pow(4)];
    for p in 0..size {
        for q in 0..size {
            for r in 0..size {
                for s in 0..size {
                    if (p < n) == (r < n) && (q < n) == (s < n) {
                        tensor[((p * size + q) * size + r) * size + s] =
                            two.get(p % n, q % n, r % n, s % n);
                    }
                }
            }
        }
    }
    let dense = Model::new(
        ctx,
        n,
        spin_free.particles,
        ctx.copy_slice(&one).unwrap(),
        ctx.copy_slice(&tensor).unwrap(),
        spin_free.constant,
        true,
    )
    .unwrap();
    let (leaves, _core) =
        SpinorFactorized::from_eri_in_blocks(ctx, &eri, &spinors, 0, truncation, &blocks).unwrap();
    let factorized = Model::spinor_double_factorized(
        ctx,
        spin_free.particles,
        ctx.copy_slice(&one).unwrap(),
        leaves,
        spin_free.constant,
    )
    .unwrap();
    let spinor_momentum = CrystalMomentum::new(momentum.mesh, labels).unwrap();
    (dense, factorized, spinor_momentum)
}

/// A state of unit-modulus amplitudes of reproducible pseudo-random phases (so an operator
/// identity is seen at the size of a Pauli coefficient, not divided by the dimension).
fn phases(size: usize, seed: u64) -> Vec<C64> {
    let mut state = seed;
    (0..size)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let angle = ((state >> 11) as f64) / ((1u64 << 53) as f64) * std::f64::consts::TAU;
            C64::new(angle.cos(), angle.sin())
        })
        .collect()
}

fn act(ctx: &Context, operator: &Operator, basis: &Basis, state: &[C64]) -> Vec<C64> {
    operator
        .apply(ctx, basis, state)
        .unwrap()
        .as_slice()
        .to_vec()
}

fn inner(a: &[C64], b: &[C64]) -> C64 {
    a.iter().zip(b).map(|(x, y)| x.conj() * y).sum()
}

/// The rotation circuit as operators, one per Givens step or phase gate: the two commuting strings
/// of a Givens step are composed into one operator that keeps the particle number (each alone does
/// not), so a sector basis can carry the state. `inverse` gives the adjoint circuit, in the order
/// it is applied.
fn steps(ctx: &Context, n: usize, rotation: &[(String, f64)], inverse: bool) -> Vec<Operator> {
    let identity = "I".repeat(n);
    let single = |label: &str, angle: f64| {
        let angle = if inverse { -angle } else { angle };
        Operator::new(
            ctx,
            n,
            &[
                (identity.clone(), C64::new(angle.cos(), 0.)),
                (label.to_string(), C64::new(0., angle.sin())),
            ],
        )
        .unwrap()
    };
    let mut out = Vec::new();
    let mut at = 0;
    while at < rotation.len() {
        // A Givens step is the strings `X_p Y_{p+1}` and `Y_p X_{p+1}`; a phase gate is a `Z`.
        let width = if rotation[at].0.contains('X') { 2 } else { 1 };
        let members: Vec<Operator> = rotation[at..at + width]
            .iter()
            .map(|(label, angle)| single(label, *angle))
            .collect();
        // Forward: the circuit applies the first string first, so the step is `U_last ... U_first`;
        // the adjoint of that product is `U_first^+ ... U_last^+`.
        let ordered: Vec<&Operator> = if inverse {
            members.iter().collect()
        } else {
            members.iter().rev().collect()
        };
        let mut step = ordered[0].copy_into(ctx).unwrap();
        for next in &ordered[1..] {
            step = step.compose(ctx, next).unwrap();
        }
        out.push(step);
        at += width;
    }
    if inverse {
        out.reverse();
    }
    out
}

fn through(ctx: &Context, basis: &Basis, circuit: &[Operator], state: &[C64]) -> Vec<C64> {
    circuit
        .iter()
        .fold(state.to_vec(), |s, step| act(ctx, step, basis, &s))
}

/// `(sum over the plan's bases of R^+ O R) psi + constant psi`: the plan's operator on `psi`,
/// with the plan's own rotations and observables.
fn plan_on(ctx: &Context, basis: &Basis, plan: &FactorizedMeasurement, psi: &[C64]) -> Vec<C64> {
    let mut total: Vec<C64> = psi.iter().map(|v| v * plan.constant).collect();
    for group in &plan.bases {
        let n = group.observable.n;
        let turned = through(ctx, basis, &steps(ctx, n, &group.rotation, false), psi);
        let measured = act(ctx, &group.observable, basis, &turned);
        let back = through(ctx, basis, &steps(ctx, n, &group.rotation, true), &measured);
        for (t, b) in total.iter_mut().zip(back) {
            *t += b;
        }
    }
    total
}

/// `sum_b <R_b psi| O_b |R_b psi> + constant` for a normalized `psi`: what the shot path
/// estimates, exactly.
fn plan_energy(ctx: &Context, basis: &Basis, plan: &FactorizedMeasurement, psi: &[C64]) -> f64 {
    let mut energy = plan.constant;
    for group in &plan.bases {
        let turned = through(
            ctx,
            basis,
            &steps(ctx, group.observable.n, &group.rotation, false),
            psi,
        );
        energy += inner(&turned, &act(ctx, &group.observable, basis, &turned)).re;
    }
    energy
}

fn worst(a: &[C64], b: &[C64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0., f64::max)
}

/// The lowest eigenpair of `operator` on `basis`: Lanczos with full reorthogonalization from a
/// fixed phase start, checked by the residual of the Ritz vector.
fn lowest(ctx: &Context, operator: &Operator, basis: &Basis, steps: usize) -> (f64, Vec<C64>) {
    let size = basis.len();
    let start = phases(size, 11);
    let norm = inner(&start, &start).re.sqrt();
    let mut vectors = vec![start.iter().map(|v| v / norm).collect::<Vec<C64>>()];
    let (mut alpha, mut beta) = (Vec::new(), Vec::new());
    for j in 0..steps.min(size) {
        let mut w = act(ctx, operator, basis, &vectors[j]);
        alpha.push(inner(&vectors[j], &w).re);
        for v in &vectors {
            let c = inner(v, &w);
            for (x, y) in w.iter_mut().zip(v) {
                *x -= c * y;
            }
        }
        let length = inner(&w, &w).re.sqrt();
        if length < 1e-12 || j + 1 == steps.min(size) {
            break;
        }
        beta.push(length);
        vectors.push(w.iter().map(|v| v / length).collect());
    }
    let k = alpha.len();
    let tridiagonal = DMatrix::from_fn(k, k, |r, c| {
        if r == c {
            alpha[r]
        } else if r + 1 == c {
            beta[r]
        } else if c + 1 == r {
            beta[c]
        } else {
            0.
        }
    });
    let (values, ritz) = real_eigen(tridiagonal).unwrap();
    let mut psi = vec![C64::default(); size];
    for (i, v) in vectors.iter().take(k).enumerate() {
        for (x, y) in psi.iter_mut().zip(v) {
            *x += y * ritz[(i, 0)];
        }
    }
    let norm = inner(&psi, &psi).re.sqrt();
    psi.iter_mut().for_each(|v| *v /= norm);
    let acted = act(ctx, operator, basis, &psi);
    let energy = inner(&psi, &acted).re;
    let residual = worst(&acted, &psi.iter().map(|v| v * energy).collect::<Vec<_>>());
    assert!(residual < 1e-8, "Lanczos residual {residual:.2e}");
    assert!((energy - values[0]).abs() < 1e-8);
    (energy, psi)
}

/// What a plan costs: bases, diagonal Pauli terms over all bases, and the longest rotation.
fn cost(plan: &FactorizedMeasurement) -> (usize, usize, usize) {
    (
        plan.measurement_bases(),
        plan.bases.iter().map(|b| b.observable.terms.len()).sum(),
        plan.bases
            .iter()
            .map(|b| b.rotation.len())
            .max()
            .unwrap_or(0),
    )
}

/// The checks every chain shares: the plan's operator on a generic state is the model's classical
/// operator on it, and the plan's exact energy on the ground state of the model is the model's
/// ground energy.
///
/// The miss is rounding in the plan's rotated diagonal observables (Givens networks over up to a
/// few hundred bases), and it is proportional to the scale of those observables: their 1-norm
/// summed over the bases, `|plan|_1` (8.2, 13.3 and 20.7 on the three chains, against 3.1, 11.8
/// and 22.6 for the operator's `|H|_1`: the observables are squares of one-body sums, with
/// cancelling terms). Measured (2026-12-01), it is 82 to 90, 9 to 15 and 164 `eps |plan|_1` on the
/// 2-, 3- and 4-cell chains (1.5e-13, 2.7e-14 to 4.4e-14, 7.5e-13), against 218, 10 to 17 and 150
/// `eps |H|_1`; it does not grow with the longest network (24, 134, 241 rotations), so the bound
/// is `1000 eps |plan|_1`, 6 times the worst of them.
///
/// The strings `operator()` drops (every Pauli string at or below `PAULI_FLOOR`, 1e-12) are not
/// where the miss comes from, and the bound covers them: with the floor lowered to zero (a seam
/// removed after the measurement) the floor dropped 0 to 8 strings of 1-norm at most 4.8e-15 on
/// these chains, 150 times less than the 7.5e-13 of the 4-cell chain and a thousandth of its
/// bound. That the rest is the rounding of the networks is inferred from that and from the
/// scaling; the strings below the 1e-14 cutoff of `Operator::from_terms`, which both operators
/// here share, were not isolated.
///
/// The bound follows the model and the machine; a fixed 1e-12 passed the 4-cell chain with 25
/// percent to spare, a margin another build or summation order could eat.
fn check(
    ctx: &Context,
    tag: &str,
    dense: &Model,
    model: &Model,
    ground_state: bool,
) -> Option<f64> {
    let plan = model.factorized_measurement(ctx).unwrap();
    let before = dense.factorized_measurement(ctx).unwrap();
    let operator = model.operator(ctx, "jordan_wigner").unwrap();
    let qubits = operator.n;
    let (parts, skipped) = {
        let f = model
            .factorized
            .as_ref()
            .map(|f| f.pairings().count())
            .or_else(|| {
                model
                    .spinor_factorized
                    .as_ref()
                    .map(|f| f.pairings().count())
            })
            .unwrap();
        (f, f + 1 - plan.measurement_bases())
    };
    // Twelve qubits and fewer are checked on the whole register, the largest on the particle
    // sector (the circuit keeps the particle number).
    let problem = model
        .problem(ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let sector = problem.register("the plan check").unwrap();
    let full = (qubits <= 12).then(|| Basis::register(ctx, qubits).unwrap());
    let basis = full.as_ref().unwrap_or(sector);
    let psi = phases(basis.len(), 5);
    let (reference, measured) = (
        act(ctx, &operator, basis, &psi),
        plan_on(ctx, basis, &plan, &psi),
    );
    let miss = worst(&reference, &measured);
    let (b0, t0, r0) = cost(&before);
    let (b1, t1, r1) = cost(&plan);
    let norm1: f64 = operator.terms.iter().map(|t| t.coefficient.norm()).sum();
    let plan_l1: f64 = plan.constant.abs()
        + plan
            .bases
            .iter()
            .flat_map(|b| b.observable.terms.iter())
            .map(|t| t.coefficient.norm())
            .sum::<f64>();
    let roundoff = 1000. * f64::EPSILON * plan_l1;
    eprintln!(
        "{tag}: {qubits} qubits, {} register states; operator on a generic state: plan against \
         operator() {miss:.2e}; pairings {parts}, skipped {skipped}; measurement bases (diagonal \
         terms, longest rotation) dense self-factorization {b0} ({t0}, {r0}) against the model's \
         own leaves {b1} ({t1}, {r1})",
        basis.len()
    );
    eprintln!(
        "{tag}: the miss is {miss:.2e} against the bound 1000 eps |plan|_1 = {roundoff:.2e} \
         (|plan|_1 = {plan_l1:.2e}, |H|_1 = {norm1:.2e}, r = {r1}; {:.1} eps |plan|_1, {:.1} \
         eps |H|_1)",
        miss / (f64::EPSILON * plan_l1),
        miss / (f64::EPSILON * norm1),
    );
    assert!(miss <= roundoff, "{tag}: {miss:e}");
    assert_eq!(plan.truncation_error, 0.);
    if !ground_state {
        return None;
    }
    let (energy, state) = lowest(ctx, &operator, sector, 160);
    let through_plan = plan_energy(ctx, sector, &plan, &state);
    eprintln!(
        "{tag}: ground energy of the model {energy:.12} Ha, plan {through_plan:.12} Ha, \
         difference {:.2e}",
        (through_plan - energy).abs()
    );
    assert!((through_plan - energy).abs() < 1e-10, "{tag}");
    Some(energy)
}

/// The 2-cell chain, spin-free route: at zero truncation the plan measures the dense Bloch model's
/// Hamiltonian (to the double factorization), and above zero the truncated one, the model's.
#[test]
fn the_plan_of_a_two_cell_chain_is_the_operator_of_its_factorized_model() {
    for truncation in [0., 1e-3] {
        let ctx = context();
        let (dense, factorized) = two_cell_models(&ctx, truncation);
        let energy = check(
            &ctx,
            &format!("2 cells, truncation {truncation:.0e}"),
            &dense,
            &factorized,
            true,
        )
        .unwrap();
        // The dense model's exact sector ground energy: the plan of the factorized model measures
        // it to the truncation's bound (zero: to the factorization's roundoff).
        let exact = ground(&ctx, &dense);
        let bound = factorized.factorized.as_ref().unwrap().error_bound;
        eprintln!(
            "2 cells, truncation {truncation:.0e}: model {energy:.12} Ha, dense model {exact:.12} Ha"
        );
        assert!((energy - exact).abs() <= bound + 1e-9);
    }
}

/// The 3-cell chain (12 qubits, complex orbitals, umklapp), spinor route: the parts of a `+-Q` pair
/// are complex Hermitian combinations, rotated by complex Givens networks.
#[test]
fn the_plan_of_a_three_cell_chain_is_the_operator_of_its_factorized_model() {
    for truncation in [0., 1e-4] {
        let ctx = context();
        let (dense, factorized, _) = spinor_models(&ctx, 3, truncation);
        check(
            &ctx,
            &format!("3 cells, truncation {truncation:.0e}"),
            &dense,
            &factorized,
            true,
        );
    }
}

/// The 4-cell chain (16 qubits), on the particle sector: the operator identity only (its sector has
/// 12870 states, whose ground energy a dense solver cannot take here).
#[test]
fn the_plan_of_a_four_cell_chain_is_the_operator_of_its_factorized_model() {
    let ctx = context();
    let (dense, factorized, _) = spinor_models(&ctx, 4, 1e-4);
    check(
        &ctx,
        "4 cells, truncation 1e-04",
        &dense,
        &factorized,
        false,
    );
}

/// The shot path: a register-free problem of the factorized model takes the plan from the model's
/// leaves, holds Pauli operators only, and its plan is the one `factorized_measurement` gives.
#[test]
fn a_register_free_problem_of_a_factorized_bloch_model_takes_the_plan_of_its_own_leaves() {
    let ctx = context();
    let (_, factorized, _) = spinor_models(&ctx, 3, 1e-4);
    let options = ProblemOptions {
        mapping: "jordan_wigner".into(),
        sector: true,
        symmetry_sector: false,
        dense: false,
        include_singles: true,
        sparse: false,
        pool: "spin-orbit".into(),
        precision: Precision::Float64,
        taper: false,
        register_free: true,
        measurement: Measurement::DoubleFactorized,
        bloch_momentum: None,
        whole_pool: None,
    };
    let problem = factorized.problem_with(&ctx, &options).unwrap();
    assert!(problem.is_register_free());
    let plan = problem.factorized.as_ref().unwrap();
    let again = factorized.factorized_measurement(&ctx).unwrap();
    assert_eq!(cost(plan), cost(&again));
    assert!(plan.measurement_bases() > 1);
    // The encoding of the model: the plan acts on its register.
    let encoding = Encoding::new("jordan_wigner", 12, factorized.particles).unwrap();
    assert!(plan
        .bases
        .iter()
        .all(|b| b.observable.n == encoding.n_qubits()));
}

/// The k-space route of `Mandacaru` asks for the crystal momentum and the measurement scheme in one
/// problem: restricting the pool to the momentum rebuilds the problem, and a plan set before that
/// was dropped without an error, so the run measured the commuting groups. The problem keeps both
/// the momentum and the plan, on the shot path and on the state-vector path.
#[test]
fn a_problem_that_keeps_a_crystal_momentum_keeps_the_plan_of_its_model() {
    let ctx = context();
    let (_, factorized, momentum) = spinor_models(&ctx, 3, 1e-4);
    let expected = factorized.factorized_measurement(&ctx).unwrap();
    for register_free in [true, false] {
        let options = ProblemOptions {
            mapping: "jordan_wigner".into(),
            sector: true,
            symmetry_sector: false,
            dense: false,
            include_singles: true,
            sparse: false,
            pool: "spin-orbit".into(),
            precision: Precision::Float64,
            taper: false,
            register_free,
            measurement: Measurement::DoubleFactorized,
            bloch_momentum: Some(momentum.clone()),
            whole_pool: None,
        };
        let problem = factorized.problem_with(&ctx, &options).unwrap();
        assert_eq!(problem.is_register_free(), register_free);
        assert_eq!(problem.momentum.as_ref(), Some(&momentum));
        let plan = problem
            .factorized
            .as_ref()
            .unwrap_or_else(|| panic!("register_free {register_free}: the plan was dropped"));
        assert_eq!(cost(plan), cost(&expected));
    }
}

/// The public restrictions of a problem (`with_momentum`, `with_point_symmetry`,
/// `with_crystal_symmetry`) filter its pool and record the symmetry; none changes the Hamiltonian
/// the plan measures, so each keeps the plan of the problem it restricts. `with_taper` moves the
/// register the plan reads and maps the plan onto the tapered register instead of dropping it.
#[test]
fn the_restrictions_of_a_problem_keep_its_plan_and_taper_maps_it_onto_the_tapered_register() {
    let ctx = context();
    let options = |pool: &str| ProblemOptions {
        mapping: "jordan_wigner".into(),
        sector: true,
        symmetry_sector: false,
        dense: false,
        include_singles: true,
        sparse: false,
        pool: pool.into(),
        precision: Precision::Float64,
        taper: false,
        register_free: true,
        measurement: Measurement::DoubleFactorized,
        bloch_momentum: None,
        whole_pool: None,
    };
    let (_, spinor, momentum) = spinor_models(&ctx, 3, 1e-4);
    let problem = spinor.problem_with(&ctx, &options("spin-orbit")).unwrap();
    let expected = cost(problem.factorized.as_ref().unwrap());
    let trivial = CrystalPointSymmetry::new(
        vec!["A".into()],
        vec![vec![C64::new(1., 0.); momentum.orbital_k.len()]],
    )
    .unwrap();
    let restricted = [
        ("with_momentum", problem.with_momentum(&momentum).unwrap()),
        (
            "with_point_symmetry",
            problem.with_point_symmetry(&trivial).unwrap(),
        ),
        (
            "with_crystal_symmetry",
            problem
                .with_crystal_symmetry(Some(&momentum), Some(&trivial))
                .unwrap(),
        ),
    ];
    for (name, out) in &restricted {
        let plan = out
            .factorized
            .as_ref()
            .unwrap_or_else(|| panic!("{name}: the plan was dropped"));
        assert_eq!(cost(plan), expected, "{name}");
    }
    assert!(restricted[0].1.momentum.is_some());
    // Tapering moves the register the plan reads, and the plan moves with it: every basis acts
    // on the tapered register.
    let (_, scalar) = two_cell_models(&ctx, 1e-3);
    let problem = scalar.problem_with(&ctx, &options("singlet")).unwrap();
    assert!(problem.factorized.is_some());
    let tapered = problem.with_taper().unwrap();
    let plan = tapered
        .factorized
        .as_ref()
        .expect("tapering dropped the plan");
    assert!(plan
        .bases
        .iter()
        .all(|b| b.observable.n == tapered.hamiltonian.n));
    let taper = tapered
        .taper
        .as_ref()
        .expect("the problem has a Z2 symmetry");
    assert_eq!(tapered.hamiltonian.n, taper.width());
    assert!(tapered.hamiltonian.n < problem.hamiltonian.n);
}

/// The shot path holds no register: the plan of 50 qubits (25 spin-free orbitals) and of 40 spinors,
/// built from parts alone, fits a 64 MB budget a `2^n` object would exceed by orders of magnitude,
/// and returns every byte it reserved.
#[test]
fn the_plan_of_fifty_qubits_holds_no_register() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let matrix = |n: usize, seed: u64, real: bool| {
        let a = phases(n * n, seed);
        DMatrix::from_fn(n, n, |r, c| {
            let value = (a[r * n + c] + a[c * n + r].conj()) * 0.05;
            if real {
                C64::new(value.re, 0.)
            } else {
                value
            }
        })
    };
    let row_major = |m: &DMatrix<C64>| -> Vec<C64> {
        (0..m.nrows())
            .flat_map(|r| (0..m.ncols()).map(move |c| (r, c)))
            .map(|(r, c)| m[(r, c)])
            .collect()
    };
    for (spinor, n) in [(false, 25usize), (true, 40)] {
        let one = row_major(&matrix(n, 3, !spinor));
        let parts: Vec<(f64, DMatrix<C64>)> = (0..4)
            .map(|k| (if k == 3 { -1. } else { 1. }, matrix(n, 30 + k, !spinor)))
            .collect();
        let plan = if spinor {
            FactorizedMeasurement::from_spinor_pairings(&ctx, n, &one, parts, 0.1)
        } else {
            FactorizedMeasurement::from_pairings(&ctx, n, &one, parts, 0.1)
        }
        .unwrap();
        let qubits = if spinor { n } else { 2 * n };
        assert_eq!(plan.measurement_bases(), 5);
        assert!(plan.bases.iter().all(|b| b.observable.n == qubits));
        eprintln!(
            "{qubits} qubits ({}): {} bases, {} diagonal terms, peak {} bytes of the budget",
            if spinor { "spinor" } else { "spin-free" },
            plan.measurement_bases(),
            cost(&plan).1,
            ctx.memory_peak()
        );
        drop(plan);
        assert_eq!(ctx.memory_used(), 0);
    }
    assert!(ctx.memory_peak() < 32 << 20);
}

/// A spin-free plan rotates real orbitals: a part or a one-body matrix with an imaginary element
/// is refused by name (the spinor route takes it), and so is a part that is not Hermitian.
#[test]
fn a_complex_part_of_a_spin_free_model_is_refused_by_name() {
    let ctx = context();
    let real = vec![
        C64::new(0.3, 0.),
        C64::new(0.1, 0.),
        C64::new(0.1, 0.),
        C64::new(-0.2, 0.),
    ];
    let complex_part = DMatrix::from_row_slice(
        2,
        2,
        &[
            C64::new(0.4, 0.),
            C64::new(0., 0.2),
            C64::new(0., -0.2),
            C64::new(0.1, 0.),
        ],
    );
    let refusal =
        FactorizedMeasurement::from_pairings(&ctx, 2, &real, vec![(1., complex_part.clone())], 0.)
            .err()
            .unwrap();
    // An invalid combination of the model and the scheme (a `ValueError` in Python), the kind
    // the dense route's refusal of complex integrals has.
    assert!(matches!(refusal, Error::Invalid(_)), "{refusal}");
    let message = refusal.to_string();
    assert!(
        message.contains("imaginary part") && message.contains("spinor model"),
        "{message}"
    );
    let mut complex_one = real.clone();
    complex_one[1] = C64::new(0.1, 0.05);
    complex_one[2] = C64::new(0.1, -0.05);
    assert!(FactorizedMeasurement::from_pairings(&ctx, 2, &complex_one, Vec::new(), 0.).is_err());
    // The same part is a Hermitian matrix of the spinor route.
    let plan = FactorizedMeasurement::from_spinor_pairings(
        &ctx,
        2,
        &complex_one,
        vec![(1., complex_part)],
        0.,
    )
    .unwrap();
    assert_eq!(plan.measurement_bases(), 2);
    let skew = DMatrix::from_row_slice(
        2,
        2,
        &[
            C64::new(0.4, 0.),
            C64::new(0.3, 0.),
            C64::new(0., 0.),
            C64::new(0.1, 0.),
        ],
    );
    assert!(FactorizedMeasurement::from_spinor_pairings(
        &ctx,
        2,
        &complex_one,
        vec![(1., skew)],
        0.
    )
    .is_err());
}
