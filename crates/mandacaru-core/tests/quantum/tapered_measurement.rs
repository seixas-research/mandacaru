//! Measuring on a tapered register: the density matrices and the symmetric operators of a state
//! the tapered register holds are the untapered ones.
//!
//! * `RdmMeasurement` of a tapered problem maps each string of each element with `Taper::map_term`
//!   (the one owner of the generators and the sector signs). A string that anticommutes with a
//!   generator has no tapered image and zero expectation in the sector, so it is dropped: the
//!   elements between orbitals of different symmetry come out as the exact zeros they are.
//! * `Taper::operator` maps a fermionic operator that commutes with the generators (number, spin
//!   and its square) to the tapered register and keeps its expectation value; one that does not
//!   commute is refused by name.
//!
//! The oracle is always the untapered problem at the same generators and parameters, never the
//! tapered problem's own density matrices. The measured values are read as a noiseless device
//! reads them: the expectation of each string of the plan in the state (the sector basis holds the
//! state, and a string that leaves the sector projects away exactly there).
use super::rdm_measurement::measured_values;
use super::register_free;
use super::sector::{c2v, molecule, WATER};
use super::tapered_sector::{cases, kept_indices, options, parameters};
use mandacaru_algebra::{Encoding, Operator};
use mandacaru_math::{Context, C64};
use mandacaru_quantum::{
    properties::spatial_rdms, rdm_measurement::RdmMeasurement, ModelProblem, QuantumProblem,
};

type Case = (&'static str, QuantumProblem, QuantumProblem);

/// H2 and the C2v water model (`tapered_sector::cases`), and the real LiH and water of
/// `sector::molecule` (HAO basis, a 0.35 Angstrom grid centered so the point group is exact on it).
fn problems(ctx: &Context) -> Vec<Case> {
    let mut out = cases(ctx);
    for name in ["LiH", "H2O"] {
        let model = molecule(ctx, name);
        out.push((
            name,
            model.problem_with(ctx, &options(true, false)).unwrap(),
            model.problem_with(ctx, &options(true, true)).unwrap(),
        ));
    }
    out
}

/// The same ansatz on both problems: the generators the taper kept, at one set of parameters.
/// Returns `(plain state, tapered state)`.
fn states(plain: &QuantumProblem, tapered: &QuantumProblem) -> (Vec<C64>, Vec<C64>) {
    let kept = kept_indices(plain, tapered);
    let count = kept.len().min(6);
    assert!(count > 0, "a generator survives the taper");
    let theta = parameters(count, 0.);
    let local: Vec<usize> = (0..count).collect();
    let a = plain.evaluate(&kept[..count], &theta, true).unwrap().state;
    let b = tapered.evaluate(&local, &theta, true).unwrap().state;
    (
        a.complex128().unwrap().to_vec(),
        b.complex128().unwrap().to_vec(),
    )
}

/// `<psi|operator|psi>` on the problem's own basis, the real part.
fn expectation(ctx: &Context, problem: &QuantumProblem, operator: &Operator, psi: &[C64]) -> f64 {
    let out = operator
        .apply(ctx, problem.basis.as_ref().unwrap(), psi)
        .unwrap();
    psi.iter()
        .zip(out.as_slice())
        .map(|(a, b)| (a.conj() * b).re)
        .sum()
}

/// What a noiseless device reports for each string of the plan, and zero for the covariance
/// products (they only carry errors, which these values do not ask for).
fn direct_values(
    ctx: &Context,
    problem: &QuantumProblem,
    plan: &RdmMeasurement,
    psi: &[C64],
) -> Vec<f64> {
    let n = problem.n_qubits();
    let mut values: Vec<f64> = plan
        .observables()
        .iter()
        .map(|label| {
            let string = Operator::new(ctx, n, &[(label.clone(), C64::new(1., 0.))]).unwrap();
            expectation(ctx, problem, &string, psi)
        })
        .collect();
    values.resize(plan.measured(), 0.);
    values
}

fn worst(a: &[C64], b: &[C64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x.re - y.re).abs().max(x.im.abs()).max(y.im.abs()))
        .fold(0., f64::max)
}

#[test]
fn the_measured_rdms_of_a_tapered_register_are_the_untapered_rdms() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (name, plain, tapered) in problems(&ctx) {
        let taper = tapered.taper.as_ref().expect("a tapered problem");
        let (a, b) = states(&plain, &tapered);
        let exact = spatial_rdms(&ctx, &plain.encoding, plain.basis.as_ref().unwrap(), &a).unwrap();
        let full = RdmMeasurement::of_problem(&plain, None).unwrap();
        let plan = RdmMeasurement::of_problem(&tapered, None).unwrap();
        assert_eq!(plan.n_qubits, tapered.n_qubits());
        assert_eq!(plan.n_qubits, taper.width());
        let values = direct_values(&ctx, &tapered, &plan, &b);
        let (measured, _) = plan.assemble(&ctx, &values, None, None).unwrap();
        let (one, two) = (
            worst(measured.one.as_slice(), exact.one.as_slice()),
            worst(measured.two.as_slice(), exact.two.as_slice()),
        );
        println!(
            "{name}: {} -> {} qubits, {} generators ({} spatial), {} -> {} strings in {} -> {} \
             bases; |d1RDM| {one:.1e}, |d2RDM| {two:.1e}",
            plain.n_qubits(),
            tapered.n_qubits(),
            taper.generators.len(),
            taper.spatial_count(&plain.encoding).unwrap(),
            full.observables().len(),
            plan.observables().len(),
            full.bases(),
            plan.bases(),
        );
        assert!(one < 1e-10 && two < 1e-10, "{name}: {one:e} {two:e}");
        let m = exact.m;
        let electrons = (plain.encoding.particles[0] + plain.encoding.particles[1]) as f64;
        let trace: f64 = (0..m).map(|p| measured.one.as_slice()[p * m + p].re).sum();
        assert!((trace - electrons).abs() < 1e-10, "{name}: trace {trace}");
        // A symmetry that the register spends removes strings: the elements between orbitals of
        // different symmetry have none left, and are measured as the exact zero they are.
        if taper.spatial_count(&plain.encoding).unwrap() > 0 {
            assert!(
                plan.observables().len() < full.observables().len(),
                "{name}"
            );
            let one = measured.one.as_slice();
            let zeros = (0..m * m)
                .filter(|&i| i / m != i % m && one[i] == C64::new(0., 0.))
                .count();
            assert!(
                zeros > 0,
                "{name}: no element of the 1-RDM is an exact zero"
            );
        }
        // The rotated reading of the device (basis rotations, then Z strings) where the register
        // is small enough to compose its unitaries.
        if plan.n_qubits <= 4 {
            let rotated = measured_values(
                &ctx,
                tapered.basis.as_ref().unwrap(),
                plan.n_qubits,
                &plan,
                &b,
            );
            let gap = rotated
                .iter()
                .zip(&values)
                .take(plan.observables().len())
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            assert!(gap < 1e-10, "{name}: rotated reading {gap:e}");
        }
    }
}

/// An operator of the fermionic encoding from ladder products and real coefficients.
fn fermion(ctx: &Context, encoding: &Encoding, terms: Vec<(Vec<(usize, bool)>, f64)>) -> Operator {
    let terms: Vec<_> = terms
        .into_iter()
        .map(|(ladders, c)| (ladders, C64::new(c, 0.)))
        .collect();
    encoding.map_fermion(ctx, &terms).unwrap()
}

/// Number, `S_z`, `S^2` and a Hermitian one-body operator that mixes every pair of orbitals (a
/// dipole component of orbitals with no symmetry of their own), as operators of the encoding.
fn observables(ctx: &Context, encoding: &Encoding) -> Vec<(&'static str, Operator)> {
    let m = encoding.modes / 2;
    let spin = |i: usize| if i < m { 0.5 } else { -0.5 };
    let number: Vec<_> = (0..2 * m)
        .map(|i| (vec![(i, true), (i, false)], 1.))
        .collect();
    let sz: Vec<_> = (0..2 * m)
        .map(|i| (vec![(i, true), (i, false)], spin(i)))
        .collect();
    // S^2 = S- S+ + Sz Sz + Sz.
    let mut s2 = Vec::new();
    for p in 0..m {
        for q in 0..m {
            s2.push((
                vec![(m + p, true), (p, false), (q, true), (m + q, false)],
                1.,
            ));
        }
    }
    for i in 0..2 * m {
        for j in 0..2 * m {
            s2.push((
                vec![(i, true), (i, false), (j, true), (j, false)],
                spin(i) * spin(j),
            ));
        }
        s2.push((vec![(i, true), (i, false)], spin(i)));
    }
    let mut dipole = Vec::new();
    for p in 0..m {
        for q in 0..m {
            let d = 0.7 / (1. + p.abs_diff(q) as f64) + 0.1 * (p + q) as f64;
            for shift in [0, m] {
                dipole.push((vec![(shift + p, true), (shift + q, false)], d));
            }
        }
    }
    vec![
        ("N", fermion(ctx, encoding, number)),
        ("Sz", fermion(ctx, encoding, sz)),
        ("S^2", fermion(ctx, encoding, s2)),
        ("D", fermion(ctx, encoding, dipole)),
    ]
}

#[test]
fn an_observable_on_a_tapered_register_has_the_untapered_expectation() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    for (name, plain, tapered) in problems(&ctx) {
        let taper = tapered.taper.as_ref().expect("a tapered problem");
        let (a, b) = states(&plain, &tapered);
        let electrons = (plain.encoding.particles[0] + plain.encoding.particles[1]) as f64;
        let by_state_vector = plain.spin_squared(&a).unwrap();
        // Number, spin and its square commute with every generator: nothing leaves the sector,
        // so the tapered operator is the whole of the observable.
        for (what, operator) in observables(&ctx, &plain.encoding)
            .into_iter()
            .filter(|(what, _)| *what != "D")
        {
            let want = expectation(&ctx, &plain, &operator, &a);
            let image = taper.operator(&ctx, &operator).unwrap();
            assert_eq!(image.n, tapered.n_qubits());
            let got = expectation(&ctx, &tapered, &image, &b);
            println!(
                "{name} {what}: untapered {want:.12}, tapered {got:.12} ({} -> {} terms)",
                operator.terms.len(),
                image.terms.len()
            );
            assert!((want - got).abs() < 1e-10, "{name} {what}: {want} {got}");
            match what {
                "N" => assert!((want - electrons).abs() < 1e-10),
                "Sz" => assert!(want.abs() < 1e-10),
                _ => assert!((want - by_state_vector).abs() < 1e-10),
            }
            assert_eq!(
                operator.terms.iter().filter(|t| taper.leaks(t.x)).count(),
                0,
                "{name} {what}"
            );
        }
        // An operator of another width is refused.
        let narrow = Operator::new(&ctx, 2, &[("ZZ".into(), C64::new(1., 0.))]).unwrap();
        assert!(taper.operator(&ctx, &narrow).is_err());
    }
}

/// The water model with two mirror symmetries: the operator that mixes orbitals of every
/// irrep has terms with no tapered image, which `Taper::operator`, because it builds generators
/// and products and must keep every term, refuses by name. (Their expectation in the sector is
/// zero, which is why the RDM plan drops them: the density matrices above hold it.)
#[test]
fn an_operator_that_leaks_is_refused() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (number, _) = c2v(&ctx, &WATER, [4, 4]);
    let tapered = number.with_taper().unwrap();
    let taper = tapered.taper.as_ref().unwrap();
    let dipole = observables(&ctx, &number.encoding)
        .into_iter()
        .find(|(what, _)| *what == "D")
        .unwrap()
        .1;
    let leaking = dipole.terms.iter().filter(|t| taper.leaks(t.x)).count();
    assert!(leaking > 0 && leaking < dipole.terms.len());
    let refusal = taper
        .operator(&ctx, &dipole)
        .expect_err("a leaking operator");
    assert!(
        refusal.to_string().contains("does not commute"),
        "{refusal}"
    );
}

/// Fifty qubits (25 spatial orbitals): the tapered plan is built with polynomial memory, no
/// register and no state, on a register of fewer qubits than the untapered one.
#[test]
fn a_fifty_qubit_tapered_plan_is_polynomial() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let mut problem = register_free::problem(&ctx, false);
    let full = RdmMeasurement::of_problem(&problem, None).unwrap();
    let full_peak = ctx.memory_peak();
    problem.taper().unwrap();
    assert!(problem.is_register_free());
    let started = std::time::Instant::now();
    let plan = RdmMeasurement::of_problem(&problem, None).unwrap();
    println!(
        "50 qubits: untapered {} strings in {} bases; tapered to {} qubits, {} strings in {} \
         bases, {:.1} s, native peak {} MB (untapered {} MB)",
        full.measured(),
        full.bases(),
        plan.n_qubits,
        plan.measured(),
        plan.bases(),
        started.elapsed().as_secs_f64(),
        ctx.memory_peak() >> 20,
        full_peak >> 20
    );
    assert_eq!(plan.n_qubits, problem.n_qubits());
    assert!(plan.n_qubits < 50);
    assert!(plan.bases() < plan.measured());
    assert!(ctx.memory_peak() < 400 << 20);
}
