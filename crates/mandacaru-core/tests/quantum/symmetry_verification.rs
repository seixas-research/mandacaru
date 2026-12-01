//! Symmetry verification of measured bit strings (`quantum::verification`): post-selection on
//! the Z2 signs of the reference determinant.
//!
//! Three references. Synthetic counts, where the kept shots, the values and the errors are
//! computed by hand; a basis the symmetries are not diagonal in, which must be left alone with
//! the reason recorded; and a noisy H2 device (readout bit flips drawn from a seeded generator),
//! where the post-selected energy is closer to the exact one of the prepared state.
use super::energy_error::{h2_document, prepared};
use mandacaru_algebra::{Basis, Operator};
use mandacaru_math::{Context, C64};
use mandacaru_quantum::{
    energy_error::Plan,
    execution::{circuit_rotations, CircuitExecution, Request, Response},
    measurement::count_statistics,
    solver::Execution,
    verification::Verifier,
    Space,
};
use std::{cell::Cell, collections::BTreeMap, sync::Arc};

/// Four qubits, alpha spins on the first two and beta spins on the last two: the two number
/// parities, with the signs of the determinant `1010` (one electron in each pair, so both `-1`).
fn parities() -> Verifier {
    Verifier::from_generators(4, &[0b1100, 0b0011], 0b1010)
}

fn counts(entries: &[(&str, f64)]) -> Vec<(String, f64)> {
    entries.iter().map(|(b, c)| (b.to_string(), *c)).collect()
}

fn strings(labels: &[&str]) -> Vec<String> {
    labels.iter().map(|l| l.to_string()).collect()
}

#[test]
fn a_string_with_the_wrong_parity_is_dropped_and_the_kept_fraction_is_reported() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let verifier = parities();
    // 1010, 0110 and 1001 hold one electron in each pair; 1110 and 0000 do not.
    let histogram = counts(&[
        ("1010", 60.),
        ("0110", 25.),
        ("1001", 5.),
        ("1110", 8.),
        ("0000", 2.),
    ]);
    let labels = strings(&["ZIII", "ZZII"]);
    let no_circuit: &[String] = &[];
    let no_angles: &[f64] = &[];
    verifier.begin_batch().unwrap();
    let (values, errors) = verifier
        .read(&ctx, no_circuit, no_angles, "ZZZZ", &labels, &histogram)
        .unwrap();
    // The 90 kept shots read Z on qubit 0 as +1 (0110) 25 times and -1 (1010, 1001) 65 times.
    let kept = (25. - 65.) / 90.;
    assert!((values[0] - kept).abs() < 1e-14, "{values:?}");
    // The error is that of 90 shots, not of 100.
    assert!((errors[0] - ((1. - kept * kept) / 90.).sqrt()).abs() < 1e-14);
    // Every kept string has one electron in the alpha pair: its parity is exactly -1.
    assert!((values[1] + 1.).abs() < 1e-14 && errors[1] == 0.);
    // The raw counts read otherwise: the 10 discarded shots include a +1 and a -1 on qubit 0.
    let (plain, _) = count_statistics(&ctx, &labels, &histogram).unwrap();
    assert!((plain[0] - (25. + 2. - 60. - 5. - 8.) / 100.).abs() < 1e-14);
    assert!((plain[0] - values[0]).abs() > 0.01);
    let report = verifier.report().unwrap();
    assert_eq!(
        (report.generators, report.reads, report.verified),
        (2, 1, 1)
    );
    assert_eq!((report.shots, report.kept), (100., 90.));
    assert!((report.fraction() - 0.9).abs() < 1e-14);
    assert!(
        report.text().contains("kept 90 of 100 shots (90.00 %)"),
        "{}",
        report.text()
    );
    // The executor divides this basis's variance by the 90 shots that were kept.
    let circuits = [(no_circuit, no_angles)];
    assert_eq!(verifier.settle(&circuits).unwrap(), vec![Some(90.)]);
}

#[test]
fn a_basis_whose_every_shot_is_discarded_is_refused_by_name() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let verifier = parities();
    let histogram = counts(&[("1110", 10.), ("0000", 3.)]);
    let error = verifier
        .read(&ctx, &[], &[], "ZZZZ", &strings(&["ZIII"]), &histogram)
        .expect_err("no shot survives");
    let text = error.to_string();
    assert!(
        text.contains("discarded every one of the 13 shots") && text.contains("\"ZZZZ\""),
        "{text}"
    );
}

#[test]
fn a_basis_the_symmetries_are_not_diagonal_in_is_left_untouched_with_its_reason() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let verifier = parities();
    // A string with the wrong alpha parity, in a basis that measures X on every qubit: no
    // generator is diagonal there, so nothing is dropped.
    let histogram = counts(&[("1010", 60.), ("1110", 40.)]);
    let labels = strings(&["XXXX", "XIII"]);
    let (values, errors) = verifier
        .read(&ctx, &[], &[], "XXXX", &labels, &histogram)
        .unwrap();
    let (plain, plain_errors) = count_statistics(&ctx, &labels, &histogram).unwrap();
    assert_eq!((values, errors), (plain, plain_errors));
    let report = verifier.report().unwrap();
    assert_eq!((report.reads, report.verified), (1, 0));
    assert_eq!(report.fraction(), 1.);
    assert_eq!(report.untouched.len(), 1);
    assert!(
        report.untouched[0]
            .0
            .contains("no generator is diagonal in the measured frame"),
        "{:?}",
        report.untouched
    );
    // Part of the generators applies: a Y rotation on qubit 0 does not commute with the alpha
    // parity, the beta parity is untouched by it, so only 1011 (wrong beta parity) is dropped
    // and 1110 (wrong alpha parity) stays.
    let rotation = strings(&["YIII"]);
    let histogram = counts(&[("1010", 50.), ("1110", 30.), ("1011", 20.)]);
    let labels = strings(&["IIII"]);
    verifier.begin_batch().unwrap();
    let applicable = verifier.applicable(&rotation, "ZZZZ").unwrap();
    assert_eq!(applicable.len(), 1);
    assert_eq!(applicable[0].mask, 0b0011);
    verifier
        .read(&ctx, &rotation, &[0.3], "ZZZZ", &labels, &histogram)
        .unwrap();
    let report = verifier.report().unwrap();
    assert_eq!((report.shots, report.kept), (100. + 100., 100. + 80.));
    // A measured letter on a generator's qubit has the same effect: ZZXX is diagonal for the
    // alpha parity only.
    let applicable = verifier.applicable(&[], "ZZXX").unwrap();
    assert_eq!(applicable.len(), 1);
    assert_eq!(applicable[0].mask, 0b1100);
    // The shots of a read in a rotated frame are not the ones an energy basis counts.
    let circuits = [(&rotation[..], &[0.3][..])];
    assert_eq!(verifier.settle(&circuits).unwrap(), vec![Some(80.)]);
    let circuits = [(&[][..], &[][..])];
    assert_eq!(verifier.settle(&circuits).unwrap(), vec![None]);
}

#[test]
fn a_rotation_that_breaks_two_generators_leaves_their_product_checked() {
    // The reduced echelon form of the generators mixes the symmetries: here Z0 Z3, Z1 Z3 and
    // Z2 Z3. A rotation X0 Y1 anticommutes with the first two and not the third, but the
    // product Z0 Z1 of the first two commutes with it, so two checks still apply: Z0 Z1 and
    // Z2 Z3 (up to products of them).
    let verifier = Verifier::from_generators(4, &[0b1001, 0b0101, 0b0011], 0b1010);
    let rotation = strings(&["XYII"]);
    let checks = verifier.applicable(&rotation, "ZZZZ").unwrap();
    let masks: Vec<u64> = checks.iter().map(|c| c.mask).collect();
    assert_eq!(masks.len(), 2, "{masks:?}");
    assert!(masks.iter().all(|m| [0b1100, 0b0011, 0b1111].contains(m)));
    assert_ne!(masks[0], masks[1]);
    // The signs are those of the reference 1010: Z0 Z1 and Z2 Z3 both see one electron.
    for check in &checks {
        assert_eq!(check.sign, -1 + 2 * (check.mask == 0b1111) as i8);
    }
    // Measuring X on qubit 0 keeps only the products that do not act on it.
    let measured = verifier.applicable(&[], "XZZZ").unwrap();
    assert_eq!(measured.len(), 2);
    assert!(measured.iter().all(|c| c.mask & 0b1000 == 0));
}

#[test]
fn the_energy_error_follows_the_shots_each_basis_kept() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let terms = [
        ("ZI".to_string(), C64::new(0.5, 0.)),
        ("ZZ".to_string(), C64::new(0.25, 0.)),
    ];
    let hamiltonian = Operator::new(&ctx, 2, &terms).unwrap();
    let plan = Plan::commuting(&ctx, &hamiltonian).unwrap();
    assert_eq!(plan.bases.len(), 1);
    let positions = plan.observables();
    let values = vec![vec![0.3; positions[0].0.len()]];
    let (energy, full) = plan.energy(&positions, &values, &[1000.]).unwrap();
    let (kept, fewer) = plan.energy(&positions, &values, &[250.]).unwrap();
    assert_eq!(energy, kept);
    // A quarter of the shots doubles the error, exactly.
    let ratio = fewer.unwrap() / full.unwrap();
    assert!((ratio - 2.).abs() < 1e-12, "{ratio}");
    assert!(plan.energy(&positions, &values, &[0.]).is_err());
    assert!(plan.energy(&positions, &values, &[1., 1.]).is_err());
}

#[test]
fn post_selection_moves_a_noisy_h2_energy_toward_the_exact_one() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let document = h2_document(&ctx);
    let problem = document
        .problem_in(
            &ctx,
            Space::Pauli {
                number_conserving: true,
            },
            false,
            true,
        )
        .unwrap();
    assert!(problem.is_register_free());
    let n = problem.hamiltonian.n;
    let register = Basis::register(&ctx, n).unwrap();
    let reference = problem.register_reference();
    let (indices, parameters) = (vec![0usize], vec![0.4f64]);
    // The exact energy of the state the circuit prepares.
    let (labels, angles) = circuit_rotations(&problem, &indices, &parameters).unwrap();
    let state = prepared(
        &ctx,
        &register,
        n,
        reference,
        &Request {
            labels,
            angles,
            observables: vec![],
            priced: 0,
        },
    );
    let action = problem.hamiltonian.apply(&ctx, &register, &state).unwrap();
    let exact: f64 = state
        .iter()
        .zip(action.as_slice())
        .map(|(a, b)| (a.conj() * b).re)
        .sum();
    let verifier = Arc::new(Verifier::find(&ctx, &problem).unwrap());
    assert!(
        verifier.checks().len() >= 2,
        "the two number parities at least"
    );
    let shots = 8000u64;
    // The device of every run: the same seeded shots, each bit read wrongly with probability
    // `flip`, the counts read through `verifier` (or plainly).
    let run = |verifier: Option<&Arc<Verifier>>, flip: f64| -> (f64, f64) {
        let seed = Cell::new(11u64);
        let mut device = |requests: &[Request]| -> mandacaru_math::Result<Response> {
            let mut x = seed.get();
            let mut uniform = || {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (x >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut answers = Vec::with_capacity(requests.len());
            for request in requests {
                let state = prepared(&ctx, &register, n, reference, request);
                let probabilities: Vec<f64> = state.iter().map(|a| a.norm_sqr()).collect();
                let mut histogram: BTreeMap<String, f64> = BTreeMap::new();
                for _ in 0..shots {
                    let (mut u, mut k) = (uniform(), 0);
                    while k + 1 < probabilities.len() && u >= probabilities[k] {
                        u -= probabilities[k];
                        k += 1;
                    }
                    let mut ket = register.indices.as_slice()[k];
                    for q in 0..n {
                        if uniform() < flip {
                            ket ^= 1u64 << (n - 1 - q);
                        }
                    }
                    let bits: String = (0..n)
                        .map(|q| {
                            if ket & (1u64 << (n - 1 - q)) != 0 {
                                '1'
                            } else {
                                '0'
                            }
                        })
                        .collect();
                    *histogram.entry(bits).or_default() += 1.;
                }
                let histogram: Vec<(String, f64)> = histogram.into_iter().collect();
                let (values, _) = match verifier {
                    Some(verifier) => verifier.read(
                        &ctx,
                        &request.labels,
                        &request.angles,
                        &"Z".repeat(n),
                        &request.observables,
                        &histogram,
                    )?,
                    None => count_statistics(&ctx, &request.observables, &histogram)?,
                };
                answers.push(values);
            }
            seed.set(x);
            Ok(Response::Expectations(answers))
        };
        let mut execution = CircuitExecution::new(&mut device).with_shots(shots);
        if let Some(verifier) = verifier {
            execution = execution.with_verifier(verifier.clone());
        }
        let evaluation = execution
            .evaluate(&problem, &indices, &parameters, false)
            .unwrap();
        let error = execution
            .energy_error(evaluation.energy)
            .expect("a sampled energy has an error");
        (evaluation.energy, error)
    };
    // A device without noise: nothing is discarded, so the verified energy is the plain one.
    let (clean, clean_error) = run(None, 0.);
    let (clean_verified, clean_verified_error) = run(Some(&verifier), 0.);
    assert_eq!(clean, clean_verified);
    assert_eq!(clean_error, clean_verified_error);
    let before = verifier.report().unwrap();
    assert_eq!(before.kept, before.shots);
    // A device with readout noise.
    let (plain, plain_error) = run(None, 0.06);
    let (verified, verified_error) = run(Some(&verifier), 0.06);
    let report = verifier.report().unwrap();
    eprintln!(
        "H2, prepared state exact {exact:.6}; readout flip 0.06, {shots} shots per basis:\n  \
         plain    {plain:.6} +- {plain_error:.6} (error {:.6})\n  verified {verified:.6} +- \
         {verified_error:.6} (error {:.6})\n  {}",
        plain - exact,
        verified - exact,
        report.text()
    );
    assert!(
        (verified - exact).abs() < (plain - exact).abs(),
        "post-selection did not help: exact {exact}, plain {plain}, verified {verified}"
    );
    assert!(report.kept < report.shots, "the noisy run discards shots");
    assert!(plain_error > 0. && verified_error > 0.);
}

#[test]
fn an_energy_the_verifier_did_not_read_is_refused_not_priced_at_the_nominal_shots() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let problem = h2_document(&ctx)
        .problem_in(
            &ctx,
            Space::Pauli {
                number_conserving: true,
            },
            false,
            true,
        )
        .unwrap();
    let verifier = Arc::new(Verifier::find(&ctx, &problem).unwrap());
    // A device that answers without reading its counts through the verifier: the expectations
    // are finite, and the verifier has counted no shots for any circuit of the batch.
    let mut device = |requests: &[Request]| -> mandacaru_math::Result<Response> {
        Ok(Response::Expectations(
            requests
                .iter()
                .map(|request| vec![0.1; request.observables.len()])
                .collect(),
        ))
    };
    let mut execution = CircuitExecution::new(&mut device)
        .with_shots(1000)
        .with_verifier(verifier);
    let message = match execution.evaluate(&problem, &[0], &[0.4], false) {
        Ok(_) => panic!("an energy the verifier has no count for was priced"),
        Err(error) => error.to_string(),
    };
    assert!(
        message.contains("symmetry verification has no count of the shots kept by request 0"),
        "{message}"
    );
    assert!(message.contains("1000 shots the device took"), "{message}");
}
