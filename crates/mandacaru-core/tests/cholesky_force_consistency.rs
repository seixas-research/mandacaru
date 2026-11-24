//! FF-0 of `dev_plan/FACTORIZED_FORCES_PLAN.md`: what the force of a model built on pivoted
//! Cholesky factors does with the factors, measured and not assumed. Test-only; nothing here
//! changes a source file.
//!
//! * G-F0: the term the force leaves out, `1/2 Gamma . dR/dx` (`R` the Schur residual of the
//!   fixed-pivot approximant), over the Cholesky tolerance, for a Hartree-Fock determinant and
//!   for an ADAPT state, against (a) the fixed-pivot central difference (the deterministic
//!   oracle) and (b) a fresh-pivot central difference at relaxation-size steps (0.01 and
//!   0.005 A), which is what a line search sees. The same two steps at fixed pivots are the
//!   control: their difference is the pivot ripple, free of the truncation error of the step.
//! * Rank of the full-basis Coulomb pair matrix against the tolerance on water.
//! * The time and memory of the dense stages of `relaxed_densities` on water.
//! * The refusal pin: a truncated double-factorized model asked for a force on a route that has no
//!   derivative of its truncated leaves.
//!
//! Every measurement prints tagged lines (`[G-F0 ...]`, `[rank]`, `[stage]`, `[refusal]`) and
//! asserts only what is structural; the numbers are recorded in `dev_plan/MG_ZA_LOG.md`.
mod paw_forces_support;
mod paw_molecular_support;
mod variational_forces_support;

use mandacaru_core::{
    molecular::{
        response, transform, variational_gradient, MeanField, MolecularIntegrals, ScfOptions,
    },
    paw::molecular::Arrays,
    quantum::{lagrangian::Ansatz, properties, SolveOptions},
    Context, Error, Geometry, LengthUnit, Result,
};
use nalgebra::DMatrix;
use paw_forces_support::synthetic::integrals;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::Instant;
use variational_forces_support::oracle;

const TO_EV_PER_ANGSTROM: f64 = 27.211386245988 / 0.529177210903;
const BOHR_PER_ANGSTROM: f64 = 1. / 0.529177210903;
const HARTREE_PER_EV: f64 = 1. / 27.211386245988;
/// The relaxation-size steps of the fresh-pivot difference, in Bohr (0.01 and 0.005 A).
const STEPS: [f64; 2] = [0.01 * BOHR_PER_ANGSTROM, 0.005 * BOHR_PER_ANGSTROM];

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// The same molecule, factored at `tolerance` (Hartree), rebuilt from its own PAW setup.
fn at_tolerance(template: &MolecularIntegrals, tolerance: f64) -> Result<MolecularIntegrals> {
    let setup = template
        .paw_setup
        .as_ref()
        .ok_or_else(|| invalid("a PAW molecule is needed"))?;
    setup.at_geometry(
        &template.context,
        template.geometry.clone(),
        template.grid.clone(),
        &template.kinetic_method,
        tolerance,
        template.precision(),
    )
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Pivots {
    /// The pivots of the reference geometry replayed (the deterministic oracle).
    Fixed,
    /// A fresh pivoted Cholesky at every geometry (what a relaxation evaluates).
    Fresh,
}

fn displaced(
    base: &MolecularIntegrals,
    pivots: Pivots,
    atom: usize,
    axis: usize,
    delta: f64,
) -> Result<MolecularIntegrals> {
    let mut positions = base.geometry.positions().to_vec();
    positions[atom][axis] += delta;
    let geometry = Geometry::new(
        base.geometry.numbers().to_vec(),
        positions,
        *base.geometry.cell(),
        base.geometry.pbc(),
        LengthUnit::Bohr,
    )?;
    match pivots {
        Pivots::Fixed => base.at_geometry_with_fixed_pivots(geometry),
        Pivots::Fresh => base.at_geometry(geometry),
    }
}

fn scf(integrals: &MolecularIntegrals, particles: [usize; 2]) -> Result<MeanField> {
    let state = integrals.mean_field(
        "rhf",
        particles,
        &ScfOptions {
            tolerance: 1e-12,
            max_iterations: 400,
            ..Default::default()
        },
    )?;
    if !state.converged {
        return Err(invalid("the SCF did not converge"));
    }
    Ok(state)
}

/// One component of the force against the references.
struct Measured {
    atom: usize,
    axis: usize,
    /// The analytic force (gradient, Ha/Bohr).
    today: f64,
    /// The fixed-pivot reference derivative (Ha/Bohr) and its Richardson error estimate.
    reference: f64,
    floor: f64,
    /// The pivot ripple of the central difference at each relaxation step: fresh minus fixed,
    /// same step (Ha/Bohr).
    ripple: [f64; 2],
    /// The fresh-pivot central difference at each relaxation step (Ha/Bohr).
    fresh: [f64; 2],
    /// The largest `|E_fresh - E_fixed|` over the displaced geometries (Ha).
    energy_ripple: f64,
}

/// The displaced values of `energy` at the relaxation steps, fixed and fresh.
fn relaxation_steps(
    energy: &dyn Fn(Pivots, usize, usize, f64) -> Result<f64>,
    atom: usize,
    axis: usize,
) -> Result<([f64; 2], [f64; 2], f64)> {
    let (mut ripple, mut fresh, mut worst) = ([0.; 2], [0.; 2], 0f64);
    for (k, &step) in STEPS.iter().enumerate() {
        let mut slope = [0.; 2];
        for (j, pivots) in [Pivots::Fixed, Pivots::Fresh].into_iter().enumerate() {
            let plus = energy(pivots, atom, axis, step)?;
            let minus = energy(pivots, atom, axis, -step)?;
            slope[j] = (plus - minus) / (2. * step);
            if pivots == Pivots::Fresh {
                let fixed_plus = energy(Pivots::Fixed, atom, axis, step)?;
                let fixed_minus = energy(Pivots::Fixed, atom, axis, -step)?;
                worst = worst
                    .max((plus - fixed_plus).abs())
                    .max((minus - fixed_minus).abs());
            }
        }
        ripple[k] = slope[1] - slope[0];
        fresh[k] = slope[1];
    }
    Ok((ripple, fresh, worst))
}

/// The Hartree-Fock determinant: the mean-field force of the exact grid Coulomb operator against
/// the derivative of the total energy of the factored model, re-solved at displaced geometries.
fn hartree_fock_leg(
    base: &MolecularIntegrals,
    particles: [usize; 2],
    components: &[(usize, usize)],
) -> Result<Vec<Measured>> {
    let state = scf(base, particles)?;
    let gradient = base.gradient(&state)?;
    let energy = |pivots: Pivots, atom: usize, axis: usize, delta: f64| -> Result<f64> {
        let moved = displaced(base, pivots, atom, axis, delta)?;
        let solved = scf(&moved, particles)?;
        Ok(solved.free_energy() + moved.nuclear)
    };
    let mut rows = Vec::new();
    for &(atom, axis) in components {
        let h = 1e-3;
        let fixed = |delta: f64| energy(Pivots::Fixed, atom, axis, delta);
        let coarse = (fixed(h)? - fixed(-h)?) / (2. * h);
        let fine = (fixed(0.5 * h)? - fixed(-0.5 * h)?) / h;
        let reference = (4. * fine - coarse) / 3.;
        let floor = (fine - coarse).abs() / 3.;
        let (ripple, fresh, energy_ripple) = relaxation_steps(&energy, atom, axis)?;
        rows.push(Measured {
            atom,
            axis,
            today: gradient.total.as_slice()[3 * atom + axis],
            reference,
            floor,
            ripple,
            fresh,
            energy_ripple,
        });
    }
    Ok(rows)
}

/// An ADAPT state (the analytic variational force against the fixed-pivot oracle of the
/// existing gates), and the fresh-pivot difference of the same fixed-RDM energy.
fn adapt_leg(
    base: &MolecularIntegrals,
    particles: [usize; 2],
    spec: &str,
    components: &[(usize, usize)],
) -> Result<Vec<Measured>> {
    let ctx = &base.context;
    let state = scf(base, particles)?;
    let model = Arc::new(state.active_model(base, spec)?);
    let problem = model.problem(ctx, "jordan_wigner", true, false, true)?;
    let solved = problem.solve(
        &SolveOptions {
            adapt: true,
            ..Default::default()
        },
        None,
    )?;
    let theta: Vec<f64> = solved.parameters.iter().copied().collect();
    let prepared = problem.prepare_state(&solved.indices, &theta, true)?;
    let psi = prepared.complex128()?;
    let ansatz = Ansatz {
        indices: &solved.indices,
        parameters: &theta,
        product_form: true,
    };
    let analytic = response::gradient(
        base,
        &state,
        &model,
        &problem,
        psi,
        &response::Options {
            ansatz: Some(ansatz),
            ..Default::default()
        },
    )?;
    let size = 3 * base.geometry.numbers().len();
    let directions = DMatrix::from_fn(size, components.len(), |row, column| {
        let (atom, axis) = components[column];
        if row == 3 * atom + axis {
            1.
        } else {
            0.
        }
    });
    let reference = oracle::gradient(
        base,
        &state,
        &model,
        &problem,
        psi,
        &oracle::Options {
            active_spec: Some(spec),
            ansatz: Some(ansatz),
            directions: Some(&directions),
            ..Default::default()
        },
    )?;
    let basis = problem.register("FF-0 force consistency")?;
    let rdm = properties::spatial_rdms(ctx, &problem.encoding, basis, psi)?;
    let old = response::orbitals(&state, &model)?;
    let old_labels = oracle::degeneracy_labels(&state, &model);
    // `<rdm, H(R)>` of the fixed RDMs at a displaced geometry, the orbitals aligned to the
    // reference ones: the plain (uncorrected) energy of the oracle, at either pivot rule.
    let energy = |pivots: Pivots, atom: usize, axis: usize, delta: f64| -> Result<f64> {
        let moved = displaced(base, pivots, atom, axis, delta)?;
        let solved = moved.continue_mean_field(
            &state,
            &ScfOptions {
                tolerance: 1e-11,
                guesses: 1,
                max_iterations: 500,
                diis: true,
            },
        )?;
        if !solved.converged {
            return Err(invalid("a displaced SCF did not converge"));
        }
        let reduced = Arc::new(solved.active_model(&moved, spec)?);
        let frame = response::orbitals(&solved, &reduced)?;
        let alignment = oracle::align_orbitals(
            ctx,
            &old,
            &frame,
            model.particles,
            0.5,
            old_labels.as_deref(),
            oracle::degeneracy_labels(&solved, &reduced).as_deref(),
        )?;
        oracle::contracted_aligned(&reduced, &rdm, &alignment)
    };
    let mut rows = Vec::new();
    for &(atom, axis) in components {
        let (ripple, fresh, energy_ripple) = relaxation_steps(&energy, atom, axis)?;
        rows.push(Measured {
            atom,
            axis,
            today: analytic.gradient.as_slice()[3 * atom + axis],
            reference: reference.gradient.as_slice()[3 * atom + axis],
            floor: reference.estimate.unwrap_or(0.),
            ripple,
            fresh,
            energy_ripple,
        });
    }
    Ok(rows)
}

/// The log-log slope `d log(miss) / d log(tolerance)` over the rows above `floor`, or `None`.
fn slope(points: &[(f64, f64)], floor: f64) -> Option<(f64, usize)> {
    let kept: Vec<(f64, f64)> = points
        .iter()
        .filter(|&&(_, miss)| miss > floor)
        .map(|&(tolerance, miss)| (tolerance.log10(), miss.log10()))
        .collect();
    if kept.len() < 2 {
        return None;
    }
    let n = kept.len() as f64;
    let (mx, my) = (
        kept.iter().map(|p| p.0).sum::<f64>() / n,
        kept.iter().map(|p| p.1).sum::<f64>() / n,
    );
    let sxx: f64 = kept.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sxy: f64 = kept.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    (sxx > 0.).then_some((sxy / sxx, kept.len()))
}

/// What a sweep over the tolerances recorded for one leg.
struct Sweep {
    label: String,
    /// `(tolerance, worst miss against the fixed-pivot reference in eV/A)`.
    fixed: Vec<(f64, f64)>,
    /// `(tolerance, miss of every component in eV/A)`, in the order of the components.
    by_component: Vec<(f64, Vec<f64>)>,
    /// `(tolerance, worst miss against the fresh-pivot difference in eV/A)` and the ripple.
    fresh: Vec<(f64, f64, f64)>,
    floor: f64,
}

fn print_rows(label: &str, tolerance: f64, rows: &[Measured], sweep: &mut Sweep) {
    let (mut worst_fixed, mut worst_fresh, mut worst_ripple, mut floor) = (0f64, 0f64, 0f64, 0f64);
    let mut misses = Vec::new();
    for r in rows {
        let miss_fixed = (r.today - r.reference).abs() * TO_EV_PER_ANGSTROM;
        // The fresh-pivot slope of a line search at each step, with the step's own truncation
        // error removed (the fixed-pivot difference at the same step is its control).
        let miss_fresh: Vec<f64> = (0..2)
            .map(|k| (r.today - (r.reference + r.ripple[k])).abs() * TO_EV_PER_ANGSTROM)
            .collect();
        let miss_raw: Vec<f64> = (0..2)
            .map(|k| (r.today - r.fresh[k]).abs() * TO_EV_PER_ANGSTROM)
            .collect();
        let ripple: Vec<f64> = r.ripple.iter().map(|v| v * TO_EV_PER_ANGSTROM).collect();
        println!(
            "[G-F0 {label}] tol {tolerance:.3e} Ha  atom {} axis {}: today {:+.10e}  reference {:+.10e} (+-{:.1e}) Ha/Bohr | \
             miss vs fixed {miss_fixed:.3e} eV/A | ripple(0.01,0.005 A) {:+.3e} {:+.3e} eV/A, energy ripple {:.2e} Ha | \
             miss vs fresh (truncation removed) {:.3e} {:.3e}, raw {:.3e} {:.3e} eV/A",
            r.atom,
            r.axis,
            r.today,
            r.reference,
            r.floor,
            ripple[0],
            ripple[1],
            r.energy_ripple,
            miss_fresh[0],
            miss_fresh[1],
            miss_raw[0],
            miss_raw[1],
        );
        misses.push(miss_fixed);
        worst_fixed = worst_fixed.max(miss_fixed);
        worst_fresh = worst_fresh.max(miss_fresh[0]).max(miss_fresh[1]);
        worst_ripple = worst_ripple.max(ripple[0].abs()).max(ripple[1].abs());
        floor = floor.max(r.floor * TO_EV_PER_ANGSTROM);
    }
    sweep.fixed.push((tolerance, worst_fixed));
    sweep.by_component.push((tolerance, misses));
    sweep.fresh.push((tolerance, worst_fresh, worst_ripple));
    sweep.floor = sweep.floor.max(floor);
}

fn summarize(sweep: &Sweep) {
    let label = &sweep.label;
    // The floor of the leg is what the references cannot resolve: the miss at the tightest
    // tolerance (where the omitted term is gone), and never below 1e-8 eV/A. A slope is fitted
    // from the rows ten times above it.
    let noise = sweep
        .fixed
        .iter()
        .map(|p| p.1)
        .fold(f64::INFINITY, f64::min)
        .max(1e-8);
    let floor = 10. * noise;
    println!(
        "[G-F0 {label}] worst miss vs fixed-pivot oracle (eV/A) by tolerance (Ha): {}",
        sweep
            .fixed
            .iter()
            .map(|(t, m)| format!("{t:.3e}: {m:.3e}"))
            .collect::<Vec<_>>()
            .join("; ")
    );
    println!(
        "[G-F0 {label}] worst miss vs fresh-pivot difference / its ripple (eV/A): {}",
        sweep
            .fresh
            .iter()
            .map(|(t, m, r)| format!("{t:.3e}: {m:.3e} / {r:.3e}"))
            .collect::<Vec<_>>()
            .join("; ")
    );
    println!("[G-F0 {label}] noise floor of the references {noise:.2e} eV/A; slopes use rows above {floor:.1e}");
    match slope(&sweep.fixed, floor) {
        Some((p, n)) => println!(
            "[G-F0 {label}] slope d log(worst miss vs fixed) / d log(tol) = {p:.3} over {n} rows"
        ),
        None => println!("[G-F0 {label}] slope of the worst miss undetermined: fewer than two rows above the floor"),
    }
    let components = sweep.by_component.first().map_or(0, |row| row.1.len());
    for c in 0..components {
        let points: Vec<(f64, f64)> = sweep
            .by_component
            .iter()
            .filter_map(|(t, v)| v.get(c).map(|m| (*t, *m)))
            .collect();
        match slope(&points, floor) {
            Some((p, n)) => println!("[G-F0 {label}] component {c}: slope {p:.3} over {n} rows"),
            None => println!("[G-F0 {label}] component {c}: slope undetermined (fewer than two rows above the floor)"),
        }
    }
    let fresh_points: Vec<(f64, f64)> = sweep.fresh.iter().map(|&(t, m, _)| (t, m)).collect();
    if let Some((p, n)) = slope(&fresh_points, floor) {
        println!("[G-F0 {label}] slope of the miss vs fresh = {p:.3} over {n} rows");
    }
}

/// The tolerances of a sweep: decades, plus 1e-6 eV and 1e-8 eV (the guide's example and the
/// default) in Hartree.
fn tolerances(decades: &[i32]) -> Vec<f64> {
    let mut all: Vec<f64> = decades.iter().map(|&d| 10f64.powi(d)).collect();
    all.push(1e-6 * HARTREE_PER_EV);
    all.push(1e-8 * HARTREE_PER_EV);
    all.sort_by(|a, b| b.total_cmp(a));
    all
}

fn report_factorization(base: &MolecularIntegrals) -> Result<(usize, Option<f64>)> {
    let started = Instant::now();
    let report = base.eri()?.report();
    let pairs = base.m() * (base.m() + 1) / 2;
    let (rank, residual) = report
        .cholesky
        .ok_or_else(|| invalid("a Cholesky factorization is needed"))?;
    println!(
        "[rank] tolerance {:.3e} Ha: m {} pairs {pairs} rank {rank} ({:.1} % of the pairs), residual {:?}, augmentation rank {:?}, {:.1} s",
        base.cholesky_tolerance(),
        base.m(),
        100. * rank as f64 / pairs as f64,
        residual,
        report.augmentation_rank,
        started.elapsed().as_secs_f64()
    );
    Ok((rank, residual))
}

/// The linear H4 of `variational_forces.rs`, bent so that every component of the force is
/// nonzero.
const H4: [[f64; 3]; 4] = [
    [0., 0., -2.5],
    [0.35, 0.1, -0.8],
    [-0.2, 0.3, 0.9],
    [0.1, -0.15, 2.6],
];

fn sweep_case(
    label: &str,
    template: &MolecularIntegrals,
    particles: [usize; 2],
    spec: Option<&str>,
    components: &[(usize, usize)],
    tolerances: &[f64],
) {
    let mut sweep = Sweep {
        label: label.to_string(),
        fixed: Vec::new(),
        by_component: Vec::new(),
        fresh: Vec::new(),
        floor: 0.,
    };
    let mut ranks = Vec::new();
    for &tolerance in tolerances {
        let started = Instant::now();
        let outcome = (|| -> Result<Vec<Measured>> {
            let base = at_tolerance(template, tolerance)?;
            let (rank, residual) = report_factorization(&base)?;
            ranks.push((tolerance, rank));
            if let Some(residual) = residual {
                assert!(
                    residual <= tolerance * (1. + 1e-12),
                    "the stop rule leaves a diagonal above the tolerance"
                );
            }
            match spec {
                None => hartree_fock_leg(&base, particles, components),
                Some(spec) => adapt_leg(&base, particles, spec, components),
            }
        })();
        match outcome {
            // A row that errors is a result: it is printed and the sweep goes on.
            Err(error) => println!("[G-F0 {label}] tol {tolerance:.3e} Ha: ERROR {error}"),
            Ok(rows) => print_rows(label, tolerance, &rows, &mut sweep),
        }
        println!(
            "[G-F0 {label}] tol {tolerance:.3e} Ha took {:.1} s",
            started.elapsed().as_secs_f64()
        );
    }
    assert!(
        ranks.windows(2).all(|w| w[0].1 <= w[1].1),
        "the rank must not shrink as the tolerance tightens: {ranks:?}"
    );
    summarize(&sweep);
}

#[test]
#[ignore = "slow: 614 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture h4_hartree_fock_force_over_the_cholesky_tolerance"]
fn h4_hartree_fock_force_over_the_cholesky_tolerance() {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let template = integrals(&ctx, &H4, "lda");
        sweep_case(
            "H4 hf",
            &template,
            [2, 2],
            None,
            &[(0, 2), (1, 0), (2, 1), (3, 2)],
            &tolerances(&[-4, -5, -6, -7, -8, -9, -10]),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 362 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture h4_adapt_force_over_the_cholesky_tolerance"]
fn h4_adapt_force_over_the_cholesky_tolerance() {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let template = integrals(&ctx, &H4, "lda");
        sweep_case(
            "H4 adapt",
            &template,
            [2, 2],
            Some(r#"{"orbitals": 5}"#),
            &[(0, 2), (1, 0), (2, 1)],
            &tolerances(&[-4, -6, -8, -10]),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

const WATER: [[f64; 3]; 3] = [
    [0.11, 0.07, 0.12],
    [1.55, 0.04, -0.93],
    [-1.43, -0.05, -0.97],
];
const WATER_SPEC: &str = r#"{"orbitals": 6, "method": "mp2", "frozen": "auto"}"#;

/// Water on the shipped `lda-sr` set with the analytic `s`, `p`, `d` shells of the existing
/// gate (`variational_forces.rs`) on every atom: `m = 27`.
fn water_gate_fixture(ctx: &Context) -> (MolecularIntegrals, [usize; 2]) {
    use paw_molecular_support::{analytic_shells, dataset, molecule};
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    for element in ["O", "H"] {
        let data = dataset::read(ctx, "lda-sr", element);
        species.push(dataset::species(ctx, &mut arrays, &data));
    }
    let particles = dataset::neutral(ctx, "lda-sr", &["O", "H", "H"], [4, 4]);
    let base = molecule(
        ctx,
        &[8, 1, 1],
        &WATER,
        12.,
        0.5,
        (species, vec![0, 1, 1], arrays),
        "raw",
        &analytic_shells(&[0, 1, 2]),
    );
    (base, particles)
}

/// Water with a double-zeta-plus-polarization shape basis, `m = 23`: oxygen `2s 2p 1d` (13),
/// hydrogen `2s 1p` (5). The second zeta is a more compact analytic radial function; only the
/// size and the shell structure matter for the cost of the force, not the chemistry.
fn water_dzp_shape(ctx: &Context) -> (MolecularIntegrals, [usize; 2]) {
    water_with_shells(
        ctx,
        &[(0, 1.1), (0, 1.8), (1, 1.1), (1, 1.8), (2, 1.3)],
        &[(0, 1.1), (0, 1.8), (1, 1.1)],
    )
}

/// Water with the analytic `(l, exponent)` shells on oxygen and on each hydrogen.
fn water_with_shells(
    ctx: &Context,
    oxygen: &[(usize, f64)],
    hydrogen: &[(usize, f64)],
) -> (MolecularIntegrals, [usize; 2]) {
    use paw_molecular_support::{dataset, molecule_with, table};
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    for element in ["O", "H"] {
        let data = dataset::read(ctx, "lda-sr", element);
        species.push(dataset::species(ctx, &mut arrays, &data));
    }
    let particles = dataset::neutral(ctx, "lda-sr", &["O", "H", "H"], [4, 4]);
    let radii: Vec<f64> = (0..=350).map(|k| 0.02 * k as f64).collect();
    let shell = |l: usize, exponent: f64| -> Vec<f64> {
        radii
            .iter()
            .map(|&r| {
                let cut = if r >= 7. {
                    0.
                } else {
                    (1. - (r / 7.).powi(2)).powi(3)
                };
                r.powi(l as i32) * (-exponent * r).exp() * cut
            })
            .collect()
    };
    let mut basis = Vec::new();
    for (atom, shells) in [oxygen, hydrogen, hydrogen].into_iter().enumerate() {
        for &(l, exponent) in shells {
            let r = table(ctx, &mut arrays, &radii);
            let values = table(ctx, &mut arrays, &shell(l, exponent));
            for m in -(l as i32)..=l as i32 {
                basis.push(json!({"atom": atom, "l": l, "m": m, "r": r, "values": values}));
            }
        }
    }
    let base = molecule_with(
        ctx,
        &[8, 1, 1],
        &WATER,
        12.,
        0.5,
        (species, vec![0, 1, 1], arrays),
        "raw",
        &[],
        &[("basis", Value::Array(basis))],
    );
    (base, particles)
}

#[test]
#[ignore = "slow: 407 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture water_hartree_fock_force_over_the_cholesky_tolerance"]
fn water_hartree_fock_force_over_the_cholesky_tolerance() {
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (template, particles) = water_gate_fixture(&ctx);
        println!("[G-F0 water hf] m {}", template.m());
        sweep_case(
            "water hf",
            &template,
            particles,
            None,
            &[(0, 2), (1, 0), (2, 2)],
            &tolerances(&[-4, -6, -8, -10]),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The same sweep on the `m = 23` double-zeta shape basis, whose factorization is not yet at
/// numerical rank at the default tolerance (the gate fixture's is), at the tolerances around the
/// default: 1e-6 eV, 1e-8 Ha, 1e-8 eV (the default) and 1e-10 Ha.
#[test]
#[ignore = "slow: 301 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture water_dzp_hartree_fock_force_near_the_default_tolerance"]
fn water_dzp_hartree_fock_force_near_the_default_tolerance() {
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (template, particles) = water_dzp_shape(&ctx);
        println!("[G-F0 water dzp hf] m {}", template.m());
        sweep_case(
            "water dzp hf",
            &template,
            particles,
            None,
            &[(0, 2), (1, 0), (2, 2)],
            &tolerances(&[-8, -10]),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 422 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture water_adapt_force_over_the_cholesky_tolerance"]
fn water_adapt_force_over_the_cholesky_tolerance() {
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (template, particles) = water_gate_fixture(&ctx);
        println!("[G-F0 water adapt] m {}", template.m());
        sweep_case(
            "water adapt",
            &template,
            particles,
            Some(WATER_SPEC),
            &[(0, 2), (1, 0), (2, 2)],
            &tolerances(&[-4, -6, -8, -10]),
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 30 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture water_rank_against_the_cholesky_tolerance"]
fn water_rank_against_the_cholesky_tolerance() {
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (fixture, _) = water_gate_fixture(&ctx);
        for (label, template) in [
            ("gate fixture", fixture),
            ("dzp shape", water_dzp_shape(&ctx).0),
        ] {
            println!("[rank] {label}: m {}", template.m());
            let mut ranks = Vec::new();
            for tolerance in tolerances(&[-4, -5, -6, -7, -8, -9, -10, -11, -12]) {
                let base = at_tolerance(&template, tolerance).unwrap();
                ranks.push(report_factorization(&base).unwrap().0);
            }
            // Descending tolerance: the rank never shrinks.
            assert!(ranks.windows(2).all(|w| w[0] <= w[1]), "{ranks:?}");
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

fn rss_kib() -> u64 {
    std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0)
}

fn load() -> String {
    std::process::Command::new("uptime")
        .output()
        .ok()
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|text| {
            text.rsplit("averages:")
                .next()
                .unwrap_or("")
                .trim()
                .to_string()
        })
        .unwrap_or_default()
}

/// Run `work` while a sampler thread records `(seconds, reserved bytes, RSS KiB)` every 10 ms.
fn traced<T>(ctx: &Context, name: &str, work: impl FnOnce() -> T) -> T {
    use std::sync::atomic::{AtomicBool, Ordering};
    let stop = AtomicBool::new(false);
    let reserved_before = ctx.memory_used();
    let peak_before = ctx.memory_peak();
    let rss_before = rss_kib();
    let started = Instant::now();
    let load_before = load();
    let (result, samples) = std::thread::scope(|scope| {
        let sampler = scope.spawn(|| {
            let mut samples = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                samples.push((
                    started.elapsed().as_secs_f64(),
                    ctx.memory_used(),
                    rss_kib(),
                ));
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            samples
        });
        let result = work();
        stop.store(true, Ordering::Relaxed);
        (result, sampler.join().unwrap())
    });
    let seconds = started.elapsed().as_secs_f64();
    let reserved_peak = samples.iter().map(|s| s.1).max().unwrap_or(0);
    let rss_peak = samples.iter().map(|s| s.2).max().unwrap_or(0);
    let mb = |bytes: usize| bytes as f64 / 1e6;
    println!(
        "[stage] {name}: {seconds:.3} s | reservation: held before {:.2} MB, sampled peak {:.2} MB, context peak {:.2} -> {:.2} MB (delta {:.2} MB) | \
         RSS: before {:.1} MB, sampled peak {:.1} MB, rise {:.1} MB | load {load_before}",
        mb(reserved_before),
        mb(reserved_peak),
        mb(peak_before),
        mb(ctx.memory_peak()),
        mb(ctx.memory_peak().saturating_sub(peak_before.max(reserved_before))),
        rss_before as f64 / 1024.,
        rss_peak as f64 / 1024.,
        (rss_peak as f64 - rss_before as f64) / 1024.,
    );
    // The reservation as a step function: where it moved by more than 0.5 MB.
    let mut last = reserved_before;
    let mut steps = Vec::new();
    for &(t, reserved, _) in &samples {
        if reserved.abs_diff(last) > 500_000 {
            steps.push(format!("{t:.2}s:{:.1}MB", reserved as f64 / 1e6));
            last = reserved;
        }
    }
    if !steps.is_empty() {
        println!("[stage] {name}: reservation steps {}", steps.join(" "));
    }
    result
}

/// The dense stages of `relaxed_densities` (`variational_gradient.rs`, plan section 1.2) on a
/// water molecule: the public seams measured directly, the private ones from the reservation
/// steps of the whole call.
fn stage_report(label: &str, base: &MolecularIntegrals, particles: [usize; 2]) {
    let ctx = &base.context;
    let m = base.m();
    println!(
        "[stage] {label}: m {m}, m^2 {}, m^4 {}, 32 m^4 = {:.2} MB, one m^4 f64 tensor {:.2} MB, one m^4 complex tensor {:.2} MB",
        m * m,
        m.pow(4),
        32. * (m.pow(4) as f64) / 1e6,
        8. * (m.pow(4) as f64) / 1e6,
        16. * (m.pow(4) as f64) / 1e6
    );
    let state = traced(ctx, "scf + two-body factors (energy path)", || {
        let state = scf(base, particles).unwrap();
        base.eri().unwrap();
        state
    });
    let eri = base.eri().unwrap();
    let (rank, residual) = eri.report().cholesky.unwrap();
    println!(
        "[stage] {label}: Cholesky rank {rank} of {} pairs, residual {residual:?}, factor bytes {:.2} MB",
        m * (m + 1) / 2,
        8. * (rank * m * (m + 1) / 2) as f64 / 1e6
    );
    // Stage (b): the whole (pq|rs) tensor from the factors, `rank * m^4` multiply-adds.
    let c = state.model_orbitals.clone();
    let phys = traced(
        ctx,
        "(b) transform::four of the factors (m^4 complex)",
        || transform::four(ctx, &eri, [&c, &c, &c, &c]).unwrap(),
    );
    // Stage (f), as an eigenproblem of the same order and size class: the `m^2 x m^2` pair
    // matrix of the model's own integrals, dense symmetric.
    let pair = DMatrix::from_fn(m * m, m * m, |a, b| {
        let (p, r) = (a / m, a % m);
        let (q, s) = (b / m, b % m);
        phys.as_slice()[((p * m + q) * m + r) * m + s].re
    });
    drop(phys);
    let eigen = traced(
        ctx,
        "(f) dense symmetric eigenproblem of the m^2 x m^2 pair matrix",
        || nalgebra::SymmetricEigen::new(pair),
    );
    println!(
        "[stage] {label}: pair matrix eigenvalues: {} above 1e-10 of {}",
        eigen.eigenvalues.iter().filter(|v| v.abs() > 1e-10).count(),
        m * m
    );
    drop(eigen);
    // The whole `relaxed_densities` of an MP2 active space, then the explicit derivative.
    let model = Arc::new(state.active_model(base, WATER_SPEC).unwrap());
    let problem = model
        .problem(ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let prepared = problem.prepare_state(&[], &[], true).unwrap();
    let psi = prepared.complex128().unwrap();
    let basis = problem.register("FF-0 stages").unwrap();
    let rdm = properties::spatial_rdms(ctx, &problem.encoding, basis, psi).unwrap();
    let one: Vec<f64> = rdm.one.as_slice().iter().map(|v| v.re).collect();
    let two: Vec<f64> = rdm.two.as_slice().iter().map(|v| v.re).collect();
    let relaxed = traced(ctx, "relaxed_densities (the whole)", || {
        variational_gradient::relaxed_densities(base, &state, &model, &one, &two).unwrap()
    });
    // The first call's reservation and memory are the figures of record; the time of a loaded
    // machine is noisy, so two more calls give its scatter.
    let repeats: Vec<String> = (0..2)
        .map(|_| {
            let started = Instant::now();
            variational_gradient::relaxed_densities(base, &state, &model, &one, &two).unwrap();
            format!("{:.3}", started.elapsed().as_secs_f64())
        })
        .collect();
    println!(
        "[stage] {label}: relaxed_densities repeat times {} s, load {}",
        repeats.join(" "),
        load()
    );
    println!(
        "[stage] {label}: relaxed_densities: stationarity {:.2e}, CPHF residual {:.2e}, energy {:.10}",
        relaxed.stationarity, relaxed.cphf_residual, relaxed.energy
    );
    let force = traced(
        ctx,
        "fixed_density_gradient (the explicit derivative)",
        || base.fixed_density_gradient(&relaxed.densities).unwrap(),
    );
    println!(
        "[stage] {label}: explicit derivative norm {:.3e}",
        force
            .total
            .as_slice()
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt()
    );
    let repeats: Vec<String> = (0..2)
        .map(|_| {
            let started = Instant::now();
            base.fixed_density_gradient(&relaxed.densities).unwrap();
            format!("{:.3}", started.elapsed().as_secs_f64())
        })
        .collect();
    println!(
        "[stage] {label}: fixed_density_gradient repeat times {} s, load {}",
        repeats.join(" "),
        load()
    );
    drop(relaxed);
    traced(
        ctx,
        "response::gradient (the whole force, no ansatz)",
        || {
            response::gradient(
                base,
                &state,
                &model,
                &problem,
                psi,
                &response::Options::default(),
            )
            .unwrap()
        },
    );
}

#[test]
#[ignore = "measurement: 9 s, prints the figures recorded in MG_ZA_LOG.md (2026-11-22); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture relaxed_densities_stages_on_water_at_m23"]
fn relaxed_densities_stages_on_water_at_m23() {
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (base, particles) = water_dzp_shape(&ctx);
        assert_eq!(base.m(), 23);
        stage_report("water dzp shape", &base, particles);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 12 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture relaxed_densities_stages_on_water_at_m27"]
fn relaxed_densities_stages_on_water_at_m27() {
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (base, particles) = water_gate_fixture(&ctx);
        assert_eq!(base.m(), 27);
        stage_report("water gate fixture", &base, particles);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// Larger bases than the gate's, to see the `m^4` and `m^6` terms against the process memory:
/// `m = 36` (oxygen and hydrogen `3s 3p`, 12 each) and `m = 54` (`2s 2p 2d`, 18 each). The
/// exponents are analytic radial shapes; the cost does not depend on the chemistry.
fn water_larger(ctx: &Context, m: usize) -> (MolecularIntegrals, [usize; 2]) {
    let shells: Vec<(usize, f64)> = match m {
        36 => vec![(0, 1.0), (0, 1.5), (0, 2.2), (1, 1.0), (1, 1.5), (1, 2.2)],
        54 => vec![(0, 1.1), (0, 1.8), (1, 1.1), (1, 1.8), (2, 1.1), (2, 1.8)],
        _ => panic!("no such basis"),
    };
    water_with_shells(ctx, &shells, &shells)
}

#[test]
#[ignore = "slow: 40 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture relaxed_densities_stages_on_water_at_m36"]
fn relaxed_densities_stages_on_water_at_m36() {
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (base, particles) = water_larger(&ctx, 36);
        assert_eq!(base.m(), 36);
        stage_report("water 3s3p", &base, particles);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 184 s (measured 2026-11-22, load 7-30); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture relaxed_densities_stages_on_water_at_m54"]
fn relaxed_densities_stages_on_water_at_m54() {
    let ctx = Context::new(Some(3), 1536 << 20).unwrap();
    {
        let (base, particles) = water_larger(&ctx, 54);
        assert_eq!(base.m(), 54);
        stage_report("water 2s2p2d", &base, particles);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// G-F3a (FF-3a, `FACTORIZED_FORCES_PLAN.md` section 4): the explicit derivative of the
/// fixed-pivot Cholesky model through the Nystrom effective density `Gamma_eff` (and the Lowdin
/// frame term of the pivot functions), against the fixed-pivot central difference, at a Cholesky
/// tolerance loose enough that the exact-Coulomb derivative of the force path misses it. The force
/// is that of `variational_gradient::relaxed_densities` (the response of the Cholesky model, as it
/// always was) with `MolecularIntegrals::form_pair_action` and `pair_action_gradient` replacing the
/// exact grid Hartree term of the forms. Cartesian directions: the state is stationary (a
/// determinant or a converged ADAPT state), so no Lagrangian term enters.
fn effective_density_row(
    label: &str,
    base: &MolecularIntegrals,
    particles: [usize; 2],
    spec: &str,
    adapt: bool,
) -> (f64, f64, f64) {
    let ctx = &base.context;
    let state = scf(base, particles).unwrap();
    let model = Arc::new(state.active_model(base, spec).unwrap());
    let problem = model
        .problem(ctx, "jordan_wigner", true, false, true)
        .unwrap();
    let solved = adapt.then(|| {
        problem
            .solve(
                &SolveOptions {
                    adapt: true,
                    ..Default::default()
                },
                None,
            )
            .unwrap()
    });
    let (indices, theta): (Vec<usize>, Vec<f64>) = solved.map_or((vec![], vec![]), |s| {
        (s.indices, s.parameters.iter().copied().collect())
    });
    let prepared = problem.prepare_state(&indices, &theta, true).unwrap();
    let psi = prepared.complex128().unwrap();
    let basis = problem.register("FF-3a effective density").unwrap();
    let rdm = properties::spatial_rdms(ctx, &problem.encoding, basis, psi).unwrap();
    let m = rdm.m;
    // The Hermitian parts, as `response::gradient` takes them.
    let one: Vec<f64> = (0..m * m)
        .map(|k| 0.5 * (rdm.one.as_slice()[k] + rdm.one.as_slice()[(k % m) * m + k / m].conj()).re)
        .collect();
    let two: Vec<f64> = (0..m.pow(4))
        .map(|k| {
            let (p, q, r, s) = (k / (m * m * m), (k / (m * m)) % m, (k / m) % m, k % m);
            0.5 * (rdm.two.as_slice()[k] + rdm.two.as_slice()[((r * m + s) * m + p) * m + q].conj())
                .re
        })
        .collect();
    let mut relaxed =
        variational_gradient::relaxed_densities(base, &state, &model, &one, &two).unwrap();
    let today = base.fixed_density_gradient(&relaxed.densities).unwrap();
    let (extra, frame) = {
        let action = base.form_pair_action(&relaxed.densities).unwrap();
        base.pair_action_gradient(&action).unwrap()
    };
    relaxed.densities.weighted -= (&frame + frame.transpose()) * 0.5;
    let consistent = base.fixed_density_gradient(&relaxed.densities).unwrap();
    let ansatz = Ansatz {
        indices: &indices,
        parameters: &theta,
        product_form: true,
    };
    let reference = oracle::gradient(
        base,
        &state,
        &model,
        &problem,
        psi,
        &oracle::Options {
            active_spec: Some(spec),
            ansatz: adapt.then_some(ansatz),
            ..Default::default()
        },
    )
    .unwrap();
    let worst = |values: &[f64]| {
        values
            .iter()
            .zip(reference.gradient.as_slice())
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max)
            * TO_EV_PER_ANGSTROM
    };
    let exact: Vec<f64> = today.total.as_slice().to_vec();
    let fitted: Vec<f64> = consistent
        .total
        .as_slice()
        .iter()
        .zip(&extra)
        .map(|(a, b)| a + b)
        .collect();
    let (miss_today, miss_fitted) = (worst(&exact), worst(&fitted));
    let estimate = reference.estimate.unwrap() * TO_EV_PER_ANGSTROM;
    println!(
        "[G-F3a] {label} {spec} {}: rank {:?}, F_today - oracle {miss_today:.3e} eV/A, \
         F_gamma_eff - oracle {miss_fitted:.3e} eV/A (oracle estimate {estimate:.2e} eV/A); \
         |F_gamma_eff - F_today| {:.3e} eV/A",
        if adapt { "adapt" } else { "determinant" },
        base.eri().unwrap().report().cholesky,
        exact
            .iter()
            .zip(&fitted)
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max)
            * TO_EV_PER_ANGSTROM
    );
    (miss_today, miss_fitted, estimate)
}

#[test]
#[ignore = "slow: 225 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture h4_effective_density_force_at_a_loose_cholesky_tolerance"]
fn h4_effective_density_force_at_a_loose_cholesky_tolerance() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let template = integrals(&ctx, &H4, "lda");
        let base = at_tolerance(&template, 1e-4).unwrap();
        for (spec, adapt) in [
            (r#"{"orbitals": 6}"#, false),
            (r#"{"orbitals": 6}"#, true),
            (r#"{"orbitals": 5, "method": "mp2", "frozen": [0]}"#, true),
        ] {
            let (today, fitted, estimate) = effective_density_row("H4", &base, [2, 2], spec, adapt);
            assert!(fitted < estimate.max(1e-6), "{fitted:.3e} eV/A");
            assert!(
                today > 1e-4,
                "the exact-Coulomb force must miss: {today:.3e} eV/A"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
#[ignore = "slow: 93 s (measured 2026-11-23); run: cargo test --profile release-test -p mandacaru-core --test cholesky_force_consistency -- --ignored --exact --nocapture water_effective_density_force_at_a_loose_cholesky_tolerance"]
fn water_effective_density_force_at_a_loose_cholesky_tolerance() {
    let ctx = Context::new(Some(3), 1 << 30).unwrap();
    {
        let (template, particles) = water_gate_fixture(&ctx);
        let base = at_tolerance(&template, 1e-4).unwrap();
        let (today, fitted, estimate) =
            effective_density_row("water", &base, particles, WATER_SPEC, true);
        assert!(fitted < estimate.max(1e-6), "{fitted:.3e} eV/A");
        assert!(
            today > 1e-4,
            "the exact-Coulomb force must miss: {today:.3e} eV/A"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
