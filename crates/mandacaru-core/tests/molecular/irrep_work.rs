//! The work of a molecular excited-state solve over the irreps of the transitions, counted and not
//! timed: operator applications, orbital-pair products, and the whole-grid work (lanes built, grid
//! passes, Hartree solves and exchange-correlation evaluations; `Excitations::work`), for the same
//! request with irrep blocking on (`Blocking::Auto`, whose record the test asserts is blocked, so
//! a silent fallback to the whole solve fails it) and off. The counts are printed; the roots,
//! their strengths and labels must agree between the two.
use crate::paw_forces_support::synthetic::{integrals_with, solve, Method};
use crate::point_group_support::{aligned_water, hao_molecule, CENTER};

use mandacaru_math::{storage::Precision, Context};
use mandacaru_models::realtime::Kernel;
use mandacaru_molecular::{
    excitations::excitations, excitations::excited_state, excitations::pick,
    excitations::Approximation, excitations::Blocking, excitations::Excitations,
    excitations::Request, excitations::Response, excitations::Spin, MeanField, MolecularIntegrals,
    ScfOptions,
};
use nalgebra::DMatrix;

fn options() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-12,
        max_iterations: 400,
        ..Default::default()
    }
}

/// Planar ethylene (D2h) in the xy plane, centered on the grid's mirror planes, on the grid of
/// `spacing_angstrom`.
fn ethylene(ctx: &Context, spacing_angstrom: f64) -> MolecularIntegrals {
    let (cc, hx, hy) = (0.6695, 1.2343, 0.9287);
    let at = |x: f64, y: f64| [CENTER + x, CENTER + y, CENTER];
    hao_molecule(
        ctx,
        vec![6, 6, 1, 1, 1, 1],
        vec![
            at(-cc, 0.),
            at(cc, 0.),
            at(-hx, hy),
            at(-hx, -hy),
            at(hx, hy),
            at(hx, -hy),
        ],
        spacing_angstrom,
    )
}

fn state(base: &MolecularIntegrals, functional: &str, electrons: usize) -> MeanField {
    let half = electrons / 2;
    let state = base
        .kohn_sham(functional, [half, half], false, &options())
        .unwrap();
    assert!(state.converged);
    state
}

fn request(roots: usize, approximation: Approximation, spin: Spin) -> Request {
    let mut r = Request::new(roots);
    r.approximation = approximation;
    r.spin = Some(spin);
    r.tolerance = 1e-10;
    r
}

fn counts(found: &Excitations) -> String {
    format!(
        "applications {:4} products {:12} | lanes {:3} passes {:4} poisson {:4} xc {:4}",
        found.applications,
        found.products,
        found.work.lanes,
        found.work.passes,
        found.work.poisson,
        found.work.xc
    )
}

/// The same request with blocking on (the default, which must apply the operator by irrep) and
/// off, the counts printed, the roots, strengths and labels compared. Returns `(blocked, whole)`.
fn both(
    label: &str,
    base: &MolecularIntegrals,
    state: &MeanField,
    mut request: Request,
) -> (Excitations, Excitations) {
    assert_eq!(request.irrep_blocks, Blocking::Auto);
    let blocked = excitations(base, state, &request).unwrap();
    request.irrep_blocks = Blocking::Off;
    let whole = excitations(base, state, &request).unwrap();
    println!("{label}");
    println!("    blocked {}", counts(&blocked));
    println!("    whole   {}", counts(&whole));
    println!(
        "    {} ({} irreps hold transitions: {:?}); measured leakage {:?}",
        blocked.symmetry.summary(),
        blocked.symmetry.transitions.len(),
        blocked.symmetry.transitions,
        blocked.symmetry.leakage
    );
    assert!(
        blocked.symmetry.leakage.is_some_and(|e| e < 1e-11),
        "{label}: leakage"
    );
    assert!(
        blocked.symmetry.blocked,
        "{label}: {}",
        blocked.symmetry.summary()
    );
    assert!(!whole.symmetry.blocked, "{label}");
    assert_eq!(blocked.energies.len(), whole.energies.len(), "{label}");
    let (mut worst, mut strength) = (0f64, 0f64);
    for k in 0..blocked.energies.len() {
        worst = worst.max((blocked.energies[k] - whole.energies[k]).abs());
        strength =
            strength.max((blocked.oscillator_strengths[k] - whole.oscillator_strengths[k]).abs());
        assert_eq!(
            blocked.symmetry.labels[k], whole.symmetry.labels[k],
            "{label} root {k}"
        );
    }
    println!(
        "    roots {}: energies differ by {worst:.2e} Ha, strengths by {strength:.2e}",
        blocked.energies.len()
    );
    assert!(worst < 1e-10, "{label}: energies differ by {worst:e}");
    assert!(
        strength < 1e-10,
        "{label}: strengths differ by {strength:e}"
    );
    (blocked, whole)
}

/// The rule the default rests on, fixed before the counts were seen: the operator applied by irrep
/// is no worse in any counted work (applications, pair products, lanes built, Hartree solves,
/// exchange-correlation evaluations), probes included, and strictly lower in grid passes.
fn no_more_work(label: &str, blocked: &Excitations, whole: &Excitations) {
    assert!(
        blocked.applications <= whole.applications,
        "{label}: applications"
    );
    assert!(blocked.products <= whole.products, "{label}: pair products");
    assert!(blocked.work.lanes <= whole.work.lanes, "{label}: lanes");
    assert!(
        blocked.work.poisson <= whole.work.poisson,
        "{label}: poisson"
    );
    assert!(blocked.work.xc <= whole.work.xc, "{label}: xc");
    assert!(blocked.work.passes < whole.work.passes, "{label}: passes");
}

#[test]
fn water_lda_work_by_irrep() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = aligned_water(&ctx, 0.20);
        let lda = state(&base, "lda", 10);
        // The triplets of this minimal-basis water are unstable (a negative Tamm-Dancoff root, in
        // the whole solve alike): the triplets are checked on the ethylene below.
        for (approximation, spin) in [
            (Approximation::TammDancoff, Spin::Singlet),
            (Approximation::Casida, Spin::Singlet),
        ] {
            let label = format!("water lda {} {}", approximation.name(), spin.name());
            let (blocked, whole) = both(&label, &base, &lda, request(6, approximation, spin));
            no_more_work(&label, &blocked, &whole);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A planar H4 rectangle (D2h) on the synthetic PAW-LCAO set with s and p functions: 28
/// transitions in the irreps of the subgroup, with the PAW compensation pairs in the kernel, for
/// LDA and for PBE. The all-electron HAO water and ethylene have no PBE state in the test budget
/// (their gradient-corrected SCF takes tens of seconds and lands on an inverted occupation).
#[test]
fn h4_paw_work_by_irrep() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let (a, b) = (1.1, 1.7);
        let points = [[a, b, 0.], [a, -b, 0.], [-a, b, 0.], [-a, -b, 0.]];
        for functional in ["lda", "pbe"] {
            let base = integrals_with(&ctx, &points, functional, Precision::Float64, 1, None);
            let reference = solve(&base, Method::Ks(functional), [2, 2]);
            for approximation in [Approximation::TammDancoff, Approximation::Casida] {
                let label = format!("h4 paw {functional} {} singlet", approximation.name());
                let (blocked, whole) = both(
                    &label,
                    &base,
                    &reference,
                    request(4, approximation, Spin::Singlet),
                );
                no_more_work(&label, &blocked, &whole);
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn ethylene_lda_work_by_irrep() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let base = ethylene(&ctx, 0.20);
        let lda = state(&base, "lda", 16);
        for (approximation, spin) in [
            (Approximation::TammDancoff, Spin::Singlet),
            (Approximation::Casida, Spin::Singlet),
        ] {
            // The ethylene triplet is unstable in this basis too (a negative Tamm-Dancoff root of
            // -5e-3 Ha, in the whole solve alike): the closed-shell triplet is checked on the H4.
            let label = format!("ethylene lda {} {}", approximation.name(), spin.name());
            let (blocked, whole) = both(&label, &base, &lda, request(6, approximation, spin));
            no_more_work(&label, &blocked, &whole);
        }
        // The request the Python calculator makes: few roots at the default tolerance. Counted
        // and printed, not asserted: the rule above is for the 6 roots at 1e-10.
        let mut few = Request::new(2);
        few.spin = Some(Spin::Singlet);
        both(
            "ethylene lda tda singlet, 2 roots at the default tolerance",
            &base,
            &lda,
            few,
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The roots and the counted work of the operator applied by irrep are the same on one thread and
/// on three: the passes are spread over the lanes, each serial and in a fixed order.
#[test]
fn the_packed_search_is_bit_identical_on_one_thread_and_on_three() {
    let found = |threads: usize| {
        let ctx = Context::new(Some(threads), 1 << 30).unwrap();
        let out = {
            let base = ethylene(&ctx, 0.20);
            let lda = state(&base, "lda", 16);
            let asked = request(6, Approximation::TammDancoff, Spin::Singlet);
            let found = excitations(&base, &lda, &asked).unwrap();
            assert!(found.symmetry.blocked);
            let work = found.work;
            (
                found.energies.clone(),
                found.applications,
                (work.passes, work.poisson, work.xc),
                work.lanes,
            )
        };
        assert_eq!(ctx.memory_used(), 0);
        out
    };
    let (one, three) = (found(1), found(3));
    println!("one thread {one:?}\nthree threads {three:?}");
    // Everything but the number of lanes built (one per thread that has a pass to run).
    assert_eq!((&one.0, one.1, one.2), (&three.0, three.1, three.2));
    assert_eq!((one.3, three.3), (1, 3));
}

/// A screened hybrid keeps the path it had: its operator is applied whole under `Auto`, with the
/// term that cannot be taken apart named in the record, on a molecule whose orbitals do carry the
/// irreps.
#[test]
fn a_screened_hybrid_is_applied_whole_and_says_why() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let (a, b) = (1.1, 1.7);
        let points = [[a, b, 0.], [a, -b, 0.], [-a, b, 0.], [-a, -b, 0.]];
        // The dataset is the PBE one, as for every screened-hybrid reference.
        let base = integrals_with(&ctx, &points, "pbe", Precision::Float64, 0, None);
        let state = solve(&base, Method::Ks("hse06"), [2, 2]);
        let mut asked = request(2, Approximation::TammDancoff, Spin::Singlet);
        assert_eq!(asked.irrep_blocks, Blocking::Auto);
        let found = excitations(&base, &state, &asked).unwrap();
        println!("hse06 auto: {}", found.symmetry.summary());
        assert!(found.symmetry.labeled() && !found.symmetry.blocked);
        let reason = found.symmetry.reason.as_deref().unwrap();
        assert!(reason.contains("screened-hybrid exchange"), "{reason}");
        asked.irrep_blocks = Blocking::Off;
        let whole = excitations(&base, &state, &asked).unwrap();
        assert_eq!(found.energies, whole.energies);
        assert_eq!(found.work, whole.work);
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The excited-state force and the picked root of a PAW-LCAO molecule with two or more irreps
/// (a planar H4 rectangle, D2h) are the same whether the solve applies its operator by irrep
/// (asserted, so a fallback fails) or not: the force reads the roots' vectors, which the packed
/// search returns as the whole one does.
#[test]
fn the_excited_state_force_and_pick_do_not_depend_on_the_irrep_packing() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let (a, b) = (1.1, 1.7);
        let points = [[a, b, 0.], [a, -b, 0.], [-a, b, 0.], [-a, -b, 0.]];
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let state = solve(&base, Method::Ks("lda"), [2, 2]);
        // The closed-shell triplet (a pass with no Hartree solve) and the Casida problem, solved
        // both ways; the force below is the Tamm-Dancoff singlet's (its gradient is the
        // expensive part).
        for (approximation, spin) in [
            (Approximation::TammDancoff, Spin::Triplet),
            (Approximation::Casida, Spin::Triplet),
            (Approximation::Casida, Spin::Singlet),
        ] {
            let label = format!("h4 lda {} {}", approximation.name(), spin.name());
            both(&label, &base, &state, request(3, approximation, spin));
        }
        {
            let approximation = Approximation::TammDancoff;
            let mut asked = request(3, approximation, Spin::Singlet);
            let applied = excitations(&base, &state, &asked).unwrap();
            assert!(applied.symmetry.blocked, "{}", applied.symmetry.summary());
            let on = excited_state(&base, &state, &asked, 1).unwrap();
            let picked = pick(&base, &state, &asked, 2, None).unwrap();
            asked.irrep_blocks = Blocking::Off;
            let off = excited_state(&base, &state, &asked, 1).unwrap();
            let other = pick(&base, &state, &asked, 2, None).unwrap();
            let worst = on
                .gradient
                .total
                .as_slice()
                .iter()
                .zip(off.gradient.total.as_slice())
                .map(|(x, y)| (x - y).abs())
                .fold(0f64, f64::max);
            let scale = off
                .gradient
                .total
                .as_slice()
                .iter()
                .fold(0f64, |m, v| m.max(v.abs()));
            println!(
                "h4 {}: force differs by {worst:.2e} (largest component {scale:.2e}), omega {:.12} against {:.12}, picked {:.12} against {:.12}",
                approximation.name(),
                on.excitation,
                off.excitation,
                picked.excitation,
                other.excitation
            );
            assert!(scale > 1e-4, "the force is not trivially zero");
            assert!(worst < 1e-9, "{}: {worst:e}", approximation.name());
            assert_eq!((on.root, picked.root), (off.root, other.root));
            assert!((on.excitation - off.excitation).abs() < 1e-10);
            assert!((picked.excitation - other.excitation).abs() < 1e-10);
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// The grid lanes of a response operator (a Poisson solver each) are reserved from the context
/// while the operator applies itself and live as long as the operator: an operator that is only
/// applied (the Z-vector's Hessian of a force, dropped right after its solve) gives them back when
/// it is dropped, and the search releases them when it ends. Measured on an H4 rectangle (PAW,
/// LDA): the bytes one lane pool holds, that they all return on drop, that the excitation solve
/// raises the reservation no more than a lane pool over what the SCF reached, and that the force
/// leaves nothing reserved (its reserved peak is printed).
#[test]
fn the_grid_lanes_of_an_operator_return_their_reservation_when_it_is_dropped() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    {
        let (a, b) = (1.1, 1.7);
        let points = [[a, b, 0.], [a, -b, 0.], [-a, b, 0.], [-a, -b, 0.]];
        let base = integrals_with(&ctx, &points, "lda", Precision::Float64, 0, None);
        let state = solve(&base, Method::Ks("lda"), [2, 2]);
        let asked = request(3, Approximation::TammDancoff, Spin::Singlet);
        let held = ctx.memory_used();
        // One application of the operator builds its lane pool; the bytes it holds come back with
        // the operator.
        let lane_bytes = {
            let hessian = Response::new(&base, &state, Spin::Singlet, Kernel::Adiabatic).unwrap();
            let before = ctx.memory_used();
            let block = DMatrix::from_element(hessian.dimension(), 1, 1.);
            hessian.sum(&block).unwrap();
            ctx.memory_used() - before
        };
        assert!(lane_bytes > 0, "an application builds a lane");
        assert_eq!(
            ctx.memory_used(),
            held,
            "the dropped operator kept its lanes"
        );
        let after_scf = ctx.memory_peak();
        let found = excitations(&base, &state, &asked).unwrap();
        let after_solve = ctx.memory_peak();
        assert_eq!(
            ctx.memory_used(),
            held,
            "the solve left a reservation behind"
        );
        let force = excited_state(&base, &state, &asked, 1).unwrap();
        let after_force = ctx.memory_peak();
        // The force's own result (the gradient, 3 numbers an atom) is the one thing it keeps.
        let gradient_bytes = std::mem::size_of_val(force.gradient.total.as_slice());
        assert!(gradient_bytes > 0);
        assert_eq!(
            ctx.memory_used(),
            held + gradient_bytes,
            "the force left a reservation behind"
        );
        println!(
            "one lane pool {lane_bytes} bytes; reserved peak: SCF and one application \
             {after_scf}, excitation solve {after_solve}, force {after_force} bytes; lanes built \
             by the solve {}",
            found.work.lanes
        );
        assert_eq!(found.work.lanes, 1);
        assert!(
            after_solve <= after_scf + lane_bytes,
            "the solve held more than one lane pool"
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
