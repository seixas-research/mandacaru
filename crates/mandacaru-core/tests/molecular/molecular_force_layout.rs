//! The analytic force of a PAW-LCAO molecule does not depend on how many workers run it: the
//! force of a converged determinant (the short-range sphere, the projections, the compensation
//! charges, the grid contractions) and the fixed-density gradient of a two-body density written
//! as several Coulomb forms (the form loop of the variational force) and the pivot loop of a
//! truncated double-factorized model's pair-side contraction give the same bits at one,
//! two and four threads, and under a budget that cuts the lanes: the same bits again, or `Budget`
//! by name, never another number. Every sum is over units the problem fixes and is added in a
//! fixed order, so the comparison is exact (`to_bits`).
//!
//! A comparison of serial runs would pass for one of parallel runs, so the form loop is shown to
//! have run on more than one lane: the lanes are what the loop reserves its memory for, so with a
//! large hold under the budget (which lifts the call's peak above every earlier one) the peak
//! that all the forms reach beyond what one form reaches is zero on one lane and positive on
//! several. The same figures give the budget levels of the cut test, so that a level is served by
//! fewer lanes than the roomy run used, not by chance.
use crate::paw_forces_support::synthetic::{integrals, solve, Method};

use mandacaru_math::{Context, Error, C64};
use mandacaru_molecular::cholesky_force::forms_pair_action;
use mandacaru_molecular::forces::Gradient;
use mandacaru_molecular::paw_forces::PreparedFixedDensity;
use mandacaru_molecular::variational_gradient::{
    extended_rdms, two_body_forms, FixedDensities, Form,
};
use mandacaru_molecular::{MeanField, MolecularIntegrals};
use nalgebra::DMatrix;

/// Atoms of the zigzag hydrogen chain: two doubly occupied orbitals, a determinant of several
/// Coulomb forms.
const ATOMS: usize = 4;

/// The bytes a test holds under the budget while it reads a call's peak: more than every peak
/// before the call, so the peak after it is the hold and what the call reserved above it.
const HOLD: usize = 256 << 20;

type Bits = Vec<(String, Vec<u64>)>;

/// A zigzag chain of the synthetic PAW-LCAO hydrogen of the force tests (four functions each).
fn chain(ctx: &Context, functional: &str) -> MolecularIntegrals {
    let positions: Vec<[f64; 3]> = (0..ATOMS)
        .map(|i| {
            [
                0.25 * (i % 2) as f64,
                0.,
                -0.85 * (ATOMS - 1) as f64 + 1.7 * i as f64,
            ]
        })
        .collect();
    integrals(ctx, &positions, functional)
}

/// The bits of every term of a gradient and of its total, named.
fn bits(label: &str, gradient: &Gradient) -> Bits {
    let pack = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut items = vec![(format!("{label} total"), pack(gradient.total.as_slice()))];
    for (name, values) in &gradient.terms {
        items.push((format!("{label} {name}"), pack(values.as_slice())));
    }
    items
}

/// The densities of the converged restricted determinant as fixed densities: its occupied
/// orbitals as the frame, `one` and `weighted` the density and energy-weighted density, `two`
/// the Coulomb forms of its two-body density (the first `forms` of them when given).
fn determinant_densities(
    base: &MolecularIntegrals,
    state: &MeanField,
    forms: Option<usize>,
) -> FixedDensities {
    let occupied = ATOMS / 2;
    let model = state.model_orbitals.map(|v: C64| {
        assert!(v.im.abs() < 1e-12);
        v.re
    });
    let all = &base.lowdin * model;
    let frame = all.columns(0, occupied).into_owned();
    let (one, two) = extended_rdms(occupied, &[], &[]).unwrap();
    let p = &frame * DMatrix::from_row_slice(occupied, occupied, &one) * frame.transpose();
    let mut w = DMatrix::zeros(base.m(), base.m());
    for i in 0..occupied {
        let column = frame.column(i);
        w += column * column.transpose() * (2. * state.energies[0][i]);
    }
    let mut two = two_body_forms(&two, occupied).unwrap();
    if let Some(forms) = forms {
        two.truncate(forms);
    }
    FixedDensities {
        one: p,
        weighted: w,
        frame,
        two,
        cluster_frame: None,
    }
}

/// A converged molecule on a context of `threads`, its fixed densities (every form, and the first
/// only) and the prepared model, warmed by one call so that the tables a first call builds do
/// not count in what a later call reaches.
struct Molecule {
    ctx: Context,
    base: MolecularIntegrals,
    state: MeanField,
    every: FixedDensities,
    first: FixedDensities,
    prepared: PreparedFixedDensity,
}

impl Molecule {
    fn new(threads: usize) -> Self {
        let ctx = Context::new(Some(threads), 1 << 30).unwrap();
        let base = chain(&ctx, "lda");
        let state = solve(&base, Method::Hf("rhf"), [ATOMS / 2, ATOMS / 2]);
        let every = determinant_densities(&base, &state, None);
        assert!(
            every.two.len() > 1,
            "the form loop needs more than one form, it has {}",
            every.two.len()
        );
        let first = determinant_densities(&base, &state, Some(1));
        let prepared = base.prepare_fixed_density().unwrap();
        base.fixed_density_gradient_prepared(&prepared, &first)
            .unwrap();
        Self {
            ctx,
            base,
            state,
            every,
            first,
            prepared,
        }
    }

    /// The fixed-density gradient of `densities`, as bits.
    fn fixed(&self, densities: &FixedDensities) -> Result<Bits, Error> {
        let gradient = self
            .base
            .fixed_density_gradient_prepared(&self.prepared, densities)?;
        Ok(bits("fixed", &gradient))
    }

    /// The force of the determinant, as bits.
    fn determinant(&self) -> Bits {
        bits("determinant", &self.base.gradient(&self.state).unwrap())
    }

    /// Runs `call` with [`HOLD`] bytes held under the budget and returns its result and the bytes
    /// the call reached above the hold.
    fn reach<T>(&self, call: impl FnOnce() -> T) -> (T, usize) {
        let start = self.ctx.memory_used();
        let hold = self.ctx.reserve(HOLD).unwrap();
        let held = self.ctx.memory_used();
        assert!(
            self.ctx.memory_peak() <= held + HOLD / 2,
            "an earlier peak ({} bytes) is not far below the hold ({held} bytes)",
            self.ctx.memory_peak()
        );
        let result = call();
        let reached = self.ctx.memory_peak() - held;
        drop(hold);
        assert_eq!(self.ctx.memory_used(), start, "the call leaks its budget");
        (result, reached)
    }

    /// The fixed-density gradient of `densities` with only `free` bytes of the budget left.
    fn cut(&self, densities: &FixedDensities, free: usize) -> Result<Bits, Error> {
        let _hold = self
            .ctx
            .reserve(self.ctx.memory_limit() - self.ctx.memory_used() - free)?;
        self.fixed(densities)
    }
}

/// A digest of every compared bit (FNV-1a), printed so that two builds of the library can be
/// compared by their output lines: equal digests are equal bits.
fn digest(items: &[(String, Vec<u64>)]) -> u64 {
    items.iter().flat_map(|(_, values)| values.iter()).fold(
        0xcbf2_9ce4_8422_2325u64,
        |hash, value| {
            value.to_le_bytes().iter().fold(hash, |h, byte| {
                (h ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            })
        },
    )
}

fn require_same(label: &str, reference: &[(String, Vec<u64>)], items: &[(String, Vec<u64>)]) {
    assert_eq!(
        reference.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        items.iter().map(|(name, _)| name).collect::<Vec<_>>(),
        "{label}: a different set of terms"
    );
    for ((name, a), (_, b)) in reference.iter().zip(items) {
        let apart: Vec<usize> = (0..a.len().min(b.len()))
            .filter(|&k| a[k] != b[k])
            .collect();
        assert!(
            a.len() == b.len() && apart.is_empty(),
            "{label}: {name} differs in {} of {} numbers (first at {:?})",
            apart.len(),
            a.len(),
            apart.first()
        );
    }
}

#[test]
fn the_force_and_the_form_loop_of_a_paw_molecule_are_bitwise_the_same_at_every_thread_count() {
    let mut reference: Option<Bits> = None;
    // What all the forms reach beyond what one form reaches, per thread count: the loop's memory
    // follows its lanes, so it is zero on one lane (a form at a time, whatever their number).
    let mut beyond = Vec::new();
    // One thread and four: the widths that bracket the comparison (a middle width is not run).
    for threads in [1, 4] {
        let molecule = Molecule::new(threads);
        let mut items = molecule.determinant();
        assert!(
            molecule.ctx.memory_peak() < HOLD,
            "the setup peaks at {} bytes, above the hold",
            molecule.ctx.memory_peak()
        );
        let (_, one) = molecule.reach(|| molecule.fixed(&molecule.first).unwrap());
        let (fixed, every) = molecule.reach(|| molecule.fixed(&molecule.every).unwrap());
        items.extend(fixed);
        println!(
            "{threads} threads: {} parallel regions, {} terms, digest {:016x}; the form loop \
             reaches {one} bytes with one form and {every} with all of them",
            molecule.ctx.workers_total(),
            items.len(),
            digest(&items)
        );
        beyond.push(every.saturating_sub(one));
        match &reference {
            None => reference = Some(items),
            Some(first) => require_same(&format!("{threads} threads"), first, &items),
        }
    }
    assert_eq!(beyond[0], 0, "one thread has one lane: {beyond:?}");
    assert!(
        beyond[1] > beyond[0],
        "the form loop never ran on more than one lane: {beyond:?}"
    );
}

#[test]
fn a_paw_force_under_a_cut_budget_gives_the_same_bits_or_raises_budget() {
    // What the loop needs on one thread (one lane) and on four (four lanes), from the peak.
    let serial = Molecule::new(1);
    assert!(
        serial.ctx.memory_peak() < HOLD,
        "the setup peaks above the hold"
    );
    let (reference, one_lane) = serial.reach(|| serial.fixed(&serial.every).unwrap());
    let parallel = Molecule::new(4);
    assert!(
        parallel.ctx.memory_peak() < HOLD,
        "the setup peaks above the hold"
    );
    let (items, four_lanes) = parallel.reach(|| parallel.fixed(&parallel.every).unwrap());
    require_same("four threads, roomy", &reference, &items);
    println!("a call reaches {one_lane} bytes on one lane and {four_lanes} on four");
    assert!(
        four_lanes > one_lane,
        "the four-thread loop needs no more memory than one lane ({four_lanes} and {one_lane})"
    );
    // At four threads, with the budget at what one lane needs (and a mebibyte for the transform
    // scratch of the four workers the whole-width solver has, which the one-thread figure does
    // not hold): the lanes are cut to fit (the loop cannot hold four, which need more), the
    // solver is the one that runs on the whole width, and the bits are the roomy ones. Half of
    // it, 8 MiB and 2 MiB refuse by name, each printing the request that failed. The levels
    // between are served or refused, never another number.
    let levels = [
        ("four lanes", four_lanes),
        ("between", (one_lane + four_lanes) / 2),
        ("one lane", one_lane + (1 << 20)),
        ("half of one lane", one_lane / 2),
        ("8 MiB", 8 << 20),
        ("2 MiB", 2 << 20),
    ];
    let mut served = Vec::new();
    for (name, free) in levels {
        let start = parallel.ctx.memory_used();
        match parallel.cut(&parallel.every, free) {
            Ok(items) => {
                require_same(&format!("{name}, {free} bytes left"), &reference, &items);
                println!("{name}: {free} bytes left: served");
                served.push(name);
            }
            Err(Error::Budget {
                requested,
                available,
            }) => println!(
                "{name}: {free} bytes left: Budget (requested {requested}, available {available})"
            ),
            Err(other) => panic!("{name}, {free} bytes left: {other}"),
        }
        assert_eq!(parallel.ctx.memory_used(), start, "{name}: a leaked budget");
    }
    assert!(served.contains(&"four lanes"), "the roomy level is served");
    assert!(
        served.contains(&"one lane"),
        "the level of one lane is served at four threads, with the cut lanes: {served:?}"
    );
    for refused in ["half of one lane", "8 MiB", "2 MiB"] {
        assert!(
            !served.contains(&refused),
            "{refused}, below what one lane needs, was served: {served:?}"
        );
    }
}

/// The pair-side contraction of a truncated double-factorized model's differential with the grid
/// (`pair_action_gradient`: one Poisson solve per Cholesky pivot, then the pivot loop's sums),
/// here for the Coulomb forms of the chain's determinant, which also exercise the removal of
/// their exact Hartree action. Converged on a context of `threads` and warmed by one call.
struct Pivots {
    ctx: Context,
    base: MolecularIntegrals,
    canonical: DMatrix<f64>,
    frame: DMatrix<f64>,
    forms: Vec<Form>,
}

impl Pivots {
    fn new(threads: usize) -> Self {
        let ctx = Context::new(Some(threads), 1 << 30).unwrap();
        let base = chain(&ctx, "lda");
        let state = solve(&base, Method::Hf("rhf"), [ATOMS / 2, ATOMS / 2]);
        let densities = determinant_densities(&base, &state, None);
        let model = state.model_orbitals.map(|v: C64| v.re);
        let pivots = Self {
            ctx,
            base,
            canonical: model.columns(0, ATOMS / 2).into_owned(),
            frame: densities.frame,
            forms: densities.two,
        };
        assert!(
            pivots.ctx.memory_peak() < HOLD,
            "the setup peaks at {} bytes, above the hold",
            pivots.ctx.memory_peak()
        );
        pivots.run().unwrap();
        pivots
    }

    /// The contraction, as bits: the gradient and the matrix of the Lowdin-frame term.
    fn run(&self) -> Result<Bits, Error> {
        let eri = self.base.eri()?;
        let action = forms_pair_action(&eri, &self.canonical, self.frame.clone(), &self.forms)?;
        let (gradient, frame) = self.base.pair_action_gradient(&action)?;
        let pack = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        Ok(vec![
            ("pair action gradient".to_string(), pack(&gradient)),
            ("pair action frame term".to_string(), pack(frame.as_slice())),
        ])
    }

    /// Runs `call` with [`HOLD`] bytes held under the budget and returns its result and the bytes
    /// the call reached above the hold.
    fn reach<T>(&self, call: impl FnOnce() -> T) -> (T, usize) {
        let start = self.ctx.memory_used();
        let hold = self.ctx.reserve(HOLD).unwrap();
        let held = self.ctx.memory_used();
        assert!(
            self.ctx.memory_peak() <= held + HOLD / 2,
            "an earlier peak ({} bytes) is not far below the hold ({held} bytes)",
            self.ctx.memory_peak()
        );
        let result = call();
        let reached = self.ctx.memory_peak() - held;
        drop(hold);
        assert_eq!(self.ctx.memory_used(), start, "the call leaks its budget");
        (result, reached)
    }

    /// The contraction with only `free` bytes of the budget left.
    fn cut(&self, free: usize) -> Result<Bits, Error> {
        let _hold = self
            .ctx
            .reserve(self.ctx.memory_limit() - self.ctx.memory_used() - free)?;
        self.run()
    }

    /// The least budget that serves the contraction, found from its own refusals: starting from
    /// nothing, the budget is raised by the shortfall each `Budget` error reports, until the call
    /// is served. With so little room the pivot loop runs on one lane. Returns that budget, the
    /// result and the lanes the serving call started.
    fn least(&self) -> (usize, Bits, usize) {
        let mut free = 0;
        for _ in 0..100 {
            let since = self.ctx.workers_total();
            match self.cut(free) {
                Ok(items) => return (free, items, self.ctx.workers_total() - since),
                Err(Error::Budget {
                    requested,
                    available,
                }) => free += requested - available,
                Err(other) => panic!("{free} bytes left: {other}"),
            }
        }
        panic!("no budget below {free} bytes serves the contraction");
    }
}

#[test]
fn the_pivot_loop_of_the_pair_action_is_bitwise_the_same_at_every_thread_count() {
    let mut reference: Option<Bits> = None;
    for threads in [1, 4] {
        let pivots = Pivots::new(threads);
        // Every lane a region starts counts once, and a single lane runs on the calling thread
        // and counts none. The pivots of the roomy run are on lanes with one-worker solvers,
        // which open no region of their own; with the least budget the loop has one lane, which
        // keeps the solver of the whole width, and each of its solves opens a region of the
        // workers. A loop that never ran on lanes would start the same count in both runs.
        let since = pivots.ctx.workers_total();
        let items = pivots.run().unwrap();
        let roomy = pivots.ctx.workers_total() - since;
        let (free, single, one_lane) = pivots.least();
        println!(
            "{threads} threads: {} terms, digest {:016x}; the roomy call starts {roomy} lanes, \
             the call served by {free} bytes starts {one_lane}",
            items.len(),
            digest(&items)
        );
        require_same(&format!("{threads} threads, least budget"), &items, &single);
        if threads == 1 {
            assert_eq!((roomy, one_lane), (0, 0), "one thread starts no lane");
        } else {
            assert!(
                roomy < one_lane,
                "{threads} threads: the pivots did not run on lanes ({roomy} against {one_lane})"
            );
        }
        match &reference {
            None => reference = Some(items),
            Some(first) => require_same(&format!("{threads} threads"), first, &items),
        }
    }
}

#[test]
fn the_pair_action_under_a_cut_budget_gives_the_same_bits_or_raises_budget() {
    let reference = Pivots::new(1).run().unwrap();
    let parallel = Pivots::new(4);
    let started = |pivots: &Pivots, since: usize| pivots.ctx.workers_total() - since;
    let since = parallel.ctx.workers_total();
    let (items, four_lanes) = parallel.reach(|| parallel.run().unwrap());
    let roomy = started(&parallel, since);
    require_same("four threads, roomy", &reference, &items);
    // The budget that one lane needs is the least that serves the call at four threads, from the
    // call's own refusals, solver of the whole width included.
    let (one_lane, _, _) = parallel.least();
    println!(
        "a call reaches {four_lanes} bytes roomy and is served by {one_lane}; the roomy run \
         starts {roomy} lanes; digest {:016x}",
        digest(&reference)
    );
    assert!(roomy > 0, "the roomy run started no lane");
    // At four threads with the budget cut: the lanes of the pivot loop are cut to fit, down to
    // one, and the bits are the roomy ones, or the call is refused by name. Half of what one lane
    // needs cannot be served. The roomy pivots run on lanes with one-worker solvers, which open
    // no region of their own; the single lane keeps the solver that runs on the whole width, and
    // each of its solves opens a region of four workers. So the level of one lane starts more
    // lanes than the roomy run (about four a pivot), which is how the cut shows: a loop that
    // ignored the budget would start the roomy count.
    let levels = [
        ("four lanes", four_lanes),
        ("between", (one_lane + four_lanes) / 2),
        ("one lane", one_lane),
        ("half of one lane", one_lane / 2),
    ];
    let mut served = Vec::new();
    for (name, free) in levels {
        let start = parallel.ctx.memory_used();
        let since = parallel.ctx.workers_total();
        match parallel.cut(free) {
            Ok(items) => {
                require_same(&format!("{name}, {free} bytes left"), &reference, &items);
                let lanes = started(&parallel, since);
                println!("{name}: {free} bytes left: served, {lanes} lanes started of {roomy}");
                served.push((name, lanes));
            }
            Err(Error::Budget {
                requested,
                available,
            }) => println!(
                "{name}: {free} bytes left: Budget (requested {requested}, available {available})"
            ),
            Err(other) => panic!("{name}, {free} bytes left: {other}"),
        }
        assert_eq!(parallel.ctx.memory_used(), start, "{name}: a leaked budget");
    }
    assert!(
        served.iter().any(|(name, _)| *name == "four lanes"),
        "the roomy level is served"
    );
    assert!(
        served
            .iter()
            .any(|(name, lanes)| *name == "one lane" && *lanes > 2 * roomy),
        "the level of one lane is served by the single lane of whole-width solves, which starts \
         far more regions than the roomy run's {roomy}: {served:?}"
    );
    assert!(
        !served.iter().any(|(name, _)| *name == "half of one lane"),
        "half of what one lane needs was served: {served:?}"
    );
}
