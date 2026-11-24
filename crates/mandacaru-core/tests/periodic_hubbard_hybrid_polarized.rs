//! The analytic force and stress of a spin-polarized or antiferromagnetic crystal on a screened
//! hybrid with DFT+U, `E = E_HSE06[D] + E_U[n(D)]`, with two spin channels. Every crystal is
//! built by the Rust setup (`pbe-sr`, SZ basis, raw projectors, HSE06) with a Ni 3d shell, the
//! whole mesh listed point by point, the filter cutoff and the ion width pinned by the undisplaced,
//! unstrained cell; each shell is seeded with explicit per-channel occupations, so the sweep of
//! integer starts never runs. Only differences and derivatives are asserted.
//!
//! * the force of every gated component against the central difference of the reconverged free
//!   energy (`h = 1e-3` Bohr) at `FORCE_GATE`, with the control that the force without the +U term
//!   of the projector operator misses by more than 100 gates, and that the +U term is a signal;
//! * the nine entries `dF/d eps_ab` of the stress against the reconverged strain difference
//!   (`h = 5e-4`) at `STRESS_GATE`, with the same control;
//! * `U = 0` is the plain polarized HSE06 in the energy, the levels, every force term and the nine
//!   stress entries, to the last bit, for both forms;
//! * a saved and reloaded polarized crystal gives the in-memory energy, levels, force and stress
//!   to the bit, through the snapshot route;
//! * the antiferromagnet is the antiferromagnetic state: the two Ni moments of the d shell are
//!   opposite and large at the reference and at every displaced and strained SCF of the
//!   differences, so a flip of the state cannot corrupt a difference unseen.
//!
//! Needs `MANDACARU_PAW_PATH`. Each slow test is run alone: `MANDACARU_PAW_PATH=... cargo test
//! --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_polarized --
//! --ignored --exact NAME`.
mod periodic_reduced_mesh_support;

use mandacaru_core::{
    models::hubbard::Form,
    periodic::{
        gradient::Frozen,
        response::{self, forces, forces_damaged, stress_all_entries, stress_damaged},
        setup::provider::{Fields, SetupDerivatives},
        solver::Options,
        Crystal, PeriodicResult,
    },
    units::ANGSTROM_TO_BOHR as ANGSTROM,
    Context, Result,
};
use nalgebra::{Matrix3, Vector3};
use periodic_reduced_mesh_support::{
    build, context, require_order, shell_moments, Cell, Order, Points, HARTREE_EV,
};

/// The pass/fail number of the force gate, Ha/Bohr (the hybrid crystal's).
const FORCE_GATE: f64 = 1e-6;
/// The pass/fail number of the stress gate, Ha, on every `dF/d eps_ab` (the hybrid crystal's).
const STRESS_GATE: f64 = 2e-5;
/// The stress gate of the metal, Ha: its +U stress term is 6e-4 Ha (a small moment, a nearly full
/// d shell), so the 2e-5 of the insulators would let the removed term bite only 30 gates.
const METAL_STRESS_GATE: f64 = 2e-6;
/// A control must miss by this many gates.
const BITE: f64 = 100.;
/// The displacement of the central differences of the force, Bohr.
const STEP: f64 = 1e-3;
/// The strain of the central differences of the stress.
const STRAIN: f64 = 5e-4;
/// A force component whose central-difference miss exceeds this (Ha/Bohr) is differenced again at
/// half the step.
const FORCE_SUSPECT: f64 = 3e-7;
/// The miss at half the step must be under this fraction of the miss at the step (`h^2` gives 1/4).
const SCALING: f64 = 0.4;
/// How far a shell moment of a displaced or strained state may drift from the reference's.
const MOMENT_DRIFT: f64 = 0.2;

type Tensor = [[f64; 3]; 3];
type Damage = Box<dyn Fn(&SetupDerivatives<'_>, &mut Frozen<Fields>) -> Result<()>>;

/// 0.1 eV Fermi-Dirac width (the +U gates'), the exchange operator stopping within 1e-11 Ha.
fn options() -> Options {
    Options {
        width: 0.1 / HARTREE_EV,
        tolerance: 1e-11,
        density_tolerance: 1e-9,
        max_iterations: 400,
        ..Default::default()
    }
}

/// The options of the type-II antiferromagnet: its strained SCFs stop at a noise floor that moves
/// with the strain (density residual 1.6e-9 at one strain, 4.4e-8 at another, exchange residual
/// 1.1e-10 and 4e-9; 400 iterations, nothing left to gain), above the 1e-9 and 1e-11 of `options`.
/// The energy and exchange threshold is 1e-8 Ha and the density one 1e-6: the first-order error
/// they leave in a stress entry is about 1e-6 Ha, twenty times inside the 2e-5 Ha gate.
fn loose_options() -> Options {
    Options {
        tolerance: 1e-8,
        density_tolerance: 1e-6,
        ..options()
    }
}

/// NiO in the rocksalt primitive cell (2 atoms, 4.17 A) with the moment on Ni: ferromagnetic.
/// The atoms are displaced, so every force component and every strain entry is a signal; the
/// 2 x 2 x 2 Gamma-centered mesh is listed whole (eight points).
fn ferromagnetic_nickel_oxide() -> Cell {
    let h = 4.17 * ANGSTROM / 2.;
    let mut cell = Cell {
        library: "pbe-sr",
        functional: "hse06",
        symbols: vec!["Ni", "O"],
        lattice: Matrix3::from_columns(&[
            Vector3::new(0., h, h),
            Vector3::new(h, 0., h),
            Vector3::new(h, h, 0.),
        ]),
        grid: [10; 3],
        fractional: vec![[0.; 3], [0.5; 3]],
        spinor: false,
        spin: true,
        moments: Some(vec![2., 0.]),
        charge: None,
        hubbard_u: Some((
            r#"{"Ni": {"l": "d", "U": 6.0, "J": 0.0}}"#,
            vec![[1.0, 0.6]],
        )),
        mesh: ([2, 2, 2], true),
    };
    cell.move_atom(0, Vector3::new(0.08, -0.05, 0.10));
    cell.move_atom(1, Vector3::new(-0.06, 0.07, 0.04));
    cell
}

/// NiO in the four-atom rhombohedral cell of the type-II antiferromagnet (two Ni on alternate
/// (111) layers with opposite moments, two O), Gamma only, atoms on their sites. The forces are
/// zero by symmetry; a displaced cell does not converge (see the test).
fn antiferromagnetic_nickel_oxide() -> Cell {
    let a = 4.17 * ANGSTROM;
    let vectors = [[2., 1., 1.], [1., 2., 1.], [1., 1., 2.]].map(|v| v.map(|x| x * a / 2.));
    let lattice = Matrix3::from_fn(|i, j| vectors[j][i]);
    let inverse = lattice.try_inverse().unwrap();
    let fractional = |cartesian: [f64; 3]| {
        let f = inverse * Vector3::from(cartesian);
        [f[0], f[1], f[2]]
    };
    let second = [0., a / 2., a / 2.];
    let oxygen = [a / 2., 0., 0.];
    let cell = Cell {
        library: "pbe-sr",
        functional: "hse06",
        symbols: vec!["Ni", "Ni", "O", "O"],
        lattice,
        grid: [14; 3],
        fractional: vec![
            fractional([0.; 3]),
            fractional(second),
            fractional(oxygen),
            fractional([
                oxygen[0] + second[0],
                oxygen[1] + second[1],
                oxygen[2] + second[2],
            ]),
        ],
        spinor: false,
        spin: true,
        moments: Some(vec![2., -2., 0., 0.]),
        charge: None,
        hubbard_u: Some((
            r#"{"Ni": {"l": "d", "U": 6.0, "J": 0.0}}"#,
            vec![[1.0, 0.6], [0.6, 1.0]],
        )),
        mesh: ([1, 1, 1], true),
    };
    cell
}

/// Ferromagnetic fcc Ni (6.65 Bohr) strained 3 % along z, so the stress has a traceless signal and
/// the point group is D4h: one atom, a 2 x 2 x 2 Gamma-centered mesh listed whole (eight points),
/// grid 10. A single atom has no force by symmetry, so only the stress is differentiated.
fn ferromagnetic_nickel() -> Cell {
    let a = 6.65 / 2.;
    let c = a * 1.03;
    Cell {
        library: "pbe-sr",
        functional: "hse06",
        symbols: vec!["Ni"],
        lattice: Matrix3::from_columns(&[
            Vector3::new(0., a, c),
            Vector3::new(a, 0., c),
            Vector3::new(a, a, 0.),
        ]),
        grid: [10; 3],
        fractional: vec![[0.; 3]],
        spinor: false,
        spin: true,
        moments: Some(vec![0.8]),
        charge: None,
        hubbard_u: Some((
            r#"{"Ni": {"l": "d", "U": 4.0, "J": 0.0}}"#,
            vec![[1.0, 0.8]],
        )),
        mesh: ([2, 2, 2], true),
    }
}

/// CuH with one d hole (`charge = 1`) in an 8 Bohr box, H tilted off the axis, Gamma only: two
/// spin channels that differ whatever the functional (the cell moment is the hole's, 1 mu_B).
fn polarized_cuh() -> Cell {
    Cell {
        library: "pbe-sr",
        functional: "hse06",
        symbols: vec!["Cu", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(8., 8., 8.)),
        grid: [16; 3],
        fractional: vec![[0., 0., 0.], [0.04, 0.04, 0.35]],
        spinor: false,
        spin: true,
        moments: Some(vec![1., 0.]),
        charge: Some(1.),
        hubbard_u: Some((
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0}}"#,
            vec![[1.0, 0.7]],
        )),
        mesh: ([1, 1, 1], true),
    }
}

/// Two CuH units in an 8 Bohr box, a Cu at the origin and one at (1/2, 1/2, 0), each H on top
/// tilted off the axis, each Cu with one d hole and the two holes of opposite spin: an
/// antiferromagnet whose sublattice translation flips the moments. The 2 x 2 x 1 Gamma-centered
/// mesh is listed whole (four points).
fn antiferromagnetic_copper_hydride() -> Cell {
    Cell {
        library: "pbe-sr",
        functional: "hse06",
        symbols: vec!["Cu", "Cu", "H", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(8., 8., 8.)),
        grid: [16; 3],
        fractional: vec![
            [0., 0., 0.],
            [0.5, 0.5, 0.],
            [0.04, 0.04, 0.35],
            [0.54, 0.54, 0.35],
        ],
        spinor: false,
        spin: true,
        moments: Some(vec![1., -1., 0., 0.]),
        charge: Some(2.),
        hubbard_u: Some((
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0}}"#,
            vec![[1.0, 0.7], [0.7, 1.0]],
        )),
        mesh: ([2, 2, 1], true),
    }
}

/// The crystal of `cell` on its whole mesh, pinned by `reference`'s lattice, and its converged
/// state in `order`.
fn solved(
    ctx: &Context,
    reference: &Matrix3<f64>,
    cell: &Cell,
    order: Order,
    options: &Options,
) -> (Crystal, PeriodicResult) {
    let c = build(ctx, reference, cell, Points::Whole);
    let r = c.solve(options).unwrap();
    if !r.converged {
        let tail: Vec<String> = r
            .history
            .iter()
            .rev()
            .take(4)
            .map(|i| {
                format!(
                    "iteration {}: delta {:?}, residual {:.2e}, moment {:.2e}, kinetic {:.2e}, \
                     exchange {:?}, magnetization {:.4}",
                    i.iteration,
                    i.delta,
                    i.residual,
                    i.moment_residual,
                    i.kinetic_residual,
                    i.exchange_residual,
                    i.magnetization
                )
            })
            .collect();
        panic!(
            "the SCF did not converge in {} iterations; the last four: {tail:#?}",
            r.history.len()
        );
    }
    require_order(&c, &r, order);
    (c, r)
}

/// The reference state of a gate and what every displaced or strained SCF of its differences must
/// keep: its magnetic order and its shell moments, so a drop into another magnetic state cannot
/// corrupt a difference unseen.
struct Reference<'a> {
    ctx: &'a Context,
    cell: &'a Cell,
    order: Order,
    options: &'a Options,
    moments: Vec<f64>,
}

impl Reference<'_> {
    /// The free energy of `altered` (the cell displaced or strained), pinned by the reference
    /// lattice.
    fn energy(&self, altered: &Cell) -> f64 {
        let (c, r) = solved(
            self.ctx,
            &self.cell.lattice,
            altered,
            self.order,
            self.options,
        );
        for (moment, reference) in shell_moments(&c, &r).iter().zip(&self.moments) {
            assert!(
                (moment - reference).abs() < MOMENT_DRIFT * reference.abs(),
                "a difference left the reference state: shell moment {moment} against {reference}"
            );
        }
        r.free_energy
    }

    /// The central difference of the free energy under the displacement of `atom` by `+-step`
    /// Bohr along `axis`, as a force.
    fn force(&self, atom: usize, axis: usize, step: f64) -> f64 {
        let energy = |delta: f64| {
            let mut moved = self.cell.clone();
            let mut by = Vector3::zeros();
            by[axis] = delta;
            moved.move_atom(atom, by);
            self.energy(&moved)
        };
        -(energy(step) - energy(-step)) / (2. * step)
    }

    /// The central difference of the free energy under the strain `eps[(a, b)] = +-STRAIN`.
    fn strain_slope(&self, (a, b): (usize, usize)) -> f64 {
        let energy = |value: f64| {
            let mut eps = Matrix3::zeros();
            eps[(a, b)] = value;
            let mut deformed = self.cell.clone();
            deformed.lattice = (Matrix3::identity() + eps) * self.cell.lattice;
            self.energy(&deformed)
        };
        (energy(STRAIN) - energy(-STRAIN)) / (2. * STRAIN)
    }
}

/// The +U operator left out of the projector operator the contraction reads: the +U force and
/// stress term removed, the bands untouched.
fn no_hubbard_term() -> Damage {
    Box::new(|_, frozen| {
        frozen.hubbard = None;
        Ok(())
    })
}

/// The gate of the force on `components` (atom, axis) of `cell` (none for a one-atom cell, whose
/// force is zero by symmetry), and of the stress on `entries`, each against the reconverged
/// difference, with the control of the removed +U term on both. A failure is collected and
/// asserted after the stress, so one miss does not throw away the other numbers.
///
/// The force oracle is the central difference at `STEP`. A component whose miss exceeds
/// `FORCE_SUSPECT` is differenced again at `STEP / 2`: the truncation of the oracle goes as `h^2`
/// (the ripple of the grid quadrature is differentiated by it), so the finer miss must be under
/// `SCALING` times the coarse one, and the Richardson value `(4 D(h/2) - D(h)) / 3` is the one
/// compared with `FORCE_GATE`.
fn gate(
    cell: Cell,
    order: Order,
    components: &[(usize, usize)],
    entries: &[(usize, usize)],
    stress_gate: f64,
    options: Options,
) {
    let ctx = context();
    let (c, r) = solved(&ctx, &cell.lattice, &cell, order, &options);
    let moments = shell_moments(&c, &r);
    println!(
        "reference: {} iterations, F = {:.10} Ha, E_U = {:.6} Ha, d moments {moments:?}",
        r.history.len(),
        r.free_energy,
        r.hubbard_energy.unwrap(),
    );
    assert!(
        r.hubbard_energy.unwrap() > 1e-3,
        "the shell must carry a signal"
    );
    let reference = Reference {
        ctx: &ctx,
        cell: &cell,
        order,
        options: &options,
        moments,
    };
    let mut failures: Vec<String> = Vec::new();
    if !components.is_empty() {
        let analytic = forces(&c, &r).unwrap();
        let mut miss = 0f64;
        let mut peak = 0f64;
        let mut oracle = Vec::new();
        for &(atom, axis) in components {
            let force = analytic[atom][axis];
            let coarse = reference.force(atom, axis, STEP);
            let coarse_miss = (force - coarse).abs();
            println!(
                "atom {atom} axis {axis}: analytic {force:+.9e}, central difference (h = {STEP:.0e}) \
                 {coarse:+.9e}, miss {coarse_miss:.2e}"
            );
            let (slope, gap) = if coarse_miss > FORCE_SUSPECT {
                let fine = reference.force(atom, axis, STEP / 2.);
                let fine_miss = (force - fine).abs();
                let richardson = (4. * fine - coarse) / 3.;
                let gap = (force - richardson).abs();
                println!(
                    "  h = {:.0e}: {fine:+.9e}, miss {fine_miss:.2e} ({:.3} of the coarse one); \
                     Richardson {richardson:+.9e}, miss {gap:.2e}",
                    STEP / 2.,
                    fine_miss / coarse_miss
                );
                if fine_miss >= SCALING * coarse_miss {
                    failures.push(format!(
                        "atom {atom} axis {axis}: the miss {coarse_miss:e} -> {fine_miss:e} does not \
                         scale as h^2"
                    ));
                }
                (richardson, gap)
            } else {
                (coarse, coarse_miss)
            };
            miss = miss.max(gap);
            peak = peak.max(slope.abs());
            oracle.push(((atom, axis), slope));
        }
        println!("worst force miss {miss:.3e} Ha/Bohr (gate {FORCE_GATE:.0e})");
        if miss >= FORCE_GATE {
            failures.push(format!("force miss {miss:e}"));
        }
        if peak <= BITE * FORCE_GATE {
            failures.push(format!("the force must be a signal: {peak:e}"));
        }
        let wrong = forces_damaged(&c, &r, &*no_hubbard_term()).unwrap();
        let bite = oracle
            .iter()
            .map(|&((atom, axis), slope)| (wrong[atom][axis] - slope).abs())
            .fold(0., f64::max)
            / FORCE_GATE;
        println!("control, the +U term out of the projector terms: force bites {bite:.2e} gates");
        if bite <= BITE {
            failures.push(format!("the +U force term bites only {bite:.1} gates"));
        }
    }

    let analytic = stress_all_entries(&c, &r).unwrap();
    let mut miss = 0f64;
    let mut oracle = Vec::new();
    for &(a, b) in entries {
        let slope = reference.strain_slope((a, b));
        let gap = (analytic.gradient[a][b] - slope).abs();
        println!(
            "dF/d eps_{a}{b}: analytic {:+.9e}, reconverged difference {slope:+.9e}, miss {gap:.2e} \
             Ha",
            analytic.gradient[a][b]
        );
        miss = miss.max(gap);
        oracle.push(((a, b), slope));
    }
    println!("worst stress miss {miss:.3e} Ha (gate {stress_gate:.0e})");
    if miss >= stress_gate {
        failures.push(format!("stress miss {miss:e}"));
    }
    let wrong: Tensor = stress_damaged(&c, &r, &*no_hubbard_term())
        .unwrap()
        .gradient;
    let bite = oracle
        .iter()
        .map(|&((a, b), slope)| (wrong[a][b] - slope).abs())
        .fold(0., f64::max)
        / stress_gate;
    println!("control, the +U term out of the projector terms: stress bites {bite:.2e} gates");
    if bite <= BITE {
        failures.push(format!("the +U stress term bites only {bite:.1} gates"));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_polarized -- --ignored --exact the_ferromagnetic_force_and_stress_follow_the_reconverged_energy_and_the_u_term_matters"]
fn the_ferromagnetic_force_and_stress_follow_the_reconverged_energy_and_the_u_term_matters() {
    // Three components over both atoms (both are displaced, so every one is a signal) and a
    // diagonal entry and two shears of the stress: 13 reconverged SCFs of eight points each.
    gate(
        ferromagnetic_nickel_oxide(),
        Order::Ferro,
        &[(0, 2), (0, 0), (1, 1)],
        &[(0, 0), (0, 1), (1, 2)],
        STRESS_GATE,
        options(),
    );
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_polarized -- --ignored --exact the_antiferromagnet_stress_follows_the_reconverged_energy_and_keeps_its_state"]
fn the_antiferromagnet_stress_follows_the_reconverged_energy_and_keeps_its_state() {
    // Three entries of the stress: a diagonal one and two shears. The atoms sit on their sites (the
    // force is zero by symmetry); with the atoms displaced by 0.03 Bohr the SCF does not converge
    // in 400 iterations (density residual stuck at 2e-3).
    gate(
        antiferromagnetic_nickel_oxide(),
        Order::Anti,
        &[],
        &[(0, 0), (0, 1), (1, 2)],
        STRESS_GATE,
        loose_options(),
    );
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_polarized -- --ignored --exact the_copper_hydride_antiferromagnet_force_and_stress_follow_the_reconverged_energy"]
fn the_copper_hydride_antiferromagnet_force_and_stress_follow_the_reconverged_energy() {
    // The H of the first unit (atom 2) in x and z, the second Cu (atom 1) in z, and three entries
    // of the stress; the two Cu carry opposite moments at every SCF of the differences.
    gate(
        antiferromagnetic_copper_hydride(),
        Order::Anti,
        &[(2, 0), (2, 2), (1, 2)],
        &[(0, 0), (0, 1), (2, 2)],
        STRESS_GATE,
        options(),
    );
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_polarized -- --ignored --exact the_ferromagnetic_metal_stress_follows_the_reconverged_energy_and_the_u_term_matters"]
fn the_ferromagnetic_metal_stress_follows_the_reconverged_energy_and_the_u_term_matters() {
    // A diagonal entry along the strained axis, one in the plane and a shear (zero by D4h).
    gate(
        ferromagnetic_nickel(),
        Order::Ferro,
        &[],
        &[(0, 0), (2, 2), (0, 1)],
        METAL_STRESS_GATE,
        options(),
    );
}

// ---- the U = 0 limit --------------------------------------------------------------------------

fn bits(forces: &[[f64; 3]]) -> Vec<u64> {
    forces.iter().flatten().map(|f| f.to_bits()).collect()
}

fn tensor_bits(t: &Tensor) -> Vec<u64> {
    t.iter().flatten().map(|f| f.to_bits()).collect()
}

fn level_bits(r: &PeriodicResult) -> Vec<u64> {
    r.eigenvalues
        .iter()
        .flatten()
        .map(|e| e.to_bits())
        .collect()
}

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_polarized -- --ignored --exact a_zero_u_polarized_table_is_plain_hse06_to_the_last_bit"]
fn a_zero_u_polarized_table_is_plain_hse06_to_the_last_bit() {
    let ctx = context();
    let cell = polarized_cuh();
    let mut c = build(&ctx, &cell.lattice, &cell, Points::Whole);
    let table = c.hubbard.clone().unwrap();
    c.hubbard = None;
    let plain = c.solve(&options()).unwrap();
    println!(
        "plain HSE06: {} iterations, converged {}, magnetization {:.4}",
        plain.history.len(),
        plain.converged,
        plain.magnetization
    );
    assert!(plain.converged, "the plain polarized run did not converge");
    assert_eq!(c.spins, 2);
    assert!(
        plain.magnetization > 0.9,
        "the plain run lost its moment: {}",
        plain.magnetization
    );
    let breakdown = format!("{:?}", response::breakdown(&c, &plain).unwrap());
    let force = forces(&c, &plain).unwrap();
    let stress = stress_all_entries(&c, &plain).unwrap();
    assert!(force.iter().flatten().any(|f| f.abs() > 1e-3));
    for form in [Form::Dudarev, Form::Liechtenstein] {
        let mut spec = table.clone();
        spec.form = form;
        spec.set_interaction(0., 0.).unwrap();
        assert!(!spec.is_active());
        c.hubbard = Some(spec);
        let inert = c.solve(&options()).unwrap();
        assert_eq!(inert.free_energy.to_bits(), plain.free_energy.to_bits());
        assert_eq!(inert.history.len(), plain.history.len());
        assert_eq!(level_bits(&inert), level_bits(&plain));
        assert_eq!(inert.hubbard_energy, Some(0.));
        let inert_force = forces(&c, &inert).unwrap();
        let inert_stress = stress_all_entries(&c, &inert).unwrap();
        let same_terms = format!("{:?}", response::breakdown(&c, &inert).unwrap()) == breakdown;
        println!(
            "{form:?}: {} iterations like the plain run's {}, free energy, levels, forces {}, stress \
             {} and every force term {same_terms} equal to the bit",
            inert.history.len(),
            plain.history.len(),
            bits(&inert_force) == bits(&force),
            tensor_bits(&inert_stress.gradient) == tensor_bits(&stress.gradient),
        );
        assert_eq!(bits(&inert_force), bits(&force));
        assert_eq!(
            tensor_bits(&inert_stress.gradient),
            tensor_bits(&stress.gradient)
        );
        assert!(same_terms);
    }
}

// ---- the snapshot route -----------------------------------------------------------------------

#[test]
#[ignore = "slow: measured below; run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_polarized -- --ignored --exact a_saved_polarized_crystal_reloads_to_the_same_energy_force_and_stress_to_the_bit"]
fn a_saved_polarized_crystal_reloads_to_the_same_energy_force_and_stress_to_the_bit() {
    let ctx = context();
    let cell = ferromagnetic_nickel_oxide();
    let (c, first) = solved(&ctx, &cell.lattice, &cell, Order::Ferro, &options());
    let path = std::env::temp_dir().join(format!(
        "mandacaru-hybrid-u-polarized-{}.json",
        std::process::id()
    ));
    c.save(path.to_str().unwrap()).unwrap();
    let again = Crystal::load(&ctx, path.to_str().unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(again.hubbard, c.hubbard);
    assert_eq!(
        (again.spins, again.spinor, again.points.len()),
        (2, false, 8)
    );
    assert!(again.hubbard_hook().is_some());
    let reloaded = again.solve(&options()).unwrap();
    assert!(reloaded.converged);
    require_order(&again, &reloaded, Order::Ferro);
    println!(
        "{} and {} iterations, free energy bits differ in {:#x} (xor), E_U {:.9} Ha",
        first.history.len(),
        reloaded.history.len(),
        first.free_energy.to_bits() ^ reloaded.free_energy.to_bits(),
        first.hubbard_energy.unwrap()
    );
    assert_eq!(first.free_energy.to_bits(), reloaded.free_energy.to_bits());
    assert_eq!(first.energy.to_bits(), reloaded.energy.to_bits());
    assert_eq!(first.history.len(), reloaded.history.len());
    assert_eq!(level_bits(&first), level_bits(&reloaded));
    assert_eq!(first.hubbard_energy, reloaded.hubbard_energy);
    // The force and the stress of the reloaded crystal through the snapshot route are the
    // in-memory engine's, to the bit, with its own result and with the original one.
    let (force, entries) = (
        forces(&c, &first).unwrap(),
        stress_all_entries(&c, &first).unwrap(),
    );
    for result in [&reloaded, &first] {
        let (f, s) = (
            forces(&again, result).unwrap(),
            stress_all_entries(&again, result).unwrap(),
        );
        println!(
            "reloaded: forces equal to the bit {}, nine stress entries {}",
            bits(&f) == bits(&force),
            tensor_bits(&s.gradient) == tensor_bits(&entries.gradient)
        );
        assert_eq!(bits(&f), bits(&force));
        assert_eq!(tensor_bits(&s.gradient), tensor_bits(&entries.gradient));
    }
}
