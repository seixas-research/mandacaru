//! The analytic force and stress of a crystal on a screened hybrid with DFT+U,
//! `E = E_HSE06[D] + E_U[n(D)]` (the design of `dev_plan/DFTU_CRPA_PLAN.md` 6.5 and 6.6),
//! unpolarized, on the whole mesh and on its time-reversal half (the mesh the space group reduces
//! is `periodic_hubbard_hybrid_reduced_mesh.rs`, the spin-polarized and antiferromagnetic cells
//! `periodic_hubbard_hybrid_polarized.rs`). The crystal is the skew CuH cell
//! on `pbe-sr` with a Cu 3d shell (`periodic_hubbard_hybrid_support`); only energy differences
//! and derivatives are asserted, never an absolute Cu HSE06 energy.
//!
//! * gate (ii): every atom and Cartesian component of the analytic force against the central
//!   difference of the reconverged free energy (`h = 1e-3` Bohr), at `FORCE_GATE`; the hybrid
//!   state energy of the crystal with its table is the plain hybrid energy plus `E_U`, the energy
//!   the force differentiates;
//! * gate (iii): the nine unsymmetrized entries `dF/d eps_ab` of the stress against the
//!   reconverged strain difference (`h = 5e-4`), at `STRESS_GATE`;
//! * three controls, each on the force and on the stress, each of which must miss the reconverged
//!   difference by more than 100 gates: the +U operator removed from the projector terms, the
//!   eigenvalues `W` is built from without the +U operator (with a baseline that rebuilds them
//!   with it and must reproduce the engine's route), the +U operator without its double
//!   counting. A fourth pins the route: the bands and operator of the mixer's INPUT density
//!   equal the engine's output route at the converged state and differ from it by more than 100
//!   gates on a loosely converged one; both misses against the reconverged difference are
//!   printed there, and neither is asserted, the SCF residual dominating them;
//! * the net force against a rigid shift of both atoms, on the same grid. No net-force magnitude
//!   is asserted: the net force of this cell is a grid egg-box ripple, and the +U and the hybrid
//!   one-center terms sum to zero over the atoms, so only the per-atom comparison of the first
//!   gate sees a wrong +U force;
//! * `U = 0` is plain HSE06 in every force term and in the nine stress entries, to the last bit;
//! * the time-reversal half of a mesh gives the whole mesh's force and stress, and follows the
//!   reconverged differences at the k-points that are not Gamma;
//! * the scope: every collinear crystal is taken and a spinor refuses by name.
//!
//! Needs `MANDACARU_PAW_PATH`. Each slow test is run alone: `MANDACARU_PAW_PATH=... cargo test
//! --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_forces_and_stress --
//! --ignored --exact NAME`.
mod periodic_hubbard_hybrid_support;

use mandacaru_core::{
    models::hubbard::Form,
    periodic::{
        gradient::{
            scf::{self, hybrid_state_energy},
            state::moments,
            Bands, Frozen, Matrix, State,
        },
        response::{self, forces, forces_damaged, stress_all_entries, stress_damaged},
        setup::{
            provider::{Fields, SetupDerivatives},
            PeriodicSetup,
        },
        stress_terms::crystal::refuse as stress_refuse,
        Crystal, Options, PeriodicResult,
    },
    quantum::C64,
    units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV},
    Context, Error, Result,
};
use nalgebra::{Matrix3, Vector3};
use periodic_hubbard_hybrid_support::{
    axial_cuh, build, build_on, context, seed_shells, skew_cuh, solve, tight, Cell, Mesh, CU_D,
};

/// The pass/fail number of the force gate, Ha/Bohr (DFTU_CRPA_PLAN.md 6.6 (ii)).
const FORCE_GATE: f64 = 1e-6;
/// The pass/fail number of the stress gate, Ha, on every `dF/d eps_ab` (6.6 (iii)).
const STRESS_GATE: f64 = 2e-5;
/// A control must miss by this many gates.
const BITE: f64 = 100.;
/// The displacement of the central differences of the force, Bohr.
const STEP: f64 = 1e-3;
/// The strain of the central differences of the stress.
const STRAIN: f64 = 5e-4;
/// The loosely converged state of the control that builds the operators from the mixer's input
/// density: the exchange and density residuals it stops at.
const LOOSE: (f64, f64) = (1e-2, 1e-1);

type Forces = Vec<[f64; 3]>;
type Tensor = [[f64; 3]; 3];
type Damage<'a> = Box<dyn Fn(&SetupDerivatives<'_>, &mut Frozen<Fields>) -> Result<()> + 'a>;

fn inverse(lattice: &Matrix3<f64>) -> Matrix3<f64> {
    lattice.try_inverse().unwrap()
}

/// The crystal of `setup` at `lattice` and `fractional`, seeded as [`build`]'s is.
fn at(
    ctx: &Context,
    setup: &PeriodicSetup,
    lattice: &Matrix3<f64>,
    fractional: &[[f64; 3]],
) -> Crystal {
    let mut crystal = setup
        .with_geometry(ctx, lattice, fractional)
        .unwrap()
        .build(ctx)
        .unwrap();
    seed_shells(&mut crystal);
    crystal
}

/// The fractional coordinates with `atoms` moved by `delta` Bohr along the Cartesian `axis`.
fn moved(
    lattice: &Matrix3<f64>,
    fractional: &[[f64; 3]; 2],
    atoms: &[usize],
    axis: usize,
    delta: f64,
) -> [[f64; 3]; 2] {
    let mut out = *fractional;
    let mut cartesian = Vector3::zeros();
    cartesian[axis] = delta;
    let shift = inverse(lattice) * cartesian;
    for &atom in atoms {
        for j in 0..3 {
            out[atom][j] += shift[j];
        }
    }
    out
}

/// The free energy of `cell` with `atoms` moved by `delta`.
fn displaced(
    ctx: &Context,
    setup: &PeriodicSetup,
    cell: &Cell,
    options: &Options,
    atoms: &[usize],
    axis: usize,
    delta: f64,
) -> f64 {
    let fractional = moved(&cell.lattice, &cell.fractional, atoms, axis, delta);
    solve(&at(ctx, setup, &cell.lattice, &fractional), options).free_energy
}

/// The free energy of `cell` with the strain `eps[(a, b)] = value` applied to its lattice.
fn strained(
    ctx: &Context,
    setup: &PeriodicSetup,
    cell: &Cell,
    options: &Options,
    (a, b): (usize, usize),
    value: f64,
) -> f64 {
    let mut eps = Matrix3::zeros();
    eps[(a, b)] = value;
    let lattice = (Matrix3::identity() + eps) * cell.lattice;
    solve(&at(ctx, setup, &lattice, &cell.fractional), options).free_energy
}

fn worst(x: &Forces, y: &Forces) -> f64 {
    x.iter()
        .zip(y)
        .flat_map(|(a, b)| a.iter().zip(b).map(|(p, q)| (p - q).abs()))
        .fold(0., f64::max)
}

fn worst_tensor(x: &Tensor, y: &Tensor) -> f64 {
    (0..9)
        .map(|i| (x[i / 3][i % 3] - y[i / 3][i % 3]).abs())
        .fold(0., f64::max)
}

/// The engine's bands of `r`, as `response` forms them.
fn engine_state(c: &Crystal, r: &PeriodicResult) -> State {
    let nk = c.points.len();
    State {
        bands: (0..c.spins)
            .map(|s| {
                (0..nk)
                    .map(|k| Bands {
                        coefficients: (*mandacaru_core::math::storage::MatrixSource::matrix(
                            &r.coefficients[s * nk + k],
                            &c.context,
                        )
                        .unwrap())
                        .clone(),
                        eigenvalues: r.eigenvalues[s * nk + k].clone(),
                        occupations: r.occupations[s * nk + k]
                            .iter()
                            .map(|f| f / c.degeneracy())
                            .collect(),
                    })
                    .collect()
            })
            .collect(),
    }
}

// ---- the controls: a frozen state with one thing wrong ---------------------------------------

/// The +U operator left out of the projector operator the contraction reads (`D_ion + sum m B`
/// without `O`): the +U force term removed, the bands untouched.
fn no_hubbard_term<'a>() -> Damage<'a> {
    Box::new(|_, frozen| {
        frozen.hubbard = None;
        Ok(())
    })
}

/// `W` built from the eigenvalues of the Hamiltonian re-diagonalized here, with the +U operator
/// (`keep_operator`, the baseline: it must reproduce the engine's route, so the control below it
/// is the operator's absence and not this reconstruction) or without it (the "unshifted" trap of
/// the +U operator). The vectors and the occupations are the engine's.
fn rebuilt_eigenvalues<'a>(
    c: &'a Crystal,
    r: &'a PeriodicResult,
    keep_operator: bool,
) -> Damage<'a> {
    Box::new(move |provider, frozen| {
        let input = engine_state(c, r);
        let densities = scf::densities(c, &input.bands)?;
        let q = moments(provider, &input)?;
        let fields = scf::output_fields(c, &densities, &q)?;
        let exchange = scf::exchange_operators(c, &densities, r.options.exxdiv_treatment)?;
        let operators = if keep_operator {
            scf::hubbard_operators(c, &densities)?
        } else {
            vec![Matrix::zeros(c.p, c.p); c.spins]
        };
        let bare = scf::rediagonalize(c, &fields, &r.options, &exchange, &operators)?;
        for (frozen, bare) in frozen.state.bands.iter_mut().zip(&bare) {
            for (band, bare) in frozen.iter_mut().zip(bare) {
                band.eigenvalues = bare.eigenvalues.clone();
            }
        }
        Ok(())
    })
}

/// The +U operator with the double counting added back: `V_Hub` alone instead of `V = V_Hub -
/// V_dc`, where `V_dc = U (N - 1/2) - J (N_sigma - 1/2)` times the identity of the shell
/// (Dudarev's form, the fixture's).
fn operator_without_the_double_counting<'a>(c: &'a Crystal, r: &'a PeriodicResult) -> Damage<'a> {
    Box::new(move |_, frozen| {
        let spec = c.hubbard.as_ref().expect("a +U crystal");
        assert_eq!(spec.form, Form::Dudarev);
        let report = r.hubbard.as_ref().expect("a +U result");
        let shifted = frozen.hubbard.as_mut().expect("an active table");
        for (index, shell) in spec.shells.iter().enumerate() {
            let (p, w) = (shell.size(), shell.weights.len());
            let traces: Vec<f64> = (0..c.spins)
                .map(|s| report.occupation_trace(s, index, p))
                .collect();
            let total = c.degeneracy() * traces.iter().sum::<f64>();
            for (spin, operator) in shifted.iter_mut().enumerate() {
                let dc = shell.u * (total - 0.5) - shell.j * (traces[spin] - 0.5);
                for a in 0..p {
                    for i in 0..w {
                        for j in 0..w {
                            operator[(shell.projectors[a * w + i], shell.projectors[a * w + j])] +=
                                C64::new(dc * shell.weights[i] * shell.weights[j], 0.);
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

/// The bands and the +U operator of the mixer's INPUT density: the result `loose` stopped with
/// its operator the last iteration used and the bands of the Hamiltonian that operator and the
/// input exchange belong to, instead of the re-diagonalization of the output density.
fn bands_and_operator_of_the_input<'a>(c: &'a Crystal, loose: &'a PeriodicResult) -> Damage<'a> {
    Box::new(move |_, frozen| {
        frozen.state = engine_state(c, loose);
        frozen.hubbard = Some(
            loose
                .hubbard
                .as_ref()
                .expect("a +U result")
                .operators
                .clone(),
        );
        Ok(())
    })
}

/// The loosely converged SCF of `c` and the number the production route misses by there.
fn loose_result(c: &Crystal, options: &Options) -> PeriodicResult {
    let loose = Options {
        tolerance: LOOSE.0,
        density_tolerance: LOOSE.1,
        ..options.clone()
    };
    let r = solve(c, &loose);
    println!(
        "loose SCF: {} iterations, exchange residual {:.1e}, moment residual {:.1e}",
        r.history.len(),
        r.history.last().unwrap().exchange_residual.unwrap(),
        r.history.last().unwrap().moment_residual
    );
    r
}

// ---- gate (ii) --------------------------------------------------------------------------------

#[test]
#[ignore = "slow: 412 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_forces_and_stress -- --ignored --exact the_hybrid_plus_u_force_follows_the_reconverged_energy_and_each_control_fails"]
fn the_hybrid_plus_u_force_follows_the_reconverged_energy_and_each_control_fails() {
    let ctx = context();
    let cell = skew_cuh(Mesh::Gamma);
    let (setup, mut c) = build(&ctx, &cell, Some(CU_D));
    let options = tight();
    let r = solve(&c, &options);

    // The energy the force differentiates: the hybrid state energy of the crystal with its table
    // is the SCF energy, and exceeds the plain hybrid energy of the same densities by E_U.
    let with_table = hybrid_state_energy(&c, &r.matrices, options.exxdiv_treatment).unwrap();
    let spec = c.hubbard.take().unwrap();
    let plain = hybrid_state_energy(&c, &r.matrices, options.exxdiv_treatment).unwrap();
    c.hubbard = Some(spec);
    let spec = c.hubbard.as_ref().unwrap();
    let e_u = spec
        .energy(&c, &spec.occupations(&c, &r.matrices).unwrap())
        .unwrap();
    println!(
        "hybrid_state_energy - SCF energy = {:.2e}, (with table - plain) - E_U = {:.2e}, E_U = \
         {e_u:.9} Ha",
        with_table - r.energy,
        with_table - plain - e_u
    );
    assert!((with_table - r.energy).abs() < 1e-12);
    assert!((with_table - plain - e_u).abs() < 1e-12);
    assert!(e_u > 1e-3, "the shell must carry a signal: {e_u}");

    let analytic = forces(&c, &r).unwrap();
    let mut oracle: Forces = vec![[0.; 3]; 2];
    let mut miss = 0f64;
    for atom in 0..2 {
        for axis in 0..3 {
            let energy = |delta| displaced(&ctx, &setup, &cell, &options, &[atom], axis, delta);
            oracle[atom][axis] = -(energy(STEP) - energy(-STEP)) / (2. * STEP);
            let gap = (analytic[atom][axis] - oracle[atom][axis]).abs();
            println!(
                "atom {atom} axis {axis}: analytic {:+.9e}, reconverged difference {:+.9e}, miss \
                 {gap:.2e}",
                analytic[atom][axis], oracle[atom][axis]
            );
            miss = miss.max(gap);
        }
    }
    let net: Vec<f64> = (0..3).map(|a| analytic[0][a] + analytic[1][a]).collect();
    println!("worst miss {miss:.3e} Ha/Bohr (gate {FORCE_GATE:.0e}); net force {net:?} (reported)");
    assert!(miss < FORCE_GATE, "{miss:e}");
    assert!(
        oracle.iter().flatten().any(|f| f.abs() > BITE * FORCE_GATE),
        "the force must be a signal: {oracle:?}"
    );

    // The seam that damages the frozen state reproduces the production force when it damages
    // nothing, so a control differs from the production route by its damage alone.
    let untouched = forces_damaged(&c, &r, &|_, _| Ok(())).unwrap();
    assert!(worst(&untouched, &analytic) < 1e-12);

    let baseline = forces_damaged(&c, &r, &*rebuilt_eigenvalues(&c, &r, true)).unwrap();
    let baseline_gap = worst(&baseline, &analytic) / FORCE_GATE;
    println!("eigenvalues re-diagonalized with the +U operator: {baseline_gap:.2e} gates from the engine's");
    assert!(baseline_gap < 1.);
    let controls: Vec<(&str, Forces)> = vec![
        (
            "the +U operator out of the projector terms",
            forces_damaged(&c, &r, &*no_hubbard_term()).unwrap(),
        ),
        (
            "W from the eigenvalues without the +U operator",
            forces_damaged(&c, &r, &*rebuilt_eigenvalues(&c, &r, false)).unwrap(),
        ),
        (
            "the +U operator without its double counting",
            forces_damaged(&c, &r, &*operator_without_the_double_counting(&c, &r)).unwrap(),
        ),
    ];
    let mut bites = Vec::new();
    for (name, wrong) in &controls {
        let bite = worst(wrong, &oracle) / FORCE_GATE;
        println!("control {name}: bites {bite:.2e} gates");
        bites.push(bite);
    }
    // The input density's bands and operator: the same force as the output route when the SCF has
    // converged, a different one by its residual when it has not.
    let input_route = |r: &PeriodicResult| {
        forces_damaged(&c, r, &*bands_and_operator_of_the_input(&c, r)).unwrap()
    };
    let converged_gap = worst(&input_route(&r), &analytic) / FORCE_GATE;
    let loose = loose_result(&c, &options);
    let (output_loose, input_loose) = (forces(&c, &loose).unwrap(), input_route(&loose));
    let loose_gap = worst(&input_loose, &output_loose) / FORCE_GATE;
    println!(
        "input density against output density: {converged_gap:.2e} gates at the converged state, \
         {loose_gap:.2e} gates at the loose one; against the reconverged difference at the loose \
         state: output route {:.2e} gates, input route {:.2e} gates",
        worst(&output_loose, &oracle) / FORCE_GATE,
        worst(&input_loose, &oracle) / FORCE_GATE
    );
    for ((name, _), bite) in controls.iter().zip(&bites) {
        assert!(*bite > BITE, "control '{name}' bites only {bite:.1} gates");
    }
    assert!(converged_gap < 1. && loose_gap > BITE);
}

// ---- gate (iii) -------------------------------------------------------------------------------

#[test]
#[ignore = "slow: ~140 s (2 representative strain components + damage controls); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_forces_and_stress -- --ignored --exact the_hybrid_plus_u_stress_follows_the_reconverged_strain_difference_and_each_control_fails"]
fn the_hybrid_plus_u_stress_follows_the_reconverged_strain_difference_and_each_control_fails() {
    let ctx = context();
    let cell = skew_cuh(Mesh::Gamma);
    let (setup, c) = build(&ctx, &cell, Some(CU_D));
    let options = tight();
    let r = solve(&c, &options);
    let analytic = stress_all_entries(&c, &r).unwrap();
    let sample = [(0usize, 0usize), (0, 1)];
    let mut oracle: Tensor = analytic.gradient;
    for &(a, b) in &sample {
        let energy = |value| strained(&ctx, &setup, &cell, &options, (a, b), value);
        oracle[a][b] = (energy(STRAIN) - energy(-STRAIN)) / (2. * STRAIN);
        println!(
            "dF/d eps_{a}{b}: analytic {:+.9e}, reconverged difference {:+.9e}, miss {:.2e} Ha",
            analytic.gradient[a][b],
            oracle[a][b],
            (analytic.gradient[a][b] - oracle[a][b]).abs()
        );
    }
    let miss = worst_tensor(&analytic.gradient, &oracle);
    println!("worst miss {miss:.3e} Ha (gate {STRESS_GATE:.0e})");
    assert!(miss < STRESS_GATE, "{miss:e}");

    let untouched = stress_damaged(&c, &r, &|_, _| Ok(())).unwrap();
    assert!(worst_tensor(&untouched.gradient, &analytic.gradient) < 1e-12);

    let baseline = stress_damaged(&c, &r, &*rebuilt_eigenvalues(&c, &r, true))
        .unwrap()
        .gradient;
    let baseline_gap = worst_tensor(&baseline, &analytic.gradient) / STRESS_GATE;
    println!("eigenvalues re-diagonalized with the +U operator: {baseline_gap:.2e} gates from the engine's");
    assert!(baseline_gap < 1.);
    let controls: Vec<(&str, Tensor)> = vec![
        (
            "the +U operator out of the projector terms",
            stress_damaged(&c, &r, &*no_hubbard_term())
                .unwrap()
                .gradient,
        ),
        (
            "W from the eigenvalues without the +U operator",
            stress_damaged(&c, &r, &*rebuilt_eigenvalues(&c, &r, false))
                .unwrap()
                .gradient,
        ),
        (
            "the +U operator without its double counting",
            stress_damaged(&c, &r, &*operator_without_the_double_counting(&c, &r))
                .unwrap()
                .gradient,
        ),
    ];
    let mut bites = Vec::new();
    for (name, wrong) in &controls {
        let bite = worst_tensor(wrong, &oracle) / STRESS_GATE;
        println!("control {name}: bites {bite:.2e} gates");
        bites.push(bite);
    }
    let input_route = |r: &PeriodicResult| {
        stress_damaged(&c, r, &*bands_and_operator_of_the_input(&c, r))
            .unwrap()
            .gradient
    };
    let converged_gap = worst_tensor(&input_route(&r), &analytic.gradient) / STRESS_GATE;
    let loose = loose_result(&c, &options);
    let output_loose = stress_all_entries(&c, &loose).unwrap().gradient;
    let input_loose = input_route(&loose);
    let loose_gap = worst_tensor(&input_loose, &output_loose) / STRESS_GATE;
    println!(
        "input density against output density: {converged_gap:.2e} gates at the converged state, \
         {loose_gap:.2e} gates at the loose one; against the reconverged difference at the loose \
         state: output route {:.2e} gates, input route {:.2e} gates",
        worst_tensor(&output_loose, &oracle) / STRESS_GATE,
        worst_tensor(&input_loose, &oracle) / STRESS_GATE
    );
    for ((name, _), bite) in controls.iter().zip(&bites) {
        assert!(*bite > BITE, "control '{name}' bites only {bite:.1} gates");
    }
    assert!(converged_gap < 1. && loose_gap > BITE);
}

// ---- the net force ----------------------------------------------------------------------------

#[test]
#[ignore = "slow: 217 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_forces_and_stress -- --ignored --exact the_net_force_follows_a_rigid_shift_of_the_reconverged_energy"]
fn the_net_force_follows_a_rigid_shift_of_the_reconverged_energy() {
    // The net force of this cell on the grid is an egg-box ripple (a few 1e-3 Ha/Bohr, a local
    // term of the grid quadrature), so no magnitude is asserted: the analytic net force is
    // compared with the derivative of the energy under a rigid shift of every atom, on the same
    // grid, which has the same ripple.
    let ctx = context();
    let cell = skew_cuh(Mesh::Gamma);
    let (setup, c) = build(&ctx, &cell, Some(CU_D));
    let options = tight();
    let r = solve(&c, &options);
    let analytic = forces(&c, &r).unwrap();
    let mut miss = 0f64;
    for axis in 0..3 {
        let net = analytic[0][axis] + analytic[1][axis];
        let energy = |delta| displaced(&ctx, &setup, &cell, &options, &[0, 1], axis, delta);
        let shift = -(energy(STEP) - energy(-STEP)) / (2. * STEP);
        println!(
            "axis {axis}: analytic net force {net:+.9e}, rigid-shift difference {shift:+.9e}, miss \
             {:.2e}",
            (net - shift).abs()
        );
        miss = miss.max((net - shift).abs());
    }
    println!("worst miss {miss:.3e} Ha/Bohr (gate {FORCE_GATE:.0e})");
    assert!(miss < FORCE_GATE, "{miss:e}");
}

// ---- the U = 0 limit --------------------------------------------------------------------------

fn bits(forces: &Forces) -> Vec<u64> {
    forces.iter().flatten().map(|f| f.to_bits()).collect()
}

fn tensor_bits(t: &Tensor) -> Vec<u64> {
    t.iter().flatten().map(|f| f.to_bits()).collect()
}

#[test]
#[ignore = "slow: 342 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_forces_and_stress -- --ignored --exact a_zero_u_table_gives_the_plain_hse06_force_and_stress_to_the_last_bit"]
fn a_zero_u_table_gives_the_plain_hse06_force_and_stress_to_the_last_bit() {
    let ctx = context();
    let (_, mut c) = build(&ctx, &skew_cuh(Mesh::Gamma), Some(CU_D));
    let table = c.hubbard.clone().unwrap();
    let options = tight();
    c.hubbard = None;
    let plain = solve(&c, &options);
    let breakdown = format!("{:?}", response::breakdown(&c, &plain).unwrap());
    let force = response::forces(&c, &plain).unwrap();
    let stress = stress_all_entries(&c, &plain).unwrap();
    assert!(force.iter().flatten().any(|f| f.abs() > 1e-3));
    for form in [Form::Dudarev, Form::Liechtenstein] {
        let mut spec = table.clone();
        spec.form = form;
        spec.set_interaction(0., 0.).unwrap();
        assert!(!spec.is_active());
        c.hubbard = Some(spec);
        let inert = solve(&c, &options);
        assert_eq!(inert.free_energy.to_bits(), plain.free_energy.to_bits());
        let inert_force = response::forces(&c, &inert).unwrap();
        let inert_stress = stress_all_entries(&c, &inert).unwrap();
        let same_terms = format!("{:?}", response::breakdown(&c, &inert).unwrap()) == breakdown;
        println!(
            "{form:?}: forces equal to the bit {}, stress equal to the bit {}, every force term \
             equal {same_terms}",
            bits(&inert_force) == bits(&force),
            tensor_bits(&inert_stress.gradient) == tensor_bits(&stress.gradient)
        );
        assert_eq!(bits(&inert_force), bits(&force));
        assert_eq!(
            tensor_bits(&inert_stress.gradient),
            tensor_bits(&stress.gradient)
        );
        assert!(same_terms);
    }
}

// ---- the time-reversal half of a mesh ---------------------------------------------------------

#[test]
#[ignore = "slow: 364 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_forces_and_stress -- --ignored --exact a_time_reversal_halved_mesh_gives_the_whole_mesh_force_and_stress"]
fn a_time_reversal_halved_mesh_gives_the_whole_mesh_force_and_stress() {
    let ctx = context();
    let options = tight();
    let (_, whole_crystal) = build(&ctx, &skew_cuh(Mesh::Whole), Some(CU_D));
    let cell = skew_cuh(Mesh::Reduced);
    let (setup, half_crystal) = build(&ctx, &cell, Some(CU_D));
    assert_eq!(
        (whole_crystal.points.len(), half_crystal.points.len()),
        (3, 2)
    );
    let whole = solve(&whole_crystal, &options);
    let half = solve(&half_crystal, &options);
    let (f_whole, f_half) = (
        forces(&whole_crystal, &whole).unwrap(),
        forces(&half_crystal, &half).unwrap(),
    );
    let (s_whole, s_half) = (
        stress_all_entries(&whole_crystal, &whole).unwrap(),
        stress_all_entries(&half_crystal, &half).unwrap(),
    );
    let force_gap = worst(&f_half, &f_whole);
    // The plan's per-volume gates of a reduced mesh: 3e-6 eV/A^3 on a diagonal entry, 5e-8 on a
    // shear one, times the cell volume, in Hartree.
    let gate = |a: usize, b: usize| {
        (if a == b { 3e-6 } else { 5e-8 }) * BOHR_TO_ANGSTROM.powi(3) / HARTREE_TO_EV
            * s_whole.volume
    };
    let stress_gap = (0..9)
        .map(|i| {
            let (a, b) = (i / 3, i % 3);
            (s_half.gradient[a][b] - s_whole.gradient[a][b]).abs() / gate(a, b)
        })
        .fold(0., f64::max);
    println!(
        "half against whole: forces {force_gap:.2e} Ha/Bohr (gate 1e-8), stress {stress_gap:.2e} \
         of the per-volume gates; the force is {:?}",
        f_whole
    );
    assert!(force_gap < 1e-8, "{force_gap:e}");
    assert!(stress_gap < 1., "{stress_gap:e} gates");
    assert!(f_whole
        .iter()
        .flatten()
        .any(|f| f.abs() > BITE * FORCE_GATE));

    // The k-points that are not Gamma, with the time-reversal completion of the +U occupations:
    // the reconverged differences of the halved mesh, one force component and two strain entries.
    let energy = |delta| displaced(&ctx, &setup, &cell, &options, &[0], 0, delta);
    let oracle = -(energy(STEP) - energy(-STEP)) / (2. * STEP);
    let miss = (f_half[0][0] - oracle).abs();
    println!(
        "atom 0 axis 0: analytic {:+.9e}, reconverged difference {oracle:+.9e}, miss {miss:.2e}",
        f_half[0][0]
    );
    assert!(miss < FORCE_GATE, "{miss:e}");
    for (a, b) in [(0, 0), (0, 1)] {
        let energy = |value| strained(&ctx, &setup, &cell, &options, (a, b), value);
        let oracle = (energy(STRAIN) - energy(-STRAIN)) / (2. * STRAIN);
        let miss = (s_half.gradient[a][b] - oracle).abs();
        println!(
            "dF/d eps_{a}{b}: analytic {:+.9e}, reconverged difference {oracle:+.9e}, miss \
             {miss:.2e} Ha",
            s_half.gradient[a][b]
        );
        assert!(miss < STRESS_GATE, "{miss:e}");
    }
}

// ---- the scope --------------------------------------------------------------------------------

fn refused(c: &Crystal) -> (String, String) {
    let message = |error: Error| match error {
        Error::Unsupported(m) => m,
        other => panic!("expected Error::Unsupported, got {other:?}"),
    };
    (
        message(scf::refuse(c).expect_err("the force must be refused")),
        message(stress_refuse(c).expect_err("the stress must be refused")),
    )
}

fn names(messages: (String, String), cause: &str) {
    for m in [messages.0, messages.1] {
        assert!(
            m.contains("hubbard_u") && m.contains("hybrid functional 'hse06'") && m.contains(cause),
            "{m}"
        );
    }
}

#[test]
#[ignore = "slow: 20 s (measured 2026-11-22); run: MANDACARU_PAW_PATH=... cargo test --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid_forces_and_stress -- --ignored --exact the_force_and_the_stress_take_every_collinear_crystal_and_refuse_a_spinor_by_name"]
fn the_force_and_the_stress_take_every_collinear_crystal_and_refuse_a_spinor_by_name() {
    let ctx = context();
    // The gated crystals: the whole mesh, its time-reversal half and the mesh the space group
    // reduces (the axial cell keeps C4v on a 2 x 2 x 1 mesh).
    for mesh in [Mesh::Gamma, Mesh::Reduced] {
        let (_, c) = build(&ctx, &skew_cuh(mesh), Some(CU_D));
        scf::refuse(&c).unwrap();
        stress_refuse(&c).unwrap();
    }
    let (_, reduced) = build_on(&ctx, &axial_cuh(), "hse06", Some(CU_D), [2, 2, 1]);
    assert!(reduced.permutations.len() > 1 && reduced.points.len() > 1);
    scf::refuse(&reduced).unwrap();
    stress_refuse(&reduced).unwrap();
    let (_, mut c) = build(&ctx, &skew_cuh(Mesh::Gamma), Some(CU_D));
    // Two spin channels, edited onto a crystal that carries the table: in scope. A spinor is
    // refused by name.
    c.spins = 2;
    scf::refuse(&c).unwrap();
    stress_refuse(&c).unwrap();
    c.spins = 1;
    c.spinor = true;
    names(refused(&c), "spinor");
    c.spinor = false;
    // An inert table is the plain hybrid, which has its own scope: a spinor passes the +U scope.
    let mut inert = c.hubbard.clone().unwrap();
    inert.set_interaction(0., 0.).unwrap();
    c.hubbard = Some(inert);
    c.spinor = true;
    assert!(scf::require_hubbard_hybrid_scope(
        &c,
        mandacaru_core::models::hubbard_request::Use::CrystalForce
    )
    .is_ok());
}
