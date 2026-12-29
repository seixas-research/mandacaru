//! DFT+U in the periodic SCF (HU-3): the inertness of U = 0, the sign and trend of E_U, the
//! Hellmann-Feynman identity with a negative control, restricted == unrestricted, explicit
//! seeding, persistence and refusals.
//!
//! The crystals are built by the Rust setup in the test (`hubbard_support`: CuH, a Ni atom and an
//! antiferromagnetic Ni pair in a 7 Bohr box); every SCF here is serial (one thread).
//!
//! The energy is variational, so two SCFs agree to second order in the density error
//! (`ENERGY_TOLERANCE_EV`); E_U and n are first order in it. The SCF stops at `density_tolerance`
//! 1e-5 (`FIRST_ORDER_EV`, `N_TOLERANCE`).
use crate::hubbard_support;

use hubbard_support::{load, load_with_spheres, restore, snapshot, HARTREE_EV};
use mandacaru_math::{linalg::eigen, Context, C64};
use mandacaru_periodic::{
    hubbard::Seed, hubbard::Spec, hubbard::MAX_SHELLS, hubbard::MAX_SHELL_BYTES,
    hubbard::MAX_TABLE_BYTES, solver::diagonalize, solver::diagonalize_with, Crystal, Options,
    PeriodicResult,
};
use nalgebra::DMatrix;
use serde_json::Value;

const ENERGY_TOLERANCE_EV: f64 = 1e-8;
const FIRST_ORDER_EV: f64 = 1e-5;
const N_TOLERANCE: f64 = 1e-5;

fn context() -> Context {
    Context::new(Some(1), 1 << 30).unwrap()
}

fn solve(c: &Crystal, width_ev: f64) -> PeriodicResult {
    let state = c
        .solve(&Options {
            width: width_ev / HARTREE_EV,
            ..Default::default()
        })
        .unwrap();
    assert!(state.converged, "the SCF did not converge");
    state
}

fn with_u(c: &mut Crystal, u_ev: f64) {
    c.hubbard
        .as_mut()
        .unwrap()
        .set_interaction(u_ev / HARTREE_EV, 0.)
        .unwrap();
}

/// Lowest level above the Fermi level minus the highest at or below it, over every spin and k.
fn gap_ev(r: &PeriodicResult) -> f64 {
    let (mut above, mut below) = (f64::INFINITY, f64::NEG_INFINITY);
    for e in r.eigenvalues.iter().flatten() {
        if *e > r.fermi {
            above = above.min(*e)
        } else {
            below = below.max(*e)
        }
    }
    (above - below) * HARTREE_EV
}

fn eigenvalues(n: &[C64]) -> Vec<f64> {
    let p = (n.len() as f64).sqrt() as usize;
    eigen(DMatrix::from_fn(p, p, |a, b| n[a * p + b]))
        .unwrap()
        .0
}

fn trace(n: &[C64]) -> f64 {
    let p = (n.len() as f64).sqrt() as usize;
    (0..p).map(|a| n[a * p + a].re).sum()
}

fn energy_ev(r: &PeriodicResult) -> f64 {
    r.extrapolated_energy * HARTREE_EV
}

fn nio_state(u_ev: f64) -> PeriodicResult {
    let ctx = context();
    let mut c = load(&ctx, "ni2_afm");
    with_u(&mut c, u_ev);
    solve(&c, 0.05)
}

#[test]
fn a_zero_u_shell_table_is_plain_dft_to_the_last_bit() {
    let ctx = context();
    let mut c = load(&ctx, "ni2_afm");
    with_u(&mut c, 0.);
    let with_table = solve(&c, 0.05);
    c.hubbard = None;
    let plain = solve(&c, 0.05);
    assert_eq!(
        with_table.free_energy.to_bits(),
        plain.free_energy.to_bits()
    );
    assert_eq!(with_table.history.len(), plain.history.len());
    assert_eq!(with_table.terms, plain.terms);
    assert_eq!(plain.hubbard_energy, None);
    assert!(plain.hubbard.is_none());
    // The table is reported even when U = 0, and then E_U is exactly zero.
    assert_eq!(with_table.hubbard_energy, Some(0.));
    let report = with_table.hubbard.as_ref().unwrap();
    assert!(report
        .operators
        .iter()
        .all(|o| o.iter().all(|x| *x == C64::default())));
}

#[test]
fn the_afm_nickel_pair_has_mirror_shells_and_a_positive_e_u_that_raises_the_energy() {
    let mut energies = vec![];
    for u in [0., 3., 6.] {
        let r = nio_state(u);
        let e = energy_ev(&r);
        let e_u = r.hubbard_energy.unwrap() * HARTREE_EV;
        let report = r.hubbard.as_ref().unwrap();
        // The two Ni sites are spin mirrors: the occupation spectrum of site 0 spin up is that of
        // site 1 spin down.
        for (a, b) in eigenvalues(report.occupation(0, 0))
            .iter()
            .zip(eigenvalues(report.occupation(1, 1)))
        {
            assert!((a - b).abs() < 1e-3, "U = {u}: {a} against {b}");
        }
        // A moment on each site, opposite in sign.
        let moment = trace(report.occupation(0, 0)) - trace(report.occupation(1, 0));
        assert!(moment.abs() > 0.1, "U = {u}: moment {moment}");
        println!(
            "U = {u}: E {e:.9} eV, E_U {e_u:.9} eV, gap {:.6} eV",
            gap_ev(&r)
        );
        energies.push((u, e, e_u));
    }
    // E_U is zero at U = 0 and positive after, and the energy rises with U.
    assert_eq!(energies[0].2, 0.);
    assert!(energies[1].2 > 0. && energies[2].2 > energies[1].2);
    assert!(energies[1].1 > energies[0].1 && energies[2].1 > energies[1].1);
    // The occupation eigenvalues are fractions of an orbital.
    let r = nio_state(6.);
    let report = r.hubbard.as_ref().unwrap();
    for spin in 0..2 {
        for shell in 0..2 {
            let ev = eigenvalues(report.occupation(spin, shell));
            assert!(ev[0] > -1e-6 && ev[4] < 1. + 1e-6, "{ev:?}");
        }
    }
}

#[test]
fn the_total_is_the_four_terms_plus_e_u_and_the_free_energy_adds_the_entropy() {
    let r = nio_state(3.);
    let e_u = r.hubbard_energy.unwrap();
    assert!(e_u > 0.);
    let four = r.terms[0] + r.terms[1] + r.terms[2] + r.terms[3];
    assert!((r.energy - (four + e_u)).abs() < 1e-12);
    assert!((r.free_energy - (r.energy + r.terms[4])).abs() < 1e-12);
}

/// The NiO AFM-II state at `u` eV: `(F, E_U)` in eV, `F` the Mermin free energy.
fn free_and_hubbard(ctx: &Context, u: f64) -> (f64, f64) {
    let mut c = load(ctx, "ni2_afm");
    with_u(&mut c, u);
    let state = solve(&c, 0.05);
    (
        state.free_energy * HARTREE_EV,
        state.hubbard_energy.unwrap() * HARTREE_EV,
    )
}

/// `dF/dU` against `E_U / U` for the Mermin free energy: Richardson over the central
/// differences at `dU` and `dU / 2`. `reported` multiplies the Hubbard energy that the test
/// reports, `F' = F + (reported - 1) E_U` and `E_U' = reported E_U`, while the SCF keeps the
/// production potential. That makes the pair `(E', V)` inconsistent on the test side, so no
/// production type carries a verification knob. Returns `(analytic, Richardson, central dU =
/// 0.2 error)`.
fn hellmann_feynman(states: &[(f64, f64); 5], reported: f64) -> (f64, f64, f64) {
    let u0 = 3.;
    let [m2, m1, z, p1, p2] = *states;
    let report = |(f, e_u): (f64, f64)| f + (reported - 1.) * e_u;
    let analytic = reported * z.1 / u0;
    let central = |lo: (f64, f64), hi: (f64, f64), d: f64| (report(hi) - report(lo)) / (2. * d);
    let (wide, narrow) = (central(m2, p2, 0.2), central(m1, p1, 0.1));
    (analytic, (4. * narrow - wide) / 3., (wide - analytic).abs())
}

#[test]
fn the_hellmann_feynman_identity_holds_by_richardson_and_an_inconsistent_pair_fails_it() {
    // The SCF does not depend on what the test reports: the five states are solved once.
    let ctx = context();
    let states = [-0.2, -0.1, 0., 0.1, 0.2].map(|d| free_and_hubbard(&ctx, 3. + d));
    let (analytic, richardson, central_error) = hellmann_feynman(&states, 1.);
    let error = (richardson - analytic).abs();
    println!(
        "dF/dU = {richardson:.9} against E_U/U = {analytic:.9}: Richardson error {error:.2e} \
         (relative {:.2e}), central dU = 0.2 error {central_error:.2e}",
        error / analytic
    );
    assert!(error / analytic < 1e-6);
    assert!(
        central_error > 10. * error,
        "the central difference is the weak gate"
    );
    // Negative control: the energy reported 1 % too large against the production potential is
    // not the integral of V, and the same Richardson test must reject it.
    let (analytic, richardson, _) = hellmann_feynman(&states, 1.01);
    let wrong = (richardson - analytic).abs() / analytic;
    println!("E_U reported 1 % high: relative error {wrong:.2e}");
    assert!(wrong > 1e-5, "the negative control must fail the identity");
}

/// A Hermitian `p x p` direction in the projector space, different for each spin and entry.
fn direction(p: usize, spin: usize) -> DMatrix<C64> {
    let raw = DMatrix::from_fn(p, p, |a, b| {
        let phase = 0.37 * (a as f64 + 1.) + 0.61 * (b as f64 + 1.) + 1.3 * spin as f64;
        C64::new(phase.sin(), phase.cos() * 0.5)
    });
    (&raw + raw.adjoint()) * C64::new(0.5, 0.)
}

/// The operator `O^sigma` that the SCF adds to the Hamiltonian is the derivative of `E_U` along
/// the density: `Re Tr[O^sigma dR^sigma]` equals the central difference of `E_U(n(R + h dR))`
/// with `n = W^T R W` of each shell, whatever the density. This tests the potential in isolation,
/// at the converged NiO occupations and through the production assembly `W V W^T`, against the
/// energy function alone (`E_U` is quadratic in `n`, so the central difference is exact). The
/// Hellmann-Feynman test above perturbs the pair (E, V) together and cannot see a wrong V.
fn operator_error(
    c: &Crystal,
    n: &[Vec<C64>],
    operators: &[nalgebra::DMatrix<C64>],
    swap_spins: bool,
) -> f64 {
    let spec = c.hubbard.as_ref().unwrap();
    let shells = spec.shells.len();
    let directions: Vec<_> = (0..c.spins).map(|s| direction(c.p, s)).collect();
    let moved = |h: f64| {
        let mut out = n.to_vec();
        for (spin, delta) in directions.iter().enumerate() {
            for (index, shell) in spec.shells.iter().enumerate() {
                let (p, w) = (shell.size(), shell.weights.len());
                for a in 0..p {
                    for b in 0..p {
                        let mut dn = C64::default();
                        for i in 0..w {
                            for j in 0..w {
                                dn += delta
                                    [(shell.projectors[a * w + i], shell.projectors[b * w + j])]
                                    * (shell.weights[i] * shell.weights[j]);
                            }
                        }
                        out[spin * shells + index][a * p + b] += dn * h;
                    }
                }
            }
        }
        out
    };
    let h = 1e-2;
    let fd = (spec.energy(c, &moved(h)).unwrap() - spec.energy(c, &moved(-h)).unwrap()) / (2. * h);
    let predicted: f64 = directions
        .iter()
        .enumerate()
        .map(|(spin, delta)| {
            let o = &operators[if swap_spins { c.spins - 1 - spin } else { spin }];
            (0..c.p)
                .flat_map(|a| (0..c.p).map(move |b| (a, b)))
                .map(|(a, b)| (o[(a, b)] * delta[(b, a)]).re)
                .sum::<f64>()
        })
        .sum();
    (fd - predicted).abs() / predicted.abs().max(1e-30)
}

#[test]
fn the_operator_is_the_derivative_of_e_u_along_the_density_and_a_wrong_operator_fails() {
    let ctx = context();
    let mut c = load(&ctx, "ni2_afm");
    with_u(&mut c, 3.);
    let state = solve(&c, 0.05);
    let n = &state.hubbard.as_ref().unwrap().occupations;
    let spec = c.hubbard.as_ref().unwrap();
    let operators = spec.operators(&c, n).unwrap();
    let good = operator_error(&c, n, &operators, false);
    println!("operator against dE_U/dR: relative error {good:.2e}");
    assert!(good < 1e-8, "{good:e}");
    // Negative controls: each plausible mistake in V must fail the same check.
    let scaled: Vec<_> = operators.iter().map(|o| o * C64::new(1.01, 0.)).collect();
    let wrong_scale = operator_error(&c, n, &scaled, false);
    let wrong_spin = operator_error(&c, n, &operators, true);
    println!("V x 1.01: {wrong_scale:.2e}; spin channels swapped: {wrong_spin:.2e}");
    assert!(wrong_scale > 1e-3, "{wrong_scale:e}");
    assert!(wrong_spin > 1e-3, "{wrong_spin:e}");
}

#[test]
fn restricted_and_unrestricted_agree_at_zero_moment() {
    let ctx = context();
    let mut restricted = load(&ctx, "cuh_7");
    let mut unrestricted = load(&ctx, "cuh_7_spin");
    for c in [&mut restricted, &mut unrestricted] {
        with_u(c, 4.);
    }
    let (a, b) = (solve(&restricted, 0.01), solve(&unrestricted, 0.01));
    let de = (energy_ev(&a) - energy_ev(&b)).abs();
    let du = (a.hubbard_energy.unwrap() - b.hubbard_energy.unwrap()).abs() * HARTREE_EV;
    println!(
        "restricted - unrestricted: dE {de:.2e} eV, dE_U {du:.2e} eV, magnetization {:.1e}",
        b.magnetization
    );
    assert!(de < ENERGY_TOLERANCE_EV && du < FIRST_ORDER_EV);
    let (ra, rb) = (a.hubbard.as_ref().unwrap(), b.hubbard.as_ref().unwrap());
    for (x, y) in ra.occupation(0, 0).iter().zip(rb.occupation(0, 0)) {
        assert!((x - y).norm() < N_TOLERANCE);
    }
    for (x, y) in rb.occupation(0, 0).iter().zip(rb.occupation(1, 0)) {
        assert!((x - y).norm() < N_TOLERANCE);
    }
}

/// Off-mesh bands and Wannier frames diagonalize at new k-points with the converged potential;
/// the reported operator must reproduce the SCF spectrum at a mesh point, and leaving it out
/// must not (the shift of the shell is far above the tolerance). The operator a band reads is the
/// +U one plus the sphere Hartree operator ([`PeriodicResult::projector_operators`]).
#[test]
fn the_reported_operator_reproduces_the_converged_spectrum_and_the_shell_energies_add_up() {
    let ctx = context();
    let mut c = load_with_spheres(&ctx, "cuh_7");
    with_u(&mut c, 4.);
    let r = solve(&c, 0.01);
    let report = r.hubbard.as_ref().unwrap();
    let n = c.grid.index.points();
    let spectrum = |operator: Option<&nalgebra::DMatrix<C64>>| {
        diagonalize_with(
            &c,
            &c.points[0],
            &r.potential.as_slice()[..n],
            r.moment_potential.as_slice(),
            None,
            operator,
        )
        .unwrap()
        .0
    };
    let with: Vec<f64> = spectrum(Some(&r.projector_operators[0]))
        .iter()
        .map(|e| e + c.reference)
        .collect();
    let without: Vec<f64> = spectrum(None).iter().map(|e| e + c.reference).collect();
    let worst = with
        .iter()
        .zip(&r.eigenvalues[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let missed = without
        .iter()
        .zip(&r.eigenvalues[0])
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!("operator replay {worst:.2e} Ha, without the operator {missed:.2e} Ha");
    assert!(worst < 1e-12, "{worst}");
    assert!(missed > 1e-3, "{missed}");
    let spec = c.hubbard.as_ref().unwrap();
    let shells = spec.shell_energies(&c, &report.occupations).unwrap();
    assert_eq!(shells.len(), spec.shells.len());
    let total: f64 = shells.iter().sum();
    assert!((total - r.hubbard_energy.unwrap()).abs() < 1e-14);
}

/// The isolated Ni atom at U = 3 eV and 0.02 eV smearing has several self-consistent orbital
/// patterns for its two minority holes. The spherical default seed reaches none of them at once:
/// the hole orientation drifts. (`Crystal::solve` repeats a stalled moment-seeded run from the
/// integer starts, see `a_default_seeded_ni_atom_converges_to_the_lowest_integer_orbital_pattern`;
/// an explicit seed, as here, is never retried.) A diagonal seed converges in about 40
/// iterations. Holes on m = -1, +1 are the lowest pattern of the probed ones.
const LOWEST_HOLES: [f64; 5] = [0.95, 0., 0.95, 0., 0.95];

#[test]
fn an_explicit_seed_is_the_first_input_and_the_solution_does_not_depend_on_a_perturbed_seed() {
    let ctx = context();
    let mut c = load(&ctx, "ni2_afm");
    with_u(&mut c, 3.);
    let default = solve(&c, 0.05);
    // 1) the explicit matrices are what the first diagonalization sees
    let seeds: Vec<Vec<C64>> = {
        let spec = c.hubbard.as_ref().unwrap();
        let mut seeds = spec.seed(2).unwrap();
        for n in &mut seeds {
            for a in 0..5 {
                n[a * 5 + a] += C64::new(0.02 * a as f64, 0.);
            }
        }
        seeds
    };
    for (shell, atom) in c.hubbard.as_mut().unwrap().shells.iter_mut().enumerate() {
        atom.seed = Seed::Occupations(vec![seeds[shell].clone(), seeds[2 + shell].clone()]);
    }
    let one = c
        .solve(&Options {
            width: 0.05 / HARTREE_EV,
            max_iterations: 1,
            ..Default::default()
        })
        .unwrap();
    let expected = c.hubbard.as_ref().unwrap().operators(&c, &seeds).unwrap();
    for (a, b) in one
        .hubbard
        .as_ref()
        .unwrap()
        .operators
        .iter()
        .zip(&expected)
    {
        assert_eq!(a, b);
    }
    // 2) from this orbital-broken seed the SCF returns to the same state (HU-0 found no second basin)
    let broken = solve(&c, 0.05);
    let de = (energy_ev(&broken) - energy_ev(&default)).abs();
    let dn = (0..2)
        .flat_map(|s| (0..2).map(move |k| (s, k)))
        .map(|(s, k)| {
            eigenvalues(broken.hubbard.as_ref().unwrap().occupation(s, k))
                .iter()
                .zip(eigenvalues(
                    default.hubbard.as_ref().unwrap().occupation(s, k),
                ))
                .map(|(a, b)| (a - b).abs())
                .fold(0., f64::max)
        })
        .fold(0., f64::max);
    println!(
        "perturbed explicit seed: dE {de:.2e} eV, dn {dn:.2e}, iterations {} vs {}",
        broken.history.len(),
        default.history.len()
    );
    assert!(de < ENERGY_TOLERANCE_EV && dn < N_TOLERANCE);
}

/// Seeds the Ni shell: 0.95 on every majority orbital, `minority` on the minority diagonal.
fn seed_minority(c: &mut Crystal, minority: [f64; 5]) {
    let matrix = |d: [f64; 5]| -> Vec<C64> {
        (0..25)
            .map(|i| C64::new(if i / 5 == i % 5 { d[i / 5] } else { 0. }, 0.))
            .collect()
    };
    c.hubbard.as_mut().unwrap().shells[0].seed =
        Seed::Occupations(vec![matrix([0.95; 5]), matrix(minority)]);
}

fn ni_atom_with_minority_diagonal(minority: [f64; 5]) -> (f64, Vec<f64>) {
    let ctx = context();
    let mut c = load(&ctx, "ni_atom_7");
    with_u(&mut c, 3.);
    seed_minority(&mut c, minority);
    let r = solve(&c, 0.02);
    let minority = eigenvalues(r.hubbard.as_ref().unwrap().occupation(1, 0));
    (energy_ev(&r), minority)
}

/// An isolated d8 atom has several self-consistent orbital patterns for the two minority holes,
/// all with the same n spectrum (two empty, three filled) and different orientations: the
/// seed chooses between them (see [`LOWEST_HOLES`]).
#[test]
fn an_explicit_seed_selects_between_the_orbital_patterns_of_a_ni_atom() {
    let (lowest, spectrum) = ni_atom_with_minority_diagonal(LOWEST_HOLES);
    let (broken, other) = ni_atom_with_minority_diagonal([0., 0.95, 0.95, 0.95, 0.]);
    println!("Ni atom U = 3: holes on m = -1, +1: {lowest:.9} eV, holes on m = -2, +2: {broken:.9} eV ({:.3} eV higher)", broken - lowest);
    for s in [&spectrum, &other] {
        assert!(s[0].abs() < 1e-6 && s[1].abs() < 1e-6);
        assert!(s[2..].iter().all(|x| (0.8..1.).contains(x)));
    }
    assert!(
        broken - lowest > 0.05,
        "the broken seed must stay in its own fixed point"
    );
}

/// The integer starts are the orbital choices of the moment seed: ten for the three minority d
/// electrons of the Ni atom, ten for an ordered pair of sites (they share one choice), none for
/// an explicit seed or a moment that leaves a spin channel a fractional count. A fractional
/// reference occupation of the dataset (3d8.375) starts from its nearest integer.
#[test]
fn the_integer_starts_are_the_orbital_choices_of_the_moment_seed() {
    let ctx = context();
    let diagonal = |n: &[C64]| -> Vec<f64> { (0..5).map(|a| n[a * 5 + a].re).collect() };
    let atom = load(&ctx, "ni_atom_7");
    let starts = atom
        .hubbard
        .as_ref()
        .unwrap()
        .integer_starts(&atom)
        .unwrap();
    assert_eq!(starts.len(), 10);
    let mut holes: Vec<Vec<usize>> = vec![];
    for start in &starts {
        assert_eq!(
            diagonal(&start[0]),
            vec![1.; 5],
            "the majority channel is filled"
        );
        let minority = diagonal(&start[1]);
        assert!(
            minority.iter().all(|x| *x == 0. || *x == 1.) && minority.iter().sum::<f64>() == 3.
        );
        let off: f64 = start[1].iter().map(|z| z.norm()).sum::<f64>() - 3.;
        assert!(off.abs() < 1e-12, "diagonal");
        holes.push((0..5).filter(|a| minority[*a] == 0.).collect());
    }
    holes.sort();
    holes.dedup();
    assert_eq!(holes.len(), 10, "every choice of two holes once");
    let pair = load(&ctx, "ni2_afm");
    let starts = pair
        .hubbard
        .as_ref()
        .unwrap()
        .integer_starts(&pair)
        .unwrap();
    assert_eq!(starts.len(), 10);
    for start in &starts {
        // antiferromagnetic: each site's minority channel is the other's majority
        assert_eq!(diagonal(&start[0]), diagonal(&start[3]));
        assert_eq!(diagonal(&start[1]), diagonal(&start[2]));
    }
    let mut fraction = load(&ctx, "ni_atom_7");
    fraction.hubbard.as_mut().unwrap().shells[0].seed = Seed::Moment {
        n_electrons: 8.375,
        moment: 2.,
    };
    let rounded = fraction.hubbard.as_ref().unwrap();
    assert_eq!(rounded.integer_starts(&fraction).unwrap().len(), 10);
    let mut explicit = load(&ctx, "ni_atom_7");
    let matrices = explicit.hubbard.as_ref().unwrap().seed(2).unwrap();
    explicit.hubbard.as_mut().unwrap().shells[0].seed = Seed::Occupations(matrices);
    assert!(explicit
        .hubbard
        .as_ref()
        .unwrap()
        .integer_starts(&explicit)
        .unwrap()
        .is_empty());
    let mut odd = load(&ctx, "ni_atom_7");
    odd.hubbard.as_mut().unwrap().shells[0].seed = Seed::Moment {
        n_electrons: 8.,
        moment: 1.,
    };
    assert!(odd
        .hubbard
        .as_ref()
        .unwrap()
        .integer_starts(&odd)
        .unwrap()
        .is_empty());
}

/// `count` distinct f shells of eight radial projectors each, with an explicit two-spin seed:
/// the largest table a snapshot can hold.
fn widest_table(count: usize) -> Value {
    let identity = |p: usize| -> Vec<Value> {
        (0..p * p)
            .map(|i| serde_json::json!([if i / p == i % p { 0.5 } else { 0. }, 0.]))
            .collect()
    };
    let shell = |atom: usize| {
        serde_json::json!({"atom": atom, "symbol": "Ce", "l": 3, "u": 0.1, "j": 0.,
            "projectors": (0..56).map(|i| atom * 56 + i).collect::<Vec<_>>(),
            "weights": vec![0.1; 8], "projector_basis": "raw",
            "seed": {"occupations": [identity(7), identity(7)]}})
    };
    serde_json::json!({"form": "dudarev", "shells": (0..count).map(shell).collect::<Vec<_>>()})
}

#[test]
fn the_shell_table_is_bounded_by_the_documented_size() {
    let parse = |count: usize| {
        Spec::parse(
            &widest_table(count),
            count * 56,
            2,
            false,
            mandacaru_math::storage::Precision::Float64,
        )
    };
    let spec = parse(MAX_SHELLS).unwrap().unwrap();
    assert_eq!(spec.shells.len(), MAX_SHELLS);
    // The widest shell is the one the bound is written for.
    assert_eq!(spec.table_bytes(), MAX_TABLE_BYTES);
    assert_eq!(spec.table_bytes() / MAX_SHELLS, MAX_SHELL_BYTES);
    const { assert!(MAX_TABLE_BYTES < 16 << 20) };
    // One shell more raises, with its own message.
    let message = parse(MAX_SHELLS + 1).expect_err("must raise").to_string();
    assert!(message.contains("at most 4096"), "{message}");
}

#[test]
fn a_saved_crystal_keeps_its_shell_table() {
    let ctx = context();
    let mut c = load(&ctx, "cuh_7");
    with_u(&mut c, 4.);
    let path = std::env::temp_dir().join(format!("mandacaru-hubbard-{}.json", std::process::id()));
    c.save(path.to_str().unwrap()).unwrap();
    let again = Crystal::load(&ctx, path.to_str().unwrap()).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(again.hubbard, c.hubbard);
    assert_eq!(
        again.hubbard.as_ref().unwrap().shells[0].basis.as_deref(),
        Some("raw")
    );
    assert_eq!(again.hubbard.as_ref().unwrap().shells[0].u, 4. / HARTREE_EV);
}

#[test]
fn no_full_mesh_crystal_has_a_symmetry_table() {
    let ctx = context();
    for case in ["ni2_afm", "ni_atom_7", "cuh_7", "cuh_7_spin"] {
        let c = load(&ctx, case);
        assert!(
            c.permutations.is_empty(),
            "{case}: a full mesh must carry no symmetry table"
        );
    }
}

#[test]
fn unsupported_hubbard_tables_and_combinations_raise() {
    let ctx = context();
    // Each crystal is built once; a refusal edits a clone of its snapshot.
    let nickel_pair = snapshot(&load(&ctx, "ni2_afm"));
    let cuh = load(&ctx, "cuh_7");
    let cuh_snapshot = snapshot(&cuh);
    let error = |r: mandacaru_math::Result<Crystal>| r.err().expect("must raise").to_string();
    // a shell outside the basis, a wrong projector count, a shared projector, a wrong form, s/p shells
    let table = |edit: fn(&mut Value)| {
        let mut metadata = nickel_pair.clone();
        edit(&mut metadata["hubbard"]);
        error(restore(&ctx, &metadata))
    };
    assert!(table(|h| h["shells"][0]["projectors"][3] = 9999.into()).contains("outside the basis"));
    assert!(table(|h| {
        h["shells"][0]["projectors"].as_array_mut().unwrap().pop();
    })
    .contains("projector indices"));
    assert!(
        table(|h| h["shells"][1]["projectors"] = h["shells"][0]["projectors"].clone())
            .contains("share")
    );
    assert!(table(|h| h["form"] = "unknown_form".into()).contains("form"));
    assert!(table(|h| h["projector"] = "unknown_projector".into()).contains("projector"));
    assert!(table(|h| h["shells"][0]["l"] = 4.into()).contains("s, p, d, or f"));
    assert!(table(|h| h["shells"][0]["u"] = (-1.).into()).contains("negative"));
    assert!(table(|h| h["shells"][0]["j"] = 1.0.into()).contains("exceeds"));
    assert!(table(|h| h["shells"][0]["seed"]["n_electrons"] = 50.into()).contains("seed"));
    assert!(table(|h| h["shells"][1]["atom"] = 0.into()).contains("per atom"));
    assert!(table(|h| h["shells"] = Value::Array(vec![])).contains("at least one shell"));
    // a restricted run has no spin polarization: a seed moment would be ignored, so it raises
    let mut seeded = cuh_snapshot.clone();
    seeded["hubbard"]["shells"][0]["seed"]["moment"] = 1.0.into();
    let message = error(restore(&ctx, &seeded));
    assert!(
        message.contains("restricted") && message.contains("moment"),
        "{message}"
    );
    // spin-orbit crystals accept both Dudarev and Liechtenstein
    let (projectors, spec) = (cuh.p, cuh.hubbard.as_ref().unwrap().to_json());
    let parse = |raw: &Value, spinor| {
        mandacaru_periodic::hubbard::Spec::parse(
            raw,
            projectors,
            1,
            spinor,
            mandacaru_math::storage::Precision::Float64,
        )
    };
    assert!(parse(&spec, false).unwrap().is_some());
    assert!(parse(&spec, true).unwrap().is_some());
    let mut liech = spec.clone();
    liech["form"] = Value::String("liechtenstein".into());
    assert!(parse(&liech, true).unwrap().is_some());
    // the plain entry point would drop the operator
    let mut c = cuh;
    with_u(&mut c, 4.);
    let potential = vec![0.; c.grid.index.points()];
    let moments = vec![C64::default(); c.channels];
    let message = diagonalize(&c, &c.points[0], &potential, &moments, None)
        .expect_err("must raise")
        .to_string();
    assert!(message.contains("diagonalize_with"), "{message}");
    assert!(restore(&ctx, &cuh_snapshot).is_ok());
}

#[test]
fn orthonormal_projector_filled_shell_snapshot_and_spinor_parity() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let opts = Options {
        tolerance: 1e-12,
        density_tolerance: 1e-11,
        width: 0.01 / HARTREE_EV,
        ..Default::default()
    };
    let mut raw_c = load(&ctx, "cuh_7");
    with_u(&mut raw_c, 4.0);
    let raw_res = raw_c.solve(&opts).unwrap();
    assert!(raw_res.converged);

    let mut ortho_c = load(&ctx, "cuh_7");
    with_u(&mut ortho_c, 4.0);
    ortho_c.hubbard.as_mut().unwrap().projector = mandacaru_models::hubbard::Projector::Orthonormal;

    // 1. Snapshot JSON round-trip preserves projector="orthonormal" (and omits it for default "raw").
    let raw_json = raw_c.hubbard.as_ref().unwrap().to_json();
    assert!(raw_json.get("projector").is_none());
    let ortho_json = ortho_c.hubbard.as_ref().unwrap().to_json();
    assert_eq!(ortho_json["projector"], "orthonormal");
    let parsed = mandacaru_periodic::hubbard::Spec::parse(
        &ortho_json,
        ortho_c.p,
        ortho_c.spins,
        ortho_c.spinor,
        mandacaru_math::storage::Precision::Float64,
    )
    .unwrap()
    .unwrap();
    assert_eq!(
        parsed.projector,
        mandacaru_models::hubbard::Projector::Orthonormal
    );

    // 2. Filled-shell occupation on CuH crystal: orthonormal approaches 1.0 (closer than raw).
    let ortho_res = ortho_c.solve(&opts).unwrap();
    assert!(ortho_res.converged);
    let raw_occ = raw_res.hubbard.as_ref().unwrap().occupation_trace(0, 0, 5) / 5.0;
    let ortho_occ = ortho_res
        .hubbard
        .as_ref()
        .unwrap()
        .occupation_trace(0, 0, 5)
        / 5.0;
    assert!(
        (1.0 - ortho_occ).abs() < (1.0 - raw_occ).abs(),
        "crystal orthonormal filled-shell occ ({ortho_occ:.6}) must be closer to 1 than raw ({raw_occ:.6})"
    );
    assert!(
        ortho_occ > 0.95 && ortho_occ <= 1.0 + 1e-10,
        "crystal orthonormal filled-shell occ must approach 1.0, got {ortho_occ:.6} (raw {raw_occ:.6})"
    );

    // 3. Collinear vs spinor parity (< 1e-12) for orthonormal projector on a crystal (zero SOC).
    let datasets: Vec<_> = ["Cu", "H"]
        .iter()
        .map(|s| std::sync::Arc::new(crate::setup_shells_support::dataset(&ctx, "lda-fr", s)))
        .collect();
    let input = mandacaru_periodic::setup::SetupInput {
        mesh: None,
        recipes: None,
        projector_basis: "raw".into(),
        lattice: nalgebra::Matrix3::from_diagonal(&nalgebra::Vector3::new(7.5, 7.5, 7.5)),
        grid_shape: [18, 18, 18],
        atoms: vec![
            mandacaru_periodic::setup::AtomSpec {
                species: 0,
                symbol: "Cu".into(),
                fractional: [0.15, 0.2, 0.2],
                moment: 0.0,
            },
            mandacaru_periodic::setup::AtomSpec {
                species: 1,
                symbol: "H".into(),
                fractional: [0.50, 0.2, 0.2],
                moment: 0.0,
            },
        ],
        kpoints_frac: vec![[0.0, 0.0, 0.0]],
        weights: vec![1.0],
        functional: "lda".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: true,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: None,
        hubbard_u: Some(
            mandacaru_models::hubbard_request::Request::parse(
                r#"{"Cu": {"l": "d", "U": 4.0, "projector": "orthonormal"}}"#,
            )
            .unwrap(),
        ),
        charge: None,
    };
    let mut spinor_c = mandacaru_periodic::setup::create_setup(&ctx, input, datasets)
        .unwrap()
        .build(&ctx)
        .unwrap();
    for point in &mut spinor_c.points {
        if let Some(so) = &mut point.spin_orbit {
            so.fill(C64::default());
        }
    }
    let tmp_path = std::env::temp_dir().join(format!(
        "mandacaru_ortho_parity_{}.json",
        std::process::id()
    ));
    spinor_c.save(tmp_path.to_str().unwrap()).unwrap();
    let raw_str = std::fs::read_to_string(&tmp_path).unwrap();
    let _ = std::fs::remove_file(&tmp_path);
    let mut col_json: Value = serde_json::from_str(&raw_str).unwrap();
    let n_pts = col_json["grid"]["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .product::<usize>();
    col_json["spinor"] = serde_json::json!(false);
    col_json["time_reversal"] = serde_json::json!(false);
    col_json["spins"] = serde_json::json!(1);
    col_json["initial_m"] = serde_json::json!(vec![0.0; n_pts]);
    for point in col_json["kpoints"].as_array_mut().unwrap() {
        point.as_object_mut().unwrap().remove("spin_orbit");
    }
    let col_pair_c = Crystal::from_json(&ctx, &col_json.to_string()).unwrap();
    let col_pair_res = col_pair_c.solve(&opts).unwrap();
    let spinor_res = spinor_c.solve(&opts).unwrap();
    assert!(col_pair_res.converged && spinor_res.converged);
    let e_diff = (spinor_res.free_energy - col_pair_res.free_energy).abs();
    assert!(
        e_diff < 1e-12,
        "crystal collinear vs spinor orthonormal free energy parity: {e_diff:.3e}"
    );
    let col_pair_occ = col_pair_res
        .hubbard
        .as_ref()
        .unwrap()
        .occupation_trace(0, 0, 5)
        / 5.0;
    let spinor_occ = spinor_res
        .hubbard
        .as_ref()
        .unwrap()
        .occupation_trace(0, 0, 5)
        / 10.0;
    let occ_diff = (spinor_occ - col_pair_occ).abs();
    assert!(
        occ_diff < 1e-12,
        "crystal collinear vs spinor orthonormal occupation parity: {occ_diff:.3e}"
    );
}

#[test]
fn float32_crystal_dft_plus_u_matches_float64() {
    let ctx = context();
    let datasets: Vec<_> = ["Cu", "H"]
        .iter()
        .map(|s| std::sync::Arc::new(crate::setup_shells_support::dataset(&ctx, "lda-sr", s)))
        .collect();
    let opts = Options {
        width: 0.05 / HARTREE_EV,
        ..Default::default()
    };
    for (label, spec) in [
        (
            "dudarev",
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "dudarev"}}"#,
        ),
        (
            "liechtenstein",
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "liechtenstein"}}"#,
        ),
        (
            "amf",
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.5, "form": "amf"}}"#,
        ),
        (
            "orthonormal",
            r#"{"Cu": {"l": "d", "U": 4.0, "J": 0.0, "projector": "orthonormal"}}"#,
        ),
    ] {
        let build = |precision: &str| {
            let input = mandacaru_periodic::setup::SetupInput {
                mesh: None,
                recipes: None,
                projector_basis: "raw".into(),
                lattice: nalgebra::Matrix3::from_diagonal(&nalgebra::Vector3::new(7.5, 7.5, 7.5)),
                grid_shape: [16, 16, 16],
                atoms: vec![
                    mandacaru_periodic::setup::AtomSpec {
                        species: 0,
                        symbol: "Cu".into(),
                        fractional: [0.15, 0.2, 0.2],
                        moment: 0.0,
                    },
                    mandacaru_periodic::setup::AtomSpec {
                        species: 1,
                        symbol: "H".into(),
                        fractional: [0.50, 0.2, 0.2],
                        moment: 0.0,
                    },
                ],
                kpoints_frac: vec![[0.0, 0.0, 0.0]],
                weights: vec![1.0],
                functional: "lda".into(),
                precision: precision.into(),
                basis_size: "SZ".into(),
                spinor: false,
                spin: false,
                symmetry: false,
                collinear: Default::default(),
                filter_cutoff: None,
                sigma: None,
                dataset_files: None,
                hubbard_u: Some(mandacaru_models::hubbard_request::Request::parse(spec).unwrap()),
                charge: None,
            };
            let setup =
                mandacaru_periodic::setup::create_setup(&ctx, input, datasets.clone()).unwrap();
            if precision == "float32" {
                let res = setup.build_in::<f32>(&ctx).unwrap().solve(&opts).unwrap();
                assert!(res.converged, "{label} {precision} did not converge");
                f64::from(res.free_energy)
            } else {
                let res = setup.build(&ctx).unwrap().solve(&opts).unwrap();
                assert!(res.converged, "{label} {precision} did not converge");
                res.free_energy
            }
        };
        let e64 = build("float64");
        let e32 = build("float32");
        let de = (e32 - e64).abs();
        // The energy float32 arithmetic resolves at this size: the SCF runs in float32 and the
        // free energy is a sum of terms of the size of the total (-197 Ha), 16 float32 epsilons
        // of it. The Hartree sum over the grid is compensated (`Accumulator`): its plain float32
        // sum gave 1.4e-3 Ha (60 epsilons), the compensated one 8.4e-5 Ha (3.5).
        let resolved = 16.0 * f64::from(f32::EPSILON) * e64.abs();
        println!(
            "{label} crystal |dE| = {de:.3e} Ha ({:.1} float32 epsilons of |E|; float32 resolves {resolved:.3e} Ha)",
            de / (f64::from(f32::EPSILON) * e64.abs())
        );
        assert!(
            de < resolved.max(1e-5),
            "{label} crystal |dE| = {de:.3e} Ha"
        );
    }
}
