//! The all-electron references of the generator are states of the atom it solved: a bound
//! reference lies on the atom's own eigenvalue (scalar-relativistic and Dirac), and the
//! scattering wave at that eigenvalue is its wave. The relativistic atom is solved on the mapped
//! grid of `radial_grid`, whose core the uniform recipe grid does not resolve, so the references
//! solve the same operator on the same grid from the atom's own potential at its nodes
//! (`Atom::mapped_screening`); given only the uniform-grid potential they miss the level by
//! 1e-4 Ha (gold) and more.
use mandacaru_math::Context;
use mandacaru_models::numerov::{bound_level, bound_state};
use mandacaru_models::{
    atom::{self, Atom, AtomModel, AtomOptions},
    configuration::JShares,
    relativity::Treatment,
};
use mandacaru_paw::pseudize::{bound_reference, scattering_reference, Equation};

const CARBON: [(usize, usize, f64); 3] = [(1, 0, 2.), (2, 0, 2.), (2, 1, 2.)];
const OXYGEN: [(usize, usize, f64); 3] = [(1, 0, 2.), (2, 0, 2.), (2, 1, 4.)];
const NEON: [(usize, usize, f64); 3] = [(1, 0, 2.), (2, 0, 2.), (2, 1, 6.)];
const COPPER: [(usize, usize, f64); 7] = [
    (1, 0, 2.),
    (2, 0, 2.),
    (2, 1, 6.),
    (3, 0, 2.),
    (3, 1, 6.),
    (3, 2, 10.),
    (4, 0, 1.),
];
const GOLD: [(usize, usize, f64); 14] = [
    (1, 0, 2.),
    (2, 0, 2.),
    (2, 1, 6.),
    (3, 0, 2.),
    (3, 1, 6.),
    (3, 2, 10.),
    (4, 0, 2.),
    (4, 1, 6.),
    (4, 2, 10.),
    (4, 3, 14.),
    (5, 0, 2.),
    (5, 1, 6.),
    (5, 2, 10.),
    (6, 0, 1.),
];

fn context() -> Context {
    Context::new(Some(1), 1 << 31).unwrap()
}

fn solve(
    (z, functional): (u8, &str),
    treatment: Treatment,
    points: usize,
    shells: &[(usize, usize, f64)],
) -> Atom {
    let atom = atom::solve_model(
        &context(),
        z,
        &AtomOptions {
            points,
            r_max: 30.,
            max_iterations: 300,
            tolerance: 1e-8,
            mixing: 0.3,
        },
        &AtomModel {
            functional: functional.to_string(),
            relativity: treatment,
            j_shares: JShares::Proportional,
        },
        Some(shells),
        None,
    )
    .unwrap();
    assert!(atom.converged, "Z={z} {treatment:?}");
    atom
}

/// `(l, kappa, level)` of every occupied state of the atom.
fn states(atom: &Atom) -> Vec<(usize, Option<i32>, f64)> {
    if atom.relativity == Treatment::Dirac {
        atom.j_states
            .iter()
            .map(|s| (s.l, Some(s.kappa), s.eigenvalue))
            .collect()
    } else {
        atom.occupations
            .iter()
            .zip(&atom.eigenvalues)
            .map(|(o, e)| (o.1, None, *e))
            .collect()
    }
}

/// The worst `|level of the reference - level of the atom|` over the occupied states, with the
/// equation of the generator (`with_screening`) or with the uniform-grid potential alone.
fn worst_gap(atom: &Atom, z: u8, with_screening: bool) -> f64 {
    let ctx = context();
    states(atom)
        .into_iter()
        .map(|(l, kappa, level)| {
            let equation = Equation {
                treatment: atom.relativity,
                kappa,
                z: z as f64,
                screening: atom.mapped_screening().filter(|_| with_screening),
            };
            let (_, energy) = bound_reference(
                &ctx,
                atom.r.as_slice(),
                atom.effective.as_slice(),
                l,
                level,
                &equation,
                Some(0.05),
            )
            .unwrap();
            (energy - level).abs()
        })
        .fold(0., f64::max)
}

#[test]
fn light_atom_references_lie_on_the_levels_of_their_atom() {
    // Measured: 1e-9 to 2e-9 Ha (scalar and Dirac); on the uniform grid 5e-5 to 9e-5 (1s) and
    // 4e-6 (2p).
    for (z, functional, points, shells) in [
        (6, "pbe", 4500, &CARBON[..]),
        (8, "pbe", 6000, &OXYGEN[..]),
        (10, "lda", 7500, &NEON[..]),
    ] {
        for treatment in [Treatment::Scalar, Treatment::Dirac] {
            let atom = solve((z, functional), treatment, points, shells);
            let gap = worst_gap(&atom, z, true);
            assert!(gap < 1e-6, "Z={z} {treatment:?}: {gap:e} Ha");
        }
    }
}

#[test]
fn copper_references_lie_on_the_levels_of_their_atom() {
    // Measured at 14500 points: 7e-9 Ha (scalar), 9e-9 (Dirac); on the uniform grid 3d is 0.26
    // mHa away and 4s 30 microhartree.
    for treatment in [Treatment::Scalar, Treatment::Dirac] {
        let atom = solve((29, "lda"), treatment, 7250, &COPPER);
        let gap = worst_gap(&atom, 29, true);
        assert!(gap < 1e-6, "{treatment:?}: {gap:e} Ha");
    }
}

#[test]
fn gold_references_lie_on_the_levels_of_their_atom_and_not_on_those_of_its_uniform_grid() {
    // Measured at 18000 points: 4e-8 Ha (scalar), 2e-8 (Dirac); without the atom's own potential
    // 1.4 Ha for the 1s and 0.5 mHa for the 6s.
    for treatment in [Treatment::Scalar, Treatment::Dirac] {
        let atom = solve((79, "lda"), treatment, 6000, &GOLD);
        let gap = worst_gap(&atom, 79, true);
        assert!(gap < 1e-6, "{treatment:?}: {gap:e} Ha");
        let blind = worst_gap(&atom, 79, false);
        assert!(blind > 1e-3, "{treatment:?}: {blind:e} Ha");
    }
}

#[test]
fn the_scattering_wave_at_a_level_of_the_atom_is_its_orbital() {
    // The 3d of copper: the wave integrated outward at the atom's level has the shape of the
    // bound reference over the whole valence region (out to 3 Bohr, the outward integration
    // grows away from the bound state beyond it).
    let ctx = context();
    let atom = solve((29, "lda"), Treatment::Scalar, 7250, &COPPER);
    let (l, level) = (2, atom.eigenvalues[5]);
    let equation = Equation {
        treatment: Treatment::Scalar,
        kappa: None,
        z: 29.,
        screening: atom.mapped_screening(),
    };
    let (r, v) = (atom.r.as_slice(), atom.effective.as_slice());
    let (bound, _) = bound_reference(&ctx, r, v, l, level, &equation, Some(0.05)).unwrap();
    let wave = scattering_reference(&ctx, r, v, l, level, &equation, 3.).unwrap();
    let inside = r.partition_point(|x| *x <= 3.);
    let ratio = |i: usize| wave[i] / bound[i];
    let reference = ratio(inside / 2);
    for i in (inside / 20)..inside {
        assert!(
            (ratio(i) / reference - 1.).abs() < 1e-4,
            "r = {}: {}",
            r[i],
            ratio(i) / reference - 1.
        );
    }
}

#[test]
fn the_level_of_an_empty_channel_is_that_of_the_operator_of_the_atom() {
    // The lowest level with `nodes` nodes of copper's own scalar-relativistic operator: the 3d
    // (no node) is the atom's eigenvalue, and the empty 4p (two nodes) is the state the bound
    // search finds around it. Measured: 3d 1e-9 Ha, 4p 2e-9 Ha.
    let ctx = context();
    let atom = solve((29, "lda"), Treatment::Scalar, 7250, &COPPER);
    let level = |l, nodes| {
        bound_level(
            &ctx,
            (
                atom.r.as_slice(),
                atom.effective.as_slice(),
                atom.mapped_screening(),
            ),
            (l, nodes, 29.),
            (Treatment::Scalar, None),
        )
        .unwrap()
    };
    let d = level(2, 0);
    assert!((d - atom.eigenvalues[5]).abs() < 1e-6, "3d: {d}");
    let p = level(1, 2);
    assert!((-0.2..0.).contains(&p), "4p: {p}");
    let (_, found) = bound_state(
        &ctx,
        atom.r.as_slice(),
        atom.effective.as_slice(),
        1,
        p,
        29.,
        0.01,
        Treatment::Scalar,
        None,
        atom.mapped_screening(),
    )
    .unwrap()
    .unwrap();
    assert!((found - p).abs() < 1e-6, "4p: {found} against {p}");
}
