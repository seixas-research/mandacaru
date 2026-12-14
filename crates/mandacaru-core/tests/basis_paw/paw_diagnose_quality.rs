//! The verification gates of `paw::diagnose::quality`, each with a bad case it must catch and a
//! good one it must pass. The bad cases are generated here from the default recipe with one stated
//! change, so a control does not depend on the shipped library (which the gates are used to
//! improve); the good cases are shipped files the gates measured clean:
//!
//! - hardness and working spacing: copper with its 3d forced into a 1.0 Bohr sphere (as compact as
//!   the shipped pbe-sr Br 3d that moved HBr by 186 eV) against shipped pbe-sr O (0.017 Ha, working
//!   spacing 0.15 A) and Cl
//!   (0.20 A; HCl moves 5 meV between 0.20 and 0.15 A, the measured outcome the tolerance is
//!   calibrated on);
//! - sphere against bond: oxygen with 2.0 Bohr spheres against a 0.96 A O-H bond (1.81 Bohr), the
//!   shipped O (1.45 Bohr) against the same bond;
//! - sr/fr partition: sodium without its 2s2p semicore against sodium with it, and shipped pbe-sr
//!   against pbe-fr O;
//! - a bound all-electron level in a channel without projectors: oxygen with its p channel removed
//!   from the smooth view misses the occupied 2p (-0.33 Ha), which the local potential alone does
//!   not bind; the intact oxygen does not;
//! - defects a stale record does not store, on synthetic records.
use crate::paw_diagnose_support;

use mandacaru_models::{atom::Atom, relativity::Treatment};
use mandacaru_paw::{
    diagnose::quality::partition_mismatch, diagnose::quality::sphere_reach,
    diagnose::quality::unprojected_missing_states, diagnose::quality::unrecorded_defects,
    diagnose::reference::AllElectron, diagnose::view::Smooth, generate::generate_with_atom,
    generate::recipe::Cutoffs, generate::recipe::Recipe, generate::reference::solve_reference,
    record::Defects, record::PawDataset,
};
use paw_diagnose_support::*;

const BOHR_PER_ANGSTROM: f64 = 1. / 0.529177210903;

/// A dataset of `symbol` (LDA, scalar-relativistic) from the default recipe with `change`
/// applied, the first construction (no search), and the atom it was built on.
fn generated(
    ctx: &mandacaru_math::Context,
    symbol: &str,
    change: impl FnOnce(&mut Recipe),
) -> (PawDataset, Atom) {
    let mut recipe = Recipe::for_dataset(symbol, "lda", Treatment::Scalar).unwrap();
    change(&mut recipe);
    let atom = solve_reference(ctx, &recipe).unwrap();
    let dataset = generate_with_atom(ctx, &recipe, &atom).unwrap().dataset;
    (dataset, atom)
}

#[test]
fn sphere_reach_finds_a_neighbor_nucleus_inside_a_wide_sphere() {
    let ctx = context();
    let o_h = 0.96 * BOHR_PER_ANGSTROM;
    let (wide, _) = generated(&ctx, "O", |r| r.cutoffs = Cutoffs::Uniform(2.0));
    let reach = sphere_reach(&wide, o_h).expect("a 2.0 Bohr sphere holds the H of O-H");
    eprintln!("O at 2.0 Bohr: widest sphere {reach:.3} Bohr against O-H {o_h:.3} Bohr");
    let o = read(&ctx, &dataset_path("lda-sr", "O"));
    assert!(sphere_reach(&o, o_h).is_none());
    // The per-element gate: oxygen's own bond to hydrogen is 0.97 Angstrom (Cordero radii 0.66 +
    // 0.31), inside the 2.0 Bohr sphere and outside the shipped 1.45 Bohr one.
    use mandacaru_paw::{diagnose::quality::shortest_bond, diagnose::quality::sphere_against_bond};
    let bond = shortest_bond(8).unwrap();
    assert!((bond - 0.97 * BOHR_PER_ANGSTROM).abs() < 1e-9, "{bond}");
    let (widest, against) = sphere_against_bond(&wide).expect("the O-H nucleus is inside");
    assert!(
        (widest - 2.0).abs() < 1e-3 && against == bond,
        "{widest} {against}"
    );
    assert!(sphere_against_bond(&o).is_none());
}

#[test]
fn an_element_holds_its_hydride_homonuclear_and_oxide_bonds() {
    use mandacaru_paw::diagnose::quality::bonds;
    let angstrom = |list: &[(&'static str, f64)], kind: &str| {
        list.iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, b)| b / BOHR_PER_ANGSTROM)
    };
    // Nitrogen's own triple bond (N2 1.098 Angstrom) is far shorter than twice its covalent
    // radius (1.42); its bond to hydrogen is NH 1.036.
    let n = bonds(7);
    assert!((angstrom(&n, "homonuclear").unwrap() - 1.098).abs() < 1e-9);
    assert!((angstrom(&n, "hydride").unwrap() - 1.036).abs() < 1e-9);
    assert!((angstrom(&n, "oxide").unwrap() - 1.151).abs() < 1e-9);
    // An element the table lacks falls back on the covalent radii: copper 1.32 Angstrom.
    let cu = bonds(29);
    assert!((angstrom(&cu, "homonuclear").unwrap() - 2.64).abs() < 1e-9);
    assert!((angstrom(&cu, "oxide").unwrap() - 1.98).abs() < 1e-9);
    // A noble gas has no bond with itself, and nothing past Z = 96 has a bond list.
    assert!(angstrom(&bonds(10), "homonuclear").is_none());
    assert!(bonds(97).is_empty());
}

#[test]
fn partition_mismatch_and_unprojected_missing_states_on_sodium_without_its_semicore() {
    let ctx = context();
    let (with, atom_with) = generated(&ctx, "Na", |_| {});
    let (without, atom_without) = generated(&ctx, "Na", |r| r.semicore_subshells.clear());
    let message = partition_mismatch(&with, &without).expect("the partitions differ");
    eprintln!("{message}");
    let o_sr = read(&ctx, &dataset_path("pbe-sr", "O"));
    let o_fr = read(&ctx, &dataset_path("pbe-fr", "O"));
    assert_eq!(partition_mismatch(&o_sr, &o_fr), None);
    assert!(partition_mismatch(&o_sr, &with).is_some());
    drop((atom_with, atom_without));
}

#[test]
fn a_bound_level_in_a_channel_without_projectors_is_a_missing_state() {
    let ctx = context();
    let (o, atom) = generated(&ctx, "O", |_| {});
    let intact = Smooth::scalar(&ctx, &o).unwrap();
    let ae = AllElectron::new(
        &atom,
        o.atomic_number as u8,
        &intact.frozen,
        &intact.semicore,
    );
    let complete = unprojected_missing_states(&intact, &ae).unwrap();
    let mut removed = Smooth::scalar(&ctx, &o).unwrap();
    removed.channels.retain(|key, _| key.l != 1);
    let lacking = unprojected_missing_states(&removed, &ae).unwrap();
    eprintln!("O intact: {complete:?}; without its p channel: {lacking:?}");
    assert!(complete.is_empty(), "{complete:?}");
    let offset = *lacking.get(&1).expect("the 2p is missed");
    assert!(offset.abs() > 10. * 1e-2, "{offset}");
}

#[test]
fn unrecorded_defects_are_what_the_fresh_diagnosis_adds() {
    let stored = Defects {
        phases: [(0, [0.06, 0.1])].into_iter().collect(),
        ..Defects::default()
    };
    let fresh = Defects {
        phases: [(0, [0.07, 0.1]), (3, [0.445, 0.5])].into_iter().collect(),
        s_miss: Some(1.2),
        ..Defects::default()
    };
    let extra = unrecorded_defects(&stored, &fresh);
    assert_eq!(extra.phases.keys().copied().collect::<Vec<_>>(), vec![3]);
    assert_eq!(extra.s_miss, Some(1.2));
    assert_eq!(unrecorded_defects(&fresh, &fresh), Defects::default());
}

/// `kinetic_above` at the dataset's own `q_cut` is the residual the generator stored: the same
/// transform of the same expansion, read back from the file (the tail on the stored grid).
#[test]
fn the_kinetic_energy_above_q_cut_is_the_stored_residual() {
    use mandacaru_paw::diagnose::quality::kinetic_above;
    let ctx = context();
    for (set, element, l) in [
        ("pbe-sr", "O", 1usize),
        ("pbe-sr", "Br", 2),
        ("lda-sr", "Gd", 3),
    ] {
        let ds = read(&ctx, &dataset_path(set, element));
        let channel = &ds.channels[&(l as u32)];
        let stored = channel.residual_kinetic.data()[0];
        let ours = kinetic_above(&ctx, &ds, l, 0, ds.q_cut).unwrap();
        eprintln!("{set} {element} l={l}: stored {stored:.6e}, recomputed {ours:.6e}");
        assert!(
            (ours - stored).abs() <= 1e-3 * stored.abs().max(1e-4),
            "{ours} vs {stored}"
        );
    }
}
