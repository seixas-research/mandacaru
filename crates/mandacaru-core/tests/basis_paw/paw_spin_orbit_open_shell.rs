//! Gate G13 on an open shell (`paw::engine_spin_orbit::assign_wide`, `matched_dirac`,
//! `validate::spin_orbit::row_of`): the open `d` or `f` shell of a neutral atom is measured at the
//! Fermi-Dirac width `OPEN_SHELL_WIDTH`, where it is spherical, against the all-electron Dirac atom
//! with the engine's electron count in the shell. The tests pin the pair the wide atom's levels give
//! (levels as the engine returned them for cobalt and europium), the comparator's dependence on
//! the count and the verdict of the row; the engine's SCF itself is gated on the library in
//! `paw_validate`.
//! Needs `MANDACARU_PAW_PATH` for a Dirac record (`lda-fr/Co`).
use mandacaru_math::Context;
use mandacaru_models::{
    atom::{solve_model, Atom, AtomModel, AtomOptions},
    configuration::JShares,
    relativity::Treatment,
};
use mandacaru_paw::{
    atom_scf::{clusters, Level},
    engine_spin_orbit::{assign_wide, matched_dirac, reference_options, Splitting, MULTIPLET},
    record::PawDataset,
    validate::{report::Status, spin_orbit::row_of},
};

const EV: f64 = 1. / 27.211_386_245_988;

fn cobalt(ctx: &Context) -> PawDataset {
    let root = std::env::var("MANDACARU_PAW_PATH")
        .expect("MANDACARU_PAW_PATH names the library with an lda-fr set");
    let path = std::path::Path::new(&root)
        .join("lda-fr")
        .join("Co.parquet");
    PawDataset::read(ctx, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// A level of the shells of angular momentum `l`, as the engine labels it.
fn level(energy: f64, occupation: f64, l: usize) -> Level {
    let mut character = [0.; 4];
    character[l] = 1.;
    Level {
        energy,
        occupation,
        character,
    }
}

#[test]
fn the_pair_of_a_shell_is_found_by_its_place_among_the_levels_of_its_l_whatever_its_size() {
    // Cobalt at 3 eV as the engine gave it: the 3d3/2 quartet and the 3d5/2 sextet at 0.7 and
    // 0.7 of an electron per state, the 4s doublet above them, then the empty 4p levels.
    let mut levels = vec![level(-0.18937, 0.7445, 2); 4];
    levels.extend([level(-0.18238, 0.7323, 2); 6]);
    levels.extend([level(-0.15187, 0.6747, 0); 2]);
    levels.extend([level(0.28194, 0.039, 1); 2]);
    levels.extend([level(0.30346, 0.0323, 1); 4]);
    let groups = clusters(&levels, MULTIPLET);
    let (split, electrons) = assign_wide(&groups, 2, 1)[0].expect("the d pair");
    assert!((split - 0.00699).abs() < 1e-9, "{split}");
    assert!((electrons - (4. * 0.7445 + 6. * 0.7323)).abs() < 1e-9);
    // The empty 4p doublet and quartet are the p pair of the atom, found by their place whatever
    // their occupation; a shell the atom has no levels of has none.
    let (split, _) = assign_wide(&groups, 1, 1)[0].expect("the p pair");
    assert!((split - (0.30346 - 0.28194)).abs() < 1e-9, "{split}");
    assert_eq!(assign_wide(&groups, 3, 1), vec![None]);

    // Europium 4f at 3 eV with the coupling as built: a sextet 0.06 eV under an octet, a splitting
    // eleven times smaller than the Dirac one. It is a pair all the same, so the calibration can
    // close it and the gate can fail it.
    let mut f = vec![level(-0.12943, 0.4122, 3); 6];
    f.extend([level(-0.12943 + 0.06 * EV, 0.4074, 3); 8]);
    f.extend([level(-0.10216, 0.3541, 0); 2]);
    let groups = clusters(&f, MULTIPLET);
    let (split, electrons) = assign_wide(&groups, 3, 1)[0].expect("the f pair");
    assert!((split - 0.06 * EV).abs() < 1e-9, "{split}");
    assert!((electrons - (6. * 0.4122 + 8. * 0.4074)).abs() < 1e-9);

    // Holmium: a full 5p3/2 quartet 1.9 eV under the open 4f5/2 sextet has the degeneracies of a
    // d pair and is not one; the 5d pair above the f shell is, and the f pair is the f one.
    let mut ho = vec![level(-0.30, 0.98, 1); 4];
    ho.extend([level(-0.30 + 1.9 * EV, 0.45, 3); 6]);
    ho.extend([level(-0.20, 0.40, 3); 8]);
    let groups = clusters(&ho, MULTIPLET);
    assert_eq!(assign_wide(&groups, 2, 1), vec![None]);
    let (split, _) = assign_wide(&groups, 3, 1)[0].expect("the 4f pair");
    assert!((split - (-0.20 + 0.30 - 1.9 * EV)).abs() < 1e-9, "{split}");
    ho.extend([level(-0.04, 0.23, 2); 4]);
    ho.extend([level(-0.04 + 0.2 * EV, 0.22, 2); 6]);
    let (split, _) = assign_wide(&clusters(&ho, MULTIPLET), 2, 1)[0].expect("the 5d pair");
    assert!((split - 0.2 * EV).abs() < 1e-9, "{split}");

    // An empty shell (thorium 5f) is the pair at its place, whatever its occupation.
    let mut empty = vec![level(-0.2, 0.0, 3); 6];
    empty.extend([level(-0.19, 0.0, 3); 8]);
    let (split, electrons) = assign_wide(&clusters(&empty, MULTIPLET), 3, 1)[0].expect("pair");
    assert!(
        (split - 0.01).abs() < 1e-9 && electrons == 0.,
        "{split} {electrons}"
    );
}

#[test]
fn the_all_electron_comparator_follows_the_electron_count_of_the_shell() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let ds = cobalt(&ctx);
    // A coarse radial grid keeps the three all-electron atoms fast; the splitting's dependence on
    // the count does not need the generator's grid.
    let mut options: AtomOptions = reference_options(&ds).unwrap();
    options.points = 3000;
    let atom: Atom = solve_model(
        &ctx,
        27,
        &options,
        &AtomModel {
            functional: ds.xc.clone(),
            relativity: Treatment::Scalar,
            j_shares: JShares::Proportional,
        },
        None,
        None,
    )
    .unwrap();
    let d = atom
        .occupations
        .iter()
        .find(|s| (s.0, s.1) == (3, 2))
        .unwrap()
        .2;
    let at = |electrons: f64| {
        matched_dirac(&ctx, &ds, &atom, &options, 2, 0, electrons)
            .unwrap()
            .expect("the 3d shell")
    };
    let (own, more) = (at(d), at(d + 0.4));
    assert!(
        own / EV > 0.1 && own / EV < 0.3,
        "the cobalt 3d splitting is about 0.19 eV: {} eV",
        own / EV
    );
    // More electrons in the shell screen it: the splitting falls, by a few percent for 0.4 of one.
    assert!(more < own && more > 0.9 * own, "{more} against {own}");
    // A shell the atom does not have gives no comparator.
    assert!(matched_dirac(&ctx, &ds, &atom, &options, 3, 0, 1.)
        .unwrap()
        .is_none());
}

#[test]
fn a_row_of_the_wide_measurement_is_a_verdict_and_a_neutral_open_shell_is_reported() {
    let splitting = |engine: Option<f64>, wide: bool| Splitting {
        l: 2,
        state: 0,
        engine,
        dirac: 0.1 * EV,
        width: if wide { 3. } else { 0.02 },
        fractional: !wide,
        wide,
        recorded: wide.then_some(0.11 * EV),
    };
    let pass = row_of(&splitting(Some(0.101 * EV), true), None, true);
    assert_eq!(pass.status, Status::Pass, "{}", pass.detail);
    assert!(
        pass.detail.contains("open shell measured"),
        "{}",
        pass.detail
    );
    // Between the all-electron value (0.1) and the record's (0.11) is a pass, 7 percent over the
    // record is not.
    let between = row_of(&splitting(Some(0.108 * EV), true), None, true);
    assert_eq!(between.status, Status::Pass, "{}", between.detail);
    let fail = row_of(&splitting(Some(0.14 * EV), true), None, true);
    assert_eq!(fail.status, Status::Fail, "{}", fail.detail);
    // The same numbers at a narrow width of a fractionally filled open shell are reported.
    let narrow = row_of(&splitting(Some(0.14 * EV), false), None, true);
    assert_eq!(narrow.status, Status::Reported);
    let gap = row_of(&splitting(None, false), None, true);
    assert!(gap.value.is_none() && gap.status == Status::Reported);
}
