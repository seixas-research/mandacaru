//! The `j` splitting of the isolated atom through the engine itself (gate G13).
//!
//! A Dirac PAW-LCAO dataset is the scalar (`j`-averaged) construction plus an `L.S` coupling on the
//! `j` branches' own projectors. The engine hands those projectors the scalar smooth waves of its
//! LCAO basis, whose inner shape is the scalar partial wave's, so a heavy `p` shell loses
//! 10-15 percent of the splitting the record's all-electron Dirac levels carry (bismuth 6p: 1.60 eV
//! from the engine against 1.836 eV in the record, the complete radial basis 1.79 eV). The loss is
//! a limit of the basis shape and of the self-consistent response of the atom, so it is measured
//! where it happens: in the engine's own isolated-atom spinor SCF ([`super::atom_scf`]).
//!
//! For every angular momentum `l` with a spin-orbit entry, every bound occupied reference (the
//! valence shell and a semicore shell of the same `l` alike) is compared: the splitting of the
//! engine's `j = l - 1/2` and `j = l + 1/2` multiplets (`2l` and `2l + 2` degenerate spinor states,
//! in the engine's energy zero, so only their difference means anything; a multiplet the box splits
//! is taken at its centroid) against the difference of the record's Dirac reference energies. The
//! pairs of multiplets with the right degeneracies whose lower member holds electrons, in ascending
//! energy, are the occupied references in ascending energy. The generator closes the difference by
//! scaling the stored coupling ([`super::generate::spin_orbit_scale`]) and the gate G13 holds the
//! result to [`RELATIVE`] or [`ABSOLUTE`].
//!
//! The engine's levels carry no quantum numbers, and multiplets with the degeneracies of a pair
//! are not always the shell's (the full `5p3/2` quartet 1.9 eV under the open `4f5/2` sextet of
//! holmium looks like a `d` pair), so each level carries its weight on the atom's orbitals of each
//! `l` ([`super::atom_scf::Level::character`]) and a shell takes its pair among the groups of its
//! own `l` only, by place ([`assign_wide`]). A reference that holds no electron (thorium 5f) is
//! the pair at its place, compared with the record's Dirac splitting of the same empty shell.
//!
//! An open `d` or `f` shell cannot be measured at the narrow Fermi-Dirac widths of the ladder: the
//! integer filling of the shell lets the SCF break the spherical symmetry (cobalt 3d with its
//! seven electrons puts four in the `e_g` pair of the cubic box and none in `t_2g`, 1.79 eV apart
//! with the spin-orbit coupling switched off as well as on; a europium 4f shell does the same), and
//! the `2l` and `2l + 2` groups the pair search finds are then the cubic ones, whose degeneracies
//! agree with the `j` multiplets' by accident of group theory. Such a shell is measured again on
//! the same atom at the width [`OPEN_SHELL_WIDTH`], where every state of the shell holds the same
//! fraction of an electron (the density is spherical, the cubic splitting is under 2 meV and the
//! coupling switched off collapses the shell to one level), and compared with the all-electron
//! Dirac atom filled with the engine's own electron count in the shell ([`matched_dirac`]): the
//! smearing moves electrons between `s`, `d` and `f`, and the splitting follows the count.
use super::{
    atom_scf::{clusters, not_converged, AtomSolver, Cluster, Controls, Levels},
    diagnose::reference::{recipe_of, reference_atom},
    generate::tables_elements::{REFERENCE_MAX_ITERATIONS, REFERENCE_MIXING, REFERENCE_TOLERANCE},
    invalid,
    record::PawDataset,
};
use mandacaru_math::{Context, Result};
use mandacaru_models::{
    atom::{solve_model, Atom, AtomModel, AtomOptions},
    configuration::JShares,
    relativity::Treatment,
};
use std::{
    collections::HashMap,
    sync::{Mutex, OnceLock},
};

/// A splitting within this fraction of the Dirac one, or within [`ABSOLUTE`], passes G13.
pub const RELATIVE: f64 = 0.02;
/// 10 meV in Hartree (the absolute floor of the gate).
pub const ABSOLUTE: f64 = 0.010 / 27.211_386_245_988;
/// Two spinor levels closer than this (6 meV, Hartree) are one `j` multiplet.
pub const MULTIPLET: f64 = 0.006 / 27.211_386_245_988;
/// An engine splitting outside this range of the Dirac one is a pair of levels that is not the
/// shell's, or a shell whose multiplets the jj filling of an open shell does not leave a spin-orbit
/// splitting (cobalt 3d: 0.36 eV against 0.19, the exchange of the fractionally filled d5/2): the
/// calibration of a shell the atom cannot measure would move the coupling the wrong way, so it
/// refuses.
const WRONG_PAIR: (f64, f64) = (0.6, 1.6);
/// The widest gap (0.4 eV, Hartree) between the groups of one `j` multiplet that the cubic box has split.
const SPAN: f64 = 0.4 / 27.211_386_245_988;
/// A multiplet occupied by less than this per state (the tail of the Fermi-Dirac smearing above
/// the Fermi level) does not hold the shell's electrons.
const OCCUPIED: f64 = 0.02;

/// The Fermi-Dirac width (eV) an open `d` or `f` shell is measured at: wide enough that every state
/// of the shell holds the same fraction of an electron whatever the cubic box does (cobalt 3d:
/// the splitting is 0.2241, 0.2242 and 0.2242 eV at 1.5, 3 and 5 eV), narrow enough that the
/// electrons of the shells next to it stay in the atom's valence.
pub const OPEN_SHELL_WIDTH: f64 = 3.0;
/// A reference holding fewer electrons than this is an empty shell of the record: the atom's own
/// levels of that shell are measured (their splitting is a property of the atom's potential, not of
/// an occupation), against the record's Dirac splitting of the same empty shell.
const EMPTY: f64 = 0.05;

/// One channel's splitting in the engine's atom and in the all-electron Dirac atom.
#[derive(Debug, Clone, Copy)]
pub struct Splitting {
    pub l: usize,
    /// Which reference of the channel the level is (its index among the references).
    pub state: usize,
    /// `E(j = l + 1/2) - E(j = l - 1/2)` of the engine's atom (Hartree); `None` when no pair of
    /// multiplets with the degeneracies `2l` and `2l + 2` holds electrons.
    pub engine: Option<f64>,
    /// The same difference of the Dirac reference energies of the record (Hartree).
    pub dirac: f64,
    /// Fermi-Dirac width (eV) of the SCF the engine splitting comes from.
    pub width: f64,
    /// A multiplet of the pair is fractionally filled (between [`OCCUPIED`] and one minus it).
    /// For a `d` or `f` shell the exchange of such a filling is part of the splitting the atom
    /// shows, which is then not the spin-orbit one ([`Splitting::unreliable`]).
    pub fractional: bool,
    /// Measured at [`OPEN_SHELL_WIDTH`] against the all-electron Dirac atom filled with the
    /// engine's electron count in the shell ([`matched_dirac`], which `dirac` then is): every state
    /// of the shell holds the same fraction of an electron, so the density is spherical and the
    /// pair is the spin-orbit one. The shell is judged, not reported.
    pub wide: bool,
    /// For a wide measurement, the record's Dirac splitting at the reference occupation of the
    /// shell (`dirac` is then the all-electron one at the engine's electron count). The frozen
    /// dataset follows a change of the shell's count only in part (its partial waves do not
    /// contract as the all-electron orbitals do: ytterbium 4f at 3 eV, 13.3 electrons, is 1.3982
    /// eV in the record, 1.5243 eV all-electron at that count, and 1.4159 eV in the engine; the
    /// narrow, integer-filled atom gives the record's 1.3982), so the engine value is judged
    /// against the interval the two comparators span ([`Splitting::miss`]).
    pub recorded: Option<f64>,
}

impl Splitting {
    /// An open `d` or `f` shell whose multiplets are fractionally filled at a narrow width: the
    /// engine's atom has broken the spherical symmetry (cobalt 3d: `e_g` filled, `t_2g` empty, 1.79
    /// eV apart with the coupling on or off), and the two groups the pair search finds are not the
    /// `j` multiplets. [`splittings_from`] measures such a shell again at [`OPEN_SHELL_WIDTH`]
    /// (`wide`), where the gate judges it; a shell it still shows as fractional is reported.
    pub fn unreliable(&self) -> bool {
        self.l >= 2 && self.fractional && !self.wide
    }

    /// How far the engine splitting is from what it is compared with, and the tolerance there:
    /// the distance (Hartree) to `dirac`, or for a wide measurement to the interval between
    /// `dirac` and `recorded` (zero inside it), and [`RELATIVE`] of the nearest edge or
    /// [`ABSOLUTE`]. `None` without an engine splitting.
    pub fn miss(&self) -> Option<(f64, f64)> {
        let engine = self.engine?;
        let (lo, hi) = match self.recorded.filter(|_| self.wide) {
            Some(r) => (self.dirac.min(r), self.dirac.max(r)),
            None => (self.dirac, self.dirac),
        };
        let edge = if engine < lo {
            lo
        } else if engine > hi {
            hi
        } else {
            lo
        };
        let distance = (engine - engine.clamp(lo, hi)).abs();
        Some((distance, (RELATIVE * edge.abs()).max(ABSOLUTE)))
    }

    /// Whether the engine splitting is within [`RELATIVE`] or [`ABSOLUTE`] of the Dirac one (of the
    /// interval of the two for a wide measurement).
    pub fn passes(&self) -> bool {
        self.miss()
            .is_some_and(|(distance, allowed)| distance <= allowed)
    }
}

/// Every bound occupied reference of every channel with a spin-orbit entry whose Dirac splitting
/// is at least [`ABSOLUTE`], `(l, state, Dirac splitting)`, ascending in `l` and in `state`.
fn shells(ds: &PawDataset) -> Result<Vec<(usize, usize, f64)>> {
    let mut out = Vec::new();
    for (&l, so) in &ds.spin_orbit {
        let channel = ds
            .channels
            .get(&l)
            .ok_or_else(|| invalid(format!("the record has no scalar channel l={l}")))?;
        let energies = channel.reference_energies.data();
        let occupations = channel.occupations.data();
        let branch = so.reference_energies.data();
        let count = branch.len() / 2;
        for state in 0..energies.len() {
            if !(occupations.get(state).is_some_and(|&o| o > 0.) && energies[state] < 0.) {
                continue;
            }
            if so.reference_energies.shape() != [2, count] || state >= count {
                return Err(invalid(format!(
                    "the spin-orbit entry l={l} has no branch reference {state}"
                )));
            }
            let dirac = branch[count + state] - branch[state];
            // A Dirac splitting under the absolute floor is inside the gate whatever the engine
            // gives, and the box splits a multiplet by about as much (boron 2p: 2 meV), so the
            // two multiplets cannot be told apart: the shell is not measured.
            if dirac.abs() >= ABSOLUTE {
                out.push((l as usize, state, dirac));
            }
        }
    }
    Ok(out)
}

/// The `want` spinor states of consecutive groups from `start` on, which are one `j` multiplet:
/// its centroid (count weighted, Hartree), its mean occupation and the index after it. The cubic
/// box splits `d5/2` into `4 + 2` and `f` multiplets into `4 + 2 (+ 2)`, so a multiplet is the run
/// of groups whose counts add up to `2j + 1`, each within [`SPAN`] of the one before.
fn multiplet(groups: &[Cluster], start: usize, want: usize) -> Option<(f64, f64, usize)> {
    let (mut count, mut weighted, mut occupied) = (0, 0., 0.);
    let mut next = start;
    while count < want {
        let group = groups.get(next)?;
        if next > start && group.energy - groups[next - 1].energy > SPAN {
            return None;
        }
        count += group.count;
        weighted += group.energy * group.count as f64;
        occupied += group.occupation * group.count as f64;
        next += 1;
    }
    (count == want).then(|| (weighted / want as f64, occupied / want as f64, next))
}

/// The engine's splitting of each shell of one `l`, `diracs` being the Dirac splittings of its
/// bound occupied references, lowest first. A pair is an occupied lower multiplet (`2l` states)
/// and an upper one (`2l + 2`) somewhere above it; the shells take the lower multiplets in
/// ascending order, and of the uppers a lower multiplet has the one whose splitting is nearest the
/// shell's Dirac one within [`WRONG_PAIR`] (an s level followed by a four-fold group,
/// or the next shell's pair, looks like a p or d pair: the splitting that is not within a factor
/// of [`WRONG_PAIR`] of the Dirac one is not the shell's; transition-metal `s` and `d` levels sit between
/// the multiplets of an `f` shell, so the upper multiplet is searched for, not assumed to be the
/// next one). A shell no pair fits gets `None`.
pub fn assign(groups: &[Cluster], l: usize, diracs: &[f64]) -> Vec<Option<(f64, bool)>> {
    // Only the levels of the shells of this `l` take part: a group of another `l` between the
    // multiplets does not break a pair, and cannot make one.
    let own: Vec<Cluster> = groups.iter().copied().filter(|g| g.of_shell(l)).collect();
    let groups = &own[..];
    let fractional = |occupation: f64| occupation > OCCUPIED && occupation < 1. - OCCUPIED;
    let lowers: Vec<(usize, f64, bool)> = (0..groups.len())
        .filter_map(|a| {
            let (centroid, occupation, next) = multiplet(groups, a, 2 * l)?;
            (occupation > OCCUPIED).then_some((next, centroid, fractional(occupation)))
        })
        .collect();
    let mut taken = 0;
    diracs
        .iter()
        .map(|&dirac| {
            for (i, &(next, lower, lower_open)) in lowers.iter().enumerate().skip(taken) {
                let best = (next..groups.len())
                    .filter_map(|j| {
                        multiplet(groups, j, 2 * l + 2)
                            .map(|u| (u.0 - lower, lower_open || fractional(u.1)))
                    })
                    .filter(|(splitting, _)| {
                        (WRONG_PAIR.0..WRONG_PAIR.1).contains(&(splitting / dirac))
                    })
                    .min_by(|x, y| {
                        (x.0 / dirac)
                            .ln()
                            .abs()
                            .total_cmp(&(y.0 / dirac).ln().abs())
                    });
                if best.is_some() {
                    taken = i + 1;
                    return best;
                }
            }
            None
        })
        .collect()
}

/// The pair of each shell of one `l`, `count` being the number of reference shells of that `l` the
/// dataset carries: the levels whose weight is on the orbitals of that `l` ([`Cluster::of_shell`])
/// give, in ascending energy, the pairs of a lower multiplet (`2l` states) and the upper one
/// (`2l + 2`) that follows it, and the shells take the lowest `count` of them, as
/// `(splitting, electrons in the pair)`. A shell is told by its place among the levels of its own
/// `l`, so a quartet of another shell with the degeneracies of a `d` pair is not taken for one, and
/// no occupation and no ratio to the Dirac splitting is asked for: an engine whose coupling is wrong
/// gives a measured splitting that fails the gate or that the calibration closes, instead of a
/// pair that is not found. A shell the atom has no pair for is `None`.
pub fn assign_wide(groups: &[Cluster], l: usize, count: usize) -> Vec<Option<(f64, f64)>> {
    let own: Vec<Cluster> = groups.iter().copied().filter(|g| g.of_shell(l)).collect();
    let mut out = Vec::with_capacity(count);
    let mut a = 0;
    while a < own.len() && out.len() < count {
        let pair = multiplet(&own, a, 2 * l).and_then(|(lower, occupation, next)| {
            let (upper, upper_occupation, after) = multiplet(&own, next, 2 * l + 2)?;
            let electrons = (2 * l) as f64 * occupation + (2 * l + 2) as f64 * upper_occupation;
            Some((upper - lower, electrons, after))
        });
        match pair {
            Some((splitting, electrons, after)) => {
                out.push(Some((splitting, electrons)));
                a = after;
            }
            None => a += 1,
        }
    }
    out.resize(count, None);
    out
}

/// The electrons of the record's reference `state` of channel `l`.
fn reference_occupation(ds: &PawDataset, l: usize, state: usize) -> f64 {
    ds.channels
        .get(&(l as u32))
        .and_then(|c| c.occupations.data().get(state).copied())
        .unwrap_or(0.)
}

/// The splittings of the levels `atom` an SCF gave for `ds`, one per shell of [`shells`]
/// ([`assign`] per `l`).
pub fn from_levels(ds: &PawDataset, atom: &Levels) -> Result<Vec<Splitting>> {
    let groups = clusters(&atom.levels, MULTIPLET);
    let all = shells(ds)?;
    let mut out = Vec::with_capacity(all.len());
    let mut l = 0;
    while l <= all.iter().map(|s| s.0).max().unwrap_or(0) {
        let of_l: Vec<&(usize, usize, f64)> = all.iter().filter(|s| s.0 == l).collect();
        if !of_l.is_empty() {
            // An empty shell has no occupation to find its multiplets by: it is the pair at its
            // place among the levels of its `l`. The others are found as before.
            let empty: Vec<bool> = of_l
                .iter()
                .map(|s| reference_occupation(ds, l, s.1) < EMPTY)
                .collect();
            let diracs: Vec<f64> = (0..of_l.len())
                .filter(|&k| !empty[k])
                .map(|k| of_l[k].2)
                .collect();
            let mut occupied = assign(&groups, l, &diracs).into_iter();
            let by_place = assign_wide(&groups, l, of_l.len());
            for (rank, shell) in of_l.iter().enumerate() {
                let engine = if empty[rank] {
                    by_place[rank].map(|p| (p.0, false))
                } else {
                    occupied.next().flatten()
                };
                out.push(Splitting {
                    l,
                    state: shell.1,
                    engine: engine.map(|e| e.0),
                    dirac: shell.2,
                    width: atom.width,
                    fractional: engine.is_some_and(|e| e.1),
                    wide: false,
                    recorded: None,
                });
            }
        }
        l += 1;
    }
    Ok(out)
}

/// The engine and the Dirac splitting of every bound occupied reference of every channel with a
/// spin-orbit entry, for the record as stored: one isolated-atom
/// SCF through the engine (`solve`, `periodic::atom_scf::levels`). A scalar record has no entry
/// and returns an empty list.
pub fn splittings(ctx: &Context, ds: &PawDataset, solve: AtomSolver) -> Result<Vec<Splitting>> {
    splittings_from(ctx, ds, None, solve)
}

/// [`splittings`] at the one Fermi-Dirac width `only_width` (eV) when it is given: the rounds of
/// one calibration measure at the width of the first, so the occupations of an open shell do not
/// change from one round to the next.
pub fn splittings_from(
    ctx: &Context,
    ds: &PawDataset,
    only_width: Option<f64>,
    solve: AtomSolver,
) -> Result<Vec<Splitting>> {
    if shells(ds)?.is_empty() {
        return Ok(Vec::new());
    }
    let controls = Controls {
        only_width,
        ..Controls::default()
    };
    let (mut found, unconverged) = match solve(ctx, ds, &controls) {
        Ok(atom) => (from_levels(ds, &atom)?, None),
        // A neutral atom whose SCF converges at no width of the ladder: its shells are measured
        // at the open-shell width.
        Err(error) if not_converged(&error) => (unmeasured(ds)?, Some(error)),
        Err(error) => return Err(error),
    };
    let neutral_open = found.iter().any(|s| s.unreliable());
    let wanted: Vec<usize> = (0..found.len())
        .filter(|&i| {
            let s = &found[i];
            // A shell the narrow atom shows fractionally filled is measured again even when it
            // passes: its groups at a narrow width are not the `j` multiplets (cubic symmetry
            // breaking), so a pass there is not a measurement of the coupling.
            s.engine.is_none() || s.unreliable() || (!s.passes() && neutral_open)
        })
        .collect();
    let mut measured_any = unconverged.is_none();
    if !wanted.is_empty() {
        let wide = Controls {
            only_width: Some(OPEN_SHELL_WIDTH),
            ..Controls::default()
        };
        match solve(ctx, ds, &wide) {
            Ok(atom) => {
                if let Ok(replaced) = measure_wide(ctx, ds, &atom, &found, &wanted) {
                    measured_any |= !replaced.is_empty();
                    for (i, splitting) in replaced {
                        found[i] = splitting;
                    }
                }
            }
            Err(error) if not_converged(&error) => {}
            Err(error) => return Err(error),
        }
    }
    match unconverged {
        Some(error) if !measured_any => Err(error),
        _ => Ok(found),
    }
}

/// The shells `wanted` (indices into `found`) as the atom of [`OPEN_SHELL_WIDTH`] shows them
/// (`levels`), each against [`matched_dirac`] of the electrons the engine holds in its pair. A
/// shell the atom shows no pair for stays as it was.
fn measure_wide(
    ctx: &Context,
    ds: &PawDataset,
    levels: &Levels,
    found: &[Splitting],
    wanted: &[usize],
) -> Result<Vec<(usize, Splitting)>> {
    let groups = clusters(&levels.levels, MULTIPLET);
    let options = reference_options(ds)?;
    let neutral = reference_atom(ctx, ds)?;
    let mut out = Vec::new();
    let top = found.iter().map(|s| s.l).max().unwrap_or(0);
    for l in 0..=top {
        let of_l: Vec<usize> = (0..found.len()).filter(|&i| found[i].l == l).collect();
        if of_l.is_empty() || !of_l.iter().any(|i| wanted.contains(i)) {
            continue;
        }
        for (&i, pair) in of_l.iter().zip(assign_wide(&groups, l, of_l.len())) {
            let (true, Some((engine, electrons))) = (wanted.contains(&i), pair) else {
                continue;
            };
            let state = found[i].state;
            if let Some(dirac) = matched_dirac(ctx, ds, &neutral, &options, l, state, electrons)? {
                out.push((
                    i,
                    Splitting {
                        l,
                        state,
                        engine: Some(engine),
                        dirac,
                        width: levels.width,
                        fractional: false,
                        wide: true,
                        recorded: Some(found[i].dirac),
                    },
                ));
            }
        }
    }
    Ok(out)
}

/// The grid and tolerance the generator solves its reference atom at, for the dataset `ds`
/// ([`crate::diagnose::reference::recipe_of`]): the all-electron atom of a measurement uses them.
pub fn reference_options(ds: &PawDataset) -> Result<AtomOptions> {
    let recipe = recipe_of(ds)?;
    Ok(AtomOptions {
        points: recipe.points,
        r_max: recipe.r_max,
        max_iterations: REFERENCE_MAX_ITERATIONS,
        tolerance: REFERENCE_TOLERANCE,
        mixing: REFERENCE_MIXING,
    })
}

/// The Dirac splitting `E(j = l + 1/2) - E(j = l - 1/2)` (Hartree) of the shell `(l, state)` in the
/// all-electron atom of the record's reference (`neutral`, [`reference_atom`], solved once by the
/// caller) with `electrons` in that shell, the difference to the reference's count taken from
/// (or given to) the highest other subshells so the atom keeps its electron number, and the
/// subshell shared in proportion to `2j + 1` (every state of it holds the same fraction of an
/// electron, as at [`OPEN_SHELL_WIDTH`]). The engine at that width holds fractional occupations
/// in `s`, `d` and `f` together, and the splitting of a shell follows its count (cobalt 3d: 7.00
/// electrons 0.1930 eV, 7.37 electrons 0.1868 eV); the stored splitting belongs to the integer
/// reference. `None` when no subshell of the atom is the shell's.
pub fn matched_dirac(
    ctx: &Context,
    ds: &PawDataset,
    neutral: &Atom,
    options: &AtomOptions,
    l: usize,
    state: usize,
    electrons: f64,
) -> Result<Option<f64>> {
    let recipe = recipe_of(ds)?;
    let Some(reference) = ds
        .channels
        .get(&(l as u32))
        .and_then(|c| c.reference_energies.data().get(state).copied())
    else {
        return Ok(None);
    };
    let Some(own) = neutral
        .occupations
        .iter()
        .enumerate()
        .filter(|(_, s)| s.1 == l && s.2 > 0.)
        .min_by(|a, b| {
            (neutral.eigenvalues[a.0] - reference)
                .abs()
                .total_cmp(&(neutral.eigenvalues[b.0] - reference).abs())
        })
        .map(|(i, _)| i)
    else {
        return Ok(None);
    };
    let mut occupations: Vec<(usize, usize, f64)> = neutral.occupations.clone();
    let mut rest = electrons - occupations[own].2;
    occupations[own].2 = electrons;
    let mut others: Vec<usize> = (0..occupations.len()).filter(|&i| i != own).collect();
    others.sort_by(|&a, &b| neutral.eigenvalues[b].total_cmp(&neutral.eigenvalues[a]));
    for &i in &others {
        if rest.abs() < 1e-12 {
            break;
        }
        let take = if rest > 0. {
            rest.min(occupations[i].2)
        } else {
            rest
        };
        occupations[i].2 -= take;
        rest -= take;
    }
    if rest.abs() > 1e-9 {
        return Ok(None);
    }
    // The principal quantum number of the shell, before the emptied subshells are dropped.
    let n = occupations[own].0;
    occupations.retain(|s| s.2 > 1e-12);
    // The all-electron atom depends on the shell's count and not on the coupling a calibration
    // moves: one solve per count (to 1e-3 of an electron) serves every round.
    static MEMO: OnceLock<Mutex<HashMap<String, Option<f64>>>> = OnceLock::new();
    let key = format!(
        "{}|{}|{l}|{state}|{:.3}|{}|{}",
        ds.symbol, ds.xc, electrons, options.points, options.r_max
    );
    let memo = MEMO.get_or_init(Default::default);
    if let Some(done) = memo.lock().ok().and_then(|m| m.get(&key).copied()) {
        return Ok(done);
    }
    let atom = solve_model(
        ctx,
        recipe.atomic_number,
        options,
        &AtomModel {
            functional: recipe.functional.clone(),
            relativity: Treatment::Dirac,
            j_shares: JShares::Proportional,
        },
        Some(&occupations),
        None,
    )?;
    if !atom.converged {
        return Err(invalid(format!(
            "the all-electron Dirac atom of {} with {electrons:.3} electrons in its l={l} shell did not converge",
            ds.symbol
        )));
    }
    let level = |kappa: i32| {
        atom.j_states
            .iter()
            .find(|j| j.n == n && j.l == l && j.kappa == kappa)
            .map(|j| j.eigenvalue)
    };
    let splitting = level(l as i32)
        .zip(level(-(l as i32 + 1)))
        .map(|(lower, upper)| upper - lower);
    if let Ok(mut m) = memo.lock() {
        m.insert(key, splitting);
    }
    Ok(splitting)
}

/// Every shell of [`shells`] with no engine measurement: the list a gate starts from when the
/// neutral atom's SCF converges at no width (`engine` is `None`, `width` 0).
pub fn unmeasured(ds: &PawDataset) -> Result<Vec<Splitting>> {
    Ok(shells(ds)?
        .into_iter()
        .map(|(l, state, dirac)| Splitting {
            l,
            state,
            engine: None,
            dirac,
            width: 0.,
            fractional: false,
            wide: false,
            recorded: None,
        })
        .collect())
}
