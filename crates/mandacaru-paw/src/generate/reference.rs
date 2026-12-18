//! The reference atom of a PAW-LCAO dataset and the all-electron inputs of its channels: the
//! atom solve, the split of its subshells into valence and frozen core (with the frozen and
//! semicore moves), the bound references and the scattering references each channel
//! pseudizes. Atomic units.
//!
//! A channel pseudizes two partial waves: the occupied bound states (at most two: a semicore
//! channel holds sodium's 2s and 3s) and, when there is only one, a scattering wave
//! `energy_offset` above it (or at an absolute energy), normalized inside the sphere. An empty
//! channel above the valence (`extra_l`) has no bound state: both references are scattering
//! waves at the widest cutoff, anchored at the highest occupied level or at a positive energy.
use super::{
    recipe::{Cutoffs, Recipe},
    shells::Shells,
    tables_elements::{
        CUTOFF_GRID_FRACTION, FROZEN_SCATTERING_ENERGY, REFERENCE_MAX_ITERATIONS, REFERENCE_MIXING,
        REFERENCE_RETRY_MIXINGS, REFERENCE_TOLERANCE,
    },
};
use crate::{
    checks::peak_radius, invalid, pseudize::bound_reference, pseudize::scattering_reference,
    pseudize::snap, pseudize::Equation,
};
use mandacaru_math::{sha256::Hasher, Context, Result};
use mandacaru_models::{
    atom, atom::Atom, atom::AtomModel, atom::AtomOptions, numerov::bound_level,
    relativity::solve_radial, relativity::Treatment, selection::relaxed_configuration,
};
use std::{collections::BTreeMap, path::Path};

/// Half-width (Hartree) of the window the Numerov shoot searches for a bound state in.
pub const BOUND_WINDOW: f64 = 5e-3;
/// How far (Hartree) below the highest valence level a semicore channel's second reference may
/// fall before it is moved to that level.
pub const SEMICORE_SECOND_MARGIN: f64 = 0.1;
/// Fallback cutoffs beyond this radius (Bohr) are reported: a smooth partial-wave channel is
/// normally trustworthy inside it.
pub const CUTOFF_WARN_RADIUS: f64 = 3.3;

/// A configuration as the atom solver takes it.
type Occupations = Vec<(usize, usize, f64)>;

/// The equation the all-electron waves of `recipe` obey. A Dirac dataset is the
/// scalar-relativistic construction plus the j-resolved spin-orbit term, so its channel waves
/// obey the scalar (j-averaged) equation; the two `j` branches have their own, [`branch_equation`].
pub fn equation<'a>(recipe: &Recipe, atom: &'a Atom) -> Equation<'a> {
    Equation {
        treatment: match recipe.relativity {
            Treatment::Dirac => Treatment::Scalar,
            other => other,
        },
        kappa: None,
        z: recipe.atomic_number as f64,
        screening: atom.mapped_screening(),
    }
}

/// The Dirac equation of the branch `kappa` of a channel.
pub fn branch_equation<'a>(recipe: &Recipe, atom: &'a Atom, kappa: i32) -> Equation<'a> {
    Equation {
        treatment: Treatment::Dirac,
        kappa: Some(kappa),
        z: recipe.atomic_number as f64,
        screening: atom.mapped_screening(),
    }
}

/// Deterministic content-addressed SHA-256 key for caching a [`Recipe`]'s reference atom solve.
pub fn reference_atom_cache_key(recipe: &Recipe) -> String {
    let mut hasher = Hasher::new();
    hasher.update(b"mandacaru-atom-cache-v2\0");
    hasher.update(&u64::from(recipe.atomic_number).to_le_bytes());
    hasher.update(&(recipe.functional.len() as u64).to_le_bytes());
    hasher.update(recipe.functional.as_bytes());
    let rel = recipe.relativity.name();
    hasher.update(&(rel.len() as u64).to_le_bytes());
    hasher.update(rel.as_bytes());
    hasher.update(&(recipe.points as u64).to_le_bytes());
    hasher.update(&recipe.r_max.to_bits().to_le_bytes());
    hasher.update(&(REFERENCE_MAX_ITERATIONS as u64).to_le_bytes());
    hasher.update(&REFERENCE_TOLERANCE.to_bits().to_le_bytes());
    hasher.update(&REFERENCE_MIXING.to_bits().to_le_bytes());
    hasher.update(&(recipe.reference_configuration.len() as u64).to_le_bytes());
    for &((n, l), q) in &recipe.reference_configuration {
        hasher.update(&(n as u64).to_le_bytes());
        hasher.update(&(l as u64).to_le_bytes());
        hasher.update(&q.to_bits().to_le_bytes());
    }
    hasher.finish()
}

/// The atom `solve` gives at the mixing `first`, or, when that does not converge, at the first of
/// `retries` that does (the first atom when none does). Two near-degenerate open shells
/// (protactinium PBE, 5f^2 6d^1: 5f at -0.092 Ha, 6d at -0.088) slosh charge between them at the
/// generator's mixing and never settle in 600 iterations; a smaller step converges the same atom in
/// 88 (energy within 1.4e-6 Ha of the last iterate). An atom that converged at `first` is returned
/// as it was, bit for bit.
pub fn solve_with_retries(
    first: f64,
    retries: &[f64],
    solve: impl Fn(f64) -> Result<Atom>,
) -> Result<Atom> {
    let atom = solve(first)?;
    if atom.converged {
        return Ok(atom);
    }
    for &mixing in retries {
        let retry = solve(mixing)?;
        if retry.converged {
            return Ok(retry);
        }
    }
    Ok(atom)
}

fn solve_reference_uncached(ctx: &Context, recipe: &Recipe) -> Result<Atom> {
    recipe.validate()?;
    let z = recipe.atomic_number;
    let configuration = if recipe.reference_configuration.is_empty() {
        None
    } else {
        let mut occupations: Occupations = relaxed_configuration(
            ctx,
            z,
            &recipe.functional,
            recipe.relativity,
            recipe.r_max,
            Some(recipe.points),
        )?;
        for &((n, l), q) in &recipe.reference_configuration {
            match occupations.iter_mut().find(|s| (s.0, s.1) == (n, l)) {
                Some(state) => state.2 = q,
                None => occupations.push((n, l, q)),
            }
        }
        // The order is part of the answer: an f-element's SCF path depends on the order the
        // subshells are summed in (a replaced occupancy keeps its place, a new subshell goes last).
        occupations.retain(|s| s.2 > 0.);
        Some(occupations)
    };
    let solve = |mixing: f64| {
        atom::solve_model(
            ctx,
            z,
            &AtomOptions {
                points: recipe.points,
                r_max: recipe.r_max,
                max_iterations: REFERENCE_MAX_ITERATIONS,
                tolerance: REFERENCE_TOLERANCE,
                mixing,
            },
            &AtomModel {
                functional: recipe.functional.clone(),
                relativity: recipe.relativity,
                // The PAW partial waves are the scalar (j-averaged) ones of the spherical reference
                // configuration: its Dirac atom shares an open subshell in proportion to 2j + 1, not
                // j by j, or its effective potential (the dataset's local potential) carries the
                // Hartree potential of the difference of the two densities out to 20 Bohr.
                j_shares: mandacaru_models::configuration::JShares::Proportional,
            },
            configuration.as_deref(),
            None,
        )
    };
    solve_with_retries(REFERENCE_MIXING, REFERENCE_RETRY_MIXINGS, solve)
}

/// Solve the reference atom of `recipe`, optionally reading/writing a content-keyed binary cache
/// under `cache_dir` (`None` performs no disk I/O).
pub fn solve_reference_cached(
    ctx: &Context,
    recipe: &Recipe,
    cache_dir: Option<&Path>,
) -> Result<Atom> {
    recipe.validate()?;
    // The cache holds the local effective potential and the orbitals; a meta-GGA atom also has
    // the kinetic-energy density and its operator, which the cache does not carry.
    let meta = mandacaru_models::xc::semilocal_atomic(&recipe.functional)
        .map(mandacaru_models::Semilocal::meta)
        .unwrap_or(false);
    let Some(dir) = cache_dir.filter(|_| !meta) else {
        return solve_reference_uncached(ctx, recipe);
    };
    let key = reference_atom_cache_key(recipe);
    let path = dir.join(format!("{key}.atom"));
    if let Ok(bytes) = std::fs::read(&path) {
        if let Ok(atom) = Atom::from_cache_bytes(ctx, &bytes) {
            return Ok(atom);
        }
    }
    let atom = solve_reference_uncached(ctx, recipe)?;
    if std::fs::create_dir_all(dir).is_ok() {
        let tmp = dir.join(format!("{key}.atom.tmp.{}", std::process::id()));
        if std::fs::write(&tmp, atom.to_cache_bytes()).is_ok()
            && std::fs::rename(&tmp, &path).is_err()
        {
            let _ = std::fs::remove_file(&tmp);
        }
    }
    Ok(atom)
}

/// Solve the reference atom of `recipe`: the relaxed configuration with the recipe's occupancy
/// overrides laid over it, at the generator's tolerance and mixing, with the variational radial
/// exchange-correlation scheme (the scheme the dataset is unscreened with).
///
/// When `MANDACARU_ATOM_CACHE_DIR` is set to a non-empty directory path, uses it as an optional
/// content-keyed disk cache; otherwise performs no disk I/O.
pub fn solve_reference(ctx: &Context, recipe: &Recipe) -> Result<Atom> {
    let env_dir = std::env::var_os("MANDACARU_ATOM_CACHE_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from);
    solve_reference_cached(ctx, recipe, env_dir.as_deref())
}

/// Refuse an atom that did not converge, or that was solved differently from the dataset being
/// asked for: an unconverged atom is not a reference, and the generator records the functional
/// and the treatment from the recipe (a dataset unscreened with another functional has the wrong
/// ionic potential).
pub fn check_atom(atom: &Atom, recipe: &Recipe) -> Result<()> {
    if !atom.converged {
        return Err(invalid(format!(
            "the all-electron reference atom Z={} (xc={:?}, relativity={:?}) did not converge in {} iterations; a dataset built on it would pseudize the wrong orbitals",
            recipe.atomic_number,
            atom.functional,
            atom.relativity.name(),
            atom.iterations
        )));
    }
    if atom.functional != recipe.functional || atom.relativity != recipe.relativity {
        return Err(invalid(format!(
            "the atom passed in was solved with xc={:?}, relativity={:?}, but the dataset asks for xc={:?}, relativity={:?}; pass matching options or let the generator solve the atom",
            atom.functional,
            atom.relativity.name(),
            recipe.functional,
            recipe.relativity.name()
        )));
    }
    Ok(())
}

/// One occupied bound state of a channel.
#[derive(Debug, Clone, Copy)]
pub struct BoundState {
    pub n: usize,
    pub energy: f64,
    pub occupancy: f64,
}

/// The all-electron input of one channel.
#[derive(Debug)]
pub struct ChannelReference {
    pub l: usize,
    /// The occupied bound states; an empty channel carries one state of zero occupancy.
    pub states: Vec<BoundState>,
    /// The augmentation radius, a node of the grid.
    pub r_cut: f64,
    /// The energies of the references: the occupied bound states or a bound one and a scattering
    /// wave, and the recipe's third reference when it names one.
    pub energies: Vec<f64>,
    /// `R(r)` of the references, `energies.len() x len(r)` flat.
    pub waves: Vec<f64>,
}

impl ChannelReference {
    /// Principal quantum number of the first reference.
    pub fn n(&self) -> usize {
        self.states[0].n
    }

    /// Electrons of each bound state.
    pub fn occupations(&self) -> Vec<f64> {
        self.states.iter().map(|s| s.occupancy).collect()
    }
}

/// The augmentation radius of channel `l`: explicit, tabulated, else `rc_factor` times the
/// outermost peak of its first reference. The fallback is bounded and the bound raises rather
/// than clamps: the cutoff sets where the smooth wave stops matching the all-electron one, so a
/// value silently moved to fit the grid produces a dataset that looks fine and is not.
fn cutoff_for(
    recipe: &Recipe,
    table: &BTreeMap<usize, f64>,
    r: &[f64],
    l: usize,
    radial: &[f64],
    energy: f64,
    notes: &mut Vec<String>,
) -> Result<f64> {
    match &recipe.cutoffs {
        Cutoffs::Uniform(radius) => return Ok(*radius),
        Cutoffs::PerChannel(radii) => {
            return radii
                .get(&l)
                .copied()
                .ok_or_else(|| invalid(format!("r_cut names no radius for the channel l={l}")))
        }
        Cutoffs::Rule => {}
    }
    if let Some(radius) = table.get(&l) {
        return Ok(*radius);
    }
    let peak = peak_radius(r, radial)?;
    let candidate = recipe.rc_factor * peak;
    let end = r[r.len() - 1];
    let detail = format!(
        "its reference state peaks at {peak:.3} Bohr with eps = {energy:.5} Ha on a grid reaching {end:.3} Bohr"
    );
    if candidate > CUTOFF_GRID_FRACTION * end {
        return Err(invalid(format!(
            "{} l={l}: the fallback cutoff {candidate:.3} Bohr exceeds {CUTOFF_GRID_FRACTION} of the radial grid, because {detail}. A reference state peaking that far out is bound by the box rather than by the atom, and no cutoff fixes that: change the reference configuration, or enlarge r_max. Pass an explicit r_cut to override.",
            recipe.symbol
        )));
    }
    if candidate > CUTOFF_WARN_RADIUS {
        notes.push(format!(
            "{} l={l}: the fallback cutoff is {candidate:.3} Bohr, beyond the {CUTOFF_WARN_RADIUS} Bohr where a smooth partial-wave channel is normally trustworthy ({detail})",
            recipe.symbol
        ));
    }
    Ok(candidate)
}

/// The all-electron references of every channel: the occupied valence states, a scattering wave
/// when a channel has one, and `extra_l` empty channels above the highest valence one.
/// `extra_energy` fixes the first reference of the empty channels (default: the highest occupied
/// level). The second return value collects the notes a caller may surface.
pub fn reference_waves(
    ctx: &Context,
    recipe: &Recipe,
    atom: &Atom,
    shells: &Shells,
    table: &BTreeMap<usize, f64>,
    extra_l: usize,
    extra_energy: Option<f64>,
) -> Result<(BTreeMap<usize, ChannelReference>, Vec<String>)> {
    let eq = equation(recipe, atom);
    reference_waves_with(
        ctx,
        recipe,
        atom,
        shells,
        table,
        (extra_l, extra_energy),
        &|_| eq,
    )
}

/// The level the Numerov shoot of the bound state `(n, l)` starts from: the atom's own
/// eigenvalue, or for a Dirac branch the level of the `(n, l, kappa)` state.
fn bound_guess(atom: &Atom, at: usize, n: usize, l: usize, eq: &Equation) -> f64 {
    if eq.treatment == Treatment::Dirac {
        if let Some(j) = atom
            .j_states
            .iter()
            .find(|j| (j.n, j.l) == (n, l) && Some(j.kappa) == eq.kappa)
        {
            return j.eigenvalue;
        }
    }
    atom.eigenvalues[at]
}

/// [`reference_waves`] with the radial equation of each channel chosen by `equations(l)`: the
/// scalar one for the channels of the dataset, a Dirac branch for the spin-orbit construction.
pub fn reference_waves_with<'e>(
    ctx: &Context,
    recipe: &Recipe,
    atom: &Atom,
    shells: &Shells,
    table: &BTreeMap<usize, f64>,
    (extra_l, extra_energy): (usize, Option<f64>),
    equations: &dyn Fn(usize) -> Equation<'e>,
) -> Result<(BTreeMap<usize, ChannelReference>, Vec<String>)> {
    let r = atom.r.as_slice();
    let v_ae = atom.effective.as_slice();
    let n_points = r.len();
    let mut notes = Vec::new();
    let mut per_l: BTreeMap<usize, Vec<(BoundState, Vec<f64>)>> = BTreeMap::new();
    let mut ordered = shells.valence.clone();
    ordered.sort_by_key(|s| s.0);
    for &((n, l), occupancy) in &ordered {
        let at = atom
            .occupations
            .iter()
            .position(|s| (s.0, s.1) == (n, l))
            .ok_or_else(|| invalid("a valence subshell is missing from the reference atom"))?;
        let eq = equations(l);
        let (wave, energy) = bound_reference(
            ctx,
            r,
            v_ae,
            l,
            bound_guess(atom, at, n, l, &eq),
            &eq,
            Some(BOUND_WINDOW),
        )?;
        // A channel's first reference is a statement about a bound state, so a non-negative
        // energy is not a hard case to handle: it is the wrong input (Ac's 5f under strict
        // aufbau comes out at +0.0065 Ha, a box state with an atomic label).
        if !(energy < 0.) {
            return Err(invalid(format!(
                "{}: the {n}{} reference state is not bound (eps = {energy:+.5} Ha). A channel cannot be built on an unbound reference state; the reference configuration is what needs changing, not the cutoff or the grid.",
                recipe.symbol,
                "spdfghik".chars().nth(l).unwrap_or('?')
            )));
        }
        per_l.entry(l).or_default().push((
            BoundState {
                n,
                energy,
                occupancy,
            },
            wave,
        ));
    }
    // The highest occupied valence level (not a semicore shell): where the empty states of the
    // valence scatter, and so where a semicore channel's second reference belongs.
    let valence_top = per_l
        .iter()
        .flat_map(|(&l, states)| {
            states
                .iter()
                .filter(move |(s, _)| !recipe.semicore_subshells.contains(&(s.n, l)))
                .map(|(s, _)| s.energy)
        })
        .fold(f64::NEG_INFINITY, f64::max);
    let mut channels = BTreeMap::new();
    for (&l, states) in &per_l {
        if states.len() > 2 {
            return Err(invalid(format!(
                "the channel l={l} holds {} occupied references; a PAW channel holds at most two bound ones",
                states.len()
            )));
        }
        let first = &states[0];
        let radius = snap(
            r,
            cutoff_for(recipe, table, r, l, &first.1, first.0.energy, &mut notes)?,
        );
        let mut energies = states.iter().map(|s| s.0.energy).collect::<Vec<_>>();
        let mut waves = Vec::with_capacity(2 * n_points);
        for state in states {
            waves.extend_from_slice(&state.1);
        }
        if states.len() == 1 {
            let second = match recipe.second_reference.get(&l) {
                Some(&energy) if !(energy > energies[0]) => {
                    return Err(invalid(format!(
                        "{} l={l}: the second reference energy {energy:+.4} Ha is not above the bound state ({:+.4} Ha)",
                        recipe.symbol, energies[0]
                    )))
                }
                Some(&energy) => energy,
                None => {
                    let above = energies[0] + recipe.energy_offset;
                    // A semicore reference raised by the element's offset (the d-block's 2 Ha, a
                    // repair of the d channel) can land far below where the valence scatters: Cu's
                    // 3p + 2 Ha is -0.83 Ha, 0.6 Ha under its 4s. A second reference there is
                    // unbound and its tail grows as exp(kappa r); Cu a0 is 0.041 A long with it.
                    // It belongs at the highest valence level.
                    if recipe.semicore_subshells.contains(&(first.0.n, l))
                        && above < valence_top - SEMICORE_SECOND_MARGIN
                    {
                        valence_top
                    } else {
                        above
                    }
                }
            };
            waves.extend(scattering_reference(
                ctx,
                r,
                v_ae,
                l,
                second,
                &equations(l),
                radius,
            )?);
            energies.push(second);
        }
        add_third(
            ctx,
            recipe,
            (r, v_ae, equations),
            (l, radius),
            (&mut energies, &mut waves),
        )?;
        channels.insert(
            l,
            ChannelReference {
                l,
                states: states.iter().map(|s| s.0).collect(),
                r_cut: radius,
                energies,
                waves,
            },
        );
    }
    if extra_l > 0 || !recipe.empty_channels.is_empty() {
        let highest = *channels
            .keys()
            .next_back()
            .ok_or_else(|| invalid("no valence channel exists"))?;
        let anchor = extra_energy.unwrap_or_else(|| {
            channels
                .values()
                .flat_map(|c| c.states.iter().map(|s| s.energy))
                .fold(f64::NEG_INFINITY, f64::max)
        });
        let widest = recipe.empty_radius.map_or_else(
            || {
                channels
                    .values()
                    .map(|c| c.r_cut)
                    .fold(f64::NEG_INFINITY, f64::max)
            },
            |radius| snap(r, radius),
        );
        // The channels above the valence ones, then the ones the recipe names below them.
        let empty: Vec<usize> = (highest + 1..=highest + extra_l)
            .chain(
                recipe
                    .empty_channels
                    .iter()
                    .copied()
                    .filter(|l| !channels.contains_key(l)),
            )
            .collect();
        for l in empty {
            let energies = vec![anchor, anchor + recipe.energy_offset];
            let mut waves = Vec::with_capacity(2 * n_points);
            for &energy in &energies {
                waves.extend(scattering_reference(
                    ctx,
                    r,
                    v_ae,
                    l,
                    energy,
                    &equations(l),
                    widest,
                )?);
            }
            let mut energies = energies;
            if !recipe.third_valence_only {
                add_third(
                    ctx,
                    recipe,
                    (r, v_ae, equations),
                    (l, widest),
                    (&mut energies, &mut waves),
                )?;
            }
            channels.insert(
                l,
                ChannelReference {
                    l,
                    states: vec![BoundState {
                        n: l + 1,
                        energy: energies[0],
                        occupancy: 0.,
                    }],
                    r_cut: widest,
                    energies,
                    waves,
                },
            );
        }
    }
    Ok((channels, notes))
}

/// The recipe's third reference of channel `l`: an unbound scattering wave at
/// `recipe.third_reference`, appended to the references the channel has, when that energy lies
/// above all of them.
fn add_third<'e>(
    ctx: &Context,
    recipe: &Recipe,
    (r, v_ae, equations): (&[f64], &[f64], &dyn Fn(usize) -> Equation<'e>),
    (l, radius): (usize, f64),
    (energies, waves): (&mut Vec<f64>, &mut Vec<f64>),
) -> Result<()> {
    let Some(energy) = recipe.third_reference else {
        return Ok(());
    };
    if energies.iter().all(|&e| energy > e + THIRD_REFERENCE_GAP) {
        waves.extend(scattering_reference(
            ctx,
            r,
            v_ae,
            l,
            energy,
            &equations(l),
            radius,
        )?);
        energies.push(energy);
    }
    Ok(())
}

/// How far above its highest reference a third one must lie (Hartree): nearer, the two waves
/// are one wave to the precision of the matching and the expansion has no use for either.
pub const THIRD_REFERENCE_GAP: f64 = 0.25;

/// The all-electron atom's lowest level of the empty angular momentum `l` above its `n_core`
/// core shells of that `l` (lithium's 2p at -0.042 Ha), or `None` when `l` binds nothing. The
/// level is that of the equation the references obey ([`equation`]): the atom's own
/// scalar-relativistic operator for a relativistic recipe, the plain Schroedinger one otherwise.
pub fn unoccupied_level(
    ctx: &Context,
    recipe: &Recipe,
    atom: &Atom,
    l: usize,
    n_core: usize,
) -> Result<Option<f64>> {
    let eq = equation(recipe, atom);
    let level = if eq.treatment == Treatment::None {
        solve_radial(
            ctx,
            atom.r.as_slice(),
            atom.effective.as_slice(),
            l,
            n_core,
            Treatment::None,
            None,
            0.,
            None,
            None,
        )?
        .1
    } else {
        bound_level(
            ctx,
            (atom.r.as_slice(), atom.effective.as_slice(), eq.screening),
            (l, n_core, eq.z),
            (eq.treatment, None),
        )?
    };
    Ok((level < 0.).then_some(level))
}

/// The first reference energies the empty channels try, in order: the recipe's own `extra_anchor`
/// alone when it names one; a frozen shell's scattering
/// energy as given; otherwise the highest occupied level (`None`), the channel's own bound
/// level, then the fallback scattering energies.
pub fn anchors(
    ctx: &Context,
    recipe: &Recipe,
    atom: &Atom,
    shells: &Shells,
    extra_l: usize,
) -> Result<Vec<Option<f64>>> {
    if extra_l == 0 {
        return Ok(vec![None]);
    }
    if let Some(energy) = recipe.extra_anchor {
        return Ok(vec![Some(energy)]);
    }
    if !shells.frozen.is_empty() {
        return Ok(vec![Some(FROZEN_SCATTERING_ENERGY)]);
    }
    let highest = shells.valence.iter().map(|s| s.0 .1).max().unwrap_or(0);
    let n_core = shells.core.iter().filter(|s| s.0 .1 == highest + 1).count();
    let mut out = vec![None];
    if let Some(level) = unoccupied_level(ctx, recipe, atom, highest + 1, n_core)? {
        out.push(Some(level));
    }
    out.extend(
        super::tables_elements::EXTRA_ANCHOR_ENERGIES
            .iter()
            .map(|&e| Some(e)),
    );
    Ok(out)
}
