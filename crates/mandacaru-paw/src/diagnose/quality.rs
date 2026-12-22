//! Verification gates beside the generator's recording rule: properties of a dataset that the
//! search does not act on (so adding a gate here changes no generated dataset) but that decide
//! whether a dataset is fit for chemistry.
//!
//! - [`unprojected_missing_states`]: a bound all-electron valence level in a channel *without*
//!   projectors that the local potential alone does not reproduce (Gd's 5d at -0.05 Ha in a
//!   dataset with s and f channels only). [`super::ghosts::missing_states`] only sees channels
//!   that have projectors.
//! - [`hardness`]: the residual kinetic energy above `q_cut` that each channel's smooth partial
//!   waves keep; a large residual is a wave the real-space grid cannot converge at practical
//!   spacings. [`grid_residual`] is the same measure at the wave vector a real-space grid of a
//!   given spacing resolves, weighted by the occupations: the kinetic energy per atom the grid
//!   cannot represent, an estimate of its total-energy error that needs no SCF.
//! - [`sphere_reach`]: the widest augmentation sphere against a bond length, so a neighbor's
//!   nucleus inside the sphere is found; [`bonds`] lists the shortest bonds of an element.
//! - [`partition_mismatch`]: the core/valence partition of two datasets of one element (the
//!   scalar-relativistic and the fully relativistic set) must be the same, or their difference
//!   is not a spin-orbit effect.
//! - [`unrecorded_defects`]: what a fresh diagnosis finds that the record does not store (a
//!   stale file: pbe-fr Au's f phase of 0.445 rad).
use super::{
    ghosts::MISSING_TOLERANCE, reference::AllElectron, view::Smooth, Diagnosis, Error, Outcome,
};
use crate::{
    checks::bound_levels, checks::interpolate_linear, invalid, pseudize_tables::inner_grid,
    pseudize_tables::q_grid, pseudize_tables::tail_transform, pseudize_tables::transform_table,
    pseudize_tables::Tail, pseudize_tables::Q_STEP, record::Defects, record::PawDataset,
};
use mandacaru_math::{Context, Result};
use std::collections::BTreeMap;

/// A channel whose smooth partial waves keep more than this residual kinetic energy above
/// `q_cut` (Hartree) is hard. Measured on the shipped sets: O 2p keeps 0.017
/// Ha and its molecules converge at 0.2 Angstrom; Cl converges too (HCl moves 5 meV between 0.20
/// and 0.15 Angstrom). Br d keeps 8.2 Ha and HBr moves 186 eV over the same step; Xe 4d keeps
/// 2.4 Ha and sits 3.1 / 2.9 / 1.6 eV off its level at 0.2 / 0.15 / 0.1 Angstrom. One Hartree,
/// sixty times the oxygen value, separates every converging case from every failing one.
pub const HARDNESS_TOLERANCE: f64 = 1.0;

/// Levels of an unprojected channel shallower than this (Hartree) are not counted: within a few
/// millihartree of the continuum a level depends on the radial box, not on the atom.
pub const UNPROJECTED_LEVEL_FLOOR: f64 = -5e-3;

/// `{l: offset}` for every angular momentum without projectors (up to one above the highest
/// constructed channel) where the all-electron atom binds a valence level that the screened local
/// potential alone does not reproduce within [`MISSING_TOLERANCE`]. The offset is the smooth
/// level less the all-electron one, or, when the local potential binds nothing there, the
/// distance from the all-electron level up to the continuum (`-eps_ae`, positive). Both spectra
/// are counted on the reference atom's uniform grid, the core shells of that `l` excluded.
pub fn unprojected_missing_states(
    smooth: &Smooth,
    ae: &AllElectron<'_>,
) -> Outcome<BTreeMap<usize, f64>> {
    let r = ae.atom.r.as_slice();
    let local = interpolate_linear(r, smooth.r.as_slice(), smooth.v_local_screened.as_slice())?;
    let constructed = smooth.angular_momenta();
    let highest = constructed.iter().copied().max().unwrap_or(0);
    let levels = |v: &[f64], what: &str, l: usize| -> Outcome<Vec<f64>> {
        bound_levels(r, v, l, None, 0.).map_err(|e| {
            Error::Unevaluated(format!(
                "{}: {what} (l={l}) is not finite: {e}",
                smooth.symbol
            ))
        })
    };
    let mut out = BTreeMap::new();
    for l in 0..highest + 2 {
        if constructed.contains(&l) {
            continue;
        }
        let atom = levels(
            ae.atom.effective.as_slice(),
            "the all-electron potential",
            l,
        )?;
        let valence = atom
            .get(ae.core_count(l)..)
            .unwrap_or(&[])
            .iter()
            .copied()
            .filter(|&e| e < UNPROJECTED_LEVEL_FLOOR)
            .collect::<Vec<_>>();
        let Some(&wanted) = valence.first() else {
            continue;
        };
        let ps = levels(&local, "the screened local potential", l)?;
        let offset = ps
            .iter()
            .map(|&e| e - wanted)
            .min_by(|a, b| a.abs().total_cmp(&b.abs()))
            .unwrap_or(-wanted);
        if !(offset.abs() <= MISSING_TOLERANCE) {
            out.insert(l, offset);
        }
    }
    Ok(out)
}

/// `{l: residual}`: the largest residual kinetic energy above `q_cut` (Hartree) of the smooth
/// partial waves of each scalar channel's occupied references, as the generator stored it. Those
/// waves carry the valence density. A scattering reference only shapes the second projector and is
/// harder by construction (O's at +1 Ha keeps 0.12 Ha where its 2p keeps 0.02), and an empty
/// channel (hydrogen's p, a frozen shell's f) carries no electron: both count as 0 here.
pub fn residual_kinetic(dataset: &PawDataset) -> BTreeMap<usize, f64> {
    dataset
        .channels
        .iter()
        .map(|(&l, c)| {
            let worst = c
                .occupations
                .data()
                .iter()
                .zip(c.residual_kinetic.data())
                .filter(|(q, _)| **q > 0.)
                .map(|(_, &e)| e)
                .fold(0f64, |a, b| {
                    if a.is_nan() || b.is_nan() {
                        f64::NAN
                    } else {
                        a.max(b)
                    }
                });
            (l as usize, worst)
        })
        .collect()
}

/// The plane-wave cutoff (eV) whose wave vector the hardness of every partial wave is judged at.
pub const PARTIAL_WAVE_CUTOFF_EV: f64 = 900.0;

/// A partial wave, occupied or scattering, may keep at most this kinetic energy (Hartree) above
/// the wave vector of [`PARTIAL_WAVE_CUTOFF_EV`]. Measured on copper (a = 3.63 Angstrom, PBE, k6,
/// total energy and pressure at 500, 900 and 1400 eV) on eight datasets built by changing only the
/// second p and second d references: the energy lowering from 900 to 1400 eV is 0.3 to 0.5 of the
/// kinetic energy the partial waves hold between those two wave vectors, and the pressure holds
/// within 1.1 GPa from 500 to 1400 eV when no wave keeps more than 0.0089 Ha above 900 eV
/// (second d), against 2.7 GPa at 0.0139 Ha, 2.8 GPa at 0.0197 Ha, 22 GPa at 0.043 Ha and 31 GPa at
/// 0.087 Ha (the v4 file: its second p keeps 0.087 Ha and its second d 0.043 Ha above 900 eV
/// while its occupied waves keep 0.006 and 0.003 Ha, so G7 passed it). One partial wave above
/// 0.01 Ha is a file whose plane-wave energy and pressure drift with the cutoff.
pub const PARTIAL_WAVE_TAIL_TOLERANCE: f64 = 0.01;

/// `{(l, index): kinetic energy above the wave vector of [`PARTIAL_WAVE_CUTOFF_EV`]}` (Hartree)
/// of every smooth partial wave of every channel, occupied or scattering ([`kinetic_above`]).
pub fn partial_wave_tails(
    ctx: &Context,
    dataset: &PawDataset,
) -> Result<BTreeMap<(usize, usize), f64>> {
    let q = (2. * PARTIAL_WAVE_CUTOFF_EV / mandacaru_math::units::HARTREE_TO_EV).sqrt();
    let mut out = BTreeMap::new();
    for (&l, channel) in &dataset.channels {
        for index in 0..channel.residual_kinetic.data().len() {
            out.insert(
                (l as usize, index),
                kinetic_above(ctx, dataset, l as usize, index, q)?,
            );
        }
    }
    Ok(out)
}

/// A projector may keep at most this fraction of its spectral norm above the wave vector of
/// [`PARTIAL_WAVE_CUTOFF_EV`]. The plane-wave energy and pressure of a crystal stop drifting with
/// the cutoff only when the projectors, the functions the nonlocal operator reads at every wave
/// vector of the basis, are band-limited. Measured on copper (Gamma, PBE, a = 3.64 Angstrom,
/// 900/1300/1800 eV): installed (`q_cut` 5, largest projector fraction 0.33) lowers the energy by
/// 1.11 eV from 900 to 1800 eV and holds a -14 GPa pressure offset; `q_cut` 5.5 (0.19) leaves -5
/// GPa; the same file with `q_cut` 7 for `l = 1, 2` only (0.008) 16 meV; `q_cut` 7 (0.007) 3 meV.
/// Raising only `l = 2` (0.33 left in `l = 1`) still drifts 0.51 eV, only `l = 1` 0.60 eV and only
/// `l = 0` 1.10 eV: the worst projector decides. Iron at `q_cut` 6 (0.024) keeps a -1.5 GPa
/// offset. The kinetic tail of the partial waves ([`partial_wave_tails`]) does not separate these
/// files: the converged `q_cut` 7 copper keeps 0.08 Ha in its second `p` wave.
pub const PROJECTOR_TAIL_TOLERANCE: f64 = 0.03;

/// `{(l, index): fraction of the spectral norm of the projector above the wave vector of
/// [`PARTIAL_WAVE_CUTOFF_EV`]}` of every projector of the record, from its reciprocal table.
pub fn projector_tails(
    ctx: &Context,
    dataset: &PawDataset,
) -> Result<BTreeMap<(usize, usize), f64>> {
    use crate::reciprocal_tables::{ReciprocalTable, TableOptions};
    let q = (2. * PARTIAL_WAVE_CUTOFF_EV / mandacaru_math::units::HARTREE_TO_EV).sqrt();
    let r = dataset.r.as_slice();
    let mut out = BTreeMap::new();
    for (&l, channel) in &dataset.channels {
        for (index, projector) in channel.projectors.iter().enumerate() {
            let table = ReciprocalTable::transform(
                ctx,
                l as usize,
                r,
                projector.as_slice(),
                &TableOptions::default(),
            )?;
            out.insert((l as usize, index), table.weight_above(q)?);
        }
    }
    Ok(out)
}

/// The channels of [`residual_kinetic`] above [`HARDNESS_TOLERANCE`]; a residual that is not a
/// number is hard.
pub fn hardness(dataset: &PawDataset) -> BTreeMap<usize, f64> {
    residual_kinetic(dataset)
        .into_iter()
        .filter(|(_, e)| !(*e <= HARDNESS_TOLERANCE))
        .collect()
}

/// The kinetic energy (Hartree) the smooth partial wave `index` of channel `l` carries above the
/// wave vector `q_min` (Bohr^-1): `1/2 int_{q >= q_min} q^4 |F(q)|^2 dq`, with `F` the Bessel
/// transform of the stored expansion inside the sphere plus that of the all-electron tail outside,
/// on the generator's own Fourier grid. At `q_min = q_cut` it is the `residual_kinetic` the
/// generator stored (the test of this function).
pub fn kinetic_above(
    ctx: &Context,
    dataset: &PawDataset,
    l: usize,
    index: usize,
    q_min: f64,
) -> Result<f64> {
    let channel = dataset
        .channels
        .get(&(l as u32))
        .ok_or_else(|| invalid(format!("the dataset has no l={l} channel")))?;
    let (Some(qs), Some(coefficients), Some(wave)) = (
        channel.wavevectors.get(index),
        channel.wave_coefficients.get(index),
        channel.ae_waves.get(index),
    ) else {
        return Err(invalid(format!(
            "the l={l} channel has no partial wave {index}"
        )));
    };
    let r = dataset.r.as_slice();
    let n = r.len();
    let wave = wave.as_slice();
    let energy = channel.reference_energies.data()[index];
    let tail_kind = Tail::of(energy, wave[n - 1] * r[n - 1]);
    let q = q_grid();
    let inner = transform_table(l, qs.data(), &inner_grid(channel.r_cut), &q)?;
    let tail = tail_transform(ctx, l, r, wave, channel.r_cut, tail_kind, &q)?;
    let nq = q.len();
    let mut total = 0.;
    for k in 0..nq {
        if q[k] < q_min {
            continue;
        }
        let f = coefficients
            .data()
            .iter()
            .enumerate()
            .map(|(a, c)| c * inner[a * nq + k])
            .sum::<f64>()
            + tail[k];
        total += 0.5 * q[k].powi(4) * f * f * Q_STEP;
    }
    Ok(total)
}

/// Bohr per Angstrom.
const BOHR_PER_ANGSTROM: f64 = 1. / 0.529_177_210_903;

/// `{l: sum_i occupation_i * kinetic_above(pi / spacing)}` over the occupied bound references of
/// each channel, for a real-space grid of `spacing` Angstrom: the kinetic energy (Hartree per atom)
/// of the valence the grid cannot resolve.
pub fn grid_residual(
    ctx: &Context,
    dataset: &PawDataset,
    spacing: f64,
) -> Result<BTreeMap<usize, f64>> {
    let q_grid_limit = std::f64::consts::PI / (spacing * BOHR_PER_ANGSTROM);
    let mut out = BTreeMap::new();
    for (&l, channel) in &dataset.channels {
        let mut sum = 0.;
        for (index, &occupation) in channel.occupations.data().iter().enumerate() {
            if occupation > 0. {
                sum += occupation * kinetic_above(ctx, dataset, l as usize, index, q_grid_limit)?;
            }
        }
        out.insert(l as usize, sum);
    }
    Ok(out)
}

/// The grid residual (Hartree per atom) a dataset may leave at its working spacing. Calibrated on
/// the measured outcomes of an audit of the shipped sets: predicted from the shipped pbe-sr files, Cl
/// changes by 2.3e-4 Ha (6 meV) between 0.20 and 0.15 Angstrom where HCl moved 5 meV, and Br by
/// 3.1 Ha (85 eV) where HBr moved 186 eV; O leaves 9.0 mHa at 0.15 and 0.9 mHa at 0.12.
pub const GRID_TOLERANCE: f64 = 1e-2;
/// The spacings (Angstrom) a working spacing is chosen from, coarsest first.
pub const GATE_SPACINGS: [f64; 4] = [0.2, 0.15, 0.12, 0.1];

/// The coarsest of [`GATE_SPACINGS`] at which the [`grid_residual`] summed over the channels is
/// within [`GRID_TOLERANCE`]; `None` when even 0.10 Angstrom is not.
pub fn working_spacing(ctx: &Context, dataset: &PawDataset) -> Result<Option<f64>> {
    for h in GATE_SPACINGS {
        let total = grid_residual(ctx, dataset, h)?.values().sum::<f64>();
        if total <= GRID_TOLERANCE {
            return Ok(Some(h));
        }
    }
    Ok(None)
}

/// Covalent radii (Angstrom) of Z = 1-96 from B. Cordero et al., "Covalent radii revisited",
/// Dalton Trans. 2008, 2832-2838 (Table 2, derived from 228,000 bond lengths of the Cambridge
/// Structural Database; the low-spin values for Mn, Fe and Co, as tabulated in ASE's
/// `ase.data.covalent_radii`, from which these numbers are copied).
const COVALENT_RADII: [f64; 96] = [
    0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05,
    1.02, 1.06, 2.03, 1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22, 1.22, 1.20,
    1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44,
    1.42, 1.39, 1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01, 1.99, 1.98, 1.98, 1.96,
    1.94, 1.92, 1.92, 1.89, 1.90, 1.87, 1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
    1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06, 2.00, 1.96, 1.90, 1.87, 1.80, 1.69,
];

/// Bohr per Angstrom.
const BOHR: f64 = 1. / 0.529_177_210_903;

/// The shortest bond an element makes in a molecule or solid (Bohr), taken as its bond to
/// hydrogen, the sum of the two covalent radii of [`COVALENT_RADII`] (hydrogen 0.31 Angstrom):
/// hydride bonds are the shortest single bonds an element forms, shorter than its oxide and
/// halide bonds. `None` past Z = 96. The gate (G8) holds the sphere against every bond of
/// [`bonds`], which also has the multiple bonds a covalent-radius sum cannot give.
pub fn shortest_bond(atomic_number: u32) -> Option<f64> {
    let index = usize::try_from(atomic_number).ok()?.checked_sub(1)?;
    COVALENT_RADII
        .get(index)
        .map(|r| (r + COVALENT_RADII[0]) * BOHR)
}

/// Gas-phase diatomic bond lengths (Angstrom), `(Z, length)`, of the bond the element makes with
/// itself: the multiply bonded dimers are far shorter than twice the covalent radius (N2 1.098
/// against 1.42). Equilibrium distances of the standard diatomic tables (Huber and Herzberg;
/// the NIST CCCBDB); the gate compares a sphere radius with them in tenths of a Bohr, so a
/// hundredth of an Angstrom in a value decides nothing.
const HOMONUCLEAR: [(u32, f64); 12] = [
    (1, 0.741),
    (3, 2.673),
    (5, 1.590),
    (6, 1.243),
    (7, 1.098),
    (8, 1.208),
    (9, 1.412),
    (11, 3.079),
    (13, 2.701),
    (14, 2.246),
    (15, 1.893),
    (16, 1.889),
];
/// The same table for the X-O bond of the monoxide XO.
const OXIDE: [(u32, f64); 11] = [
    (3, 1.688),
    (5, 1.205),
    (6, 1.128),
    (7, 1.151),
    (9, 1.354),
    (12, 1.749),
    (13, 1.618),
    (14, 1.510),
    (15, 1.476),
    (16, 1.481),
    (17, 1.570),
];
/// The same table for the X-H bond of the hydride XH.
const HYDRIDE: [(u32, f64); 13] = [
    (3, 1.595),
    (4, 1.343),
    (5, 1.232),
    (6, 1.120),
    (7, 1.036),
    (9, 0.917),
    (11, 1.887),
    (12, 1.730),
    (13, 1.648),
    (14, 1.520),
    (15, 1.422),
    (16, 1.341),
    (17, 1.275),
];

/// The noble gases: no bond with themselves, so no homonuclear bond is held against them.
const NOBLE: [u32; 6] = [2, 10, 18, 36, 54, 86];

/// The shortest bonds an element makes with hydrogen, with itself and with oxygen, as
/// `(kind, length in Bohr)`. A length is the measured diatomic one where [`HOMONUCLEAR`],
/// [`OXIDE`] and [`HYDRIDE`] have the element and otherwise the sum of the covalent radii (the
/// element's own twice, or with hydrogen 0.31 or oxygen 0.66 Angstrom); the homonuclear bond
/// of a noble gas is left out. Empty past Z = 96.
pub fn bonds(atomic_number: u32) -> Vec<(&'static str, f64)> {
    let Some(radius) = usize::try_from(atomic_number)
        .ok()
        .and_then(|z| z.checked_sub(1))
        .and_then(|i| COVALENT_RADII.get(i))
    else {
        return Vec::new();
    };
    let pick = |table: &[(u32, f64)], sum: f64| {
        table
            .iter()
            .find(|(z, _)| *z == atomic_number)
            .map_or(sum, |(_, length)| *length)
            * BOHR
    };
    let mut list = vec![("hydride", pick(&HYDRIDE, radius + COVALENT_RADII[0]))];
    if !NOBLE.contains(&atomic_number) {
        list.push(("homonuclear", pick(&HOMONUCLEAR, 2. * radius)));
    }
    list.push(("oxide", pick(&OXIDE, radius + COVALENT_RADII[7])));
    list
}

/// The widest sphere against the shortest of the element's [`bonds`]: `Some((widest, bond))`
/// (Bohr) when a bonded neighbor's nucleus lies inside the sphere.
pub fn sphere_against_bond(dataset: &PawDataset) -> Option<(f64, f64)> {
    let bond = bonds(dataset.atomic_number)
        .into_iter()
        .map(|(_, length)| length)
        .reduce(f64::min)?;
    sphere_reach(dataset, bond).map(|widest| (widest, bond))
}

/// The widest augmentation sphere (Bohr) against a bond of `bond` Bohr: `Some(r_cut_max)` when
/// the neighbor's nucleus lies inside it. The overlap of two spheres is allowed by the method; a
/// nucleus inside a sphere is not, because the one-center expansion then holds the neighbor's
/// cusp (the La/Ac and CuH precedents).
pub fn sphere_reach(dataset: &PawDataset, bond: f64) -> Option<f64> {
    let widest = dataset
        .channels
        .values()
        .map(|c| c.r_cut)
        .fold(dataset.r_cut_local, f64::max);
    (widest >= bond).then_some(widest)
}

/// The core/valence partition of a dataset: its valence charge and the `(n, l)` of the frozen and
/// semicore subshells, sorted.
#[derive(Debug, Clone, PartialEq)]
pub struct Partition {
    pub valence_charge: f64,
    pub frozen: Vec<Vec<i64>>,
    pub semicore: Vec<Vec<i64>>,
    pub channels: Vec<u32>,
}

impl Partition {
    pub fn of(dataset: &PawDataset) -> Self {
        let sorted = |list: &[Vec<i64>]| {
            let mut v = list.to_vec();
            v.sort();
            v
        };
        Self {
            valence_charge: dataset.valence_charge,
            frozen: sorted(&dataset.frozen_subshells),
            semicore: sorted(&dataset.semicore_subshells),
            channels: dataset.channels.keys().copied().collect(),
        }
    }
}

/// `Some(description)` when two datasets of one element split core and valence differently (a
/// scalar-relativistic set against its fully relativistic twin: "fr - sr" is a spin-orbit effect
/// only when the partitions agree).
pub fn partition_mismatch(a: &PawDataset, b: &PawDataset) -> Option<String> {
    let (pa, pb) = (Partition::of(a), Partition::of(b));
    if a.symbol != b.symbol {
        return Some(format!(
            "{} and {} are different elements",
            a.symbol, b.symbol
        ));
    }
    (pa != pb).then(|| {
        format!(
            "{}: {} {} has {} valence electrons, frozen {:?}, semicore {:?}, channels {:?}; {} {} has {}, frozen {:?}, semicore {:?}, channels {:?}",
            a.symbol,
            a.xc,
            a.relativity,
            pa.valence_charge,
            pa.frozen,
            pa.semicore,
            pa.channels,
            b.xc,
            b.relativity,
            pb.valence_charge,
            pb.frozen,
            pb.semicore,
            pb.channels
        )
    })
}

/// What `fresh` (a diagnosis of the record against today's engine, in the record's format)
/// holds that the record's stored defects do not: each map keeps the entries whose key the
/// stored one lacks, and `s_miss` when the record stores none.
pub fn unrecorded_defects(stored: &Defects, fresh: &Defects) -> Defects {
    fn extra<K: Ord + Clone, V: Clone>(
        fresh: &BTreeMap<K, V>,
        stored: &BTreeMap<K, V>,
    ) -> BTreeMap<K, V> {
        fresh
            .iter()
            .filter(|(k, _)| !stored.contains_key(*k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }
    Defects {
        ghosts: extra(&fresh.ghosts, &stored.ghosts),
        phases: extra(&fresh.phases, &stored.phases),
        residuals: extra(&fresh.residuals, &stored.residuals),
        s_miss: fresh.s_miss.filter(|_| stored.s_miss.is_none()),
        unprojected: extra(&fresh.unprojected, &stored.unprojected),
        missing: extra(&fresh.missing, &stored.missing),
        branch_ghosts: extra(&fresh.branch_ghosts, &stored.branch_ghosts),
    }
}

/// Every verification gate of this module for one dataset, with the diagnosis it extends.
#[derive(Debug, Clone, Default)]
pub struct Quality {
    /// [`unprojected_missing_states`].
    pub unprojected_missing: BTreeMap<usize, f64>,
    /// [`hardness`].
    pub hard: BTreeMap<usize, f64>,
    /// [`sphere_reach`] against the bond the caller named, when it named one.
    pub sphere: Option<f64>,
    /// [`unrecorded_defects`] of the diagnosis against the record.
    pub unrecorded: Defects,
}

impl Quality {
    /// Evaluate the gates of `dataset` with the `diagnosis` already run against `ae`; `bond` is
    /// a typical bond length to a neighbor (Bohr), when the caller has one.
    pub fn run(
        dataset: &PawDataset,
        smooth: &Smooth,
        ae: &AllElectron<'_>,
        diagnosis: &Diagnosis,
        bond: Option<f64>,
    ) -> Outcome<Self> {
        Ok(Self {
            unprojected_missing: unprojected_missing_states(smooth, ae)?,
            hard: hardness(dataset),
            sphere: bond.and_then(|b| sphere_reach(dataset, b)),
            unrecorded: unrecorded_defects(&dataset.defects, &diagnosis.defects()),
        })
    }

    /// No gate of this module fires.
    pub fn is_clean(&self) -> bool {
        self.unprojected_missing.is_empty()
            && self.hard.is_empty()
            && self.sphere.is_none()
            && self.unrecorded == Defects::default()
    }
}
