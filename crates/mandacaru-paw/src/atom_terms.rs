//! Multipole moments and exact valence Coulomb/exchange corrections.
use super::{data::Species, invalid};
use crate::{
    multipole_pairs::radial_moment, pair_tables::layout, pair_tables::pair_tensor,
    pair_tables::ChannelView, pair_tables::Projector, pair_tables::SpeciesView,
    pair_tables::Tables, pair_tables::POINTS,
};
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::{product, Context, Result};
use nalgebra::DMatrix;

/// The radial tables of `species` the species-level one-center code reads.
pub fn view(species: &Species) -> SpeciesView<'_> {
    SpeciesView {
        knots: species.ionic.knots.as_slice(),
        core_density: species.core_density.as_deref(),
        smooth_core: species.xc_core.values.as_slice(),
        frozen_core: species.frozen_core.as_ref(),
        compensation_radius: species.compensation_radius,
        channels: species
            .channels
            .iter()
            .map(|ch| ChannelView {
                l: ch.l,
                radius: ch.radius,
                ae: ch.ae.iter().map(Vec::as_slice).collect(),
                ps: ch.ps.iter().map(Vec::as_slice).collect(),
                reference: &ch.reference,
            })
            .collect(),
    }
}

#[derive(Clone)]
pub struct Multipole {
    pub l: usize,
    pub m: i32,
    pub block: DMatrix<f64>,
}
pub struct AtomTerms {
    pub projectors: Vec<Projector>,
    pub coupling: DMatrix<f64>,
    pub ks_difference: DMatrix<f64>,
    pub overlap: DMatrix<f64>,
    pub multipoles: Vec<Multipole>,
    pub factors: Vec<DMatrix<f64>>,
    pub weights: Vec<f64>,
    pub _memory: mandacaru_math::Reservation,
}

/// The finished terms of a species, without the reservation that charges a caller's budget.
#[derive(Clone)]
struct Terms {
    projectors: Vec<Projector>,
    coupling: DMatrix<f64>,
    ks_difference: DMatrix<f64>,
    overlap: DMatrix<f64>,
    multipoles: Vec<Multipole>,
    factors: Vec<DMatrix<f64>>,
    weights: Vec<f64>,
}

impl Terms {
    fn bytes(&self) -> usize {
        let matrices = 3 + self.multipoles.len() + self.factors.len();
        let side = self.coupling.nrows();
        matrices * side * side * size_of::<f64>()
            + self.weights.len() * size_of::<f64>()
            + self.projectors.len() * size_of::<Projector>()
            + (4 << 10)
    }

    fn with(self, memory: mandacaru_math::Reservation) -> AtomTerms {
        AtomTerms {
            projectors: self.projectors,
            coupling: self.coupling,
            ks_difference: self.ks_difference,
            overlap: self.overlap,
            multipoles: self.multipoles,
            factors: self.factors,
            weights: self.weights,
            _memory: memory,
        }
    }
}

/// The finished terms kept for the next call that asks for the same species, oldest first. The
/// terms depend on the radial tables, matrices and radii the digest of [`fingerprint`] covers and
/// on nothing else (no context, no precision, no thread count), and a run builds the same few
/// species again and again; the store is bounded by [`STORE_ENTRIES`] and [`STORE_BYTES`], and a
/// caller gets a copy of what it holds, charged to its own budget like a build.
static STORE: std::sync::Mutex<Vec<(String, usize, Terms)>> = std::sync::Mutex::new(Vec::new());
const STORE_ENTRIES: usize = 16;
const STORE_BYTES: usize = 32 << 20;
/// The smallest memory budget a context must have for the store to answer: a smaller budget is a
/// request to be held to what a build holds, so such a context always builds, and a refusal by the
/// budget never depends on what ran before.
const STORE_MIN_BUDGET: usize = 256 << 20;

fn feed(hasher: &mut mandacaru_math::sha256::Hasher, values: &[f64]) {
    hasher.update(&(values.len() as u64).to_le_bytes());
    for value in values {
        hasher.update(&value.to_le_bytes());
    }
}

/// The digest of every number [`build`] reads from `species`, each one by its bits: the knots, the
/// core density and smooth core on them, the compensation radius, and per channel its `l`, radius,
/// partial waves, reference, overlap, coupling, exchange-correlation and core exchange.
fn fingerprint(species: &Species) -> String {
    let mut hasher = mandacaru_math::sha256::Hasher::new();
    feed(&mut hasher, species.ionic.knots.as_slice());
    match species.core_density.as_deref() {
        Some(core) => {
            hasher.update(&[1]);
            feed(&mut hasher, core);
        }
        None => hasher.update(&[0]),
    }
    feed(&mut hasher, species.xc_core.values.as_slice());
    feed(&mut hasher, &[species.compensation_radius]);
    hasher.update(&(species.channels.len() as u64).to_le_bytes());
    for ch in &species.channels {
        hasher.update(&(ch.l as u64).to_le_bytes());
        feed(&mut hasher, &[ch.radius]);
        hasher.update(&(ch.ae.len() as u64).to_le_bytes());
        for wave in ch.ae.iter().chain(&ch.ps) {
            feed(&mut hasher, wave);
        }
        for matrix in [
            &ch.reference,
            &ch.overlap,
            &ch.coupling,
            &ch.xc,
            &ch.core_exchange,
        ] {
            hasher.update(&(matrix.nrows() as u64).to_le_bytes());
            feed(&mut hasher, matrix.as_slice());
        }
    }
    hasher.finish()
}

/// The terms of `species`: the ones an earlier call built for the same numbers, from a bounded
/// store (copied out, bit for bit), or built now. The budget is charged as a build charges it
/// either way; a context with a budget below [`STORE_MIN_BUDGET`] builds.
pub fn build(ctx: &Context, species: &Species) -> Result<AtomTerms> {
    let view = view(species);
    let projectors = layout(&view);
    let p = projectors.len();
    let pp = product(&[p, p])?;
    if p == 0 {
        return Err(invalid("PAW species has no projectors"));
    }
    let lmax = projectors.iter().map(|p| p.l).max().unwrap_or(0) * 2;
    let memory = ctx.reserve(
        product(&[pp, pp, 8, 6])?
            .checked_add(product(&[pp, POINTS, 16, lmax + 1])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    if ctx.memory_limit() < STORE_MIN_BUDGET {
        return build_terms(species, &view, projectors).map(|terms| terms.with(memory));
    }
    let key = fingerprint(species);
    {
        let store = STORE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, found)) = store.iter().find(|(stored, _, _)| *stored == key) {
            return Ok(found.clone().with(memory));
        }
    }
    let built = build_terms(species, &view, projectors)?;
    let bytes = built.bytes();
    if bytes <= STORE_BYTES {
        let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
        if !store.iter().any(|(stored, _, _)| *stored == key) {
            while store.len() >= STORE_ENTRIES
                || store.iter().map(|(_, held, _)| held).sum::<usize>() + bytes > STORE_BYTES
            {
                store.remove(0);
            }
            store.push((key, bytes, built.clone()));
        }
    }
    Ok(built.with(memory))
}

fn build_terms(
    species: &Species,
    view: &SpeciesView<'_>,
    projectors: Vec<Projector>,
) -> Result<Terms> {
    let p = projectors.len();
    let tables = Tables::new(view, &projectors)?;
    let gaunts = &tables.gaunts;
    let source = species.ionic.knots.as_slice();
    let mut multipoles = Vec::new();
    for (l, m, g) in gaunts {
        if g.iter().all(|&v| v == 0.) {
            continue;
        }
        let mut block = DMatrix::zeros(p, p);
        for (a, pa) in projectors.iter().enumerate() {
            for (b, pb) in projectors.iter().enumerate() {
                if g[(a, b)] == 0. {
                    continue;
                }
                let ca = &species.channels[pa.channel];
                let cb = &species.channels[pb.channel];
                let moment = if *l == 0 && pa.channel == pb.channel {
                    ca.overlap[(pa.radial, pb.radial)]
                } else {
                    radial_moment(
                        source,
                        ca.radius.max(cb.radius),
                        [&ca.ae[pa.radial], &cb.ae[pb.radial]],
                        [&ca.ps[pa.radial], &cb.ps[pb.radial]],
                        *l,
                    )?
                };
                block[(a, b)] = moment * g[(a, b)];
            }
        }
        if block.iter().any(|v| v.abs() > 1e-14) {
            multipoles.push(Multipole {
                l: *l,
                m: *m,
                block,
            });
        }
    }
    let w = pair_tensor(&tables, None)?;
    let mut coupling = DMatrix::zeros(p, p);
    let mut ks_coupling = DMatrix::zeros(p, p);
    let mut overlap = DMatrix::zeros(p, p);
    let mut reference = DMatrix::zeros(p, p);
    for (a, pa) in projectors.iter().enumerate() {
        for (b, pb) in projectors.iter().enumerate() {
            if pa.channel == pb.channel && pa.m == pb.m {
                let ch = &species.channels[pa.channel];
                coupling[(a, b)] = ch.coupling[(pa.radial, pb.radial)]
                    - ch.xc[(pa.radial, pb.radial)]
                    + ch.core_exchange[(pa.radial, pb.radial)];
                ks_coupling[(a, b)] = ch.coupling[(pa.radial, pb.radial)];
                overlap[(a, b)] = ch.overlap[(pa.radial, pb.radial)];
                reference[(a, b)] = ch.reference[(pa.radial, pb.radial)];
            }
        }
    }
    for a in 0..p {
        for b in 0..p {
            coupling[(a, b)] -= (0..p)
                .map(|c| {
                    (0..p)
                        .map(|d| w[(a * p + b, c * p + d)] * reference[(c, d)])
                        .sum::<f64>()
                })
                .sum::<f64>();
        }
    }
    let (values, vectors) = real_eigen(w)?;
    let floor = values.iter().map(|v| v.abs()).fold(0., f64::max) * 1e-10;
    let keep: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.abs() > floor)
        .map(|(i, _)| i)
        .collect();
    let factors = keep
        .iter()
        .map(|&k| {
            DMatrix::from_fn(p, p, |a, b| {
                0.5 * (vectors[(a * p + b, k)] + vectors[(b * p + a, k)])
            })
        })
        .collect();
    let weights = keep.iter().map(|&k| values[k]).collect();
    Ok(Terms {
        ks_difference: ks_coupling - &coupling,
        projectors,
        coupling,
        overlap,
        multipoles,
        factors,
        weights,
    })
}

/// One channel of the molecular PAW Hartree-Fock one-center operator, raw projectors, the same for
/// every `m` (`refs x refs`): the reference atom's one-center exchange-correlation `xc`, its
/// projected density per `m` (`reference`), the frozen core's exchange with the valence
/// (`core_exchange`, `paw::core_exchange`) and `onsite = -xc - Delta W . reference + core_exchange`, the operator less the
/// dataset's coupling ([`build`], the molecule's own `Delta W`).
pub struct HartreeFockChannel {
    pub l: usize,
    pub xc: DMatrix<f64>,
    pub reference: DMatrix<f64>,
    pub core_exchange: DMatrix<f64>,
    pub onsite: DMatrix<f64>,
}

/// The [`HartreeFockChannel`]s of `dataset`, the molecule's own one-center operator (one owner for
/// the molecule and the supercell). A frozen core whose record has no core states for a nonzero
/// core is refused by name, as in the molecule; an open core uses its spin-averaged fractional
/// occupation. A spin-orbit dataset is read for its scalar channels (the molecule reads it the
/// same way); its spin-orbit projector term is not in the operator, the crystal carries it apart.
pub fn hartree_fock_onsite_channels(
    ctx: &Context,
    dataset: &super::record::PawDataset,
) -> Result<Vec<HartreeFockChannel>> {
    let species = Species::from_dataset(ctx, dataset, true, true)?;
    if let Some(reason) = &species.core_refusal {
        return Err(invalid(reason.clone()));
    }
    let terms = build(ctx, &species)?;
    let mut out = Vec::new();
    for (index, channel) in species.channels.iter().enumerate() {
        let rows: Vec<usize> = (0..terms.projectors.len())
            .filter(|&a| terms.projectors[a].channel == index && terms.projectors[a].m == 0)
            .collect();
        out.push(HartreeFockChannel {
            l: channel.l,
            xc: channel.xc.clone(),
            reference: channel.reference.clone(),
            core_exchange: channel.core_exchange.clone(),
            onsite: DMatrix::from_fn(rows.len(), rows.len(), |i, j| {
                -terms.ks_difference[(rows[i], rows[j])]
            }),
        });
    }
    Ok(out)
}
