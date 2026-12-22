//! Multipole moments and exact valence Coulomb/exchange corrections.
use super::{data::Species, invalid};
use crate::{
    multipole_pairs::radial_moment, pair_tables::layout, pair_tables::pair_tensor,
    pair_tables::ChannelView, pair_tables::Projector, pair_tables::SpeciesView,
    pair_tables::Tables, pair_tables::POINTS,
};
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::{product, Context, Real, Result};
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
pub struct Multipole<R: Real = f64> {
    pub l: usize,
    pub m: i32,
    pub block: DMatrix<R>,
}
/// The one-center terms of a species formed in the scalar `R` (float64 by default).
pub struct AtomTerms<R: Real = f64> {
    pub projectors: Vec<Projector>,
    pub coupling: DMatrix<R>,
    pub ks_difference: DMatrix<R>,
    pub overlap: DMatrix<R>,
    pub multipoles: Vec<Multipole<R>>,
    pub factors: Vec<DMatrix<R>>,
    pub weights: Vec<R>,
    pub _memory: mandacaru_math::Reservation,
}

/// The finished terms of a species, without the reservation that charges a caller's budget.
#[derive(Clone)]
struct Terms<R: Real> {
    projectors: Vec<Projector>,
    coupling: DMatrix<R>,
    ks_difference: DMatrix<R>,
    overlap: DMatrix<R>,
    multipoles: Vec<Multipole<R>>,
    factors: Vec<DMatrix<R>>,
    weights: Vec<R>,
}

/// The scalars a species' terms are kept for: one store each ([`STORE_ENTRIES`] and
/// [`STORE_BYTES`] bound each), so a float32 build never reads float64 terms.
pub trait TermsStore: Real {
    #[doc(hidden)]
    fn store() -> &'static std::sync::Mutex<Vec<(String, usize, TermsOf<Self>)>>;
}

/// The opaque finished terms a [`TermsStore`] holds.
#[derive(Clone)]
pub struct TermsOf<R: Real>(Terms<R>);

macro_rules! terms_store {
    ($t:ty) => {
        impl TermsStore for $t {
            fn store() -> &'static std::sync::Mutex<Vec<(String, usize, TermsOf<Self>)>> {
                static STORE: std::sync::Mutex<Vec<(String, usize, TermsOf<$t>)>> =
                    std::sync::Mutex::new(Vec::new());
                &STORE
            }
        }
    };
}
terms_store!(f64);
terms_store!(f32);

impl<R: Real> Terms<R> {
    fn bytes(&self) -> usize {
        let matrices = 3 + self.multipoles.len() + self.factors.len();
        let side = self.coupling.nrows();
        matrices * side * side * size_of::<R>()
            + self.weights.len() * size_of::<R>()
            + self.projectors.len() * size_of::<Projector>()
            + (4 << 10)
    }

    fn with(self, memory: mandacaru_math::Reservation) -> AtomTerms<R> {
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

/// The terms of a raw-basis species from those of its dual-basis companion: every `p x p` term is
/// conjugated by the channels' transform, `X_raw = T X_dual T^T` (`W_raw = (T x T) W_dual (T x T)^T`
/// keeps the factors' weights and carries each factor the same way). The terms are formed where the
/// partial waves are not the large combinations of the raw ones, so the raw layout does not lose
/// `cond(V)^2 epsilon` of them at float32.
fn carry_to_raw<R: Real>(
    species: &Species,
    projectors: &[Projector],
    dual: AtomTerms<R>,
) -> Result<AtomTerms<R>> {
    let p = projectors.len();
    if dual.projectors.len() != p {
        return Err(invalid(
            "the dual companion of a species has another projector list",
        ));
    }
    let t = DMatrix::<R>::from_fn(p, p, |a, b| {
        let (pa, pb) = (&projectors[a], &projectors[b]);
        if pa.channel == pb.channel && pa.m == pb.m {
            R::constant(species.channels[pa.channel].transform[(pa.radial, pb.radial)])
        } else {
            R::ZERO
        }
    });
    let tt = t.transpose();
    let carry = |m: &DMatrix<R>| &t * m * &tt;
    Ok(AtomTerms {
        projectors: projectors.to_vec(),
        coupling: carry(&dual.coupling),
        ks_difference: carry(&dual.ks_difference),
        overlap: carry(&dual.overlap),
        multipoles: dual
            .multipoles
            .iter()
            .map(|m| Multipole {
                l: m.l,
                m: m.m,
                block: carry(&m.block),
            })
            .collect(),
        factors: dual.factors.iter().map(carry).collect(),
        weights: dual.weights.clone(),
        _memory: dual._memory,
    })
}

/// The finished terms kept for the next call that asks for the same species, oldest first. The
/// terms depend on the radial tables, matrices and radii the digest of [`fingerprint`] covers and
/// on nothing else (no context, no thread count) but the scalar, which picks the store, and a run
/// builds the same few species again and again; each store is bounded by [`STORE_ENTRIES`] and
/// [`STORE_BYTES`], and a caller gets a copy of what it holds, charged to its own budget like a
/// build.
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
    build_in::<f64>(ctx, species)
}

/// [`build`] with the terms formed in the scalar `R` from the record's numbers, each rounded once
/// where it enters.
pub fn build_in<R: TermsStore>(ctx: &Context, species: &Species) -> Result<AtomTerms<R>> {
    let view = view(species);
    let projectors = layout(&view);
    if let (Some(dual), true) = (
        species.dual.as_deref(),
        R::PRECISION == mandacaru_math::storage::Precision::Float32,
    ) {
        return carry_to_raw(species, &projectors, build_in::<R>(ctx, dual)?);
    }
    let p = projectors.len();
    let pp = product(&[p, p])?;
    if p == 0 {
        return Err(invalid("PAW species has no projectors"));
    }
    let lmax = projectors.iter().map(|p| p.l).max().unwrap_or(0) * 2;
    let memory = ctx.reserve(
        product(&[pp, pp, size_of::<R>(), 6])?
            .checked_add(product(&[pp, POINTS, 2 * size_of::<R>(), lmax + 1])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    if ctx.memory_limit() < STORE_MIN_BUDGET {
        return build_terms::<R>(species, &view, projectors).map(|terms| terms.with(memory));
    }
    let key = fingerprint(species);
    {
        let store = R::store().lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, found)) = store.iter().find(|(stored, _, _)| *stored == key) {
            return Ok(found.0.clone().with(memory));
        }
    }
    let built = build_terms::<R>(species, &view, projectors)?;
    let bytes = built.bytes();
    if bytes <= STORE_BYTES {
        let mut store = R::store().lock().unwrap_or_else(|e| e.into_inner());
        if !store.iter().any(|(stored, _, _)| *stored == key) {
            while store.len() >= STORE_ENTRIES
                || store.iter().map(|(_, held, _)| held).sum::<usize>() + bytes > STORE_BYTES
            {
                store.remove(0);
            }
            store.push((key, bytes, TermsOf(built.clone())));
        }
    }
    Ok(built.with(memory))
}

fn build_terms<R: Real>(
    species: &Species,
    view: &SpeciesView<'_>,
    projectors: Vec<Projector>,
) -> Result<Terms<R>> {
    let p = projectors.len();
    let tables = Tables::<R>::new(view, &projectors)?;
    let gaunts = &tables.gaunts;
    // the record's numbers, each rounded once to `R`
    let round = |values: &[f64]| -> Vec<R> { values.iter().map(|v| R::constant(*v)).collect() };
    let source = round(species.ionic.knots.as_slice());
    let waves: Vec<(Vec<Vec<R>>, Vec<Vec<R>>)> = species
        .channels
        .iter()
        .map(|c| {
            (
                c.ae.iter().map(|w| round(w)).collect(),
                c.ps.iter().map(|w| round(w)).collect(),
            )
        })
        .collect();
    let mut multipoles = Vec::new();
    for (l, m, g) in gaunts {
        if g.iter().all(|&v| v == R::ZERO) {
            continue;
        }
        let mut block = DMatrix::<R>::zeros(p, p);
        for (a, pa) in projectors.iter().enumerate() {
            for (b, pb) in projectors.iter().enumerate() {
                if g[(a, b)] == R::ZERO {
                    continue;
                }
                let ca = &species.channels[pa.channel];
                let cb = &species.channels[pb.channel];
                let moment = if *l == 0 && pa.channel == pb.channel {
                    R::constant(ca.overlap[(pa.radial, pb.radial)])
                } else {
                    radial_moment(
                        &source,
                        R::constant(ca.radius.max(cb.radius)),
                        [
                            &waves[pa.channel].0[pa.radial],
                            &waves[pb.channel].0[pb.radial],
                        ],
                        [
                            &waves[pa.channel].1[pa.radial],
                            &waves[pb.channel].1[pb.radial],
                        ],
                        *l,
                    )?
                };
                block[(a, b)] = moment * g[(a, b)];
            }
        }
        if block.iter().any(|v| v.mag() > R::constant(1e-14)) {
            multipoles.push(Multipole {
                l: *l,
                m: *m,
                block,
            });
        }
    }
    let w = pair_tensor::<R>(&tables, None)?;
    let mut coupling = DMatrix::<R>::zeros(p, p);
    let mut ks_coupling = DMatrix::<R>::zeros(p, p);
    let mut overlap = DMatrix::<R>::zeros(p, p);
    let mut reference = DMatrix::<R>::zeros(p, p);
    for (a, pa) in projectors.iter().enumerate() {
        for (b, pb) in projectors.iter().enumerate() {
            if pa.channel == pb.channel && pa.m == pb.m {
                let ch = &species.channels[pa.channel];
                let at = (pa.radial, pb.radial);
                coupling[(a, b)] = R::constant(ch.coupling[at]) - R::constant(ch.xc[at])
                    + R::constant(ch.core_exchange[at]);
                ks_coupling[(a, b)] = R::constant(ch.coupling[at]);
                overlap[(a, b)] = R::constant(ch.overlap[at]);
                reference[(a, b)] = R::constant(ch.reference[at]);
            }
        }
    }
    for a in 0..p {
        for b in 0..p {
            coupling[(a, b)] -= (0..p)
                .map(|c| {
                    (0..p)
                        .map(|d| w[(a * p + b, c * p + d)] * reference[(c, d)])
                        .fold(-R::ZERO, |sum, x| sum + x)
                })
                .fold(-R::ZERO, |sum, x| sum + x);
        }
    }
    let (values, vectors) = real_eigen(w)?;
    let floor = values
        .iter()
        .map(|v| v.mag())
        .fold(R::ZERO, |m, v| if v > m { v } else { m })
        * R::constant(1e-10);
    let keep: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.mag() > floor)
        .map(|(i, _)| i)
        .collect();
    let half = R::constant(0.5);
    let factors = keep
        .iter()
        .map(|&k| {
            DMatrix::from_fn(p, p, |a, b| {
                half * (vectors[(a * p + b, k)] + vectors[(b * p + a, k)])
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
pub struct HartreeFockChannel<R: Real = f64> {
    pub l: usize,
    pub xc: DMatrix<R>,
    pub reference: DMatrix<R>,
    pub core_exchange: DMatrix<R>,
    pub onsite: DMatrix<R>,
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
    hartree_fock_onsite_channels_in::<f64>(ctx, dataset)
}

/// [`hartree_fock_onsite_channels`] with the species' blocks and `Delta W` formed in the scalar
/// `R` of the calculation.
pub fn hartree_fock_onsite_channels_in<R: TermsStore + mandacaru_models::xc::Scalar>(
    ctx: &Context,
    dataset: &super::record::PawDataset,
) -> Result<Vec<HartreeFockChannel<R>>> {
    let species = Species::from_dataset_in::<R>(ctx, dataset, true, None)?;
    if let Some(reason) = &species.core_refusal {
        return Err(invalid(reason.clone()));
    }
    let terms = build_in::<R>(ctx, &species)?;
    let matrix = |m: &DMatrix<f64>| m.map(|x| <R as Real>::constant(x));
    let mut out = Vec::new();
    for (index, channel) in species.channels.iter().enumerate() {
        let rows: Vec<usize> = (0..terms.projectors.len())
            .filter(|&a| terms.projectors[a].channel == index && terms.projectors[a].m == 0)
            .collect();
        out.push(HartreeFockChannel {
            l: channel.l,
            xc: matrix(&channel.xc),
            reference: matrix(&channel.reference),
            core_exchange: matrix(&channel.core_exchange),
            onsite: DMatrix::from_fn(rows.len(), rows.len(), |i, j| {
                -terms.ks_difference[(rows[i], rows[j])]
            }),
        });
    }
    Ok(out)
}
