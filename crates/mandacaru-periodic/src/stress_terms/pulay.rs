//! S-1..S-6: the matrix terms of the stress, `sum_{s,k} deg w_k Re tr[D dh_ab - W dS_ab]` (S-6 is a
//! meta-GGA's kinetic-density operator, [`Term::KineticDensity`]).
//!
//! The force engine's algebra with the strain tangent: the overlap enters through `-W dS`, the
//! kinetic, local and short-range matrices through `D dM`, and the projections through
//! `Z = H_C C^+ D - q C^+ W` (`p x m`, `H_C = D_ion + sum_a m_a B_a (+ O_s)`):
//! `dE_C = 2 Re sum_{mu,p} dC_ab[mu,p] Z[p,mu]`. Nothing is owner-masked; the +U operator joins
//! `D_ion` here and nowhere else, so `-W dS` carries it through the bands.
use super::{spin_orbit, SpinMatrices, Strain, Tensor};
use crate::{gradient::Frozen, gradient::Matrix, gradient::Term, ranks::Share};
use mandacaru_communications::Ranks;
use mandacaru_math::{product, Real, Result};
use num_complex::Complex;

/// The five matrix terms, `dE/d eps_ab`.
pub struct Terms {
    pub overlap: Tensor<f64>,
    pub kinetic: Tensor<f64>,
    pub local: Tensor<f64>,
    pub short_range: Tensor<f64>,
    pub projection: Tensor<f64>,
    /// S-6, a meta-GGA's `T_tau = 1/2 <grad chi | v_tau | grad chi>` (zero otherwise).
    pub kinetic_density: Tensor<f64>,
    /// SO-1 (spinor requests; zero otherwise).
    pub spin_orbit: Tensor<f64>,
}

/// `Re sum_{ij} left[i, j] right[j, i]` (`Re tr[left right]`).
fn trace<R: Real>(left: &Matrix<R>, right: &Matrix<R>) -> R {
    let (n, m) = left.shape();
    let mut sum = Complex::new(R::ZERO, R::ZERO);
    for j in 0..m {
        for i in 0..n {
            sum += left[(i, j)] * right[(j, i)];
        }
    }
    sum.re
}

/// `D_ion + sum_a m_a B_a (+ O)`: the projector-space operator of one spin channel.
pub fn projector_operator<R: Real, S: Strain<R>>(
    s: &S,
    fields: &S::Fields,
    hubbard: Option<&Matrix<R>>,
) -> Matrix<R> {
    let mut operator = s.ion_operator().clone();
    for (block, &m) in s.blocks().iter().zip(s.moments(fields)) {
        operator += block * m;
    }
    if let Some(o) = hubbard {
        operator += o;
    }
    operator
}

/// What one k-point contributes: every number is already weighted by `deg w_k` and signed, one per
/// strain direction, produced on a k-point lane.
struct KData<R: Real> {
    /// Per spin channel, per term in [`Term::of`] order, per direction.
    terms: Vec<Vec<Vec<R>>>,
    /// Per spin channel, per direction.
    projection: Vec<Vec<R>>,
    /// The spin-orbit share of each spin channel's bands, per direction (a spinor; else empty).
    spin_orbit: Vec<Vec<R>>,
}

impl<R: Real> KData<R> {
    /// The numbers of one point in a fixed order: per spin channel, its terms by direction, then
    /// its projection by direction (a spinor's share is not among them: no group of ranks forms
    /// it).
    fn flatten(&self, into: &mut Vec<f64>) {
        for (per_term, projection) in self.terms.iter().zip(&self.projection) {
            for values in per_term {
                into.extend(values.iter().map(|x| x.report()));
            }
            into.extend(projection.iter().map(|x| x.report()));
        }
    }

    /// The inverse of [`KData::flatten`] for `spins` channels, `terms` terms and `n` directions.
    fn unflatten(numbers: &[f64], (spins, terms, n): (usize, usize, usize)) -> Result<Self> {
        if numbers.len() != spins * (terms + 1) * n {
            return Err(mandacaru_math::Error::Invalid(
                "a k-point's strain terms arrived with the wrong length".into(),
            ));
        }
        let mut chunks = numbers.chunks(n);
        let mut data = KData::<R> {
            terms: Vec::with_capacity(spins),
            projection: Vec::with_capacity(spins),
            spin_orbit: Vec::new(),
        };
        for _ in 0..spins {
            data.terms
                .push(chunks.by_ref().take(terms).map(widened::<R>).collect());
            data.projection
                .push(chunks.next().map(widened::<R>).unwrap_or_default());
        }
        Ok(data)
    }
}

/// Float64 numbers as `R`, each rounded once.
fn widened<R: Real>(numbers: &[f64]) -> Vec<R> {
    numbers.iter().map(|&x| R::constant(x)).collect()
}

pub fn contract<R: Real, S: Strain<R>>(s: &S, frozen: &Frozen<S::Fields, R>) -> Result<Terms> {
    contract_on(s, Ranks::whole(), frozen)
}

/// [`contract`] on caller-supplied `D(k)` and `W(k)` matrices (e.g. a supercell's densities
/// folded to the mesh) with an optional extra `p x p` projector operator per spin channel.
pub fn contract_matrices<R: Real, S: Strain<R>>(
    s: &S,
    fields: &S::Fields,
    extra: Option<&[Matrix<R>]>,
    matrices: impl Fn(usize, usize) -> (Matrix<R>, Matrix<R>) + Sync,
) -> Result<Terms> {
    contract_with(s, Ranks::whole(), fields, extra, None, matrices)
}

/// [`contract`] with the k-points split across `ranks`: every rank forms the terms of the points
/// it owns, the ranks gather them in the order of the points, and each adds them as one process
/// does.
pub(crate) fn contract_on<R: Real, S: Strain<R>>(
    s: &S,
    ranks: Ranks<'_>,
    frozen: &Frozen<S::Fields, R>,
) -> Result<Terms> {
    let l = s.layout();
    contract_with(
        s,
        ranks,
        &frozen.fields,
        frozen.hubbard.as_deref(),
        frozen.hubbard_orthonormal.as_ref(),
        |spin, k| {
            let bands = &frozen.state.bands[spin][k];
            let mut weighted = bands.weighted(l.reference);
            if let Some(ortho) = &frozen.hubbard_orthonormal {
                weighted -= &ortho.dw_metric[spin][k];
            }
            (bands.density(), weighted)
        },
    )
}

fn contract_with<R: Real, S: Strain<R>>(
    s: &S,
    ranks: Ranks<'_>,
    fields: &S::Fields,
    extra: Option<&[Matrix<R>]>,
    ortho: Option<&crate::gradient::OrthonormalHubbard<R>>,
    matrices: impl Fn(usize, usize) -> (Matrix<R>, Matrix<R>) + Sync,
) -> Result<Terms> {
    let l = s.layout();
    if !ranks.is_whole() && (l.request.spinor || ortho.is_some()) {
        return Err(mandacaru_math::Error::Unsupported(
            "the stress of a spin-orbit or DFT+U crystal does not split its k-points across ranks"
                .into(),
        ));
    }
    let directions = s.directions();
    let n = directions.len();
    let terms = Term::of(&l.request.functional)?;
    let mut sums: Vec<Vec<R>> = vec![vec![R::ZERO; n]; 7];
    // What one point holds: C and the n tangents dC (m x p), and what the provider works with.
    let per_lane = crate::gradient::matrix_bytes(2 + n, l.m, l.p)?
        .checked_add(s.lane_bytes(terms.len())?)
        .ok_or(mandacaru_math::Error::Overflow)?;
    let produce = |k: usize| -> Result<KData<R>> {
        let w = R::constant(l.degeneracy * l.weights[k]);
        let c = s.projection(k)?;
        let dc = s.projection_strain(k, directions.as_slice())?;
        let spin_matrices: Vec<SpinMatrices<R>> = (0..l.spins)
            .map(|spin| {
                let (density, weighted) = matrices(spin, k);
                SpinMatrices { density, weighted }
            })
            .collect();
        let values = s.matrix_strain(k, fields, &spin_matrices, &terms, directions.as_slice())?;
        let mut weighted = Vec::with_capacity(l.spins);
        let mut projection = Vec::with_capacity(l.spins);
        for (spin, per_term) in values.into_iter().enumerate() {
            weighted.push(
                terms
                    .iter()
                    .zip(per_term)
                    .map(|(&term, per_direction)| {
                        // P1 enters the energy through -W dS, every other term through D dH.
                        let sign = if term == Term::Overlap {
                            -R::ONE
                        } else {
                            R::ONE
                        };
                        per_direction.into_iter().map(|x| sign * w * x).collect()
                    })
                    .collect(),
            );
            let hubbard = match ortho {
                Some(ortho) => Some(&ortho.operators[spin][k]),
                None => extra.and_then(|o| o.get(spin)),
            };
            let operator = projector_operator(s, fields, hubbard);
            let cd = c.adjoint() * &spin_matrices[spin].density;
            let mut z =
                &operator * &cd - s.augmentation() * c.adjoint() * &spin_matrices[spin].weighted;
            if let Some(ortho) = ortho {
                z += &ortho.z_metric[spin][k];
            }
            // `Re tr[dC Z]` with `dC` (m x p) and `Z` (p x m).
            projection.push(
                dc.iter()
                    .map(|dc| R::constant(2.) * w * trace(dc, &z))
                    .collect(),
            );
        }
        // The spin-orbit matrix moves with the strain only through its own projections: no
        // `dS`, no hat, no `W`. `D` is the spinor density in the doubled frame.
        let spin_orbit = if l.request.spinor {
            spin_matrices
                .iter()
                .map(|m| spin_orbit::share_k(s, w, k, &m.density))
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        Ok(KData {
            terms: weighted,
            projection,
            spin_orbit,
        })
    };
    // The contraction of each point in k order, as the serial loop ran it.
    let consume = |_: usize, data: KData<R>| -> Result<()> {
        let add = |to: &mut Vec<R>, from: &[R]| to.iter_mut().zip(from).for_each(|(t, f)| *t += *f);
        for (per_term, projection) in data.terms.iter().zip(&data.projection) {
            for (&term, values) in terms.iter().zip(per_term) {
                let slot = match term {
                    Term::Overlap => 0,
                    Term::Kinetic => 1,
                    Term::Local => 2,
                    Term::ShortRange => 3,
                    Term::KineticDensity => 5,
                };
                add(&mut sums[slot], values);
            }
            add(&mut sums[4], projection);
        }
        for share in &data.spin_orbit {
            add(&mut sums[6], share);
        }
        Ok(())
    };
    s.prepare(ranks)?;
    let (nk, mut consume) = (l.weights.len(), consume);
    if ranks.is_whole() {
        crate::gradient::kpoint_windows(s.context(), nk, per_lane, produce, consume)?;
    } else {
        let width = (l.spins, terms.len(), n);
        let share = Share::on(ranks, nk);
        let each = l.spins * (terms.len() + 1) * n;
        // The flattened data of this rank's points and, after the gather, those of every rank:
        // both reserved before they are built (the gather holds its own copies while it runs).
        let _own = ranks.hold(product(&[share.points.len(), each])?)?;
        let _all = ranks.hold(product(&[nk, each])?)?;
        let mut own = Vec::with_capacity(share.points.len() * each);
        crate::gradient::kpoint_windows_range(
            s.context(),
            share.points.clone(),
            per_lane,
            produce,
            |_, data: KData<R>| {
                data.flatten(&mut own);
                Ok(())
            },
        )?;
        let all = ranks.gather(nk, each, &own)?;
        for (k, numbers) in all.chunks(each).enumerate() {
            consume(k, KData::unflatten(numbers, width)?)?;
        }
    }
    let [overlap, kinetic, local, short_range, projection, kinetic_density, spin_orbit] =
        std::array::from_fn(|i| {
            // Assembled in the crystal's scalar; the tensor is carried as exact `f64` numbers.
            directions
                .assemble_in(&sums[i])
                .map(|row| row.map(|x| x.report()))
        });
    Ok(Terms {
        overlap,
        kinetic,
        local,
        short_range,
        projection,
        kinetic_density,
        spin_orbit,
    })
}
