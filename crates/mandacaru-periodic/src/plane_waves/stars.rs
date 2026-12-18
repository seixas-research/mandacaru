//! The whole k mesh a listing of the plane-wave route stands for, as the exact exchange needs it.
//!
//! A hybrid's exchange of one state sums over the occupied states of EVERY point of the mesh. The
//! medium lists fewer points when the setup reduced the mesh: by time reversal (a point without its
//! `-k` partner stands for both) or by the operations of the space group (one point per star).
//! [`Stars`] says, for every listed point, the points of the whole mesh it stands for: where each
//! sits in the Brillouin zone (the wave vector its pair densities and kernel are formed with), the
//! weight of one such point, and how the listed state is moved there. The states of a point of a
//! star are those of the listed one, rotated (`crate::star`: the periodic part permuted on the grid,
//! the projections through the rotation of the projectors) and conjugated when reached through time
//! reversal; nothing of the plane-wave basis at the moved point is needed, because the pair
//! densities live on the density grid.
//!
//! A mesh listed whole has one place per point, [`How::Same`], at the listed weight: the exchange
//! of such a mesh runs the arithmetic it always ran.

use crate::{
    input::{has_partner, Crystal},
    real::PeriodicReal,
    screened_augmentation::Augmentation,
    star::{self, Image, Reduction},
};
use mandacaru_math::{Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::borrow::Cow;

/// How a listed state reaches a point of the mesh.
#[derive(Clone, Copy, Debug)]
pub(super) enum How {
    /// It is the listed point itself.
    Same,
    /// The time-reversed partner at `-k` of a point whose partner the mesh does not list.
    Reversed,
    /// The image of an operation of the space group (and time reversal when the image says so).
    Rotated(Image),
}

/// One point of the whole mesh, reached from a listed one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Place<R: Real> {
    pub how: How,
    /// The Cartesian wave vector of the point (a representative, not folded into the first zone:
    /// the periodic parts moved there are the ones of exactly this vector).
    pub k: [f64; 3],
    /// The weight of one point of the whole mesh.
    pub weight: R,
}

/// The places of every listed point.
pub(super) struct Stars<R: Real> {
    reduction: Option<Reduction>,
    places: Vec<Vec<Place<R>>>,
    whole: bool,
    /// 2 for a spinor (its components stacked), else 1.
    components: usize,
}

impl<R: PeriodicReal> Stars<R> {
    /// The places of the points of `medium`'s listing.
    pub(super) fn new(medium: &Crystal<R>) -> Result<Self> {
        let nk = medium.points.len();
        if star::reduced(medium) {
            let reduction = Reduction::new(medium)?;
            let places = (0..nk)
                .map(|q| {
                    reduction.stars[q]
                        .iter()
                        .map(|image| Place {
                            how: How::Rotated(*image),
                            k: image.k,
                            weight: reduction.weight(medium, q),
                        })
                        .collect()
                })
                .collect();
            return Ok(Self {
                reduction: Some(reduction),
                places,
                whole: false,
                components: if medium.spinor { 2 } else { 1 },
            });
        }
        let mut whole = true;
        let mut places = Vec::with_capacity(nk);
        for (q, point) in medium.points.iter().enumerate() {
            let own = Place {
                how: How::Same,
                k: point.k,
                weight: point.weight,
            };
            if has_partner(&medium.points, q) {
                places.push(vec![own]);
            } else {
                if medium.spinor && !medium.time_reversal {
                    return Err(crate::invalid(
                        "a magnetic spinor crystal has no time-reversal partner states: its hybrid \
                         exchange needs the whole k mesh",
                    ));
                }
                // The listed point stands for itself and `-k`, at half its weight each.
                whole = false;
                let half = point.weight * R::constant(0.5);
                places.push(vec![
                    Place {
                        weight: half,
                        ..own
                    },
                    Place {
                        how: How::Reversed,
                        k: point.k.map(|x| -x),
                        weight: half,
                    },
                ]);
            }
        }
        Ok(Self {
            reduction: None,
            places,
            whole,
            components: if medium.spinor { 2 } else { 1 },
        })
    }

    /// The places of listed point `q`.
    pub(super) fn places(&self, q: usize) -> &[Place<R>] {
        &self.places[q]
    }

    /// Whether the mesh is listed whole: every place is the listed point itself.
    pub(super) fn is_whole(&self) -> bool {
        self.whole
    }

    /// The periodic part on the grid of the listed state `field` (at the listed wave vector `k`),
    /// moved to `place`.
    pub(super) fn field<'a>(
        &self,
        medium: &Crystal<R>,
        k: [f64; 3],
        place: &Place<R>,
        field: &'a [Complex<R>],
    ) -> Result<Cow<'a, [Complex<R>]>> {
        Ok(match (&place.how, &self.reduction) {
            (How::Same, _) => Cow::Borrowed(field),
            (How::Reversed, _) if self.components == 2 => {
                // `i sigma_y K`: the components swap, conjugate, and the second changes sign.
                let n = field.len() / 2;
                let minus = R::constant(-1.);
                Cow::Owned(
                    field[n..]
                        .iter()
                        .map(Complex::conj)
                        .chain(field[..n].iter().map(|z| z.conj().scale(minus)))
                        .collect(),
                )
            }
            (How::Reversed, _) => Cow::Owned(field.iter().map(Complex::conj).collect()),
            (How::Rotated(image), Some(reduction)) => {
                // A spinor's two components are stacked: they turn together (`U`) and, through an
                // antiunitary image, swap and conjugate.
                let parts: Vec<&[Complex<R>]> =
                    field.chunks(field.len() / self.components).collect();
                let moved = reduction.grid_states(medium, k, image, &parts)?;
                Cow::Owned(
                    moved
                        .iter()
                        .flat_map(|part| part.as_slice().iter().copied())
                        .collect(),
                )
            }
            (How::Rotated(_), None) => unreachable!("a rotated place comes with its reduction"),
        })
    }

    /// The projections `<p | psi>` of the listed state `a` moved to `place`.
    pub(super) fn projections(
        &self,
        medium: &Crystal<R>,
        augmentation: &Augmentation<'_, R>,
        k: [f64; 3],
        place: &Place<R>,
        a: &[Complex<R>],
    ) -> Result<Vec<Complex<R>>> {
        match (&place.how, &self.reduction) {
            (How::Same, _) => Ok(a.to_vec()),
            (How::Reversed, _) if self.components == 2 => {
                let p = a.len() / 2;
                let minus = R::constant(-1.);
                let mut out = augmentation.reversed(medium, &a[p..])?;
                out.extend(
                    augmentation
                        .reversed(medium, &a[..p])?
                        .into_iter()
                        .map(|z| z.scale(minus)),
                );
                Ok(out)
            }
            (How::Reversed, _) => augmentation.reversed(medium, a),
            (How::Rotated(image), Some(reduction)) => {
                reduction.project(medium, augmentation, k, image, a)
            }
            (How::Rotated(_), None) => unreachable!("a rotated place comes with its reduction"),
        }
    }

    /// The projected density `sum f a a^+` of a listed point (`p x p`, no weight) moved to `place`.
    pub(super) fn density(
        &self,
        medium: &Crystal<R>,
        augmentation: &Augmentation<'_, R>,
        k: [f64; 3],
        place: &Place<R>,
        own: &DMatrix<Complex<R>>,
    ) -> Result<DMatrix<Complex<R>>> {
        match (&place.how, &self.reduction) {
            (How::Same, _) => Ok(own.clone()),
            (How::Reversed, _) if self.components == 2 => {
                let map = augmentation.reversal().ok_or_else(|| {
                    crate::invalid(
                        "a time-reversed place needs the time reversal of the projectors",
                    )
                })?;
                // `D'_st = eps_ss' eps_tt' Pi conj(D_s't') Pi^T`, `eps = [[0, 1], [-1, 0]]`.
                let p = own.nrows() / 2;
                let mut out = DMatrix::<Complex<R>>::zeros(own.nrows(), own.ncols());
                for (s, t, from, sign) in [
                    (0, 0, (1, 1), 1.),
                    (0, 1, (1, 0), -1.),
                    (1, 0, (0, 1), -1.),
                    (1, 1, (0, 0), 1.),
                ] {
                    for &(i, a, si) in map {
                        for &(j, b, sj) in map {
                            out[(s * p + i, t * p + j)] = own[(from.0 * p + a, from.1 * p + b)]
                                .conj()
                                * R::constant(sign * si * sj);
                        }
                    }
                }
                Ok(out)
            }
            (How::Reversed, _) => {
                let map = augmentation.reversal().ok_or_else(|| {
                    crate::invalid(
                        "a time-reversed place needs the time reversal of the projectors",
                    )
                })?;
                // `Pi conj(P) Pi^T`, `Pi` the signed permutation of the projectors' time reversal.
                let mut out = DMatrix::<Complex<R>>::zeros(own.nrows(), own.ncols());
                for &(i, a, si) in map {
                    for &(j, b, sj) in map {
                        out[(i, j)] = own[(a, b)].conj() * R::constant(si * sj);
                    }
                }
                Ok(out)
            }
            (How::Rotated(image), Some(reduction)) => {
                reduction.density(medium, augmentation.reversal(), k, image, own)
            }
            (How::Rotated(_), None) => unreachable!("a rotated place comes with its reduction"),
        }
    }
}
