//! The mesh vectors `q` of the screening that the crystal's space group makes equal: which ones are
//! computed and how the others follow from them.
//!
//! The screened interaction of the star of `q` is one block: the operation `x -> W x + t` carries
//! the vectors `Q = q + G` to `W^-T Q` and the polarizability, `v` and `W - v` with them,
//! `chi_{W^-T Q, W^-T Q'}(W^-T q) = chi_{QQ'}(q)`, and time reversal adds
//! `chi_{-Q,-Q'}(-q) = chi_{QQ'}(q)^*`. The fragment is contracted with its own pair densities at
//! the rotated vectors afterwards, so the Wannier functions need no representation matrices: the
//! rotated block stands for the star member as it is.
//!
//! The rotation is exact only if the constrained subspace is closed under the operation, that is,
//! if the weights of the states in it are the same at the image point, `p_a(W^-T k) = p_a(k)`, the
//! test the time-reversal pairing makes for `-k` alone ([`even_under_inversion`]). The weights are
//! compared by degenerate set, not band by band: the states of a set are mixed by whatever gauge
//! the diagonalization picked, so only the weights of a whole set mean something, and a closed
//! (symmetric) subspace gives every state of an irreducible set the same weight, the set's mean.
//! A set whose weights are not even is not closed under the group (a fragment that holds part of
//! it), whatever the gauge, and the operation is left out. An operation with a fractional
//! translation is left out as well: the translation puts the phase `e^{-i Q' . t}` on each vector
//! and no gate has validated that phase on the pair densities (a lattice translation is the same
//! phase for every vector of a block and cancels in it).
//! The stars are those of [`Reduction::admitting`], the one star rule of the crystal; a crystal
//! without operations, a spinor, hybrid or magnetic-flip crystal is declined by name there.
use super::coulomb::Cell;
use crate::{
    bloch_mesh::{degenerate_sets, separation},
    real::PeriodicReal,
    spectrum,
    unfold::{integer_action, Image, Reduction},
    Crystal,
};
use mandacaru_math::{running_sum, Error, Real, Result};
use nalgebra::Matrix3;
use std::{cell::Cell as Counter, collections::HashMap, ops::Range};

/// The weights of a degenerate set agree to this between star members, and inside the set. It is
/// the resolution the rest of the code gives a degenerate set ([`separation`], Hartree: states
/// closer than that are one set, `1e-6` at float64, raised at float32 to what its levels
/// resolve), taken for the weights, which follow the states and are no better resolved than their
/// energies are.
fn weight_tolerance<R: Real>() -> R {
    separation::<R>()
}
/// A translation within this of a lattice vector is none.
const TRANSLATION_TOLERANCE: f64 = 1e-8;

/// How the block of one mesh vector follows from its representative's: `Q -> rotation * Q` (in the
/// integer supercell frequencies, `-` first when `reversed`), and the block conjugated when
/// `reversed`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reach {
    /// The cell index of the representative, the smallest of its star.
    pub representative: usize,
    pub rotation: [[i64; 3]; 3],
    pub reversed: bool,
}

impl Reach {
    /// The supercell frequencies of the member that the representative's `m` stands for.
    pub fn frequencies(&self, m: [i64; 3]) -> [i64; 3] {
        let sign = if self.reversed { -1 } else { 1 };
        std::array::from_fn(|a| sign * (0..3).map(|b| self.rotation[a][b] * m[b]).sum::<i64>())
    }
}

/// What the screening computed of its mesh, for the caller to show.
#[derive(Clone, Debug, PartialEq)]
pub struct QReduction {
    /// The mesh vectors of the supercell: the blocks the contraction sums.
    pub mesh: usize,
    /// The vectors time-reversal pairing alone leaves to compute (the mesh when it does not hold).
    pub paired: usize,
    /// The vectors whose polarizability was computed.
    pub computed: usize,
    /// The distinct operations of the space group that formed the stars (0: none was used).
    pub operations: usize,
    /// Why the space group was not used, `None` when it was.
    pub declined: Option<String>,
}

/// What the screening computes: the mesh vectors of its stars, or the reason it takes them all.
pub(crate) enum ScreeningPlan {
    /// Every mesh vector (cell index) with its representative, and the representatives, ascending.
    Reduced {
        reach: Vec<Reach>,
        representatives: Vec<usize>,
        operations: usize,
    },
    /// The group gives no reduction, with the reason.
    Declined(String),
}

fn cell_index(n: [i64; 3], size: [usize; 3]) -> usize {
    let u: [usize; 3] = std::array::from_fn(|a| n[a].rem_euclid(size[a] as i64) as usize);
    (u[0] * size[1] + u[1]) * size[2] + u[2]
}

/// The mean weight of each degenerate set of a point and the largest spread of the weights
/// inside a set.
fn by_set<R: Real>(levels: &[R], weights: &[R]) -> (Vec<Range<usize>>, Vec<R>, R) {
    let runs = degenerate_sets(levels);
    let mut spread = R::ZERO;
    let means = runs
        .iter()
        .map(|run| {
            let set = &weights[run.clone()];
            let (low, high) = set.iter().fold(
                (R::constant(f64::INFINITY), R::constant(f64::NEG_INFINITY)),
                |(l, h), w| (if *w < l { *w } else { l }, if *w > h { *w } else { h }),
            );
            if high - low > spread {
                spread = high - low;
            }
            running_sum(set.iter().copied()) / R::constant(set.len() as f64)
        })
        .collect();
    (runs, means, spread)
}

/// The weights `weights[channel][cell][band]` of the constrained subspace in the states of each
/// mesh cell, and the levels `energies[channel][cell]` of those states that group them into
/// degenerate sets.
#[derive(Clone, Copy)]
pub(crate) struct Constrained<'a, R: Real = f64> {
    pub weights: &'a [Vec<Vec<R>>],
    pub energies: &'a [Vec<&'a [R]>],
}

impl<R: Real> Constrained<'_, R> {
    /// The largest mismatch between each mesh cell and the cell the operation `rotation` (with
    /// `sign`, `-1` for an anti-unitary one) carries it to: the spread of the weights inside a
    /// set (a closed subspace weighs every state of a set alike), the difference of the set means
    /// of the two cells, and 1 where the two cells group their bands differently.
    fn mismatch(&self, size: [usize; 3], rotation: &[[i64; 3]; 3], sign: i64) -> R {
        let cells = size[0] * size[1] * size[2];
        let mut worst = R::ZERO;
        for t in 0..cells {
            let n = [
                (t / (size[1] * size[2])) as i64,
                ((t / size[2]) % size[1]) as i64,
                (t % size[2]) as i64,
            ];
            let moved = cell_index(
                std::array::from_fn(|a| sign * (0..3).map(|b| rotation[a][b] * n[b]).sum::<i64>()),
                size,
            );
            for (channel, levels) in self.weights.iter().zip(self.energies) {
                let (runs, means, spread) = by_set(levels[t], &channel[t]);
                let (image_runs, image_means, _) = by_set(levels[moved], &channel[moved]);
                if spread > worst {
                    worst = spread;
                }
                if runs != image_runs {
                    if R::ONE > worst {
                        worst = R::ONE;
                    }
                    continue;
                }
                for (a, b) in means.iter().zip(&image_means) {
                    let gap = (*a - *b).mag();
                    if gap > worst {
                        worst = gap;
                    }
                }
            }
        }
        worst
    }
}

/// Whether the constrained weights are even under `k -> -k`, which pairs the screening at `q`
/// with the one at `-q`: the one rule of the time-reversal pairing, here and in the stars.
pub(crate) fn even_under_inversion<R: Real>(
    constrained: Constrained<'_, R>,
    size: [usize; 3],
) -> bool {
    integer_action(&-Matrix3::<f64>::identity(), size)
        .is_some_and(|r| constrained.mismatch(size, &r, 1) < weight_tolerance::<R>())
}

/// The stars of the screening's mesh vectors under the operations of `crystal` that leave the
/// constrained weights alone.
pub(crate) fn find<R: PeriodicReal>(
    crystal: &Crystal<R>,
    cell: &Cell,
    constrained: Constrained<'_, R>,
) -> Result<ScreeningPlan> {
    let size = cell.size;
    let cells = cell.cells;
    let uneven = Counter::new(0usize);
    let worst = Counter::new(R::ZERO);
    let tolerance = weight_tolerance::<R>();
    let translated = Counter::new(0usize);
    let unmapped = Counter::new(0usize);
    let admits = |action: &Matrix3<f64>, anti: bool, translation: [f64; 3]| {
        if translation
            .iter()
            .any(|t| (t - t.round()).abs() > TRANSLATION_TOLERANCE)
        {
            translated.set(translated.get() + 1);
            return false;
        }
        let Some(rotation) = integer_action(action, size) else {
            unmapped.set(unmapped.get() + 1);
            return false;
        };
        let mismatch = constrained.mismatch(size, &rotation, if anti { -1 } else { 1 });
        if mismatch >= tolerance {
            uneven.set(uneven.get() + 1);
            if mismatch > worst.get() {
                worst.set(mismatch);
            }
        }
        mismatch < tolerance
    };
    // Time reversal joins the group as it does in every star of a scalar crystal (a spinor crystal
    // is declined below), where the weights are even under `k -> -k`.
    let time_reversal = even_under_inversion(constrained, size);
    let reduction = match Reduction::admitting(crystal, size, true, time_reversal, &admits) {
        Ok(reduction) => reduction,
        Err(Error::Unsupported(why)) => return Ok(ScreeningPlan::Declined(why)),
        Err(other) => return Err(other),
    };
    // A group of the identity alone is the whole mesh (time reversal on its own is not what this
    // reduction adds): the screening keeps the route it had.
    let identity = Matrix3::<f64>::identity();
    if reduction
        .actions
        .iter()
        .all(|(action, anti)| !*anti && (action - identity).norm() < 1e-9)
    {
        return Ok(ScreeningPlan::Declined(
            "the space group has no operation besides the identity".into(),
        ));
    }
    let lookup: HashMap<[i64; 3], usize> = reduction
        .mesh
        .full
        .iter()
        .enumerate()
        .map(|(i, p)| (spectrum::key(*p), i))
        .collect();
    let at = |t: usize| -> Result<usize> {
        let n = [
            (t / (size[1] * size[2])) as i64,
            ((t / size[2]) % size[1]) as i64,
            (t % size[2]) as i64,
        ];
        let point = std::array::from_fn(|a| n[a] as f64 / size[a] as f64);
        lookup
            .get(&spectrum::key(point))
            .copied()
            .ok_or_else(|| crate::invalid("a mesh vector of the screening is off the star mesh"))
    };
    let mut reach = Vec::with_capacity(cells);
    for t in 0..cells {
        let i = at(t)?;
        let star = reduction.mesh.mapping[i];
        let point = reduction.mesh.points[star];
        let representative = cell_index(
            std::array::from_fn(|a| (point[a] * size[a] as f64).round() as i64),
            size,
        );
        let Image {
            operation,
            reversed,
        } = reduction.images[i];
        let (action, anti) = &reduction.actions[operation];
        // An anti-unitary operation already carries its `-` in the image's `reversed`.
        let rotation = integer_action(action, size).ok_or_else(|| {
            crate::invalid("an operation of the stars does not map the mesh in whole steps")
        })?;
        debug_assert!(!*anti || reversed);
        reach.push(Reach {
            representative,
            rotation,
            reversed,
        });
    }
    let mut representatives: Vec<usize> = reach.iter().map(|r| r.representative).collect();
    representatives.sort_unstable();
    representatives.dedup();
    if representatives.len() != reduction.mesh.points.len() || reach[0].representative != 0 {
        return Err(crate::invalid(
            "the screening's stars disagree with the star mesh",
        ));
    }
    if representatives.len() == cells {
        let mut why = String::from("the operations and time reversal pair no mesh vector");
        if uneven.get() > 0 {
            why.push_str(&format!(
                "; {} operations leave the constrained weights uneven (largest mismatch {:.1e}, \
                 gate {:.0e})",
                uneven.get(),
                worst.get().report(),
                tolerance.report()
            ));
        }
        if unmapped.get() > 0 {
            why.push_str(&format!(
                "; {} operations carry the mesh onto itself in fractions of a step",
                unmapped.get()
            ));
        }
        if translated.get() > 0 {
            why.push_str(&format!(
                "; {} operations carry a fractional translation",
                translated.get()
            ));
        }
        return Ok(ScreeningPlan::Declined(why));
    }
    Ok(ScreeningPlan::Reduced {
        reach,
        representatives,
        operations: reduction.operations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether the weights of three cells along one axis (`levels`, `weights` per cell) are even
    /// under `k -> -k`, cell 0 its own image and cells 1 and 2 each other's.
    fn even(levels: [&[f64]; 3], weights: [&[f64]; 3]) -> bool {
        let weights = vec![weights.iter().map(|w| w.to_vec()).collect::<Vec<_>>()];
        let energies = vec![levels.to_vec()];
        let constrained = Constrained {
            weights: &weights,
            energies: &energies,
        };
        even_under_inversion(constrained, [1, 1, 3])
    }

    const LEVELS: [f64; 5] = [0., 1., 1. + 1e-9, 1. + 2e-9, 2.];

    #[test]
    fn a_degenerate_set_is_one_weight_whatever_its_gauge() {
        // a closed subspace weighs the three states of the set alike
        let weights: &[f64] = &[0., 0.4, 0.4, 0.4, 1.];
        assert!(even([&LEVELS; 3], [weights; 3]));
        // the mismatch is the resolution of the set, not the machine's
        let noisy: &[f64] = &[0., 0.4 + 4e-8, 0.4 - 3e-8, 0.4, 1.];
        assert!(even([&LEVELS; 3], [weights, noisy, weights]));
    }

    #[test]
    fn a_subspace_that_holds_part_of_a_set_is_not_closed() {
        // one state of the set in the subspace, in the gauge of cell 0
        let partial: &[f64] = &[0., 1., 0., 0., 1.];
        let even_set: &[f64] = &[0., 0.4, 0.4, 0.4, 1.];
        assert!(!even([&LEVELS; 3], [partial, even_set, even_set]));
    }

    #[test]
    fn sets_that_weigh_differently_at_the_two_points_are_not_paired() {
        let a: &[f64] = &[0., 0.4, 0.4, 0.4, 1.];
        let b: &[f64] = &[0., 0.5, 0.5, 0.5, 1.];
        assert!(!even([&LEVELS; 3], [a, a, b]));
        // a point that groups its bands differently is no image of the other
        let split: [f64; 5] = [0., 1., 1. + 1e-3, 1. + 2e-3, 2.];
        assert!(!even([&LEVELS, &LEVELS, &split], [a, a, a]));
    }
}
