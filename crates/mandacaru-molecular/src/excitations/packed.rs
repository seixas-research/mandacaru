//! The applications of a response operator taken apart by irrep.
//!
//! The kernel of a response operator commutes with the point group, so a trial vector that lies in
//! one irrep of the transitions (its *slice*) is mapped into the same irrep: the matrix of the
//! operator is block diagonal. [`Packed`] applies the operator to the slices of a block of trial
//! vectors and puts the slices back, which changes the cost of an application and not its value:
//!
//! * every orbital-pair pass (the density of a slice, the matrix elements of a potential, the PAW
//!   and Coulomb factor contractions, the exchange) runs over the slice's own pairs, never over a
//!   vector of the full dimension (`restricted`);
//! * the whole-grid passes (the Hartree solve and the exchange-correlation kernel are linear in the
//!   density change, so a pass of the sum of densities of slices in different irreps is the sum of
//!   their passes, and reading each slice's elements at its own pairs gives that slice's result
//!   because the irreps do not couple) carry **one slice of every irrep at once**: the trial
//!   vectors of a block are spread over `max` over the irreps of their slice counts passes, where
//!   the whole-space application takes one pass per vector.
//!
//! The search itself is the whole one: [`super::roots`] runs on the [`Packed`] operator exactly as it
//! runs on the whole one, so the roots, the multiplet rule and everything that reads the root
//! vectors (the excited-state forces, `pick`) are the same calculation. What packing needs is that
//! a pass does not couple the irreps; [`Packed::leakage`] measures it, with the grid passes
//! themselves, and a molecule whose operator couples them (a molecule off the grid's axes, orbitals
//! with no signatures) is not packed.
use super::lane::{GridLane, GridWork, Kernels, Lanes};
use super::restricted::{apply, Part};
use super::{with_gaps, Operator, Spin};
use crate::real::MolecularReal;
use crate::MolecularIntegrals;
use mandacaru_math::{raised_tolerance, Error, Result};
use nalgebra::{DMatrix, DVector};

/// The weight (squared norm) of a slice relative to its trial vector's below which it is dropped
/// from an application. A trial vector of the search is exactly in one irrep up to the rounding of
/// the small eigenproblems, about `1e-15`; dropping what is below this changes an application by
/// no more than the square root of it.
pub const PACK_DROP: f64 = 1e-24;

/// The share of a correction vector's weight outside its dominant irrep below which the search
/// clears it ([`Operator::clean`]): rounding noise, never a coupling (a degenerate multiplet across
/// irreps carries order one, and is left whole).
pub const PACK_CLEAN: f64 = 1e-8;

/// The largest difference between the packed operator and the whole one, relative to the whole
/// operator's output on a probe vector with weight in every irrep ([`Packed::leakage`]), at which
/// packing is still the whole operator: a coupling of the irreps `e` moves a root by about `e`, so
/// this keeps the roots within `1e-10` Ha of the whole solve.
pub(super) const PACK_LEAKAGE: f64 = 1e-11;

/// [`PACK_LEAKAGE`] in the scalar `R`: as entered at float64, never below sixty-four units of the
/// rounding of the grid passes it measures at float32.
pub(super) fn leakage_limit<R: MolecularReal>() -> R {
    raised_tolerance::<R>(PACK_LEAKAGE, 64)
}

/// What a packed application needs of the operator's whole-grid pipeline.
pub(super) struct GridUse<'g, R: MolecularReal = f64> {
    pub(super) integrals: &'g MolecularIntegrals<R>,
    /// Whether the operator has a Hartree kernel on the grid.
    pub(super) poisson: bool,
    pub(super) kernels: Kernels<'g, R>,
    pub(super) lanes: &'g Lanes<R>,
    /// `Some(sign)` when the density change of the second spin is `sign` times the first's (a
    /// closed shell: `1` for a singlet, `-1` for a triplet); `None` when both are put in.
    pub(super) mirror: Option<R>,
}

/// The kernel of an operator over the pairs of one irrep's transitions.
pub(super) trait View<R: MolecularReal = f64>: Sync {
    /// The terms of `<i| F1[dD_sym(y)] |a>` with no whole-grid pass (PAW pairs, Coulomb factors,
    /// exchange), at the pairs of the view, from `y` at those pairs.
    fn symmetric(&self, y: &[R]) -> Vec<R>;
    /// `<i| F1[dD_anti(y)] |a>` at the pairs of the view (the exchange).
    fn antisymmetric(&self, y: &[R]) -> Vec<R>;
    /// Adds the density change of `y` to the lane's density changes (both spins, `2 n`; a closed
    /// shell's second spin is set by [`GridUse::mirror`]).
    fn put_density(&self, y: &[R], densities: &mut [R]) -> Result<()>;
    /// The matrix elements of the lane's potential changes at the pairs of the view.
    fn take_elements(&self, potentials: &[R]) -> Result<Vec<R>>;
}

/// An operator whose applications can be taken apart by irrep.
pub(super) trait Group<R: MolecularReal = f64>: Operator<R> + Sync {
    type View<'s>: View<R>
    where
        Self: 's;
    /// The kernel over the transitions `members` (ascending indices of the full vector). A term
    /// with no pair-restricted form is refused by name ([`Error::Unsupported`]).
    fn view<'s>(&'s self, members: &[usize]) -> Result<Self::View<'s>>;
    /// The operator's whole-grid pipeline; `None` for an operator with no grid pass.
    fn grid(&self) -> Option<GridUse<'_, R>>;
}

/// The part of a trial vector in one irrep.
struct Slice<R> {
    column: usize,
    group: usize,
    y: Vec<R>,
}

/// The pseudo-random probe value of transition `t`: deterministic, weight in every irrep.
fn probe_value(t: usize) -> f64 {
    2. * ((t as f64 + 1.) * 0.618_033_988_749_895).fract() - 1.
}

/// A [`Group`] operator applied by irrep: the same operator, with one pass over the slices of the
/// irreps in place of one per vector.
pub(super) struct Packed<'o, R: MolecularReal, O: Group<R>> {
    whole: &'o O,
    groups: &'o [(usize, Vec<usize>)],
    views: Vec<O::View<'o>>,
    scalar: std::marker::PhantomData<fn() -> R>,
}

impl<'o, R: MolecularReal, O: Group<R>> Packed<'o, R, O> {
    /// The operator of `whole` over the irreps `groups` (each irrep's transitions, ascending), or
    /// the reason it cannot be packed (a term with no pair-restricted form). A failure that is
    /// not a reason is an error.
    pub(super) fn new(
        whole: &'o O,
        groups: &'o [(usize, Vec<usize>)],
    ) -> Result<std::result::Result<Self, String>> {
        let mut views = Vec::with_capacity(groups.len());
        for (_, members) in groups {
            match whole.view(members) {
                Ok(view) => views.push(view),
                Err(Error::Unsupported(reason)) => return Ok(Err(reason)),
                Err(other) => return Err(other),
            }
        }
        Ok(Ok(Self {
            whole,
            groups,
            views,
            scalar: std::marker::PhantomData,
        }))
    }

    /// The slices of the columns of `block` that carry weight.
    fn slices(&self, block: &DMatrix<R>) -> Vec<Slice<R>> {
        let mut out = Vec::new();
        let drop = R::constant(PACK_DROP);
        for column in 0..block.ncols() {
            let total = block.column(column).norm_squared();
            if !(total > R::ZERO) {
                continue;
            }
            for (group, (_, members)) in self.groups.iter().enumerate() {
                let y: Vec<R> = members.iter().map(|&t| block[(t, column)]).collect();
                let weight: R = y.iter().map(|v| *v * *v).sum();
                if weight > drop * total {
                    out.push(Slice { column, group, y });
                }
            }
        }
        out
    }

    /// One grid pass over the slices `which` (distinct irreps): the elements of each slice's
    /// result at its own pairs.
    fn pass(
        &self,
        grid: &GridUse<'_, R>,
        lane: &mut GridLane<R>,
        slices: &[Slice<R>],
        which: &[usize],
    ) -> Result<Vec<(usize, Vec<R>)>> {
        let n = grid.integrals.grid.index.points();
        lane.densities.as_mut_slice().fill(R::ZERO);
        for &i in which {
            let slice = &slices[i];
            self.views[slice.group].put_density(&slice.y, lane.densities.as_mut_slice())?;
        }
        if let Some(sign) = grid.mirror {
            let (up, down) = lane.densities.as_mut_slice().split_at_mut(n);
            for (d, u) in down.iter_mut().zip(up.iter()) {
                *d = sign * *u;
            }
        }
        lane.potential(grid.integrals, &grid.kernels)?;
        which
            .iter()
            .map(|&i| {
                let view = &self.views[slices[i].group];
                Ok((i, view.take_elements(lane.potentials.as_slice())?))
            })
            .collect()
    }

    /// The grid elements of every slice, the slices spread over as few passes as the irreps allow:
    /// the `k`-th slice of an irrep goes in pass `k`.
    fn grid_elements(&self, grid: &GridUse<'_, R>, slices: &[Slice<R>]) -> Result<Vec<Vec<R>>> {
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        let mut seen = vec![0usize; self.groups.len()];
        let mut passes: Vec<Vec<usize>> = Vec::new();
        for (i, slice) in slices.iter().enumerate() {
            let at = seen[slice.group];
            seen[slice.group] += 1;
            if passes.len() <= at {
                passes.push(Vec::new());
            }
            passes[at].push(i);
        }
        let done = grid.lanes.columns(
            grid.integrals,
            grid.poisson,
            &grid.kernels,
            passes.len(),
            |lane, p| self.pass(grid, lane, slices, &passes[p]),
        )?;
        let mut out = vec![Vec::new(); slices.len()];
        for (i, elements) in done.into_iter().flatten() {
            out[i] = elements;
        }
        Ok(out)
    }

    /// The kernel of `part` (no gaps) for the columns of `block`.
    fn kernel(&self, part: Part, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        if block.nrows() != self.whole.dimension() {
            return Err(super::invalid(
                "a trial block does not match the response dimension",
            ));
        }
        let slices = self.slices(block);
        let scale = if matches!(part, Part::Resonant) {
            R::constant(0.5)
        } else {
            R::ONE
        };
        let mut out = DMatrix::zeros(block.nrows(), block.ncols());
        let mut put = |slice: &Slice<R>, values: &[R]| {
            for (&t, v) in self.groups[slice.group].1.iter().zip(values) {
                out[(t, slice.column)] += scale * *v;
            }
        };
        if matches!(part, Part::Sum | Part::Resonant) {
            let mut kernels: Vec<Vec<R>> = slices
                .iter()
                .map(|s| self.views[s.group].symmetric(&s.y))
                .collect();
            if let Some(grid) = self.whole.grid() {
                for (k, g) in kernels.iter_mut().zip(self.grid_elements(&grid, &slices)?) {
                    for (x, y) in k.iter_mut().zip(g) {
                        *x += y;
                    }
                }
            }
            for (slice, k) in slices.iter().zip(&kernels) {
                put(slice, k);
            }
        }
        if matches!(part, Part::Difference | Part::Resonant) {
            for slice in &slices {
                put(slice, &self.views[slice.group].antisymmetric(&slice.y));
            }
        }
        Ok(out)
    }

    /// The largest relative difference between the packed operator and the whole one, on a probe
    /// vector with weight in every irrep, over the parts `parts` of the operator: the packed
    /// operator on the probe with the sign of every irrep's slice flipped for a pattern of irreps
    /// and the flip undone on the result, against the whole operator on the probe. Where the irreps
    /// do not couple the two are the same operator on the probe. A coupling of two irreps in the
    /// grid pass shows in the pattern that flips one and not the other (the patterns are the bits
    /// of the irrep's index, so every pair of irreps is told apart by one of them), and a coupling
    /// in the terms with no grid pass, which the packed operator restricts to each irrep's pairs,
    /// shows in every pattern.
    ///
    /// The whole operator and each pattern take one grid pass (`log2` of the number of irreps,
    /// rounded up, plus one in all), counted in the operator's work.
    pub(super) fn leakage(&self, parts: &[Part]) -> Result<R> {
        let n = self.whole.dimension();
        let mut probe = DMatrix::zeros(n, 1);
        for (_, members) in self.groups {
            let norm = members
                .iter()
                .map(|&t| probe_value(t).powi(2))
                .sum::<f64>()
                .sqrt();
            for &t in members {
                probe[(t, 0)] = R::constant(probe_value(t) / norm);
            }
        }
        let count = self.groups.len();
        let bits = (usize::BITS - (count - 1).leading_zeros()).max(1) as usize;
        let mut worst = R::ZERO;
        for &part in parts {
            let whole = apply(self.whole, part, &probe)?;
            let total = whole.norm();
            if !(total > R::ZERO) {
                continue;
            }
            for bit in 0..bits {
                let sign = |t: usize| -> R {
                    let group = self
                        .groups
                        .iter()
                        .position(|(_, m)| m.binary_search(&t).is_ok())
                        .unwrap_or(0);
                    if (group >> bit) & 1 == 1 {
                        -R::ONE
                    } else {
                        R::ONE
                    }
                };
                let flipped = DMatrix::from_fn(n, 1, |t, _| sign(t) * probe[(t, 0)]);
                let image = apply(self, part, &flipped)?;
                let undone = DMatrix::from_fn(n, 1, |t, _| sign(t) * image[(t, 0)]);
                let miss = (&undone - &whole).norm() / total;
                if miss > worst {
                    worst = miss;
                }
            }
        }
        Ok(worst)
    }
}

impl<R: MolecularReal, O: Group<R>> Operator<R> for Packed<'_, R, O> {
    fn dimension(&self) -> usize {
        self.whole.dimension()
    }
    fn delta(&self) -> &[R] {
        self.whole.delta()
    }
    fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(with_gaps(
            self.whole.delta(),
            block,
            self.kernel(Part::Sum, block)?,
        ))
    }
    fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(with_gaps(
            self.whole.delta(),
            block,
            self.kernel(Part::Difference, block)?,
        ))
    }
    fn resonant(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(with_gaps(
            self.whole.delta(),
            block,
            self.kernel(Part::Resonant, block)?,
        ))
    }
    fn spin(&self) -> Spin {
        self.whole.spin()
    }
    fn products(&self) -> u64 {
        self.whole.products()
    }
    fn work(&self) -> GridWork {
        self.whole.work()
    }
    fn clean(&self, vector: &mut DVector<R>) {
        let weights: Vec<R> = self
            .groups
            .iter()
            .map(|(_, members)| members.iter().map(|&t| vector[t] * vector[t]).sum())
            .collect();
        let total: R = weights.iter().copied().sum();
        let Some((best, &top)) = weights
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_order(*b.1).then(b.0.cmp(&a.0)))
        else {
            return;
        };
        if total > R::ZERO && total - top <= R::constant(PACK_CLEAN) * total {
            for (group, (_, members)) in self.groups.iter().enumerate() {
                if group != best {
                    for &t in members {
                        vector[t] = R::ZERO;
                    }
                }
            }
        }
    }
}
