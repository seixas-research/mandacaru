//! The orbital-pair contractions of a response operator restricted to a subset of its pairs, and
//! the count of them.
//!
//! The slice of a trial vector in one irrep (the transitions of that irrep) holds `|B|` of the
//! `o * v` pairs `(i, a)` of a spin channel. Its kernel never forms a vector of the full
//! dimension: every contraction below runs over the pairs of the slice, so a pass costs `|B|`
//! where the full pass costs `o * v`, and the exchange of the pair factors costs
//! `|B| (|C| + 3 |R|)` where the full one costs `o v (v + 3 o)` (`R` and `C` are the occupied and
//! empty orbitals the slice touches).
//!
//! # The work unit
//!
//! [`Products`] counts the **multiply-adds of the orbital-pair contractions**, analytically, at the
//! place the pairs are formed, with one convention for the restricted and the whole operator (the
//! whole one is the restricted one with every pair):
//!
//! * a grid pass (the transition density, or the matrix elements of a potential) over `p` pairs
//!   and `n` points: `p n`;
//! * the contraction of `p` pairs with one pair factor (the PAW compensation pairs and the Coulomb
//!   factors, each a dot product and an axpy): `2 p` per factor;
//! * the exchange of one pair factor over a block of `p` pairs touching `r` occupied and `c` empty
//!   orbitals: `p (c + 3 r)` (the four contractions of `oo y vv` and `ov y^T ov`).
//!
//! It is not a timing and not a memory figure. What it leaves out is stated where it matters: the
//! Hartree potential and the exchange-correlation kernel are passes over the whole grid, and are
//! counted by `GridWork`, not here.
use super::response::Factors;
use super::{invalid, Operator};
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use std::sync::atomic::{AtomicU64, Ordering};

/// The running count of the multiply-adds of an operator's orbital-pair contractions (see the
/// module documentation). Atomic because the grid passes run on the context's threads.
#[derive(Default)]
pub(super) struct Products(AtomicU64);

impl Products {
    pub(super) fn add(&self, count: usize) {
        self.0.fetch_add(count as u64, Ordering::Relaxed);
    }
    pub(super) fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
}

/// The multiply-adds of the exchange of `factors` pair factors over a block of `pairs` pairs that
/// touches `rows` occupied and `cols` empty orbitals.
pub(super) fn exchange_products(factors: usize, pairs: usize, rows: usize, cols: usize) -> usize {
    factors * pairs * (cols + 3 * rows)
}

/// The pairs `(i, a)` of one spin channel that a block holds, in the channel's `i * v + a` order,
/// with the occupied and empty orbitals they touch.
pub(super) struct Selection {
    /// Occupied orbital and empty orbital (counted from the first empty one) of each pair.
    pub(super) pairs: Vec<(usize, usize)>,
    /// The distinct occupied orbitals of the pairs, ascending.
    pub(super) rows: Vec<usize>,
    /// The distinct empty orbitals of the pairs, ascending.
    pub(super) cols: Vec<usize>,
    row_slot: Vec<usize>,
    col_slot: Vec<usize>,
}

impl Selection {
    /// The pairs of the transitions `local` (indices `i * v + a` within a channel of `o` occupied
    /// and `v` empty orbitals, ascending).
    pub(super) fn new(o: usize, v: usize, local: impl Iterator<Item = usize>) -> Self {
        let pairs: Vec<(usize, usize)> = local.map(|t| (t / v, t % v)).collect();
        let mut row_slot = vec![usize::MAX; o];
        let mut col_slot = vec![usize::MAX; v];
        for &(i, a) in &pairs {
            row_slot[i] = 0;
            col_slot[a] = 0;
        }
        let number = |slots: &mut Vec<usize>| {
            let mut kept = Vec::new();
            for (orbital, slot) in slots.iter_mut().enumerate() {
                if *slot == 0 {
                    *slot = kept.len();
                    kept.push(orbital);
                }
            }
            kept
        };
        let rows = number(&mut row_slot);
        let cols = number(&mut col_slot);
        Self {
            pairs,
            rows,
            cols,
            row_slot,
            col_slot,
        }
    }
}

/// Adds `dn(r) = 2 sum_p y_p phi_i(r) phi_a(r)` over the pairs of `selection` (`y` at those pairs)
/// to `out`, the density change of one spin from the orbital samples `[orbital][point]` of `n`
/// points (`o` occupied first). On a zeroed `out` it is [`super::response::pair_density`] of a
/// vector that is zero outside the selection; the slices of several irreps add into one density.
pub(super) fn add_pair_density_on<R: MolecularReal>(
    samples: &[R],
    n: usize,
    o: usize,
    selection: &Selection,
    y: &[R],
    out: &mut [R],
) -> Result<()> {
    if out.len() != n || y.len() != selection.pairs.len() {
        return Err(invalid("a transition density does not match the grid"));
    }
    for (&(i, a), &value) in selection.pairs.iter().zip(y) {
        let occupied = &samples[i * n..(i + 1) * n];
        let empty = &samples[(o + a) * n..(o + a + 1) * n];
        let scale = R::constant(2.) * value;
        for (d, (p, q)) in out.iter_mut().zip(occupied.iter().zip(empty)) {
            *d += scale * *p * *q;
        }
    }
    Ok(())
}

/// `<i| w |a> = dv sum_r phi_i(r) w(r) phi_a(r)` of a local potential `w` for the pairs of
/// `selection` only, in their order: the entries of [`super::response::local_elements`] at those
/// pairs.
pub(super) fn local_elements_on<R: MolecularReal>(
    samples: &[R],
    n: usize,
    o: usize,
    selection: &Selection,
    potential: &[R],
    dv: R,
) -> Result<Vec<R>> {
    if potential.len() != n {
        return Err(invalid("a potential does not match the grid"));
    }
    Ok(selection
        .pairs
        .iter()
        .map(|&(i, a)| {
            let occupied = &samples[i * n..(i + 1) * n];
            let empty = &samples[(o + a) * n..(o + a + 1) * n];
            let sum: R = occupied
                .iter()
                .zip(empty)
                .zip(potential)
                .map(|((p, q), w)| *p * *q * *w)
                .sum();
            sum * dv
        })
        .collect())
}

/// The dot product of the `o x v` pair factor `block` with `y` over the pairs of `selection`
/// (`y` at those pairs).
pub(super) fn contract<R: MolecularReal>(block: &DMatrix<R>, selection: &Selection, y: &[R]) -> R {
    selection
        .pairs
        .iter()
        .zip(y)
        .map(|(&(i, a), &value)| block[(i, a)] * value)
        .sum()
}

/// `out += scale * block` at the pairs of `selection`.
pub(super) fn spread<R: MolecularReal>(
    block: &DMatrix<R>,
    selection: &Selection,
    scale: R,
    out: &mut [R],
) {
    for (&(i, a), k) in selection.pairs.iter().zip(out.iter_mut()) {
        *k += block[(i, a)] * scale;
    }
}

impl<R: MolecularReal> Factors<R> {
    /// [`Factors::exchange`] at the pairs of `selection` only, from `y` given at those pairs:
    /// `sum_{jb in B} [(ij|ab) + sign (ib|ja)] y_jb` for each `(i, a)` in `B`. Two sparse passes
    /// per factor (the intermediates of `oo y vv` and `ov y^T ov` over the touched orbitals), never
    /// a vector of the full dimension; the work is `exchange_products`.
    pub(super) fn exchange_on(&self, selection: &Selection, y: &[R], sign: R) -> Vec<R> {
        let (nr, nc) = (selection.rows.len(), selection.cols.len());
        let mut out = vec![R::ZERO; y.len()];
        let mut z = vec![R::ZERO; nr * nc];
        let mut w = vec![R::ZERO; nr * nr];
        for (((oo, vv), ov), &weight) in self
            .oo
            .iter()
            .zip(&self.vv)
            .zip(&self.ov)
            .zip(&self.weights)
        {
            z.fill(R::ZERO);
            w.fill(R::ZERO);
            for (&(j, b), &value) in selection.pairs.iter().zip(y) {
                let r = selection.row_slot[j];
                for (c, &a) in selection.cols.iter().enumerate() {
                    z[r * nc + c] += value * vv[(b, a)];
                }
                for (s, &i) in selection.rows.iter().enumerate() {
                    w[s * nr + r] += value * ov[(i, b)];
                }
            }
            for (&(i, a), k) in selection.pairs.iter().zip(out.iter_mut()) {
                let (s, c) = (selection.row_slot[i], selection.col_slot[a]);
                let (mut first, mut second) = (R::ZERO, R::ZERO);
                for (r, &j) in selection.rows.iter().enumerate() {
                    first += oo[(i, j)] * z[r * nc + c];
                    second += w[s * nr + r] * ov[(j, a)];
                }
                *k += weight * (first + sign * second);
            }
        }
        out
    }
}

/// The part of an operator an application applies: the three forms of a response operator.
#[derive(Clone, Copy, Debug)]
pub(super) enum Part {
    Sum,
    Difference,
    Resonant,
}

/// `part` of `operator` applied to `block`.
pub(super) fn apply<R: MolecularReal, O: Operator<R>>(
    operator: &O,
    part: Part,
    block: &DMatrix<R>,
) -> Result<DMatrix<R>> {
    match part {
        Part::Sum => operator.sum(block),
        Part::Difference => operator.difference(block),
        Part::Resonant => operator.resonant(block),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two pair factors over 3 occupied and 4 empty orbitals, with symmetric `oo` and `vv`.
    fn factors() -> Factors {
        let (o, v) = (3, 4);
        let value = |seed: usize, i: usize, j: usize| {
            let (a, b) = (i.min(j), i.max(j));
            (((seed * 31 + a * 7 + b * 13 + 5) as f64) * 0.37).sin()
        };
        let mut out = Factors {
            weights: vec![1., 0.5],
            ov: vec![],
            oo: vec![],
            vv: vec![],
        };
        for seed in 0..2 {
            out.ov
                .push(DMatrix::from_fn(o, v, |i, a| value(seed + 11, i, a + 9)));
            out.oo
                .push(DMatrix::from_fn(o, o, |i, j| value(seed + 3, i, j)));
            out.vv
                .push(DMatrix::from_fn(v, v, |a, b| value(seed + 5, a, b)));
        }
        out
    }

    #[test]
    fn the_exchange_of_a_block_is_the_whole_exchange_at_the_block_pairs() {
        let factors = factors();
        let (o, v) = (3, 4);
        // A block that does not touch every orbital: transitions 0, 1, 6, 9 and 10 of 3 x 4.
        let members = [0usize, 1, 6, 9, 10];
        let selection = Selection::new(o, v, members.iter().copied());
        assert_eq!(selection.pairs.len(), 5);
        assert_eq!((selection.rows.len(), selection.cols.len()), (3, 3));
        let y: Vec<f64> = (0..members.len()).map(|k| 0.3 + 0.2 * k as f64).collect();
        let mut whole = DMatrix::zeros(o, v);
        for (&(i, a), &value) in selection.pairs.iter().zip(&y) {
            whole[(i, a)] = value;
        }
        for sign in [1., -1.] {
            let full = factors.exchange(&whole, sign);
            let on = factors.exchange_on(&selection, &y, sign);
            for (&(i, a), x) in selection.pairs.iter().zip(&on) {
                assert!(
                    (x - full[(i, a)]).abs() < 1e-14,
                    "sign {sign} pair ({i}, {a}): {x} against {}",
                    full[(i, a)]
                );
            }
        }
        // The count is the whole one's with the block's shape: every pair of the 3 x 4 space gives
        // the whole exchange's `o v (v + 3 o)` per factor.
        let all = Selection::new(o, v, 0..o * v);
        assert_eq!(
            exchange_products(2, all.pairs.len(), all.rows.len(), all.cols.len()),
            2 * o * v * (v + 3 * o)
        );
        assert!(
            exchange_products(2, 5, selection.rows.len(), selection.cols.len())
                < exchange_products(2, 12, 3, 4)
        );
    }
}
