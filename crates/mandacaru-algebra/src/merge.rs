//! Merging Pauli terms into one canonical [`Operator`]: the strings are summed in the order
//! they arrive, the sums that cancel are dropped, and the survivors are kept sorted by
//! `(x, z)`. [`Operator::from_terms`] merges a list it was handed; [`OperatorBuilder`] merges
//! terms one at a time, for an operator whose unmerged terms (the Pauli strings of every term of
//! a second-quantized Hamiltonian) are far more numerous than its distinct strings, so the list
//! of them is never held.
use super::{abs, invalid, rotation_frequency, width, Operator, Term};
use crate::amplitude::Scalar;
use mandacaru_math::{product, Context, Error, Reservation, Result};
use num_complex::Complex;
use std::collections::BTreeMap;

/// The ordered sum of the terms added so far. The order of addition is the order of every
/// coefficient's floating-point sum, so two ways of feeding the same terms in the same order give
/// the same bits.
pub(crate) struct Merge<T: Scalar> {
    n: usize,
    combined: BTreeMap<(u64, u64), Complex<T>>,
}

impl<T: Scalar> Merge<T> {
    pub(crate) fn new(n: usize) -> Result<Self> {
        width(n)?;
        Ok(Self {
            n,
            combined: BTreeMap::new(),
        })
    }

    fn len(&self) -> usize {
        self.combined.len()
    }

    pub(crate) fn add(&mut self, t: Term<T>) -> Result<()> {
        if !t.coefficient.re.is_finite_value() || !t.coefficient.im.is_finite_value() {
            return Err(invalid("nonfinite operator coefficient"));
        }
        if t.x >= (1u64 << self.n) || t.z >= (1u64 << self.n) {
            return Err(invalid("Pauli mask exceeds register"));
        }
        let value = self.combined.entry((t.x, t.z)).or_default();
        *value += t.coefficient;
        if !value.re.is_finite_value() || !value.im.is_finite_value() {
            return Err(invalid("operator coefficient overflow"));
        }
        Ok(())
    }

    /// The operator of the sums that remain. `memory` covers the ordered map, its nodes and the
    /// list built from it while they coexist; the operator keeps the list alone, so `memory`
    /// shrinks to its 32 bytes per term (the list has exactly that capacity), not what the merge
    /// of duplicates and cancellations no longer needs.
    pub(crate) fn finish(self, ctx: &Context, memory: Reservation) -> Result<Operator<T>> {
        Self::finish_all(vec![self], ctx, memory)
    }

    /// The operator of the sums of several merges of one register that hold no string in common
    /// (the shards of an [`OperatorBuilder`]): their sorted maps read together in `(x, z)` order,
    /// the terms the single merge of all of them would keep, bit for bit.
    fn finish_all(parts: Vec<Self>, ctx: &Context, mut memory: Reservation) -> Result<Operator<T>> {
        let n = parts.first().map_or(0, |part| part.n);
        let kept: usize = parts
            .iter()
            .map(|part| {
                part.combined
                    .values()
                    .filter(|c| abs(**c) > T::CANCELLED)
                    .count()
            })
            .sum();
        let mut terms = Vec::new();
        terms
            .try_reserve_exact(kept)
            .map_err(|_| Error::Allocation)?;
        let mut heads: Vec<_> = parts
            .into_iter()
            .map(|part| part.combined.into_iter().peekable())
            .collect();
        loop {
            let mut next: Option<(usize, (u64, u64))> = None;
            for (index, head) in heads.iter_mut().enumerate() {
                if let Some(&(key, _)) = head.peek() {
                    if next.is_none_or(|(_, smallest)| key < smallest) {
                        next = Some((index, key));
                    }
                }
            }
            let Some((index, _)) = next else { break };
            if let Some(((x, z), coefficient)) = heads[index].next() {
                if abs(coefficient) > T::CANCELLED {
                    terms.push(Term { x, z, coefficient });
                }
            }
        }
        if terms
            .iter()
            .any(|t| !t.coefficient.re.is_finite_value() || !t.coefficient.im.is_finite_value())
        {
            return Err(invalid("nonfinite operator coefficient"));
        }
        memory.shrink_to(product(&[terms.len(), size_of::<Term<T>>()])?)?;
        let rotation_frequency = rotation_frequency(ctx, &terms);
        Ok(Operator {
            n,
            terms,
            decomposition: Vec::new(),
            rotation_frequency,
            _memory: memory,
        })
    }
}

/// The merge of a short list in place: the strings sorted by `(x, z)`, the coefficients of one
/// string summed from zero in the order the list holds them (the stable sort keeps it), and the
/// sums of norm at most [`Scalar::CANCELLED`] dropped. The same sums, in the same order, as
/// [`Merge`] gives the list, without a map or a reservation: for the handful of strings a product
/// of ladders passes through.
pub(crate) fn merge_in_order<T: Scalar>(terms: &mut Vec<Term<T>>) -> Result<()> {
    terms.sort_by_key(|t| (t.x, t.z));
    let mut kept = 0;
    let mut first = 0;
    while first < terms.len() {
        let (x, z) = (terms[first].x, terms[first].z);
        let mut sum = Complex::<T>::default();
        let mut end = first;
        while end < terms.len() && (terms[end].x, terms[end].z) == (x, z) {
            sum += terms[end].coefficient;
            end += 1;
        }
        if !sum.re.is_finite_value() || !sum.im.is_finite_value() {
            return Err(invalid("operator coefficient overflow"));
        }
        if abs(sum) > T::CANCELLED {
            terms[kept] = Term {
                x,
                z,
                coefficient: sum,
            };
            kept += 1;
        }
        first = end;
    }
    terms.truncate(kept);
    Ok(())
}

/// Bytes reserved for each string while it merges: at most 74 for its share of an ordered-map leaf
/// (a leaf of 368 bytes holds 5 to 11 entries of 32 bytes), the nodes above the leaves, and 32 for
/// its place in the final list. A list merged by [`Operator::from_terms`] reserves the same for
/// each of its terms, whether or not it repeats a string.
pub(crate) const MERGE_BYTES_PER_STRING: usize = 128;
/// The first step of the reservation of a shard, in strings: small, so that an operator of a few
/// terms (the hydrogen molecule's Hamiltonian) reserves a few kilobytes. The steps then grow with
/// what is held, so the reservations of a large operator are logarithmic in its size.
const FIRST_STEP: usize = 8;

/// An [`Operator`] built term by term. The sum is kept in [`OperatorBuilder::SHARDS`] shards, the
/// shard of a term a fixed function of its string ([`OperatorBuilder::shard_of`]), so a string
/// is summed in one shard alone and the shards are independent sums: a caller with several
/// threads feeds each shard its own terms ([`OperatorBuilder::shards_mut`]) and every string is
/// still summed in the order its terms arrive. Each step of a shard's growth is reserved before
/// the strings it holds are stored (a step is a quarter of what the shard already holds, so the
/// reservation runs at most a quarter ahead), and [`finish`](Self::finish) reads the shards
/// together in `(x, z)` order and leaves the operator holding its terms alone. The terms are
/// added in the order a list given to [`Operator::from_terms`] would have them, and the operator
/// is bit-equal to that one, whatever the shards.
pub struct OperatorBuilder<'a, T: Scalar = f64> {
    ctx: &'a Context,
    shards: Vec<Shard<'a, T>>,
}

/// One shard of an [`OperatorBuilder`]: the sums of the strings that hash to it.
pub struct Shard<'a, T: Scalar = f64> {
    ctx: &'a Context,
    index: usize,
    merge: Merge<T>,
    memory: Reservation,
    room: usize,
}

impl<T: Scalar> Shard<'_, T> {
    /// The place of this shard in its builder: the strings it sums are those with
    /// [`OperatorBuilder::shard_of`] equal to it.
    pub fn index(&self) -> usize {
        self.index
    }

    /// Adds `term` to the sums. A term of another shard's string is refused: the sums of a
    /// string are in one shard alone.
    pub fn add(&mut self, term: Term<T>) -> Result<()> {
        if OperatorBuilder::<T>::shard_of(&term) != self.index {
            return Err(invalid("a term was added to the shard of another string"));
        }
        if self.merge.len() >= self.room {
            let step = (self.room / 4).max(FIRST_STEP);
            let reserved = self
                .ctx
                .reserve(product(&[step, MERGE_BYTES_PER_STRING])?)?;
            self.memory.absorb(reserved)?;
            self.room += step;
        }
        self.merge.add(term)
    }
}

/// The shards of every builder: fixed by the format of the sum, never by the thread count.
pub const OPERATOR_SHARDS: usize = 16;

/// The bits of the hash the shard is read from: `log2(OPERATOR_SHARDS)`, from the top.
/// A shard count that is not a power of two (or is one) fails to compile.
const SHARD_SHIFT: u32 = {
    assert!(OPERATOR_SHARDS.is_power_of_two() && OPERATOR_SHARDS > 1);
    u64::BITS - OPERATOR_SHARDS.trailing_zeros()
};

impl OperatorBuilder<'_, f64> {
    /// [`OPERATOR_SHARDS`], for the callers that name it through the float64 builder.
    pub const SHARDS: usize = OPERATOR_SHARDS;
}

impl<'a, T: Scalar> OperatorBuilder<'a, T> {
    /// The shard of the string of `term`: a multiplicative hash of its two masks.
    pub fn shard_of(term: &Term<T>) -> usize {
        let hash = (term.x.rotate_left(17) ^ term.z).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (hash >> SHARD_SHIFT) as usize
    }

    /// An empty sum on `n` qubits.
    pub fn new(ctx: &'a Context, n: usize) -> Result<Self> {
        let mut shards = Vec::with_capacity(OPERATOR_SHARDS);
        for index in 0..OPERATOR_SHARDS {
            shards.push(Shard {
                ctx,
                index,
                merge: Merge::new(n)?,
                memory: ctx.reserve(0)?,
                room: 0,
            });
        }
        Ok(Self { ctx, shards })
    }

    /// The shards, in the order of [`Shard::index`], for a caller that feeds them from several
    /// threads: each term goes to the shard of its string ([`Self::shard_of`]), in the order it
    /// would be added.
    pub fn shards_mut(&mut self) -> &mut [Shard<'a, T>] {
        &mut self.shards
    }

    /// The operator of the sums that remain.
    pub fn finish(self) -> Result<Operator<T>> {
        let (mut parts, mut memory) = (Vec::new(), self.ctx.reserve(0)?);
        for shard in self.shards {
            parts.push(shard.merge);
            memory.absorb(shard.memory)?;
        }
        Merge::finish_all(parts, self.ctx, memory)
    }
}
