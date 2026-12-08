//! Whether operators keep the kets of a basis inside it.
//!
//! An operator `sum_t c_t X^x Z^z` takes the ket `k` to `k ^ x` with the amplitude
//! `sum_t c_t i^|x & z| (-1)^|k & z|` over the terms of that flip. It preserves the basis when,
//! for every ket of the basis and every flip whose partner is not in the basis, those summed
//! amplitudes cancel (to `AMPLITUDE_LIMIT`). The terms of one flip are summed together, never
//! tested one by one: they can cancel outside the basis.
//!
//! The kets split into fixed chunks (`CHUNK`, never the thread count), each one task of the
//! context's independent lanes. The verdict is whether any chunk finds an offending ket: a
//! chunk that starts after another has found one is skipped, which changes how much work is
//! done and nothing about the verdict. There is no error to order: the refusal names no ket.

use super::Basis;
use crate::{invalid, parallel, Operator, Scalar};
use mandacaru_math::{product, Buffer, Error, Result};
use num_complex::Complex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

/// The kets one task scans.
const CHUNK: usize = 1024;
/// The fewest kets for which a membership bitset is worth building.
const BITS_FROM_KETS: usize = 1024;
/// A bitset of the register may take at most this many bytes per ket of the basis.
const BITS_BYTES_PER_KET: usize = 16;
/// The widest register that gets a bitset (`2^40` bits are 128 GiB: the per-ket bound above
/// decides far earlier, this only keeps the shift defined).
const BITS_MAX_QUBITS: usize = 40;
/// The bytes an operator reserves per term while it is checked (the same figure as the
/// operator's own terms).
const OPERATOR_BYTES_PER_TERM: usize = 128;
/// The terms of one flip mask: the `Z` mask of each and its weight `c i^|x & z|`, in the
/// operator's term order, so a ket's amplitude is the same sum in the same order whatever
/// routine adds it up. The summed amplitude outside the basis above which an operator is refused
/// is `Scalar::COMMUTATOR_ZERO`.
struct Flip<T: Scalar> {
    x: u64,
    terms: Vec<(u64, Complex<T>)>,
}

/// The kets of a basis as a test of membership: one bit per register state when that is
/// cheap against the list of kets, otherwise the basis's own index (its lookup table or a
/// binary search).
enum Members<'a> {
    Bits(Buffer<u64>),
    Index(&'a Basis),
}

impl Basis {
    /// Check that `op` keeps every ket of the basis inside the basis: for each ket and each
    /// flip of `op` whose partner `ket ^ flip` is outside, the amplitudes of the terms of that
    /// flip must sum to zero (below `1e-11`). Refuses with `invalid` otherwise.
    pub fn check_invariant<T: Scalar>(&self, op: &Operator<T>) -> Result<()> {
        self.check_invariants([op])
    }

    /// [`Basis::check_invariant`] of each operator in turn, the first refusal returned, sharing
    /// the membership test between them (a pool of generators is checked against one basis).
    pub fn check_invariants<'a, T: Scalar>(
        &self,
        ops: impl IntoIterator<Item = &'a Operator<T>>,
    ) -> Result<()> {
        // The batch is known before the first scan: the membership test is chosen against its
        // largest per-operator reservation, so no operator is refused for memory that the
        // per-operator loop would have had.
        let ops: Vec<&Operator<T>> = ops.into_iter().collect();
        let largest = ops
            .iter()
            .map(|op| op.terms.len().saturating_mul(OPERATOR_BYTES_PER_TERM))
            .max()
            .unwrap_or(0);
        let mut members = None;
        for op in ops {
            if op.n != self.n {
                return Err(invalid("operator basis mismatch"));
            }
            if self.full_register {
                continue;
            }
            // The flips and their terms, charged like the operator's own terms.
            let _memory = self
                .context
                .reserve(product(&[op.terms.len(), OPERATOR_BYTES_PER_TERM])?)?;
            let flips = flips_of(op);
            if flips.is_empty() {
                continue;
            }
            let current = match members.take() {
                Some(current) => current,
                None => self.members(largest)?,
            };
            let leaked = self.leaks(&current, &flips)?;
            members = Some(current);
            if leaked {
                return Err(invalid(
                    "operator does not preserve the requested particle sector",
                ));
            }
        }
        Ok(())
    }

    /// The membership test: a bitset of the register when the basis has no lookup table, is
    /// large enough to pay for one, the bitset is small against its kets (a table of a small
    /// register is not needed, one of a large register is not affordable) and the free budget
    /// holds it together with `largest`, the biggest reservation any operator of the batch
    /// makes (the bitset stays charged while each operator reserves its own); otherwise the
    /// basis's own index.
    ///
    /// The route depends on the budget, the verdict does not: both tests answer "is this ket
    /// in the basis" for the same kets, so a tight context only makes the check slower, never
    /// stricter or looser, and refuses nothing the per-operator loop accepted. Only a
    /// [`Error::Budget`] on the bitset's own allocation (another holder took the memory since
    /// the test above) falls back to the index; every other failure propagates.
    fn members(&self, largest: usize) -> Result<Members<'_>> {
        let kets = self.len();
        if self.lookup.is_none()
            && kets >= BITS_FROM_KETS
            && self.n <= BITS_MAX_QUBITS
            && (1usize << self.n) / 8 <= kets.saturating_mul(BITS_BYTES_PER_KET)
        {
            let free = self
                .context
                .memory_limit()
                .saturating_sub(self.context.memory_used());
            if ((1usize << self.n) / 8).saturating_add(largest) <= free {
                match self
                    .context
                    .allocate::<u64>((1usize << self.n).div_ceil(64))
                {
                    Ok(mut words) => {
                        let bits = words.as_mut_slice();
                        for &ket in self.indices.as_slice() {
                            bits[(ket >> 6) as usize] |= 1 << (ket & 63);
                        }
                        return Ok(Members::Bits(words));
                    }
                    Err(Error::Budget { .. }) => {}
                    Err(other) => return Err(other),
                }
            }
        }
        Ok(Members::Index(self))
    }

    /// Whether some ket of the basis leaves it through `flips` with a summed amplitude above
    /// the limit.
    fn leaks<T: Scalar>(&self, members: &Members<'_>, flips: &[Flip<T>]) -> Result<bool> {
        let kets = self.indices.as_slice();
        let chunks = kets.len().div_ceil(CHUNK);
        let found = AtomicBool::new(false);
        let scan = |chunk: usize| -> Result<bool> {
            if found.load(Ordering::Relaxed) {
                return Ok(false);
            }
            let part = &kets[chunk * CHUNK..((chunk + 1) * CHUNK).min(kets.len())];
            let leaked = match members {
                Members::Bits(words) => {
                    let words = words.as_slice();
                    leaves(part, flips, |ket| {
                        (words[(ket >> 6) as usize] >> (ket & 63)) & 1 == 1
                    })
                }
                Members::Index(basis) => leaves(part, flips, |ket| basis.index(ket).is_some()),
            };
            if leaked {
                found.store(true, Ordering::Relaxed);
            }
            Ok(leaked)
        };
        // A caller that is itself a block of a parallel region (`parallel::is_inside`) or a lane
        // (`Context::pool` is `None` there, and on a context of one thread) scans on its own
        // thread: the lanes of `map_independent` never open a region inside another.
        if chunks <= 1 || parallel::is_inside() || self.context.pool().is_none() {
            for chunk in 0..chunks {
                if scan(chunk)? {
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        Ok(self
            .context
            .map_independent(chunks, scan)?
            .into_iter()
            .any(|leaked| leaked))
    }
}

/// The flips of `op` other than the identity's (a partner equal to the ket is in the basis),
/// each with its terms in term order.
fn flips_of<T: Scalar>(op: &Operator<T>) -> Vec<Flip<T>> {
    let mut by_mask = BTreeMap::<u64, Vec<(u64, Complex<T>)>>::new();
    for term in op.terms.iter().filter(|term| term.x != 0) {
        by_mask
            .entry(term.x)
            .or_default()
            .push((term.z, term.weight()));
    }
    by_mask
        .into_iter()
        .map(|(x, terms)| Flip { x, terms })
        .collect()
}

/// Whether some ket of `kets` has a flip whose partner `contains` rejects and whose terms
/// sum above the limit.
fn leaves<T: Scalar>(kets: &[u64], flips: &[Flip<T>], contains: impl Fn(u64) -> bool) -> bool {
    for &ket in kets {
        for flip in flips {
            if !contains(ket ^ flip.x) {
                let mut amplitude = Complex::<T>::default();
                for &(z, weight) in &flip.terms {
                    amplitude += if (ket & z).count_ones() % 2 == 0 {
                        weight
                    } else {
                        -weight
                    };
                }
                if exceeds_limit(amplitude) {
                    return true;
                }
            }
        }
    }
    false
}

/// `amplitude.norm() > AMPLITUDE_LIMIT`, with the square root left to the amplitudes close to
/// the limit: below half of it in both parts the norm is below `sqrt(2) / 2` of it, and above
/// it by more than the rounding of the norm (a few `2^-52`, far under `1e-12` relative) in
/// either part the norm is above it. Every amplitude outside those two bounds is compared as
/// the norm itself. A NaN part is refused (`f64::max` would drop it and the comparison of a
/// NaN norm is false, which would accept it): operator coefficients are validated finite, so
/// a NaN needs an overflow of the sum of a flip's terms, which this check does not expect.
fn exceeds_limit<T: Scalar>(amplitude: Complex<T>) -> bool {
    // A NaN part is refused; an infinite one is above the limit either way.
    if !amplitude.re.is_finite_value() || !amplitude.im.is_finite_value() {
        return true;
    }
    let (re, im) = (amplitude.re.mag(), amplitude.im.mag());
    let largest = if im > re { im } else { re };
    let limit = T::COMMUTATOR_ZERO;
    if largest <= T::constant(0.5) * limit {
        return false;
    }
    if largest > limit * (T::ONE + T::NORM_ROUNDING) {
        return true;
    }
    amplitude.re.hyp(amplitude.im) > limit
}
