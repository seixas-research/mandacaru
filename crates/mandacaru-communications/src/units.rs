//! Partial-sum units and the fixed tree that combines them.
//!
//! A distributed sum is bit-identical for any number of ranks only if the order of its additions
//! does not depend on that number. The problem therefore fixes the **units**: `units` partial
//! sums, numbered `0..units`, each a vector of `len` numbers (the contribution of one k point, one
//! block of Cholesky columns, one slice of rows). A rank computes the units of a contiguous range
//! ([`unit_range`]); the combination of all of them is [`tree_sum`], a tree over the unit indices
//! that depends on `units` alone:
//!
//! - a node covers `lo..hi`; a node of one unit is that unit's vector;
//! - a node of `n = hi - lo > 1` units splits at `lo + ceil(n / 2)` and is the element-wise sum
//!   `left + right`, the left child's number first.
//!
//! Which rank computed which unit never enters, so the sum is the same bits at every rank count.

use crate::wire::Wire;
use mandacaru_math::{Error, Result};
use std::ops::Range;

/// The units rank `rank` of `size` ranks computes out of `units`: a contiguous block, the first
/// `units % size` ranks holding one more than the others. A rank beyond the unit count gets an
/// empty range. The blocks of ranks `0..size` follow each other and cover `0..units`.
pub fn unit_range(units: usize, rank: usize, size: usize) -> Range<usize> {
    let base = units / size.max(1);
    let extra = units % size.max(1);
    let start = rank * base + rank.min(extra);
    start..start + base + usize::from(rank < extra)
}

/// Checks that `values` is exactly `units` vectors of `len` numbers.
fn check_shape<T>(units: usize, len: usize, values: &[T]) -> Result<()> {
    if units == 0 {
        return Err(Error::Invalid(
            "a reduction needs at least one partial-sum unit".into(),
        ));
    }
    if units.checked_mul(len) != Some(values.len()) {
        return Err(Error::Invalid(format!(
            "a reduction of {units} units of {len} numbers holds {} numbers, not {}",
            units.saturating_mul(len),
            values.len()
        )));
    }
    Ok(())
}

/// The sum of `units` partial-sum vectors of `len` numbers, `values` holding unit 0 first, in the
/// fixed tree of the module documentation, added in the scalar `T` of the units. Every rank of a
/// distributed reduction calls this on the gathered units, so all of them hold the same bits.
pub fn tree_sum<T: Wire>(units: usize, len: usize, values: &[T]) -> Result<Vec<T>> {
    check_shape(units, len, values)?;
    let mut out = T::wire_zeros(len);
    // One scratch vector per depth holds the right child while the left one sits in `out`.
    let depth = usize::BITS as usize - (units - 1).leading_zeros() as usize;
    let mut scratch = vec![T::wire_zeros(len); depth];
    node(values, len, 0, units, &mut out, &mut scratch);
    Ok(out)
}

fn node<T: Wire>(
    values: &[T],
    len: usize,
    lo: usize,
    hi: usize,
    out: &mut [T],
    scratch: &mut [Vec<T>],
) {
    if hi - lo == 1 {
        out.copy_from_slice(&values[lo * len..(lo + 1) * len]);
        return;
    }
    let mid = lo + (hi - lo).div_ceil(2);
    let (right, deeper) = scratch
        .split_first_mut()
        .expect("the scratch holds one vector per tree level");
    node(values, len, lo, mid, out, deeper);
    node(values, len, mid, hi, right, deeper);
    for (sum, part) in out.iter_mut().zip(right.iter()) {
        *sum = *sum + *part;
    }
}
