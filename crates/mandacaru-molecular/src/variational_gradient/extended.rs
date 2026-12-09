//! The model density over `T = frozen + active`, without a second copy of the active block when
//! nothing is frozen.
//!
//! [`super::extended_rdms`] writes the frozen block around the active `Gamma` and so copies its
//! `na^4` numbers. With no frozen orbital the extended density is the active one, entry for
//! entry, and the copy is the largest object of a relaxation whose model is the whole orbital
//! space (the lift of a Bloch model is one): there the active density is the caller's and stays
//! borrowed.
use std::borrow::Cow;

use super::extended_rdms;
use crate::invalid;
use crate::real::MolecularReal;
use mandacaru_math::Result;

/// `(gamma, Gamma)` over `frozen + na` orbitals as [`super::extended_rdms`] returns them, the
/// two-body part borrowed from `active_two` when `frozen = 0`.
pub(super) fn extended_densities<'a, R: MolecularReal>(
    frozen: usize,
    active_one: &[R],
    active_two: &'a [R],
) -> Result<(Vec<R>, Cow<'a, [R]>)> {
    if frozen > 0 {
        let (one, two) = extended_rdms(frozen, active_one, active_two)?;
        return Ok((one, Cow::Owned(two)));
    }
    let na = (active_one.len() as f64).sqrt().round() as usize;
    if na * na != active_one.len() || active_two.len() != na.pow(4) {
        return Err(invalid("active density matrices must be na x na and na^4"));
    }
    Ok((active_one.to_vec(), Cow::Borrowed(active_two)))
}

/// The doubles the model block holds at its peak. `resident` is what the relaxation holds from
/// before the model block to its end (the `m x m` matrices), `later` what it holds beside the
/// forms once the model block is over (amplitudes, Hessian). The model block adds the copy of the
/// density (`t^4`, only when `frozen > 0`: [`extended_densities`] borrows it otherwise), then the
/// larger of the arrays of the eigenproblem of its pair matrix (six of `(t (t + 1)/2)^2`: the
/// matrix, the solver's working copy, its tridiagonal factor and checked reconstruction, the
/// eigenvectors and their sorted copy) and what stays once it is over: the block `(r c | b d)`
/// and then the forms, `m t^3 + m t^2` numbers (a form holds `2 m t`), with `later`.
pub(super) fn model_block_doubles(
    frozen: usize,
    m: usize,
    t: usize,
    resident: usize,
    later: usize,
) -> usize {
    let pairs = t * (t + 1) / 2;
    let copy = if frozen > 0 { t.pow(4) } else { 0 };
    copy + resident + (6 * pairs * pairs).max(m * t.pow(3) + m * t * t + later)
}
