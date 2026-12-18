//! The states of every k-point on every rank of a group.
//!
//! A rank of a group solves and keeps the states of its own block of k-points
//! ([`Ranks::block`]). The exact exchange of a hybrid reads the occupied states of every point as
//! sources, and the forces, the stress, the state file and the band path of a hybrid read them
//! all: [`fill_foreign`] completes a rank's blocks with the others' (a collective), and what it
//! brought is dropped again by [`release_foreign`] when the step that read it is done, so a
//! calculation holds the whole mesh only for as long as that step runs. The numbers are copied,
//! never recomputed, so every rank holds the states of one process to the bit.

use mandacaru_communications::Ranks;
use mandacaru_math::{Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

use crate::{invalid, real::PeriodicReal};

/// The sizes of the blocks of a run: `spins * nk` blocks of `rows[k] x bands`, spin-major.
pub(super) struct Layout<'a> {
    pub spins: usize,
    pub nk: usize,
    /// The rows of the block of every k-point (the plane waves, times the components of a spinor).
    pub rows: &'a [usize],
    pub bands: usize,
}

/// Completes `vectors` (`spins * nk` blocks, the rank's own filled, the others empty placeholders)
/// with the blocks of the other ranks. Returns the reservation of what was brought, `None` on one
/// process, to be dropped with [`release_foreign`].
pub(super) fn fill_foreign<R: PeriodicReal>(
    ranks: Ranks<'_>,
    ctx: &mandacaru_math::Context,
    layout: &Layout<'_>,
    vectors: &mut [DMatrix<Complex<R>>],
) -> Result<Option<Reservation>> {
    if ranks.is_whole() {
        return Ok(None);
    }
    let Layout {
        spins,
        nk,
        rows,
        bands,
    } = *layout;
    if vectors.len() != spins * nk {
        return Err(invalid(
            "the states of a group are not one block per spin and point",
        ));
    }
    let owned = ranks.block(0..nk);
    // This rank's blocks, flattened as the ranks agree: spin-major, its points in order, each block
    // column-major with the real and imaginary part of every number side by side.
    let mut own: Vec<R> = Vec::new();
    for s in 0..spins {
        for k in owned.clone() {
            let block = &vectors[s * nk + k];
            own.reserve(2 * block.len());
            for z in block.iter() {
                own.push(z.re);
                own.push(z.im);
            }
        }
    }
    let foreign: usize = (0..nk)
        .filter(|k| !owned.contains(k))
        .map(|k| rows[k] * bands * spins)
        .sum();
    let held = ranks.together(ctx.reserve(foreign * 2 * std::mem::size_of::<R>()))?;
    let exchanged = ranks.exchange(&own)?;
    drop(own);
    for (rank, part) in exchanged.parts().iter().enumerate() {
        let block_of_rank = ranks.block_of(0..nk, rank);
        let mut at = 0;
        for s in 0..spins {
            for k in block_of_rank.clone() {
                let length = rows[k] * bands * 2;
                let numbers = part
                    .get(at..at + length)
                    .ok_or_else(|| invalid("a rank sent fewer states than its block holds"))?;
                at += length;
                if !owned.contains(&k) {
                    vectors[s * nk + k] = DMatrix::from_iterator(
                        rows[k],
                        bands,
                        numbers.chunks_exact(2).map(|z| Complex::new(z[0], z[1])),
                    );
                }
            }
        }
    }
    Ok(Some(held))
}

/// Empties the blocks of the points `ranks` do not own: what [`fill_foreign`] brought. The
/// reservation it returned is dropped by the caller after this.
pub(super) fn release_foreign<R: PeriodicReal>(
    ranks: Ranks<'_>,
    nk: usize,
    vectors: &mut [DMatrix<Complex<R>>],
) {
    if ranks.is_whole() {
        return;
    }
    let owned = ranks.block(0..nk);
    for (t, block) in vectors.iter_mut().enumerate() {
        if !owned.contains(&(t % nk)) {
            *block = DMatrix::zeros(0, 0);
        }
    }
}
