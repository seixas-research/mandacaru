//! The Cholesky vectors of a molecule's Coulomb integrals spread across ranks.
//!
//! A pivoted Cholesky of the grid integrals makes `rank` vectors of `n = m (m + 1) / 2` numbers
//! (`m` orbitals): `n x rank` numbers that one process holds whole. On a group of ranks each rank
//! holds `rank / p` of the vectors, a contiguous block of pivots, so the memory of the factors
//! falls with the group.
//!
//! **How the factorization splits.** The pivots must be those of one process, in its order, so
//! the pivot loop is shared out by *pair rows* (`integrals::grid::factorize`): rank `r` owns a
//! contiguous block of the `n` packed pairs, computes the diagonal of its pairs (`n` Poisson
//! solves, the part that does divide), and updates only its rows. Every sum a pivot makes (the
//! dot product of a row with the pivot's row, in the order of the pivots) is made by the rank
//! that owns the row, with the pivot's row broadcast by its owner, so no sum is split and every
//! number is the one a single process forms. A pivot costs one candidate per rank and the
//! pivot's row. The Poisson solve and the projection of each pivot's column do not divide and
//! every rank forms them.
//!
//! **How the Fock build splits.** `J` and `K` are a left fold over the vectors in pivot order,
//! each term needing a whole vector. Once the rows are complete they are re-partitioned once,
//! by pivot blocks ([`SharedCholesky`]), and the fold runs rank after rank along the blocks
//! ([`mandacaru_transport::Transport::fold_in_rank_order`]): every floating-point operation is
//! the single process's, in its order, at any rank count.
use crate::{
    integrals::{packed_len, pair, Factorization},
    invalid,
    real::MolecularReal,
    scf::{add_columns, add_correction, TwoBody},
    MolecularIntegrals,
};
use mandacaru_math::{Buffer, Error, Result};
use mandacaru_paw::pair_leaves::PairCorrection;
use mandacaru_transport::Ranks;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::ops::Range;
use std::sync::Arc;

/// The message tag of the one exchange that turns pair rows into pivot blocks.
const BLOCKS: u32 = 0x4348_4f4c;

/// One rank's share of the Cholesky vectors of a molecule: the vectors of a contiguous block of
/// pivots, `pair-major n x columns`.
///
/// It is a type of its own, not a variant of [`crate::integrals::Eri`]: every routine that reads
/// all the vectors of a factorization (the transforms, the forces, the excitations, the active
/// space) takes an `Eri`, so none can be handed a share and compute another molecule without a
/// symptom. What runs on a share is the Hartree-Fock SCF
/// ([`MolecularIntegrals::mean_field_on`]).
///
/// In the scalar `R` of the molecule it was formed for: the vectors, the residual and the sums
/// are `R`. The group exchanges them as the exact `f64` words of the wire (a `float32` number
/// widens and narrows without rounding; no arithmetic runs in the widened form).
pub struct SharedCholesky<R: MolecularReal = f64> {
    m: usize,
    /// The vectors of the whole factorization, and the block of them this rank holds.
    rank: usize,
    columns: Range<usize>,
    /// The position of the rank in the group the vectors were formed on.
    group: (usize, usize),
    residual: Option<R>,
    /// The pivots of every vector (the same on every rank).
    pivots: Buffer<usize>,
    /// `factors[pair(p, q) * columns.len() + (column - columns.start)]`.
    factors: Buffer<R>,
    /// The one-center augmentation of a PAW-LCAO molecule, replicated: it is a few vectors.
    correction: Option<Arc<PairCorrection>>,
}

impl<R: MolecularReal> SharedCholesky<R> {
    /// The orbitals.
    pub fn m(&self) -> usize {
        self.m
    }

    /// The vectors of the whole factorization (this rank holds [`Self::columns`] of them).
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The pivots this rank holds the vectors of.
    pub fn columns(&self) -> Range<usize> {
        self.columns.clone()
    }

    /// The pivots of every vector of the factorization, in order.
    pub fn pivots(&self) -> &[usize] {
        &self.pivots.as_slice()[..self.rank]
    }

    /// The largest unused diagonal (the accuracy the factorization stopped at).
    pub fn residual(&self) -> Option<R> {
        self.residual
    }

    /// The bytes of vectors this rank holds.
    pub fn factor_bytes(&self) -> usize {
        std::mem::size_of_val(self.factors.as_slice())
    }

    /// Vector `column` as the symmetric matrix `L_pq` ([`crate::integrals::Eri::factor`]), when
    /// this rank holds it.
    pub fn factor(&self, column: usize) -> Option<DMatrix<R>> {
        if !self.columns.contains(&column) {
            return None;
        }
        let (width, local) = (self.columns.len(), column - self.columns.start);
        Some(DMatrix::from_fn(self.m, self.m, |p, q| {
            self.factors.as_slice()[pair(p, q) * width + local]
        }))
    }

    /// Refuses a share used on another group than the one it was formed on.
    pub(crate) fn agree(&self, ranks: Ranks<'_>) -> Result<()> {
        if self.group != ranks.position() {
            return Err(Error::Invalid(format!(
                "these vectors are the share of rank {} of {}; they were used on rank {} of {}: \
                 form them and use them on the same group",
                self.group.0,
                self.group.1,
                ranks.rank(),
                ranks.size()
            )));
        }
        Ok(())
    }

    /// The Coulomb and exchange matrices of the real density `d`: the left fold over all the
    /// vectors in pivot order, each rank adding its block to the accumulator the ranks before it
    /// ended with (so each addition is the single process's, in its place), then the
    /// augmentation, which every rank holds.
    fn real_jk(&self, ranks: Ranks<'_>, d: &DMatrix<R>) -> Result<(DMatrix<R>, DMatrix<R>)> {
        let m = self.m;
        let _held = ranks.hold(2 * m * m)?;
        // The accumulator passes from rank to rank as wire words; each rank narrows it, adds its
        // block in `R` and widens it again.
        let mut state = vec![0.; 2 * m * m];
        ranks.fold(&mut state, &mut |state| {
            let (js, ks) = state.split_at_mut(m * m);
            let mut j = DMatrix::from_iterator(m, m, js.iter().map(|v| R::narrow(*v)));
            let mut k = DMatrix::from_iterator(m, m, ks.iter().map(|v| R::narrow(*v)));
            add_columns(&mut j, &mut k, self.columns.clone(), d, &|column| {
                self.factor(column)
                    .ok_or_else(|| invalid("a vector of this rank's block is missing"))
            })?;
            for (to, from) in js.iter_mut().zip(j.as_slice()) {
                *to = from.widen();
            }
            for (to, from) in ks.iter_mut().zip(k.as_slice()) {
                *to = from.widen();
            }
            Ok(())
        })?;
        let (js, ks) = state.split_at(m * m);
        let mut j = DMatrix::from_iterator(m, m, js.iter().map(|v| R::narrow(*v)));
        let mut k = DMatrix::from_iterator(m, m, ks.iter().map(|v| R::narrow(*v)));
        if let Some(correction) = &self.correction {
            add_correction(&mut j, &mut k, d, correction);
        }
        Ok((j, k))
    }
}

/// The share of one rank as the two-electron operator of a Fock matrix.
pub(crate) struct SharedFock<'a, R: MolecularReal = f64> {
    shared: &'a SharedCholesky<R>,
    ranks: Ranks<'a>,
}

impl<'a, R: MolecularReal> SharedFock<'a, R> {
    pub(crate) fn new(shared: &'a SharedCholesky<R>, ranks: Ranks<'a>) -> Self {
        Self { shared, ranks }
    }
}

impl<R: MolecularReal> TwoBody<R> for SharedFock<'_, R> {
    fn m(&self) -> usize {
        self.shared.m
    }

    fn jk(&self, d: &DMatrix<Complex<R>>) -> Result<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
        if d.iter().any(|v| v.im != R::ZERO) {
            return Err(Error::Unsupported(
                "a complex density is not run on a group of ranks: only collinear real densities \
                 build their Coulomb and exchange matrices from shared vectors"
                    .into(),
            ));
        }
        let (j, k) = self.shared.real_jk(self.ranks, &d.map(|v| v.re))?;
        Ok((
            j.map(|v| Complex::new(v, R::ZERO)),
            k.map(|v| Complex::new(v, R::ZERO)),
        ))
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The Cholesky vectors of this molecule's Coulomb integrals across `ranks`: every rank of
    /// the group calls this with the same molecule and keeps the vectors of its block of
    /// pivots. The pivots and vectors are those of one process, bit for bit, at any rank count
    /// ([`SharedCholesky`]). One rank holds all of them. A periodic supercell, a fixed pivot
    /// plan are refused by name, and so is a group with more ranks than
    /// packed orbital pairs.
    pub fn cholesky_on(&self, ranks: Ranks<'_>) -> Result<SharedCholesky<R>> {
        self.context.run(|| {
            let Factorization {
                rank,
                rows,
                factors,
                residual,
                pivots,
            } = self.factorize_on(ranks)?;
            let n = packed_len(self.m())?;
            let ctx = &self.context;
            let share = if ranks.is_whole() {
                if rank == 0 {
                    ctx.allocate::<R>(0)?
                } else {
                    factors.into_row_major()?
                }
            } else {
                // The rows of this rank's pairs, cut into the blocks of columns of every rank:
                // in the round `d` of a ring each rank hands rank `me + d` its block and takes
                // the block of rank `me - d` in one paired exchange, so no rank sends before its
                // peer is ready to receive. The blocks it receives wait here, and the rows are
                // given back before the room for the share is taken.
                let (me, size) = (ranks.rank(), ranks.size());
                let mine = ranks.block(0..rank);
                let width = mine.len();
                // The blocks a rank receives are held until they are copied into the share, so
                // every rank reserves the room for all of them, and for the largest message it
                // builds, before any rank sends. The transport copies the message it carries
                // from the rank's budget, so the headroom for the largest copy is checked in the
                // same step. The ranks agree on it (one that cannot hold it refuses on every
                // rank). A round hands the room of its block to the exchange, whose reply holds
                // it until the block is copied into the share.
                let incoming = (n - rows.len()) * width;
                let largest = (0..size)
                    .filter(|&r| r != me)
                    .map(|to| rows.len() * ranks.block_of(0..rank, to).len())
                    .max()
                    .unwrap_or(0);
                let word = std::mem::size_of::<f64>();
                let staged = ranks
                    .hold(incoming + 2 * largest)
                    .and_then(|held| match held {
                        Some(mut held) => {
                            held.shrink_to((incoming + largest) * word)?;
                            Ok(Some(held))
                        }
                        None => Ok(None),
                    });
                let mut room = ranks.together(staged)?;
                let mut received = Vec::with_capacity(size - 1);
                for d in 1..size {
                    let (to, from) = ((me + d) % size, (me + size - d) % size);
                    let columns = ranks.block_of(0..rank, to);
                    let mut message = Vec::with_capacity(rows.len() * columns.len());
                    for row in 0..rows.len() {
                        message.extend(factors.row(row)[columns.clone()].iter().map(|v| v.widen()));
                    }
                    let theirs = ranks.block_of(0..n, from);
                    let coming = theirs.len() * width;
                    if let Some(room) = room.as_mut() {
                        room.shrink_to(room.bytes() - coming * word)?;
                    }
                    let block = ranks.sendrecv(to, from, BLOCKS, &message, coming)?;
                    received.push((theirs, block));
                }
                drop(room);
                // Every exchange is over: the share is formed from the rows kept and the blocks
                // received, and the ranks agree whether every one of them could take it.
                let formed = || -> Result<Buffer<R>> {
                    let mut kept = ctx.allocate::<R>(rows.len() * width)?;
                    for row in 0..rows.len() {
                        kept.as_mut_slice()[row * width..(row + 1) * width]
                            .copy_from_slice(&factors.row(row)[mine.clone()]);
                    }
                    drop(factors);
                    let mut share = ctx.allocate::<R>(n * width)?;
                    share.as_mut_slice()[rows.start * width..rows.end * width]
                        .copy_from_slice(kept.as_slice());
                    Ok(share)
                };
                let mut share = ranks.together(formed())?;
                for (theirs, block) in received {
                    for (to, from) in share.as_mut_slice()[theirs.start * width..theirs.end * width]
                        .iter_mut()
                        .zip(block.payload())
                    {
                        *to = R::narrow(*from);
                    }
                }
                share
            };
            Ok(SharedCholesky {
                m: self.m(),
                rank,
                columns: ranks.block(0..rank),
                group: ranks.position(),
                residual,
                pivots,
                factors: share,
                correction: self.corrections.as_ref().map(|c| c.pairs.clone()),
            })
        })
    }

    /// Whether `shared` is the vectors of a molecule like this one, on the group `ranks`.
    pub(crate) fn require_share(&self, shared: &SharedCholesky<R>, ranks: Ranks<'_>) -> Result<()> {
        shared.agree(ranks)?;
        if shared.m != self.m() || shared.correction.is_some() != self.corrections.is_some() {
            return Err(invalid(
                "these vectors were formed for another molecule than the one asked for",
            ));
        }
        Ok(())
    }
}
