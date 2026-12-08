//! Actions of a Pauli sum on one slice of a whole-register state.
//!
//! The `2^n` rows of a register are split into contiguous slices, one per rank, the rank counts
//! being the powers of two that divide them. A row is its own basis state, so the partner of row
//! `r` under a flip mask `x` is row `r ^ x`: the top bits of `x` name the one other slice that
//! holds the partners of a whole slice, the low bits permute rows inside it, and a mask with no
//! top bits needs no communication at all.
//!
//! The kernels here are the ones of the single-process actions ([`crate::Operator::rotate_gather`],
//! [`crate::Operator::overlap_single`], [`crate::Operator::apply_into`]), written over a slice and
//! calling the same row formulas, so a row gets the bits of the one-process action. What the
//! slice needs from the other slices comes through [`Peers`], which the caller implements over
//! its transport: nothing here sends a message or knows a rank count beyond the layout.
use super::{invalid, parallel, width, Operator, Scalar};
use mandacaru_math::{Error, Result};
use num_complex::Complex;
use std::ops::Range;

/// The rows of a `2^qubits` register one rank of `ranks` owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    qubits: usize,
    ranks: usize,
    rank: usize,
}

impl Slice {
    /// The slice of `rank` in a group of `ranks`, or a refusal naming why the register cannot be
    /// split so: a rank count that is not a power of two, or larger than the rows.
    pub fn new(qubits: usize, ranks: usize, rank: usize) -> Result<Self> {
        width(qubits)?;
        if ranks == 0 || !ranks.is_power_of_two() || ranks > 1usize << qubits || rank >= ranks {
            return Err(Error::Invalid(format!(
                "a register of {qubits} qubits splits across a power-of-two number of ranks that \
                 does not exceed its 2^{qubits} rows (rank {rank} of {ranks} asked)"
            )));
        }
        Ok(Self {
            qubits,
            ranks,
            rank,
        })
    }
    /// The register's width.
    pub fn qubits(&self) -> usize {
        self.qubits
    }
    /// The ranks the register is split across.
    pub fn ranks(&self) -> usize {
        self.ranks
    }
    /// This slice's rank.
    pub fn rank(&self) -> usize {
        self.rank
    }
    /// The rows of the whole register.
    pub fn rows(&self) -> usize {
        1usize << self.qubits
    }
    /// The rows of one slice.
    pub fn len(&self) -> usize {
        self.rows() / self.ranks
    }
    pub fn is_empty(&self) -> bool {
        false
    }
    /// The first row of this slice.
    pub fn first(&self) -> usize {
        self.rank * self.len()
    }
    /// The rows of this slice.
    pub fn range(&self) -> Range<usize> {
        self.first()..self.first() + self.len()
    }
    /// A flip mask as this layout sees it: the rank offset of the slice that holds the partners
    /// (zero when they are in this slice) and the permutation of rows inside it.
    fn split(&self, x: u64) -> (usize, usize) {
        let low = self.len() - 1;
        ((x >> low.count_ones()) as usize, x as usize & low)
    }
    /// The rank-offset of the partner slice of the flip mask `x`, zero when it is this one.
    pub fn offset(&self, x: u64) -> usize {
        self.split(x).0
    }
}

/// What a slice needs from the others. Every method is a collective: every rank of the group
/// calls it in the same order, with the same arguments but its own slice.
pub trait Peers<T: Scalar = f64> {
    /// Exchanges slices with rank `rank ^ offset` (`offset != 0`): `out` receives that rank's
    /// whole slice, in its own order, and `own` goes to it.
    fn swap(&mut self, offset: usize, own: &[Complex<T>], out: &mut [Complex<T>]) -> Result<()>;
    /// Hands the slice of rank `owner` to every rank: `owner` passes its slice as `own`, the
    /// others receive it into `out`.
    fn broadcast(
        &mut self,
        owner: usize,
        own: &[Complex<T>],
        out: &mut [Complex<T>],
    ) -> Result<()>;
    /// The sum over the ranks of `local`.
    fn total(&mut self, local: usize) -> Result<usize>;
}

/// `partner[i]` is the amplitude at row `(first + i) ^ x` of the state whose slice is `own`: one
/// exchange with the one rank that holds the partners, none when `x` leaves the slice.
pub fn fetch_partners<T: Scalar>(
    slice: Slice,
    x: u64,
    own: &[Complex<T>],
    partner: &mut [Complex<T>],
    peers: &mut dyn Peers<T>,
) -> Result<()> {
    if own.len() != slice.len() || partner.len() != slice.len() {
        return Err(invalid("a slice and its partners must be one slice long"));
    }
    let (offset, low) = slice.split(x);
    if offset == 0 {
        partner.copy_from_slice(own);
    } else {
        peers.swap(offset, own, partner)?;
    }
    if low != 0 {
        for i in 0..partner.len() {
            let j = i ^ low;
            if i < j {
                partner.swap(i, j);
            }
        }
    }
    Ok(())
}

impl<T: Scalar> Operator<T> {
    /// Whether the overlap of this generator over `rows` rows sums fixed blocks of
    /// [`crate::OVERLAP_BLOCK`] rows and adds the block sums in order (a large one), rather than
    /// folding the rows in order (a small one): the one gate [`Self::overlap_single`] and the
    /// slices' overlaps share, which depends on the problem and never on the thread or rank count.
    pub fn blocked_overlap(&self, rows: usize) -> bool {
        rows.saturating_mul(self.terms.len()) >= parallel::PARALLEL_WORK
    }

    /// The rotation of [`Self::rotate_gather`] on this rank's rows, in place: `own` holds the
    /// slice, `partner` the old amplitudes at the partners ([`fetch_partners`]).
    pub fn rotate_slice(
        &self,
        slice: Slice,
        x: u64,
        (linear, quadratic): (T, T),
        own: &mut [Complex<T>],
        partner: &[Complex<T>],
    ) {
        let phased = self.phased();
        for (i, (value, &other)) in own.iter_mut().zip(partner).enumerate() {
            let ket_r = (slice.first() + i) as u64;
            let (to_r, to_c) = (
                Self::summed(&phased, ket_r ^ x),
                Self::summed(&phased, ket_r),
            );
            *value = Self::rotated(to_r, to_c, linear, quadratic, *value, other);
        }
    }

    /// The terms of [`Self::overlap_single`] on this rank's rows, `add(row, term)` in ascending
    /// row order: `bra` is this rank's slice of the bra, `partner` the ket's amplitudes at the
    /// partners ([`fetch_partners`]). The caller adds them as the one-process overlap does.
    pub fn overlap_slice(
        &self,
        slice: Slice,
        x: u64,
        bra: &[Complex<T>],
        partner: &[Complex<T>],
        mut add: impl FnMut(usize, Complex<T>),
    ) {
        let phased = self.phased();
        for (i, (&b, &source)) in bra.iter().zip(partner).enumerate() {
            let row = slice.first() + i;
            if let Some(term) = Self::overlap_term(&phased, row as u64, x, b, source) {
                add(row, term);
            }
        }
    }

    /// `output = self input` (without the identity string when `centered`) on this rank's rows,
    /// accumulated in the operator's precision with the bits of [`Self::apply_into`] on the whole register: the
    /// same gather or scatter, chosen by the same rule from the whole register's rows and its
    /// nonzero count, with every row adding in the one-process order.
    ///
    /// A gather adds each mask's strings in mask order, one exchange of partners per mask. A
    /// scatter of a one-mask operator has one source per row, so one exchange gives it too. A
    /// scatter of several masks adds into a row from its sources in ascending source order, so
    /// the slices are visited in rank order, each handed to every rank in turn: the sparse
    /// inputs that take that route have few columns, and the cost is a slice per rank received.
    /// `scratch` is one slice of amplitudes.
    pub fn apply_slice(
        &self,
        centered: bool,
        slice: Slice,
        input: &[Complex<T>],
        scratch: &mut [Complex<T>],
        peers: &mut dyn Peers<T>,
        output: &mut [Complex<T>],
    ) -> Result<()> {
        if input.len() != slice.len() || output.len() != slice.len() || scratch.len() != slice.len()
        {
            return Err(invalid(
                "a slice, its output and its scratch must be one slice long",
            ));
        }
        output.fill(Complex::default());
        let terms = if centered {
            self.centered_terms()
        } else {
            &self.terms[..]
        };
        if terms.is_empty() {
            return Ok(());
        }
        let scale = Complex::new(T::ONE, T::ZERO);
        let rows = slice.rows();
        let gather = rows.saturating_mul(terms.len()) >= parallel::PARALLEL_WORK && {
            let nonzero = peers.total(input.iter().filter(|a| **a != Complex::default()).count())?;
            Self::gathers(rows, terms.len(), nonzero)
        };
        let first = slice.first();
        if gather {
            for (x, phased) in &Self::mask_groups(terms) {
                fetch_partners(slice, *x, input, scratch, peers)?;
                for (i, (sum, &amplitude)) in output.iter_mut().zip(scratch.iter()).enumerate() {
                    if let Some(term) = Self::gathered(phased, (first + i) as u64 ^ x, amplitude) {
                        *sum += term;
                    }
                }
            }
            for value in output.iter_mut() {
                let sum = *value;
                *value = Complex::default();
                *value += scale * sum;
            }
        } else if Self::shares_mask(terms) {
            let x = terms[0].x;
            fetch_partners(slice, x, input, scratch, peers)?;
            for (i, (value, &amplitude)) in output.iter_mut().zip(scratch.iter()).enumerate() {
                if amplitude != Complex::default() {
                    let source = (first + i) as u64 ^ x;
                    Self::register_column(terms, true, source, amplitude, scale, |_, product| {
                        *value += product
                    });
                }
            }
        } else {
            for owner in 0..slice.ranks() {
                peers.broadcast(owner, input, scratch)?;
                let block: &[Complex<T>] = if owner == slice.rank() {
                    input
                } else {
                    scratch
                };
                let base = owner * slice.len();
                for (j, &amplitude) in block.iter().enumerate() {
                    if amplitude == Complex::default() {
                        continue;
                    }
                    Self::register_column(
                        terms,
                        false,
                        (base + j) as u64,
                        amplitude,
                        scale,
                        |row, product| {
                            if let Some(i) = row.checked_sub(first).filter(|&i| i < slice.len()) {
                                output[i] += product;
                            }
                        },
                    );
                }
            }
        }
        Ok(())
    }
}
