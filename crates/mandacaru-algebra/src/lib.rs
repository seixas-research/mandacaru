//! Second-quantized algebra: fermion-to-qubit encodings, Pauli operators and their terms,
//! determinant bases, state amplitudes and the crystal symmetry labels of orbitals. It sits
//! below both the molecular models that build operators and the quantum solvers that use them.
pub mod amplitude;
pub mod block_rule;
pub mod crystal;
mod merge;
pub mod momentum_blocks;
pub mod parallel;
pub mod sector;
pub mod slices;
pub mod sparse;

pub use amplitude::{Floors, Scalar, State};
pub use block_rule::{BlockRule, IrrepBlocks};
pub use crystal::{CrystalMomentum, CrystalPointSymmetry, PointGroupKind};
pub use merge::{OperatorBuilder, Shard, OPERATOR_SHARDS};
pub use momentum_blocks::MomentumBlocks;
pub use sector::{Label, SectorLabels};

use mandacaru_math::{product, Buffer, Context, Error, Real, Reservation, Result};
use num_complex::Complex;
use parallel::parallel_rows;
use std::collections::BTreeMap;

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
/// `|c|` of a complex number of `T`: `hypot` of its parts, as `Complex::norm` is.
pub(crate) fn abs<T: Real>(c: Complex<T>) -> T {
    c.re.hyp(c.im)
}
/// The complex number one.
fn one<T: Real>() -> Complex<T> {
    Complex::new(T::ONE, T::ZERO)
}
fn phase<T: Real>(n: i32) -> Complex<T> {
    match n.rem_euclid(4) {
        0 => Complex::new(T::ONE, T::ZERO),
        1 => Complex::new(T::ZERO, T::ONE),
        2 => Complex::new(-T::ONE, T::ZERO),
        _ => Complex::new(T::ZERO, -T::ONE),
    }
}
fn bit(n: usize, j: usize) -> u64 {
    1 << (n - 1 - j)
}
fn width(n: usize) -> Result<()> {
    if n > 62 {
        Err(invalid("quantum registers support at most 62 modes"))
    } else {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Term<T: Scalar = f64> {
    pub x: u64,
    pub z: u64,
    pub coefficient: Complex<T>,
}
impl<T: Scalar> Term<T> {
    /// The Pauli string on `n` qubits, qubit zero first (`I`, `X`, `Y`, `Z`).
    pub fn label(&self, n: usize) -> String {
        (0..n)
            .map(
                |j| match (self.x & bit(n, j) != 0, self.z & bit(n, j) != 0) {
                    (false, false) => 'I',
                    (true, false) => 'X',
                    (false, true) => 'Z',
                    (true, true) => 'Y',
                },
            )
            .collect()
    }
    /// The product `self * other` of two weighted Pauli strings, one string with the phase of
    /// the pair: the rule [`Operator::compose`] applies to every pair of terms.
    pub fn times(&self, other: &Term<T>) -> Term<T> {
        let (x, z) = (self.x ^ other.x, self.z ^ other.z);
        let exponent = (self.x & self.z).count_ones() as i32
            + (other.x & other.z).count_ones() as i32
            - (x & z).count_ones() as i32
            + 2 * (self.z & other.x).count_ones() as i32;
        Term {
            x,
            z,
            coefficient: self.coefficient * other.coefficient * phase(exponent),
        }
    }
    /// The coefficient with the phase of `Y = i X Z`: the amplitude of the term at a ket whose
    /// overlap with `z` is even.
    pub(crate) fn weight(&self) -> Complex<T> {
        self.coefficient * phase((self.x & self.z).count_ones() as i32)
    }
    pub fn amplitude(&self, ket: u64) -> Complex<T> {
        self.weight()
            * if (ket & self.z).count_ones() % 2 == 0 {
                T::ONE
            } else {
                -T::ONE
            }
    }
}

/// The rows of one partial sum of a large threaded overlap: fixed, so the sum's bits do not
/// depend on the thread count.
pub const OVERLAP_BLOCK: usize = 4096;

/// A canonical, deterministic Pauli sum with calculation-owned storage.
#[derive(Debug)]
pub struct Operator<T: Scalar = f64> {
    pub n: usize,
    pub terms: Vec<Term<T>>,
    /// Optional physical decomposition retained across calculation ownership.
    pub decomposition: Vec<Operator<T>>,
    pub rotation_frequency: Option<T>,
    _memory: Reservation,
}
impl<T: Scalar> Operator<T> {
    /// This operator over the real type `U`, every coefficient (and the rotation frequency, and
    /// each decomposition group) rounded once into `U`; exact into a type at least as wide.
    pub fn rounded<U: Scalar>(&self, ctx: &Context) -> Result<Operator<U>> {
        let terms = self
            .terms
            .iter()
            .map(|t| Term {
                x: t.x,
                z: t.z,
                coefficient: Complex::new(
                    U::constant(t.coefficient.re.report()),
                    U::constant(t.coefficient.im.report()),
                ),
            })
            .collect();
        let mut out = Operator::<U>::from_terms(ctx, self.n, terms)?;
        for group in &self.decomposition {
            out.decomposition.push(group.rounded(ctx)?);
        }
        out.rotation_frequency = self.rotation_frequency.map(|f| U::constant(f.report()));
        Ok(out)
    }
    /// Copy an operator into another calculation's checked allocation budget.
    pub fn copy_into(&self, ctx: &Context) -> Result<Self> {
        let _temporary = ctx.reserve(product(&[self.terms.len(), 128])?)?;
        let mut out = Self::from_terms(ctx, self.n, self.terms.clone())?;
        for group in &self.decomposition {
            out.decomposition.push(group.copy_into(ctx)?);
        }
        Ok(out)
    }
    /// Truncated copy retaining at most `limit` Pauli terms of largest magnitude, sorted
    /// deterministically by descending `|coefficient|` and canonical `(x, z)` tie-break.
    pub fn top_terms(&self, ctx: &Context, limit: usize) -> Result<Self> {
        if limit == 0 {
            return Err(invalid("top_terms requires a positive term limit"));
        }
        if limit >= self.terms.len() {
            return self.copy_into(ctx);
        }
        let _temporary = ctx.reserve(product(&[self.terms.len(), 32])?)?;
        let mut ordered = self.terms.clone();
        ordered.sort_by(|a, b| {
            abs(b.coefficient)
                .total_order(abs(a.coefficient))
                .then_with(|| a.x.cmp(&b.x))
                .then_with(|| a.z.cmp(&b.z))
        });
        ordered.truncate(limit);
        Self::from_masks(ctx, self.n, ordered)
    }
    pub fn from_terms(ctx: &Context, n: usize, terms: Vec<Term<T>>) -> Result<Self> {
        Self::from_masks(ctx, n, terms)
    }
    pub fn new(ctx: &Context, n: usize, terms: &[(String, Complex<T>)]) -> Result<Self> {
        width(n)?;
        let _temporary = ctx.reserve(product(&[terms.len(), 128])?)?;
        let mut masks = Vec::new();
        for (label, c) in terms {
            if label.len() != n || !c.re.is_finite_value() || !c.im.is_finite_value() {
                return Err(invalid(
                    "Pauli labels must match the register and coefficients must be finite",
                ));
            }
            let (mut x, mut z) = (0, 0);
            for (j, ch) in label.bytes().enumerate() {
                match ch {
                    b'I' => {}
                    b'X' => x |= bit(n, j),
                    b'Z' => z |= bit(n, j),
                    b'Y' => {
                        x |= bit(n, j);
                        z |= bit(n, j)
                    }
                    _ => return Err(invalid("invalid Pauli letter")),
                }
            }
            masks.push(Term {
                x,
                z,
                coefficient: *c,
            });
        }
        Self::from_masks(ctx, n, masks)
    }
    fn from_masks(ctx: &Context, n: usize, terms: Vec<Term<T>>) -> Result<Self> {
        let mut merge = merge::Merge::new(n)?;
        // While the terms merge: the ordered map, its nodes and the list built from it, at most
        // `MERGE_BYTES_PER_STRING` per input term. What the operator keeps afterwards is its
        // terms alone.
        let memory = ctx.reserve(product(&[terms.len(), merge::MERGE_BYTES_PER_STRING])?)?;
        for t in terms {
            merge.add(t)?;
        }
        merge.finish(ctx, memory)
    }
    pub fn labels(&self) -> Vec<(String, Complex<T>)> {
        self.terms
            .iter()
            .map(|t| (t.label(self.n), t.coefficient))
            .collect()
    }
    pub fn is_hermitian(&self) -> bool {
        self.terms
            .iter()
            .all(|t| t.coefficient.im.mag() < T::ZERO_COEFFICIENT)
    }
    pub fn is_antihermitian(&self) -> bool {
        self.terms
            .iter()
            .all(|t| t.coefficient.re.mag() < T::ZERO_COEFFICIENT)
    }
    pub fn norm_bound(&self) -> T {
        self.terms
            .iter()
            .map(|t| abs(t.coefficient))
            .fold(-T::ZERO, |sum, term| sum + term)
    }
    pub fn dagger(&self, ctx: &Context) -> Result<Self> {
        let _temporary = ctx.reserve(product(&[self.terms.len(), 32])?)?;
        Self::from_masks(
            ctx,
            self.n,
            self.terms
                .iter()
                .map(|t| Term {
                    coefficient: t.coefficient.conj(),
                    ..*t
                })
                .collect(),
        )
    }
    pub fn add(&self, ctx: &Context, other: &Self, scale: Complex<T>) -> Result<Self> {
        if !scale.re.is_finite_value() || !scale.im.is_finite_value() {
            return Err(invalid("operator scale must be finite"));
        }
        if self.n != other.n {
            return Err(invalid("operator register mismatch"));
        }
        let _temporary = ctx.reserve(product(&[self.terms.len() + other.terms.len(), 32])?)?;
        Self::from_masks(
            ctx,
            self.n,
            self.terms
                .iter()
                .copied()
                .chain(other.terms.iter().map(|t| Term {
                    coefficient: t.coefficient * scale,
                    ..*t
                }))
                .collect(),
        )
    }
    pub fn compose(&self, ctx: &Context, other: &Self) -> Result<Self> {
        if self.n != other.n {
            return Err(invalid("operator register mismatch"));
        }
        let _temporary = ctx.reserve(product(&[self.terms.len(), other.terms.len(), 32])?)?;
        let mut terms = Vec::new();
        for a in &self.terms {
            for b in &other.terms {
                terms.push(a.times(b));
            }
        }
        Self::from_masks(ctx, self.n, terms)
    }
    /// `[self, other]` from the pairs of strings that anticommute, each contributing
    /// `2 sigma_a sigma_b`: the commuting pairs, which cancel in `AB - BA`, are never formed.
    pub fn commutator(&self, ctx: &Context, other: &Self) -> Result<Self> {
        if self.n != other.n {
            return Err(invalid("operator register mismatch"));
        }
        let anticommutes = |a: &Term<T>, b: &Term<T>| {
            ((a.x & b.z).count_ones() + (a.z & b.x).count_ones()) % 2 == 1
        };
        // The pairs that anticommute are the only ones stored: count them first, so the reservation
        // is the memory used and not the product of the two term counts.
        let pairs: usize = self
            .terms
            .iter()
            .map(|a| other.terms.iter().filter(|b| anticommutes(a, b)).count())
            .sum();
        let _temporary = ctx.reserve(product(&[pairs, 32])?)?;
        let mut terms = Vec::with_capacity(pairs);
        for a in &self.terms {
            for b in &other.terms {
                if !anticommutes(a, b) {
                    continue;
                }
                let paired = a.times(b);
                terms.push(Term {
                    coefficient: paired.coefficient * T::constant(2.),
                    ..paired
                });
            }
        }
        Self::from_masks(ctx, self.n, terms)
    }
    /// `<ket| [self, other] |ket>`, the same bits as `self.commutator(ctx, other)?.expectation_at(ket)`
    /// without forming the commutator. Only the strings of `x == 0` of the commutator count, and
    /// those come from the pairs whose `x` masks are equal, so the sorted terms of `self` are
    /// searched by `x` (one run per `x` of `other`) instead of paired with every term. The pairs
    /// are visited in the order the commutator visits them (terms of `self` ascending, then the
    /// terms of `other` of the same `x` ascending, both lists being sorted by `(x, z)`), the
    /// coefficient of each string is summed in that order and the sums that cancel are dropped,
    /// then the survivors are summed in ascending `z`: the order of `expectation_at`.
    pub fn commutator_expectation_at(&self, other: &Self, ket: u64) -> Result<Complex<T>> {
        if self.n != other.n {
            return Err(invalid("operator register mismatch"));
        }
        let mut sums = BTreeMap::<u64, Complex<T>>::new();
        let mut rest = other.terms.as_slice();
        while let Some(first) = rest.first() {
            let run = rest.partition_point(|t| t.x == first.x);
            let (partners, after) = rest.split_at(run);
            rest = after;
            let start = self.terms.partition_point(|t| t.x < first.x);
            let end = start + self.terms[start..].partition_point(|t| t.x == first.x);
            for a in &self.terms[start..end] {
                for b in partners {
                    if ((a.x & b.z).count_ones() + (a.z & b.x).count_ones()) % 2 != 1 {
                        continue;
                    }
                    let paired = a.times(b);
                    let value = sums.entry(paired.z).or_default();
                    *value += paired.coefficient * T::constant(2.);
                    if !value.re.is_finite_value() || !value.im.is_finite_value() {
                        return Err(invalid("operator coefficient overflow"));
                    }
                }
            }
        }
        Ok(sums
            .into_iter()
            .filter(|(_, c)| abs(*c) > T::CANCELLED)
            .map(|(z, coefficient)| {
                Term {
                    x: 0,
                    z,
                    coefficient,
                }
                .amplitude(ket)
            })
            .fold(Complex::default(), |sum, term| sum + term))
    }
    /// `(A + A^dagger) / 2`. Every Pauli string is Hermitian, so this keeps the real part of each
    /// coefficient and drops the imaginary one; no matrix is formed.
    pub fn hermitian_part(&self, ctx: &Context) -> Result<Self> {
        let _temporary = ctx.reserve(product(&[self.terms.len(), 32])?)?;
        Self::from_masks(
            ctx,
            self.n,
            self.terms
                .iter()
                .filter(|t| t.coefficient.re != T::ZERO)
                .map(|t| Term {
                    coefficient: Complex::new(t.coefficient.re, T::ZERO),
                    ..*t
                })
                .collect(),
        )
    }
    /// Whether `[self, other]` vanishes as a Pauli sum: an algebraic test, `O(terms^2)`, with no
    /// state vector and no matrix. When `other` is a sum of `Z` strings (a particle number), the
    /// commutator keeps the `x` mask of each term of `self`, so the terms that share an `x` (they
    /// are adjacent, the terms being sorted) are summed and tested one run at a time, and the
    /// commutator is never formed whole: its unmerged pairs are as many as the terms of `self`
    /// times half those of `other`, and a 50-qubit Hamiltonian has millions of terms.
    pub fn commutes_with(&self, ctx: &Context, other: &Self) -> Result<bool> {
        if self.n != other.n {
            return Err(invalid("operator register mismatch"));
        }
        if other.terms.iter().any(|t| t.x != 0) {
            return Ok(self
                .commutator(ctx, other)?
                .terms
                .iter()
                .all(|t| abs(t.coefficient) <= T::COMMUTATOR_ZERO));
        }
        let mut rest = self.terms.as_slice();
        while let Some(first) = rest.first() {
            let run = rest.partition_point(|t| t.x == first.x);
            let (terms, after) = rest.split_at(run);
            rest = after;
            // The pairs that anticommute are the ones summed, so they are counted before anything
            // is reserved: a run with none (the terms of `x == 0`, which commute with every `Z`
            // string) stores nothing and reserves nothing, and a run reserves 64 bytes for each
            // pair it can store, at most half what the commutator reserves per pair.
            let pairs = terms
                .iter()
                .map(|a| {
                    other
                        .terms
                        .iter()
                        .filter(|b| (a.x & b.z).count_ones() % 2 == 1)
                        .count()
                })
                .sum::<usize>();
            if pairs == 0 {
                continue;
            }
            let _temporary = ctx.reserve(product(&[pairs, 64])?)?;
            let mut sums = BTreeMap::<u64, Complex<T>>::new();
            for a in terms {
                for b in &other.terms {
                    if (a.x & b.z).count_ones() % 2 == 0 {
                        continue;
                    }
                    let paired = a.times(b);
                    let value = sums.entry(paired.z).or_default();
                    *value += paired.coefficient * T::constant(2.);
                    if !value.re.is_finite_value() || !value.im.is_finite_value() {
                        return Err(invalid("operator coefficient overflow"));
                    }
                }
            }
            if sums.values().any(|c| abs(*c) > T::COMMUTATOR_ZERO) {
                return Ok(false);
            }
        }
        Ok(true)
    }
    /// `<ket| self |ket>` for the computational basis state `ket` (qubit zero the most
    /// significant bit): only the terms without an `X` or `Y` contribute, each `+-` its
    /// coefficient. `O(terms)`, no state vector.
    pub fn expectation_at(&self, ket: u64) -> Complex<T> {
        self.terms
            .iter()
            .filter(|t| t.x == 0)
            .map(|t| t.amplitude(ket))
            .fold(Complex::default(), |sum, term| sum + term)
    }
    /// Apply without constructing a matrix. Projection is allowed only after
    /// `Basis::check_invariant` has validated a solver's Hamiltonian/generators.
    /// The input and the output row are of the one precision of the operator: a many-term sum
    /// accumulates in it.
    pub fn apply_into(&self, basis: &Basis, input: &[Complex<T>], output: &mut [Complex<T>]) {
        output.fill(Complex::default());
        Self::apply_terms(&self.terms, basis, input, one(), output)
    }
    /// `output += scale * H input`.
    pub fn add_into(
        &self,
        basis: &Basis,
        input: &[Complex<T>],
        scale: Complex<T>,
        output: &mut [Complex<T>],
    ) {
        Self::apply_terms(&self.terms, basis, input, scale, output)
    }
    pub fn identity(&self) -> Complex<T> {
        self.terms
            .first()
            .filter(|term| term.x == 0 && term.z == 0)
            .map_or(Complex::default(), |term| term.coefficient)
    }
    pub fn centered_diagonal(&self, ket: u64) -> Complex<T> {
        self.terms
            .iter()
            .take_while(|t| t.x == 0)
            .filter(|t| t.z != 0)
            .map(|t| t.amplitude(ket))
            .fold(Complex::default(), |sum, term| sum + term)
    }
    fn centered_terms(&self) -> &[Term<T>] {
        if self
            .terms
            .first()
            .is_some_and(|term| term.x == 0 && term.z == 0)
        {
            &self.terms[1..]
        } else {
            &self.terms
        }
    }
    pub fn apply_centered_into(
        &self,
        basis: &Basis,
        input: &[Complex<T>],
        output: &mut [Complex<T>],
    ) {
        output.fill(Complex::default());
        Self::apply_terms(self.centered_terms(), basis, input, one(), output)
    }
    /// `apply_centered_into` when the ascending nonzero `support` of `input` is already known,
    /// skipping the `O(D)` scan for nonzeros on the sparse scatter path.
    pub fn apply_centered_support_into(
        &self,
        basis: &Basis,
        input: &[Complex<T>],
        support: &[usize],
        output: &mut [Complex<T>],
    ) {
        output.fill(Complex::default());
        let terms = self.centered_terms();
        let rows = output.len();
        let work = rows.saturating_mul(terms.len());
        let scale = one();
        if work >= parallel::PARALLEL_WORK {
            if Self::gathers(rows, terms.len(), support.len()) {
                return Self::gather_terms(terms, basis, input, scale, output);
            }
            let shared = Self::shares_mask(terms);
            let products = if shared { 1 } else { terms.len() };
            if parallel::ordered_scatter(
                &basis.context,
                support.len(),
                || support.to_vec(),
                products,
                output,
                |column, queue| {
                    Self::column_products(
                        terms,
                        shared,
                        basis,
                        input,
                        column,
                        scale,
                        |row, value| queue.push(row, value),
                    )
                },
            ) {
                return;
            }
        }
        Self::scatter_columns(
            terms,
            basis,
            input,
            support.iter().copied(),
            scale,
            output,
            |_| {},
        )
    }
    /// `<psi | (self - identity) | psi>` computed directly on the sparse state `entries` and its
    /// ascending computational `kets`, without `O(D)` allocations or basis-wide lookups.
    pub fn centered_expectation_sparse(
        &self,
        entries: &[(usize, Complex<T>)],
        kets: &[u64],
    ) -> Complex<T> {
        let terms = self.centered_terms();
        let mut on_support = vec![Complex::<T>::default(); entries.len()];
        if Self::shares_mask(terms) {
            if let Some(first) = terms.first() {
                for (&(_, amp_c), &ket_c) in entries.iter().zip(kets) {
                    if amp_c == Complex::default() {
                        continue;
                    }
                    if let Ok(row_pos) = kets.binary_search(&(ket_c ^ first.x)) {
                        let coeff: Complex<T> = terms
                            .iter()
                            .map(|t| t.amplitude(ket_c))
                            .fold(Complex::default(), |sum, term| sum + term);
                        on_support[row_pos] += coeff * amp_c;
                    }
                }
            }
        } else {
            for (&(_, amp_c), &ket_c) in entries.iter().zip(kets) {
                if amp_c == Complex::default() {
                    continue;
                }
                for group in terms.chunk_by(|a, b| a.x == b.x) {
                    if let Ok(row_pos) = kets.binary_search(&(ket_c ^ group[0].x)) {
                        for t in group {
                            on_support[row_pos] += t.amplitude(ket_c) * amp_c;
                        }
                    }
                }
            }
        }
        amplitude::sum_complex_listed(
            entries.last().map_or(0, |&(row, _)| row + 1),
            entries.len(),
            |k| entries[k].0,
            |k| entries[k].1.conj() * on_support[k],
        )
    }
    /// Compute `(self - identity) |psi>` as an ascending, coalesced, nonzero sparse vector
    /// `(row, amplitude)` directly from sparse state `entries` and its computational `kets`, with
    /// zero `O(D)` allocations or tree-map overhead.
    pub fn centered_action_sparse_on_kets(
        &self,
        basis: &Basis,
        entries: &[(usize, Complex<T>)],
        kets: &[u64],
    ) -> Vec<(usize, Complex<T>)> {
        let terms = self.centered_terms();
        if terms.is_empty() || entries.is_empty() {
            return Vec::new();
        }
        let shared = Self::shares_mask(terms);
        let est_groups = if shared {
            1
        } else {
            terms.chunk_by(|a, b| a.x == b.x).count()
        };
        let mut raw = Vec::with_capacity(entries.len().saturating_mul(est_groups.min(64)));
        if shared {
            let x = terms[0].x;
            for (&(_, amp_c), &ket_c) in entries.iter().zip(kets) {
                if amp_c == Complex::default() {
                    continue;
                }
                if let Some(row) = basis.index(ket_c ^ x) {
                    let coeff: Complex<T> = terms
                        .iter()
                        .map(|t| t.amplitude(ket_c))
                        .fold(Complex::default(), |sum, term| sum + term);
                    let val = coeff * amp_c;
                    if val != Complex::default() {
                        raw.push((row, val));
                    }
                }
            }
        } else {
            for (&(col, amp_c), &ket_c) in entries.iter().zip(kets) {
                if amp_c == Complex::default() {
                    continue;
                }
                for group in terms.chunk_by(|a, b| a.x == b.x) {
                    let row = if group[0].x == 0 {
                        Some(col)
                    } else {
                        basis.index(ket_c ^ group[0].x)
                    };
                    if let Some(row) = row {
                        let mut coeff = Complex::<T>::default();
                        for t in group {
                            coeff += t.amplitude(ket_c);
                        }
                        let val = coeff * amp_c;
                        if val != Complex::default() {
                            raw.push((row, val));
                        }
                    }
                }
            }
        }
        raw.sort_unstable_by_key(|&(row, _)| row);
        let mut write = 0usize;
        let mut read = 0usize;
        while read < raw.len() {
            let row = raw[read].0;
            let mut sum = raw[read].1;
            read += 1;
            while read < raw.len() && raw[read].0 == row {
                sum += raw[read].1;
                read += 1;
            }
            if sum != Complex::default() {
                raw[write] = (row, sum);
                write += 1;
            }
        }
        raw.truncate(write);
        raw
    }
    /// `output += scale * (H - identity) input`.
    pub fn add_centered_into(
        &self,
        basis: &Basis,
        input: &[Complex<T>],
        scale: Complex<T>,
        output: &mut [Complex<T>],
    ) {
        Self::apply_terms(self.centered_terms(), basis, input, scale, output)
    }
    /// The single action kernel: adds `scale * (terms input)` into a row of the operator's own
    /// precision.
    ///
    /// A small action, or one on a sparse input (fewer than one row in eight
    /// nonzero, as near the reference determinant), scatters each nonzero
    /// column; a large sparse one splits that scatter over the context's
    /// workers with every row's additions in the serial order
    /// ([`Self::ordered_scatter_terms`], the same bits on any worker count).
    /// A large action on a dense input gathers across the context's workers
    /// ([`Self::gather_terms`]). The choice between the scatter's bits and the
    /// gather's depends on the data, never on the thread count. (A cost rule that
    /// gathered whenever eight workers would beat the scatter measured slower,
    /// 2026-11-10: a 30-iteration H2O ADAPT growth took 125.8 s on 8 threads
    /// and 329.3 s on 1, against 115.1 s and 162.0 s with this rule.)
    fn apply_terms(
        terms: &[Term<T>],
        basis: &Basis,
        input: &[Complex<T>],
        scale: Complex<T>,
        output: &mut [Complex<T>],
    ) {
        let rows = output.len();
        let work = rows.saturating_mul(terms.len());
        if work >= parallel::PARALLEL_WORK {
            let nonzero = input.iter().filter(|a| **a != Complex::default()).count();
            if Self::gathers(rows, terms.len(), nonzero) {
                return Self::gather_terms(terms, basis, input, scale, output);
            }
            if Self::ordered_scatter_terms(terms, basis, input, nonzero, scale, output) {
                return;
            }
        }
        Self::scatter_terms(terms, basis, input, scale, output)
    }
    /// Whether an action of `terms` strings on `rows` rows with `nonzero` nonzero input amplitudes
    /// is a gather ([`Self::gather_terms`]) rather than a scatter ([`Self::scatter_terms`]): the
    /// one rule [`Self::apply_terms`] and [`Self::apply_support_into`] share. A gather sums each
    /// row in another order than a scatter, so the two are not bit-equal and the rule must not
    /// differ between the dense action and its support-restricted twin.
    fn gathers(rows: usize, terms: usize, nonzero: usize) -> bool {
        rows.saturating_mul(terms) >= parallel::PARALLEL_WORK && nonzero.saturating_mul(8) >= rows
    }
    /// `self input` into `output` by scattering only the columns of `support` (the ascending
    /// indices of every nonzero amplitude of `input`), and the rows written, ascending and
    /// without repeats, in `touched`. `output` must be all `+0` on entry: after the call every row
    /// off `touched` is still `+0`, and every row on it holds exactly the bits of
    /// [`Self::apply_into`] (the same scatter, over the same nonzero columns in the same order, so
    /// each row accumulates the same terms in the same order; the columns it skips are exactly the
    /// zero amplitudes the dense scatter skips).
    ///
    /// Returns `false`, touching nothing, when the restriction would not be the dense route or
    /// would not be small: the dense action gathers for this input ([`Self::gathers`]), or the
    /// rows it could write (`support x flip masks`) reach an eighth of the basis. The caller then
    /// runs [`Self::apply_into`]. The answer depends on the data alone, never on a thread count.
    pub fn apply_support_into(
        &self,
        basis: &Basis,
        input: &[Complex<T>],
        support: &[usize],
        output: &mut [Complex<T>],
        touched: &mut Vec<usize>,
    ) -> bool {
        let rows = output.len();
        let masks = self.terms.chunk_by(|a, b| a.x == b.x).count();
        if Self::gathers(rows, self.terms.len(), support.len())
            || support.len().saturating_mul(masks.max(1)).saturating_mul(8) >= rows
        {
            return false;
        }
        touched.clear();
        Self::scatter_columns(
            &self.terms,
            basis,
            input,
            support.iter().copied(),
            one(),
            output,
            |row| touched.push(row),
        );
        touched.sort_unstable();
        touched.dedup();
        true
    }
    /// The common flip mask of every string, when there is one (an excitation generator: its
    /// strings all flip the same modes).
    pub fn single_mask(&self) -> Option<u64> {
        let first = self.terms.first()?.x;
        (first != 0 && self.terms.iter().all(|t| t.x == first)).then_some(first)
    }
    /// Each string's `(z, coefficient * i^|x & z|)`: `Term::amplitude(ket)` is that value times
    /// the parity sign of `ket & z`, so a sum over strings formed from these is bit-identical to
    /// one formed from `amplitude`, without recomputing the phase for every row.
    fn phased(&self) -> Vec<(u64, Complex<T>)> {
        self.terms
            .iter()
            .map(|t| (t.z, t.coefficient * phase((t.x & t.z).count_ones() as i32)))
            .collect()
    }
    /// `sum_t amplitude_t(ket)` from [`Self::phased`].
    fn summed(phased: &[(u64, Complex<T>)], ket: u64) -> Complex<T> {
        phased
            .iter()
            .map(|&(z, c)| {
                c * if (ket & z).count_ones() % 2 == 0 {
                    T::ONE
                } else {
                    -T::ONE
                }
            })
            .fold(Complex::default(), |sum, term| sum + term)
    }
    /// The basis state of row `i`.
    pub fn ket(basis: &Basis, i: usize) -> u64 {
        if basis.full_register {
            i as u64
        } else {
            basis.indices.as_slice()[i]
        }
    }
    /// The new value of row `r` (basis state `ket_r`) after the rotation of [`Self::rotate_pairs`],
    /// from the old values at `r` and at its partner `ket_r ^ x`: the one formula every rotation
    /// kernel (in place, gathered, fused with the adjoint overlap) shares, so all of them give the
    /// same bits. `to_r` and `to_c` are [`Self::summed`] at the partner's and at this row's state.
    #[inline]
    fn rotated(
        to_r: Complex<T>,
        to_c: Complex<T>,
        linear: T,
        quadratic: T,
        old_r: Complex<T>,
        old_c: Complex<T>,
    ) -> Complex<T> {
        let one = one::<T>();
        let zero = Complex::<T>::default();
        let first = |coefficient: Complex<T>, source: Complex<T>| {
            if source == zero {
                zero
            } else {
                zero + coefficient * (one * source)
            }
        };
        let second = |coefficient: Complex<T>, source: Complex<T>| {
            if source == zero {
                zero
            } else {
                zero + coefficient * (one * source)
            }
        };
        // G sends column c to row r with its strings at ket_c, and r to c at ket_r.
        let (first_r, first_c) = (first(to_r, old_c), first(to_c, old_r));
        old_r + (first_r * linear + second(to_r, first_c) * quadratic)
    }
    /// `row += linear G row + quadratic G (G row)` for a generator whose strings share the flip
    /// mask `x` ([`Self::single_mask`]): `G` maps each basis state to at most one partner, so the
    /// new value of a row depends on the old values of that row and its partner `c = r ^ x` alone.
    /// Every value is formed as the two separate actions and the update form it (the same
    /// products, zero skips and roundings into the stored precision), so the row is bit-identical
    /// to them. A large row is gathered into `scratch` in row blocks across the context's threads
    /// and copied back; a small one is updated pair by pair in place. Both give the same bits.
    pub fn rotate_pairs(
        &self,
        basis: &Basis,
        x: u64,
        linear: T,
        quadratic: T,
        row: &mut [Complex<T>],
        scratch: &mut [Complex<T>],
    ) {
        let phased = self.phased();
        // A float32 register of enough amplitudes is rotated whole on the device.
        if basis.full_register
            && T::rotate_on_device(&basis.context, x, &phased, linear, quadratic, row)
        {
            return;
        }
        // The new value at `r` from the old values at `r` and its partner `c`.
        let updated = |ket_r: u64, old_r: Complex<T>, old_c: Complex<T>| {
            let (to_r, to_c) = (
                Self::summed(&phased, ket_r ^ x),
                Self::summed(&phased, ket_r),
            );
            Self::rotated(to_r, to_c, linear, quadratic, old_r, old_c)
        };
        let rows = row.len();
        let work = rows.saturating_mul(self.terms.len()).saturating_mul(2);
        let threads = parallel::threads_for(&basis.context, work, rows);
        if threads > 1 && scratch.len() >= rows {
            self.rotate_gather(basis, x, linear, quadratic, row, &mut scratch[..rows]);
            row.copy_from_slice(&scratch[..rows]);
            return;
        }
        for r in 0..rows {
            let ket_r = Self::ket(basis, r);
            let Some(c) = basis.index(ket_r ^ x) else {
                continue;
            };
            if c < r {
                continue;
            }
            let (old_r, old_c) = (row[r], row[c]);
            row[r] = updated(ket_r, old_r, old_c);
            row[c] = updated(ket_r ^ x, old_c, old_r);
        }
    }
    /// Sparse-support counterpart to [`Self::rotate_pairs`]: updates only the pairs `(r, c)`
    /// reachable from `support` (the ascending indices of every nonzero amplitude of `row`, with
    /// every index outside `support` equal to `+0`). Returns the updated sorted nonzero support.
    pub fn rotate_pairs_support(
        &self,
        basis: &Basis,
        x: u64,
        linear: T,
        quadratic: T,
        row: &mut [Complex<T>],
        support: &[usize],
    ) -> Vec<usize> {
        let phased = self.phased();
        let updated = |ket_r: u64, old_r: Complex<T>, old_c: Complex<T>| {
            let (to_r, to_c) = (
                Self::summed(&phased, ket_r ^ x),
                Self::summed(&phased, ket_r),
            );
            Self::rotated(to_r, to_c, linear, quadratic, old_r, old_c)
        };
        let mut added = Vec::new();
        for &r in support {
            let ket_r = Self::ket(basis, r);
            let Some(c) = basis.index(ket_r ^ x) else {
                continue;
            };
            let old_c = row[c];
            if c < r && old_c != Complex::default() {
                continue;
            }
            let old_r = row[r];
            row[r] = updated(ket_r, old_r, old_c);
            row[c] = updated(ket_r ^ x, old_c, old_r);
            if old_c == Complex::default() && row[c] != Complex::default() {
                added.push(c);
            }
        }
        let mut next: Vec<usize> = support
            .iter()
            .copied()
            .filter(|&r| row[r] != Complex::default())
            .collect();
        if !added.is_empty() {
            next.extend(added);
            next.sort_unstable();
        }
        next
    }
    /// Evaluate `f` with the precomputed [`Self::phased`] terms using stack storage when small.
    #[inline]
    fn with_phased<R>(&self, f: impl FnOnce(&[(u64, Complex<T>)]) -> R) -> R {
        if self.terms.len() <= 16 {
            let mut buf = [(0u64, Complex::<T>::default()); 16];
            for (dst, t) in buf.iter_mut().zip(&self.terms) {
                *dst = (t.z, t.coefficient * phase((t.x & t.z).count_ones() as i32));
            }
            f(&buf[..self.terms.len()])
        } else {
            let heap = self.phased();
            f(&heap)
        }
    }
    /// Apply `self` to a sparse `(row, amplitude)` state vector, writing sorted nonzero
    /// `(row, amplitude)` entries into `out` (reusing its allocation).
    pub fn apply_sparse_state_into(
        &self,
        basis: &Basis,
        state: &[(usize, Complex<T>)],
        out: &mut Vec<(usize, Complex<T>)>,
    ) {
        out.clear();
        if let Some(x) = self.single_mask() {
            self.with_phased(|phased| {
                out.reserve(state.len());
                for &(col, amp) in state {
                    if amp == Complex::default() {
                        continue;
                    }
                    let ket = Self::ket(basis, col);
                    if let Some(row) = basis.index(ket ^ x) {
                        let val = Self::summed(phased, ket) * amp;
                        if val != Complex::default() {
                            out.push((row, val));
                        }
                    }
                }
                out.sort_unstable_by_key(|&(row, _)| row);
            });
            return;
        }
        let mut map = BTreeMap::<usize, Complex<T>>::new();
        for &(col, amp) in state {
            if amp == Complex::default() {
                continue;
            }
            let ket = Self::ket(basis, col);
            for term in &self.terms {
                if let Some(row) = basis.index(ket ^ term.x) {
                    *map.entry(row).or_default() += term.amplitude(ket) * amp;
                }
            }
        }
        out.extend(
            map.into_iter()
                .filter(|&(_, val)| val != Complex::default()),
        );
    }
    /// Apply the single-mask rotation `1 + linear G + quadratic G^2` to a sorted sparse
    /// `(row, amplitude)` state vector, writing sorted nonzero entries into `out` (reusing its allocation).
    pub fn rotate_sparse_state_into(
        &self,
        basis: &Basis,
        x: u64,
        linear: T,
        quadratic: T,
        state: &[(usize, Complex<T>)],
        out: &mut Vec<(usize, Complex<T>)>,
    ) {
        out.clear();
        out.reserve(state.len().saturating_mul(2));
        self.with_phased(|phased| {
            for &(r, old_r) in state {
                let ket_r = Self::ket(basis, r);
                let Some(c) = basis.index(ket_r ^ x) else {
                    if old_r != Complex::default() {
                        out.push((r, old_r));
                    }
                    continue;
                };
                let old_c = match state.binary_search_by_key(&c, |&(idx, _)| idx) {
                    Ok(_j) if c < r => continue,
                    Ok(j) => state[j].1,
                    Err(_) => Complex::default(),
                };
                let (to_r, to_c) = (Self::summed(phased, ket_r ^ x), Self::summed(phased, ket_r));
                let new_r = Self::rotated(to_r, to_c, linear, quadratic, old_r, old_c);
                let new_c = Self::rotated(to_c, to_r, linear, quadratic, old_c, old_r);
                if new_r != Complex::default() {
                    out.push((r, new_r));
                }
                if new_c != Complex::default() {
                    out.push((c, new_c));
                }
            }
            out.sort_unstable_by_key(|&(row, _)| row);
        });
    }
    /// Whether the lockstep kernels ([`Self::rotate_gather`], [`Self::adjoint_step`]) run on this
    /// problem: a large action (the same threshold as the threaded overlap, whose block sums
    /// they reproduce) with more than one worker. Otherwise the in-place kernels run; the two
    /// families give the same bits.
    pub fn lockstep(&self, basis: &Basis) -> bool {
        let rows = basis.len();
        let work = rows.saturating_mul(self.terms.len());
        work >= parallel::PARALLEL_WORK
            && parallel::threads_for(&basis.context, work, rows.div_ceil(OVERLAP_BLOCK)) > 1
    }
    /// The rotation of [`Self::rotate_pairs`] gathered from `source` into `out` in row blocks
    /// across the context's threads: the caller swaps the two buffers instead of copying back.
    pub fn rotate_gather(
        &self,
        basis: &Basis,
        x: u64,
        linear: T,
        quadratic: T,
        source: &[Complex<T>],
        out: &mut [Complex<T>],
    ) {
        let phased = self.phased();
        let rows = source.len();
        let work = rows.saturating_mul(self.terms.len()).saturating_mul(2);
        parallel_rows(
            &basis.context,
            rows,
            work,
            &mut out[..rows],
            |start, block| {
                for (offset, value) in block.iter_mut().enumerate() {
                    let r = start + offset;
                    let ket_r = Self::ket(basis, r);
                    *value = match basis.index(ket_r ^ x) {
                        Some(c) => {
                            let (to_r, to_c) = (
                                Self::summed(&phased, ket_r ^ x),
                                Self::summed(&phased, ket_r),
                            );
                            Self::rotated(to_r, to_c, linear, quadratic, source[r], source[c])
                        }
                        None => source[r],
                    };
                }
            },
        );
    }
    /// One step of the adjoint sweep in one pass over the rows: `sum_r conj(lambda_r) (G psi)_r`
    /// ([`Self::overlap_single`], the same fixed blocks) and both rows rotated by
    /// [`Self::rotate_pairs`]' rule into `psi_out` and `lambda_out`. Each row's values come from
    /// the old rows alone, and each partner pair's strings are summed once for the three results.
    /// One parallel region replaces the overlap's and the two rotations'.
    pub fn adjoint_step(
        &self,
        basis: &Basis,
        x: u64,
        (linear, quadratic): (T, T),
        (psi, lambda): (&[Complex<T>], &[Complex<T>]),
        (psi_out, lambda_out): (&mut [Complex<T>], &mut [Complex<T>]),
    ) -> Complex<T> {
        let one = one::<T>();
        let phased = self.phased();
        let rows = psi.len();
        let mut partial = vec![Complex::<T>::default(); rows.div_ceil(OVERLAP_BLOCK)];
        parallel::parallel_row_pairs(
            &basis.context,
            OVERLAP_BLOCK,
            &mut psi_out[..rows],
            &mut lambda_out[..rows],
            &mut partial,
            |first, psi_block, lambda_block, sum| {
                for (offset, (p, l)) in psi_block
                    .iter_mut()
                    .zip(lambda_block.iter_mut())
                    .enumerate()
                {
                    let r = first + offset;
                    let ket_r = Self::ket(basis, r);
                    let Some(c) = basis.index(ket_r ^ x) else {
                        (*p, *l) = (psi[r], lambda[r]);
                        continue;
                    };
                    let (to_r, to_c) = (
                        Self::summed(&phased, ket_r ^ x),
                        Self::summed(&phased, ket_r),
                    );
                    if psi[c] != Complex::default() {
                        *sum +=
                            lambda[r].conj() * (Complex::<T>::default() + to_r * (one * psi[c]));
                    }
                    *p = Self::rotated(to_r, to_c, linear, quadratic, psi[r], psi[c]);
                    *l = Self::rotated(to_r, to_c, linear, quadratic, lambda[r], lambda[c]);
                }
            },
        );
        partial
            .into_iter()
            .fold(Complex::default(), |sum, block| sum + block)
    }
    /// The term of row `r` (basis state `ket_r`) of `sum_r conj(bra_r) (G ket)_r` for a
    /// single-mask generator, from the bra amplitude of the row and the ket amplitude `source` of
    /// its partner `ket_r ^ x`: the one formula every overlap kernel shares. A zero `source`
    /// contributes nothing.
    #[inline]
    fn overlap_term(
        phased: &[(u64, Complex<T>)],
        ket_r: u64,
        x: u64,
        bra: Complex<T>,
        source: Complex<T>,
    ) -> Option<Complex<T>> {
        if source == Complex::default() {
            return None;
        }
        let to_r = Self::summed(phased, ket_r ^ x);
        Some(bra.conj() * (Complex::<T>::default() + to_r * (one::<T>() * source)))
    }
    /// `sum_r conj(bra_r) (G ket)_r` for a single-mask generator: the action and the overlap in
    /// one pass, without the action's row. A small one folds in row order, equal to forming the
    /// row and folding the overlap; a large one sums fixed blocks of [`OVERLAP_BLOCK`] rows across
    /// the context's threads and adds the block sums in order, so its bits do not depend on the
    /// thread count either.
    pub fn overlap_single(
        &self,
        basis: &Basis,
        x: u64,
        bra: &[Complex<T>],
        ket: &[Complex<T>],
    ) -> Complex<T> {
        let phased = self.phased();
        // A float32 register of enough amplitudes is reduced on the device.
        if basis.full_register {
            if let Some(sum) = T::overlap_on_device(&basis.context, x, &phased, bra, ket) {
                return sum;
            }
        }
        let term = |r: usize, b: &Complex<T>| {
            let ket_r = Self::ket(basis, r);
            let c = basis.index(ket_r ^ x)?;
            Self::overlap_term(&phased, ket_r, x, *b, ket[c])
        };
        let rows = bra.len();
        let work = rows.saturating_mul(self.terms.len());
        if !self.blocked_overlap(rows) {
            let mut sum = Complex::<T>::default();
            for (r, b) in bra.iter().enumerate() {
                if let Some(value) = term(r, b) {
                    sum += value;
                }
            }
            return sum;
        }
        let blocks = rows.div_ceil(OVERLAP_BLOCK);
        let mut partial = vec![Complex::<T>::default(); blocks];
        let threads = parallel::threads_for(&basis.context, work, blocks);
        let mut lanes = vec![(); threads];
        parallel::parallel_tasks(
            &basis.context,
            &mut partial,
            &mut lanes,
            |first, sums, _| {
                for (k, sum) in sums.iter_mut().enumerate() {
                    let start = (first + k) * OVERLAP_BLOCK;
                    let end = (start + OVERLAP_BLOCK).min(rows);
                    for r in start..end {
                        if let Some(value) = term(r, &bra[r]) {
                            *sum += value;
                        }
                    }
                }
            },
        );
        partial
            .into_iter()
            .fold(Complex::default(), |sum, block| sum + block)
    }
    /// Scatter every nonzero column through the strings, on one thread.
    fn scatter_terms(
        terms: &[Term<T>],
        basis: &Basis,
        input: &[Complex<T>],
        scale: Complex<T>,
        output: &mut [Complex<T>],
    ) {
        Self::scatter_columns(terms, basis, input, 0..input.len(), scale, output, |_| {})
    }
    /// The scatter of [`Self::scatter_terms`] over the listed `columns` (ascending), calling
    /// `written(row)` for every output row it adds to. A zero amplitude contributes nothing and
    /// is skipped, so the columns may list zeros; listing every nonzero column in ascending order
    /// gives the full scatter, bit for bit, whatever else it lists.
    fn scatter_columns(
        terms: &[Term<T>],
        basis: &Basis,
        input: &[Complex<T>],
        columns: impl Iterator<Item = usize>,
        scale: Complex<T>,
        output: &mut [Complex<T>],
        mut written: impl FnMut(usize),
    ) {
        let shared = Self::shares_mask(terms);
        for column in columns {
            Self::column_products(terms, shared, basis, input, column, scale, |row, value| {
                output[row] += value;
                written(row);
            });
        }
    }
    /// Whether every string has the first one's flip mask (an excitation generator).
    fn shares_mask(terms: &[Term<T>]) -> bool {
        terms
            .first()
            .is_some_and(|first| terms.iter().all(|term| term.x == first.x))
    }
    /// What one input column adds to the output, `add(row, value)` per product in the scatter's
    /// order: the one body of the serial scatter ([`Self::scatter_columns`]) and of its
    /// split over workers ([`Self::ordered_scatter_terms`]), so both form the same values. A zero
    /// amplitude adds nothing.
    #[inline]
    fn column_products(
        terms: &[Term<T>],
        shared: bool,
        basis: &Basis,
        input: &[Complex<T>],
        column: usize,
        scale: Complex<T>,
        mut add: impl FnMut(usize, Complex<T>),
    ) {
        if input[column] == Complex::default() {
            return;
        }
        if basis.full_register {
            return Self::register_column(terms, shared, column as u64, input[column], scale, add);
        }
        if shared {
            // Excitation strings share their flip mask. Sum their exact
            // Pauli coefficient before multiplying a state amplitude:
            // forbidden occupations cancel without roundoff leakage.
            let ket = basis.indices.as_slice()[column];
            if let Some(row) = basis.index(ket ^ terms[0].x) {
                let coefficient: Complex<T> = terms
                    .iter()
                    .map(|term| term.amplitude(ket))
                    .fold(Complex::default(), |sum, term| sum + term);
                add(row, coefficient * (scale * input[column]));
            }
            return;
        }
        let weighted = scale * input[column];
        let ket = basis.indices.as_slice()[column];
        for t in terms {
            if let Some(row) = basis.index(ket ^ t.x) {
                add(row, t.amplitude(ket) * weighted);
            }
        }
    }
    /// [`Self::column_products`] of a whole register, where a column is its own basis state: what
    /// the nonzero amplitude `amplitude` of column `ket` adds to the output, `add(row, value)` per
    /// product. The one body of the register's scatter, whether the register is one array or a
    /// slice of it ([`Self::apply_slice`]).
    #[inline]
    fn register_column(
        terms: &[Term<T>],
        shared: bool,
        ket: u64,
        amplitude: Complex<T>,
        scale: Complex<T>,
        mut add: impl FnMut(usize, Complex<T>),
    ) {
        if shared {
            let coefficient: Complex<T> = terms
                .iter()
                .map(|term| term.amplitude(ket))
                .fold(Complex::default(), |sum, term| sum + term);
            add(
                (ket ^ terms[0].x) as usize,
                coefficient * (scale * amplitude),
            );
            return;
        }
        let weighted = scale * amplitude;
        for term in terms {
            add((ket ^ term.x) as usize, term.amplitude(ket) * weighted);
        }
    }
    /// The serial scatter of a large action on a sparse input, split over the context's workers
    /// with each output row adding the scatter's values in the scatter's order
    /// ([`parallel::ordered_scatter`]): bit-identical to [`Self::scatter_terms`] on any worker
    /// count. Returns `false` when it runs on one worker (the caller scatters).
    fn ordered_scatter_terms(
        terms: &[Term<T>],
        basis: &Basis,
        input: &[Complex<T>],
        nonzero: usize,
        scale: Complex<T>,
        output: &mut [Complex<T>],
    ) -> bool {
        let columns = || {
            (0..input.len())
                .filter(|&c| input[c] != Complex::default())
                .collect()
        };
        let shared = Self::shares_mask(terms);
        let products = if shared { 1 } else { terms.len() };
        let ctx = &basis.context;
        parallel::ordered_scatter(ctx, nonzero, columns, products, output, |column, queue| {
            Self::column_products(terms, shared, basis, input, column, scale, |row, value| {
                queue.push(row, value)
            })
        })
    }
    /// Each flip mask's strings as `(z, coefficient * i^|x & z|)`, in `(x, z)` order, formed once
    /// per action: the groups a gather sums over.
    fn mask_groups(terms: &[Term<T>]) -> Vec<(u64, Vec<(u64, Complex<T>)>)> {
        terms
            .chunk_by(|a, b| a.x == b.x)
            .map(|group| {
                let phased = group
                    .iter()
                    .map(|t| (t.z, t.coefficient * phase((t.x & t.z).count_ones() as i32)))
                    .collect();
                (group[0].x, phased)
            })
            .collect()
    }
    /// What a source amplitude adds to a gathered row: the mask's exact coefficient at the source
    /// state `source` times the amplitude, nothing for a zero one. The one term of every gather.
    #[inline]
    fn gathered(
        phased: &[(u64, Complex<T>)],
        source: u64,
        amplitude: Complex<T>,
    ) -> Option<Complex<T>> {
        (amplitude != Complex::default()).then(|| Self::summed(phased, source) * amplitude)
    }
    /// Gather: each output row reads, for every flip mask `x`, the one source
    /// amplitude at `ket ^ x`, with the exact sum of that mask's Pauli
    /// coefficients (forbidden occupations cancel without roundoff leakage).
    /// The terms are stored in `(x, z)` order, so a mask's strings are
    /// contiguous. Rows are independent, so the rows split into contiguous
    /// blocks across the context's threads, and every row's arithmetic is the
    /// same whatever the thread count.
    fn gather_terms(
        terms: &[Term<T>],
        basis: &Basis,
        input: &[Complex<T>],
        scale: Complex<T>,
        output: &mut [Complex<T>],
    ) {
        let groups = Self::mask_groups(terms);
        let rows = output.len();
        let block = |start: usize, out: &mut [Complex<T>]| {
            for (offset, value) in out.iter_mut().enumerate() {
                let ket = if basis.full_register {
                    (start + offset) as u64
                } else {
                    basis.indices.as_slice()[start + offset]
                };
                let mut sum = Complex::<T>::default();
                for (x, phased) in &groups {
                    let source = ket ^ x;
                    let Some(column) = basis.index(source) else {
                        continue;
                    };
                    if let Some(term) = Self::gathered(phased, source, input[column]) {
                        sum += term;
                    }
                }
                *value += scale * sum;
            }
        };
        parallel_rows(
            &basis.context,
            rows,
            rows.saturating_mul(terms.len()),
            output,
            block,
        );
    }
    /// `finish(k, H inputs[k])` for every input (`centered`: without the identity term), in
    /// order. The applications are independent, so they spread over the context's workers, each
    /// application running serially on one worker into that worker's row, which `finish` may
    /// modify. Every result is the one [`Self::apply_into`] gives on its own, on any thread count:
    /// this is the route for many Hamiltonian actions on sparse states, whose single action is a
    /// serial scatter that no row split can reproduce bit for bit.
    pub fn apply_each<R: Send>(
        &self,
        basis: &Basis,
        inputs: &[&[Complex<T>]],
        centered: bool,
        finish: impl Fn(usize, &mut [Complex<T>]) -> R + Sync,
    ) -> Result<Vec<R>> {
        if self.n != basis.n || inputs.iter().any(|input| input.len() != basis.len()) {
            return Err(invalid("states must match the operator basis"));
        }
        let rows = basis.len();
        let work = inputs
            .len()
            .saturating_mul(rows)
            .saturating_mul(self.terms.len());
        parallel::parallel_each(&basis.context, inputs.len(), rows, work, |k, out| {
            if centered {
                self.apply_centered_into(basis, inputs[k], out);
            } else {
                self.apply_into(basis, inputs[k], out);
            }
            finish(k, out)
        })
    }
    pub fn apply(
        &self,
        ctx: &Context,
        basis: &Basis,
        input: &[Complex<T>],
    ) -> Result<Buffer<Complex<T>>> {
        if self.n != basis.n
            || input.len() != basis.len()
            || input
                .iter()
                .any(|c| !c.re.is_finite_value() || !c.im.is_finite_value())
        {
            return Err(invalid("state must be finite and match the operator basis"));
        }
        let mut out = ctx.allocate(basis.len())?;
        self.apply_into(basis, input, out.as_mut_slice());
        Ok(out)
    }
    /// The matrix on `basis` in compressed-row storage: `(row offsets, column indices, values)`
    /// with the columns of each row ascending and the cancelled entries dropped. Strings that
    /// share a flip mask `x` send column `c` to the one row `c ^ x`, so each mask contributes at
    /// most one entry per row and no two masks reach the same entry: nothing is summed twice and
    /// the storage is the result plus one row of scratch.
    pub fn csr(&self, ctx: &Context, basis: &Basis) -> Result<Csr<T>> {
        if self.n != basis.n {
            return Err(invalid("operator basis mismatch"));
        }
        let d = basis.len();
        let _scratch = ctx.reserve(product(&[self.terms.len(), 128])?)?;
        let mut flips = BTreeMap::<u64, Vec<(u64, Complex<T>)>>::new();
        for t in &self.terms {
            flips.entry(t.x).or_default().push((t.z, t.amplitude(0)));
        }
        let mut capacity = 0usize;
        for &ket in basis.indices.as_slice() {
            for &flip in flips.keys() {
                if basis.index(ket ^ flip).is_some() {
                    capacity = capacity.checked_add(1).ok_or(Error::Overflow)?;
                }
            }
        }
        let mut offsets = ctx.allocate(d.checked_add(1).ok_or(Error::Overflow)?)?;
        let mut columns = ctx.allocate(capacity)?;
        let mut values = ctx.allocate(capacity)?;
        let mut row_entries: Vec<(usize, Complex<T>)> = Vec::with_capacity(flips.len());
        let mut cursor = 0;
        for (row, &ket) in basis.indices.as_slice().iter().enumerate() {
            row_entries.clear();
            for (&flip, group) in &flips {
                let source = ket ^ flip;
                if let Some(column) = basis.index(source) {
                    let value: Complex<T> = group
                        .iter()
                        .map(|&(z, coefficient)| {
                            if (z & source).count_ones() % 2 == 0 {
                                coefficient
                            } else {
                                -coefficient
                            }
                        })
                        .fold(Complex::default(), |sum, term| sum + term);
                    if abs(value) > T::CANCELLED {
                        row_entries.push((column, value));
                    }
                }
            }
            row_entries.sort_unstable_by_key(|&(column, _)| column);
            for &(column, value) in &row_entries {
                columns.as_mut_slice()[cursor] = column;
                values.as_mut_slice()[cursor] = value;
                cursor += 1;
            }
            offsets.as_mut_slice()[row + 1] = cursor;
        }
        Ok(Csr {
            offsets,
            columns,
            values,
            nnz: cursor,
        })
    }
    pub fn dense(&self, ctx: &Context, basis: &Basis) -> Result<Buffer<Complex<T>>> {
        if self.n != basis.n {
            return Err(invalid("operator register mismatch"));
        }
        let d = basis.len();
        let mut out = ctx.allocate(product(&[d, d])?)?;
        for (col, &ket) in basis.indices.as_slice().iter().enumerate() {
            for t in &self.terms {
                if let Some(row) = basis.index(ket ^ t.x) {
                    out.as_mut_slice()[row * d + col] += t.amplitude(ket);
                }
            }
        }
        Ok(out)
    }
}

/// A matrix in compressed-row storage; the buffers can be longer than `nnz` entries.
pub struct Csr<T: Scalar = f64> {
    pub offsets: Buffer<usize>,
    pub columns: Buffer<usize>,
    pub values: Buffer<Complex<T>>,
    pub nnz: usize,
}

/// Certify A³ = -omega² A in the complete Pauli algebra before using the
/// exact excitation-rotation polynomial. Other generators keep the general
/// exponential action; no spectral assumption is made from a pool's name.
fn rotation_frequency<T: Scalar>(ctx: &Context, terms: &[Term<T>]) -> Option<T> {
    if terms.is_empty() || terms.len() > 16 || terms.iter().any(|t| t.coefficient.re != T::ZERO) {
        return None;
    }
    let _memory = ctx.reserve(terms.len().pow(3) * 128).ok()?;
    let multiply = |a: &Term<T>, b: &Term<T>| {
        let paired = a.times(b);
        ((paired.x, paired.z), paired.coefficient)
    };
    let mut square = BTreeMap::<(u64, u64), Complex<T>>::new();
    for a in terms {
        for b in terms {
            let (key, value) = multiply(a, b);
            *square.entry(key).or_default() += value;
        }
    }
    let norm = terms
        .iter()
        .map(|t| t.coefficient.norm_sqr())
        .fold(-T::ZERO, |sum, term| sum + term);
    let frequency_squared = square
        .values()
        .map(|c| c.norm_sqr())
        .fold(-T::ZERO, |sum, term| sum + term)
        / norm;
    if !frequency_squared.is_finite_value() || frequency_squared <= T::ZERO {
        return None;
    }
    let mut residual: BTreeMap<_, _> = terms
        .iter()
        .map(|t| ((t.x, t.z), t.coefficient * frequency_squared))
        .collect();
    for ((x, z), coefficient) in square {
        let a = Term { x, z, coefficient };
        for b in terms {
            let (key, value) = multiply(&a, b);
            *residual.entry(key).or_default() += value;
        }
    }
    let error = residual
        .values()
        .map(|c| c.norm_sqr())
        .fold(-T::ZERO, |sum, term| sum + term)
        .root();
    (error <= T::ROTATION_CERTIFICATE * frequency_squared * norm.root())
        .then(|| frequency_squared.root())
}

mod basis;
mod encoding;
pub use basis::{choose, excitation_pool, excitation_pool_filtered, Basis, Generator};
pub use encoding::{Encoding, Monomials, ProductWorkspace};
