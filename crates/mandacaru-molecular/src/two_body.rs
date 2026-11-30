//! The two-body tensor `<pq|rs>` of a molecular model: one storage type and one accessor.
//!
//! Orbitals `p, q, r, s` are the physicist's order of `<pq|rs> = (pr|qs)`: electron 1 carries
//! `p` and `r`, electron 2 carries `q` and `s`. A tensor of real orbitals has the eight-fold
//! permutation symmetry
//!
//! ```text
//! (pr|qs) = (rp|qs) = (pr|sq) = (rp|sq) = (qs|pr) = (sq|pr) = (qs|rp) = (sq|rp),
//! ```
//!
//! so [`TwoBody::Packed`] keeps one real number per orbit: `N (N + 1) / 2` of them over the
//! `N = n (n + 1) / 2` pairs, at the index `pair(pair(p, r), pair(q, s))` of
//! [`crate::integrals::pair`] (the layout of the packed atomic table, [`crate::integrals::Eri`]).
//! A complex orbital set (a Bloch model) has only `(pr|qs) = (rp|sq)*`, and a spinor model
//! has no permutation symmetry among its spin blocks, so both stay [`TwoBody::Dense`], every
//! element row-major. Which form a model holds is decided where the tensor is built
//! ([`crate::transform::two_electron`]), from the orbitals, never from the values. Every reader goes
//! through [`TwoBody::get`] (one element), [`TwoBody::select`] (a sub-tensor) or
//! [`TwoBody::dense`] (a reader that needs a slice: it expands a packed tensor under a `Context`
//! reservation, and the expansion is never cached).
//!
//! The packed element of an orbit is the value the dense transform computes at the orbit's
//! representative `(p >= r, q >= s, pair(p, r) >= pair(q, s))`, bit for bit; a dense transform's
//! other positions of the orbit differ from it by the round-off asymmetry of that transform.
use super::integrals::{packed_len, pair};
use super::invalid;
use mandacaru_math::C64;
use mandacaru_math::{product, Buffer, Context, Result};
use std::ops::Deref;

/// The two-body tensor of a model over `n` orbitals (`n` spin orbitals for a spinor model).
#[derive(Debug)]
pub enum TwoBody {
    /// Every element `(p, q, r, s)` at `((p n + q) n + r) n + s`: a complex or spinor tensor, or
    /// the empty tensor of a factorized model (`n = 0`).
    Dense { n: usize, values: Buffer<C64> },
    /// One real number per orbit of the eight-fold symmetry of a real tensor.
    Packed { n: usize, values: Buffer<f64> },
}

/// A slice of the dense tensor: borrowed when the tensor is dense, an owned expansion when it
/// was packed.
pub enum DenseView<'a> {
    Borrowed(&'a [C64]),
    Owned(Buffer<C64>),
}

impl Deref for DenseView<'_> {
    type Target = [C64];
    fn deref(&self) -> &[C64] {
        match self {
            Self::Borrowed(values) => values,
            Self::Owned(values) => values.as_slice(),
        }
    }
}

/// Calls `visit(p, q, r, s)` once per orbit of the eight-fold symmetry, in storage order: the
/// representatives `p >= r`, `q >= s`, `pair(p, r) >= pair(q, s)`.
fn representatives(n: usize, mut visit: impl FnMut(usize, usize, usize, usize)) {
    for p in 0..n {
        for r in 0..=p {
            for q in 0..=p {
                let last = if q == p { r } else { q };
                for s in 0..=last {
                    visit(p, q, r, s);
                }
            }
        }
    }
}

/// A packed tensor under construction: [`PackedBuilder::add`] may be called any number of times
/// (a sum over Cholesky vectors), and [`PackedBuilder::finish`] makes the tensor.
pub struct PackedBuilder {
    n: usize,
    values: Buffer<f64>,
}

impl PackedBuilder {
    /// Zeros over `n` orbitals, reserved from `ctx`.
    pub fn new(ctx: &Context, n: usize) -> Result<Self> {
        Ok(Self {
            n,
            values: ctx.allocate(TwoBody::packed_len(n)?)?,
        })
    }
    /// Adds `value(p, q, r, s)` at every orbit's representative.
    pub fn add(&mut self, mut value: impl FnMut(usize, usize, usize, usize) -> f64) {
        let mut at = self.values.as_mut_slice().iter_mut();
        representatives(self.n, |p, q, r, s| {
            if let Some(slot) = at.next() {
                *slot += value(p, q, r, s);
            }
        });
    }
    /// The packed form of the dense `n^4` tensor `dense` of real orbitals. Refuses, by name, a
    /// tensor with an imaginary part, and one that breaks the eight-fold symmetry by more than
    /// `bound` anywhere: the packed value of an orbit replaces every one of its positions, so a
    /// tensor that is not symmetric must never be packed.
    pub fn from_dense(ctx: &Context, n: usize, dense: &[C64], bound: f64) -> Result<Self> {
        if dense.len() != product(&[n, n, n, n])? {
            return Err(invalid("a dense two-body tensor holds n^4 elements"));
        }
        if dense.iter().any(|v| v.im != 0.) {
            return Err(invalid(
                "a two-body tensor of real orbitals has an imaginary part; it cannot be packed",
            ));
        }
        let mut builder = Self::new(ctx, n)?;
        builder.add(|p, q, r, s| dense[((p * n + q) * n + r) * n + s].re);
        let mut worst = 0f64;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let packed = builder.values.as_slice()[pair(pair(p, r), pair(q, s))];
                        worst = worst.max((dense[((p * n + q) * n + r) * n + s].re - packed).abs());
                    }
                }
            }
        }
        if worst > bound {
            return Err(invalid(format!(
                "a two-body tensor breaks the eight-fold permutation symmetry by {worst:.3e}, \
                 above the packing bound {bound:.3e}; it cannot be packed"
            )));
        }
        Ok(builder)
    }
    pub fn finish(self) -> TwoBody {
        TwoBody::Packed {
            n: self.n,
            values: self.values,
        }
    }
}

impl TwoBody {
    /// The tensor of a model that holds none (a factorized model).
    pub fn empty(ctx: &Context) -> Result<Self> {
        Ok(Self::Dense {
            n: 0,
            values: ctx.allocate(0)?,
        })
    }
    /// Every element of an `n^4` tensor, row-major.
    pub fn from_dense(n: usize, values: Buffer<C64>) -> Result<Self> {
        if values.as_slice().len() != product(&[n, n, n, n])? {
            return Err(invalid("a dense two-body tensor holds n^4 elements"));
        }
        Ok(Self::Dense { n, values })
    }
    /// The packed tensor of a real tensor: `value(p, q, r, s)` at each orbit's representative.
    pub fn packed(
        ctx: &Context,
        n: usize,
        value: impl FnMut(usize, usize, usize, usize) -> f64,
    ) -> Result<Self> {
        let mut builder = PackedBuilder::new(ctx, n)?;
        builder.add(value);
        Ok(builder.finish())
    }
    /// How many numbers a packed tensor over `n` orbitals stores.
    pub fn packed_len(n: usize) -> Result<usize> {
        packed_len(packed_len(n)?)
    }
    /// The number of orbitals (0 for the empty tensor of a factorized model).
    pub fn n(&self) -> usize {
        match self {
            Self::Dense { n, .. } | Self::Packed { n, .. } => *n,
        }
    }
    pub fn is_packed(&self) -> bool {
        matches!(self, Self::Packed { .. })
    }
    /// The bytes the tensor stores (and reserved from the `Context`).
    pub fn stored_bytes(&self) -> usize {
        match self {
            Self::Dense { values, .. } => std::mem::size_of_val(values.as_slice()),
            Self::Packed { values, .. } => std::mem::size_of_val(values.as_slice()),
        }
    }
    /// The element `<pq|rs>`.
    pub fn get(&self, p: usize, q: usize, r: usize, s: usize) -> C64 {
        match self {
            Self::Dense { n, values } => values.as_slice()[((p * n + q) * n + r) * n + s],
            Self::Packed { values, .. } => {
                C64::new(values.as_slice()[pair(pair(p, r), pair(q, s))], 0.)
            }
        }
    }
    /// The largest `|element|`.
    pub fn max_norm(&self) -> f64 {
        match self {
            Self::Dense { values, .. } => values.as_slice().iter().fold(0., |a, c| a.max(c.norm())),
            Self::Packed { values, .. } => values.as_slice().iter().fold(0., |a, v| a.max(v.abs())),
        }
    }
    /// The largest `|Im element|` (zero for a packed tensor, which is real).
    pub fn max_imaginary(&self) -> f64 {
        match self {
            Self::Dense { values, .. } => {
                values.as_slice().iter().fold(0., |a, c| a.max(c.im.abs()))
            }
            Self::Packed { .. } => 0.,
        }
    }
    /// The sub-tensor over the orbitals `orbitals` (in that order), of the same form.
    pub fn select(&self, ctx: &Context, orbitals: &[usize]) -> Result<Self> {
        let k = orbitals.len();
        if orbitals.iter().any(|&p| p >= self.n()) {
            return Err(invalid(
                "a selected orbital lies outside the two-body tensor",
            ));
        }
        match self {
            Self::Dense { .. } => {
                let mut values = ctx.allocate::<C64>(product(&[k, k, k, k])?)?;
                for (a, &p) in orbitals.iter().enumerate() {
                    for (b, &q) in orbitals.iter().enumerate() {
                        for (c, &r) in orbitals.iter().enumerate() {
                            for (d, &s) in orbitals.iter().enumerate() {
                                values.as_mut_slice()[((a * k + b) * k + c) * k + d] =
                                    self.get(p, q, r, s);
                            }
                        }
                    }
                }
                Self::from_dense(k, values)
            }
            Self::Packed { .. } => Self::packed(ctx, k, |a, b, c, d| {
                self.get(orbitals[a], orbitals[b], orbitals[c], orbitals[d])
                    .re
            }),
        }
    }
    /// The dense `n^4` slice, for a reader that needs one: borrowed from a dense tensor, expanded
    /// (and reserved from `ctx` before it is allocated) from a packed one.
    pub fn dense(&self, ctx: &Context) -> Result<DenseView<'_>> {
        match self {
            Self::Dense { values, .. } => Ok(DenseView::Borrowed(values.as_slice())),
            Self::Packed { n, .. } => {
                let n = *n;
                let mut out = ctx.allocate::<C64>(product(&[n, n, n, n])?)?;
                for p in 0..n {
                    for q in 0..n {
                        for r in 0..n {
                            for s in 0..n {
                                out.as_mut_slice()[((p * n + q) * n + r) * n + s] =
                                    self.get(p, q, r, s);
                            }
                        }
                    }
                }
                Ok(DenseView::Owned(out))
            }
        }
    }
    /// The real parts of the dense `n^4` tensor, reserved from `ctx` before they are allocated.
    pub fn real_dense(&self, ctx: &Context) -> Result<Buffer<f64>> {
        let n = self.n();
        let mut out = ctx.allocate::<f64>(product(&[n, n, n, n])?)?;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        out.as_mut_slice()[((p * n + q) * n + r) * n + s] = self.get(p, q, r, s).re;
                    }
                }
            }
        }
        Ok(out)
    }
}
