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
//!
//! A real tensor of orbitals labeled by a symmetry ([`BlockRule::pair_class`]: the irreps of an
//! Abelian point group) is nonzero only where the class of the pair `(p, r)` equals the class of
//! `(q, s)`, so [`TwoBody::Blocked`] stores one packed triangle per class
//! (`sum_c N_c (N_c + 1) / 2` numbers over the `N_c` pairs of class `c`) and reads every other
//! element as zero. Its stored numbers are the packed numbers at the same representatives, bit
//! for bit. The elements it does not store are not part of the tensor; the build only sums,
//! with the same factors, every one of them when there are few and a fixed sample otherwise, to
//! measure what was left out ([`BlockCut`]).
use super::integrals::{packed_len, pair};
use super::invalid;
use super::real::MolecularReal;
use mandacaru_algebra::BlockRule;
use mandacaru_math::{product, Buffer, Context, Reservation, Result};
use num_complex::Complex;
use std::ops::Deref;

/// The two-body tensor of a model over `n` orbitals (`n` spin orbitals for a spinor model), in
/// the scalar `R` of the calculation that built it.
#[derive(Debug)]
pub enum TwoBody<R: MolecularReal = f64> {
    /// Every element `(p, q, r, s)` at `((p n + q) n + r) n + s`: a complex or spinor tensor, or
    /// the empty tensor of a factorized model (`n = 0`).
    Dense {
        n: usize,
        values: Buffer<Complex<R>>,
    },
    /// One real number per orbit of the eight-fold symmetry of a real tensor.
    Packed { n: usize, values: Buffer<R> },
    /// The packed numbers of a real tensor whose symmetry allows only the elements of equal pair
    /// classes ([`PairBlocks`]): one triangle per class, every other element zero.
    Blocked {
        n: usize,
        blocks: PairBlocks,
        values: Buffer<R>,
    },
}

/// The pair `(p, r)`, `p >= r`, of the index `a = p (p + 1) / 2 + r` of [`pair`].
fn unpair(a: usize) -> (usize, usize) {
    let mut p = ((((8 * a + 1) as f64).sqrt()) as usize).saturating_sub(1) / 2;
    while p * (p + 1) / 2 > a {
        p -= 1;
    }
    while (p + 1) * (p + 2) / 2 <= a {
        p += 1;
    }
    (p, a - p * (p + 1) / 2)
}

/// How the `N = n (n + 1) / 2` pairs of `n` orbitals fall into classes, and where each class's
/// triangle lies in the stored numbers: the index tables of a [`TwoBody::Blocked`] tensor,
/// reserved from the `Context` like the numbers.
#[derive(Debug)]
pub struct PairBlocks {
    classes: usize,
    pairs: usize,
    len: usize,
    /// One table, in this order: per pair index its class (`pairs`) and its position among the
    /// pairs of that class (`pairs`); the pair indices class by class, ascending inside a class
    /// (`pairs`), class `c` holding `order[start[c]..start[c + 1]]`; the `classes + 1` starts; and
    /// the first stored number of each class's triangle (`classes`).
    tables: Buffer<usize>,
}

impl PairBlocks {
    /// The layout of `n` orbitals over `classes` classes, `class_of(p, r)` (`p >= r`) the class of
    /// a pair. A class outside `0..classes`, or none, raises.
    pub fn new(
        ctx: &Context,
        n: usize,
        classes: usize,
        class_of: impl Fn(usize, usize) -> Option<usize>,
    ) -> Result<Self> {
        let pairs = packed_len(n)?;
        let mut tables = ctx.allocate::<usize>(3 * pairs + 2 * classes + 1)?;
        let (class, rest) = tables.as_mut_slice().split_at_mut(pairs);
        let (rank, rest) = rest.split_at_mut(pairs);
        let (order, rest) = rest.split_at_mut(pairs);
        let (start, base) = rest.split_at_mut(classes + 1);
        for a in 0..pairs {
            let (p, r) = unpair(a);
            let c = class_of(p, r)
                .filter(|&c| c < classes)
                .ok_or_else(|| invalid("an orbital pair has no class of the blocked tensor"))?;
            class[a] = c;
            rank[a] = start[c + 1];
            start[c + 1] += 1;
        }
        for c in 0..classes {
            start[c + 1] += start[c];
        }
        for a in 0..pairs {
            order[start[class[a]] + rank[a]] = a;
        }
        let mut len = 0usize;
        for c in 0..classes {
            base[c] = len;
            len = len
                .checked_add(packed_len(start[c + 1] - start[c])?)
                .ok_or(mandacaru_math::Error::Overflow)?;
        }
        Ok(Self {
            classes,
            pairs,
            len,
            tables,
        })
    }

    fn class(&self) -> &[usize] {
        &self.tables.as_slice()[..self.pairs]
    }

    fn rank(&self) -> &[usize] {
        &self.tables.as_slice()[self.pairs..2 * self.pairs]
    }

    fn order(&self) -> &[usize] {
        &self.tables.as_slice()[2 * self.pairs..3 * self.pairs]
    }

    fn start(&self) -> &[usize] {
        &self.tables.as_slice()[3 * self.pairs..3 * self.pairs + self.classes + 1]
    }

    fn base(&self) -> &[usize] {
        &self.tables.as_slice()[3 * self.pairs + self.classes + 1..]
    }

    /// The number of classes.
    pub fn classes(&self) -> usize {
        self.classes
    }

    /// The numbers stored: `sum_c N_c (N_c + 1) / 2`.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// How many classes hold a pair.
    pub fn occupied_classes(&self) -> usize {
        let start = self.start();
        (0..self.classes)
            .filter(|&c| start[c + 1] > start[c])
            .count()
    }

    /// The bytes of the index tables.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(self.tables.as_slice())
    }

    /// The class of the pair index `a`.
    pub fn class_of_pair(&self, a: usize) -> usize {
        self.class()[a]
    }

    /// The stored position of `<pq|rs>`, `None` for an element of unequal classes (zero).
    pub fn index(&self, p: usize, q: usize, r: usize, s: usize) -> Option<usize> {
        let (a, b) = (pair(p, r), pair(q, s));
        let class = self.class()[a];
        (class == self.class()[b])
            .then(|| self.base()[class] + pair(self.rank()[a], self.rank()[b]))
    }

    /// Calls `visit(p, q, r, s)` at the representative of every stored number, in storage order.
    fn visit(&self, mut visit: impl FnMut(usize, usize, usize, usize)) {
        let start = self.start();
        for c in 0..self.classes {
            let members = &self.order()[start[c]..start[c + 1]];
            for (i, &a) in members.iter().enumerate() {
                let (p, r) = unpair(a);
                for &b in &members[..=i] {
                    let (q, s) = unpair(b);
                    visit(p, q, r, s);
                }
            }
        }
    }

    /// How many representatives the tensor leaves out: the pairs of pairs of unequal classes,
    /// `N (N + 1) / 2 - stored` over the `N` orbital pairs.
    pub fn forbidden_count(&self) -> Result<usize> {
        Ok(packed_len(self.pairs)? - self.len)
    }

    /// The elements `(p, q, r, s)` of unequal classes (never stored) the build measures, each with
    /// a zero running sum: every forbidden representative once when there are at most `count`
    /// of them (the measurement is then exact), else `count` of them drawn deterministically and
    /// uniformly over the pairs of pairs (an estimate). The vector holds exactly
    /// `min(count, forbidden_count)` places (the caller reserves them), however many it fills.
    fn forbidden_sample<R: MolecularReal>(&self, count: usize) -> Result<Vec<([u16; 4], R)>> {
        let pairs = self.pairs;
        let class = self.class();
        let forbidden = self.forbidden_count()?;
        let mut out = Vec::with_capacity(count.min(forbidden));
        if forbidden <= count {
            for a in 0..pairs {
                for b in 0..a {
                    if class[a] != class[b] {
                        let ((p, r), (q, s)) = (unpair(a), unpair(b));
                        out.push(([p as u16, q as u16, r as u16, s as u16], R::ZERO));
                    }
                }
            }
            return Ok(out);
        }
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut draw = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as usize) % pairs
        };
        for _ in 0..count.saturating_mul(16) {
            if out.len() == count {
                break;
            }
            let (a, b) = (draw(), draw());
            if class[a] != class[b] {
                let ((p, r), (q, s)) = (unpair(a), unpair(b));
                // `PackedBuilder::blocked` refuses more than `u16::MAX` orbitals.
                out.push(([p as u16, q as u16, r as u16, s as u16], R::ZERO));
            }
        }
        Ok(out)
    }
}

/// What a blocked build kept and what it measured of the elements it did not compute.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockCut {
    /// The pair classes that hold a pair, and the classes of the rule.
    pub occupied_classes: usize,
    /// The numbers stored, and the numbers of the packed tensor of the same orbitals.
    pub stored: usize,
    pub packed: usize,
    /// How many skipped elements were computed, whether they are every one of them (the largest
    /// is then exact, and the build did as many products as the packed one) or a sample of
    /// [`SKIPPED_SAMPLE`] drawn from more (an estimate), and the largest `|element|` of them.
    pub sampled: usize,
    pub exhaustive: bool,
    pub largest_skipped: f64,
}

/// The largest sampled skipped element (Hartree) a blocked tensor may leave out: an element the
/// symmetry forbids is zero to the round-off of the Coulomb factorization, which is far below
/// this; a sample above it means the integrals do not have the symmetry the orbitals were labeled
/// with, and the tensor is built whole.
pub const SKIPPED_BOUND: f64 = 1e-8;

/// What the build of a model's two-body tensor did about storing it per point-group irrep.
#[derive(Clone, Debug, PartialEq)]
pub enum TwoBodyBlocking {
    /// The tensor is stored per pair irrep; the cut says what it kept and what was measured.
    Blocked(BlockCut),
    /// The tensor is the whole packed one, for the reason given.
    Whole(String),
}

impl TwoBodyBlocking {
    /// The text of the run log's `two_body_blocks` line.
    pub fn summary(&self) -> String {
        match self {
            Self::Blocked(cut) if cut.exhaustive => format!(
                "{} of {} numbers stored in {} irrep blocks; the largest of the {} skipped \
                 elements is {:.1e} Ha",
                cut.stored, cut.packed, cut.occupied_classes, cut.sampled, cut.largest_skipped
            ),
            Self::Blocked(cut) => format!(
                "{} of {} numbers stored in {} irrep blocks; the largest of {} sampled skipped \
                 elements is {:.1e} Ha",
                cut.stored, cut.packed, cut.occupied_classes, cut.sampled, cut.largest_skipped
            ),
            Self::Whole(reason) => format!("not used ({reason})"),
        }
    }
}

/// A slice of the dense tensor: borrowed when the tensor is dense, an owned expansion when it
/// was packed.
pub enum DenseView<'a, R: MolecularReal = f64> {
    Borrowed(&'a [Complex<R>]),
    Owned(Buffer<Complex<R>>),
}

impl<R: MolecularReal> Deref for DenseView<'_, R> {
    type Target = [Complex<R>];
    fn deref(&self) -> &[Complex<R>] {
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
pub struct PackedBuilder<R: MolecularReal = f64> {
    n: usize,
    values: Buffer<R>,
    /// The classes of a blocked build, `None` for the whole packed layout.
    blocks: Option<PairBlocks>,
    /// A blocked build's sample of skipped elements and their running sums, and the claim on the
    /// budget they hold.
    probes: Vec<([u16; 4], R)>,
    _probe_memory: Option<Reservation>,
}

/// How many skipped elements a blocked build sums as the measurement of what it left out.
pub const SKIPPED_SAMPLE: usize = 512;

impl<R: MolecularReal> PackedBuilder<R> {
    /// Zeros over `n` orbitals, reserved from `ctx`.
    pub fn new(ctx: &Context, n: usize) -> Result<Self> {
        Ok(Self {
            n,
            values: ctx.allocate(packed_tensor_len(n)?)?,
            blocks: None,
            probes: Vec::new(),
            _probe_memory: None,
        })
    }
    /// Zeros of a blocked tensor over `n` orbitals, one triangle per pair class of `rule`
    /// ([`BlockRule::pair_class`]); a rule with no pair class (or one that cannot select a
    /// packed tensor) raises. [`Self::add`] also sums the elements it skips, all of them when
    /// there are at most [`SKIPPED_SAMPLE`] and that many drawn otherwise, which [`Self::cut`]
    /// reports.
    pub fn blocked(ctx: &Context, n: usize, rule: &dyn BlockRule) -> Result<Self> {
        if rule.orbitals() != n {
            return Err(invalid(format!(
                "a {}-blocked tensor takes the orbitals the selection describes",
                rule.noun()
            )));
        }
        if let Some(reason) = rule.orbit_refusal() {
            return Err(invalid(reason));
        }
        if n > usize::from(u16::MAX) {
            return Err(invalid("a blocked tensor holds at most 65535 orbitals"));
        }
        let blocks = PairBlocks::new(ctx, n, rule.pair_classes(), |p, r| rule.pair_class(p, r))?;
        let values = ctx.allocate(blocks.len())?;
        let probe_memory = ctx.reserve(product(&[
            SKIPPED_SAMPLE.min(blocks.forbidden_count()?),
            std::mem::size_of::<([u16; 4], R)>(),
        ])?)?;
        let probes = blocks.forbidden_sample(SKIPPED_SAMPLE)?;
        Ok(Self {
            n,
            values,
            blocks: Some(blocks),
            probes,
            _probe_memory: Some(probe_memory),
        })
    }
    /// Adds `value(p, q, r, s)` at every orbit's representative.
    pub fn add(&mut self, value: impl FnMut(usize, usize, usize, usize) -> R) {
        self.add_selected(None, value);
    }
    /// [`Self::add`] at the representatives `rule` allows (every one for `None`); the others
    /// keep their value. The rule is tested at the representative only, which stands for the
    /// eight positions of its orbit when [`BlockRule::orbit_refusal`] is `None`; the caller
    /// ([`crate::transform`]) checks it. A blocked builder visits only the stored numbers and
    /// takes no rule, and sums its sample of skipped elements besides.
    pub(crate) fn add_selected(
        &mut self,
        rule: Option<&dyn BlockRule>,
        mut value: impl FnMut(usize, usize, usize, usize) -> R,
    ) {
        let mut at = self.values.as_mut_slice().iter_mut();
        if let Some(blocks) = &self.blocks {
            blocks.visit(|p, q, r, s| {
                if let Some(slot) = at.next() {
                    *slot += value(p, q, r, s);
                }
            });
            for ([p, q, r, s], sum) in &mut self.probes {
                *sum += value(
                    usize::from(*p),
                    usize::from(*q),
                    usize::from(*r),
                    usize::from(*s),
                );
            }
            return;
        }
        representatives(self.n, |p, q, r, s| {
            if let Some(slot) = at.next() {
                if rule.is_none_or(|b| b.allows(p, q, r, s)) {
                    *slot += value(p, q, r, s);
                }
            }
        });
    }
    /// What a blocked build stored and measured of the elements it skipped; `None` for the whole
    /// packed layout.
    pub fn cut(&self) -> Option<BlockCut> {
        self.blocks.as_ref().map(|blocks| BlockCut {
            occupied_classes: blocks.occupied_classes(),
            stored: blocks.len(),
            packed: packed_tensor_len(self.n).unwrap_or(0),
            sampled: self.probes.len(),
            exhaustive: blocks.forbidden_count().is_ok_and(|f| f <= SKIPPED_SAMPLE),
            largest_skipped: self
                .probes
                .iter()
                .fold(R::ZERO, |a, (_, sum)| a.larger(sum.mag()))
                .report(),
        })
    }
    /// The packed form of the dense `n^4` tensor `dense` of real orbitals. Refuses, by name, a
    /// tensor with an imaginary part, and one that breaks the eight-fold symmetry by more than
    /// `bound` anywhere: the packed value of an orbit replaces every one of its positions, so a
    /// tensor that is not symmetric must never be packed.
    pub fn from_dense(ctx: &Context, n: usize, dense: &[Complex<R>], bound: R) -> Result<Self> {
        if dense.len() != product(&[n, n, n, n])? {
            return Err(invalid("a dense two-body tensor holds n^4 elements"));
        }
        if dense.iter().any(|v| v.im != R::ZERO) {
            return Err(invalid(
                "a two-body tensor of real orbitals has an imaginary part; it cannot be packed",
            ));
        }
        let mut builder = Self::new(ctx, n)?;
        builder.add(|p, q, r, s| dense[((p * n + q) * n + r) * n + s].re);
        let mut worst = R::ZERO;
        for p in 0..n {
            for q in 0..n {
                for r in 0..n {
                    for s in 0..n {
                        let packed = builder.values.as_slice()[pair(pair(p, r), pair(q, s))];
                        worst =
                            worst.larger((dense[((p * n + q) * n + r) * n + s].re - packed).mag());
                    }
                }
            }
        }
        if worst > bound {
            return Err(invalid(format!(
                "a two-body tensor breaks the eight-fold permutation symmetry by {:.3e}, \
                 above the packing bound {:.3e}; it cannot be packed",
                worst.report(),
                bound.report()
            )));
        }
        Ok(builder)
    }
    pub fn finish(self) -> TwoBody<R> {
        match self.blocks {
            Some(blocks) => TwoBody::Blocked {
                n: self.n,
                blocks,
                values: self.values,
            },
            None => TwoBody::Packed {
                n: self.n,
                values: self.values,
            },
        }
    }
}

/// How many numbers a packed tensor over `n` orbitals stores.
pub fn packed_tensor_len(n: usize) -> Result<usize> {
    packed_len(packed_len(n)?)
}

impl<R: MolecularReal> TwoBody<R> {
    /// The tensor of a model that holds none (a factorized model).
    pub fn empty(ctx: &Context) -> Result<Self> {
        Ok(Self::Dense {
            n: 0,
            values: ctx.allocate(0)?,
        })
    }
    /// Every element of an `n^4` tensor, row-major.
    pub fn from_dense(n: usize, values: Buffer<Complex<R>>) -> Result<Self> {
        if values.as_slice().len() != product(&[n, n, n, n])? {
            return Err(invalid("a dense two-body tensor holds n^4 elements"));
        }
        Ok(Self::Dense { n, values })
    }
    /// The packed tensor of a real tensor: `value(p, q, r, s)` at each orbit's representative.
    pub fn packed(
        ctx: &Context,
        n: usize,
        value: impl FnMut(usize, usize, usize, usize) -> R,
    ) -> Result<Self> {
        let mut builder = PackedBuilder::new(ctx, n)?;
        builder.add(value);
        Ok(builder.finish())
    }
    /// The blocked tensor of a real tensor over the pair classes of `rule`: `value(p, q, r, s)` at
    /// the representative of every stored number.
    pub fn blocked(
        ctx: &Context,
        n: usize,
        rule: &dyn BlockRule,
        value: impl FnMut(usize, usize, usize, usize) -> R,
    ) -> Result<Self> {
        let mut builder = PackedBuilder::blocked(ctx, n, rule)?;
        builder.add(value);
        Ok(builder.finish())
    }
    /// The number of orbitals (0 for the empty tensor of a factorized model).
    pub fn n(&self) -> usize {
        match self {
            Self::Dense { n, .. } | Self::Packed { n, .. } | Self::Blocked { n, .. } => *n,
        }
    }
    /// Whether the tensor is real and stored once per orbit of the eight-fold symmetry (a
    /// blocked tensor is, with the orbits of unequal pair classes left out).
    pub fn is_packed(&self) -> bool {
        matches!(self, Self::Packed { .. } | Self::Blocked { .. })
    }
    /// Whether the elements of unequal pair classes are left out ([`Self::Blocked`]).
    pub fn is_blocked(&self) -> bool {
        matches!(self, Self::Blocked { .. })
    }
    /// How many numbers the tensor stores (the index tables of a blocked tensor excluded).
    pub fn stored_numbers(&self) -> usize {
        match self {
            Self::Dense { values, .. } => values.as_slice().len(),
            Self::Packed { values, .. } | Self::Blocked { values, .. } => values.as_slice().len(),
        }
    }
    /// The bytes the tensor stores (and reserved from the `Context`), the index tables of a
    /// blocked tensor included.
    pub fn stored_bytes(&self) -> usize {
        match self {
            Self::Dense { values, .. } => std::mem::size_of_val(values.as_slice()),
            Self::Packed { values, .. } => std::mem::size_of_val(values.as_slice()),
            Self::Blocked { values, blocks, .. } => {
                std::mem::size_of_val(values.as_slice()) + blocks.bytes()
            }
        }
    }
    /// The element `<pq|rs>`.
    pub fn get(&self, p: usize, q: usize, r: usize, s: usize) -> Complex<R> {
        match self {
            Self::Dense { n, values } => values.as_slice()[((p * n + q) * n + r) * n + s],
            Self::Packed { values, .. } => {
                Complex::new(values.as_slice()[pair(pair(p, r), pair(q, s))], R::ZERO)
            }
            Self::Blocked { blocks, values, .. } => Complex::new(
                blocks
                    .index(p, q, r, s)
                    .map_or(R::ZERO, |at| values.as_slice()[at]),
                R::ZERO,
            ),
        }
    }
    /// The largest `|element|`.
    pub fn max_norm(&self) -> R {
        match self {
            Self::Dense { values, .. } => values
                .as_slice()
                .iter()
                .fold(R::ZERO, |a, c| a.larger(c.re.hyp(c.im))),
            Self::Packed { values, .. } | Self::Blocked { values, .. } => values
                .as_slice()
                .iter()
                .fold(R::ZERO, |a, v| a.larger(v.mag())),
        }
    }
    /// The largest `|Im element|` (zero for a packed tensor, which is real).
    pub fn max_imaginary(&self) -> R {
        match self {
            Self::Dense { values, .. } => values
                .as_slice()
                .iter()
                .fold(R::ZERO, |a, c| a.larger(c.im.mag())),
            Self::Packed { .. } | Self::Blocked { .. } => R::ZERO,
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
                let mut values = ctx.allocate::<Complex<R>>(product(&[k, k, k, k])?)?;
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
            Self::Blocked { blocks, .. } => {
                // The class of a selected pair is the class the source tensor gave that pair.
                let selected = PairBlocks::new(ctx, k, blocks.classes(), |a, b| {
                    Some(blocks.class_of_pair(pair(orbitals[a], orbitals[b])))
                })?;
                let mut values = ctx.allocate::<R>(selected.len())?;
                let mut at = values.as_mut_slice().iter_mut();
                selected.visit(|a, b, c, d| {
                    if let Some(slot) = at.next() {
                        *slot = self
                            .get(orbitals[a], orbitals[b], orbitals[c], orbitals[d])
                            .re;
                    }
                });
                Ok(Self::Blocked {
                    n: k,
                    blocks: selected,
                    values,
                })
            }
        }
    }
    /// The dense `n^4` slice, for a reader that needs one: borrowed from a dense tensor, expanded
    /// (and reserved from `ctx` before it is allocated) from a packed one.
    pub fn dense(&self, ctx: &Context) -> Result<DenseView<'_, R>> {
        match self {
            Self::Dense { values, .. } => Ok(DenseView::Borrowed(values.as_slice())),
            Self::Packed { n, .. } | Self::Blocked { n, .. } => {
                let n = *n;
                let mut out = ctx.allocate::<Complex<R>>(product(&[n, n, n, n])?)?;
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
    pub fn real_dense(&self, ctx: &Context) -> Result<Buffer<R>> {
        let n = self.n();
        let mut out = ctx.allocate::<R>(product(&[n, n, n, n])?)?;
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

/// `values` in the scalar `S`, every entry taken exactly into float64 and rounded once into `S`:
/// a calculation handed to a problem of another precision runs in the problem's.
pub(crate) fn convert_buffer<R: MolecularReal, S: MolecularReal>(
    ctx: &Context,
    values: &Buffer<R>,
) -> Result<Buffer<S>> {
    let mut out = ctx.allocate::<S>(values.as_slice().len())?;
    for (to, from) in out.as_mut_slice().iter_mut().zip(values.as_slice()) {
        *to = S::constant(from.widen());
    }
    Ok(out)
}

/// [`convert_buffer`] of a complex buffer.
pub(crate) fn convert_complex_buffer<R: MolecularReal, S: MolecularReal>(
    ctx: &Context,
    values: &Buffer<Complex<R>>,
) -> Result<Buffer<Complex<S>>> {
    let mut out = ctx.allocate::<Complex<S>>(values.as_slice().len())?;
    for (to, from) in out.as_mut_slice().iter_mut().zip(values.as_slice()) {
        *to = Complex::new(S::constant(from.re.widen()), S::constant(from.im.widen()));
    }
    Ok(out)
}

impl PairBlocks {
    /// The same layout, with tables of its own.
    fn cloned(&self, ctx: &Context) -> Result<Self> {
        let mut tables = ctx.allocate::<usize>(self.tables.as_slice().len())?;
        tables
            .as_mut_slice()
            .copy_from_slice(self.tables.as_slice());
        Ok(Self {
            classes: self.classes,
            pairs: self.pairs,
            len: self.len,
            tables,
        })
    }
}

impl<R: MolecularReal> TwoBody<R> {
    /// The tensor in the scalar `S`, in the same form and at the same positions.
    pub fn converted<S: MolecularReal>(&self, ctx: &Context) -> Result<TwoBody<S>> {
        Ok(match self {
            Self::Dense { n, values } => TwoBody::Dense {
                n: *n,
                values: convert_complex_buffer(ctx, values)?,
            },
            Self::Packed { n, values } => TwoBody::Packed {
                n: *n,
                values: convert_buffer(ctx, values)?,
            },
            Self::Blocked { n, blocks, values } => TwoBody::Blocked {
                n: *n,
                blocks: blocks.cloned(ctx)?,
                values: convert_buffer(ctx, values)?,
            },
        })
    }
}
