use crate::sector::{Label, SectorLabels};
use crate::{amplitude, bit, invalid, width, Amplitude, Encoding, Operator, Term};
use mandacaru_math::{product, Buffer, Context, Error, Reservation, Result, C64};
use std::collections::HashMap;

#[derive(Debug)]
pub struct Basis {
    pub(crate) context: Context,
    pub n: usize,
    pub indices: Buffer<u64>,
    pub reference: usize,
    pub(crate) full_register: bool,
    lookup: Option<Buffer<u32>>,
}
pub fn choose(n: usize, k: usize) -> Result<usize> {
    let k = k.min(n - k);
    let mut count = 1u128;
    for i in 0..k {
        count = count.checked_mul((n - i) as u128).ok_or(Error::Overflow)? / (i + 1) as u128;
    }
    usize::try_from(count).map_err(|_| Error::Overflow)
}
fn combinations(n: usize, k: usize) -> Vec<u64> {
    fn visit(n: usize, k: usize, start: usize, bits: u64, out: &mut Vec<u64>) {
        if k == 0 {
            out.push(bits);
            return;
        }
        for j in start..=n - k {
            visit(n, k - 1, j + 1, bits | bit(n, j), out);
        }
    }
    let mut out = Vec::new();
    visit(n, k, 0, 0, &mut out);
    out
}
/// Every `bits`-bit word with `ones` bits set, in increasing order (Gosper's hack), streamed.
fn subsets(bits: usize, ones: usize) -> impl Iterator<Item = u64> {
    let mut next = (ones <= bits).then(|| (1u64 << ones) - 1);
    std::iter::from_fn(move || {
        let current = next?;
        next = (current != 0)
            .then(|| {
                let lowest = current & current.wrapping_neg();
                let ripple = current + lowest;
                (((ripple ^ current) >> 2) / lowest) | ripple
            })
            .filter(|&following| following >> bits == 0);
        Some(current)
    })
}

/// The distinct labels met while sorting strings into classes, each charged to the context as
/// it appears.
struct Classes<'a> {
    ctx: &'a Context,
    ids: HashMap<Label, u32>,
    labels: Vec<Label>,
    held: Vec<Reservation>,
}
impl Classes<'_> {
    /// Bytes charged per class: its label (with the heap of its point exponents) twice, in the
    /// map and in the table of labels, and the table's slack.
    const BYTES: usize = 192;
    fn id(&mut self, label: &Label) -> Result<u32> {
        if let Some(&id) = self.ids.get(label) {
            return Ok(id);
        }
        self.held.push(self.ctx.reserve(Self::BYTES)?);
        let id = u32::try_from(self.ids.len()).map_err(|_| Error::Overflow)?;
        self.ids.insert(label.clone(), id);
        self.labels.push(label.clone());
        Ok(id)
    }
    fn label(&self, id: u32) -> &Label {
        &self.labels[id as usize]
    }
}

impl Basis {
    /// Embed a compact sector state into the user-visible qubit register.
    pub fn expand_state<A: Amplitude>(&self, ctx: &Context, state: &[A]) -> Result<Buffer<A>> {
        if state.len() != self.len() || !amplitude::finite(state) {
            return Err(invalid(
                "state must be finite and match the simulation basis",
            ));
        }
        let size = 1usize.checked_shl(self.n as u32).ok_or(Error::Overflow)?;
        let mut out = ctx.allocate::<A>(size)?;
        for (&index, &value) in self.indices.as_slice().iter().zip(state) {
            out.as_mut_slice()[index as usize] = value;
        }
        Ok(out)
    }
    /// A register state may enter a sector calculation only without leakage.
    pub fn compress_state<A: Amplitude>(&self, ctx: &Context, state: &[A]) -> Result<Buffer<A>> {
        let size = 1usize.checked_shl(self.n as u32).ok_or(Error::Overflow)?;
        if state.len() != size || !amplitude::finite(state) {
            return Err(invalid("state must be finite and match the qubit register"));
        }
        let mut out = ctx.allocate::<A>(self.len())?;
        let mut position = 0;
        let mut leakage = 0.;
        for (i, &value) in state.iter().enumerate() {
            if self.indices.as_slice().get(position) == Some(&(i as u64)) {
                out.as_mut_slice()[position] = value;
                position += 1;
            } else {
                leakage += value.widen().norm_sqr();
            }
        }
        let norm = amplitude::norm_squared(state);
        if !norm.is_finite() || leakage > 1e-12 * norm.max(1.) {
            return Err(invalid("state leaves the configured particle sector"));
        }
        Ok(out)
    }
    pub fn register(ctx: &Context, n: usize) -> Result<Self> {
        Self::register_at(ctx, n, 0)
    }
    /// The whole `n`-qubit register with the computational state `reference` (occupation bits,
    /// qubit zero the most significant) as the state an ansatz starts from.
    pub fn register_at(ctx: &Context, n: usize, reference: u64) -> Result<Self> {
        width(n)?;
        let d = 1usize.checked_shl(n as u32).ok_or(Error::Overflow)?;
        if reference >= d as u64 {
            return Err(invalid("the reference determinant exceeds the register"));
        }
        let mut indices = ctx.allocate(d)?;
        for (k, v) in indices.as_mut_slice().iter_mut().enumerate() {
            *v = k as u64;
        }
        Ok(Self {
            context: ctx.clone(),
            n,
            indices,
            reference: reference as usize,
            full_register: true,
            lookup: None,
        })
    }
    pub fn new(ctx: &Context, encoding: &Encoding, sector: bool) -> Result<Self> {
        Self::build_sector(ctx, encoding, sector, false)
    }

    /// Basis of all computational states with fixed total electron count `N_alpha + N_beta`
    /// (`S_z` mixing allowed for relativistic spinor / GHF Hamiltonians).
    pub fn total_number(ctx: &Context, encoding: &Encoding) -> Result<Self> {
        Self::build_sector(ctx, encoding, true, true)
    }

    fn build_sector(
        ctx: &Context,
        encoding: &Encoding,
        sector: bool,
        spinor_total: bool,
    ) -> Result<Self> {
        let n = encoding.n_qubits();
        let m = encoding.modes / 2;
        let total_e = encoding.particles[0] + encoding.particles[1];
        let d = if !sector {
            1usize.checked_shl(n as u32).ok_or(Error::Overflow)?
        } else if spinor_total {
            choose(encoding.modes, total_e)?
        } else {
            product(&[
                choose(m, encoding.particles[0])?,
                choose(m, encoding.particles[1])?,
            ])?
        };
        let mut indices = ctx.allocate(d)?;
        if sector && spinor_total {
            let _temporary = ctx.reserve(product(&[d, 8])?)?;
            let states = combinations(encoding.modes, total_e);
            for (k, occ) in states.into_iter().enumerate() {
                indices.as_mut_slice()[k] = encoding.encode(occ);
            }
            indices.as_mut_slice().sort_unstable();
        } else if sector {
            let _temporary = ctx.reserve(product(&[
                choose(m, encoding.particles[0])?
                    .checked_add(choose(m, encoding.particles[1])?)
                    .ok_or(Error::Overflow)?,
                16,
            ])?)?;
            let alpha = combinations(m, encoding.particles[0]);
            let beta = combinations(m, encoding.particles[1]);
            let mut k = 0;
            for a in alpha {
                for &b in &beta {
                    indices.as_mut_slice()[k] = encoding.encode((a << m) | b);
                    k += 1;
                }
            }
            indices.as_mut_slice().sort_unstable();
        } else {
            for (k, v) in indices.as_mut_slice().iter_mut().enumerate() {
                *v = k as u64;
            }
        }
        Self::assemble(ctx, n, indices, encoding.reference(), sector)
    }

    /// The basis of the sorted kets `indices` on `n` qubits: the row of `reference` and, when the
    /// register is small against the sector, the lookup table. `sector` is `false` only for the
    /// whole register.
    fn assemble(
        ctx: &Context,
        n: usize,
        indices: Buffer<u64>,
        reference: u64,
        sector: bool,
    ) -> Result<Self> {
        let d = indices.as_slice().len();
        let reference = indices
            .as_slice()
            .binary_search(&reference)
            .map_err(|_| invalid("reference absent from basis"))?;
        let register = 1usize.checked_shl(n as u32).unwrap_or(usize::MAX);
        let lookup = if sector
            && d >= 256
            && register <= d.saturating_mul(32)
            && register <= (ctx.memory_limit() / 32).saturating_div(4)
            && register <= (ctx.memory_limit() - ctx.memory_used()).saturating_div(16)
            && d < u32::MAX as usize
        {
            let mut lookup = ctx.allocate::<u32>(register)?;
            lookup.as_mut_slice().fill(u32::MAX);
            for (row, &ket) in indices.as_slice().iter().enumerate() {
                lookup.as_mut_slice()[ket as usize] = row as u32;
            }
            Some(lookup)
        } else {
            None
        };
        Ok(Self {
            context: ctx.clone(),
            n,
            indices,
            reference,
            full_register: !sector,
            lookup,
        })
    }

    /// Whether this basis is the whole `2^n` register (not a particle or symmetry sector).
    pub fn is_register(&self) -> bool {
        self.full_register
    }

    /// The kets of the symmetry sector `labels` (the number sector, or the total-number one when
    /// `spinor_total`, restricted to the reference's labels), sorted, without ever listing the
    /// number sector.
    ///
    /// Collinear: the encoding is linear over GF(2) and `(alpha << m) | beta` joins disjoint
    /// modes, so the labels add. The alpha and beta strings are sorted into classes by label, an
    /// alpha class is joined with the beta class that completes the target, and the size
    /// `sum |A_c| |B_needed(c)|` is known before the kets are allocated. Spinor: the determinants
    /// are streamed (Gosper's hack), counted, and written on a second pass.
    pub fn sector_kets(
        ctx: &Context,
        encoding: &Encoding,
        labels: &SectorLabels,
        spinor_total: bool,
    ) -> Result<Buffer<u64>> {
        let [na, nb] = encoding.particles;
        let mut scratch = Label::default();
        let mut kets;
        if spinor_total {
            let modes = encoding.modes;
            let mut count = 0usize;
            for occupation in subsets(modes, na + nb) {
                if labels.contains(encoding, occupation, &mut scratch) {
                    count += 1;
                }
            }
            kets = ctx.allocate::<u64>(count)?;
            let mut row = 0;
            for occupation in subsets(modes, na + nb) {
                if labels.contains(encoding, occupation, &mut scratch) {
                    kets.as_mut_slice()[row] = encoding.encode(occupation);
                    row += 1;
                }
            }
        } else {
            let m = encoding.modes / 2;
            let strings = choose(m, na)?
                .checked_add(choose(m, nb)?)
                .ok_or(Error::Overflow)?;
            let _lists = ctx.reserve(product(&[strings, 16])?)?;
            let mut classes = Classes {
                ctx,
                ids: HashMap::new(),
                labels: Vec::new(),
                held: Vec::new(),
            };
            let mut alpha = Vec::with_capacity(choose(m, na)?);
            for a in subsets(m, na) {
                labels.label_into(encoding, a << m, &mut scratch);
                alpha.push((classes.id(&scratch)?, a));
            }
            let mut beta = Vec::with_capacity(choose(m, nb)?);
            for b in subsets(m, nb) {
                labels.label_into(encoding, b, &mut scratch);
                beta.push((classes.id(&scratch)?, b));
            }
            alpha.sort_unstable();
            beta.sort_unstable();
            // The runs of one class in the sorted strings, and the beta run that completes it.
            let run = |list: &[(u32, u64)], id: u32| {
                let start = list.partition_point(|&(c, _)| c < id);
                start..list.partition_point(|&(c, _)| c <= id)
            };
            let mut pairs = Vec::new();
            let mut count = 0usize;
            let mut start = 0;
            while start < alpha.len() {
                let id = alpha[start].0;
                let end = start + run(&alpha[start..], id).end;
                let needed = labels.needed(classes.label(id));
                if let Some(&other) = classes.ids.get(&needed) {
                    let partner = run(&beta, other);
                    count = product(&[end - start, partner.len()])
                        .and_then(|n| count.checked_add(n).ok_or(Error::Overflow))?;
                    pairs.push((start..end, partner));
                }
                start = end;
            }
            kets = ctx.allocate::<u64>(count)?;
            let mut row = 0;
            for (alphas, betas) in pairs {
                for &(_, a) in &alpha[alphas] {
                    for &(_, b) in &beta[betas.clone()] {
                        kets.as_mut_slice()[row] = encoding.encode((a << m) | b);
                        row += 1;
                    }
                }
            }
        }
        kets.as_mut_slice().sort_unstable();
        Ok(kets)
    }

    /// The basis of the symmetry sector `labels` ([`Basis::sector_kets`]).
    pub fn in_sector(
        ctx: &Context,
        encoding: &Encoding,
        labels: &SectorLabels,
        spinor_total: bool,
    ) -> Result<Self> {
        let kets = Self::sector_kets(ctx, encoding, labels, spinor_total)?;
        Self::assemble(ctx, encoding.n_qubits(), kets, encoding.reference(), true)
    }

    /// The sector basis of `kets` on `n` qubits: strictly increasing, below `2^n`, with
    /// `reference` among them.
    pub fn from_kets(ctx: &Context, n: usize, kets: Buffer<u64>, reference: u64) -> Result<Self> {
        width(n)?;
        let sorted = kets.as_slice().windows(2).all(|w| w[0] < w[1]);
        if !sorted || kets.as_slice().last().is_some_and(|&k| k >> n != 0) {
            return Err(invalid(
                "the kets of a basis must be strictly increasing and fit the register",
            ));
        }
        Self::assemble(ctx, n, kets, reference, true)
    }
    #[inline]
    pub fn index(&self, ket: u64) -> Option<usize> {
        if self.full_register {
            return (ket < self.len() as u64).then_some(ket as usize);
        }
        if let Some(lookup) = &self.lookup {
            return lookup
                .as_slice()
                .get(usize::try_from(ket).ok()?)
                .copied()
                .filter(|&row| row != u32::MAX)
                .map(|row| row as usize);
        }
        self.indices.as_slice().binary_search(&ket).ok()
    }
    pub fn len(&self) -> usize {
        self.indices.as_slice().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn check_invariant(&self, op: &Operator) -> Result<()> {
        if op.n != self.n {
            return Err(invalid("operator basis mismatch"));
        }
        if self.full_register {
            return Ok(());
        }
        // Terms with the same flip can cancel outside the sector. Test their
        // combined amplitude, never each Pauli string separately.
        let _memory = self.context.reserve(product(&[op.terms.len(), 128])?)?;
        let mut flips = std::collections::BTreeMap::<u64, Vec<&Term>>::new();
        for term in &op.terms {
            flips.entry(term.x).or_default().push(term);
        }
        for &ket in self.indices.as_slice() {
            for (&flip, terms) in &flips {
                if self.index(ket ^ flip).is_none() {
                    let amplitude: C64 = terms.iter().map(|term| term.amplitude(ket)).sum();
                    if amplitude.norm() > 1e-11 {
                        return Err(invalid(
                            "operator does not preserve the requested particle sector",
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Generator {
    pub label: String,
    pub operator: Operator,
}
pub fn excitation_pool(
    ctx: &Context,
    encoding: &Encoding,
    singles: bool,
) -> Result<Vec<Generator>> {
    excitation_pool_filtered(ctx, encoding, singles, |_, _| true)
}

pub fn excitation_pool_filtered(
    ctx: &Context,
    encoding: &Encoding,
    singles: bool,
    mut keep: impl FnMut(&[usize], &[usize]) -> bool,
) -> Result<Vec<Generator>> {
    let m = encoding.modes / 2;
    let [na, nb] = encoding.particles;
    let occ: Vec<_> = (0..na).chain(m..m + nb).collect();
    let virt: Vec<_> = (na..m).chain(m + nb..2 * m).collect();
    let mut pool = Vec::new();
    let mut append = |label: String, ladders: &[(usize, bool)]| -> Result<()> {
        let t = encoding.monomial(ctx, ladders)?;
        let operator = t.add(ctx, &t.dagger(ctx)?, C64::new(-1., 0.))?;
        pool.push(Generator { label, operator });
        Ok(())
    };
    if singles {
        for &i in &occ {
            for &a in &virt {
                if i / m == a / m && keep(&[i], &[a]) {
                    append(format!("S({i}->{a})"), &[(a, true), (i, false)])?;
                }
            }
        }
    }
    for (ix, &i) in occ.iter().enumerate() {
        for &j in &occ[ix + 1..] {
            for (ax, &a) in virt.iter().enumerate() {
                for &b in &virt[ax + 1..] {
                    if i / m + j / m == a / m + b / m && keep(&[i, j], &[a, b]) {
                        append(
                            format!("D({i},{j}->{a},{b})"),
                            &[(a, true), (b, true), (j, false), (i, false)],
                        )?;
                    }
                }
            }
        }
    }
    Ok(pool)
}
