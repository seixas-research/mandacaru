use crate::{amplitude, bit, invalid, width, Amplitude, Encoding, Operator, Term};
use mandacaru_math::{product, Buffer, Context, Error, Result, C64};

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
        let reference = indices
            .as_slice()
            .binary_search(&encoding.reference())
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
