//! Spin-orbital RDMs in physicists' notation, evaluated in occupation space. Every quantity is of
//! the real type `T` of the state (`Complex<T>` amplitudes).
use super::{
    amplitude::{finite, Scalar},
    Basis, Encoding,
};
use mandacaru_math::{product, Buffer, Context, Error, Result};
use num_complex::Complex;

fn ladder<T: Scalar>(n: usize, mut ket: u64, factors: &[(usize, bool)]) -> Option<(u64, T)> {
    let mut sign = T::ONE;
    for &(j, creation) in factors.iter().rev() {
        let mask = 1u64 << (n - 1 - j);
        if (ket & mask != 0) == creation {
            return None;
        }
        if j > 0 && (ket >> (n - j)).count_ones() % 2 != 0 {
            sign = -sign;
        }
        ket ^= mask;
    }
    Some((ket, sign))
}
fn expectation<T: Scalar>(
    encoding: &Encoding,
    basis: &Basis,
    state: &[Complex<T>],
    factors: &[(usize, bool)],
) -> Complex<T> {
    let mut value = Complex::<T>::default();
    for (&index, amplitude) in basis.indices.as_slice().iter().zip(state) {
        if let Some((target, sign)) = ladder::<T>(encoding.modes, encoding.decode(index), factors) {
            let encoded = encoding.encode(target);
            // Reduced registers represent only the fixed parity subspace.
            if encoding.decode(encoded) != target {
                continue;
            }
            if let Some(row) = basis.index(encoded) {
                value += state[row].conj() * *amplitude * sign;
            }
        }
    }
    value
}
pub struct Rdms<T: Scalar = f64> {
    pub one: Buffer<Complex<T>>,
    pub two: Option<Buffer<Complex<T>>>,
}
/// Spin-summed spatial density matrices without allocating a spin-orbital
/// four-index tensor. Occupied annihilators and allowed empty creators are
/// enumerated once per determinant, rather than scanning every zero RDM term.
pub struct SpatialRdms<T: Scalar = f64> {
    pub m: usize,
    pub one: Buffer<Complex<T>>,
    pub two: Buffer<Complex<T>>,
}
pub fn spatial_rdms<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    basis: &Basis,
    state: &[Complex<T>],
) -> Result<SpatialRdms<T>> {
    if basis.n != encoding.n_qubits() {
        return Err(Error::Invalid(
            "the basis is a tapered register: lift the state to the fermionic register first"
                .into(),
        ));
    }
    if encoding.modes % 2 != 0 || state.len() != basis.len() || !finite(state) {
        return Err(Error::Invalid(
            "spatial RDMs need a finite state in an even spin-blocked register".into(),
        ));
    }
    let n = encoding.modes;
    let m = n / 2;
    let mut one = ctx.allocate::<Complex<T>>(product(&[m, m])?)?;
    let mut two = ctx.allocate::<Complex<T>>(product(&[m, m, m, m])?)?;
    let locate = |occupation| {
        let encoded = encoding.encode(occupation);
        if encoding.decode(encoded) != occupation {
            None
        } else {
            basis.index(encoded)
        }
    };
    for (&index, &amplitude) in basis.indices.as_slice().iter().zip(state) {
        if amplitude == Complex::default() {
            continue;
        }
        let ket = encoding.decode(index);
        for r in 0..n {
            let Some((first, sign_r)) = ladder::<T>(n, ket, &[(r, false)]) else {
                continue;
            };
            let spin_r = r / m * m;
            for p in spin_r..spin_r + m {
                if let Some((target, sign_p)) = ladder::<T>(n, first, &[(p, true)]) {
                    if let Some(row) = locate(target) {
                        one.as_mut_slice()[(p % m) * m + r % m] +=
                            state[row].conj() * amplitude * (sign_r * sign_p);
                    }
                }
            }
            for s in 0..n {
                let Some((second, sign_s)) = ladder::<T>(n, first, &[(s, false)]) else {
                    continue;
                };
                let spin_s = s / m * m;
                for q in spin_s..spin_s + m {
                    let Some((third, sign_q)) = ladder::<T>(n, second, &[(q, true)]) else {
                        continue;
                    };
                    for p in spin_r..spin_r + m {
                        if let Some((target, sign_p)) = ladder::<T>(n, third, &[(p, true)]) {
                            if let Some(row) = locate(target) {
                                let at = (((p % m) * m + q % m) * m + r % m) * m + s % m;
                                two.as_mut_slice()[at] += state[row].conj()
                                    * amplitude
                                    * (sign_r * sign_s * sign_q * sign_p);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(SpatialRdms { m, one, two })
}
pub fn rdms<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    basis: &Basis,
    state: &[Complex<T>],
    two_body: bool,
) -> Result<Rdms<T>> {
    if basis.n != encoding.n_qubits() {
        return Err(Error::Invalid(
            "the basis is a tapered register: lift the state to the fermionic register first"
                .into(),
        ));
    }
    if state.len() != basis.len() || !finite(state) {
        return Err(Error::Invalid(
            "RDM state must be finite and match the basis".into(),
        ));
    }
    let n = encoding.modes;
    let mut one = ctx.allocate::<Complex<T>>(product(&[n, n])?)?;
    let mut two = if two_body {
        Some(ctx.allocate::<Complex<T>>(product(&[n, n, n, n])?)?)
    } else {
        None
    };
    for p in 0..n {
        for q in 0..n {
            one.as_mut_slice()[p * n + q] =
                expectation(encoding, basis, state, &[(p, true), (q, false)]);
            if let Some(two) = two.as_mut() {
                if p != q {
                    for r in 0..n {
                        for s in 0..n {
                            if r != s {
                                two.as_mut_slice()[((p * n + q) * n + r) * n + s] = expectation(
                                    encoding,
                                    basis,
                                    state,
                                    &[(p, true), (q, true), (s, false), (r, false)],
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Rdms { one, two })
}

/// The spin-orbital transition density matrices of a register whose modes are not spin-blocked (a
/// spinor model: each mode is a two-component spinor), `one[p*n+q] = <bra| a+_p a_q |ket>` and
/// `two[((p*n+q)*n+r)*n+s] = <bra| a+_p a+_q a_s a_r |ket>` over the `n = encoding.modes` modes.
/// With `bra == ket` they are [`rdms`]. One pass over the determinants of `ket`, one partial: the
/// memory is `n^2 + n^4` amplitudes whatever the thread count (the spin-summed
/// [`spatial_transition_rdms`] holds one partial per worker).
pub fn spin_orbital_transition_rdms<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    basis: &Basis,
    bra: &[Complex<T>],
    ket: &[Complex<T>],
) -> Result<Rdms<T>> {
    if basis.n != encoding.n_qubits() {
        return Err(Error::Invalid(
            "the basis is a tapered register: lift the state to the fermionic register first"
                .into(),
        ));
    }
    if bra.len() != basis.len() || ket.len() != basis.len() || !finite(bra) || !finite(ket) {
        return Err(Error::Invalid(
            "transition RDMs need two finite states in one register".into(),
        ));
    }
    let n = encoding.modes;
    let mut one = ctx.allocate::<Complex<T>>(product(&[n, n])?)?;
    let mut two = ctx.allocate::<Complex<T>>(product(&[n, n, n, n])?)?;
    let locate = |occupation| {
        let encoded = encoding.encode(occupation);
        if encoding.decode(encoded) != occupation {
            None
        } else {
            basis.index(encoded)
        }
    };
    for (column, &index) in basis.indices.as_slice().iter().enumerate() {
        let amplitude = ket[column];
        if amplitude == Complex::default() {
            continue;
        }
        let determinant = encoding.decode(index);
        for r in 0..n {
            let Some((first, sign_r)) = ladder::<T>(n, determinant, &[(r, false)]) else {
                continue;
            };
            for p in 0..n {
                if let Some((target, sign_p)) = ladder::<T>(n, first, &[(p, true)]) {
                    if let Some(row) = locate(target) {
                        one.as_mut_slice()[p * n + r] +=
                            bra[row].conj() * amplitude * (sign_r * sign_p);
                    }
                }
            }
            for s in 0..n {
                let Some((second, sign_s)) = ladder::<T>(n, first, &[(s, false)]) else {
                    continue;
                };
                for q in 0..n {
                    let Some((third, sign_q)) = ladder::<T>(n, second, &[(q, true)]) else {
                        continue;
                    };
                    for p in 0..n {
                        if let Some((target, sign_p)) = ladder::<T>(n, third, &[(p, true)]) {
                            if let Some(row) = locate(target) {
                                two.as_mut_slice()[((p * n + q) * n + r) * n + s] += bra[row]
                                    .conj()
                                    * amplitude
                                    * (sign_r * sign_s * sign_q * sign_p);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Rdms {
        one,
        two: Some(two),
    })
}

/// Determinant columns per fixed chunk of the transition RDMs: the unit whose partial matrices
/// are added in order, independent of the thread count.
pub const RDM_CHUNK: usize = 4096;

/// The spin-summed spatial transition density matrices `one[p*m+q] = <bra| E_pq |ket>` and
/// `two[((p*m+q)*m+r)*m+s] = sum_st <bra| a+_ps a+_qt a_st a_rs |ket>` in one pass over `ket`'s
/// determinants, split over the context's threads. With `bra == ket` they are
/// [`spatial_rdms`] (up to the order of the sums).
pub fn spatial_transition_rdms<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    basis: &Basis,
    bra: &[Complex<T>],
    ket: &[Complex<T>],
) -> Result<SpatialRdms<T>> {
    if basis.n != encoding.n_qubits() {
        return Err(Error::Invalid(
            "the basis is a tapered register: lift the state to the fermionic register first"
                .into(),
        ));
    }
    if encoding.modes % 2 != 0
        || bra.len() != basis.len()
        || ket.len() != basis.len()
        || !finite(bra)
        || !finite(ket)
    {
        return Err(Error::Invalid(
            "transition RDMs need two finite states in one even spin-blocked register".into(),
        ));
    }
    let n = encoding.modes;
    let m = n / 2;
    let (m2, m4) = (product(&[m, m])?, product(&[m, m, m, m])?);
    let workers = ctx
        .width()
        .max(1)
        .min(basis.len().div_ceil(RDM_CHUNK).max(1));
    let _memory = ctx.reserve(product(&[
        workers,
        m2 + m4,
        std::mem::size_of::<Complex<T>>(),
    ])?)?;
    let locate = |occupation| {
        let encoded = encoding.encode(occupation);
        if encoding.decode(encoded) != occupation {
            None
        } else {
            basis.index(encoded)
        }
    };
    let indices = basis.indices.as_slice();
    let block = |start: usize, end: usize| -> (Vec<Complex<T>>, Vec<Complex<T>>) {
        let (mut one, mut two) = (
            vec![Complex::<T>::default(); m2],
            vec![Complex::<T>::default(); m4],
        );
        for column in start..end {
            let amplitude = ket[column];
            if amplitude == Complex::default() {
                continue;
            }
            let determinant = encoding.decode(indices[column]);
            for r in 0..n {
                let Some((first, sign_r)) = ladder::<T>(n, determinant, &[(r, false)]) else {
                    continue;
                };
                let spin_r = r / m * m;
                for p in spin_r..spin_r + m {
                    if let Some((target, sign_p)) = ladder::<T>(n, first, &[(p, true)]) {
                        if let Some(row) = locate(target) {
                            one[(p % m) * m + r % m] +=
                                bra[row].conj() * amplitude * (sign_r * sign_p);
                        }
                    }
                }
                for s in 0..n {
                    let Some((second, sign_s)) = ladder::<T>(n, first, &[(s, false)]) else {
                        continue;
                    };
                    let spin_s = s / m * m;
                    for q in spin_s..spin_s + m {
                        let Some((third, sign_q)) = ladder::<T>(n, second, &[(q, true)]) else {
                            continue;
                        };
                        for p in spin_r..spin_r + m {
                            if let Some((target, sign_p)) = ladder::<T>(n, third, &[(p, true)]) {
                                if let Some(row) = locate(target) {
                                    let at = (((p % m) * m + q % m) * m + r % m) * m + s % m;
                                    two[at] += bra[row].conj()
                                        * amplitude
                                        * (sign_r * sign_s * sign_q * sign_p);
                                }
                            }
                        }
                    }
                }
            }
        }
        (one, two)
    };
    // The columns form fixed chunks of `RDM_CHUNK`, whatever the thread count; each chunk sums
    // from zero and the chunks are added in order, `workers` at a time: the matrices are the same
    // on any number of threads (one partial per worker rounded differently).
    let block = &block;
    let chunks = basis.len().div_ceil(RDM_CHUNK).max(1);
    let range = |c: usize| (c * RDM_CHUNK, ((c + 1) * RDM_CHUNK).min(basis.len()));
    let mut one = ctx.allocate::<Complex<T>>(m2)?;
    let mut two = ctx.allocate::<Complex<T>>(m4)?;
    for wave in (0..chunks).step_by(workers) {
        let last = (wave + workers).min(chunks);
        let parts: Vec<(Vec<Complex<T>>, Vec<Complex<T>>)> = if last - wave == 1 {
            let (start, end) = range(wave);
            vec![block(start, end)]
        } else {
            ctx.run(|| {
                mandacaru_kernels::runtime::run_tasks((wave..last).map(|c| {
                    let (start, end) = range(c);
                    move || block(start, end)
                }))
            })
        };
        for (o, t) in &parts {
            for (a, b) in one.as_mut_slice().iter_mut().zip(o) {
                *a += b;
            }
            for (a, b) in two.as_mut_slice().iter_mut().zip(t) {
                *a += b;
            }
        }
    }
    Ok(SpatialRdms { m, one, two })
}

/// Expectation value `<psi | S^2 | psi> / <psi | psi>` in spin-blocked occupation space (`alpha`
/// in modes `0..m`, `beta` in modes `m..2m`).
///
/// Uses $\hat{S}^2 = \hat{S}_- \hat{S}_+ + \hat{S}_z(\hat{S}_z + 1)$ so
/// $\langle \hat{S}^2 \rangle = (\|\hat{S}_+ |\psi\rangle\|^2 + \langle \psi | \hat{S}_z(\hat{S}_z + 1) | \psi \rangle) / \langle \psi | \psi \rangle$,
/// remaining exact and nonnegative even when `basis` restricts to a fixed `(N_alpha, N_beta)`
/// sector.
pub fn spin_squared<T: Scalar>(
    ctx: &Context,
    encoding: &Encoding,
    basis: &Basis,
    state: &[Complex<T>],
) -> Result<T> {
    if basis.n != encoding.n_qubits() {
        return Err(Error::Invalid(
            "the basis is a tapered register: lift the state to the fermionic register first"
                .into(),
        ));
    }
    if encoding.modes % 2 != 0 || state.len() != basis.len() || !finite(state) {
        return Err(Error::Invalid(
            "spin expectation needs a finite state in an even spin-blocked register".into(),
        ));
    }
    let n = encoding.modes;
    let m = n / 2;
    let beta_mask = (1u64 << m) - 1;
    let nnz = state.iter().filter(|a| **a != Complex::default()).count();
    let _memory = ctx.reserve(product(&[nnz.max(1), m.max(1), 24])?)?;
    let mut s_plus: Vec<(u64, Complex<T>)> = Vec::new();
    let mut norm_sqr = T::ZERO;
    let mut diag = T::ZERO;
    for (&index, &amplitude) in basis.indices.as_slice().iter().zip(state) {
        if amplitude == Complex::default() {
            continue;
        }
        let weight = amplitude.norm_sqr();
        norm_sqr += weight;
        let ket = encoding.decode(index);
        let n_alpha = T::constant((ket >> m).count_ones() as f64);
        let n_beta = T::constant((ket & beta_mask).count_ones() as f64);
        let sz = T::constant(0.5) * (n_alpha - n_beta);
        diag += weight * sz * (sz + T::ONE);
        for p in 0..m {
            if let Some((target, sign)) = ladder::<T>(n, ket, &[(p, true), (m + p, false)]) {
                s_plus.push((target, amplitude * sign));
            }
        }
    }
    if norm_sqr <= T::ZERO {
        return Err(Error::Invalid(
            "spin expectation needs a nonzero state".into(),
        ));
    }
    s_plus.sort_unstable_by_key(|&(ket, _)| ket);
    let mut s_plus_norm_sqr = T::ZERO;
    let mut i = 0usize;
    while i < s_plus.len() {
        let target = s_plus[i].0;
        let mut sum = s_plus[i].1;
        i += 1;
        while i < s_plus.len() && s_plus[i].0 == target {
            sum += s_plus[i].1;
            i += 1;
        }
        s_plus_norm_sqr += sum.norm_sqr();
    }
    Ok((diag + s_plus_norm_sqr) / norm_sqr)
}

/// Electronic transition dipole vector `<bra | r_a | ket>` (Bohr) from the spin-summed spatial
/// one-body transition RDM (`one[p*m + q] = <bra | E_pq | ket>`) and the `(3, m, m)` Cartesian
/// position integrals `<p | r_a | q>`.
pub fn transition_dipole<T: Scalar>(
    one_trdm: &[Complex<T>],
    position_integrals: &[Complex<T>],
    m: usize,
) -> Result<[Complex<T>; 3]> {
    if m == 0
        || one_trdm.len() != product(&[m, m])?
        || position_integrals.len() != product(&[3, m, m])?
    {
        return Err(Error::Invalid(
            "transition_dipole needs an (m, m) transition RDM and (3, m, m) position integrals"
                .into(),
        ));
    }
    let mut dipole = [Complex::<T>::default(); 3];
    for (axis, slot) in dipole.iter_mut().enumerate() {
        let r_block = &position_integrals[axis * m * m..(axis + 1) * m * m];
        let mut acc = Complex::<T>::default();
        for p in 0..m {
            for q in 0..m {
                acc += one_trdm[p * m + q] * r_block[p * m + q];
            }
        }
        *slot = acc;
    }
    Ok(dipole)
}

/// Length-gauge electric-dipole oscillator strength $f = \frac{2}{3} \Delta E |\mu_{0n}|^2$
/// (dimensionless, $\Delta E$ in Hartree and $\mu_{0n}$ in atomic units / e Bohr).
pub fn oscillator_strength<T: Scalar>(delta_energy_ha: T, dipole_bohr: [Complex<T>; 3]) -> T {
    let mu_sqr = dipole_bohr
        .iter()
        .map(|c| c.norm_sqr())
        .fold(-T::ZERO, |sum, term| sum + term);
    T::constant(2. / 3.) * delta_energy_ha * mu_sqr
}
