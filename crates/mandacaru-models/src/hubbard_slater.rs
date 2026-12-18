//! Slater coupling tensor of a correlated `d` or `f` shell: the angular part of the on-site
//! Coulomb interaction that the rotationally invariant (Liechtenstein) form of DFT+U needs.
//!
//! With `p = 2l + 1` orbitals `phi_a` of one shell, the interaction matrix elements are
//!
//! ```text
//! <ab|v|cd> = sum_k F^k a_k(a,b,c,d),    k = 0, 2, .., 2l
//! a_k(a,b,c,d) = c^k(a,c) c^k(d,b)
//! c^k(m,m')    = sqrt(4 pi / (2k+1)) int Y_lm* Y_{k,m-m'} Y_lm' dOmega
//! ```
//!
//! for `m_a + m_b = m_c + m_d` and zero otherwise (electron 1 carries `a, c`; electron 2
//! carries `b, d`). Each `c^k` is one Gaunt coefficient of
//! [`mandacaru_math::angular::gaunt`], so the tensor holds no radial information: the Slater
//! integrals `F^k` are inputs (see [`Coupling::integrals`]). Both bases are real-valued tensors:
//! the complex harmonics with the Condon-Shortley phase (`m = -l..l`) and the real harmonics
//! of [`mandacaru_math::angular::real`] (`m < 0` sine-like, `m > 0` cosine-like, no Condon-Shortley
//! phase). The two real conventions differ by `(-1)^|m|` per orbital; every nonzero tensor entry
//! contains an even number of orbitals of odd `|m|` (the interaction is invariant under
//! `z -> -z`), so the real-basis tensor is the same in either.
//!
//! Flat layout: entry `(a, b, c, d)` of `a_k` is at `((a p + b) p + c) p + d`, with orbital index
//! `m + l` (or the real order `m_r + l`).
//!
//! **The exchange parameter.** `J` is the fully-localized-limit consistent exchange of the
//! tensor, fixed by `E_Hub(n = 1) = E_dc` for the filled shell with `U = F^0`:
//! `J = sum_{k>=2} F^k S_k / (p (p-1))`, `S_k = sum_ab a_k(a,b,b,a)`. It is NOT the average of
//! `v_abab - v_abba` over `a != b` (the coefficients differ).
//!
//! The ratios `F^4/F^2` (and `F^6/F^2` for `f`) are fractions of the radial integrals. The
//! defaults are `d` 5/8, the usual empirical value (to verify), `f` 451/675
//! and 1001/2025 (the hydrogenic 4f ratios). Any ratio is overridable; the range
//! `0 < ratio <= 1` is an engine bound, not a literature value.
use super::hubbard::shell_letter;
use super::invalid;
use mandacaru_math::angular::gaunt;
use mandacaru_math::{Buffer, Context, Real, Result};
use num_complex::Complex;
use std::f64::consts::PI;

/// Default `F^4/F^2` of a `d` shell (the usual empirical value, to verify; the
/// hydrogenic 3d value is 15/23).
pub const D_F4_F2: f64 = 5. / 8.;
/// Default `F^4/F^2` of an `f` shell (hydrogenic 4f).
pub const F_F4_F2: f64 = 451. / 675.;
/// Default `F^6/F^2` of an `f` shell (hydrogenic 4f).
pub const F_F6_F2: f64 = 1001. / 2025.;
/// Largest accepted `F^4/F^2` or `F^6/F^2` (an engine bound).
pub const RATIO_MAX: f64 = 1.;

/// The orbital basis of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    /// `Y_lm` with the Condon-Shortley phase, `m = -l..l`.
    Complex,
    /// The real harmonics of `math::angular::real`, `m_r = -l..l`.
    Real,
}

/// Ratios of the Slater integrals, resolved: `f6_f2` is `Some` exactly for `f`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ratios {
    pub f4_f2: f64,
    pub f6_f2: Option<f64>,
}

impl Ratios {
    /// The defaults of the shell with angular momentum `l`.
    pub fn default_for(l: usize) -> Result<Self> {
        match check_shell(l)? {
            0 | 1 => Ok(Self {
                f4_f2: 0.,
                f6_f2: None,
            }),
            2 => Ok(Self {
                f4_f2: D_F4_F2,
                f6_f2: None,
            }),
            _ => Ok(Self {
                f4_f2: F_F4_F2,
                f6_f2: Some(F_F6_F2),
            }),
        }
    }
    /// The ratios of shell `l`, an override replacing its default; raises for a ratio out of
    /// range or a ratio that does not exist for shell `l` (`s`/`p` have no `F^4`/`F^6`, `d` has no `F^6`).
    pub fn new(l: usize, f4_f2: Option<f64>, f6_f2: Option<f64>) -> Result<Self> {
        let default = Self::default_for(l)?;
        if l <= 1 {
            if f4_f2.is_some() {
                return Err(invalid(format!(
                    "f4_f2 is not defined for an {} shell",
                    shell_letter(l).unwrap_or('?')
                )));
            }
            if f6_f2.is_some() {
                return Err(invalid(format!(
                    "f6_f2 is not defined for an {} shell",
                    shell_letter(l).unwrap_or('?')
                )));
            }
            return Ok(default);
        }
        let out = Self {
            f4_f2: f4_f2.unwrap_or(default.f4_f2),
            f6_f2: if l == 2 {
                f6_f2
            } else {
                Some(f6_f2.unwrap_or(F_F6_F2))
            },
        };
        out.validate(l)?;
        Ok(out)
    }
    /// Raises unless the ratios fit shell `l` and lie in `(0, RATIO_MAX]` (for `d`/`f`).
    pub fn validate(&self, l: usize) -> Result<()> {
        check_shell(l)?;
        if l <= 1 {
            if self.f4_f2 != 0. || self.f6_f2.is_some() {
                return Err(invalid(format!(
                    "Slater ratios f4_f2 and f6_f2 are not defined for an {} shell",
                    shell_letter(l).unwrap_or('?')
                )));
            }
            return Ok(());
        }
        match (l, self.f6_f2) {
            (2, Some(_)) => {
                return Err(invalid(
                    "f6_f2 is not defined for a d shell: it has Slater integrals F0, F2 and F4",
                ))
            }
            (3, None) => return Err(invalid("an f shell needs f6_f2 (F6/F2)")),
            _ => {}
        }
        for (name, value) in [("f4_f2", Some(self.f4_f2)), ("f6_f2", self.f6_f2)] {
            if let Some(v) = value {
                if !v.is_finite() || v <= 0. || v > RATIO_MAX {
                    return Err(invalid(format!(
                        "{name} must be finite and in (0, {RATIO_MAX}], got {v}"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn check_shell(l: usize) -> Result<usize> {
    shell_letter(l).map(|_| l).ok_or_else(|| {
        invalid(format!(
            "Slater coupling needs an s, p, d, or f shell (l = 0..=3), got l = {l}"
        ))
    })
}

/// The reduced coefficient `c^k(m, m')` of shell `l` (the `d`/`f` convention above), formed in
/// the scalar `R` (the Gaunt coefficient and the `4 pi / (2k + 1)` factor, whose root is rounded
/// once from its float64 literal).
pub fn reduced<R: Real>(l: usize, k: usize, m: i32, mp: i32) -> Result<R> {
    let q = m - mp;
    if m.unsigned_abs() as usize > l || mp.unsigned_abs() as usize > l {
        return Err(invalid(format!(
            "|m| exceeds l = {l} in a Slater coefficient"
        )));
    }
    if q.unsigned_abs() as usize > k {
        return Ok(R::ZERO);
    }
    let sign = if q % 2 == 0 { R::ONE } else { -R::ONE };
    let factor = R::constant(4. * PI / (2 * k + 1) as f64);
    Ok(sign * factor.root() * gaunt::<R>([l, k, l], [m, -q, mp])?)
}

/// `T[r][m]`, row-major `p x p`: the real harmonic `r` of `math::angular::real` (orders
/// `-l..l`, no Condon-Shortley phase) as `sum_m T[r][m] Y_m`, `Y_m` the complex harmonics.
/// `R_{+mu} = ((-1)^mu Y_mu + Y_-mu)/sqrt2`, `R_{-mu} = (-i (-1)^mu Y_mu + i Y_-mu)/sqrt2`.
pub fn real_coefficients<R: Real>(l: usize) -> Result<Vec<Complex<R>>> {
    let l = check_shell(l)?;
    let p = 2 * l + 1;
    let (zero, one) = (R::ZERO, R::ONE);
    let mut t = vec![Complex::new(zero, zero); p * p];
    let s = R::constant(std::f64::consts::FRAC_1_SQRT_2);
    t[l * p + l] = Complex::new(one, zero);
    for mu in 1..=l {
        let sign = if mu % 2 == 0 { one } else { -one };
        // R_{+mu} = ((-1)^mu Y_mu + Y_-mu)/sqrt2, R_{-mu} = (-i (-1)^mu Y_mu + i Y_-mu)/sqrt2
        t[(l + mu) * p + l + mu] = Complex::new(sign * s, zero);
        t[(l + mu) * p + l - mu] = Complex::new(s, zero);
        t[(l - mu) * p + l + mu] = Complex::new(zero, -sign * s);
        t[(l - mu) * p + l - mu] = Complex::new(zero, s);
    }
    Ok(t)
}

/// Rotate one index of the flat `p^4` tensor `w` (`axis` 0 is the slowest) by `coef`.
fn rotate<R: Real>(w: &mut [Complex<R>], p: usize, axis: usize, coef: &[Complex<R>]) {
    let stride = p.pow(3 - axis as u32);
    let mut line = vec![Complex::new(R::ZERO, R::ZERO); p];
    for base in 0..w.len() {
        if (base / stride) % p != 0 {
            continue;
        }
        for (r, out) in line.iter_mut().enumerate() {
            *out = (0..p)
                .map(|m| coef[r * p + m] * w[base + m * stride])
                .fold(Complex::new(-R::ZERO, -R::ZERO), |sum, x| sum + x);
        }
        for (r, value) in line.iter().enumerate() {
            w[base + r * stride] = *value;
        }
    }
}

/// The tensors `a_k` of one shell and basis, reserved from a [`Context`], formed and held in the
/// scalar `R` (float32 for a float32 calculation: no float64 table is built).
#[derive(Debug)]
pub struct Coupling<R: Real = f64> {
    l: usize,
    basis: Basis,
    orders: Vec<usize>,
    data: Buffer<R>,
}

impl<R: Real> Coupling<R> {
    /// Builds `a_k` for `k = 0, 2, .., 2l`. The stored tensors (15 KB for `d`, 77 KB for `f` at
    /// float64) and, for the real basis, one complex workspace of `p^4` entries (38 KB for `f`)
    /// are reserved before allocation; a refusal keeps nothing.
    pub fn new(ctx: &Context, l: usize, basis: Basis) -> Result<Self> {
        let l = check_shell(l)?;
        let p = 2 * l + 1;
        let orders: Vec<usize> = (0..=2 * l).step_by(2).collect();
        let size = p.pow(4);
        let mut data = ctx.allocate::<R>(orders.len() * size)?;
        let mut work = match basis {
            Basis::Real => Some(ctx.allocate::<Complex<R>>(size)?),
            Basis::Complex => None,
        };
        let t = real_coefficients::<R>(l)?;
        let conj_t: Vec<Complex<R>> = t.iter().map(|v| v.conj()).collect();
        for (index, &k) in orders.iter().enumerate() {
            let mut c = vec![R::ZERO; p * p];
            for a in 0..p {
                for b in 0..p {
                    c[a * p + b] = reduced::<R>(l, k, a as i32 - l as i32, b as i32 - l as i32)?;
                }
            }
            let out = &mut data.as_mut_slice()[index * size..(index + 1) * size];
            for a in 0..p {
                for b in 0..p {
                    for cc in 0..p {
                        for d in 0..p {
                            // the sum over q of the addition theorem leaves one term, and only
                            // when m_a + m_b = m_c + m_d
                            out[((a * p + b) * p + cc) * p + d] = if a + b == cc + d {
                                c[a * p + cc] * c[d * p + b]
                            } else {
                                R::ZERO
                            };
                        }
                    }
                }
            }
            if let Some(work) = work.as_mut() {
                let w = work.as_mut_slice();
                for (dst, src) in w.iter_mut().zip(out.iter()) {
                    *dst = Complex::new(*src, R::ZERO);
                }
                for (axis, coef) in [&conj_t, &conj_t, &t, &t].into_iter().enumerate() {
                    rotate(w, p, axis, coef);
                }
                let imag = w.iter().fold(R::ZERO, |m, v| {
                    let a = nalgebra::ComplexField::abs(v.im);
                    if a > m {
                        a
                    } else {
                        m
                    }
                });
                // a few units of the scalar's last place: `1e-12` at float64
                let bound = if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
                    R::constant(1e-12)
                } else {
                    R::constant(1e3) * R::EPS
                };
                if imag > bound {
                    return Err(invalid(format!(
                        "real-basis Slater tensor has imaginary part {:e}",
                        imag.report()
                    )));
                }
                for (dst, src) in out.iter_mut().zip(w.iter()) {
                    *dst = src.re;
                }
            }
        }
        Ok(Self {
            l,
            basis,
            orders,
            data,
        })
    }
    pub fn l(&self) -> usize {
        self.l
    }
    /// The orbital count `2l + 1`.
    pub fn p(&self) -> usize {
        2 * self.l + 1
    }
    pub fn basis(&self) -> Basis {
        self.basis
    }
    /// The multipole orders `k = 0, 2, .., 2l`, the order of every per-`k` vector.
    pub fn orders(&self) -> &[usize] {
        &self.orders
    }
    /// Bytes reserved by the stored tensors.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(self.data.as_slice())
    }
    /// The flat `p^4` tensor `a_k`; raises for a `k` that is not one of [`Self::orders`].
    pub fn tensor(&self, k: usize) -> Result<&[R]> {
        let size = self.p().pow(4);
        let index = self
            .orders
            .iter()
            .position(|&o| o == k)
            .ok_or_else(|| invalid(format!("no Slater order k = {k} for l = {}", self.l)))?;
        Ok(&self.data.as_slice()[index * size..(index + 1) * size])
    }
    /// `a_k(a, b, c, d)` for orbital indices in `0..p`.
    pub fn value(&self, k: usize, [a, b, c, d]: [usize; 4]) -> Result<R> {
        let p = self.p();
        if [a, b, c, d].iter().any(|&i| i >= p) {
            return Err(invalid(format!("orbital index out of range 0..{p}")));
        }
        Ok(self.tensor(k)?[((a * p + b) * p + c) * p + d])
    }
    fn trace(&self, k: usize, pair: impl Fn(usize, usize) -> [usize; 4]) -> Result<R> {
        let (p, t) = (self.p(), self.tensor(k)?);
        let at = |[a, b, c, d]: [usize; 4]| t[((a * p + b) * p + c) * p + d];
        Ok((0..p)
            .flat_map(|a| (0..p).map(move |b| (a, b)))
            .map(|(a, b)| at(pair(a, b)))
            .fold(-R::ZERO, |sum, x| sum + x))
    }
    /// The direct sum `sum_ab a_k(a,b,a,b)`: `p^2` for `k = 0`, zero otherwise.
    pub fn direct_sum(&self, k: usize) -> Result<R> {
        self.trace(k, |a, b| [a, b, a, b])
    }
    /// The averaged-exchange sum `S_k = sum_ab a_k(a,b,b,a) = p^2 (l k l; 0 0 0)^2`.
    pub fn exchange_sum(&self, k: usize) -> Result<R> {
        self.trace(k, |a, b| [a, b, b, a])
    }
    /// The weights `w_k` of `J = sum_k w_k F^k`, per [`Self::orders`], derived from the tensor:
    /// `w_k = (S_k - p [k = 0]) / (p (p - 1))` (the filled-shell identity; `w_0 = 0`, and for
    /// `l = 0` where `p = 1`, `[0.0]` because only `F^0` exists).
    pub fn j_weights(&self) -> Result<Vec<R>> {
        if self.l == 0 {
            return Ok(vec![R::ZERO]);
        }
        let p = R::constant(self.p() as f64);
        self.orders
            .iter()
            .map(|&k| {
                Ok((self.exchange_sum(k)? - if k == 0 { p } else { R::ZERO }) / (p * (p - R::ONE)))
            })
            .collect()
    }
    /// `J` of the Slater integrals `f` (per [`Self::orders`], eV or any one unit).
    pub fn exchange_j(&self, f: &[R]) -> Result<R> {
        if f.len() != self.orders.len() || f.iter().any(|v| !v.is_finite_value() || *v < R::ZERO) {
            return Err(invalid(format!(
                "Slater integrals must be {} finite non-negative values (F0, F2, ..), got {f:?}",
                self.orders.len()
            )));
        }
        Ok(self
            .j_weights()?
            .iter()
            .zip(f)
            .map(|(w, f)| *w * *f)
            .fold(-R::ZERO, |sum, x| sum + x))
    }
    /// The Slater integrals `F^k` (per [`Self::orders`]) of `U = F^0`, `J` and the ratios:
    /// `F^2 = J / sum_{k>=2} w_k r_k` with `r_2 = 1`; raises for a negative or non-finite `U`
    /// or `J`, and for ratios that do not fit the shell.
    pub fn integrals(&self, u: R, j: R, ratios: &Ratios) -> Result<Vec<R>> {
        ratios.validate(self.l)?;
        if !u.is_finite_value() || u < R::ZERO || !j.is_finite_value() || j < R::ZERO {
            return Err(invalid(format!(
                "U and J must be finite and non-negative for a Slater shell, got U = {u}, J = {j}"
            )));
        }
        let mut out = vec![u];
        if self.orders.len() > 1 {
            let weights = self.j_weights()?;
            let scale = [
                R::ONE,
                R::constant(ratios.f4_f2),
                R::constant(ratios.f6_f2.unwrap_or(0.)),
            ];
            let denominator = (1..self.orders.len())
                .map(|i| weights[i] * scale[i - 1])
                .fold(-R::ZERO, |sum, x| sum + x);
            let f2 = j / denominator;
            out.extend((1..self.orders.len()).map(|i| f2 * scale[i - 1]));
        }
        Ok(out)
    }
}
