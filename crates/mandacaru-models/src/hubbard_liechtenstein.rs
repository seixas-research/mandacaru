//! Rotationally invariant Liechtenstein DFT+U functional with the fully-localized-limit
//! double counting (Liechtenstein, Anisimov, Zaanen, PRB 52, R5467 (1995)).
//!
//! With `p = 2l + 1` orbitals `phi_a` of one shell and Slater integrals `F^k`, the
//! Coulomb interaction tensor is
//!
//! ```text
//! v_abcd = <ab|v|cd> = sum_k F^k a_k(a,b,c,d)
//! ```
//!
//! where `a_k(a,b,c,d)` is the angular coupling tensor from [`super::hubbard_slater`].
//! The Liechtenstein interaction energy and double-counting energy are
//!
//! ```text
//! E_Hub = 0.5 * sum_abcd v_abcd [ N_ca N_db - sum_s n^s_da n^s_cb ]
//! E_dc  = 0.5 * U * N (N - 1) - 0.5 * J * sum_s N_s (N_s - 1)
//! E_U   = E_Hub - E_dc
//! ```
//!
//! where `N_ca = sum_s n^s_ca`, `N_s = Tr(n^s)`, and `N = sum_s N_s`.
//! The one-electron potential `V^s_ab = dE_U / dn^s_ba` is
//!
//! ```text
//! V^s_ab = sum_cd [ v_acbd N_dc - v_acdb n^s_dc ] - delta_ab [ U (N - 1/2) - J (N_s - 1/2) ]
//! ```
//!
//! Units are the caller's: `U`, `J`, `E_U` and `V` share one energy unit.
use super::hubbard::{self, Evaluation, Form, Hubbard, Spin};
use super::hubbard_slater::{Basis, Coupling, Ratios};
use super::invalid;
use mandacaru_math::{Buffer, Context, Real, Result};
use num_complex::{Complex, Complex64 as C64};

/// Validates that angular momentum `l` corresponds to an `s`, `p`, `d`, or `f` shell (`l = 0..=3`).
pub fn check_shell(l: usize) -> Result<usize> {
    if hubbard::shell_letter(l).is_some() {
        Ok(l)
    } else {
        Err(invalid(format!(
            "Liechtenstein functional needs an s, p, d, or f shell (l = 0..=3), got l = {l}"
        )))
    }
}

/// Interaction parameters for a Liechtenstein functional evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct Liechtenstein {
    pub u: f64,
    pub j: f64,
    pub ratios: Ratios,
}

impl Liechtenstein {
    /// Builds interaction parameters for shell `l` with `U >= 0`, `J >= 0` (`J > U` is allowed)
    /// and valid ratios (or defaults for `l`).
    pub fn new(l: usize, u: f64, j: f64, ratios: Option<Ratios>) -> Result<Self> {
        check_shell(l)?;
        if !u.is_finite() || !j.is_finite() {
            return Err(invalid("Hubbard U and J must be finite"));
        }
        if u < 0. || j < 0. {
            return Err(invalid(format!(
                "Hubbard U and J must not be negative (U = {u}, J = {j})"
            )));
        }
        let ratios = match ratios {
            Some(r) => {
                r.validate(l)?;
                r
            }
            None => Ratios::default_for(l)?,
        };
        Ok(Self { u, j, ratios })
    }

    /// True when the correction is exactly the identity (no energy, no operator).
    /// For Liechtenstein, this requires both `U = 0` and `J = 0`.
    pub fn is_inert(&self) -> bool {
        self.u == 0. && self.j == 0.
    }

    /// Evaluates the functional using a pre-allocated [`Coupling`].
    pub fn evaluate(
        &self,
        ctx: &Context,
        coupling: &Coupling,
        spin: Spin,
        channels: &[&[C64]],
    ) -> Result<Evaluation> {
        evaluate_with_coupling(ctx, self.u, self.j, coupling, &self.ratios, spin, channels)
    }

    /// Evaluates the functional building a [`Coupling`] in `basis`.
    pub fn evaluate_with_basis(
        &self,
        ctx: &Context,
        l: usize,
        basis: Basis,
        spin: Spin,
        channels: &[&[C64]],
    ) -> Result<Evaluation> {
        let coupling = Coupling::new(ctx, l, basis)?;
        self.evaluate(ctx, &coupling, spin, channels)
    }
}

/// Evaluates the Liechtenstein (FLL) functional with a given [`Coupling`] and [`Ratios`].
pub fn evaluate_with_coupling(
    ctx: &Context,
    u: f64,
    j: f64,
    coupling: &Coupling,
    ratios: &Ratios,
    spin: Spin,
    channels: &[&[C64]],
) -> Result<Evaluation> {
    let h = Hubbard::with_form(u, j, Form::Liechtenstein)?;
    evaluate_with_form_and_coupling(ctx, &h, coupling, ratios, spin, channels)
}

/// Evaluates the rotationally invariant Slater-tensor functional (`Form::Liechtenstein` with FLL
/// double counting, or `Form::Amf` with Around Mean Field double counting) with a given
/// [`Coupling`] and [`Ratios`].
pub fn evaluate_with_form_and_coupling<R: Real>(
    ctx: &Context,
    h: &Hubbard,
    coupling: &Coupling,
    ratios: &Ratios,
    spin: Spin,
    channels: &[&[Complex<R>]],
) -> Result<Evaluation<R>> {
    if !h.form.uses_slater_tensor() {
        return Err(invalid(format!(
            "Slater-tensor evaluation requires form '{}' or '{}', got '{}'",
            Form::Liechtenstein.name(),
            Form::Amf.name(),
            h.form.name()
        )));
    }
    let l = check_shell(coupling.l())?;
    ratios.validate(l)?;
    let (u, j) = (h.u, h.j);
    if !u.is_finite() || !j.is_finite() {
        return Err(invalid("Hubbard U and J must be finite"));
    }
    if u < 0. || j < 0. {
        return Err(invalid(format!(
            "Hubbard U and J must not be negative (U = {u}, J = {j})"
        )));
    }
    if channels.len() != spin.channels() {
        return Err(invalid(format!(
            "{spin:?} {} evaluation needs {} occupation matrices, got {}",
            h.form.name(),
            spin.channels(),
            channels.len()
        )));
    }
    let p = 2 * l + 1;
    for n in channels {
        let p_n = hubbard::validate(l, n)?;
        if p_n != p {
            return Err(invalid(format!(
                "occupation matrix size mismatch: got {p_n}, expected {p}"
            )));
        }
    }

    let mut potentials = Vec::with_capacity(channels.len());
    for _ in channels {
        potentials.push(ctx.allocate::<Complex<R>>(p * p)?);
    }

    let is_inert = h.is_inert();
    // The interaction tensor is built from the caller's float64 `U`, `J` and ratios (a table of
    // the run) and rounded once to the scalar of the occupations.
    let (zero, one, half) = (R::ZERO, R::ONE, R::constant(0.5));
    let (u_r, j_r) = (R::constant(u), R::constant(j));

    // Slater integrals F^k and derivative dF^k/dJ
    let integrals = coupling.integrals(u, j, ratios)?;
    let weights = coupling.j_weights()?;
    let scale = [1., ratios.f4_f2, ratios.f6_f2.unwrap_or(0.)];
    let denominator: f64 = (1..coupling.orders().len())
        .map(|i| weights[i] * scale[i - 1])
        .sum();

    let p4 = p.pow(4);
    let mut v_table = vec![0.0f64; p4];
    let mut v_j_table = vec![0.0f64; p4];
    for (i, &k) in coupling.orders().iter().enumerate() {
        let fk = integrals[i];
        let dfk = if i == 0 {
            0.
        } else {
            scale[i - 1] / denominator
        };
        let tensor = coupling.tensor(k)?;
        for idx in 0..p4 {
            v_table[idx] += fk * tensor[idx];
            v_j_table[idx] += dfk * tensor[idx];
        }
    }
    let v: Vec<R> = v_table.iter().map(|x| R::constant(*x)).collect();
    let v_j: Vec<R> = v_j_table.iter().map(|x| R::constant(*x)).collect();

    let n0 = channels[0];
    let n1 = if spin == Spin::Restricted {
        channels[0]
    } else {
        channels[1]
    };

    let mut n_s = [zero; 2];
    for a in 0..p {
        n_s[0] += n0[a * p + a].re;
        n_s[1] += n1[a * p + a].re;
    }
    let n_tot = n_s[0] + n_s[1];

    // For AMF, E_U^AMF[n] = E_Hub[n - n_bar] and V_U^AMF[n] = V_Hub[n - n_bar] identically
    // (because E_U^AMF is purely quadratic and vanishes on uniform shells n_bar = (N_s / p) I_p).
    // Evaluating on the traceless deviation eliminates O(U N^2) catastrophic cancellation.
    let (eff0, eff1): (Vec<Complex<R>>, Vec<Complex<R>>) = if h.form == Form::Amf {
        let p_f = R::constant(p as f64);
        let mean = [
            Complex::new(n_s[0] / p_f, zero),
            Complex::new(n_s[1] / p_f, zero),
        ];
        let shift = |src: &[Complex<R>], m: Complex<R>| -> Vec<Complex<R>> {
            let mut out = src.to_vec();
            for a in 0..p {
                out[a * p + a] -= m;
            }
            out
        };
        (shift(n0, mean[0]), shift(n1, mean[1]))
    } else {
        (n0.to_vec(), n1.to_vec())
    };
    let eff_ch: [&[Complex<R>]; 2] = [&eff0, &eff1];

    let mut n_total = vec![Complex::new(zero, zero); p * p];
    for idx in 0..p * p {
        n_total[idx] = eff0[idx] + eff1[idx];
    }

    let mut e_dir = zero;
    let mut de_dir_dj = zero;
    let mut e_exch = zero;
    let mut de_exch_dj = zero;

    for a in 0..p {
        for b in 0..p {
            for c in 0..p {
                for d in 0..p {
                    let idx = ((a * p + b) * p + c) * p + d;
                    let v_val = v[idx];
                    let v_j_val = v_j[idx];
                    if v_val == zero && v_j_val == zero {
                        continue;
                    }

                    // Direct: N_ca * N_db
                    let term_dir = (n_total[c * p + a] * n_total[d * p + b]).re;
                    e_dir += v_val * term_dir;
                    de_dir_dj += v_j_val * term_dir;

                    // Exchange: sum_s n^s_da * n^s_cb
                    let term_exch = (eff0[d * p + a] * eff0[c * p + b]).re
                        + (eff1[d * p + a] * eff1[c * p + b]).re;
                    e_exch += v_val * term_exch;
                    de_exch_dj += v_j_val * term_exch;
                }
            }
        }
    }

    let quad_energy = half * (e_dir - e_exch);
    let d_quad_dj = half * (de_dir_dj - de_exch_dj);

    let mut sq_eff = zero;
    for &ch in &eff_ch {
        for a in 0..p {
            for b in 0..p {
                let s = ch[a * p + b] + ch[b * p + a].conj();
                let herm = Complex::new(half * s.re, half * s.im);
                sq_eff += herm.norm_sqr();
            }
        }
    }

    let (energy, interaction, double_counting, per_u_eff, per_j, dc_pot) = match h.form {
        Form::Liechtenstein => {
            let dc = half * u_r * n_tot * (n_tot - one)
                - half * j_r * (n_s[0] * (n_s[0] - one) + n_s[1] * (n_s[1] - one));
            let d_dc_dj = -half * (n_s[0] * (n_s[0] - one) + n_s[1] * (n_s[1] - one));
            let per_u = half * (n_tot - sq_eff);
            let pot = [
                u_r * (n_tot - half) - j_r * (n_s[0] - half),
                u_r * (n_tot - half) - j_r * (n_s[1] - half),
            ];
            (
                quad_energy - dc,
                quad_energy,
                dc,
                per_u,
                d_quad_dj - d_dc_dj,
                pot,
            )
        }
        Form::Amf => {
            let p_f = R::constant(p as f64);
            let c = (u_r + R::constant(2.0 * (l as f64)) * j_r) / p_f;
            let ns2 = n_s[0] * n_s[0] + n_s[1] * n_s[1];
            let dc = half * u_r * n_tot * n_tot - half * c * ns2;
            let per_u = -half * sq_eff;
            (
                quad_energy,
                quad_energy + dc,
                dc,
                per_u,
                d_quad_dj,
                [zero; 2],
            )
        }
        Form::Dudarev => {
            return Err(invalid(
                "Slater-tensor evaluation requires form 'liechtenstein' or 'amf', got 'dudarev'",
            ));
        }
    };

    let energy = if is_inert { zero } else { energy };

    // Potential V^s_ab = sum_cd [ v_acbd N_dc - v_acdb n^s_dc ] - delta_ab * dc_pot[s]
    if !is_inert {
        for s in 0..channels.len() {
            let ns = eff_ch[s];
            let dc_diag = Complex::new(dc_pot[s], zero);
            let out = potentials[s].as_mut_slice();

            for a in 0..p {
                for b in 0..p {
                    let mut dir = Complex::new(zero, zero);
                    let mut exch = Complex::new(zero, zero);
                    for c in 0..p {
                        for d in 0..p {
                            let v_dir = v[((a * p + c) * p + b) * p + d];
                            let v_exc = v[((a * p + c) * p + d) * p + b];
                            dir += n_total[d * p + c] * v_dir;
                            exch += ns[d * p + c] * v_exc;
                        }
                    }
                    let dc = if a == b {
                        dc_diag
                    } else {
                        Complex::new(zero, zero)
                    };
                    out[a * p + b] = dir - exch - dc;
                }
            }

            // Ensure exact Hermiticity (eliminating floating-point asymmetry < 1e-16)
            for a in 0..p {
                out[a * p + a] = Complex::new(out[a * p + a].re, zero);
                for b in (a + 1)..p {
                    let s = out[a * p + b] + out[b * p + a].conj();
                    let herm = Complex::new(half * s.re, half * s.im);
                    out[a * p + b] = herm;
                    out[b * p + a] = herm.conj();
                }
            }
        }
    }

    Ok(Evaluation {
        energy,
        per_u_eff,
        per_j,
        interaction: if is_inert { zero } else { interaction },
        double_counting: if is_inert { zero } else { double_counting },
        potentials,
    })
}

/// Evaluates the rotationally invariant Slater-tensor functional (`Form::Liechtenstein` or
/// `Form::Amf`) with specified ratios and basis.
pub fn evaluate_with_form_and_ratios<R: Real>(
    ctx: &Context,
    h: &Hubbard,
    l: usize,
    ratios: &Ratios,
    basis: Basis,
    spin: Spin,
    channels: &[&[Complex<R>]],
) -> Result<Evaluation<R>> {
    let coupling = Coupling::new(ctx, l, basis)?;
    evaluate_with_form_and_coupling(ctx, h, &coupling, ratios, spin, channels)
}

/// First-order potential response `dV^sigma[dn] = V^sigma(n + dn) - V^sigma(n)` for
/// `Form::Liechtenstein` (FLL) and `Form::Amf` (Around Mean Field). Because both energies are
/// quadratic in `n`, `dV[dn]` is strictly linear in `dn` and independent of the reference `n`.
pub fn linear(
    ctx: &Context,
    h: &Hubbard,
    l: usize,
    ratios: &Ratios,
    basis: Basis,
    spin: Spin,
    delta_channels: &[&[C64]],
) -> Result<Vec<Buffer<C64>>> {
    let p = 2 * check_shell(l)?;
    let zeros = vec![C64::default(); p * p];
    let zero_refs: Vec<&[C64]> = (0..delta_channels.len())
        .map(|_| zeros.as_slice())
        .collect();
    let coupling = Coupling::new(ctx, l, basis)?;
    let moved = evaluate_with_form_and_coupling(ctx, h, &coupling, ratios, spin, delta_channels)?;
    if h.form == Form::Amf {
        // V_U^AMF(0) = 0 identically because E_U^AMF is homogeneous of degree 2.
        return Ok(moved.potentials);
    }
    let origin = evaluate_with_form_and_coupling(ctx, h, &coupling, ratios, spin, &zero_refs)?;
    let mut out = Vec::with_capacity(moved.potentials.len());
    for (m, o) in moved.potentials.iter().zip(origin.potentials.iter()) {
        let mut buf = ctx.allocate::<C64>(p * p)?;
        for (dst, (&mv, &ov)) in buf
            .as_mut_slice()
            .iter_mut()
            .zip(m.as_slice().iter().zip(o.as_slice().iter()))
        {
            *dst = mv - ov;
        }
        out.push(buf);
    }
    Ok(out)
}

/// Evaluates the Liechtenstein functional with specified ratios and basis.
pub fn evaluate_with_ratios(
    ctx: &Context,
    u: f64,
    j: f64,
    l: usize,
    ratios: &Ratios,
    basis: Basis,
    spin: Spin,
    channels: &[&[C64]],
) -> Result<Evaluation> {
    let model = Liechtenstein::new(l, u, j, Some(*ratios))?;
    model.evaluate_with_basis(ctx, l, basis, spin, channels)
}

/// Evaluates the Liechtenstein functional with default ratios and specified basis.
pub fn evaluate_with_basis(
    ctx: &Context,
    u: f64,
    j: f64,
    l: usize,
    basis: Basis,
    spin: Spin,
    channels: &[&[C64]],
) -> Result<Evaluation> {
    let ratios = Ratios::default_for(l)?;
    evaluate_with_ratios(ctx, u, j, l, &ratios, basis, spin, channels)
}

/// Evaluates the Slater-tensor functional (`Form::Liechtenstein` or `Form::Amf`) for shell `l`
/// with default ratios and `Basis::Complex`.
pub fn evaluate<R: Real>(
    ctx: &Context,
    h: &Hubbard,
    l: usize,
    spin: Spin,
    channels: &[&[Complex<R>]],
) -> Result<Evaluation<R>> {
    check_shell(l)?;
    if !h.form.uses_slater_tensor() {
        return Err(invalid(format!(
            "expected Liechtenstein or AMF functional, got {:?}",
            h.form
        )));
    }
    let ratios = Ratios::default_for(l)?;
    evaluate_with_form_and_ratios(ctx, h, l, &ratios, Basis::Complex, spin, channels)
}
