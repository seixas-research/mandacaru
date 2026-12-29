//! Bare finite-$\mathbf{q}$ moving-basis atomic perturbations for all-electron `NAO-AE` DFPT.
//!
//! For a monochromatic displacement wave $\delta\mathbf{R}_{\mathbf{T},\kappa} =
//! u_{\kappa\alpha}(\mathbf{q}) e^{i\mathbf{q}\cdot\mathbf{T}} \hat{\mathbf{e}}_\alpha$,
//! computes on the ground-state `Solid<f64>` atom-centered grid:
//! 1. Exact moving-basis first-order overlap matrices $S^{(1),\text{bra}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$
//!    and $S^{(1),\text{ket}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$,
//! 2. Bare first-order Hamiltonian $H^{(1),\text{bare}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k}) =
//!    T^{(1),\text{basis}} + V_{\text{eff}}^{(1),\text{basis}} + \langle \chi^{\mathbf{k}+\mathbf{q}} | \delta V_{\text{ext},\kappa\alpha}(\mathbf{q}) | \chi^{\mathbf{k}} \rangle$,
//! 3. Complex $\mathbf{q}$-modulated external nuclear potential derivative $\delta V_{\text{ext},\kappa\alpha}(\mathbf{r}; \mathbf{q})$,
//! 4. Exact moving-basis Pulay density $\delta\rho^{\text{basis}}_{\kappa\alpha}(\mathbf{r}; \mathbf{q})$
//!    and its spatial gradient $\nabla \delta\rho^{\text{basis}}$ (for GGA),
//! 5. Exact Ewald ion–ion pair dynamical matrix $\Phi^{\text{ion,pair}}_{\kappa'\beta,\kappa\alpha}(\mathbf{q})$,
//! 6. Exact cross-basis second-order bare matrix $\Phi^{\text{cross-basis}}_{\kappa'\beta,\kappa\alpha}(\mathbf{q})$.
//!
//! All purely on-site ($\kappa'=\kappa$, same-cell) second derivatives (including the $1/r^3$
//! nuclear cusp Hessian and same-orbital 2nd derivatives) are strictly $\mathbf{q}$-independent
//! and are eliminated identically by the $\mathbf{q}=\mathbf{0}$ acoustic sum rule anchor.

use super::super::ewald::{ALPHA, GCUT, NUCLEAR_REACH};
use super::super::grid::PeriodicGrid;
use super::super::solid::{Solid, State};
use crate::invalid;
use crate::real::MolecularReal;
use mandacaru_basis::{Basis, RadialMemo};
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

pub(super) type CMat<R = f64> = DMatrix<Complex<R>>;

/// A complex number from its `f64` geometry, rounded once into `R`.
pub(super) fn rounded<R: MolecularReal>(re: f64, im: f64) -> Complex<R> {
    Complex::new(R::constant(re), R::constant(im))
}

pub(super) fn czero<R: MolecularReal>() -> Complex<R> {
    Complex::new(R::ZERO, R::ZERO)
}

/// The force-constant terms cancel by five to six orders of magnitude (the on-site ones against
/// the Gamma anchor), so at float32 each matrix is carried as a sum of two float32 matrices:
/// `low` holds the rounding errors of the additions that formed `high`. At float64 `low` is zero.
#[derive(Clone)]
pub(super) struct Carried<R: MolecularReal> {
    pub high: CMat<R>,
    pub low: CMat<R>,
}

impl<R: MolecularReal> Carried<R> {
    pub(super) fn zeros(n: usize) -> Self {
        Self {
            high: CMat::zeros(n, n),
            low: CMat::zeros(n, n),
        }
    }

    /// `self[at] += x`.
    pub(super) fn add(&mut self, at: (usize, usize), x: Complex<R>) {
        add_carrying(&mut self.high[at], &mut self.low[at], x);
    }

    /// `self += other`, element by element.
    pub(super) fn merge(&mut self, other: &Self) {
        for (i, (&high, &low)) in other.high.iter().zip(other.low.iter()).enumerate() {
            add_carrying(&mut self.high[i], &mut self.low[i], high);
            self.low[i] += low;
        }
    }

    /// `(self + other) / 2`.
    pub(super) fn mean(&self, other: &Self) -> Self {
        let mut sum = self.clone();
        sum.merge(other);
        let half = rounded::<R>(0.5, 0.0);
        Self {
            high: sum.high * half,
            low: sum.low * half,
        }
    }

    /// The Hermitian part.
    pub(super) fn hermitian(&self) -> Self {
        let half = rounded::<R>(0.5, 0.0);
        let mut low = &self.low + self.low.adjoint();
        if R::TOLERANCE_UNIT > R::ZERO {
            // The rounding errors of `high + high^H` below.
            let n = self.high.nrows();
            for row in 0..n {
                for col in 0..n {
                    let mut sum = self.high[(row, col)];
                    add_carrying(&mut sum, &mut low[(row, col)], self.high[(col, row)].conj());
                }
            }
        }
        Self {
            high: (&self.high + self.high.adjoint()) * half,
            low: low * half,
        }
    }

    /// The single matrix in the run's precision.
    pub(super) fn value(&self) -> CMat<R> {
        if R::TOLERANCE_UNIT > R::ZERO {
            &self.high + &self.low
        } else {
            self.high.clone()
        }
    }
}

/// `*total += x`; at float32 the rounding error of that addition is collected in `*low`
/// (two-sum, in float32 arithmetic alone), at float64 it is the plain sum.
#[inline]
pub(super) fn add_carrying<R: MolecularReal>(
    total: &mut Complex<R>,
    low: &mut Complex<R>,
    x: Complex<R>,
) {
    if R::TOLERANCE_UNIT > R::ZERO {
        let two_sum = |a: R, b: R| {
            let sum = a + b;
            let bv = sum - a;
            (sum, (a - (sum - bv)) + (b - bv))
        };
        let (re, error_re) = two_sum(total.re, x.re);
        let (im, error_im) = two_sum(total.im, x.im);
        *total = Complex::new(re, im);
        low.re += error_re;
        low.im += error_im;
    } else {
        *total += x;
    }
}

/// Chunk size for streaming grid-point evaluation of Bloch orbitals + gradients + Hessians.
const DFPT_CHUNK: usize = 128;

/// Symmetric 6-component Hessian index map: `(0,0)->0, (0,1)->1, (0,2)->2, (1,1)->3, (1,2)->4, (2,2)->5`.
#[inline]
fn hess_idx(a: usize, b: usize) -> usize {
    let (i, j) = if a <= b { (a, b) } else { (b, a) };
    match (i, j) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

/// Real-space sparse orbital evaluations (`value`, `grad[3]`, `hess[6]`) on one grid chunk.
struct ChunkOrbitals<R> {
    len: usize,
    translations: Vec<[i32; 3]>,
    entries: Vec<(u32, u32, u32, R, [R; 3], [R; 6])>,
}

/// Evaluates real-space NAO orbitals, gradients, and Hessians once per grid chunk.
fn eval_chunk_orbitals<R: MolecularReal>(
    grid: &PeriodicGrid<R>,
    basis: &Basis,
    by_atom: &[Vec<usize>],
    atom_centers: &[[f64; 3]],
    largest: &[f64],
    radii: &[f64],
    pts: &[usize],
) -> Result<ChunkOrbitals<R>> {
    let mut trans_map: std::collections::HashMap<[i32; 3], u32> = std::collections::HashMap::new();
    let mut translations: Vec<[i32; 3]> = Vec::new();
    let mut entries = Vec::new();
    let mut memo = RadialMemo::<R>::default();
    for (col, &g) in pts.iter().enumerate() {
        let p = grid.points[g];
        for (at, orbs) in by_atom.iter().enumerate() {
            if orbs.is_empty() {
                continue;
            }
            let center = atom_centers[at];
            let delta: [f64; 3] = std::array::from_fn(|k| p[k] - center[k]);
            for t in grid.cell.translations_around(delta, largest[at]) {
                let q: [f64; 3] = std::array::from_fn(|k| p[k] - t.vector[k]);
                let mut tid: Option<u32> = None;
                for &o in orbs {
                    let orb = &basis.orbitals[o];
                    let d2: f64 = (0..3).map(|k| (q[k] - orb.center[k]).powi(2)).sum();
                    if d2 > radii[o] * radii[o] {
                        continue;
                    }
                    let trans = *tid.get_or_insert_with(|| {
                        *trans_map.entry(t.n).or_insert_with(|| {
                            let id = translations.len() as u32;
                            translations.push(t.n);
                            id
                        })
                    });
                    let qr = q.map(R::constant);
                    let val = orb.evaluate_with_in(qr, &mut memo);
                    let Some((gr, hs)) = orb.derivatives_in(qr) else {
                        return Err(invalid(
                            "DFPT requires second derivatives (Hessian) of the NAO basis functions",
                        ));
                    };
                    let h6 = [hs[0][0], hs[0][1], hs[0][2], hs[1][1], hs[1][2], hs[2][2]];
                    entries.push((col as u32, o as u32, trans, val, gr, h6));
                }
            }
        }
    }
    Ok(ChunkOrbitals {
        len: pts.len(),
        translations,
        entries,
    })
}

/// Projected Bloch values (`m x len`), gradients (`[3][m x len]`), and Hessians (`[6][m x len]`)
/// at one fractional k-point on a chunk.
struct ChunkBloch<R: MolecularReal> {
    val: CMat<R>,
    grad: [CMat<R>; 3],
    hess: [CMat<R>; 6],
}

fn project_chunk_bloch<R: MolecularReal>(
    chunk: &ChunkOrbitals<R>,
    m: usize,
    k_frac: [f64; 3],
) -> ChunkBloch<R> {
    let n = chunk.len;
    let phases: Vec<Complex<R>> = chunk
        .translations
        .iter()
        .map(|t| {
            let a = 2.0
                * PI
                * (k_frac[0] * t[0] as f64 + k_frac[1] * t[1] as f64 + k_frac[2] * t[2] as f64);
            rounded(a.cos(), a.sin())
        })
        .collect();
    let mut val = CMat::<R>::zeros(m, n);
    let mut grad: [CMat<R>; 3] = std::array::from_fn(|_| CMat::zeros(m, n));
    let mut hess: [CMat<R>; 6] = std::array::from_fn(|_| CMat::zeros(m, n));
    for &(col, orb, tid, v, gr, h6) in &chunk.entries {
        let ph = phases[tid as usize];
        let (r, c) = (orb as usize, col as usize);
        val[(r, c)] += ph * v;
        for a in 0..3 {
            grad[a][(r, c)] += ph * gr[a];
        }
        for s in 0..6 {
            hess[s][(r, c)] += ph * h6[s];
        }
    }
    ChunkBloch { val, grad, hess }
}

/// Exact $\mathbf{q}$-modulated derivative of the electron-nuclear potential energy
/// $\delta V_{\text{ext},\kappa\alpha}(\mathbf{r}_g; \mathbf{q})$ at every grid point `g`,
/// for every atom `kappa` and Cartesian axis `alpha`.
///
/// Convention: $v_{\text{ext}}(\mathbf{r}) = -\sum_{\mathbf{T},\kappa} Z_\kappa / |\mathbf{r} - \mathbf{R}_\kappa - \mathbf{T}|$
/// (attractive, negative). Shifting $\mathbf{R}_{\mathbf{T},\kappa}$ by $+e^{i\mathbf{q}\cdot\mathbf{T}}\hat{\mathbf{e}}_\alpha$
/// yields a Bloch-modulated perturbation transforming as $e^{+i\mathbf{q}\cdot\mathbf{L}}$.
/// At $\mathbf{q} = \mathbf{0}$, equals `-solid.es.nuclear_fields[kappa][g][alpha]`.
pub(super) fn dv_ext_wave<R: MolecularReal>(
    solid: &Solid<R>,
    q_frac: [f64; 3],
) -> Vec<[Vec<Complex<R>>; 3]> {
    let grid = &solid.grid;
    let cell = &grid.cell;
    let n_atoms = grid.rules.len();
    let n_pts = grid.len();
    let z = &solid.charges;
    let sa = ALPHA.sqrt();
    let q_cart: [f64; 3] = std::array::from_fn(|c| (0..3).map(|i| q_frac[i] * cell.b[i][c]).sum());
    let qn = (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt();
    let bound = GCUT.sqrt() + qn;
    let half = cell.half_space(bound * bound);

    // Build full K = G + q list with 1e-12 < |K|^2 <= GCUT
    let mut kvecs: Vec<[f64; 3]> = Vec::new();
    let mut push_k = |n: [i32; 3]| {
        let g: [f64; 3] = std::array::from_fn(|c| (0..3).map(|i| n[i] as f64 * cell.b[i][c]).sum());
        let k: [f64; 3] = std::array::from_fn(|c| g[c] + q_cart[c]);
        let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        if k2 > 1e-12 && k2 <= GCUT {
            kvecs.push(k);
        }
    };
    push_k([0, 0, 0]);
    for (n, _) in &half {
        push_k(*n);
        push_k([-n[0], -n[1], -n[2]]);
    }

    // Precompute reciprocal coefficients per (K, atom): +i * (4 pi Z_a / (Omega K^2)) e^{-K^2/(4 alpha)} e^{-i K.R_a}
    // Note: multiplied by K_alpha and e^{+i K.r} at each grid point.
    let recip_coeff: Vec<Vec<Complex<R>>> = kvecs
        .iter()
        .map(|k| {
            let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
            let f = 4.0 * PI / (cell.volume * k2) * (-k2 / (4.0 * ALPHA)).exp();
            grid.rules
                .iter()
                .enumerate()
                .map(|(a, rule)| {
                    let ph =
                        -(k[0] * rule.center[0] + k[1] * rule.center[1] + k[2] * rule.center[2]);
                    // +i * f * Z_a * e^{-i K.R_a}
                    rounded::<R>(0.0, f * z[a]) * rounded::<R>(ph.cos(), ph.sin())
                })
                .collect()
        })
        .collect();

    let per_point: Vec<Vec<[Complex<R>; 3]>> = (0..n_pts)
        .into_par_iter()
        .map(|g| {
            let p = grid.points[g];
            let mut out = vec![[czero::<R>(); 3]; n_atoms];
            // Real-space short-range erfc part
            for (a, rule) in grid.rules.iter().enumerate() {
                if z[a] == 0.0 {
                    continue;
                }
                let delta: [f64; 3] = std::array::from_fn(|c| p[c] - rule.center[c]);
                for t in cell.translations_around(delta, NUCLEAR_REACH) {
                    let dvec: [f64; 3] = std::array::from_fn(|c| delta[c] - t.vector[c]);
                    let d = (dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]).sqrt();
                    if d < NUCLEAR_REACH && d > 1e-12 {
                        let f = R::constant(-z[a])
                            * (R::constant(sa * d).erfc() / R::constant(d * d)
                                + R::constant(2.0 * (ALPHA / PI).sqrt())
                                    * R::constant((-ALPHA * d * d).exp())
                                    / R::constant(d));
                        let q_dot_t = q_cart[0] * t.vector[0]
                            + q_cart[1] * t.vector[1]
                            + q_cart[2] * t.vector[2];
                        let ph = rounded::<R>(q_dot_t.cos(), q_dot_t.sin());
                        let factor = ph * (f / R::constant(d));
                        for alpha in 0..3 {
                            out[a][alpha] += factor * R::constant(dvec[alpha]);
                        }
                    }
                }
            }
            // Reciprocal-space smooth Gaussian part
            for (ik, k) in kvecs.iter().enumerate() {
                let kr = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
                let e_kr = rounded::<R>(kr.cos(), kr.sin());
                let coeffs = &recip_coeff[ik];
                for a in 0..n_atoms {
                    let base = coeffs[a] * e_kr;
                    for alpha in 0..3 {
                        out[a][alpha] += base * R::constant(k[alpha]);
                    }
                }
            }
            out
        })
        .collect();

    let mut result: Vec<[Vec<Complex<R>>; 3]> = (0..n_atoms)
        .map(|_| std::array::from_fn(|_| vec![czero(); n_pts]))
        .collect();
    for g in 0..n_pts {
        for a in 0..n_atoms {
            for alpha in 0..3 {
                result[a][alpha][g] = per_point[g][a][alpha];
            }
        }
    }
    result
}

/// Exact $\mathbf{q}$-dependent Ewald ion–ion pair dynamical matrix
/// $\Phi^{\text{ion,pair}}_{\kappa'\beta,\kappa\alpha}(\mathbf{q})$ (Ha / Bohr²),
/// excluding the strictly $\mathbf{q}$-independent on-site ($\kappa'=\kappa$) terms which are
/// cancelled identically by the $\mathbf{q}=\mathbf{0}$ ASR anchor.
pub(super) fn ewald_ion_pair_matrix<R: MolecularReal>(
    solid: &Solid<R>,
    q_frac: [f64; 3],
) -> CMat<R> {
    let grid = &solid.grid;
    let cell = &grid.cell;
    let n_atoms = grid.rules.len();
    let dim = 3 * n_atoms;
    let z = &solid.charges;
    let sa = ALPHA.sqrt();
    let mut phi = CMat::zeros(dim, dim);

    let q_cart: [f64; 3] = std::array::from_fn(|c| (0..3).map(|i| q_frac[i] * cell.b[i][c]).sum());
    let qn = (q_cart[0] * q_cart[0] + q_cart[1] * q_cart[1] + q_cart[2] * q_cart[2]).sqrt();
    let bound = GCUT.sqrt() + qn;
    let half = cell.half_space(bound * bound);

    // 1. Reciprocal-space pair sum over K = G + q != 0:
    // +(4 pi / Omega) Z_{k'} Z_k (K_beta K_alpha / K^2) e^{-K^2/(4 alpha)} e^{i K.(R_{k'} - R_k)}
    let mut kvecs: Vec<[f64; 3]> = Vec::new();
    let mut push_k = |n: [i32; 3]| {
        let g: [f64; 3] = std::array::from_fn(|c| (0..3).map(|i| n[i] as f64 * cell.b[i][c]).sum());
        let k: [f64; 3] = std::array::from_fn(|c| g[c] + q_cart[c]);
        let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        if k2 > 1e-12 && k2 <= GCUT {
            kvecs.push(k);
        }
    };
    push_k([0, 0, 0]);
    for (n, _) in &half {
        push_k(*n);
        push_k([-n[0], -n[1], -n[2]]);
    }
    for k in &kvecs {
        let k2 = k[0] * k[0] + k[1] * k[1] + k[2] * k[2];
        let pref = 4.0 * PI / (cell.volume * k2) * (-k2 / (4.0 * ALPHA)).exp();
        for kp in 0..n_atoms {
            for ka in 0..n_atoms {
                let dr: [f64; 3] =
                    std::array::from_fn(|c| grid.rules[kp].center[c] - grid.rules[ka].center[c]);
                let angle = k[0] * dr[0] + k[1] * dr[1] + k[2] * dr[2];
                let fac =
                    rounded::<R>(angle.cos(), angle.sin()) * R::constant(pref * z[kp] * z[ka]);
                for beta in 0..3 {
                    for alpha in 0..3 {
                        phi[(3 * kp + beta, 3 * ka + alpha)] +=
                            fac * R::constant(k[beta] * k[alpha]);
                    }
                }
            }
        }
    }

    // 2. Real-space pair sum over R = R_{k'} + T - R_k != 0:
    // -Z_{k'} Z_k H_{beta, alpha}(R) e^{-i q.T}
    let two_root = 2.0 * (ALPHA / PI).sqrt();
    for kp in 0..n_atoms {
        for ka in 0..n_atoms {
            if z[kp] == 0.0 || z[ka] == 0.0 {
                continue;
            }
            // delta = R_{k'} - R_k; we want R = R_{k'} + T - R_k = delta - (-T)
            let delta: [f64; 3] =
                std::array::from_fn(|c| grid.rules[kp].center[c] - grid.rules[ka].center[c]);
            for t in cell.translations_around(delta, NUCLEAR_REACH) {
                // t.vector is -T so r = delta - t.vector = R_{k'} + T - R_k; thus T = -t.vector
                let r: [f64; 3] = std::array::from_fn(|c| delta[c] - t.vector[c]);
                let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                if d < 1e-9 || d >= NUCLEAR_REACH {
                    continue;
                }
                let erfc_d = R::constant(sa * d).erfc();
                let exp_d = R::constant((-ALPHA * d * d).exp());
                let d2 = d * d;
                let d3 = R::constant(d2 * d);
                let d2 = R::constant(d2);
                let two_root_r = R::constant(two_root);
                let f1_over_r = -(erfc_d / d3 + two_root_r * exp_d / d2);
                let f2_minus_f1r = R::constant(3.0) * erfc_d / d3
                    + R::constant(3.0 * two_root) * exp_d / d2
                    + R::constant(2.0 * ALPHA * two_root) * exp_d;
                // e^{-i q.T} = e^{+i q.t.vector}
                let angle =
                    q_cart[0] * t.vector[0] + q_cart[1] * t.vector[1] + q_cart[2] * t.vector[2];
                let ph = rounded::<R>(angle.cos(), angle.sin()) * R::constant(-z[kp] * z[ka]);
                for beta in 0..3 {
                    for alpha in 0..3 {
                        let diag = if beta == alpha { f1_over_r } else { R::ZERO };
                        let h_ba = f2_minus_f1r * (R::constant(r[beta] * r[alpha]) / d2) + diag;
                        phi[(3 * kp + beta, 3 * ka + alpha)] += ph * h_ba;
                    }
                }
            }
        }
    }

    phi
}

/// Complete bare moving-basis perturbation data for one phonon wavevector $\mathbf{q}$.
pub(super) struct BarePerturbation<R: MolecularReal> {
    pub n_atoms: usize,
    pub nk: usize,
    pub m: usize,
    /// `s1_bra[3*kappa + alpha][ik]` ($m \times m$): $-\delta_{\text{at}(\mu),\kappa}\langle \partial_\alpha\chi_\mu^{\mathbf{k}}|\chi_\nu^{\mathbf{k}}\rangle$.
    pub s1_bra: Vec<Vec<CMat<R>>>,
    /// `s1_ket[3*kappa + alpha][ik]` ($m \times m$): $-\delta_{\text{at}(\nu),\kappa}\langle \chi_\mu^{\mathbf{k}+\mathbf{q}}|\partial_\alpha\chi_\nu^{\mathbf{k}+\mathbf{q}}\rangle$.
    pub s1_ket: Vec<Vec<CMat<R>>>,
    /// Total first-order overlap $S^{(1)} = S^{(1),\text{bra}} + S^{(1),\text{ket}}$.
    pub s1: Vec<Vec<CMat<R>>>,
    /// Bare first-order Hamiltonian $H^{(1),\text{bare}}_{\kappa\alpha}(\mathbf{k}+\mathbf{q}, \mathbf{k})$
    /// (`[3*kappa + alpha][ik]`).
    pub h1_bare: Vec<Vec<CMat<R>>>,
    /// External nuclear potential derivative $\delta V_{\text{ext},\kappa\alpha}(\mathbf{r}_g; \mathbf{q})$
    /// (`[3*kappa + alpha][g]`).
    #[allow(dead_code)]
    pub dv_ext: Vec<Vec<Complex<R>>>,
    /// Moving-basis Pulay density $\delta\rho^{\text{basis}}_{\kappa\alpha}(\mathbf{r}_g; \mathbf{q})$
    /// (`[3*kappa + alpha][g]`).
    pub drho_basis: Vec<Vec<Complex<R>>>,
    /// Spatial gradient of moving-basis Pulay density $\nabla\delta\rho^{\text{basis}}$ (empty for LDA).
    pub dgrad_basis: Vec<[Vec<Complex<R>>; 3]>,
    /// Exact Ewald ion–ion pair dynamical matrix $\Phi^{\text{ion,pair}}(\mathbf{q})$.
    pub phi_ion_pair: CMat<R>,
    /// Exact cross-basis second-order bare matrix $\Phi^{\text{cross-basis}}(\mathbf{q})$.
    pub phi_cross_basis: Carried<R>,
    /// Exact basis-density × external-potential cross term
    /// $\int [\delta\rho^{\text{basis},\lambda}_{\mathbf{q}}]^* \delta V_{\text{ext},\mu}(\mathbf{q}) + \text{h.c.}$.
    pub phi_basis_ext: Carried<R>,
}

/// Build all bare moving-basis perturbation matrices and densities for wavevector `q_frac`
/// on a spin-restricted unreduced `Solid<f64>` ground state.
///
/// `kq_data`: `(k_plus_q_fracs, coeffs_kq, evals_kq, occs_kq)` — when `q` is commensurate with
/// the SCF mesh, these simply index into the existing `state` arrays; for arbitrary off-mesh `q`,
/// the caller supplies the NSCF-diagonalized Bloch states at $\{\mathbf{k} + \mathbf{q}\}$.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_bare_perturbation<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    basis: &Basis,
    q_frac: [f64; 3],
    k_fracs: &[[f64; 3]],
    k_weights: &[R],
    coeffs_k: &[CMat<R>],
    evals_k: &[Vec<R>],
    occs_k: &[Vec<R>],
    kq_fracs: &[[f64; 3]],
    coeffs_kq: &[CMat<R>],
    evals_kq: &[Vec<R>],
    occs_kq: &[Vec<R>],
    need_grad: bool,
) -> Result<BarePerturbation<R>> {
    let grid = &solid.grid;
    let n_atoms = grid.rules.len();
    let n_pert = 3 * n_atoms;
    let nk = k_fracs.len();
    let m = solid.m();
    let n_pts = grid.len();

    // Per-atom orbital index lists and radii
    let mut by_atom = vec![Vec::new(); n_atoms];
    let mut radii = Vec::with_capacity(m);
    let mut largest = vec![0.0_f64; n_atoms];
    for (o, orb) in basis.orbitals.iter().enumerate() {
        by_atom[orb.atom].push(o);
        let r = match &orb.radial {
            mandacaru_basis::Radial::Numerical(t) => t.radius(),
            mandacaru_basis::Radial::Tabulated(t) => {
                t.knots.as_slice().last().copied().unwrap_or(0.0)
            }
            _ => 20.0,
        };
        radii.push(r);
        largest[orb.atom] = largest[orb.atom].max(r);
    }
    let atom_centers: Vec<[f64; 3]> = grid.rules.iter().map(|r| r.center).collect();
    let func_atom = &solid.function_atom;

    // Ground-state density matrices D(k), W(k) and D(k+q), W(k+q) in AO basis:
    // rho(r) = sum_k w_k sum_{mu,nu} D_{mu,nu}(k) conj(chi_mu^k(r)) chi_nu^k(r)
    // where D_{mu,nu}(k) = sum_p f_{pk} conj(C_{mu,p}(k)) C_{nu,p}(k) = (C F C^H)^T
    // Wait: using M = C F C^H (Hermitian), M_{nu,mu} = D_{mu,nu} => conj(chi_mu) D_{mu,nu} chi_nu = sum_p f_p |psi_p|^2!
    let negligible = R::constant(1e-15);
    let half = R::constant(0.5);
    let tiny_pair = R::constant(1e-36);
    let tiny_density = R::constant(1e-34);
    let make_dw = |c: &CMat<R>, e: &[R], f: &[R]| -> (CMat<R>, CMat<R>) {
        let mut d = CMat::zeros(m, m);
        let mut w = CMat::zeros(m, m);
        for p in 0..c.ncols() {
            let fp = f[p];
            if fp.mag() <= negligible {
                continue;
            }
            let fep = fp * e[p];
            for nu in 0..m {
                let c_nu = c[(nu, p)];
                for mu in 0..m {
                    let prod = c[(mu, p)].conj() * c_nu;
                    d[(mu, nu)] += prod * fp;
                    w[(mu, nu)] += prod * fep;
                }
            }
        }
        (d, w)
    };
    let dw_k: Vec<(CMat<R>, CMat<R>)> = (0..nk)
        .map(|ik| make_dw(&coeffs_k[ik], &evals_k[ik], &occs_k[ik]))
        .collect();
    let dw_kq: Vec<(CMat<R>, CMat<R>)> = (0..nk)
        .map(|ik| make_dw(&coeffs_kq[ik], &evals_kq[ik], &occs_kq[ik]))
        .collect();

    // External nuclear potential derivative delta V_ext(r; q)
    let dv_ext_nested = dv_ext_wave(solid, q_frac);
    let mut dv_ext = Vec::with_capacity(n_pert);
    for a in 0..n_atoms {
        for alpha in 0..3 {
            dv_ext.push(dv_ext_nested[a][alpha].clone());
        }
    }

    // Ground-state effective scalar potential v_s(g) = v_nuc + v_H + v_xc_scalar
    // and GGA vector potential u_xc(g) (if present) and ZORA kinetic kernel k_g
    let has_vec = state.vector.first().is_some_and(|v| v[0].len() == n_pts);
    let has_zora = !solid.kernel.is_empty();
    let v_scalar: Vec<R> = (0..n_pts)
        .map(|g| solid.es.nuclear[g] + state.hartree[g] + state.scalar[0][g])
        .collect();

    // q-modulated ZORA kernel derivative dK_{kappa, alpha}(r_g; q) when atomic ZORA is active
    let dk_zora: Vec<Vec<Complex<R>>> = if has_zora {
        let q_cart: [f64; 3] =
            std::array::from_fn(|c| (0..3).map(|i| q_frac[i] * grid.cell.b[i][c]).sum());
        let mut out = vec![vec![czero::<R>(); n_pts]; n_pert];
        let per_pt: Vec<Vec<Complex<R>>> = (0..n_pts)
            .into_par_iter()
            .map(|g| {
                let p = grid.points[g];
                // `mandacaru_basis::zora_kernel_slope` in the scalar of the run.
                let kernel = solid.kernel[g];
                let slope = kernel * kernel / R::constant(mandacaru_basis::TWO_C2);
                let mut row = vec![czero::<R>(); n_pert];
                for at in 0..n_atoms {
                    let Some(Some(pot)) = basis.zora.get(at) else {
                        continue;
                    };
                    let center = grid.rules[at].center;
                    let delta: [f64; 3] = std::array::from_fn(|c| p[c] - center[c]);
                    for t in grid.cell.translations_around(delta, pot.radius()) {
                        let image: [f64; 3] = std::array::from_fn(|c| center[c] + t.vector[c]);
                        let (_, dv) = mandacaru_basis::zora_source(pot, p, image);
                        let q_dot_t = q_cart[0] * t.vector[0]
                            + q_cart[1] * t.vector[1]
                            + q_cart[2] * t.vector[2];
                        let ph = rounded::<R>(q_dot_t.cos(), q_dot_t.sin()) * (-slope);
                        for alpha in 0..3 {
                            row[3 * at + alpha] += ph * R::constant(dv[alpha]);
                        }
                    }
                }
                row
            })
            .collect();
        for g in 0..n_pts {
            for p in 0..n_pert {
                out[p][g] = per_pt[g][p];
            }
        }
        out
    } else {
        vec![]
    };

    // Stream over grid chunks in parallel to accumulate:
    // - s1_bra, s1_ket, h1_bare (per pert, per k)
    // - drho_basis, dgrad_basis (per pert, per g)
    // - phi_cross_basis (n_pert x n_pert)
    let n_chunks = n_pts.div_ceil(DFPT_CHUNK);
    let chunk_results: Result<Vec<_>> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| -> Result<_> {
            let first = ci * DFPT_CHUNK;
            let end = (first + DFPT_CHUNK).min(n_pts);
            let count = end - first;
            let pts: Vec<usize> = (first..end).collect();
            let chunk =
                eval_chunk_orbitals(grid, basis, &by_atom, &atom_centers, &largest, &radii, &pts)?;

            let mut loc_s1_bra = vec![vec![CMat::zeros(m, m); nk]; n_pert];
            let mut loc_s1_ket = vec![vec![CMat::zeros(m, m); nk]; n_pert];
            let mut loc_h1_bare = vec![vec![CMat::zeros(m, m); nk]; n_pert];
            let mut loc_drho = vec![vec![czero::<R>(); count]; n_pert];
            let mut loc_dtau = if has_zora {
                vec![vec![czero::<R>(); count]; n_pert]
            } else {
                vec![]
            };
            let mut loc_dgrad: Vec<[Vec<Complex<R>>; 3]> = if need_grad {
                (0..n_pert)
                    .map(|_| std::array::from_fn(|_| vec![czero(); count]))
                    .collect()
            } else {
                vec![]
            };
            let mut loc_phi_cross = Carried::zeros(n_pert);

            for ik in 0..nk {
                let wk = k_weights[ik];
                let bk = project_chunk_bloch(&chunk, m, k_fracs[ik]);
                let bkq = project_chunk_bloch(&chunk, m, kq_fracs[ik]);
                let (dk, wk_mat) = (&dw_k[ik].0, &dw_k[ik].1);
                let (dkq, wkq_mat) = (&dw_kq[ik].0, &dw_kq[ik].1);

                // Precompute band-contracted helpers at each point in the chunk for fast Pulay density
                // Term 1 of drho_basis: -sum_{mu in kappa, nu} D_{mu,nu}(k) [chi_nu^k]* [d_a chi_mu^{k+q}]
                //   wait: check D_{mu,nu} ordering!
                //   rho(r) = sum_{mu,nu} D_{mu,nu}(k) conj(chi_mu^k) chi_nu^k
                //   Differentiating ket chi_nu (with +i q.T_2 -> chi_nu^{k+q}):
                //     -delta_{at(nu),kappa} D_{mu,nu}(k) conj(chi_mu^k) (d_a chi_nu^{k+q})
                //   Differentiating bra conj(chi_mu) (with +i q.T_1 -> conj(chi_mu^{k-q})):
                //     shifted k -> k+q gives:
                //     -delta_{at(mu),kappa} D_{mu,nu}(k+q) conj(d_a chi_mu^k) chi_nu^{k+q}!
                //   Check Bloch phase of BOTH terms under r -> r + L:
                //     Term 1: conj(e^{i k.L}) e^{i(k+q).L} = e^{+i q.L}
                //     Term 2: conj(e^{i k.L}) e^{i(k+q).L} = e^{+i q.L}
                //   Check q=0, sum over kappa:
                //     -sum_{mu,nu} D_{mu,nu}(k) [ conj(chi_mu) d_a chi_nu + conj(d_a chi_mu) chi_nu ] = -d_a rho(r)!
                //   EXACT!!

                // Contract v_left[nu] = sum_mu D_{mu,nu}(k) conj(chi_mu^k) and v_right[mu] = sum_nu D_{mu,nu}(k+q) chi_nu^{k+q}
                // Matrix form (over chunk cols c = 0..count):
                // L_k = D(k)^T * conj(bk.val)  -> shape (m, count), entry (nu, c) = sum_mu D_{mu,nu}(k) conj(chi_mu^k(c))
                // R_kq = D(k+q) * bkq.val      -> shape (m, count), entry (mu, c) = sum_nu D_{mu,nu}(k+q) chi_nu^{k+q}(c)
                let bk_val_conj = bk.val.map(|z| z.conj());
                let l_k = dk.transpose() * &bk_val_conj;
                let r_kq = dkq * &bkq.val;

                let (dl_k, dr_kq) = if need_grad || has_zora {
                    let dl: [CMat<R>; 3] = std::array::from_fn(|g_ax| {
                        let cconj = bk.grad[g_ax].map(|z| z.conj());
                        dk.transpose() * cconj
                    });
                    let dr: [CMat<R>; 3] = std::array::from_fn(|g_ax| dkq * &bkq.grad[g_ax]);
                    (Some(dl), Some(dr))
                } else {
                    (None, None)
                };

                for c in 0..count {
                    let g = first + c;
                    let wg = solid.weight[g];
                    let vs = v_scalar[g];
                    let kg = if has_zora { solid.kernel[g] } else { R::ONE };
                    let uxc: [R; 3] = if has_vec {
                        [
                            state.vector[0][0][g],
                            state.vector[0][1][g],
                            state.vector[0][2][g],
                        ]
                    } else {
                        [R::ZERO; 3]
                    };

                    // Accumulate drho_basis and dgrad_basis
                    for mu in 0..m {
                        let kappa = func_atom[mu];
                        let lv = l_k[(mu, c)];
                        let rv = r_kq[(mu, c)];
                        for alpha in 0..3 {
                            let p = 3 * kappa + alpha;
                            let dchi_kq = bkq.grad[alpha][(mu, c)];
                            let dchi_k_conj = bk.grad[alpha][(mu, c)].conj();
                            loc_drho[p][c] -= (lv * dchi_kq + rv * dchi_k_conj) * wk;
                            if let (Some(dl), Some(dr)) = (&dl_k, &dr_kq) {
                                for gam in 0..3 {
                                    let h_kq = bkq.hess[hess_idx(alpha, gam)][(mu, c)];
                                    let h_k_conj = bk.hess[hess_idx(alpha, gam)][(mu, c)].conj();
                                    if need_grad {
                                        let dg = dl[gam][(mu, c)] * dchi_kq
                                            + lv * h_kq
                                            + dr[gam][(mu, c)] * dchi_k_conj
                                            + rv * h_k_conj;
                                        loc_dgrad[p][gam][c] -= dg * wk;
                                    }
                                    if has_zora {
                                        // dtau_basis = -0.5 * sum_gam (dl_gam * h_kq + dr_gam * h_k_conj)
                                        loc_dtau[p][c] -= (dl[gam][(mu, c)] * h_kq
                                            + dr[gam][(mu, c)] * h_k_conj)
                                            * (half * wk);
                                    }
                                }
                            }
                        }
                    }

                    // Accumulate s1_bra, s1_ket, h1_bare for all (mu, nu)
                    for mu in 0..m {
                        let ka_mu = func_atom[mu];
                        let chi_kq_mu_c = bkq.val[(mu, c)].conj();
                        let g_kq_mu_c: [Complex<R>; 3] =
                            std::array::from_fn(|a| bkq.grad[a][(mu, c)].conj());
                        let g_k_mu_c: [Complex<R>; 3] =
                            std::array::from_fn(|a| bk.grad[a][(mu, c)].conj());

                        for nu in 0..m {
                            let ka_nu = func_atom[nu];
                            let chi_k_nu = bk.val[(nu, c)];
                            let g_k_nu: [Complex<R>; 3] =
                                std::array::from_fn(|a| bk.grad[a][(nu, c)]);
                            let g_kq_nu: [Complex<R>; 3] =
                                std::array::from_fn(|a| bkq.grad[a][(nu, c)]);

                            // 1. External nuclear potential matrix element <chi_mu^{k+q} | dv_ext | chi_nu^k>
                            let pair_ext = chi_kq_mu_c * chi_k_nu * wg;
                            if pair_ext.norm_sqr() > tiny_pair {
                                for p in 0..n_pert {
                                    loc_h1_bare[p][ik][(mu, nu)] += pair_ext * dv_ext[p][g];
                                }
                            }
                            if has_zora {
                                let grad_pair = (g_kq_mu_c[0] * g_k_nu[0]
                                    + g_kq_mu_c[1] * g_k_nu[1]
                                    + g_kq_mu_c[2] * g_k_nu[2])
                                    * (half * wg);
                                if grad_pair.norm_sqr() > tiny_pair {
                                    for p in 0..n_pert {
                                        loc_h1_bare[p][ik][(mu, nu)] += grad_pair * dk_zora[p][g];
                                    }
                                }
                            }

                            // 2. Bra moving-basis terms (atom ka_mu): evaluated at (k, k)
                            //    S1_bra = -w_g [d_a chi_mu^k]* chi_nu^k
                            //    T1_bra = -0.5 * w_g * k_g * sum_gam [d_gam d_a chi_mu^k]* [d_gam chi_nu^k]
                            //    V1_bra = -w_g * vs * [d_a chi_mu^k]* chi_nu^k
                            //             -w_g * sum_gam uxc[gam] * ([d_gam d_a chi_mu^k]* chi_nu^k + [d_a chi_mu^k]* [d_gam chi_nu^k])
                            for alpha in 0..3 {
                                let p_mu = 3 * ka_mu + alpha;
                                let dchi_mu_c = g_k_mu_c[alpha];
                                let ds_bra = dchi_mu_c * (-wg) * chi_k_nu;
                                loc_s1_bra[p_mu][ik][(mu, nu)] += ds_bra;
                                let mut dh_bra = ds_bra * vs;
                                for gam in 0..3 {
                                    let h_mu_c = bk.hess[hess_idx(alpha, gam)][(mu, c)].conj();
                                    dh_bra -= h_mu_c * g_k_nu[gam] * (half * wg * kg);
                                    if has_vec {
                                        dh_bra -= (h_mu_c * chi_k_nu + dchi_mu_c * g_k_nu[gam])
                                            * (wg * uxc[gam]);
                                    }
                                }
                                loc_h1_bare[p_mu][ik][(mu, nu)] += dh_bra;
                            }

                            // 3. Ket moving-basis terms (atom ka_nu): evaluated at (k+q, k+q)
                            for alpha in 0..3 {
                                let p_nu = 3 * ka_nu + alpha;
                                let dchi_nu = g_kq_nu[alpha];
                                let ds_ket = chi_kq_mu_c * dchi_nu * (-wg);
                                loc_s1_ket[p_nu][ik][(mu, nu)] += ds_ket;
                                let mut dh_ket = ds_ket * vs;
                                for gam in 0..3 {
                                    let h_nu = bkq.hess[hess_idx(alpha, gam)][(nu, c)];
                                    dh_ket -= g_kq_mu_c[gam] * h_nu * (half * wg * kg);
                                    if has_vec {
                                        dh_ket -= (g_kq_mu_c[gam] * dchi_nu + chi_kq_mu_c * h_nu)
                                            * (wg * uxc[gam]);
                                    }
                                }
                                loc_h1_bare[p_nu][ik][(mu, nu)] += dh_ket;
                            }

                            // 4. Cross-basis 2nd derivative (one deriv on bra mu, one on ket nu):
                            //    (a) bra on ka_mu (with -q -> p_row = (ka_mu, beta)), ket on ka_nu (with +q -> p_col = (ka_nu, alpha)):
                            //        weighted by D_{mu,nu}(k+q) and -W_{mu,nu}(k+q) evaluated at k+q!
                            //        Wait: check sign & k-point!
                            //        D^{(0)}_{(T1 mu),(T2 nu)} = sum_k w_k e^{-i k.T1} e^{+i k.T2} D_{mu,nu}(k).
                            //        Bra derivative u_{k'b}(-q) brings (-1) e^{-i q.T1}; ket u_{ka}(+q) brings (-1) e^{+i q.T2}.
                            //        Product of phases: e^{-i(k+q).T1} e^{+i(k+q).T2} -> Bloch functions at k+q,
                            //        multiplied by D_{mu,nu}(k)!!
                            //        CHECK: (-1)*(-1) = +1!
                            //    (b) bra on ka_mu (with +q -> p_col = (ka_mu, alpha)), ket on ka_nu (with -q -> p_row = (ka_nu, beta)):
                            //        bra brings e^{+i q.T1}, ket brings e^{-i q.T2} -> e^{-i(k-q).T1} e^{+i(k-q).T2}.
                            //        Shifting k -> k+q: Bloch functions at k, multiplied by D_{mu,nu}(k+q)!!
                            let d_k_mn = dk[(mu, nu)] * wk;
                            let w_k_mn = wk_mat[(mu, nu)] * wk;
                            let d_kq_mn = dkq[(mu, nu)] * wk;
                            let w_kq_mn = wkq_mat[(mu, nu)] * wk;
                            if d_k_mn.norm_sqr() > tiny_density || w_k_mn.norm_sqr() > tiny_density
                            {
                                for beta in 0..3 {
                                    let p_row = 3 * ka_mu + beta;
                                    let db_mu_c = g_kq_mu_c[beta];
                                    for alpha in 0..3 {
                                        let p_col = 3 * ka_nu + alpha;
                                        let da_nu = g_kq_nu[alpha];
                                        let s2 = db_mu_c * wg * da_nu;
                                        let mut h2 = s2 * vs;
                                        for gam in 0..3 {
                                            let hb_c =
                                                bkq.hess[hess_idx(beta, gam)][(mu, c)].conj();
                                            let ha = bkq.hess[hess_idx(alpha, gam)][(nu, c)];
                                            h2 += hb_c * ha * (half * wg * kg);
                                            if has_vec {
                                                h2 +=
                                                    (hb_c * da_nu + db_mu_c * ha) * (wg * uxc[gam]);
                                            }
                                        }
                                        loc_phi_cross
                                            .add((p_row, p_col), d_k_mn * h2 - w_k_mn * s2);
                                    }
                                }
                            }
                            if d_kq_mn.norm_sqr() > tiny_density
                                || w_kq_mn.norm_sqr() > tiny_density
                            {
                                for alpha in 0..3 {
                                    let p_col = 3 * ka_mu + alpha;
                                    let da_mu_c = g_k_mu_c[alpha];
                                    for beta in 0..3 {
                                        let p_row = 3 * ka_nu + beta;
                                        let db_nu = g_k_nu[beta];
                                        let s2 = da_mu_c * wg * db_nu;
                                        let mut h2 = s2 * vs;
                                        for gam in 0..3 {
                                            let ha_c =
                                                bk.hess[hess_idx(alpha, gam)][(mu, c)].conj();
                                            let hb = bk.hess[hess_idx(beta, gam)][(nu, c)];
                                            h2 += ha_c * hb * (half * wg * kg);
                                            if has_vec {
                                                h2 +=
                                                    (ha_c * db_nu + da_mu_c * hb) * (wg * uxc[gam]);
                                            }
                                        }
                                        loc_phi_cross
                                            .add((p_row, p_col), d_kq_mn * h2 - w_kq_mn * s2);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Ok((
                first,
                loc_s1_bra,
                loc_s1_ket,
                loc_h1_bare,
                loc_drho,
                loc_dtau,
                loc_dgrad,
                loc_phi_cross,
            ))
        })
        .collect();

    let mut s1_bra = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut s1_ket = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut h1_bare = vec![vec![CMat::zeros(m, m); nk]; n_pert];
    let mut drho_basis = vec![vec![czero::<R>(); n_pts]; n_pert];
    let mut dtau_basis = if has_zora {
        vec![vec![czero::<R>(); n_pts]; n_pert]
    } else {
        vec![]
    };
    let mut dgrad_basis: Vec<[Vec<Complex<R>>; 3]> = if need_grad {
        (0..n_pert)
            .map(|_| std::array::from_fn(|_| vec![czero(); n_pts]))
            .collect()
    } else {
        vec![]
    };
    let mut phi_cross_basis = Carried::zeros(n_pert);

    for (first, sb, sk, hb, dr, dt, dg, pc) in chunk_results? {
        for p in 0..n_pert {
            for ik in 0..nk {
                s1_bra[p][ik] += &sb[p][ik];
                s1_ket[p][ik] += &sk[p][ik];
                h1_bare[p][ik] += &hb[p][ik];
            }
            let len = dr[p].len();
            drho_basis[p][first..first + len].copy_from_slice(&dr[p]);
            if has_zora {
                dtau_basis[p][first..first + len].copy_from_slice(&dt[p]);
            }
            if need_grad {
                for gam in 0..3 {
                    dgrad_basis[p][gam][first..first + len].copy_from_slice(&dg[p][gam]);
                }
            }
        }
        phi_cross_basis.merge(&pc);
    }

    let s1: Vec<Vec<CMat<R>>> = (0..n_pert)
        .map(|p| (0..nk).map(|ik| &s1_bra[p][ik] + &s1_ket[p][ik]).collect())
        .collect();

    // Basis-density x external-potential (+ ZORA basis-tau x dK_zora) cross term
    let mut phi_basis_ext = Carried::zeros(n_pert);
    for pr in 0..n_pert {
        for pc in 0..n_pert {
            let mut sum = czero::<R>();
            let mut low = czero::<R>();
            for g in 0..n_pts {
                let wg = solid.weight[g];
                let pulay = (drho_basis[pr][g].conj() * dv_ext[pc][g]
                    + dv_ext[pr][g].conj() * drho_basis[pc][g])
                    * wg;
                add_carrying(&mut sum, &mut low, pulay);
                if has_zora {
                    let kinetic = (dtau_basis[pr][g].conj() * dk_zora[pc][g]
                        + dk_zora[pr][g].conj() * dtau_basis[pc][g])
                        * wg;
                    add_carrying(&mut sum, &mut low, kinetic);
                }
            }
            phi_basis_ext.high[(pr, pc)] = sum;
            phi_basis_ext.low[(pr, pc)] = low;
        }
    }

    let phi_ion_pair = ewald_ion_pair_matrix(solid, q_frac);

    Ok(BarePerturbation {
        n_atoms,
        nk,
        m,
        s1_bra,
        s1_ket,
        s1,
        h1_bare,
        dv_ext,
        drho_basis,
        dgrad_basis,
        phi_ion_pair,
        phi_cross_basis,
        phi_basis_ext,
    })
}
