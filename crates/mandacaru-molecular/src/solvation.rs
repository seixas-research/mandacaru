//! Implicit continuum solvation (SCCS-GPE + Poisson-Boltzmann electrolyte + cavitation) for
//! all-electron `NAO-AE` molecules, plus the shared periodic 3D cubic B-spline interpolator used
//! by both molecular and periodic `NAO-AE` solvation.
//!
//! Uses the cusp-free **Reaction-Field SCCS-GPE** decomposition
//! $\phi_{\text{solv}} = \phi_{\text{vac}} + \phi_{\text{pol}}$
//! ([`mandacaru_periodic::solvation::solve_solvation_reaction_field`]): near every nucleus
//! $n(\mathbf{r}) \gg \rho_{\max}$ so $\epsilon - 1 \equiv 0$ and $1 - s_{\text{ion}} \equiv 0$,
//! keeping the continuum solve completely free of nuclear cusps on a modest Cartesian box.
use crate::atom_centered::{hartree, Engine};
use crate::invalid;
use mandacaru_basis::{Basis, RadialMemo};
use mandacaru_math::{fft::Fft3, Context, Result, SpatialGrid, C64};
use mandacaru_models::grid_xc::GridReal;
use mandacaru_periodic::solvation::{solve_solvation_reaction_field, SolvationState, SolventModel};
use nalgebra::{DMatrix, Matrix3, Vector3};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// Exact periodic 3D interpolating cubic B-spline on a uniform (possibly non-orthogonal) grid.
///
/// Precomputes B-spline coefficients via a single 3D FFT division by
/// $\prod_{d=0}^2 (\frac{2}{3} + \frac{1}{3}\cos(2\pi k_d / N_d))$, yielding $C^2$ continuous
/// interpolation that reproduces grid values exactly and provides analytic spatial gradients
/// in $O(1)$ per point.
#[derive(Clone, Debug)]
pub struct PeriodicSpline3D {
    shape: [usize; 3],
    origin: [f64; 3],
    /// Inverse lattice matrix `A^{-1}` mapping `(r - origin)` to fractional coordinates `[0, 1)^3`.
    inv_cell: Matrix3<f64>,
    /// Row-major `(n0, n1, n2)` cubic B-spline coefficients.
    coeffs: Vec<f64>,
}

impl PeriodicSpline3D {
    pub fn new(
        ctx: &Context,
        shape: [usize; 3],
        origin: [f64; 3],
        cell_cols: Matrix3<f64>,
        values: &[f64],
    ) -> Result<Self> {
        let n = shape[0] * shape[1] * shape[2];
        if values.len() != n {
            return Err(invalid("PeriodicSpline3D grid size mismatch"));
        }
        let inv_cell = cell_cols
            .try_inverse()
            .ok_or_else(|| invalid("singular cell matrix in PeriodicSpline3D"))?;
        let mut fft = Fft3::new(ctx, shape)?;
        let mut work: Vec<C64> = values.iter().map(|&v| C64::new(v, 0.0)).collect();
        fft.transform(&mut work, false)?;
        let filter = |k: usize, len: usize| -> f64 {
            let theta = 2.0 * PI * (k as f64) / (len as f64);
            (2.0 + theta.cos()) / 3.0
        };
        let f0: Vec<f64> = (0..shape[0]).map(|k| filter(k, shape[0])).collect();
        let f1: Vec<f64> = (0..shape[1]).map(|k| filter(k, shape[1])).collect();
        let f2: Vec<f64> = (0..shape[2]).map(|k| filter(k, shape[2])).collect();
        let mut idx = 0usize;
        for i0 in 0..shape[0] {
            for i1 in 0..shape[1] {
                let f01 = f0[i0] * f1[i1];
                for &v2 in &f2 {
                    work[idx] /= f01 * v2;
                    idx += 1;
                }
            }
        }
        fft.transform(&mut work, true)?;
        let coeffs = work.into_iter().map(|z| z.re).collect();
        Ok(Self {
            shape,
            origin,
            inv_cell,
            coeffs,
        })
    }

    #[inline]
    fn weights_1d(t: f64) -> ([f64; 4], [f64; 4]) {
        let omt = 1.0 - t;
        let t2 = t * t;
        let t3 = t2 * t;
        let w = [
            omt * omt * omt / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ];
        let dw = [
            -0.5 * omt * omt,
            0.5 * (3.0 * t2 - 4.0 * t),
            0.5 * (-3.0 * t2 + 2.0 * t + 1.0),
            0.5 * t2,
        ];
        (w, dw)
    }

    /// Evaluate `(value, grad_cartesian)` at Cartesian point `r`.
    #[inline]
    pub fn eval_value_and_grad(&self, r: [f64; 3]) -> (f64, [f64; 3]) {
        let rel = Vector3::new(
            r[0] - self.origin[0],
            r[1] - self.origin[1],
            r[2] - self.origin[2],
        );
        let frac = self.inv_cell * rel;
        let mut base = [0isize; 3];
        let mut w = [[0.0; 4]; 3];
        let mut dw = [[0.0; 4]; 3];
        for d in 0..3 {
            let n = self.shape[d] as f64;
            let u = frac[d].rem_euclid(1.0) * n;
            let i = u.floor() as isize;
            let t = u - i as f64;
            base[d] = i;
            let (wd, dwd) = Self::weights_1d(t);
            w[d] = wd;
            dw[d] = dwd;
        }
        let n0 = self.shape[0] as isize;
        let n1 = self.shape[1] as isize;
        let n2 = self.shape[2] as isize;
        let i0s = [0, 1, 2, 3].map(|a| (base[0] + a - 1).rem_euclid(n0) as usize);
        let i1s = [0, 1, 2, 3].map(|a| (base[1] + a - 1).rem_euclid(n1) as usize);
        let i2s = [0, 1, 2, 3].map(|a| (base[2] + a - 1).rem_euclid(n2) as usize);

        let stride0 = self.shape[1] * self.shape[2];
        let stride1 = self.shape[2];

        let mut val = 0.0;
        let mut du = [0.0; 3];
        for a in 0..4 {
            let off0 = i0s[a] * stride0;
            let w0 = w[0][a];
            let dw0 = dw[0][a];
            for b in 0..4 {
                let off01 = off0 + i1s[b] * stride1;
                let w1 = w[1][b];
                let dw1 = dw[1][b];
                let w01 = w0 * w1;
                let dw0_w1 = dw0 * w1;
                let w0_dw1 = w0 * dw1;
                for c in 0..4 {
                    let coeff = self.coeffs[off01 + i2s[c]];
                    let w2 = w[2][c];
                    val += coeff * w01 * w2;
                    du[0] += coeff * dw0_w1 * w2;
                    du[1] += coeff * w0_dw1 * w2;
                    du[2] += coeff * w01 * dw[2][c];
                }
            }
        }
        // Convert du_d -> df/d(frac_d) = N_d * du_d, then grad_r = (A^{-1})^T * grad_frac.
        let g_frac = Vector3::new(
            du[0] * self.shape[0] as f64,
            du[1] * self.shape[1] as f64,
            du[2] * self.shape[2] as f64,
        );
        let g_cart = self.inv_cell.transpose() * g_frac;
        (val, [g_cart[0], g_cart[1], g_cart[2]])
    }

    #[inline]
    pub fn eval(&self, r: [f64; 3]) -> f64 {
        self.eval_value_and_grad(r).0
    }

    /// The adjoint of the spline: the derivative, with respect to the grid values it
    /// interpolates, of `sum_p weights[p] * value(points[p])`.
    pub fn adjoint(
        ctx: &Context,
        shape: [usize; 3],
        origin: [f64; 3],
        cell_cols: Matrix3<f64>,
        points: &[[f64; 3]],
        weights: &[f64],
    ) -> Result<Vec<f64>> {
        let n = shape[0] * shape[1] * shape[2];
        let inv_cell = cell_cols
            .try_inverse()
            .ok_or_else(|| invalid("singular cell matrix in PeriodicSpline3D"))?;
        let mut deposit = vec![0.0; n];
        for (r, &weight) in points.iter().zip(weights) {
            let rel = Vector3::new(r[0] - origin[0], r[1] - origin[1], r[2] - origin[2]);
            let frac = inv_cell * rel;
            let mut w = [[0.0; 4]; 3];
            let mut at = [[0usize; 4]; 3];
            for d in 0..3 {
                let u = frac[d].rem_euclid(1.0) * shape[d] as f64;
                let i = u.floor() as isize;
                w[d] = Self::weights_1d(u - i as f64).0;
                at[d] = [0, 1, 2, 3].map(|a| (i + a - 1).rem_euclid(shape[d] as isize) as usize);
            }
            for a in 0..4 {
                for b in 0..4 {
                    for c in 0..4 {
                        deposit[(at[0][a] * shape[1] + at[1][b]) * shape[2] + at[2][c]] +=
                            weight * w[0][a] * w[1][b] * w[2][c];
                    }
                }
            }
        }
        // The prefilter is a symmetric circulant: it is its own adjoint.
        Ok(Self::new(ctx, shape, origin, cell_cols, &deposit)?.coeffs)
    }

    /// Evaluate `(value, grad_cartesian)` at `r`, returning `(0.0, [0.0; 3])` if `r` lies outside
    /// the primary box `[origin, origin + cell)` (prevents periodic wrap-around onto isolated molecules).
    #[inline]
    pub fn eval_value_and_grad_in_box(&self, r: [f64; 3]) -> (f64, [f64; 3]) {
        let rel = Vector3::new(
            r[0] - self.origin[0],
            r[1] - self.origin[1],
            r[2] - self.origin[2],
        );
        let frac = self.inv_cell * rel;
        if frac[0] < 0.0
            || frac[0] >= 1.0
            || frac[1] < 0.0
            || frac[1] >= 1.0
            || frac[2] < 0.0
            || frac[2] >= 1.0
        {
            return (0.0, [0.0; 3]);
        }
        self.eval_value_and_grad(r)
    }

    /// Evaluate at `r`, returning `0.0` if `r` lies outside the primary box `[origin, origin + cell)`.
    #[inline]
    pub fn eval_in_box(&self, r: [f64; 3]) -> f64 {
        self.eval_value_and_grad_in_box(r).0
    }
}

/// RAII deferral guard that temporarily disables solvation during the first HCore SCF steps
/// (restoring `live = true` on drop or explicit `release`).
pub(crate) struct SolvationDefer<'a> {
    live: &'a AtomicBool,
}

impl SolvationDefer<'_> {
    pub(crate) fn release(&self) {
        self.live.store(true, Ordering::Relaxed);
    }
}

impl Drop for SolvationDefer<'_> {
    fn drop(&mut self) {
        self.live.store(true, Ordering::Relaxed);
    }
}

/// Cached output of the most recent molecular solvation evaluation (reused by analytic forces
/// and reported on `MeanField::solvation`).
#[derive(Clone, Debug)]
pub struct MolecularSolvationEval {
    pub state: SolvationState,
    /// Total solvation potential `v_solv` interpolated onto the atom-centered grid points.
    pub v_solv_atom: Vec<f64>,
    /// Analytic spatial gradient `grad v_solv` at the atom-centered grid points (for moving-grid forces).
    pub grad_v_solv_atom: Vec<[f64; 3]>,
    /// Explicit nuclear reaction-field energy gradient `-Z_A * grad phi_pol(R_A)` (Hartree/Bohr).
    pub nuclear_gradient: Vec<[f64; 3]>,
}

/// Implicit continuum solvation workspace attached to a molecular `NAO-AE` `MolecularIntegrals`.
pub struct MolecularSolvation {
    pub model: SolventModel,
    pub box_grid: SpatialGrid,
    pub box_origin: [f64; 3],
    pub box_cell: Matrix3<f64>,
    pub box_points: Vec<[f64; 3]>,
    /// Pre-evaluated atomic orbitals on the padded Cartesian box (`m x n_box`), built once.
    ao_box: DMatrix<f64>,
    /// Short-range nuclear-core exclusion density `sum_A exp(-8 |r - R_A|^2)` (< 1e-6 at the
    /// physical SCCS cavity surface, >= 0.0052 inside r <= 0.81 Bohr of any nucleus) preventing
    /// solvent dielectric intrusion onto bare nuclear cusps.
    core_box: OnceLock<Vec<f64>>,
    live: AtomicBool,
    warm_phi_pol: Mutex<Vec<f64>>,
    last_eval: Mutex<Option<MolecularSolvationEval>>,
}

impl MolecularSolvation {
    /// Build a padded Cartesian box around the molecule (`padding >= 7.0` Bohr, spacing ~0.35 Bohr)
    /// and pre-evaluate the `NAO-AE` basis functions on the box grid once.
    pub fn new(
        _ctx: &Context,
        basis: &Basis,
        centers: &[[f64; 3]],
        model: SolventModel,
    ) -> Result<Self> {
        model.validate()?;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for c in centers {
            for d in 0..3 {
                lo[d] = lo[d].min(c[d]);
                hi[d] = hi[d].max(c[d]);
            }
        }
        if centers.is_empty() {
            lo = [0.0; 3];
            hi = [0.0; 3];
        }
        const PADDING: f64 = 6.0;
        const TARGET_H: f64 = 0.40;
        let mut origin = [0.0; 3];
        let mut shape = [0usize; 3];
        let mut step = [0.0; 3];
        let mut lengths = [0.0; 3];
        for d in 0..3 {
            origin[d] = lo[d] - PADDING;
            let span = (hi[d] - lo[d]) + 2.0 * PADDING;
            let n = ((span / TARGET_H).ceil() as usize).clamp(20, 64);
            // Round up to a smooth FFT size (even)
            let n = if n % 2 == 1 { n + 1 } else { n };
            shape[d] = n;
            lengths[d] = span;
            step[d] = span / n as f64;
        }
        let box_grid = SpatialGrid::new(
            shape,
            origin,
            [step[0], 0.0, 0.0, 0.0, step[1], 0.0, 0.0, 0.0, step[2]],
            true,
        )?;
        let box_cell = Matrix3::from_diagonal(&Vector3::new(lengths[0], lengths[1], lengths[2]));
        let n_box = shape[0] * shape[1] * shape[2];
        let mut box_points = Vec::with_capacity(n_box);
        for i0 in 0..shape[0] {
            let x = origin[0] + i0 as f64 * step[0];
            for i1 in 0..shape[1] {
                let y = origin[1] + i1 as f64 * step[1];
                for i2 in 0..shape[2] {
                    let z = origin[2] + i2 as f64 * step[2];
                    box_points.push([x, y, z]);
                }
            }
        }
        let m = basis.orbitals.len();
        let mut ao_box = DMatrix::<f64>::zeros(m, n_box);
        if m > 0 {
            ao_box
                .as_mut_slice()
                .par_chunks_mut(m)
                .enumerate()
                .for_each(|(g, col)| {
                    let pt = box_points[g];
                    let mut memo = RadialMemo::<f64>::default();
                    for (k, orb) in basis.orbitals.iter().enumerate() {
                        col[k] = orb.evaluate_with_in(pt, &mut memo);
                    }
                });
        }
        Ok(Self {
            model,
            box_grid,
            box_origin: origin,
            box_cell,
            box_points,
            ao_box,
            core_box: OnceLock::new(),
            live: AtomicBool::new(true),
            warm_phi_pol: Mutex::new(Vec::new()),
            last_eval: Mutex::new(None),
        })
    }

    pub(crate) fn defer(&self) -> SolvationDefer<'_> {
        self.live.store(false, Ordering::Relaxed);
        SolvationDefer { live: &self.live }
    }

    pub fn last_state(&self) -> Option<SolvationState> {
        self.last_eval
            .lock()
            .ok()
            .and_then(|g| g.as_ref().map(|e| e.state.clone()))
    }

    pub fn last_eval(&self) -> Option<MolecularSolvationEval> {
        self.last_eval.lock().ok().and_then(|g| g.clone())
    }

    /// Evaluate the solvation energy `e_solv` (Hartree) and AO solvation potential matrix
    /// `V_solv` (`m x m`) for total AO density matrix `total_ao`.
    pub fn evaluate<R: GridReal>(
        &self,
        ctx: &Context,
        engine: &Engine<R>,
        total_ao: &DMatrix<R>,
    ) -> Result<(R, DMatrix<R>)> {
        let m = engine.m();
        if !self.live.load(Ordering::Relaxed) {
            return Ok((R::ZERO, DMatrix::zeros(m, m)));
        }
        let n_box = self.box_points.len();
        let d_f64 = DMatrix::<f64>::from_fn(m, m, |i, j| total_ao[(i, j)].report());
        // 1. Electron density on the padded Cartesian box: n(g) = phi(g)^T D phi(g)
        let d_phi = &d_f64 * &self.ao_box;
        let rho_box: Vec<f64> = (0..n_box)
            .into_par_iter()
            .map(|g| {
                let mut sum = 0.0;
                for a in 0..m {
                    sum += self.ao_box[(a, g)] * d_phi[(a, g)];
                }
                sum.max(0.0)
            })
            .collect();

        // Short-range nuclear-core exclusion floor (zero at cavity boundary r >= 1.3 Bohr,
        // > rho_max inside r <= 0.81 Bohr of every real nucleus).
        let core_box = self.core_box.get_or_init(|| {
            const ALPHA_CORE: f64 = 8.0;
            self.box_points
                .par_iter()
                .map(|p| {
                    let mut sum = 0.0;
                    for (ia, &za) in engine.charges.iter().enumerate() {
                        if za == 0.0 {
                            continue;
                        }
                        let c = engine.grid.centers[ia];
                        let r2 =
                            (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                        if r2 < 3.0 {
                            sum += (-ALPHA_CORE * r2).exp();
                        }
                    }
                    sum
                })
                .collect()
        });
        let rho_cav: Vec<f64> = (0..n_box).map(|i| rho_box[i] + core_box[i]).collect();

        // 2. Mask points outside the nuclear interiors (where dielectric or electrolyte responds)
        let (kappa2, _, _, _, _, ion_scale) = self.model.effective_electrolyte();
        let rho_cut = if kappa2 > 0.0 {
            self.model.rho_max.max(self.model.rho_max * ion_scale)
        } else {
            self.model.rho_max
        };
        let mask: Vec<bool> = rho_cav.iter().map(|&r| r < rho_cut * 1.05).collect();

        // 3. Exact all-electron vacuum potential and gradient (Hartree + Nuclear) on masked points
        let rho_atom = engine.density(total_ao);
        let (mut phi_vac, mut grad_phi_vac) = hartree::potential_and_gradient_at_points(
            &engine.grid,
            engine.lmax,
            &rho_atom,
            &self.box_points,
            &mask,
        )?;
        for idx in 0..n_box {
            if !mask[idx] {
                continue;
            }
            let p = self.box_points[idx];
            for (ia, &za) in engine.charges.iter().enumerate() {
                if za == 0.0 {
                    continue;
                }
                let c = engine.grid.centers[ia];
                let dx = p[0] - c[0];
                let dy = p[1] - c[1];
                let dz = p[2] - c[2];
                let r2 = dx * dx + dy * dy + dz * dz;
                let r = r2.sqrt().max(1e-12);
                let inv_r = 1.0 / r;
                let inv_r3 = inv_r / (r * r);
                phi_vac[idx] -= za * inv_r;
                grad_phi_vac[0][idx] += za * dx * inv_r3;
                grad_phi_vac[1][idx] += za * dy * inv_r3;
                grad_phi_vac[2][idx] += za * dz * inv_r3;
            }
        }

        // Net charge in electron-positive convention: Q_tot = N_e - sum Z_A
        let n_elec: f64 = rho_atom
            .iter()
            .zip(&engine.grid.weight)
            .map(|(r, w)| (*r * *w).report())
            .sum();
        let sum_z: f64 = engine.charges.iter().sum();
        let net_charge = n_elec - sum_z;

        // 4. Solve cusp-free reaction-field SCCS-GPE on the Cartesian box
        let mut fft = Fft3::new(ctx, self.box_grid.index.shape())?;
        let rf = {
            let mut warm = self
                .warm_phi_pol
                .lock()
                .map_err(|_| invalid("molecular solvation warm-start lock poisoned"))?;
            let start = (!warm.is_empty()).then_some(warm.as_slice());
            let out = solve_solvation_reaction_field(
                &self.box_grid,
                &mut fft,
                &self.model,
                &rho_cav,
                &phi_vac,
                &grad_phi_vac,
                net_charge,
                start,
                mandacaru_periodic::solvation::REACTION_TOLERANCE,
            )?;
            warm.clear();
            warm.extend_from_slice(&out.phi_pol);
            out
        };

        // 5. Cubic B-spline interpolation of v_solv and phi_pol back to the atom-centered grid & nuclei
        let shape = self.box_grid.index.shape();
        let v_spline =
            PeriodicSpline3D::new(ctx, shape, self.box_origin, self.box_cell, &rf.v_solv)?;
        let phi_spline =
            PeriodicSpline3D::new(ctx, shape, self.box_origin, self.box_cell, &rf.phi_pol)?;

        let n_atom = engine.grid.len();
        let (v_solv_atom, grad_v_solv_atom): (Vec<f64>, Vec<[f64; 3]>) = (0..n_atom)
            .into_par_iter()
            .map(|g| v_spline.eval_value_and_grad_in_box(engine.grid.points[g]))
            .unzip();

        // Variationally exact electrostatic energy on the atom-centered grid + exact nuclei:
        //   E_el = 1/2 int_atom n(r) phi_pol(r) dr - 1/2 sum_A Z_A phi_pol(R_A)
        let e_el_elec: f64 = (0..n_atom)
            .into_par_iter()
            .map(|g| {
                0.5 * (rho_atom[g] * engine.grid.weight[g]).report()
                    * phi_spline.eval_in_box(engine.grid.points[g])
            })
            .sum();
        let mut e_el_nuc = 0.0;
        let mut nuclear_gradient = Vec::with_capacity(engine.charges.len());
        for (ia, &za) in engine.charges.iter().enumerate() {
            let (p_val, p_grad) = phi_spline.eval_value_and_grad(engine.grid.centers[ia]);
            e_el_nuc -= 0.5 * za * p_val;
            // dE_solv / dR_A = -Z_A * grad phi_pol(R_A)
            nuclear_gradient.push([-za * p_grad[0], -za * p_grad[1], -za * p_grad[2]]);
        }
        let e_el = e_el_elec + e_el_nuc;
        let ion_remainder = rf.state.e_total - rf.state.e_electrostatic - rf.state.e_cavitation;
        let e_total = e_el + rf.state.e_cavitation + ion_remainder;

        let mut state = rf.state;
        state.e_electrostatic = e_el;
        state.e_total = e_total;

        // Build AO potential matrix V_solv = phi * diag(w * v_solv) * phi^T
        let weighted: Vec<R> = (0..n_atom)
            .map(|g| engine.grid.weight[g] * R::constant(v_solv_atom[g]))
            .collect();
        let mut scaled_phi = engine.phi.clone();
        for (mut col, &w) in scaled_phi.column_iter_mut().zip(&weighted) {
            col *= w;
        }
        let v_mat = mandacaru_math::gemm::real_product(&scaled_phi, &engine.phi.transpose());

        if let Ok(mut guard) = self.last_eval.lock() {
            *guard = Some(MolecularSolvationEval {
                state,
                v_solv_atom,
                grad_v_solv_atom,
                nuclear_gradient,
            });
        }
        Ok((R::constant(e_total), v_mat))
    }
}
