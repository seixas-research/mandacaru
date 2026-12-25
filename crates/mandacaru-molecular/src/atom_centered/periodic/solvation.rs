//! Periodic all-electron (`NAO-AE`) implicit continuum solvation using the cusp-free
//! Reaction-Field SCCS-GPE ([`mandacaru_periodic::solvation::solve_solvation_reaction_field`]).
//!
//! Evaluates the all-electron density on a uniform periodic Cartesian grid of the crystal cell,
//! computes exact vacuum $(\phi_{\text{vac}}, \nabla\phi_{\text{vac}})$ outside nuclear cores
//! via [`Electrostatics::vacuum_potential_and_gradient`], solves the smooth reaction-field GPE
//! (with dielectric, cavitation, and linear/nonlinear Poisson-Boltzmann electrolyte), and
//! transfers $v_{\text{solv}}$ and $\phi_{\text{pol}}$ back to the atom-centered grid and nuclei
//! via [`PeriodicSpline3D`].
use super::solid::Solid;
use crate::invalid;
use crate::real::MolecularReal;
use crate::solvation::PeriodicSpline3D;
use mandacaru_basis::RadialMemo;
use mandacaru_math::{fft::Fft3, Context, Result, SpatialGrid};
use mandacaru_periodic::solvation::{
    solve_solvation_reaction_field, SolvationState, SolventModel,
};
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex;
use rayon::prelude::*;
use std::sync::Mutex;

/// Evaluated periodic `NAO-AE` solvation fields for a converged or in-progress density.
#[derive(Clone, Debug)]
pub struct CrystalSolvationEval {
    pub state: SolvationState,
    /// `v_solv` interpolated at every atom-centered grid point of `Solid::grid`.
    pub v_solv_atom: Vec<f64>,
    /// Analytic spatial gradient `grad v_solv` at every atom-centered grid point of `Solid::grid`.
    pub grad_v_solv_atom: Vec<[f64; 3]>,
    /// Explicit nuclear reaction-field force `F_A = +Z_A * grad phi_pol(R_A)` (Hartree/Bohr).
    pub nuclear_forces: Vec<[f64; 3]>,
    /// Continuum Maxwell + osmotic + cavitation stress virial `dE_solv / d eps_ab` (Hartree).
    pub continuum_virial: [[f64; 3]; 3],
}

/// Persistent solvation workspace attached to a `Solid<R>` when `Options::solvent` is `Some`.
pub struct CrystalSolvation {
    pub model: SolventModel,
    pub box_grid: SpatialGrid,
    pub cell_cols: Matrix3<f64>,
    pub box_points: Vec<[f64; 3]>,
    /// Precomputed Bloch orbital values `phi_k(mu, g)` per k-point (built lazily once per solid).
    bloch_box: std::sync::OnceLock<Vec<DMatrix<Complex<f64>>>>,
    /// Short-range nuclear-core exclusion density preventing solvent intrusion onto bare nuclei.
    core_box: std::sync::OnceLock<Vec<f64>>,
    warm_phi_pol: Mutex<Vec<f64>>,
    last_eval: Mutex<Option<CrystalSolvationEval>>,
}

impl CrystalSolvation {
    /// Build a uniform periodic Cartesian grid for the crystal cell (spacing ~0.40 Bohr,
    /// `16..=64` even points per lattice vector).
    pub fn new(cell: &super::lattice::Cell, model: SolventModel) -> Result<Self> {
        model.validate()?;
        const TARGET_H: f64 = 0.40;
        let mut shape = [0usize; 3];
        let mut step_mat = [0.0f64; 9];
        let mut cell_cols = Matrix3::zeros();
        for d in 0..3 {
            let v = cell.a[d];
            let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let n = ((len / TARGET_H).ceil() as usize).clamp(16, 64);
            let n = if n % 2 == 1 { n + 1 } else { n };
            shape[d] = n;
            for i in 0..3 {
                cell_cols[(i, d)] = v[i];
                // SpatialGrid step is row-major: step[i * 3 + d] = v_d[i] / N_d
                step_mat[i * 3 + d] = v[i] / n as f64;
            }
        }
        let box_grid = SpatialGrid::new(shape, [0.0; 3], step_mat, true)?;
        let n_box = shape[0] * shape[1] * shape[2];
        let mut box_points = Vec::with_capacity(n_box);
        for i0 in 0..shape[0] {
            let f0 = i0 as f64 / shape[0] as f64;
            for i1 in 0..shape[1] {
                let f1 = i1 as f64 / shape[1] as f64;
                for i2 in 0..shape[2] {
                    let f2 = i2 as f64 / shape[2] as f64;
                    let p = [
                        f0 * cell.a[0][0] + f1 * cell.a[1][0] + f2 * cell.a[2][0],
                        f0 * cell.a[0][1] + f1 * cell.a[1][1] + f2 * cell.a[2][1],
                        f0 * cell.a[0][2] + f1 * cell.a[1][2] + f2 * cell.a[2][2],
                    ];
                    box_points.push(p);
                }
            }
        }
        Ok(Self {
            model,
            box_grid,
            cell_cols,
            box_points,
            bloch_box: std::sync::OnceLock::new(),
            core_box: std::sync::OnceLock::new(),
            warm_phi_pol: Mutex::new(Vec::new()),
            last_eval: Mutex::new(None),
        })
    }

    pub fn last_eval(&self) -> Option<CrystalSolvationEval> {
        self.last_eval.lock().ok().and_then(|g| g.clone())
    }

    /// Evaluate periodic `NAO-AE` solvation for collinear density matrices (or spinor density
    /// summed over spin) on `solid`.
    ///
    /// * `rho_atom`: total all-electron density on `solid.grid` (already computed by SCF).
    /// * `density_k`: per-k total spin-summed AO density matrix `D(k) = sum_s f_s C_s(k) C_s(k)^+`
    ///   (length `solid.kpoints.len()`).
    pub fn evaluate<R: MolecularReal>(
        &self,
        ctx: &Context,
        solid: &Solid<R>,
        rho_atom: &[R],
        density_k: &[DMatrix<Complex<R>>],
    ) -> Result<CrystalSolvationEval> {
        let nk = solid.kpoints.len();
        let m = solid.m();
        let n_box = self.box_points.len();
        let cell = &solid.grid.cell;

        // 1. Precompute Bloch orbital values on the Cartesian box once per solid, then evaluate
        //    rho(r) = sum_k w_k Re[ phi_k(r)^H D(k) phi_k(r) ] via fast matrix products!
        let weights: Vec<f64> = solid.kpoints.iter().map(|kp| kp.weight).collect();
        let d_f64: Vec<DMatrix<Complex<f64>>> = density_k
            .iter()
            .map(|dk| {
                DMatrix::from_fn(m, m, |i, j| {
                    Complex::new(dk[(i, j)].re.report(), dk[(i, j)].im.report())
                })
            })
            .collect();

        let bloch_mats = self.bloch_box.get_or_init(|| {
            let kvecs: Vec<[f64; 3]> = solid
                .kpoints
                .iter()
                .map(|kp| {
                    let kf = kp.fraction;
                    [
                        kf[0] * cell.b[0][0] + kf[1] * cell.b[1][0] + kf[2] * cell.b[2][0],
                        kf[0] * cell.b[0][1] + kf[1] * cell.b[1][1] + kf[2] * cell.b[2][1],
                        kf[0] * cell.b[0][2] + kf[1] * cell.b[1][2] + kf[2] * cell.b[2][2],
                    ]
                })
                .collect();
            let atom_reaches: Vec<f64> = solid.grid.rules.iter().map(|r| r.reach).collect();
            let orb_atom = &solid.function_atom;
            let orbitals = &solid.bloch.orbitals;
            let cols: Vec<Vec<Complex<f64>>> = (0..n_box)
                .into_par_iter()
                .map_init(RadialMemo::<f64>::default, |memo, g| {
                    let pt = self.box_points[g];
                    let mut phi_k = vec![Complex::<f64>::default(); m * nk];
                    for (a, rule) in solid.grid.rules.iter().enumerate() {
                        let delta = [
                            pt[0] - rule.center[0],
                            pt[1] - rule.center[1],
                            pt[2] - rule.center[2],
                        ];
                        let reach = atom_reaches[a];
                        for t in cell.translations_around(delta, reach) {
                            let shifted = [
                                pt[0] - t.vector[0],
                                pt[1] - t.vector[1],
                                pt[2] - t.vector[2],
                            ];
                            let mut phases = Vec::with_capacity(nk);
                            for kv in &kvecs {
                                let angle = kv[0] * t.vector[0]
                                    + kv[1] * t.vector[1]
                                    + kv[2] * t.vector[2];
                                phases.push(Complex::new(angle.cos(), angle.sin()));
                            }
                            for (mu, orb) in orbitals.iter().enumerate() {
                                if orb_atom[mu] != a {
                                    continue;
                                }
                                let val = orb.evaluate_with_in(shifted, memo);
                                if val.abs() > 1e-15 {
                                    for (k, &ph) in phases.iter().enumerate() {
                                        phi_k[k * m + mu] += ph * val;
                                    }
                                }
                            }
                        }
                    }
                    phi_k
                })
                .collect();
            let mut mats: Vec<DMatrix<Complex<f64>>> =
                (0..nk).map(|_| DMatrix::zeros(m, n_box)).collect();
            for (g, col) in cols.into_iter().enumerate() {
                for k in 0..nk {
                    for mu in 0..m {
                        mats[k][(mu, g)] = col[k * m + mu];
                    }
                }
            }
            mats
        });

        let mut rho_box = vec![0.0f64; n_box];
        for k in 0..nk {
            let wk = weights[k];
            let pk = &bloch_mats[k];
            let d_pk = &d_f64[k] * pk;
            let contrib: Vec<f64> = (0..n_box)
                .into_par_iter()
                .map(|g| {
                    let mut acc = 0.0;
                    for mu in 0..m {
                        acc += (pk[(mu, g)].conj() * d_pk[(mu, g)]).re;
                    }
                    wk * acc
                })
                .collect();
            for g in 0..n_box {
                rho_box[g] += contrib[g];
            }
        }
        for r in &mut rho_box {
            *r = r.max(0.0);
        }

        // Short-range nuclear-core exclusion floor (zero at cavity boundary r >= 1.3 Bohr,
        // > rho_max inside r <= 0.81 Bohr of every real nucleus).
        let core_box = self.core_box.get_or_init(|| {
            const ALPHA_CORE: f64 = 8.0;
            self.box_points
                .par_iter()
                .map(|p| {
                    let mut sum = 0.0;
                    for (ia, &za) in solid.charges.iter().enumerate() {
                        if za == 0.0 {
                            continue;
                        }
                        let c = solid.grid.rules[ia].center;
                        let delta = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
                        for t in cell.translations_around(delta, 1.75) {
                            let r2 = (delta[0] - t.vector[0]).powi(2)
                                + (delta[1] - t.vector[1]).powi(2)
                                + (delta[2] - t.vector[2]).powi(2);
                            if r2 < 3.0 {
                                sum += (-ALPHA_CORE * r2).exp();
                            }
                        }
                    }
                    sum
                })
                .collect()
        });
        let rho_cav: Vec<f64> = (0..n_box).map(|i| rho_box[i] + core_box[i]).collect();

        // 2. Mask out nuclear cores where dielectric & ions are completely excluded
        let (kappa2, _, _, _, _, ion_scale) = self.model.effective_electrolyte();
        let rho_cut = if kappa2 > 0.0 {
            self.model.rho_max.max(self.model.rho_max * ion_scale)
        } else {
            self.model.rho_max
        };
        let mask: Vec<bool> = rho_cav.iter().map(|&r| r < rho_cut * 1.05).collect();

        // 3. Exact periodic all-electron vacuum potential & gradient on masked points (FFT Ewald!)
        let (phi_vac, grad_phi_vac) = solid.es.vacuum_potential_and_gradient(
            ctx,
            &solid.grid,
            rho_atom,
            &solid.charges,
            self.box_grid.index.shape(),
            &self.box_points,
            &mask,
        )?;

        let n_elec: f64 = rho_atom
            .iter()
            .zip(&solid.weight)
            .map(|(r, w)| (*r * *w).report())
            .sum();
        let sum_z: f64 = solid.charges.iter().sum();
        let net_charge = n_elec - sum_z;

        // 4. Solve cusp-free reaction-field SCCS-GPE
        let mut fft = Fft3::new(ctx, self.box_grid.index.shape())?;
        let rf = {
            let mut warm = self
                .warm_phi_pol
                .lock()
                .map_err(|_| invalid("crystal solvation warm-start lock poisoned"))?;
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
            )?;
            warm.clear();
            warm.extend_from_slice(&out.phi_pol);
            out
        };

        // 5. Cubic B-spline interpolation back to atom-centered grid and nuclei
        let shape = self.box_grid.index.shape();
        let v_spline =
            PeriodicSpline3D::new(ctx, shape, [0.0; 3], self.cell_cols, &rf.v_solv)?;
        let phi_spline =
            PeriodicSpline3D::new(ctx, shape, [0.0; 3], self.cell_cols, &rf.phi_pol)?;

        let n_atom = solid.grid.len();
        let (v_solv_atom, grad_v_solv_atom): (Vec<f64>, Vec<[f64; 3]>) = (0..n_atom)
            .into_par_iter()
            .map(|g| v_spline.eval_value_and_grad(solid.grid.points[g]))
            .unzip();

        let e_el_elec: f64 = (0..n_atom)
            .into_par_iter()
            .map(|g| {
                0.5 * (rho_atom[g] * solid.weight[g]).report()
                    * phi_spline.eval(solid.grid.points[g])
            })
            .sum();
        let mut e_el_nuc = 0.0;
        let mut nuclear_forces = Vec::with_capacity(solid.charges.len());
        for (ia, &za) in solid.charges.iter().enumerate() {
            let (p_val, p_grad) = phi_spline.eval_value_and_grad(solid.grid.rules[ia].center);
            e_el_nuc -= 0.5 * za * p_val;
            // F_A = -dE_solv/dR_A = +Z_A * grad phi_pol(R_A)
            nuclear_forces.push([za * p_grad[0], za * p_grad[1], za * p_grad[2]]);
        }
        let e_el = e_el_elec + e_el_nuc;
        let ion_remainder = rf.state.e_total - rf.state.e_electrostatic - rf.state.e_cavitation;
        let e_total = e_el + rf.state.e_cavitation + ion_remainder;

        let mut state = rf.state;
        state.e_electrostatic = e_el;
        state.e_total = e_total;

        let eval = CrystalSolvationEval {
            state,
            v_solv_atom,
            grad_v_solv_atom,
            nuclear_forces,
            continuum_virial: rf.continuum_virial,
        };
        if let Ok(mut guard) = self.last_eval.lock() {
            *guard = Some(eval.clone());
        }
        Ok(eval)
    }
}
