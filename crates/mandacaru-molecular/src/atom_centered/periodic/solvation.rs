//! Periodic all-electron (`NAO`) implicit continuum solvation using the cusp-free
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
use crate::solvation::{PeriodicSpline3D, BOX_POINTS, BOX_SPACING};
use mandacaru_basis::RadialMemo;
use mandacaru_math::{fft::Fft3, Context, Result, SpatialGrid};
use mandacaru_periodic::solvation::{
    reaction_field_adjoint, solve_solvation_reaction_field, SolvationState, SolventModel,
};
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex;
use rayon::prelude::*;
use std::sync::Mutex;

/// The relative residual of the adjoint reaction field.
const ADJOINT_TOLERANCE: f64 = 1e-10;

/// The Cartesian k-vectors of the solid.
fn kvectors<R: MolecularReal>(solid: &Solid<R>) -> Vec<[f64; 3]> {
    let cell = &solid.grid.cell;
    solid
        .kpoints
        .iter()
        .map(|kp| {
            let kf = kp.fraction;
            std::array::from_fn(|j| {
                kf[0] * cell.b[0][j] + kf[1] * cell.b[1][j] + kf[2] * cell.b[2][j]
            })
        })
        .collect()
}

/// The range of each atom's functions: the images of an atom that reach a point are those within
/// it; the range of the atom's integration grid is shorter and would drop tails in steps as the
/// atoms move.
fn atom_reaches<R: MolecularReal>(solid: &Solid<R>) -> Vec<f64> {
    solid
        .grid
        .rules
        .iter()
        .enumerate()
        .map(|(a, rule)| {
            solid
                .bloch
                .orbitals
                .iter()
                .enumerate()
                .filter(|(mu, _)| solid.function_atom[*mu] == a)
                .map(|(_, orb)| match &orb.radial {
                    mandacaru_basis::Radial::Numerical(t) => t.radius(),
                    _ => rule.reach,
                })
                .fold(0.0, f64::max)
        })
        .collect()
}

/// Evaluated periodic `NAO` solvation fields for a converged or in-progress density.
#[derive(Clone, Debug)]
pub struct CrystalSolvationEval {
    pub state: SolvationState,
    /// The exact derivative of the discrete solvation energy with respect to the density at every
    /// atom-centered grid point of `Solid::grid`, divided by the point's weight (but for the part
    /// taken through the box density, [`Self::box_potential`]).
    pub v_solv_atom: Vec<f64>,
    /// The derivative of the part of the energy that moves with the atom-centered points: half
    /// the gradient of the splined polarization potential.
    pub grad_v_solv_atom: Vec<[f64; 3]>,
    /// The derivative of the energy with respect to the density at every point of the box.
    pub box_potential: Vec<f64>,
    /// The forces of the atoms' motion at fixed density matrices beside what moves with the
    /// atom-centered grid: nuclei, box-sampled orbitals and core floor, and the multipoles of
    /// the vacuum potential (Hartree/Bohr).
    pub nuclear_forces: Vec<[f64; 3]>,
    /// The strain derivative of the discrete energy at fixed density matrices beside what the
    /// atom-centered grid carries (Hartree).
    pub continuum_virial: [[f64; 3]; 3],
    /// Whether `nuclear_forces` and `continuum_virial` have been evaluated (`false` during SCF
    /// iterations to skip expensive box-force and 18-point virial loops).
    pub forces_ready: bool,
}

/// The points and the edge lengths (Bohr) of the solvent box of the cell `a`, one lattice vector
/// per row.
fn crystal_box(a: &[[f64; 3]; 3]) -> ([usize; 3], [f64; 3]) {
    let lengths: [f64; 3] = a.map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt());
    let shape = lengths.map(|len| {
        let n = ((len / BOX_SPACING).ceil() as usize).clamp(16, BOX_POINTS);
        if n % 2 == 1 {
            n + 1
        } else {
            n
        }
    });
    (shape, lengths)
}

/// The `[IMPLICIT SOLVATION]` lines of the solvent box of the cell `a`.
pub fn crystal_box_txt(a: &[[f64; 3]; 3]) -> String {
    let (shape, lengths) = crystal_box(a);
    crate::solvation::box_txt(shape, lengths)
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
    /// Cached static nuclear Ewald potential & gradient on `core_box < rho_cut * 1.05`.
    nuc_box: std::sync::OnceLock<(Vec<f64>, [Vec<f64>; 3])>,
    /// Cached 3D FFT plan reused across vacuum, reaction-field, and adjoint solves.
    fft: Mutex<Option<Fft3>>,
    warm_phi_pol: Mutex<Vec<f64>>,
    last_eval: Mutex<Option<CrystalSolvationEval>>,
}

impl CrystalSolvation {
    /// Build a uniform periodic Cartesian grid for the crystal cell (spacing ~0.40 Bohr,
    /// `16..=64` even points per lattice vector).
    pub fn new(cell: &super::lattice::Cell, model: SolventModel) -> Result<Self> {
        model.validate()?;
        let (shape, _) = crystal_box(&cell.a);
        let mut step_mat = [0.0f64; 9];
        let mut cell_cols = Matrix3::zeros();
        for d in 0..3 {
            let v = cell.a[d];
            let n = shape[d];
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
            nuc_box: std::sync::OnceLock::new(),
            fft: Mutex::new(None),
            warm_phi_pol: Mutex::new(Vec::new()),
            last_eval: Mutex::new(None),
        })
    }

    /// The Fock matrix of the box potential `v` at k-point `k`,
    /// `sum_b conj(phi_mu(b)) v(b) phi_nu(b)`: the derivative of the energy through the box
    /// density, with the very orbital values that density is sampled with.
    pub fn box_fock<R: MolecularReal>(&self, k: usize, v: &[f64]) -> Result<DMatrix<Complex<R>>> {
        let Some(mats) = self.bloch_box.get() else {
            return Err(invalid("the box orbitals of the solvation are not built"));
        };
        let pk = &mats[k];
        let mut weighted = pk.clone();
        for (g, mut column) in weighted.column_iter_mut().enumerate() {
            column *= Complex::new(v[g], 0.0);
        }
        let f = pk.conjugate() * weighted.transpose();
        Ok(DMatrix::from_fn(f.nrows(), f.ncols(), |i, j| {
            Complex::new(R::constant(f[(i, j)].re), R::constant(f[(i, j)].im))
        }))
    }

    /// The forces of the orbitals sampled on the box, and of the nuclear core floor of the
    /// cavity density, moving with their atoms at fixed density matrices (`d`, conjugated as
    /// the density contracts them) under the box potential `v`.
    fn box_forces<R: MolecularReal>(
        &self,
        solid: &Solid<R>,
        d: &[DMatrix<Complex<f64>>],
        v: &[f64],
    ) -> (Vec<[f64; 3]>, [[f64; 3]; 3]) {
        let cell = &solid.grid.cell;
        let atoms = solid.grid.rules.len();
        let Some(mats) = self.bloch_box.get() else {
            return (vec![[0.0; 3]; atoms], [[0.0; 3]; 3]);
        };
        let kvecs = kvectors(solid);
        let reaches = atom_reaches(solid);
        let products: Vec<DMatrix<Complex<f64>>> = d.iter().zip(mats).map(|(d, p)| d * p).collect();
        let chunk = 256;
        type Part = (Vec<[f64; 3]>, [[f64; 3]; 3]);
        let parts: Vec<Part> = (0..self.box_points.len().div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let mut memo = RadialMemo::<f64>::default();
                let mut force = vec![[0.0f64; 3]; atoms];
                let mut strain = [[0.0f64; 3]; 3];
                let last = ((block + 1) * chunk).min(self.box_points.len());
                for g in block * chunk..last {
                    if v[g] == 0.0 {
                        continue;
                    }
                    let pt = self.box_points[g];
                    for (a, rule) in solid.grid.rules.iter().enumerate() {
                        let delta: [f64; 3] = std::array::from_fn(|k| pt[k] - rule.center[k]);
                        for t in cell.translations_around(delta, reaches[a]) {
                            let shifted: [f64; 3] = std::array::from_fn(|k| pt[k] - t.vector[k]);
                            for (mu, orb) in solid.bloch.orbitals.iter().enumerate() {
                                if solid.function_atom[mu] != a {
                                    continue;
                                }
                                let gradient = orb.gradient_with(shifted, &mut memo);
                                for (k, kv) in kvecs.iter().enumerate() {
                                    let angle = kv[0] * t.vector[0]
                                        + kv[1] * t.vector[1]
                                        + kv[2] * t.vector[2];
                                    let phase = Complex::new(angle.cos(), angle.sin());
                                    let contracted = products[k][(mu, g)];
                                    let scale = 2.0 * v[g] * solid.kpoints[k].weight;
                                    for j in 0..3 {
                                        let slope =
                                            scale * ((phase * gradient[j]).conj() * contracted).re;
                                        force[a][j] += slope;
                                        for l in 0..3 {
                                            strain[j][l] += slope * (shifted[l] - rule.center[l]);
                                        }
                                    }
                                }
                            }
                        }
                        // The core floor `exp(-8 |r|^2)` of the cavity density.
                        if solid.charges[a] != 0.0 {
                            for t in cell.translations_around(delta, 1.75) {
                                let r: [f64; 3] = std::array::from_fn(|k| delta[k] - t.vector[k]);
                                let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                                if r2 < 3.0 {
                                    for j in 0..3 {
                                        let slope = -v[g] * 16.0 * r[j] * (-8.0 * r2).exp();
                                        force[a][j] += slope;
                                        for l in 0..3 {
                                            strain[j][l] += slope * r[l];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (force, strain)
            })
            .collect();
        let mut total = vec![[0.0f64; 3]; atoms];
        let mut virial = [[0.0f64; 3]; 3];
        for (part, strain) in &parts {
            for (t, p) in total.iter_mut().zip(part) {
                for k in 0..3 {
                    t[k] += p[k];
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    virial[i][j] += strain[i][j];
                }
            }
        }
        (total, virial)
    }

    pub fn last_eval(&self) -> Option<CrystalSolvationEval> {
        self.last_eval.lock().ok().and_then(|g| g.clone())
    }

    /// Evaluate periodic `NAO` solvation for collinear density matrices (or spinor density
    /// summed over spin) on `solid`, including analytic nuclear forces and continuum virial.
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
        tolerance: f64,
    ) -> Result<CrystalSolvationEval> {
        self.evaluate_with_forces(ctx, solid, rho_atom, density_k, tolerance, true)
    }

    /// Like [`Self::evaluate`], skipping `box_forces`, nuclear force, and 18-point virial work
    /// when `compute_forces` is `false` (during SCF iterations).
    pub fn evaluate_with_forces<R: MolecularReal>(
        &self,
        ctx: &Context,
        solid: &Solid<R>,
        rho_atom: &[R],
        density_k: &[DMatrix<Complex<R>>],
        tolerance: f64,
        compute_forces: bool,
    ) -> Result<CrystalSolvationEval> {
        let nk = solid.kpoints.len();
        let m = solid.m();
        let n_box = self.box_points.len();
        let cell = &solid.grid.cell;

        // 1. Precompute Bloch orbital values on the Cartesian box once per solid, then evaluate
        //    rho(r) = sum_k w_k Re[ phi_k(r)^H D(k) phi_k(r) ] via fast matrix products!
        let weights: Vec<f64> = solid.kpoints.iter().map(|kp| kp.weight).collect();
        // `D = C f C^+` of orbitals `psi = sum_mu C_mu phi_mu`: the density is
        // `phi^+ conj(D) phi`, so the matrix contracted below is the conjugate.
        let d_f64: Vec<DMatrix<Complex<f64>>> = density_k
            .iter()
            .map(|dk| {
                DMatrix::from_fn(m, m, |i, j| {
                    Complex::new(dk[(i, j)].re.report(), -dk[(i, j)].im.report())
                })
            })
            .collect();

        let bloch_mats = self.bloch_box.get_or_init(|| {
            let kvecs = kvectors(solid);
            let orb_atom = &solid.function_atom;
            let orbitals = &solid.bloch.orbitals;
            let atom_reaches = atom_reaches(solid);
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
                                let angle =
                                    kv[0] * t.vector[0] + kv[1] * t.vector[1] + kv[2] * t.vector[2];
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

        let shape = self.box_grid.index.shape();
        let mut fft_guard = self
            .fft
            .lock()
            .map_err(|_| invalid("crystal solvation FFT lock poisoned"))?;
        if fft_guard.is_none() {
            *fft_guard = Some(Fft3::new(ctx, shape)?);
        }
        let fft = fft_guard.as_mut().unwrap();

        // 3. Exact periodic all-electron vacuum potential & gradient on masked points (cached
        //    static nuclear Ewald + shared `atom_potentials` + cached FFT plan).
        if self.nuc_box.get().is_none() {
            let static_mask: Vec<bool> = core_box.iter().map(|&r| r < rho_cut * 1.05).collect();
            let nuc = solid.es.nuclear_box_potential_and_gradient(
                &solid.grid,
                &solid.charges,
                shape,
                &self.box_points,
                &static_mask,
                fft,
            )?;
            let _ = self.nuc_box.set(nuc);
        }
        let nuc_ref = self.nuc_box.get().map(|(v, g)| (v.as_slice(), g));
        let atom_pots = solid.es.atom_potentials(&solid.grid, rho_atom);
        let (phi_vac, grad_phi_vac) = solid.es.vacuum_potential_and_gradient_with(
            &solid.grid,
            &atom_pots,
            &solid.charges,
            shape,
            &self.box_points,
            &mask,
            fft,
            nuc_ref,
        )?;

        let n_elec: f64 = rho_atom
            .iter()
            .zip(&solid.weight)
            .map(|(r, w)| (*r * *w).report())
            .sum();
        let sum_z: f64 = solid.charges.iter().sum();
        let net_charge = n_elec - sum_z;

        // 4. Solve cusp-free reaction-field SCCS-GPE
        let rf = {
            let mut warm = self
                .warm_phi_pol
                .lock()
                .map_err(|_| invalid("crystal solvation warm-start lock poisoned"))?;
            let start = (!warm.is_empty()).then_some(warm.as_slice());
            let out = solve_solvation_reaction_field(
                &self.box_grid,
                fft,
                &self.model,
                &rho_cav,
                &phi_vac,
                &grad_phi_vac,
                net_charge,
                start,
                tolerance,
            )?;
            warm.clear();
            warm.extend_from_slice(&out.phi_pol);
            out
        };

        // 5. Cubic B-spline interpolation back to atom-centered grid and nuclei
        let phi_spline = PeriodicSpline3D::new(ctx, shape, [0.0; 3], self.cell_cols, &rf.phi_pol)?;

        let n_atom = solid.grid.len();
        let (phi_atom, grad_phi_atom): (Vec<f64>, Vec<[f64; 3]>) = (0..n_atom)
            .into_par_iter()
            .map(|g| phi_spline.eval_value_and_grad(solid.grid.points[g]))
            .unzip();
        let charge_atom: Vec<f64> = (0..n_atom)
            .map(|g| (rho_atom[g] * solid.weight[g]).report())
            .collect();

        let e_el_elec: f64 = (0..n_atom)
            .map(|g| 0.5 * charge_atom[g] * phi_atom[g])
            .sum();
        let mut e_el_nuc = 0.0;
        let mut nuclear_forces = Vec::with_capacity(solid.charges.len());
        for (ia, &za) in solid.charges.iter().enumerate() {
            let (p_val, p_grad) = phi_spline.eval_value_and_grad(solid.grid.rules[ia].center);
            e_el_nuc -= 0.5 * za * p_val;
            nuclear_forces.push(std::array::from_fn(|k| 0.5 * za * p_grad[k]));
        }
        let e_el = e_el_elec + e_el_nuc;

        // 6. The exact derivatives of the discrete energy: the polarization potential enters it
        //    through the spline at the atoms' points and nuclei, whose adjoint sources the
        //    adjoint reaction field; that gives the derivatives with respect to the box density
        //    and the vacuum potential, and the adjoint of the multipoles takes the latter back to
        //    the atom-centered grid.
        let centers: Vec<[f64; 3]> = solid.grid.rules.iter().map(|r| r.center).collect();
        let mut points = solid.grid.points.clone();
        points.extend_from_slice(&centers);
        let mut weights: Vec<f64> = charge_atom.iter().map(|q| 0.5 * q).collect();
        weights.extend(solid.charges.iter().map(|z| -0.5 * z));
        let dphi =
            PeriodicSpline3D::adjoint(ctx, shape, [0.0; 3], self.cell_cols, &points, &weights)?;
        let adjoint = reaction_field_adjoint(
            &self.box_grid,
            fft,
            &self.model,
            &rho_cav,
            &phi_vac,
            &grad_phi_vac,
            &rf,
            net_charge,
            &dphi,
            tolerance.min(ADJOINT_TOLERANCE),
        )?;
        let (vacuum, vacuum_forces, vacuum_virial) = solid.es.vacuum_adjoint_with(
            &solid.grid,
            &atom_pots,
            &solid.charges,
            shape,
            &self.box_points,
            &mask,
            &adjoint.phi_vac,
            &adjoint.grad_phi_vac,
            fft,
            compute_forces,
        )?;
        drop(fft_guard);
        let v_solv_atom: Vec<f64> = (0..n_atom)
            .map(|g| 0.5 * phi_atom[g] + vacuum[g].report() + adjoint.net_charge)
            .collect();
        let grad_v_solv_atom: Vec<[f64; 3]> =
            grad_phi_atom.iter().map(|g| g.map(|v| 0.5 * v)).collect();
        let mut virial = [[0.0f64; 3]; 3];
        if compute_forces {
            for (f, v) in nuclear_forces.iter_mut().zip(&vacuum_forces) {
                for k in 0..3 {
                    f[k] += v[k];
                }
            }
            let (sampled, sampled_virial) = self.box_forces(solid, &d_f64, &adjoint.density);
            for (f, v) in nuclear_forces.iter_mut().zip(&sampled) {
                for k in 0..3 {
                    f[k] += v[k];
                }
            }
            virial = adjoint.virial;
            for i in 0..3 {
                for j in 0..3 {
                    virial[i][j] += vacuum_virial[i][j] + sampled_virial[i][j];
                }
            }
            for g in 0..n_atom {
                let center = solid.grid.rules[solid.grid.owner[g] as usize].center;
                let offset: [f64; 3] = std::array::from_fn(|k| solid.grid.points[g][k] - center[k]);
                for i in 0..3 {
                    for j in 0..3 {
                        virial[i][j] -= 0.5 * charge_atom[g] * grad_phi_atom[g][i] * offset[j];
                    }
                }
            }
        }
        let ion_remainder = rf.state.e_total - rf.state.e_electrostatic - rf.state.e_cavitation;
        let e_total = e_el + rf.state.e_cavitation + ion_remainder;

        let mut state = rf.state;
        state.e_electrostatic = e_el;
        state.e_total = e_total;

        let eval = CrystalSolvationEval {
            state,
            v_solv_atom,
            grad_v_solv_atom,
            box_potential: adjoint.density,
            nuclear_forces,
            continuum_virial: virial,
            forces_ready: compute_forces,
        };
        if let Ok(mut guard) = self.last_eval.lock() {
            *guard = Some(eval.clone());
        }
        Ok(eval)
    }
}
