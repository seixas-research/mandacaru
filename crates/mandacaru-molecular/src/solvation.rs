//! Implicit continuum solvation (SCCS-GPE + Poisson-Boltzmann electrolyte + cavitation) for
//! all-electron `NAO` molecules, plus the shared periodic 3D cubic B-spline interpolator used
//! by both molecular and periodic `NAO` solvation.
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
use mandacaru_periodic::solvation::{
    reaction_field_adjoint, reaction_field_adjoint_tangent, reaction_field_tangent,
    solve_solvation_reaction_field, ReactionFieldAdjoint, ReactionFieldChange, ReactionFieldResult,
    SolvationState, SolventModel,
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

/// The exponent of the nuclear core floor of the cavity density, and the squared radius it is cut at.
const ALPHA_CORE: f64 = 8.0;
const CORE_REACH2: f64 = 3.0;

/// The spacing the solvent box is built for (Bohr) and the most points it takes along an axis.
pub(crate) const BOX_SPACING: f64 = 0.40;
pub(crate) const BOX_POINTS: usize = 64;

/// The lines of the `[IMPLICIT SOLVATION]` block stating the solvent's box of `shape` points over
/// edges of `lengths` Bohr, with a warning when the point cap left it coarser than asked.
pub fn box_txt(shape: [usize; 3], lengths: [f64; 3]) -> String {
    let h: [f64; 3] = std::array::from_fn(|d| lengths[d] / shape[d] as f64);
    let mut text = format!(
        "box_grid: {} x {} x {} points, spacing_bohr: {:.4} x {:.4} x {:.4} \
         (target {BOX_SPACING:.2}, at most {BOX_POINTS} points per axis)\n",
        shape[0], shape[1], shape[2], h[0], h[1], h[2]
    );
    if h.iter().any(|&h| h > BOX_SPACING * (1.0 + 1e-9)) {
        text.push_str(&format!(
            "WARNING: the cap of {BOX_POINTS} points per axis makes the solvent box coarser than \
             {BOX_SPACING:.2} Bohr\n"
        ));
    }
    text
}

/// The relative residual of the reaction field behind a force, and of every adjoint solve.
const ADJOINT_TOLERANCE: f64 = 1e-10;

/// The relative residual of the reaction field whose differences give its response to the density.
const RESPONSE_TOLERANCE: f64 = 1e-12;

/// The reaction field a converged Hartree-Fock reference leaves in its integrals: the one-body
/// operator holds the potential of the reference density and the constant the rest of the
/// solvation free energy. The forces of a state on these integrals need the solvent's response to
/// the density, taken by central differences of the potential and of the explicit gradient.
pub struct ReactionField<R: crate::real::MolecularReal> {
    pub(crate) solvent: std::sync::Arc<MolecularSolvation>,
    /// The total density of the reference in the raw atomic-orbital basis.
    pub(crate) density: DMatrix<R>,
}

impl<R: crate::real::MolecularReal> ReactionField<R> {
    /// The explicit derivative (`3 * atoms`) of the solvation energy of the total density
    /// `density` (raw atomic orbitals) at fixed coefficients.
    pub(crate) fn explicit(
        &self,
        integrals: &crate::MolecularIntegrals<R>,
        engine: &Engine<R>,
        density: &DMatrix<R>,
    ) -> Result<Vec<R>> {
        // One spin entry is a closed shell's: each spin holds half of the density.
        let spins = [density * R::constant(0.5)];
        let mut out = vec![R::ZERO; 3 * engine.grid.centers.len()];
        if let Some(parts) =
            integrals.atomic_solvent_gradient(&self.solvent, engine, &spins, density)?
        {
            for part in &parts {
                for (out, part) in out.iter_mut().zip(part) {
                    *out += *part;
                }
            }
        }
        Ok(out)
    }

    /// The derivative of [`Self::explicit`] at the reference density along `change`.
    pub(crate) fn explicit_along(
        &self,
        integrals: &crate::MolecularIntegrals<R>,
        engine: &Engine<R>,
        change: &DMatrix<R>,
    ) -> Result<Vec<R>> {
        let (ctx, basis) = (&integrals.context, &integrals.basis);
        let (base, along) =
            self.solvent
                .derivative(ctx, engine, Some(basis), &self.density, change)?;
        let mut out = vec![R::ZERO; 3 * engine.grid.centers.len()];
        let mut held = base.ok_or_else(|| invalid("the solvent kept no gradient"))?;
        held.nuclear_gradient.iter_mut().for_each(|g| *g = [0.0; 3]);
        held.length_gradient = [0.0; 3];
        let along = along.ok_or_else(|| invalid("the solvent kept no gradient"))?;
        // The explicit gradient is bilinear in the density and in the reaction field.
        for (density, field) in [(change, &held), (&self.density, &along.eval)] {
            let spins = [density * R::constant(0.5)];
            let parts = integrals.solvent_terms(engine, &spins, density, field)?;
            for part in &parts {
                for (out, part) in out.iter_mut().zip(part) {
                    *out += *part;
                }
            }
        }
        Ok(out)
    }

    /// The reference density the field is taken about.
    pub(crate) fn density(&self) -> &DMatrix<R> {
        &self.density
    }

    /// The change of the solvation potential matrix (raw atomic orbitals) to first order in the
    /// total density change `change`.
    pub(crate) fn response(
        &self,
        ctx: &Context,
        engine: &Engine<R>,
        change: &DMatrix<R>,
    ) -> Result<DMatrix<R>> {
        let (_, along) = self
            .solvent
            .derivative(ctx, engine, None, &self.density, change)?;
        let v = along
            .ok_or_else(|| invalid("the solvent kept no potential"))?
            .potential;
        Ok((&v + v.transpose()) * R::constant(0.5))
    }
}

/// What [`MolecularSolvation::derivative`] gives along a density change: the potential matrix's
/// derivative and that of the evaluation behind it.
struct Along<R: crate::real::MolecularReal> {
    potential: DMatrix<R>,
    eval: MolecularSolvationEval,
}

impl<R: crate::real::MolecularReal> crate::MolecularIntegrals<R> {
    /// The solvent of a state on these integrals: attached to them, or held in the frozen
    /// reaction field of a solvated Hartree-Fock reference; `None` in vacuum.
    pub fn solvent_workspace(&self) -> Option<&MolecularSolvation> {
        self.solvent
            .as_deref()
            .or_else(|| self.reaction.as_ref().map(|r| &*r.solvent))
    }

    /// The reaction field a response about the total density `density` (raw atomic orbitals)
    /// moves: the frozen one of a solvated Hartree-Fock reference, else the one of the attached
    /// solvent; `None` in vacuum.
    pub(crate) fn reaction_about(&self, density: DMatrix<R>) -> Option<ReactionField<R>> {
        match (&self.reaction, &self.solvent) {
            (Some(reaction), _) => Some(ReactionField {
                solvent: reaction.solvent.clone(),
                density: reaction.density.clone(),
            }),
            (None, Some(solvent)) => Some(ReactionField {
                solvent: solvent.clone(),
                density,
            }),
            (None, None) => None,
        }
    }

    /// The change of the reaction field's potential to first order in the total density change
    /// `x`, both in the orthonormal basis; zero without a frozen reaction field.
    pub(crate) fn reaction_response(&self, x: &DMatrix<R>) -> Result<DMatrix<R>> {
        let (Some(reaction), Some(engine)) = (&self.reaction, &self.atomic) else {
            return Ok(DMatrix::zeros(x.nrows(), x.ncols()));
        };
        let l = &self.lowdin;
        let change = l * x * l.transpose();
        let v = reaction.response(&self.context, engine, &change)?;
        Ok(l.tr_mul(&v) * l)
    }

    /// Restricted, unrestricted or generalized Hartree-Fock in an implicit solvent: the converged
    /// state and the integrals that hold its frozen reaction field, so that a Hamiltonian built
    /// on them has the reference's energy at the reference determinant. `noncollinear` (the
    /// moment vector of every atom, the charge and the electron count) starts a generalized run.
    pub fn solvated_hartree_fock(
        &self,
        method: &str,
        particles: [usize; 2],
        noncollinear: Option<(&[[f64; 3]], i32, Option<usize>)>,
        options: &crate::ScfOptions,
    ) -> Result<(Self, crate::MeanField<R>)> {
        if !matches!(method, "rhf" | "uhf" | "ghf") {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "Hartree-Fock is 'rhf', 'uhf' or 'ghf', not {method:?}"
            )));
        }
        if noncollinear.is_some() && method != "ghf" {
            return Err(invalid(
                "noncollinear initial moments (one vector per atom) require method='ghf'",
            ));
        }
        let (Some(solvent), Some(engine)) = (&self.solvent, &self.atomic) else {
            return Err(invalid("the integrals carry no implicit solvent"));
        };
        // The atom-centered routes hold the reaction field: a generalized run is the spinor one
        // with all the exchange and no functional.
        let mut state = match (method, noncollinear) {
            ("ghf", Some((moments, charge, electrons))) => {
                self.spinor_kohn_sham_noncollinear("hf", charge, moments, electrons, options)?
            }
            ("ghf", None) => self.spinor_kohn_sham("hf", particles[0] + particles[1], options)?,
            _ => self.kohn_sham("hf", particles, method == "uhf", options)?,
        };
        // A Hartree-Fock state: its gradients and responses are not those of a functional.
        state.functional = None;
        let (l, m) = (&self.lowdin, self.m());
        let mut total = DMatrix::<R>::zeros(m, m);
        for density in &state.densities {
            let part = if method == "ghf" {
                (density.view((0, 0), (m, m)) + density.view((m, m), (m, m))).map(|v| v.re)
            } else {
                density.map(|v| v.re)
            };
            total += l * part * l.transpose();
        }
        if state.densities.len() == 1 && method != "ghf" {
            total *= R::constant(2.);
        }
        let (energy, v_ao) = solvent.potential(&self.context, engine, &total)?;
        let shift = energy - total.component_mul(&v_ao).sum();
        let v = l.tr_mul(&v_ao) * l;
        let m = self.m();
        let mut dressed = self.converted::<R>()?;
        for i in 0..m {
            for j in 0..m {
                dressed.one.as_mut_slice()[i * m + j] += v[(i, j)];
            }
        }
        dressed.nuclear += shift;
        state.electronic_energy -= shift;
        dressed.solvent = None;
        dressed.reaction = Some(std::sync::Arc::new(ReactionField {
            solvent: solvent.clone(),
            density: total,
        }));
        Ok((dressed, state))
    }
}

/// The box's side of one density matrix.
struct BoxState<R> {
    d_phi: DMatrix<f64>,
    rho_cav: Vec<f64>,
    mask: Vec<bool>,
    rho_atom: Vec<R>,
    phi_vac: Vec<f64>,
    grad_phi_vac: [Vec<f64>; 3],
    net_charge: f64,
    rf: ReactionFieldResult,
    fft: Fft3,
}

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
    /// The exact derivative of the discrete solvation energy with respect to the density at every
    /// atom-centered grid point, divided by the point's weight (but for the part taken through
    /// the box density, which the potential matrix already holds).
    pub v_solv_atom: Vec<f64>,
    /// The derivative of the part of the energy that moves with the atom-centered points: half
    /// the gradient of the splined polarization potential.
    pub grad_v_solv_atom: Vec<[f64; 3]>,
    /// The energy gradient of the atoms' motion at a fixed density matrix and a fixed box beside
    /// what moves with the atom-centered grid: nuclei, box-sampled orbitals and core floor, and
    /// the multipoles of the vacuum potential (Hartree/Bohr); zero unless forces were asked for.
    pub nuclear_gradient: Vec<[f64; 3]>,
    /// The derivative of the energy with respect to the box's edge lengths at a fixed origin,
    /// point counts, atoms and density matrix (Hartree/Bohr); zero unless forces were asked for.
    pub length_gradient: [f64; 3],
}

/// Implicit continuum solvation workspace attached to a molecular `NAO` `MolecularIntegrals`.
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
    /// Cached static nuclear `-Z/r` potential and `+Z r/r^3` gradient on box points outside cores.
    nuc_box: OnceLock<(Vec<f64>, [Vec<f64>; 3])>,
    /// Cached 3D FFT plan reused across SCF iterations (taken for a solve and returned on exit).
    fft_pool: Mutex<Option<Fft3>>,
    live: AtomicBool,
    warm_phi_pol: Mutex<Vec<f64>>,
    last_eval: Mutex<Option<MolecularSolvationEval>>,
}

impl MolecularSolvation {
    /// Build a padded Cartesian box around the molecule (`padding >= 7.0` Bohr, spacing ~0.35 Bohr)
    /// and pre-evaluate the `NAO` basis functions on the box grid once.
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
        let mut origin = [0.0; 3];
        let mut shape = [0usize; 3];
        let mut step = [0.0; 3];
        let mut lengths = [0.0; 3];
        for d in 0..3 {
            origin[d] = lo[d] - PADDING;
            let span = (hi[d] - lo[d]) + 2.0 * PADDING;
            let n = ((span / BOX_SPACING).ceil() as usize).clamp(20, BOX_POINTS);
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
            nuc_box: OnceLock::new(),
            fft_pool: Mutex::new(None),
            live: AtomicBool::new(true),
            warm_phi_pol: Mutex::new(Vec::new()),
            last_eval: Mutex::new(None),
        })
    }

    /// [`box_txt`] of this box.
    pub fn box_txt(&self) -> String {
        box_txt(
            self.box_grid.index.shape(),
            std::array::from_fn(|d| self.box_cell[(d, d)]),
        )
    }

    /// Forget the last reaction field: the next solve starts from none, so that equal densities
    /// give equal potentials bit for bit.
    pub(crate) fn cold_start(&self) {
        if let Ok(mut warm) = self.warm_phi_pol.lock() {
            warm.clear();
        }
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
        self.solve(
            ctx,
            engine,
            total_ao,
            None,
            mandacaru_periodic::solvation::REACTION_TOLERANCE,
        )
    }

    /// [`Self::evaluate`] with a tightly solved reaction field, the reported state of the last
    /// evaluation left as it was.
    pub(crate) fn potential<R: GridReal>(
        &self,
        ctx: &Context,
        engine: &Engine<R>,
        total_ao: &DMatrix<R>,
    ) -> Result<(R, DMatrix<R>)> {
        let kept = self.last_eval();
        let out = self.solve(ctx, engine, total_ao, None, RESPONSE_TOLERANCE);
        if let Ok(mut guard) = self.last_eval.lock() {
            *guard = kept;
        }
        out
    }

    /// The forces' part of [`Self::evaluate`] at a converged density: the reaction field solved
    /// tightly, with the explicit nuclear gradient in the returned evaluation, at a fixed box,
    /// and the derivative with respect to the box's edges (the caller moves the box's faces
    /// with the extreme atoms).
    pub fn gradient<R: GridReal>(
        &self,
        ctx: &Context,
        engine: &Engine<R>,
        basis: &Basis,
        total_ao: &DMatrix<R>,
    ) -> Result<Option<MolecularSolvationEval>> {
        self.solve(ctx, engine, total_ao, Some(basis), ADJOINT_TOLERANCE)?;
        Ok(self.last_eval())
    }

    fn solve<R: GridReal>(
        &self,
        ctx: &Context,
        engine: &Engine<R>,
        total_ao: &DMatrix<R>,
        forces: Option<&Basis>,
        tolerance: f64,
    ) -> Result<(R, DMatrix<R>)> {
        let m = engine.m();
        if !self.live.load(Ordering::Relaxed) {
            return Ok((R::ZERO, DMatrix::zeros(m, m)));
        }
        self.solve_live(ctx, engine, total_ao, forces, tolerance)
    }

    /// The electrons, the vacuum potential and the solved reaction field on the box.
    fn box_state<R: GridReal>(
        &self,
        ctx: &Context,
        engine: &Engine<R>,
        total_ao: &DMatrix<R>,
        tolerance: f64,
    ) -> Result<BoxState<R>> {
        let m = engine.m();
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
                        if r2 < CORE_REACH2 {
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
        let (nuc_val, nuc_grad) = self.nuc_box.get_or_init(|| {
            let mut phi_n = vec![0.0; n_box];
            let mut grad_n = [vec![0.0; n_box], vec![0.0; n_box], vec![0.0; n_box]];
            let parts: Vec<(f64, [f64; 3])> = (0..n_box)
                .into_par_iter()
                .map(|idx| {
                    if core_box[idx] >= rho_cut * 1.05 {
                        return (0.0, [0.0; 3]);
                    }
                    let p = self.box_points[idx];
                    let mut v = 0.0;
                    let mut g = [0.0; 3];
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
                        v -= za * inv_r;
                        g[0] += za * dx * inv_r3;
                        g[1] += za * dy * inv_r3;
                        g[2] += za * dz * inv_r3;
                    }
                    (v, g)
                })
                .collect();
            for (idx, (v, g)) in parts.into_iter().enumerate() {
                phi_n[idx] = v;
                grad_n[0][idx] = g[0];
                grad_n[1][idx] = g[1];
                grad_n[2][idx] = g[2];
            }
            (phi_n, grad_n)
        });
        for idx in 0..n_box {
            if !mask[idx] {
                continue;
            }
            phi_vac[idx] += nuc_val[idx];
            grad_phi_vac[0][idx] += nuc_grad[0][idx];
            grad_phi_vac[1][idx] += nuc_grad[1][idx];
            grad_phi_vac[2][idx] += nuc_grad[2][idx];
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
        let mut fft = match self.fft_pool.lock().ok().and_then(|mut g| g.take()) {
            Some(plan) => plan,
            None => Fft3::new(ctx, self.box_grid.index.shape())?,
        };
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
                tolerance,
            )?;
            warm.clear();
            warm.extend_from_slice(&out.phi_pol);
            out
        };
        Ok(BoxState {
            d_phi,
            rho_cav,
            mask,
            rho_atom,
            phi_vac,
            grad_phi_vac,
            net_charge,
            rf,
            fft,
        })
    }

    /// [`Self::solve`] of a live solvent.
    fn solve_live<R: GridReal>(
        &self,
        ctx: &Context,
        engine: &Engine<R>,
        total_ao: &DMatrix<R>,
        forces: Option<&Basis>,
        tolerance: f64,
    ) -> Result<(R, DMatrix<R>)> {
        let BoxState {
            d_phi,
            rho_cav,
            mask,
            rho_atom,
            phi_vac,
            grad_phi_vac,
            net_charge,
            rf,
            mut fft,
        } = self.box_state(ctx, engine, total_ao, tolerance)?;

        // 5. Cubic B-spline interpolation of phi_pol back to the atom-centered grid & nuclei
        let shape = self.box_grid.index.shape();
        let phi_spline =
            PeriodicSpline3D::new(ctx, shape, self.box_origin, self.box_cell, &rf.phi_pol)?;

        let n_atom = engine.grid.len();
        let (phi_atom, grad_phi_atom): (Vec<f64>, Vec<[f64; 3]>) = (0..n_atom)
            .into_par_iter()
            .map(|g| phi_spline.eval_value_and_grad_in_box(engine.grid.points[g]))
            .unzip();
        let charge_atom: Vec<f64> = (0..n_atom)
            .map(|g| (rho_atom[g] * engine.grid.weight[g]).report())
            .collect();

        // Variationally exact electrostatic energy on the atom-centered grid + exact nuclei:
        //   E_el = 1/2 int_atom n(r) phi_pol(r) dr - 1/2 sum_A Z_A phi_pol(R_A)
        let e_el_elec: f64 = (0..n_atom)
            .map(|g| 0.5 * charge_atom[g] * phi_atom[g])
            .sum();
        let mut e_el_nuc = 0.0;
        let mut nuclear_gradient = Vec::with_capacity(engine.charges.len());
        for (ia, &za) in engine.charges.iter().enumerate() {
            let (p_val, p_grad) = phi_spline.eval_value_and_grad_in_box(engine.grid.centers[ia]);
            e_el_nuc -= 0.5 * za * p_val;
            nuclear_gradient.push(std::array::from_fn(|k| -0.5 * za * p_grad[k]));
        }
        let e_el = e_el_elec + e_el_nuc;
        let ion_remainder = rf.state.e_total - rf.state.e_electrostatic - rf.state.e_cavitation;
        let e_total = e_el + rf.state.e_cavitation + ion_remainder;

        let mut state = rf.state.clone();
        state.e_electrostatic = e_el;
        state.e_total = e_total;

        // 6. The exact derivatives of the discrete energy: the polarization potential enters it
        //    through the spline at the atoms' points and nuclei, whose adjoint sources the
        //    adjoint reaction field; that gives the derivatives with respect to the box density
        //    and the vacuum potential, and the adjoint of the multipoles takes the latter back to
        //    the atom-centered grid.
        let inside = |p: [f64; 3]| {
            (0..3).all(|d| {
                let frac = (p[d] - self.box_origin[d]) / self.box_cell[(d, d)];
                (0.0..1.0).contains(&frac)
            })
        };
        let mut points = engine.grid.points.clone();
        points.extend_from_slice(&engine.grid.centers);
        let mut weights: Vec<f64> = charge_atom.iter().map(|q| 0.5 * q).collect();
        weights.extend(engine.charges.iter().map(|z| -0.5 * z));
        for (w, &p) in weights.iter_mut().zip(&points) {
            if !inside(p) {
                *w = 0.0;
            }
        }
        let dphi = PeriodicSpline3D::adjoint(
            ctx,
            shape,
            self.box_origin,
            self.box_cell,
            &points,
            &weights,
        )?;
        let adjoint = reaction_field_adjoint(
            &self.box_grid,
            &mut fft,
            &self.model,
            &rho_cav,
            &phi_vac,
            &grad_phi_vac,
            &rf,
            net_charge,
            &dphi,
            tolerance.min(ADJOINT_TOLERANCE),
        )?;
        if let Ok(mut guard) = self.fft_pool.lock() {
            *guard = Some(fft);
        }
        let vacuum = hartree::adjoint_at_points(
            &engine.grid,
            engine.lmax,
            &self.box_points,
            &mask,
            &adjoint.phi_vac,
            &adjoint.grad_phi_vac,
        )?;
        let v_solv_atom: Vec<f64> = (0..n_atom)
            .map(|g| 0.5 * phi_atom[g] + vacuum[g].report() + adjoint.net_charge)
            .collect();
        let grad_v_solv_atom: Vec<[f64; 3]> =
            grad_phi_atom.iter().map(|g| g.map(|v| 0.5 * v)).collect();
        let mut length_gradient = [0.0; 3];
        if let Some(basis) = forces {
            // The box grows with the extremes of the atoms. Its points move by their fraction
            // of the edge, which is moving every atom the other way past each point; the
            // operator of the box strains; and the spline is sampled at another fraction.
            let edge: [f64; 3] = std::array::from_fn(|d| self.box_cell[(d, d)]);
            for d in 0..3 {
                let along: Vec<f64> = self
                    .box_points
                    .iter()
                    .map(|p| (p[d] - self.box_origin[d]) / edge[d])
                    .collect();
                let scaled =
                    |v: &[f64]| -> Vec<f64> { v.iter().zip(&along).map(|(v, f)| v * f).collect() };
                let weighted = ReactionFieldAdjoint {
                    density: scaled(&adjoint.density),
                    phi_vac: scaled(&adjoint.phi_vac),
                    grad_phi_vac: std::array::from_fn(|k| scaled(&adjoint.grad_phi_vac[k])),
                    net_charge: adjoint.net_charge,
                    virial: adjoint.virial,
                };
                let electrons = hartree::point_potential_gradient(
                    &engine.grid,
                    engine.lmax,
                    &rho_atom,
                    &self.box_points,
                    &mask,
                    &weighted.phi_vac,
                    &weighted.grad_phi_vac,
                )?;
                let sampled = self.box_gradient(basis, engine, &d_phi, &mask, &weighted);
                let points: f64 = electrons
                    .iter()
                    .zip(&sampled)
                    .map(|(a, b)| a[d] + b[d])
                    .sum();
                let mut spline = 0.0;
                for (g, q) in charge_atom.iter().enumerate() {
                    spline += 0.5
                        * q
                        * grad_phi_atom[g][d]
                        * (engine.grid.points[g][d] - self.box_origin[d]);
                }
                for (ia, &za) in engine.charges.iter().enumerate() {
                    let at = engine.grid.centers[ia];
                    let (_, slope) = phi_spline.eval_value_and_grad_in_box(at);
                    spline -= 0.5 * za * slope[d] * (at[d] - self.box_origin[d]);
                }
                length_gradient[d] = adjoint.virial[d][d] / edge[d] - points - spline / edge[d];
            }
            let electrons = hartree::point_potential_gradient(
                &engine.grid,
                engine.lmax,
                &rho_atom,
                &self.box_points,
                &mask,
                &adjoint.phi_vac,
                &adjoint.grad_phi_vac,
            )?;
            let sampled = self.box_gradient(basis, engine, &d_phi, &mask, &adjoint);
            for (a, g) in nuclear_gradient.iter_mut().enumerate() {
                for k in 0..3 {
                    g[k] += electrons[a][k] + sampled[a][k];
                }
            }
        } else {
            nuclear_gradient.iter_mut().for_each(|g| *g = [0.0; 3]);
        }

        // Build AO potential matrix V_solv = phi diag(w v) phi^T + phi_box diag(v_box) phi_box^T
        let weighted: Vec<R> = (0..n_atom)
            .map(|g| engine.grid.weight[g] * R::constant(v_solv_atom[g]))
            .collect();
        let v_mat = self.potential_matrix(engine, &weighted, &adjoint.density);

        if let Ok(mut guard) = self.last_eval.lock() {
            *guard = Some(MolecularSolvationEval {
                state,
                v_solv_atom,
                grad_v_solv_atom,
                nuclear_gradient,
                length_gradient,
            });
        }
        Ok((R::constant(e_total), v_mat))
    }

    /// The derivative of the potential matrix and, with `basis`, of the forces' part of the
    /// evaluation at the total density `total_ao` along `change`, with the evaluation at
    /// `total_ao`: the linearized reaction field and its linearized adjoint, no step.
    #[allow(clippy::type_complexity)]
    fn derivative<R: GridReal + crate::real::MolecularReal>(
        &self,
        ctx: &Context,
        engine: &Engine<R>,
        basis: Option<&Basis>,
        total_ao: &DMatrix<R>,
        change: &DMatrix<R>,
    ) -> Result<(Option<MolecularSolvationEval>, Option<Along<R>>)> {
        let kept = self.last_eval();
        self.solve(ctx, engine, total_ao, basis, ADJOINT_TOLERANCE)?;
        let base = self.last_eval();
        if let Ok(mut guard) = self.last_eval.lock() {
            *guard = kept;
        }
        let BoxState {
            d_phi,
            rho_cav,
            mask,
            rho_atom,
            phi_vac,
            grad_phi_vac,
            net_charge,
            rf,
            mut fft,
        } = self.box_state(ctx, engine, total_ao, ADJOINT_TOLERANCE)?;
        let m = engine.m();
        let n_box = self.box_points.len();
        let n_atom = engine.grid.len();
        let d_change = DMatrix::<f64>::from_fn(m, m, |i, j| change[(i, j)].report());
        let dd_phi = &d_change * &self.ao_box;
        let drho_box: Vec<f64> = (0..n_box)
            .into_par_iter()
            .map(|g| {
                let (mut at, mut along) = (0.0, 0.0);
                for a in 0..m {
                    at += self.ao_box[(a, g)] * d_phi[(a, g)];
                    along += self.ao_box[(a, g)] * dd_phi[(a, g)];
                }
                // The density is cut at zero.
                if at > 0.0 {
                    along
                } else {
                    0.0
                }
            })
            .collect();
        let drho_atom = engine.density(change);
        let (dphi_vac, dgrad_phi_vac) = hartree::potential_and_gradient_at_points(
            &engine.grid,
            engine.lmax,
            &drho_atom,
            &self.box_points,
            &mask,
        )?;
        let dnet_charge: f64 = drho_atom
            .iter()
            .zip(&engine.grid.weight)
            .map(|(r, w)| (*r * *w).report())
            .sum();
        let moved = ReactionFieldChange {
            density: &drho_box,
            phi_vac: &dphi_vac,
            grad_phi_vac: &dgrad_phi_vac,
            net_charge: dnet_charge,
        };
        let drf = reaction_field_tangent(
            &self.box_grid,
            &mut fft,
            &self.model,
            &rho_cav,
            &phi_vac,
            &grad_phi_vac,
            &rf,
            &moved,
            ADJOINT_TOLERANCE,
        )?;
        let shape = self.box_grid.index.shape();
        let spline = |values: &[f64]| {
            PeriodicSpline3D::new(ctx, shape, self.box_origin, self.box_cell, values)
        };
        let phi_spline = spline(&rf.phi_pol)?;
        let dphi_spline = spline(&drf.phi_pol)?;
        let at_points = |spline: &PeriodicSpline3D| -> (Vec<f64>, Vec<[f64; 3]>) {
            (0..n_atom)
                .into_par_iter()
                .map(|g| spline.eval_value_and_grad_in_box(engine.grid.points[g]))
                .unzip()
        };
        let (_, grad_phi_atom) = at_points(&phi_spline);
        let (dphi_atom, dgrad_phi_atom) = at_points(&dphi_spline);
        let charges = |rho: &[R]| -> Vec<f64> {
            (0..n_atom)
                .map(|g| (rho[g] * engine.grid.weight[g]).report())
                .collect()
        };
        let (charge_atom, dcharge_atom) = (charges(&rho_atom), charges(&drho_atom));
        let inside = |p: [f64; 3]| {
            (0..3).all(|d| {
                let frac = (p[d] - self.box_origin[d]) / self.box_cell[(d, d)];
                (0.0..1.0).contains(&frac)
            })
        };
        let mut points = engine.grid.points.clone();
        points.extend_from_slice(&engine.grid.centers);
        let weights = |electrons: &[f64], nuclei: f64| -> Vec<f64> {
            let mut weights: Vec<f64> = electrons.iter().map(|q| 0.5 * q).collect();
            weights.extend(engine.charges.iter().map(|z| nuclei * z));
            for (w, &p) in weights.iter_mut().zip(&points) {
                if !inside(p) {
                    *w = 0.0;
                }
            }
            weights
        };
        let adjoint_of = |w: &[f64]| {
            PeriodicSpline3D::adjoint(ctx, shape, self.box_origin, self.box_cell, &points, w)
        };
        let source = adjoint_of(&weights(&charge_atom, -0.5))?;
        let dsource = adjoint_of(&weights(&dcharge_atom, 0.0))?;
        let adjoint = reaction_field_adjoint(
            &self.box_grid,
            &mut fft,
            &self.model,
            &rho_cav,
            &phi_vac,
            &grad_phi_vac,
            &rf,
            net_charge,
            &source,
            ADJOINT_TOLERANCE,
        )?;
        let dadjoint = reaction_field_adjoint_tangent(
            &self.box_grid,
            &mut fft,
            &self.model,
            &rho_cav,
            &phi_vac,
            &grad_phi_vac,
            &rf,
            net_charge,
            &source,
            &moved,
            &drf,
            &dsource,
            ADJOINT_TOLERANCE,
        )?;
        let vacuum = hartree::adjoint_at_points(
            &engine.grid,
            engine.lmax,
            &self.box_points,
            &mask,
            &dadjoint.phi_vac,
            &dadjoint.grad_phi_vac,
        )?;
        let v_solv_atom: Vec<f64> = (0..n_atom)
            .map(|g| 0.5 * dphi_atom[g] + vacuum[g].report() + dadjoint.net_charge)
            .collect();
        let grad_v_solv_atom: Vec<[f64; 3]> =
            dgrad_phi_atom.iter().map(|g| g.map(|v| 0.5 * v)).collect();
        let mut nuclear_gradient = vec![[0.0f64; 3]; engine.charges.len()];
        let mut length_gradient = [0.0; 3];
        if let Some(basis) = basis {
            for (ia, &za) in engine.charges.iter().enumerate() {
                let (_, slope) = dphi_spline.eval_value_and_grad_in_box(engine.grid.centers[ia]);
                nuclear_gradient[ia] = std::array::from_fn(|k| -0.5 * za * slope[k]);
            }
            // The contraction of the atoms' motion with an adjoint field, bilinear in the
            // density and the field.
            let along = |field: &ReactionFieldAdjoint,
                         dfield: &ReactionFieldAdjoint|
             -> Result<(Vec<[f64; 3]>, Vec<[f64; 3]>)> {
                let electrons = |rho: &[R], field: &ReactionFieldAdjoint| {
                    hartree::point_potential_gradient(
                        &engine.grid,
                        engine.lmax,
                        rho,
                        &self.box_points,
                        &mask,
                        &field.phi_vac,
                        &field.grad_phi_vac,
                    )
                };
                let mut first = electrons(&rho_atom, dfield)?;
                for (a, b) in first.iter_mut().zip(electrons(&drho_atom, field)?) {
                    for k in 0..3 {
                        a[k] += b[k];
                    }
                }
                // The box's part has terms without the density: they are taken once.
                let none = DMatrix::<f64>::zeros(m, n_box);
                let mut second = self.box_gradient(basis, engine, &d_phi, &mask, dfield);
                let moved = self.box_gradient(basis, engine, &dd_phi, &mask, field);
                let fixed = self.box_gradient(basis, engine, &none, &mask, field);
                for ((a, b), c) in second.iter_mut().zip(&moved).zip(&fixed) {
                    for k in 0..3 {
                        a[k] += b[k] - c[k];
                    }
                }
                Ok((first, second))
            };
            let edge: [f64; 3] = std::array::from_fn(|d| self.box_cell[(d, d)]);
            for d in 0..3 {
                let share: Vec<f64> = self
                    .box_points
                    .iter()
                    .map(|p| (p[d] - self.box_origin[d]) / edge[d])
                    .collect();
                let scaled = |f: &ReactionFieldAdjoint| {
                    let times = |v: &[f64]| -> Vec<f64> {
                        v.iter().zip(&share).map(|(v, f)| v * f).collect()
                    };
                    ReactionFieldAdjoint {
                        density: times(&f.density),
                        phi_vac: times(&f.phi_vac),
                        grad_phi_vac: std::array::from_fn(|k| times(&f.grad_phi_vac[k])),
                        net_charge: f.net_charge,
                        virial: f.virial,
                    }
                };
                let (electrons, sampled) = along(&scaled(&adjoint), &scaled(&dadjoint))?;
                let contraction: f64 = electrons
                    .iter()
                    .zip(&sampled)
                    .map(|(a, b)| a[d] + b[d])
                    .sum();
                let mut moved = 0.0;
                for g in 0..n_atom {
                    moved += 0.5
                        * (dcharge_atom[g] * grad_phi_atom[g][d]
                            + charge_atom[g] * dgrad_phi_atom[g][d])
                        * (engine.grid.points[g][d] - self.box_origin[d]);
                }
                for (ia, &za) in engine.charges.iter().enumerate() {
                    let at = engine.grid.centers[ia];
                    let (_, slope) = dphi_spline.eval_value_and_grad_in_box(at);
                    moved -= 0.5 * za * slope[d] * (at[d] - self.box_origin[d]);
                }
                length_gradient[d] =
                    dadjoint.virial[d][d] / edge[d] - contraction - moved / edge[d];
            }
            let (electrons, sampled) = along(&adjoint, &dadjoint)?;
            for (a, g) in nuclear_gradient.iter_mut().enumerate() {
                for k in 0..3 {
                    g[k] += electrons[a][k] + sampled[a][k];
                }
            }
        }
        let weighted: Vec<R> = (0..n_atom)
            .map(|g| engine.grid.weight[g] * R::constant(v_solv_atom[g]))
            .collect();
        let potential = self.potential_matrix(engine, &weighted, &dadjoint.density);
        let mut state = base.as_ref().map(|e| e.state.clone()).unwrap_or_default();
        state.e_total = 0.0;
        Ok((
            base,
            Some(Along {
                potential,
                eval: MolecularSolvationEval {
                    state,
                    v_solv_atom,
                    grad_v_solv_atom,
                    nuclear_gradient,
                    length_gradient,
                },
            }),
        ))
    }

    /// `phi diag(weighted) phi^T + phi_box diag(on_box) phi_box^T`.
    fn potential_matrix<R: GridReal>(
        &self,
        engine: &Engine<R>,
        weighted: &[R],
        on_box: &[f64],
    ) -> DMatrix<R> {
        let ones = vec![R::ONE; weighted.len()];
        let mut v_mat = engine
            .accumulate_weighted_matrices(None, weighted, &[Some(ones.as_slice())], &[], &[], &[])
            .0
            .into_iter()
            .next()
            .unwrap_or_else(|| DMatrix::zeros(engine.m(), engine.m()));
        let mut scaled_box = self.ao_box.clone();
        for (mut col, &v) in scaled_box.column_iter_mut().zip(on_box) {
            col *= v;
        }
        let box_part = &scaled_box * self.ao_box.transpose();
        v_mat += box_part.map(R::constant);
        v_mat
    }

    /// The energy gradient of the box-sampled orbitals, the core floor and the nuclear point
    /// charges of the vacuum potential moving with their atoms under the adjoint potentials.
    /// `d_phi` is the density matrix times the orbitals on the box.
    fn box_gradient<R: GridReal>(
        &self,
        basis: &Basis,
        engine: &Engine<R>,
        d_phi: &DMatrix<f64>,
        mask: &[bool],
        adjoint: &ReactionFieldAdjoint,
    ) -> Vec<[f64; 3]> {
        let atoms = engine.charges.len();
        let n_box = self.box_points.len();
        let chunk = 1024;
        let parts: Vec<Vec<[f64; 3]>> = (0..n_box.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let mut memo = RadialMemo::<f64>::default();
                let mut out = vec![[0.0f64; 3]; atoms];
                for g in block * chunk..((block + 1) * chunk).min(n_box) {
                    let pt = self.box_points[g];
                    let v = adjoint.density[g];
                    if v != 0.0 {
                        for (mu, orbital) in basis.orbitals.iter().enumerate() {
                            let gradient = orbital.gradient_with(pt, &mut memo);
                            for k in 0..3 {
                                out[orbital.atom][k] -= 2.0 * v * gradient[k] * d_phi[(mu, g)];
                            }
                        }
                    }
                    for (a, &za) in engine.charges.iter().enumerate() {
                        if za == 0.0 {
                            continue;
                        }
                        let c = engine.grid.centers[a];
                        let r: [f64; 3] = std::array::from_fn(|k| pt[k] - c[k]);
                        let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
                        if r2 < CORE_REACH2 {
                            for k in 0..3 {
                                out[a][k] += v * 2.0 * ALPHA_CORE * r[k] * (-ALPHA_CORE * r2).exp();
                            }
                        }
                        if !mask[g] {
                            continue;
                        }
                        // The vacuum potential of the point charge is -Z / |p - R|.
                        let dist = r2.sqrt().max(1e-12);
                        let inv3 = 1.0 / (dist * dist * dist);
                        let dv: [f64; 3] = std::array::from_fn(|k| adjoint.grad_phi_vac[k][g]);
                        let along = dv[0] * r[0] + dv[1] * r[1] + dv[2] * r[2];
                        for k in 0..3 {
                            out[a][k] -= za * inv3 * adjoint.phi_vac[g] * r[k];
                            out[a][k] -= za * inv3 * (dv[k] - 3.0 * along * r[k] / (dist * dist));
                        }
                    }
                }
                out
            })
            .collect();
        let mut out = vec![[0.0f64; 3]; atoms];
        for part in &parts {
            for (a, b) in out.iter_mut().zip(part) {
                for k in 0..3 {
                    a[k] += b[k];
                }
            }
        }
        out
    }
}
