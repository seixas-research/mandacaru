//! Energy-windowed real-space Local Density of States (LDOS) and Tersoff–Hamann
//! Scanning Tunneling Microscopy (STM) simulation for both molecular and periodic `NAO` DFT.
//!
//! Features:
//! - Energy-windowed LDOS:
//!   $$\rho_{\text{LDOS}}(\mathbf{r}; E_{\min}, E_{\max}) =
//!   \sum_{n,\mathbf{k}} w_{\mathbf{k}} |\psi_{n\mathbf{k}}(\mathbf{r})|^2 \,
//!   W(\epsilon_{n\mathbf{k}}; E_{\min}, E_{\max}, \sigma)$$
//!   with hard step ($\Theta$), Gaussian edge smearing ($\operatorname{erfc}$), or Fermi–Dirac edge
//!   smearing, optional Fermi-level referencing, and spin-resolved (`channels`) + total output.
//! - Direct evaluation on converged periodic `NAO` [`Held`] states (zero SCF re-runs) and
//!   converged molecular [`MeanField`] states.
//! - Real-space 3D volumetric export to standard Gaussian `.cube` and XCrySDen `.xsf` formats
//!   via [`mandacaru_math::volumetric::Field::write`].
//! - Tersoff–Hamann STM simulation mapping positive or negative bias voltage $V_{\text{bias}}$
//!   (in Volts) to $[E_F, E_F + eV_{\text{bias}}]$ (empty states) or $[E_F + eV_{\text{bias}}, E_F]$
//!   (filled states) in both **Constant-Height** mode (2D LDOS map at $z_0$) and
//!   **Constant-Current** mode (2D height map $z(x, y)$ tracing isosurface $\rho_0$ with
//!   log-linear vacuum-tail interpolation).

use crate::atom_centered::periodic::driver::Held;
use crate::atom_centered::periodic::solid::{Solid, SpinorState, State};
use crate::real::MolecularReal;
use crate::{invalid, MeanField, MolecularIntegrals};
use mandacaru_basis::{Basis, RadialMemo};
use mandacaru_math::units::{BOHR_TO_ANGSTROM, EV_TO_HARTREE};
use mandacaru_math::volumetric::Field as VolumetricField;
use mandacaru_math::{Context, Result, SpatialGrid};
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::path::Path;

/// Edge smearing scheme for the energy window $[E_{\min}, E_{\max}]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowSmearing {
    /// Hard indicator $\Theta(E_{\min} \le \epsilon \le E_{\max})$.
    Step,
    /// Integrated Gaussian edge smearing:
    /// $\frac{1}{2}[\operatorname{erfc}((\epsilon - E_{\max})/(\sqrt{2}\sigma))
    /// - \operatorname{erfc}((\epsilon - E_{\min})/(\sqrt{2}\sigma))]$.
    Gaussian { sigma_ha: f64 },
    /// Fermi–Dirac edge smearing: $f(\epsilon - E_{\max}, T) - f(\epsilon - E_{\min}, T)$.
    FermiDirac { width_ha: f64 },
}

/// Energy window specification for LDOS evaluation.
#[derive(Clone, Copy, Debug)]
pub struct LdosWindow {
    /// Lower bound of the window in Hartree (relative to $E_F$ if `fermi_referenced = true`).
    pub e_min_ha: f64,
    /// Upper bound of the window in Hartree (relative to $E_F$ if `fermi_referenced = true`).
    pub e_max_ha: f64,
    /// If true, shift `[e_min_ha, e_max_ha]` by the Fermi level $E_F$.
    pub fermi_referenced: bool,
    /// Optional edge smearing around $E_{\min}$ and $E_{\max}$.
    pub smearing: WindowSmearing,
}

impl LdosWindow {
    /// Build a Tersoff–Hamann STM energy window from a bias voltage in Volts (eV).
    /// Positive bias probes empty states $[E_F, E_F + e V_{\text{bias}}]$; negative bias probes
    /// filled states $[E_F + e V_{\text{bias}}, E_F]$.
    pub fn from_stm_bias_v(bias_v: f64, smearing: WindowSmearing) -> Result<Self> {
        if !bias_v.is_finite() || bias_v.abs() < 1e-12 {
            return Err(invalid(
                "STM bias voltage must be finite and nonzero (positive for empty states, negative for filled states)",
            ));
        }
        let d_ha = bias_v * EV_TO_HARTREE;
        let (e_min_ha, e_max_ha) = if d_ha > 0.0 { (0.0, d_ha) } else { (d_ha, 0.0) };
        Ok(Self {
            e_min_ha,
            e_max_ha,
            fermi_referenced: true,
            smearing,
        })
    }

    /// Resolve absolute `[lo, hi]` energy bounds in Hartree.
    pub fn resolve(&self, fermi_ha: f64) -> Result<(f64, f64)> {
        if !self.e_min_ha.is_finite() || !self.e_max_ha.is_finite() {
            return Err(invalid("LDOS energy window bounds must be finite"));
        }
        let shift = if self.fermi_referenced { fermi_ha } else { 0.0 };
        let lo = self.e_min_ha + shift;
        let hi = self.e_max_ha + shift;
        if lo > hi {
            return Err(invalid(format!(
                "LDOS energy window requires e_min <= e_max; got [{lo}, {hi}] Ha"
            )));
        }
        Ok((lo, hi))
    }
}

fn fermi_dirac(x: f64, width: f64) -> f64 {
    let t = x / width;
    if t > 50.0 {
        0.0
    } else if t < -50.0 {
        1.0
    } else {
        1.0 / (1.0 + t.exp())
    }
}

/// Evaluate the dimensionless window weight $W(\epsilon; E_{\min}, E_{\max}, \sigma) \in [0, 1]$.
pub fn window_weight(
    energy_ha: f64,
    lo_ha: f64,
    hi_ha: f64,
    smearing: WindowSmearing,
) -> Result<f64> {
    let w = match smearing {
        WindowSmearing::Step => {
            if energy_ha >= lo_ha && energy_ha <= hi_ha {
                1.0
            } else {
                0.0
            }
        }
        WindowSmearing::Gaussian { sigma_ha } => {
            if !(sigma_ha.is_finite() && sigma_ha > 0.0) {
                return Err(invalid(
                    "Gaussian LDOS smearing sigma must be positive and finite",
                ));
            }
            let inv = FRAC_1_SQRT_2 / sigma_ha;
            0.5 * (libm::erfc((energy_ha - hi_ha) * inv) - libm::erfc((energy_ha - lo_ha) * inv))
        }
        WindowSmearing::FermiDirac { width_ha } => {
            if !(width_ha.is_finite() && width_ha > 0.0) {
                return Err(invalid(
                    "Fermi-Dirac LDOS smearing width must be positive and finite",
                ));
            }
            fermi_dirac(energy_ha - hi_ha, width_ha) - fermi_dirac(energy_ha - lo_ha, width_ha)
        }
    };
    Ok(w.clamp(0.0, 1.0))
}

/// 3D real-space LDOS result on a regular grid of shape `[nx, ny, nz]` (C-order: `ix*ny*nz + iy*nz + iz`).
#[derive(Clone, Debug)]
pub struct LdosGrid {
    /// Grid dimensions `[nx, ny, nz]`.
    pub shape: [usize; 3],
    /// Grid origin in Bohr.
    pub origin_bohr: [f64; 3],
    /// Grid voxel step vectors as columns `step_bohr[cart][axis]` (Bohr), matching [`VolumetricField`].
    pub step_bohr: [[f64; 3]; 3],
    /// Periodic cell vectors as rows `cell_bohr[vec][cart]` (Bohr) if periodic.
    pub cell_bohr: Option<[[f64; 3]; 3]>,
    pub periodic: bool,
    /// Atomic numbers and positions (Bohr) for `.cube`/`.xsf` export.
    pub numbers: Vec<u8>,
    pub positions_bohr: Vec<[f64; 3]>,
    /// Spin-resolved LDOS arrays (`channels[spin][point]`, units of $\text{Bohr}^{-3}$).
    /// Length 1 for spin-restricted or spinor, length 2 `[up, down]` for collinear spin-polarized.
    pub channels: Vec<Vec<f64>>,
    /// Total (spin-summed) LDOS at every grid point ($\text{Bohr}^{-3}$).
    pub total: Vec<f64>,
    /// Resolved energy window `[e_min_abs, e_max_abs]` in Hartree.
    pub window_ha: [f64; 2],
    /// Fermi level used (Hartree).
    pub fermi_ha: f64,
    /// Integrated number of states in the window (numerical quadrature $\sum \rho \Delta V$).
    pub integrated_states: f64,
}

impl LdosGrid {
    /// Export the total (or selected spin channel `spin = Some(0 | 1)`) 3D LDOS grid to Gaussian
    /// `.cube` or XCrySDen `.xsf` format using Mandacaru's streaming volumetric writer.
    pub fn write_volumetric(
        &self,
        ctx: &Context,
        path: &Path,
        format: &str,
        spin: Option<usize>,
        comment: &str,
    ) -> Result<()> {
        let data = match spin {
            None => &self.total,
            Some(ch) => self
                .channels
                .get(ch)
                .ok_or_else(|| invalid(format!("spin channel {ch} out of range")))?,
        };
        let charges: Vec<f64> = self.numbers.iter().map(|&z| f64::from(z)).collect();
        let field = VolumetricField {
            shape: self.shape,
            data,
            origin: self.origin_bohr,
            step: self.step_bohr,
            numbers: &self.numbers,
            positions: &self.positions_bohr,
            charges: &charges,
        };
        field.write(ctx, path, format, comment, self.cell_bohr, self.periodic)
    }
}

/// Evaluate periodic `NAO` LDOS per spin channel at arbitrary Cartesian points `points` (Bohr)
/// from a converged collinear [`State`] without re-running SCF.
pub fn periodic_collinear_ldos_at<R: MolecularReal>(
    solid: &Solid<R>,
    basis: &Basis,
    state: &State<R>,
    fermi_ha: f64,
    window: &LdosWindow,
    points: &[[f64; 3]],
) -> Result<(Vec<Vec<f64>>, [f64; 2])> {
    let (lo, hi) = window.resolve(fermi_ha)?;
    let nk = solid.kpoints.len();
    let m = solid.m();

    // Build window-weighted effective occupations (including spin degeneracy for restricted runs).
    let mut weights_per_block: Vec<Vec<f64>> = Vec::with_capacity(state.channels * nk);
    for ch in 0..state.channels {
        for k in 0..nk {
            let b = ch * nk + k;
            let eps = &state.eigenvalues[b];
            let mut w = Vec::with_capacity(m);
            for &e in eps {
                let ww = window_weight(e.report(), lo, hi, window.smearing)?;
                w.push(ww * state.degeneracy);
            }
            weights_per_block.push(w);
        }
    }

    let eval_points = |pts: &[[f64; 3]]| -> Vec<Vec<f64>> {
        // Density matrix per (ch, k): D_b = sum_n w_k W(eps_n) c_n c_n^dagger.
        let densities: Vec<DMatrix<Complex<R>>> = (0..state.channels * nk)
            .map(|b| {
                let c = &state.coefficients[b];
                let wf = &weights_per_block[b];
                let k_w = solid.kpoints[b % nk].weight;
                let active_bands: Vec<(usize, R)> = (0..m)
                    .filter_map(|n| {
                        let scale = wf[n] * k_w;
                        (scale > 1e-15).then_some((n, R::constant(scale)))
                    })
                    .collect();
                if active_bands.is_empty() {
                    return DMatrix::zeros(m, m);
                }
                DMatrix::from_fn(m, m, |a, d| {
                    let mut s = Complex::new(R::ZERO, R::ZERO);
                    for &(n, sc) in &active_bands {
                        s += c[(a, n)] * c[(d, n)].conj() * sc;
                    }
                    s
                })
            })
            .collect();

        let radius: Vec<f64> = basis
            .orbitals
            .iter()
            .map(|o| match &o.radial {
                mandacaru_basis::Radial::Numerical(t) => t.radius(),
                _ => f64::INFINITY,
            })
            .collect();
        let mut by_atom: Vec<Vec<usize>> = vec![vec![]; solid.grid.rules.len()];
        for (o, orbital) in basis.orbitals.iter().enumerate() {
            by_atom[orbital.atom].push(o);
        }
        let largest: Vec<f64> = by_atom
            .iter()
            .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0.0, f64::max))
            .collect();

        let rows: Vec<Vec<f64>> = pts
            .par_iter()
            .map(|p| {
                let mut chi = vec![vec![Complex::new(R::ZERO, R::ZERO); m]; nk];
                let mut memo = RadialMemo::<R>::default();
                for (at, orbs) in by_atom.iter().enumerate() {
                    let c = &solid.grid.rules[at].center;
                    let delta: [f64; 3] = std::array::from_fn(|i| p[i] - c[i]);
                    for t in solid.grid.cell.translations_around(delta, largest[at]) {
                        let q: [f64; 3] = std::array::from_fn(|i| p[i] - t.vector[i]);
                        for &o in orbs {
                            let orbital = &basis.orbitals[o];
                            let d2: f64 = (0..3).map(|i| (q[i] - orbital.center[i]).powi(2)).sum();
                            if d2 > radius[o] * radius[o] {
                                continue;
                            }
                            let v = orbital.evaluate_from_in(q, &mut memo);
                            for (k, kpt) in solid.kpoints.iter().enumerate() {
                                let angle = 2.0
                                    * PI
                                    * (0..3).map(|i| kpt.fraction[i] * t.n[i] as f64).sum::<f64>();
                                chi[k][o] += Complex::new(
                                    R::constant(angle.cos()) * v,
                                    R::constant(angle.sin()) * v,
                                );
                            }
                        }
                    }
                }
                (0..state.channels)
                    .map(|ch| {
                        let mut acc = 0.0f64;
                        for k in 0..nk {
                            let d = &densities[ch * nk + k];
                            let row_k = &chi[k];
                            let mut val = R::ZERO;
                            for a in 0..m {
                                let ca = row_k[a];
                                if ca.re == R::ZERO && ca.im == R::ZERO {
                                    continue;
                                }
                                let mut s = Complex::new(R::ZERO, R::ZERO);
                                for b in 0..m {
                                    s += d[(a, b)] * row_k[b].conj();
                                }
                                val += (ca * s).re;
                            }
                            acc += val.report();
                        }
                        acc.max(0.0)
                    })
                    .collect()
            })
            .collect();

        (0..state.channels)
            .map(|ch| rows.iter().map(|r| r[ch]).collect())
            .collect()
    };

    // Symmetrize over space-group operations if solved on irreducible k-points.
    if let Some(sym) = solid
        .sym
        .as_ref()
        .filter(|_| solid.kpoints.len() < solid.full_kpoints.len())
    {
        let images: Vec<[f64; 3]> = points
            .iter()
            .flat_map(|p| {
                sym.rotations.iter().zip(&sym.translations).map(|(s, t)| {
                    std::array::from_fn(|i| (0..3).map(|j| s[i][j] * p[j]).sum::<f64>() + t[i])
                })
            })
            .collect();
        let raw = eval_points(&images);
        let inv = 1.0 / sym.len() as f64;
        let symmed = raw
            .iter()
            .map(|ch| {
                ch.chunks(sym.len())
                    .map(|c| c.iter().sum::<f64>() * inv)
                    .collect()
            })
            .collect();
        return Ok((symmed, [lo, hi]));
    }

    Ok((eval_points(points), [lo, hi]))
}

/// Evaluate periodic `NAO` spinor LDOS (total $|\psi_\uparrow|^2 + |\psi_\downarrow|^2$)
/// at arbitrary Cartesian points `points` (Bohr) from a converged [`SpinorState`].
pub fn periodic_spinor_ldos_at<R: MolecularReal>(
    solid: &Solid<R>,
    basis: &Basis,
    state: &SpinorState<R>,
    fermi_ha: f64,
    window: &LdosWindow,
    points: &[[f64; 3]],
) -> Result<(Vec<Vec<f64>>, [f64; 2])> {
    let (lo, hi) = window.resolve(fermi_ha)?;
    let nk = solid.kpoints.len();
    let m = solid.m();
    let nb = 2 * m;

    // Charge density matrix per k: sum_n w_k W(eps_n) (c_up c_up^+ + c_dn c_dn^+).
    let mut densities: Vec<DMatrix<Complex<R>>> = Vec::with_capacity(nk);
    for k in 0..nk {
        let c = &state.coefficients[k];
        let eps = &state.eigenvalues[k];
        let k_w = solid.kpoints[k].weight;
        let mut active: Vec<(usize, R)> = Vec::new();
        for (n, &e) in eps.iter().enumerate() {
            let ww = window_weight(e.report(), lo, hi, window.smearing)?;
            if ww * k_w > 1e-15 {
                active.push((n, R::constant(ww * k_w)));
            }
        }
        let d = if active.is_empty() {
            DMatrix::zeros(m, m)
        } else {
            DMatrix::from_fn(m, m, |a, b| {
                let mut s = Complex::new(R::ZERO, R::ZERO);
                for &(n, sc) in &active {
                    let up = c[(a, n)] * c[(b, n)].conj();
                    let dn = if m + a < nb && m + b < nb {
                        c[(m + a, n)] * c[(m + b, n)].conj()
                    } else {
                        Complex::new(R::ZERO, R::ZERO)
                    };
                    s += (up + dn) * sc;
                }
                s
            })
        };
        densities.push(d);
    }

    let radius: Vec<f64> = basis
        .orbitals
        .iter()
        .map(|o| match &o.radial {
            mandacaru_basis::Radial::Numerical(t) => t.radius(),
            _ => f64::INFINITY,
        })
        .collect();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; solid.grid.rules.len()];
    for (o, orbital) in basis.orbitals.iter().enumerate() {
        by_atom[orbital.atom].push(o);
    }
    let largest: Vec<f64> = by_atom
        .iter()
        .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0.0, f64::max))
        .collect();

    let vals: Vec<f64> = points
        .par_iter()
        .map(|p| {
            let mut chi = vec![vec![Complex::new(R::ZERO, R::ZERO); m]; nk];
            let mut memo = RadialMemo::<R>::default();
            for (at, orbs) in by_atom.iter().enumerate() {
                let c = &solid.grid.rules[at].center;
                let delta: [f64; 3] = std::array::from_fn(|i| p[i] - c[i]);
                for t in solid.grid.cell.translations_around(delta, largest[at]) {
                    let q: [f64; 3] = std::array::from_fn(|i| p[i] - t.vector[i]);
                    for &o in orbs {
                        let orbital = &basis.orbitals[o];
                        let d2: f64 = (0..3).map(|i| (q[i] - orbital.center[i]).powi(2)).sum();
                        if d2 > radius[o] * radius[o] {
                            continue;
                        }
                        let v = orbital.evaluate_from_in(q, &mut memo);
                        for (k, kpt) in solid.kpoints.iter().enumerate() {
                            let angle = 2.0
                                * PI
                                * (0..3).map(|i| kpt.fraction[i] * t.n[i] as f64).sum::<f64>();
                            chi[k][o] += Complex::new(
                                R::constant(angle.cos()) * v,
                                R::constant(angle.sin()) * v,
                            );
                        }
                    }
                }
            }
            let mut acc = 0.0f64;
            for k in 0..nk {
                let d = &densities[k];
                let row_k = &chi[k];
                let mut val = R::ZERO;
                for a in 0..m {
                    let ca = row_k[a];
                    if ca.re == R::ZERO && ca.im == R::ZERO {
                        continue;
                    }
                    let mut s = Complex::new(R::ZERO, R::ZERO);
                    for b in 0..m {
                        s += d[(a, b)] * row_k[b].conj();
                    }
                    val += (ca * s).re;
                }
                acc += val.report();
            }
            acc.max(0.0)
        })
        .collect();
    Ok((vec![vals], [lo, hi]))
}

/// Evaluate periodic `NAO` LDOS at arbitrary points directly on a converged [`Held`] state.
pub fn periodic_ldos_at<R: MolecularReal>(
    held: &Held<R>,
    fermi_ha: f64,
    window: &LdosWindow,
    points: &[[f64; 3]],
) -> Result<(Vec<Vec<f64>>, [f64; 2])> {
    match held {
        Held::Collinear {
            basis,
            solid,
            state,
        } => periodic_collinear_ldos_at(solid, basis, state, fermi_ha, window, points),
        Held::Spinor {
            basis,
            solid,
            state,
        } => periodic_spinor_ldos_at(solid, basis, state, fermi_ha, window, points),
        Held::Folded { held, .. } => periodic_ldos_at(held, fermi_ha, window, points),
        Held::Refold { .. } => Err(mandacaru_math::Error::Unsupported(
            "LDOS on an un-held refolded k-mesh hybrid state is not supported directly".into(),
        )),
    }
}

/// Evaluate 3D periodic `NAO` LDOS on a regular unit-cell grid of dimensions `shape = [nx, ny, nz]`.
pub fn periodic_ldos_grid<R: MolecularReal>(
    held: &Held<R>,
    fermi_ha: f64,
    window: &LdosWindow,
    shape: [usize; 3],
) -> Result<LdosGrid> {
    if shape.contains(&0) {
        return Err(invalid("LDOS grid shape must have positive dimensions"));
    }
    let (solid, numbers, positions_bohr, cell) = match held {
        Held::Collinear { solid, .. } | Held::Spinor { solid, .. } => {
            let pos: Vec<[f64; 3]> = solid.grid.rules.iter().map(|r| r.center).collect();
            (solid, solid.numbers.clone(), pos, solid.grid.cell.a)
        }
        Held::Folded { held, .. } => return periodic_ldos_grid(held, fermi_ha, window, shape),
        Held::Refold { .. } => {
            return Err(mandacaru_math::Error::Unsupported(
                "LDOS grid requires a held crystal state".into(),
            ))
        }
    };
    let npts = shape[0] * shape[1] * shape[2];
    let mut points = Vec::with_capacity(npts);
    for ix in 0..shape[0] {
        let fx = ix as f64 / shape[0] as f64;
        for iy in 0..shape[1] {
            let fy = iy as f64 / shape[1] as f64;
            for iz in 0..shape[2] {
                let fz = iz as f64 / shape[2] as f64;
                points.push(std::array::from_fn(|cart| {
                    fx * cell[0][cart] + fy * cell[1][cart] + fz * cell[2][cart]
                }));
            }
        }
    }
    let (channels, window_ha) = periodic_ldos_at(held, fermi_ha, window, &points)?;
    let mut total = vec![0.0f64; npts];
    for ch in &channels {
        for (dst, &v) in total.iter_mut().zip(ch) {
            *dst += v;
        }
    }
    // Column-stored voxel step vectors: `step[cart][axis] = cell[axis][cart] / shape[axis]`.
    let step_bohr: [[f64; 3]; 3] = std::array::from_fn(|cart| {
        std::array::from_fn(|axis| cell[axis][cart] / shape[axis] as f64)
    });
    let dv = solid.grid.cell.volume / npts as f64;
    let integrated_states = total.iter().sum::<f64>() * dv;

    Ok(LdosGrid {
        shape,
        origin_bohr: [0.0, 0.0, 0.0],
        step_bohr,
        cell_bohr: Some(cell),
        periodic: true,
        numbers,
        positions_bohr,
        channels,
        total,
        window_ha,
        fermi_ha,
        integrated_states,
    })
}

/// Evaluate 3D molecular LDOS on an isolated [`SpatialGrid`] from a converged [`MeanField`] state.
pub fn molecular_ldos_grid<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    state: &MeanField<R>,
    grid: &SpatialGrid,
    fermi_ha: f64,
    window: &LdosWindow,
) -> Result<LdosGrid> {
    let (lo, hi) = window.resolve(fermi_ha)?;
    let m = integrals.m();
    let npts = grid.index.points();
    let spinor = state.method == SpinRep::Spinor;
    let restricted = state.method == SpinRep::Restricted;
    let degeneracy = if restricted { 2.0 } else { 1.0 };
    let n_ch = if spinor { 1 } else { state.coefficients.len() };

    // Transform orthonormal MO coefficients to raw AO basis: C_ao = L * C_ortho.
    let lowdin = integrals.lowdin.map(|v| Complex::new(v, R::ZERO));
    let mut active_ao: Vec<Vec<(Vec<Complex<f64>>, f64)>> = vec![Vec::new(); n_ch];
    let mut active_spinor: Vec<(Vec<Complex<f64>>, Vec<Complex<f64>>, f64)> = Vec::new();

    if spinor {
        let c = &state.coefficients[0];
        for (i, &e) in state.energies[0].iter().enumerate() {
            let w = window_weight(e.report(), lo, hi, window.smearing)?;
            if w <= 1e-15 {
                continue;
            }
            let c_up = DMatrix::from_fn(m, 1, |r, _| c[(r, i)]);
            let c_dn = DMatrix::from_fn(m, 1, |r, _| c[(m + r, i)]);
            let ao_up = &lowdin * c_up;
            let ao_dn = &lowdin * c_dn;
            active_spinor.push((
                (0..m)
                    .map(|r| Complex::new(ao_up[(r, 0)].re.report(), ao_up[(r, 0)].im.report()))
                    .collect(),
                (0..m)
                    .map(|r| Complex::new(ao_dn[(r, 0)].re.report(), ao_dn[(r, 0)].im.report()))
                    .collect(),
                w,
            ));
        }
    } else {
        for ch in 0..n_ch {
            let ao = &lowdin * &state.coefficients[ch];
            for (i, &e) in state.energies[ch].iter().enumerate() {
                let w = window_weight(e.report(), lo, hi, window.smearing)? * degeneracy;
                if w <= 1e-15 {
                    continue;
                }
                let col: Vec<Complex<f64>> = (0..m)
                    .map(|r| Complex::new(ao[(r, i)].re.report(), ao[(r, i)].im.report()))
                    .collect();
                active_ao[ch].push((col, w));
            }
        }
    }

    let rows: Vec<Vec<f64>> = (0..npts)
        .into_par_iter()
        .map(|idx| {
            let p = grid.point(idx);
            let mut phi = vec![0.0f64; m];
            integrals.basis.evaluate_at(0, p, &mut phi);
            if spinor {
                let mut val = 0.0f64;
                for (up, dn, w) in &active_spinor {
                    let mut psi_u = Complex::new(0.0, 0.0);
                    let mut psi_d = Complex::new(0.0, 0.0);
                    for a in 0..m {
                        psi_u += up[a] * phi[a];
                        psi_d += dn[a] * phi[a];
                    }
                    val += w * (psi_u.norm_sqr() + psi_d.norm_sqr());
                }
                vec![val.max(0.0)]
            } else {
                (0..n_ch)
                    .map(|ch| {
                        let mut val = 0.0f64;
                        for (col, w) in &active_ao[ch] {
                            let mut psi = Complex::new(0.0, 0.0);
                            for a in 0..m {
                                psi += col[a] * phi[a];
                            }
                            val += w * psi.norm_sqr();
                        }
                        val.max(0.0)
                    })
                    .collect()
            }
        })
        .collect();

    let channels: Vec<Vec<f64>> = (0..n_ch)
        .map(|ch| rows.iter().map(|r| r[ch]).collect())
        .collect();
    let mut total = vec![0.0f64; npts];
    for ch in &channels {
        for (dst, &v) in total.iter_mut().zip(ch) {
            *dst += v;
        }
    }
    let dv = grid.index.dv();
    let integrated_states = total.iter().sum::<f64>() * dv;
    let step_bohr: [[f64; 3]; 3] =
        std::array::from_fn(|r| std::array::from_fn(|c| grid.step[(r, c)]));

    Ok(LdosGrid {
        shape: grid.index.shape(),
        origin_bohr: grid.origin,
        step_bohr,
        cell_bohr: None,
        periodic: false,
        numbers: integrals.geometry.numbers().to_vec(),
        positions_bohr: integrals.geometry.positions().to_vec(),
        channels,
        total,
        window_ha: [lo, hi],
        fermi_ha,
        integrated_states,
    })
}

/// Tersoff–Hamann STM imaging mode.
#[derive(Clone, Copy, Debug)]
pub enum StmMode {
    /// 2D LDOS map $\rho(x, y, z_0)$ at fixed height $z_0$ (Bohr).
    ConstantHeight {
        z_bohr: f64,
        /// If true, $z_0 = z_{\max,\text{atom}} + \text{z\_bohr}$; otherwise absolute Cartesian $z$.
        relative_to_top_atom: bool,
    },
    /// 2D height map $z(x, y)$ tracing constant LDOS isosurface $\rho(x, y, z) = \text{isovalue}$
    /// ($\text{Bohr}^{-3}$), scanning downward from `z_max_bohr` toward `z_min_bohr` on `nz` planes.
    ConstantCurrent {
        isovalue: f64,
        z_min_bohr: f64,
        z_max_bohr: f64,
        nz: usize,
        /// If true, both `z_min_bohr` and `z_max_bohr` are offsets above $z_{\max,\text{atom}}$.
        relative_to_top_atom: bool,
    },
}

/// Request options for Tersoff–Hamann STM simulation on a periodic surface/slab or crystal.
#[derive(Clone, Copy, Debug)]
pub struct StmRequest {
    /// Sample bias voltage in Volts (positive = empty states, negative = filled states).
    pub bias_v: f64,
    /// Edge smearing for the bias energy window.
    pub smearing: WindowSmearing,
    /// In-plane 2D pixel grid `[nx, ny]` spanning the unit cell's `(a0, a1)` surface vectors.
    pub grid_xy: [usize; 2],
    /// Constant-height or constant-current STM mode.
    pub mode: StmMode,
    /// Optional spin channel selector (`None` = spin-summed total, `Some(0 | 1)` = spin up/down).
    pub spin: Option<usize>,
}

/// 2D Tersoff–Hamann STM image output.
#[derive(Clone, Debug)]
pub struct StmResult {
    /// Mode name (`"constant_height"` or `"constant_current"`).
    pub mode: &'static str,
    /// Sample bias voltage (V).
    pub bias_v: f64,
    /// Resolved energy window `[e_min, e_max]` (Hartree).
    pub window_ha: [f64; 2],
    /// Fermi level (Hartree).
    pub fermi_ha: f64,
    /// Grid dimensions `[nx, ny]`.
    pub shape: [usize; 2],
    /// In-plane Cartesian coordinates `x_ang[ix * ny + iy]`, `y_ang[ix * ny + iy]` (Ångström).
    pub x_ang: Vec<f64>,
    pub y_ang: Vec<f64>,
    /// Primary 2D image values in row-major `[nx, ny]` order:
    /// - Constant-Height: LDOS in $\text{Bohr}^{-3}$
    /// - Constant-Current: height $z(x, y)$ in Ångström.
    pub image: Vec<f64>,
    /// Units of `image` (`"e/Bohr^3"` or `"Angstrom"`).
    pub image_units: &'static str,
    /// Constant-height $z_0$ (Å) for constant-height mode, or target isovalue ($\text{Bohr}^{-3}$) for constant-current.
    pub parameter: f64,
    /// Number of pixels where constant-current scan hit `[z_min, z_max]` bounds without crossing (0 for constant-height).
    pub clamped_pixels: usize,
}

/// Extract a 2D constant-current height map $z(x, y)$ from a 3D LDOS slab `ldos[ix*ny*nz + iy*nz + iz]`
/// sampled at monotonically increasing `z_coords_bohr[iz]` by scanning downward from the vacuum
/// side (`nz - 1` down to `0`) with log-linear interpolation in the tunneling tail.
pub fn extract_constant_current_height(
    ldos: &[f64],
    nx: usize,
    ny: usize,
    z_coords_bohr: &[f64],
    isovalue: f64,
) -> Result<(Vec<f64>, usize)> {
    let nz = z_coords_bohr.len();
    if nz < 2 || ldos.len() != nx * ny * nz {
        return Err(invalid(
            "constant-current extraction needs nz >= 2 and matching LDOS slice",
        ));
    }
    if !(isovalue.is_finite() && isovalue > 0.0) {
        return Err(invalid(
            "STM constant-current isovalue must be positive and finite",
        ));
    }
    let mut heights_ang = vec![0.0f64; nx * ny];
    let mut clamped = 0usize;

    for ix in 0..nx {
        for iy in 0..ny {
            let base = (ix * ny + iy) * nz;
            let mut found = None;
            // Scan downward from top (vacuum) toward bottom (surface).
            for iz in (0..nz - 1).rev() {
                let rho_hi = ldos[base + iz + 1];
                let rho_lo = ldos[base + iz];
                if (rho_lo >= isovalue && rho_hi <= isovalue)
                    || (rho_lo <= isovalue && rho_hi >= isovalue)
                {
                    let z0 = z_coords_bohr[iz];
                    let z1 = z_coords_bohr[iz + 1];
                    let t = if (rho_hi - rho_lo).abs() < 1e-30 {
                        0.5
                    } else if rho_lo > 0.0 && rho_hi > 0.0 {
                        // Log-linear interpolation is exact for exponential tunneling decay rho ~ exp(-2 kappa z).
                        (isovalue.ln() - rho_lo.ln()) / (rho_hi.ln() - rho_lo.ln())
                    } else {
                        (isovalue - rho_lo) / (rho_hi - rho_lo)
                    };
                    found = Some(z0 + t.clamp(0.0, 1.0) * (z1 - z0));
                    break;
                }
            }
            let z_bohr = match found {
                Some(z) => z,
                None => {
                    clamped += 1;
                    if ldos[base + nz - 1] > isovalue {
                        z_coords_bohr[nz - 1]
                    } else {
                        z_coords_bohr[0]
                    }
                }
            };
            heights_ang[ix * ny + iy] = z_bohr * BOHR_TO_ANGSTROM;
        }
    }
    Ok((heights_ang, clamped))
}

/// Simulate a Tersoff–Hamann STM image (constant-height or constant-current) directly from a
/// converged periodic `NAO` [`Held`] state.
pub fn simulate_stm_periodic<R: MolecularReal>(
    held: &Held<R>,
    fermi_ha: f64,
    request: &StmRequest,
) -> Result<StmResult> {
    let [nx, ny] = request.grid_xy;
    if nx == 0 || ny == 0 {
        return Err(invalid("STM grid_xy dimensions must be positive"));
    }
    let window = LdosWindow::from_stm_bias_v(request.bias_v, request.smearing)?;
    let (cell, z_top) = match held {
        Held::Collinear { solid, .. } | Held::Spinor { solid, .. } => {
            let z_top = solid
                .grid
                .rules
                .iter()
                .map(|r| r.center[2])
                .fold(f64::NEG_INFINITY, f64::max);
            (
                solid.grid.cell.a,
                if z_top.is_finite() { z_top } else { 0.0 },
            )
        }
        Held::Folded { held, .. } => return simulate_stm_periodic(held, fermi_ha, request),
        Held::Refold { .. } => {
            return Err(mandacaru_math::Error::Unsupported(
                "STM simulation requires a held crystal state".into(),
            ))
        }
    };

    let mut x_bohr = Vec::with_capacity(nx * ny);
    let mut y_bohr = Vec::with_capacity(nx * ny);
    for ix in 0..nx {
        let fx = ix as f64 / nx as f64;
        for iy in 0..ny {
            let fy = iy as f64 / ny as f64;
            x_bohr.push(fx * cell[0][0] + fy * cell[1][0]);
            y_bohr.push(fx * cell[0][1] + fy * cell[1][1]);
        }
    }
    let x_ang: Vec<f64> = x_bohr.iter().map(|&v| v * BOHR_TO_ANGSTROM).collect();
    let y_ang: Vec<f64> = y_bohr.iter().map(|&v| v * BOHR_TO_ANGSTROM).collect();

    let pick_channel = |channels: &[Vec<f64>]| -> Result<Vec<f64>> {
        match request.spin {
            Some(ch) => channels
                .get(ch)
                .cloned()
                .ok_or_else(|| invalid(format!("spin channel {ch} out of range"))),
            None => {
                let n = channels.first().map_or(0, Vec::len);
                let mut tot = vec![0.0f64; n];
                for ch in channels {
                    for (dst, &v) in tot.iter_mut().zip(ch) {
                        *dst += v;
                    }
                }
                Ok(tot)
            }
        }
    };

    match request.mode {
        StmMode::ConstantHeight {
            z_bohr,
            relative_to_top_atom,
        } => {
            let z0 = if relative_to_top_atom {
                z_top + z_bohr
            } else {
                z_bohr
            };
            let points: Vec<[f64; 3]> = x_bohr
                .iter()
                .zip(&y_bohr)
                .map(|(&x, &y)| [x, y, z0])
                .collect();
            let (channels, window_ha) = periodic_ldos_at(held, fermi_ha, &window, &points)?;
            let image = pick_channel(&channels)?;
            Ok(StmResult {
                mode: "constant_height",
                bias_v: request.bias_v,
                window_ha,
                fermi_ha,
                shape: [nx, ny],
                x_ang,
                y_ang,
                image,
                image_units: "e/Bohr^3",
                parameter: z0 * BOHR_TO_ANGSTROM,
                clamped_pixels: 0,
            })
        }
        StmMode::ConstantCurrent {
            isovalue,
            z_min_bohr,
            z_max_bohr,
            nz,
            relative_to_top_atom,
        } => {
            if nz < 2 || z_max_bohr <= z_min_bohr {
                return Err(invalid(
                    "STM constant-current mode requires nz >= 2 and z_max > z_min",
                ));
            }
            let offset = if relative_to_top_atom { z_top } else { 0.0 };
            let z_lo = offset + z_min_bohr;
            let z_hi = offset + z_max_bohr;
            let z_coords: Vec<f64> = (0..nz)
                .map(|iz| z_lo + (z_hi - z_lo) * (iz as f64 / (nz - 1) as f64))
                .collect();
            let mut points = Vec::with_capacity(nx * ny * nz);
            for (&x, &y) in x_bohr.iter().zip(&y_bohr) {
                for &z in &z_coords {
                    points.push([x, y, z]);
                }
            }
            let (channels, window_ha) = periodic_ldos_at(held, fermi_ha, &window, &points)?;
            let ldos_3d = pick_channel(&channels)?;
            let (heights_ang, clamped_pixels) =
                extract_constant_current_height(&ldos_3d, nx, ny, &z_coords, isovalue)?;
            Ok(StmResult {
                mode: "constant_current",
                bias_v: request.bias_v,
                window_ha,
                fermi_ha,
                shape: [nx, ny],
                x_ang,
                y_ang,
                image: heights_ang,
                image_units: "Angstrom",
                parameter: isovalue,
                clamped_pixels,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_smearing_and_constant_current_log_linear_exact() {
        // Hard step vs Gaussian vs Fermi-Dirac edge weights.
        assert_eq!(
            window_weight(0.0, -0.1, 0.1, WindowSmearing::Step).unwrap(),
            1.0
        );
        assert_eq!(
            window_weight(0.2, -0.1, 0.1, WindowSmearing::Step).unwrap(),
            0.0
        );
        let wg_edge =
            window_weight(0.1, -1.0, 0.1, WindowSmearing::Gaussian { sigma_ha: 0.01 }).unwrap();
        assert!((wg_edge - 0.5).abs() < 1e-6);
        let wf_edge = window_weight(
            0.1,
            -1.0,
            0.1,
            WindowSmearing::FermiDirac { width_ha: 0.01 },
        )
        .unwrap();
        assert!((wf_edge - 0.5).abs() < 1e-6);

        // Exact exponential vacuum decay rho(x,y,z) = A(x,y) * exp(-2*kappa*(z - z_surf(x,y))).
        let kappa = 1.2;
        let z_coords: Vec<f64> = (0..10).map(|i| 1.0 + 0.5 * i as f64).collect();
        let target_z_bohr = [2.37, 3.12, 1.85, 4.05];
        let isovalue = 1e-3;
        let mut ldos = Vec::new();
        for &zt in &target_z_bohr {
            for &z in &z_coords {
                ldos.push(isovalue * (-2.0 * kappa * (z - zt)).exp());
            }
        }
        let (heights, clamped) =
            extract_constant_current_height(&ldos, 2, 2, &z_coords, isovalue).unwrap();
        assert_eq!(clamped, 0);
        for (h_ang, zt) in heights.iter().zip(&target_z_bohr) {
            assert!(
                (h_ang - zt * BOHR_TO_ANGSTROM).abs() < 1e-12,
                "log-linear STM interpolation should recover exact exponential surface height"
            );
        }
    }
}
