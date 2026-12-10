//! External electric field (sawtooth potential) and Bengtsson / Neugebauer–Scheffler
//! dipole correction for periodic slabs, 2D materials, and molecules-in-a-box.
//!
//! Atomic units throughout: `field` in Hartree/Bohr, lengths in Bohr, charges in $e$,
//! dipole moment $\mathbf{p}$ in $e\cdot\text{Bohr}$, energies in Hartree.

use crate::Crystal;
use mandacaru_math::{fft::Fft3, Result, SpatialGrid, C64};
use nalgebra::Vector3;

/// Configuration for a static external electric field and/or planar dipole correction.
#[derive(Clone, Debug, PartialEq)]
pub struct ElectricFieldSpec {
    /// External electric field vector $\mathbf{E}_{\text{ext}}$ in Hartree/Bohr.
    pub field: [f64; 3],
    /// Whether to apply the Bengtsson planar dipole correction along the vacuum ($z$) axis.
    pub dipole_correction: bool,
    /// Optional sawtooth discontinuity center in fractional coordinates $[0, 1)^3$.
    /// When `None`, the vacuum midpoint is detected automatically from the density profile.
    pub sawtooth_center: Option<[f64; 3]>,
}

impl Default for ElectricFieldSpec {
    fn default() -> Self {
        Self {
            field: [0.0, 0.0, 0.0],
            dipole_correction: false,
            sawtooth_center: None,
        }
    }
}

impl ElectricFieldSpec {
    /// Returns `true` if either an electric field or dipole correction is active.
    pub fn is_active(&self) -> bool {
        self.dipole_correction || self.field.iter().any(|&e| e.abs() > 1e-14)
    }
}

/// Self-consistent electric-field and dipole-correction state on the crystal grid.
#[derive(Clone, Debug)]
pub struct ElectricFieldState {
    /// Cell electric dipole moment $\mathbf{p}$ ($e\cdot\text{Bohr}$) wrapped around `center_frac`.
    pub dipole: [f64; 3],
    /// External field interaction energy $-\mathbf{E}_{\text{ext}} \cdot \mathbf{p}$ (Hartree).
    pub e_ext: f64,
    /// Bengtsson dipole correction energy $-\frac{2\pi}{\Omega} p_z^2$ (Hartree).
    pub e_dipole: f64,
    /// Double-counting-corrected electrostatic energy contribution to add to `electro_energy`
    /// (`e_ext + e_dipole - int v_grid * (rho_elec + hats) dr`, Hartree).
    pub e_dc: f64,
    /// Total scalar potential $V_{\text{ext}}(\mathbf{r}) + V_{\text{dip}}(\mathbf{r})$ (Hartree)
    /// acting on electrons on the real-space grid.
    pub v_grid: Vec<f64>,
    /// Sawtooth discontinuity center in fractional coordinates.
    pub center_frac: [f64; 3],
}

/// Finds the fractional coordinate center of the widest density-free vacuum slab along axis `axis`
/// by averaging `|rho_tot|` over the other two axes.
pub fn detect_vacuum_center(grid: &SpatialGrid, rho_tot_real: &[f64], axis: usize) -> f64 {
    let shape = grid.index.shape();
    let n_axis = shape[axis];
    let mut profile = vec![0.0f64; n_axis];
    let mut idx = 0usize;
    for i0 in 0..shape[0] {
        for i1 in 0..shape[1] {
            for i2 in 0..shape[2] {
                let ia = match axis {
                    0 => i0,
                    1 => i1,
                    _ => i2,
                };
                profile[ia] += rho_tot_real[idx].abs();
                idx += 1;
            }
        }
    }
    let avg: f64 = profile.iter().sum::<f64>() / n_axis as f64;
    let thresh = avg * 0.05;
    // Find longest contiguous circular run below threshold; fall back to global minimum.
    let mut best_start = 0usize;
    let mut best_len = 0usize;
    let mut cur_start = 0usize;
    let mut cur_len = 0usize;
    for step in 0..(2 * n_axis) {
        let i = step % n_axis;
        if profile[i] <= thresh {
            if cur_len == 0 {
                cur_start = step;
            }
            cur_len += 1;
            if cur_len > best_len && cur_len <= n_axis {
                best_len = cur_len;
                best_start = cur_start;
            }
        } else {
            cur_len = 0;
        }
    }
    if best_len > 0 {
        let mid = (best_start as f64 + 0.5 * (best_len as f64 - 1.0)) / n_axis as f64;
        mid.rem_euclid(1.0)
    } else {
        let min_i = profile
            .iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        (min_i as f64 / n_axis as f64).rem_euclid(1.0)
    }
}

/// Evaluates the sawtooth external potential, Bengtsson planar dipole correction, dipole moment,
/// and electrostatic energy contributions from the total charge density `rho_tot_real`
/// (electron density $> 0$, nuclear/ion density $< 0$).
pub fn solve_electric_field_from_total(
    grid: &SpatialGrid,
    spec: &ElectricFieldSpec,
    rho_tot_real: &[f64],
) -> ElectricFieldState {
    let shape = grid.index.shape();
    let n = grid.index.points();
    let dv = grid.index.dv();
    let volume = n as f64 * dv;

    let center_frac = match spec.sawtooth_center {
        Some(c) => [
            c[0].rem_euclid(1.0),
            c[1].rem_euclid(1.0),
            c[2].rem_euclid(1.0),
        ],
        None => [
            if spec.field[0].abs() > 1e-14 {
                detect_vacuum_center(grid, rho_tot_real, 0)
            } else {
                0.5
            },
            if spec.field[1].abs() > 1e-14 {
                detect_vacuum_center(grid, rho_tot_real, 1)
            } else {
                0.5
            },
            if spec.field[2].abs() > 1e-14 || spec.dipole_correction {
                detect_vacuum_center(grid, rho_tot_real, 2)
            } else {
                0.5
            },
        ],
    };

    // Lattice vectors as columns: grid.step * [N0, N1, N2]
    let lat = [
        Vector3::from(grid.step.column(0).into_owned()) * shape[0] as f64,
        Vector3::from(grid.step.column(1).into_owned()) * shape[1] as f64,
        Vector3::from(grid.step.column(2).into_owned()) * shape[2] as f64,
    ];

    // Physical dipole moment p = -int (r - r0) rho_tot_real(r) dV
    let mut dipole = [0.0f64; 3];
    let mut idx = 0usize;
    for i0 in 0..shape[0] {
        let mut f0 = i0 as f64 / shape[0] as f64 - center_frac[0];
        f0 -= f0.round();
        let r0 = lat[0] * f0;
        for i1 in 0..shape[1] {
            let mut f1 = i1 as f64 / shape[1] as f64 - center_frac[1];
            f1 -= f1.round();
            let r01 = r0 + lat[1] * f1;
            for i2 in 0..shape[2] {
                let mut f2 = i2 as f64 / shape[2] as f64 - center_frac[2];
                f2 -= f2.round();
                let dr = r01 + lat[2] * f2;
                let w = -rho_tot_real[idx] * dv;
                dipole[0] += dr[0] * w;
                dipole[1] += dr[1] * w;
                dipole[2] += dr[2] * w;
                idx += 1;
            }
        }
    }

    // Bengtsson planar dipole correction along the 3rd lattice direction (z / normal).
    let n_hat = lat[0].cross(&lat[1]);
    let area = n_hat.norm();
    let e_dip_field = if spec.dipole_correction && area > 1e-12 {
        let normal = n_hat / area;
        let p_n = dipole[0] * normal[0] + dipole[1] * normal[1] + dipole[2] * normal[2];
        let coeff = 4.0 * std::f64::consts::PI * p_n / volume;
        [normal[0] * coeff, normal[1] * coeff, normal[2] * coeff]
    } else {
        [0.0, 0.0, 0.0]
    };

    let e_ext =
        -(spec.field[0] * dipole[0] + spec.field[1] * dipole[1] + spec.field[2] * dipole[2]);
    let e_dipole = if spec.dipole_correction && area > 1e-12 {
        let normal = n_hat / area;
        let p_n = dipole[0] * normal[0] + dipole[1] * normal[1] + dipole[2] * normal[2];
        -2.0 * std::f64::consts::PI * p_n * p_n / volume
    } else {
        0.0
    };

    // Total effective field acting on electrons: V(r) = (E_ext + E_dip) . (r - r0)
    let e_eff = [
        spec.field[0] + e_dip_field[0],
        spec.field[1] + e_dip_field[1],
        spec.field[2] + e_dip_field[2],
    ];
    let mut v_grid = vec![0.0f64; n];
    idx = 0;
    for i0 in 0..shape[0] {
        let mut f0 = i0 as f64 / shape[0] as f64 - center_frac[0];
        f0 -= f0.round();
        let r0 = lat[0] * f0;
        for i1 in 0..shape[1] {
            let mut f1 = i1 as f64 / shape[1] as f64 - center_frac[1];
            f1 -= f1.round();
            let r01 = r0 + lat[1] * f1;
            for i2 in 0..shape[2] {
                let mut f2 = i2 as f64 / shape[2] as f64 - center_frac[2];
                f2 -= f2.round();
                let dr = r01 + lat[2] * f2;
                v_grid[idx] = e_eff[0] * dr[0] + e_eff[1] * dr[1] + e_eff[2] * dr[2];
                idx += 1;
            }
        }
    }

    ElectricFieldState {
        dipole,
        e_ext,
        e_dipole,
        e_dc: e_ext + e_dipole,
        v_grid,
        center_frac,
    }
}

/// Computes `rho_tot_real` on the real-space grid from `(rho_elec, hats, ion, q)` and solves
/// the electric-field / dipole-correction state.
pub fn crystal_electric_field_state<R: crate::real::PeriodicReal>(
    c: &Crystal<R>,
    rho_elec: &[R],
    q: &[num_complex::Complex<R>],
) -> Result<Option<ElectricFieldState>> {
    let Some(spec) = c.electric_field.as_ref().filter(|s| s.is_active()) else {
        return Ok(None);
    };
    let n = c.grid.index.points();
    let h = c.channels;
    let dv = c.grid.index.dv();
    let mut fft64 = Fft3::<f64>::new(&c.context, c.grid.index.shape())?;
    let mut rho_work: Vec<C64> = rho_elec
        .iter()
        .map(|v| C64::new((*v).report(), 0.0))
        .collect();
    fft64.transform(&mut rho_work, false)?;
    for k in 0..n {
        let ph = c.phase.as_slice()[k];
        rho_work[k] *= C64::new(ph.re.report(), ph.im.report()) * dv;
    }
    let mut hats = vec![C64::default(); n];
    let mut staged = c.context.allocate::<num_complex::Complex<R>>(n)?;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = R::rows(&c.hats, a * n, staged.as_mut_slice())?;
        let qc = C64::new(charge.re.report(), charge.im.report());
        for k in 0..n {
            hats[k] += qc * C64::new(table[k].re.report(), table[k].im.report());
        }
    }
    let mut tot_k = vec![C64::default(); n];
    for k in 0..n {
        let ion_k = c.ion.as_slice()[k];
        let sum_k = rho_work[k] + hats[k] + C64::new(ion_k.re.report(), ion_k.im.report());
        let ph = c.phase.as_slice()[k];
        tot_k[k] = sum_k * C64::new(ph.re.report(), ph.im.report()).conj() / dv;
    }
    fft64.transform(&mut tot_k, true)?;
    let rho_tot_real: Vec<f64> = tot_k.iter().map(|z| z.re).collect();
    let mut state = solve_electric_field_from_total(&c.grid, spec, &rho_tot_real);
    let mut elec_k = vec![C64::default(); n];
    for k in 0..n {
        let ph = c.phase.as_slice()[k];
        elec_k[k] = (rho_work[k] + hats[k]) * C64::new(ph.re.report(), ph.im.report()).conj() / dv;
    }
    fft64.transform(&mut elec_k, true)?;
    let v_dot_elec: f64 = state
        .v_grid
        .iter()
        .zip(&elec_k)
        .map(|(&v, z)| v * z.re)
        .sum::<f64>()
        * dv;
    state.e_dc = state.e_ext + state.e_dipole - v_dot_elec;
    Ok(Some(state))
}
