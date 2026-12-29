//! Model Periodic Coulomb (MPC) finite-size correction.
//!
//! Fraser et al., Phys. Rev. B 53, 1814 (1996);
//! Williamson et al., Phys. Rev. B 55, R4851 (1997).
//!
//! MPC corrects the exchange-correlation hole image error in supercell electronic structure
//! calculations. In standard Ewald periodic boundary conditions, each electron interacts with
//! its own periodic images and the periodic images of its exchange-correlation hole. MPC replaces
//! the periodic Coulomb interaction $g^E$ with a model interaction $f$ truncated at the boundary
//! of the Wigner-Seitz cell:
//!
//! $$ \Delta E = \frac{1}{2} \sum_{pqrs} (f_{pqrs} - g^E_{pqrs}) (\Gamma_{pqrs} - D_{pr} D_{qs}) $$
//!
//! # Double-Counting Correction
//!
//! When applied to an energy containing the Ewald Madelung term $\frac{1}{2} N_e v_M$, the raw
//! difference $\Delta E_{\text{hole}} = E_{\text{hole}}^{\text{model}} - E_{\text{hole}}^{\text{periodic}}$
//! double-counts exactly half the Madelung term because the periodic hole energy omits the hole's
//! own self-image. The corrected supercell shift is:
//!
//! $$ \Delta E_{\text{MPC}} = \Delta E_{\text{hole}} - \frac{1}{2} N_e v_M $$

use super::{lit, FiniteReal, Scope};
use crate::invalid;
use mandacaru_math::{Real, Result};
use num_complex::Complex;
use std::f64::consts::PI;

/// Result of an MPC finite-size calculation. Energies in Hartree per supercell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mpc<R = f64> {
    /// Corrected supercell shift: `hole_model - hole_periodic - 0.5 * n_electrons * v_madelung`.
    pub correction: R,
    /// Exchange-correlation hole energy with the Wigner-Seitz model interaction.
    pub hole_model: R,
    /// Exchange-correlation hole energy with the periodic Ewald interaction.
    pub hole_periodic: R,
    /// Shift subtracting the Madelung double-counting term: `-0.5 * n_electrons * v_madelung`.
    pub madelung_shift: R,
    /// Madelung constant $v_M$ of the supercell, Hartree.
    pub v_madelung: R,
    /// Number of electrons in the supercell.
    pub n_electrons: R,
    /// The supercell scope.
    pub scope: Scope<R>,
    /// Raw difference `hole_model - hole_periodic` (retains the double-counting for diagnostic comparison).
    pub raw_correction: R,
}

impl<R: Real> Mpc<R> {
    /// The MPC correction per primitive cell.
    pub fn correction_per_cell(&self) -> R {
        self.scope.per_cell(self.correction)
    }

    /// Add the per-cell correction to a variational energy per primitive cell.
    pub fn corrected_energy_per_cell(&self, energy_per_cell: R) -> R {
        energy_per_cell + self.correction_per_cell()
    }
}

/// Compute the MPC correction from computed hole energies and the supercell Madelung constant.
///
/// Validates that all inputs are finite and geometrically consistent, and applies the
/// $\frac{1}{2} N_e v_M$ double-counting correction.
pub fn mpc_from_hole_energies<R: FiniteReal>(
    hole_model: R,
    hole_periodic: R,
    v_madelung: R,
    n_electrons: R,
    n_cells: usize,
    volume: R,
) -> Result<Mpc<R>> {
    if !hole_model.is_finite_value() || !hole_periodic.is_finite_value() {
        return Err(invalid(format!(
            "hole energies must be finite, got model={}, periodic={}",
            hole_model.report(),
            hole_periodic.report()
        )));
    }
    if !v_madelung.is_finite_value() {
        return Err(invalid(format!(
            "Madelung constant must be finite, got {}",
            v_madelung.report()
        )));
    }
    if !n_electrons.is_finite_value() || n_electrons < R::ZERO {
        return Err(invalid(format!(
            "number of electrons must be non-negative and finite, got {}",
            n_electrons.report()
        )));
    }
    let scope = Scope::new(n_cells, volume)?;
    let raw_correction = hole_model - hole_periodic;
    let madelung_shift = lit::<R>(-0.5) * n_electrons * v_madelung;
    let correction = raw_correction + madelung_shift;

    Ok(Mpc {
        correction,
        hole_model,
        hole_periodic,
        madelung_shift,
        v_madelung,
        n_electrons,
        scope,
        raw_correction,
    })
}

/// Verify the hole trace identity $\sum_q (\Gamma_{pqrq} - D_{pr} D_{qq}) = -D_{pr}$.
///
/// Returns the maximum absolute residual over orbital indices $p, r$.
pub fn verify_hole_trace(gamma: &[f64], d: &[f64], m: usize) -> Result<f64> {
    if d.len() != m * m {
        return Err(invalid(format!(
            "1-RDM length must be m^2 = {}, got {}",
            m * m,
            d.len()
        )));
    }
    if gamma.len() != m * m * m * m {
        return Err(invalid(format!(
            "2-RDM length must be m^4 = {}, got {}",
            m * m * m * m,
            gamma.len()
        )));
    }

    let mut worst = 0.0_f64;
    for p in 0..m {
        for r in 0..m {
            let mut sum = 0.0_f64;
            for q in 0..m {
                let gamma_pqrq = gamma[((p * m + q) * m + r) * m + q];
                let d_qq = d[q * m + q];
                let d_pr = d[p * m + r];
                sum += gamma_pqrq - d_pr * d_qq;
            }
            let want = -d[p * m + r];
            let res = (sum - want).abs();
            if res > worst {
                worst = res;
            }
        }
    }
    Ok(worst)
}

/// The periodic Coulomb kernel `4 pi / |G|^2 / dv` (zero at `G = 0`) on the FFT order of a grid of
/// `shape` points with step `step` (rows, row-major): the cell is `step diag(shape)`. The wave
/// vectors and the kernel are formed in `R`.
pub fn periodic_poisson_kernel<R: FiniteReal>(
    shape: [usize; 3],
    step: &[R; 9],
    dv: R,
) -> Result<Vec<R>> {
    let step_mat = nalgebra::Matrix3::from_row_slice(step);
    let diag = nalgebra::Matrix3::from_diagonal(&nalgebra::Vector3::new(
        lit::<R>(shape[0] as f64),
        lit(shape[1] as f64),
        lit(shape[2] as f64),
    ));
    let cell = step_mat * diag;
    let inv_t = cell
        .try_inverse()
        .ok_or_else(|| invalid("singular cell"))?
        .transpose();
    let reciprocal = inv_t * lit::<R>(2.0 * std::f64::consts::PI);
    let [nx, ny, nz] = shape;
    let index = |i: usize, n: usize| {
        if i < n.div_ceil(2) {
            i as f64
        } else {
            i as f64 - n as f64
        }
    };
    let mut k = Vec::with_capacity(nx * ny * nz);
    for i in 0..nx {
        for j in 0..ny {
            for l in 0..nz {
                let kvec = reciprocal
                    * nalgebra::Vector3::new(
                        lit::<R>(index(i, nx)),
                        lit(index(j, ny)),
                        lit(index(l, nz)),
                    );
                let g2 = kvec.dot(&kvec);
                k.push(if g2 > R::ZERO {
                    (lit::<R>(4.0 * PI) / g2) / dv
                } else {
                    R::ZERO
                });
            }
        }
    }
    Ok(k)
}

/// `dv * IFFT(kernel * FFT(rho_p))` for every density row `rho_p` of `rho_stack` (rows of `shape`
/// points), row-major.
pub fn poisson_solve_stack<R: FiniteReal>(
    ctx: &mandacaru_math::Context,
    kernel: &[R],
    shape: [usize; 3],
    rho_stack: &[R],
    dv: R,
) -> Result<Vec<R>> {
    let n_grid = mandacaru_math::product(&shape)?;
    if kernel.len() != n_grid || rho_stack.len() % n_grid.max(1) != 0 {
        return Err(invalid(
            "the kernel and the density rows must match the grid",
        ));
    }
    let mut fft = mandacaru_math::fft::Fft3::<R>::new(ctx, shape)?;
    let mut out = Vec::with_capacity(rho_stack.len());
    let mut buf = vec![Complex::new(R::ZERO, R::ZERO); n_grid];
    for rho_p in rho_stack.chunks(n_grid) {
        for i in 0..n_grid {
            buf[i] = Complex::new(rho_p[i], R::ZERO);
        }
        fft.transform(&mut buf, false)?;
        for i in 0..n_grid {
            buf[i] = buf[i].scale(kernel[i]);
        }
        fft.transform(&mut buf, true)?;
        out.extend(buf.iter().map(|v| v.re * dv));
    }
    Ok(out)
}

/// `(1/2 sum g^E (Gamma - D D), 1/2 sum f (Gamma - D D), tr D)` of the periodic and the truncated
/// tensors (`m^4`, row-major) against the hole of `gamma` and `d`.
pub fn hole_energies<R: FiniteReal>(
    periodic: &[R],
    truncated: &[R],
    d: &[R],
    gamma: &[R],
    m: usize,
) -> Result<(R, R, R)> {
    let m4 = mandacaru_math::product(&[m, m, m, m])?;
    if periodic.len() != m4 || truncated.len() != m4 || gamma.len() != m4 || d.len() != m * m {
        return Err(invalid("tensors must be (M, M, M, M) and D must be (M, M)"));
    }
    let (mut p_sum, mut t_sum) = (R::ZERO, R::ZERO);
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                let d_pr = d[p * m + r];
                for s in 0..m {
                    let idx = ((p * m + q) * m + r) * m + s;
                    let hole = gamma[idx] - d_pr * d[q * m + s];
                    p_sum += periodic[idx] * hole;
                    t_sum += truncated[idx] * hole;
                }
            }
        }
    }
    let mut n_electrons = R::ZERO;
    for i in 0..m {
        n_electrons += d[i * m + i];
    }
    Ok((lit::<R>(0.5) * p_sum, lit::<R>(0.5) * t_sum, n_electrons))
}
