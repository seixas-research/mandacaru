//! Finite-size correction orchestration (MPC, KZK, CCMH) and periodic/truncated
//! Coulomb solver setup.

use mandacaru_math::{
    derived, units, wigner_seitz::minimum_image_kernel, Context, Result, SpatialGrid,
};
use mandacaru_periodic::finite_size::{
    ccmh_extrapolate as periodic_ccmh_extrapolate, kzk_flexible, mpc, CcmhShell,
};

/// Geometry and Fourier-space kernel for `PeriodicPoissonSolver`.
#[derive(Clone, Debug)]
pub struct PeriodicPoissonSetup {
    pub dv: f64,
    pub cell: [[f64; 3]; 3],
    pub volume: f64,
    pub kernel: Vec<f64>,
}

/// Geometry, real-space Wigner-Seitz kernel, Fourier kernel, and metrics for
/// `TruncatedCoulombSolver`.
#[derive(Clone, Debug)]
pub struct TruncatedCoulombSetup {
    pub dv: f64,
    pub cell: [[f64; 3]; 3],
    pub volume: f64,
    pub real_kernel: Vec<f64>,
    pub kernel: Vec<f64>,
    pub enclosed_volume: f64,
    pub minimum_image_radius: f64,
}

/// Complete MPC hole-energy correction record.
#[derive(Clone, Debug)]
pub struct MpcCorrection {
    pub hole_energy_periodic: f64,
    pub hole_energy_truncated: f64,
    pub correction: f64,
    pub correction_per_cell: f64,
    pub mpc_energy_per_cell: Option<f64>,
    pub per_electron: f64,
    pub n_cells: usize,
    pub n_electrons: f64,
    pub volume: f64,
    pub energy_per_cell: Option<f64>,
}

/// Complete KZK correction record including optional corrected per-cell energy.
#[derive(Clone, Debug)]
pub struct KzkCorrection {
    pub correction: f64,
    pub correction_per_cell: f64,
    pub corrected_energy_per_cell: Option<f64>,
    pub xc_infinite: f64,
    pub xc_finite: f64,
    pub length: f64,
    pub volume: f64,
    pub n_cells: usize,
    pub n_electrons: f64,
    pub electrons_below_floor: f64,
    pub electrons_beyond_gamma_l: f64,
    pub cubic_deviation: f64,
    pub rs_range: (f64, f64),
}

/// Complete CCMH correction record including per-cell values for Python views.
#[derive(Clone, Debug)]
pub struct CcmhCorrection {
    pub correction: f64,
    pub correction_per_electron: f64,
    pub correction_per_cell: f64,
    pub corrected_energy_per_cell: Option<f64>,
    pub limit: f64,
    pub quadratic_spread: f64,
    pub reliable: bool,
    pub rpa_limit: f64,
    pub rpa_correction: f64,
    pub plasma_frequency: f64,
    pub density: f64,
    pub n_electrons: f64,
    pub n_cells: usize,
    pub volume: f64,
}

/// Compute cell volume `|det(cell)|` of a 3x3 lattice matrix.
pub fn cell_volume(cell: [[f64; 3]; 3]) -> Result<f64> {
    let (_, _, volume) = derived::grid_cell(cell, [1, 1, 1])?;
    Ok(volume)
}

/// Build the grid cell geometry and periodic Poisson Fourier kernel.
pub fn periodic_poisson_setup(
    shape: [usize; 3],
    step: [[f64; 3]; 3],
) -> Result<PeriodicPoissonSetup> {
    let (dv, cell, volume) = derived::grid_cell(step, shape)?;
    let step_flat = [
        step[0][0], step[0][1], step[0][2], step[1][0], step[1][1], step[1][2], step[2][0],
        step[2][1], step[2][2],
    ];
    let kernel = mpc::periodic_poisson_kernel(shape, &step_flat, dv)?;
    Ok(PeriodicPoissonSetup {
        dv,
        cell,
        volume,
        kernel,
    })
}

/// Build the grid cell geometry, Wigner-Seitz real-space kernel, truncated Coulomb
/// Fourier kernel, and Wigner-Seitz metrics.
pub fn truncated_coulomb_setup(
    ctx: &Context,
    shape: [usize; 3],
    step: [[f64; 3]; 3],
    shells: usize,
) -> Result<TruncatedCoulombSetup> {
    let (dv, cell, volume) = derived::grid_cell(step, shape)?;
    let step_flat = [
        step[0][0], step[0][1], step[0][2], step[1][0], step[1][1], step[1][2], step[2][0],
        step[2][1], step[2][2],
    ];
    let grid = SpatialGrid::new(shape, [0.0; 3], step_flat, true)?;
    let real_kernel_buf = minimum_image_kernel(ctx, &grid, shells)?;
    let real_kernel = real_kernel_buf.as_slice().to_vec();
    let kernel = mpc::truncated_coulomb_kernel(ctx, &real_kernel, shape)?;
    let (enclosed_volume, minimum_image_radius) = mpc::wigner_seitz_metrics(&real_kernel, dv);
    Ok(TruncatedCoulombSetup {
        dv,
        cell,
        volume,
        real_kernel,
        kernel,
        enclosed_volume,
        minimum_image_radius,
    })
}

/// Contract periodic and truncated ERIs against `(D, Gamma)` and compute all derived
/// per-cell and per-electron MPC quantities.
pub fn mpc_correction(
    (eri_periodic, eri_truncated): (&[f64], &[f64]),
    (d, gamma): (&[f64], &[f64]),
    m: usize,
    (volume, n_cells): (f64, usize),
    energy_per_cell: Option<f64>,
) -> Result<MpcCorrection> {
    let (periodic, truncated, n_electrons) =
        mpc::hole_energies(eri_periodic, eri_truncated, d, gamma, m)?;
    let correction =
        derived::difference_to_user(truncated, periodic, units::Quantity::Energy, true)?;
    let correction_per_cell = derived::ratio(correction, n_cells as f64)?;
    let mpc_energy_per_cell = energy_per_cell.map(|e| derived::total(&[e, correction_per_cell]));
    let per_electron = if n_electrons != 0.0 {
        derived::ratio(correction, n_electrons)?
    } else {
        0.0
    };
    Ok(MpcCorrection {
        hole_energy_periodic: periodic,
        hole_energy_truncated: truncated,
        correction,
        correction_per_cell,
        mpc_energy_per_cell,
        per_electron,
        n_cells,
        n_electrons,
        volume,
        energy_per_cell,
    })
}

/// Compute the KZK finite-size correction and derived per-cell energy.
pub fn kzk_correction(
    density: &[f64],
    dv: f64,
    cell: &[[f64; 3]; 3],
    n_cells: usize,
    floor: f64,
    max_vacuum_fraction: Option<f64>,
    energy_per_cell: Option<f64>,
) -> Result<KzkCorrection> {
    let result = kzk_flexible(
        density,
        dv,
        cell,
        n_cells,
        floor,
        false,
        max_vacuum_fraction,
    )?;
    let correction_per_cell = derived::ratio(result.correction, result.scope.n_cells as f64)?;
    let corrected_energy_per_cell =
        energy_per_cell.map(|e| derived::total(&[e, correction_per_cell]));
    Ok(KzkCorrection {
        correction: result.correction,
        correction_per_cell,
        corrected_energy_per_cell,
        xc_infinite: result.xc_infinite,
        xc_finite: result.xc_finite,
        length: result.length,
        volume: result.scope.volume,
        n_cells: result.scope.n_cells,
        n_electrons: result.n_electrons,
        electrons_below_floor: result.electrons_below_floor,
        electrons_beyond_gamma_l: result.electrons_beyond_gamma_l,
        cubic_deviation: result.cubic_deviation,
        rs_range: result.rs_range,
    })
}

/// Compute the CCMH extrapolation and derived per-cell quantities.
pub fn ccmh_correction(
    k_shells: &[f64],
    s_shells: &[f64],
    volume: f64,
    n_cells: usize,
    n_electrons: f64,
    energy_per_cell: Option<f64>,
) -> Result<CcmhCorrection> {
    let shells: Vec<CcmhShell> = k_shells
        .iter()
        .copied()
        .zip(s_shells.iter().copied())
        .map(|(k, s)| CcmhShell { k, s, count: 1 })
        .collect();
    let result = periodic_ccmh_extrapolate(&shells, volume, n_cells, n_electrons)?;
    let view_correction_per_cell =
        derived::ratio(result.correction_per_electron, result.scope.n_cells as f64)?;
    let corrected_energy_per_cell =
        energy_per_cell.map(|e| derived::total(&[e, view_correction_per_cell]));
    Ok(CcmhCorrection {
        correction: result.correction,
        correction_per_electron: result.correction_per_electron,
        correction_per_cell: view_correction_per_cell,
        corrected_energy_per_cell,
        limit: result.limit,
        quadratic_spread: result.quadratic_spread,
        reliable: result.reliable,
        rpa_limit: result.rpa_limit,
        rpa_correction: result.rpa_correction,
        plasma_frequency: result.plasma_frequency,
        density: result.density,
        n_electrons: result.n_electrons,
        n_cells: result.scope.n_cells,
        volume: result.scope.volume,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periodic_and_truncated_setup_compute_consistent_geometry() {
        let ctx = Context::new(Some(1), 64 << 20).expect("context");
        let shape = [4, 4, 4];
        let step = [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]];
        let periodic = periodic_poisson_setup(shape, step).expect("periodic setup");
        assert!((periodic.dv - 0.125).abs() < 1e-15);
        assert!((periodic.volume - 8.0).abs() < 1e-15);
        assert_eq!(periodic.kernel.len(), 64);

        let truncated = truncated_coulomb_setup(&ctx, shape, step, 2).expect("truncated setup");
        assert!((truncated.dv - periodic.dv).abs() < 1e-15);
        assert!((truncated.volume - periodic.volume).abs() < 1e-15);
        assert!((truncated.enclosed_volume - 8.0).abs() < 1e-12);
        assert!(truncated.minimum_image_radius > 0.0);
        assert_eq!(truncated.kernel.len(), 64);
    }

    #[test]
    fn cell_volume_matches_determinant() {
        let vol = cell_volume([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]]).expect("vol");
        assert!((vol - 24.0).abs() < 1e-15);
    }

    #[test]
    fn kzk_correction_computes_corrected_energy_per_cell() {
        let density = vec![0.05; 8];
        let cell = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]];
        let res = kzk_correction(&density, 8.0, &cell, 2, 1e-12, None, Some(-10.0))
            .expect("kzk correction");
        assert!((res.correction_per_cell - res.correction / 2.0).abs() < 1e-15);
        let corrected = res.corrected_energy_per_cell.expect("corrected energy");
        assert!((corrected - (-10.0 + res.correction_per_cell)).abs() < 1e-15);
    }

    #[test]
    fn ccmh_correction_computes_per_cell_and_corrected_energy() {
        let res = ccmh_correction(&[0.5, 1.0], &[0.025, 0.1], 64.0, 2, 4.0, Some(-5.0))
            .expect("ccmh correction");
        assert!((res.correction_per_cell - res.correction_per_electron / 2.0).abs() < 1e-15);
        let corrected = res.corrected_energy_per_cell.expect("corrected energy");
        assert!((corrected - (-5.0 + res.correction_per_cell)).abs() < 1e-15);
    }
}
