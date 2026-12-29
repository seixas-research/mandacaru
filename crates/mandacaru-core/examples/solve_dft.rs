//! Standalone geometry -> PBE -> stationary nuclear gradient, without Python.
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::MolecularIntegrals;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = Context::new(Some(1), 64 * 1024 * 1024)?;
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
        [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [false; 3],
        LengthUnit::Angstrom,
    )?;
    let grid = SpatialGrid::from_geometry(&geometry, [0.35 / 0.529177210903; 3], false, false)?;
    // Minimal all-electron numerical orbitals, on their atom-centered grids.
    let basis = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":1,"reference_functional":"pbe"}"#;
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, basis, "spectral", None)?;
    let state = integrals.kohn_sham("pbe", [1, 1], false, &Default::default())?;
    let gradient = integrals.gradient(&state)?;
    println!(
        "PBE energy: {:.12} Ha; converged={}",
        state.electronic_energy + integrals.nuclear,
        state.converged
    );
    println!(
        "Nuclear gradient (Ha/Bohr): {:?}",
        gradient.total.as_slice()
    );
    Ok(())
}
