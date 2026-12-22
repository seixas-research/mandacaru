//! The SCF and the post-processing of a crystal on a screened hybrid with DFT+U
//! (`dev_plan/DFTU_CRPA_PLAN.md` 6.5-6.7, 2026-11-22), `E = E_HSE06[D] + E_U[n(D)]` (option (a) of
//! the design note), unpolarized, on the whole mesh and on its time-reversal half. The crystal is
//! the skew CuH cell on `pbe-sr` with a Cu 3d shell (`periodic_hubbard_hybrid_support`); only
//! energy differences and self-consistency are asserted, never an absolute Cu HSE06 energy (6.13).
//!
//! * gate (i): `U = 0` is plain HSE06 to the last bit, for both forms; `dF/dU` of the reconverged
//!   free energy is `E_U / U` (Hellmann-Feynman, Richardson, with its negative control); the
//!   converged energy is the plain hybrid energy at the same density matrices plus `E_U`, and
//!   the mixed `+U` occupations and exchange operators are both at their fixed point;
//! * gate (vii): `bands_at`, the Berry and Wannier frame rebuild `H(k)` with the exchange `K(k)`
//!   and the +U operator, a frame without either misses by more than 1e-6 Ha; the time-reversal
//!   half of a mesh gives the whole mesh's energy;
//! * the snapshot: `save` and `load` of a hybrid + U crystal reproduce the energy to the bit,
//!   and the loader meets the scope of the setup (a reduced mesh loads);
//! * the setup: a polarized, a reduced-mesh and a spinor crystal (hybrid + U, since v26.12.9: the
//!   spinor request that was refused is lifted) are built, and the spinor one at `U = 0` is the
//!   plain spinor HSE06 to 1e-10 Ha. `hubbard_response` and the Bethe-Salpeter kernel of a
//!   converged hybrid + U crystal, and the cRPA downfolding entry (`Wannier::downfold`, which
//!   needs an isolated band group and a localization, far beyond this fixture), are not pinned
//!   here.
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::periodic_hubbard_hybrid_support;

use periodic_hubbard_hybrid_support::{axial_cuh, context, skew_cuh, Cell, Mesh, CU_D};

/// `create_setup` of `cell` on HSE06 with the Cu 3d request.
fn setup_of(cell: &Cell) -> mandacaru_math::Result<mandacaru_periodic::setup::PeriodicSetup> {
    let ctx = context();
    let (input, datasets) =
        periodic_hubbard_hybrid_support::input(&ctx, cell, "hse06", Some(CU_D), [2, 2, 1]);
    mandacaru_periodic::setup::parse::create_setup(&ctx, input, datasets)
}

#[test]
fn the_setup_takes_a_polarized_reduced_or_spinor_cell() {
    // Two spin channels, asked for or implied by a moment: the setup builds them (their SCF,
    // force and stress are `periodic_hubbard_hybrid_polarized.rs`).
    let mut cell = skew_cuh(Mesh::Gamma);
    cell.spin = true;
    assert_eq!(setup_of(&cell).unwrap().spins, 2);
    let mut cell = skew_cuh(Mesh::Gamma);
    cell.moments = [1., 0.];
    assert_eq!(setup_of(&cell).unwrap().spins, 2);
    // A mesh the space group reduces beyond time reversal: the setup keeps its operations and
    // lists the three points of the stars (the whole mesh has four).
    let mut cell = axial_cuh();
    let reduced = setup_of(&cell).unwrap();
    assert_eq!(reduced.kpoints_frac.len(), 3);
    assert!(reduced.symmetry.is_some());
    cell.symmetry = false;
    assert_eq!(setup_of(&cell).unwrap().kpoints_frac.len(), 4);
    // A spinor crystal is also in scope.
    let mut cell = skew_cuh(Mesh::Gamma);
    cell.library = "pbe-fr";
    cell.spinor = true;
    assert!(setup_of(&cell).unwrap().spinor);
}

/// `U = 0` on a spinor screened hybrid is the plain spinor HSE06: the +U operator and energy
/// vanish, so the two SCF runs follow the same iterations.
#[test]
fn a_spinor_hybrid_with_zero_u_is_the_plain_spinor_hse06() {
    let ctx = context();
    let mut cell = skew_cuh(Mesh::Gamma);
    cell.library = "pbe-fr";
    cell.spinor = true;
    cell.grid = [12, 12, 12];
    let options = periodic_hubbard_hybrid_support::tight();
    let (_, plain) = periodic_hubbard_hybrid_support::build(&ctx, &cell, None);
    let plain = periodic_hubbard_hybrid_support::solve(&plain, &options);
    let zero = r#"{"Cu": {"l": "d", "U": 0.0, "J": 0.0}}"#;
    let (_, crystal) = periodic_hubbard_hybrid_support::build(&ctx, &cell, Some(zero));
    assert!(crystal.hubbard.is_some());
    let with_u = periodic_hubbard_hybrid_support::solve(&crystal, &options);
    let gap = (with_u.free_energy - plain.free_energy).abs();
    assert!(
        gap < 1e-10,
        "U = 0 moved the spinor hybrid energy by {gap:e} Ha"
    );
}
