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
//! * the refusals that remain: a spinor, and, on a converged crystal, `hubbard_response` and the
//!   Bethe-Salpeter kernel. The cRPA
//!   downfolding entry (`Wannier::downfold`) refuses too but is not pinned here: building a
//!   `Wannier` needs an isolated band group and a localization, far beyond this fixture. The
//!   force and stress of this crystal are `periodic_hubbard_hybrid_forces_and_stress.rs`.
//!
//! Needs `MANDACARU_PAW_PATH`. Each slow test is run alone: `MANDACARU_PAW_PATH=... cargo test
//! --profile release-test -p mandacaru-core --test periodic_hubbard_hybrid -- --ignored --exact
//! NAME`.
use crate::periodic_hubbard_hybrid_support;

use mandacaru_math::Error;
use periodic_hubbard_hybrid_support::{axial_cuh, context, skew_cuh, Cell, Mesh, CU_D};

fn message(error: Error) -> String {
    match error {
        Error::Unsupported(m) => m,
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
}

/// `create_setup` of `cell` on HSE06 with the Cu 3d request.
fn setup_of(cell: &Cell) -> mandacaru_math::Result<mandacaru_periodic::setup::PeriodicSetup> {
    let ctx = context();
    let (input, datasets) =
        periodic_hubbard_hybrid_support::input(&ctx, cell, "hse06", Some(CU_D), [2, 2, 1]);
    mandacaru_periodic::setup::parse::create_setup(&ctx, input, datasets)
}

fn names(m: &str, cause: &str) {
    assert!(
        m.contains("hubbard_u") && m.contains("hybrid functional 'hse06'") && m.contains(cause),
        "{m}"
    );
}

#[test]
fn the_setup_takes_a_polarized_or_reduced_cell_and_refuses_a_spinor_by_name() {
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
    // A spinor crystal is refused by name.
    let mut cell = skew_cuh(Mesh::Gamma);
    cell.library = "pbe-fr";
    cell.spinor = true;
    names(
        &message(setup_of(&cell).err().expect("the setup must refuse")),
        "spinor",
    );
}
