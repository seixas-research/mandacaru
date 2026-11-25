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
mod periodic_hubbard_hybrid_support;

use mandacaru_core::{
    math::storage::MatrixSource,
    models::hubbard::Form,
    periodic::{
        analysis::bands_at,
        bloch_mesh::{MeshIndex, Sampler},
        gradient::{scf, Bands, State},
        hubbard_response::sum_over_states_chi0,
        optics::{bse, dielectric::Kernel},
        solver::diagonalize_with_exchange,
        wannier::sampling::Frame,
        Crystal, PeriodicProbe, PeriodicResult,
    },
    quantum::C64,
    Error,
};
use periodic_hubbard_hybrid_support::{
    axial_cuh, build, build_on, context, skew_cuh, solve, tight, Cell, Mesh, CU_D, HARTREE_EV,
};

fn level_bits(r: &PeriodicResult) -> Vec<u64> {
    r.eigenvalues
        .iter()
        .flatten()
        .map(|e| e.to_bits())
        .collect()
}

fn with_u(c: &mut Crystal, u_ev: f64) {
    c.hubbard
        .as_mut()
        .unwrap()
        .set_interaction(u_ev / HARTREE_EV, 0.)
        .unwrap();
}

/// The largest `|x - y|` of two eigenvalue lists.
fn spread(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter()
        .zip(y)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

/// `(F, E_U)` in eV of the HSE06 + U state at `u_ev` (`J = 0`).
fn free_and_hubbard(c: &mut Crystal, u_ev: f64) -> (f64, f64) {
    with_u(c, u_ev);
    let state = solve(c, &tight());
    (
        state.free_energy * HARTREE_EV,
        state.hubbard_energy.unwrap() * HARTREE_EV,
    )
}

/// The levels of `H(k)` rebuilt at every listed point of `c` from the converged `r`, with the
/// exchange `K(k)` and the +U operator each kept or dropped: `(both, no +U, no K)`.
fn rebuilt_levels(c: &Crystal, r: &PeriodicResult) -> Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = c.grid.index.points();
    c.points
        .iter()
        .map(|point| {
            let exchange = c
                .hybrid_exchange_at_k(&r.matrices, point, 0, r.options.exxdiv_treatment)
                .unwrap();
            let operator = &r.hubbard.as_ref().unwrap().operators[0];
            let levels = |hubbard, exchange| {
                diagonalize_with_exchange(
                    c,
                    point,
                    &r.potential.as_slice()[..n],
                    r.moment_potential.as_slice(),
                    None,
                    hubbard,
                    exchange,
                )
                .unwrap()
                .0
                .iter()
                .map(|e| e + c.reference)
                .collect::<Vec<f64>>()
            };
            (
                levels(Some(operator), Some(&exchange)),
                levels(None, Some(&exchange)),
                levels(Some(operator), None),
            )
        })
        .collect()
}

/// The matching listed point of `whole` for each of `half`'s: the same fractional coordinates
/// modulo the reciprocal lattice, or their opposite (`-k` has the conjugate states and the same
/// levels).
fn matching(whole: &Crystal, half: &Crystal) -> Vec<usize> {
    let same = |a: [f64; 3], b: [f64; 3], sign: f64| {
        (0..3).all(|i| {
            let d = a[i] - sign * b[i];
            (d - d.round()).abs() < 1e-9
        })
    };
    half.points
        .iter()
        .map(|p| {
            whole
                .points
                .iter()
                .position(|q| {
                    same(p.fractional, q.fractional, 1.) || same(p.fractional, q.fractional, -1.)
                })
                .expect("the half's points are mesh points")
        })
        .collect()
}

fn message(error: Error) -> String {
    match error {
        Error::Unsupported(m) => m,
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
}

/// `create_setup` of `cell` on HSE06 with the Cu 3d request.
fn setup_of(cell: &Cell) -> mandacaru_core::Result<mandacaru_core::periodic::setup::PeriodicSetup> {
    let ctx = context();
    let (input, datasets) =
        periodic_hubbard_hybrid_support::input(&ctx, cell, "hse06", Some(CU_D), [2, 2, 1]);
    mandacaru_core::periodic::setup::parse::create_setup(&ctx, input, datasets)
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

/// The snapshot of `cell` on `functional` with the Cu 3d request (no SCF) as JSON, to edit.
fn snapshot(cell: &Cell, functional: &str, size: [usize; 3]) -> (serde_json::Value, Crystal) {
    let ctx = context();
    let (_, c) = build_on(&ctx, cell, functional, Some(CU_D), size);
    let path = std::env::temp_dir().join(format!(
        "mandacaru-hybrid-u-scope-{}.json",
        std::process::id()
    ));
    c.save(path.to_str().unwrap()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    (serde_json::from_str(&text).unwrap(), c)
}

