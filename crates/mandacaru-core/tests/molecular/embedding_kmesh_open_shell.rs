//! The k-mesh partition by maximally localized Wannier functions beyond the closed shell at
//! float64: an unrestricted and a restricted open-shell doublet (one Wannier gauge per spin
//! channel), a disentangled window (the invariant spread does not rise, the partition stays
//! exact) and an isolated window that is the route without windows bit for bit, and the route at
//! float32. The cell holds an H2 molecule (bond 1.4 Bohr) and an H atom 5.5 Bohr from it in a
//! 12 Bohr cell, three cells in the mesh: the unpaired electron of every cell sits on the H atom.
//! Needs `MANDACARU_PAW_PATH`.
use crate::embedding_quantum::tight;
use crate::paw_supercell_support::{cells_of, cells_with_pins_in, Primitive};
use mandacaru_math::units::BOHR_TO_ANGSTROM;
use mandacaru_math::Context;
use mandacaru_molecular::embedding::EmbeddingSpec;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
use nalgebra::Matrix3;
use serde_json::{json, Value};
use std::sync::Arc;

/// An H2 molecule (atoms 0 and 1, bond center at x = 3) and an H atom (atom 2, x = 8.5), Bohr.
fn doublet_cell() -> Primitive {
    Primitive {
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(12., 8., 8.)),
        shape: [30, 20, 20],
        atoms: vec![
            ("H", [2.3 / 12., 0.5, 0.5]),
            ("H", [3.7 / 12., 0.5, 0.5]),
            ("H", [8.5 / 12., 0.5, 0.5]),
        ],
    }
}

/// Two different H2 molecules (bonds 1.4 and 1.6 Bohr): the closed-shell cell of the k-mesh tests.
fn pair_cell() -> Primitive {
    Primitive {
        lattice: Matrix3::from_diagonal(&nalgebra::Vector3::new(12., 8., 8.)),
        shape: [30, 20, 20],
        atoms: vec![
            ("H", [2.3 / 12., 0.5, 0.5]),
            ("H", [3.7 / 12., 0.5, 0.5]),
            ("H", [7.9 / 12., 0.5, 0.5]),
            ("H", [9.5 / 12., 0.5, 0.5]),
        ],
    }
}

/// A starting center on the chain axis at `x` Bohr, in Angstrom.
fn at(x: f64) -> Value {
    json!([
        x * BOHR_TO_ANGSTROM,
        4. * BOHR_TO_ANGSTROM,
        4. * BOHR_TO_ANGSTROM
    ])
}

fn spec(extra: Value) -> EmbeddingSpec {
    let mut options = json!({"localization": "mlwf", "frozen": 0});
    for (key, value) in extra.as_object().unwrap() {
        options[key] = value.clone();
    }
    EmbeddingSpec::parse(&options.to_string()).unwrap()
}

fn supercell(ctx: &Context, cell: &Primitive) -> MolecularIntegrals {
    let setup = cells_of(ctx, "lda-sr", false, cell, 1, [0.; 3]);
    MolecularIntegrals::paw_supercell(ctx, Arc::new(setup), [3, 1, 1], Some(1e-11)).unwrap()
}

/// [`supercell`] of the doublet cell with the radical's initial moment on the setup, which the
/// unrestricted supercell needs to settle on `(2, 1)` electrons per cell. The restricted open-shell
/// test runs on two cells: the real orbitals of a band that three cells make degenerate at
/// k = +-1/3 are not the restricted open-shell solution's only gauge, which may be complex.
fn doublet_supercell(ctx: &Context, copies: usize) -> MolecularIntegrals {
    let setup = cells_of(ctx, "lda-sr", false, &doublet_cell(), 1, [0.; 3]);
    let polarized =
        mandacaru_periodic::fock_at::mesh_setup(ctx, &setup, [1, 1, 1], "lda", Some(&[0., 0., 1.]))
            .unwrap();
    MolecularIntegrals::paw_supercell(ctx, Arc::new(polarized), [copies, 1, 1], Some(1e-11))
        .unwrap()
}

/// The crystal of the mesh's lowest eigenvalue, its highest occupied one over the mesh and the
/// smallest gap above it to the first empty band (Hartree, the crystal's own scale).
fn mesh_levels(
    ctx: &Context,
    cell: &Primitive,
    mesh: [usize; 3],
    occupied: usize,
) -> (f64, f64, f64) {
    let primitive = cells_of(ctx, "lda-sr", false, cell, 1, [0.; 3]);
    let setup =
        mandacaru_periodic::fock_at::mesh_setup(ctx, &primitive, mesh, "lda", None).unwrap();
    let crystal = setup.build(ctx).unwrap();
    let result = crystal
        .solve(&mandacaru_periodic::solver::Options {
            tolerance: 1e-10,
            density_tolerance: 1e-8,
            width: 1e-3,
            ..Default::default()
        })
        .unwrap();
    assert!(result.converged);
    let mut lowest = f64::INFINITY;
    let (mut homo, mut lumo) = (f64::NEG_INFINITY, f64::INFINITY);
    for e in &result.eigenvalues {
        lowest = lowest.min(e[0]);
        homo = homo.max(e[occupied - 1]);
        lumo = lumo.min(e[occupied]);
    }
    (lowest, homo, lumo - homo)
}

#[test]
fn embedding_kmesh_mlwf_unrestricted_doublet_keeps_one_gauge_per_spin_channel() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = doublet_supercell(&ctx, 3);
        let state = integrals.kohn_sham("lda", [6, 3], true, &tight()).unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        let spec = spec(json!({
            "active_atoms": [2], "reference": "uks", "active_orbitals": 1,
            "wannier": {"alpha": {"centers": [at(3.0), at(8.5)]}, "beta": {"centers": [at(3.0)]}},
        }));
        let problem = integrals.embedded_problem(&state, &spec, &tight()).unwrap();
        let error = problem.dft_in_dft_energy - whole;
        let channels = problem.diagnostics["mlwf"]["spin_channels"]
            .as_array()
            .unwrap();
        eprintln!(
            "k-mesh MLWF doublet, UKS: A holds {:?} electrons, recovery {error:.3e} Ha, \
             alpha spreads {:?}, beta spreads {:?}",
            problem.diagnostics["electrons_active"],
            channels[0]["functions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f["spread_bohr2"].as_f64().unwrap())
                .collect::<Vec<_>>(),
            channels[1]["functions"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f["spread_bohr2"].as_f64().unwrap())
                .collect::<Vec<_>>(),
        );
        assert!(error.abs() < 1e-8, "{error:e}");
        // The radical's electron is alpha: A holds one alpha electron and no beta one.
        assert_eq!(problem.diagnostics["electrons_active"], json!([1, 0]));
        assert_eq!(channels.len(), 2);
        assert_eq!(channels[0]["functions"].as_array().unwrap().len(), 2);
        assert_eq!(channels[1]["functions"].as_array().unwrap().len(), 1);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_kmesh_mlwf_restricted_open_shell_projects_the_spin_channels_onto_its_shells() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = doublet_supercell(&ctx, 2);
        let state = integrals.kohn_sham("lda", [4, 2], true, &tight()).unwrap();
        let spec = spec(json!({
            "active_atoms": [2], "reference": "roks", "active_orbitals": 1,
            "wannier": {"alpha": {"centers": [at(3.0), at(8.5)]}, "beta": {"centers": [at(3.0)]}},
        }));
        let problem = integrals.embedded_problem(&state, &spec, &tight()).unwrap();
        let sigma = problem.diagnostics["mlwf"]["projection_min_singular_value"].clone();
        let error = problem.dft_in_dft_energy
            - problem.diagnostics["energy"]["dft_whole_electronic"]
                .as_f64()
                .unwrap()
            - problem.diagnostics["energy"]["nuclear"].as_f64().unwrap();
        eprintln!(
            "k-mesh MLWF doublet, ROKS: A holds {:?}, projection sigma {sigma}, recovery {error:.3e} Ha",
            problem.diagnostics["electrons_active"]
        );
        assert!(error.abs() < 1e-8, "{error:e}");
        assert_eq!(problem.diagnostics["electrons_active"], json!([1, 0]));
        assert!(sigma
            .as_array()
            .unwrap()
            .iter()
            .all(|s| s.as_f64().unwrap() > 0.9));
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_kmesh_mlwf_disentangles_a_window_that_holds_empty_bands() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = supercell(&ctx, &pair_cell());
        let state = integrals.kohn_sham("lda", [6, 6], false, &tight()).unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let centers = json!([at(3.0), at(8.7)]);
        // The whole spectrum of the cell's four functions, two of them empty: Omega_I is not 0.
        let windowed = spec(json!({
            "active_atoms": [0, 1], "active_orbitals": 2,
            "wannier": {"centers": centers, "windows": {"outer": [-60.0, 60.0]}},
        }));
        let problem = integrals
            .embedded_problem(&state, &windowed, &tight())
            .unwrap();
        let channel = &problem.diagnostics["mlwf"]["spin_channels"][0];
        let history: Vec<f64> = channel["disentanglement"]["omega_i"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let error = problem.dft_in_dft_energy - whole;
        eprintln!(
            "k-mesh MLWF disentangled: {} iterations, omega_i {:.6e} -> {:.6e}, projection sigma {}, recovery {error:.3e} Ha",
            history.len(), history[0], history[history.len() - 1],
            problem.diagnostics["mlwf"]["projection_min_singular_value"]
        );
        assert!(history.len() > 1);
        for pair in history.windows(2) {
            assert!(
                pair[1] <= pair[0] * (1. + 1e-9) + 1e-12,
                "omega_i rose: {pair:?}"
            );
        }
        assert!(history[history.len() - 1] < history[0]);
        assert_eq!(channel["disentanglement"]["converged"], json!(true));
        assert!(error.abs() < 1e-8, "{error:e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A window around exactly the occupied bands is the route without windows, bit for bit.
#[test]
fn embedding_kmesh_mlwf_isolated_window_is_the_route_without_windows() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let integrals = supercell(&ctx, &pair_cell());
        let state = integrals.kohn_sham("lda", [6, 6], false, &tight()).unwrap();
        let centers = json!([at(3.0), at(8.7)]);
        let plain = spec(
            json!({"active_atoms": [0, 1], "active_orbitals": 2, "wannier": {"centers": centers}}),
        );
        let a = integrals
            .embedded_problem(&state, &plain, &tight())
            .unwrap();
        // The crystal's own eigenvalues choose the window: [lowest - 1, midway to the first empty].
        let levels = mesh_levels(&ctx, &pair_cell(), [3, 1, 1], 2);
        let window = json!({"outer": [(levels.0 - 0.5) * 27.211386245988, (levels.1 + 0.5 * levels.2) * 27.211386245988]});
        let windowed = spec(
            json!({"active_atoms": [0, 1], "active_orbitals": 2, "wannier": {"centers": centers, "windows": window}}),
        );
        let b = integrals
            .embedded_problem(&state, &windowed, &tight())
            .unwrap();
        let skipped = &b.diagnostics["mlwf"]["spin_channels"][0]["disentanglement"]["skipped"];
        eprintln!("isolated window: {skipped}");
        assert!(skipped.is_string());
        assert_eq!(
            a.diagnostics["mlwf"]["spin_channels"][0]["functions"],
            b.diagnostics["mlwf"]["spin_channels"][0]["functions"]
        );
        assert_eq!(a.dft_in_dft_energy, b.dft_in_dft_energy);
        assert_eq!(
            a.diagnostics["overlap_residual"],
            b.diagnostics["overlap_residual"]
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_float32_kmesh_mlwf_recovers_the_crystal_in_float32() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let cell = pair_cell();
        let spacing = (0..3)
            .map(|a| cell.lattice.column(a).norm() / cell.shape[a] as f64)
            .fold(0f64, f64::max);
        let setup = Arc::new(cells_with_pins_in(
            &ctx, "lda-sr", false, &cell, 1, [0.; 3], "SZ", spacing, "float32",
        ));
        let integrals =
            MolecularIntegrals::<f32>::paw_supercell_as(&ctx, setup, [3, 1, 1], None).unwrap();
        let options = ScfOptions {
            tolerance: 1e-6,
            ..ScfOptions::default()
        };
        let state = integrals.kohn_sham("lda", [6, 6], false, &options).unwrap();
        assert!(state.converged);
        let whole = state.electronic_energy + integrals.nuclear;
        let spec = spec(json!({
            "active_atoms": [0, 1], "active_orbitals": 2,
            "wannier": {"centers": [at(3.0), at(8.7)]},
        }));
        let problem = integrals.embedded_problem(&state, &spec, &options).unwrap();
        let error = problem.dft_in_dft_energy - f64::from(whole);
        eprintln!(
            "float32 k-mesh MLWF: recovery {error:.3e} Ha, A {:?}",
            problem.diagnostics["electrons_active"]
        );
        assert!(error.abs() < 2e-4, "{error:e}");
        assert_eq!(problem.diagnostics["electrons_active"], json!([1, 1]));
    }
    assert_eq!(ctx.memory_used(), 0);
}
