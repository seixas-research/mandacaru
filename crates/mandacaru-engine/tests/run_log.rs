//! The keyed lines of the run log's blocks (`run_log`), built from plain values: no calculation
//! runs here. Every expected string was written by the Python interface's own field builders for
//! the same values before they moved into the engine; what a block says about a real run is
//! pinned end to end by the interface's run-log tests.

use mandacaru_engine::run_log::{self, *};
use mandacaru_math::units::{BOHR_TO_ANGSTROM, HARTREE_TO_EV};

fn keys(fields: &Fields) -> Vec<&str> {
    fields.iter().map(|(k, _)| k.as_str()).collect()
}

fn value<'a>(fields: &'a Fields, key: &str) -> &'a str {
    fields
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
        .unwrap_or_else(|| panic!("no line {key:?} in {fields:?}"))
}

fn grid(shape: [usize; 3], spacings_bohr: [f64; 3]) -> GridShape {
    GridShape {
        shape,
        orthogonal: true,
        spacings_bohr,
    }
}

// ---- the grid, the k mesh, the mapping and the tapering line

#[test]
fn an_orthogonal_grid_states_points_and_spacing_per_axis() {
    let text = grid_text(&grid([18, 20, 22], [1.0, 2.0, 3.0])).unwrap();
    assert_eq!(
        text,
        "18 x 20 x 22 (spacing 0.5292 x 1.0584 x 1.5875 Angstrom)"
    );
    assert_eq!(BOHR_TO_ANGSTROM, 0.529177210903);
}

#[test]
fn a_skewed_grid_does_not_pass_its_diagonal_off_as_the_spacing() {
    let mut skewed = grid([4, 4, 4], [1.0; 3]);
    skewed.orthogonal = false;
    assert_eq!(
        grid_text(&skewed).unwrap(),
        "4 x 4 x 4 (non-orthogonal step vectors)"
    );
}

#[test]
fn the_shape_of_a_native_grid_is_read_from_its_step_vectors() {
    let straight = mandacaru_math::SpatialGrid::new(
        [4, 5, 6],
        [0.0; 3],
        [0.5, 0., 0., 0., 0.6, 0., 0., 0., 0.7],
        false,
    )
    .unwrap();
    let shape = GridShape::from(&straight);
    assert_eq!(shape.shape, [4, 5, 6]);
    assert!(shape.orthogonal);
    assert_eq!(shape.spacings_bohr, [0.5, 0.6, 0.7]);
    let skewed = mandacaru_math::SpatialGrid::new(
        [4, 4, 4],
        [0.0; 3],
        [1.0, 0.5, 0., 0., 1.0, 0., 0., 0., 1.0],
        false,
    )
    .unwrap();
    assert!(!GridShape::from(&skewed).orthogonal);
}

#[test]
fn the_gamma_mesh_is_named_and_another_mesh_is_not_called_gamma() {
    assert_eq!(kpoints_text([1, 1, 1]), "Gamma (1x1x1 Monkhorst-Pack)");
    assert_eq!(kpoints_text([2, 2, 1]), "2x2x1 Monkhorst-Pack");
}

#[test]
fn a_mapping_is_spelled_by_its_name_and_an_unlisted_one_as_it_is() {
    assert_eq!(mapping_label("jordan_wigner"), "Jordan-Wigner");
    assert_eq!(mapping_label("parity_reduced"), "reduced parity");
    assert_eq!(mapping_label("bravyi_kitaev"), "Bravyi-Kitaev");
    assert_eq!(mapping_label("ternary_tree"), "ternary_tree");
}

#[test]
fn the_tapering_line_reads_what_rust_removed() {
    let removed = Tapering::Removed {
        removed: 3,
        qubits_before: 4,
        signs: vec![1, -1, 1],
        dropped: 2,
        cut_ha: 1e-8,
        cut_terms: 5,
        cut_norm_ha: 2.5e-9,
    };
    assert_eq!(
        tapering_text(&removed, "Ha").unwrap(),
        "3 qubit(s) removed from a 4-qubit register, sector signs (+ - +); symmetry search \
         ignores Hamiltonian terms below 1.000e-08 Ha; dropped terms: 5 symmetry-breaking \
         Hamiltonian term(s), 1-norm 2.500e-09 Ha; dropped generators: 2 symmetry-changing pool \
         generator(s)"
    );
    // The cut and the norm are energies: in the log's unit like every other one.
    assert_eq!(
        tapering_text(&removed, "eV").unwrap(),
        "3 qubit(s) removed from a 4-qubit register, sector signs (+ - +); symmetry search \
         ignores Hamiltonian terms below 2.721e-07 eV; dropped terms: 5 symmetry-breaking \
         Hamiltonian term(s), 1-norm 6.803e-08 eV; dropped generators: 2 symmetry-changing pool \
         generator(s)"
    );
    assert!(tapering_text(&removed, "not-a-unit").is_err());
    let kept_pool = Tapering::Removed {
        removed: 1,
        qubits_before: 4,
        signs: vec![-1],
        dropped: 0,
        cut_ha: 1e-8,
        cut_terms: 0,
        cut_norm_ha: 0.,
    };
    assert_eq!(
        tapering_text(&kept_pool, "Ha").unwrap(),
        "1 qubit(s) removed from a 4-qubit register, sector signs (-); symmetry search ignores \
         Hamiltonian terms below 1.000e-08 Ha; dropped terms: 0 symmetry-breaking Hamiltonian \
         term(s), 1-norm 0.000e+00 Ha"
    );
    assert_eq!(
        tapering_text(&Tapering::NoneFound, "eV").unwrap(),
        "none found (no Z2 symmetry beyond the identity)"
    );
    assert_eq!(tapering_text(&Tapering::Off, "eV").unwrap(), "none");
}

// ---- the two-body line

fn factors(rank: Option<usize>, residual_ha: Option<f64>, tolerance_ha: f64) -> Cholesky {
    Cholesky {
        tolerance_ha,
        rank,
        residual_ha,
        basis_functions: 2,
        fit: None,
    }
}

fn dense() -> TwoBodyRequest {
    TwoBodyRequest {
        representation: "dense".into(),
        truncation_ev: None,
    }
}

fn factorized_request() -> TwoBodyRequest {
    TwoBodyRequest {
        representation: "double-factorized".into(),
        truncation_ev: Some(0.01),
    }
}

fn kept() -> Factorized {
    Factorized {
        kept: 5,
        eigenpairs: 12,
        leaves: 2,
        candidates: 3,
        stored_numbers: 25,
        error_bound_ha: 1e-4,
        gap: Some((0.031, 1)),
        crossing_distance_bohr: Some(0.42),
    }
}

#[test]
fn a_requested_factorization_states_tolerance_rank_and_residual() {
    let built = factors(Some(3), Some(2.5e-7), 1e-6 / HARTREE_TO_EV);
    assert_eq!(
        two_body_text(&built, &dense(), None, "eV").unwrap(),
        "Cholesky factors, tolerance 1.000e-06 eV, rank 3 (basis functions 2), largest residual \
         diagonal 6.803e-06 eV"
    );
    assert_eq!(
        two_body_text(&built, &dense(), None, "Ha").unwrap(),
        "Cholesky factors, tolerance 3.675e-08 Ha, rank 3 (basis functions 2), largest residual \
         diagonal 2.500e-07 Ha"
    );
}

#[test]
fn a_density_fit_states_its_auxiliary_settings_and_count() {
    let mut fitted = factors(Some(30), None, 1e-9);
    fitted.fit = Some(("ri-v", 1e-4, 8));
    assert_eq!(
        two_body_text(&fitted, &dense(), None, "eV").unwrap(),
        "density fit in the Coulomb metric (ri-v), auxiliary threshold 1.0e-4, l_max 8, 30 \
         auxiliary functions (basis functions 2)"
    );
    fitted.fit = Some(("ri-lvl", 1e-4, 8));
    assert_eq!(
        two_body_text(&fitted, &dense(), None, "eV").unwrap(),
        "localized density fit in the Coulomb metric (ri-lvl), auxiliary threshold 1.0e-4, \
         l_max 8, 30 auxiliary functions (basis functions 2)"
    );
}

#[test]
fn integrals_that_were_never_factored_or_measured_say_so() {
    assert_eq!(
        two_body_text(&factors(None, None, 1e-9), &dense(), None, "eV").unwrap(),
        "Cholesky factors, tolerance 2.721e-08 eV, not built"
    );
    assert_eq!(
        two_body_text(&factors(Some(3), None, 1e-9), &dense(), None, "eV").unwrap(),
        "Cholesky factors, tolerance 2.721e-08 eV, rank 3 (basis functions 2), largest residual \
         diagonal not computed"
    );
}

#[test]
fn the_double_factorized_representation_states_its_truncation_and_size() {
    let built = factors(Some(3), Some(2.5e-7), 1e-6 / HARTREE_TO_EV);
    let head = "Cholesky factors, tolerance 1.000e-06 eV, rank 3 (basis functions 2), largest \
                residual diagonal 6.803e-06 eV; double-factorized active-space tensor, truncation \
                1.000e-02 eV";
    assert_eq!(
        two_body_text(&built, &factorized_request(), None, "eV").unwrap(),
        format!("{head}, not built")
    );
    assert_eq!(
        two_body_text(&built, &factorized_request(), Some(&kept()), "eV").unwrap(),
        format!(
            "{head}, 5 of 12 eigenpairs in 2 of 3 leaves (25 numbers), energy change bound \
             2.721e-03 eV; smallest kept/dropped eigenvalue gap 3.100e-02 (leaf 1), crossing of \
             that leaf 2.223e-01 Angstrom away"
        )
    );
    assert_eq!(
        two_body_text(&built, &factorized_request(), Some(&kept()), "Ha").unwrap(),
        "Cholesky factors, tolerance 3.675e-08 Ha, rank 3 (basis functions 2), largest residual \
         diagonal 2.500e-07 Ha; double-factorized active-space tensor, truncation 3.675e-04 Ha, \
         5 of 12 eigenpairs in 2 of 3 leaves (25 numbers), energy change bound 1.000e-04 Ha; \
         smallest kept/dropped eigenvalue gap 3.100e-02 (leaf 1), crossing of that leaf \
         4.200e-01 Bohr away"
    );
    let mut plain = kept();
    plain.gap = None;
    plain.crossing_distance_bohr = None;
    assert!(
        two_body_text(&built, &factorized_request(), Some(&plain), "eV")
            .unwrap()
            .ends_with("energy change bound 2.721e-03 eV")
    );
}

#[test]
fn a_factorized_request_without_its_truncation_or_a_foreign_unit_is_refused() {
    let built = factors(Some(3), Some(2.5e-7), 1e-9);
    let no_truncation = TwoBodyRequest {
        representation: "double-factorized".into(),
        truncation_ev: None,
    };
    assert!(two_body_text(&built, &no_truncation, None, "eV").is_err());
    assert!(two_body_text(&built, &dense(), None, "kcal").is_err());
}

#[test]
fn a_loaded_hamiltonian_states_the_record_it_carries() {
    let loaded = LoadedTwoBody {
        representation: "double-factorized".into(),
        truncation_ev: 1e-8,
        error_bound_ev: 2.5e-9,
    };
    assert_eq!(
        loaded_two_body_text(&loaded, "eV").unwrap(),
        "double-factorized active-space tensor (recorded in the loaded Hamiltonian), truncation \
         1.000e-08 eV, energy change bound 2.500e-09 eV"
    );
    assert_eq!(
        loaded_two_body_text(&loaded, "Ha").unwrap(),
        "double-factorized active-space tensor (recorded in the loaded Hamiltonian), truncation \
         3.675e-10 Ha, energy change bound 9.187e-11 Ha"
    );
}

// ---- [ELECTRONS]

fn discretization() -> Discretization {
    Discretization {
        grid_spacing: 0.35,
        grid: grid([18, 18, 18], [0.6614; 3]),
        atomic_points: None,
        kinetic: Some("spectral".into()),
        two_body: None,
        kpoints: [1, 1, 1],
        charge: 0,
    }
}

fn register() -> Register {
    Register {
        tapering: Tapering::Off,
        mapping: "jordan_wigner".into(),
        terms: 15,
        qubits: 4,
    }
}

fn molecule(particles: [u64; 2], quantum: bool) -> Electrons {
    Electrons {
        discretization: Some(discretization()),
        loaded_two_body: None,
        particles,
        spatial_orbitals: 2,
        register: quantum.then(register),
    }
}

#[test]
fn a_quantum_run_from_a_geometry_writes_its_fields_in_order() {
    let block = electrons(&molecule([1, 1], true), "eV").unwrap();
    assert_eq!(
        keys(&block),
        [
            "grid spacing",
            "grid points",
            "kinetic operator",
            "k-points",
            "charge",
            "spin-polarized",
            "reference state",
            "Z2 tapering",
            "mapping",
            "Hamiltonian",
            "spatial orbitals",
            "electrons (alpha, beta)",
            "qubits"
        ]
    );
    assert_eq!(value(&block, "grid spacing"), "0.35 Angstrom (requested)");
    assert_eq!(
        value(&block, "grid points"),
        "18 x 18 x 18 (spacing 0.3500 x 0.3500 x 0.3500 Angstrom)"
    );
    assert_eq!(value(&block, "k-points"), "Gamma (1x1x1 Monkhorst-Pack)");
    assert_eq!(value(&block, "Hamiltonian"), "15 Pauli terms");
    assert_eq!(value(&block, "mapping"), "Jordan-Wigner");
    assert_eq!(value(&block, "qubits"), "4");
    assert_eq!(value(&block, "electrons (alpha, beta)"), "(1, 1)");
    assert_eq!(value(&block, "reference state"), "hartree-fock");
}

#[test]
fn the_two_body_line_follows_the_kinetic_operator() {
    let mut run = molecule([1, 1], true);
    run.discretization.as_mut().unwrap().two_body = Some("Cholesky factors".into());
    let block = electrons(&run, "eV").unwrap();
    let order = keys(&block);
    let kinetic = order.iter().position(|k| *k == "kinetic operator").unwrap();
    assert_eq!(order[kinetic + 1], "two-body integrals");
}

#[test]
fn a_classical_run_describes_no_register_it_did_not_build() {
    let block = electrons(&molecule([1, 1], false), "eV").unwrap();
    for key in [
        "mapping",
        "reference state",
        "Z2 tapering",
        "Hamiltonian",
        "qubits",
    ] {
        assert!(!keys(&block).contains(&key), "{key}");
    }
    assert_eq!(value(&block, "spatial orbitals"), "2");
}

#[test]
fn a_hamiltonian_without_a_geometry_has_no_discretization() {
    let mut run = molecule([1, 1], true);
    run.discretization = None;
    run.register.as_mut().unwrap().terms = 7;
    let block = electrons(&run, "eV").unwrap();
    for key in [
        "grid spacing",
        "grid points",
        "kinetic operator",
        "k-points",
        "charge",
    ] {
        assert!(!keys(&block).contains(&key), "{key}");
    }
    assert_eq!(value(&block, "Hamiltonian"), "7 Pauli terms");
    run.loaded_two_body = Some("double-factorized active-space tensor".into());
    assert_eq!(
        keys(&electrons(&run, "eV").unwrap())[0],
        "two-body integrals"
    );
}

#[test]
fn the_spin_state_is_read_from_the_particle_numbers() {
    for (particles, text) in [
        ([1, 1], "False (multiplicity 1)"),
        ([2, 1], "True (multiplicity 2)"),
        ([3, 1], "True (multiplicity 3)"),
        ([1, 3], "True (multiplicity 3)"),
    ] {
        let block = electrons(&molecule(particles, false), "eV").unwrap();
        assert_eq!(value(&block, "spin-polarized"), text);
    }
}

#[test]
fn a_crystal_states_its_cell_not_a_multiplicity() {
    let block = crystal_electrons(&CrystalElectrons {
        grid_spacing: 0.3,
        grid: grid([9, 9, 9], [0.5; 3]),
        kpoints: [2, 2, 2],
        kpoints_used: 3,
        charge: 0,
        spin_polarized: false,
        spinor: false,
        basis_functions: 2,
        electrons: 2.0,
    })
    .unwrap();
    assert_eq!(
        keys(&block),
        [
            "grid spacing",
            "grid points",
            "k-points",
            "charge",
            "spin-polarized",
            "spin-orbit (spinor)",
            "basis functions per cell",
            "electrons per cell"
        ]
    );
    assert!(value(&block, "grid points").starts_with("9 x 9 x 9"));
    assert_eq!(
        value(&block, "k-points"),
        "2x2x2 Monkhorst-Pack, 3 in the calculation"
    );
    assert_eq!(value(&block, "electrons per cell"), "2");
    assert_eq!(value(&block, "spin-polarized"), "False");
    assert_eq!(value(&block, "basis functions per cell"), "2");
}

// ---- [SCF SETUP] and the saved history

#[test]
fn the_scf_defaults_are_the_engines_and_what_the_user_set_overrides_them() {
    let block = scf_setup(None, "rhf", &ScfOverrides::default(), None).unwrap();
    assert_eq!(
        block,
        [
            ("scf_method", "restricted Hartree-Fock (closed shell)"),
            ("scf_max_iterations", "300"),
            (
                "scf_convergence_Hartree",
                "1e-09 (energy change and residual)"
            ),
            ("scf_acceleration", "DIIS"),
            ("scf_eigensolver", "direct"),
            ("scf_initial_guess", "hcore"),
            ("scf_history", "iterations of the lowest-energy start"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
    );
    let set = ScfOverrides {
        max_iterations: Some(12),
        tolerance: Some(1e-6),
        diis: Some(false),
        initial_guess: None,
    };
    let block = scf_setup(None, "uhf", &set, None).unwrap();
    assert!(
        block.iter().all(|(key, _)| key != "scf_symmetrization"),
        "a run that did not project writes no symmetrization line"
    );
    assert_eq!(value(&block, "scf_method"), "unrestricted Hartree-Fock");
    assert_eq!(value(&block, "scf_max_iterations"), "12");
    assert_eq!(
        value(&block, "scf_convergence_Hartree"),
        "1e-06 (energy change and residual)"
    );
    assert_eq!(value(&block, "scf_acceleration"), "none");
    // The line names the group the SCF recorded, with its order, and nothing else decides it.
    let projected = run_log::Symmetrization::Projected;
    let block = scf_setup(None, "rhf", &set, Some(projected("C2v, order 4"))).unwrap();
    assert_eq!(
        value(&block, "scf_symmetrization"),
        "density projected at every iteration onto the point group C2v, order 4"
    );
    let wedge = run_log::Symmetrization::Wedge("C2v, order 4 (10 of 40 points)");
    let block = scf_setup(Some("pbe"), "rks", &set, Some(wedge)).unwrap();
    assert_eq!(
        value(&block, "scf_symmetrization"),
        "no projection; grid sweeps on the wedge of the point group C2v, order 4 (10 of 40 points)"
    );
    let block = scf_setup(
        None,
        "rhf",
        &set,
        Some(projected("D*h, order 8 (its exact finite subgroup)")),
    )
    .unwrap();
    assert_eq!(
        value(&block, "scf_symmetrization"),
        "density projected at every iteration onto the point group D*h, order 8 (its exact \
         finite subgroup)"
    );
}

#[test]
fn a_functional_names_the_kohn_sham_method_and_an_unknown_method_is_refused() {
    let block = scf_setup(Some("pbe"), "rks", &ScfOverrides::default(), None).unwrap();
    assert_eq!(value(&block, "scf_method"), "Kohn-Sham DFT (pbe)");
    assert_eq!(
        value(
            &scf_setup(None, "ghf", &ScfOverrides::default(), None).unwrap(),
            "scf_method"
        ),
        "generalized (spinor) Hartree-Fock"
    );
    assert!(scf_setup(None, "rks", &ScfOverrides::default(), None).is_err());
}

#[test]
fn a_crystal_setup_is_the_options_its_scf_ran_with() {
    let block = crystal_scf_setup(&CrystalScf {
        functional: "lda".into(),
        max_iterations: 60,
        tolerance: 1e-7,
        density_tolerance: 1e-5,
        algorithm: "diis".into(),
        mixing: 0.1,
        history: 7,
        smearing: "fermi-dirac".into(),
        width_ha: 0.0036,
        eigensolver: "davidson".into(),
    });
    assert_eq!(
        block,
        [
            ("scf_method", "periodic Kohn-Sham DFT (lda), Bloch states"),
            ("scf_max_iterations", "60"),
            (
                "scf_convergence_Hartree",
                "1e-07 (free-energy change), density residual 1e-05"
            ),
            ("scf_mixing", "diis, mixing 0.1, history 7"),
            ("scf_smearing", "fermi-dirac, width 0.0036 Ha"),
            ("scf_eigensolver", "davidson"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
    );
}

#[test]
fn the_history_is_converted_to_the_log_unit() {
    let history = [
        ScfRecord {
            iteration: 1,
            energy_ha: -1.0,
            delta_ha: None,
            residual: 0.5,
            moment: None,
        },
        ScfRecord {
            iteration: 2,
            energy_ha: -1.5,
            delta_ha: Some(-0.5),
            residual: 1e-9,
            moment: Some(2.2),
        },
    ];
    let rows = scf_rows(&history, "eV").unwrap();
    assert_eq!(rows[0].delta, None);
    assert_eq!(rows[1].energy, -1.5 * HARTREE_TO_EV);
    assert_eq!(rows[1].delta, Some(-0.5 * HARTREE_TO_EV));
    assert_eq!((rows[1].residual, rows[1].moment), (1e-9, Some(2.2)));
    assert_eq!(scf_rows(&history, "Ha").unwrap()[1].energy, -1.5);
}

// ---- the DFT+U lines

fn shell(symbol: &str, l: &str, u: f64, j: f64, u_eff: f64) -> HubbardShell {
    HubbardShell {
        symbol: symbol.into(),
        l: l.into(),
        u_ha: u / HARTREE_TO_EV,
        j_ha: j / HARTREE_TO_EV,
        u_eff_ha: u_eff / HARTREE_TO_EV,
        source: None,
    }
}

#[test]
fn a_run_without_the_correction_writes_nothing() {
    assert!(run_log::hubbard(Some(1.0), None, "eV").unwrap().is_empty());
}

#[test]
fn the_energy_and_the_definition_are_written_in_the_result_unit() {
    let shells = [shell("Ni", "d", 6.0, 1.0, 5.0)];
    let block = run_log::hubbard(Some(0.25 / HARTREE_TO_EV), Some(&shells), "eV").unwrap();
    assert_eq!(keys(&block), ["hubbard_energy_eV", "hubbard_Ni_d"]);
    assert_eq!(
        value(&block, "hubbard_Ni_d"),
        "U 6.000000 eV, J 1.000000 eV, U_eff 5.000000 eV"
    );
    // A Python float's `str`: the shortest digits that read back.
    let energy: f64 = value(&block, "hubbard_energy_eV").parse().unwrap();
    assert_eq!(energy, 0.25 / HARTREE_TO_EV * HARTREE_TO_EV);
    let atomic = run_log::hubbard(Some(0.25), Some(&shells), "Ha").unwrap();
    assert_eq!(value(&atomic, "hubbard_energy_Ha"), "0.25");
    assert!(value(&atomic, "hubbard_Ni_d").starts_with("U 0.220496 Ha, "));
    assert!(
        !keys(&run_log::hubbard(None, Some(&shells), "eV").unwrap()).contains(&"hubbard_energy_eV")
    );
}

#[test]
fn u_eff_is_read_from_the_result_not_recomputed_and_its_source_is_named() {
    let mut measured = shell("Ni", "d", 6.0, 1.0, 4.5);
    measured.source = Some("user".into());
    let block = run_log::hubbard(Some(0.0), Some(&[measured]), "eV").unwrap();
    assert!(value(&block, "hubbard_Ni_d").ends_with("U_eff 4.500000 eV, source user"));
}

#[test]
fn an_element_with_several_atoms_is_written_once() {
    let shells = [
        shell("Ni", "d", 6.0, 1.0, 5.0),
        shell("Ni", "d", 6.0, 1.0, 5.0),
        shell("O", "p", 1.0, 0.0, 1.0),
    ];
    let block = run_log::hubbard(Some(1.0), Some(&shells), "eV").unwrap();
    assert_eq!(
        keys(&block),
        ["hubbard_energy_eV", "hubbard_Ni_d", "hubbard_O_p"]
    );
}

// ---- [ACTIVE SPACE]

#[test]
fn the_active_space_lists_every_orbital_and_warns_of_a_split_group() {
    let (fields, tables) = active_space("energy", &[0], &[1, 2], 4, &[], None, None, None, None);
    assert_eq!(
        fields,
        [
            ("method", "energy"),
            ("frozen_orbitals", "1"),
            ("active_orbitals", "2"),
            ("virtual_deleted", "1"),
            ("qubits", "4"),
        ]
        .map(|(k, v)| (k.into(), v.into()))
    );
    assert_eq!(tables.len(), 1);
    let (name, rows) = &tables[0];
    assert_eq!(name, "orbitals");
    assert_eq!(
        rows,
        &[
            ["index", "role"],
            ["0", "frozen"],
            ["1", "active"],
            ["2", "active"],
            ["3", "deleted"]
        ]
        .map(|r| r.map(String::from).to_vec())
    );
    // Natural-orbital diagnostics (RI-MP2 / MP2) include active electrons, correlation energy,
    // boundary occupations, and an occupation column in the orbital table.
    let occs = [2.0, 1.96, 0.04, 0.001];
    let (mp2_fields, mp2_tables) = active_space(
        "ri-mp2",
        &[0],
        &[1, 2],
        4,
        &[],
        None,
        None,
        Some([1, 1]),
        Some((-0.12345678, &occs)),
    );
    assert_eq!(value(&mp2_fields, "active_electrons"), "2 (1a, 1b)");
    assert_eq!(value(&mp2_fields, "mp2_correlation_Ha"), "-0.12345678");
    assert_eq!(
        value(&mp2_fields, "boundary_occupations"),
        "1.9600 .. 0.0400"
    );
    assert_eq!(mp2_tables[0].1[0], vec!["index", "role", "occupation"]);
    assert_eq!(mp2_tables[0].1[2], vec!["1", "active", "1.960000"]);
    // The point-group irreps of the active orbitals are one key, written only when given.
    let (fields, _) = active_space(
        "energy",
        &[0],
        &[1, 2],
        4,
        &[],
        Some("2 x A1 (subgroup C2v: E, C2, sigma_xz, sigma_yz)"),
        Some("not used (the active orbitals carry one irrep, so every element is allowed)"),
        None,
        None,
    );
    assert_eq!(
        value(&fields, "orbital_irreps"),
        "2 x A1 (subgroup C2v: E, C2, sigma_xz, sigma_yz)"
    );
    // What the build did about storing the two-body tensor per irrep is one key beside it, with the
    // reason when the tensor was not blocked.
    assert_eq!(
        value(&fields, "two_body_blocks"),
        "not used (the active orbitals carry one irrep, so every element is allowed)"
    );
    assert!(keys(&fields).ends_with(&["orbital_irreps", "two_body_blocks"]));
    let (fields, _) = active_space(
        "energy",
        &[0],
        &[1],
        3,
        &["p group".into()],
        None,
        None,
        None,
        None,
    );
    assert_eq!(
        value(&fields, "warning"),
        "the active space splits 1 exactly degenerate orbital group (p group); orbitals inside a \
         group are the eigensolver's choice here, so this energy depends on it and forces are \
         refused; keep each group whole"
    );
    let (fields, _) = active_space(
        "energy",
        &[],
        &[0],
        3,
        &["a".into(), "b".into()],
        None,
        None,
        None,
        None,
    );
    assert!(value(&fields, "warning")
        .starts_with("the active space splits 2 exactly degenerate orbital groups (a; b); "));
}

// ---- the lineage

#[test]
fn a_resumed_run_states_where_it_restarted_in_the_log_unit() {
    let (block, start) = resumed(
        &Resumed {
            path: "state.json".into(),
            operators: 2,
            parameters: 3,
            energy_ha: -1.0,
        },
        "eV",
    )
    .unwrap();
    assert_eq!(
        block,
        [
            ("resumed_from", "state.json"),
            ("restored_operators", "2"),
            ("restored_parameters", "3"),
            ("restored_energy_eV", "-27.2113862460"),
            ("resume_same_hamiltonian", "True"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
    );
    assert_eq!(start, -HARTREE_TO_EV);
}

fn labels() -> Vec<String> {
    (0..12).map(|i| format!("op{i}")).collect()
}

fn carried(count: usize) -> Transfer {
    Transfer {
        accepted: true,
        reason: "matched".into(),
        confidence: 0.9999,
        indices: Some((0..count).collect()),
    }
}

#[test]
fn a_kept_transfer_names_its_ansatz_confidence_and_relaxed_energy() {
    let block = transfer_start(&carried(1), Some(-1.0), &labels(), "eV").unwrap();
    assert_eq!(
        block,
        [
            ("start", "transferred ansatz (1 operator)"),
            ("transfer_confidence", "0.9999000000"),
            ("start_energy_eV", "-27.2113862460"),
            ("start_operators", "op0"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
    );
}

#[test]
fn a_long_transferred_ansatz_is_capped() {
    let block = transfer_start(&carried(11), Some(-1.0), &labels(), "eV").unwrap();
    assert_eq!(value(&block, "start"), "transferred ansatz (11 operators)");
    assert_eq!(
        value(&block, "start_operators"),
        "op0 op1 op2 op3 op4 op5 op6 op7 (+3 more)"
    );
    let unrelaxed = transfer_start(&carried(2), None, &labels(), "eV").unwrap();
    assert_eq!(
        keys(&unrelaxed),
        ["start", "transfer_confidence", "start_operators"]
    );
}

#[test]
fn a_transfer_that_did_not_survive_starts_empty_with_the_reason() {
    let mut rejected = carried(2);
    rejected.accepted = false;
    rejected.reason = "the carried state did not improve\nthe  reference objective".into();
    assert_eq!(
        transfer_start(&rejected, Some(-1.0), &labels(), "eV").unwrap(),
        [
            (
                "start",
                "empty (the carried state did not improve the reference objective)"
            ),
            ("transfer_confidence", "0.9999000000"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
    );
    let first = Transfer {
        accepted: false,
        reason: "no previous molecular ansatz".into(),
        confidence: 0.0,
        indices: None,
    };
    assert_eq!(
        transfer_start(&first, None, &labels(), "eV").unwrap(),
        [(
            "start".to_string(),
            "empty (no previous molecular ansatz)".to_string()
        )]
    );
}

// ---- the search controls and summary

fn search() -> SearchSetup {
    SearchSetup {
        max_steps: 40,
        max_length: 6,
        move_weights: [1.0, 0.2, 3.0],
        temperatures_ha: [0.1 / HARTREE_TO_EV, 0.001 / HARTREE_TO_EV],
        schedule: "geometric".into(),
        length_penalty_ha: 0.5 / HARTREE_TO_EV,
        proposal: "gradient".into(),
        proposal_temperature: 0.1,
        position_temperature: 0.5,
        proposal_model: None,
        warm_start: true,
        replace_start: "zero".into(),
        screen_insertions: 0,
        record_directory: None,
        seed: 7,
        replicas: 1,
        replica_spacing: 2.0,
        transfer: None,
        transfer_annealing: None,
    }
}

#[test]
fn the_search_controls_are_written_in_the_log_unit() {
    assert_eq!(
        search_setup(&search(), "eV").unwrap(),
        [
            ("max_steps", "40"),
            ("max_length", "6"),
            ("move_weights", "insert 1, delete 0.2, replace 3"),
            ("temperature_initial_eV", "0.1"),
            ("temperature_final_eV", "0.001"),
            ("temperature_schedule", "geometric"),
            ("length_penalty_eV", "0.5"),
            ("proposal", "gradient"),
            ("proposal_temperature", "0.1"),
            ("position_temperature", "0.5"),
            ("warm_start", "True"),
            ("replace_start", "zero"),
            ("screen_insertions", "0"),
            ("seed", "7"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
    );
    let atomic = search_setup(&search(), "Ha").unwrap();
    assert_eq!(value(&atomic, "temperature_initial_Ha"), "0.003674932218");
    assert_eq!(value(&atomic, "temperature_final_Ha"), "3.674932218e-05");
    assert_eq!(value(&atomic, "length_penalty_Ha"), "0.01837466109");
}

#[test]
fn the_learned_record_replica_and_transfer_lines_are_written_only_when_asked() {
    let mut asked = search();
    asked.seed = u64::MAX;
    asked.replicas = 4;
    asked.replica_spacing = 1.5;
    asked.record_directory = Some("store".into());
    asked.transfer = Some((0.9, Some(3)));
    asked.proposal_model = Some(ProposalModel {
        ready: true,
        reason: None,
        update: Some("none (model is not ready)".into()),
    });
    let block = search_setup(&asked, "eV").unwrap();
    assert_eq!(
        keys(&block)[10..],
        [
            "proposal_model",
            "proposal_model_update",
            "warm_start",
            "replace_start",
            "screen_insertions",
            "record_directory",
            "seed",
            "replicas",
            "replica_spacing",
            "transfer_threshold",
            "transfer_steps"
        ]
    );
    assert_eq!(value(&block, "proposal_model"), "ready (None)");
    assert_eq!(value(&block, "seed"), "18446744073709551615");
    assert_eq!(value(&block, "replica_spacing"), "1.5");
    assert_eq!(value(&block, "transfer_threshold"), "0.9");
    assert_eq!(value(&block, "transfer_steps"), "3");
    asked.transfer = Some((0.9, None));
    asked.proposal_model.as_mut().unwrap().ready = false;
    asked.proposal_model.as_mut().unwrap().reason = Some("none".into());
    let block = search_setup(&asked, "eV").unwrap();
    assert!(!keys(&block).contains(&"transfer_steps"));
    assert_eq!(value(&block, "proposal_model"), "not used (none)");
    asked.schedule = "logarithmic".into();
    assert_eq!(
        value(&search_setup(&asked, "eV").unwrap(), "temperature_schedule"),
        "logarithmic"
    );
}

#[test]
fn the_transfer_curve_is_written_only_when_it_is_set_and_apart_from_the_main_one() {
    let mut asked = search();
    asked.transfer = Some((0.9, Some(5)));
    let main = search_setup(&asked, "eV").unwrap();
    assert!(keys(&main)
        .iter()
        .all(|key| !key.starts_with("transfer_temperature")));
    asked.transfer_annealing = Some((
        [0.004 / HARTREE_TO_EV, 0.001 / HARTREE_TO_EV],
        "logarithmic".into(),
    ));
    let block = search_setup(&asked, "eV").unwrap();
    assert_eq!(
        keys(&block)[keys(&block).len() - 3..],
        [
            "transfer_temperature_initial_eV",
            "transfer_temperature_final_eV",
            "transfer_temperature_schedule"
        ]
    );
    assert_eq!(value(&block, "transfer_temperature_initial_eV"), "0.004");
    assert_eq!(value(&block, "transfer_temperature_final_eV"), "0.001");
    assert_eq!(
        value(&block, "transfer_temperature_schedule"),
        "logarithmic"
    );
    // The main curve keeps its own three lines.
    assert_eq!(value(&block, "temperature_schedule"), "geometric");
    assert_eq!(value(&block, "temperature_initial_eV"), "0.1");
}

#[test]
fn the_summary_lines_are_the_chains_outcome() {
    let mut summary = SearchSummary {
        final_energy: -1.5,
        acceptance: vec![
            ("insert".into(), 2, 5),
            ("delete".into(), 0, 3),
            ("replace".into(), 1, 2),
        ],
        architectures: 9,
        replica_swaps: None,
        architecture_changed: None,
    };
    assert_eq!(
        search_summary(&summary, "eV"),
        [
            ("final_energy_eV", "-1.5000000000"),
            ("acceptance_by_move", "insert 2/5, delete 0/3, replace 1/2"),
            ("num_architectures", "9"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
    );
    summary.replica_swaps = Some((7, 40));
    assert_eq!(
        value(&search_summary(&summary, "eV"), "replica_swaps"),
        "7/40"
    );
    // The branch fact follows the architectures and is written only for a transfer run.
    for changed in [false, true] {
        summary.architecture_changed = Some(changed);
        let block = search_summary(&summary, "eV");
        assert_eq!(
            value(&block, "architecture_changed"),
            if changed { "True" } else { "False" }
        );
        let names = keys(&block);
        assert_eq!(
            names.iter().position(|k| *k == "architecture_changed"),
            names
                .iter()
                .position(|k| *k == "num_architectures")
                .map(|i| i + 1)
        );
    }
}

// ---- the backend and the driver lines of [OPTIMIZATION SETUP]

#[test]
fn the_state_vector_backend_names_what_holds_the_state() {
    let four = || Ok(4);
    assert_eq!(
        backend_text(0, false, StateSector::Number, 4, "Ha", four).unwrap(),
        "particle-number sector, 4 states of 2^4"
    );
    assert_eq!(
        backend_text(0, true, StateSector::Register, 4, "Ha", || Ok(16)).unwrap(),
        "sparse full register, 16 amplitudes of 2^4"
    );
    let tapered = StateSector::Symmetry {
        number: 4,
        cut: None,
    };
    assert_eq!(
        backend_text(0, false, tapered, 4, "Ha", || Ok(2)).unwrap(),
        "symmetry sector, 2 states of 2^4 (the number sector has 4)"
    );
    // An untapered sector owns the cut of its own Z2 search, written in the log's unit like the
    // tapering line's.
    let untapered = StateSector::Symmetry {
        number: 4,
        cut: Some(NoiseCut {
            cut_ha: 1e-8,
            terms: 5,
            norm_ha: 2.5e-9,
        }),
    };
    assert_eq!(
        backend_text(0, false, untapered, 4, "eV", || Ok(2)).unwrap(),
        "symmetry sector, 2 states of 2^4 (the number sector has 4); symmetry search ignores \
         Hamiltonian terms below 2.721e-07 eV; dropped terms: 5 symmetry-breaking Hamiltonian \
         term(s), 1-norm 6.803e-08 eV"
    );
    // A measured run holds no state vector, and its size is never asked for.
    let text = backend_text(100, false, StateSector::Number, 4, "Ha", || {
        panic!("no state vector")
    })
    .unwrap();
    assert!(text.starts_with("none (shots > 0"));
}

fn setup(growth: Growth) -> OptimizerSetup {
    OptimizerSetup {
        pool: "fermionic".into(),
        pool_size: 4,
        pool_pruning: None,
        precision: "float64".into(),
        tolerance: Some(1e-6),
        circuit_execution: false,
        growth,
        backend: "full register, 16 amplitudes of 2^4".into(),
        device: Some("AER_simulator".into()),
        provider: None,
        shots: 0,
    }
}

const ADAPT: Growth = Growth::Adapt {
    reoptimize_all: true,
    tetris: false,
    prune: false,
};

#[test]
fn an_adapt_setup_writes_its_growth_and_device_lines() {
    assert_eq!(
        optimizer_setup(&setup(ADAPT), "eV").unwrap(),
        [
            ("pool", "fermionic"),
            ("pool_class", "fermionic excitations"),
            ("pool_size", "4"),
            ("reoptimize_all_parameters", "True"),
            ("growth", "single (largest gradient)"),
            ("pruning", "off"),
            (
                "state_vector_backend",
                "full register, 16 amplitudes of 2^4"
            ),
            ("device", "AER_simulator"),
            ("backend_provider", "none"),
            ("circuit_execution", "False"),
            ("shots", "0 (exact expectation values)"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string()))
    );
    let mut measured = setup(Growth::Adapt {
        reoptimize_all: false,
        tetris: true,
        prune: true,
    });
    measured.precision = "float32".into();
    measured.provider = Some("qiskit".into());
    measured.shots = 100;
    measured.device = None;
    let block = optimizer_setup(&measured, "eV").unwrap();
    assert_eq!(value(&block, "optimizer_tolerance"), "1e-06 Ha");
    assert_eq!(value(&block, "reoptimize_all_parameters"), "False");
    assert_eq!(
        value(&block, "growth"),
        "tetris (disjoint-support operators per step)"
    );
    assert_eq!(value(&block, "pruning"), "on");
    assert_eq!(value(&block, "backend_provider"), "qiskit");
    assert_eq!(value(&block, "device"), "None");
    assert_eq!(value(&block, "shots"), "100 (sampled expectation values)");
    // A circuit run has no float32 state vector whose tolerance the line would qualify.
    measured.circuit_execution = true;
    assert!(!keys(&optimizer_setup(&measured, "eV").unwrap()).contains(&"optimizer_tolerance"));

    // The point group's pruning of the pool: no record, no line; a count and the generators that
    // did it; or why nothing was dropped. The line follows `pool_size`.
    assert!(!keys(&block).contains(&"pool_point_group"));
    measured.pool_pruning = Some(mandacaru_quantum::symmetries::PoolPruning::Pruned {
        built: 30,
        dropped: 12,
        generators: vec!["sigma_xz".into(), "sigma_yz".into()],
    });
    let block = optimizer_setup(&measured, "eV").unwrap();
    assert_eq!(
        value(&block, "pool_point_group"),
        "12 of 30 operators dropped: they change a character of the point-group generator(s) \
         sigma_xz, sigma_yz"
    );
    let order = keys(&block);
    let size = order.iter().position(|k| *k == "pool_size").unwrap();
    assert_eq!(order[size + 1], "pool_point_group");
    measured.pool_pruning = Some(mandacaru_quantum::symmetries::PoolPruning::Skipped(
        "source orbital(s) 2 have no irrep signature".into(),
    ));
    assert_eq!(
        value(
            &optimizer_setup(&measured, "eV").unwrap(),
            "pool_point_group"
        ),
        "none dropped: source orbital(s) 2 have no irrep signature"
    );
}

#[test]
fn a_search_setup_replaces_the_growth_lines_and_an_unknown_pool_is_refused() {
    let block = optimizer_setup(&setup(Growth::Search(Box::new(search()))), "eV").unwrap();
    let order = keys(&block);
    for growth in ["reoptimize_all_parameters", "growth", "pruning"] {
        assert!(!order.contains(&growth));
    }
    assert_eq!(order[3], "max_steps");
    assert_eq!(order[order.len() - 5], "state_vector_backend");
    let mut unknown = setup(ADAPT);
    unknown.pool = "no-such-pool".into();
    assert!(optimizer_setup(&unknown, "eV").is_err());
}

// ---- P6 Slice 2: symmetry flags/fields, hubbard_response, renderers and parse_output

fn log_map_get<'a>(map: &'a LogMap, key: &str) -> &'a LogValue {
    map.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v)
        .unwrap_or_else(|| panic!("missing key {key:?} in {map:?}"))
}

#[test]
fn symmetry_flags_decide_magnetic_spin_orbit_and_time_reversal() {
    let base = SymmetryLogInput {
        lattice_rows: [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]],
        positions_bohr: &[[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]],
        numbers: &[1, 1],
        pbc: [false, false, false],
        method: "rhf",
        spins: 1,
        num_particles: Some([1, 1]),
        magnetization: Some(0.0),
        moments: None,
        has_noncollinear: false,
        unrestricted: false,
        spin_orbit: false,
        kmesh: None,
        flipped_operations: 0,
    };
    let closed = symmetry_flags(&base);
    assert_eq!(
        closed,
        SymmetryFlags {
            magnetic: false,
            spin_orbit: false,
            time_reversal: true,
        }
    );

    let mut ghf_mag = base.clone();
    ghf_mag.method = "GHF";
    ghf_mag.magnetization = Some(1.0);
    let flags = symmetry_flags(&ghf_mag);
    assert!(flags.magnetic);
    assert!(flags.spin_orbit);
    assert!(!flags.time_reversal);

    let mut noncol = base.clone();
    let vecs = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
    noncol.moments = Some(&vecs);
    noncol.has_noncollinear = true;
    let flags = symmetry_flags(&noncol);
    assert!(flags.magnetic);
    assert!(flags.spin_orbit);
    assert!(!flags.time_reversal);

    let ctx = mandacaru_math::Context::new(Some(1), 1024 * 1024 * 1024).unwrap();
    let mol_fields = symmetry_fields(&ctx, &base).unwrap();
    assert!(!mol_fields.is_empty());
    assert!(keys(&mol_fields).contains(&"point_group"));
}

/// The `kmesh_symmetry` line comes from what the setup did (the points it lists against the whole
/// mesh), never from the request: a `symmetry=True` run that kept no operation says so.
#[test]
fn the_kmesh_line_reports_what_the_setup_did() {
    use mandacaru_periodic::setup::kmesh::KMeshReport;
    let a = 10.26;
    let lattice_rows = [
        [0., 0.5 * a, 0.5 * a],
        [0.5 * a, 0., 0.5 * a],
        [0.5 * a, 0.5 * a, 0.],
    ];
    let positions = [[0.; 3], [0.25 * a, 0.25 * a, 0.25 * a]];
    let ctx = mandacaru_math::Context::new(Some(1), 64 << 20).unwrap();
    let moments = [[0., 0., 1.], [0., 0., -1.]];
    let fields_with = |kmesh: Option<KMeshReport>,
                       spin_orbit: bool,
                       moments: Option<&[[f64; 3]]>,
                       flipped_operations: usize| {
        let input = SymmetryLogInput {
            lattice_rows,
            positions_bohr: &positions,
            numbers: &[14, 14],
            pbc: [true; 3],
            method: "dft",
            spins: 1,
            num_particles: None,
            magnetization: None,
            moments,
            has_noncollinear: false,
            unrestricted: false,
            spin_orbit,
            kmesh,
            flipped_operations,
        };
        symmetry_fields(&ctx, &input).unwrap()
    };
    let with = |kmesh: Option<KMeshReport>, spin_orbit: bool, moments: Option<&[[f64; 3]]>| {
        value(
            &fields_with(kmesh, spin_orbit, moments, 0),
            "kmesh_symmetry",
        )
        .to_string()
    };
    let line = |kmesh: Option<KMeshReport>| with(kmesh, false, None);
    let report_with = |listed, mesh, time_reversal_listed, kept_operations, time_reversal| {
        Some(KMeshReport {
            listed,
            mesh,
            time_reversal_listed,
            kept_operations,
            time_reversal,
            spin_flip_declined: None,
        })
    };
    let report = |listed, mesh, time_reversal_listed, kept_operations| {
        report_with(listed, mesh, time_reversal_listed, kept_operations, true)
    };
    // A hybrid on explicit points, or a mesh the operations do not reduce: nothing was reduced.
    // The listed count and the mesh belong to `[ELECTRONS]`; this line says how the mesh got there.
    assert_eq!(
        line(report(4, None, None, None)),
        "explicit k points, no mesh to reduce (no operation kept)"
    );
    assert_eq!(
        line(report(8, Some([2, 2, 2]), Some(8), None)),
        "whole mesh (no operation kept)"
    );
    assert_eq!(
        line(report(8, Some([2, 2, 2]), Some(8), Some(48))),
        "whole mesh (48 kept operations)"
    );
    // Time reversal alone reduced the mesh; the kept operations (if any) reduced nothing more.
    assert_eq!(
        line(report(32, Some([4, 4, 4]), Some(32), None)),
        "reduced by time reversal alone (no operation kept)"
    );
    assert_eq!(
        line(report(32, Some([4, 4, 4]), Some(32), Some(2))),
        "reduced by time reversal alone (2 kept operations, none reducing it further)"
    );
    // The operations reduced it beyond time reversal.
    assert_eq!(
        line(report(8, Some([4, 4, 4]), Some(32), Some(48))),
        "reduced by crystal symmetry (48 kept operations; time reversal alone would list 32 \
         points)"
    );
    assert_eq!(line(None), "not recorded (the crystal carries no setup)");
    // A setup that does not halve the mesh by time reversal (a magnetic crystal, a spinor crystal
    // with two spin channels): a count equal to the time-reversal one is not credited to it.
    assert_eq!(
        with(
            report_with(32, Some([4, 4, 4]), Some(32), Some(8), false),
            true,
            Some(&moments)
        ),
        "reduced by the magnetic group (8 kept operations)"
    );
    // The flag is the setup's, not the request's: a collinear magnetic crystal (no spin-orbit
    // coupling, so the run keeps time reversal) whose setup did not halve the mesh is credited to
    // its operations, and a request that reads as magnetic spin-orbit (no run time reversal) on a
    // mesh the setup did halve is credited to time reversal.
    assert_eq!(
        with(
            report_with(8, Some([4, 4, 4]), Some(32), Some(16), false),
            false,
            Some(&moments)
        ),
        "reduced by the magnetic group (16 kept operations)"
    );
    assert_eq!(
        with(
            report_with(32, Some([4, 4, 4]), Some(32), None, true),
            true,
            Some(&moments)
        ),
        "reduced by time reversal alone (no operation kept)"
    );
    // Without time reversal a list below the whole mesh needs a kept operation: none is a defect,
    // not "reduced by the magnetic group".
    assert_eq!(
        line(report_with(8, Some([4, 4, 4]), Some(32), None, false)),
        "unexplained reduction (no operation kept; the setup halves nothing by time reversal \
         here, yet the mesh is not whole)"
    );
    // Without operations a mesh is whole or halved: any other list is a defect, named as such.
    assert_eq!(
        line(report(20, Some([4, 4, 4]), Some(32), None)),
        "unexplained reduction (no operation kept; the list is neither the whole mesh nor what \
         time reversal alone leaves)"
    );
    // The operations that exchange the two spin channels of a collinear magnet: said when the
    // crystal averages with them (its own count), and when the setup declined them, with the
    // reason.
    let with_flips = |declined: Option<&'static str>, flipped: usize| {
        let mut kmesh = report_with(8, Some([4, 4, 4]), Some(32), Some(96), true).unwrap();
        kmesh.spin_flip_declined = declined;
        value(
            &fields_with(Some(kmesh), false, Some(&moments), flipped),
            "kmesh_symmetry",
        )
        .to_string()
    };
    assert_eq!(
        with_flips(None, 48),
        "reduced by crystal symmetry (96 kept operations; time reversal alone would list 32 \
         points); 48 of the kept operations exchange the spin channels"
    );
    assert_eq!(
        with_flips(None, 0),
        "reduced by crystal symmetry (96 kept operations; time reversal alone would list 32 \
         points)"
    );
    assert_eq!(
        with_flips(Some("the occupations are not exchanged"), 0),
        "reduced by crystal symmetry (96 kept operations; time reversal alone would list 32 \
         points); the operations that exchange the spin channels are not used (the occupations \
         are not exchanged)"
    );
    // A crystal loaded from a snapshot has no setup record, but it averages with the same
    // operations, and the block names that group: the exchanging operations are in the count of
    // the magnetic group, and the line says so.
    let loaded = fields_with(None, false, Some(&moments), 48);
    assert_eq!(
        value(&loaded, "kmesh_symmetry"),
        "not recorded (the crystal carries no setup); 48 of the kept operations exchange the \
         spin channels"
    );
    let operations = |fields: &Fields| value(fields, "magnetic_operations").to_string();
    assert!(
        operations(&loaded).contains("exchanging the spin channels"),
        "{}",
        operations(&loaded)
    );
    let moment_preserving = fields_with(None, false, Some(&moments), 0);
    assert!(
        !operations(&moment_preserving).contains("exchanging"),
        "{}",
        operations(&moment_preserving)
    );
    // One owner of the count: a crystal that averages with fewer exchanging operations than the
    // detection holds (the real-space grid dropped some) prints its own number in every line.
    let fewer = fields_with(None, false, Some(&moments), 3);
    assert!(
        value(&fewer, "kmesh_symmetry").contains("; 3 of the kept operations exchange"),
        "{}",
        value(&fewer, "kmesh_symmetry")
    );
    assert!(
        operations(&fewer).contains("(3 exchanging the spin channels)"),
        "{}",
        operations(&fewer)
    );
    assert!(
        value(&fewer, "magnetic_symmetry_discussion")
            .contains("3 of them only after the exchange of the two spin channels"),
        "{}",
        value(&fewer, "magnetic_symmetry_discussion")
    );
}

#[test]
fn hubbard_response_formats_scaled_diagonals_and_optional_fields() {
    let input = HubbardResponseLog {
        shells: 2,
        channels: 2,
        self_consistent: true,
        unit: "eV",
        energy_scale: HARTREE_TO_EV,
        alphas_ha: &[0.05 / HARTREE_TO_EV, -0.05 / HARTREE_TO_EV],
        u_charge_diag_ha: &[4.25 / HARTREE_TO_EV, 3.75 / HARTREE_TO_EV],
        nonlinearity: Some(0.0125),
        asymmetry: 1.5e-4,
        condition: 12.34,
        floor: 2.0e-6,
        j_response_ha: Some(&[0.5 / HARTREE_TO_EV, 0.4 / HARTREE_TO_EV]),
    };
    let fields = hubbard_response(&input);
    assert_eq!(value(&fields, "shells"), "2");
    assert_eq!(value(&fields, "channels"), "2");
    assert_eq!(value(&fields, "self_consistent"), "True");
    assert_eq!(value(&fields, "alphas_eV"), "0.050000, -0.050000");
    assert_eq!(value(&fields, "u_charge_diag_eV"), "4.250000, 3.750000");
    assert_eq!(value(&fields, "nonlinearity"), "0.0125");
    assert_eq!(value(&fields, "asymmetry"), "1.500e-04");
    assert_eq!(value(&fields, "condition"), "1.234e+01");
    assert_eq!(value(&fields, "floor"), "2.000e-06");
    assert_eq!(value(&fields, "j_response_eV"), "0.500000, 0.400000");

    let mut without_opt = input.clone();
    without_opt.nonlinearity = None;
    without_opt.j_response_ha = None;
    let fields2 = hubbard_response(&without_opt);
    assert!(!keys(&fields2).contains(&"nonlinearity"));
    assert!(!keys(&fields2).contains(&"j_response_eV"));
}

#[test]
fn pbc_magmom_and_signed_zero_helpers_match_protocol() {
    assert_eq!(pbc_text(None), "(not provided)");
    assert_eq!(
        pbc_text(Some(&[false, false, false])),
        "a=False b=False c=False (non-periodic)"
    );
    assert_eq!(
        pbc_text(Some(&[true])),
        "a=True b=True c=True (3-D, periodic along a, b, c)"
    );
    assert_eq!(
        pbc_text(Some(&[true, false, true])),
        "a=True b=False c=True (2-D, periodic along a, c)"
    );
    assert_eq!(magmom_text(None), "(not provided)");
    assert_eq!(
        magmom_text(Some(&Magmoms::Collinear(vec![0.0, -0.25, 1.0]))),
        "[0.0, -0.25, 1.0]"
    );
    assert_eq!(
        magmom_text(Some(&Magmoms::Vectors(vec![[0.0, 0.0, 1.0]]))),
        "[[0.0, 0.0, 1.0]]"
    );
    assert_eq!(signed_zero("  -0.0000000000"), "  +0.0000000000");
    assert_eq!(signed_zero("  -0.0000000001"), "  -0.0000000001");
}

#[test]
fn render_and_parse_output_round_trip_full_multi_block_log() {
    let mut lines = Vec::new();
    let syms = vec!["H".to_string(), "H".to_string()];
    let pos = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]];
    let cell = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]];
    let mag = Magmoms::Collinear(vec![0.0, 0.0]);
    lines.extend(
        render_system(&SystemBlock {
            step: 1,
            title: "Mandacaru run",
            units: "Angstrom",
            symbols: Some(&syms),
            positions: Some(&pos),
            cell: Some(cell),
            pbc: Some(&[false, false, false]),
            magmoms: Some(&mag),
            extra: &[],
        })
        .unwrap(),
    );

    let basis_fields = vec![("name".into(), "NAO".into())];
    let basis_tables = vec![(
        "orbitals".to_string(),
        vec![
            vec!["index".into(), "atom".into(), "energy".into()],
            vec!["0".into(), "H".into(), "-0.50".into()],
        ],
    )];
    lines.extend(render_fields_and_tables(
        "BASIS",
        &basis_fields,
        &basis_tables,
    ));

    let elec_fields = vec![("qubits".into(), "4".into())];
    lines.extend(render_electrons_block(&elec_fields, Some(4), true));

    let (setup_lines, grad_th, de_th) = render_optimizer_setup(&OptimizerSetupBlock {
        optimizer_method: "BFGS",
        reference_energy: -30.0,
        energy_unit: "eV",
        has_convergence: true,
        convergence_gradient: Some(1e-3),
        convergence_energy_ev: Some(1e-4),
        max_iterations: Some(5),
        extra: &[],
        gradient_method: Some("analytic"),
        gradient_formula: None,
        gradient_units: Some("Ha/rad"),
        lineage: &[],
    })
    .unwrap();
    lines.extend(setup_lines);

    lines.extend(render_iteration_heading("eV", false, false, grad_th, de_th));
    lines.extend(
        render_iteration_row(&IterationRowInput {
            iteration: 1,
            clock_time: "12:00:00",
            energy: -30.5,
            previous_energy: Some(-30.0),
            selected_gradient_ha: 5e-4,
            grad_threshold: grad_th,
            de_threshold: de_th,
            energy_unit: "eV",
            has_expr: false,
            has_sigma: false,
            expressivity: None,
            energy_error: None,
            optimizer_steps: Some(4),
            cnot_count: Some(6),
            depth: Some(10),
            num_1q_gates: Some(12),
            operator_label: "custom op with spaces",
            detailed: true,
            fallback_pool_index: 0,
            log_pool: false,
            pool_entries: &[],
            selected_index: 0,
        })
        .unwrap(),
    );

    let (scf_head, scf_widths) = render_scf_heading("eV", true, "free_energy", false);
    lines.extend(scf_head);
    lines.extend(render_scf_row(
        &scf_widths,
        1,
        None,
        -30.0,
        None,
        1e-2,
        Some(0.0),
    ));
    lines.extend(render_scf_row(
        &scf_widths,
        2,
        None,
        -30.5,
        Some(-0.5),
        1e-7,
        Some(0.5),
    ));
    lines.push(String::new());

    lines.extend(render_summary(&SummaryBlock {
        converged: Some(true),
        optimal_energy: -30.5,
        num_operators: Some(1),
        energy_unit: "eV",
        correlation_energy: Some(-0.5),
        num_parameters: Some(1),
        final_max_gradient: Some(5e-4),
        grad_threshold: grad_th,
        expressivity: None,
        num_evaluations: Some(10),
        optimizer_steps: Some(4),
        cnot_count: Some(6),
        circuit_depth: Some(10),
        one_qubit_gates: Some(12),
        total_gates: Some(18),
        extra: &[],
        energy_error: None,
        energy_error_reason: None,
    }));

    lines.extend(
        render_forces(&ForcesBlock {
            symbols: &syms,
            forces: &[[0.0, 0.0, 0.1], [0.0, 0.0, -0.1]],
            hellmann_feynman: None,
            pulay: None,
            unprojected: None,
            units: "eV/Angstrom",
            extra: &[],
            step: Some(1),
            convention: None,
        })
        .unwrap(),
    );

    lines.extend(render_performance(
        &[("scf".into(), 0.1234), ("solve".into(), 0.2345)],
        &[
            ("Fock build".into(), 0.0456),
            ("exchange-correlation".into(), 0.0123),
        ],
        Some(0.5),
        &[
            ("cpu_count".into(), PerfValue::Text("8".into())),
            ("workers_peak".into(), PerfValue::Text("3".into())),
        ],
        Some(1),
        &[("solver_wall_time_s".into(), PerfValue::Float(0.2345))],
    ));

    let opt_history = vec![
        OptStep {
            energy: -30.0,
            max_force: 0.2,
            net_force: 0.0,
            wall_time_s: Some(0.5),
            com: Some(vec![0.0, 0.0, 0.37]),
        },
        OptStep {
            energy: -30.5,
            max_force: 0.01,
            net_force: 0.0,
            wall_time_s: Some(0.5),
            com: Some(vec![0.0, 0.0, 0.37]),
        },
    ];
    lines.extend(
        render_optimization_summary(&OptSummaryBlock {
            history: &opt_history,
            symbols: Some(&syms),
            positions: Some(&pos),
            cell: Some([[5.43, 0.0, 0.0], [0.0, 5.43, 0.0], [0.0, 0.0, 5.43]]),
            units: "Angstrom",
            energy_unit: "eV",
            fmax: Some(0.05),
            converged: None,
            status: None,
            extra: &[],
        })
        .unwrap(),
    );

    let text = lines.join("\n");
    let parsed = parse_output_str(&text).unwrap();

    // Check [SYSTEM]
    let LogValue::Map(sys) = log_map_get(&parsed, "system") else {
        panic!("expected system map");
    };
    assert_eq!(log_map_get(sys, "step"), &LogValue::Str("1".into()));
    let LogValue::List(geom) = log_map_get(sys, "geometry") else {
        panic!("expected geometry list");
    };
    assert_eq!(geom.len(), 2);

    // Check [ITERATIONS]
    let LogValue::List(iters) = log_map_get(&parsed, "iterations") else {
        panic!("expected iterations list");
    };
    assert_eq!(iters.len(), 1);
    let LogValue::Map(row0) = &iters[0] else {
        panic!("expected iteration map");
    };
    assert_eq!(
        log_map_get(row0, "selected_operator"),
        &LogValue::Str("custom op with spaces".into())
    );
    assert_eq!(log_map_get(row0, "gradient_met"), &LogValue::Bool(true));
    assert_eq!(log_map_get(row0, "energy_met"), &LogValue::Bool(false));

    // Check [SCF ITERATIONS]
    let LogValue::List(scf) = log_map_get(&parsed, "scf_iterations") else {
        panic!("expected scf_iterations");
    };
    assert_eq!(scf.len(), 2);

    // Check [VARIATIONAL QUANTUM SUMMARY]
    let LogValue::Map(sum) = log_map_get(&parsed, "summary") else {
        panic!("expected summary map");
    };
    assert_eq!(log_map_get(sum, "gradient_met"), &LogValue::Bool(true));

    // Check [FORCES]
    let LogValue::Map(forces) = log_map_get(&parsed, "forces") else {
        panic!("expected forces map");
    };
    assert_eq!(log_map_get(forces, "step"), &LogValue::Int(1));

    // Check [PERFORMANCE]
    let LogValue::Map(perf) = log_map_get(&parsed, "performance") else {
        panic!("expected performance map");
    };
    assert_eq!(log_map_get(perf, "cpu_count"), &LogValue::Int(8));
    assert_eq!(log_map_get(perf, "workers_peak"), &LogValue::Int(3));
    // The native phases are a table of their own: they neither join the stages nor their sum.
    let LogValue::Map(stages) = log_map_get(perf, "stages_s") else {
        panic!("expected the stages map");
    };
    assert_eq!(stages.len(), 2);
    let LogValue::Map(native) = log_map_get(perf, "native_stages_s") else {
        panic!("expected the native stages map");
    };
    assert_eq!(log_map_get(native, "Fock build"), &LogValue::Float(0.0456));
    assert_eq!(
        log_map_get(native, "exchange-correlation"),
        &LogValue::Float(0.0123)
    );
    assert_eq!(log_map_get(perf, "total_s"), &LogValue::Float(0.3579));

    // Check [GEOMETRY OPTIMIZATION SUMMARY] and [RELAXATION COMPLETE]
    let LogValue::Map(opt) = log_map_get(&parsed, "optimization") else {
        panic!("expected optimization map");
    };
    assert_eq!(log_map_get(opt, "geometry_steps"), &LogValue::Int(2));
    let LogValue::Map(comp) = log_map_get(&parsed, "completion") else {
        panic!("expected completion map");
    };
    let LogValue::Str(status) = log_map_get(comp, "status") else {
        panic!("expected status string");
    };
    assert!(status.starts_with("converged after 2 geometry steps"));
    // The completion block reports the whole relaxation, not only its verdict.
    assert_eq!(log_map_get(comp, "converged"), &LogValue::Bool(true));
    assert_eq!(log_map_get(comp, "geometry_steps"), &LogValue::Int(2));
    for key in [
        "final_energy_eV",
        "energy_change_eV",
        "final_max_force",
        "final_net_force",
    ] {
        assert!(
            matches!(log_map_get(comp, key), LogValue::Float(_)),
            "[RELAXATION COMPLETE] must report {key}"
        );
    }
    // [FORCES] no longer carries a sign convention line.
    assert!(!forces.iter().any(|(k, _)| k == "convention"));
}

// ---- the [MARKOV CHAIN] table of the searches

/// A row of the widest values a chain writes in practice: a five-digit step, a large molecule's
/// energies, the most negative `ln(a)` of a cold chain and a two-digit position.
fn widest_chain_row() -> ChainStepInput<'static> {
    ChainStepInput {
        step: 12345,
        clock_time: "02:15:03",
        length: 19,
        energy: -2045.139653,
        delta_energy: 0.360147,
        current_energy: -2045.499800,
        log_acceptance: -155.899,
        accepted: false,
        energy_unit: "eV",
        action: "replace@19",
    }
}

#[test]
fn a_markov_chain_row_fits_one_hundred_columns() {
    let heading = render_chain_heading("eV");
    let row = render_chain_row(&widest_chain_row());
    assert_eq!(heading[0], "[MARKOV CHAIN]");
    for line in heading.iter().chain(&row) {
        assert!(line.chars().count() <= 100, "{} wide: {line:?}", line.len());
    }
    // The heading's rule is as wide as the heading, and the row as wide as both (left of the
    // free-width action) so the columns line up.
    assert_eq!(heading[1].len(), heading[2].len());
    let action_column = heading[1].rfind("action").unwrap();
    assert_eq!(row[0].rfind("replace@19").unwrap(), action_column);
}

#[test]
fn a_markov_chain_row_reads_back_column_by_column() {
    let mut text: Vec<String> = render_chain_heading("eV");
    text.extend(render_chain_row(&widest_chain_row()));
    let parsed = parse_output_str(&(text.join("\n") + "\n")).unwrap();
    let find = |map: &LogMap, key: &str| -> Option<LogValue> {
        map.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
    };
    let chain = find(&parsed, "markov_chain")
        .or_else(|| match find(&parsed, "steps") {
            Some(LogValue::List(steps)) => match &steps[0] {
                LogValue::Map(step) => find(step, "markov_chain"),
                _ => None,
            },
            _ => None,
        })
        .expect("a markov_chain table");
    let LogValue::List(rows) = chain else {
        panic!("markov_chain is a list")
    };
    let LogValue::Map(row) = &rows[0] else {
        panic!("a row is a map")
    };
    let names: Vec<&str> = row.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        names,
        [
            "step",
            "time",
            "L",
            "energy",
            "dE",
            "current",
            "ln(a)",
            "acc",
            "action",
            "accepted",
            "energy_unit"
        ]
    );
    assert!(matches!(find(row, "step"), Some(LogValue::Int(12345))));
    assert!(matches!(find(row, "accepted"), Some(LogValue::Bool(false))));
    assert!(matches!(find(row, "action"), Some(LogValue::Str(a)) if a == "replace@19"));
}

#[test]
fn a_fixed_ansatz_setup_writes_no_pool_or_growth_lines() {
    let block = optimizer_setup(&setup(Growth::Fixed), "eV").unwrap();
    for key in [
        "pool",
        "pool_class",
        "pool_size",
        "reoptimize_all_parameters",
        "growth",
        "pruning",
    ] {
        assert!(!keys(&block).contains(&key), "{key} in {block:?}");
    }
    assert_eq!(value(&block, "device"), "AER_simulator");
}

fn uccsd(circuit: CircuitCost) -> AnsatzSetup {
    AnsatzSetup {
        name: "uccsd".into(),
        pool: "fermionic".into(),
        include_singles: true,
        hva: None,
        product_form: false,
        pool_pruning: None,
        generators: (0..30).map(|k| format!("S({k}->{})", k + 1)).collect(),
        reference_qubits: vec![0, 2],
        circuit,
    }
}

#[test]
fn the_ansatz_block_names_the_ansatz_and_counts_its_circuit() {
    let block = ansatz_setup(&uccsd(CircuitCost::Profiled {
        depth: 73,
        one_qubit_gates: 50,
        cnot_gates: 56,
        total_gates: 106,
    }))
    .unwrap();
    assert!(value(&block, "ansatz").starts_with("uccsd"));
    assert_eq!(
        value(&block, "reference_state"),
        "Hartree-Fock, X on qubits 0, 2"
    );
    // A long ansatz lists its first generators and counts the rest.
    assert!(value(&block, "generators")
        .ends_with(&format!(", and {} more", 30 - ANSATZ_LISTED_GENERATORS)));
    assert_eq!(value(&block, "circuit_depth"), "73");
    assert_eq!(value(&block, "one_qubit_gates"), "50");
    assert_eq!(value(&block, "cnot_gates"), "56");
    assert_eq!(value(&block, "total_gates"), "106");
    // Every line but the generator list (one label per generator) fits 100 columns.
    for (key, line) in block.iter().filter(|(key, _)| key != "generators") {
        assert!(
            INDENT.len() + key.len() + 2 + line.len() <= 100,
            "{key}: {line}"
        );
    }
    // A circuit that was not compiled says why, and states no count.
    let unprofiled = ansatz_setup(&uccsd(CircuitCost::NotProfiled(
        "more than 12 qubits".into(),
    )))
    .unwrap();
    assert_eq!(
        value(&unprofiled, "circuit_cost"),
        "not compiled: more than 12 qubits"
    );
    assert!(!keys(&unprofiled).contains(&"cnot_gates"));
    let mut unknown = uccsd(CircuitCost::NotProfiled(String::new()));
    unknown.name = "made-up".into();
    assert!(ansatz_setup(&unknown).is_err());
}

#[test]
fn a_stopped_step_keeps_its_live_rows_and_reads_back() {
    let (mut text, widths) = render_scf_heading("eV", false, "electronic_energy", true);
    text.splice(0..0, render_live_banner());
    for iteration in 1..=3 {
        text.extend(render_scf_row(
            &widths,
            iteration,
            Some("02:52:08"),
            -1.0 - iteration as f64,
            (iteration > 1).then_some(-1.0),
            0.1,
            None,
        ));
    }
    text.extend(render_live_stop(
        "RuntimeError: native SCF\ndid not converge",
    ));
    assert_eq!(
        text.last().unwrap().trim(),
        "reason: RuntimeError: native SCF did not converge"
    );
    let parsed = parse_output_str(&(text.join("\n") + "\n")).unwrap();
    let scf = parsed
        .iter()
        .find(|(k, _)| k == "scf_iterations")
        .map(|(_, v)| v.clone());
    let Some(LogValue::List(rows)) = scf else {
        panic!("the live SCF rows read back: {parsed:?}")
    };
    assert_eq!(rows.len(), 3);
}

#[test]
fn an_optimizer_evaluation_row_lines_up_with_its_heading() {
    let heading = render_evaluation_heading("eV");
    let row = render_evaluation_row(7, "02:51:17", -20.191014888, -20.191014888, "eV");
    assert_eq!(heading[0], EVALUATIONS_SECTION);
    assert_eq!(heading[1].len(), heading[2].len());
    assert_eq!(row[0].len(), heading[1].len());
}

fn scf_row(iteration: usize, energy: f64) -> mandacaru_math::progress::Progress {
    mandacaru_math::progress::Progress::new("scf")
        .count("iteration", iteration)
        .energy("energy", energy)
        .number("residual", 0.1)
}

#[test]
fn the_live_rows_open_each_table_once_and_reopen_a_restarted_scf() {
    let mut live = run_log::live::LiveLog::new("Ha").unwrap();
    assert!(live.stopped("never ran").is_empty());
    let first = live.lines(&scf_row(1, -1.0), "00:00:01").unwrap();
    assert_eq!(first[0], "[SCF ITERATIONS]");
    assert_eq!(live.emitted(), &["SCF ITERATIONS"]);
    assert_eq!(live.scf_clock_times(), &["00:00:01"]);
    let second = live
        .lines(&scf_row(2, -1.5).energy("delta", -0.5), "00:00:02")
        .unwrap();
    assert_eq!(
        second.len(),
        1,
        "a row of the open table is one line: {second:?}"
    );
    assert!(second[0].contains("-1.5000000000") && second[0].contains("-0.5000000000"));
    assert_eq!(live.scf_clock_times(), &["00:00:01", "00:00:02"]);
    // A second SCF (a restart) opens its table again; another table opens its own.
    let restart = live.lines(&scf_row(1, -1.2), "00:00:03").unwrap();
    assert!(restart.contains(&"[SCF ITERATIONS]".to_string()));
    let growth = mandacaru_math::progress::Progress::new("growth")
        .count("iteration", 1)
        .energy("energy", -1.3)
        .energy("reference", -1.2)
        .number("gradient_ha", 0.25)
        .count("optimizer_steps", 4)
        .count("pool_index", 0)
        .text("operator", "D(0,2->1,3)");
    let rows = live.lines(&growth, "00:00:04").unwrap();
    assert_eq!(rows[0], "");
    assert_eq!(rows[1], "[ITERATIONS]");
    assert!(rows.last().unwrap().contains("D(0,2->1,3)"));
    let stopped = live.stopped("RuntimeError: interrupted");
    assert_eq!(stopped[1], STOPPED_SECTION);
    assert!(live
        .lines(
            &mandacaru_math::progress::Progress::new("other"),
            "00:00:05"
        )
        .unwrap()
        .is_empty());
}

#[test]
fn the_live_growth_table_has_a_sigma_column_when_its_rows_carry_an_error() {
    let row = |iteration: usize| {
        mandacaru_math::progress::Progress::new("growth")
            .count("iteration", iteration)
            .energy("energy", -1.3)
            .energy("reference", -1.2)
            .number("gradient_ha", 0.25)
            .text("operator", "D(0,2->1,3)")
    };
    let mut live = run_log::live::LiveLog::new("Ha").unwrap();
    let lines = live
        .lines(&row(1).energy("energy_error", 0.0125), "00:00:01")
        .unwrap();
    assert!(lines.iter().any(|l| l.contains("sigma (Ha)")), "{lines:?}");
    assert!(lines.last().unwrap().contains("1.250000e-02"), "{lines:?}");
    let mut exact = run_log::live::LiveLog::new("Ha").unwrap();
    let lines = exact.lines(&row(1), "00:00:01").unwrap();
    assert!(!lines.iter().any(|l| l.contains("sigma")), "{lines:?}");
}

#[test]
fn a_live_file_appends_flushed_rows_and_cuts_them_for_the_record() {
    let folder = std::env::temp_dir().join(format!("mandacaru-live-{}", std::process::id()));
    let path = folder.join("nested").join("run.txt");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, "step 1\n").unwrap();
    let mut file = run_log::live::LiveFile::open(&path, true).unwrap().unwrap();
    file.write(&["row 1".to_string(), "row 2".to_string()])
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        "step 1\nrow 1\nrow 2\n"
    );
    file.discard().unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "step 1\n");
    // The first step of a file empties it.
    let file = run_log::live::LiveFile::open(&path, false).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "");
    drop(file);
    // A target that is not a regular file takes no rows.
    assert!(run_log::live::LiveFile::open(&folder, true)
        .unwrap()
        .is_none());
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn live_setup_blocks_render_before_scf_iterations() {
    let mut live = run_log::live::LiveLog::new("Ha").unwrap();
    let setup = mandacaru_math::progress::Progress::new("setup")
        .text("section", "SCF SETUP")
        .count("n_points", 141034)
        .count("nk_full", 41)
        .count("nk_ibz", 12)
        .count("symmetry_operations", 12)
        .count("m_orbitals", 76)
        .number("bloch_memory_mib", 9.5);
    let lines = live.lines(&setup, "12:00:00").unwrap();
    assert!(lines.iter().any(|l| l.contains("[SCF SETUP]")));
    assert!(lines
        .iter()
        .any(|l| l.contains("nk_ibz") && l.contains("12")));
    assert!(lines
        .iter()
        .any(|l| l.contains("n_points") && l.contains("141034")));
    let scf = mandacaru_math::progress::Progress::new("crystal_scf")
        .count("iteration", 1)
        .energy("energy", -10.5)
        .number("residual", 1e-3);
    let scf_lines = live.lines(&scf, "12:00:01").unwrap();
    assert!(scf_lines.iter().any(|l| l.contains("[SCF ITERATIONS]")));
    assert!(scf_lines.iter().any(|l| l.contains("-10.5")));
}

// ---- [EMBEDDING]

fn spade_diagnostics() -> serde_json::Value {
    serde_json::json!({
        "functional": "lda", "spin": "rks", "localizer": "spade", "population": "lowdin",
        "threshold": 0.5, "electrons_active": [4, 4], "electrons_environment": [4, 4],
        "sz_active": 0.0, "sz_environment": 0.0, "frozen_orbitals": 2, "carrier": "spin-free",
        "overlap_residual": [7.1e-14], "projector_trace_active": -2.4e-14,
        "projector_residual": 3.6e-16, "projector_hermiticity": 0.0, "ambiguous_orbitals": 0,
        "localization_converged": true, "embedded_scf_converged": true,
        "selection": [{"shell": "doubly occupied", "rule": "gap", "active_orbitals": 4,
                       "gap": 0.8549, "singular_values": [1.0, 0.9992, 0.1443]}],
        "orbitals": [{"shell": "doubly occupied", "index": 0, "active_weight": 1.0,
                      "active": true, "dominant_atom": 0}],
        "energy": {"nuclear": 1.0, "madelung": 0.0, "quadrupole": 0.0, "environment": -0.5,
                   "frozen_core": -2.0, "reference": -30.0, "dft_whole_electronic": -34.0,
                   "dft_active_electronic": -12.0},
        "dft_in_dft_energy": -33.0,
    })
}

#[test]
fn the_embedding_block_owns_the_partition_checks_and_the_energy_terms_once() {
    let (fields, tables) = embedding(&spade_diagnostics(), "eV").unwrap();
    assert_eq!(value(&fields, "partition"), "spade");
    assert_eq!(value(&fields, "electrons_active"), "4, 4");
    assert_eq!(value(&fields, "overlap_residual"), "7.100e-14");
    assert_eq!(
        value(&fields, "projector_hermiticity"),
        "0.000e0".replace("e0", "e+00")
    );
    assert_eq!(
        value(&fields, "energy_dft_in_dft_eV"),
        format!("{:.10}", -33.0 * HARTREE_TO_EV)
    );
    // The reference energy and the register's sizes belong to other blocks.
    for owned_elsewhere in [
        "energy_reference_eV",
        "reference_energy_eV",
        "active_electrons",
        "active_orbitals",
        "space_orbitals",
    ] {
        assert!(
            !keys(&fields).contains(&owned_elsewhere),
            "{owned_elsewhere}"
        );
    }
    let names: Vec<&str> = tables.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["selection", "singular_values", "orbitals"]);
    assert_eq!(
        tables[0].1[1],
        ["doubly-occupied", "gap", "4", "0.8549"].map(String::from)
    );
    assert_eq!(tables[1].1.len(), 4);
    // It renders and reads back.
    let mut lines = render_fields_and_tables("EMBEDDING", &fields, &tables);
    lines.insert(0, "[SYSTEM]".to_string());
    let parsed = parse_output_str(&lines.join("\n")).unwrap();
    let LogValue::Map(block) = log_map_get(&parsed, "embedding") else {
        panic!("expected the embedding block");
    };
    let LogValue::List(sigma) = log_map_get(block, "singular_values") else {
        panic!("expected the singular values table");
    };
    assert_eq!(sigma.len(), 3);
}

#[test]
fn the_embedding_block_lists_the_wannier_functions_of_each_spin_channel() {
    let mut d = spade_diagnostics();
    d["localizer"] = "mlwf".into();
    d["selection"] = serde_json::json!([]);
    d["orbitals"] = serde_json::json!([]);
    let function = |x: f64, active: bool| {
        serde_json::json!({"center_bohr": [x, 4.0, 4.0], "spread_bohr2": 3.02,
                           "distance_to_atom_bohr": 0.7, "nearest_atom": 1, "active": active})
    };
    d["mlwf"] = serde_json::json!({
        "mesh": [3, 1, 1], "projection_min_singular_value": [0.99],
        "spin_channels": [
            {"spin": "alpha", "functions": [function(3.0, true), function(8.7, false)],
             "disentanglement": {"omega_i": [2.0, 1.5, 1.5], "converged": true}},
            {"spin": "beta", "functions": [function(3.0, true)],
             "disentanglement": {"omega_i": [], "skipped": "none: the outer window holds exactly the occupied bands"}},
        ],
    });
    let (fields, tables) = embedding(&d, "Ha").unwrap();
    assert_eq!(value(&fields, "mesh"), "3x1x1");
    assert!(
        value(&fields, "disentanglement_alpha").starts_with("3 iterations, omega_i 2.000000e+00")
    );
    assert!(value(&fields, "disentanglement_beta").starts_with("none:"));
    let wannier = tables.iter().find(|(n, _)| n == "wannier").unwrap();
    assert_eq!(wannier.1.len(), 4);
    assert_eq!(wannier.1[1][0], "alpha");
    assert_eq!(wannier.1[2][8], "B");
    assert!(tables.iter().all(|(n, _)| n != "orbitals"));
}
