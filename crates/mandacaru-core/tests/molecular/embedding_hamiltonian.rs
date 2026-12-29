//! The wavefunction half of the embedding: the Hamiltonian of A in B. It is the Kohn-Sham
//! model's own (core operator and Coulomb integrals), so the Coulomb energy and the one-body
//! energy of any density are the Kohn-Sham engine's, slot by slot. The reference determinant
//! (the embedded Kohn-Sham orbitals of A) then has the energy
//! `E_ref = E_KS[gamma_A + gamma_B] + E_WF[gamma_A] - E_KS[gamma_A]`, where `E_WF - E_KS` is the
//! exchange-correlation difference alone, whatever the frozen core or the size of the active
//! space; with every atom active it is the exact-exchange energy of the Kohn-Sham determinant.
use crate::embedding_open_shell::molecule_and_atom;
use mandacaru_math::Context;
use mandacaru_models::term::EnergySlot;
use mandacaru_molecular::embedding::{ActiveOptions, Embedding, EmbeddingOptions};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn tight() -> ScfOptions {
    ScfOptions {
        tolerance: 1e-9,
        ..ScfOptions::default()
    }
}

/// The energy of `d` in the Hamiltonian of the embedding, its parts summed.
fn same_level(
    integrals: &MolecularIntegrals,
    d: &[mandacaru_molecular::embedding::Matrix<f64>],
) -> f64 {
    let e = integrals.same_level_energy("lda", d).unwrap();
    e.one_body + e.hartree + e.exchange + e.constant
}

/// The energy the reference determinant of every Hamiltonian of `embedding` must have.
fn expected(integrals: &MolecularIntegrals, embedding: &Embedding<f64>, whole: f64) -> f64 {
    let gamma_a = &embedding.partition.gamma_a;
    whole + same_level(integrals, gamma_a) - integrals.kohn_sham_energy("lda", gamma_a).unwrap()
}

/// The parts of the Hamiltonian's energy of the Kohn-Sham doublet state of `integrals` against
/// the slots of the Kohn-Sham engine: `(hamiltonian, engine)` for the one-body part with the
/// constant, the Coulomb part, and the exchange-correlation difference.
pub(super) fn parts(
    integrals: &MolecularIntegrals,
    particles: [usize; 2],
    unrestricted: bool,
) -> [(f64, f64); 2] {
    let state = integrals
        .kohn_sham("lda", particles, unrestricted, &tight())
        .unwrap();
    let terms = integrals.kohn_sham_terms("lda", &state.densities).unwrap();
    let slot = |s| terms.get(s).unwrap_or(0.);
    let e = integrals
        .same_level_energy("lda", &state.densities)
        .unwrap();
    // The Hartree-Fock model's Coulomb integrals, for the record.
    let eri = integrals.eri().unwrap();
    let m = integrals.m();
    let total = if unrestricted {
        &state.densities[0] + &state.densities[1]
    } else {
        &state.densities[0] * nalgebra::Complex::new(2., 0.)
    };
    let mut hf_model = 0.;
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    hf_model += 0.5 * (total[(p, r)] * total[(q, s)]).re * eri.value(p, q, r, s);
                }
            }
        }
    }
    eprintln!(
        "Coulomb energy: Hamiltonian {:.10}, Hartree slot {:.10}, Hartree-Fock model {:.10} \
         (model minus slot {:.3e}); one-body {:.10} against {:.10}, constant {:.6e} against {:.6e}; \
         exact exchange {:.10}, exchange-correlation slot {:.10}",
        e.hartree,
        slot(EnergySlot::Hartree),
        hf_model,
        hf_model - slot(EnergySlot::Hartree),
        e.one_body,
        slot(EnergySlot::OneBody),
        e.constant,
        slot(EnergySlot::Constant),
        e.exchange,
        slot(EnergySlot::Xc)
    );
    [
        (
            e.one_body + e.constant,
            slot(EnergySlot::OneBody) + slot(EnergySlot::Constant),
        ),
        (e.hartree, slot(EnergySlot::Hartree)),
    ]
}

/// The Hamiltonian of the embedding has the Kohn-Sham engine's one-body, constant and Hartree
/// energies, on the all-electron basis slot by slot, and on the PAW-LCAO one as their sum: the
/// engine holds the spheres' exact Hartree `1/2 (X - X0) DeltaW (X - X0)` in its Hartree slot,
/// while the Hamiltonian has its quadratic part in the pair terms, its linear part in the
/// one-body operator and its constant in the constant.
#[test]
fn embedding_coulomb_and_one_body_energies_are_the_kohn_sham_engines() {
    use mandacaru_math::{Geometry, LengthUnit, SpatialGrid};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let geometry = Geometry::new(
            vec![1, 1, 1],
            vec![[2.0, 3.0, 3.0], [2.74, 3.0, 3.0], [5.0, 3.0, 3.0]],
            [[8., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let grid =
            SpatialGrid::from_geometry(&geometry, [0.3 / 0.529177210903; 3], false, false).unwrap();
        let all_electron = MolecularIntegrals::new(
            &ctx,
            geometry,
            grid,
            crate::basis_specs::NAO_SZ,
            "spectral",
            None,
        )
        .unwrap();
        let paw = molecule_and_atom(&ctx);
        for (name, integrals) in [("all-electron", &all_electron), ("PAW-LCAO", &paw)] {
            let slots = parts(integrals, [2, 1], true);
            let compared: Vec<(f64, f64)> = if name == "PAW-LCAO" {
                vec![(slots[0].0 + slots[1].0, slots[0].1 + slots[1].1)]
            } else {
                slots.to_vec()
            };
            for (hamiltonian, engine) in compared {
                assert!(
                    (hamiltonian - engine).abs() < 1e-8,
                    "{name}: {hamiltonian} against {engine}"
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn embedding_reference_energy_of_the_hamiltonian_is_independent_of_the_active_space() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    {
        let integrals = molecule_and_atom(&ctx);
        // Unrestricted doublet, the atom active (the spin-blocked model), then the molecule.
        let state = integrals.kohn_sham("lda", [2, 1], true, &tight()).unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        for atoms in [vec![2], vec![0, 1]] {
            let embedding = integrals
                .embed(&state, &EmbeddingOptions::atoms(atoms.clone()))
                .unwrap();
            let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
            let target = expected(&integrals, &embedding, whole);
            let n_a = embedding.partition.report.n_a;
            for (frozen, active) in [(0, None), (0, Some(4)), (n_a[1].min(n_a[0]), Some(4))] {
                let options = ActiveOptions {
                    frozen,
                    active_orbitals: active,
                    buffer: None,
                };
                let built = embedding
                    .hamiltonian(&integrals, &embedded, &options)
                    .unwrap();
                let report = &built.report;
                assert_eq!(report.carrier, "spin-blocked");
                assert!(
                    report.projector_residual < 1e-9,
                    "{:e}",
                    report.projector_residual
                );
                assert!(
                    (report.reference_energy - target).abs() < 1e-8,
                    "atoms {atoms:?}, frozen {frozen}, active {active:?}: {} against {target}",
                    report.reference_energy
                );
                assert_eq!(built.model.particles, report.electrons);
                assert!(built.model.spinor);
            }
        }
        // Closed shell: the spin-free model.
        let hydrogen_pair = crate::embedding_dft_in_dft::pair_of_molecules(&ctx);
        let (integrals, particles) = hydrogen_pair;
        let state = integrals
            .kohn_sham("lda", particles, false, &tight())
            .unwrap();
        let whole = state.electronic_energy + integrals.nuclear;
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1]))
            .unwrap();
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let target = expected(&integrals, &embedding, whole);
        for (frozen, active) in [(0, None), (0, Some(3)), (1, Some(3))] {
            let options = ActiveOptions {
                frozen,
                active_orbitals: active,
                buffer: None,
            };
            let built = embedding
                .hamiltonian(&integrals, &embedded, &options)
                .unwrap();
            assert_eq!(built.report.carrier, "spin-free");
            assert!(!built.model.spinor);
            assert!(
                (built.report.reference_energy - target).abs() < 1e-8,
                "frozen {frozen}, active {active:?}: {} against {target}",
                built.report.reference_energy
            );
        }
        // No environment: the exact-exchange energy of the Kohn-Sham determinant, same level.
        let everything = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1, 2, 3]))
            .unwrap();
        let embedded = everything.solve_embedded(&integrals, &tight()).unwrap();
        let built = everything
            .hamiltonian(&integrals, &embedded, &ActiveOptions::default())
            .unwrap();
        let hf = same_level(&integrals, &state.densities) + integrals.nuclear;
        assert!(
            (built.report.reference_energy - hf).abs() < 1e-8,
            "{} against {hf}",
            built.report.reference_energy
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}
