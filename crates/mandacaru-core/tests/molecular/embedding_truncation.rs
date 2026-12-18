//! The basis of A truncated to a buffer: the space of A beyond its occupied orbitals is spanned
//! by the basis functions of the atoms within a radius of its region (and orthogonal to B), not
//! by the whole basis. The occupied orbitals of A are in the space whatever the radius, so the
//! reference determinant (its energy and its orbitals) does not depend on it; the correlation
//! energy a given register captures does. The measured table (one H-bonded water pair, 24
//! orbitals, donor water active, frozen 2, exact diagonalization of the active window) is printed
//! by the test.
use crate::embedding_quantum::{exact, tight};
use crate::embedding_water::hydrogen_bond;
use mandacaru_math::Context;
use mandacaru_molecular::embedding::{ActiveOptions, EmbeddingOptions};
use mandacaru_quantum::{model::ProblemOptions, ModelProblem};

use crate::point_group_support::adapt_options;

#[test]
fn embedding_buffer_truncates_the_space_of_a_and_keeps_its_reference() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    {
        let (integrals, particles) = hydrogen_bond(&ctx, true);
        let state = integrals
            .kohn_sham("lda", particles, false, &tight())
            .unwrap();
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![0, 1, 5]))
            .unwrap();
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let mut table = Vec::new();
        for buffer in [None, Some(4.0), Some(2.5), Some(1.0)] {
            let mut row = Vec::new();
            let mut dimension = 0;
            let mut reference = 0.;
            for active in [4usize, 5, 6] {
                let options = ActiveOptions {
                    frozen: 1,
                    active_orbitals: Some(active),
                    buffer: buffer.map(|b: f64| b * mandacaru_math::units::ANGSTROM_TO_BOHR),
                };
                let Ok(built) = embedding.hamiltonian(&integrals, &embedded, &options) else {
                    row.push(f64::NAN);
                    continue;
                };
                dimension = built.report.space;
                reference = built.report.reference_energy;
                let problem = built
                    .model
                    .problem_with(
                        &ctx,
                        &ProblemOptions {
                            dense: true,
                            ..adapt_options()
                        },
                    )
                    .unwrap();
                row.push(exact(&problem));
            }
            eprintln!(
                "buffer {buffer:?} Angstrom: space of A {dimension} orbitals, reference {reference:.8}, \
                 exact energy with 4, 5, 6 active orbitals (+1 frozen): {row:.8?}"
            );
            table.push((buffer, dimension, reference, row));
        }
        // The space shrinks with the buffer, the reference determinant does not move.
        for pair in table.windows(2) {
            assert!(pair[1].1 <= pair[0].1, "{table:?}");
        }
        assert!(table[3].1 < table[0].1, "{table:?}");
        for row in &table {
            assert!((row.2 - table[0].2).abs() < 1e-8, "{table:?}");
        }
        // A correlated energy never lies above the reference determinant.
        for (_, _, reference, row) in &table {
            for energy in row.iter().filter(|e| e.is_finite()) {
                assert!(*energy <= reference + 1e-8, "{table:?}");
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}

/// A hydrogen-bonded water trimer (the middle water accepts from the first and donates to the
/// third), the cell 19.2 Bohr, in the PAW-LCAO `lda-sr` set: atoms 0-1 and 5 the donor water,
/// 2-4 the middle water, 6-8 the acceptor water.
fn water_trimer(ctx: &Context) -> (mandacaru_molecular::MolecularIntegrals, [usize; 2]) {
    use crate::paw_molecular_support::{analytic_shells, dataset, molecule};
    use mandacaru_molecular::paw::Arrays;
    let (c1, s1) = (0.2406, 0.9293);
    let angstrom: [[f64; 3]; 9] = [
        [2.0, 3.0, 3.0],
        [2.96, 3.0, 3.0],
        [5.0, 3.0, 3.0],
        [5.5885, 3.7585, 3.0],
        [5.5885, 2.2415, 3.0],
        [2.0 - c1, 3.0 + s1, 3.0],
        [6.8135, 5.3385, 3.0],
        [7.7735, 5.3415, 3.0],
        [6.5765, 6.2685, 3.0],
    ];
    let numbers = [8u8, 1, 8, 1, 1, 1, 8, 1, 1];
    let positions: Vec<[f64; 3]> = angstrom
        .iter()
        .map(|p| {
            [
                (p[0] + 0.5) / BOHR_TO_ANGSTROM,
                (p[1] + 1.2) / BOHR_TO_ANGSTROM,
                (p[2] + 1.2) / BOHR_TO_ANGSTROM,
            ]
        })
        .collect();
    let mut arrays = Arrays::new();
    let mut species = Vec::new();
    for element in ["O", "H"] {
        let data = dataset::read(ctx, "lda-sr", element);
        species.push(dataset::species(ctx, &mut arrays, &data));
    }
    let atoms: Vec<usize> = numbers.iter().map(|&z| usize::from(z == 1)).collect();
    let integrals = molecule(
        ctx,
        &numbers,
        &positions,
        19.2,
        0.6,
        (species, atoms, arrays),
        "raw",
        &analytic_shells(&[0, 1]),
    );
    (integrals, [12, 12])
}

use mandacaru_math::units::BOHR_TO_ANGSTROM;

/// The truncation where it bites: the middle water of a trimer is active, its neighbors are 2 to
/// 3.5 Angstrom away. The energy of the exact diagonalization of the active window against the
/// register size (8 and 12 qubits) for the whole basis and three radii is printed.
#[test]
fn embedding_buffer_on_a_water_trimer_trades_qubits_for_the_virtual_space() {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    {
        let (integrals, particles) = water_trimer(&ctx);
        let state = integrals
            .kohn_sham("lda", particles, false, &tight())
            .unwrap();
        assert!(state.converged);
        let embedding = integrals
            .embed(&state, &EmbeddingOptions::atoms(vec![2, 3, 4]))
            .unwrap();
        let embedded = embedding.solve_embedded(&integrals, &tight()).unwrap();
        let mut table = Vec::new();
        for buffer in [None, Some(3.0), Some(2.2), Some(1.0)] {
            let mut row = Vec::new();
            let (mut space, mut reference) = (0, 0.);
            for active in [4usize, 6] {
                let options = ActiveOptions {
                    frozen: 1,
                    active_orbitals: Some(active),
                    buffer: buffer.map(|b: f64| b * mandacaru_math::units::ANGSTROM_TO_BOHR),
                };
                let built = embedding
                    .hamiltonian(&integrals, &embedded, &options)
                    .unwrap();
                space = built.report.space;
                reference = built.report.reference_energy;
                let problem = built
                    .model
                    .problem_with(
                        &ctx,
                        &ProblemOptions {
                            dense: true,
                            ..adapt_options()
                        },
                    )
                    .unwrap();
                row.push(exact(&problem));
            }
            eprintln!(
                "trimer buffer {buffer:?} Angstrom: space {space} orbitals, reference {reference:.8}, \
                 exact with 4 and 6 active orbitals (8 and 12 qubits): {row:.8?}"
            );
            table.push((space, reference, row));
        }
        for pair in table.windows(2) {
            assert!(pair[1].0 <= pair[0].0, "{table:?}");
        }
        assert!(table[3].0 < table[0].0, "{table:?}");
        for row in &table {
            assert!((row.1 - table[0].1).abs() < 1e-8, "{table:?}");
            for energy in &row.2 {
                assert!(*energy <= row.1 + 1e-8, "{table:?}");
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
