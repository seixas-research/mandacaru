//! The engine's quantum method on a crystal (`session::periodic_quantum`): the finite-difference
//! force of a Gaussian supercell, run from one request.
use mandacaru_engine::request::{Entries, Value};
use mandacaru_engine::session::periodic_quantum::{Electrons, PeriodicQuantum, Request, Supercell};
use mandacaru_math::storage::Precision;
use mandacaru_math::units::ANGSTROM_TO_BOHR;
use mandacaru_math::{Context, Geometry, LengthUnit};

fn entries(pairs: &[(&str, Value)]) -> Entries {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect()
}

/// VQE on an H2 chain of period 3 A along x (bond 0.74 A, tilted 0.05 A off the axis in the
/// plane z = 0), two cells on a minimal Gaussian basis: four qubits in the particle sector.
fn h2_chain_vqe() -> (PeriodicQuantum, Geometry) {
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[0., 0., 0.], [0.74, 0.05, 0.]],
        [[3., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        [true, false, false],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let scf = Entries::new();
    let problem = entries(&[
        ("mapping", Value::Str("jordan_wigner".into())),
        ("sector", Value::Bool(true)),
        ("symmetry_sector", Value::Bool(false)),
        ("sparse", Value::Bool(false)),
        ("include_singles", Value::Bool(true)),
        ("pool", Value::Str("fermionic".into())),
        ("precision", Value::Str("float64".into())),
        ("taper", Value::Bool(false)),
        ("register_free", Value::Bool(false)),
    ]);
    let solve = entries(&[
        ("adapt", Value::Bool(false)),
        ("trotter", Value::Bool(false)),
        ("quenching", Value::Bool(true)),
        ("tetris", Value::Bool(false)),
        ("prune", Value::Bool(false)),
        ("max_growth", Value::Int(50)),
        ("gradient_tolerance", Value::Float(1e-3)),
        ("energy_tolerance", Value::Float(3.6749322175654994e-5)),
        ("optimizer", Value::Str("SLSQP".into())),
        ("max_iterations", Value::Int(1000)),
        ("max_evaluations", Value::Int(5000)),
        ("tolerance", Value::Float(1e-12)),
        ("track_best", Value::Bool(true)),
    ]);
    let request = PeriodicQuantum::parse(Request {
        method: "vqe",
        supercell: Supercell {
            mesh: [2, 1, 1],
            basis_spec: r#"{"name":"gaussian","recipe":{"core":[3],"valence":[3],"tight":[],"polarization":[],"polarization_h":[],"diffuse":[],"diffuse_h":[]}}"#.into(),
            spacing_bohr: 0.3 * ANGSTROM_TO_BOHR,
            cholesky_tolerance: None,
            precision: Precision::Float64,
        },
        electrons: Electrons {
            charge: 0,
            n_electrons: None,
        },
        crystal_orbitals: "real-space",
        active_space: None,
        representation: "dense",
        truncation: None,
        scf: &scf,
        problem: &problem,
        hva: None,
        solve: &solve,
    })
    .unwrap();
    (request, geometry)
}

#[test]
fn a_chain_force_cancels_under_translation_and_keeps_its_mirror_plane() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let (request, geometry) = h2_chain_vqe();
    let result = request
        .finite_difference_forces(&ctx, &geometry, &[0., 0.])
        .unwrap();
    assert_eq!(result.scheme, "Central-finite-difference");
    assert_eq!(result.forces.len(), 2);
    // A bound molecule per cell at every displaced geometry.
    for energy in result
        .energies_plus
        .iter()
        .chain(&result.energies_minus)
        .flatten()
    {
        assert!(
            energy.is_finite() && *energy < 0.,
            "energy per cell {energy}"
        );
    }
    for axis in 0..3 {
        // A rigid translation of the crystal leaves the supercell energy unchanged.
        let net = result.forces[0][axis] + result.forces[1][axis];
        assert!(net.abs() < 1e-8, "net force {net:e} Ha/Bohr along {axis}");
    }
    for atom in &result.forces {
        // Both atoms lie in the mirror plane z = 0 of the cell.
        assert!(
            atom[2].abs() < 1e-8,
            "force across the mirror plane {:e}",
            atom[2]
        );
        assert!(
            atom[0].abs() > 1e-3,
            "the bond force along the chain vanished"
        );
    }
}
