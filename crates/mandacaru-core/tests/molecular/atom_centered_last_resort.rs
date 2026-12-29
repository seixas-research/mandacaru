//! The last-resort SCF stage of `NAO-AE` Kohn-Sham: reached only when no start and no annealing
//! step converged, it mixes the density and ends on a state whose occupations are aufbau. The
//! nickel atom (restricted, 3d and 4s nearly degenerate) reaches it: DIIS on the Fock matrix holds
//! its densities above -1505.51 Ha, and the aufbau state lies at -1505.55 Ha.
use super::basis_specs::NAO_SZ;
use mandacaru_math::{storage::Sample, Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

fn nickel(ctx: &Context) -> MolecularIntegrals {
    let geometry = Geometry::new(
        vec![28],
        vec![[7., 7., 7.]],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    MolecularIntegrals::new(ctx, geometry, grid, NAO_SZ, "spectral", None).unwrap()
}

/// The electronic energy of the restricted atom, after checking that it converged to an aufbau
/// state with 14 electrons per spin. A macro: the scalar trait is not part of the crate's API.
macro_rules! aufbau_energy {
    ($integrals:expr) => {{
        let options = ScfOptions {
            max_iterations: 120,
            tolerance: 1e-6,
            ..Default::default()
        };
        let state = $integrals
            .kohn_sham_smeared("lda", [14, 14], false, &options, "fermi-dirac", 1e-3)
            .unwrap();
        assert!(state.converged);
        assert!(state.aufbau_inversion.is_none());
        let electrons: f64 = state.occupations[0].iter().map(|f| f.widen()).sum();
        assert!((electrons - 14.).abs() < 1e-4, "{electrons}");
        state.electronic_energy.widen()
    }};
}

#[test]
fn the_nickel_atom_converges_to_an_aufbau_state() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let energy: f64 = aufbau_energy!(nickel(&ctx));
    println!("Ni {energy:.6}");
    assert!(energy < -1505.54, "{energy}");
}

#[test]
fn the_float32_nickel_atom_converges_to_an_aufbau_state() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let narrow = nickel(&ctx).converted::<f32>().unwrap();
    let energy: f64 = aufbau_energy!(narrow);
    println!("Ni float32 {energy:.6}");
    assert!((energy + 1505.54997).abs() < 3e-3, "{energy}");
}
