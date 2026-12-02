//! The little group of a kick for the crystals whose propagation reads more than the density:
//! DFT+U (shell occupations, complex Hermitian, completed without time reversal) and a meta-GGA
//! (the current density `j` that `tau~`, the `|j|^2` term and `F^j` read point by point).
//!
//! Silicon on a Gamma-centered mesh, solved with its symmetry, kicked once on the stars of the
//! field's little group and once on the whole mesh (same SCF, same tight corrector): the traces
//! must agree to round-off. The static response `N_dia e`, which both kernels measure at a fixed
//! field, is compared too. A crystal of hydrogen iodide on the spin-orbit datasets with a U on the
//! iodine 5p shell gates the SU(2) lift of the spinor occupations. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::{silicon_scf, symmetric_cell_scf, Cell, ScfTolerance, Solved};
use crate::periodic_response_support::{generic_field, gradient};
use mandacaru_math::Context;
use mandacaru_periodic::{
    fields::sym_polar_fields,
    node_map,
    optics::realtime::{prepare, propagate, CrystalRealTime, Request},
};
use nalgebra::{Matrix3, Vector3};

/// The Gamma-centered mesh of a case: 8 points, 4 of them under the little group of a field along
/// z. The shell operators and velocities of DFT+U cost about 1.5 s a point and a run, so its
/// cases take 4 points (3 under the little group).
fn mesh_of(hubbard: Option<&str>) -> [usize; 3] {
    if hubbard.is_some() {
        [2, 2, 1]
    } else {
        [2, 2, 2]
    }
}

/// A p-shell U on both silicon atoms: they are one orbit of the little group of a field along z,
/// which swaps them (a screw axis), so the occupations are completed from the image atom's block.
const SILICON_U: &str = r#"{"Si": {"l": "p", "U": 4.0}}"#;

/// Silicon (fcc, 10.26 Bohr, SZ, `lda-sr` datasets) solved on the Gamma-centered `mesh` reduced by
/// its symmetry.
fn symmetric_silicon(
    ctx: &Context,
    mesh: [usize; 3],
    functional: &'static str,
    hubbard: Option<&str>,
) -> Solved {
    let tolerance = ScfTolerance {
        energy: 1e-9,
        density: 1e-7,
    };
    silicon_scf(ctx, mesh, true, functional, hubbard, tolerance).1
}

/// A p-shell U on the iodine of a crystal of hydrogen iodide.
const IODINE_U: &str = r#"{"I": {"l": "p", "U": 4.0}}"#;

/// A crystal of hydrogen iodide molecules (bond 3.04 Bohr along z, in a 7 x 7 x 8 Bohr cell, the
/// tetragonal group of the bond: 8 operations), on the spin-orbit datasets with [`IODINE_U`]
/// (`SZ`, Gamma only), solved with its symmetry. The 5p shell of iodine is partly filled (the
/// bond takes one electron from `p_z`) and its spin-orbit splitting is large, so the shell's
/// occupation matrix correlates spin with orbital already in the ground state.
fn hydrogen_iodide(ctx: &Context) -> Solved {
    let cell = Cell {
        library: "lda-fr",
        symbols: vec!["I", "H"],
        lattice: Matrix3::from_diagonal(&Vector3::new(7., 7., 8.)),
        grid: [20, 20, 23],
        fractional: vec![[0.5, 0.5, 0.35], [0.5, 0.5, 0.35 + 3.04 / 8.]],
        moments: vec![0., 0.],
        spin: false,
        spinor: true,
        functional: "lda",
        mesh: [1, 1, 1],
        hubbard: Some(IODINE_U),
        width: 1e-3,
    };
    let tolerance = ScfTolerance {
        energy: 1e-9,
        density: 1e-7,
    };
    symmetric_cell_scf(ctx, &cell, "SZ", tolerance).1
}

/// A kick: its direction, the operations of its little group on the test mesh and the steps of
/// the run.
#[derive(Clone, Copy)]
struct Kick {
    direction: [f64; 3],
    operations: usize,
    steps: usize,
}

/// One kick on silicon of `functional` (with `hubbard`), propagated on the stars of the field's
/// little group and on the whole mesh: the largest differences of every trace, printed before they
/// are judged. With `measure` the adiabatic kernel measures `N_dia e` by self-consistency at a
/// static field for both models (two more solves of the field at each sign); without it the run
/// takes `N_dia e = 0` (the traces do not read it).
fn little_group_against_whole(
    label: &str,
    functional: &'static str,
    hubbard: Option<&str>,
    kick: Kick,
    measure: bool,
) {
    // The k-points of the run go in parallel: four threads take the four points of the DFT+U
    // mesh in one round.
    let ctx = Context::new(Some(4), 1 << 30).unwrap();
    let mesh = mesh_of(hubbard);
    let solved = symmetric_silicon(&ctx, mesh, functional, hubbard);
    solved_little_group_against_whole(&solved, mesh, label, hubbard, kick, measure);
}

/// [`little_group_against_whole`] on a crystal already solved on `mesh`.
fn solved_little_group_against_whole(
    solved: &Solved,
    mesh: [usize; 3],
    label: &str,
    hubbard: Option<&str>,
    kick: Kick,
    measure: bool,
) {
    let Kick {
        direction,
        operations,
        steps,
    } = kick;
    assert_eq!(hubbard.is_some(), solved.crystal.hubbard.is_some());
    let sampler = solved.sampler();
    let mut request = Request::new(direction, 0.01, 0.2, steps);
    request.corrector_tolerance = 1e-11;
    request.max_corrector_iterations = 20;
    request.statics = (!measure).then_some([0.; 3]);
    let reduced = propagate(&sampler, &request).unwrap();
    request.reduce = false;
    let whole = propagate(&sampler, &request).unwrap();
    let worst = |value: &dyn Fn(&CrystalRealTime) -> Vec<f64>| -> f64 {
        value(&reduced)
            .iter()
            .zip(value(&whole))
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max)
    };
    let flat = |rows: &[[f64; 3]]| -> Vec<f64> { rows.iter().flatten().copied().collect() };
    let current = worst(&|r| flat(&r.current));
    let vector = worst(&|r| flat(&r.corrected_current));
    let along = worst(&|r| r.along.clone());
    let corrected = worst(&|r| r.corrected.clone());
    let energy = worst(&|r| r.energy.clone());
    let statics = reduced
        .diamagnetic_vector
        .iter()
        .zip(&whole.diamagnetic_vector)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    let band_sum = (reduced.band_sum - whole.band_sum).abs();
    let scale = whole.corrected.iter().fold(0f64, |t, v| t.max(v.abs()));
    eprintln!(
        "{label}: {} of {} k-points, {} operations; largest |corrected| {scale:.3e}; reduced minus \
         whole: current {current:.2e}, corrected current {vector:.2e}, along {along:.2e}, corrected \
         {corrected:.2e}, energy {energy:.2e}, N_dia vector {statics:.2e} (measured: {}, {}), band \
         sum {band_sum:.2e}; kick energy {:.4e} / {:.4e}",
        reduced.kpoints,
        reduced.kpoints_whole,
        reduced.operations,
        reduced.self_consistent,
        whole.self_consistent,
        reduced.kick_energy,
        whole.kick_energy,
    );
    assert_eq!(reduced.whole_because, None);
    assert_eq!(
        (whole.kpoints, whole.operations),
        (mesh.iter().product::<usize>(), 1)
    );
    assert_eq!(reduced.kpoints_whole, whole.kpoints);
    // A Gamma-only mesh has nothing to reduce: its one point is its own star, and the operations
    // act on the shell occupations alone.
    assert!(
        mesh == [1, 1, 1] || reduced.kpoints < whole.kpoints,
        "the mesh was not reduced"
    );
    assert_eq!(
        reduced.operations, operations,
        "the stabilizer of {direction:?}"
    );
    assert_eq!(
        (reduced.self_consistent, whole.self_consistent),
        (measure, measure)
    );
    assert!(scale > 1e-8, "the kick left no current: {scale:e}");
    for (what, error) in [
        ("current", current),
        ("corrected current", vector),
        ("along", along),
        ("corrected", corrected),
        ("band sum", band_sum),
    ] {
        assert!(error < 1e-10, "{what}: {error:e}");
    }
    assert!(energy < 1e-10, "energy {energy:e}");
    // Both measure it by self-consistency to `STATIC_TOLERANCE` in the density, over `2 A_0`.
    assert!(statics < 1e-8, "N_dia vector {statics:e}");
}

#[test]
fn the_little_group_of_a_kick_reproduces_the_whole_mesh_with_dft_plus_u() {
    // Along z on the 2 x 2 x 1 mesh: the 4 operations of the little group that keep the mesh.
    little_group_against_whole(
        "Si +U along z",
        "lda",
        Some(SILICON_U),
        Kick {
            direction: [0., 0., 1.],
            operations: 4,
            steps: 1,
        },
        true,
    );
}

#[test]
fn the_little_group_of_a_kick_off_the_axes_reproduces_the_whole_mesh_with_dft_plus_u() {
    // A field in a mirror plane keeps two operations, which fix both atoms.
    little_group_against_whole(
        "Si +U along (1, 0.3, 0)",
        "lda",
        Some(SILICON_U),
        Kick {
            direction: [1., 0.3, 0.],
            operations: 2,
            steps: 1,
        },
        false,
    );
}

#[test]
fn the_little_group_of_a_kick_reproduces_the_whole_mesh_with_dft_plus_u_under_spin_orbit_coupling()
{
    // Hydrogen iodide on the spin-orbit datasets with a p-shell U on the iodine: the shell
    // occupations are 6 x 6 matrices that correlate spin with orbital, so the completion by the
    // SU(2) lift of each operation against the orbital table (`Averager::apply_spinor`) is read
    // by the run. The group of a kick along the bond (8 operations) holds the quarter turns,
    // whose lift is not its own inverse up to a sign, unlike a half turn's: only they can tell
    // the sense from its opposite. Measured with the lift of the opposite sense (the test then
    // fails): the propagation refuses the SCF's occupations as not stationary under its own
    // completion (1.9e-2 in the occupied bands); solid silicon and xenon on the same datasets
    // do not tell the two senses apart (with the opposite sense their currents still agree with
    // the whole mesh to 1e-15, probably because a filled shell holds no spin-orbit correlation).
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mesh = [1, 1, 1];
    let solved = hydrogen_iodide(&ctx);
    assert!(solved.crystal.spinor && solved.crystal.time_reversal);
    let coupling = solved
        .state
        .spin_orbit_energy
        .expect("a spin-orbit crystal");
    eprintln!("hydrogen iodide: spin-orbit energy {coupling:.3e} Ha");
    assert!(
        coupling.abs() > 1e-4,
        "the coupling is absent: {coupling:e}"
    );
    solved_little_group_against_whole(
        &solved,
        mesh,
        "spinor HI +U along the bond",
        Some(IODINE_U),
        Kick {
            direction: [0., 0., 1.],
            operations: 8,
            steps: 1,
        },
        true,
    );
}

#[test]
fn the_little_group_of_a_kick_reproduces_the_whole_mesh_with_a_meta_gga() {
    little_group_against_whole(
        "Si r2SCAN along z",
        "r2scan",
        None,
        Kick {
            direction: [0., 0., 1.],
            operations: 8,
            steps: 4,
        },
        true,
    );
}

#[test]
fn the_little_group_of_a_kick_off_the_axes_reproduces_the_whole_mesh_with_a_meta_gga() {
    little_group_against_whole(
        "Si r2SCAN along (1, 0.3, 0)",
        "r2scan",
        None,
        Kick {
            direction: [1., 0.3, 0.],
            operations: 2,
            steps: 3,
        },
        false,
    );
}

#[test]
fn a_current_that_the_group_carries_is_unchanged_by_its_completion() {
    // The gradient of a scalar that is invariant under the kept operations is a polar vector field
    // that is too: the completion `(1/|G|) sum R^T j(g r)` must leave it alone, with the rotation
    // of every operation (C4v about z, whose quarter turns are not their own transposes) acting
    // the right way. A field that is not invariant is changed.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let solved = symmetric_silicon(&ctx, mesh_of(None), "lda", None);
    let sampler = solved.sampler();
    let prepared = prepare(&sampler, &Request::new([0., 0., 1.], 0.01, 0.2, 1)).unwrap();
    let c = &prepared.crystal;
    assert_eq!(c.permutations.len(), 8);
    let shape = c.grid.index.shape();
    let n = c.grid.index.points();
    let generic = generic_field(shape, 0.);
    let mut invariant = vec![0f64; n];
    node_map::average(shape, &c.permutations, &generic, &mut invariant);
    let spread = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f64, f64::max)
    };
    for (what, field, changed) in [
        ("invariant", &invariant, false),
        ("generic", &generic, true),
    ] {
        let current = gradient(c, field);
        let mut completed = vec![0f64; 3 * n];
        sym_polar_fields(c, &current, &mut completed).unwrap();
        let change = spread(&current, &completed);
        let scale = current.iter().fold(0f64, |t, v| t.max(v.abs()));
        eprintln!("{what} gradient: scale {scale:.3e}, change under the completion {change:.2e}");
        if changed {
            assert!(
                change > 1e-3 * scale,
                "the completion left a generic field alone"
            );
        } else {
            assert!(
                change < 1e-12 * scale,
                "the completion moved an invariant field: {change:e}"
            );
        }
    }
}

#[test]
fn a_start_reduced_to_stars_without_its_point_group_is_refused_by_name() {
    // The sum over the stars is the whole mesh's only after the group average; a crystal that
    // kept its operations as permutations but lost the point group cannot complete it, and says
    // so instead of returning the stars' sum.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let solved = symmetric_silicon(&ctx, mesh_of(None), "lda", None);
    let sampler = solved.sampler();
    let request = Request::new([0., 0., 1.], 0.01, 0.2, 1);
    let mut prepared = prepare(&sampler, &request).unwrap();
    assert!(!prepared.crystal.permutations.is_empty());
    prepared.crystal.description = None;
    let error = prepared.propagate(&sampler, &request).unwrap_err();
    assert!(error.to_string().contains("point group"), "{error}");
}
