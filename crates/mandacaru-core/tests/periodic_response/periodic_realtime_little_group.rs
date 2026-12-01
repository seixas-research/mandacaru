//! The little group of a kick for the crystals whose propagation reads more than the density:
//! DFT+U (shell occupations, complex Hermitian, completed without time reversal) and a meta-GGA
//! (the current density `j` that `tau~`, the `|j|^2` term and `F^j` read point by point).
//!
//! Silicon on a Gamma-centered mesh, solved with its symmetry, kicked once on the stars of the
//! field's little group and once on the whole mesh (same SCF, same tight corrector): the traces
//! must agree to round-off. The static response `N_dia e`, which both kernels measure at a fixed
//! field, is compared too. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::{silicon_scf, ScfTolerance, Solved};
use mandacaru_math::Context;
use mandacaru_periodic::{
    fields::{bloch_gradients, sym_polar_fields},
    node_map,
    optics::realtime::{prepare, propagate, CrystalRealTime, Request},
};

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

/// One kick on silicon of `functional` (with `hubbard`), propagated on the stars of the field's
/// little group and on the whole mesh: the largest differences of every trace, printed before they
/// are judged. With `measure` the adiabatic kernel measures `N_dia e` by self-consistency at a
/// static field for both models (two more solves of the field at each sign); without it the run
/// takes `N_dia e = 0` (the traces do not read it).
fn little_group_against_whole(
    label: &str,
    functional: &'static str,
    hubbard: Option<&str>,
    direction: [f64; 3],
    operations: usize,
    steps: usize,
    measure: bool,
) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mesh = mesh_of(hubbard);
    let solved = symmetric_silicon(&ctx, mesh, functional, hubbard);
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
    let scale = whole.corrected.iter().fold(0f64, |t, v| t.max(v.abs()));
    eprintln!(
        "{label}: {} of {} k-points, {} operations; largest |corrected| {scale:.3e}; reduced minus \
         whole: current {current:.2e}, corrected current {vector:.2e}, along {along:.2e}, corrected \
         {corrected:.2e}, energy {energy:.2e}, N_dia vector {statics:.2e} (measured: {}, {}); kick \
         energy {:.4e} / {:.4e}",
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
    assert!(reduced.kpoints < whole.kpoints, "the mesh was not reduced");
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
        [0., 0., 1.],
        4,
        2,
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
        [1., 0.3, 0.],
        2,
        2,
        false,
    );
}

#[test]
fn the_little_group_of_a_kick_reproduces_the_whole_mesh_with_a_meta_gga() {
    little_group_against_whole(
        "Si r2SCAN along z",
        "r2scan",
        None,
        [0., 0., 1.],
        8,
        4,
        true,
    );
}

#[test]
fn the_little_group_of_a_kick_off_the_axes_reproduces_the_whole_mesh_with_a_meta_gga() {
    little_group_against_whole(
        "Si r2SCAN along (1, 0.3, 0)",
        "r2scan",
        None,
        [1., 0.3, 0.],
        2,
        3,
        false,
    );
}

/// The spectral gradient of the scalar `field` on the crystal's grid, `[axis][node]`: the library's
/// Bloch gradient of one real function at Gamma.
fn gradient(c: &mandacaru_periodic::Crystal, field: &[f64]) -> Vec<f64> {
    let samples: Vec<mandacaru_math::C64> = field
        .iter()
        .map(|&v| mandacaru_math::C64::new(v, 0.))
        .collect();
    bloch_gradients(&c.context, &c.grid, [0.; 3], &samples, 1)
        .unwrap()
        .as_slice()
        .iter()
        .map(|v| v.re)
        .collect()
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
    let generic: Vec<f64> = (0..n)
        .map(|flat| {
            let a = flat / (shape[1] * shape[2]);
            let (b, d) = (flat / shape[2] % shape[1], flat % shape[2]);
            let phase = |i: usize, size: usize, shift: f64| {
                2. * std::f64::consts::PI * (i as f64 / size as f64 + shift)
            };
            phase(a, shape[0], 0.1).cos()
                + 0.7 * phase(b, shape[1], 0.3).sin()
                + 0.4 * (phase(d, shape[2], 0.2) + phase(a, shape[0], 0.)).cos()
                + 0.2 * phase(b, shape[1], 0.).cos() * phase(d, shape[2], 0.6).sin()
        })
        .collect();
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
    let error = prepared
        .propagate(&sampler, &request)
        .err()
        .expect("the run is refused");
    assert!(error.to_string().contains("point group"), "{error}");
}
