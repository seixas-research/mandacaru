//! The spinor (generalized Hartree-Fock) lane in float32 arithmetic: the MP2 natural spinors of a
//! spinor reference (`MeanField::<f32>::active_model` with `"method": "mp2"`), and the active
//! space whose degenerate clusters of spinors are turned into eigenvectors of the double group
//! (`"symmetry": true`, the signatures found by `spinor_irreps` in float32), against the same
//! quantities of the float64 reference of the same molecule.
//!
//! The two references are different SCF states (each converged in its own arithmetic), so each
//! quantity differs by the rounding of the orbitals as well as of the correlation. Each has its
//! bound in float32 epsilons times the largest float64 value of the quantity; the case prints
//! every measurement beside its bound.
use mandacaru_basis::Basis;
use mandacaru_math::storage::Precision;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::real::MolecularReal;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

/// The bounds in float32 epsilons of the largest float64 value of each quantity: the MP2
/// correlation energy, the natural pair occupations, the trace and constant of the active space,
/// and the unitarity violation of the irrep matrices. Measured on this molecule: 3.9, 0.9, 2.5
/// (the constant 0.4) and 24 epsilons; each bound is about four times the measurement.
const ENERGY_ULPS: f64 = 16.;
const OCCUPATION_ULPS: f64 = 8.;
const TRACE_ULPS: f64 = 16.;
const VIOLATION_ULPS: f64 = 96.;

fn bound(ulps: f64, scale: f64) -> f64 {
    ulps * f64::from(f32::EPSILON) * scale
}

const BASIS: &str = crate::basis_specs::GTO_MINIMAL;

/// A planar bent hydrogen chain of four atoms (Angstrom) on a coarse grid: its plane is a mirror
/// of the molecule, so the double group has a generator.
fn molecule() -> (Geometry, SpatialGrid) {
    let geometry = Geometry::new(
        vec![1; 4],
        vec![
            [3., 3., 1.95],
            [3., 3., 2.65],
            [3., 3.3, 3.35],
            [3., 3., 4.05],
        ],
        [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.9; 3], false, false).unwrap();
    (geometry, grid)
}

fn chain_float64(ctx: &Context) -> MolecularIntegrals<f64> {
    let (geometry, grid) = molecule();
    MolecularIntegrals::new(ctx, geometry, grid, BASIS, "spectral", Some(1e-10)).unwrap()
}

fn chain_float32(ctx: &Context) -> MolecularIntegrals<f32> {
    let (geometry, grid) = molecule();
    let basis = Basis::build(ctx, &geometry, BASIS).unwrap();
    let samples = basis.sample(ctx, &grid, Precision::Float32).unwrap();
    MolecularIntegrals::<f32>::build(
        ctx,
        (geometry, grid, basis),
        samples,
        ("spectral", Some(1e-10)),
    )
    .unwrap()
}

fn check(label: &str, measured: f64, scale: f64, ulps: f64) {
    let limit = bound(ulps, scale);
    println!(
        "float32 against float64 {label}: {measured:.3e} over {scale:.3e} ({:.1} epsilons), \
         bound {limit:.3e} ({ulps} epsilons)",
        measured / (f64::from(f32::EPSILON) * scale)
    );
    assert!(measured <= limit, "{label}: {measured:e} > {limit:e}");
}

#[test]
fn float32_spinor_mp2_and_the_double_group_active_space_are_the_float64_ones_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let wide = chain_float64(&ctx);
    let narrow = chain_float32(&ctx);
    let loose = ScfOptions {
        tolerance: 1e-6,
        ..ScfOptions::default()
    };
    let ghf64 = wide
        .mean_field("ghf", [2, 2], &ScfOptions::default())
        .unwrap();
    let ghf32 = narrow.mean_field("ghf", [2, 2], &loose).unwrap();
    assert!(ghf64.converged && ghf32.converged);

    // The MP2 natural spinors: the correlation energy and the natural pair occupations.
    let spec = r#"{"method": "mp2", "orbitals": 3}"#;
    let mp64 = ghf64.active_model(&wide, spec).unwrap();
    let mp32 = ghf32.active_model(&narrow, spec).unwrap();
    let (rot64, rot32) = (
        mp64.orbital_rotation.as_ref().unwrap(),
        mp32.orbital_rotation.as_ref().unwrap(),
    );
    assert!(rot64.correlation_energy < 0.);
    check(
        "spinor MP2 correlation energy (Ha)",
        (rot64.correlation_energy - f64::from(rot32.correlation_energy)).abs(),
        rot64.correlation_energy.abs(),
        ENERGY_ULPS,
    );
    assert_eq!(rot64.occupations.len(), rot32.occupations.len());
    let scale = rot64.occupations.iter().fold(0f64, |s, v| s.max(v.abs()));
    let worst = rot64
        .occupations
        .iter()
        .zip(&rot32.occupations)
        .fold(0f64, |d, (w, n)| d.max((w - f64::from(*n)).abs()));
    check(
        "spinor MP2 natural pair occupations",
        worst,
        scale,
        OCCUPATION_ULPS,
    );

    // The active space in the frame of the double group.
    let spec = r#"{"orbitals": 3, "symmetry": true}"#;
    let active64 = ghf64.active_model(&wide, spec).unwrap();
    let active32 = ghf32.active_model(&narrow, spec).unwrap();
    assert_eq!(active64.m, active32.m);
    let (irreps64, irreps32) = (
        active64.orbital_irreps.as_ref().expect("float64 irreps"),
        active32.orbital_irreps.as_ref().expect("float32 irreps"),
    );
    assert_eq!(irreps64.group, irreps32.group);
    assert!(irreps64.spinors && irreps32.spinors);
    assert_eq!(irreps64.generators, irreps32.generators);
    println!(
        "float32 spinor irreps: group {}, signatures found {} of {} (float64: {})",
        irreps32.group,
        irreps32.orbital.iter().flatten().count(),
        irreps32.orbital.len(),
        irreps64.orbital.iter().flatten().count(),
    );
    assert_eq!(
        irreps64.orbital.iter().flatten().count(),
        irreps32.orbital.iter().flatten().count()
    );
    check(
        "spinor irreps unitarity violation",
        irreps32.violation,
        1.,
        VIOLATION_ULPS,
    );
    let n = 2 * active64.m;
    let trace64: f64 = (0..n).map(|i| active64.one.as_slice()[i * n + i].re).sum();
    let trace32: f64 = (0..n)
        .map(|i| f64::from(active32.one.as_slice()[i * n + i].re))
        .sum();
    check(
        "spinor active one-body trace (Ha)",
        (trace64 - trace32).abs(),
        trace64.abs(),
        TRACE_ULPS,
    );
    check(
        "spinor active constant (Ha)",
        (active64.constant - f64::from(active32.constant)).abs(),
        active64.constant.abs(),
        TRACE_ULPS,
    );
}

/// Hydrogen bromide in NAO-AE SZ with scalar relativity and spin-orbit (Angstrom, 0.5 Angstrom
/// grid): `(converged, electronic energy, gradient)` of the spinor LDA in `R`.
fn hydrogen_bromide<R: MolecularReal + Into<f64>>() -> (bool, f64, Vec<f64>) {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let geometry = Geometry::new(
        vec![35, 1],
        vec![[4.0, 4.0, 4.0], [4.8, 4.9, 4.7]],
        [[8.8, 0., 0.], [0., 8.9, 0.], [0., 0., 8.7]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let step = 0.5 * 1.889_726_124_625_770_2;
    let grid = SpatialGrid::from_geometry(&geometry, [step; 3], false, false).unwrap();
    let spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"relativity":"scalar","spin_orbit":true}"#;
    let integrals =
        MolecularIntegrals::<R>::new_in(&ctx, geometry, grid, spec, "spectral", None).unwrap();
    let state = integrals
        .spinor_kohn_sham("lda", 36, &ScfOptions::default())
        .unwrap();
    let gradient = integrals.gradient(&state).unwrap();
    (
        state.converged,
        state.electronic_energy.into(),
        gradient
            .total
            .as_slice()
            .iter()
            .map(|&v| v.into())
            .collect(),
    )
}

/// The core levels of bromine (500 Ha) over a gap of 0.2 Ha put the noise of a plain float32
/// eigensolve above what the float32 SCF resolves: the refined pairs converge. With the long
/// point sums compensated, the float32 total of 2634 Ha is within the rounding of its last
/// digits (measured here: 1.3 epsilons of the energy, 1.9e-4 Ha/Bohr in the gradient).
#[test]
fn the_float32_spin_orbit_scf_of_hydrogen_bromide_converges_to_the_float64_state() {
    let (converged, wide, force) = hydrogen_bromide::<f64>();
    assert!(converged);
    let (converged, narrow, narrow_force) = hydrogen_bromide::<f32>();
    assert!(converged);
    let worst = force
        .iter()
        .zip(&narrow_force)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    println!("HBr spin-orbit: float64 {wide} float32 {narrow} force gap {worst:.2e}");
    check("electronic energy", (narrow - wide).abs(), wide.abs(), 8.);
    assert!(worst < 5e-4, "{force:?} {narrow_force:?}");
}

/// The PAW pair-correction terms of complex orbitals (the block `C^H L C` of an orbital
/// transformation, and `J`/`K` of a complex density) in float32 against float64, for a dense and
/// a centered leaf.
#[test]
fn float32_complex_pair_corrections_follow_float64() {
    use mandacaru_molecular::real::ComplexPairs;
    use mandacaru_paw::pair_leaves::PairFactor;
    use nalgebra::DMatrix;
    use num_complex::Complex;
    let m = 6;
    let dense = DMatrix::from_fn(m, m, |i, j| 1. / (1. + (i + j) as f64));
    let frame = DMatrix::from_fn(m, 2, |i, j| ((i * 3 + j) as f64).sin());
    let core = DMatrix::from_row_slice(2, 2, &[0.7, 0.2, 0.2, -0.4]);
    let wave = |i: usize, j: usize| {
        let angle = 0.37 * (i * 5 + j) as f64;
        Complex::new(angle.cos(), angle.sin())
    };
    let wide = DMatrix::from_fn(m, m, wave);
    let narrow = wide.map(|z| Complex::new(z.re as f32, z.im as f32));
    let density = (&wide + wide.adjoint()) * Complex::new(0.5, 0.);
    let narrow_density = density.map(|z| Complex::new(z.re as f32, z.im as f32));
    let close = |a: &DMatrix<Complex<f64>>, b: &DMatrix<Complex<f32>>| {
        let scale = a.iter().fold(0f64, |s, z| s.max(z.norm()));
        a.iter().zip(b.iter()).all(|(x, y)| {
            (x - Complex::new(f64::from(y.re), f64::from(y.im))).norm() < 2e-5 * scale
        })
    };
    for factor in [
        PairFactor::Dense(&dense),
        PairFactor::Centered {
            frame: &frame,
            core: &core,
        },
    ] {
        assert!(close(
            &f64::pair_block(factor, &wide, &wide),
            &f32::pair_block(factor, &narrow, &narrow)
        ));
        let (mut j, mut k) = (DMatrix::zeros(m, m), DMatrix::zeros(m, m));
        f64::add_pair_jk(factor, 0.3, &density, &mut j, &mut k);
        let (mut j32, mut k32) = (DMatrix::zeros(m, m), DMatrix::zeros(m, m));
        f32::add_pair_jk(factor, 0.3, &narrow_density, &mut j32, &mut k32);
        assert!(close(&j, &j32) && close(&k, &k32));
    }
}
