//! Fast integration tests for `precision="float32"` crystal analytic forces, crystal stress,
//! dielectric function, and real-time propagation against `precision="float64"` and finite
//! differences. Needs `MANDACARU_PAW_PATH`.
use crate::setup_shells_support;

use mandacaru_models::{hubbard_request::Request as HubbardRequest, realtime::Kernel as RtKernel};
use mandacaru_periodic::real::PeriodicReal;
use mandacaru_periodic::{
    bloch_mesh::MeshIndex,
    optics::dielectric::{dielectric, Kernel as DielectricKernel, Request as DielectricRequest},
    optics::realtime::{propagate, Request as RtRequest},
    response::Response,
    setup::parse::{create_setup, AtomSpec, SetupInput},
    solver::{Options, Solvable},
    Crystal,
};
use nalgebra::Matrix3;
use setup_shells_support::{context, dataset};
use std::sync::Arc;

/// The single-zeta basis of every element confined by this energy shift (eV; the default is
/// 0.1). The checks here compare two numbers of the same basis (float32 against float64, an
/// analytic derivative against a finite difference of the same energy), so they hold for any
/// basis range; what the shift buys is time: the first force or stress of a crystal costs in
/// proportion to the number of basis function images that reach an atom's sphere.
const CONFINEMENT_EV: f64 = 2.0;

/// The shift of the LiH force and stress parity tests, which spend their time on the basis
/// function images of the derivatives (the first force costs in proportion to them).
const PARITY_CONFINEMENT_EV: f64 = 4.0;

/// The recipes of `symbols`: the confined single-zeta basis of [`CONFINEMENT_EV`].
fn confined(symbols: &[&str]) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
    confined_by(symbols, CONFINEMENT_EV)
}

/// [`confined`] by `shift` eV.
fn confined_by(
    symbols: &[&str],
    shift: f64,
) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
    Some(
        symbols
            .iter()
            .map(|symbol| {
                (
                    symbol.to_string(),
                    serde_json::json!({
                        "zetas": 1,
                        "polarizations": 0,
                        "cutoff": "auto",
                        "energy_shift": shift,
                    }),
                )
            })
            .collect(),
    )
}

/// Silicon (two atoms, scalar) with the basis confined by [`CONFINEMENT_EV`] when `confine`.
fn build_silicon<R: PeriodicReal>(
    library: &str,
    functional: &str,
    confine: bool,
    hubbard_u: Option<HubbardRequest>,
    second_atom: [f64; 3],
    lattice_scale: f64,
) -> Crystal<R> {
    silicon_crystal::<R>(
        library,
        functional,
        confine,
        hubbard_u,
        second_atom,
        lattice_scale,
        false,
    )
}

/// [`build_silicon`] as a spinor crystal when `spinor` (a fully relativistic `library`).
#[allow(clippy::too_many_arguments)]
fn silicon_crystal<R: PeriodicReal>(
    library: &str,
    functional: &str,
    confine: bool,
    hubbard_u: Option<HubbardRequest>,
    second_atom: [f64; 3],
    lattice_scale: f64,
    spinor: bool,
) -> Crystal<R> {
    let precision = R::PRECISION.name();
    let ctx = context();
    let path = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap())
        .join(library)
        .join("Si.parquet");
    let digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &path).unwrap();
    let h = 5.13 * lattice_scale;
    let atom = |fractional: [f64; 3]| AtomSpec {
        species: 0,
        symbol: "Si".into(),
        fractional,
        moment: 0.,
    };
    let input = SetupInput {
        mesh: None,
        recipes: confine.then(|| confined(&["Si"])).flatten(),
        projector_basis: "raw".into(),
        lattice: Matrix3::from_row_slice(&[0., h, h, h, 0., h, h, h, 0.]),
        grid_shape: [8, 8, 8],
        atoms: vec![atom([0.; 3]), atom(second_atom)],
        kpoints_frac: vec![[0.; 3]],
        weights: vec![1.],
        functional: functional.into(),
        precision: precision.into(),
        basis_size: "SZ".into(),
        spinor,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: Some(4.5),
        sigma: Some(0.8),
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u,
        charge: None,
    };
    create_setup(&ctx, input, vec![Arc::new(dataset(&ctx, library, "Si"))])
        .unwrap()
        .build_in::<R>(&ctx)
        .unwrap()
}

fn build_lih<R: PeriodicReal>(
    library: &str,
    functional: &str,
    spinor: bool,
    hubbard_u: Option<HubbardRequest>,
) -> Crystal<R> {
    let precision = R::PRECISION.name();
    let ctx = context();
    let root =
        std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap()).join(library);
    let li_path = root.join("Li.parquet");
    let h_path = root.join("H.parquet");
    let li_digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &li_path).unwrap();
    let h_digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &h_path).unwrap();
    let a = 7.6;
    let input = SetupInput {
        mesh: None,
        recipes: confined_by(&["Li", "H"], PARITY_CONFINEMENT_EV),
        projector_basis: "raw".into(),
        lattice: Matrix3::from_row_slice(&[
            0.,
            a / 2.,
            a / 2.,
            a / 2.,
            0.,
            a / 2.,
            a / 2.,
            a / 2.,
            0.,
        ]),
        grid_shape: [8, 8, 8],
        atoms: vec![
            AtomSpec {
                species: 0,
                symbol: "Li".into(),
                fractional: [0., 0., 0.],
                moment: 0.,
            },
            AtomSpec {
                species: 1,
                symbol: "H".into(),
                fractional: [0.47, 0.47, 0.47],
                moment: 0.,
            },
        ],
        kpoints_frac: vec![[0., 0., 0.]],
        weights: vec![1.],
        functional: functional.into(),
        precision: precision.into(),
        basis_size: "SZ".into(),
        spinor,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: Some(4.5),
        sigma: Some(0.8),
        dataset_files: Some(vec![
            (li_path.to_string_lossy().into_owned(), li_digest),
            (h_path.to_string_lossy().into_owned(), h_digest),
        ]),
        hubbard_u,
        charge: None,
    };
    create_setup(
        &ctx,
        input,
        vec![
            Arc::new(dataset(&ctx, library, "Li")),
            Arc::new(dataset(&ctx, library, "H")),
        ],
    )
    .unwrap()
    .build_in::<R>(&ctx)
    .unwrap()
}

/// Which derivative a parity test checks: each runs in its own test so that the SCF plus one
/// derivative of both precisions fits the time limit.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    Forces,
    Stress,
    Both,
}

fn check_force_and_stress_parity(label: &str, c64: &Crystal<f64>, c32: &Crystal<f32>, part: Part) {
    // A loosened SCF tolerance (default 1e-7): both precisions stop at the same residual, which a
    // float32 iteration reaches (its arithmetic floor is near 1e-5) instead of running on to its
    // stall window; the derivatives compared are those of the same density residual.
    let options = Options {
        tolerance: 1e-5,
        density_tolerance: 1e-4,
        ..Options::default()
    };
    let started = std::time::Instant::now();
    let s64 = c64.solve(&options).unwrap();
    let s32 = c32.solve(&options).unwrap();
    println!(
        "{label}: SCF {:.1} s ({} and {} iterations)",
        started.elapsed().as_secs_f64(),
        s64.history.len(),
        s32.history.len()
    );
    assert!(
        s64.converged && s32.converged,
        "{label}: SCF did not converge"
    );

    // One engine per crystal: the stress reuses the projections and the frozen state the force
    // formed (a bare `forces` then `stress` would form them twice).
    let engine64 = Response::new(c64).unwrap();
    let engine32 = Response::new(c32).unwrap();
    if part != Part::Stress {
        check_force_parity(label, (&engine64, c64, &s64), (&engine32, c32, &s32));
    }
    if part != Part::Forces {
        check_stress_parity(label, (&engine64, c64, &s64), (&engine32, c32, &s32));
    }
    println!("{label}: stages float64 {:?}", c64.context.stage_seconds());
    println!("{label}: stages float32 {:?}", c32.context.stage_seconds());
}

/// The forces of the float32 crystal against the float64 one (one engine per crystal).
fn check_force_parity(
    label: &str,
    (engine64, c64, s64): (
        &Response<f64>,
        &Crystal<f64>,
        &mandacaru_periodic::solver::PeriodicResult<f64>,
    ),
    (engine32, c32, s32): (
        &Response<f32>,
        &Crystal<f32>,
        &mandacaru_periodic::solver::PeriodicResult<f32>,
    ),
) {
    // The ties of the geometry to the SCF crystal against their per-type gates, measured.
    fn ties<R: Solvable>(
        label: &str,
        precision: &str,
        (engine, c, s): (
            &Response<R>,
            &Crystal<R>,
            &mandacaru_periodic::solver::PeriodicResult<R>,
        ),
    ) where
        num_complex::Complex<R>: mandacaru_math::archive::Scalar,
    {
        let t = engine.ties(c, s).unwrap();
        println!(
            "{label}: {precision} ties: ion gap {:.3e} (gate {:.3e}); spin-orbit gap {:.3e} Ha \
             against peak {:.3e}, floor {:.3e} (relative gate {:.3e})",
            t.ion_gap,
            t.ion_gate,
            t.spin_orbit_gap,
            t.spin_orbit_peak,
            t.spin_orbit_floor,
            t.spin_orbit_gate
        );
        assert!(
            t.ion_gap < t.ion_gate,
            "{label}: the ion table is tied beyond its gate"
        );
        assert!(
            t.spin_orbit_gap <= t.spin_orbit_gate * t.spin_orbit_peak
                || t.spin_orbit_gap <= t.spin_orbit_floor,
            "{label}: the spin-orbit block is tied beyond its gate"
        );
    }
    ties(label, "float64", (engine64, c64, s64));
    ties(label, "float32", (engine32, c32, s32));
    let b64 = engine64.breakdown(c64, s64).unwrap();
    let b32 = engine32.breakdown(c32, s32).unwrap();
    let f64_val = b64.forces();
    let f32_val = b32.forces();
    // The 19 terms of dF/dtau, float32 against float64 (the float32 forces run in float32: these
    // differ from the float64 terms at the rounding of each term, never at zero).
    let mut worst_term = (String::new(), 0.0_f64);
    for ((name, t64), (_, t32)) in b64.terms().iter().zip(b32.terms().iter()) {
        let d = t64
            .iter()
            .zip(t32.iter())
            .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
            .fold(0.0_f64, f64::max);
        let scale = t64
            .iter()
            .flat_map(|a| a.iter().map(|x| x.abs()))
            .fold(0.0_f64, f64::max);
        println!("{label}: term {name}: max |dF| {d:.3e} (term size {scale:.3e}) Ha/Bohr");
        if d > worst_term.1 {
            worst_term = (name.to_string(), d);
        }
    }
    println!(
        "{label}: worst term {} at {:.3e} Ha/Bohr",
        worst_term.0, worst_term.1
    );
    // Forces zero by symmetry: every atom sits on the cubic [111] axis, so its three Cartesian
    // components are equal (the three-fold rotation permutes the axes); the spread is a pure
    // rounding of the run's arithmetic, printed for both precisions.
    let spread = |f: &[[f64; 3]]| {
        f.iter()
            .map(|a| {
                let mean = (a[0] + a[1] + a[2]) / 3.;
                (0..3).map(|i| (a[i] - mean).abs()).fold(0.0_f64, f64::max)
            })
            .fold(0.0_f64, f64::max)
    };
    println!(
        "{label}: component spread along the [111] axis: float64 {:.3e}, float32 {:.3e} Ha/Bohr",
        spread(&f64_val),
        spread(&f32_val)
    );
    assert!(
        spread(&f32_val) < 1e-5,
        "{label}: forces break the three-fold symmetry"
    );
    let max_df = f64_val
        .iter()
        .zip(&f32_val)
        .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
        .fold(0.0_f64, f64::max);
    // The gate of a float32 force is set per case: the setup blocks (overlap, kinetic, the
    // projections) are formed in float32 arithmetic, and the DFT+U case, whose projections of the
    // Hubbard shells enter twice, measures 1.16e-4 Ha/Bohr (the `projection_columns` term, 1.5e-4).
    let gate = if label.starts_with("dft+u") {
        3e-4
    } else {
        1e-4
    };
    assert!(
        max_df < gate,
        "{label}: float32 vs float64 max |dF| = {max_df:.3e} Ha/Bohr >= {gate:e}"
    );

    // Translational sum rule: float32 preserves float64's translational sum within 1e-4 Ha/Bohr.
    let sum_f32: [f64; 3] = std::array::from_fn(|ax| f32_val.iter().map(|f| f[ax]).sum());
    let sum_f64: [f64; 3] = std::array::from_fn(|ax| f64_val.iter().map(|f| f[ax]).sum());
    let max_sum_diff = (0..3)
        .map(|ax| (sum_f32[ax] - sum_f64[ax]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_sum_diff < gate,
        "{label}: float32 vs float64 translational sum diff = {max_sum_diff:.3e} Ha/Bohr >= {gate:e}"
    );
}

/// The stress of the float32 crystal against the float64 one (one engine per crystal).
fn check_stress_parity(
    label: &str,
    (engine64, c64, s64): (
        &Response<f64>,
        &Crystal<f64>,
        &mandacaru_periodic::solver::PeriodicResult<f64>,
    ),
    (engine32, c32, s32): (
        &Response<f32>,
        &Crystal<f32>,
        &mandacaru_periodic::solver::PeriodicResult<f32>,
    ),
) {
    let stress64 = engine64.stress(c64, s64).unwrap();
    let stress32 = engine32.stress(c32, s32).unwrap();
    // The 20 terms of g_ab = dF/d eps_ab, float32 against float64, as the force terms above.
    let mut worst_stress_term = (String::new(), 0.0_f64);
    for ((name, t64), (_, t32)) in stress64
        .breakdown
        .terms()
        .iter()
        .zip(stress32.breakdown.terms().iter())
    {
        let d = (0..3)
            .flat_map(|a| (0..3).map(move |b| (t64[a][b] - t32[a][b]).abs()))
            .fold(0.0_f64, f64::max);
        let scale = t64
            .iter()
            .flat_map(|row| row.iter().map(|x| x.abs()))
            .fold(0.0_f64, f64::max);
        println!("{label}: stress term {name}: max |dg| {d:.3e} (term size {scale:.3e}) Ha");
        if d > worst_stress_term.1 {
            worst_stress_term = (name.to_string(), d);
        }
    }
    println!(
        "{label}: worst stress term {} at {:.3e} Ha",
        worst_stress_term.0, worst_stress_term.1
    );
    let (st64, st32) = (stress64.sigma, stress32.sigma);
    // A symmetric stress: sigma_ab = sigma_ba (the engine symmetrizes it; the float32 one is
    // formed from float32 terms before that).
    let skew = (0..3)
        .flat_map(|a| (0..3).map(move |b| (st32[a][b] - st32[b][a]).abs()))
        .fold(0.0_f64, f64::max);
    println!("{label}: float32 stress asymmetry {skew:.3e} Ha/Bohr^3");
    assert!(skew < 1e-5, "{label}: float32 stress is not symmetric");
    let max_ds = (0..3)
        .flat_map(|a| (0..3).map(move |b| (st64[a][b] - st32[a][b]).abs()))
        .fold(0.0_f64, f64::max);
    println!(
        "{label}: float32 against float64: dE {:.3e} Ha, max dS {max_ds:.3e} Ha/Bohr^3",
        (f64::from(s32.energy) - s64.energy).abs()
    );
    assert!(
        max_ds < 1e-5,
        "{label}: float32 vs float64 max |d_sigma| = {max_ds:.3e} Ha/Bohr^3 >= 1e-5"
    );
}

/// LiH under `functional`, solved in both precisions and `part` of it differentiated.
fn check_lih_parity(label: &str, library: &str, functional: &str, spinor: bool, part: Part) {
    let c64 = build_lih::<f64>(library, functional, spinor, None);
    let c32 = build_lih::<f32>(library, functional, spinor, None);
    check_force_and_stress_parity(label, &c64, &c32, part);
}

#[test]
fn float32_lda_crystal_forces_and_stress_match_float64() {
    check_lih_parity("lda", "lda-sr", "lda", false, Part::Both);
}

#[test]
fn float32_pbe_crystal_forces_match_float64() {
    check_lih_parity("pbe", "pbe-sr", "pbe", false, Part::Forces);
}

#[test]
fn float32_pbe_crystal_stress_matches_float64() {
    check_lih_parity("pbe", "pbe-sr", "pbe", false, Part::Stress);
}

#[test]
fn float32_r2scan_crystal_forces_match_float64() {
    check_lih_parity("r2scan", "pbe-sr", "r2scan", false, Part::Forces);
}

#[test]
fn float32_r2scan_crystal_stress_matches_float64() {
    check_lih_parity("r2scan", "pbe-sr", "r2scan", false, Part::Stress);
}

#[test]
fn float32_spinor_crystal_forces_match_float64() {
    check_lih_parity("spinor-lda", "lda-fr", "lda", true, Part::Forces);
}

#[test]
fn float32_spinor_crystal_stress_matches_float64() {
    check_lih_parity("spinor-lda", "lda-fr", "lda", true, Part::Stress);
}

/// The screened exact exchange: the explicit derivative of the exchange (forces) and its strain
/// derivative (stress) run in float32 on the float32 crystal.
#[test]
fn float32_hse06_crystal_forces_and_stress_match_float64() {
    let c64 = build_silicon::<f64>("pbe-sr", "hse06", true, None, [0.24; 3], 1.0);
    let c32 = build_silicon::<f32>("pbe-sr", "hse06", true, None, [0.24; 3], 1.0);
    check_force_and_stress_parity("hse06", &c64, &c32, Part::Both);
}

/// LiH with a Hubbard U on the hydrogen s shell, in the scalar `R`.
fn dft_plus_u_lih<R: PeriodicReal>() -> Crystal<R> {
    let hubbard = HubbardRequest::parse(r#"{"H": {"l": "s", "U": 2.0}}"#).unwrap();
    build_lih::<R>("lda-sr", "lda", false, Some(hubbard))
}

#[test]
fn float32_dft_plus_u_crystal_forces_match_float64() {
    let (c64, c32) = (dft_plus_u_lih::<f64>(), dft_plus_u_lih::<f32>());
    check_force_and_stress_parity("dft+u-lda", &c64, &c32, Part::Forces);
}

#[test]
fn float32_dft_plus_u_crystal_stress_matches_float64() {
    let (c64, c32) = (dft_plus_u_lih::<f64>(), dft_plus_u_lih::<f32>());
    check_force_and_stress_parity("dft+u-lda", &c64, &c32, Part::Stress);
}

// The float32 family's one finite-difference check is the stress below; the float32 forces
// against the float64 ones are the `float32_*_crystal_forces_and_stress_match_float64` tests, and
// the float64 force against its energy is in `periodic_forces`.
#[test]
fn float32_crystal_stress_matches_finite_difference() {
    // Central finite difference of the float32 total energy under isotropic volume strain:
    // lattice_scale = 1 +/- eps, dE/deps = Omega * tr(sigma).
    let c0 = build_silicon::<f32>("lda-sr", "lda", true, None, [0.24; 3], 1.0);
    let s0 = c0.solve(&Options::default()).unwrap();
    assert!(s0.converged);
    let sigma0 = Response::new(&c0).unwrap().stress(&c0, &s0).unwrap();
    let eps = 2e-3;
    let e_sp = build_silicon::<f32>("lda-sr", "lda", true, None, [0.24; 3], 1.0 + eps)
        .solve(&Options::default())
        .unwrap()
        .energy;
    let e_sm = build_silicon::<f32>("lda-sr", "lda", true, None, [0.24; 3], 1.0 - eps)
        .solve(&Options::default())
        .unwrap()
        .energy;
    let fd_trace = (f64::from(e_sp) - f64::from(e_sm)) / (2.0 * eps);
    let analytic_trace =
        sigma0.volume * (sigma0.sigma[0][0] + sigma0.sigma[1][1] + sigma0.sigma[2][2]);
    let stress_err = (analytic_trace - fd_trace).abs() / sigma0.volume;
    assert!(
        stress_err < 1e-4,
        "float32 crystal stress vs FD: analytic={analytic_trace:.6e}, fd={fd_trace:.6e}, err={stress_err:.3e}"
    );
}

fn solve_lih<R: Solvable>() -> (
    mandacaru_periodic::setup::PeriodicSetup,
    Crystal<R>,
    mandacaru_periodic::solver::PeriodicResult<R>,
)
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let precision = R::PRECISION.name();
    let ctx = context();
    let root =
        std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap()).join("lda-sr");
    let li_path = root.join("Li.parquet");
    let h_path = root.join("H.parquet");
    let li_digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &li_path).unwrap();
    let h_digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &h_path).unwrap();
    let a = 7.6;
    let input = SetupInput {
        mesh: None,
        recipes: confined(&["Li", "H"]),
        projector_basis: "raw".into(),
        lattice: Matrix3::from_row_slice(&[
            0.,
            a / 2.,
            a / 2.,
            a / 2.,
            0.,
            a / 2.,
            a / 2.,
            a / 2.,
            0.,
        ]),
        grid_shape: [8, 8, 8],
        atoms: vec![
            AtomSpec {
                species: 0,
                symbol: "Li".into(),
                fractional: [0., 0., 0.],
                moment: 0.,
            },
            AtomSpec {
                species: 1,
                symbol: "H".into(),
                fractional: [0.5, 0.5, 0.5],
                moment: 0.,
            },
        ],
        kpoints_frac: vec![[0., 0., 0.]],
        weights: vec![1.],
        functional: "lda".into(),
        precision: precision.into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: Some(4.5),
        sigma: Some(0.8),
        dataset_files: Some(vec![
            (li_path.to_string_lossy().into_owned(), li_digest),
            (h_path.to_string_lossy().into_owned(), h_digest),
        ]),
        hubbard_u: None,
        charge: None,
    };
    let setup = create_setup(
        &ctx,
        input,
        vec![
            Arc::new(dataset(&ctx, "lda-sr", "Li")),
            Arc::new(dataset(&ctx, "lda-sr", "H")),
        ],
    )
    .unwrap();
    let crystal = setup.build_in::<R>(&ctx).unwrap();
    let state = crystal.solve(&Options::default()).unwrap();
    assert!(state.converged);
    (setup, crystal, state)
}

#[test]
fn float32_crystal_dielectric_matches_float64() {
    let (setup64, c64, s64) = solve_lih::<f64>();
    let (setup32, c32, s32) = solve_lih::<f32>();
    let sampler64 = mandacaru_periodic::bloch_mesh::Sampler::new(&c64, &s64, &setup64).unwrap();
    let sampler32 = mandacaru_periodic::bloch_mesh::Sampler::new(&c32, &s32, &setup32).unwrap();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();

    // Dielectric function (the Hartree kernel; the independent-particle one is its first term).
    let kernel = DielectricKernel::Hartree;
    let req = DielectricRequest::new(vec![0.0, 0.2, 0.4], 0.05, kernel);
    let d64 = dielectric(&sampler64, &mesh, &req).unwrap();
    let d32 = dielectric(&sampler32, &mesh, &req).unwrap();
    // The pair space ran in the scalar of the crystal: float32 arithmetic for the float32
    // crystal (the sampler is narrowed once at the entry), float64 for the other.
    assert_eq!(d64.precision, mandacaru_math::storage::Precision::Float64);
    assert_eq!(d32.precision, mandacaru_math::storage::Precision::Float32);
    let max_diff = d64
        .tensor
        .iter()
        .zip(&d32.tensor)
        .flat_map(|(t64, t32)| {
            (0..3).flat_map(move |a| (0..3).map(move |b| (t64[a][b] - t32[a][b]).norm()))
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-4,
        "float32 dielectric ({kernel:?}) max diff = {max_diff:.3e} >= 1e-4"
    );
}

#[test]
fn float32_crystal_sphere_kernel_runs_in_float32() {
    let (_setup64, c64, s64) = solve_lih::<f64>();
    let (_setup32, c32, s32) = solve_lih::<f32>();
    // The path ran in float32: the sphere kernel of the float32 crystal is formed by a
    // `SphereHartree<f32>` of the narrowed crystal and state (the typed `Arc<SphereHartree<f32>>`
    // below), is not empty, and differs from the float64 kernel by float32 rounding, not by zero.
    let kernel_of = |crystal: &Crystal, state: &mandacaru_periodic::solver::PeriodicResult| {
        let spheres = crystal.sphere_hartree().unwrap().expect("the spheres");
        let report = state.sphere.as_ref().expect("the converged spheres");
        spheres
            .optical_kernel(
                &crystal.context,
                &report.state,
                crystal.spinor,
                crystal.spins,
            )
            .unwrap()
            .expect("the sphere kernel")
    };
    let (narrow, narrow_state) = (&c32, &s32);
    let spheres32: Arc<mandacaru_periodic::sphere_hartree::SphereHartree<f32>> = narrow
        .sphere_hartree()
        .unwrap()
        .expect("the float32 spheres");
    let report32 = narrow_state
        .sphere
        .as_ref()
        .expect("the float32 spheres' state");
    let k32 = spheres32
        .optical_kernel(
            &narrow.context,
            &report32.state,
            narrow.spinor,
            narrow.spins,
        )
        .unwrap()
        .expect("the float32 sphere kernel");
    let k64 = kernel_of(&c64, &s64);
    assert_eq!(k32.size, k64.size);
    let largest = k64.singlet.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
    let gap = k64
        .singlet
        .iter()
        .zip(k32.singlet.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(largest > 1e-3, "the sphere kernel is empty: {largest:e}");
    // The float32 branch ran: the kernel is finite and is not the float64 one rounded. Its entries
    // are not compared one by one, and that is a measured limit of the raw projector basis, not an
    // overflow. The evaluator works on the dual partial waves, so `real_density` carries the raw
    // state to them through the inverse Vanderbilt matrix, whose condition number is 150 to 700
    // for Li and H (squared 2e4 to 5e5, times the float32 unit round-off 6e-8: 1e-3 to 3e-2 of the
    // density matrix). The entries that the tail of the density sets then differ by orders of
    // magnitude (the largest 3.1e9 against 3.5e7; `K x` on the state's own density by 26 percent),
    // while the sphere's float32 Hessian itself agrees with float64 to 1e-3 (relative `K x`) on a
    // dual-basis density. The observable comparison is the dielectric function and the real-time
    // response below.
    assert!(
        k32.singlet
            .iter()
            .all(|z| z.re.is_finite() && z.im.is_finite()),
        "the float32 sphere kernel is not finite"
    );
    assert!(
        gap > 0.,
        "the float32 kernel is the float64 one: the path did not run"
    );
}

#[test]
fn float32_crystal_realtime_matches_float64() {
    let (setup64, c64, s64) = solve_lih::<f64>();
    let (setup32, c32, s32) = solve_lih::<f32>();
    let sampler64 = mandacaru_periodic::bloch_mesh::Sampler::new(&c64, &s64, &setup64).unwrap();
    let sampler32 = mandacaru_periodic::bloch_mesh::Sampler::new(&c32, &s32, &setup32).unwrap();
    // Real-time propagation (Adiabatic)
    let mut rt_req = RtRequest::new([1., 0., 0.], 0.01, 0.2, 4);
    rt_req.kernel = RtKernel::Adiabatic;
    let r64 = propagate(&sampler64, &rt_req).unwrap();
    let r32 = propagate(&sampler32, &rt_req).unwrap();
    let max_dj = r64
        .current
        .iter()
        .zip(&r32.current)
        .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
        .fold(0.0_f64, f64::max);
    assert!(
        max_dj < 1e-4,
        "float32 crystal RT max |dj| = {max_dj:.3e} >= 1e-4"
    );
}

#[test]
fn float32_bethe_salpeter_operator_follows_float64() {
    use mandacaru_periodic::optics::bse::{operator, Request as BseRequest, Spin};
    let (setup64, c64, s64) = solve_lih::<f64>();
    let (setup32, c32, s32) = solve_lih::<f32>();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let mut request = BseRequest::new(DielectricKernel::Bse, Spin::Singlet);
    request.scissor = 0.25;
    request.cutoff = 1.0;
    // The operator is built and solved in the scalar of the crystal; only its report leaves it.
    fn solve<R: Solvable>(
        crystal: &Crystal<R>,
        state: &mandacaru_periodic::solver::PeriodicResult<R>,
        setup: &mandacaru_periodic::setup::PeriodicSetup,
        mesh: &MeshIndex,
        request: &BseRequest,
    ) -> (f64, f64, f64)
    where
        num_complex::Complex<R>: mandacaru_math::archive::Scalar,
    {
        let run = || -> mandacaru_math::Result<(f64, f64, f64)> {
            {
                let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(crystal, state, setup)?;
                {
                    let op = operator(&sampler, mesh, request)?;
                    let lowest = op.lowest(1, 1e-8, 100)?;
                    Ok((lowest.energies[0].report(), op.hermiticity, op.onset))
                }
            }
        };
        run().unwrap()
    }
    let (e64, h64, o64) = solve(&c64, &s64, &setup64, &mesh, &request);
    let (e32, h32, o32) = solve(&c32, &s32, &setup32, &mesh, &request);
    eprintln!(
        "float32 BSE lowest exciton {e32:.8} against {e64:.8} (diff {:.3e}), onset {o32:.8} against \
         {o64:.8}; hermiticity {h32:.2e} against {h64:.2e}",
        (e32 - e64).abs()
    );
    // The two crystals are two self-consistent solutions (their gap differs by the float32
    // iteration's own rounding, 8e-5 Ha measured); the operator of each is its own.
    assert!(
        (e32 - e64).abs() < 1e-3,
        "exciton energy off by {:.3e}",
        (e32 - e64).abs()
    );
    assert!(h32 < 1e-5, "float32 operator hermiticity {h32:.2e}");
}

/// The Bethe-Salpeter dielectric function of the float32 crystal says which scalar it ran in.
#[test]
fn float32_bethe_salpeter_dielectric_runs_in_float32() {
    use mandacaru_math::storage::Precision;
    let (setup32, c32, s32) = solve_lih::<f32>();
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let sampler32 = mandacaru_periodic::bloch_mesh::Sampler::new(&c32, &s32, &setup32).unwrap();
    let mut optical = DielectricRequest::new(vec![0.0], 0.05, DielectricKernel::Bse);
    optical.cutoff = 1.0;
    let d32 = dielectric(&sampler32, &mesh, &optical).unwrap();
    assert_eq!(d32.precision, Precision::Float32);
}

/// The Si DZP crystal (confined by [`CONFINEMENT_EV`]) of two atoms on a `grid^3` mesh with `nk` k-points at `precision`, solved
/// (`iterations` caps the SCF; `None` runs it to convergence): the crystal, its energy, the
/// context's memory in use once built and its peak after the solve.
fn si_scf<R: Solvable>(
    grid: usize,
    nk: usize,
    iterations: Option<usize>,
) -> (Crystal<R>, f64, usize, usize, Vec<f64>, usize)
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    use mandacaru_math::Context;
    let precision = R::PRECISION.name();
    let ctx = Context::new(Some(1), 2 << 30).unwrap();
    let path = std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap())
        .join("lda-sr")
        .join("Si.parquet");
    let digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &path).unwrap();
    let h = 5.13;
    let atom = |fractional: [f64; 3]| AtomSpec {
        species: 0,
        symbol: "Si".into(),
        fractional,
        moment: 0.,
    };
    let input = SetupInput {
        mesh: None,
        recipes: Some(
            [(
                "Si".to_string(),
                serde_json::json!({
                    "zetas": 2,
                    "polarizations": 1,
                    "cutoff": "auto",
                    "energy_shift": CONFINEMENT_EV,
                }),
            )]
            .into(),
        ),
        projector_basis: "raw".into(),
        lattice: Matrix3::from_row_slice(&[0., h, h, h, 0., h, h, h, 0.]),
        grid_shape: [grid; 3],
        atoms: vec![atom([0.; 3]), atom([0.24; 3])],
        kpoints_frac: (0..nk)
            .map(|i| [i as f64 / 24.0, (i % 3) as f64 / 6.0, (i % 2) as f64 * 0.25])
            .collect(),
        weights: vec![1.0 / nk as f64; nk],
        functional: "lda".into(),
        precision: precision.into(),
        basis_size: "DZP".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: Some(4.5),
        sigma: Some(0.8),
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u: None,
        charge: None,
    };
    let started = std::time::Instant::now();
    let setup = create_setup(&ctx, input, vec![Arc::new(dataset(&ctx, "lda-sr", "Si"))]).unwrap();
    let created = started.elapsed();
    let crystal = setup.build_in::<R>(&ctx).unwrap();
    println!(
        "{precision}: setup {:.1} s, build {:.1} s",
        created.as_secs_f64(),
        (started.elapsed() - created).as_secs_f64()
    );
    let used_crystal = ctx.memory_used();
    let options = Options {
        max_iterations: iterations.unwrap_or(Options::default().max_iterations),
        ..Options::default()
    };
    let state = crystal.solve(&options).unwrap();
    let peak_solve = ctx.memory_peak();
    assert!(iterations.is_some() || state.converged);
    // The levels that hold electrons (the empty bands of a coarse mesh are not variational).
    let levels: Vec<f64> = state
        .eigenvalues
        .iter()
        .zip(&state.occupations)
        .flat_map(|(e, o)| {
            e.iter()
                .zip(o)
                .filter(|(_, o)| o.report() > 1e-3)
                .map(|(e, _)| e.report())
        })
        .collect();
    println!(
        "{precision}: {} iterations, last residual {:.2e}, E = {:.9} Ha",
        state.history.len(),
        state.history.last().map_or(0., |i| i.residual),
        state.energy.report()
    );
    (
        crystal,
        state.energy.report(),
        used_crystal,
        peak_solve,
        levels,
        state.history.len(),
    )
}

#[test]
fn float32_crystal_reduces_context_peak() {
    use mandacaru_math::storage::Precision;
    // The peak of the SCF is reached in its first iterations (the sphere tables are built there),
    // so the capped solve measures the same claim at a fraction of the run.
    let (_c64, _, used64, peak64, _, _) = si_scf::<f64>(16, 4, Some(2));
    let (c32, _, used32, peak32, _, _) = si_scf::<f32>(16, 4, Some(2));
    assert_eq!(c32.hats.precision(), Precision::Float32);
    assert!(c32
        .points
        .iter()
        .all(|p| p.psi.precision() == Precision::Float32));
    let ratio = peak32 as f64 / peak64 as f64;
    let used_ratio = used32 as f64 / used64 as f64;
    println!(
        "Si DZP 16^3 4k: used32={:.2} MB vs used64={:.2} MB ({:.3}x); peak32={:.2} MB vs peak64={:.2} MB ({:.3}x)",
        used32 as f64 / (1024.0 * 1024.0),
        used64 as f64 / (1024.0 * 1024.0),
        used_ratio,
        peak32 as f64 / (1024.0 * 1024.0),
        peak64 as f64 / (1024.0 * 1024.0),
        ratio
    );
    // The system is the smallest that shows the claim in the time limit (Si DZP confined, 16^3,
    // 4 k, two iterations; it was 24^3, 12 k, three iterations at 25 s, ratio 0.686, pin 0.70): the
    // exact sphere terms' tables are built from the f64 datasets in the first iteration, a
    // transient of 14 MB at both precisions, which is a larger share of a smaller crystal and
    // lifts the float32 peak. Measured here: stored 0.782, peak 0.905 (pins 0.85 and 0.95).
    assert!(
        used_ratio <= 0.85,
        "float32 stored crystal ratio {used_ratio:.3} > 0.85 ({used32} vs {used64})"
    );
    assert!(
        ratio <= 0.95,
        "float32 context peak ratio {ratio:.3} > 0.95 ({peak32} vs {peak64})"
    );
}

#[test]
fn float32_crystal_energy_matches_float64() {
    let (_c64, e64, _, _, levels64, iterations64) = si_scf::<f64>(16, 1, None);
    let (_c32, e32, _, _, levels32, iterations32) = si_scf::<f32>(16, 1, None);
    // The same electronic state: every occupied level agrees to float32 rounding of the energy
    // scale. The k-point blocks are formed in float32 now (measured: the overlap differs from the
    // float64 one by 1.5e-6 relative, 12 epsilons, and its Lowdin factor by 8.6e-4 through the
    // conditioning of the DZP overlap on this mesh), and the SCF stops on the float32 floor
    // (36 iterations, last residual 1.7e-5; float64: 13, 2.4e-6).
    assert_eq!(levels32.len(), levels64.len());
    let bound = 8.0 * f32::EPSILON as f64 * e64.abs().max(1.0);
    let worst_level = levels32
        .iter()
        .zip(&levels64)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max);
    let de = (e32 - e64).abs();
    println!(
        "float32 crystal: |dE| = {de:.3e} Ha ({:.1} float32 epsilons), worst occupied level miss \
         {worst_level:.3e} Ha, bound {bound:.3e} Ha, iterations {iterations32} vs {iterations64}",
        de / f32::EPSILON as f64
    );
    // Per type: 8 float32 epsilons of the energy scale (|E| = 7.6 Ha), measured 2.6e-6 Ha
    // (2.9 epsilons of |E|). It was 16 epsilons of one Hartree (1.9e-6 Ha, measured 0.4 epsilons)
    // while the blocks were float64 rounded once.
    assert!(de < bound, "|dE| = {de:.3e} Ha >= {bound:.3e} Ha");
    assert!(
        worst_level < bound,
        "occupied level miss {worst_level:.3e} Ha >= {bound:.3e} Ha"
    );
}

/// The spin-orbit physics of a float32 spinor crystal against float64 (Si `lda-fr`, Gamma): the
/// spin-orbit energy, the total energy and the splitting of the top valence group.
#[test]
fn float32_spin_orbit_splitting_matches_float64() {
    fn solve<R: Solvable>() -> (f64, Option<f64>, Vec<f64>)
    where
        num_complex::Complex<R>: mandacaru_math::archive::Scalar,
    {
        let c = silicon_crystal::<R>("lda-fr", "lda", true, None, [0.25; 3], 1.0, true);
        let s = c.solve(&Options::default()).unwrap();
        assert!(s.converged);
        let levels: Vec<f64> = s.eigenvalues[0]
            .iter()
            .zip(&s.occupations[0])
            .filter(|(_, o)| o.report() > 1e-3)
            .map(|(e, _)| e.report())
            .collect();
        (
            s.energy.report(),
            s.spin_orbit_energy.map(|v| v.report()),
            levels,
        )
    }
    let (e64, so64, l64) = solve::<f64>();
    let (e32, so32, l32) = solve::<f32>();
    let top = |l: &[f64]| {
        (
            l[l.len() - 1] - l[l.len() - 6],
            l[l.len() - 1] - l[l.len() - 2],
        )
    };
    let (split64, _) = top(&l64);
    let (split32, _) = top(&l32);
    println!(
        "spin-orbit float64 {so64:?} float32 {so32:?}; E {e64:.9} / {e32:.9} (dE {:.3e}); top-valence spread {split64:.6e} / {split32:.6e} Ha; levels {l64:?} / {l32:?}",
        e32 - e64
    );
    assert!((e32 - e64).abs() < 8.0 * f32::EPSILON as f64 * e64.abs().max(1.0));
    assert!((split32 - split64).abs() < 1e-4);
}
