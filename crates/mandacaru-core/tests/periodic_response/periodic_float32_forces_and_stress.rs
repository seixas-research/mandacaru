//! Fast integration tests for `precision="float32"` crystal analytic forces, crystal stress,
//! dielectric function, and real-time propagation against `precision="float64"` and finite
//! differences. Needs `MANDACARU_PAW_PATH`.
use crate::setup_shells_support;

use mandacaru_math::{Real, C64};
use mandacaru_models::{hubbard_request::Request as HubbardRequest, realtime::Kernel as RtKernel};
use mandacaru_periodic::{
    bloch_mesh::MeshIndex,
    optics::dielectric::{dielectric, Kernel as DielectricKernel, Request as DielectricRequest},
    optics::realtime::{propagate, Request as RtRequest},
    response::Response,
    setup::parse::{create_setup, AtomSpec, SetupInput},
    solver::Options,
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

/// The recipes of `symbols`: the confined single-zeta basis of [`CONFINEMENT_EV`].
fn confined(symbols: &[&str]) -> Option<std::collections::BTreeMap<String, serde_json::Value>> {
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
                        "energy_shift": CONFINEMENT_EV,
                    }),
                )
            })
            .collect(),
    )
}

/// Silicon (two atoms, scalar) with the basis confined by [`CONFINEMENT_EV`] when `confine`.
fn build_silicon(
    library: &str,
    functional: &str,
    precision: &str,
    confine: bool,
    hubbard_u: Option<HubbardRequest>,
    second_atom: [f64; 3],
    lattice_scale: f64,
) -> Crystal {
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
        spinor: false,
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
        .build(&ctx)
        .unwrap()
}

fn build_lih(library: &str, functional: &str, precision: &str, spinor: bool) -> Crystal {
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
        hubbard_u: None,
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
    .build(&ctx)
    .unwrap()
}

fn check_force_and_stress_parity(label: &str, c64: &Crystal, c32: &Crystal) {
    let s64 = c64.solve(&Options::default()).unwrap();
    let s32 = c32.solve(&Options::default()).unwrap();
    assert!(
        s64.converged && s32.converged,
        "{label}: SCF did not converge"
    );

    // One engine per crystal: the stress reuses the projections and the frozen state the force
    // formed (a bare `forces` then `stress` would form them twice).
    let engine64 = Response::new(c64).unwrap();
    let engine32 = Response::new(c32).unwrap();
    // The ties of the geometry to the SCF crystal against their per-type gates, measured.
    for (precision, engine, c, s) in [
        ("float64", &engine64, c64, &s64),
        ("float32", &engine32, c32, &s32),
    ] {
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
    let b64 = engine64.breakdown(c64, &s64).unwrap();
    let b32 = engine32.breakdown(c32, &s32).unwrap();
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
    assert!(
        max_df < 1e-4,
        "{label}: float32 vs float64 max |dF| = {max_df:.3e} Ha/Bohr >= 1e-4"
    );

    // Translational sum rule: float32 preserves float64's translational sum within 1e-4 Ha/Bohr.
    let sum_f32: [f64; 3] = std::array::from_fn(|ax| f32_val.iter().map(|f| f[ax]).sum());
    let sum_f64: [f64; 3] = std::array::from_fn(|ax| f64_val.iter().map(|f| f[ax]).sum());
    let max_sum_diff = (0..3)
        .map(|ax| (sum_f32[ax] - sum_f64[ax]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_sum_diff < 1e-4,
        "{label}: float32 vs float64 translational sum diff = {max_sum_diff:.3e} Ha/Bohr >= 1e-4"
    );

    let stress64 = engine64.stress(c64, &s64).unwrap();
    let stress32 = engine32.stress(c32, &s32).unwrap();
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
        "{label}: float32 against float64: dE {:.3e} Ha, max dF {max_df:.3e} Ha/Bohr, \
         max dS {max_ds:.3e} Ha/Bohr^3",
        (s32.energy - s64.energy).abs()
    );
    assert!(
        max_ds < 1e-5,
        "{label}: float32 vs float64 max |d_sigma| = {max_ds:.3e} Ha/Bohr^3 >= 1e-5"
    );
}

/// LiH under `functional`, solved and differentiated in both precisions.
fn check_lih_parity(label: &str, library: &str, functional: &str, spinor: bool) {
    let c64 = build_lih(library, functional, "float64", spinor);
    let c32 = build_lih(library, functional, "float32", spinor);
    check_force_and_stress_parity(label, &c64, &c32);
}

#[test]
fn float32_lda_crystal_forces_and_stress_match_float64() {
    check_lih_parity("lda", "lda-sr", "lda", false);
}

#[test]
fn float32_pbe_crystal_forces_and_stress_match_float64() {
    check_lih_parity("pbe", "pbe-sr", "pbe", false);
}

#[test]
fn float32_r2scan_crystal_forces_and_stress_match_float64() {
    check_lih_parity("r2scan", "pbe-sr", "r2scan", false);
}

#[test]
fn float32_spinor_crystal_forces_and_stress_match_float64() {
    check_lih_parity("spinor-lda", "lda-fr", "lda", true);
}

/// The screened exact exchange: the explicit derivative of the exchange (forces) and its strain
/// derivative (stress) run in float32 on the float32 crystal.
#[test]
fn float32_hse06_crystal_forces_and_stress_match_float64() {
    let build =
        |precision: &str| build_silicon("pbe-sr", "hse06", precision, true, None, [0.24; 3], 1.0);
    check_force_and_stress_parity("hse06", &build("float64"), &build("float32"));
}

#[test]
fn float32_dft_plus_u_crystal_forces_and_stress_match_float64() {
    let hubbard = HubbardRequest::parse(r#"{"Si": {"l": "p", "U": 2.0}}"#).unwrap();
    let c64 = build_silicon(
        "lda-sr",
        "lda",
        "float64",
        true,
        Some(hubbard.clone()),
        [0.24; 3],
        1.0,
    );
    let c32 = build_silicon(
        "lda-sr",
        "lda",
        "float32",
        true,
        Some(hubbard),
        [0.24; 3],
        1.0,
    );
    check_force_and_stress_parity("dft+u-lda", &c64, &c32);
}

// The float32 family's one finite-difference check is the stress below; the float32 forces
// against the float64 ones are the `float32_*_crystal_forces_and_stress_match_float64` tests, and
// the float64 force against its energy is in `periodic_forces`.
#[test]
fn float32_crystal_stress_matches_finite_difference() {
    // Central finite difference of the float32 total energy under isotropic volume strain:
    // lattice_scale = 1 +/- eps, dE/deps = Omega * tr(sigma).
    let c0 = build_silicon("lda-sr", "lda", "float32", true, None, [0.24; 3], 1.0);
    let s0 = c0.solve(&Options::default()).unwrap();
    assert!(s0.converged);
    let sigma0 = Response::new(&c0).unwrap().stress(&c0, &s0).unwrap();
    let eps = 2e-3;
    let e_sp = build_silicon("lda-sr", "lda", "float32", true, None, [0.24; 3], 1.0 + eps)
        .solve(&Options::default())
        .unwrap()
        .energy;
    let e_sm = build_silicon("lda-sr", "lda", "float32", true, None, [0.24; 3], 1.0 - eps)
        .solve(&Options::default())
        .unwrap()
        .energy;
    let fd_trace = (e_sp - e_sm) / (2.0 * eps);
    let analytic_trace =
        sigma0.volume * (sigma0.sigma[0][0] + sigma0.sigma[1][1] + sigma0.sigma[2][2]);
    let stress_err = (analytic_trace - fd_trace).abs() / sigma0.volume;
    assert!(
        stress_err < 1e-4,
        "float32 crystal stress vs FD: analytic={analytic_trace:.6e}, fd={fd_trace:.6e}, err={stress_err:.3e}"
    );
}

fn solve_lih(
    precision: &str,
) -> (
    mandacaru_periodic::setup::PeriodicSetup,
    Crystal,
    mandacaru_periodic::solver::PeriodicResult,
) {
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
        recipes: None,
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
    let crystal = setup.build(&ctx).unwrap();
    let state = crystal.solve(&Options::default()).unwrap();
    assert!(state.converged);
    (setup, crystal, state)
}

#[test]
fn float32_crystal_dielectric_and_realtime_match_float64() {
    let (setup64, c64, s64) = solve_lih("float64");
    let (setup32, c32, s32) = solve_lih("float32");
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
    let narrow = c32.converted::<f32>().unwrap();
    let narrow_state = s32.converted::<f32>(&c32.context).unwrap();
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
    let _ = C64::new(0., 0.);
}

#[test]
fn float32_bethe_salpeter_operator_runs_in_float32_and_follows_float64() {
    use mandacaru_math::storage::Precision;
    use mandacaru_periodic::optics::bse::{operator, Request as BseRequest, Spin};
    let (setup64, c64, s64) = solve_lih("float64");
    let (setup32, c32, s32) = solve_lih("float32");
    let mesh = MeshIndex::new([1, 1, 1], [0.; 3]).unwrap();
    let mut request = BseRequest::new(DielectricKernel::Bse, Spin::Singlet);
    request.scissor = 0.25;
    request.cutoff = 1.0;
    // The operator is built and solved in the scalar of the crystal; only its report leaves it.
    let solve = |crystal: &Crystal, state: &mandacaru_periodic::solver::PeriodicResult, setup| {
        let run = || -> mandacaru_math::Result<(f64, f64, f64)> {
            mandacaru_periodic::with_sampler!(crystal, state, setup, |sampler| {
                let op = operator(&sampler, &mesh, &request)?;
                let lowest = op.lowest(1, 1e-8, 100)?;
                Ok((lowest.energies[0].report(), op.hermiticity, op.onset))
            })
        };
        run().unwrap()
    };
    let (e64, h64, o64) = solve(&c64, &s64, &setup64);
    let (e32, h32, o32) = solve(&c32, &s32, &setup32);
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
    // The dielectric function of the float32 crystal says which scalar it ran in.
    let sampler32 = mandacaru_periodic::bloch_mesh::Sampler::new(&c32, &s32, &setup32).unwrap();
    let mut optical = DielectricRequest::new(vec![0.0], 0.05, DielectricKernel::Bse);
    optical.cutoff = 1.0;
    let d32 = dielectric(&sampler32, &mesh, &optical).unwrap();
    assert_eq!(d32.precision, Precision::Float32);
}

#[test]
fn float32_crystal_reduces_context_peak_and_matches_float64() {
    use mandacaru_math::{storage::Precision, Context};
    let run = |precision: &str| {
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
            recipes: None,
            projector_basis: "raw".into(),
            lattice: Matrix3::from_row_slice(&[0., h, h, h, 0., h, h, h, 0.]),
            grid_shape: [24, 24, 24],
            atoms: vec![atom([0.; 3]), atom([0.24; 3])],
            kpoints_frac: (0..12)
                .map(|i| [i as f64 / 24.0, (i % 3) as f64 / 6.0, (i % 2) as f64 * 0.25])
                .collect(),
            weights: vec![1.0 / 12.0; 12],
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
        let setup =
            create_setup(&ctx, input, vec![Arc::new(dataset(&ctx, "lda-sr", "Si"))]).unwrap();
        let crystal = setup.build(&ctx).unwrap();
        let used_crystal = ctx.memory_used();
        let state = crystal.solve(&Options::default()).unwrap();
        let peak_solve = ctx.memory_peak();
        assert!(state.converged);
        (crystal, state.energy, used_crystal, peak_solve)
    };

    let (_c64, e64, used64, peak64) = run("float64");
    let (c32, e32, used32, peak32) = run("float32");

    assert_eq!(c32.hats.precision(), Precision::Float32);
    assert!(c32
        .points
        .iter()
        .all(|p| p.psi.precision() == Precision::Float32));
    let ratio = peak32 as f64 / peak64 as f64;
    let used_ratio = used32 as f64 / used64 as f64;
    println!(
        "Si DZP 24^3 12k: used32={:.2} MB vs used64={:.2} MB ({:.3}x); peak32={:.2} MB vs peak64={:.2} MB ({:.3}x)",
        used32 as f64 / (1024.0 * 1024.0),
        used64 as f64 / (1024.0 * 1024.0),
        used_ratio,
        peak32 as f64 / (1024.0 * 1024.0),
        peak64 as f64 / (1024.0 * 1024.0),
        ratio
    );
    // 0.630 before the exact sphere terms: their tables are built from the f64 datasets in the
    // first iteration, a transient of 14 MB at both precisions that lifts the float32 peak
    // (0.692 measured; the peak still sits 31 % below the float64 one).
    assert!(
        ratio <= 0.70,
        "float32 context peak ratio {ratio:.3} > 0.70 ({peak32} vs {peak64})"
    );
    // The SCF of the float32 crystal runs in float32 arithmetic, so the energy agrees to float32
    // rounding: the bound is 16 float32 epsilons per Hartree (measured 5.1e-8 Ha, 0.4 epsilons,
    // with the compensated Hartree sum; the plain float32 sum gave 1.378e-5 Ha, 116 epsilons).
    let de = (e32 - e64).abs();
    let bound = 16.0 * f32::EPSILON as f64;
    println!(
        "float32 crystal |dE| = {de:.3e} Ha ({:.1} float32 epsilons, bound {bound:.3e} Ha)",
        de / f32::EPSILON as f64
    );
    assert!(de < bound, "|dE| = {de:.3e} Ha >= {bound:.3e} Ha");
}
