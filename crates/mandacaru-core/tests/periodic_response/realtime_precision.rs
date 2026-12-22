//! The real-time propagation of a crystal in the scalar of its precision. A float64 crystal is the
//! arithmetic it always was: each test prints the bits of its results, so a change of the code
//! that must not move them shows the same line before and after. The routes covered are the ones
//! the propagation branches on: the meta-GGA's gauge-invariant kinetic density, the moved basis,
//! DFT+U (the static response and the shell occupations), a spinor crystal, and a run reduced to
//! the little group of the field. Needs `MANDACARU_PAW_PATH`.
use crate::berry_support::*;
use crate::setup_shells_support;
use mandacaru_math::{storage::Precision, Context};
use mandacaru_models::realtime::Kernel;
use mandacaru_periodic::{
    optics::realtime::{propagate, CrystalRealTime, Formulation, Request},
    setup::parse::{AtomSpec, SetupInput},
};
use nalgebra::{Matrix3, Vector3};
use std::sync::Arc;

const TIGHT: ScfTolerance = ScfTolerance {
    energy: 1e-11,
    density: 1e-9,
};

const LOOSE: ScfTolerance = ScfTolerance {
    energy: 1e-6,
    density: 1e-5,
};

/// A running hash of the bits of a sequence of numbers.
#[derive(Default)]
struct Bits(u64);

impl Bits {
    fn real(&mut self, x: f64) {
        self.0 = self.0.rotate_left(7) ^ x.to_bits();
    }
    fn run(&mut self, run: &CrystalRealTime) {
        run.current
            .iter()
            .flatten()
            .chain(run.corrected_current.iter().flatten())
            .chain(&run.along)
            .chain(&run.corrected)
            .chain(&run.energy)
            .chain(&run.norm_error)
            .for_each(|x| self.real(*x));
        for x in [
            run.ground_energy,
            run.kick_energy,
            run.band_sum,
            run.diamagnetic,
            run.deficit,
            run.static_current,
            run.transfer_defect,
            run.initial_density_change,
            run.momentum_residual,
            run.width,
        ] {
            self.real(x);
        }
        run.diamagnetic_vector.iter().for_each(|x| self.real(*x));
    }
}

fn report(label: &str, run: &CrystalRealTime) {
    let mut bits = Bits::default();
    bits.run(run);
    eprintln!(
        "bits {label}: {:016x} ({} builds, {} k of {}, {} operations, self-consistent {})",
        bits.0, run.builds, run.kpoints, run.kpoints_whole, run.operations, run.self_consistent
    );
}

#[derive(Clone, Copy)]
struct Model {
    spinor: bool,
    functional: &'static str,
    hubbard: Option<&'static str>,
}

const COLLINEAR_U: Model = Model {
    spinor: false,
    functional: "lda",
    hubbard: Some(r#"{"H": {"l": "s", "U": 4.0}}"#),
};
const SPINOR_U: Model = Model {
    spinor: true,
    functional: "lda",
    hubbard: Some(r#"{"H": {"l": "s", "U": 4.0}}"#),
};
const SPINOR_R2SCAN: Model = Model {
    spinor: true,
    functional: "r2scan",
    hubbard: None,
};

/// Hydrogen molecules (bond 1.4 Bohr along `z`, in a 6 Bohr cube, `SZ`) as a crystal of `model`
/// solved with its symmetry on the Gamma-centered `mesh`.
fn dihydrogen(ctx: &Context, mesh: [usize; 3], model: Model) -> Solved {
    let (input, datasets) = dihydrogen_input(ctx, mesh, model, "float64");
    solve_input(ctx, input, datasets, TIGHT).1
}

/// [`dihydrogen`] in float32 arithmetic throughout; its SCF stops where float32 reaches.
fn dihydrogen_f32(ctx: &Context, mesh: [usize; 3], model: Model) -> Solved<f32> {
    let (input, datasets) = dihydrogen_input(ctx, mesh, model, "float32");
    solve_input_f32(ctx, input, datasets, LOOSE).1
}

fn dihydrogen_input(
    ctx: &Context,
    mesh: [usize; 3],
    model: Model,
    precision: &str,
) -> (SetupInput, Vec<Arc<mandacaru_paw::record::PawDataset>>) {
    let library = if model.spinor { "lda-fr" } else { "lda-sr" };
    let datasets = vec![Arc::new(setup_shells_support::dataset(ctx, library, "H"))];
    let half_bond = 0.7 / 6.;
    let input = SetupInput {
        mesh: Some((mesh, true)),
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_diagonal(&Vector3::new(6., 6., 6.)),
        grid_shape: [12, 12, 12],
        atoms: [0.5 - half_bond, 0.5 + half_bond]
            .iter()
            .map(|z| AtomSpec {
                species: 0,
                symbol: "H".into(),
                fractional: [0.5, 0.5, *z],
                moment: 0.,
            })
            .collect(),
        kpoints_frac: vec![],
        weights: vec![],
        functional: model.functional.into(),
        precision: precision.into(),
        basis_size: "SZ".into(),
        spinor: model.spinor,
        spin: false,
        symmetry: true,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: None,
        hubbard_u: model
            .hubbard
            .map(|text| mandacaru_models::hubbard_request::Request::parse(text).unwrap()),
        charge: None,
    };
    (input, datasets)
}

fn kick(direction: [f64; 3], steps: usize, formulation: Formulation) -> Request {
    let mut request = Request::new(direction, 0.01, 0.2, steps);
    request.formulation = formulation;
    request.corrector_tolerance = 1e-11;
    request.max_corrector_iterations = 20;
    request
}

#[test]
fn float64_realtime_bits_of_a_meta_gga_on_lih() {
    let mut cell = lih("lda-sr");
    cell.functional = "r2scan";
    cell.grid = [14, 13, 15];
    let solved = solve(&cell);
    let sampler = solved.sampler();
    for (label, kernel, formulation) in [
        ("adiabatic+fixed", Kernel::Adiabatic, Formulation::Fixed),
        ("hartree+fixed", Kernel::Hartree, Formulation::Fixed),
        ("adiabatic+moved", Kernel::Adiabatic, Formulation::Moved),
    ] {
        let mut request = Request::new([1., 0.3, 0.], 0.01, 0.2, 3);
        request.kernel = kernel;
        request.formulation = formulation;
        request.statics = Some([0.; 3]);
        let run = propagate(&sampler, &request).unwrap();
        report(&format!("LiH r2SCAN {label}"), &run);
    }
}

#[test]
fn float64_realtime_bits_of_silicon_over_the_stars() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, solved) = silicon_scf(&ctx, [2, 2, 2], true, "lda", None, TIGHT);
    let sampler = solved.sampler();
    for (formulation, reduce) in [
        (Formulation::Fixed, true),
        (Formulation::Fixed, false),
        (Formulation::Moved, true),
    ] {
        let mut request = kick([0., 0., 1.], 2, formulation);
        request.reduce = reduce;
        let run = propagate(&sampler, &request).unwrap();
        report(&format!("Si {formulation:?} reduce={reduce}"), &run);
    }
}

#[test]
fn float64_realtime_bits_of_dft_plus_u_collinear() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let solved = dihydrogen(&ctx, [2, 2, 1], COLLINEAR_U);
    let sampler = solved.sampler();
    for formulation in [Formulation::Fixed, Formulation::Moved] {
        let run = propagate(&sampler, &kick([0., 0., 1.], 2, formulation)).unwrap();
        report(&format!("H2 collinear U {formulation:?}"), &run);
    }
}

#[test]
fn float64_realtime_bits_of_spinor_dft_plus_u() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let solved = dihydrogen(&ctx, [2, 2, 1], SPINOR_U);
    let sampler = solved.sampler();
    let run = propagate(&sampler, &kick([0., 0., 1.], 2, Formulation::Fixed)).unwrap();
    report("H2 spinor U Fixed", &run);
}

#[test]
fn float64_realtime_bits_of_a_spinor_meta_gga() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let solved = dihydrogen(&ctx, [2, 2, 1], SPINOR_R2SCAN);
    let sampler = solved.sampler();
    let mut request = kick([0., 0., 1.], 2, Formulation::Fixed);
    request.statics = Some([0.; 3]);
    let run = propagate(&sampler, &request).unwrap();
    report("H2 spinor r2SCAN Fixed", &run);
}

/// The run of `request` of the float64 and float32 crystals of one cell: the float32 run says it
/// ran in float32, and its record follows the float64 one to the printed differences.
fn follows_float64(label: &str, r64: &CrystalRealTime, r32: &CrystalRealTime, relative: f64) {
    assert_eq!(r64.precision, Precision::Float64);
    assert_eq!(r32.precision, Precision::Float32, "{label} ran in float64");
    let scale = r64
        .current
        .iter()
        .flatten()
        .fold(0f64, |t, v| t.max(v.abs()));
    let current = r64
        .current
        .iter()
        .zip(&r32.current)
        .flat_map(|(a, b)| (0..3).map(move |i| (a[i] - b[i]).abs()))
        .fold(0f64, f64::max);
    let energy = r64
        .energy
        .iter()
        .zip(&r32.energy)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    eprintln!(
        "float32 {label}: current off by {current:.3e} of {scale:.3e}, energy off by {energy:.3e}, \
         norm error {:.2e}, drift {:.2e} against {:.2e}, ground energy {:.8} against {:.8}",
        r32.worst_norm_error, r32.energy_drift, r64.energy_drift, r32.ground_energy, r64.ground_energy
    );
    assert!(
        scale > 0. && current < relative * scale,
        "{label}: {current:e} of {scale:e}"
    );
    assert!(
        r32.worst_norm_error < 1e-4,
        "{label}: norm {:e}",
        r32.worst_norm_error
    );
}

#[test]
fn float32_realtime_kernels_run_in_float32_and_follow_float64_on_lih() {
    let mut cell = lih("lda-sr");
    cell.grid = [12, 11, 13];
    let (s64, s32) = (solve(&cell), solve_in_precision_f32(&cell));
    for kernel in [Kernel::Adiabatic, Kernel::Independent, Kernel::Hartree] {
        let mut request = Request::new([1., 0., 0.], 0.01, 0.2, 2);
        request.kernel = kernel;
        let r64 = propagate(&s64.sampler(), &request).unwrap();
        let r32 = propagate(&s32.sampler(), &request).unwrap();
        follows_float64(&format!("LiH {kernel:?}"), &r64, &r32, 1e-2);
    }
}

#[test]
fn float32_realtime_meta_gga_runs_in_float32_and_follows_float64_on_the_hydrogen_chain() {
    // LiH at 14 x 13 x 15 measured 27.7 s (limit 30 s), whatever its grid and step count: the
    // two self-consistent LiH cells are the cost. The hydrogen chain carries the same meta-GGA.
    let mut cell = h2_chain("lda-sr", "r2scan");
    cell.grid = [12, 16, 16];
    let (s64, s32) = (solve(&cell), solve_in_precision_f32(&cell));
    for (kernel, formulation) in [
        (Kernel::Adiabatic, Formulation::Fixed),
        (Kernel::Hartree, Formulation::Fixed),
        (Kernel::Adiabatic, Formulation::Moved),
    ] {
        let mut request = Request::new([1., 0.3, 0.], 0.01, 0.2, 2);
        request.kernel = kernel;
        request.formulation = formulation;
        request.statics = Some([0.; 3]);
        let r64 = propagate(&s64.sampler(), &request).unwrap();
        let r32 = propagate(&s32.sampler(), &request).unwrap();
        follows_float64(
            &format!("H2 chain r2SCAN {kernel:?} {formulation:?}"),
            &r64,
            &r32,
            1e-2,
        );
    }
}

#[test]
fn float32_realtime_dft_plus_u_measures_its_static_response_in_float32() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let s64 = dihydrogen(&ctx, [2, 2, 1], COLLINEAR_U);
    let s32 = dihydrogen_f32(&ctx, [2, 2, 1], COLLINEAR_U);
    let request = kick([0., 0., 1.], 2, Formulation::Fixed);
    let r64 = propagate(&s64.sampler(), &request).unwrap();
    let r32 = propagate(&s32.sampler(), &request).unwrap();
    assert!(
        r32.self_consistent,
        "the static response is measured by self-consistency"
    );
    follows_float64("H2 collinear U", &r64, &r32, 1e-2);
}

#[test]
fn float32_realtime_runs_on_the_little_group_of_silicon() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, s64) = silicon_scf(&ctx, [2, 2, 2], true, "lda", None, TIGHT);
    let (_, s32) = silicon_scf_f32(&ctx, [2, 2, 2], true, "lda", None, LOOSE);
    for formulation in [Formulation::Fixed, Formulation::Moved] {
        let request = kick([0., 0., 1.], 2, formulation);
        let r64 = propagate(&s64.sampler(), &request).unwrap();
        let r32 = propagate(&s32.sampler(), &request).unwrap();
        assert_eq!(r32.operations, r64.operations);
        follows_float64(&format!("Si {formulation:?}"), &r64, &r32, 1e-2);
    }
}
