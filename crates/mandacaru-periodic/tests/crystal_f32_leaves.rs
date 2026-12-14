//! The generic leaves of `Crystal<R>` at float32: a crystal built in `f32` from the float64
//! setup ([`PeriodicSetup::build_in`]) evaluates its exchange-correlation terms on its own
//! initial density, and the energy and potential are compared with the float64 crystal's. The
//! distances are printed; the test fails only on an error, a non-finite number or a wrong sign.
//! Needs `MANDACARU_PAW_PATH`.
#[path = "../../mandacaru-core/tests/common/setup_support/mod.rs"]
mod setup_support;

use mandacaru_communications::Ranks;
use mandacaru_math::checkpoint::Schedule;
use mandacaru_math::{fft::Fft3, storage::MatrixSource, Context};
use mandacaru_models::term::EnergySlot;
use mandacaru_periodic::{
    fields, setup::parse::create_setup, solver, solver::Eigensolver, Options,
};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The density and the energy terms a converged float64 state gives, and those the float32
/// crystal forms from the same density matrices rounded once to float32: the distances are
/// printed per fixture and bounded by the float32 rounding of a sum over the grid.
#[test]
fn a_float32_crystal_forms_its_density_and_energy_near_the_float64_one() {
    for name in ["si_crystal", "h2_skew_pbe", "h_spin_lda"] {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        {
            let (input, datasets) = setup_support::fixture_spec(name).input(&ctx);
            let setup = create_setup(&ctx, input, datasets).unwrap();
            let wide = setup.build(&ctx).unwrap();
            let low = setup.build_in::<f32>(&ctx).unwrap();
            let state = wide.solve(&Options::default()).unwrap();
            assert!(state.converged, "{name}");
            let narrowed: Vec<DMatrix<Complex<f32>>> = state
                .matrices
                .iter()
                .map(|m| {
                    let m = m.matrix(&ctx).unwrap();
                    m.map(|z| Complex::new(z.re as f32, z.im as f32))
                })
                .collect();
            let (rho, q) = solver::density(&wide, &state.matrices).unwrap();
            let (rho32, q32) = solver::density(&low, &narrowed).unwrap();
            let peak = rho.as_slice().iter().fold(0f64, |m, v| m.max(v.abs()));
            let density = rho
                .as_slice()
                .iter()
                .zip(rho32.as_slice())
                .map(|(a, b)| (a - f64::from(*b)).abs())
                .fold(0., f64::max);
            let moments = q
                .as_slice()
                .iter()
                .zip(q32.as_slice())
                .map(|(a, b)| {
                    (a.re - f64::from(b.re))
                        .abs()
                        .max((a.im - f64::from(b.im)).abs())
                })
                .fold(0., f64::max);
            let shape = wide.grid.index.shape();
            let one = solver::energy_in(
                &wide,
                Ranks::whole(),
                &mut Fft3::<f64>::new(&ctx, shape).unwrap(),
                &state.matrices,
                rho.as_slice(),
                q.as_slice(),
                None,
            )
            .unwrap();
            let two = solver::energy_in(
                &low,
                Ranks::whole(),
                &mut Fft3::<f32>::new(&ctx, shape).unwrap(),
                &narrowed,
                rho32.as_slice(),
                q32.as_slice(),
                None,
            )
            .unwrap();
            let slot = |s: EnergySlot| f64::from(two.get(s).unwrap()) - one.get(s).unwrap();
            println!(
                "FLOAT32 {name}: density {density:.3e} (peak {peak:.3e}), moments {moments:.3e}, \
                 dE one-body {:.3e} Hartree {:.3e} xc {:.3e} total {:.3e} Ha",
                slot(EnergySlot::OneBody),
                slot(EnergySlot::Hartree),
                slot(EnergySlot::Xc),
                f64::from(two.total()) - one.total()
            );
            // Measured: the density within 2e-7 of its peak, the total within 9e-6 Ha.
            assert!(density < 1e-5 * peak, "{name}");
            assert!(
                (f64::from(two.total()) - one.total()).abs() < 1e-4,
                "{name}"
            );
        }
        assert_eq!(ctx.memory_used(), 0, "{name}");
    }
}

#[test]
fn a_float32_crystal_evaluates_its_exchange_correlation_near_the_float64_one() {
    for name in ["si_crystal", "h2_skew_pbe", "h_spin_lda"] {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        {
            let (input, datasets) = setup_support::fixture_spec(name).input(&ctx);
            let setup = create_setup(&ctx, input, datasets).unwrap();
            let wide = setup.build(&ctx).unwrap();
            let low = setup.build_in::<f32>(&ctx).unwrap();
            let shape = wide.grid.index.shape();
            let spins = wide.field_channels();
            // The charge split between the spin channels, 60 and 40 percent, where there are two.
            let rho: Vec<f64> = match spins {
                2 => wide
                    .initial
                    .as_slice()
                    .iter()
                    .map(|v| 0.6 * v)
                    .chain(wide.initial.as_slice().iter().map(|v| 0.4 * v))
                    .collect(),
                _ => wide.initial.as_slice().to_vec(),
            };
            let rho32: Vec<f32> = rho.iter().map(|v| *v as f32).collect();
            let one = fields::evaluate(
                &wide,
                &mut Fft3::<f64>::new(&ctx, shape).unwrap(),
                &rho,
                None,
                spins,
            )
            .unwrap();
            let two = fields::evaluate_in(
                &low,
                &mut Fft3::<f32>::new(&ctx, shape).unwrap(),
                &rho32,
                None,
                spins,
            )
            .unwrap();
            let worst = one
                .potential
                .as_slice()
                .iter()
                .zip(two.potential.as_slice())
                .map(|(a, b)| (a - f64::from(*b)).abs())
                .fold(0., f64::max);
            println!(
                "FLOAT32 {name}: dExc {:.3e} Ha, largest potential difference {worst:.3e}",
                f64::from(two.energy) - one.energy
            );
            assert!(two.energy.is_finite() && two.energy < 0., "{name}");
            assert!(two.potential.as_slice().iter().all(|v| v.is_finite()));
        }
        assert_eq!(ctx.memory_used(), 0, "{name}");
    }
}

/// The levels of every k-point of the crystal `spec` solved in float64, from the potentials of its
/// converged state, and from the same potentials rounded once to float32 on the float32 crystal
/// (direct, then the iterative solver started from the direct vectors): the largest distances.
fn bands_distance(name: &str, spec: setup_support::Spec) -> (f64, f64) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let found = {
        let (input, datasets) = spec.input(&ctx);
        let setup = create_setup(&ctx, input, datasets).unwrap();
        let wide = setup.build(&ctx).unwrap();
        let low = setup.build_in::<f32>(&ctx).unwrap();
        let state = wide.solve(&Options::default()).unwrap();
        assert!(state.converged, "{name}");
        let n = wide.grid.index.points();
        let moments: Vec<Complex<f32>> = state
            .moment_potential
            .as_slice()
            .iter()
            .map(|z| Complex::new(z.re as f32, z.im as f32))
            .collect();
        let (mut direct, mut iterative) = (0f64, 0f64);
        for s in 0..wide.spins {
            let v = &state.potential.as_slice()[s * n..(s + 1) * n];
            let v32: Vec<f32> = v.iter().map(|x| *x as f32).collect();
            let tau = state
                .kinetic_potential
                .as_ref()
                .map(|t| &t.as_slice()[s * n..(s + 1) * n]);
            let tau32: Option<Vec<f32>> = tau.map(|t| t.iter().map(|x| *x as f32).collect());
            for (point, point32) in wide.points.iter().zip(&low.points) {
                let (levels, ..) = solver::diagonalize_in(
                    &wide,
                    point,
                    v,
                    state.moment_potential.as_slice(),
                    tau,
                    Eigensolver::Direct,
                    None,
                )
                .unwrap();
                let (levels32, _, y) = solver::diagonalize_in(
                    &low,
                    point32,
                    &v32,
                    &moments,
                    tau32.as_deref(),
                    Eigensolver::Direct,
                    None,
                )
                .unwrap();
                let (again, ..) = solver::diagonalize_in(
                    &low,
                    point32,
                    &v32,
                    &moments,
                    tau32.as_deref(),
                    Eigensolver::Davidson,
                    Some(&y),
                )
                .unwrap();
                for ((a, b), c) in levels.iter().zip(&levels32).zip(&again) {
                    direct = direct.max((a - f64::from(*b)).abs());
                    iterative = iterative.max((a - f64::from(*c)).abs());
                }
            }
        }
        // The occupations of the converged levels: the Fermi level, the occupations and the
        // entropy term, from the float64 levels and from the same levels rounded to float32.
        let levels32: Vec<Vec<f32>> = state
            .eigenvalues
            .iter()
            .map(|row| row.iter().map(|e| *e as f32).collect())
            .collect();
        let (mu, occupied, entropy) = solver::smeared_occupations_in(
            &wide,
            &state.eigenvalues,
            &state.options,
            wide.degeneracy(),
        )
        .unwrap();
        let (mu32, occupied32, entropy32) = solver::smeared_occupations_in(
            &low,
            &levels32,
            &state.options,
            low.degeneracy() as f32,
        )
        .unwrap();
        let spread = occupied
            .iter()
            .flatten()
            .zip(occupied32.iter().flatten())
            .map(|(a, b)| (a - f64::from(*b)).abs())
            .fold(0., f64::max);
        println!(
            "FLOAT32 {name}: levels direct {direct:.3e} Ha, davidson {iterative:.3e} Ha; \
             Fermi level {:.3e} Ha, occupations {spread:.3e}, entropy {:.3e} Ha",
            f64::from(mu32) - mu,
            f64::from(entropy32) - entropy
        );
        assert!(spread < 1e-4, "{name}");
        (direct, iterative)
    };
    assert_eq!(ctx.memory_used(), 0, "{name}");
    found
}

#[test]
fn a_float32_crystal_diagonalizes_near_the_float64_one() {
    for name in ["si_crystal", "h2_skew_pbe", "h_spin_lda"] {
        let (direct, iterative) = bands_distance(name, setup_support::fixture_spec(name));
        assert!(direct < 1e-4 && iterative < 1e-4, "{name}");
    }
}

#[test]
fn a_float32_meta_gga_crystal_diagonalizes_near_the_float64_one() {
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "r2scan";
    let (direct, iterative) = bands_distance("si_r2scan", spec);
    assert!(direct < 1e-4 && iterative < 1e-4);
}

/// The whole self-consistent loop in float32: a crystal built in `f32` mixes, diagonalizes and
/// converges on its own, and its total energy is compared with the float64 crystal's. The
/// tolerances the stopping rule raises to the float32 rounding, the iterations, the energy and
/// the Fermi level differences are printed.
#[test]
fn a_float32_crystal_runs_its_own_scf_near_the_float64_one() {
    for (name, tetrahedron) in [
        ("si_crystal", false),
        ("si_crystal", true),
        ("al_fcc_gamma", false),
        ("h_spin_lda", false),
    ] {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let (input, datasets) = setup_support::fixture_spec(name).input(&ctx);
        let setup = create_setup(&ctx, input, datasets).unwrap();
        let wide = setup.build(&ctx).unwrap();
        let low = setup.build_in::<f32>(&ctx).unwrap();
        let options = Options {
            width: if name == "al_fcc_gamma" {
                0.01
            } else {
                Options::default().width
            },
            smearing: if tetrahedron {
                mandacaru_periodic::spectrum::Smearing::Tetrahedron
            } else {
                Options::default().smearing
            },
            ..Options::default()
        };
        let reference = wide.solve(&options).unwrap();
        let state = low.solve(&options).unwrap();
        let (e64, e32) = (reference.free_energy, f64::from(state.free_energy));
        let name = &format!("{name}{}", if tetrahedron { " tetrahedron" } else { "" });
        println!(
            "FLOAT32 SCF {name}: free energy float64 {e64:.9} Ha, float32 {e32:.9} Ha (difference \
             {:.3e} Ha); iterations {} vs {}; converged {} vs {}; Fermi level difference {:.3e} Ha; \
             magnetization {:.3e} vs {:.3e}",
            e32 - e64,
            reference.history.len(),
            state.history.len(),
            reference.converged,
            state.converged,
            f64::from(state.fermi) - reference.fermi,
            reference.magnetization,
            f64::from(state.magnetization),
        );
        assert!(state.converged, "{name}: the float32 SCF did not converge");
        assert!((e32 - e64).abs() < 1e-3, "{name}: {:.3e}", e32 - e64);
    }
}

/// A float32 SCF that writes a checkpoint every second iteration leaves the file a killed run
/// would leave, and a run that resumes from it ends with the bits of the run that was not
/// stopped: the words of the file are float64, and a float32 value widened and rounded back is
/// the value it was.
#[test]
fn a_float32_crystal_resumes_from_its_checkpoint_to_the_bits_of_the_whole_run() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = setup_support::fixture_spec("si_crystal").input(&ctx);
    let setup = create_setup(&ctx, input, datasets).unwrap();
    let low = setup.build_in::<f32>(&ctx).unwrap();
    let options = Options::default();
    let folder =
        std::env::temp_dir().join(format!("mandacaru-f32-checkpoint-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("scf.checkpoint").to_string_lossy().into_owned();
    let writing = Schedule::new(Some(&file), Some(2), None).unwrap().unwrap();
    let whole = low.solve_checkpointed(&options, &writing).unwrap();
    assert!(whole.converged && whole.history.len() > 2);
    let resuming = Schedule::new(None, None, Some(&file)).unwrap().unwrap();
    let resumed = low.solve_checkpointed(&options, &resuming).unwrap();
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    println!(
        "FLOAT32 checkpoint: {} iterations, free energy {:.9} Ha (resumed {:.9} Ha)",
        whole.history.len(),
        whole.free_energy,
        resumed.free_energy
    );
    assert_eq!(whole.free_energy.to_bits(), resumed.free_energy.to_bits());
    assert_eq!(whole.history.len(), resumed.history.len());
    assert_eq!(
        bits(whole.density.as_slice()),
        bits(resumed.density.as_slice())
    );
    std::fs::remove_dir_all(&folder).unwrap();
}

/// The irrep blocks at float32: the projectors of the points of silicon are built in `f32` (the
/// tolerances they close to are 64 float32 roundings of the float64 ones), the SCF solves the
/// points that blocked by blocks and says why the others went whole, and the free energy is the
/// float64 crystal's to float32 accuracy. The counts, the reasons and the difference are printed.
#[test]
fn a_float32_crystal_solves_its_points_by_irrep_blocks_where_the_projectors_close() {
    use mandacaru_periodic::irreps::{irrep_blocking, KBlocking, PointBlocking};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = setup_support::fixture_spec("si_crystal").input(&ctx);
    let setup = create_setup(&ctx, input, datasets).unwrap();
    let wide = setup.build(&ctx).unwrap();
    let low = setup.build_in::<f32>(&ctx).unwrap();
    let (blocking_low, _held_low) = irrep_blocking(&low).unwrap();
    let (blocking_wide, _held_wide) = irrep_blocking(&wide).unwrap();
    fn show<R: mandacaru_math::Real>(how: &KBlocking<R>) -> String {
        match how {
            KBlocking::Blocked(p) => format!("blocked in {} irrep blocks", p.blocks.len()),
            KBlocking::Whole(reason) => format!("whole, {reason}"),
        }
    }
    fn blocked<R: mandacaru_math::Real>(blocking: &[KBlocking<R>]) -> usize {
        blocking.iter().filter(|b| b.projectors().is_some()).count()
    }
    for (index, (low, wide)) in blocking_low.iter().zip(&blocking_wide).enumerate() {
        println!(
            "FLOAT32 irreps si_crystal point {index}: float32 {}; float64 {}",
            show(low),
            show(wide)
        );
    }
    assert!(
        blocked(&blocking_low) > 0,
        "no point blocked in float32: the irrep blocks did not come back"
    );
    let reference = wide.solve(&Options::default()).unwrap();
    let state = low.solve(&Options::default()).unwrap();
    let in_blocks = state
        .irrep_blocking
        .iter()
        .filter(|how| matches!(how, PointBlocking::Blocked))
        .count();
    let (e64, e32) = (reference.free_energy, f64::from(state.free_energy));
    println!(
        "FLOAT32 irreps si_crystal: blocked points {} of {} (float64 {}); solved by blocks in the last \
         iteration {in_blocks}; free energy difference {:.3e} Ha",
        blocked(&blocking_low),
        blocking_low.len(),
        blocked(&blocking_wide),
        e32 - e64
    );
    assert!(state.converged);
    assert!((e32 - e64).abs() < 1e-3, "{:.3e}", e32 - e64);
}

/// The float32 spinor SCF: a time-reversal-symmetric spinor silicon and a magnetic hydrogen atom
/// (no time reversal: the Pauli channels, the optimal spin orientation and the magnetization are
/// reached) run their own SCF in `f32`, and the free energy, the spin-orbit energy and the
/// magnetization are compared with the float64 crystal's. The differences are printed.
#[test]
fn a_float32_spinor_crystal_runs_its_own_scf_near_the_float64_one() {
    let magnet = {
        let mut spec = setup_support::fixture_spec("h_spin_lda");
        spec.library = "lda-fr";
        spec.spin = false;
        spec.spinor = true;
        spec
    };
    for (name, spec) in [
        ("si_so", setup_support::fixture_spec("si_so")),
        ("h_spinor_magnet", magnet),
    ] {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let (input, datasets) = spec.input(&ctx);
        let setup = create_setup(&ctx, input, datasets).unwrap();
        let wide = setup.build(&ctx).unwrap();
        let low = setup.build_in::<f32>(&ctx).unwrap();
        let options = Options::default();
        let reference = wide.solve(&options).unwrap();
        let state = low.solve(&options).unwrap();
        let (e64, e32) = (reference.free_energy, f64::from(state.free_energy));
        let soc = |e: Option<f64>| e.unwrap_or(f64::NAN);
        println!(
            "FLOAT32 spinor SCF {name}: free energy float64 {e64:.9} Ha, float32 {e32:.9} Ha \
             (difference {:.3e} Ha); spin-orbit energy difference {:.3e} Ha; magnetization {:.6e} \
             vs {:.6e}; iterations {} vs {}; converged {} vs {}",
            e32 - e64,
            soc(state.spin_orbit_energy.map(f64::from)) - soc(reference.spin_orbit_energy),
            reference.magnetization,
            f64::from(state.magnetization),
            reference.history.len(),
            state.history.len(),
            reference.converged,
            state.converged,
        );
        assert!(
            state.converged,
            "{name}: the float32 spinor SCF did not converge"
        );
        assert!((e32 - e64).abs() < 1e-3, "{name}: {:.3e}", e32 - e64);
    }
}

/// The float32 DFT+U SCF: a spin-polarized hydrogen atom and a magnetic spinor one, with a
/// Hubbard `U` on the 1s shell, run their own SCF in `f32` (the occupations, the Dudarev energy,
/// the operator and the mixed occupation state all at `f32`); the free energy, the Hubbard energy
/// and the shell occupation are compared with the float64 crystal's. The differences are printed.
#[test]
fn a_float32_dft_plus_u_crystal_runs_its_own_scf_near_the_float64_one() {
    let polarized = {
        let mut spec = setup_support::fixture_spec("h_spin_lda");
        spec.hubbard = Some(r#"{"H": {"l": "s", "U": 4.0}}"#);
        spec
    };
    let magnet = {
        let mut spec = setup_support::fixture_spec("h_spin_lda");
        spec.library = "lda-fr";
        spec.spin = false;
        spec.spinor = true;
        spec.hubbard = Some(r#"{"H": {"l": "s", "U": 4.0}}"#);
        spec
    };
    for (name, spec) in [("h_spin_u", polarized), ("h_spinor_magnet_u", magnet)] {
        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let (input, datasets) = spec.input(&ctx);
        let setup = create_setup(&ctx, input, datasets).unwrap();
        let wide = setup.build(&ctx).unwrap();
        let low = setup.build_in::<f32>(&ctx).unwrap();
        let options = Options::default();
        let reference = wide.solve(&options).unwrap();
        let state = low.solve(&options).unwrap();
        let (e64, e32) = (reference.free_energy, f64::from(state.free_energy));
        let (u64_, u32_) = (
            reference.hubbard_energy.expect("float64 DFT+U energy"),
            f64::from(state.hubbard_energy.expect("float32 DFT+U energy")),
        );
        let (n64, n32) = (
            reference
                .hubbard
                .as_ref()
                .unwrap()
                .occupation_trace(0, 0, 1),
            f64::from(state.hubbard.as_ref().unwrap().occupation_trace(0, 0, 1)),
        );
        println!(
            "FLOAT32 DFT+U SCF {name}: free energy float64 {e64:.9} Ha, float32 {e32:.9} Ha \
             (difference {:.3e} Ha); Hubbard energy difference {:.3e} Ha (float64 {u64_:.6e}); \
             shell occupation {n64:.6} vs {n32:.6}; iterations {} vs {}; converged {} vs {}",
            e32 - e64,
            u32_ - u64_,
            reference.history.len(),
            state.history.len(),
            reference.converged,
            state.converged,
        );
        assert!(
            state.converged,
            "{name}: the float32 DFT+U SCF did not converge"
        );
        assert!(
            u64_ != 0.,
            "{name}: the float64 reference has no Hubbard energy"
        );
        assert!((e32 - e64).abs() < 1e-3, "{name}: {:.3e}", e32 - e64);
        assert!((n32 - n64).abs() < 1e-3, "{name}: {:.3e}", n32 - n64);
    }
}

/// The float32 hybrid SCF: silicon (SZ, a 10^3 grid) as an HSE06 hybrid on the Gamma point alone
/// runs its own SCF in `f32`: the occupied states, the pair densities and their transforms, the
/// exchange operators, the one-center terms and the mixed exchange state all at `f32`. The free
/// energy, the exchange energy and the exchange residual are compared with the float64 crystal's;
/// the residual floor of each run and the occupied states kept (the density-matrix eigenvalues
/// above the occupation floor, 1e-10 at float64, raised to 16 float32 roundings at float32) are
/// printed.
#[test]
fn a_float32_hse06_crystal_runs_its_own_scf_near_the_float64_one() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "hse06";
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    let (input, datasets) = spec.input(&ctx);
    let setup = create_setup(&ctx, input, datasets).unwrap();
    let wide = setup.build(&ctx).unwrap();
    let low = setup.build_in::<f32>(&ctx).unwrap();
    let options = Options::default();
    let start = std::time::Instant::now();
    let reference = wide.solve(&options).unwrap();
    let wide_seconds = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    let state = low.solve(&options).unwrap();
    let low_seconds = start.elapsed().as_secs_f64();
    let (e64, e32) = (reference.free_energy, f64::from(state.free_energy));
    let (r64, r32) = (
        reference
            .history
            .last()
            .and_then(|i| i.exchange_residual)
            .expect("float64 residual"),
        state
            .history
            .last()
            .and_then(|i| i.exchange_residual)
            .expect("float32 residual"),
    );
    // The occupied states one spin channel of the first point keeps: the eigenvalues of its
    // density matrix (halved for a closed shell) above the occupation floor, in the run's scalar.
    fn kept<R: mandacaru_math::Real>(d: &DMatrix<Complex<R>>, floor: R) -> usize {
        let (values, _) = mandacaru_math::linalg::eigen(d.clone()).unwrap();
        values
            .iter()
            .filter(|v| **v * R::constant(0.5) > floor)
            .count()
    }
    let kept64 = kept(
        &*reference.matrices[0].matrix(&wide.context).unwrap(),
        1e-10,
    );
    let floor32 = mandacaru_math::raised_tolerance::<f32>(1e-10, 16);
    let kept32 = kept(&*state.matrices[0].matrix(&low.context).unwrap(), floor32);
    let floor32 = f64::from(floor32);
    println!(
        "FLOAT32 HSE06 SCF: free energy float64 {e64:.9} Ha, float32 {e32:.9} Ha (difference \
         {:.3e} Ha); iterations {} vs {}; converged {} vs {}; exchange residual {r64:.3e} vs \
         {r32:.3e} Ha; occupation floor {:.3e} vs {floor32:.3e}; occupied states kept {kept64} vs \
         {kept32}; seconds {wide_seconds:.2} vs {low_seconds:.2}",
        e32 - e64,
        reference.history.len(),
        state.history.len(),
        reference.converged,
        state.converged,
        1e-10_f64,
    );
    assert!(state.converged, "the float32 hybrid SCF did not converge");
    assert!((e32 - e64).abs() < 1e-3, "{:.3e}", e32 - e64);
    assert_eq!(kept64, kept32);
}

/// Level shifts reach the float32 SCF through its own public entry: a spin-polarized hydrogen
/// atom with a `p x p` shift of 0.05 Ha on every projector (one operator per spin channel) runs in
/// `f32` and its free energy is compared with the float64 crystal's, shifted the same way; the
/// shifted energy moves off the unshifted one, so the shift is applied.
#[test]
fn a_float32_crystal_takes_level_shifts_like_the_float64_one() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = setup_support::fixture_spec("h_spin_lda").input(&ctx);
    let setup = create_setup(&ctx, input, datasets).unwrap();
    let wide = setup.build(&ctx).unwrap();
    let low = setup.build_in::<f32>(&ctx).unwrap();
    let options = Options::default();
    let shift64: Vec<DMatrix<Complex<f64>>> = (0..wide.spins)
        .map(|_| DMatrix::identity(wide.p, wide.p) * Complex::new(0.05, 0.))
        .collect();
    let shift32: Vec<DMatrix<Complex<f32>>> = (0..low.spins)
        .map(|_| DMatrix::identity(low.p, low.p) * Complex::new(0.05, 0.))
        .collect();
    let plain = low.solve(&options).unwrap();
    let reference = wide.solve_with(&options, None, Some(&shift64)).unwrap();
    let state = low.solve_with(&options, None, Some(&shift32)).unwrap();
    let (e64, e32) = (reference.free_energy, f64::from(state.free_energy));
    println!(
        "FLOAT32 level shift: free energy float64 {e64:.9} Ha, float32 {e32:.9} Ha (difference \
         {:.3e} Ha); unshifted float32 {:.9} Ha; converged {} vs {}",
        e32 - e64,
        f64::from(plain.free_energy),
        reference.converged,
        state.converged,
    );
    // The shift is an operator of the eigenproblem, not a term of the energy: it shows in the
    // lowest level, which it moves up, and the float32 level follows the float64 one.
    let (level64, level32, plain_level) = (
        reference.eigenvalues[0][0],
        f64::from(state.eigenvalues[0][0]),
        f64::from(plain.eigenvalues[0][0]),
    );
    println!(
        "FLOAT32 level shift: lowest level float64 {level64:.9} Ha, float32 {level32:.9} Ha \
         (difference {:.3e} Ha); unshifted float32 {plain_level:.9} Ha",
        level32 - level64,
    );
    assert!(state.converged && reference.converged);
    assert!((e32 - e64).abs() < 1e-3, "{:.3e}", e32 - e64);
    assert!(
        (level32 - level64).abs() < 1e-3,
        "{:.3e}",
        level32 - level64
    );
    assert!(
        (level32 - plain_level).abs() > 1e-4,
        "the shift was not applied"
    );
}

/// The float32 meta-GGA SCF: silicon (SZ, a 10^3 grid) with r2SCAN on the Gamma point alone runs
/// its own SCF in `f32`, the kinetic-energy density (the starting guess from the core-Hamiltonian
/// orbitals, then each iteration's occupied orbitals) and its potential at `f32`; the free energy
/// and the iterations are compared with the float64 crystal's and printed.
#[test]
fn a_float32_r2scan_crystal_runs_its_own_scf_near_the_float64_one() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut spec = setup_support::silicon();
    spec.library = "pbe-sr";
    spec.functional = "r2scan";
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    let (input, datasets) = spec.input(&ctx);
    let setup = create_setup(&ctx, input, datasets).unwrap();
    let wide = setup.build(&ctx).unwrap();
    let low = setup.build_in::<f32>(&ctx).unwrap();
    let options = Options::default();
    let reference = wide.solve(&options).unwrap();
    let state = low.solve(&options).unwrap();
    let (e64, e32) = (reference.free_energy, f64::from(state.free_energy));
    println!(
        "FLOAT32 r2SCAN SCF: free energy float64 {e64:.9} Ha, float32 {e32:.9} Ha (difference \
         {:.3e} Ha); iterations {} vs {}; converged {} vs {}",
        e32 - e64,
        reference.history.len(),
        state.history.len(),
        reference.converged,
        state.converged,
    );
    assert!(state.converged, "the float32 meta-GGA SCF did not converge");
    assert!((e32 - e64).abs() < 1e-3, "{:.3e}", e32 - e64);
}
