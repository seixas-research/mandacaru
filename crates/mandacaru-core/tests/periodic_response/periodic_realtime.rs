//! Real-time propagation of a crystal in the velocity gauge (`periodic::optics::realtime`,
//! TDDFT_PLAN.md T6b), checked by identities of the engine's own numbers (section 13.8):
//!
//! - R8: with the Hamiltonian frozen (`Kernel::Independent`), the current equals the exact
//!   spectral evolution under `H_o + A_0 P_o`, at any time step and field;
//! - R10: in the linear limit the independent-particle current is the band sum's cosine series,
//!   and its dielectric function the closed form of the same transitions;
//! - R2: the orbitals stay orthonormal, the energy after a kick is conserved to `O(dt^2)`, and
//!   under a smooth ramp `dE/dt = Omega j . E`;
//! - R9b: a ramp to a static `A` leaves the current `-A (N - N_dia) / Omega` with the band sum's
//!   `N_dia` (a density-only kernel);
//! - R14: the current is bit-identical across `kpts` layouts and thread counts;
//! - R15: the whole-mesh start of a symmetry-reduced SCF has the SCF's density and energy;
//! - Si in R8, R10 and R2; `direction="all"` (the cubic tensor); a magnetic crystal's two
//!   unequal channels; DFT+U with the ramp-measured `N_dia`; r2SCAN with `tau~` (T6c-c); R13
//!   against the RPA head (recorded); and the F1/F2 comparison that sets the default (Q20);
//! - r2SCAN with a partial core in a field: the Fock matrix and the current (with its
//!   exchange-correlation term) are the derivatives of the energy, and `tau~` keeps the core's share.
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::berry_support;
use crate::setup_shells_support;

use crate::periodic_response_support::{generic_field, gradient};
use berry_support::*;
use mandacaru_math::{linalg::eigen, propagator::Channel, Context, C64};
use mandacaru_models::realtime::Kernel;
use mandacaru_models::{time_spectrum::dielectric_function, time_spectrum::Window};
use mandacaru_periodic::{
    bloch_mesh::MeshIndex, fields::sym_polar_fields, fields::sym_spinor_currents, node_map,
    optics::momentum::transitions, optics::momentum::Stars, optics::realtime::prepare,
    optics::realtime::propagate, optics::realtime::propagate_axes, optics::realtime::whole_because,
    optics::realtime::Field, optics::realtime::Formulation, optics::realtime::Prepared,
    optics::realtime::Request, setup::parse::AtomSpec, setup::parse::SetupInput,
};
use nalgebra::{DMatrix, Matrix3, Vector3};
use std::sync::Arc;

type Matrix = DMatrix<C64>;

/// The current of `prepared` evolved exactly under the frozen `H_o + A . P_o + A^2 / 2` at `times`.
/// The start is a whole mesh (no kept operation: a symmetry-free SCF, or a request with
/// `reduce = false`), so the sum over its k-points is the whole mesh's own.
fn exact_current(prepared: &Prepared, strength: f64, times: &[f64]) -> Vec<[f64; 3]> {
    let c = &prepared.crystal;
    assert!(
        c.permutations.is_empty(),
        "the exact current sums a whole mesh: prepare it with reduce = false"
    );
    let nk = c.points.len();
    let a = prepared.direction.map(|e| strength * e);
    let volume = c.grid.index.dv() * c.grid.index.points() as f64;
    let spectra: Vec<(Vec<f64>, Matrix)> = prepared
        .ground
        .iter()
        .enumerate()
        .map(|(idx, h)| {
            let mut h = h.clone();
            for axis in 0..3 {
                h += &prepared.momenta[idx % nk][axis] * C64::new(a[axis], 0.);
            }
            eigen(h).unwrap()
        })
        .collect();
    times
        .iter()
        .map(|&t| {
            let mut paramagnetic = [0.; 3];
            for (idx, channel) in prepared.channels.iter().enumerate() {
                let (levels, vectors) = &spectra[idx];
                let phases = Matrix::from_diagonal(&nalgebra::DVector::from_iterator(
                    levels.len(),
                    levels.iter().map(|e| C64::from_polar(1., -e * t)),
                ));
                let orbitals = vectors * phases * vectors.adjoint() * &channel.orbitals;
                let density = Channel {
                    orbitals,
                    occupations: channel.occupations.clone(),
                }
                .density();
                let weight = c.points[idx % nk].weight;
                for (axis, value) in paramagnetic.iter_mut().enumerate() {
                    *value += weight * (&density * &prepared.momenta[idx % nk][axis]).trace().re;
                }
            }
            std::array::from_fn(|axis| -(paramagnetic[axis] + c.electrons * a[axis]) / volume)
        })
        .collect()
}

#[test]
fn a_frozen_hamiltonian_gives_the_exact_spectral_current() {
    // R8: no rebuild, so the exponential is exact at any dt and any A_0 (here far from linear).
    let solved = lih_solved();
    let sampler = solved.sampler();
    for (time_step, steps) in [(0.2, 30), (0.6, 10)] {
        let mut request = Request::new([1., 0.3, 0.], 0.05, time_step, steps);
        request.kernel = Kernel::Independent;
        let prepared = prepare(&sampler, &request).unwrap();
        let run = prepared.propagate(&sampler, &request).unwrap();
        let exact = exact_current(&prepared, request.strength, &run.times);
        let scale = exact
            .iter()
            .flat_map(|j| j.iter())
            .fold(0f64, |t, v| t.max(v.abs()));
        let error = run
            .current
            .iter()
            .zip(&exact)
            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
            .fold(0f64, f64::max);
        eprintln!(
            "dt {time_step}: largest |j| {scale:.4e}, error {error:.2e}, norm {:.1e}, drift {:.1e}",
            run.worst_norm_error, run.energy_drift
        );
        assert!(scale > 1e-4 && error < 1e-12 * scale.max(1.), "{error:e}");
        assert!(run.worst_norm_error < 1e-10);
    }
}

/// `j(A_0) - j(-A_0)` over 2: the odd, linear-limit part of the corrected current along `e`.
fn odd_current(
    sampler: &mandacaru_periodic::bloch_mesh::Sampler<'_>,
    request: &Request,
) -> (
    Vec<f64>,
    mandacaru_periodic::optics::realtime::CrystalRealTime,
) {
    let plus = propagate(sampler, request).unwrap();
    let mut minus = request.clone();
    minus.strength = -request.strength;
    let minus = propagate(sampler, &minus).unwrap();
    let odd = plus
        .corrected
        .iter()
        .zip(&minus.corrected)
        .map(|(a, b)| 0.5 * (a - b))
        .collect();
    (odd, plus)
}

#[test]
fn the_independent_particle_current_is_the_band_sum_series() {
    // R10: j(t) = -(A_0 / Omega) sum_t (2 g w_t / gap_t) cos(gap_t t) after the deficit is
    // removed, and epsilon(z) = 1 + (4 pi / Omega) sum_t a_t / (gap_t^2 - z^2), a_t = 2 g w_t /
    // gap_t: the sign and the prefactor of the real-time dielectric function, from the band
    // sum of `transitions`, which shares only P with the propagation.
    let solved = lih_solved();
    let sampler = solved.sampler();
    let lines = transitions(
        &sampler,
        &Stars::whole(&MeshIndex::new([2, 1, 1], [0.; 3]).unwrap()).unwrap(),
        [1., 0., 0.],
    )
    .unwrap();
    let amplitudes: Vec<f64> = lines
        .weights
        .iter()
        .zip(&lines.gaps)
        .map(|(w, gap)| 2. * lines.degeneracy * w / gap)
        .collect();
    // The odd part leaves the third order: the error falls as A_0^2 (measured ratio below).
    let mut errors = vec![];
    let mut last = None;
    for strength in [2e-3, 1e-3] {
        let mut request = Request::new([1., 0., 0.], strength, 0.05, 2000);
        request.kernel = Kernel::Independent;
        let (odd, run) = odd_current(&sampler, &request);
        let oracle: Vec<f64> = run
            .times
            .iter()
            .map(|t| {
                -strength / run.volume
                    * amplitudes
                        .iter()
                        .zip(&lines.gaps)
                        .map(|(a, gap)| a * (gap * t).cos())
                        .sum::<f64>()
            })
            .collect();
        let scale = oracle.iter().fold(0f64, |t, v| t.max(v.abs()));
        let error = odd
            .iter()
            .zip(&oracle)
            .map(|(a, b)| (a - b).abs())
            .fold(0f64, f64::max)
            / scale;
        eprintln!(
            "LiH A_0 {strength}: N {}, N_dia {:.8}, largest |j| {scale:.4e}, relative error \
             {error:.2e}",
            run.electrons, run.diamagnetic
        );
        assert!((run.diamagnetic - lines.diamagnetic(1).total).abs() < 1e-12);
        errors.push(error);
        last = Some((odd, run, request, strength));
    }
    assert!(
        errors[1] < 1e-3 && errors[0] / errors[1] > 3.5,
        "{errors:?}"
    );
    let (odd, run, request, strength) = last.unwrap();

    let ctx = &solved.ctx;
    let damping = 0.1;
    let frequencies: Vec<f64> = (1..=60).map(|i| 0.025 * i as f64).collect();
    let epsilon = dielectric_function(
        ctx,
        &odd,
        request.time_step,
        strength,
        &frequencies,
        damping,
        Window::Exponential,
    )
    .unwrap();
    let mut worst = 0f64;
    let mut largest = 0f64;
    for (value, omega) in epsilon.values.as_slice().iter().zip(&frequencies) {
        let z = C64::new(*omega, damping);
        let closed = C64::new(1., 0.)
            + amplitudes
                .iter()
                .zip(&lines.gaps)
                .map(|(a, gap)| {
                    C64::new(4. * std::f64::consts::PI * a / run.volume, 0.) / (gap * gap - z * z)
                })
                .sum::<C64>();
        largest = largest.max(closed.im.abs());
        worst = worst.max((value - closed).norm());
    }
    eprintln!(
        "epsilon: largest |Im| {largest:.4e}, worst |difference| {worst:.2e}, tail {:.1e}",
        epsilon.tail
    );
    assert!(worst < 1e-3 * largest, "{worst:e} against {largest:e}");
}

#[test]
fn the_kicked_crystal_conserves_its_norm_and_energy() {
    // R2 (crystal): orthonormal orbitals, and an energy drift that falls as dt^2.
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mut drifts = vec![];
    for (time_step, steps) in [(0.4, 25), (0.2, 50)] {
        let request = Request::new([1., 0., 0.], 0.01, time_step, steps);
        let run = propagate(&sampler, &request).unwrap();
        eprintln!(
            "dt {time_step}: kick energy {:.4e} (N A^2 / 2 = {:.4e}), drift {:.3e} kick energies, \
             norm {:.1e}, builds {}, dt W {:.3}, j(0) {:.2e}, N_dia {:.6}",
            run.kick_energy,
            0.5 * run.electrons * 1e-4,
            run.energy_drift,
            run.worst_norm_error,
            run.builds,
            run.step_width,
            run.along[0] + 0.01 * run.electrons / run.volume,
            run.diamagnetic
        );
        assert!(run.worst_norm_error < 1e-8);
        assert!((run.kick_energy - 0.5 * run.electrons * 1e-4).abs() < 1e-3 * run.kick_energy);
        drifts.push(run.energy_drift);
    }
    assert!(drifts[1] < drifts[0] / 2.5, "{drifts:?}");
}

#[test]
fn a_ramp_balances_the_power_of_the_field() {
    // R2 (crystal): under A(t) = A_0 s(t) e, E(T) - E(0) = int Omega j . E dt with
    // E_field = -dA/dt (a smooth test field; the integral is the trapezoid of the samples).
    let solved = lih_solved();
    let sampler = solved.sampler();
    let strength = 0.02;
    let mut request = Request::new([1., 0., 0.], strength, 0.1, 200);
    request.field = Field::Ramp { duration: 20. };
    let run = propagate(&sampler, &request).unwrap();
    let rate = |t: f64| strength * request.field.rate(t);
    let power: Vec<f64> = run
        .times
        .iter()
        .zip(&run.along)
        .map(|(t, j)| -run.volume * j * rate(*t))
        .collect();
    let work: f64 = power
        .windows(2)
        .map(|w| 0.5 * (w[0] + w[1]) * request.time_step)
        .sum();
    let change = run.energy[run.energy.len() - 1] - run.energy[0];
    eprintln!(
        "ramp: energy change {change:.6e}, work {work:.6e}, norm {:.1e}",
        run.worst_norm_error
    );
    assert!(change.abs() > 1e-6);
    assert!(
        (change - work).abs() < 1e-3 * change.abs(),
        "{change:e} vs {work:e}"
    );
}

#[test]
fn the_current_does_not_depend_on_the_layout() {
    // R14: kpts lanes and threads change no bit of j(t).
    let cell = lih("lda-sr");
    let mut traces = vec![];
    for (threads, kpts) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
        let ctx = Context::new(Some(threads), 1 << 30)
            .unwrap()
            .with_layout(kpts, 1)
            .unwrap();
        let solved = solve_on(&cell, "raw", "SZ", ctx);
        let sampler = solved.sampler();
        let run = propagate(&sampler, &Request::new([1., 0., 0.], 0.01, 0.2, 10)).unwrap();
        traces.push(run.current);
    }
    for trace in &traces[1..] {
        assert_eq!(trace, &traces[0]);
    }
}

/// R14 with r2SCAN: the meta-GGA's `tau` and current pass, parallel over the k-points and summed in
/// k order, and its exchange-correlation current change no bit of `j(t)` across layouts.
#[test]
fn the_meta_gga_current_does_not_depend_on_the_layout() {
    let mut cell = lih("lda-sr");
    cell.functional = "r2scan";
    let mut traces = vec![];
    for (threads, kpts) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
        let ctx = Context::new(Some(threads), 1 << 30)
            .unwrap()
            .with_layout(kpts, 1)
            .unwrap();
        let solved = solve_on(&cell, "raw", "SZ", ctx);
        let sampler = solved.sampler();
        let mut request = Request::new([1., 0., 0.], 0.01, 0.2, 5);
        request.statics = Some([0.; 3]);
        traces.push(propagate(&sampler, &request).unwrap().current);
    }
    for trace in &traces[1..] {
        assert_eq!(trace, &traces[0]);
    }
}

/// Silicon (fcc, 10.26 Bohr) solved on a Gamma-centered 2^3 mesh reduced by its symmetry.
fn symmetric_silicon(ctx: &Context) -> (Arc<mandacaru_periodic::setup::PeriodicSetup>, Solved) {
    symmetric_silicon_on(ctx, [2, 2, 2])
}

/// [`symmetric_silicon`] on the Gamma-centered `mesh`.
fn symmetric_silicon_on(
    ctx: &Context,
    mesh: [usize; 3],
) -> (Arc<mandacaru_periodic::setup::PeriodicSetup>, Solved) {
    silicon_scf(ctx, mesh, true, "lda", None, TIGHT)
}

/// The tolerances every SCF start of this file is solved to.
const TIGHT: ScfTolerance = ScfTolerance {
    energy: 1e-11,
    density: 1e-9,
};

#[test]
fn the_whole_mesh_start_of_a_reduced_scf_is_the_scf_state() {
    // R15: the SCF used its operations (fewer k-points than the mesh); the propagation's own
    // whole-mesh start has the SCF's density and energy, and carries no current.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (setup, solved) = symmetric_silicon(&ctx);
    assert!(setup.kpoints_frac.len() < 8, "the SCF mesh was not reduced");
    let sampler = solved.sampler();
    let mut request = Request::new([0., 0., 1.], 0.01, 0.2, 2);
    request.reduce = false;
    let prepared = prepare(&sampler, &request).unwrap();
    assert_eq!(prepared.crystal.points.len(), 8);
    let peak = solved
        .state
        .density
        .as_slice()
        .iter()
        .fold(0f64, |t, v| t.max(v.abs()));
    eprintln!(
        "Si: {} SCF k-points, density change {:.2e} of {peak:.3e}, energy {:.10} vs SCF {:.10}, \
         stationarity {:.1e}",
        setup.kpoints_frac.len(),
        prepared.initial_density_change,
        prepared.ground_energy,
        solved.state.energy,
        prepared.stationarity
    );
    assert!(prepared.initial_density_change < 1e-6 * peak);
    assert!((prepared.ground_energy - solved.state.energy).abs() < 1e-7);
    let run = prepared.propagate(&sampler, &request).unwrap();
    let paramagnetic = run.current[0][2] + 0.01 * run.electrons / run.volume;
    assert!(
        paramagnetic.abs() < 1e-9,
        "the start carries a current {paramagnetic:e}"
    );
}

/// One kick along `z` on a symmetric silicon SCF, propagated on the stars of the field's little
/// group and on the whole mesh (same SCF, same tight corrector): the largest differences of
/// every trace, printed before they are judged.
fn little_group_against_whole(
    mesh: [usize; 3],
    direction: [f64; 3],
    operations: usize,
    steps: usize,
) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, solved) = symmetric_silicon_on(&ctx, mesh);
    let mut request = Request::new(direction, 0.01, 0.2, steps);
    request.corrector_tolerance = 1e-11;
    request.max_corrector_iterations = 20;
    let diff = reduced_against_whole(&format!("Si {mesh:?}"), &solved, &mut request, operations);
    diff.assert_agrees(true);
}

/// The largest differences between a run on the little group of the field and the whole-mesh run
/// of the same request, trace by trace, and the reduced current across the field.
struct Differences {
    current: f64,
    vector: f64,
    along: f64,
    corrected: f64,
    energy: f64,
    statics: f64,
    /// The diamagnetic band sum along the field, and the share of it above the Nyquist frequency:
    /// scalars that the stars' sum gives as the whole mesh does.
    band_sum: f64,
    aliased: f64,
    /// The static current of a moved basis's ground state (zero for the fixed basis).
    offset: f64,
    /// The reduced run's start against the SCF's density, every channel (a magnetic crystal's
    /// magnetization included), in units of the density's peak.
    initial: f64,
    across: f64,
    scale: f64,
}

impl Differences {
    /// Every trace agrees to 1e-10 (the gate), and, for a crystal that responds along the field
    /// only (`along_only`), the reduced current across it vanishes.
    fn assert_agrees(&self, along_only: bool) {
        assert!(
            self.scale > 1e-8,
            "the kick left no current: {:e}",
            self.scale
        );
        for (what, error) in [
            ("current", self.current),
            ("corrected current", self.vector),
            ("along", self.along),
            ("corrected", self.corrected),
            ("N_dia vector", self.statics),
            ("band sum", self.band_sum),
            ("aliased share", self.aliased),
            ("energy", self.energy),
            ("static current", self.offset),
        ] {
            assert!(error < 1e-10, "{what}: {error:e}");
        }
        assert!(
            self.initial < 1e-6,
            "the start differs from the SCF's density by {:e} of its peak",
            self.initial
        );
        if along_only {
            assert!(
                self.across < 1e-10,
                "a current across the field: {:e}",
                self.across
            );
        }
    }
}

/// `request` propagated on the stars of the field's little group and on the whole mesh
/// (`reduce = false`) of the SCF `solved`: the mesh sizes and the operation count are asserted,
/// the differences are printed and returned.
fn reduced_against_whole(
    label: &str,
    solved: &Solved,
    request: &mut Request,
    operations: usize,
) -> Differences {
    use mandacaru_periodic::optics::realtime::CrystalRealTime;
    let sampler = solved.sampler();
    let direction = request.direction;
    // The seconds of the start and of the propagation, of each run.
    let timed = |request: &Request| {
        let started = std::time::Instant::now();
        let prepared = prepare(&sampler, request).unwrap();
        let start = started.elapsed().as_secs_f64();
        let run = prepared.propagate(&sampler, request).unwrap();
        (run, start, started.elapsed().as_secs_f64() - start)
    };
    request.reduce = true;
    let (reduced, reduced_start, reduced_steps) = timed(request);
    request.reduce = false;
    let (whole, whole_start, whole_steps) = timed(request);
    eprintln!(
        "  [{label}, {}] reduced run: start {reduced_start:.1} s, steps {reduced_steps:.1} s; \
         whole run: start {whole_start:.1} s, steps {whole_steps:.1} s",
        request.formulation.name(),
    );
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
    let band_sum = (reduced.band_sum - whole.band_sum).abs();
    let aliased = (reduced.aliased_weight - whole.aliased_weight).abs();
    let statics = reduced
        .diamagnetic_vector
        .iter()
        .zip(&whole.diamagnetic_vector)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    let scale = whole.corrected.iter().fold(0f64, |t, v| t.max(v.abs()));
    let peak = solved
        .state
        .density
        .as_slice()
        .iter()
        .fold(0f64, |t, v| t.max(v.abs()));
    // A cubic crystal without a magnetization responds along the field: the current across it
    // vanishes in the whole run, and the reduced one must be brought to zero by the group
    // average (its raw star sum is not).
    let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    let e = direction.map(|v| v / norm);
    let across = reduced
        .current
        .iter()
        .flat_map(|j| {
            let along: f64 = (0..3).map(|a| j[a] * e[a]).sum();
            (0..3).map(move |a| (j[a] - along * e[a]).abs())
        })
        .fold(0f64, f64::max);
    eprintln!(
        "{label} along {direction:?} ({}): {} of {} k-points, {} operations (whole: {} operations, \
         {:?}); largest |corrected| {scale:.3e}, reduced current across the field {across:.1e}; \
         reduced minus whole: current \
         {current:.2e}, corrected current {vector:.2e}, along {along:.2e}, corrected {corrected:.2e}, \
         energy {energy:.2e}, N_dia vector {statics:.2e}, band sum {band_sum:.2e}, aliased {aliased:.2e}, initial density \
         {:.2e} / {:.2e}",
        request.formulation.name(),
        reduced.kpoints,
        reduced.kpoints_whole,
        reduced.operations,
        whole.operations,
        whole.whole_because,
        reduced.initial_density_change,
        whole.initial_density_change,
    );
    assert_eq!(whole.kpoints, whole.mesh.iter().product::<usize>());
    assert_eq!(whole.operations, 1);
    assert_eq!(reduced.kpoints_whole, whole.kpoints);
    assert!(reduced.kpoints < whole.kpoints, "the mesh was not reduced");
    assert_eq!(
        reduced.operations, operations,
        "the stabilizer of {direction:?}"
    );
    Differences {
        current,
        vector,
        along,
        corrected,
        energy,
        statics,
        band_sum,
        aliased,
        offset: (reduced.static_current - whole.static_current).abs(),
        initial: reduced.initial_density_change / peak,
        across,
        scale,
    }
}

#[test]
fn the_little_group_of_a_kick_reproduces_the_whole_mesh_run() {
    // The kicked Hamiltonian is invariant under the unitary operations that fix the field's
    // direction (C4v for a kick along z on cubic Si), not under time reversal: the propagation
    // keeps one k-point per star of that group and must give the whole mesh's current.
    little_group_against_whole([2, 2, 2], [0., 0., 1.], 8, 4);
}

#[test]
fn the_little_group_reduction_holds_on_a_mesh_odd_in_every_direction() {
    // A 3^3 mesh has points that are not their own `-k`, which the 2^3 mesh cannot show: a
    // reduction that still paired `k` with `-k` would drop points the kick distinguishes and
    // miss the whole mesh's current.
    little_group_against_whole([3, 3, 3], [0., 0., 1.], 8, 3);
}

#[test]
fn the_group_average_completes_the_current_of_a_field_off_the_axes() {
    // A field in a mirror plane (1, 0.3, 0) keeps two operations: the star sum of the current
    // has a spurious component across the mirror, which the average over the group removes.
    little_group_against_whole([3, 3, 3], [1., 0.3, 0.], 2, 3);
}

/// A kick of `formulation` with the tight corrector of the comparisons.
fn tight_request(direction: [f64; 3], steps: usize, formulation: Formulation) -> Request {
    let mut request = Request::new(direction, 0.01, 0.2, steps);
    request.formulation = formulation;
    request.corrector_tolerance = 1e-11;
    request.max_corrector_iterations = 20;
    request
}

#[test]
fn the_moved_basis_on_the_little_group_reproduces_the_whole_mesh_run() {
    // The moved basis propagates the bands field-free on the mesh shifted by the field, `k + A e`.
    // An operation with `R e = e` maps `k + A e` to `R k + A e`: the shifted mesh has the stars of
    // the unshifted one, so the moved run lists one point of each (shifted), with the same
    // operations and weights, and gives the whole mesh's current, its static current and energy.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, solved) = symmetric_silicon_on(&ctx, [2, 2, 2]);
    let mut request = tight_request([0., 0., 1.], 4, Formulation::Moved);
    let diff = reduced_against_whole("Si [2, 2, 2]", &solved, &mut request, 8);
    diff.assert_agrees(true);
}

#[test]
fn the_moved_basis_reduction_holds_for_a_field_off_the_axes_on_an_odd_mesh() {
    // A 3^3 mesh shifted by the field is not closed under `-k` (the whole run lists it as it is),
    // and a field in a mirror plane keeps two operations: the vector the stars sum, the moved
    // basis's static current, is completed by the group average.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, solved) = symmetric_silicon_on(&ctx, [3, 3, 3]);
    let mut request = tight_request([1., 0.3, 0.], 3, Formulation::Moved);
    let diff = reduced_against_whole("Si [3, 3, 3]", &solved, &mut request, 2);
    // The uncorrected current of the moved basis keeps its static part across a field off the
    // axes (5.8e-9 here, the whole run's too), so only the agreement is asserted.
    diff.assert_agrees(false);
}

#[test]
fn a_spinor_crystal_runs_on_the_little_group_of_the_kick() {
    // A crystal of hydrogen molecules on the spin-orbit datasets (`lda-fr`, a time-reversal spinor
    // crystal): the charge is a scalar the setup's operations complete, the current is the vector
    // the star sum leaves incomplete, and the spin-orbit term is the same at every k. The unitary
    // little group of the field acts through its SU(2) lift on the states, which no sum of this
    // propagation reads: it reads the charge and the current only.
    dihydrogen_against_whole(Formulation::Fixed, LDA, 2);
}

#[test]
fn the_moved_basis_of_a_spinor_crystal_runs_on_the_little_group_of_the_kick() {
    // The same crystal in the moved formulation: the spinor bands are transferred to `k + A e`
    // and the static current of that basis is completed by the group average.
    dihydrogen_against_whole(Formulation::Moved, LDA, 2);
}

/// What a hydrogen test crystal is made of: spinor or collinear, its functional and a DFT+U
/// request.
#[derive(Clone, Copy)]
struct Model {
    spinor: bool,
    functional: &'static str,
    hubbard: Option<&'static str>,
}

/// The local-density approximation alone, as a spinor crystal.
const LDA: Model = Model {
    spinor: true,
    functional: "lda",
    hubbard: None,
};

/// A U on the 1s shell of hydrogen: the occupations of a spinor crystal are a 2 x 2 matrix in
/// spin, complex once the kick drives a current.
const HYDROGEN_U: Model = Model {
    spinor: true,
    functional: "lda",
    hubbard: Some(r#"{"H": {"l": "s", "U": 4.0}}"#),
};

/// The same U on a collinear crystal (one spin channel).
const COLLINEAR_U: Model = Model {
    spinor: false,
    functional: "lda",
    hubbard: Some(r#"{"H": {"l": "s", "U": 4.0}}"#),
};

/// A meta-GGA, whose kinetic current the propagation reads point by point.
const R2SCAN: Model = Model {
    spinor: true,
    functional: "r2scan",
    hubbard: None,
};

/// Hydrogen molecules (bond 1.4 Bohr along `z`, in a 6 Bohr cube; `SZ`, so the occupied bonding
/// pair and the empty antibonding one) as a crystal of `model`, solved with its symmetry (the
/// group of the tetragonal cell) on the Gamma-centered `mesh`: a spinor crystal on the spin-orbit
/// datasets, or a collinear one on the scalar-relativistic ones.
fn dihydrogen(ctx: &Context, mesh: [usize; 3], model: Model) -> Solved {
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
        precision: "float64".into(),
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
    solve_input(ctx, input, datasets, TIGHT).1
}

/// The hydrogen crystal of `model` (a 2 x 2 x 1 mesh: the four points of the plane across the
/// bond, three stars of the fourfold axis and its mirrors) kicked along its bond for `steps`: the
/// little group's run against the whole mesh's (the group of the field is C4v, 8 operations).
fn dihydrogen_against_whole(formulation: Formulation, model: Model, steps: usize) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let solved = dihydrogen(&ctx, [2, 2, 1], model);
    assert_eq!(solved.crystal.spinor, model.spinor);
    assert!(!model.spinor || solved.crystal.time_reversal);
    let mut request = tight_request([0., 0., 1.], steps, formulation);
    let label = format!(
        "{} H2 [2, 2, 1]",
        if model.spinor { "spinor" } else { "collinear" }
    );
    let diff = reduced_against_whole(&label, &solved, &mut request, 8);
    diff.assert_agrees(true);
}

/// A simple-cubic lattice of hydrogen atoms (6 Bohr), spinor (`lda-fr`), ferromagnetic along the
/// unit vector `moment` (one Bohr magneton per cell): a magnetic spinor insulator whose exchange
/// splitting separates the filled band from the empty ones, on the Gamma-centered `mesh`. The
/// `SZP` basis (the 1s function and one shell of p functions) lets the kick move the state: with
/// a lone function the momentum matrix is a multiple of the identity and the occupied band does
/// not evolve.
fn ferromagnetic_hydrogen(
    ctx: &Context,
    mesh: [usize; 3],
    moment: [f64; 3],
    model: Model,
) -> Solved {
    let datasets = vec![Arc::new(setup_shells_support::dataset(ctx, "lda-fr", "H"))];
    let input = SetupInput {
        mesh: Some((mesh, true)),
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_diagonal(&Vector3::new(6., 6., 6.)),
        grid_shape: [12, 12, 12],
        atoms: vec![AtomSpec {
            species: 0,
            symbol: "H".into(),
            fractional: [0.; 3],
            moment: 1.,
        }],
        kpoints_frac: vec![],
        weights: vec![],
        functional: model.functional.into(),
        precision: "float64".into(),
        basis_size: "SZP".into(),
        spinor: true,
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
    solve_directed(ctx, input, datasets, vec![moment], TIGHT).1
}

#[test]
fn a_magnetic_spinor_crystal_is_completed_by_the_unitary_operations_of_the_field() {
    // The magnetization is an axial vector: a unitary operation maps it by `det(R) R`, and the
    // anti-unitary operations of the magnetic group are no symmetry of a kick. Ferromagnetic
    // hydrogen along `z` has the unitary group 4/m; a kick along `x` keeps {E, M_z}: the mirror
    // across the moment keeps it (an axial vector maps by `-R m`, `m_z` to `m_z`), while the mirror
    // containing it and the twofold axes across it reverse it. The start's `m_z`, whose density
    // the run compares with the SCF's in every channel, is therefore kept by the axial rule and
    // projected to zero by a polar one (a kick along `z` would keep the four rotations about it,
    // which cannot tell the two rules apart, so it is not run). The spin-orbit coupling of
    // hydrogen is negligible, so the kick induces no measurable transverse magnetization here:
    // what the run checks of it is the current and the energy, which read the magnetization
    // through the exchange-correlation field.
    magnetic_hydrogen_against_whole(
        [0., 0., 1.],
        2,
        &[([1., 0., 0.], 2)],
        Formulation::Fixed,
        LDA,
    );
}

#[test]
fn the_moved_basis_of_a_magnetic_spinor_crystal_runs_on_the_little_group_of_the_kick() {
    // The moved basis of the same magnet, kicked across its moment (the mirror keeps `m_z`), on
    // the three points along the moment alone.
    magnetic_hydrogen_against_whole(
        [0., 0., 1.],
        1,
        &[([1., 0., 0.], 2)],
        Formulation::Moved,
        LDA,
    );
}

#[test]
fn a_spinor_crystal_with_dft_plus_u_runs_on_the_little_group_of_the_kick() {
    // The 1s shells of hydrogen carry a spin matrix, `n^a <- (1/|G|) sum_g (U^dagger kron T) n^{g(a)}
    // (U kron T^dagger)` with the SU(2) lift `U` of each unitary operation and the shell table `T`
    // (trivial for an s shell). The time-reversal crystal of hydrogen molecules keeps the 8
    // operations of C4v for a kick along the bond: the two atoms are swapped by the mirrors across
    // it, so the image atom's block is read.
    dihydrogen_against_whole(Formulation::Fixed, HYDROGEN_U, 2);
}

#[test]
fn the_moved_basis_of_a_spinor_crystal_with_dft_plus_u_runs_on_the_little_group_of_the_kick() {
    // The moved basis lists the stars shifted by the field; the occupations of its mesh are
    // completed by the same operations (`R (k + A e) = R k + A e`).
    dihydrogen_against_whole(Formulation::Moved, HYDROGEN_U, 1);
}

#[test]
fn the_moved_basis_of_a_collinear_crystal_with_dft_plus_u_runs_on_the_little_group_of_the_kick() {
    // The same on one spin channel: the shell occupations are a number per shell, complex once the
    // kick drives a current, summed on the mesh shifted by the field and completed by the 8
    // operations of the field's little group.
    dihydrogen_against_whole(Formulation::Moved, COLLINEAR_U, 2);
}

#[test]
fn a_magnetic_spinor_crystal_with_dft_plus_u_is_completed_by_the_unitary_operations_of_the_field() {
    // Ferromagnetic hydrogen along `z` with a U on its 1s shell, kicked along `x`: the kept group
    // is {E, M_z}, whose spin matrix is the half-turn about the moment (the mirror is a twofold
    // axis times the inversion, which leaves the axial spin alone). The spin matrix of the shell
    // is diagonal along the moment, so this gate reads the atom map and the identity of the
    // spin block, not the sense of the SU(2) lift: the hydrogen atom has no spin-orbit coupling
    // to tell it apart (the sense is derived in the doc of `Averager::apply_spinor` and gated by
    // the hydrogen iodide crystal of `periodic_realtime_little_group`).
    magnetic_hydrogen_against_whole(
        [0., 0., 1.],
        2,
        &[([1., 0., 0.], 2)],
        Formulation::Fixed,
        HYDROGEN_U,
    );
}

#[test]
fn the_little_group_of_a_kick_follows_the_direction_of_the_moments_of_the_scf() {
    // The group of the field is detected again from the SCF's initial moments, which point along
    // `x` here: the unitary group is 4/m about `x`, and a kick along `z` keeps {E, M_x}. A group
    // detected for moments along `+z` (what the setup assumed before it took the SCF's
    // directions) is another group, whose rotations carry this state's `m_x` onto `m_y` or
    // reverse it: the two groups may keep the same number of operations on this mesh (it does not
    // carry the fourfold axis about `z`), so what separates them is the start's density, which
    // the comparison with the SCF's covers in every channel.
    magnetic_hydrogen_against_whole(
        [1., 0., 0.],
        2,
        &[([0., 0., 1.], 2)],
        Formulation::Fixed,
        LDA,
    );
}

#[test]
fn a_spin_current_that_the_group_carries_is_unchanged_by_its_completion() {
    // `m = grad(phi) x grad(psi)` of two scalars that the kept operations leave alone is an axial
    // vector field that they leave alone, and `J_{ai} = d_i m_a` a spin current (an axial index
    // and a polar one) that they do too, with the charge current `grad(phi)` beside it. The
    // completion must keep all four channels to round-off, under the proper rotations about the
    // moment (a kick along it: the spin index turns with the space index) and under the mirror
    // across the moment (a kick across it: the axial index gains the sign of the determinant). Two
    // negative controls: a generic field changes, and so does the invariant tensor under the rule
    // of a polar vector per channel, which leaves the spin index alone.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let solved = ferromagnetic_hydrogen(&ctx, [2, 2, 3], [0., 0., 1.], LDA);
    let sampler = solved.sampler();
    for (direction, operations) in [([0., 0., 1.], 4), ([1., 0., 0.], 2)] {
        let prepared = prepare(&sampler, &Request::new(direction, 0.01, 0.2, 1)).unwrap();
        let c = &prepared.crystal;
        assert_eq!(c.permutations.len(), operations);
        let shape = c.grid.index.shape();
        let n = c.grid.index.points();
        let invariant = |shift: f64| {
            let mut out = vec![0f64; n];
            node_map::average(
                shape,
                &c.permutations,
                &generic_field(shape, shift),
                &mut out,
            );
            out
        };
        let (phi, psi) = (invariant(0.), invariant(0.37));
        let (dphi, dpsi) = (gradient(c, &phi), gradient(c, &psi));
        let mut current = dphi.clone();
        for a in 0..3 {
            let (b, d) = ((a + 1) % 3, (a + 2) % 3);
            let m: Vec<f64> = (0..n)
                .map(|r| dphi[b * n + r] * dpsi[d * n + r] - dphi[d * n + r] * dpsi[b * n + r])
                .collect();
            current.extend(gradient(c, &m));
        }
        let scale = current.iter().fold(0f64, |t, v| t.max(v.abs()));
        let mut completed = vec![0f64; current.len()];
        sym_spinor_currents(c, &current, &mut completed).unwrap();
        let change = |a: &[f64], b: &[f64]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f64, f64::max)
        };
        let kept = change(&current, &completed);
        // The generic field's gradient is a charge current and, in every spin channel, a generic
        // tensor.
        let generic: Vec<f64> = (0..4)
            .flat_map(|a| gradient(c, &generic_field(shape, 0.11 * (a + 1) as f64)))
            .collect();
        let mut generic_completed = vec![0f64; generic.len()];
        sym_spinor_currents(c, &generic, &mut generic_completed).unwrap();
        let moved = change(&generic, &generic_completed);
        // Each channel as a polar vector, the spin index left alone.
        let mut per_channel = vec![0f64; current.len()];
        sym_polar_fields(c, &current, &mut per_channel).unwrap();
        let wrong = change(&current, &per_channel);
        eprintln!(
            "{direction:?}, {operations} operations: scale {scale:.3e}; invariant change {kept:.2e}; \
             generic change {moved:.2e}; polar per channel {wrong:.2e}"
        );
        assert!(
            kept < 1e-12 * scale,
            "the completion moved an invariant spin current: {kept:e}"
        );
        assert!(
            moved > 1e-3 * scale,
            "the completion left a generic field alone"
        );
        assert!(
            wrong > 1e-3 * scale,
            "a polar vector per channel carries the tensor: {wrong:e}"
        );
    }
}

#[test]
fn a_spinor_crystal_with_a_meta_gga_runs_on_the_little_group_of_the_kick() {
    // r2SCAN on the time-reversal crystal of hydrogen molecules: `tau` is a scalar the setup's
    // operations complete and the charge current `j` a polar vector, both summed over the stars
    // only; the kinetic density `tau~` reads them point by point.
    dihydrogen_against_whole(Formulation::Fixed, R2SCAN, 2);
}

#[test]
fn a_magnetic_spinor_crystal_with_a_meta_gga_completes_its_spin_current() {
    // Ferromagnetic hydrogen with r2SCAN: its three spin currents (an axial index and a polar
    // one) are completed by `det(R) (R^T kron R^T)`, and its `tau` by the axial rule. A kick along
    // the moment keeps its four rotations; the convention of the tensor is pinned apart, on a
    // field that the group carries (`a_spin_current_that_the_group_carries_...`), since the
    // spin currents of a hydrogen magnet along its moment hold no weight across it.
    magnetic_hydrogen_against_whole(
        [0., 0., 1.],
        2,
        &[([0., 0., 1.], 4)],
        Formulation::Fixed,
        R2SCAN,
    );
}

/// Ferromagnetic hydrogen with its moment along `moment`, kicked along each
/// `(direction, operations)`: the little group's run against the whole mesh's. The mesh has
/// three points along the moment, where the mirror across it pairs `k` with `-k`, and `across`
/// (1 or 2) along each of the other axes: 2 x 2 x 3 for a moment along `z`, 3 x 2 x 2 along `x`.
fn magnetic_hydrogen_against_whole(
    moment: [f64; 3],
    across: usize,
    kicks: &[([f64; 3], usize)],
    formulation: Formulation,
    model: Model,
) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let axis = (0..3).position(|a| moment[a] != 0.).unwrap();
    let mesh = std::array::from_fn(|a| if a == axis { 3 } else { across });
    let solved = ferromagnetic_hydrogen(&ctx, mesh, moment, model);
    assert!(solved.crystal.spinor && !solved.crystal.time_reversal);
    let n = solved.crystal.grid.index.points();
    let total: f64 = solved.state.density.as_slice()[(1 + axis) * n..(2 + axis) * n]
        .iter()
        .sum::<f64>()
        * solved.crystal.grid.index.dv();
    eprintln!("ferromagnetic H along {moment:?}: moment {total:.4} per cell");
    assert!(total.abs() > 0.5, "the SCF is not magnetic: {total}");
    for &(direction, operations) in kicks {
        let mut request = tight_request(direction, 1, formulation);
        if model.hubbard.is_some() {
            // The static response of a magnetic +U shell converges to 3e-11 in the density in 300
            // iterations, short of its 1e-12 stop; the traces do not read it.
            request.statics = Some([0.; 3]);
        }
        let label = format!("ferromagnetic H {mesh:?}");
        let diff = reduced_against_whole(&label, &solved, &mut request, operations);
        diff.assert_agrees(false);
    }
}

#[test]
fn a_run_the_reduction_cannot_carry_stays_on_the_whole_mesh_and_says_why() {
    // An SCF that used no symmetry may hold a broken symmetry the group would project out: the
    // run lists the whole mesh and names the reason, for either formulation.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, plain) = silicon_scf(&ctx, [2, 2, 2], false, "lda", None, TIGHT);
    let mut request = Request::new([0., 0., 1.], 0.01, 0.2, 1);
    request.kernel = Kernel::Independent;
    for formulation in [Formulation::Fixed, Formulation::Moved] {
        request.formulation = formulation;
        let run = propagate(&plain.sampler(), &request).unwrap();
        eprintln!(
            "{} run without symmetry: {} of {} k-points, {} operations, {:?}",
            formulation.name(),
            run.kpoints,
            run.kpoints_whole,
            run.operations,
            run.whole_because
        );
        assert_eq!((run.kpoints, run.kpoints_whole, run.operations), (8, 8, 1));
        assert!(run
            .whole_because
            .is_some_and(|why| why.contains("no symmetry")));
    }
    // Another mesh than the SCF's: the SCF kept the operations its own mesh carries, which the
    // little group of the 3^3 mesh need not be a subset of.
    let (_, solved) = symmetric_silicon(&ctx);
    let sampler = solved.sampler();
    request.formulation = Formulation::Moved;
    assert_eq!(whole_because(&sampler, &request), None);
    request.formulation = Formulation::Fixed;
    assert_eq!(whole_because(&sampler, &request), None);
    request.mesh = Some([2, 2, 2]);
    assert_eq!(whole_because(&sampler, &request), None);
    request.mesh = Some([3, 3, 3]);
    let reason = whole_because(&sampler, &request);
    eprintln!("a 3^3 mesh on a 2^3 SCF: {reason:?}");
    assert!(reason.is_some_and(|why| why.contains("not the SCF's")));
}

#[test]
fn unsupported_requests_are_refused_by_name() {
    assert!(Kernel::parse("rpa")
        .unwrap_err()
        .to_string()
        .contains("hartree"));
    let solved = lih_solved();
    let sampler = solved.sampler();
    let zero = Request::new([1., 0., 0.], 0., 0.2, 1);
    assert!(propagate(&sampler, &zero)
        .unwrap_err()
        .to_string()
        .contains("strength"));
    let fast = Request::new([1., 0., 0.], 0.01, 50., 1);
    assert!(propagate(&sampler, &fast)
        .unwrap_err()
        .to_string()
        .contains("time_step"));
}

#[test]
fn a_spin_polarized_closed_shell_and_pbe_propagate() {
    // A closed shell run spin-polarized (two equal channels) carries the unpolarized current, and
    // PBE (pbe-sr LiH) conserves its energy after a kick like LDA.
    let request = Request::new([1., 0., 0.], 0.01, 0.2, 20);
    let plain = lih_solved();
    let mut polarized = lih("lda-sr");
    polarized.spin = true;
    let polarized = solve(&polarized);
    let a = propagate(&plain.sampler(), &request).unwrap();
    let b = propagate(&polarized.sampler(), &request).unwrap();
    let scale = a.along.iter().fold(0f64, |t, v| t.max(v.abs()));
    let difference = a
        .along
        .iter()
        .zip(&b.along)
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max);
    eprintln!(
        "LiH spin-polarized against unpolarized: |j| {scale:.4e}, difference {difference:.2e}, \
         N_dia {:.8} / {:.8}",
        a.diamagnetic, b.diamagnetic
    );
    assert!(difference < 1e-8 * scale, "{difference:e}");
    assert!((a.diamagnetic - b.diamagnetic).abs() < 1e-8);
    let mut pbe = lih("pbe-sr");
    pbe.functional = "pbe";
    let pbe = solve(&pbe);
    let run = propagate(&pbe.sampler(), &request).unwrap();
    eprintln!(
        "LiH PBE: drift {:.3e} kick energies, norm {:.1e}, N_dia {:.6}",
        run.energy_drift, run.worst_norm_error, run.diamagnetic
    );
    assert!(run.energy_drift < 1e-3 && run.worst_norm_error < 1e-10);
}

#[test]
fn the_independent_particle_spectrum_obeys_kramers_kronig_and_the_f_sum() {
    // R11 on the independent-particle run (LiH): on the line z = omega + i gamma, f = epsilon - 1
    // is analytic above and real-time symmetric, so Re f(omega) = (2 / pi) P int omega' Im f /
    // (omega'^2 - omega^2), and int omega Im epsilon d omega = 2 pi^2 N_dia / Omega for the
    // corrected current (whatever gamma), 2 pi^2 N / Omega for the raw one (its Drude term).
    let solved = lih_solved();
    let sampler = solved.sampler();
    let strength = 1e-3;
    let mut request = Request::new([1., 0., 0.], strength, 0.1, 6000);
    request.kernel = Kernel::Independent;
    let (corrected, run) = odd_current(&sampler, &request);
    let mut minus = request.clone();
    minus.strength = -strength;
    let other = propagate(&sampler, &minus).unwrap();
    let raw: Vec<f64> = run
        .along
        .iter()
        .zip(&other.along)
        .map(|(a, b)| 0.5 * (a - b))
        .collect();
    let (damping, step, top) = (0.05, 0.004, 24.);
    let frequencies: Vec<f64> = (1..=(top / step) as usize)
        .map(|i| i as f64 * step)
        .collect();
    let epsilon = |signal: &[f64]| {
        dielectric_function(
            &solved.ctx,
            signal,
            request.time_step,
            strength,
            &frequencies,
            damping,
            Window::Exponential,
        )
        .unwrap()
        .values
        .as_slice()
        .to_vec()
    };
    let (good, drude) = (epsilon(&corrected), epsilon(&raw));
    let moment = |values: &[C64]| -> f64 {
        frequencies
            .iter()
            .zip(values)
            .map(|(w, e)| w * e.im * step)
            .sum()
    };
    let pi2 = 2. * std::f64::consts::PI.powi(2) / run.volume;
    let (sum_good, sum_drude) = (moment(&good), moment(&drude));
    eprintln!(
        "f-sum: corrected {sum_good:.6e} against 2 pi^2 N_dia / Omega {:.6e}; raw {sum_drude:.6e} \
         against 2 pi^2 N / Omega {:.6e}",
        pi2 * run.diamagnetic,
        pi2 * run.electrons
    );
    assert!((sum_good / (pi2 * run.diamagnetic) - 1.).abs() < 1e-2);
    assert!((sum_drude / (pi2 * run.electrons) - 1.).abs() < 1e-2);
    // Kramers-Kronig at the midpoints between frequency samples (a principal value by symmetry).
    let mut worst = 0f64;
    let mut largest = 0f64;
    for i in (100..frequencies.len() / 4).step_by(50) {
        let omega = frequencies[i] + 0.5 * step;
        let direct = 0.5 * (good[i].re + good[i + 1].re) - 1.;
        let transformed: f64 = frequencies
            .iter()
            .zip(&good)
            .map(|(w, e)| 2. / std::f64::consts::PI * w * e.im / (w * w - omega * omega) * step)
            .sum();
        largest = largest.max(direct.abs());
        worst = worst.max((direct - transformed).abs());
    }
    eprintln!(
        "Kramers-Kronig: largest |Re epsilon - 1| {largest:.4e}, worst difference {worst:.2e}"
    );
    assert!(worst < 2e-2 * largest, "{worst:e} against {largest:e}");
}

#[test]
fn the_moved_basis_with_a_frozen_hamiltonian_is_exact() {
    // R8 for F2: the transferred bands evolve field-free under the frozen H_o at k + A, so the
    // current equals the exact spectral evolution there (no A in H, none in j), at any dt.
    let solved = lih_solved();
    let sampler = solved.sampler();
    for (time_step, steps) in [(0.2, 30), (0.6, 10)] {
        let mut request = Request::new([1., 0.3, 0.], 0.05, time_step, steps);
        request.kernel = Kernel::Independent;
        request.formulation = Formulation::Moved;
        let prepared = prepare(&sampler, &request).unwrap();
        let run = prepared.propagate(&sampler, &request).unwrap();
        let exact = exact_current(&prepared, 0., &run.times);
        let scale = exact
            .iter()
            .flat_map(|j| j.iter())
            .fold(0f64, |t, v| t.max(v.abs()));
        let error = run
            .current
            .iter()
            .zip(&exact)
            .flat_map(|(a, b)| (0..3).map(move |k| (a[k] - b[k]).abs()))
            .fold(0f64, f64::max);
        eprintln!(
            "F2 dt {time_step}: largest |j| {scale:.4e}, error {error:.2e}, transfer defect \
             {:.2e}, static current {:.3e}",
            run.transfer_defect, run.static_current
        );
        assert!(scale > 1e-5 && error < 1e-12 * scale.max(1.), "{error:e}");
    }
}

/// Silicon (fcc, 10.26 Bohr, two atoms) on 20^3 points and a 4^3 whole mesh.
fn silicon() -> Cell {
    let a = 10.26 / 2.;
    Cell {
        library: "lda-sr",
        symbols: vec!["Si", "Si"],
        lattice: Matrix3::from_columns(&[
            Vector3::new(0., a, a),
            Vector3::new(a, 0., a),
            Vector3::new(a, a, 0.),
        ]),
        grid: [16, 16, 16],
        fractional: vec![[0.; 3], [0.25; 3]],
        moments: vec![0., 0.],
        spin: false,
        spinor: false,
        functional: "lda",
        mesh: [4, 4, 4],
        hubbard: None,
        width: 1e-3,
    }
}

/// The largest difference of two traces relative to the largest entry of the second.
fn relative_difference(a: &[f64], b: &[f64]) -> (f64, f64) {
    let scale = b.iter().fold(0f64, |t, v| t.max(v.abs()));
    let error = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f64, f64::max);
    (error / scale, scale)
}

#[test]
fn silicon_holds_the_frozen_identity_the_band_sum_series_and_the_power_balance() {
    // R8, R10 and R2 on Si: SZ, 16^3 points, the 2^3 whole mesh rebuilt from a symmetry-reduced
    // SCF (the R15 fixture), so the crystal that fails Q20's basis bound passes the identities.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, solved) = symmetric_silicon(&ctx);
    let sampler = solved.sampler();
    // R8: the frozen Hamiltonian is the exact spectral evolution at a large field.
    let mut request = Request::new([1., 0.3, 0.], 0.05, 0.4, 15);
    request.kernel = Kernel::Independent;
    // The exact evolution sums the whole mesh's k-points; the reduced run is held to the whole
    // one by `reduced_against_whole`.
    request.reduce = false;
    let prepared = prepare(&sampler, &request).unwrap();
    let run = prepared.propagate(&sampler, &request).unwrap();
    let exact = exact_current(&prepared, request.strength, &run.times);
    let flat = |rows: &[[f64; 3]]| rows.iter().flatten().copied().collect::<Vec<f64>>();
    let (r8, scale) = relative_difference(&flat(&run.current), &flat(&exact));
    // R10: the odd independent-particle current is the band sum's cosine series.
    let lines = transitions(
        &sampler,
        &Stars::whole(&MeshIndex::new([2, 2, 2], [0.; 3]).unwrap()).unwrap(),
        [1., 0., 0.],
    )
    .unwrap();
    let strength = 1e-3;
    // 150 steps of 0.2 (the series is compared at every sampled time, so a shorter window is the
    // same comparison on fewer points; the bound below is unchanged and unmeasured at 150).
    let mut request = Request::new([1., 0., 0.], strength, 0.2, 150);
    request.kernel = Kernel::Independent;
    let (odd, kicked) = odd_current(&sampler, &request);
    let series: Vec<f64> = kicked
        .times
        .iter()
        .map(|t| {
            -strength / kicked.volume
                * lines
                    .weights
                    .iter()
                    .zip(&lines.gaps)
                    .map(|(w, gap)| 2. * lines.degeneracy * w / gap * (gap * t).cos())
                    .sum::<f64>()
        })
        .collect();
    let (r10, _) = relative_difference(&odd, &series);
    // R2: the adiabatic kick conserves the energy as dt^2, and a ramp's work is the energy change.
    let drift = |time_step: f64, steps: usize| {
        let run = propagate(
            &sampler,
            &Request::new([0., 0., 1.], 0.01, time_step, steps),
        )
        .unwrap();
        assert!(run.worst_norm_error < 1e-8);
        run.energy_drift
    };
    let drifts = [drift(0.4, 25), drift(0.2, 50)];
    let mut ramp = Request::new([1., 1., 0.], 0.02, 0.1, 200);
    ramp.field = Field::Ramp { duration: 20. };
    let ramped = propagate(&sampler, &ramp).unwrap();
    let e = ramped.times.len() - 1;
    let work: f64 = (0..e)
        .map(|i| {
            let power = |i: usize| {
                -ramped.volume * ramped.along[i] * ramp.strength * ramp.field.rate(ramped.times[i])
            };
            0.5 * (power(i) + power(i + 1)) * ramp.time_step
        })
        .sum();
    let change = ramped.energy[e] - ramped.energy[0];
    eprintln!(
        "Si: R8 {r8:.2e} of |j| {scale:.3e}; R10 {r10:.2e} (N_dia {:.6}, N {}); drift {:.3e} / \
         {:.3e} kick energies; ramp energy change {change:.6e}, work {work:.6e}",
        kicked.diamagnetic, kicked.electrons, drifts[0], drifts[1]
    );
    assert!(r8 < 1e-12, "R8 {r8:e}");
    assert!(r10 < 2e-3, "R10 {r10:e}");
    assert!(drifts[1] < drifts[0] / 2.5, "{drifts:?}");
    assert!(
        (change - work).abs() < 1e-3 * change.abs(),
        "{change:e} vs {work:e}"
    );
}

#[test]
fn three_axes_give_the_cubic_tensor_of_silicon() {
    // direction="all": each run has the mesh of its own field's little group (the three axes of
    // cubic Si reduce to three different sets of stars); the diagonal of the corrected-current
    // tensor is isotropic and the off-diagonal vanishes, and the column along x is the single run
    // along x bit for bit.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (_, solved) = symmetric_silicon(&ctx);
    let sampler = solved.sampler();
    let mut request = Request::new([1., 0., 0.], 1e-3, 0.2, 60);
    request.kernel = Kernel::Independent;
    let runs = propagate_axes(&sampler, &request).unwrap();
    let single = propagate(&sampler, &request).unwrap();
    assert_eq!(runs[0].corrected_current, single.corrected_current);
    let column = |b: usize, a: usize| -> Vec<f64> {
        runs[b].corrected_current.iter().map(|j| j[a]).collect()
    };
    let (mut diagonal, mut off) = (0f64, 0f64);
    let reference = column(0, 0);
    for b in 0..3 {
        for a in 0..3 {
            let (difference, scale) = relative_difference(&column(b, a), &reference);
            assert!(scale > 1e-8);
            if a == b {
                diagonal = diagonal.max(difference);
            } else {
                // |j_ab| relative to the largest |j_xx|.
                let largest = column(b, a).iter().fold(0f64, |t, v| t.max(v.abs()));
                off = off.max(largest / scale);
            }
        }
        assert!((runs[b].diamagnetic_vector[b] - runs[b].diamagnetic).abs() < 1e-12);
    }
    eprintln!(
        "Si tensor: diagonal spread {diagonal:.2e}, off-diagonal {off:.2e} (relative to j_xx); \
         N_dia {:.6} {:.6} {:.6}",
        runs[0].diamagnetic, runs[1].diamagnetic, runs[2].diamagnetic
    );
    assert!(diagonal < 1e-8 && off < 1e-8, "{diagonal:e} {off:e}");
}

/// O2 (2.28 Bohr along x) in an 8 Bohr cube at Gamma, spin-polarized from moments of one per
/// atom: the triplet, 7 up and 5 down valence electrons, a gap in each channel.
fn oxygen_triplet() -> Cell {
    Cell {
        library: "lda-sr",
        symbols: vec!["O", "O"],
        lattice: Matrix3::from_diagonal(&Vector3::new(8., 8., 8.)),
        grid: [24, 24, 24],
        fractional: vec![[0.5 - 1.14 / 8., 0.5, 0.5], [0.5 + 1.14 / 8., 0.5, 0.5]],
        moments: vec![1., 1.],
        spin: true,
        spinor: false,
        functional: "lda",
        mesh: [1, 1, 1],
        hubbard: None,
        width: 1e-3,
    }
}

#[test]
fn a_magnetic_crystal_sums_its_unequal_spin_channels() {
    // A spin-polarized crystal with a moment of two: N_dia = N_dia,up + N_dia,down (vera fix 5),
    // the frozen-Hamiltonian identity R8 per channel, and the adiabatic energy after a kick.
    let solved = solve(&oxygen_triplet());
    let sampler = solved.sampler();
    let lines = transitions(
        &sampler,
        &Stars::whole(&MeshIndex::new([1, 1, 1], [0.; 3]).unwrap()).unwrap(),
        [1., 0., 0.],
    )
    .unwrap();
    let band = lines.diamagnetic(2);
    let mut request = Request::new([1., 0., 0.], 0.02, 0.1, 20);
    request.kernel = Kernel::Independent;
    let prepared = prepare(&sampler, &request).unwrap();
    let occupied: Vec<usize> = prepared
        .channels
        .iter()
        .map(|c| c.occupations.len())
        .collect();
    let run = prepared.propagate(&sampler, &request).unwrap();
    let exact = exact_current(&prepared, request.strength, &run.times);
    let flat = |rows: &[[f64; 3]]| rows.iter().flatten().copied().collect::<Vec<f64>>();
    let (r8, _) = relative_difference(&flat(&run.current), &flat(&exact));
    let kicked = propagate(&sampler, &Request::new([1., 0., 0.], 0.01, 0.1, 40)).unwrap();
    eprintln!(
        "O2 triplet: occupied {occupied:?}, N_dia,s {:?}, total {:.6} (run {:.6}), R8 {r8:.2e}, \
         adiabatic drift {:.3e} kick energies",
        band.channels, band.total, run.diamagnetic, kicked.energy_drift
    );
    assert_eq!(occupied, vec![7, 5]);
    assert!((band.channels[0] - band.channels[1]).abs() > 1e-3 * band.total);
    assert!((band.total - band.channels.iter().sum::<f64>()).abs() < 1e-12);
    assert!((run.diamagnetic - band.total).abs() < 1e-10);
    assert!(r8 < 1e-12, "R8 {r8:e}");
    assert!(kicked.energy_drift < 1e-2 && kicked.worst_norm_error < 1e-8);
}

#[test]
fn a_meta_gga_crystal_propagates_with_the_gauge_invariant_kinetic_density() {
    // T6c-c: r2SCAN on LiH with tau~ = tau - |j|^2 / (2 n) from the Bloch gradients. The start is
    // the SCF's (j = 0 there, so tau~ = tau), and the Fock matrix is the derivative of the energy
    // only with the current terms (v_tau |j|^2 / (2 n^2) and F^j): the drift after a kick then
    // falls as dt^2.
    let mut cell = lih("lda-sr");
    cell.functional = "r2scan";
    // A coarser grid than the shared cell's 20 x 19 x 22: every check compares two routes or two
    // time steps of the same grid.
    cell.grid = [16, 15, 18];
    let solved = solve(&cell);
    let sampler = solved.sampler();
    let mut drifts = vec![];
    for (time_step, steps) in [(0.2, 20), (0.1, 40)] {
        let mut request = Request::new([1., 0.3, 0.], 0.02, time_step, steps);
        // The energy does not read the correction: skip the ramp that would measure it.
        request.statics = Some([0.; 3]);
        let prepared = prepare(&sampler, &request).unwrap();
        assert!((prepared.ground_energy - solved.state.energy).abs() < 1e-7);
        let run = prepared.propagate(&sampler, &request).unwrap();
        eprintln!(
            "LiH r2SCAN dt {time_step}: start {:.10} against the SCF {:.10}, kick energy {:.4e}, \
             drift {:.3e} kick energies, norm {:.1e}",
            prepared.ground_energy,
            solved.state.energy,
            run.kick_energy,
            run.energy_drift,
            run.worst_norm_error
        );
        assert!(run.worst_norm_error < 1e-8);
        drifts.push(run.energy_drift);
    }
    assert!(drifts[1] < drifts[0] / 2.5, "{drifts:?}");

    // NI-3.5: meta-GGA with kernel="hartree" (frozen V_xc and V_tau) and formulation="moved".
    for (label, kernel, formulation) in [
        ("hartree+fixed", Kernel::Hartree, Formulation::Fixed),
        ("adiabatic+moved", Kernel::Adiabatic, Formulation::Moved),
        ("hartree+moved", Kernel::Hartree, Formulation::Moved),
    ] {
        let mut req1 = Request::new([1., 0., 0.], 0.005, 0.2, 10);
        req1.kernel = kernel;
        req1.formulation = formulation;
        req1.statics = Some([0.; 3]);
        let run1 = propagate(&sampler, &req1).unwrap();
        assert!(
            run1.worst_norm_error < 1e-11,
            "{label} norm error {:e}",
            run1.worst_norm_error
        );
        assert!(
            run1.energy_drift < 1e-3,
            "{label} energy drift {:e}",
            run1.energy_drift
        );

        let mut req2 = req1.clone();
        req2.strength = 0.01;
        let run2 = propagate(&sampler, &req2).unwrap();
        let mut max_rel = 0f64;
        for (j1, j2) in run1.corrected.iter().zip(&run2.corrected) {
            let expected = 2.0 * j1;
            let denom = expected.abs().max(1e-6);
            max_rel = max_rel.max((j2 - expected).abs() / denom);
        }
        eprintln!(
            "LiH r2SCAN {label}: norm {:.2e}, drift {:.2e}, weak-kick linearity {:.2e}",
            run1.worst_norm_error, run1.energy_drift, max_rel
        );
        assert!(max_rel < 1e-2, "{label} linearity {:e}", max_rel);
    }
}

/// The energy route of the static response (R9b, `StaticResponse::energy`): at a fixed field the
/// insulator's energy is `E(0) + A^2 (N - N_dia) / 2`, flat to second order, so
/// `N - (E(+A_0) + E(-A_0) - 2 E(0)) / A_0^2` is `N_dia` with the current route's. On Si LDA (SZ,
/// 2^3), where the band sum is exact for the density-only kernel, both routes at `A_0` = 5e-3 and
/// 1e-3, extrapolated in `A_0^2`, are the band sum; the energy route's truncation is half the
/// current route's (the `A^4` term of `E` against the `A^3` of the current).
#[test]
fn the_energy_route_of_the_static_response_is_its_current_route() {
    let mut cell = silicon();
    cell.mesh = [2, 2, 2];
    let solved = solve(&cell);
    let sampler = solved.sampler();
    let band = transitions(
        &sampler,
        &Stars::whole(&MeshIndex::new([2, 2, 2], [0.; 3]).unwrap()).unwrap(),
        [1., 0., 0.],
    )
    .unwrap()
    .diamagnetic(1)
    .total;
    let routes: Vec<(f64, f64)> = [5e-3, 1e-3]
        .iter()
        .map(|&strength| {
            let request = Request::new([1., 0., 0.], strength, 0.2, 10);
            let fixed = prepare(&sampler, &request)
                .unwrap()
                .static_response(&request)
                .unwrap();
            (fixed.vector[0], fixed.energy)
        })
        .collect();
    // `N(A) = N + a A^2`: from 5e-3 and 1e-3, `(25 N(1e-3) - N(5e-3)) / 24`.
    let extrapolate = |coarse: f64, fine: f64| (25. * fine - coarse) / 24.;
    let current = extrapolate(routes[0].0, routes[1].0);
    let energy = extrapolate(routes[0].1, routes[1].1);
    let truncation = [(routes[1].0 - band) / band, (routes[1].1 - band) / band];
    eprintln!(
        "Si LDA SZ 2^3: band sum {band:.8}; at 5e-3 / 1e-3 current {:.8} / {:.8}, energy {:.8} / \
         {:.8}; extrapolated current {current:.8} ({:+.2e}), energy {energy:.8} ({:+.2e}); \
         truncation at 1e-3 {:+.2e} / {:+.2e}",
        routes[0].0,
        routes[1].0,
        routes[0].1,
        routes[1].1,
        (current - band) / band,
        (energy - band) / band,
        truncation[0],
        truncation[1]
    );
    assert!(((current - band) / band).abs() < 1e-6);
    assert!(((energy - band) / band).abs() < 1e-6);
    assert!(
        (truncation[1] / truncation[0] - 0.5).abs() < 0.05,
        "{truncation:?}"
    );
}

/// A deterministic Hermitian `m x m` matrix (`seed` varies it), for the derivative gates.
fn hermitian(m: usize, seed: f64) -> Matrix {
    DMatrix::from_fn(m, m, |a, b| {
        let (i, j) = (a.min(b) as f64, a.max(b) as f64);
        let real = ((i + 1.) * 0.37 + (j + 1.) * 0.91 + seed).sin() / (1. + i + j);
        let imaginary = ((i + 2.) * 0.53 - (j + 1.) * 0.29 + seed).cos() / (1. + i + j);
        C64::new(
            real,
            if a < b {
                imaginary
            } else if a > b {
                -imaginary
            } else {
                0.
            },
        )
    })
}

/// `exp(i e X) D exp(-i e X)` of every channel of `prepared`'s start, `X` [`hermitian`] per
/// channel: an idempotent state that carries a current.
fn rotated_start(prepared: &Prepared, e: f64) -> Vec<Matrix> {
    prepared
        .channels
        .iter()
        .enumerate()
        .map(|(idx, channel)| {
            let m = channel.orbitals.nrows();
            let (values, vectors) = eigen(hermitian(m, 0.1 * idx as f64)).unwrap();
            let phases = Matrix::from_diagonal(&nalgebra::DVector::from_iterator(
                m,
                values.iter().map(|v| C64::from_polar(1., e * v)),
            ));
            let u = &vectors * phases * vectors.adjoint();
            &u * channel.density() * u.adjoint()
        })
        .collect()
}

/// Item 4 on crystals (TDDFT_PLAN.md 13.6.1): with `A` in `tau~` and a partial core, the crystal's
/// Fock matrix is still the derivative of its energy, and its current `dE / dA` carries the
/// exchange-correlation term `dE_xc / dA = sum_s int v_tau,s (1 - n_v,s / n_s) j_s`. Si r2SCAN
/// (`lda-sr`, silicon's partial core; SZ on the 2^3 whole mesh) at a rotated start
/// `exp(i e X) D exp(-i e X)` that carries a current, at `A = 0` and two nonzero fields: (1)
/// `dE / de` along the tangent `dD = i [Y, D]` against `sum w Re tr(F dD)`; (2) `dE / dA_axis` at
/// fixed `D` against the observable, both by central differences at 1e-3 and 5e-4 (Richardson).
/// Red: the observable without its exchange-correlation term misses by that term.
#[test]
fn the_crystal_fock_matrix_and_current_are_the_derivatives_of_its_energy_in_a_field() {
    let mut cell = silicon();
    cell.functional = "r2scan";
    cell.mesh = [2, 2, 2];
    let solved = solve(&cell);
    let sampler = solved.sampler();
    let request = Request::new([1., 0., 0.], 1e-3, 0.2, 1);
    let prepared = prepare(&sampler, &request).unwrap();
    let nk = prepared.crystal.points.len();
    let d = rotated_start(&prepared, 0.05);
    let tangent: Vec<Matrix> = d
        .iter()
        .enumerate()
        .map(|(idx, x)| {
            let y = hermitian(x.nrows(), 1.3 + 0.2 * idx as f64);
            (&y * x - x * &y) * C64::new(0., 1.)
        })
        .collect();
    let weight = |idx: usize| prepared.crystal.points[idx % nk].weight;
    let richardson = |slope: &dyn Fn(f64) -> f64| (4. * slope(5e-4) - slope(1e-3)) / 3.;
    let mut worst = [0f64; 2];
    for field in [[0.; 3], [0.05, 0., 0.], [0.02, -0.03, 0.04]] {
        let (focks, _, current) = prepared.evaluate(&d, field).unwrap();
        let energy_along = |h: f64| {
            let moved: Vec<Matrix> = d
                .iter()
                .zip(&tangent)
                .map(|(x, t)| x + t * C64::new(h, 0.))
                .collect();
            prepared.evaluate(&moved, field).unwrap().1
        };
        let numeric = richardson(&|h| (energy_along(h) - energy_along(-h)) / (2. * h));
        let analytic: f64 = focks
            .iter()
            .zip(&tangent)
            .enumerate()
            .map(|(idx, (f, t))| weight(idx) * (f * t).trace().re)
            .sum();
        let fock_miss = (numeric - analytic).abs() / analytic.abs();
        worst[0] = worst[0].max(fock_miss);
        // The observable without the exchange-correlation term: the trace and N A.
        let orbital: [f64; 3] = std::array::from_fn(|axis| {
            d.iter()
                .enumerate()
                .map(|(idx, x)| weight(idx) * (x * &prepared.momenta[idx % nk][axis]).trace().re)
                .sum::<f64>()
                + prepared.crystal.electrons * field[axis]
        });
        for axis in 0..3 {
            let energy_in = |h: f64| {
                let mut a = field;
                a[axis] += h;
                prepared.evaluate(&d, a).unwrap().1
            };
            let slope = richardson(&|h| (energy_in(h) - energy_in(-h)) / (2. * h));
            let miss = (slope - current[axis]).abs();
            let exchange = current[axis] - orbital[axis];
            eprintln!(
                "Si r2SCAN SZ 2^3, A {field:?}: dE/de {numeric:.12e} against sum w Re tr(F dD) \
                 {analytic:.12e} ({fock_miss:.2e}); axis {axis}: dE/dA {slope:.12e} against the \
                 observable {:.12e} (miss {miss:.2e}), its exchange-correlation part {exchange:.6e} \
                 (red: without it the miss is {:.2e})",
                current[axis],
                (slope - orbital[axis]).abs()
            );
            worst[1] = worst[1].max(miss / current[axis].abs().max(1e-12));
            assert!(
                miss < 1e-8 * current[axis].abs().max(1.),
                "{field:?} {axis}"
            );
            assert!(exchange.abs() > 1e3 * miss, "{field:?} {axis}: no signal");
        }
        assert!(fock_miss < 1e-7, "{field:?}: {fock_miss:e}");
    }
    eprintln!(
        "worst: Fock {:.2e}, current {:.2e} (relative)",
        worst[0], worst[1]
    );
}

/// Item 4 on crystals: in `A = kappa e_x` the start's kinetic fields are `j = kappa n_v` and
/// `tau + kappa^2 n_v / 2` (its paramagnetic current is zero), so `tau~` shifts by the partial
/// core's share `(1 - n_v / n) n_v kappa^2 / 2` per spin, as for a molecule
/// (`molecular_realtime::in_the_velocity_gauge_tau_tilde_keeps_the_partial_cores_share`). Si r2SCAN
/// (`lda-sr`), SZ on the 2^3 whole mesh. Before the change the shift was zero (the field did not
/// enter `tau~`).
#[test]
fn in_a_crystal_tau_tilde_keeps_the_partial_cores_share_in_the_field() {
    let mut cell = silicon();
    cell.functional = "r2scan";
    cell.mesh = [2, 2, 2];
    let solved = solve(&cell);
    let sampler = solved.sampler();
    let prepared = prepare(&sampler, &Request::new([1., 0., 0.], 1e-3, 0.2, 1)).unwrap();
    let d: Vec<Matrix> = prepared.channels.iter().map(Channel::density).collect();
    let n = prepared.crystal.grid.index.points();
    let spins = prepared.crystal.spins;
    let share = if spins == 1 { 0.5 } else { 1. };
    let ground = prepared.kinetic_fields(&d, [0.; 3]).unwrap();
    for kappa in [0.05, 0.1] {
        let moved = prepared.kinetic_fields(&d, [kappa, 0., 0.]).unwrap();
        let [mut scale, mut core, mut tilde_miss, mut flow, mut flow_miss] = [0f64; 5];
        for s in 0..spins {
            for r in 0..n {
                let valence = ground.valence[s * n + r];
                if valence <= 1e-4 {
                    continue;
                }
                let total = ground.density[s * n + r];
                let boost = 0.5 * kappa * kappa * valence;
                let expected = (1. - valence / total) * boost / share;
                scale += boost / share;
                core += expected;
                tilde_miss += ((moved.gauge_invariant[s * n + r]
                    - ground.gauge_invariant[s * n + r])
                    - expected)
                    .abs();
                flow += kappa * valence;
                flow_miss += (0..3)
                    .map(|axis| {
                        let j = moved.current[(s * 3 + axis) * n + r]
                            - ground.current[(s * 3 + axis) * n + r];
                        (j - if axis == 0 { kappa * valence } else { 0. }).abs()
                    })
                    .sum::<f64>();
            }
        }
        eprintln!(
            "Si r2SCAN SZ 2^3, kappa {kappa}: the core term {:.4e} of int kappa^2 n_v / 2, tau~ \
             misses it by {:.2e} of itself, j misses kappa n_v by {:.2e}",
            core / scale,
            tilde_miss / core,
            flow_miss / flow
        );
        assert!(
            tilde_miss < 1e-8 * core && core > 1e-6 * scale,
            "{tilde_miss:e} of {core:e}"
        );
        assert!(flow_miss < 1e-12 * flow);
    }
}

#[test]
fn the_band_sum_tensor_is_symmetric_on_a_skew_cell() {
    // The column N_dia e of the corrected current's off-diagonal part: on the skew LiH cell the
    // tensor has nonzero off-diagonal elements, and N_xy from the x column equals N_yx from y.
    let solved = lih_solved();
    let sampler = solved.sampler();
    let mesh = Stars::whole(&MeshIndex::new([2, 1, 1], [0.; 3]).unwrap()).unwrap();
    let column = |e: [f64; 3]| {
        transitions(&sampler, &mesh, e)
            .unwrap()
            .diamagnetic(1)
            .vector
    };
    let (x, y) = (column([1., 0., 0.]), column([0., 1., 0.]));
    eprintln!("LiH N_dia: x column {x:.8?}, y column {y:.8?}");
    assert!(x[1].abs() > 1e-4 * x[0], "{x:?}");
    assert!((x[1] - y[0]).abs() < 1e-12 * x[0], "{x:?} {y:?}");
}

#[test]
fn a_spinor_r2scan_crystal_propagates_and_matches_the_collinear_current() {
    // SOC-11b: spinor r2SCAN crystal real-time propagation with the noncollinear gauge-invariant
    // kinetic density (\tilde{\tau}_0, \tilde{T}) and current Fock operator. On LiH (SZ, negligible
    // SOC) it conserves norm and energy and matches the collinear r2SCAN current.
    let mut collinear_cell = lih("lda-sr");
    collinear_cell.functional = "r2scan";
    let mut spinor_cell = lih("lda-fr");
    spinor_cell.functional = "r2scan";
    spinor_cell.spinor = true;
    let collinear_solved = solve(&collinear_cell);
    let spinor_solved = solve(&spinor_cell);
    let mut request = Request::new([1., 0.3, 0.], 0.02, 0.15, 25);
    request.statics = Some([0.; 3]);
    let a = propagate(&collinear_solved.sampler(), &request).unwrap();
    let b = propagate(&spinor_solved.sampler(), &request).unwrap();
    let (rel, scale) = relative_difference(&a.along, &b.along);
    eprintln!(
        "LiH spinor r2SCAN: current rel diff {rel:.2e} of {scale:.4e}, norm {:.2e}, drift {:.2e} (collinear {:.2e})",
        b.worst_norm_error, b.energy_drift, a.energy_drift
    );
    assert!(scale > 1e-5, "the kick moved no current");
    assert!(
        b.worst_norm_error < 1e-10,
        "norm error {:e}",
        b.worst_norm_error
    );
    assert!(b.energy_drift < 0.05, "energy drift {:e}", b.energy_drift);
    assert!(rel < 1e-3, "spinor vs collinear r2SCAN current: {rel:e}");
}

/// Crystal rVV10 real-time propagation of LiH under `functional`: the start is the SCF's energy,
/// the orbitals stay orthonormal and the energy drift stays small. Returns the solved cell for
/// a caller that asks more of it.
fn check_rvv10_propagation(
    functional: &'static str,
    dataset: &'static str,
    spinor: bool,
) -> Solved {
    let mut cell = lih(dataset);
    cell.functional = functional;
    cell.spinor = spinor;
    // A coarser grid (16 x 15 x 18 against the shared cell's 20 x 19 x 22): the propagation is
    // compared with the SCF of the same grid, so the checks hold on any grid.
    cell.grid = [16, 15, 18];
    let solved = solve(&cell);
    let (e_diff, run) = {
        let sampler = solved.sampler();
        let mut request = Request::new([1., 0.3, 0.], 0.01, 0.1, 10);
        request.statics = Some([0.; 3]);
        let prepared = prepare(&sampler, &request).unwrap();
        let e_diff = (prepared.ground_energy - solved.state.energy).abs();
        (e_diff, prepared.propagate(&sampler, &request).unwrap())
    };
    eprintln!(
        "LiH {functional} (spinor={spinor}): start diff {e_diff:.2e}, norm {:.2e}, drift {:.2e}",
        run.worst_norm_error, run.energy_drift
    );
    assert!(e_diff < 1e-7, "{functional} spinor={spinor}: {e_diff:e}");
    assert!(
        run.worst_norm_error < 1e-11,
        "{functional} spinor={spinor}: norm {:e}",
        run.worst_norm_error
    );
    assert!(
        run.energy_drift < 1e-3,
        "{functional} spinor={spinor}: drift {:e}",
        run.energy_drift
    );
    solved
}

#[test]
fn pbe_rvv10_crystal_propagates_and_conserves_norm_energy_and_linearity() {
    let solved = check_rvv10_propagation("pbe+rvv10", "pbe-sr", false);
    let sampler = solved.sampler();
    // Weak-kick linearity on pbe+rvv10: j(2 A) / 2 matches j(A).
    let mut req1 = Request::new([1., 0., 0.], 1e-3, 0.1, 10);
    req1.statics = Some([0.; 3]);
    let mut req2 = req1.clone();
    req2.strength = 2e-3;
    let r1 = propagate(&sampler, &req1).unwrap();
    let r2 = propagate(&sampler, &req2).unwrap();
    let scaled: Vec<f64> = r2.along.iter().map(|v| 0.5 * v).collect();
    let (lin_err, scale) = relative_difference(&r1.along, &scaled);
    eprintln!("LiH pbe+rvv10 weak-kick linearity: rel diff {lin_err:.2e} of {scale:.4e}");
    assert!(scale > 1e-6, "the kick moved no current");
    assert!(lin_err < 1e-4, "weak-kick linearity error {lin_err:e}");
}

#[test]
fn r2scan_rvv10_crystal_propagates_and_conserves_norm_and_energy() {
    check_rvv10_propagation("r2scan+rvv10", "pbe-sr", false);
}

#[test]
fn pbe_rvv10_spinor_crystal_propagates_and_conserves_norm_and_energy() {
    check_rvv10_propagation("pbe+rvv10", "pbe-fr", true);
}

#[test]
fn r2scan_rvv10_spinor_crystal_propagates_and_conserves_norm_and_energy() {
    check_rvv10_propagation("r2scan+rvv10", "pbe-fr", true);
}

#[test]
fn charged_crystal_realtime_conserves_norm_and_energy() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let datasets = vec![Arc::new(setup_shells_support::dataset(&ctx, "lda-sr", "H"))];
    // H3+ in a 6 Bohr cube (charge +1, 2 valence electrons, 1 occupied band, gapped insulator).
    let input = SetupInput {
        mesh: Some(([2, 2, 1], true)),
        recipes: None,
        projector_basis: "raw".into(),
        lattice: Matrix3::from_diagonal(&Vector3::new(6., 6., 6.)),
        grid_shape: [12, 12, 12],
        atoms: [[0.5, 0.5, 0.42], [0.42, 0.5, 0.56], [0.58, 0.5, 0.56]]
            .iter()
            .map(|&fractional| AtomSpec {
                species: 0,
                symbol: "H".into(),
                fractional,
                moment: 0.,
            })
            .collect(),
        kpoints_frac: vec![],
        weights: vec![],
        functional: "lda".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: None,
        sigma: None,
        dataset_files: None,
        hubbard_u: None,
        charge: Some(1.0),
    };
    let (_, solved) = solve_input(&ctx, input, datasets, TIGHT);
    let sampler = solved.sampler();
    let request = Request::new([0., 0., 1.], 0.005, 0.2, 20);
    let run = propagate(&sampler, &request).unwrap();
    assert!(
        run.worst_norm_error < 1e-11,
        "charged crystal RT norm error: {:e}",
        run.worst_norm_error
    );
    assert!(
        run.energy_drift < 1e-3,
        "charged crystal RT energy drift: {:e}",
        run.energy_drift
    );
}

#[test]
fn snapshot_loaded_crystal_propagates_identically_to_in_memory() {
    let solved = lih_solved();
    let request = Request::new([1., 0., 0.], 0.005, 0.2, 20);
    let in_mem = propagate(&solved.sampler(), &request).unwrap();

    let snapshot = crate::setup_support::snapshot_json(&solved.crystal);
    let loaded =
        mandacaru_periodic::Crystal::from_json(&solved.ctx, &snapshot.to_string()).unwrap();
    let rebuilt =
        Arc::new(mandacaru_periodic::setup::PeriodicSetup::from_crystal(&loaded).unwrap());
    let snap_sampler =
        mandacaru_periodic::bloch_mesh::Sampler::new(&loaded, &solved.state, &rebuilt).unwrap();
    let from_snap = propagate(&snap_sampler, &request).unwrap();

    let max_diff = in_mem
        .corrected
        .iter()
        .zip(&from_snap.corrected)
        .map(|(a, b)| (a - b).abs())
        .fold(0f64, f64::max);
    eprintln!("Snapshot RT vs in-memory max diff: {max_diff:.2e}");
    assert!(max_diff < 1e-10, "snapshot RT mismatch: {max_diff:e}");

    // Legacy snapshot without setup.recipe still raises the clear error.
    let mut legacy_val = snapshot;
    legacy_val["setup"]["recipe"] = serde_json::Value::Null;
    let legacy =
        mandacaru_periodic::Crystal::from_json(&solved.ctx, &legacy_val.to_string()).unwrap();
    let legacy_setup =
        Arc::new(mandacaru_periodic::setup::PeriodicSetup::from_crystal(&legacy).unwrap());
    let legacy_sampler =
        mandacaru_periodic::bloch_mesh::Sampler::new(&legacy, &solved.state, &legacy_setup)
            .unwrap();
    let err = propagate(&legacy_sampler, &request)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("needs the crystal's setup recipe"),
        "unexpected legacy error: {err}"
    );
}

#[test]
fn hse06_realtime_conserves_norm_and_energy_with_independent_and_adiabatic_kernels() {
    let mut cell = lih("pbe-sr");
    cell.functional = "hse06";
    cell.mesh = [2, 1, 1];
    let solved = solve(&cell);
    let sampler = solved.sampler();

    for kernel in [Kernel::Independent, Kernel::Adiabatic] {
        let mut request = Request::new([1., 0., 0.], 1e-4, 0.05, 10);
        request.kernel = kernel;
        let rt = propagate(&sampler, &request).unwrap();
        assert!(
            rt.worst_norm_error < 1e-12,
            "HSE06 {kernel:?} norm error: {:e}",
            rt.worst_norm_error
        );
        assert!(
            rt.energy_drift < 1e-4,
            "HSE06 {kernel:?} energy drift: {:e}",
            rt.energy_drift
        );
    }
}
