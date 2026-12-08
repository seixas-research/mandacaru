//! The real-time propagation of a crystal on every processor layout. The exponentials of the
//! `(spin, k)` channels run on lanes ([`Propagator::apply`](mandacaru_math::propagator)), and the
//! band sum of the run reads the matrices its crystal holds instead of forming them again
//! (`transitions_formed`): the trajectory (every number of the record, for the single axis and for
//! the three axes of `direction="all"`) is the same, bit for bit, on one thread, on several, on
//! k-point lanes and in the smallest memory the run fits in, and the points the run reads are the
//! points the sampler forms. Silicon in the SZ basis on a symmetry-reduced 2^3 mesh. Needs
//! `MANDACARU_PAW_PATH`.
use crate::berry_support::{silicon_scf, ScfTolerance, Solved};
use mandacaru_math::Context;
use mandacaru_periodic::optics::realtime::{prepare, propagate_axes, CrystalRealTime, Request};

const TOLERANCE: ScfTolerance = ScfTolerance {
    energy: 1e-10,
    density: 1e-8,
};

/// Every number of a run as its bit pattern.
fn bits(run: &CrystalRealTime) -> Vec<u64> {
    let mut out: Vec<u64> = vec![];
    let mut push = |values: &[f64]| out.extend(values.iter().map(|v| v.to_bits()));
    push(&run.times);
    push(&run.along);
    push(&run.corrected);
    push(&run.vector_potential);
    push(&run.energy);
    push(&run.norm_error);
    for vector in run.current.iter().chain(&run.corrected_current) {
        push(vector);
    }
    push(&run.diamagnetic_vector);
    push(&[
        run.ground_energy,
        run.kick_energy,
        run.energy_drift,
        run.width,
        run.largest_width,
        run.step_width,
        run.worst_norm_error,
        run.aliased_weight,
        run.diamagnetic,
        run.deficit,
        run.band_sum,
        run.momentum_residual,
        run.initial_density_change,
        run.static_current,
        run.transfer_defect,
        run.builds as f64,
        run.corrector_iterations as f64,
    ]);
    out
}

fn request() -> Request {
    Request::new([1., 0., 0.], 1e-3, 0.2, 4)
}

fn solved(ctx: &Context) -> Solved {
    silicon_scf(ctx, [2, 2, 2], true, "lda", None, TOLERANCE).1
}

/// The three axes of a kick on `ctx`: the bits of each run.
fn axes_on(ctx: &Context) -> Vec<Vec<u64>> {
    let solved = solved(ctx);
    let runs = propagate_axes(&solved.sampler(), &request()).unwrap();
    assert_eq!(runs.len(), 3);
    runs.iter().map(bits).collect()
}

#[test]
fn the_trajectory_is_the_same_on_every_layout_and_in_the_smallest_memory() {
    let one = Context::new(Some(1), 1 << 30).unwrap();
    let reference = axes_on(&one);
    assert!(reference.iter().all(|run| !run.is_empty()));
    eprintln!(
        "real-time layout: {} numbers per axis, peak {:.1} MiB at one thread",
        reference[0].len(),
        one.memory_peak_mib()
    );
    let layouts = [
        (
            "2 threads, 2 k lanes",
            Context::new(Some(2), 1 << 30)
                .unwrap()
                .with_layout(2, 1)
                .unwrap(),
        ),
        (
            "4 threads in the memory of one",
            Context::new(Some(4), one.memory_peak() + (1 << 20)).unwrap(),
        ),
    ];
    for (name, ctx) in layouts {
        let runs = axes_on(&ctx);
        for (axis, run) in runs.iter().enumerate() {
            assert_eq!(run, &reference[axis], "axis {axis} on {name}");
        }
    }
}

#[test]
fn the_points_a_run_reads_are_the_points_the_sampler_forms() {
    // `transitions_formed` reads the propagation crystal's matrices in place of forming them
    // again, which is the same only if the setup forms a list of points to the same bits whichever
    // setup (the SCF's or the propagation's) and whichever call (build or `matrices_at`) does it.
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let solved = solved(&ctx);
    let sampler = solved.sampler();
    let prepared = prepare(&sampler, &request()).unwrap();
    let points = &prepared.crystal.points;
    assert!(points.len() > 1);
    // The SCF's own points are the mesh's irreducible ones, the run's the stars of the kick's
    // little group: two lists, so the band sum reads the run's matrices, not the SCF's.
    let scf_points: Vec<[f64; 3]> = sampler
        .crystal
        .points
        .iter()
        .map(|p| p.fractional)
        .collect();
    let run_points: Vec<[f64; 3]> = points.iter().map(|p| p.fractional).collect();
    eprintln!(
        "points: the SCF holds {}, the run reads {}, the lists are {}",
        scf_points.len(),
        run_points.len(),
        if scf_points == run_points {
            "the same"
        } else {
            "different"
        }
    );
    let m = prepared.crystal.m;
    eprintln!(
        "basis densities: {m} orbitals, {} bytes reserved per lane (four {m} x {m} matrices)",
        4 * m * m * std::mem::size_of::<mandacaru_math::C64>()
    );
    let fractional: Vec<[f64; 3]> = points.iter().map(|p| p.fractional).collect();
    let weights = vec![1. / points.len() as f64; points.len()];
    let formed = solved
        .setup
        .matrices_at(&ctx, &fractional, &weights)
        .unwrap();
    let matrix_bits = |m: &nalgebra::DMatrix<mandacaru_math::C64>| -> Vec<(u64, u64)> {
        m.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
    };
    let n = prepared.crystal.grid.index.points();
    for (held, fresh) in points.iter().zip(&formed) {
        assert_eq!(held.k.map(f64::to_bits), fresh.k.map(f64::to_bits));
        assert_eq!(matrix_bits(&held.overlap), matrix_bits(&fresh.overlap));
        assert_eq!(matrix_bits(&held.fixed), matrix_bits(&fresh.fixed));
        assert_eq!(matrix_bits(&held.lowdin), matrix_bits(&fresh.lowdin));
        assert_eq!(
            matrix_bits(&held.projections),
            matrix_bits(&fresh.projections)
        );
        let mut scratch = vec![mandacaru_math::C64::default(); n];
        let mut other = vec![mandacaru_math::C64::default(); n];
        for a in 0..prepared.crystal.m {
            let left = held.psi.slice(a * n, &mut scratch).unwrap();
            let right = fresh.psi.slice(a * n, &mut other).unwrap();
            assert!(
                left.iter()
                    .zip(right)
                    .all(|(l, r)| l.re.to_bits() == r.re.to_bits()
                        && l.im.to_bits() == r.im.to_bits())
            );
        }
    }
}
