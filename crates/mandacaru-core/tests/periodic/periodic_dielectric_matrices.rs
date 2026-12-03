//! The dielectric function of a run that chooses its own band window (`bands=None`) visits the
//! points of its zone twice, once for the window and once for the transitions. The first pass
//! keeps the matrices of what it visits and the second reads them (`dielectric_in_default_window`),
//! as far as the memory budget holds them; the result must be the one of the two passes each
//! forming its own matrices (`default_window`, then `dielectric`), to the bit, whatever the
//! budget kept and at any number of threads.
//!
//! One hydrogen molecule per hexagonal cell (two bands, a 3^3 mesh of six stars) is solved at 1
//! and 4 threads. The two routes are compared by bits on the whole mesh and on the stars (and
//! a digest of each is printed); on more than one thread the shared route starts fewer parallel
//! regions than the two-pass route (the second pass forms no matrices). A second memory limit
//! leaves a run only what its two-pass route needs at its peak, and the shared route must finish
//! in it with the same bits. A third test holds the store to its contract on its own: what it
//! keeps is reserved, a chunk is read once, a released store keeps no more, and a store made when
//! little memory is free keeps nothing. The chunk of this cell is the only one (the chunk is
//! 256 MiB of points), so no test here keeps some chunks and forms the others. Needs
//! `MANDACARU_PAW_PATH`.
use crate::periodic_reduced_mesh_support::{build_with_setup, solve, Cell, Points, HARTREE_EV};
use mandacaru_math::{Context, Result};
use mandacaru_periodic::{
    bloch_mesh::{Kept, MeshIndex, Sampler},
    optics::{
        dielectric::{
            default_window, dielectric, dielectric_in_default_window, Dielectric, Kernel, Request,
            STATIC_TOLERANCE,
        },
        zone::Zone,
    },
    setup::PeriodicSetup,
    wannier::sampling::Frame,
    Crystal, Options, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};

const FREQUENCIES: [f64; 4] = [0., 0.05, 0.12, 0.3];
const LIMIT: usize = 1 << 30;

struct Solved {
    ctx: Context,
    setup: PeriodicSetup,
    crystal: Crystal,
    result: PeriodicResult,
}

impl Solved {
    fn sampler(&self) -> Sampler<'_> {
        Sampler::new(&self.crystal, &self.result, &self.setup).unwrap()
    }
}

fn hexagonal_h2() -> Cell {
    let a = 5.5;
    let c = 6.;
    let lattice = Matrix3::from_columns(&[
        Vector3::new(a, 0., 0.),
        Vector3::new(-a / 2., a * 3f64.sqrt() / 2., 0.),
        Vector3::new(0., 0., c),
    ]);
    Cell {
        library: "lda-sr",
        functional: "lda",
        symbols: vec!["H", "H"],
        lattice,
        grid: [12, 12, 12],
        fractional: vec![[0., 0., 0.7 / c], [0., 0., 1. - 0.7 / c]],
        spinor: false,
        spin: false,
        moments: None,
        charge: None,
        hubbard_u: None,
        mesh: ([2, 2, 2], true),
    }
}

fn solved(threads: usize) -> Solved {
    let ctx = Context::new(Some(threads), LIMIT).unwrap();
    let cell = hexagonal_h2();
    let (setup, crystal) = build_with_setup(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let result = solve(
        &crystal,
        &Options {
            tolerance: 1e-8,
            density_tolerance: 1e-6,
            width: 0.01 / HARTREE_EV,
            max_iterations: 200,
            ..Default::default()
        },
    );
    Solved {
        ctx,
        setup,
        crystal,
        result,
    }
}

fn request(kernel: Kernel, reduce: bool) -> Request {
    let mut r = Request::new(FREQUENCIES.to_vec(), 0.02, kernel);
    r.cutoff = 1.6;
    r.reduce = reduce;
    r
}

/// The two passes each forming their own matrices: the route before the store.
fn two_passes(s: &Solved, mesh: &MeshIndex, request: &Request) -> Dielectric {
    let sampler = s.sampler();
    let zone = Zone::of(&sampler, mesh, request.kernel, request.reduce).unwrap();
    let mut request = request.clone();
    request.window = Some(
        default_window(
            &sampler,
            &zone,
            0.3,
            0.,
            STATIC_TOLERANCE,
            &mut Kept::none(),
        )
        .unwrap(),
    );
    dielectric(&sampler, mesh, &request).unwrap()
}

/// The two passes sharing the matrices; the highest frequency of the request is 0.3.
fn shared(s: &Solved, mesh: &MeshIndex, request: &Request) -> Dielectric {
    dielectric_in_default_window(&s.sampler(), mesh, request).unwrap()
}

/// Every number of the result, as bits.
fn bits(d: &Dielectric) -> Vec<u64> {
    let mut out = Vec::new();
    for t in &d.tensor {
        for v in t.iter().flatten() {
            out.extend([v.re.to_bits(), v.im.to_bits()]);
        }
    }
    for v in d.static_tensor.iter().chain(&d.sum_rule).flatten() {
        out.push(v.to_bits());
    }
    for (v, c) in &d.window {
        out.extend([*v as u64, *c as u64]);
    }
    out.extend([d.onset.to_bits(), d.residual.to_bits(), d.kpoints as u64]);
    out
}

/// FNV-1a over the bits of the tensor, the static tensor, the first moment, the window, the onset
/// and the residual: the number a run prints to be compared across builds.
fn digest(d: &Dielectric) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |x: f64| {
        for byte in x.to_bits().to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for t in &d.tensor {
        for v in t.iter().flatten() {
            feed(v.re);
            feed(v.im);
        }
    }
    for v in d.static_tensor.iter().chain(&d.sum_rule).flatten() {
        feed(*v);
    }
    for (v, c) in &d.window {
        feed(*v as f64);
        feed(*c as f64);
    }
    feed(d.onset);
    feed(d.residual);
    hash
}

fn assert_same(label: &str, reference: &Dielectric, got: &Dielectric) {
    let (a, b) = (bits(reference), bits(got));
    let apart = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    assert!(
        a.len() == b.len() && apart == 0,
        "{label}: {apart} of {} numbers differ from the two-pass route",
        a.len()
    );
}

#[test]
fn sharing_the_matrices_of_the_two_passes_leaves_the_bits_alone() {
    let mesh = MeshIndex::new([3, 3, 3], [0.; 3]).unwrap();
    let mut references = Vec::new();
    for threads in [1usize, 4] {
        let s = solved(threads);
        let used = s.ctx.memory_used();
        let mut regions = (0, 0);
        for (n, reduce) in [true, false].into_iter().enumerate() {
            let request = request(Kernel::Hartree, reduce);
            let before = s.ctx.workers_total();
            let reference = two_passes(&s, &mesh, &request);
            let middle = s.ctx.workers_total();
            let got = shared(&s, &mesh, &request);
            let after = s.ctx.workers_total();
            regions = (regions.0 + middle - before, regions.1 + after - middle);
            assert_same(
                &format!("{threads} threads, reduce {reduce}"),
                &reference,
                &got,
            );
            assert_eq!(reference.kpoints, if reduce { 6 } else { 27 });
            println!(
                "DIGEST {threads} threads, reduce {reduce}: two passes {:016x}, shared {:016x}",
                digest(&reference),
                digest(&got)
            );
            if threads == 1 {
                references.push(bits(&reference));
            } else {
                assert_eq!(
                    bits(&reference),
                    references[n],
                    "the two-pass route changed with the thread count"
                );
            }
        }
        assert_eq!(s.ctx.memory_used(), used, "{threads} threads leak budget");
        println!(
            "{threads} threads: {} parallel regions for the two passes, {} shared",
            regions.0, regions.1
        );
        if threads > 1 {
            assert!(
                regions.1 < regions.0,
                "the second pass formed its matrices again: {} regions against {}",
                regions.1,
                regions.0
            );
        }
    }
}

#[test]
fn the_shared_route_finishes_in_the_least_memory_the_two_passes_need_with_the_same_bits() {
    let mesh = MeshIndex::new([3, 3, 3], [0.; 3]).unwrap();
    let s = solved(1);
    let used = s.ctx.memory_used();
    let requests: Vec<Request> = [true, false]
        .into_iter()
        .map(|reduce| request(Kernel::Hartree, reduce))
        .collect();
    // The reservation peak of each run above what the crystal holds is the least free memory its
    // two passes need: each run's peak is above the one before it (and the SCF's), so it is read
    // right after the run.
    let mut references = Vec::new();
    let mut needed = Vec::new();
    for request in &requests {
        let before = s.ctx.memory_peak();
        references.push(two_passes(&s, &mesh, request));
        assert!(
            s.ctx.memory_peak() > before,
            "the run did not raise the peak"
        );
        needed.push(s.ctx.memory_peak() - used);
    }
    assert_eq!(s.ctx.memory_used(), used);
    for ((request, reference), least) in requests.iter().zip(&references).zip(&needed) {
        // The two-pass route fits exactly; the shared one must too, whether it keeps its chunk
        // or gives it back (which of the two the run took is not observable here).
        let held = s.ctx.reserve(LIMIT - used - least).unwrap();
        assert_same("two passes", reference, &two_passes(&s, &mesh, request));
        assert_same(
            "shared, least memory",
            reference,
            &shared(&s, &mesh, request),
        );
        assert_eq!(s.ctx.memory_used(), used + held.bytes());
        drop(held);
    }
    // Independent particles take no local fields: no on-site remainder, no engine.
    let independent = request(Kernel::Independent, true);
    assert_same(
        "independent particles",
        &two_passes(&s, &mesh, &independent),
        &shared(&s, &mesh, &independent),
    );
    // A window that is given needs no pass of its own.
    let mut given = request(Kernel::Hartree, true);
    given.window = Some((1, 1));
    assert_same(
        "given window",
        &dielectric(&s.sampler(), &mesh, &given).unwrap(),
        &shared(&s, &mesh, &given),
    );
}

/// A visit that appends the bits of the levels of every frame to `out`.
fn levels_into(out: &mut Vec<Vec<u64>>) -> impl FnMut(usize, Frame) -> Result<()> + '_ {
    move |_, frame| {
        out.push(
            frame
                .levels
                .as_slice()
                .iter()
                .map(|x| x.to_bits())
                .collect(),
        );
        Ok(())
    }
}

/// What a pass keeps is held by the context before it is formed and given back when it is read
/// or released: the frames of a pass that reads are the bits of the frames of a pass that forms,
/// a store that keeps nothing keeps nothing, and the context's budget is whole again after each.
#[test]
fn the_kept_matrices_are_reserved_read_once_and_given_back() {
    let mesh = MeshIndex::new([3, 3, 3], [0.; 3]).unwrap();
    let s = solved(2);
    let sampler = s.sampler();
    let zone = Zone::of(&sampler, &mesh, Kernel::Hartree, true).unwrap();
    let all: Vec<Vec<usize>> = (0..sampler.channels())
        .map(|_| (0..s.crystal.bands()).collect())
        .collect();
    let base = s.ctx.memory_used();
    let mut formed = Vec::new();
    sampler
        .visit_listed(&zone.points, &all, levels_into(&mut formed))
        .unwrap();
    assert_eq!(formed.len(), zone.points.len());
    assert_eq!(s.ctx.memory_used(), base);

    let mut nothing = Kept::none();
    sampler
        .visit_listed_keeping(&zone.points, &all, &mut nothing, |_, _| Ok(()))
        .unwrap();
    assert!(!nothing.holds());
    assert_eq!(
        s.ctx.memory_used(),
        base,
        "a store that keeps nothing holds memory"
    );

    let mut kept = Kept::within(&s.ctx);
    let mut keeping = Vec::new();
    sampler
        .visit_listed_keeping(&zone.points, &all, &mut kept, levels_into(&mut keeping))
        .unwrap();
    assert_eq!(keeping, formed);
    assert!(kept.holds(), "a roomy budget keeps the chunk");
    let (m, p) = (s.crystal.m, s.crystal.p);
    let matrices = zone.points.len() * m * (3 * m + p) * 16;
    assert!(
        s.ctx.memory_used() >= base + matrices,
        "the kept chunk holds {} bytes, its matrices alone are {matrices}",
        s.ctx.memory_used() - base
    );
    let mut read = Vec::new();
    sampler
        .visit_listed_kept(&zone.points, &all, &mut kept, levels_into(&mut read))
        .unwrap();
    assert_eq!(
        read, formed,
        "the frames read from the store are not the formed ones"
    );
    assert!(!kept.holds(), "a chunk is read once");
    assert_eq!(s.ctx.memory_used(), base);
    // A second reading forms the points again (the store is empty): the same frames.
    let mut again = Vec::new();
    sampler
        .visit_listed_kept(&zone.points, &all, &mut kept, levels_into(&mut again))
        .unwrap();
    assert_eq!(again, formed);

    // Released, a store gives everything back and keeps no more.
    sampler
        .visit_listed_keeping(&zone.points, &all, &mut kept, |_, _| Ok(()))
        .unwrap();
    assert!(kept.holds());
    kept.release();
    assert!(!kept.holds());
    assert_eq!(s.ctx.memory_used(), base);
    sampler
        .visit_listed_keeping(&zone.points, &all, &mut kept, |_, _| Ok(()))
        .unwrap();
    assert!(!kept.holds(), "a released store keeps no more");
    assert_eq!(s.ctx.memory_used(), base);

    // A store made while little memory is free keeps nothing (its chunk does not fit a quarter
    // of it), forms every chunk anyway and reads none: the frames are the same.
    let squeeze = s.ctx.reserve(LIMIT - base - (1 << 20)).unwrap();
    let mut small = Kept::within(&s.ctx);
    drop(squeeze);
    let mut refused = Vec::new();
    sampler
        .visit_listed_keeping(&zone.points, &all, &mut small, levels_into(&mut refused))
        .unwrap();
    assert!(
        !small.holds(),
        "a chunk that does not fit the store was kept"
    );
    assert_eq!(refused, formed);
    assert_eq!(s.ctx.memory_used(), base);
    let mut afterwards = Vec::new();
    sampler
        .visit_listed_kept(&zone.points, &all, &mut small, levels_into(&mut afterwards))
        .unwrap();
    assert_eq!(afterwards, formed);
}
