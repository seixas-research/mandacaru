//! The dielectric function from the irreducible zone (`periodic::optics::zone`): a crystal
//! diagonalized at one point of each star of the operations its setup kept, its polarizability
//! weighted by the stars and completed by the group average over the operations and time reversal
//! (head, wings and body, before the local-field equation), against the same crystal on every
//! point of the Gamma-anchored mesh (`Request::reduce = false`, the route before the reduction).
//!
//! * `silicon_dielectric_function_*`: fcc Si (48 operations with translations) on a 3^3 mesh
//!   whose SCF used 2^3: the matrix `chi0` element by element (the phases `e^{-iG.t}` and the
//!   permutation of the local-field vectors), the tensor with local fields, the static tensor,
//!   the first moment and the onset. The control: the stars' sum without the group average
//!   misses by far more than the gate.
//! * `silicon_independent_*`: the independent-particle tensor on 2^3, the default window of the
//!   zone against the whole mesh's, and the band windows that cut a degenerate set, which are
//!   refused by name (on the stars and on the whole mesh) with the windows that keep whole sets.
//! * `displaced_silicon_*`: one atom moved along `[1 1 0]`: a polar crystal with two operations
//!   and no inversion, so a star is reached through `-k` (the transposed matrix) as well, and a
//!   tensor with an off-diagonal element; also a partial band window that cuts no set.
//! * `hexagonal_*`: H2 molecules on a hexagonal lattice, the molecule along the six-fold axis:
//!   rotations by 60 degrees (not a signed permutation of the axes) and `eps_xx = eps_yy != eps_zz`.
//! * `two_spin_channels_*`: the hexagonal cell solved spin-polarized at zero moments (two
//!   channels, each visited at the same stars).
//! * `a_cell_symmetric_only_to_the_detection_tolerance_*`: silicon with the lattice distorted by
//!   1e-5 Bohr, inside the tolerance of the detection: the operations are kept, the group acts
//!   on the local-field vectors exactly and on the head by its nearest rotation, and the
//!   reduced run matches the whole mesh to the distortion.
//! * `a_run_the_reduction_cannot_carry_*`: the runs the reduction cannot carry keep the whole
//!   mesh and say why; the default band window chosen on the stars is the whole mesh's at the
//!   loose static tolerances, where a threshold inside a degenerate set could split the two.
//!
//! The SCF is loose on purpose (the reduction is an identity of the converged Hamiltonian along a
//! star, whatever its convergence). Needs `MANDACARU_PAW_PATH`. Run one test: `cargo test
//! --profile release-test -p mandacaru-core --test periodic periodic_irreducible_dielectric::<name>
//! -- --exact --nocapture`.
use crate::periodic_reduced_mesh_support::{
    build_with_setup, context, silicon, solve, Cell, Points, HARTREE_EV,
};
use mandacaru_math::{Context, C64};
use mandacaru_periodic::{
    bloch_mesh::{Kept, MeshIndex, Sampler},
    optics::{
        bse,
        dielectric::{
            default_window, dielectric, pairs, pairs_in, Dielectric, Kernel, Pairs, Request,
        },
        zone::{whole_because, Zone, SWITCHED_OFF},
    },
    setup::PeriodicSetup,
    unfold::NO_OPERATIONS,
    Crystal, Options, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};

const GATE: f64 = 1e-10;
/// The miss of a reduced run on a cell distorted by 1e-5 Bohr: a hundred times the distortion's
/// relative size (the bands of a star's members differ by it).
const DISTORTED: f64 = 1e-3;
const FREQUENCIES: [f64; 4] = [0., 0.05, 0.12, 0.3];

struct Solved {
    _ctx: Context,
    setup: PeriodicSetup,
    crystal: Crystal,
    result: PeriodicResult,
}

impl Solved {
    fn sampler(&self) -> Sampler<'_> {
        Sampler::new(&self.crystal, &self.result, &self.setup).unwrap()
    }
}

fn solved(cell: &Cell, symmetry: bool) -> Solved {
    let ctx = context();
    let points = if symmetry {
        Points::Reduced { symmetry: true }
    } else {
        Points::Whole
    };
    let (setup, crystal) = build_with_setup(&ctx, &cell.lattice, cell, points);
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
        _ctx: ctx,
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

fn largest(m: &[C64]) -> f64 {
    m.iter().fold(0f64, |s, v| s.max(v.norm()))
}

/// The worst miss of the reduced run against the whole mesh over every printed quantity, each
/// relative to the largest value of its own table.
fn miss(label: &str, reduced: &Dielectric, whole: &Dielectric) -> f64 {
    let flat = |d: &Dielectric| -> Vec<C64> {
        d.tensor
            .iter()
            .flat_map(|t| t.iter().flatten().copied())
            .collect()
    };
    let (a, b) = (flat(reduced), flat(whole));
    let scale = largest(&b);
    let tensor = a
        .iter()
        .zip(&b)
        .fold(0f64, |m, (x, y)| m.max((x - y).norm()))
        / scale;
    let table = |t: &[[f64; 3]; 3]| t.iter().flatten().copied().collect::<Vec<f64>>();
    let relative = |x: Vec<f64>, y: Vec<f64>| {
        let peak = y.iter().fold(0f64, |m, v| m.max(v.abs()));
        x.iter()
            .zip(&y)
            .fold(0f64, |m, (u, v)| m.max((u - v).abs()))
            / peak
    };
    let statics = relative(table(&reduced.static_tensor), table(&whole.static_tensor));
    let moment = relative(table(&reduced.sum_rule), table(&whole.sum_rule));
    let onset = (reduced.onset - whole.onset).abs() / whole.onset;
    eprintln!(
        "{label}: {} of {} k-points, {} operations, {} transitions; tensor {tensor:.2e}, static \
         {statics:.2e}, first moment {moment:.2e}, onset {onset:.2e}",
        reduced.kpoints, whole.kpoints, reduced.operations, reduced.transitions
    );
    assert_eq!(reduced.whole_because, None, "{label}");
    assert_eq!(reduced.transitions, whole.transitions, "{label}");
    tensor.max(statics).max(moment).max(onset)
}

/// `chi0` of the reduced zone against the whole mesh's, element by element, at two frequencies;
/// returns the worst relative miss and the miss of the stars' sum without the group average.
fn polarizability(s: &Solved, mesh: &MeshIndex, kernel: Kernel) -> (f64, f64) {
    let sampler = s.sampler();
    let r = request(kernel, true);
    let zone = Zone::of(&sampler, mesh, kernel, true).unwrap();
    assert_eq!(zone.whole_because, None);
    let reduced = pairs_in(&sampler, mesh, &zone, &r).unwrap();
    let bare = pairs_in(&sampler, mesh, &zone.clone().without_completion(), &r).unwrap();
    let whole = pairs(&sampler, mesh, &r).unwrap();
    let (mut worst, mut uncompleted) = (0f64, 0f64);
    for z in [C64::new(0.1, 0.02), C64::new(0.3, 0.05)] {
        let wh = whole.polarizability(z).unwrap();
        let scale = largest(wh.as_slice());
        let distance = |other: &Pairs| -> f64 {
            largest((other.polarizability(z).unwrap() - &wh).as_slice()) / scale
        };
        worst = worst.max(distance(&reduced));
        uncompleted = uncompleted.max(distance(&bare));
    }
    eprintln!(
        "chi0 ({} rows, {} of {} points): completed {worst:.2e}, stars alone {uncompleted:.2e}",
        whole.rows,
        zone.points.len(),
        zone.whole
    );
    (worst, uncompleted)
}

fn both(s: &Solved, mesh: &MeshIndex, kernel: Kernel) -> (Dielectric, Dielectric) {
    let sampler = s.sampler();
    let reduced = dielectric(&sampler, mesh, &request(kernel, true)).unwrap();
    let whole = dielectric(&sampler, mesh, &request(kernel, false)).unwrap();
    assert_eq!(whole.whole_because, Some(SWITCHED_OFF));
    assert_eq!(whole.kpoints, mesh.points());
    (reduced, whole)
}

/// The ideal silicon state, solved once for the tests that only read it.
fn ideal_silicon() -> &'static Solved {
    static SOLVED: std::sync::OnceLock<Solved> = std::sync::OnceLock::new();
    SOLVED.get_or_init(|| solved(&silicon("lda-sr", "lda", false, 8, 0.), true))
}

#[test]
fn silicon_dielectric_function_from_the_irreducible_zone_equals_the_whole_mesh() {
    let s = ideal_silicon();
    // The local-field matrix and tensor on a mesh odd in every direction (points that are not
    // their own `-k`); the independent-particle tensor is its head block.
    let mesh = MeshIndex::new([3, 3, 3], [0.; 3]).unwrap();
    let (worst, bare) = polarizability(&s, &mesh, Kernel::Hartree);
    assert!(worst < GATE, "chi0 {worst:e}");
    assert!(bare > 1e3 * GATE, "the stars alone must miss: {bare:e}");
    let (reduced, whole) = both(&s, &mesh, Kernel::Hartree);
    let m = miss("silicon 3^3 hartree", &reduced, &whole);
    assert!(m < GATE, "{m:e}");
    assert!(reduced.kpoints < whole.kpoints);
    assert_eq!(reduced.operations, 48);
}

#[test]
fn silicon_independent_tensor_and_default_window_follow_the_zone_and_cut_windows_are_refused() {
    let s = ideal_silicon();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();
    let (reduced, whole) = both(&s, &mesh, Kernel::Independent);
    let m = miss("silicon 2^3 independent", &reduced, &whole);
    assert!(m < GATE, "{m:e}");
    // The default window of the reduced zone is the whole mesh's.
    let sampler = s.sampler();
    let zone = Zone::of(&sampler, &mesh, Kernel::Hartree, true).unwrap();
    let all = Zone::whole(&mesh, None);
    let top = 0.05;
    assert_eq!(
        default_window(&sampler, &zone, top, 0., 1e-5, &mut Kept::none()).unwrap(),
        default_window(&sampler, &all, top, 0., 1e-5, &mut Kept::none()).unwrap(),
    );
    // The default window extends outward to whole sets: a range that asks for no transition and
    // a static criterion that is off (tolerance 1) leave one band of each kind, which cuts the
    // valence triplet at Gamma and the pairs at X and L and is refused as a given window, so the
    // default one is wider and runs.
    let narrow = default_window(&sampler, &all, 1e-9, 0., 1., &mut Kept::none()).unwrap();
    assert!(narrow.0 > 1 && narrow.1 > 1, "{narrow:?}");
    let mut given = request(Kernel::Independent, true);
    given.window = Some((1, 1));
    assert!(dielectric(&sampler, &mesh, &given).is_err());
    given.window = Some(narrow);
    assert_eq!(
        dielectric(&sampler, &mesh, &given).unwrap().window,
        vec![narrow]
    );
    // A window that cuts a degenerate set (the valence triplet at Gamma, the pairs at X and L)
    // holds states that depend on the gauge of each diagonalization (the stars' sum would miss
    // the whole mesh's by 8e-2 to 2e-1): it is refused, on the stars and on the whole mesh,
    // naming the edge bands, the k-point, the splitting and the windows that keep whole sets,
    // and each of those windows runs, reduced, to the whole mesh's number.
    // Silicon holds four valence bands (0 to 3): `(2, 4)` keeps bands 2 and 3 and leaves band 1
    // out, `(4, 2)` keeps bands 4 and 5 of the conduction bands and leaves band 6 out.
    for (window, edge) in [
        ((2, 4), "the valence edge, band 2, is "),
        ((4, 2), "the conduction edge, band 5, is "),
    ] {
        let outside = if window.0 == 2 {
            "from band 1,"
        } else {
            "from band 6,"
        };
        for reduce in [true, false] {
            let mut cut = request(Kernel::Independent, reduce);
            cut.window = Some(window);
            let message = dielectric(&sampler, &mesh, &cut).unwrap_err().to_string();
            assert!(
                message.starts_with(&format!("bands={window:?} cuts a degenerate multiplet")),
                "{message}"
            );
            assert!(
                message.contains(edge)
                    && message.contains(&format!(" eV {outside} which the window leaves out"))
                    && message.contains(" at k = ["),
                "{message}"
            );
            let whole_windows = suggested_windows(&message);
            assert!(!whole_windows.is_empty(), "{message}");
            if !reduce {
                continue;
            }
            for kept in whole_windows {
                let mut run = request(Kernel::Independent, true);
                run.window = Some(kept);
                let reduced = dielectric(&sampler, &mesh, &run).unwrap();
                assert_eq!(reduced.window, vec![kept]);
                run.reduce = false;
                let whole = dielectric(&sampler, &mesh, &run).unwrap();
                let m = miss(&format!("silicon 2^3 bands {kept:?}"), &reduced, &whole);
                assert!(m < GATE, "{kept:?}: {m:e}");
            }
        }
    }
}

/// The Bethe-Salpeter kernel reads the frames of every point before it forms a column: its
/// refusal of a cut window is the same message, read from the held frames, naming the same
/// windows as the independent-particle route does.
#[test]
fn the_bethe_salpeter_kernel_refuses_a_window_that_cuts_a_multiplet() {
    let s = ideal_silicon();
    let sampler = s.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();
    let mut cut = request(Kernel::Bse, true);
    cut.window = Some((2, 4));
    let message = dielectric(&sampler, &mesh, &cut).unwrap_err().to_string();
    assert!(
        message.starts_with("bands=(2, 4) cuts a degenerate multiplet"),
        "{message}"
    );
    assert!(message.contains("the valence edge, band "), "{message}");
    cut.kernel = Kernel::Independent;
    let independent = dielectric(&sampler, &mesh, &cut).unwrap_err().to_string();
    assert_eq!(suggested_windows(&message), suggested_windows(&independent));
}

/// The windows a refusal names (`bands=(v, c)` after its last colon).
fn suggested_windows(message: &str) -> Vec<(usize, usize)> {
    let named = message.rsplit(": ").next().unwrap();
    named
        .split("bands=(")
        .skip(1)
        .map(|w| {
            let mut counts = w
                .trim_end_matches([')', ',', ' '])
                .split(", ")
                .map(|n| n.parse::<usize>().unwrap());
            (counts.next().unwrap(), counts.next().unwrap())
        })
        .collect()
}

#[test]
fn a_cell_symmetric_only_to_the_detection_tolerance_still_reduces() {
    // Silicon whose lattice vectors are off by 1e-5 Bohr (a rounded structure file), inside the
    // detection's 1e-4: the setup keeps the operations, but the Cartesian matrix of each is
    // orthogonal to about 1e-6, not to the machine, and the vectors of a shell differ in length
    // by as much. The group acts on the local-field vectors by their integer coordinates (exact)
    // and on the head by its nearest rotation, so the run reduces and matches the whole mesh to
    // the distortion (before, the completion raised "not closed under the kept operations" at
    // 1e-6 in |G|).
    let mut cell = silicon("lda-sr", "lda", false, 8, 0.);
    cell.lattice[(0, 0)] += 1e-5;
    cell.lattice[(2, 1)] -= 1e-5;
    let s = solved(&cell, true);
    let mesh = MeshIndex::new([3, 3, 3], [0.; 3]).unwrap();
    // the stars' sum completed by the group, element by element
    let (worst, bare) = polarizability(&s, &mesh, Kernel::Hartree);
    assert!(worst < DISTORTED, "chi0 {worst:e}");
    assert!(bare > 1e-2, "the stars alone must miss: {bare:e}");
    let (reduced, whole) = both(&s, &mesh, Kernel::Hartree);
    // `miss` asserts the run was reduced: no fall back to the whole mesh
    let m = miss("distorted silicon 3^3", &reduced, &whole);
    assert!(m < DISTORTED, "{m:e}");
    assert!(reduced.operations > 1, "{}", reduced.operations);
    assert!(reduced.kpoints < whole.kpoints);
}

#[test]
fn displaced_silicon_without_inversion_needs_time_reversal_and_keeps_an_off_diagonal_element() {
    let mut cell = silicon("lda-sr", "lda", false, 8, 0.);
    cell.move_atom(1, Vector3::new(0.25, 0.25, 0.));
    let s = solved(&cell, true);
    let mesh = MeshIndex::new([3, 3, 3], [0.; 3]).unwrap();
    let (worst, bare) = polarizability(&s, &mesh, Kernel::Hartree);
    assert!(worst < GATE, "chi0 {worst:e}");
    assert!(bare > 1e3 * GATE, "the stars alone must miss: {bare:e}");
    let (reduced, whole) = both(&s, &mesh, Kernel::Hartree);
    let m = miss("displaced silicon 3^3", &reduced, &whole);
    assert!(m < GATE, "{m:e}");
    // The group keeps the identity and one mirror (the setup's detection on this mesh): no
    // inversion, so a point reached only through `-k` is in the sum.
    assert_eq!(reduced.operations, 2);
    assert!(reduced.kpoints < whole.kpoints);
    // A partial window that cuts no degenerate set stays reduced (the guard passes) and equals
    // the whole mesh's.
    let sampler = s.sampler();
    let mut partial = request(Kernel::Hartree, true);
    partial.window = Some((2, 2));
    let reduced = dielectric(&sampler, &mesh, &partial).unwrap();
    assert_eq!(reduced.whole_because, None);
    partial.reduce = false;
    let whole_window = dielectric(&sampler, &mesh, &partial).unwrap();
    let m = miss(
        "displaced silicon 3^3, bands (2, 2)",
        &reduced,
        &whole_window,
    );
    assert!(m < GATE, "{m:e}");
    let t = &whole.tensor[1];
    eprintln!(
        "eps(0.05) xx {} yy {} zz {} xy {}",
        t[0][0], t[1][1], t[2][2], t[0][1]
    );
    assert!(
        t[0][1].norm() > 1e-4,
        "the off-diagonal element is the signal"
    );
    assert!(
        (t[0][0] - t[2][2]).norm() > 1e-4,
        "the tensor is anisotropic"
    );
    assert!((t[0][1] - t[1][0]).norm() < GATE, "the tensor is symmetric");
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

#[test]
fn hexagonal_dielectric_function_from_the_irreducible_zone_equals_the_whole_mesh() {
    let s = solved(&hexagonal_h2(), true);
    let mesh = MeshIndex::new([3, 3, 3], [0.; 3]).unwrap();
    let (worst, bare) = polarizability(&s, &mesh, Kernel::Hartree);
    assert!(worst < GATE, "chi0 {worst:e}");
    assert!(bare > 1e3 * GATE, "the stars alone must miss: {bare:e}");
    let (reduced, whole) = both(&s, &mesh, Kernel::Hartree);
    let m = miss("hexagonal H2 3^3", &reduced, &whole);
    assert!(m < GATE, "{m:e}");
    assert!(reduced.operations >= 12, "{}", reduced.operations);
    let t = &reduced.tensor[1];
    eprintln!("eps(0.05) xx {} yy {} zz {}", t[0][0], t[1][1], t[2][2]);
    assert!((t[0][0] - t[2][2]).norm() > 1e-3, "anisotropic");
    assert!((t[0][0] - t[1][1]).norm() < GATE, "isotropic in the plane");
    assert!(t[0][1].norm() < GATE && t[0][2].norm() < GATE);
    // The same crystal with a second functional and dataset (PBE, `pbe-sr`).
    let mut gga = hexagonal_h2();
    gga.library = "pbe-sr";
    gga.functional = "pbe";
    let s = solved(&gga, true);
    let (reduced, whole) = both(&s, &mesh, Kernel::Hartree);
    let m = miss("hexagonal H2 3^3, PBE", &reduced, &whole);
    assert!(m < GATE, "{m:e}");
}

#[test]
fn two_spin_channels_are_reduced_channel_by_channel() {
    // A spin-polarized SCF of the closed-shell H2 crystal (zero moments): two channels of one
    // band each, visited at the same stars, each its own transitions (`g = 1`). The collinear
    // magnets that keep their moments take the same route on the operations that keep every
    // moment; the ones that exchange the channels are not used (`unfold::Reduction`).
    let mut cell = hexagonal_h2();
    cell.spin = true;
    cell.moments = Some(vec![0., 0.]);
    let s = solved(&cell, true);
    assert_eq!(s.crystal.spins, 2);
    let mesh = MeshIndex::new([3, 3, 3], [0.; 3]).unwrap();
    let (worst, bare) = polarizability(&s, &mesh, Kernel::Hartree);
    assert!(worst < GATE, "chi0 {worst:e}");
    assert!(bare > 1e3 * GATE, "the stars alone must miss: {bare:e}");
    let (reduced, whole) = both(&s, &mesh, Kernel::Hartree);
    let m = miss("spin-polarized hexagonal H2 3^3", &reduced, &whole);
    assert!(m < GATE, "{m:e}");
    assert!(reduced.kpoints < whole.kpoints);
    assert_eq!(reduced.window.len(), 2);
}

#[test]
fn a_run_the_reduction_cannot_carry_keeps_the_whole_mesh_and_says_why() {
    let cell = silicon("lda-sr", "lda", false, 8, 0.);
    let s = solved(&cell, true);
    let sampler = s.sampler();
    let mesh = MeshIndex::new([2, 2, 2], [0.; 3]).unwrap();
    assert_eq!(whole_because(&sampler, &mesh, Kernel::Hartree, true), None);
    assert_eq!(
        whole_because(&sampler, &mesh, Kernel::Bse, true),
        Some(bse::WHOLE_MESH)
    );
    assert_eq!(
        whole_because(&sampler, &mesh, Kernel::Hartree, false),
        Some(SWITCHED_OFF)
    );
    let zone = Zone::of(&sampler, &mesh, Kernel::Bse, true).unwrap();
    assert_eq!(zone.points.len(), 8);
    // The default window of the stars and of the whole mesh at the loose static tolerances, where
    // a threshold inside a degenerate set could split the two routes: the share of a band inside
    // a set depends on the gauge of each diagonalization, so a set deposits its total, and the
    // two windows are one.
    let stars = Zone::of(&sampler, &mesh, Kernel::Hartree, true).unwrap();
    assert!(stars.points.len() < zone.points.len());
    for tolerance in [1e-1, 1e-2, 1e-5] {
        let on_stars =
            default_window(&sampler, &stars, 0.05, 0., tolerance, &mut Kept::none()).unwrap();
        let on_mesh =
            default_window(&sampler, &zone, 0.05, 0., tolerance, &mut Kept::none()).unwrap();
        eprintln!("default window, tolerance {tolerance:e}: stars {on_stars:?}, whole {on_mesh:?}");
        assert_eq!(on_stars, on_mesh, "tolerance {tolerance:e}");
    }
    // An SCF that kept no operation has nothing to reduce with.
    let plain = solved(&cell, false);
    let sampler = plain.sampler();
    assert_eq!(
        whole_because(&sampler, &mesh, Kernel::Hartree, true),
        Some(NO_OPERATIONS)
    );
    let out = dielectric(&sampler, &mesh, &request(Kernel::Independent, true)).unwrap();
    assert_eq!((out.kpoints, out.operations), (8, 1));
    assert_eq!(out.whole_because, Some(NO_OPERATIONS));
}
