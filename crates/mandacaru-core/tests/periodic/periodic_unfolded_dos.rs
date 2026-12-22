//! The tetrahedron density of states from the irreducible zone (`periodic::unfold`): a crystal
//! diagonalized at one point of each star of the operations its setup kept, its bands and shell
//! projections unfolded to the whole Gamma-centered mesh, against the same crystal diagonalized at
//! every point of that mesh (`Reduction::whole`, the route the density of states took before).
//!
//! The SCF of every test is loose on purpose: the potential is symmetrized by the setup's
//! operations at every iteration, so its eigenvalues are equal along a star whatever the
//! convergence, and what is gated is the unfolding, not the state.
//!
//! * `silicon_*`: fcc Si on a 4^3 mesh (48 operations): the density and the shell-resolved density
//!   of both atoms.
//! * `three_hydrogens_*`: three H atoms on the cubic axes whose 3-fold axis (1, 1, -1) is NOT the
//!   diagonal the tetrahedra share, so the density is sensitive to which atom each operation sends
//!   an atom to (a 3-cycle, not an involution).
//! * `antiferromagnetic_*`: two H atoms with opposite moments (collinear magnetic group, two spin
//!   channels).
//! * `*_low_symmetry_*`: nothing but time reversal reduces the mesh.
//! * `an_unreducible_crystal_is_refused_by_name`: a spinor crystal and a crystal with no stored
//!   operations have no irreducible zone, and the request raises `Unsupported` naming why;
//!   `a_hybrid_crystal_has_no_irreducible_zone` does the same for a hybrid.
//!
//! The gate is 1e-12 of the peak of the density (states per eV per cell), printed with the
//! absolute miss; silicon's own gate is 5e-8 of the peak (`SILICON_GATE`), the floor of its
//! independent diagonalizations. The low-symmetry cell is also checked against the route the door
//! took before (every point diagonalized, per-orbital projections). Needs `MANDACARU_PAW_PATH`. Run one test: `cargo test --profile release-test -p
//! mandacaru-core --test periodic periodic_unfolded_dos::<name> -- --exact --nocapture`.
use crate::periodic_reduced_mesh_support::{
    build, build_with_setup, context, silicon, solve, Cell, Points, HARTREE_EV,
};
use mandacaru_math::{Context, Error};
use mandacaru_periodic::{
    analysis,
    setup::PeriodicSetup,
    tetrahedron::TetrahedronMesh,
    unfold::{
        average_degenerate, tetrahedron_dos, Axis, Dos, Reduction, HYBRID, NO_OPERATIONS, SPINOR,
    },
    Crystal, Options, PeriodicResult,
};
use nalgebra::{Matrix3, Vector3};

const GATE: f64 = 1e-12;
/// Silicon's own gate (of the peak): twice the miss measured on the Linux toolchain (9.4e-8
/// absolute, 2.4e-8 of the peak; the committed HEAD gives the same value there, a platform
/// floor of the independent diagonalizations; it was 1.3e-9 of the peak on the Mac, gate 1e-8).
/// The cause is the eigenvalue spread of independent diagonalizations along a star, printed by the
/// test; a wrong star or atom map would miss by 1e-3.
const SILICON_GATE: f64 = 5e-8;
const MESH: [usize; 3] = [4, 4, 4];

/// An SCF loose enough to be quick: the eigenvalue identity does not depend on convergence.
fn quick() -> Options {
    Options {
        tolerance: 1e-6,
        density_tolerance: 1e-4,
        width: 0.1 / HARTREE_EV,
        ..Default::default()
    }
}

struct Solved {
    ctx: Context,
    setup: PeriodicSetup,
    crystal: Crystal,
    result: PeriodicResult,
}

fn solved(cell: &Cell) -> Solved {
    let ctx = context();
    let (setup, crystal) = build_with_setup(
        &ctx,
        &cell.lattice,
        cell,
        Points::Reduced { symmetry: true },
    );
    let result = solve(&crystal, &quick());
    Solved {
        ctx,
        setup,
        crystal,
        result,
    }
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0., |m, (x, y)| m.max((x - y).abs()))
}

/// The density on the zone the setup reduced and on the whole mesh, on one axis.
struct Both {
    reduced: Dos,
    whole: Dos,
}

fn both(s: &Solved, projected: bool) -> Both {
    let zone = Reduction::of(&s.crystal, MESH, true).unwrap();
    let whole = Reduction::whole(&s.ctx, MESH, true).unwrap();
    let reduced = tetrahedron_dos(
        &s.crystal,
        &s.setup,
        &s.result,
        &zone,
        Axis::Spanning {
            npoints: 801,
            margin_ev: 0.5,
        },
        projected,
    )
    .unwrap();
    let reference = tetrahedron_dos(
        &s.crystal,
        &s.setup,
        &s.result,
        &whole,
        Axis::Given(&reduced.axis),
        projected,
    )
    .unwrap();
    println!(
        "diagonalizations: {} reduced, {} whole ({} operations); spins {}, bands {}",
        reduced.representatives,
        reference.representatives,
        reduced.operations,
        s.crystal.spins,
        s.crystal.bands()
    );
    Both {
        reduced,
        whole: reference,
    }
}

/// Prints and gates every miss; returns the peak of the density.
fn gate(label: &str, b: &Both, gate: f64) -> f64 {
    let peak = b.whole.dos.iter().fold(0f64, |m, x| m.max(x.abs()));
    let dos = worst(&b.reduced.dos, &b.whole.dos);
    let integrated = worst(&b.reduced.integrated, &b.whole.integrated);
    let projected = match (&b.reduced.projected, &b.whole.projected) {
        (Some(r), Some(w)) => {
            assert_eq!(b.reduced.groups, b.whole.groups);
            worst(r, w)
        }
        _ => 0.,
    };
    println!(
        "{label}: peak {peak:.4e}; |d dos| {dos:.3e}, |d integrated| {integrated:.3e}, \
         |d projected| {projected:.3e} (gate {gate:e} of the peak = {:.3e})",
        gate * peak
    );
    assert!(dos <= gate * peak, "dos {dos:e}");
    assert!(
        integrated <= gate * peak.max(1.),
        "integrated {integrated:e}"
    );
    assert!(projected <= gate * peak, "projected {projected:e}");
    assert!(
        b.reduced.representatives < b.whole.representatives || b.reduced.operations == 1,
        "the zone reduced nothing"
    );
    peak
}

/// The shells add up to the density, column by column.
fn shells_add_up(d: &Dos) {
    let columns = d.groups.len();
    let values = d.projected.as_ref().expect("a projected density");
    let miss = (0..d.dos.len())
        .map(|i| (values[i * columns..(i + 1) * columns].iter().sum::<f64>() - d.dos[i]).abs())
        .fold(0., f64::max);
    println!("shells {:?}: |sum - dos| {miss:.3e}", d.groups);
    assert!(miss <= GATE * d.dos.iter().fold(1f64, |m, x| m.max(x.abs())));
}

fn hydrogens(
    lattice: Matrix3<f64>,
    fractional: Vec<[f64; 3]>,
    mesh: [usize; 3],
    moments: Option<Vec<f64>>,
) -> Cell {
    Cell {
        library: "lda-sr",
        functional: "lda",
        symbols: vec!["H"; fractional.len()],
        lattice,
        grid: [12; 3],
        fractional,
        spinor: false,
        spin: moments.is_some(),
        moments,
        charge: None,
        hubbard_u: None,
        mesh: (mesh, true),
    }
}

fn cubic(a: f64) -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(a, a, a))
}

#[test]
fn degenerate_bands_share_their_projections() {
    let mut weights = vec![0.25, 0.75, 0.75, 0.25, 0.5, 0.5];
    average_degenerate(&[-1., -1. + 5e-9, 0.3], &mut weights, 2);
    assert_eq!(weights, vec![0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    // Bands 1e-6 apart are not degenerate: their weights stay.
    let mut apart = vec![0.25, 0.75, 0.75, 0.25];
    average_degenerate(&[-1., -1. + 1e-6], &mut apart, 2);
    assert_eq!(apart, vec![0.25, 0.75, 0.75, 0.25]);
}

#[test]
fn silicon_dos_and_pdos_from_the_irreducible_zone_equal_the_whole_mesh() {
    let s = solved(&silicon("lda-sr", "lda", false, 8, 0.));
    let b = both(&s, true);
    let peak = gate("silicon", &b, SILICON_GATE);
    assert!(peak > 0.1, "the density must be a signal ({peak:e})");
    // The cause of the miss: the eigenvalues of independent diagonalizations along a star.
    let zone = Reduction::of(&s.crystal, MESH, true).unwrap();
    let full = analysis::bands_at(&s.crystal, &s.setup, &s.result, &zone.mesh.full).unwrap();
    let bands = s.crystal.bands();
    let (mut low, mut high) = (
        vec![f64::MAX; zone.mesh.points.len() * bands],
        vec![f64::MIN; zone.mesh.points.len() * bands],
    );
    for (i, &star) in zone.mesh.mapping.iter().enumerate() {
        for band in 0..bands {
            let e = full.eigenvalues[i * bands + band];
            low[star * bands + band] = low[star * bands + band].min(e);
            high[star * bands + band] = high[star * bands + band].max(e);
        }
    }
    let spread = low.iter().zip(&high).fold(0f64, |m, (l, h)| m.max(h - l));
    println!("largest eigenvalue spread inside a star: {spread:.3e} Ha");
    // Measured 1.8e-11 Ha: a hundredth of this bound.
    assert!(
        spread < 1e-9,
        "a star's eigenvalues differ by {spread:e} Ha"
    );
    assert_eq!(b.whole.representatives, 64);
    assert!(
        b.reduced.representatives <= 10,
        "{} stars",
        b.reduced.representatives
    );
    assert_eq!(b.reduced.groups, vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
    shells_add_up(&b.reduced);
}

#[test]
fn three_hydrogens_on_a_threefold_axis_unfold_their_shells_by_the_atom_map() {
    // C3v about (1, 1, -1): the atoms go (0.2, 0, 0) -> (0, 0.2, 0) -> (0, 0, -0.2) -> back.
    let cell = hydrogens(
        cubic(6.),
        vec![[0.2, 0., 0.], [0., 0.2, 0.], [0., 0., 0.8]],
        [2, 2, 2],
        None,
    );
    let s = solved(&cell);
    let b = both(&s, true);
    let zone = Reduction::of(&s.crystal, MESH, true).unwrap();
    assert!(zone.operations >= 6, "{} operations", zone.operations);
    let peak = gate("three hydrogens", &b, GATE);
    assert_eq!(b.reduced.groups, vec![(0, 0), (1, 0), (2, 0)]);
    shells_add_up(&b.reduced);
    // The bite: the tetrahedra of the whole mesh are not carried onto themselves by this
    // 3-fold, so the three equivalent atoms have different curves there. Were they equal, a
    // wrong atom map would pass unseen.
    let columns = b.whole.groups.len();
    let values = b.whole.projected.as_ref().unwrap();
    let split = (0..b.whole.dos.len())
        .map(|i| {
            let row = &values[i * columns..(i + 1) * columns];
            (row[0] - row[1]).abs().max((row[1] - row[2]).abs())
        })
        .fold(0., f64::max);
    println!("the three atoms differ by up to {split:.3e} (peak {peak:.3e})");
    assert!(
        split > 1e-9 * peak,
        "the test cannot see the atom map ({split:e})"
    );
}

/// The setup keeps the quarter turn that exchanges the two spin channels of four H atoms on a
/// plaquette (16 operations), but a band of one channel is not carried to a band of the other by
/// the copy of the eigenvalues along a star: the zone follows the 8 operations that keep every
/// moment, and the density equals the whole mesh's.
#[test]
fn an_operation_that_exchanges_the_spin_channels_is_not_unfolded() {
    let cell = hydrogens(
        cubic(7.),
        vec![
            [0.25, 0., 0.],
            [-0.25, 0., 0.],
            [0., 0.25, 0.],
            [0., -0.25, 0.],
        ],
        [3, 3, 3],
        Some(vec![0.8, 0.8, -0.8, -0.8]),
    );
    let s = solved(&cell);
    let description = s.crystal.description.as_ref().unwrap();
    assert_eq!(description.operations.as_ref().unwrap().rotations.len(), 16);
    assert_eq!(
        s.crystal
            .spin_flip
            .as_ref()
            .unwrap()
            .iter()
            .filter(|&&f| f)
            .count(),
        8
    );
    let n = s.crystal.grid.index.points();
    let rho = s.result.density.as_slice();
    let staggering =
        (0..n).map(|i| (rho[i] - rho[n + i]).abs()).sum::<f64>() * s.crystal.grid.index.dv();
    println!("staggering {staggering:.4}");
    assert!(staggering > 0.3, "the state must be antiferromagnetic");
    let b = both(&s, true);
    assert_eq!(b.reduced.operations, 8);
    gate("antiferromagnetic plaquette", &b, GATE);
}

#[test]
fn antiferromagnetic_hydrogen_pair_dos_equals_the_whole_mesh() {
    // The (1/2, 1/2, 1/2) translation flips the moments: the zone keeps the 48 operations of Oh
    // about each atom that preserve them (an operation that exchanges the spin channels is not
    // unfolded), and the two atoms stay inequivalent.
    let cell = hydrogens(
        cubic(6.5),
        vec![[0.; 3], [0.5; 3]],
        [3, 3, 3],
        Some(vec![0.8, -0.8]),
    );
    let s = solved(&cell);
    assert_eq!(s.crystal.spins, 2);
    // The cell moment is zero: the witness of the order is `integral |rho_up - rho_down|`.
    let n = s.crystal.grid.index.points();
    let rho = s.result.density.as_slice();
    let staggering =
        (0..n).map(|i| (rho[i] - rho[n + i]).abs()).sum::<f64>() * s.crystal.grid.index.dv();
    println!("staggering {staggering:.4}");
    assert!(staggering > 0.5, "the state must be antiferromagnetic");
    let b = both(&s, true);
    gate("antiferromagnetic pair", &b, GATE);
}

#[test]
fn a_low_symmetry_cell_is_reduced_by_time_reversal_alone_and_agrees() {
    let lattice = Matrix3::from_diagonal(&Vector3::new(6., 6.5, 7.));
    let cell = hydrogens(
        lattice,
        vec![[0.13, 0.07, 0.21], [0.41, 0.33, 0.62], [0.74, 0.58, 0.17]],
        [2, 2, 2],
        None,
    );
    let s = solved(&cell);
    let zone = Reduction::of(&s.crystal, MESH, true).unwrap();
    let reduced = tetrahedron_dos(
        &s.crystal,
        &s.setup,
        &s.result,
        &zone,
        Axis::Spanning {
            npoints: 801,
            margin_ev: 0.5,
        },
        true,
    )
    .unwrap();
    assert_eq!(reduced.operations, 1, "the cell has a symmetry");
    assert_eq!(reduced.representatives, 36, "time reversal pairs 28 of 64");
    let peak = reduced.dos.iter().fold(0f64, |m, x| m.max(x.abs()));
    // The route the door took before this one, written out: every point diagonalized, the
    // per-orbital projections of `bands_at` handed to `spin_summed`, summed by shell, per eV.
    // No band of this cell is degenerate, so the averaging of degenerate sets changes nothing,
    // and a transposed orbital/band index or a wrong unit would show here.
    let c = &s.crystal;
    let whole = &zone;
    let old = analysis::bands_at(c, &s.setup, &s.result, &whole.mesh.full).unwrap();
    let (n, m, spins) = (whole.mesh.full.len(), c.bands(), c.spins);
    let mut weights = vec![0.; spins * n * m * m];
    for task in 0..spins * n {
        for orbital in 0..m {
            for band in 0..m {
                weights[(task * m + band) * m + orbital] =
                    old.projections[(task * m + orbital) * m + band];
            }
        }
    }
    let rows: [f64; 9] = s.setup.lattice.as_slice().try_into().unwrap();
    let axis: Vec<f64> = reduced.axis.iter().map(|e| e / HARTREE_EV).collect();
    let (dos, _, projected) = TetrahedronMesh::from_cell_rows(MESH, &rows)
        .unwrap()
        .spin_summed(
            &whole.mesh.full,
            &old.eigenvalues,
            spins,
            m,
            Some((&weights, m)),
            c.degeneracy(),
            &axis,
        )
        .unwrap();
    let per_ev: Vec<f64> = dos.iter().map(|v| v / HARTREE_EV).collect();
    let projected = projected.unwrap();
    let description = c.description.as_ref().unwrap();
    let shell_of = |orbital: usize| {
        (
            description.function_atom[orbital],
            description.tables[description.function_table[orbital]].l,
        )
    };
    let columns = reduced.groups.len();
    let new_projected = reduced.projected.as_ref().unwrap();
    let mut miss_projected = 0f64;
    for i in 0..axis.len() {
        for (g, shell) in reduced.groups.iter().enumerate() {
            let old_value: f64 = (0..m)
                .filter(|&o| shell_of(o) == *shell)
                .map(|o| projected[i * m + o] / HARTREE_EV)
                .sum();
            miss_projected = miss_projected.max((old_value - new_projected[i * columns + g]).abs());
        }
    }
    let miss_dos = worst(&per_ev, &reduced.dos);
    println!(
        "against the previous route: |d dos| {miss_dos:.3e}, |d projected| {miss_projected:.3e}"
    );
    assert!(miss_dos <= GATE * peak && miss_projected <= GATE * peak);
}

#[test]
fn an_unreducible_crystal_is_refused_by_name() {
    let ctx = context();
    // A spinor silicon crystal: built, not solved.
    let cell = silicon("pbe-fr", "pbe", true, 8, 0.);
    let (_, spinor) = build_with_setup(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let refused = Reduction::of(&spinor, MESH, true)
        .err()
        .expect("a spinor zone");
    assert!(
        matches!(&refused, Error::Unsupported(why) if why == SPINOR),
        "{refused}"
    );
    // A scalar crystal whose setup kept no operation (`symmetry=False`).
    let cell = silicon("lda-sr", "lda", false, 8, 0.);
    let (_, plain) = build_with_setup(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: false },
    );
    let refused = Reduction::of(&plain, MESH, true)
        .err()
        .expect("an operation-free zone");
    assert!(
        matches!(&refused, Error::Unsupported(why) if why == NO_OPERATIONS),
        "{refused}"
    );
}

#[test]
fn a_hybrid_crystal_has_no_irreducible_zone() {
    // The exact exchange of a hybrid is formed over the whole mesh: built, not solved.
    let ctx = context();
    let cell = silicon("pbe-sr", "hse06", false, 16, 0.08);
    let hybrid = build(
        &ctx,
        &cell.lattice,
        &cell,
        Points::Reduced { symmetry: true },
    );
    let refused = Reduction::of(&hybrid, MESH, true)
        .err()
        .expect("a hybrid zone");
    assert!(
        matches!(&refused, Error::Unsupported(why) if why == HYBRID),
        "{refused}"
    );
}
