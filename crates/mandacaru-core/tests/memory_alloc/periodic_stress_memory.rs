//! The first force and the stress of a PAW-LCAO crystal do not hold the pair tables of the
//! short-range spheres in memory.
//!
//! Each atom's sphere holds, for the three Cartesian axes, `P[(mu T), (nu T')]` over the `N` image
//! functions that reach it: `3 N^2` complex entries that no k-point or strain direction changes
//! (`setup::sphere_table`). `N` is the number of basis functions times the images of each that
//! reach the sphere, so a basis that is extended against a small cell (a first-zeta energy shift
//! of 0.01 eV in the cell of hcp zinc: 7,400 image functions, 2.6 GB a sphere) makes the tables
//! the largest thing the force and the stress allocate, whatever the k mesh. They were summed in
//! planes beside the table and copied into it, kept in memory for every atom at once, and the
//! stress made a copy of one axis of the table for every matrix it contracted.
//!
//! One small crystal (a hydrogen molecule in a cubic cell, gamma only) is solved once, and its first
//! force and its stress are formed twice from that result, by two models of the same cell: one in a
//! context that keeps every array in memory and one in a context that offloads every array of 32
//! KiB or more (the sphere tables, not the arrays of the setup, which take another route to the
//! overlap and the kinetic energy when they leave memory). A counting allocator measures the heap
//! of the first force. The two give the same forces and the same stress, to the bit (where the
//! tables live changes no number). In memory the force holds the three axes of every table, on disk
//! one axis of one sphere at a time, so the difference of the two heaps is most of the tables. One
//! measurement at a time (`gate`). Needs `MANDACARU_PAW_PATH`.
use crate::alloc_harness;
use crate::periodic_reduced_mesh_support::{build_confined, solve, Cell, Points, HARTREE_EV};
use mandacaru_math::Context;
use mandacaru_periodic::{response::Response, Options};
use nalgebra::{Matrix3, Vector3};

/// The shift of the first zeta, eV: a long basis, so that the cell's images reach the spheres.
const SHIFT_EV: f64 = 0.02;

/// The offload threshold of the second run: past the arrays of the setup (the samples of the basis
/// on the grid, 16 KiB here) and under a table of a sphere (about 0.4 MiB an axis).
const TABLE_OFFLOAD: usize = 32 << 10;

/// Forces and stress, the heap bytes the first force took and the bytes the tables put on disk.
struct Run {
    forces: Vec<[f64; 3]>,
    stress: [[f64; 3]; 3],
    force_heap: usize,
    on_disk: usize,
}

/// The hydrogen molecule (1.6 Bohr, off its bond length) in a cubic cell of 7 Bohr.
fn molecule() -> Cell {
    let side = 7.;
    let u = 0.8 / side;
    Cell {
        library: "lda-sr",
        functional: "lda",
        symbols: vec!["H"; 2],
        lattice: Matrix3::from_diagonal(&Vector3::new(side, side, side)),
        grid: [8; 3],
        fractional: vec![[u, 0., 0.], [-u, 0., 0.]],
        spinor: false,
        spin: false,
        moments: None,
        charge: None,
        hubbard_u: None,
        mesh: ([1, 1, 1], true),
    }
}

/// The molecule in a context that offloads arrays of `offload` bytes or more: the converged
/// result of the first call is the input of the second.
fn run(offload: usize, solved: &mut Option<mandacaru_periodic::PeriodicResult>) -> Run {
    let cell = molecule();
    let ctx = Context::with_offload(Some(1), 2 << 30, offload).unwrap();
    let (_setup, crystal) =
        build_confined(&ctx, &cell.lattice, &cell, Points::Whole, Some(SHIFT_EV));
    let options = Options {
        tolerance: 1e-3,
        density_tolerance: 1e-2,
        width: 0.1 / HARTREE_EV,
        ..Default::default()
    };
    let result = solved.get_or_insert_with(|| solve(&crystal, &options));
    let engine = Response::new(&crystal).expect("engine");
    let before = ctx.archived_bytes();
    let (forces, force_heap) =
        alloc_harness::measured_global(|| engine.forces(&crystal, result).expect("forces"));
    let on_disk = ctx.archived_bytes() - before;
    let stress = engine.stress(&crystal, result).expect("stress");
    Run {
        forces,
        stress: stress.gradient,
        force_heap,
        on_disk,
    }
}

#[test]
fn the_sphere_tables_leave_memory_and_the_numbers_do_not_change() {
    let _gate = alloc_harness::gate();
    let mut solved = None;
    let memory = run(usize::MAX, &mut solved);
    let disk = run(TABLE_OFFLOAD, &mut solved);
    println!(
        "tables {} bytes on disk; the first force took {} heap bytes on disk, {} in memory",
        disk.on_disk, disk.force_heap, memory.force_heap
    );
    assert_eq!(
        memory.on_disk, 0,
        "nothing is offloaded at the top threshold"
    );
    assert!(disk.on_disk > 0, "the tables did not go to disk");
    for (a, b) in memory.forces.iter().zip(&disk.forces) {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{a:?} {b:?}"
        );
    }
    for (a, b) in memory.stress.iter().zip(&disk.stress) {
        assert!(
            a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
            "{a:?} {b:?}"
        );
    }
    // In memory the first force holds the three axes of every table (and, summed in planes
    // beside the table, took as much again); on disk it holds one axis of one sphere.
    assert!(
        memory.force_heap >= disk.force_heap + disk.on_disk / 2,
        "the first force took {} heap bytes in memory and {} on disk for {} bytes of tables",
        memory.force_heap,
        disk.force_heap,
        disk.on_disk
    );
}
