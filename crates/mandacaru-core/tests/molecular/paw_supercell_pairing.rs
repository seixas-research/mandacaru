//! The PAW-LCAO supercell at one of each pair of k points (`molecular::periodic::paw`,
//! `mandacaru_periodic::pairing`): the blocks of `-k` are the conjugates of those of `k`, in the
//! crystal's complex-harmonic rows through the signed permutation `m -> -m`.
//!
//! * the pairing lists one point of each `{k, -k}` and each self-conjugate point once;
//! * the conjugated blocks (overlap, `fixed`, projections, Lowdin matrix, Bloch samples) equal an
//!   independently built `-k` point of a crystal with `p` functions (the `m != 0` labels that a
//!   plain conjugation gets wrong);
//! * the supercell built at the computed points equals the whole build, block by block, in the
//!   folded and in the per-k blocks, and the RHF energy and the explicit one-body force agree;
//! * a spin-orbit or a magnetic setup builds every point and says why.
//!
//! Needs `MANDACARU_PAW_PATH`.
use crate::paw_supercell_support;

use mandacaru_math::{storage::ComplexSamples, Context, C64};
use mandacaru_molecular::{
    periodic::paw::{one_body_gradient, two_body_energies, two_body_gradient, PawSupercell},
    MolecularIntegrals, ScfOptions,
};
use mandacaru_periodic::pairing::{Conjugation, Pairing};
use mandacaru_periodic::response::supercell::one_body_gradient as supercell_gradient;
use mandacaru_periodic::setup::PeriodicSetup;
use mandacaru_periodic::wannier::downfold::{basis, basis::hartree_fock_onsite, SupercellEngine};
use nalgebra::{DMatrix, Matrix3};
use paw_supercell_support::{
    cells_of, hydrogen_chain_cell, lithium_hydride_cell, nitrogen_chain_cell, Primitive,
};
use std::sync::Arc;

/// The Gamma-centered mesh of `size` in the supercell's order (`j / n`, the first axis slowest).
fn mesh_points(size: [usize; 3]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for i in 0..size[0] {
        for j in 0..size[1] {
            for k in 0..size[2] {
                out.push([
                    i as f64 / size[0] as f64,
                    j as f64 / size[1] as f64,
                    k as f64 / size[2] as f64,
                ]);
            }
        }
    }
    out
}

/// The largest entry of `a - b`.
fn miss<T: nalgebra::Scalar + Copy + Into<C64>>(a: &DMatrix<T>, b: &DMatrix<T>) -> f64 {
    assert_eq!(a.shape(), b.shape());
    a.iter().zip(b.iter()).fold(0f64, |w, (x, y)| {
        w.max((Into::<C64>::into(*x) - (*y).into()).norm())
    })
}

/// The largest difference of two stacks of Bloch samples.
fn samples_miss(ctx: &Context, a: &ComplexSamples, b: &ComplexSamples) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut left = ctx.allocate::<C64>(a.len()).unwrap();
    let mut right = ctx.allocate::<C64>(b.len()).unwrap();
    let x = a.slice(0, left.as_mut_slice()).unwrap();
    let y = b.slice(0, right.as_mut_slice()).unwrap();
    x.iter()
        .zip(y)
        .fold(0f64, |w, (u, v)| w.max((u - v).norm()))
}

/// The pairing keeps one point of each pair and each self-conjugate point once.
#[test]
fn the_pairing_lists_one_point_of_each_pair_and_the_self_conjugate_ones_once() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // (mesh, points computed): a self-conjugate point has every coordinate 0 or 1/2.
    for (size, computed) in [
        ([1, 1, 1], 1),
        ([2, 1, 1], 2),
        ([3, 1, 1], 2),
        ([4, 1, 1], 3),
        ([2, 2, 1], 4),
        ([3, 3, 1], 5),
        ([4, 2, 1], 6),
        ([6, 1, 1], 4),
        ([4, 4, 4], 36),
    ] {
        let listed = mesh_points(size);
        let pairing = Pairing::of(&ctx, size, &listed).unwrap();
        println!(
            "mesh {size:?}: {} points, {} computed",
            listed.len(),
            pairing.computed_count()
        );
        assert_eq!(pairing.computed_count(), computed, "{size:?}");
        assert_eq!(pairing.computed().len(), computed);
        assert!(pairing.reason().is_none());
        // Each block the pairing derives comes from a computed point (the items it is handed are
        // the computed ones) and sits at `-k` of it modulo a reciprocal vector.
        let mut derived = 0;
        let origins = pairing
            .expand(pairing.computed(), |from, index| {
                derived += 1;
                for (x, y) in listed[index].iter().zip(&listed[*from]) {
                    let gap = (x + y).rem_euclid(1.);
                    assert!(gap < 1e-12 || 1. - gap < 1e-12, "{size:?} {index} {from}");
                }
                Ok(*from)
            })
            .unwrap();
        assert_eq!(origins.len(), listed.len());
        assert_eq!(derived, listed.len() - computed, "{size:?}");
        let kept = pairing.computed();
        for index in kept {
            assert_eq!(origins[index], index, "{size:?}");
        }
        let weights = pairing.weights();
        assert_eq!(weights.len(), computed);
        assert!((weights.iter().sum::<f64>() - 1.).abs() < 1e-14);
    }
    // The listed order is the caller's: a reversed list pairs the same points.
    let mut listed = mesh_points([4, 2, 1]);
    listed.reverse();
    assert_eq!(
        Pairing::of(&ctx, [4, 2, 1], &listed)
            .unwrap()
            .computed_count(),
        6
    );
    // Points that are not the mesh are refused.
    assert!(Pairing::of(&ctx, [3, 1, 1], &mesh_points([4, 1, 1])).is_err());
    assert!(Pairing::of(&ctx, [3, 1, 1], &[[0.; 3], [0.; 3], [1. / 3., 0., 0.]]).is_err());
}

/// The blocks of `-k` of a crystal with `p` functions (`N2`, labels `m = -1, 0, 1`) equal the
/// conjugated blocks of `k` through the signed permutation of the labels, against an independent
/// build at `-k`; a plain conjugation does not.
#[test]
fn the_conjugated_blocks_equal_an_independently_built_minus_k_point() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = cells_of(&ctx, "lda-sr", false, &nitrogen_chain_cell(), 1, [0.; 3]);
    let description = setup.description.as_ref().unwrap();
    assert!(description.function_m.iter().any(|m| *m != 0));
    let conjugation = Conjugation::of(description).unwrap();
    let k = [0.3, 0.2, 0.1];
    let minus = k.map(|x| -x);
    let built = setup.matrices_at(&ctx, &[k, minus], &[0.5, 0.5]).unwrap();
    let derived = conjugation
        .point(&ctx, &built[0], minus, built[1].k, 0.5)
        .unwrap();
    let want = &built[1];
    let worst = [
        miss(&derived.overlap, &want.overlap),
        miss(&derived.fixed, &want.fixed),
        miss(&derived.projections, &want.projections),
        miss(&derived.lowdin, &want.lowdin),
        samples_miss(&ctx, &derived.psi, &want.psi),
    ];
    // Plain conjugation, without the permutation of the labels.
    let plain = miss(&built[0].overlap.map(|v| v.conj()), &want.overlap);
    println!(
        "N2 chain -k: overlap {:.2e}, fixed {:.2e}, projections {:.2e}, lowdin {:.2e}, psi {:.2e}; plain conjugation of S misses {plain:.2e}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
    assert!(worst.iter().all(|w| *w < 1e-12), "{worst:?}");
    assert!(plain > 1e-6, "the labels' permutation is not exercised");
    assert_eq!(derived.fractional, minus);
    assert_eq!(derived.k, want.k);
}

/// The same setup declared magnetic (an initial moment on one atom, which the spin-free blocks do
/// not read): the supercell of a magnetic crystal is built at every mesh point, the whole-mesh
/// reference of the energy.
fn declared_magnetic(setup: &mut PeriodicSetup) {
    setup.moments[0] = 1.;
}

/// The supercell built at the computed points against the crystal's matrices at every mesh point
/// (`matrices_at`, an independent build of each) and against the whole build of a magnetic setup:
/// the folded blocks and the per-k blocks (overlap, `fixed`, projections, Lowdin matrix, Bloch
/// samples).
#[test]
fn the_supercell_at_the_computed_points_equals_the_whole_build() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut magnetic = cells_of(&ctx, "lda-sr", false, &nitrogen_chain_cell(), 1, [0.; 3]);
    declared_magnetic(&mut magnetic);
    let setup = cells_of(&ctx, "lda-sr", false, &nitrogen_chain_cell(), 1, [0.; 3]);
    for (mesh, computed) in [([3, 1, 1], 2), ([4, 1, 1], 3)] {
        let paired = PawSupercell::new(&ctx, &setup, mesh).unwrap();
        let whole = PawSupercell::new(&ctx, &magnetic, mesh).unwrap();
        let count = paired.n_cells();
        assert_eq!(paired.pairing.computed_count(), computed);
        assert_eq!(whole.pairing.computed_count(), count);
        assert!(paired.pairing.reason().is_none());
        assert!(whole.pairing.reason().unwrap().contains("magnetic"));
        let folded = [
            (&paired.overlap - &whole.overlap).abs().max(),
            (&paired.fixed - &whole.fixed).abs().max(),
            (&paired.one_body - &whole.one_body).abs().max(),
            miss(&paired.projections, &whole.projections),
        ];
        // The crystal's own blocks at every mesh point, in the supercell's real rows.
        let u = &paired.harmonics;
        let built = setup
            .matrices_at(&ctx, &paired.kpoints, &vec![1. / count as f64; count])
            .unwrap();
        let mut per_k = [0f64; 7];
        for (index, (a, b)) in paired.points.iter().zip(&whole.points).enumerate() {
            let c = &built[index];
            assert_eq!(a.fractional, b.fractional);
            assert_eq!(a.weight, b.weight);
            per_k[0] = per_k[0].max(miss(&a.overlap, &(u.adjoint() * &c.overlap * u)));
            per_k[1] = per_k[1].max(miss(&a.fixed, &(u.adjoint() * &c.fixed * u)));
            per_k[2] = per_k[2].max(miss(&a.projections, &(u.adjoint() * &c.projections)));
            per_k[3] = per_k[3].max(miss(&a.lowdin, &c.lowdin));
            per_k[4] = per_k[4].max(samples_miss(&ctx, &a.psi, &c.psi));
            per_k[5] = per_k[5].max(miss(&a.overlap, &b.overlap));
            per_k[6] = per_k[6].max(miss(&a.projections, &b.projections));
            let wave = paired.kpoints[index];
            per_k[0] = per_k[0].max(miss(
                &paired.unfold(&paired.overlap, wave).unwrap(),
                &(u.adjoint() * &c.overlap * u),
            ));
        }
        println!(
            "N2 chain {mesh:?}: {computed} of {count} points computed; folded against the whole build: S {:.2e}, fixed {:.2e}, h {:.2e}, C {:.2e}; per-k against matrices_at: S {:.2e}, fixed {:.2e}, C {:.2e}, lowdin {:.2e}, psi {:.2e}; against the whole build: S {:.2e}, C {:.2e}",
            folded[0], folded[1], folded[2], folded[3],
            per_k[0], per_k[1], per_k[2], per_k[3], per_k[4], per_k[5], per_k[6]
        );
        assert!(folded.iter().all(|w| *w < 1e-12), "{mesh:?}: {folded:?}");
        assert!(per_k.iter().all(|w| *w < 1e-12), "{mesh:?}: {per_k:?}");
    }
}

/// The RHF energy per cell, the Cholesky rank and residual of the supercell of `mesh` on `setup`.
fn rhf(ctx: &Context, setup: PeriodicSetup, mesh: [usize; 3]) -> (f64, (usize, Option<f64>)) {
    let integrals =
        MolecularIntegrals::paw_supercell(ctx, Arc::new(setup), mesh, Some(1e-12)).unwrap();
    let n = integrals.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-12,
        ..ScfOptions::default()
    };
    let scf = integrals
        .mean_field("rhf", [n / 2, n / 2], &options)
        .unwrap();
    let cells: usize = mesh.iter().product();
    let cholesky = integrals.eri().unwrap().report().cholesky.unwrap();
    (
        (scf.electronic_energy + integrals.nuclear) / cells as f64,
        cholesky,
    )
}

/// The final energy of the supercell built at the computed points equals that of the same setup
/// declared magnetic (built at every point), and its explicit one-body force equals the crystal's
/// force engine on the whole mesh (a crystal listing every point, built directly).
#[test]
fn the_energy_and_the_force_of_the_paired_supercell_equal_the_whole_build() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = || cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let mesh = [3, 1, 1];
    let (paired, paired_rank) = rhf(&ctx, setup(), mesh);
    let mut magnetic = setup();
    declared_magnetic(&mut magnetic);
    let (whole, whole_rank) = rhf(&ctx, magnetic, mesh);
    println!(
        "H2 chain {mesh:?} RHF per cell: paired {paired:.14}, whole {whole:.14}, difference {:.2e} Ha; Cholesky (rank, residual) paired {paired_rank:?}, whole {whole_rank:?}",
        paired - whole
    );
    assert!((paired - whole).abs() < 1e-11, "{:e}", paired - whole);
    assert_eq!(paired_rank.0, whole_rank.0);

    // A translation-invariant density and weighted density of the supercell's raw orbitals.
    let setup = setup();
    let cells = PawSupercell::new(&ctx, &setup, mesh).unwrap();
    assert_eq!(cells.pairing.computed_count(), 2);
    let inverse = cells.overlap.clone().try_inverse().unwrap();
    let density = &inverse * 0.5;
    let weighted = &inverse * 0.05;
    let paired_force = one_body_gradient(&ctx, &setup, mesh, &density, &weighted).unwrap();
    let crystal = setup
        .with_kpoints(&ctx, &cells.kpoints, &[1. / 3.; 3])
        .unwrap()
        .build(&ctx)
        .unwrap();
    let whole_force = supercell_gradient(
        &crystal,
        &cells.fold_density(&density).unwrap(),
        &cells.fold_density(&weighted).unwrap(),
        &hartree_fock_onsite(&crystal).unwrap(),
        3,
    )
    .unwrap();
    let mut worst = 0f64;
    let mut largest = 0f64;
    for ((name, a), (_, b)) in paired_force.terms().iter().zip(whole_force.terms().iter()) {
        let gap = a
            .iter()
            .zip(b.iter())
            .flat_map(|(x, y)| (0..3).map(move |c| (x[c] - y[c]).abs()))
            .fold(0f64, f64::max);
        println!("H2 chain {mesh:?} one-body term {name}: miss {gap:.2e}");
        worst = worst.max(gap);
        largest = largest.max(a.iter().flatten().fold(0f64, |w, v| w.max(v.abs())));
    }
    println!("largest term {largest:.3e}, worst miss {worst:.2e} Ha/Bohr");
    assert!(largest > 1e-6, "the force terms are all zero");
    assert!(worst < 1e-12, "{worst:e}");
}

/// The two-body energies and the explicit two-body force of the paired supercell (the pair engine
/// reads the paired crystal's Bloch points) equal the pair engine on a crystal listing every mesh
/// point, built directly.
#[test]
fn the_two_body_terms_of_the_paired_supercell_equal_the_whole_build() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let mesh = [3, 1, 1];
    let cells = PawSupercell::new(&ctx, &setup, mesh).unwrap();
    assert_eq!(cells.pairing.computed_count(), 2);
    let size = cells.n_cells() * cells.m;
    let frame = DMatrix::<f64>::identity(size, size);
    let forms = vec![
        (
            1.,
            DMatrix::from_fn(size, size, |i, j| 1. / (1. + (i as f64 - j as f64).abs())),
        ),
        (
            0.5,
            DMatrix::from_fn(size, size, |i, j| 1. / (1. + (i * j) as f64)),
        ),
    ];
    let energies = two_body_energies(&ctx, &setup, mesh, &frame, &forms).unwrap();
    let force = two_body_gradient(&ctx, &setup, mesh, &frame, &forms).unwrap();
    let crystal = setup
        .with_kpoints(&ctx, &cells.kpoints, &[1. / 3.; 3])
        .unwrap()
        .build(&ctx)
        .unwrap();
    let engine = SupercellEngine::new(&crystal, mesh).unwrap();
    let whole_energies = basis::two_body_energies(
        &crystal,
        mesh,
        &crystal.points,
        &cells.harmonics,
        &frame,
        &forms,
        &engine,
    )
    .unwrap();
    let whole_force = basis::two_body_gradient(
        &crystal,
        mesh,
        &crystal.points,
        &cells.harmonics,
        &frame,
        &forms,
        &engine,
    )
    .unwrap();
    let energy_gap = energies
        .iter()
        .zip(&whole_energies)
        .fold(0f64, |w, (a, b)| w.max((a - b).abs()));
    let force_gap = |a: &[[f64; 3]], b: &[[f64; 3]]| {
        a.iter()
            .zip(b)
            .flat_map(|(x, y)| (0..3).map(move |c| (x[c] - y[c]).abs()))
            .fold(0f64, f64::max)
    };
    let functions = force_gap(&force.functions, &whole_force.functions);
    let shapes = force_gap(&force.shapes, &whole_force.shapes);
    println!(
        "H2 chain {mesh:?} two-body: energies {energies:?} (miss {energy_gap:.2e} Ha), functions' force miss {functions:.2e}, shapes' {shapes:.2e} Ha/Bohr; largest force {:.3e}",
        force
            .functions
            .iter()
            .chain(&force.shapes)
            .flatten()
            .fold(0f64, |w, v| w.max(v.abs()))
    );
    assert!(energies.iter().all(|e| e.abs() > 1e-6));
    assert!(energy_gap < 1e-12, "{energy_gap:e}");
    assert!(
        functions < 1e-12 && shapes < 1e-12,
        "{functions:e} {shapes:e}"
    );
}

/// HCl (bond 2.41 Bohr along `a1`) in a skew cell: one Cl 3s/3p and one H 1s per cell.
fn hydrogen_chloride_cell() -> Primitive {
    Primitive {
        lattice: Matrix3::new(7., 0.8, 0.4, 0., 6.5, 0.6, 0., 0., 7.5),
        shape: [20, 19, 22],
        atoms: vec![
            ("Cl", [0.1, 0.2, 0.15]),
            ("H", [0.1 + 2.41 / 7., 0.2, 0.15]),
        ],
    }
}

/// A spin-orbit setup and a setup with a moment build every point and say why.
#[test]
fn a_spin_orbit_or_a_magnetic_supercell_keeps_the_whole_mesh_and_says_why() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mesh = [3, 1, 1];
    let spinor = cells_of(&ctx, "lda-fr", true, &hydrogen_chloride_cell(), 1, [0.; 3]);
    let cells = PawSupercell::new(&ctx, &spinor, mesh).unwrap();
    println!(
        "HCl spin-orbit {mesh:?}: {} of {} points computed: {:?}",
        cells.pairing.computed_count(),
        cells.n_cells(),
        cells.pairing.reason()
    );
    assert_eq!(cells.pairing.computed_count(), 3);
    assert!(cells.pairing.reason().unwrap().contains("spin-orbit"));
    assert!(cells.spin_orbit.is_some());

    let mut magnetic = cells_of(&ctx, "lda-sr", false, &lithium_hydride_cell(), 1, [0.; 3]);
    let listed = mesh_points(mesh);
    let scalar = Pairing::for_setup(&ctx, &magnetic, mesh, &listed).unwrap();
    assert_eq!(scalar.computed_count(), 2);
    assert!(scalar.reason().is_none());
    declared_magnetic(&mut magnetic);
    let kept = Pairing::for_setup(&ctx, &magnetic, mesh, &listed).unwrap();
    println!(
        "LiH with a moment {mesh:?}: {} of 3 points computed: {:?}",
        kept.computed_count(),
        kept.reason()
    );
    assert_eq!(kept.computed_count(), 3);
    assert!(kept.reason().unwrap().contains("magnetic"));
}
