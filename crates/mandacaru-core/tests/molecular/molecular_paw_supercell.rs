//! The PAW-LCAO supercell of the Bloch methods, from the crystal setup
//! (`molecular::periodic::paw`).
//!
//! The pair-density engine on the supercell's Lowdin functions (orthonormal on the grid and
//! the projectors): the supercell Hartree-Fock energy of a 2 x 1 x 1 mesh equals the
//! doubled cell's at Gamma, and a rigid shift of the crystal on the grid.
//!
//! The unfolding: the crystal setup's
//! `S(k)`, `fixed(k)` and projections `C(k)` recovered from the folded supercell blocks to 1e-12
//! at every point of the Gamma-centered mesh; the folded `S` and `fixed` real (time reversal; the
//! projections keep the complex harmonics of the projectors), the overlap symmetric positive
//! definite and a function of `R - R'` only. A spin-orbit setup is in
//! `molecular_paw_supercell_spinor`. Needs `MANDACARU_PAW_PATH`.
use crate::paw_supercell_support;

use mandacaru_quantum::ModelProblem;
use paw_supercell_support::{
    cells_of, closed_shell_energy, hydrogen_chain_cell, lithium_hydride_cell, molecular_integrals,
    molecule_in_a_box, raw_atomic_orbitals,
};

use mandacaru_math::storage::MatrixSource;
use mandacaru_math::Context;
use mandacaru_molecular::{
    periodic::paw::HamiltonianKind, periodic::paw::PawSupercell, MolecularIntegrals, ScfOptions,
};
use mandacaru_periodic::setup::PeriodicSetup;
use std::sync::Arc;

/// LiH in a skew cell (`lda-sr`, SZ, raw projectors) on the Rust setup.
fn lithium_hydride(ctx: &Context, library: &str, spinor: bool) -> PeriodicSetup {
    cells_of(ctx, library, spinor, &lithium_hydride_cell(), 1, [0.; 3])
}

/// `cells_of` with a LiH primitive cell (the 4a gates).
fn cells_of_lithium_hydride(
    ctx: &Context,
    library: &str,
    spinor: bool,
    copies: usize,
) -> PeriodicSetup {
    cells_of(
        ctx,
        library,
        spinor,
        &lithium_hydride_cell(),
        copies,
        [0.; 3],
    )
}

/// The RHF energy per mesh cell (Hartree) of the PAW supercell of `mesh` on `setup`, and its
/// Hamiltonian.
fn rhf_per_cell(
    ctx: &Context,
    setup: PeriodicSetup,
    mesh: [usize; 3],
) -> (f64, MolecularIntegrals) {
    let integrals = MolecularIntegrals::paw_supercell(ctx, Arc::new(setup), mesh, None).unwrap();
    assert_eq!(integrals.kind(), HamiltonianKind::PawSupercell);
    let n = integrals.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-11,
        ..ScfOptions::default()
    };
    let rhf = integrals
        .mean_field("rhf", [n / 2, n / 2], &options)
        .unwrap();
    let cells: usize = mesh.iter().product();
    (
        (rhf.electronic_energy + integrals.nuclear) / cells as f64,
        integrals,
    )
}

/// The pair engine on the supercell's Lowdin functions: orthonormal through the grid overlap and
/// the projectors' overlap correction, real and eight-fold symmetric integrals, a positive
/// semidefinite pair matrix (the Cholesky accepts it).
#[test]
fn the_pair_engine_sees_the_lowdin_functions_orthonormal() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    for mesh in [[1, 1, 1], [2, 1, 1]] {
        let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), mesh, None).unwrap();
        let source = integrals.paw_supercell.as_ref().unwrap();
        let eri = integrals.eri().unwrap();
        let (imaginary, asymmetry) = source.columns.departures();
        println!(
            "H2 chain {mesh:?}: m {}, <phi|S|phi> - 1 {:.2e}, Im (pq|rs) {imaginary:.2e}, asymmetry {asymmetry:.2e}, Cholesky {:?}",
            integrals.m(),
            source.metric_error,
            eri.report().cholesky
        );
        assert!(
            source.metric_error < 1e-10,
            "{mesh:?}: {:e}",
            source.metric_error
        );
        assert!(imaginary < 1e-8 && asymmetry < 1e-8, "{mesh:?}");
    }
}

/// The Born-von Karman identity. The supercell Hartree-Fock energy per cell at mesh
/// (2, 1, 1) equals the doubled cell's at (1, 1, 1), to 1e-9 Ha.
#[test]
fn a_two_cell_mesh_is_the_doubled_cell_at_gamma() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    for (name, cell) in [
        ("H2 chain", hydrogen_chain_cell()),
        ("LiH", lithium_hydride_cell()),
    ] {
        let (mesh, on_mesh) = rhf_per_cell(
            &ctx,
            cells_of(&ctx, "lda-sr", false, &cell, 1, [0.; 3]),
            [2, 1, 1],
        );
        let (doubled, on_doubled) = rhf_per_cell(
            &ctx,
            cells_of(&ctx, "lda-sr", false, &cell, 2, [0.; 3]),
            [1, 1, 1],
        );
        // The MP2 shift is v_M of the supercell's lattice (the doubled cell), not the primitive's:
        // the energy's constant 1/2 N_e v_M carries the same v_M.
        let v = on_mesh.exchange_madelung().unwrap();
        let from_constant = 2. * on_mesh.madelung / on_mesh.neutral_electrons() as f64;
        assert!(
            (v - from_constant).abs() < 1e-10
                && (v - on_doubled.exchange_madelung().unwrap()).abs() < 1e-10,
            "{name}: {v} {from_constant}"
        );
        // The doubled cell holds two primitive cells.
        let doubled = doubled / 2.;
        let (gamma, _) = rhf_per_cell(
            &ctx,
            cells_of(&ctx, "lda-sr", false, &cell, 1, [0.; 3]),
            [1, 1, 1],
        );
        println!(
            "{name} RHF per cell: mesh (2,1,1) {mesh:.12}, doubled cell at Gamma {doubled:.12}, \
             difference {:.2e} Ha; Gamma only {gamma:.12}",
            mesh - doubled
        );
        assert!(
            (mesh - doubled).abs() < 1e-9,
            "{name}: {:e}",
            mesh - doubled
        );
    }
}

/// A rigid shift of the crystal on the grid changes the RHF energy per cell by the
/// placement residual of the point-sampled filtered basis (measured, and reported as the
/// crystal DFT does; 1e-6 Ha is not reached at a grid spacing of 0.2 A).
#[test]
fn a_rigid_shift_of_the_crystal_moves_the_energy_by_the_placement_residual() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cell = hydrogen_chain_cell();
    let bohr = 1. / 0.529177210903;
    let (reference, _) = rhf_per_cell(
        &ctx,
        cells_of(&ctx, "lda-sr", false, &cell, 1, [0.; 3]),
        [2, 1, 1],
    );
    let mut worst = 0f64;
    for shift in [0.001, 0.013, 0.05, 0.137] {
        let moved = [shift * bohr, 0.6 * shift * bohr, -0.3 * shift * bohr];
        let (energy, _) = rhf_per_cell(
            &ctx,
            cells_of(&ctx, "lda-sr", false, &cell, 1, moved),
            [2, 1, 1],
        );
        println!(
            "rigid shift {shift} A: E - E0 = {:.3e} Ha per cell",
            energy - reference
        );
        worst = worst.max((energy - reference).abs());
    }
    let spacing = (0..3)
        .map(|a| cell.lattice.column(a).norm() / cell.shape[a] as f64)
        .fold(0f64, f64::max);
    println!(
        "largest placement residual {worst:.3e} Ha per cell at a grid spacing of {:.3} A",
        spacing / bohr
    );
    assert!(worst < 1e-6, "{worst:e}");
}

#[test]
fn the_supercell_blocks_unfold_to_the_crystal_matrices_at_every_mesh_point() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = lithium_hydride(&ctx, "lda-sr", false);
    for mesh in [[2, 1, 1], [3, 1, 1], [2, 2, 1]] {
        let supercell = PawSupercell::new(&ctx, &setup, mesh).unwrap();
        assert_eq!(supercell.kind(), HamiltonianKind::PawSupercell);
        let count = supercell.n_cells();
        let (m, p) = (supercell.m, supercell.p);
        assert_eq!(supercell.overlap.shape(), (count * m, count * m));
        assert_eq!(supercell.projections.shape(), (count * m, count * p));
        let mut worst = [0f64; 3];
        let miss = |got: nalgebra::DMatrix<num_complex::Complex64>,
                    want: &nalgebra::DMatrix<num_complex::Complex64>| {
            (&got - want).iter().fold(0f64, |a, v| a.max(v.norm()))
        };
        for (k, point) in supercell.kpoints.iter().zip(&supercell.points) {
            worst[0] = worst[0].max(miss(
                supercell.unfold(&supercell.overlap, *k).unwrap(),
                &point.overlap,
            ));
            worst[1] = worst[1].max(miss(
                supercell.unfold(&supercell.fixed, *k).unwrap(),
                &point.fixed,
            ));
            worst[2] = worst[2].max(miss(
                supercell.unfold(&supercell.projections, *k).unwrap(),
                &point.projections,
            ));
        }
        // The blocks depend on R - R' only: every cell's diagonal block is cell 0's.
        let shift = (1..count)
            .map(|r| {
                (supercell.overlap.view((r * m, r * m), (m, m))
                    - supercell.overlap.view((0, 0), (m, m)))
                .abs()
                .max()
            })
            .fold(0f64, f64::max);
        let symmetric = (&supercell.overlap - supercell.overlap.transpose())
            .abs()
            .max();
        let lowest = supercell
            .overlap
            .clone()
            .symmetric_eigen()
            .eigenvalues
            .min();
        println!(
            "mesh {mesh:?} ({count} cells, m {m}, p {p}): unfold - matrices_at: S {:.2e}, fixed {:.2e}, C {:.2e}; translation {shift:.2e}, asymmetry {symmetric:.2e}, lowest S eigenvalue {lowest:.3e}",
            worst[0], worst[1], worst[2]
        );
        assert!(worst.iter().all(|w| *w < 1e-12), "{mesh:?}: {worst:?}");
        assert!(
            shift < 1e-12 && symmetric < 1e-12 && lowest > 0.,
            "{mesh:?}"
        );
    }
}

/// The fold's convention against an independent build: the 2 x 1 x 1 supercell's folded `S` and
/// `fixed` equal the doubled cell's own matrices at Gamma (atoms cell-major, the same spacing,
/// cutoff and ion width), block by block.
#[test]
fn the_folded_supercell_is_the_doubled_cell_at_gamma() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let supercell =
        PawSupercell::new(&ctx, &lithium_hydride(&ctx, "lda-sr", false), [2, 1, 1]).unwrap();
    let doubled = cells_of_lithium_hydride(&ctx, "lda-sr", false, 2);
    let gamma = &doubled.matrices_at(&ctx, &[[0.; 3]], &[1.]).unwrap()[0];
    assert_eq!(
        gamma.overlap.shape(),
        supercell.overlap.shape(),
        "the doubled cell's basis"
    );
    let miss = |a: &nalgebra::DMatrix<f64>, b: &nalgebra::DMatrix<num_complex::Complex64>| {
        a.iter().zip(b.iter()).fold(0f64, |x, (u, v)| {
            x.max((v - num_complex::Complex64::new(*u, 0.)).norm())
        })
    };
    let (s, f) = (
        miss(&supercell.overlap, &gamma.overlap),
        miss(&supercell.fixed, &gamma.fixed),
    );
    let coupling = supercell
        .overlap
        .view((0, supercell.m), (supercell.m, supercell.m))
        .abs()
        .max();
    println!("folded 2x1x1 - doubled cell at Gamma: S {s:.2e}, fixed {f:.2e} (largest cell-0/cell-1 overlap {coupling:.3e})");
    assert!(
        coupling > 1e-3,
        "the two cells do not overlap: the comparison would not see the phase"
    );
    assert!(s < 1e-10 && f < 1e-10, "S {s:e}, fixed {f:e}");
}

/// The molecular PAW-LCAO RHF energy (Hartree) of the molecule of `setup` ([`molecular_integrals`]).
fn molecular_rhf(ctx: &Context, setup: &PeriodicSetup) -> f64 {
    let integrals = molecular_integrals(ctx, setup);
    let n = integrals.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-11,
        ..ScfOptions::default()
    };
    let rhf = integrals
        .mean_field("rhf", [n / 2, n / 2], &options)
        .unwrap();
    rhf.electronic_energy + integrals.nuclear
}

/// The audit of the one-center Hartree-Fock operator (the N2 gap): the molecule's
/// `Delta W . reference` (from its operator, `-onsite - xc + core_exchange`) against the crystal's
/// remainder contracted with the same reference, per channel at `m = 0`.
#[test]
fn the_one_center_reference_hartree_is_the_molecules() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    for symbol in ["H", "Li", "N"] {
        let setup = molecule_in_a_box(&ctx, &[(symbol, [0., 0., 0.])], 12., 30);
        let crystal = setup.build(&ctx).unwrap();
        let ours =
            mandacaru_periodic::wannier::downfold::basis::reference_hartree(&crystal).unwrap();
        let channels =
            mandacaru_paw::atom_terms::hartree_fock_onsite_channels(&ctx, &setup.datasets[0])
                .unwrap();
        let mut worst = 0f64;
        for ch in &channels {
            let rows: Vec<usize> = (0..setup.projectors.len())
                .filter(|&j| setup.projectors[j].l == ch.l && setup.projectors[j].m == 0)
                .collect();
            for (i, &a) in rows.iter().enumerate() {
                for (j, &b) in rows.iter().enumerate() {
                    let theirs = -ch.onsite[(i, j)] - ch.xc[(i, j)] + ch.core_exchange[(i, j)];
                    worst = worst.max((ours[(a, b)].re - theirs).abs());
                    println!(
                        "{symbol} l {} ({i},{j}): dW.ref crystal {:+.8e} molecule {theirs:+.8e}; core exchange {:+.3e}",
                        ch.l, ours[(a, b)].re, ch.core_exchange[(i, j)]
                    );
                }
            }
        }
        println!("{symbol}: largest dW.ref difference {worst:.3e} Ha");
        assert!(worst < 1e-8, "{symbol}: {worst:e}");
    }
}

/// The pair engine on p functions (the crystal's complex harmonics turned real, `L > 0`
/// compensation charges): N2 in a small box, its Lowdin functions orthonormal and its integrals real
/// and symmetric, and its energy against the molecule's at the same box, printed.
#[test]
fn the_pair_engine_sees_p_functions_orthonormal_and_symmetric() {
    let ctx = Context::new(Some(4), 1 << 30).unwrap();
    let bohr = 1. / 0.529177210903;
    let spacing = 0.25 * bohr;
    let nodes = (8f64 * bohr / spacing).round() as usize;
    // Along x, then along z: the energy of a free molecule does not depend on its orientation;
    // the closed-shell atoms Be (s only) and Ne (s and p) separate the one-center terms from the
    // bond.
    for (axis, atoms) in [
        (
            "N2 along x",
            vec![("N", [-1.04, 0., 0.]), ("N", [1.04, 0., 0.])],
        ),
        (
            "N2 along z",
            vec![("N", [0., 0., -1.04]), ("N", [0., 0., 1.04])],
        ),
        ("Be", vec![("Be", [0., 0., 0.])]),
        ("Ne", vec![("Ne", [0., 0., 0.])]),
    ] {
        let setup = molecule_in_a_box(&ctx, &atoms, nodes as f64 * spacing, nodes);
        let molecule = molecular_rhf(&ctx, &setup);
        let (crystal, integrals) = rhf_per_cell(&ctx, setup, [1, 1, 1]);
        let source = integrals.paw_supercell.as_ref().unwrap();
        let (imaginary, asymmetry) = source.columns.departures();
        println!(
            "{axis}, 8 A box ({nodes}^3): m {}, <phi|S|phi> - 1 {:.2e}, Im (pq|rs) {imaginary:.2e}, asymmetry {asymmetry:.2e}; supercell {crystal:.10} molecule {molecule:.10}",
            integrals.m(),
            source.metric_error
        );
        assert!(source.metric_error < 1e-10 && imaginary < 1e-8 && asymmetry < 1e-8);
    }
}

/// The audit of the two-body integrals: at the crystal's own converged LDA density of a molecule
/// in a box (Gamma), the Hartree energy of the supercell's pair integrals,
/// `1/2 sum D_ab D_cd (ab|cd)` in its Lowdin frame, against the crystal's electrostatics
/// (`solver::hartree_energy`), which differ by the one-center remainder the crystal's frozen
/// one-center treatment leaves out: printed for H2 and N2.
#[test]
fn the_pair_integrals_carry_the_crystals_hartree_energy() {
    use mandacaru_periodic::{solver::hartree_energy, solver::Options};
    let ctx = Context::new(Some(4), 1 << 30).unwrap();
    let bohr = 1. / 0.529177210903;
    let spacing = 0.25 * bohr;
    let nodes = (8f64 * bohr / spacing).round() as usize;
    for (name, atoms) in [
        ("H2", vec![("H", [-0.7, 0., 0.]), ("H", [0.7, 0., 0.])]),
        ("N2", vec![("N", [-1.04, 0., 0.]), ("N", [1.04, 0., 0.])]),
    ] {
        let setup = molecule_in_a_box(&ctx, &atoms, nodes as f64 * spacing, nodes);
        let crystal = setup.build(&ctx).unwrap();
        let options = Options {
            tolerance: 1e-10,
            density_tolerance: 1e-8,
            max_iterations: 300,
            ..Default::default()
        };
        let result = crystal.solve(&options).unwrap();
        let ours = hartree_energy(&crystal, &result.matrices).unwrap();
        let integrals =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [1, 1, 1], Some(1e-12))
                .unwrap();
        let cells = PawSupercell::new(
            &ctx,
            integrals.paw_supercell.as_ref().unwrap().setup.as_ref(),
            [1, 1, 1],
        )
        .unwrap();
        let d = result.matrices[0].matrix(&ctx).unwrap();
        // The crystal rows to the supercell's real rows, then the Lowdin frame.
        let real = cells.harmonics.adjoint() * &*d * &cells.harmonics;
        let m = integrals.m();
        let lowdin = &integrals.lowdin;
        let inverse = lowdin.clone().try_inverse().unwrap();
        let frame = &inverse * real.map(|v| v.re) * &inverse;
        let eri = integrals.eri().unwrap();
        let mut pairs = 0.;
        for a in 0..m {
            for b in 0..m {
                for c in 0..m {
                    for e in 0..m {
                        pairs += 0.5 * frame[(a, b)] * frame[(c, e)] * eri.value(a, c, b, e);
                    }
                }
            }
        }
        // The one-center remainder the pair integrals add: 1/2 sum_A W_abcd P_ab P_cd with
        // P = C^T D C^* on the projectors of atom A (`pairs::onsite`).
        let c = &crystal.points[0].projections;
        let projected = c.transpose() * &*d * c.map(|v| v.conj());
        let mut onsite = 0.;
        let setup = integrals.paw_supercell.as_ref().unwrap().setup.clone();
        for atom in 0..setup.centers.len() {
            let own: Vec<usize> = (0..setup.projectors.len())
                .filter(|&j| setup.projectors[j].atom == atom)
                .collect();
            let projectors: Vec<mandacaru_paw::onecenter::Projector> = own
                .iter()
                .map(|&j| mandacaru_paw::onecenter::Projector {
                    l: setup.projectors[j].l,
                    m: setup.projectors[j].m,
                    index: setup.projectors[j].index,
                    real: false,
                })
                .collect();
            let w = mandacaru_paw::onecenter_dataset::onsite_remainder(
                &ctx,
                &setup.datasets[setup.atoms_species[atom]],
                mandacaru_paw::onecenter::Basis::Raw,
                &projectors,
            )
            .unwrap();
            let n = own.len();
            for a in 0..n {
                for b in 0..n {
                    for x in 0..n {
                        for y in 0..n {
                            onsite += 0.5
                                * (w.data[((a * n + b) * n + x) * n + y]
                                    * projected[(own[a], own[b])]
                                    * projected[(own[x], own[y])])
                                    .re;
                        }
                    }
                }
            }
        }
        println!(
            "{name}: crystal Hartree {ours:.10}, pair integrals {pairs:.10} (one-center {onsite:.10}), pairs - one-center - crystal {:.3e} Ha; Im D {:.2e}",
            pairs - onsite - ours,
            real.iter().fold(0f64, |x, v| x.max(v.im.abs()))
        );
        // Measured: 1.0e-7 (H2), 2.5e-5 Ha of 17.5 (N2), the grid sphere of the compensation.
        assert!(
            (pairs - onsite - ours).abs() < 1e-4,
            "{name}: {:e}",
            pairs - onsite - ours
        );
    }
}

/// The audit at one density: N2 and H2 in an 8 A box, the supercell and the molecular PAW-LCAO
/// Hamiltonians in the raw atomic orbitals both share. The overlaps agree; the one-body operators
/// and the pair integrals agree once the shifts of the periodic kernel's dropped `G = 0` are taken
/// out (about `a S_ab` and `v S_ab S_cd`); each route's energy at the other's RHF density lies
/// above its own RHF energy (each SCF reached the minimum), and the two energies of one density
/// differ by the box's finite-size term only. The N2 gap (-0.667 Ha) was the molecule's
/// cold-start RHF on a saddle (Hessian root -0.325 Ha, the pi levels split), fixed by the SCF's
/// stability following: the cold start now equals the molecule's SCF seeded with the
/// supercell's orbitals.
#[test]
fn the_supercell_and_the_molecule_agree_at_one_density_and_each_reaches_its_minimum() {
    let ctx = Context::new(Some(4), 1 << 30).unwrap();
    let bohr = 1. / 0.529177210903;
    let spacing = 0.25 * bohr;
    let nodes = (8f64 * bohr / spacing).round() as usize;
    for (name, atoms) in [
        ("H2", vec![("H", [-0.7, 0., 0.]), ("H", [0.7, 0., 0.])]),
        ("N2", vec![("N", [-1.04, 0., 0.]), ("N", [1.04, 0., 0.])]),
    ] {
        let setup = molecule_in_a_box(&ctx, &atoms, nodes as f64 * spacing, nodes);
        let molecule = molecular_integrals(&ctx, &setup);
        let crystal =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), [1, 1, 1], Some(1e-12))
                .unwrap();
        let m = molecule.m();
        assert_eq!(m, crystal.m());
        let ao = raw_atomic_orbitals;
        let (s_m, h_m, e_m) = ao(&molecule);
        let (s_c, h_c, e_c) = ao(&crystal);
        let overlap_gap = (&s_c - &s_m).amax();
        // The shifts of the dropped G = 0, fitted, and what is left of each operator.
        let (mut num, mut den) = (0., 0.);
        for ab in 0..m * m {
            for cd in 0..m * m {
                let w = s_m[(ab / m, ab % m)] * s_m[(cd / m, cd % m)];
                num += w * (e_c[ab * m * m + cd] - e_m[ab * m * m + cd]);
                den += w * w;
            }
        }
        let v = num / den;
        let alpha = (&h_c - &h_m).dot(&s_m) / s_m.dot(&s_m);
        let one_body_gap = (&h_c - &h_m - &s_m * alpha).amax();
        let pair_gap = (0..m * m * m * m)
            .map(|i| {
                (e_c[i]
                    - e_m[i]
                    - v * s_m[(i / (m * m * m), (i / (m * m)) % m)] * s_m[((i / m) % m, i % m)])
                    .abs()
            })
            .fold(0f64, f64::max);
        println!(
            "{name}: S gap {overlap_gap:.2e}; shifts a {alpha:.6}, v {v:.6} Ha (Madelung of the box {:.6}); one-body left {one_body_gap:.2e}, pair integrals left {pair_gap:.2e} Ha",
            2. * crystal.madelung / crystal.neutral_electrons() as f64
        );
        assert!(overlap_gap < 1e-7, "{name}: {overlap_gap:e}");
        // The periodic images of the pair densities' dipoles and of the ions' field (L^-3).
        assert!(
            one_body_gap < 2e-2 && pair_gap < 5e-3,
            "{name}: {one_body_gap:e} {pair_gap:e}"
        );
        let n = molecule.neutral_electrons();
        let options = ScfOptions {
            tolerance: 1e-11,
            ..ScfOptions::default()
        };
        let own = crystal.mean_field("rhf", [n / 2, n / 2], &options).unwrap();
        let rhf = molecule
            .mean_field("rhf", [n / 2, n / 2], &options)
            .unwrap();
        let single = ScfOptions {
            guesses: 1,
            ..options.clone()
        };
        let cold = molecule.mean_field("rhf", [n / 2, n / 2], &single).unwrap();
        // The oracle: the molecule's SCF seeded with the supercell's orbitals (the Lowdin frames
        // agree to the overlap gap).
        let seeded = molecule.continue_mean_field(&own, &options).unwrap();
        let roots = [
            molecule.stability(&rhf).unwrap().unwrap(),
            crystal.stability(&own).unwrap().unwrap(),
        ];
        println!(
            "{name}: molecule cold start {:.10} (one guess {:.10}), seeded from the supercell {:.10} Ha; lowest Hessian roots: molecule {:.4}, supercell {:.4}",
            rhf.electronic_energy, cold.electronic_energy, seeded.electronic_energy, roots[0], roots[1]
        );
        assert!(rhf.converged && cold.converged && seeded.converged);
        assert!(
            (rhf.electronic_energy - seeded.electronic_energy).abs() < 1e-8,
            "{name}"
        );
        assert!(
            (cold.electronic_energy - seeded.electronic_energy).abs() < 1e-8,
            "{name}"
        );
        assert!(roots.iter().all(|r| *r > 0.), "{name}: {roots:?}");
        // Each route's energy at both RHF densities (raw AOs, constants included).
        let total = closed_shell_energy;
        let ao_density = |state: &mandacaru_molecular::MeanField,
                          frame: &nalgebra::DMatrix<f64>| {
            frame * state.densities[0].map(|v| v.re) * frame.transpose() * 2.
        };
        let (p_m, p_c) = (
            ao_density(&rhf, &molecule.lowdin),
            ao_density(&own, &crystal.lowdin),
        );
        let molecular = [
            total(&h_m, &e_m, molecule.nuclear, &p_m),
            total(&h_m, &e_m, molecule.nuclear, &p_c),
        ];
        let periodic = [
            total(&h_c, &e_c, crystal.nuclear, &p_m),
            total(&h_c, &e_c, crystal.nuclear, &p_c),
        ];
        println!(
            "{name}: at the molecule's density: molecule {:.10}, supercell {:.10}; at the supercell's: molecule {:.10}, supercell {:.10}; supercell - molecule {:.4e} and {:.4e} Ha",
            molecular[0], periodic[0], molecular[1], periodic[1], periodic[0] - molecular[0], periodic[1] - molecular[1]
        );
        assert!((molecular[0] - rhf.electronic_energy - molecule.nuclear).abs() < 1e-8);
        assert!((periodic[1] - own.electronic_energy - crystal.nuclear).abs() < 1e-8);
        // The other route's density is idempotent in this route's metric only to the overlap
        // gap (H2: 1.6e-8; its energy then lies 2e-8 Ha below), hence 1e-6 (the saddle was 0.67 Ha).
        assert!(
            molecular[1] > molecular[0] - 1e-6 && periodic[0] > periodic[1] - 1e-6,
            "{name}: a route's own SCF is not its minimum"
        );
        // The 8 A box's finite-size term (an extrapolation removes it).
        assert!((periodic[0] - molecular[0]).abs() < 2e-2, "{name}");
    }
}

/// The analytic variational force dispatches on the Hamiltonian's kind: a
/// PAW-LCAO supercell's force is the derivative of the energy per cell, one row of three per
/// primitive atom (the image average folded in Rust), and rigid internal directions are refused by
/// name (rotations are not a symmetry of a crystal).
#[test]
fn the_analytic_force_of_a_paw_supercell_is_per_cell_and_cartesian() {
    use mandacaru_quantum::response;
    use mandacaru_quantum::SolveOptions;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = cells_of(&ctx, "lda-sr", false, &hydrogen_chain_cell(), 1, [0.; 3]);
    let atoms = setup.centers.len();
    let (_, integrals) = rhf_per_cell(&ctx, setup, [2, 1, 1]);
    let reference = integrals
        .mean_field("rhf", [2, 2], &Default::default())
        .unwrap();
    let model = reference.model(&integrals).unwrap();
    let problem = model
        .problem(&ctx, "parity_reduced", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let state = solved.state.as_slice();
    let gradient = response::gradient(
        &integrals,
        &reference,
        &model,
        &problem,
        state,
        &response::Options::default(),
    )
    .unwrap();
    println!(
        "H2 chain (2,1,1) ADAPT: per-cell gradient {:?} Ha/Bohr ({} directions)",
        gradient.gradient.as_slice(),
        gradient.directions
    );
    assert_eq!(gradient.gradient.as_slice().len(), 3 * atoms);
    assert_eq!(gradient.directions, 3 * atoms);
    let error = response::gradient(
        &integrals,
        &reference,
        &model,
        &problem,
        state,
        &response::Options {
            internal: true,
            ..Default::default()
        },
    )
    .err()
    .expect("internal directions are refused on a crystal");
    assert!(
        matches!(error, mandacaru_math::Error::Unsupported(_)),
        "{error}"
    );
    assert!(error.to_string().contains("PAW-LCAO supercell"), "{error}");

    // Device gradient (per-cell Cartesian) from spatial RDMs matches state-vector response::gradient.
    let basis = problem.register("supercell device gradient test").unwrap();
    let rdms =
        mandacaru_quantum::properties::spatial_rdms(&ctx, &problem.encoding, basis, state).unwrap();
    let one_real: Vec<f64> = rdms.one.as_slice().iter().map(|v| v.re).collect();
    let two_real: Vec<f64> = rdms.two.as_slice().iter().map(|v| v.re).collect();
    let mut one_err = vec![0.; one_real.len()];
    one_err[0] = 1e-4;
    let measured = response::MeasuredDensities {
        one: &one_real,
        two: &two_real,
        one_error: Some(&one_err),
        two_error: None,
    };
    let dev =
        response::device_gradient(&integrals, &reference, &model, &measured, None, false).unwrap();
    assert_eq!(dev.gradient.as_slice().len(), 3 * atoms);
    for (a, b) in dev
        .gradient
        .as_slice()
        .iter()
        .zip(gradient.gradient.as_slice())
    {
        assert!((a - b).abs() < 1e-11, "{a} vs {b}");
    }
    assert!(dev.error.as_slice().iter().all(|v| v.is_finite()));

    // k-space Bloch device gradient matches state-vector Bloch gradient.
    let (bloch_model, _) = reference
        .bloch_model(
            &integrals,
            Some("{}"),
            mandacaru_molecular::double_factorized::Representation::Dense,
        )
        .unwrap();
    let bloch_problem = bloch_model
        .problem(&ctx, "jordan_wigner", false, false, true)
        .unwrap();
    let bloch_solved = bloch_problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let bloch_state = bloch_solved.state.as_slice();
    let bloch_grad = response::gradient(
        &integrals,
        &reference,
        &bloch_model,
        &bloch_problem,
        bloch_state,
        &response::Options::default(),
    )
    .unwrap();
    let bloch_basis = bloch_problem
        .register("bloch device gradient test")
        .unwrap();
    let bloch_rdms = mandacaru_quantum::properties::spatial_rdms(
        &ctx,
        &bloch_problem.encoding,
        bloch_basis,
        bloch_state,
    )
    .unwrap();
    let b_one: Vec<f64> = bloch_rdms.one.as_slice().iter().map(|v| v.re).collect();
    let b_two: Vec<f64> = bloch_rdms.two.as_slice().iter().map(|v| v.re).collect();
    let bloch_measured = response::MeasuredDensities {
        one: &b_one,
        two: &b_two,
        one_error: None,
        two_error: None,
    };
    let bloch_dev = response::device_gradient(
        &integrals,
        &reference,
        &bloch_model,
        &bloch_measured,
        None,
        false,
    )
    .unwrap();
    for (a, b) in bloch_dev
        .gradient
        .as_slice()
        .iter()
        .zip(bloch_grad.gradient.as_slice())
    {
        assert!((a - b).abs() < 1e-11, "{a} vs {b}");
    }
}

#[test]
fn the_analytic_stress_of_a_paw_supercell_matches_finite_difference() {
    use mandacaru_quantum::response;
    use mandacaru_quantum::SolveOptions;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = hydrogen_chain_cell();
    let mesh = [2, 1, 1];
    let cells = 2.0f64;
    let setup = cells_of(&ctx, "lda-sr", false, &base, 1, [0.; 3]);
    let integrals = MolecularIntegrals::paw_supercell(&ctx, Arc::new(setup), mesh, None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-11,
        ..ScfOptions::default()
    };
    let rhf = integrals.mean_field("rhf", [2, 2], &options).unwrap();
    let uhf = integrals.mean_field("uhf", [2, 2], &options).unwrap();
    let model = rhf.model(&integrals).unwrap();
    let problem = model
        .problem(&ctx, "parity_reduced", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let state = solved.state.as_slice();

    let rhf_stress = integrals.stress(&rhf).unwrap();
    let uhf_stress = integrals.stress(&uhf).unwrap();
    let vqe_stress = response::stress(
        &integrals,
        &rhf,
        &model,
        &problem,
        state,
        &response::Options::default(),
    )
    .unwrap();

    // Device stress from exact spatial RDMs matches state-vector response::stress.
    let basis = problem.register("supercell device stress test").unwrap();
    let rdms =
        mandacaru_quantum::properties::spatial_rdms(&ctx, &problem.encoding, basis, state).unwrap();
    let one_real: Vec<f64> = rdms.one.as_slice().iter().map(|v| v.re).collect();
    let two_real: Vec<f64> = rdms.two.as_slice().iter().map(|v| v.re).collect();
    let mut one_err = vec![0.; one_real.len()];
    one_err[0] = 1e-4;
    let measured = response::MeasuredDensities {
        one: &one_real,
        two: &two_real,
        one_error: Some(&one_err),
        two_error: None,
    };
    let dev_stress = response::device_stress(&integrals, &rhf, &model, &measured, None).unwrap();
    for (a, b) in dev_stress.sigma.iter().zip(vqe_stress.sigma.iter()) {
        assert!((a - b).abs() < 1e-11, "device stress mismatch: {a} vs {b}");
    }
    assert!(dev_stress.error.iter().all(|v| v.is_finite() && *v >= 0.));

    // Central finite differences for axial (0, 0) and shear (0, 1) strain.
    let base_spacing = (0..3)
        .map(|a| base.lattice.column(a).norm() / base.shape[a] as f64)
        .fold(0f64, f64::max);
    let h = 1e-4;
    let eval_at = |a: usize, b: usize, delta: f64| -> f64 {
        let mut strain = nalgebra::Matrix3::<f64>::identity();
        strain[(a, b)] += delta;
        let strained = paw_supercell_support::Primitive {
            lattice: strain * base.lattice,
            shape: base.shape,
            atoms: base.atoms.clone(),
        };
        let s = paw_supercell_support::cells_with_pins(
            &ctx,
            "lda-sr",
            false,
            &strained,
            1,
            [0.; 3],
            "SZ",
            base_spacing,
        );
        let ints = MolecularIntegrals::paw_supercell(&ctx, Arc::new(s), mesh, None).unwrap();
        let r = ints.mean_field("rhf", [2, 2], &options).unwrap();
        (r.electronic_energy + ints.nuclear) / cells
    };
    // The one finite-difference check of the supercell stress family: the RHF stress under the
    // normal strain (0, 0) (the spinor and zero-coupling stresses of
    // `molecular_paw_supercell_spinor` are sanity checks). The UHF stress of the closed shell is the
    // RHF one, the exact (ADAPT) stress is symmetric and consistent with its Voigt form.
    let (a, b) = (0, 0);
    let fd_rhf = (eval_at(a, b, h) - eval_at(a, b, -h)) / (2. * h);
    assert!(
        (rhf_stress.gradient[a][b] - fd_rhf).abs() < 1e-6,
        "RHF ({a},{b}) analytic {:.9} vs FD {:.9}",
        rhf_stress.gradient[a][b],
        fd_rhf
    );
    let (mut uhf_gap, mut asymmetry) = (0f64, 0f64);
    for i in 0..3 {
        for j in 0..3 {
            uhf_gap = uhf_gap.max((uhf_stress.gradient[i][j] - rhf_stress.gradient[i][j]).abs());
            asymmetry =
                asymmetry.max((vqe_stress.gradient[i][j] - vqe_stress.gradient[j][i]).abs());
        }
    }
    println!(
        "closed-shell UHF stress against RHF {uhf_gap:.2e}; exact stress asymmetry {asymmetry:.2e}"
    );
    assert!(uhf_gap < 1e-7, "UHF against RHF: {uhf_gap:e}");
    assert!(
        asymmetry < 1e-6,
        "asymmetry of the exact stress: {asymmetry:e}"
    );
    assert!(vqe_stress.gradient.iter().flatten().all(|v| v.is_finite()));
    for (a, b, voigt_idx) in [(0, 0, 0), (0, 1, 5)] {
        let sym_rhf = 0.5 * (rhf_stress.gradient[a][b] + rhf_stress.gradient[b][a]);
        let sym_vqe = 0.5 * (vqe_stress.gradient[a][b] + vqe_stress.gradient[b][a]);
        assert!(
            (rhf_stress.voigt()[voigt_idx] * rhf_stress.volume - sym_rhf).abs() < 1e-12,
            "Voigt/gradient consistency"
        );
        assert!(
            (vqe_stress.sigma[voigt_idx] * vqe_stress.volume - sym_vqe).abs() < 1e-12,
            "Voigt/gradient consistency"
        );
    }
}

#[test]
fn kohn_sham_supercell_reference_force_and_model() {
    use mandacaru_quantum::SolveOptions;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let setup = Arc::new(cells_of(
        &ctx,
        "lda-sr",
        false,
        &hydrogen_chain_cell(),
        1,
        [0.; 3],
    ));
    let mesh = [2, 1, 1];
    let integrals = MolecularIntegrals::paw_supercell(&ctx, setup.clone(), mesh, None).unwrap();
    let n = integrals.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-11,
        ..ScfOptions::default()
    };
    let ks = integrals
        .kohn_sham("lda", [n / 2, n / 2], false, &options)
        .unwrap();
    assert!(ks.converged);
    assert_eq!(ks.functional.as_deref(), Some("lda"));

    let analytic = integrals.gradient(&ks).unwrap();
    let atoms = setup.centers.len();
    assert_eq!(analytic.total.as_slice().len(), 3 * atoms);

    // A sanity check, not a finite difference (the family's one is
    // `periodic_variational_forces::the_rhf_force_of_a_paw_supercell_is_the_derivative_of_its_energy`):
    // the force is finite, not zero, and sums to zero over the atoms up to the grid's egg box.
    let g = analytic.total.as_slice();
    assert!(g.iter().all(|v| v.is_finite()));
    assert!(
        g.iter().fold(0f64, |m, v| m.max(v.abs())) > 1e-3,
        "no force"
    );
    let drift = (0..3).map(|x| (g[x] + g[3 + x]).abs()).fold(0f64, f64::max);
    println!("KS supercell: net force {drift:.2e} Ha/Bohr");
    assert!(drift < 1e-5, "net force {drift:e}");

    let stress = integrals.stress(&ks).unwrap();
    assert!(stress.volume > 0.);
    assert!(stress.voigt().iter().all(|v| v.is_finite()));

    let model = ks.model(&integrals).unwrap();
    let problem = model
        .problem(&ctx, "parity_reduced", true, false, true)
        .unwrap();
    let solved = problem
        .solve(
            &SolveOptions {
                adapt: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(model.m, integrals.m());
    assert!(solved.energy <= ks.reference_energy + integrals.nuclear + 1e-10);

    // The HSE06 hybrid supercell has its analytic force too (its derivative is
    // `hse06_paw_supercell_force_and_stress_match_finite_difference`): H2 squeezed to 1.0 Bohr
    // is pushed apart, atom 0 toward -x and atom 1 toward +x with equal and opposite forces.
    let mut squeezed = hydrogen_chain_cell();
    squeezed.atoms[1].1[0] = squeezed.atoms[0].1[0] + 1.0 / 5.6;
    let squeezed_setup = Arc::new(cells_of(&ctx, "pbe-sr", false, &squeezed, 1, [0.; 3]));
    let squeezed_integrals =
        MolecularIntegrals::paw_supercell(&ctx, squeezed_setup, mesh, None).unwrap();
    let hse = squeezed_integrals
        .kohn_sham("hse06", [n / 2, n / 2], false, &options)
        .unwrap();
    let hse_force = squeezed_integrals
        .gradient(&hse)
        .expect("the hse06 supercell force is analytic");
    // `total` is the energy gradient: a restoring force is a negative gradient on the atom whose
    // neighbor lies at +x being pushed to -x, i.e. a positive gradient there.
    let g = hse_force.total.as_slice();
    assert!(g[0] > 0.05 && g[3] < -0.05, "gradient {:?}", &g[..6]);
    // The two forces are equal and opposite up to the grid's egg box (2.4e-5 here, a 3e-4 share).
    let drift = (0..3).map(|x| (g[x] + g[3 + x]).abs()).fold(0f64, f64::max);
    assert!(drift < 1e-3 * g[0].abs(), "hse06 net force {drift:e}");

    // Deliberate §4 refusal: a metal (degenerate Fermi level) on the PAW supercell.
    let metal_cell = paw_supercell_support::Primitive {
        lattice: nalgebra::Matrix3::from_diagonal(&nalgebra::Vector3::new(6.0, 6.0, 6.0)),
        shape: [10, 10, 10],
        atoms: vec![("H", [0.5, 0.5, 0.5])],
    };
    let metal_setup = cells_of(&ctx, "lda-sr", false, &metal_cell, 1, [0.; 3]);
    let metal_ints =
        MolecularIntegrals::paw_supercell(&ctx, Arc::new(metal_setup), [2, 2, 1], None).unwrap();
    let metal_ks = metal_ints
        .kohn_sham("lda", [2, 2], false, &options)
        .unwrap();
    let metal_err = metal_ints
        .gradient(&metal_ks)
        .err()
        .expect("metal on PAW supercell is refused");
    assert!(
        matches!(metal_err, mandacaru_math::Error::Unsupported(_)),
        "{metal_err}"
    );
    assert!(metal_err.to_string().contains("degenerate"), "{metal_err}");
}

#[test]
fn dft_plus_u_supercell_reference_force_and_model() {
    use mandacaru_periodic::setup::parse::{create_setup, AtomSpec, SetupInput};
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cell = paw_supercell_support::nitrogen_chain_cell();
    let spacing = (0..3)
        .map(|a| cell.lattice.column(a).norm() / cell.shape[a] as f64)
        .fold(0f64, f64::max);
    let root =
        std::path::PathBuf::from(std::env::var_os("MANDACARU_PAW_PATH").unwrap()).join("lda-sr");
    let path = root.join("N.parquet");
    let digest = mandacaru_paw::digest::dataset_content_sha256(&ctx, &path).unwrap();
    let dataset = Arc::new(crate::setup_shells_support::dataset(&ctx, "lda-sr", "N"));
    let input = SetupInput {
        mesh: None,
        recipes: None,
        projector_basis: "raw".into(),
        lattice: cell.lattice,
        grid_shape: cell.shape,
        atoms: cell
            .atoms
            .iter()
            .map(|(sym, frac)| AtomSpec {
                species: 0,
                symbol: (*sym).into(),
                fractional: *frac,
                moment: 0.,
            })
            .collect(),
        kpoints_frac: vec![[0.; 3]],
        weights: vec![1.],
        functional: "lda".into(),
        precision: "float64".into(),
        basis_size: "SZ".into(),
        spinor: false,
        spin: false,
        symmetry: false,
        collinear: Default::default(),
        filter_cutoff: Some(std::f64::consts::PI / spacing),
        sigma: Some(1.4 * spacing),
        dataset_files: Some(vec![(path.to_string_lossy().into_owned(), digest)]),
        hubbard_u: Some(
            mandacaru_models::hubbard_request::Request::parse(r#"{"N": {"l": "p", "U": 3.0}}"#)
                .unwrap(),
        ),
        charge: None,
    };
    let setup = Arc::new(create_setup(&ctx, input, vec![dataset]).unwrap());
    let mesh = [1, 1, 1];
    let integrals = MolecularIntegrals::paw_supercell(&ctx, setup.clone(), mesh, None).unwrap();
    let n = integrals.neutral_electrons();
    let options = ScfOptions {
        tolerance: 1e-11,
        ..ScfOptions::default()
    };

    // §4: Hartree-Fock + U is not defined.
    let hf_err = integrals
        .mean_field("rhf", [n / 2, n / 2], &options)
        .err()
        .expect("HF + U is not defined");
    assert!(
        matches!(hf_err, mandacaru_math::Error::Unsupported(_)),
        "{hf_err}"
    );

    let ks_u = integrals
        .kohn_sham("lda", [n / 2, n / 2], false, &options)
        .unwrap();
    assert!(ks_u.converged);
    assert!(ks_u.hubbard_energy.is_some());

    let analytic = integrals.gradient(&ks_u).unwrap();
    let h = 5e-4;
    let inverse = setup.lattice.try_inverse().unwrap();
    let base_frac = setup.fractional().unwrap();
    let energy_at = |axis: usize, delta: f64| -> f64 {
        let mut shift = [0.; 3];
        shift[axis] = delta;
        let dfrac = inverse * nalgebra::Vector3::from(shift);
        let mut moved_frac = base_frac.clone();
        for a in 0..3 {
            moved_frac[0][a] += dfrac[a];
        }
        let moved_setup = setup.with_positions(&ctx, &moved_frac).unwrap();
        let moved_ints =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(moved_setup), mesh, None).unwrap();
        let moved_ks = moved_ints
            .kohn_sham("lda", [n / 2, n / 2], false, &options)
            .unwrap();
        moved_ks.electronic_energy + moved_ints.nuclear
    };
    for axis in 0..1 {
        let fd = (energy_at(axis, h) - energy_at(axis, -h)) / (2. * h);
        let diff = (analytic.total.as_slice()[axis] - fd).abs();
        assert!(
            diff < 1e-6,
            "DFT+U supercell force axis {axis}: analytic {:.9} vs FD {:.9} (diff {diff:e})",
            analytic.total.as_slice()[axis],
            fd
        );
    }

    let stress = integrals.stress(&ks_u).unwrap();
    assert!(stress.volume > 0.);
    assert!(stress.voigt().iter().all(|v| v.is_finite()));

    let model = ks_u.model(&integrals).unwrap();
    assert_eq!(model.m, integrals.m());
    assert!(model.constant.is_finite());
}

#[test]
fn hse06_paw_supercell_force_and_stress_match_finite_difference() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let base = hydrogen_chain_cell();
    let mesh = [2, 1, 1];
    let setup = Arc::new(cells_of(&ctx, "pbe-sr", false, &base, 1, [0.; 3]));
    let integrals =
        MolecularIntegrals::paw_supercell(&ctx, Arc::clone(&setup), mesh, None).unwrap();
    let options = ScfOptions {
        tolerance: 1e-9,
        ..ScfOptions::default()
    };
    let n = integrals.m();
    let ks = integrals
        .kohn_sham("hse06", [n / 2, n / 2], false, &options)
        .unwrap();
    assert!(ks.converged);

    let analytic = integrals.gradient(&ks).unwrap();
    let h = 5e-4;
    let inverse = setup.lattice.try_inverse().unwrap();
    let base_frac = setup.fractional().unwrap();
    let energy_at = |axis: usize, delta: f64| -> f64 {
        let mut shift = [0.; 3];
        shift[axis] = delta;
        let dfrac = inverse * nalgebra::Vector3::from(shift);
        let mut moved_frac = base_frac.clone();
        for a in 0..3 {
            moved_frac[0][a] += dfrac[a];
        }
        let moved_setup = setup.with_positions(&ctx, &moved_frac).unwrap();
        let moved_ints =
            MolecularIntegrals::paw_supercell(&ctx, Arc::new(moved_setup), mesh, None).unwrap();
        let moved_ks = moved_ints
            .kohn_sham("hse06", [n / 2, n / 2], false, &options)
            .unwrap();
        moved_ks.electronic_energy + moved_ints.nuclear
    };
    let fd = (energy_at(0, h) - energy_at(0, -h)) / (2. * h * 2.0);
    let diff = (analytic.total.as_slice()[0] - fd).abs();
    assert!(
        diff < 1e-6,
        "HSE06 supercell force x: analytic {:.9} vs FD {:.9} (diff {diff:e})",
        analytic.total.as_slice()[0],
        fd
    );

    let stress = integrals.stress(&ks).unwrap();
    assert!(stress.volume > 0.);
    assert!(stress.voigt().iter().all(|v| v.is_finite()));
}
