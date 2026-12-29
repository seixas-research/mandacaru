//! Analytic PAW-LCAO forces against independently converged total energies.
//!
//! The PAW input is a synthetic hydrogen-like dataset built from smooth analytic
//! radial tables, so the test needs no dataset files (the real datasets are in
//! `paw_forces_dataset`; the per-term gates are in `paw_forces_terms`). The
//! reference is the derivative of reconverged total energies on the same fixed
//! grid, and the retired finite-difference expression (fixed orthonormal-frame
//! densities, Richardson steps) kept as a test oracle.
use crate::paw_forces_support;

use mandacaru_math::{storage::Precision, Context, Geometry, LengthUnit};
use mandacaru_molecular::point_group::PointGroup;
use mandacaru_molecular::{MeanField, MolecularIntegrals};
use nalgebra::Vector3;
use paw_forces_support::synthetic::{
    displaced, integrals, integrals_float32, options, solve, Method, H2,
};

const HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM: f64 = 27.211386245988 / 0.529177210903;

/// A bent H3 doublet with a mirror plane between its two end atoms: the unrestricted
/// Hartree-Fock gradients of the ends are mirror images, and each stretched end is pulled back
/// toward the middle atom. Across the plane the forces need not sum to zero: the unfiltered,
/// cusped synthetic functions give this grid a large egg box along `y`.
#[test]
fn the_uhf_forces_of_a_stretched_doublet_are_mirror_images_and_restoring() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let positions = [[-2.2, 0., 0.], [0., 0.6, 0.], [2.2, 0., 0.]];
        let base = integrals(&ctx, &positions, "pbe");
        let state = solve(&base, Method::Hf("uhf"), [2, 1]);
        let gradient = base.gradient(&state).unwrap();
        let g = gradient.total.as_slice();
        // x -> -x swaps atoms 0 and 2.
        assert!((g[0] + g[6]).abs() < 1e-7 && (g[1] - g[7]).abs() < 1e-7);
        assert!(g[3].abs() < 1e-7, "{:e}", g[3]);
        // The energy rises when an end atom moves further out.
        assert!(g[6] > 1e-3 && g[0] < -1e-3);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_net_force_is_the_egg_box_ripple_the_fixed_grid_energy_has_under_a_rigid_translation() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        // Off the grid nodes, so the grid is not mirror symmetric: the sum of the
        // forces is not zero, it is the slope of the energy of the whole molecule
        // moved rigidly across the fixed grid (the egg-box ripple of this coarse
        // grid), and that slope is what the sum must reproduce.
        let positions = [[0.13, 0., 0.], [1.7, 0.21, 0.3], [0.4, 1.6, -0.5]];
        let bent = integrals(&ctx, &positions, "pbe");
        let state = solve(&bent, Method::Ks("pbe"), [2, 1]);
        let g = bent.gradient(&state).unwrap();
        let total = g.total.as_slice();
        let net: Vec<f64> = (0..3)
            .map(|a| (0..3).map(|i| total[3 * i + a]).sum())
            .collect();
        let largest = total.iter().fold(0f64, |a, v| a.max(v.abs()));
        let shifted = |t: f64| {
            let moved: Vec<[f64; 3]> = positions.iter().map(|p| [p[0] + t, p[1], p[2]]).collect();
            let geometry = Geometry::new(
                bent.geometry.numbers().to_vec(),
                moved,
                *bent.geometry.cell(),
                bent.geometry.pbc(),
                LengthUnit::Bohr,
            )
            .unwrap();
            let x = bent.at_geometry(geometry).unwrap();
            solve(&x, Method::Ks("pbe"), [2, 1]).free_energy() + x.nuclear
        };
        let h = 1e-3;
        let coarse = (shifted(h) - shifted(-h)) / (2. * h);
        let fine = (shifted(0.5 * h) - shifted(-0.5 * h)) / h;
        let ripple = (4. * fine - coarse) / 3.;
        let ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
        println!(
            "egg-box ripple along x: net force {:.4e} Ha/Bohr, dE/dt {ripple:.4e} (largest force component {:.3e}), net y {:.3e}, net z {:.3e}  [eV/A: {:.4}]",
            net[0], largest, net[1], net[2], net[0] * ev
        );
        assert!((net[0] - ripple).abs() < 1e-7, "{:.3e}", net[0] - ripple);
    }
    assert_eq!(ctx.memory_used(), 0);
}
/// H2 at `z = +-1`: the grid is centered on the centroid with a node there and one every
/// `grid_spacing` (0.5 Bohr), so both atoms sit exactly on grid nodes.
const ON_NODES: [[f64; 3]; 2] = [[0., 0., -1.], [0., 0., 1.]];

/// On its own center a p function is the smooth linear `g(0) r Y_1m`, so its gradient there is
/// the same from every side; the cusp of an s function has no gradient on the center, and the
/// convention is the mean of its two sides (zero), which is what a central difference of the
/// energy in the atom's position yields.
#[test]
fn the_gradient_of_a_p_function_on_its_own_center_is_the_limit_from_every_side() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &ON_NODES, "lda");
        for orbital in &base.basis.orbitals {
            let on = orbital.gradient(orbital.center);
            if orbital.l == 0 {
                assert!(
                    on.iter().all(|v| *v == 0.),
                    "the cusp of an s function: {on:?}"
                );
                continue;
            }
            assert!(
                on.iter().any(|v| v.abs() > 0.1),
                "a p function's slope: {on:?}"
            );
            for axis in 0..3 {
                for sign in [1., -1.] {
                    let mut point = orbital.center;
                    point[axis] += sign * 1e-7;
                    let off = orbital.gradient(point);
                    for k in 0..3 {
                        assert!(
                            (on[k] - off[k]).abs() < 1e-5,
                            "l {} m {} from {sign} on axis {axis}: {on:?} against {off:?}",
                            orbital.l,
                            orbital.m
                        );
                    }
                }
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
/// The energy has a kink in the position of an atom on a grid node (the s cusp), and the central
/// difference of independently converged energies is its smooth part; the analytic force of such
/// an atom must be that limit, not the force of one side (linear H4 at `z = +-0.8, +-2.5`, with
/// the outer atoms on nodes, once missed the breathing derivative by 0.13 Ha/Bohr, 3.3 eV/A per
/// atom). The energy there also has a `delta |delta|` part (the `z r` term of a p function), so a
/// central difference carries an error linear in the step (4e-3 eV/A at `h = 1e-3` here, which
/// the usual Richardson combination of two steps does not remove): the reference is the linear
/// extrapolation `2 c(h/2) - c(h)`, which does.
#[test]
fn the_force_of_an_atom_on_a_grid_node_is_the_derivative_of_the_smooth_energy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &ON_NODES, "lda");
        let state = solve(&base, Method::Hf("rhf"), [1, 1]);
        let gradient = base.gradient(&state).unwrap();
        let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
        let mut worst = 0f64;
        for (atom, axis) in [(0, 2), (1, 2), (0, 0)] {
            let central = |h: f64| {
                let energy = |delta: f64| {
                    let moved = displaced(&base, atom, axis, delta);
                    solve(&moved, Method::Hf("rhf"), [1, 1]).free_energy() + moved.nuclear
                };
                (energy(h) - energy(-h)) / (2. * h)
            };
            let reference = 2. * central(5e-4) - central(1e-3);
            let analytic = gradient.total.as_slice()[3 * atom + axis];
            println!(
                "atom {atom} axis {axis}: analytic {analytic:.10e}, smooth energy {reference:.10e}"
            );
            worst = worst.max((analytic - reference).abs() * to_ev);
        }
        println!("on grid nodes: max |F - F_smooth| = {worst:.3e} eV/A");
        assert!(worst < 1e-4, "{worst:.3e} eV/A");
    }
    assert_eq!(ctx.memory_used(), 0);
}
#[test]
fn bond_force_does_not_depend_on_the_cartesian_axis_of_the_bond() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        // The angular quadratures of the PAW spheres are not cubic-symmetric,
        // so a rotated molecule differs from the original by the (tiny)
        // quadrature error of the energy itself. The force must inherit
        // exactly that error, and no more: the axis bookkeeping is right when
        // the force difference stays at the size of the energy difference
        // scaled by the bond length, not at the size of the force.
        let along_z = integrals(&ctx, &H2, "pbe");
        let along_x = integrals(&ctx, &[[-0.8, 0., 0.], [0.8, 0., 0.]], "pbe");
        let z_state = solve(&along_z, Method::Ks("pbe"), [1, 1]);
        let x_state = solve(&along_x, Method::Ks("pbe"), [1, 1]);
        let z = along_z.gradient(&z_state).unwrap();
        let x = along_x.gradient(&x_state).unwrap();
        let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
        let force = (z.total.as_slice()[5] - x.total.as_slice()[3]).abs() * to_ev;
        let energy = (z_state.electronic_energy - x_state.electronic_energy).abs();
        println!("axis-permuted bond force difference: {force:.3e} eV/A, energy difference {energy:.3e} Ha");
        assert!(force < 1e-4 && energy < 1e-5);
        let (z, x) = (z.total.as_slice(), x.total.as_slice());
        let transverse = [z[0], z[1], z[3], z[4], x[1], x[2], x[4], x[5]]
            .iter()
            .fold(0f64, |a, v| a.max(v.abs()))
            * to_ev;
        assert!(transverse < 1e-6, "{transverse:.3e}");
    }
    assert_eq!(ctx.memory_used(), 0);
}
fn refusal(base: &MolecularIntegrals, state: &MeanField) -> String {
    base.gradient(state).err().unwrap().to_string()
}
#[test]
fn unsupported_states_raise_instead_of_returning_forces() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "lda");
        // GHF has analytic forces: its gate is `molecular_spinor_hartree_fock_force.rs`.
        let mut state = solve(&base, Method::Hf("rhf"), [1, 1]);
        state.converged = false;
        assert!(refusal(&base, &state).contains("converged"));
        // rVV10 is differentiated (`paw_forces_dataset.rs`): no refusal to test here.
        // A PBE state relabeled as the screened hybrid is not the stationary
        // state of the hybrid operator: no gradient is returned for it.
        let mut relabeled = solve(&base, Method::Ks("pbe"), [1, 1]);
        relabeled.functional = Some("hse06".into());
        assert!(refusal(&base, &relabeled).contains("not computed with them"));
        // A state from other integrals is not stationary on these ones.
        let other = integrals(&ctx, &[[0., 0., -1.2], [0., 0., 1.2]], "lda");
        let foreign = solve(&other, Method::Hf("rhf"), [1, 1]);
        assert!(refusal(&base, &foreign).contains("not computed with them"));
    }
    assert_eq!(ctx.memory_used(), 0);
}
#[test]
fn a_float32_state_has_an_analytic_force_at_its_own_floor() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let reference = integrals(&ctx, &H2, "pbe");
        let float32 = integrals_float32(&ctx, &H2, "pbe", 1);
        let g64 = reference
            .gradient(&solve(&reference, Method::Ks("pbe"), [1, 1]))
            .unwrap();
        let state32 = {
            let mut o = options();
            o.tolerance = 1e-6;
            float32.kohn_sham("pbe", [1, 1], false, &o).unwrap()
        };
        assert!(state32.converged);
        let g32 = float32.gradient(&state32).unwrap();
        let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
        let worst = g64
            .total
            .as_slice()
            .iter()
            .zip(g32.total.as_slice())
            .fold(0f64, |a, (x, y)| a.max((x - f64::from(*y)).abs()))
            * to_ev;
        println!(
            "float32 against float64 force: {worst:.3e} eV/A, float32 stationarity {:.2e}",
            g32.stationarity.unwrap()
        );
        // Measured 5.0e-6 eV/A with a float32 stationarity of 1.0e-7; the gate is 100 times the force.
        assert!(worst < 5e-4, "{worst:.3e} eV/A");
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_analytic_gradient_is_bitwise_the_same_on_every_thread_count() {
    // The grid terms are summed per orbital and applied in orbital order, whatever the number of
    // workers the orbitals are spread over (a partial per worker rounded differently).
    let mut reference: Option<Vec<f64>> = None;
    for threads in [1, 2, 3, 4] {
        let ctx = Context::new(Some(threads), 512 << 20).unwrap();
        let gradient = {
            let base = integrals(&ctx, &H2, "pbe");
            let state = solve(&base, Method::Ks("pbe"), [1, 1]);
            base.gradient(&state).unwrap().total.as_slice().to_vec()
        };
        match &reference {
            None => reference = Some(gradient),
            Some(first) => assert!(*first == gradient, "{threads} threads differ from one"),
        }
        assert_eq!(ctx.memory_used(), 0);
    }
}

/// What the exact point group of hydrogen atoms at `positions` does to the analytic force of the
/// closed-shell two-electron state on the synthetic PAW-LCAO dataset (eV/A throughout).
struct Symmetrization {
    order: usize,
    dimension: usize,
    /// The largest component of the raw force.
    size: f64,
    /// The largest component of the symmetrized force minus the raw one.
    difference: f64,
    /// The largest miss of the symmetrized force against the operations' own action.
    covariance: f64,
}

fn symmetrization(ctx: &Context, positions: &[[f64; 3]]) -> Symmetrization {
    let numbers = vec![1u8; positions.len()];
    let base = integrals(ctx, positions, "lda");
    let state = solve(&base, Method::Hf("rhf"), [1, 1]);
    let raw: Vec<[f64; 3]> = base
        .gradient(&state)
        .unwrap()
        .total
        .as_slice()
        .chunks_exact(3)
        .map(|g| [-g[0], -g[1], -g[2]])
        .collect();
    let projector = PointGroup::of(positions, &numbers, 1e-4, 1)
        .unwrap()
        .projector(positions, &numbers)
        .unwrap();
    let mut symmetrized = raw.clone();
    projector.vectors(&mut symmetrized);
    let to_ev = HARTREE_PER_BOHR_TO_EV_PER_ANGSTROM;
    let (mut difference, mut size): (f64, f64) = (0., 0.);
    for (r, s) in raw.iter().zip(&symmetrized) {
        for c in 0..3 {
            difference = difference.max((r[c] - s[c]).abs() * to_ev);
            size = size.max(r[c].abs() * to_ev);
        }
    }
    // Covariance of the symmetrized force under every operation, from the operations alone.
    let mut covariance: f64 = 0.;
    for (r, map) in projector.rotations().iter().zip(projector.atom_maps()) {
        for a in 0..positions.len() {
            let moved = r * Vector3::from(symmetrized[a]);
            covariance =
                covariance.max((moved - Vector3::from(symmetrized[map[a]])).amax() * to_ev);
        }
    }
    Symmetrization {
        order: projector.len(),
        dimension: projector.dimension(),
        size,
        difference,
        covariance,
    }
}

#[test]
fn the_analytic_force_of_a_molecule_on_the_grids_nodes_is_its_own_symmetrization() {
    // H2 on grid nodes (`ON_NODES`), on the synthetic PAW-LCAO dataset. The grid is symmetric
    // about the centroid, so it carries every operation of the exact D2h subgroup of a linear
    // molecule, and the group average of the analytic force is the force itself up to the
    // convergence of the state.
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let h2 = symmetrization(&ctx, &ON_NODES);
        // The exact finite subgroup of a linear molecule with an inversion center, and the one
        // displacement that keeps it: the bond stretch.
        assert_eq!(h2.order, 8, "D2h");
        assert_eq!(h2.dimension, 1);
        println!(
            "H2 force {:.4} eV/A; symmetrized minus raw {:.3e} eV/A; covariance of the symmetrized force {:.3e} eV/A",
            h2.size, h2.difference, h2.covariance
        );
        assert!(h2.covariance < 1e-12, "{:.3e} eV/A", h2.covariance);
        assert!(h2.difference < 1e-6, "{:.3e} eV/A", h2.difference);
        assert!(
            h2.size > 1e-2,
            "the force must be there to be symmetrized: {:.3e} eV/A",
            h2.size
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn a_group_the_grid_does_not_carry_leaves_a_symmetry_breaking_force_the_projection_discards() {
    // The grid is Cartesian, symmetric about the centroid: it carries the operations that
    // permute and flip its axes and not a three-fold turn. Water-shaped H3+ (C2v: a half turn
    // about z and the two mirrors, all axis flips) on nodes keeps its force symmetric to
    // round-off; the equilateral triangle (D3h) does not, and the projection removes the part
    // of the force the grid broke. The projected force is covariant in both: the projector is
    // the orthogonal one onto the symmetric displacements, so it is the gradient of the energy
    // restricted to them whether or not the raw force is symmetric.
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        // Centroid at the origin, spacing 0.5: apex at z = 1, base at x = +-1, z = -0.5.
        let c2v = symmetrization(&ctx, &[[0., 0., 1.], [1., 0., -0.5], [-1., 0., -0.5]]);
        assert_eq!(c2v.order, 4, "C2v");
        // The symmetric displacements of a planar C2v triangle: three A1 coordinates.
        assert_eq!(c2v.dimension, 3);
        let height = 3f64.sqrt() / 2.;
        let d3h = symmetrization(
            &ctx,
            &[[1., 0., 0.], [-0.5, height, 0.], [-0.5, -height, 0.]],
        );
        assert_eq!(d3h.order, 12, "D3h");
        // The one symmetric displacement of the triangle: its breathing.
        assert_eq!(d3h.dimension, 1);
        println!(
            "C2v H3+ on nodes: force {:.4} eV/A, symmetrized minus raw {:.3e}, covariance {:.3e}; \
             D3h H3+: force {:.4} eV/A, symmetrized minus raw {:.3e}, covariance {:.3e}",
            c2v.size, c2v.difference, c2v.covariance, d3h.size, d3h.difference, d3h.covariance
        );
        assert!(c2v.size > 1e-2, "{:.3e} eV/A", c2v.size);
        assert!(c2v.difference < 1e-6, "{:.3e} eV/A", c2v.difference);
        assert!(c2v.covariance < 1e-12, "{:.3e} eV/A", c2v.covariance);
        assert!(d3h.difference > 1e-3, "{:.3e} eV/A", d3h.difference);
        assert!(d3h.covariance < 1e-12, "{:.3e} eV/A", d3h.covariance);
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_analytic_paw_gradient_supports_fd_kinetic_operator_against_central_fd() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        let base = integrals(&ctx, &H2, "pbe");
        let fd_base = base
            .paw_setup
            .as_ref()
            .unwrap()
            .at_geometry(
                &ctx,
                base.geometry.clone(),
                base.grid.clone(),
                "fd",
                base.cholesky_tolerance(),
            )
            .unwrap();
        let state = solve(&fd_base, Method::Ks("pbe"), [1, 1]);
        let g = fd_base.gradient(&state).unwrap();
        let total = g.total.as_slice();

        let h = 1e-3;
        let energy_at = |dx: f64| {
            let moved = [
                [H2[0][0], H2[0][1], H2[0][2]],
                [H2[1][0] + dx, H2[1][1], H2[1][2]],
            ];
            let geom = Geometry::new(
                fd_base.geometry.numbers().to_vec(),
                moved.to_vec(),
                *fd_base.geometry.cell(),
                fd_base.geometry.pbc(),
                LengthUnit::Bohr,
            )
            .unwrap();
            let shifted = fd_base.at_geometry(geom).unwrap();
            let st = solve(&shifted, Method::Ks("pbe"), [1, 1]);
            st.free_energy() + shifted.nuclear
        };
        let fd_gx = (energy_at(h) - energy_at(-h)) / (2. * h);
        assert!(
            (total[3] - fd_gx).abs() < 1e-6,
            "FD kinetic gradient mismatch: analytic={} vs fd={}",
            total[3],
            fd_gx
        );
    }
    assert_eq!(ctx.memory_used(), 0);
}

#[test]
fn the_analytic_gradient_supports_complex_orbitals() {
    use mandacaru_basis::Basis;
    use mandacaru_math::C64;

    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    {
        // 1. PAW-LCAO with complex orbital coefficients (phase-rotated).
        let base = integrals(&ctx, &H2, "pbe");
        let mut state = solve(&base, Method::Ks("pbe"), [1, 1]);
        let real_g = base.gradient(&state).unwrap().total.as_slice().to_vec();
        let phase = C64::new(0.6, 0.8);
        for c in &mut state.coefficients {
            c.apply(|v| *v *= phase);
        }
        let complex_g = base.gradient(&state).unwrap().total.as_slice().to_vec();
        for (a, b) in real_g.iter().zip(&complex_g) {
            assert!(
                (a - b).abs() < 1e-12,
                "PAW complex orbital mismatch: {a} vs {b}"
            );
        }

        // 2. All-electron with FD kinetic and complex orbitals.
        let geom = Geometry::new(
            vec![1, 1],
            H2.to_vec(),
            [[0.; 3]; 3],
            [false; 3],
            LengthUnit::Bohr,
        )
        .unwrap();
        let grid = base.grid.clone();
        let basis = Basis::from_orbitals(&ctx, base.basis.orbitals.clone()).unwrap();
        let samples = basis.sample(&ctx, &grid, Precision::Float64).unwrap();
        let ae_fd =
            MolecularIntegrals::from_basis(&ctx, geom, grid, basis, samples, "fd", None, None)
                .unwrap();
        let mut ae_state = solve(&ae_fd, Method::Ks("pbe"), [1, 1]);
        let ae_real_g = ae_fd.gradient(&ae_state).unwrap().total.as_slice().to_vec();
        for c in &mut ae_state.coefficients {
            c.apply(|v| *v *= phase);
        }
        let ae_complex_g = ae_fd.gradient(&ae_state).unwrap().total.as_slice().to_vec();
        for (a, b) in ae_real_g.iter().zip(&ae_complex_g) {
            assert!(
                (a - b).abs() < 1e-12,
                "AE complex orbital mismatch: {a} vs {b}"
            );
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
