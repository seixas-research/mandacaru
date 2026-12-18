//! The relativistic reference atom on the mapped grid of `radial_grid`: the grid resolves the
//! nuclear scale `Z / (2 c^2)` the uniform grid does not, the scalar-relativistic and Dirac atoms
//! converge with the point count, the nonrelativistic atom is untouched, and the scalar
//! relativistic change of the r2SCAN-PBE energy difference is the small one it should be.
use mandacaru_math::Context;
use mandacaru_models::{
    atom::{self, Atom, AtomModel, AtomOptions},
    configuration::JShares,
    radial_grid::{nuclear_radius, RadialGrid},
    relativity::{Treatment, SPEED_OF_LIGHT},
};

fn context() -> Context {
    Context::new(Some(1), 1 << 31).unwrap()
}

fn options(points: usize) -> AtomOptions {
    AtomOptions {
        points,
        r_max: 30.,
        max_iterations: 300,
        tolerance: 1e-8,
        mixing: 0.3,
    }
}

fn model(functional: &str, relativity: Treatment) -> AtomModel {
    AtomModel {
        functional: functional.to_string(),
        relativity,
        j_shares: JShares::LowerFirst,
    }
}

const NEON: [(usize, usize, f64); 3] = [(1, 0, 2.), (2, 0, 2.), (2, 1, 6.)];
const CARBON: [(usize, usize, f64); 3] = [(1, 0, 2.), (2, 0, 2.), (2, 1, 2.)];
const COPPER: [(usize, usize, f64); 7] = [
    (1, 0, 2.),
    (2, 0, 2.),
    (2, 1, 6.),
    (3, 0, 2.),
    (3, 1, 6.),
    (3, 2, 10.),
    (4, 0, 1.),
];

fn solve(
    z: u8,
    functional: &str,
    treatment: Treatment,
    points: usize,
    shells: &[(usize, usize, f64)],
) -> Atom {
    atom::solve_model(
        &context(),
        z,
        &options(points),
        &model(functional, treatment),
        Some(shells),
        None,
    )
    .unwrap()
}

fn level(atom: &Atom, n: usize, l: usize) -> f64 {
    let at = atom
        .occupations
        .iter()
        .position(|s| (s.0, s.1) == (n, l))
        .unwrap();
    atom.eigenvalues[at]
}

#[test]
fn the_mapped_grid_resolves_the_scale_the_uniform_grid_does_not() {
    for (z, points) in [(10u8, 15000usize), (29, 43500)] {
        let scale = z as f64 / (2. * SPEED_OF_LIGHT * SPEED_OF_LIGHT);
        let uniform = RadialGrid::for_treatment(Treatment::None, points, 30., z).unwrap();
        let mapped = RadialGrid::for_treatment(Treatment::Scalar, points, 30., z).unwrap();
        // The generator's first node lies beyond `Z / (2 c^2)` for neon and next to it for copper;
        // the first mapped node is a small fraction of it, and inside the nucleus only a few
        // nodes down.
        assert!(uniform.r()[0] > 0.8 * scale, "Z={z}");
        assert!(mapped.r()[0] < 0.2 * scale, "Z={z}: {}", mapped.r()[0]);
        assert!(mapped.r()[0] < nuclear_radius(z as f64), "Z={z}");
        // Same point count, same last node: every node of the recipe grid is inside the map.
        assert_eq!(mapped.r().len(), uniform.r().len());
        let last = uniform.r()[points - 1];
        assert!((mapped.r()[points - 1] - last).abs() < 1e-12 * last);
        assert!(mapped.r().windows(2).all(|w| w[1] > w[0]));
        assert_eq!(mapped.recipe(), uniform.r());
        // The nuclear radius is that of a nucleus: a few femtometers.
        let fermi = nuclear_radius(z as f64) * 52917.7210544;
        assert!((2.5..8.).contains(&fermi), "Z={z}: {fermi} fm");
    }
}

#[test]
fn the_mapped_stencil_is_the_second_derivative_and_interpolation_is_cubic() {
    let grid = RadialGrid::for_treatment(Treatment::Scalar, 4000, 30., 6).unwrap();
    let r = grid.r();
    // `-W''` of `W = r^2 exp(-r)` (`W'' = (2 - 4 r + r^2) exp(-r)`) on `phi = sqrt(r') W`.
    let w = r.iter().map(|r| r * r * (-r).exp()).collect::<Vec<_>>();
    let phi = w
        .iter()
        .zip(grid.jac())
        .map(|(w, j)| w * j.sqrt())
        .collect::<Vec<_>>();
    let (diagonal, off) = grid.stencil().unwrap();
    for i in [10, 400, 1200, 2000, 2700, 3300] {
        let applied = diagonal[i] * phi[i] + off[i - 1] * phi[i - 1] + off[i] * phi[i + 1];
        let exact = -(2. - 4. * r[i] + r[i] * r[i]) * (-r[i]).exp() * grid.jac()[i].sqrt();
        assert!(
            (applied - exact).abs() < 2e-4 * exact.abs().max(1e-6),
            "node {i} (r = {}): {applied} against {exact}",
            r[i]
        );
    }
    // `to_recipe` reproduces a smooth function on the recipe grid (a cubic is exact).
    let f = r
        .iter()
        .map(|r| 1. + 2. * r - 0.5 * r * r + 0.01 * r * r * r)
        .collect::<Vec<_>>();
    let back = grid.to_recipe(&f);
    for (r, v) in grid.recipe().iter().zip(&back) {
        let exact = 1. + 2. * r - 0.5 * r * r + 0.01 * r * r * r;
        assert!((v - exact).abs() < 1e-9 * exact.abs().max(1.), "r = {r}");
    }
    // ... and `from_recipe` does the same the other way.
    let g = grid
        .recipe()
        .iter()
        .map(|r| (-0.3 * r).exp())
        .collect::<Vec<_>>();
    let there = grid.from_recipe(&g);
    for (r, v) in r.iter().zip(&there).filter(|(r, _)| **r > 0.03) {
        assert!((v - (-0.3 * r).exp()).abs() < 1e-8, "r = {r}");
    }
}

#[test]
fn scalar_relativistic_neon_converges_with_the_point_count() {
    // Measured (LDA, 1s2 2s2 2p6, tolerance 1e-8): E = -128.330017 / -128.330400 and 2p =
    // -0.4972884 / -0.4972921 at 7500 / 15000 points. On the uniform grid the same two sizes
    // read -128.690 / -128.610 (E moves by 0.08 Ha per doubling) and 2p moves by 2.4e-4.
    let coarse = solve(10, "lda", Treatment::Scalar, 7500, &NEON);
    let fine = solve(10, "lda", Treatment::Scalar, 15000, &NEON);
    assert!(coarse.converged && fine.converged);
    assert!((coarse.energy - fine.energy).abs() < 1e-3);
    // The 1s level moves by 3.5e-4, the valence levels by 2e-5 and 4e-6.
    for (n, l, bound) in [(1, 0, 5e-4), (2, 0, 5e-5), (2, 1, 5e-5)] {
        let change = (level(&coarse, n, l) - level(&fine, n, l)).abs();
        assert!(change < bound, "{n}{l}: {change}");
    }
    // Relativity binds the s core: the 1s level lies 14 mHa below the nonrelativistic one.
    let nonrelativistic = solve(10, "lda", Treatment::None, 15000, &NEON);
    let shift = level(&fine, 1, 0) - level(&nonrelativistic, 1, 0);
    assert!((-0.02..-0.01).contains(&shift), "1s shift {shift}");
}

#[test]
fn scalar_relativistic_copper_levels_agree_with_the_finer_grid() {
    // Converged limit of the valence levels (a grid of 43500 points, the generator's): 3d =
    // -0.1961304, 4s = -0.1783238 Ha. The uniform grid of 14500 points is off by 3.1 mHa (3d).
    let coarse = solve(29, "lda", Treatment::Scalar, 7250, &COPPER);
    let fine = solve(29, "lda", Treatment::Scalar, 14500, &COPPER);
    assert!(coarse.converged && fine.converged);
    assert!((level(&fine, 3, 2) + 0.1961304).abs() < 5e-6);
    assert!((level(&fine, 4, 0) + 0.1783238).abs() < 5e-6);
    assert!((level(&coarse, 3, 2) - level(&fine, 3, 2)).abs() < 2e-5);
    assert!((level(&coarse, 4, 0) - level(&fine, 4, 0)).abs() < 2e-5);
}

#[test]
fn a_heavy_atom_converges_at_a_reduced_size() {
    // Gold at 9000 points: 5d = -0.2624276, 6s = -0.2221005 (-0.2624447 and -0.2220731 at the
    // converged limit).
    let gold = [
        (1, 0, 2.),
        (2, 0, 2.),
        (2, 1, 6.),
        (3, 0, 2.),
        (3, 1, 6.),
        (3, 2, 10.),
        (4, 0, 2.),
        (4, 1, 6.),
        (4, 2, 10.),
        (4, 3, 14.),
        (5, 0, 2.),
        (5, 1, 6.),
        (5, 2, 10.),
        (6, 0, 1.),
    ];
    let atom = solve(79, "lda", Treatment::Scalar, 9000, &gold);
    assert!(atom.converged, "{} iterations", atom.iterations);
    assert!((level(&atom, 5, 2) + 0.2624447).abs() < 5e-5);
    assert!((level(&atom, 6, 0) + 0.2220731).abs() < 5e-5);
}

#[test]
fn the_nonrelativistic_atom_is_the_one_it_was() {
    // The uniform grid, the same code path as before the mapped grid existed.
    let neon = solve(10, "lda", Treatment::None, 15000, &NEON);
    assert!((neon.energy + 128.21754009).abs() < 1e-7, "{}", neon.energy);
    let carbon = solve(6, "pbe", Treatment::None, 9000, &CARBON);
    assert!(
        (carbon.energy + 37.74544312).abs() < 1e-7,
        "{}",
        carbon.energy
    );
    // The meta-GGA atom (4500 points, tolerance 1e-8), compared with the build before the mapped
    // grid existed: the energy agrees to the last printed digit.
    let meta = solve(6, "r2scan", Treatment::None, 4500, &CARBON);
    assert!(
        (meta.energy + 37.742744903772).abs() < 1e-10,
        "{}",
        meta.energy
    );
}

#[test]
fn the_dirac_atom_on_the_mapped_grid_averages_to_the_scalar_one() {
    // Neon (closed shells): the levels agree to 1.3e-5 (1s) and 4e-6 Ha (valence), the energies to
    // 4e-5 Ha. Copper:
    // spin-orbit lowers the energy by 52 mHa and moves the j-averaged valence levels by 3e-5.
    let scalar = solve(10, "lda", Treatment::Scalar, 15000, &NEON);
    let dirac = solve(10, "lda", Treatment::Dirac, 15000, &NEON);
    assert!(scalar.converged && dirac.converged);
    for (n, l) in [(1, 0), (2, 0), (2, 1)] {
        assert!(
            (level(&scalar, n, l) - level(&dirac, n, l)).abs() < 3e-5,
            "{n}{l}"
        );
    }
    assert!((scalar.energy - dirac.energy).abs() < 1e-3);
    let scalar = solve(29, "lda", Treatment::Scalar, 7250, &COPPER);
    let dirac = solve(29, "lda", Treatment::Dirac, 7250, &COPPER);
    assert!(scalar.converged && dirac.converged);
    let lowering = scalar.energy - dirac.energy;
    assert!((0.03..0.08).contains(&lowering), "{lowering}");
    for (n, l) in [(3, 2), (4, 0)] {
        assert!(
            (level(&scalar, n, l) - level(&dirac, n, l)).abs() < 1e-4,
            "{n}{l}"
        );
    }
}

#[test]
fn the_relativistic_change_of_the_meta_gga_energy_difference_is_small() {
    // E(r2SCAN) - E(PBE) of carbon, 9000 points: -5.70 mHa nonrelativistic (-5.76 at 36000
    // points, -5.73 for an all-electron Gaussian calculation), -5.25 mHa scalar-relativistic. The
    // relativistic change of an exchange-correlation energy difference is a small fraction of
    // it (measured 0.45 mHa, 0.72 for nitrogen, 1.08 for oxygen, at their generator sizes);
    // the bound is 1 mHa for carbon. Before the mapped grid the scalar-relativistic difference
    // read -22 mHa for carbon (-26 and -39 for nitrogen and oxygen): the Numerov polish of the
    // PBE atom moved its energy by 17 mHa, which the r2SCAN solver never applied.
    let difference = |treatment| {
        solve(6, "r2scan", treatment, 9000, &CARBON).energy
            - solve(6, "pbe", treatment, 9000, &CARBON).energy
    };
    let nonrelativistic = difference(Treatment::None);
    let scalar = difference(Treatment::Scalar);
    assert!(
        (-7e-3..-4e-3).contains(&nonrelativistic),
        "{nonrelativistic}"
    );
    assert!((-7e-3..-4e-3).contains(&scalar), "{scalar}");
    assert!((scalar - nonrelativistic).abs() < 1e-3);
}
