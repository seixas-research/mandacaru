//! The atom-centered engine of the all-electron numerical-orbital basis: quadrature exactness,
//! hydrogen-like energies and the Hartree potential, with no uniform grid.
use mandacaru_basis::Basis;
use mandacaru_math::smearing::Erfc;
use mandacaru_math::{Context, Geometry, LengthUnit};
use mandacaru_molecular::atom_centered::{angular, Engine, Level};
use nalgebra::DMatrix;
use std::f64::consts::PI;

fn spec(size: u8) -> String {
    // Size index: 0 is SZ, 1 is DZP, 2 is TZ2P (zetas, polarization shells).
    let (zeta, pol) = (size + 1, size);
    format!(
        r#"{{"name":"NAO","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null}}"#
    )
}

fn setup(numbers: &[u8], centers: &[[f64; 3]], size: u8, level: u8) -> (Context, Engine<f64>) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let geometry = Geometry::new(
        numbers.to_vec(),
        centers.to_vec(),
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let basis = Basis::build(&ctx, &geometry, &spec(size)).unwrap();
    let levels: Vec<Level> = numbers
        .iter()
        .map(|&z| Level::preset(level, z).unwrap())
        .collect();
    let engine = Engine::<f64>::new(&ctx, &basis, numbers, centers, &levels).unwrap();
    (ctx, engine)
}

/// A Kohn-Sham loop on the engine: `(up, down)` electrons, returns the electronic plus nuclear energy.
fn scf(engine: &Engine<f64>, electrons: (usize, usize), xc: &str, repulsion: f64) -> f64 {
    let m = engine.m();
    let s = engine.overlap();
    let one = engine.kinetic() + engine.nuclear_attraction();
    let eig = s.clone().symmetric_eigen();
    let x = &eig.eigenvectors
        * DMatrix::from_diagonal(&eig.eigenvalues.map(|v| 1. / v.sqrt()))
        * eig.eigenvectors.transpose();
    let mut d = [DMatrix::<f64>::zeros(m, m), DMatrix::<f64>::zeros(m, m)];
    let counts = [electrons.0, electrons.1];
    let mut energy = 0.;
    for iteration in 0..80 {
        let total = &d[0] + &d[1];
        let (e_h, j) = engine.coulomb(&total).unwrap();
        let (e_xc, v) = engine.exchange_correlation(xc, &d).unwrap();
        let e = total.component_mul(&one).sum() + e_h + e_xc;
        let mut next = [DMatrix::<f64>::zeros(m, m), DMatrix::<f64>::zeros(m, m)];
        for spin in 0..2 {
            let f = &one + &j + &v[spin];
            let e2 = (x.transpose() * f * &x).symmetric_eigen();
            let mut order: Vec<usize> = (0..m).collect();
            order.sort_by(|&a, &b| e2.eigenvalues[a].total_cmp(&e2.eigenvalues[b]));
            let c = &x * &e2.eigenvectors;
            for &k in order.iter().take(counts[spin]) {
                next[spin] += c.column(k) * c.column(k).transpose();
            }
        }
        let change: f64 = (0..2)
            .map(|s| (&next[s] - &d[s]).abs().max())
            .fold(0., f64::max);
        for spin in 0..2 {
            d[spin] = if iteration == 0 {
                next[spin].clone()
            } else {
                &d[spin] * 0.5 + &next[spin] * 0.5
            };
        }
        energy = e + repulsion;
        if change < 1e-7 {
            break;
        }
    }
    energy
}

#[test]
fn the_angular_rule_integrates_the_harmonics_exactly() {
    let sphere = angular::Sphere::new(29).unwrap();
    assert!((sphere.weight.iter().sum::<f64>() - 4. * PI).abs() < 1e-12);
    let lmax = 10;
    let n = angular::count(lmax);
    let mut overlap = DMatrix::<f64>::zeros(n, n);
    let mut y = vec![0.; n];
    for (u, w) in sphere.direction.iter().zip(&sphere.weight) {
        angular::harmonics(lmax, *u, &mut y);
        for a in 0..n {
            for b in 0..n {
                overlap[(a, b)] += w * y[a] * y[b];
            }
        }
    }
    assert!((overlap - DMatrix::identity(n, n)).abs().max() < 1e-11);
}

#[test]
fn the_harmonics_of_a_high_degree_keep_their_norm() {
    // The addition theorem up to the highest degree the recursion holds.
    let lmax = 31;
    let mut y = vec![0.; angular::count(lmax)];
    let u = [2. / 7., 3. / 7., 6. / 7.];
    angular::harmonics(lmax, u, &mut y);
    for l in [8, 30, 31] {
        let sum: f64 = y[l * l..(l + 1) * (l + 1)].iter().map(|v| v * v).sum();
        let expected = (2 * l + 1) as f64 / (4. * PI);
        assert!((sum / expected - 1.).abs() < 1e-10, "{l}: {sum} {expected}");
    }
}

#[test]
fn the_overlap_of_a_normalized_numerical_orbital_is_one_on_the_atomic_grid() {
    let (_ctx, engine) = setup(&[1], &[[0.; 3]], 1, 0);
    let s = engine.overlap();
    for a in 0..engine.m() {
        assert!((s[(a, a)] - 1.).abs() < 1e-3, "{a}: {}", s[(a, a)]);
    }
}

#[test]
fn the_hartree_potential_of_a_gaussian_is_its_error_function() {
    let (_ctx, engine) = setup(&[1], &[[0.; 3]], 0, 1);
    let alpha: f64 = 1.3;
    let rho: Vec<f64> = engine
        .grid
        .points
        .iter()
        .map(|p| {
            (alpha / PI).powf(1.5) * (-alpha * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2])).exp()
        })
        .collect();
    let v = engine.hartree_potential(&rho).unwrap();
    let mut worst: f64 = 0.;
    for (p, v) in engine.grid.points.iter().zip(&v) {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r > 1e-3 {
            let exact = Erfc::erf(alpha.sqrt() * r) / r;
            worst = worst.max((v - exact).abs());
        }
    }
    assert!(worst < 1e-4, "{worst}");
}

#[test]
fn a_hydrogen_atom_has_the_local_spin_density_energy() {
    let (_ctx, engine) = setup(&[1], &[[0.; 3]], 1, 1);
    let e = scf(&engine, (1, 0), "lda", 0.);
    println!("H atom LDA {e}");
    assert!((e + 0.4787).abs() < 2e-3, "{e}");
}

#[test]
fn a_hydrogen_molecule_is_bound_at_the_local_density_bond_length() {
    let h2 = |d: f64| setup(&[1, 1], &[[0., 0., 0.], [0., 0., d]], 1, 1);
    let (_c, near) = h2(1.45);
    let e = scf(&near, (1, 1), "lda", 1. / 1.45);
    println!("H2 LDA {e}");
    assert!(e < -1.12 && e > -1.16, "{e}");
}

fn water(level: u8) -> (Context, mandacaru_molecular::MolecularIntegrals) {
    use mandacaru_math::SpatialGrid;
    use mandacaru_molecular::MolecularIntegrals;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (r, half) = (1.8088, 104.52f64.to_radians() / 2.);
    let c = 7.;
    let geometry = Geometry::new(
        vec![8, 1, 1],
        vec![
            [c, c, c],
            [c + r * half.sin(), c, c + r * half.cos()],
            [c - r * half.sin(), c, c + r * half.cos()],
        ],
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.7; 3], false, false).unwrap();
    let spec = format!(
        r#"{{"name":"NAO","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":3000,"r_max":25.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level}}}"#
    );
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, &spec, "spectral", None).unwrap();
    (ctx, integrals)
}

#[test]
fn water_has_the_all_electron_local_density_energy_on_the_atomic_grid() {
    use mandacaru_molecular::ScfOptions;
    for level in [0u8, 1] {
        let (_ctx, integrals) = water(level);
        let options = ScfOptions {
            tolerance: 1e-8,
            ..Default::default()
        };
        let t = std::time::Instant::now();
        let state = integrals.kohn_sham("lda", [5, 5], false, &options).unwrap();
        let e = state.electronic_energy + integrals.nuclear;
        println!(
            "H2O LDA level {level}: {e} Ha converged {} in {:?}",
            state.converged,
            t.elapsed()
        );
        if level == 1 {
            assert!(state.converged);
            assert!((e + 75.9).abs() < 0.1, "{e}");
        }
    }
}

#[test]
fn the_short_range_potential_of_a_gaussian_is_a_difference_of_error_functions() {
    use mandacaru_molecular::atom_centered::hartree;
    let (_ctx, engine) = setup(&[1], &[[0.; 3]], 0, 1);
    let (alpha, omega): (f64, f64) = (1.3, 0.11);
    let rho: Vec<f64> = engine
        .grid
        .points
        .iter()
        .map(|p| {
            (alpha / PI).powf(1.5) * (-alpha * (p[0] * p[0] + p[1] * p[1] + p[2] * p[2])).exp()
        })
        .collect();
    let kernel = engine.kernel(omega);
    let mut v = vec![0.; rho.len()];
    hartree::potentials_with(&engine.grid, engine.lmax, &rho, 1, &mut v, Some(&kernel)).unwrap();
    let kappa = (alpha * omega * omega / (alpha + omega * omega)).sqrt();
    let mut worst: f64 = 0.;
    for (p, v) in engine.grid.points.iter().zip(&v) {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if r > 1e-3 {
            let exact = (Erfc::erf(alpha.sqrt() * r) - Erfc::erf(kappa * r)) / r;
            worst = worst.max((v - exact).abs());
        }
    }
    assert!(worst < 1e-4, "{worst}");
}

/// A Gaussian density and its squared gradient at the points `p`, and the same for the density
/// `(1 + eps x^2 / 2) n` (the direction of the finite-difference test).
fn gaussian_fields(points: &[[f64; 3]], eps: f64) -> (Vec<f64>, Vec<f64>) {
    let s2 = 1.4f64 * 1.4;
    let mut density = vec![];
    let mut sigma = vec![];
    for p in points {
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        let n0 = 0.3 * (-r2 / (2. * s2)).exp();
        let g0 = [-p[0] / s2 * n0, -p[1] / s2 * n0, -p[2] / s2 * n0];
        let scale = 1. + eps * 0.5 * p[0] * p[0];
        let n = n0 * scale;
        let g = [
            g0[0] * scale + n0 * eps * p[0],
            g0[1] * scale,
            g0[2] * scale,
        ];
        density.push(n);
        sigma.push(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
    }
    (density, sigma)
}

#[test]
fn the_nonlocal_correlation_on_the_atomic_points_is_the_uniform_grid_one_for_a_smooth_density() {
    use mandacaru_math::SpatialGrid;
    use mandacaru_models::nonlocal::{evaluate, Options};
    let (ctx, engine) = setup(&[1], &[[0.; 3]], 1, 1);
    let b = 6.3;
    let (n, sigma) = gaussian_fields(&engine.grid.points, 0.);
    let atomic = mandacaru_molecular::atom_centered::nonlocal::evaluate(
        &engine.grid.points,
        &engine.grid.weight,
        &n,
        &sigma,
        b,
        1e-10,
    );
    // The same density on a uniform mesh.
    let shape = [48usize; 3];
    let h = 0.35;
    let origin = [-0.5 * h * shape[0] as f64; 3];
    let grid = SpatialGrid::new(shape, origin, [h, 0., 0., 0., h, 0., 0., 0., h], false).unwrap();
    let mut points = vec![];
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                points.push([
                    origin[0] + h * i as f64,
                    origin[1] + h * j as f64,
                    origin[2] + h * k as f64,
                ]);
            }
        }
    }
    let (un, us) = gaussian_fields(&points, 0.);
    let uniform = evaluate(
        &ctx,
        &grid,
        &un,
        &us,
        Options {
            b,
            ..Default::default()
        },
    )
    .unwrap();
    println!("atomic {} uniform {}", atomic.energy, uniform.energy);
    assert!((atomic.energy - uniform.energy).abs() < 2e-4 * uniform.energy.abs().max(1e-3));
    // The potentials are the derivative of the energy: a finite difference along `(1 + eps x^2 / 2) n`.
    let eps = 1e-4;
    let up = mandacaru_molecular::atom_centered::nonlocal::evaluate(
        &engine.grid.points,
        &engine.grid.weight,
        &gaussian_fields(&engine.grid.points, eps).0,
        &gaussian_fields(&engine.grid.points, eps).1,
        b,
        1e-10,
    );
    let down = mandacaru_molecular::atom_centered::nonlocal::evaluate(
        &engine.grid.points,
        &engine.grid.weight,
        &gaussian_fields(&engine.grid.points, -eps).0,
        &gaussian_fields(&engine.grid.points, -eps).1,
        b,
        1e-10,
    );
    let difference = (up.energy - down.energy) / (2. * eps);
    let mut analytic = 0.;
    for (g, p) in engine.grid.points.iter().enumerate() {
        let w = engine.grid.weight[g];
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        let s2 = 1.4f64 * 1.4;
        let n0 = 0.3 * (-r2 / (2. * s2)).exp();
        // d n / d eps and d sigma / d eps at eps = 0.
        let dn = n0 * 0.5 * p[0] * p[0];
        let grad = [-p[0] / s2 * n0, -p[1] / s2 * n0, -p[2] / s2 * n0];
        let dgrad = [
            grad[0] * 0.5 * p[0] * p[0] + n0 * p[0],
            grad[1] * 0.5 * p[0] * p[0],
            grad[2] * 0.5 * p[0] * p[0],
        ];
        let dsigma = 2. * (grad[0] * dgrad[0] + grad[1] * dgrad[1] + grad[2] * dgrad[2]);
        analytic += w * (atomic.density[g] * dn + atomic.sigma[g] * dsigma);
    }
    println!("difference {difference} analytic {analytic}");
    assert!((difference - analytic).abs() < 1e-7 * analytic.abs().max(1e-3));
}

/// The unrestricted LDA state of a tilted diatomic cation `XH+` (X of nuclear charge `z`, `up`
/// alpha and `down` beta electrons, atoms `shift` apart in Angstrom) in the scalar `R`: its total
/// energy and beta occupations. The angular grid is turned into the molecule's frame, as a
/// molecule's run does.
fn radical_cation<R: mandacaru_molecular::real::MolecularReal>(
    z: u8,
    [up, down]: [usize; 2],
    shift: [f64; 3],
) -> (f64, Vec<f64>) {
    use mandacaru_math::SpatialGrid;
    use mandacaru_molecular::{MolecularIntegrals, ScfOptions};
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let start = [3.; 3];
    let geometry = Geometry::new(
        vec![z, 1],
        vec![start, std::array::from_fn(|a| start[a] + shift[a])],
        std::array::from_fn(|a| std::array::from_fn(|b| if a == b { 6. + shift[a] } else { 0. })),
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.9; 3], false, false).unwrap();
    let spec = crate::basis_specs::NAO_SZ.replacen('{', r#"{"oriented_grid":true,"#, 1);
    let ints =
        MolecularIntegrals::<R>::new_in(&ctx, geometry, grid, &spec, "spectral", None).unwrap();
    let state = ints
        .kohn_sham("lda", [up, down], true, &ScfOptions::default())
        .unwrap();
    assert!(
        state.converged,
        "Z={z}: {} iterations",
        state.iterations.len()
    );
    (
        (state.electronic_energy + ints.nuclear).report(),
        state.occupations[1].iter().map(|f| f.report()).collect(),
    )
}

#[test]
fn a_float32_linear_radical_cation_keeps_its_hole_shared_and_converges_as_float64_does() {
    // HF+ and BrH+: the beta pi pair holds one electron. float32 rounding splits the pair, and
    // the hole must not be handed from one member to the other.
    for (z, electrons, shift) in [
        (9u8, [5usize, 4usize], [0.6, 0.55, 0.45]),
        (35, [18, 17], [0.8, 0.9, 0.7]),
    ] {
        let (wide, _) = radical_cation::<f64>(z, electrons, shift);
        let (narrow, occupations) = radical_cation::<f32>(z, electrons, shift);
        let limit = 16. * f64::from(f32::EPSILON) * wide.abs();
        println!(
            "Z={z}: float64 {wide} float32 {narrow} ({:.1} epsilons)",
            (narrow - wide).abs() / (f64::from(f32::EPSILON) * wide.abs())
        );
        assert!((narrow - wide).abs() <= limit, "Z={z}: {narrow} {wide}");
        let halves = occupations
            .iter()
            .filter(|f| (**f - 0.5).abs() < 1e-3)
            .count();
        assert_eq!(halves, 2, "Z={z}: {occupations:?}");
    }
}
