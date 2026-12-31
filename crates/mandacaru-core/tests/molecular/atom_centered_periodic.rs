//! The periodic all-electron numerical-orbital engine (`NAO` on a crystal): the cell functions
//! of the lattice images sum to one, an isolated molecule in a large cell has the molecular
//! energy, and a crystal binds.
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{solve, Problem},
    Cell, Options, Solid,
};
use mandacaru_molecular::atom_centered::Level;
use mandacaru_molecular::{MolecularIntegrals, ScfOptions};

const LEVEL: u8 = 0;

fn integrals(
    ctx: &Context,
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    box_size: f64,
    size: u8,
) -> MolecularIntegrals {
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions,
        [[box_size, 0., 0.], [0., box_size, 0.], [0., 0., box_size]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    let (zeta, pol) = (size + 1, size);
    let spec = format!(
        r#"{{"name":"NAO","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{LEVEL}}}"#
    );
    MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap()
}

fn levels_at(level: u8, numbers: &[u8]) -> Vec<Level> {
    numbers
        .iter()
        .map(|&z| Level::preset(level, z).unwrap())
        .collect()
}

fn levels(numbers: &[u8]) -> Vec<Level> {
    levels_at(LEVEL, numbers)
}

fn crystal(
    ctx: &Context,
    basis: &Basis,
    cell: Cell,
    numbers: &[u8],
    positions: &[[f64; 3]],
    mesh: [usize; 3],
) -> Solid<f64> {
    Solid::<f64>::new(
        ctx,
        basis,
        &cell,
        numbers,
        positions,
        &levels(numbers),
        mesh,
    )
    .unwrap()
}

fn cubic(a: f64) -> Cell {
    Cell::new([[a, 0., 0.], [0., a, 0.], [0., 0., a]]).unwrap()
}

#[test]
fn cell_functions_of_the_images_integrate_the_cell_volume() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[7., 7., 6.3], [7., 7., 7.7]];
    let integrals = integrals(&ctx, &[1, 1], positions.clone(), 14., 1);
    let solid = crystal(
        &ctx,
        &integrals.basis,
        cubic(14.),
        &[1, 1],
        &positions,
        [1, 1, 1],
    );
    let _ = solid;
    let mut previous = f64::INFINITY;
    for level in 0..3u8 {
        let numbers = [1u8, 1];
        let grid = mandacaru_molecular::atom_centered::periodic::Solid::<f64>::new(
            &ctx,
            &integrals.basis,
            &cubic(14.),
            &numbers,
            &positions,
            &levels_at(level, &numbers),
            [1, 1, 1],
        )
        .unwrap();
        let total: f64 = grid.grid.weight.iter().sum();
        let error = (total / 2744. - 1.).abs();
        println!("level {level}: grid volume {total} error {error:e}");
        // Measured 9.4e-3, 2.8e-3, 6.4e-5: the quadrature of the cell function converges.
        assert!(error < [1.5e-2, 5e-3, 1e-4][level as usize]);
        assert!(error < previous);
        previous = error;
    }
}

#[test]
fn h2_in_a_large_cell_has_the_molecular_energy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[7., 7., 6.3], [7., 7., 7.7]];
    let integrals = integrals(&ctx, &[1, 1], positions.clone(), 14., 1);
    let state = integrals
        .kohn_sham(
            "lda",
            [1, 1],
            false,
            &ScfOptions {
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
    let molecule = state.electronic_energy + integrals.nuclear;
    let solid = crystal(
        &ctx,
        &integrals.basis,
        cubic(14.),
        &[1, 1],
        &positions,
        [1, 1, 1],
    );
    let out = solid.solve(&Options::default()).unwrap();
    println!(
        "molecule {molecule:.8} crystal {:.8} ({} iterations, converged {}) parts {out:?}",
        out.energy, out.iterations, out.converged
    );
    assert!(out.converged);
    assert!((out.energy - molecule).abs() < 2e-4);
}

fn silicon(a: f64, level: u8, mesh: [usize; 3]) -> Problem {
    let h = a / 2.;
    Problem {
        numbers: vec![14, 14],
        ghosts: vec![],
        positions: vec![[0., 0., 0.], [a / 4., a / 4., a / 4.]],
        cell: [[0., h, h], [h, 0., h], [h, h, 0.]],
        spec: format!(
            r#"{{"name":"NAO","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.5,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level}}}"#
        ),
        options: Options {
            mesh,
            ..Default::default()
        },
    }
}

#[test]
fn compressed_silicon_is_pushed_back_toward_its_lattice_constant() {
    // A lattice constant below the experimental 10.26 Bohr has the energy falling as the cell
    // opens (a positive pressure). Measured on the energy scan (level 0, DZP, 2x2x2 k-points):
    // a = 9.8 -576.615006, 10.26 -576.641358, 10.7 -576.648050 (minimum 10.64 Bohr; 10.55 with
    // TZ2P); the size trend toward 10.26 is the basis.
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let mut energies = vec![];
    for a in [9.8, 10.26] {
        // The 48 operations of the diamond lattice reduce the electrostatics of every iteration.
        let mut p = silicon(a, 0, [2, 2, 2]);
        p.options.symmetry = true;
        let out = solve::<f64>(&ctx, &p).unwrap();
        println!(
            "a {a} energy {:.6} iterations {} operations {}",
            out.energy, out.iterations, out.symmetry_operations
        );
        assert_eq!(out.symmetry_operations, 48);
        assert!(out.converged);
        assert!((out.grid_electrons - 28.).abs() < 1e-3);
        energies.push(out.energy);
    }
    assert!(energies[1] < energies[0] - 0.01);
}

#[test]
fn a_gga_crystal_of_an_isolated_molecule_has_the_molecular_gga_energy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[7., 7., 6.3], [7., 7., 7.7]];
    let integrals = integrals(&ctx, &[1, 1], positions.clone(), 14., 1);
    let state = integrals
        .kohn_sham(
            "pbe",
            [1, 1],
            false,
            &ScfOptions {
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
    let molecule = state.electronic_energy + integrals.nuclear;
    let solid = crystal(
        &ctx,
        &integrals.basis,
        cubic(14.),
        &[1, 1],
        &positions,
        [1, 1, 1],
    );
    let out = solid
        .solve(&Options {
            functional: "pbe".into(),
            ..Default::default()
        })
        .unwrap();
    println!("molecule {molecule:.8} crystal {:.8}", out.energy);
    assert!(out.converged);
    assert!((out.energy - molecule).abs() < 2e-4);
}

#[test]
fn the_float32_crystal_follows_the_float64_crystal() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[7., 7., 6.3], [7., 7., 7.7]];
    let integrals = integrals(&ctx, &[1, 1], positions.clone(), 14., 1);
    let options = Options {
        tolerance: 1e-5,
        ..Default::default()
    };
    let wide = crystal(
        &ctx,
        &integrals.basis,
        cubic(14.),
        &[1, 1],
        &positions,
        [1, 1, 1],
    )
    .solve(&options)
    .unwrap();
    let narrow = Solid::<f32>::new(
        &ctx,
        &integrals.basis,
        &cubic(14.),
        &[1, 1],
        &positions,
        &levels(&[1, 1]),
        [1, 1, 1],
    )
    .unwrap()
    .solve(&options)
    .unwrap();
    println!(
        "float64 {:.7} float32 {:.7} iterations {}",
        wide.energy, narrow.energy, narrow.iterations
    );
    assert!(narrow.converged);
    assert!((narrow.energy - wide.energy).abs() < 2e-3);
}

#[test]
fn a_spin_polarized_hydrogen_atom_in_a_large_cell_has_the_atomic_energy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[6., 6., 6.]];
    let integrals = integrals(&ctx, &[1], positions.clone(), 12., 1);
    let state = integrals
        .kohn_sham(
            "lda",
            [1, 0],
            true,
            &ScfOptions {
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
    let atom = state.electronic_energy + integrals.nuclear;
    let out = crystal(
        &ctx,
        &integrals.basis,
        cubic(12.),
        &[1],
        &positions,
        [1, 1, 1],
    )
    .solve(&Options {
        moment: Some(1.),
        ..Default::default()
    })
    .unwrap();
    println!(
        "atom {atom:.8} crystal {:.8} iterations {}",
        out.energy, out.iterations
    );
    assert!(out.converged);
    assert!((out.energy - atom).abs() < 2e-4);
    // The restricted calculation of one electron needs smearing: the spin-polarized one is lower.
    assert!(out.energy < -0.45);
}

#[test]
fn the_hartree_map_of_many_densities_has_the_bits_of_one_at_a_time() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[3.2, 3.5, 2.9], [3.4, 3.5, 4.3]];
    let integrals = integrals(&ctx, &[1, 1], positions.clone(), 7., 1);
    let solid = crystal(
        &ctx,
        &integrals.basis,
        cubic(7.),
        &[1, 1],
        &positions,
        [1, 1, 1],
    );
    let n = solid.grid.len();
    let mut state = 12345u64;
    let mut random = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let rows: Vec<Vec<f64>> = (0..3).map(|_| (0..n).map(|_| random()).collect()).collect();
    let densities = nalgebra::DMatrix::from_fn(rows.len(), n, |b, g| rows[b][g]);
    let many = solid.hartree_mean_rows(&densities).unwrap().unwrap();
    for (b, row) in rows.iter().enumerate() {
        let (v, u) = solid.hartree_pair(row).unwrap();
        for g in 0..n {
            let one = (v[g] + u[g]) * 0.5;
            assert_eq!(many[(b, g)].to_bits(), one.to_bits(), "row {b} point {g}");
        }
    }
}

#[test]
fn the_periodic_hartree_adjoint_is_the_transpose_of_the_map() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[4.2, 4.5, 3.9], [4.4, 4.5, 5.3]];
    let integrals = integrals(&ctx, &[1, 1], positions.clone(), 9., 1);
    let solid = crystal(
        &ctx,
        &integrals.basis,
        cubic(9.),
        &[1, 1],
        &positions,
        [1, 1, 1],
    );
    let n = solid.grid.len();
    let w = &solid.grid.weight;
    let mut state = 12345u64;
    let mut random = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
    };
    let (a, b): (Vec<f64>, Vec<f64>) = (0..n).map(|_| (random(), random())).unzip();
    let (map_a, _) = solid.hartree_pair(&a).unwrap();
    let (_, adjoint_b) = solid.hartree_pair(&b).unwrap();
    // (b, W M a) = (a, W M^T-adjoint(b)).
    let left: f64 = (0..n).map(|g| w[g] * b[g] * map_a[g]).sum();
    let right: f64 = (0..n).map(|g| w[g] * a[g] * adjoint_b[g]).sum();
    println!("left {left:e} right {right:e}");
    assert!(
        (left - right).abs() < 1e-9 * left.abs().max(1.),
        "{left} {right}"
    );
}

fn h2_cell(a: f64, positions: Vec<[f64; 3]>, functional: &str) -> Problem {
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions,
        cell: [[a, 0., 0.], [0., a, 0.], [0., 0., a]],
        spec: r#"{"name":"NAO","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.to_string(),
        options: Options {
            functional: functional.into(),
            ..Default::default()
        },
    }
}

/// The same basis as one function per hydrogen with its wall at 4.5 Bohr (fewer lattice images
/// and grid work), for the central-difference checks of the costlier routes.
fn confined(mut problem: Problem) -> Problem {
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace(
            "\"onset\":4.0,\"width\":2.0,\"wall_radius\":6.0",
            "\"onset\":3.0,\"width\":1.5,\"wall_radius\":4.5",
        );
    problem
}

/// A hydrogen molecule along z centered in the cube (the 16 operations of the molecule in the
/// cube), solved with the crystal symmetry. Displacing one atom along z keeps eight of them.
fn h2_along_z(a: f64, half_bond: f64, functional: &str) -> Problem {
    let c = a / 2.;
    let mut p = h2_cell(
        a,
        vec![[c, c, c - half_bond], [c, c, c + half_bond]],
        functional,
    );
    p.options.symmetry = true;
    p
}

fn analytic_against_central_difference(problem: &Problem, tolerance: f64) {
    analytic_against_central_difference_step(problem, tolerance, 1e-3);
}

fn analytic_against_central_difference_step(problem: &Problem, tolerance: f64, step: f64) {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (_, analytic) = run::<f64>(&ctx, problem, true, false).unwrap();
    let analytic = analytic.unwrap().forces;
    // One component of the first atom by central differences.
    let mut energies = [0.; 2];
    for (s, sign) in [1., -1.].iter().enumerate() {
        let mut p = problem.clone();
        p.positions[0][2] += sign * step;
        energies[s] = solve::<f64>(&ctx, &p).unwrap().energy;
    }
    let fd = -(energies[0] - energies[1]) / (2. * step);
    println!("analytic {} fd {fd}", analytic[0][2]);
    assert!((analytic[0][2] - fd).abs() < tolerance);
    for k in 0..3 {
        assert!(
            (analytic[0][k] + analytic[1][k]).abs() < 1e-6,
            "translation invariance"
        );
    }
}

#[test]
fn analytic_crystal_forces_of_h2_follow_the_central_differences() {
    // The full six-component table agreed with the central differences to 3e-7 Ha/Bohr.
    analytic_against_central_difference(&h2_along_z(8., 0.6, "lda"), 1e-5);
}

#[test]
fn analytic_gga_crystal_forces_follow_the_central_differences() {
    analytic_against_central_difference(&h2_along_z(8., 0.6, "pbe"), 1e-5);
}

#[test]
fn analytic_meta_gga_crystal_forces_follow_the_central_differences() {
    // A 7 Bohr cell keeps the meta-GGA check short.
    analytic_against_central_difference(&h2_along_z(7., 0.6, "r2scan"), 1e-5);
}

#[test]
fn analytic_scalar_relativistic_crystal_forces_follow_the_central_differences() {
    // The atomic ZORA kernel of every atom image moves with its atom. Hydrogen's kernel differs
    // from one by 1e-6 only, so this checks that the route runs and stays consistent; the kernel
    // derivative itself is checked on a heavy molecule (copper hydride, `atom_centered_forces`).
    let mut problem = h2_cell(8., vec![[3.6, 4.1, 3.4], [4.0, 4.2, 4.6]], "lda");
    problem.spec = problem.spec.replace(
        "\"integration_level\":0",
        "\"integration_level\":0,\"relativity\":\"scalar\"",
    );
    analytic_against_central_difference(&problem, 1e-5);
}

#[test]
fn a_ghost_in_a_crystal_has_no_charge_and_a_force_that_follows_the_central_differences() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = h2_cell(7., vec![[3.5, 3.5, 2.8], [3.5, 3.5, 4.3]], "lda");
    problem.ghosts = vec![false, true];
    problem.options.moment = Some(1.);
    let (output, analytic) = run::<f64>(&ctx, &problem, true, false).unwrap();
    // One electron: the ghost brings none, the energy is a hydrogen atom's (below the lone atom's
    // by the basis-set superposition error only).
    assert!(
        (output.grid_electrons - 1.).abs() < 1e-6,
        "{}",
        output.grid_electrons
    );
    let analytic = analytic.unwrap().forces;
    let mut energies = [0.; 2];
    for (s, sign) in [1., -1.].iter().enumerate() {
        let mut p = problem.clone();
        p.positions[1][2] += sign * 2e-3;
        energies[s] = solve::<f64>(&ctx, &p).unwrap().energy;
    }
    let fd = -(energies[0] - energies[1]) / 4e-3;
    println!("ghost force analytic {} fd {fd}", analytic[1][2]);
    assert!(analytic[1][2].abs() > 1e-5);
    assert!((analytic[1][2] - fd).abs() < 1e-5);
    assert!((analytic[0][2] + analytic[1][2]).abs() < 1e-6);
}

#[test]
fn analytic_crystal_forces_with_a_k_mesh_follow_the_central_differences() {
    let mut problem = h2_cell(7.5, vec![[3.4, 3.9, 3.2], [3.7, 4.0, 4.4]], "lda");
    problem.options.mesh = [2, 1, 1];
    analytic_against_central_difference(&problem, 1e-5);
}

#[test]
fn the_forces_of_a_supercell_chain_are_the_k_mesh_forces_of_its_primitive_cell() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    // A tilted H2 per cell of a chain: four cells at Gamma against the cell at four k-points.
    const CELLS: usize = 4;
    let period = 4.9;
    let mut primitive = confined(h2_cell(12., vec![[0.6, 6.0, 6.0], [2.0, 6.3, 6.0]], "lda"));
    primitive.cell[0][0] = period;
    primitive.options.isolated = [false, true, true];
    let mut supercell = primitive.clone();
    primitive.options.mesh = [CELLS, 1, 1];
    supercell.cell[0][0] = period * CELLS as f64;
    supercell.numbers = [1, 1].repeat(CELLS);
    supercell.positions = (0..CELLS)
        .flat_map(|n| {
            primitive
                .positions
                .iter()
                .map(move |p| [p[0] + period * n as f64, p[1], p[2]])
        })
        .collect();
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mesh = run::<f64>(&ctx, &primitive, true, false).unwrap();
    let big = run::<f64>(&ctx, &supercell, true, false).unwrap();
    assert!(mesh.0.converged && big.0.converged);
    let (cell, forces) = (mesh.1.unwrap().forces, big.1.unwrap().forces);
    // The bond is compressed: the two atoms of a cell push apart, the same in every cell.
    assert!(cell[0][0] < -1e-3 && cell[1][0] > 1e-3, "{cell:?}");
    let worst = (0..2 * CELLS)
        .flat_map(|a| (0..3).map(move |k| (a, k)))
        .map(|(a, k)| (forces[a][k] - cell[a % 2][k]).abs())
        .fold(0., f64::max);
    println!(
        "energy {} {} force {cell:?} worst {worst}",
        mesh.0.energy, big.0.energy
    );
    assert!((big.0.energy - CELLS as f64 * mesh.0.energy).abs() < 1e-5);
    assert!(worst < 1e-5);
}

/// One stress component by central differences of the solved energy under a strain.
fn strain_fd(ctx: &Context, problem: &Problem, i: usize, j: usize, step: f64) -> f64 {
    let mut energies = [0.; 2];
    for (s, sign) in [1., -1.].iter().enumerate() {
        let mut e = [[0.; 3]; 3];
        if i == j {
            e[i][i] = sign * step;
        } else {
            e[i][j] = sign * step / 2.;
            e[j][i] = sign * step / 2.;
        }
        let apply = |v: [f64; 3]| -> [f64; 3] {
            std::array::from_fn(|a| v[a] + (0..3).map(|b| e[a][b] * v[b]).sum::<f64>())
        };
        let mut p = problem.clone();
        p.positions = problem.positions.iter().map(|v| apply(*v)).collect();
        p.cell = [
            apply(problem.cell[0]),
            apply(problem.cell[1]),
            apply(problem.cell[2]),
        ];
        energies[s] = solve::<f64>(ctx, &p).unwrap().energy;
    }
    let a = problem.cell[0][0];
    (energies[0] - energies[1]) / (2. * step * a * a * a)
}

fn analytic_stress_component(i: usize, j: usize) {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    // A compressed cell, so that the stress is large against the tolerance.
    // The shear stays on the asymmetric molecule (no operation); the normal stress on the molecule
    // along z.
    let problem = if i == j {
        confined(h2_along_z(5., 0.6, "lda"))
    } else {
        confined(h2_cell(5., vec![[2.1, 2.6, 1.9], [2.5, 2.7, 3.1]], "lda"))
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (_, analytic) = run::<f64>(&ctx, &problem, false, true).unwrap();
    let sigma = analytic.unwrap().stress;
    let fd = strain_fd(&ctx, &problem, i, j, 1e-4);
    println!("sigma[{i}][{j}] analytic {} fd {fd}", sigma[i][j]);
    assert!((sigma[i][j] - fd).abs() < 2e-6 + 1e-3 * fd.abs(), "{i}{j}");
}

#[test]
fn analytic_crystal_normal_stress_of_h2_follows_the_central_differences() {
    analytic_stress_component(0, 0);
}

#[test]
fn analytic_crystal_shear_stress_of_h2_follows_the_central_differences() {
    analytic_stress_component(1, 2);
}

#[test]
fn the_float32_crystal_forces_and_stress_follow_the_float64_ones() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let mut problem = h2_along_z(5., 0.6, "lda");
    problem.options.tolerance = 1e-5;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = run::<f64>(&ctx, &problem, true, true).unwrap().1.unwrap();
    let narrow = run::<f32>(&ctx, &problem, true, true).unwrap().1.unwrap();
    for k in 0..3 {
        println!(
            "force {k} f64 {} f32 {}",
            wide.forces[0][k], narrow.forces[0][k]
        );
        assert!((wide.forces[0][k] - narrow.forces[0][k]).abs() < 2e-3);
        for l in 0..3 {
            println!(
                "stress {k}{l} f64 {} f32 {}",
                wide.stress[k][l], narrow.stress[k][l]
            );
            assert!((wide.stress[k][l] - narrow.stress[k][l]).abs() < 5e-5);
        }
    }
}

#[test]
fn analytic_crystal_forces_of_two_neon_atoms_with_zora_follow_the_central_differences() {
    // Two atoms with a full basis space (the density matrix is the inverse overlap) and a ZORA
    // kernel: the force reads the orbitals of the converged Fock matrix, not of its damped
    // average (the SCF loop's commutator cannot tell them apart when every band is filled).
    let mut problem = h2_cell(7.5, vec![[3.75, 3.75, 2.4], [3.75, 3.75, 5.0]], "lda");
    problem.options.symmetry = true;
    problem.numbers = vec![10, 10];
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace(
            "\"integration_level\":0",
            "\"integration_level\":0,\"relativity\":\"scalar\"",
        );
    analytic_against_central_difference(&problem, 1e-5);
}

#[test]
fn the_scaled_zora_correction_of_a_zinc_atom_in_a_cell_is_the_molecular_one() {
    // A scalar-relativistic atom in a large cell: the correction is positive (unscaled ZORA
    // overbinds the core), lifts the 1s level most, and matches the isolated atom's 8.80 Ha
    // (`atom_centered_forces`, SZ, level 0) to the cell and grid differences.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = h2_cell(12., vec![[6., 6., 6.]], "lda");
    problem.numbers = vec![30];
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace(
            "\"integration_level\":0",
            "\"integration_level\":0,\"relativity\":\"scalar\"",
        );
    let output = solve::<f64>(&ctx, &problem).unwrap();
    let scaled = output.scaled_zora.expect("a scalar-relativistic basis");
    println!("correction {:.4}", scaled.correction);
    assert!(
        scaled.correction > 7. && scaled.correction < 10.5,
        "{}",
        scaled.correction
    );
    let lift: Vec<f64> = scaled.eigenvalues[0]
        .iter()
        .zip(&output.eigenvalues[0])
        .map(|(s, e)| s - e)
        .collect();
    assert!(lift.iter().all(|l| *l >= 0.) && lift[0] > 1.);
}

#[test]
fn a_hybrid_crystal_of_an_isolated_molecule_has_the_molecular_hybrid_energy() {
    // The exchange of an isolated hole needs the Madelung term of the lattice (about 0.1 Ha for
    // two electrons in a 14 bohr cube without it).
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[5.5, 5.5, 4.8], [5.5, 5.5, 6.2]];
    let integrals = integrals(&ctx, &[1, 1], positions.clone(), 11., 0);
    let state = integrals
        .kohn_sham(
            "pbe0",
            [1, 1],
            false,
            &ScfOptions {
                tolerance: 1e-10,
                ..Default::default()
            },
        )
        .unwrap();
    let molecule = state.electronic_energy + integrals.nuclear;
    let solid = crystal(
        &ctx,
        &integrals.basis,
        cubic(11.),
        &[1, 1],
        &positions,
        [1, 1, 1],
    );
    let out = solid
        .solve(&Options {
            functional: "pbe0".into(),
            ..Default::default()
        })
        .unwrap();
    println!(
        "molecule {molecule:.8} crystal {:.8} exchange {:.6}",
        out.energy, out.exact_exchange
    );
    assert!(out.converged && out.exact_exchange < -0.1);
    assert!(
        (out.energy - molecule).abs() < 5e-3,
        "the uncorrected periodic exchange is off by about 0.1 Ha"
    );
}

#[test]
fn analytic_hybrid_crystal_forces_follow_the_central_differences() {
    let mut problem = confined(h2_cell(4.5, vec![[1.9, 2.3, 1.7], [2.3, 2.4, 2.8]], "pbe0"));
    problem.spec = problem.spec.replace(
        "\"n_zeta\":2,\"n_polarization\":1",
        "\"n_zeta\":1,\"n_polarization\":0",
    );
    problem.options.tolerance = 1e-7;
    analytic_against_central_difference(&problem, 1e-5);
}

#[test]
fn analytic_hybrid_crystal_stress_follows_the_central_differences() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let mut problem = confined(h2_cell(4., vec![[1.6, 2.0, 1.4], [2.0, 2.1, 2.5]], "pbe0"));
    problem.spec = problem.spec.replace(
        "\"n_zeta\":2,\"n_polarization\":1",
        "\"n_zeta\":1,\"n_polarization\":0",
    );
    problem.options.tolerance = 1e-7;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (_, analytic) = run::<f64>(&ctx, &problem, false, true).unwrap();
    let sigma = analytic.unwrap().stress;
    let fd = strain_fd(&ctx, &problem, 0, 0, 1e-4);
    println!("sigma[0][0] analytic {} fd {fd}", sigma[0][0]);
    assert!((sigma[0][0] - fd).abs() < 2e-6 + 1e-3 * fd.abs());
}

fn float32_hybrid_problem() -> Problem {
    let mut problem = h2_cell(4., vec![[1.6, 2.0, 1.4], [2.0, 2.1, 2.5]], "pbe0");
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":500");
    problem.options.tolerance = 1e-3;
    problem
}

#[test]
fn the_float32_hybrid_crystal_forces_follow_the_float64_ones() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let problem = float32_hybrid_problem();
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = run::<f64>(&ctx, &problem, true, false).unwrap().1.unwrap();
    let narrow = run::<f32>(&ctx, &problem, true, false).unwrap().1.unwrap();
    for k in 0..3 {
        println!(
            "force {k} f64 {} f32 {}",
            wide.forces[0][k], narrow.forces[0][k]
        );
        assert!((wide.forces[0][k] - narrow.forces[0][k]).abs() < 3e-3);
    }
}

#[test]
fn the_float32_hybrid_crystal_stress_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    // One helium atom: the stress of a cubic cell is a scalar, and the single pair potential of
    // the one-function basis keeps the test short.
    let mut problem = float32_hybrid_problem();
    problem.numbers = vec![2];
    problem.positions = vec![[2., 2., 2.]];
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let wide = run::<f64>(&ctx, &problem, false, true).unwrap().1.unwrap();
    let narrow = run::<f32>(&ctx, &problem, false, true).unwrap().1.unwrap();
    for k in 0..3 {
        println!(
            "stress {k}{k} f64 {} f32 {}",
            wide.stress[k][k], narrow.stress[k][k]
        );
        for l in 0..3 {
            assert!((wide.stress[k][l] - narrow.stress[k][l]).abs() < 1e-4);
        }
    }
}

#[test]
fn a_hybrid_on_a_mesh_is_the_folded_supercell_and_has_no_force_on_a_symmetric_atom() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let mut problem = h2_cell(3.6, vec![[1.8, 1.8, 1.8]], "pbe0");
    problem.numbers = vec![2];
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":150");
    problem.options.tolerance = 1e-3;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let atom = integrals(&ctx, &[2], vec![[1.8, 1.8, 1.8]], 3.6, 0);
    let state = atom
        .kohn_sham("pbe0", [1, 1], false, &ScfOptions::default())
        .unwrap();
    let isolated = state.electronic_energy + atom.nuclear;
    let gamma = run::<f64>(&ctx, &problem, true, false).unwrap();
    problem.options.mesh = [2, 1, 1];
    let mesh = run::<f64>(&ctx, &problem, true, false).unwrap();
    println!(
        "gamma {} mesh {} isolated {isolated}",
        gamma.0.energy, mesh.0.energy
    );
    // The exchange hole of a 5.5 bohr cell sampled at Gamma is far from the isolated atom's; the
    // two k-points sample a cell of twice the size and come closer to the isolated atom, and
    // the lone atom feels no force.
    assert!(gamma.0.converged && mesh.0.converged);
    assert!((mesh.0.energy - isolated).abs() < (gamma.0.energy - isolated).abs());
    let f = mesh.1.unwrap().forces;
    assert!(f.len() == 1 && f[0].iter().all(|c| c.abs() < 1e-5));
}

#[test]
fn a_screened_hybrid_crystal_converges_to_the_molecular_hse06_energy_with_the_cell() {
    // The short-range kernel is integrable: the periodic sum needs no isolated-hole term, and
    // the images of the pair densities only matter while `omega L` is small (`omega = 0.11`), so
    // the error of the cell falls steadily with its size.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = integrals(
        &ctx,
        &[1, 1],
        vec![[4.6, 4.6, 3.9], [4.6, 4.6, 5.3]],
        9.2,
        0,
    );
    let options = ScfOptions {
        tolerance: 1e-8,
        ..Default::default()
    };
    let state = integrals
        .kohn_sham("hse06", [1, 1], false, &options)
        .unwrap();
    let molecule = state.electronic_energy + integrals.nuclear;
    let mut errors = vec![];
    for a in [8., 12.] {
        let c = a / 2.;
        let positions = vec![[c, c, c - 0.7], [c, c, c + 0.7]];
        let at_cell = self::integrals(&ctx, &[1, 1], positions.clone(), a, 0);
        let solid = crystal(
            &ctx,
            &at_cell.basis,
            cubic(a),
            &[1, 1],
            &positions,
            [1, 1, 1],
        );
        let out = solid
            .solve(&Options {
                functional: "hse06".into(),
                tolerance: 1e-7,
                ..Default::default()
            })
            .unwrap();
        assert!(out.converged && out.exact_exchange < -0.1);
        errors.push(out.energy - molecule);
    }
    println!("molecule {molecule:.8}; cell 8, 12 bohr: E_crystal - E_molecule = {errors:?} Ha");
    assert!(errors[1].abs() < errors[0].abs() / 2.);
}

#[test]
fn analytic_screened_hybrid_crystal_forces_follow_the_central_differences() {
    let mut problem = confined(h2_cell(
        4.5,
        vec![[1.9, 2.3, 1.7], [2.3, 2.4, 2.8]],
        "hse06",
    ));
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":900");
    problem.options.tolerance = 1e-9;
    // The semilocal HSE06 energy has a bend at the reduced gradient 1 (a slope jump of 5e-4, see
    // `hole_parameters`), so its energy along an atom displacement carries a roughness of about
    // 1e-8 Ha: a central difference with a step of 5e-4 or 1e-3 Bohr is off by 2.8e-5 and
    // 2.4e-5 Ha/Bohr and one of 4e-3 Bohr by 4e-6 (PBE0, which has no bend, 6e-7 at any step).
    analytic_against_central_difference_step(&problem, 1e-5, 4e-3);
}

#[test]
fn analytic_screened_hybrid_crystal_stress_follows_the_central_differences() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let mut problem = confined(h2_cell(
        3.6,
        vec![[1.4, 1.8, 1.2], [1.8, 1.9, 2.3]],
        "hse06",
    ));
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":700");
    problem.options.tolerance = 1e-5;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (_, analytic) = run::<f64>(&ctx, &problem, false, true).unwrap();
    let sigma = analytic.unwrap().stress;
    let fd = strain_fd(&ctx, &problem, 0, 0, 1e-4);
    println!("sigma[0][0] analytic {} fd {fd}", sigma[0][0]);
    assert!((sigma[0][0] - fd).abs() < 2e-6 + 1e-3 * fd.abs());
}

#[test]
fn the_hybrid_crystal_energy_converges_to_the_molecule_as_the_cell_grows() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let molecular = vec![[5.5, 5.5, 4.8], [5.5, 5.5, 6.2]];
    let integrals = integrals(&ctx, &[1, 1], molecular, 11., 0);
    let state = integrals
        .kohn_sham("pbe0", [1, 1], false, &ScfOptions::default())
        .unwrap();
    let molecule = state.electronic_energy + integrals.nuclear;
    let mut errors = vec![];
    for a in [7., 10.] {
        let c = a / 2.;
        let positions = vec![[c, c, c - 0.7], [c, c, c + 0.7]];
        let at_cell = self::integrals(&ctx, &[1, 1], positions.clone(), a, 0);
        let solid = crystal(
            &ctx,
            &at_cell.basis,
            cubic(a),
            &[1, 1],
            &positions,
            [1, 1, 1],
        );
        let out = solid
            .solve(&Options {
                functional: "pbe0".into(),
                tolerance: 1e-7,
                ..Default::default()
            })
            .unwrap();
        errors.push((out.energy - molecule).abs());
    }
    println!("cell 7, 10 bohr: |E_crystal - E_molecule| = {errors:?} Ha");
    assert!(errors[0] > 4. * errors[1] && errors[1] < 1e-2);
}

#[test]
fn the_periodic_hartree_adjoint_is_the_transpose_of_the_map_for_both_kernels() {
    use mandacaru_molecular::atom_centered::periodic::ewald::Electrostatics;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let positions = vec![[1.9, 2.3, 1.7], [2.3, 2.4, 2.8]];
    let integrals = integrals(&ctx, &[1, 1], positions.clone(), 4.5, 0);
    let solid = crystal(
        &ctx,
        &integrals.basis,
        cubic(4.5),
        &[1, 1],
        &positions,
        [1, 1, 1],
    );
    let grid = &solid.grid;
    let lmax = 6;
    let smooth = |shift: f64, wave: f64| -> Vec<f64> {
        grid.points
            .iter()
            .map(|p| {
                (-0.3 * ((p[0] - 2. - shift).powi(2) + (p[1] - 2.).powi(2) + (p[2] - 2.2).powi(2)))
                    .exp()
                    * (1. + (wave * p[0]).sin() * 0.3)
            })
            .collect()
    };
    let (rho, sigma) = (smooth(0.1, 1.3), smooth(-0.2, 0.7));
    let dot =
        |a: &[f64], b: &[f64]| -> f64 { (0..a.len()).map(|g| grid.weight[g] * a[g] * b[g]).sum() };
    for omega in [None, Some(0.11)] {
        let es = match omega {
            None => Electrostatics::<f64>::new(grid, lmax, &[0., 0.]).unwrap(),
            Some(w) => Electrostatics::<f64>::screened(grid, lmax, w).unwrap(),
        };
        let forward = dot(&sigma, &es.hartree(grid, &rho).unwrap());
        let backward = dot(&rho, &es.hartree_adjoint(grid, &sigma).unwrap());
        println!("omega {omega:?}: <s, H r> {forward:.12} <r, A s> {backward:.12}");
        assert!((forward - backward).abs() < 1e-9 * forward.abs().max(1.));
    }
}

#[test]
fn rvv10_on_a_crystal_binds_helium_atoms_more_than_pbe_and_is_periodic() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = h2_cell(4., vec![[2., 2., 2.]], "pbe");
    problem.numbers = vec![2];
    problem.spec = problem.spec.replace(
        "\"n_zeta\":2,\"n_polarization\":1",
        "\"n_zeta\":1,\"n_polarization\":0",
    );
    problem.options.tolerance = 1e-6;
    problem.options.nonlocal_reach = 4.;
    let plain = run::<f64>(&ctx, &problem, false, false).unwrap().0.energy;
    problem.options.functional = "pbe+rvv10".into();
    let nonlocal = run::<f64>(&ctx, &problem, false, false).unwrap().0.energy;
    println!("pbe {plain} pbe+rvv10 {nonlocal}");
    assert!((nonlocal - plain).abs() > 1e-4 && (nonlocal - plain).abs() < 0.2);
}

#[test]
fn analytic_rvv10_crystal_stress_follows_the_central_differences() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = h2_cell(4., vec![[2., 2., 2.]], "pbe+rvv10");
    problem.numbers = vec![2];
    problem.spec = problem.spec.replace(
        "\"n_zeta\":2,\"n_polarization\":1",
        "\"n_zeta\":1,\"n_polarization\":0",
    );
    problem.options.tolerance = 1e-6;
    problem.options.nonlocal_reach = 3.;
    let (_, analytic) = run::<f64>(&ctx, &problem, false, true).unwrap();
    let sigma = analytic.unwrap().stress;
    let fd = strain_fd(&ctx, &problem, 0, 0, 1e-4);
    println!("sigma[0][0] analytic {} fd {fd}", sigma[0][0]);
    assert!((sigma[0][0] - fd).abs() < 1e-5 + 1e-3 * fd.abs());
}

#[test]
fn the_rvv10_pair_force_and_virial_of_a_frozen_density_follow_the_central_differences() {
    // The explicit pair derivative of the crystal rVV10 term: with the density, its gradient and
    // the weights fixed, the points ride with their atoms (the offsets are fixed), so the energy
    // of the pair sum depends on the atom positions and the strain only through the kernel's
    // distances. (The same terms with the self-consistent density are checked through the stress
    // of a helium crystal; a hydrogen-molecule force check took 44 s and agreed to 8e-7.)
    use mandacaru_molecular::atom_centered::periodic::nonlocal::{evaluate, pair_derivatives};
    let b = mandacaru_models::functional("pbe+rvv10")
        .unwrap()
        .nonlocal_b
        .unwrap();
    let count = 240;
    let owner: Vec<usize> = (0..count).map(|g| g % 2).collect();
    let offset: Vec<[f64; 3]> = (0..count)
        .map(|g| {
            let t = g as f64;
            [
                1.3 * (1.7 * t).sin(),
                1.1 * (2.3 * t + 1.).cos(),
                1.2 * (0.9 * t + 2.).sin(),
            ]
        })
        .collect();
    let weight: Vec<f64> = (0..count).map(|g| 0.3 + 0.1 * (g as f64).sin()).collect();
    let n: Vec<f64> = (0..count)
        .map(|g| 0.05 + 0.04 * (1. + (3.1 * g as f64).sin()))
        .collect();
    let sigma: Vec<f64> = (0..count)
        .map(|g| 0.01 + 0.005 * (1.7 * g as f64).cos())
        .collect();
    let at = |x: f64, scale: f64| -> (Cell, Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let centers = [[1., 1.2, 1.1], [2.9 + x, 2.6, 3.1]].map(|c| c.map(|v| v * scale));
        let points = (0..count)
            .map(|g| std::array::from_fn(|k| centers[owner[g]][k] + offset[g][k]))
            .collect();
        let cell = Cell::new([
            [4. * scale, 0., 0.],
            [0., 4.5 * scale, 0.],
            [0., 0., 5. * scale],
        ])
        .unwrap();
        (cell, points, centers.to_vec())
    };
    let energy = |x: f64, scale: f64| -> f64 {
        let (cell, points, _) = at(x, scale);
        evaluate::<f64>(&points, &weight, (&n, &sigma), (b, 1e-12), (&cell, 3.)).energy
    };
    let (cell, points, centers) = at(0., 1.);
    let (force, virial) = pair_derivatives::<f64>(
        &points,
        &weight,
        (&n, &sigma),
        (b, 1e-12),
        (&cell, 3.),
        (&owner, &centers),
    );
    let h = 1e-5;
    let fd_force = (energy(h, 1.) - energy(-h, 1.)) / (2. * h);
    let fd_trace = (energy(0., 1. + h) - energy(0., 1. - h)) / (2. * h);
    let trace: f64 = (0..3).map(|a| virial[a][a]).sum();
    println!(
        "force analytic {} fd {fd_force}; virial trace {trace} fd {fd_trace}",
        force[3]
    );
    assert!(fd_force.abs() > 1e-6 && fd_trace.abs() > 1e-6);
    assert!((force[3] - fd_force).abs() < 1e-8 + 1e-6 * fd_force.abs());
    assert!((trace - fd_trace).abs() < 1e-8 + 1e-6 * fd_trace.abs());
}

#[test]
fn the_crystal_model_reproduces_the_hartree_fock_energy_of_the_solution() {
    use mandacaru_molecular::atom_centered::periodic::driver::quantum_model;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = h2_cell(6., vec![[2.7, 3., 2.5], [3.3, 3., 3.5]], "hf");
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":900");
    problem.options.tolerance = 1e-9;
    let (model, energy) = quantum_model::<f64>(&ctx, &problem).unwrap();
    let m = model.m;
    let two = model.two_body("test").unwrap();
    let h = |p: usize, q: usize| model.one.as_slice()[p * m + q].re;
    let occupied = model.particles[0];
    let mut e = model.constant;
    for i in 0..occupied {
        e += 2. * h(i, i);
        for j in 0..occupied {
            e += 2. * two.get(i, j, i, j).re - two.get(i, j, j, i).re;
        }
    }
    println!("m {m} model determinant {e:.10} scf {energy:.10}");
    assert_eq!(model.particles, [1, 1]);
    assert!((e - energy).abs() < 1e-6, "{e} vs {energy}");
    // The two-body tensor has the symmetries of a real Hamiltonian: <pq|rs> = <qp|sr>.
    for (p, q, r, s) in [(0, 1, 0, 1), (0, 0, 1, 1), (0, 1, 1, 0)] {
        assert!((two.get(p, q, r, s) - two.get(q, p, s, r)).norm() < 1e-8);
    }
}

#[test]
fn the_float32_screened_hybrid_crystal_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = float32_hybrid_problem();
    problem.options.functional = "hse06".into();
    let wide = run::<f64>(&ctx, &problem, true, false).unwrap();
    let narrow = run::<f32>(&ctx, &problem, true, false).unwrap();
    println!("energy f64 {} f32 {}", wide.0.energy, narrow.0.energy);
    assert!(wide.0.converged && narrow.0.converged);
    assert!((wide.0.energy - narrow.0.energy).abs() < 2e-3);
    let (fw, fn_) = (wide.1.unwrap().forces, narrow.1.unwrap().forces);
    for k in 0..3 {
        println!("force {k} f64 {} f32 {}", fw[0][k], fn_[0][k]);
        assert!((fw[0][k] - fn_[0][k]).abs() < 3e-3);
    }
}

#[test]
fn the_float32_screened_hybrid_crystal_stress_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = float32_hybrid_problem();
    problem.options.functional = "hse06".into();
    problem.numbers = vec![2];
    problem.positions = vec![[2., 2., 2.]];
    let wide = run::<f64>(&ctx, &problem, false, true).unwrap().1.unwrap();
    let narrow = run::<f32>(&ctx, &problem, false, true).unwrap().1.unwrap();
    for k in 0..3 {
        println!(
            "stress {k}{k} f64 {} f32 {}",
            wide.stress[k][k], narrow.stress[k][k]
        );
        for l in 0..3 {
            assert!((wide.stress[k][l] - narrow.stress[k][l]).abs() < 1e-4);
        }
    }
}

#[test]
fn the_float32_rvv10_crystal_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = h2_cell(4., vec![[2., 2., 2.]], "pbe+rvv10");
    problem.numbers = vec![2];
    problem.spec = problem.spec.replace(
        "\"n_zeta\":2,\"n_polarization\":1",
        "\"n_zeta\":1,\"n_polarization\":0",
    );
    problem.options.tolerance = 1e-4;
    problem.options.nonlocal_reach = 3.;
    let wide = run::<f64>(&ctx, &problem, false, true).unwrap();
    let narrow = run::<f32>(&ctx, &problem, false, true).unwrap();
    println!(
        "energy f64 {} f32 {}; stress xx f64 {} f32 {}",
        wide.0.energy,
        narrow.0.energy,
        wide.1.as_ref().unwrap().stress[0][0],
        narrow.1.as_ref().unwrap().stress[0][0]
    );
    assert!(wide.0.converged && narrow.0.converged);
    assert!((wide.0.energy - narrow.0.energy).abs() < 2e-3);
    let (a, b) = (wide.1.unwrap().stress, narrow.1.unwrap().stress);
    for k in 0..3 {
        assert!((a[k][k] - b[k][k]).abs() < 2e-4);
    }
}

#[test]
fn analytic_rvv10_crystal_force_follows_the_central_differences_through_the_scf() {
    // The self-consistent force of a hydrogen molecule with the rVV10 pair sum (reach 2.5 Bohr),
    // in a cell small enough and on a grid coarse enough to run in seconds.
    let mut problem = h2_cell(4., vec![[1.6, 2.0, 1.4], [2.0, 2.1, 2.5]], "pbe+rvv10");
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":150");
    problem.options.tolerance = 1e-5;
    problem.options.nonlocal_reach = 2.5;
    analytic_against_central_difference(&problem, 2e-5);
}

fn symmetric_h2(axis: usize, symmetry: bool) -> Problem {
    // A hydrogen molecule along `axis` centered in a cubic cell on a 2x2x2 mesh.
    let c = 1.8;
    let mut p = h2_cell(3.6, vec![[c; 3], [c; 3]], "pbe");
    p.positions[0][axis] -= 0.7;
    p.positions[1][axis] += 0.7;
    p.spec = p.spec.replace("\"points\":2000", "\"points\":300");
    p.options.mesh = [2, 2, 2];
    p.options.tolerance = 1e-7;
    p.options.symmetry = symmetry;
    p
}

#[test]
fn a_symmetric_h2_crystal_has_the_energy_of_the_full_mesh_to_the_grid_floor() {
    // The grid is made invariant under the 16 operations of the molecule in the cube and the
    // density is averaged over them. The atom-centered grid of the plain run is not symmetric, so
    // the two differ by the grid's own symmetry error, which the same molecule turned along x
    // measures.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let started = std::time::Instant::now();
    let reduced = solve::<f64>(&ctx, &symmetric_h2(2, true)).unwrap();
    let reduced_time = started.elapsed();
    let started = std::time::Instant::now();
    let full = solve::<f64>(&ctx, &symmetric_h2(2, false)).unwrap();
    println!(
        "seconds: symmetric {reduced_time:?} full {:?}",
        started.elapsed()
    );
    let turned = solve::<f64>(&ctx, &symmetric_h2(0, false)).unwrap();
    let floor = (full.energy - turned.energy).abs();
    let error = (full.energy - reduced.energy).abs();
    println!(
        "full {} symmetric {} turned {} floor {floor:e} error {error:e} operations {}",
        full.energy, reduced.energy, turned.energy, reduced.symmetry_operations
    );
    assert!(full.converged && reduced.converged);
    assert!(reduced.symmetry_operations == 16 && full.symmetry_operations == 1);
    assert!(error < 3. * floor + 1e-6);
}

fn basis_of(ctx: &Context, problem: &Problem) -> Basis {
    let geometry = Geometry::new(
        problem.numbers.clone(),
        problem.positions.clone(),
        problem.cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    Basis::build(ctx, &geometry, &problem.spec).unwrap()
}

fn symmetric_solid(ctx: &Context, problem: &Problem) -> Solid<f64> {
    let basis = basis_of(ctx, problem);
    let numbers = problem.numbers.clone();
    let charges: Vec<f64> = numbers.iter().map(|&z| f64::from(z)).collect();
    Solid::<f64>::with_symmetry(
        ctx,
        &basis,
        &Cell::new(problem.cell).unwrap(),
        (&numbers, &charges),
        &problem.positions,
        &levels(&numbers),
        mandacaru_molecular::atom_centered::periodic::lattice::mesh([1, 1, 1]).unwrap(),
        Some((1e-6, &[])),
    )
    .unwrap()
}

/// A density with the symmetry of the crystal: gaussians on every atom of every image.
fn gaussians(solid: &Solid<f64>) -> Vec<f64> {
    let grid = &solid.grid;
    grid.points
        .iter()
        .map(|p| {
            let mut total = 0.;
            for rule in &grid.rules {
                for t in grid
                    .cell
                    .translations_around(std::array::from_fn(|k| p[k] - rule.center[k]), 5.)
                {
                    let d: f64 = (0..3)
                        .map(|k| (p[k] - rule.center[k] - t.vector[k]).powi(2))
                        .sum();
                    total += (-1.3 * d).exp();
                }
            }
            total
        })
        .collect()
}

fn check_symmetric_maps(solid: &Solid<f64>, operations: usize) {
    assert_eq!(solid.symmetry_operations(), operations);
    let table = solid.symmetry_table().unwrap();
    let n = solid.grid.len();
    // Every operation permutes the points and keeps their weights.
    for perm in &table.perm {
        let mut seen = vec![false; n];
        for &q in perm {
            seen[q as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));
        for p in 0..n {
            let (a, b) = (solid.grid.weight[p], solid.grid.weight[perm[p] as usize]);
            assert!((a - b).abs() <= 1e-13 * a.abs().max(1e-3), "weight {a} {b}");
        }
    }
    let rho = gaussians(solid);
    let (v_full, u_full) = solid.hartree_pair(&rho).unwrap();
    let (v_sym, u_sym) = solid.hartree_pair_symmetric(&rho).unwrap().unwrap();
    let scale = v_full.iter().fold(0f64, |a, v| a.max(v.abs()));
    let dv = v_full
        .iter()
        .zip(&v_sym)
        .fold(0f64, |a, (x, y)| a.max((x - y).abs()));
    let du = u_full
        .iter()
        .zip(&u_sym)
        .fold(0f64, |a, (x, y)| a.max((x - y).abs()));
    println!("operations {operations} map {dv:e} adjoint {du:e} scale {scale:e}");
    assert!(dv < 1e-10 * scale, "map {dv:e}");
    assert!(du < 1e-10 * scale, "adjoint {du:e}");
}

#[test]
fn the_symmetric_hartree_map_and_adjoint_equal_the_full_ones_on_a_symmetric_density() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // A molecule in a cube (a point group) and diamond silicon (a non-symmorphic space group).
    let mut h2 = h2_cell(6., vec![[3., 3., 2.3], [3., 3., 3.7]], "lda");
    h2.spec = h2.spec.replace(
        "\"n_zeta\":2,\"n_polarization\":1",
        "\"n_zeta\":1,\"n_polarization\":0",
    );
    check_symmetric_maps(&symmetric_solid(&ctx, &h2), 16);
    let si = silicon(10.26, 0, [1, 1, 1]);
    check_symmetric_maps(&symmetric_solid(&ctx, &si), 48);
}

#[test]
fn the_forces_of_a_symmetric_crystal_are_symmetric() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    // A compressed hydrogen molecule along z: the atoms repel along z, nothing pushes them
    // sideways, and the forces on the two atoms are opposite.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut p = h2_cell(6., vec![[3., 3., 2.5], [3., 3., 3.5]], "lda");
    p.spec = p
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":150");
    p.options.tolerance = 1e-8;
    let (plain, plain_forces) = run::<f64>(&ctx, &p, true, false).unwrap();
    p.options.symmetry = true;
    let (out, forces) = run::<f64>(&ctx, &p, true, false).unwrap();
    let (forces, plain_forces) = (forces.unwrap().forces, plain_forces.unwrap().forces);
    println!(
        "operations {} energy {} plain {} forces {forces:?} plain {plain_forces:?}",
        out.symmetry_operations, out.energy, plain.energy
    );
    assert_eq!(out.symmetry_operations, 16);
    assert!(forces[0][2] < -0.01 && forces[1][2] > 0.01);
    assert!((forces[0][2] + forces[1][2]).abs() < 1e-8);
    for f in &forces {
        assert!(f[0].abs() < 1e-8 && f[1].abs() < 1e-8, "transverse {f:?}");
    }
    assert!((forces[0][2] - plain_forces[0][2]).abs() < 1e-3);
}

#[test]
fn silicon_with_its_space_group_has_the_energy_of_the_plain_grid() {
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let mut p = silicon(10.26, 0, [1, 1, 1]);
    let started = std::time::Instant::now();
    let plain = solve::<f64>(&ctx, &p).unwrap();
    let plain_time = started.elapsed();
    p.options.symmetry = true;
    let started = std::time::Instant::now();
    let reduced = solve::<f64>(&ctx, &p).unwrap();
    println!(
        "plain {} ({plain_time:?}) symmetric {} ({:?}) operations {}",
        plain.energy,
        reduced.energy,
        started.elapsed(),
        reduced.symmetry_operations
    );
    assert!(plain.converged && reduced.converged);
    assert_eq!(reduced.symmetry_operations, 48);
    assert!((plain.energy - reduced.energy).abs() < 1e-5);
}

#[test]
fn the_float32_symmetric_crystal_follows_the_float64_one() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut p = h2_cell(6., vec![[3., 3., 2.3], [3., 3., 3.7]], "lda");
    p.spec = p
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":150");
    p.options.symmetry = true;
    p.options.tolerance = 1e-5;
    let wide = solve::<f64>(&ctx, &p).unwrap();
    let narrow = solve::<f32>(&ctx, &p).unwrap();
    println!(
        "float64 {:.7} float32 {:.7} operations {}",
        wide.energy, narrow.energy, narrow.symmetry_operations
    );
    assert!(narrow.converged && narrow.symmetry_operations == 16);
    assert!((narrow.energy - wide.energy).abs() < 2e-3);
}

#[test]
fn the_irreducible_k_zone_unfolds_to_the_full_mesh_levels() {
    // A hydrogen molecule on a 2x2x2 mesh: the group maps the points (1/2,0,0) and (0,1/2,0) onto
    // each other, so six of the eight points are solved and the levels of the other two are their
    // copies. The levels, the weights and the Mulliken charges are those of the full mesh.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let reduced = solve::<f64>(&ctx, &symmetric_h2(2, true)).unwrap();
    let full = solve::<f64>(&ctx, &symmetric_h2(2, false)).unwrap();
    assert!(reduced.converged && full.converged);
    assert_eq!(reduced.irreducible_kpoints.len(), 6);
    assert_eq!(full.irreducible_kpoints.len(), 8);
    assert_eq!(reduced.kpoints.len(), 8);
    let weight: f64 = reduced.irreducible_kpoints.iter().map(|k| k.1).sum();
    assert!((weight - 1.).abs() < 1e-12);
    let worst = reduced
        .eigenvalues
        .iter()
        .flatten()
        .zip(full.eigenvalues.iter().flatten())
        .fold(0f64, |w, (a, b)| w.max((a - b).abs()));
    let charge = reduced
        .mulliken_charges
        .iter()
        .zip(&full.mulliken_charges)
        .fold(0f64, |w, (a, b)| w.max((a - b).abs()));
    println!("levels {worst:e} mulliken {charge:e}");
    assert!(worst < 1e-6 && charge < 1e-6);
}

#[test]
fn the_density_of_the_irreducible_k_zone_at_a_point_is_that_of_the_full_mesh() {
    use mandacaru_molecular::atom_centered::periodic::driver::solve_density;
    // The orbitals are those of six of the eight k-points; the density at a point off every
    // symmetry element is the average of the density at its images.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let points = [
        [0.3, 0.7, 1.1],
        [1.7, 0.2, 0.4],
        [2.9, 3.1, 2.2],
        [1.8, 1.8, 1.0],
    ];
    let (reduced, a) = solve_density::<f64>(&ctx, &symmetric_h2(2, true), &points).unwrap();
    let (full, b) = solve_density::<f64>(&ctx, &symmetric_h2(2, false), &points).unwrap();
    assert!(reduced.irreducible_kpoints.len() < full.irreducible_kpoints.len());
    let worst = a[0]
        .iter()
        .zip(&b[0])
        .fold(0f64, |w, (x, y)| w.max((x - y).abs()));
    println!("density {:?} full {:?} worst {worst:e}", a[0], b[0]);
    assert!(b[0].iter().all(|v| *v > 1e-4));
    assert!(worst < 1e-6);
}

fn stretched_h2_mesh(symmetry: bool) -> Problem {
    let mut p = symmetric_h2(2, symmetry);
    p.positions[0][2] -= 0.3;
    p.positions[1][2] += 0.3;
    p
}

#[test]
fn the_forces_and_stress_of_a_symmetric_k_mesh_crystal_are_those_of_the_full_mesh() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    // A stretched hydrogen molecule on a 2x2x2 mesh: the forces and the stress are summed over the
    // irreducible k-points and completed by the group, so the transverse force vanishes, the
    // stress is that of the tetragonal group and both are the full mesh's.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (out, d) = run::<f64>(&ctx, &stretched_h2_mesh(true), true, true).unwrap();
    let (plain, p) = run::<f64>(&ctx, &stretched_h2_mesh(false), true, true).unwrap();
    let (d, p) = (d.unwrap(), p.unwrap());
    println!(
        "forces {:?} plain {:?}\nstress {:?} plain {:?} ({} operations, {} k)",
        d.forces,
        p.forces,
        d.stress,
        p.stress,
        out.symmetry_operations,
        out.irreducible_kpoints.len()
    );
    assert!(out.converged && plain.converged);
    assert!(out.irreducible_kpoints.len() < plain.irreducible_kpoints.len());
    // The atoms (a chain of molecules, 1.6 Bohr from the next image) push each other along z,
    // equally and oppositely.
    assert!(d.forces[0][2].abs() > 0.01);
    assert!((d.forces[0][2] + d.forces[1][2]).abs() < 1e-9);
    for f in &d.forces {
        assert!(f[0].abs() < 1e-9 && f[1].abs() < 1e-9, "transverse {f:?}");
    }
    assert!((d.stress[0][0] - d.stress[1][1]).abs() < 1e-10);
    for (i, row) in d.stress.iter().enumerate() {
        for (j, v) in row.iter().enumerate() {
            if i != j {
                assert!(v.abs() < 1e-10, "off-diagonal {v}");
            }
        }
    }
    for a in 0..2 {
        assert!((d.forces[a][2] - p.forces[a][2]).abs() < 1e-5);
    }
    for i in 0..3 {
        assert!((d.stress[i][i] - p.stress[i][i]).abs() < 1e-7);
    }
}

#[test]
fn the_stress_of_diamond_silicon_is_isotropic_and_its_forces_vanish() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    // The non-symmorphic space group (48 operations, the second atom reached by a translation) on
    // a 2x2x2 mesh of which three points are solved.
    let ctx = Context::new(Some(2), 3 << 30).unwrap();
    let mut p = silicon(10.26, 0, [2, 2, 2]);
    p.options.symmetry = true;
    let started = std::time::Instant::now();
    let (out, d) = run::<f64>(&ctx, &p, true, true).unwrap();
    let d = d.unwrap();
    println!(
        "{:?} s, {} operations, {} k of {}\nforces {:?}\nstress {:?}",
        started.elapsed(),
        out.symmetry_operations,
        out.irreducible_kpoints.len(),
        out.kpoints.len(),
        d.forces,
        d.stress
    );
    assert!(out.converged && out.symmetry_operations == 48);
    assert!(out.irreducible_kpoints.len() < out.kpoints.len());
    for f in &d.forces {
        assert!(f.iter().all(|c| c.abs() < 1e-9), "force {f:?}");
    }
    for i in 0..3 {
        assert!((d.stress[i][i] - d.stress[0][0]).abs() < 1e-10);
        for j in 0..3 {
            if i != j {
                assert!(d.stress[i][j].abs() < 1e-10);
            }
        }
    }
}

#[test]
fn the_space_group_follows_the_atoms_the_labels_and_the_k_list() {
    use mandacaru_molecular::atom_centered::periodic::{
        lattice::{mesh, KPoint},
        symmetry::{Operation, SpaceGroup},
    };
    let cell = cubic(6.);
    let along = |offset: f64| vec![[3., 3., 2.3], [3. + offset, 3., 3.7]];
    let all = |_: &Operation| true;
    let gamma = mesh([1, 1, 1]).unwrap();
    let same = |_: usize, _: usize| true;
    let group = |positions: &[[f64; 3]], same: &dyn Fn(usize, usize) -> bool, k: &[KPoint]| {
        SpaceGroup::detect(&cell, positions, same, k, 1e-6, &all).len()
    };
    // D4h of the molecule in the cube.
    assert_eq!(group(&along(0.), &same, &gamma), 16);
    // Atoms that differ (a moment, a species, a ghost) cannot be exchanged: C4v.
    assert_eq!(group(&along(0.), &|i, j| i == j, &gamma), 8);
    // An atom displaced sideways beyond the tolerance leaves the identity, the mirror through the
    // molecule's plane, the inversion about its middle and the twofold axis along y.
    assert_eq!(group(&along(1e-3), &same, &gamma), 4);
    assert_eq!(group(&along(1e-3), &|i, j| i == j, &gamma), 2);
    // Within the tolerance nothing is lost.
    assert_eq!(group(&along(1e-8), &same, &gamma), 16);
    // A k list that is not invariant keeps only the operations that map it onto itself: a point
    // on x is kept by the 8 operations that keep both the molecule's axis and the x axis.
    let on_x = vec![KPoint {
        fraction: [0.25, 0., 0.],
        weight: 1.,
    }];
    assert_eq!(group(&along(0.), &same, &on_x), 8);
    // The cube with one atom has the 48 operations of Oh.
    assert_eq!(group(&[[3., 3., 3.]], &same, &gamma), 48);
}

#[test]
fn the_shares_of_an_orbit_of_atoms_are_those_of_a_legacy_recomputation() {
    use mandacaru_molecular::atom_centered::periodic::grid::PeriodicGrid;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let problem = h2_cell(6., vec![[3., 3., 2.3], [3., 3., 3.7]], "lda");
    let solid = symmetric_solid(&ctx, &problem);
    let numbers = [1u8, 1];
    let centers: Vec<[f64; 3]> = solid.grid.rules.iter().map(|r| r.center).collect();
    let plain = PeriodicGrid::new(&cubic(6.), &numbers, &centers, &levels(&numbers)).unwrap();
    let key = |g: &PeriodicGrid, p: usize| (g.owner[p], g.node[p], g.direction[p]);
    let table: std::collections::HashMap<_, _> =
        (0..plain.len()).map(|p| (key(&plain, p), p)).collect();
    let (mut worst, mut missing) = (0f64, 0usize);
    for p in 0..solid.grid.len() {
        match table.get(&key(&solid.grid, p)) {
            Some(&q) => worst = worst.max((solid.grid.share[p] - plain.share[q]).abs()),
            None => missing += 1,
        }
    }
    println!(
        "worst share difference {worst:e}, points {} plain {} missing {missing}",
        solid.grid.len(),
        plain.len()
    );
    assert!(worst < 1e-12);
    assert!(missing * 100 < solid.grid.len());
    let volume: f64 = solid.grid.weight.iter().sum();
    let legacy: f64 = plain.weight.iter().sum();
    assert!((volume / legacy - 1.).abs() < 1e-12);
}

#[test]
fn a_shifted_even_mesh_keeps_time_reversal_pairs_and_unit_weight() {
    use mandacaru_molecular::atom_centered::periodic::lattice::{mesh, mesh_with};
    // The even Monkhorst-Pack 2x2x2 mesh sits at (+-1/4, +-1/4, +-1/4): eight points, four
    // time-reversal pairs of weight 1/4. The odd axis of 3x2x1 stays at Gamma.
    let shifted = mesh_with([2, 2, 2], [true; 3]).unwrap();
    assert_eq!(shifted.len(), 4);
    assert!(shifted.iter().all(|k| (k.weight - 0.25).abs() < 1e-15));
    assert!(shifted.iter().all(|k| k
        .fraction
        .iter()
        .all(|f| (f - 0.25).abs() < 1e-15 || (f - 0.75).abs() < 1e-15)));
    let mixed = mesh_with([3, 2, 1], [false, true, false]).unwrap();
    let total: f64 = mixed.iter().map(|k| k.weight).sum();
    assert!((total - 1.).abs() < 1e-14);
    assert_eq!(mesh([3, 2, 1]).unwrap().len(), 4);
}

#[test]
fn an_antiferromagnetic_start_of_a_stretched_molecule_breaks_the_symmetry_below_the_restricted_energy(
) {
    // H2 stretched to 4.4 bohr along z in a 12 bohr cubic cell: the restricted solution holds both
    // electrons in the bonding orbital (ionic terms), the spin-polarized one with opposite
    // starts on the two atoms (total moment zero) localizes one electron on each atom and is
    // lower; a uniform start with the same total moment cannot reach it.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let run_with = |moment: Option<f64>, starts: Vec<f64>| {
        let mut p = h2_cell(12., vec![[6., 6., 3.8], [6., 6., 8.2]], "lda");
        p.spec = p.spec.replace("\"points\":2000", "\"points\":400");
        p.options.moment = moment;
        p.options.starts = starts;
        p.options.smearing = 0.;
        solve::<f64>(&ctx, &p).unwrap()
    };
    let restricted = run_with(None, vec![]);
    let broken = run_with(Some(0.), vec![1., -1.]);
    let uniform = run_with(Some(0.), vec![]);
    println!(
        "restricted {} broken {} uniform {}",
        restricted.energy, broken.energy, uniform.energy
    );
    assert!(restricted.converged && broken.converged && uniform.converged);
    assert!(broken.energy < restricted.energy - 1e-3);
    assert!((uniform.energy - restricted.energy).abs() < 1e-6);
}

#[test]
fn opposite_start_moments_keep_only_the_operations_that_preserve_them() {
    // The same stretched molecule with the crystal symmetry: exchanging the two atoms would flip
    // the starts, so the group is the 8 operations of the molecule that fix each atom, and the
    // broken-symmetry solution is the plain one.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let run_with = |symmetry: bool, starts: Vec<f64>| {
        let mut p = h2_cell(12., vec![[6., 6., 3.8], [6., 6., 8.2]], "lda");
        p.spec = p.spec.replace("\"points\":2000", "\"points\":400");
        p.options.moment = Some(0.);
        p.options.starts = starts;
        p.options.symmetry = symmetry;
        solve::<f64>(&ctx, &p).unwrap()
    };
    let plain = run_with(false, vec![1., -1.]);
    let reduced = run_with(true, vec![1., -1.]);
    let uniform = run_with(true, vec![]);
    println!(
        "plain {} reduced {} ({} operations) uniform {} ({})",
        plain.energy,
        reduced.energy,
        reduced.symmetry_operations,
        uniform.energy,
        uniform.symmetry_operations
    );
    assert!(plain.converged && reduced.converged && uniform.converged);
    assert_eq!(reduced.symmetry_operations, 8);
    // Exchanging the two atoms reverses both moments: the eight rotations that do are the
    // spin-flip operations that derive the down channel from the up channel.
    assert_eq!(reduced.spin_flip_operations, 8);
    assert_eq!(plain.spin_flip_operations, 0);
    assert_eq!(uniform.symmetry_operations, 16);
    assert!((reduced.energy - plain.energy).abs() < 1e-6);
    assert!(reduced.mulliken_spin[0] > 0.3 && reduced.mulliken_spin[1] < -0.3);
}

#[test]
fn a_free_magnetic_moment_settles_where_the_fixed_moment_solutions_say() {
    // Stretched H2 (4.4 bohr in a 12 bohr cell), two spin channels sharing one Fermi level: a
    // ferromagnetic start ends at the triplet moment 2 with the energy of the fixed-moment
    // solution, an antiferromagnetic start at moment 0 with the broken-symmetry energy.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let run_with = |moment: Option<f64>, free: bool, starts: Vec<f64>| {
        let mut p = h2_cell(12., vec![[6., 6., 3.8], [6., 6., 8.2]], "lda");
        p.spec = p.spec.replace("\"points\":2000", "\"points\":400");
        p.options.moment = moment;
        p.options.free_moment = free;
        p.options.starts = starts;
        p.options.smearing = 0.0037;
        solve::<f64>(&ctx, &p).unwrap()
    };
    let triplet = run_with(Some(2.), false, vec![]);
    let free_up = run_with(None, true, vec![1., 1.]);
    let free_af = run_with(None, true, vec![1., -1.]);
    let broken = run_with(Some(0.), false, vec![1., -1.]);
    println!(
        "triplet {} free {} (m {}) broken {} free {} (m {})",
        triplet.energy,
        free_up.energy,
        free_up.magnetic_moment,
        broken.energy,
        free_af.energy,
        free_af.magnetic_moment
    );
    assert!(free_up.converged && free_af.converged);
    assert!((free_up.magnetic_moment - 2.).abs() < 1e-3);
    assert!((free_up.energy - triplet.energy).abs() < 1e-5);
    // The per-atom spin populations sum to the moment (one SCF's populations, not an accumulation).
    assert!((free_up.mulliken_spin.iter().sum::<f64>() - free_up.magnetic_moment).abs() < 1e-6);
    assert!(free_up.mulliken_spin.iter().all(|m| *m > 0.5));
    assert!(free_af.magnetic_moment.abs() < 1e-3);
    assert!((free_af.energy - broken.energy).abs() < 1e-5);
}

#[test]
fn the_bands_on_a_path_through_the_scf_k_points_are_the_scf_eigenvalues() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut p = h2_cell(5., vec![[0., 0., 0.], [0., 0., 1.4]], "pbe");
    p.spec = p
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":400");
    p.options.mesh = [3, 1, 1];
    let path: Vec<[f64; 3]> = vec![[0., 0., 0.], [1. / 3., 0., 0.], [0.5, 0., 0.]];
    let (out, bands) =
        mandacaru_molecular::atom_centered::periodic::driver::solve_bands::<f64>(&ctx, &p, &path)
            .unwrap();
    assert!(out.converged);
    let (out32, bands32) =
        mandacaru_molecular::atom_centered::periodic::driver::solve_bands::<f32>(&ctx, &p, &path)
            .unwrap();
    assert!(out32.converged && (out32.energy - out.energy).abs() < 1e-3);
    let worst = bands32[0]
        .iter()
        .flatten()
        .zip(bands[0].iter().flatten())
        .fold(0f64, |w, (a, b)| w.max((a - b).abs()));
    println!("float32 band deviation {worst:e}");
    // Measured 7e-5 Ha at float32 (the float32 arithmetic end to end); the bound keeps 7x of margin.
    assert!(worst < 5e-4, "float32 band deviation {worst}");
    for (ik, k) in out.kpoints.iter().enumerate() {
        let at = path
            .iter()
            .position(|q| (0..3).all(|x| (q[x] - k.0[x]).abs() < 1e-12));
        if let Some(i) = at {
            for (a, b) in bands[0][i].iter().zip(&out.eigenvalues[ik]) {
                assert!((a - b).abs() < 1e-6, "{a} vs {b}");
            }
        }
    }
    // The zone-boundary point is not on the mesh: the lowest band is still lower than the top of
    // the zone-center one and the bands are ordered.
    assert!(bands[0][2].windows(2).all(|w| w[0] <= w[1]));
    assert!(bands[0][2][0] > bands[0][0][0]);
}

#[test]
fn the_charges_of_a_polar_molecule_in_a_cell_put_the_electrons_on_the_fluorine() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut p = h2_cell(9., vec![[4.5, 4.5, 3.6], [4.5, 4.5, 5.34]], "lda");
    p.numbers = vec![1, 9];
    p.spec = p.spec.replace(
        "\"n_zeta\":2,\"n_polarization\":1",
        "\"n_zeta\":1,\"n_polarization\":0",
    );
    let out = solve::<f64>(&ctx, &p).unwrap();
    println!(
        "becke {:?} mulliken {:?}",
        out.atomic_charges, out.mulliken_charges
    );
    for charges in [&out.atomic_charges, &out.mulliken_charges] {
        assert!(charges[0] > 0.05 && charges[1] < -0.05);
        assert!((charges[0] + charges[1]).abs() < 1e-3);
    }
}

/// The determinant energy of a second-quantized model (restricted, closed shell).
fn determinant_energy(model: &mandacaru_molecular::transform::Model<f64>) -> f64 {
    let m = model.m;
    let two = model.two_body("test").unwrap();
    let h = |p: usize, q: usize| model.one.as_slice()[p * m + q].re;
    let mut e = model.constant;
    for i in 0..model.particles[0] {
        e += 2. * h(i, i);
        for j in 0..model.particles[0] {
            e += 2. * two.get(i, j, i, j).re - two.get(i, j, j, i).re;
        }
    }
    e
}

#[test]
fn an_embedded_hartree_fock_subsystem_in_a_hartree_fock_crystal_returns_the_whole_energy() {
    use mandacaru_molecular::atom_centered::periodic::driver::embedded_model;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = h2_cell(6., vec![[3., 3., 2.5], [3., 3., 8.5]], "hf");
    problem.numbers = vec![2, 2];
    problem.cell = [[6., 0., 0.], [0., 6., 0.], [0., 0., 11.]];
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":300");
    problem.options.tolerance = 1e-9;
    // One helium atom active in the other: Huzinaga HF-in-HF returns the whole energy.
    let ((half, energy), report) = embedded_model::<f64>(&ctx, &problem, &[0], 0.5).unwrap();
    let e_half = determinant_energy(&half);
    println!("one molecule: {e_half:.10} scf {energy:.10} {report:?}");
    assert_eq!(
        (report.active_orbitals, report.environment_orbitals),
        (1, 1)
    );
    assert!((e_half - energy).abs() < 1e-5, "{e_half} vs {energy}");
}

#[test]
fn analytic_hse06_rvv10_crystal_force_follows_the_central_differences() {
    // The screened hybrid with the nonlocal correlation: the exact-exchange terms and the rVV10
    // pair sum differentiate together (a coarse cell, run to a loose SCF).
    let mut problem = confined(h2_cell(
        4.,
        vec![[1.6, 2.0, 1.4], [2.0, 2.1, 2.5]],
        "hse06+rvv10",
    ));
    problem.spec = problem
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":150");
    problem.options.tolerance = 1e-8;
    problem.options.nonlocal_reach = 2.5;
    analytic_against_central_difference_step(&problem, 2e-5, 4e-3);
}

#[test]
fn the_density_on_a_regular_grid_integrates_to_the_electron_count_and_the_spin_density_to_the_moment(
) {
    use mandacaru_molecular::atom_centered::periodic::driver::solve_density;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let n = 28usize;
    let a = 5.;
    let points: Vec<[f64; 3]> = (0..n * n * n)
        .map(|g| {
            let (i, j, k) = (g / (n * n), (g / n) % n, g % n);
            [i, j, k].map(|c| c as f64 / n as f64 * a)
        })
        .collect();
    let dv = a * a * a / points.len() as f64;
    let mut p = h2_cell(a, vec![[0., 0., 0.], [0., 0., 1.4]], "lda");
    p.spec = p
        .spec
        .replace(
            "\"n_zeta\":2,\"n_polarization\":1",
            "\"n_zeta\":1,\"n_polarization\":0",
        )
        .replace("\"points\":2000", "\"points\":400");
    p.options.mesh = [2, 1, 1];
    let (out, rho) = solve_density::<f64>(&ctx, &p, &points).unwrap();
    let electrons: f64 = rho[0].iter().sum::<f64>() * dv;
    println!("grid electrons {} cube {electrons}", out.grid_electrons);
    assert!(rho.len() == 1 && (electrons - 2.).abs() < 2e-3);
    // The same field at float32 (a few digits less).
    let (_, narrow) = solve_density::<f32>(&ctx, &p, &points).unwrap();
    let electrons32: f64 = narrow[0].iter().sum::<f64>() * dv;
    println!("float32 electrons {electrons32}");
    // Measured: the float32 cube differs from the float64 one by 1e-5 electrons.
    assert!(
        (electrons32 - electrons).abs() < 2e-4,
        "float32 electrons {electrons32} vs {electrons}"
    );
    // Triplet: two channels, the up minus down integral is the moment.
    p.options.moment = Some(2.);
    let (_, rho) = solve_density::<f64>(&ctx, &p, &points).unwrap();
    assert_eq!(rho.len(), 2);
    let total: f64 = (rho[0].iter().sum::<f64>() + rho[1].iter().sum::<f64>()) * dv;
    let moment: f64 = (rho[0].iter().sum::<f64>() - rho[1].iter().sum::<f64>()) * dv;
    assert!((total - 2.).abs() < 2e-3 && (moment - 2.).abs() < 2e-3);
}

fn antiferromagnetic_chain(symmetry: bool, mesh: [usize; 3]) -> Problem {
    // A chain of hydrogen atoms along z (3.5 Bohr apart, two per cell) with opposite start
    // moments: the half-cell translation and the inversion between the atoms reverse every
    // moment, so the magnetic space group has spin-flip operations.
    let mut p = h2_cell(3.6, vec![[1.8, 1.8, 0.5], [1.8, 1.8, 4.0]], "lda");
    p.cell = [[3.6, 0., 0.], [0., 3.6, 0.], [0., 0., 7.]];
    p.spec = p.spec.replace("\"points\":2000", "\"points\":300");
    p.options.moment = Some(0.);
    p.options.starts = vec![1., -1.];
    p.options.smearing = 0.;
    p.options.mesh = mesh;
    p.options.symmetry = symmetry;
    p
}

#[test]
fn an_antiferromagnetic_chain_derives_its_down_channel_from_the_up_channel() {
    // The spin-flip operations of the magnetic group (half-cell translation, inversion) make the
    // down orbitals the rotated up orbitals: only the up blocks are diagonalized and the down
    // levels, density, forces and spins follow, with the energy and levels of the plain run.
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let started = std::time::Instant::now();
    let (out, d) =
        run::<f64>(&ctx, &antiferromagnetic_chain(true, [1, 1, 4]), true, false).unwrap();
    let reduced_time = started.elapsed();
    let started = std::time::Instant::now();
    let (plain, p) = run::<f64>(
        &ctx,
        &antiferromagnetic_chain(false, [1, 1, 4]),
        true,
        false,
    )
    .unwrap();
    println!(
        "seconds: flip {reduced_time:?} plain {:?}\nenergy {} plain {} ({} unitary, {} flips)\nforces {:?} plain {:?}\nspin {:?} plain {:?}",
        started.elapsed(),
        out.energy,
        plain.energy,
        out.symmetry_operations,
        out.spin_flip_operations,
        d.as_ref().unwrap().forces,
        p.as_ref().unwrap().forces,
        out.mulliken_spin,
        plain.mulliken_spin
    );
    assert!(out.converged && plain.converged);
    assert!(out.spin_flip_operations > 0);
    assert!((out.energy - plain.energy).abs() < 1e-6);
    let (d, p) = (d.unwrap(), p.unwrap());
    for a in 0..2 {
        for c in 0..3 {
            assert!((d.forces[a][c] - p.forces[a][c]).abs() < 1e-4);
        }
    }
    // The moments are opposite and the forces of the two atoms are those of the exchange.
    assert!((out.mulliken_spin[0] + out.mulliken_spin[1]).abs() < 1e-8);
    assert!(out.mulliken_spin[0] > 0.1);
    assert!((d.forces[0][2] + d.forces[1][2]).abs() < 1e-8);
    // Every level of both channels of the full k list is the plain run's.
    for (b, (x, y)) in out.eigenvalues.iter().zip(&plain.eigenvalues).enumerate() {
        for (u, v) in x.iter().zip(y).take(4) {
            assert!((u - v).abs() < 1e-4, "block {b}: {u} against {v}");
        }
    }
}

#[test]
fn hexagonal_sphere_integrates_harmonics_and_preserves_d6h() {
    use mandacaru_molecular::atom_centered::angular::{count, harmonics, Sphere};
    use mandacaru_molecular::atom_centered::periodic::grid::direction_map;
    let frame = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let pi = std::f64::consts::PI;
    // Generate all 24 operations of D_6h about z (C_6 rotations, horizontal/vertical mirrors).
    let mut d6h = vec![];
    for k in 0..6 {
        let a = k as f64 * pi / 3.;
        let (c, s) = (a.cos(), a.sin());
        for sz in [1., -1.] {
            // Proper/improper rotation about z.
            d6h.push([[c, -s, 0.], [s, c, 0.], [0., 0., sz]]);
            // Composed with mirror y -> -y.
            d6h.push([[c, s, 0.], [s, -c, 0.], [0., 0., sz]]);
        }
    }
    for degree in [17usize, 23, 29, 47] {
        let sphere = Sphere::hexagonal(degree, frame);
        let total: f64 = sphere.weight.iter().sum();
        assert!(
            (total - 4. * pi).abs() / (4. * pi) < 1e-13,
            "degree {degree}: {total}"
        );
        // Verify spherical harmonic orthogonality up to lmax = min(degree / 2, 12).
        let lmax = (degree / 2).min(12);
        let nlm = count(lmax);
        let mut y = vec![0.; nlm];
        let mut integrals = vec![0.; nlm];
        for (u, &w) in sphere.direction.iter().zip(&sphere.weight) {
            harmonics::<f64>(lmax, *u, &mut y);
            for lm in 0..nlm {
                integrals[lm] += w * y[lm];
            }
        }
        assert!((integrals[0] - (4. * pi).sqrt()).abs() < 1e-13);
        for (lm, &val) in integrals.iter().enumerate().skip(1) {
            assert!(val.abs() < 1e-13, "degree {degree} lm {lm}: {val:e}");
        }
        // Every D_6h operation maps the rule onto itself.
        for rot in &d6h {
            assert!(
                direction_map(&sphere, rot).is_some(),
                "degree {degree} rejected D_6h operation {rot:?}"
            );
        }
    }
}

#[test]
fn anisotropic_hexagonal_monolayer_keeps_p6m2_symmetry_and_bounds_images() {
    use mandacaru_molecular::atom_centered::periodic::{
        grid::PeriodicGrid,
        lattice::{mesh, Cell},
        symmetry::Stars,
    };
    // 2H-MoS2 monolayer geometry (P-6m2, 12 operations): a = b = 6.05 Bohr, c = 28.31 Bohr.
    let a = 6.0477;
    let c = 28.312;
    let half = 0.5 * a;
    let h = 0.5 * 3.0_f64.sqrt() * a;
    let cell = Cell::new([[a, 0., 0.], [-half, h, 0.], [0., 0., c]]).unwrap();
    let frac = |u: f64, v: f64, w: f64| -> [f64; 3] {
        std::array::from_fn(|k| u * cell.a[0][k] + v * cell.a[1][k] + w * cell.a[2][k])
    };
    let z_s = 2.95 / c;
    let centers = vec![
        frac(1. / 3., 2. / 3., 0.5),
        frac(2. / 3., 1. / 3., 0.5 + z_s),
        frac(2. / 3., 1. / 3., 0.5 - z_s),
    ];
    let numbers = [42u8, 16, 16];
    let lvls = levels_at(1, &numbers);
    let same = |i: usize, j: usize| numbers[i] == numbers[j];
    let admit = |_: &mandacaru_molecular::atom_centered::periodic::symmetry::Operation| true;

    for (kmesh, expected_ibz) in [([3, 3, 1], 3usize), ([9, 9, 1], 12usize)] {
        let kpts = mesh(kmesh).unwrap();
        let (grid, sym) =
            PeriodicGrid::symmetric(&cell, &numbers, &centers, &lvls, &same, &admit, &kpts, 1e-6)
                .unwrap();
        let (sym, _) = sym.expect("P-6m2 symmetry must be detected");
        assert_eq!(sym.len(), 12, "P-6m2 has 12 operations");
        let stars = Stars::of_group(&cell, &sym.rotations, &sym.reversal, true, &kpts);
        assert_eq!(
            stars.points.len(),
            expected_ibz,
            "mesh {kmesh:?}: got {} IBZ k-points",
            stars.points.len()
        );
        // Anisotropic image bounding avoids the ~10,000-image explosion of 3 * cell.longest().
        assert!(
            grid.images.len() < 1500,
            "anisotropic slab generated too many images: {}",
            grid.images.len()
        );
        // Cell volume quadrature stays accurate on the bounded image set.
        let volume_quad: f64 = grid.weight.iter().sum();
        let rel_err = (volume_quad / cell.volume - 1.).abs();
        assert!(
            rel_err < 2e-2,
            "slab volume integral error {rel_err:e} (got {volume_quad}, cell {})",
            cell.volume
        );
    }
}

#[test]
fn hexagonal_monolayer_pbe_symmetry_matches_plain_and_keeps_forces_symmetric() {
    use mandacaru_molecular::atom_centered::periodic::driver::run;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // Light 2H-type P-6m2 monolayer (Be + 2H) with vacuum along c: fast test with full 12-op group.
    let a = 5.2;
    let c = 18.0;
    let cell = [
        [a, 0., 0.],
        [-0.5 * a, 0.5 * 3.0_f64.sqrt() * a, 0.],
        [0., 0., c],
    ];
    let frac = |u: f64, v: f64, w: f64| -> [f64; 3] {
        std::array::from_fn(|k| u * cell[0][k] + v * cell[1][k] + w * cell[2][k])
    };
    let dz = 2.0 / c;
    let positions = vec![
        frac(1. / 3., 2. / 3., 0.5),
        frac(2. / 3., 1. / 3., 0.5 + dz),
        frac(2. / 3., 1. / 3., 0.5 - dz),
    ];
    let make = |symmetry: bool| {
        Problem {
        numbers: vec![4, 1, 1],
        ghosts: vec![],
        positions: positions.clone(),
        cell,
        spec: r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":3.0,"width":1.5,"wall_radius":4.5,"scale":1.0,"points":1000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.into(),
        options: Options {
            functional: "pbe".into(),
            mesh: [2, 2, 1],
            smearing: 0.002,
            tolerance: 1e-7,
            max_iterations: 60,
            symmetry,
            ..Options::default()
        },
    }
    };
    let (sym_out, sym_der) = run::<f64>(&ctx, &make(true), true, true).unwrap();
    // The plain run is compared by energy and force only.
    let (plain_out, plain_der) = run::<f64>(&ctx, &make(false), true, false).unwrap();
    assert!(sym_out.converged && plain_out.converged);
    assert_eq!(sym_out.symmetry_operations, 12);
    assert_eq!(sym_out.irreducible_kpoints.len(), 2);
    assert!(!sym_out.scf_iterations.is_empty());
    // Energy matches plain within level-0 angular quadrature difference (Lebedev-23 vs hex-23;
    // drops to 5.8e-6 Ha at level 2).
    assert!(
        (sym_out.energy - plain_out.energy).abs() < 1.5e-3,
        "sym {:.8} vs plain {:.8}",
        sym_out.energy,
        plain_out.energy
    );
    let sd = sym_der.unwrap();
    let pd = plain_der.unwrap();
    // Exact P-6m2 force symmetry: Be has zero force, H atoms have zero in-plane force and opposite z forces.
    for k in 0..3 {
        assert!(
            sd.forces[0][k].abs() < 1e-9,
            "Be force[{k}] = {}",
            sd.forces[0][k]
        );
    }
    assert!(sd.forces[1][0].abs() < 1e-9 && sd.forces[1][1].abs() < 1e-9);
    assert!((sd.forces[1][2] + sd.forces[2][2]).abs() < 1e-9);
    assert!((sd.forces[1][2] - pd.forces[1][2]).abs() < 5e-3);
    // Exact hexagonal stress symmetry: sigma_xx == sigma_yy and off-diagonal shears vanish.
    assert!((sd.stress[0][0] - sd.stress[1][1]).abs() < 1e-9);
    assert!(
        sd.stress[0][1].abs() < 1e-9
            && sd.stress[0][2].abs() < 1e-9
            && sd.stress[1][2].abs() < 1e-9
    );
}

#[test]
fn nao_crystal_pexsi_and_kerker_match_dense_direct() {
    let ctx = Context::new(Some(2), 1024 * 1024 * 1024).unwrap();
    let spec: String = r#"{"name":"NAO","n_zeta":1,"n_polarization":0,"onset":3.0,"width":1.5,"wall_radius":4.5,"scale":1.0,"points":1000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.into();
    let make = |kerker_q0: Option<f64>, mixing: Option<f64>, eigensolver: Option<&str>| Problem {
        numbers: vec![3, 3, 3, 3],
        positions: vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 5.67],
            [0.0, 0.0, 11.34],
            [0.0, 0.0, 17.01],
        ],
        cell: [[18.0, 0.0, 0.0], [0.0, 18.0, 0.0], [0.0, 0.0, 22.68]],
        spec: spec.clone(),
        ghosts: vec![],
        options: Options {
            functional: "pbe".into(),
            mesh: [1, 1, 1],
            isolated: [true, true, false],
            smearing: 0.005,
            tolerance: 1e-7,
            max_iterations: 60,
            kerker_q0,
            mixing,
            eigensolver: eigensolver.map(str::to_owned),
            ..Options::default()
        },
    };
    let direct = solve::<f64>(&ctx, &make(None, None, None)).unwrap();
    let kerker = solve::<f64>(&ctx, &make(Some(0.6), Some(0.4), None)).unwrap();
    let pexsi = solve::<f64>(&ctx, &make(None, None, Some("pexsi"))).unwrap();
    println!(
        "direct: conv={} iters={} E={:.9} mu={:.9} ent={:.9}",
        direct.converged, direct.iterations, direct.energy, direct.fermi, direct.entropy_term
    );
    println!(
        "kerker: conv={} iters={} E={:.9} mu={:.9} ent={:.9}",
        kerker.converged, kerker.iterations, kerker.energy, kerker.fermi, kerker.entropy_term
    );
    println!(
        "pexsi:  conv={} iters={} E={:.9} mu={:.9} ent={:.9}",
        pexsi.converged, pexsi.iterations, pexsi.energy, pexsi.fermi, pexsi.entropy_term
    );
    assert!(
        direct.converged && kerker.converged && pexsi.converged,
        "conv: direct={} kerker={} pexsi={}",
        direct.converged,
        kerker.converged,
        pexsi.converged
    );
    assert!(
        (kerker.energy - direct.energy).abs() < 1e-7,
        "kerker {:.9} vs direct {:.9}",
        kerker.energy,
        direct.energy
    );
    assert!(
        (pexsi.energy - direct.energy).abs() < 1e-7,
        "pexsi {:.9} vs direct {:.9}",
        pexsi.energy,
        direct.energy
    );
    assert!(
        (pexsi.fermi - direct.fermi).abs() < 5e-4,
        "pexsi mu {:.9} vs direct mu {:.9}",
        pexsi.fermi,
        direct.fermi
    );
    assert!(
        (pexsi.entropy_term - direct.entropy_term).abs() < 1e-7,
        "pexsi ent {:.9} vs direct ent {:.9}",
        pexsi.entropy_term,
        direct.entropy_term
    );
    // Float32 must refuse new float64-only options by name.
    assert!(solve::<f32>(&ctx, &make(Some(0.6), None, None)).is_err());
    assert!(solve::<f32>(&ctx, &make(None, None, Some("pexsi"))).is_err());
}
