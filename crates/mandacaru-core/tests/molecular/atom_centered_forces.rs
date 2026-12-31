//! The analytic nuclear gradient of the all-electron numerical-orbital basis (`NAO`) on the
//! atom-centered grid, against a central difference of its own energy (owner-ordered check, one
//! displaced pair per molecule), and the physical signs of the force on a bond.
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};
use mandacaru_molecular::{MeanField, MolecularIntegrals, ScfOptions};

const DZP: u8 = 1;

fn integrals(
    ctx: &Context,
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    level: u8,
    size: u8,
) -> MolecularIntegrals {
    let geometry = Geometry::new(
        numbers.to_vec(),
        positions,
        [[14., 0., 0.], [0., 14., 0.], [0., 0., 14.]],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.4; 3], false, false).unwrap();
    // A size of 10 and above is the scalar-relativistic basis (atomic ZORA kinetic operator);
    // the size index 0 is SZ, 1 is DZP, 2 is TZ2P.
    let (size, relativity) = if size >= 10 {
        (size - 10, "scalar")
    } else {
        (size, "none")
    };
    let (zeta, pol) = (size + 1, size);
    let spec = format!(
        r#"{{"name":"NAO","n_zeta":{zeta},"n_polarization":{pol},"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":{level},"relativity":"{relativity}"}}"#
    );
    MolecularIntegrals::new(ctx, geometry, grid, &spec, "spectral", None).unwrap()
}

/// The SCF of `name`: `rhf`/`uhf` are Hartree-Fock, a `u:` prefix an unrestricted Kohn-Sham run.
fn run_scf(
    integrals: &MolecularIntegrals,
    name: &str,
    electrons: [usize; 2],
    options: &ScfOptions,
) -> MeanField {
    let state = if name == "rhf" || name == "uhf" {
        integrals.mean_field(name, electrons, options).unwrap()
    } else if let Some(functional) = name.strip_prefix("u:") {
        integrals
            .kohn_sham(functional, electrons, true, options)
            .unwrap()
    } else {
        integrals
            .kohn_sham(name, electrons, false, options)
            .unwrap()
    };
    assert!(state.converged, "{name}");
    state
}

fn solve(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    electrons: [usize; 2],
    functional: &str,
    level: u8,
    size: u8,
) -> f64 {
    let integrals = integrals(ctx, numbers, positions.to_vec(), level, size);
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let state = run_scf(&integrals, functional, electrons, &options);
    state.electronic_energy + integrals.nuclear
}

fn gradient_of(
    ctx: &Context,
    numbers: &[u8],
    positions: &[[f64; 3]],
    electrons: [usize; 2],
    functional: &str,
    level: u8,
    size: u8,
) -> Vec<f64> {
    let integrals = integrals(ctx, numbers, positions.to_vec(), level, size);
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let state = run_scf(&integrals, functional, electrons, &options);
    let gradient = integrals.gradient(&state).unwrap();
    gradient.total.as_slice().to_vec()
}

fn check(
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    electrons: [usize; 2],
    functional: &str,
    level: u8,
    probes: &[(usize, usize)],
    step: f64,
) -> f64 {
    check_size(
        numbers, positions, electrons, functional, level, DZP, probes, step,
    )
}

/// The largest difference between the analytic component `(atom, axis)` and its central difference.
#[allow(clippy::too_many_arguments)]
fn check_size(
    numbers: &[u8],
    positions: Vec<[f64; 3]>,
    electrons: [usize; 2],
    functional: &str,
    level: u8,
    size: u8,
    probes: &[(usize, usize)],
    step: f64,
) -> f64 {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let analytic = gradient_of(
        &ctx, numbers, &positions, electrons, functional, level, size,
    );
    let mut worst: f64 = 0.;
    for &(atom, axis) in probes {
        let shifted = |sign: f64| {
            let mut p = positions.clone();
            p[atom][axis] += sign * step;
            solve(&ctx, numbers, &p, electrons, functional, level, size)
        };
        let fd = (shifted(1.) - shifted(-1.)) / (2. * step);
        let a = analytic[3 * atom + axis];
        println!("{functional} level {level} atom {atom} axis {axis}: analytic {a:.8} difference {fd:.8} delta {:.2e}", a - fd);
        worst = worst.max((a - fd).abs());
    }
    worst
}

fn water() -> Vec<[f64; 3]> {
    let (r, half) = (1.8088, 104.52f64.to_radians() / 2.);
    let c = 7.;
    vec![
        [c, c, c],
        [c + r * half.sin(), c, c + r * half.cos()],
        [c - r * half.sin(), c, c + r * half.cos()],
    ]
}

#[test]
fn hydrogen_molecule_gradient_matches_a_central_difference_of_its_energy() {
    let positions = vec![[7., 7., 6.3], [7., 7., 7.85]];
    let worst = check(&[1, 1], positions, [1, 1], "lda", 1, &[(1, 2)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn water_oxygen_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check_size(&[8, 1, 1], water(), [5, 5], "lda", 1, 0, &[(0, 2)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn water_hydrogen_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check_size(&[8, 1, 1], water(), [5, 5], "lda", 1, 0, &[(1, 0)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

fn carbon_monoxide() -> Vec<[f64; 3]> {
    vec![[7., 7., 6.], [7., 7., 8.132]]
}

#[test]
fn hydrogen_molecule_gga_gradient_matches_a_central_difference_of_its_energy() {
    let positions = vec![[7., 7., 6.3], [7., 7., 7.85]];
    let worst = check(&[1, 1], positions, [1, 1], "pbe", 1, &[(1, 2)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn hydrogen_molecule_meta_gga_gradient_matches_a_central_difference_of_its_energy() {
    let positions = vec![[7., 7., 6.3], [7., 7., 7.85]];
    let worst = check(&[1, 1], positions, [1, 1], "r2scan", 1, &[(1, 2)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn water_gga_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check_size(&[8, 1, 1], water(), [5, 5], "pbe", 1, 0, &[(1, 0)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn water_meta_gga_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check_size(
        &[8, 1, 1],
        water(),
        [5, 5],
        "r2scan",
        1,
        0,
        &[(1, 0)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn carbon_monoxide_lda_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check(
        &[6, 8],
        carbon_monoxide(),
        [7, 7],
        "lda",
        1,
        &[(1, 2)],
        0.001,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn carbon_monoxide_gga_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check(
        &[6, 8],
        carbon_monoxide(),
        [7, 7],
        "pbe",
        1,
        &[(0, 2)],
        0.001,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

fn lithium_hydride() -> Vec<[f64; 3]> {
    vec![[7., 7., 6.], [7., 7., 9.0]]
}

fn hydrogen_molecule() -> Vec<[f64; 3]> {
    vec![[7., 7., 6.3], [7., 7., 7.85]]
}

#[test]
fn hydrogen_molecule_hartree_fock_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check(
        &[1, 1],
        hydrogen_molecule(),
        [1, 1],
        "rhf",
        1,
        &[(1, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn hydrogen_molecule_global_hybrid_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check(
        &[1, 1],
        hydrogen_molecule(),
        [1, 1],
        "pbe0",
        1,
        &[(1, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn hydrogen_molecule_b3lyp_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check(
        &[1, 1],
        hydrogen_molecule(),
        [1, 1],
        "b3lyp",
        1,
        &[(1, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn hydrogen_molecule_range_separated_hybrid_gradient_matches_a_central_difference_of_its_energy() {
    // The minimal basis keeps the short-range pair matrices small enough for the time limit.
    let worst = check_size(
        &[1, 1],
        hydrogen_molecule(),
        [1, 1],
        "hse06",
        0,
        0,
        &[(1, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn lithium_hydride_hartree_fock_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check_size(
        &[3, 1],
        lithium_hydride(),
        [2, 2],
        "rhf",
        1,
        0,
        &[(1, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn lithium_hydride_global_hybrid_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check_size(
        &[3, 1],
        lithium_hydride(),
        [2, 2],
        "pbe0",
        1,
        0,
        &[(0, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn hydrogen_molecule_unrestricted_gradients_match_a_central_difference_of_the_energy() {
    // A stretched molecule: the unrestricted determinant of a bond is still closed here, and the
    // spin-polarized fields are exercised by the doublet cation below.
    let worst = check(
        &[1, 1],
        hydrogen_molecule(),
        [1, 1],
        "uhf",
        1,
        &[(1, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn the_lithium_hydride_cation_unrestricted_kohn_sham_gradient_matches_a_central_difference() {
    let positions = vec![[7., 7., 6.], [7., 7., 8.9]];
    let worst = check_size(&[3, 1], positions, [2, 1], "u:pbe", 1, 0, &[(1, 2)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn the_lithium_hydride_cation_unrestricted_hartree_fock_gradient_matches_a_central_difference() {
    let positions = vec![[7., 7., 6.], [7., 7., 8.9]];
    let worst = check_size(&[3, 1], positions, [2, 1], "uhf", 1, 0, &[(1, 2)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn the_force_on_a_compressed_hydrogen_molecule_pushes_the_atoms_apart() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let g = gradient_of(
        &ctx,
        &[1, 1],
        &[[7., 7., 6.5], [7., 7., 7.6]],
        [1, 1],
        "pbe",
        0,
        DZP,
    );
    // dE/dz of the upper atom is negative: the energy falls as it moves away.
    assert!(g[5] < -0.05, "{g:?}");
    assert!((g[2] + g[5]).abs() < 1e-3, "{g:?}");
}

#[test]
fn the_second_derivatives_of_an_orbital_are_the_derivatives_of_its_gradient() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let geometry = Geometry::new(
        vec![8],
        vec![[0.3, -0.2, 0.1]],
        [[0.; 3]; 3],
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let spec = r#"{"name":"NAO","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":2000,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null}"#;
    let basis = Basis::build(&ctx, &geometry, spec).unwrap();
    let point = [0.9, 0.35, -0.6];
    let step = 1e-5;
    let mut worst: f64 = 0.;
    for orbital in &basis.orbitals {
        let (_, h) = orbital.derivatives_in(point).unwrap();
        for j in 0..3 {
            let (mut up, mut down) = (point, point);
            up[j] += step;
            down[j] -= step;
            let (gu, gd) = (orbital.gradient(up), orbital.gradient(down));
            for i in 0..3 {
                let fd = (gu[i] - gd[i]) / (2. * step);
                worst = worst.max((fd - h[i][j]).abs() / (1. + fd.abs()));
            }
        }
    }
    assert!(worst < 1e-6, "{worst:e}");
}

fn hydrogen_molecule_energies(names: &[&str]) -> Vec<f64> {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = integrals(&ctx, &[1, 1], vec![[7., 7., 6.3], [7., 7., 7.7]], 0, 1);
    let options = ScfOptions {
        tolerance: 1e-9,
        ..Default::default()
    };
    names
        .iter()
        .map(|name| {
            let t = std::time::Instant::now();
            let state = integrals.kohn_sham(name, [1, 1], false, &options).unwrap();
            assert!(state.converged, "{name}");
            let e = state.electronic_energy + integrals.nuclear;
            println!("{name}: {e:.6} Ha ({:?})", t.elapsed());
            e
        })
        .collect()
}

#[test]
fn global_hybrid_and_meta_functionals_run_on_the_atomic_grid_and_bind_the_hydrogen_molecule() {
    let e = hydrogen_molecule_energies(&["pbe", "pbe0", "b3lyp", "r2scan"]);
    // The exact value is -1.1745 Ha; every functional is within 15 mHa of it.
    for e in &e {
        assert!((e + 1.1745).abs() < 0.015, "{e:?}");
    }
    // The exact exchange moves the energy by more than the grid noise.
    assert!((e[1] - e[0]).abs() > 1e-3);
}

#[test]
fn the_range_separated_hybrid_lies_between_the_semilocal_and_the_global_hybrid_in_character() {
    let e = hydrogen_molecule_energies(&["pbe", "pbe0", "hse06"]);
    assert!((e[2] + 1.1745).abs() < 0.015, "{e:?}");
    assert!((e[2] - e[0]).abs() > 1e-3, "{e:?}");
    assert!((e[2] - e[1]).abs() < 2e-3, "{e:?}");
}

#[test]
fn the_rvv10_correlation_runs_on_the_atomic_grid_and_shifts_the_hydrogen_molecule_by_its_uniform_gas_term(
) {
    let e = hydrogen_molecule_energies(&["pbe", "pbe+rvv10", "r2scan+rvv10"]);
    // The correction `beta N` of the uniform gas (4.6 mHa per electron at b = 6.3) dominates the
    // small nonlocal part for two electrons.
    let shift = e[1] - e[0];
    assert!(shift > 4e-3 && shift < 0.02, "{e:?}");
    assert!((e[2] + 1.1745).abs() < 0.03, "{e:?}");
}

#[test]
fn the_rvv10_pair_sum_of_water_runs_on_the_coarse_rule_within_the_time_limit() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let integrals = integrals(&ctx, &[8, 1, 1], water(), 1, 0);
    let options = ScfOptions {
        tolerance: 1e-7,
        ..Default::default()
    };
    let energy = |name: &str| {
        let t = std::time::Instant::now();
        let state = integrals.kohn_sham(name, [5, 5], false, &options).unwrap();
        assert!(state.converged, "{name}");
        println!("{name}: {:?}", t.elapsed());
        state.electronic_energy + integrals.nuclear
    };
    let shift = energy("pbe+rvv10") - energy("pbe");
    // beta N = 10 electrons x 4.55 mHa, less the nonlocal attraction.
    assert!(shift > 0.02 && shift < 0.07, "{shift}");
}

#[test]
fn hydrogen_molecule_nonlocal_correlation_gradient_matches_a_central_difference_of_its_energy() {
    let positions = vec![[7., 7., 6.3], [7., 7., 7.85]];
    let worst = check(&[1, 1], positions, [1, 1], "pbe+rvv10", 1, &[(1, 2)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn lithium_hydride_nonlocal_correlation_gradient_matches_a_central_difference_of_its_energy() {
    let worst = check_size(
        &[3, 1],
        lithium_hydride(),
        [2, 2],
        "pbe+rvv10",
        0,
        0,
        &[(0, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn scalar_relativistic_copper_hydride_gradient_matches_a_central_difference_of_its_energy() {
    // The atomic ZORA kernel moves with both atoms: the force on Cu and on H.
    let positions = vec![[7., 7., 6.], [7., 7., 8.7]];
    let worst = check_size(
        &[29, 1],
        positions,
        [15, 14],
        "u:lda",
        0,
        10,
        &[(0, 2), (1, 2)],
        0.004,
    );
    assert!(worst < 1e-5, "{worst:e}");
}

/// The total energy and the eigenvalue of the shell `(n, l)` of the radial atom.
fn radial_atom(ctx: &Context, z: u8, scalar: bool, shell: (usize, usize)) -> (f64, f64) {
    use mandacaru_models::{
        atom::{solve_model, AtomModel, AtomOptions},
        configuration::JShares,
        relativity::Treatment,
    };
    let options = AtomOptions {
        points: 9000,
        r_max: 30.,
        max_iterations: 200,
        tolerance: 1e-9,
        mixing: 0.3,
    };
    let model = AtomModel {
        functional: "lda".to_string(),
        relativity: if scalar {
            Treatment::Scalar
        } else {
            Treatment::None
        },
        j_shares: JShares::LowerFirst,
    };
    let atom = solve_model(ctx, z, &options, &model, None, None).unwrap();
    let index = atom
        .occupations
        .iter()
        .position(|&(n, l, _)| (n, l) == shell)
        .unwrap();
    (atom.energy, atom.eigenvalues[index])
}

#[test]
fn the_zora_zinc_atom_follows_the_scalar_relativistic_radial_atom() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = ScfOptions {
        tolerance: 1e-9,
        ..Default::default()
    };
    // (total, 4s eigenvalue) of the plain and the ZORA atom (the HOMO of the 15 filled orbitals).
    let mut engine = [(0., 0.); 2];
    for (i, size) in [0u8, 10].into_iter().enumerate() {
        let integrals = integrals(&ctx, &[30], vec![[7., 7., 7.]], 1, size);
        let state = run_scf(&integrals, "lda", [15, 15], &options);
        let mut levels: Vec<f64> = state.energies[0].to_vec();
        levels.sort_by(|a, b| a.total_cmp(b));
        engine[i] = (state.electronic_energy, levels[14]);
    }
    let plain = radial_atom(&ctx, 30, false, (4, 0));
    let scalar = radial_atom(&ctx, 30, true, (4, 0));
    println!(
        "total: plain {:.5} radial {:.5} zora {:.5} radial scalar {:.5}; shift {:.5} radial {:.5}",
        engine[0].0,
        plain.0,
        engine[1].0,
        scalar.0,
        engine[1].0 - engine[0].0,
        scalar.0 - plain.0
    );
    println!(
        "HOMO: plain {:.6} radial {:.6} zora {:.6} radial scalar {:.6}; shift {:.6} radial {:.6}",
        engine[0].1,
        plain.1,
        engine[1].1,
        scalar.1,
        engine[1].1 - engine[0].1,
        scalar.1 - plain.1
    );
    // The valence level shifts as the radial equation's does (the confinement cancels in the shift).
    let (shift, reference) = (engine[1].1 - engine[0].1, scalar.1 - plain.1);
    assert!((shift - reference).abs() < 4e-3, "{shift} {reference}");
    // The unscaled ZORA lowers the core more than the radial equation does (its known
    // overbinding, 10 Ha for zinc, is a constant of the atom and cancels in every bond energy).
    let (total, radial) = (engine[1].0 - engine[0].0, scalar.0 - plain.0);
    assert!(total < radial && total > 3. * radial, "{total} {radial}");
}

#[test]
fn the_scaled_zora_zinc_atom_predicts_the_radial_scalar_atom() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let options = ScfOptions {
        tolerance: 1e-9,
        ..Default::default()
    };
    let plain_integrals = integrals(&ctx, &[30], vec![[7., 7., 7.]], 1, 0);
    let plain = run_scf(&plain_integrals, "lda", [15, 15], &options);
    assert!(plain_integrals.scaled_zora(&plain).unwrap().is_none());
    let zora_integrals = integrals(&ctx, &[30], vec![[7., 7., 7.]], 1, 10);
    let zora = run_scf(&zora_integrals, "lda", [15, 15], &options);
    let scaled = zora_integrals.scaled_zora(&zora).unwrap().unwrap();
    let radial_plain = radial_atom(&ctx, 30, false, (4, 0));
    let radial_scalar = radial_atom(&ctx, 30, true, (4, 0));
    let shift_radial = radial_scalar.0 - radial_plain.0;
    let shift_unscaled = zora.electronic_energy - plain.electronic_energy;
    let shift_scaled = shift_unscaled + scaled.energy_correction;
    // The 4s level (the 15th level of the 15 filled orbitals).
    let level = |e: &[f64]| {
        let mut v = e.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        v[14]
    };
    let homo_shift_scaled = level(&scaled.energies[0]) - level(&plain.energies[0]);
    let homo_shift_unscaled = level(&zora.energies[0]) - level(&plain.energies[0]);
    let homo_radial = radial_scalar.1 - radial_plain.1;
    println!(
        "total shift: radial scalar {shift_radial:.4} unscaled ZORA {shift_unscaled:.4} scaled ZORA {shift_scaled:.4}; 4s shift: radial {homo_radial:.6} unscaled {homo_shift_unscaled:.6} scaled {homo_shift_scaled:.6}"
    );
    let largest = scaled.scalings[0].iter().cloned().fold(0., f64::max);
    println!("largest S_i {largest:.4}");
    // The scaling is a positive number, largest for the 1s core, and the scaled correction lifts
    // the overbound core toward the radial equation without any fitted constant.
    assert!(scaled.scalings[0].iter().all(|s| *s >= 0.) && largest > 5e-3);
    assert!(scaled.energy_correction > 0.);
    assert!((shift_scaled - shift_radial).abs() < (shift_unscaled - shift_radial).abs() / 2.);
}

#[test]
fn the_gradient_of_two_helium_atoms_in_a_filled_basis_space_matches_a_central_difference() {
    // SZ holds one function per atom and both are filled: every orbital is occupied, so the
    // density matrix is the inverse overlap and the energy-weighted term must use the
    // eigenvalues of the converged Fock matrix.
    let positions = vec![[7., 7., 6.1], [7., 7., 8.0]];
    let worst = check_size(&[2, 2], positions, [2, 2], "lda", 0, 0, &[(1, 2)], 0.004);
    assert!(worst < 1e-5, "{worst:e}");
}

#[test]
fn the_forces_of_a_large_chain_of_stretched_hydrogen_molecules_restore_its_bonds() {
    // A chain far longer than the reach of an orbital: many atom pairs do not overlap, and the
    // screened partition weights leave atoms out.
    let (bond, spacing, molecules) = (2.2, 5.6, 6);
    let positions: Vec<[f64; 3]> = (0..molecules)
        .flat_map(|i| {
            let z = 1. + spacing * i as f64;
            [[7., 7., z], [7., 7., z + bond]]
        })
        .collect();
    let numbers = vec![1u8; 2 * molecules];
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let g = gradient_of(
        &ctx,
        &numbers,
        &positions,
        [molecules, molecules],
        "pbe",
        0,
        0,
    );
    for pair in g.chunks(6) {
        // dE/dz is negative on the lower atom and positive on the upper: the bond pulls in.
        assert!(pair[2] < -0.02 && pair[5] > 0.02, "{g:?}");
    }
    // Nothing pushes the chain as a whole, and the force of a mirrored atom is mirrored.
    let atoms = 2 * molecules;
    let net: f64 = g.chunks(3).map(|f| f[2]).sum();
    assert!(net.abs() < 1e-3, "{net}");
    for a in 0..atoms {
        assert!(
            (g[3 * a + 2] + g[3 * (atoms - 1 - a) + 2]).abs() < 1e-4,
            "{g:?}"
        );
    }
}
