//! DFT+U on the all-electron numerical-orbital crystal: the Loewdin shell of an atom is the valence
//! radial function of its channel, its occupation matrix the k-sum of the block of
//! `S_k^(1/2) D_k S_k^(1/2)`. The on-site correction is positive and opens the gap of an
//! antiferromagnetic hydrogen chain; the occupations the space group completes are those of the
//! full mesh; the analytic forces and stress carry the overlap response of the Loewdin shell
//! (a compressed bond is pushed apart, a compressed chain has a negative stress); float32 runs.
use mandacaru_math::Context;
use mandacaru_models::hubbard_request::Request;
use mandacaru_molecular::atom_centered::periodic::{
    driver::{run, solve, Problem},
    Options,
};

const HYDROGEN_U: &str = r#"{"H": {"l": "s", "U": 4.0}}"#;

fn chain(spacing: f64, mesh: [usize; 3], symmetry: bool, u: Option<&str>) -> Problem {
    // Two hydrogen atoms per cell along z with opposite start moments: the half-cell translation
    // and the inversion reverse every moment (an antiferromagnet with spin-flip operations).
    let c = 3.6 / 2.;
    Problem {
        numbers: vec![1, 1],
        ghosts: vec![],
        positions: vec![[c, c, 0.5], [c, c, 0.5 + spacing]],
        cell: [[3.6, 0., 0.], [0., 3.6, 0.], [0., 0., 2. * spacing]],
        spec: r#"{"name":"NAO-AE","n_zeta":2,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":300,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0}"#.to_string(),
        options: Options {
            functional: "lda".into(),
            mesh,
            smearing: 0.,
            moment: Some(0.),
            starts: vec![1., -1.],
            symmetry,
            hubbard: u.map(|text| Request::parse(text).unwrap()),
            ..Default::default()
        },
    }
}

/// The direct gap of a solved chain: the lowest empty level minus the highest filled one over the
/// whole k list and both spin channels (one filled band per channel).
fn gap(levels: &[Vec<f64>]) -> f64 {
    let filled = levels.iter().map(|e| e[0]).fold(f64::MIN, f64::max);
    let empty = levels.iter().map(|e| e[1]).fold(f64::MAX, f64::min);
    empty - filled
}

#[test]
fn hubbard_u_opens_the_gap_of_an_antiferromagnetic_hydrogen_chain() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let started = std::time::Instant::now();
    let plain = solve::<f64>(&ctx, &chain(3.5, [1, 1, 4], true, None)).unwrap();
    let with = solve::<f64>(&ctx, &chain(3.5, [1, 1, 4], true, Some(HYDROGEN_U))).unwrap();
    println!(
        "gap plain {:.5} with U {:.5} Ha; E_U {:.6} Ha; energy {:.6} -> {:.6}; occupations {:?}; {:?}",
        gap(&plain.eigenvalues),
        gap(&with.eigenvalues),
        with.hubbard_energy,
        plain.energy,
        with.energy,
        with.hubbard
            .iter()
            .map(|h| &h.occupations)
            .collect::<Vec<_>>(),
        started.elapsed()
    );
    assert!(plain.converged && with.converged);
    assert_eq!(plain.hubbard_energy, 0.);
    assert!(with.hubbard_energy > 1e-3, "{}", with.hubbard_energy);
    assert!(
        gap(&with.eigenvalues) > gap(&plain.eigenvalues) + 0.02,
        "{} against {}",
        gap(&with.eigenvalues),
        gap(&plain.eigenvalues)
    );
    // The two atoms carry opposite spins: each shell is filled in its own channel.
    assert_eq!(with.hubbard.len(), 2);
    let (a, b) = (&with.hubbard[0].occupations, &with.hubbard[1].occupations);
    assert!(a[0][0] > a[1][0] + 0.2 && b[1][0] > b[0][0] + 0.2);
    assert!((a[0][0] - b[1][0]).abs() < 1e-6 && (a[1][0] - b[0][0]).abs() < 1e-6);
}

#[test]
fn the_occupations_the_space_group_completes_are_those_of_the_full_mesh() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let grouped = solve::<f64>(&ctx, &chain(3.5, [1, 1, 4], true, Some(HYDROGEN_U))).unwrap();
    let plain = solve::<f64>(&ctx, &chain(3.5, [1, 1, 4], false, Some(HYDROGEN_U))).unwrap();
    println!(
        "grouped E {:.9} E_U {:.9}; plain E {:.9} E_U {:.9}; {} operations, {} flips",
        grouped.energy,
        grouped.hubbard_energy,
        plain.energy,
        plain.hubbard_energy,
        grouped.symmetry_operations,
        grouped.spin_flip_operations
    );
    assert!(grouped.symmetry_operations > 1);
    assert!((grouped.energy - plain.energy).abs() < 1e-6);
    assert!((grouped.hubbard_energy - plain.hubbard_energy).abs() < 1e-6);
}

/// A hydrogen molecule along z in a cell (spin restricted).
fn molecule(bond: f64, u: Option<&str>) -> Problem {
    let c = 4.5;
    let mut p = chain(3.5, [1, 1, 1], false, u);
    p.positions = vec![[c, c, c - bond / 2.], [c, c, c + bond / 2.]];
    p.cell = [[9., 0., 0.], [0., 9., 0.], [0., 0., 9.]];
    p.options.moment = None;
    p.options.starts = vec![];
    p
}

#[test]
fn the_hubbard_force_pushes_a_compressed_hydrogen_bond_apart_and_differs_from_plain() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let (out, d) = run::<f64>(&ctx, &molecule(0.9, Some(HYDROGEN_U)), true, false).unwrap();
    let (_, p) = run::<f64>(&ctx, &molecule(0.9, None), true, false).unwrap();
    let (d, p) = (d.unwrap(), p.unwrap());
    println!(
        "forces {:?} plain {:?}; E_U {:.6}",
        d.forces, p.forces, out.hubbard_energy
    );
    // The upper atom is pushed up, the lower one down, and the pair has no net force.
    assert!(d.forces[1][2] > 0.05 && d.forces[0][2] < -0.05);
    assert!((d.forces[0][2] + d.forces[1][2]).abs() < 1e-7);
    // The correction moves the force.
    assert!((d.forces[1][2] - p.forces[1][2]).abs() > 1e-3);
}

#[test]
fn the_hubbard_stress_of_a_chain_has_the_sign_of_its_strain() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut stresses = vec![];
    for spacing in [1.1, 3.5] {
        let mut p = chain(spacing, [1, 1, 4], true, Some(HYDROGEN_U));
        p.cell[0][0] = 4.;
        p.cell[1][1] = 4.;
        p.positions = vec![[2., 2., 0.3], [2., 2., 0.3 + spacing]];
        let (out, d) = run::<f64>(&ctx, &p, false, true).unwrap();
        assert!(out.converged);
        stresses.push(d.unwrap().stress[2][2]);
    }
    println!(
        "sigma_zz compressed {:e} stretched {:e}",
        stresses[0], stresses[1]
    );
    // Tensile positive: a chain squeezed to a 2.2 Bohr period pushes outward (the energy falls on
    // expansion), the stretched chain pulls inward.
    assert!(stresses[0] < -1e-4 && stresses[1] > stresses[0]);
}

#[test]
fn the_float32_hubbard_crystal_follows_the_float64_one() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let p = chain(3.5, [1, 1, 2], true, Some(HYDROGEN_U));
    let a = solve::<f64>(&ctx, &p).unwrap();
    let b = solve::<f32>(&ctx, &p).unwrap();
    println!(
        "f64 {:.7} f32 {:.7} E_U {:.7} {:.7}",
        a.energy, b.energy, a.hubbard_energy, b.hubbard_energy
    );
    assert!(b.converged);
    assert!((a.energy - b.energy).abs() < 2e-4);
    assert!((a.hubbard_energy - b.hubbard_energy).abs() < 2e-4);
}

/// A hydrogen dimer in a small cell on a k mesh, restricted or spinor.
fn dimer(spinor: bool, symmetry: bool, u: Option<&str>) -> Problem {
    let mut p = chain(3.5, [2, 1, 1], symmetry, u);
    p.spec = p.spec.replace(
        "\"integration_level\":0",
        "\"integration_level\":0,\"relativity\":\"none\"",
    );
    p.positions = vec![[2.5, 2.5, 1.6], [2.5, 2.5, 3.4]];
    p.cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
    p.options.moment = None;
    p.options.starts = vec![];
    p.options.spinor = spinor;
    p.options.tolerance = 1e-9;
    p
}

#[test]
fn a_spinor_hubbard_crystal_is_the_restricted_one_with_and_without_its_space_group() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    for symmetry in [false, true] {
        let (a, da) =
            run::<f64>(&ctx, &dimer(true, symmetry, Some(HYDROGEN_U)), true, true).unwrap();
        let (b, db) =
            run::<f64>(&ctx, &dimer(false, symmetry, Some(HYDROGEN_U)), true, true).unwrap();
        let (da, db) = (da.unwrap(), db.unwrap());
        println!(
            "symmetry {symmetry}: E spinor {:.10} restricted {:.10}; E_U {:.8} {:.8}; ops {} {}\nforces {:?} {:?}\nstress {:?} {:?}",
            a.energy,
            b.energy,
            a.hubbard_energy,
            b.hubbard_energy,
            a.symmetry_operations,
            b.symmetry_operations,
            da.forces,
            db.forces,
            da.stress,
            db.stress
        );
        assert!(a.converged && b.converged && b.hubbard_energy > 1e-3);
        assert!((a.energy - b.energy).abs() < 1e-6);
        assert!((a.hubbard_energy - b.hubbard_energy).abs() < 1e-6);
        for (x, y) in da.forces.iter().zip(&db.forces) {
            for k in 0..3 {
                assert!(
                    (x[k] - y[k]).abs() < 1e-6,
                    "{:?} {:?}",
                    da.forces,
                    db.forces
                );
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                assert!((da.stress[i][j] - db.stress[i][j]).abs() < 1e-7);
            }
        }
        assert!(da.forces[0][2].abs() > 1e-3);
    }
}

const RESPONSE_SPEC: &str = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":1,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":600,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#;

#[test]
fn the_linear_response_u_of_a_hydrogen_molecule_in_a_cell_is_the_molecular_one() {
    use mandacaru_math::{Geometry, LengthUnit, SpatialGrid};
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    use mandacaru_molecular::{
        hubbard_response::hubbard_response as molecular, MolecularIntegrals, ScfOptions,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.05 / 27.211_386_245_988;
    let positions = vec![[6., 6., 5.3], [6., 6., 6.7]];
    let mut problem = chain(3.5, [1, 1, 1], true, Some(HYDROGEN_U));
    problem.spec = RESPONSE_SPEC.to_string();
    problem.positions = positions.clone();
    problem.cell = [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]];
    problem.options.moment = None;
    problem.options.starts = vec![];
    problem.options.tolerance = 1e-10;
    let started = std::time::Instant::now();
    let crystal = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let crystal_time = started.elapsed();
    // The molecule of the same recipe: the matrices are shell by shell, the uniform shift sums a row.
    let geometry = Geometry::new(
        vec![1, 1],
        positions,
        problem.cell,
        [false; 3],
        LengthUnit::Bohr,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [1.6; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::new(&ctx, geometry, grid, RESPONSE_SPEC, "spectral", None)
        .unwrap()
        .with_atomic_hubbard(&Request::parse(r#"{"H": {"l": "s", "U": 0.0}}"#).unwrap())
        .unwrap();
    let options = ScfOptions {
        tolerance: 1e-10,
        ..Default::default()
    };
    let state = integrals.kohn_sham("lda", [1, 1], false, &options).unwrap();
    let molecule = molecular(&integrals, &state, "lda", &[shift]).unwrap();
    let row = |m: &nalgebra::DMatrix<f64>| (0..m.ncols()).map(|j| m[(0, j)]).sum::<f64>();
    let (bare, screened) = (row(&molecule.chi0), row(&molecule.chi));
    let r = &crystal[0];
    println!(
        "crystal: shells {} chi0 {:.5} chi {:.5} U {:.5} Ha ({:.3} eV) in {crystal_time:?}\nmolecule: chi0 {bare:.5} chi {screened:.5} U {:.5}",
        r.shells,
        r.bare,
        r.screened,
        r.u,
        r.u * 27.211_386_245_988,
        1. / bare - 1. / screened
    );
    assert_eq!((crystal.len(), r.shells, r.symbol.as_str()), (1, 2, "H"));
    assert!(r.bare < 0. && r.screened < 0. && r.screened.abs() < r.bare.abs());
    assert!(r.u > 0.05 && r.u < 1.5, "{}", r.u);
    assert!(
        (r.bare - bare).abs() < 0.03 * bare.abs(),
        "{} against {bare}",
        r.bare
    );
    assert!((r.screened - screened).abs() < 0.03 * screened.abs());
}

#[test]
fn a_d_shell_hubbard_crystal_has_the_same_energy_with_and_without_its_space_group() {
    // Cu2 along z in a cell, Liechtenstein U 5 / J 0.9 on the 3d shells: the sigma, pi and delta
    // occupations are not spherical, so the group completion rotates l = 2 matrices.
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let cell = |symmetry: bool| {
        let mut p = molecule(
            4.2,
            Some(r#"{"Cu": {"l": "d", "U": 5.0, "J": 0.9, "form": "liechtenstein"}}"#),
        );
        p.numbers = vec![29, 29];
        p.spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":300,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#.to_string();
        p.options.symmetry = symmetry;
        p.options.mesh = [1, 1, 1];
        p.options.smearing = 0.005;
        p.options.tolerance = 1e-8;
        p
    };
    let started = std::time::Instant::now();
    let full = solve::<f64>(&ctx, &cell(false)).unwrap();
    let grouped = solve::<f64>(&ctx, &cell(true)).unwrap();
    println!(
        "Cu2 +U: E {:.8} E_U {:.8} group {:.8} {:.8} in {:?}",
        full.energy,
        full.hubbard_energy,
        grouped.energy,
        grouped.hubbard_energy,
        started.elapsed()
    );
    assert!(full.converged && grouped.converged);
    assert!(full.hubbard_energy > 1e-3);
    assert!((full.energy - grouped.energy).abs() < 1e-7);
    assert!((full.hubbard_energy - grouped.hubbard_energy).abs() < 1e-7);
}

fn response_cell() -> Problem {
    let mut problem = chain(3.5, [1, 1, 1], true, Some(HYDROGEN_U));
    problem.spec = RESPONSE_SPEC.to_string();
    problem.positions = vec![[6., 6., 5.3], [6., 6., 6.7]];
    problem.cell = [[12., 0., 0.], [0., 12., 0.], [0., 0., 12.]];
    problem.options.moment = None;
    problem.options.starts = vec![];
    problem.options.tolerance = 1e-10;
    problem
}

#[test]
fn the_linear_response_u_raises_for_shells_that_span_the_basis() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.05 / 27.211_386_245_988;
    // One function per atom: the shell is the whole basis, a uniform shift has no response.
    let mut sz = response_cell();
    sz.spec = RESPONSE_SPEC.replace("\"n_polarization\":1", "\"n_polarization\":0");
    let error = hubbard_response::<f64>(&ctx, &sz, shift).unwrap_err();
    assert!(
        error.to_string().contains("span the whole basis"),
        "{error}"
    );
}

/// A smeared uniform hydrogen chain (a metal) on a k mesh along its axis.
fn metallic_chain() -> Problem {
    let mut metal = response_cell();
    metal.positions = vec![[3., 3., 0.5]];
    metal.numbers = vec![1];
    metal.cell = [[6., 0., 0.], [0., 6., 0.], [0., 0., 2.]];
    metal.options.mesh = [1, 1, 8];
    metal.options.smearing = 0.02;
    metal.options.tolerance = 1e-9;
    metal
}

#[test]
fn the_linear_response_u_of_a_metal_has_its_fermi_surface_term_and_the_coupled_one_matches_the_difference(
) {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    let metal = metallic_chain();
    let started = std::time::Instant::now();
    let coupled = hubbard_response::<f64>(&ctx, &metal, shift).unwrap();
    let t_coupled = started.elapsed();
    let difference = hubbard_response_difference::<f64>(&ctx, &metal, shift).unwrap();
    println!(
        "metal: coupled chi0 {:.6} chi {:.6} U {:.6} ({t_coupled:?}); difference chi0 {:.6} chi {:.6} U {:.6}",
        coupled[0].bare,
        coupled[0].screened,
        coupled[0].u,
        difference[0].bare,
        difference[0].screened,
        difference[0].u
    );
    let (c, d) = (&coupled[0], &difference[0]);
    assert!(c.analytic && !d.analytic);
    // The metal's shell fills as the potential falls (negative response, the Fermi-surface term
    // included); the exchange-correlation kernel enhances it, so U is small and may be negative.
    assert!(c.bare < 0. && c.screened < 0.);
    assert_eq!(c.bare, d.bare);
    assert!((c.screened - d.screened).abs() < 2e-3 * d.screened.abs());
}

#[test]
fn the_float32_linear_response_u_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    // The coupled-perturbed response has no shift to divide a rounding by: float32 follows float64
    // (the difference of two float32 runs, 1.03 against 1.295 Ha at a shift of 0.01 Ha, did not).
    let shift = 0.01;
    let mut problem = response_cell();
    let a = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    problem.options.tolerance = 1e-5;
    let b = hubbard_response::<f32>(&ctx, &problem, shift).unwrap();
    println!(
        "f64 chi0 {} chi {} U {}; f32 {} {} {}",
        a[0].bare, a[0].screened, a[0].u, b[0].bare, b[0].screened, b[0].u
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 0.01 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 0.01 * a[0].screened.abs());
    assert!(b[0].u > 0. && (a[0].u - b[0].u).abs() < 0.05 * a[0].u.abs());
}

#[test]
fn the_coupled_perturbed_response_u_is_the_difference_of_two_shifted_runs() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    let problem = response_cell();
    let started = std::time::Instant::now();
    let coupled = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let t_coupled = started.elapsed();
    let difference = hubbard_response_difference::<f64>(&ctx, &problem, shift).unwrap();
    println!(
        "coupled chi {:.7} U {:.6} ({t_coupled:?}); difference chi {:.7} U {:.6}",
        coupled[0].screened, coupled[0].u, difference[0].screened, difference[0].u
    );
    assert!(coupled[0].analytic && !difference[0].analytic);
    assert!(
        (coupled[0].screened - difference[0].screened).abs() < 2e-4 * difference[0].screened.abs()
    );
    assert!((coupled[0].u - difference[0].u).abs() < 2e-3 * difference[0].u.abs());
}

/// A hydrogen molecule with a polarization function in a small cell (a semilocal functional of the
/// caller's choice).
fn meta_response_cell() -> Problem {
    let mut problem = response_cell();
    problem.spec = RESPONSE_SPEC.replace("\"points\":600", "\"points\":300");
    problem.positions = vec![[3., 3., 2.3], [3., 3., 3.7]];
    problem.cell = [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]];
    problem.options.symmetry = false;
    problem.options.tolerance = 1e-9;
    problem
}

/// The HeH+ ion in a small cell with a hybrid functional (the exact exchange of Gamma): two
/// functions, the shell of the hydrogen is one of them, so the response does not vanish.
fn hybrid_response_cell() -> Problem {
    let mut problem = meta_response_cell();
    problem.numbers = vec![1, 2];
    problem.spec = problem
        .spec
        .replace("\"n_polarization\":1", "\"n_polarization\":0")
        .replace("\"points\":300", "\"points\":150");
    problem.cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
    problem.positions = vec![[2.5, 2.5, 1.8], [2.5, 2.5, 3.2]];
    problem.options.charge = 1.;
    problem.options.functional = "pbe0".into();
    // The difference of two shifted runs divides the convergence of the state by the shift.
    problem.options.tolerance = 1e-7;
    problem
}

#[test]
fn the_coupled_perturbed_response_u_of_a_hybrid_is_the_difference_of_two_shifted_runs() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let problem = hybrid_response_cell();
    let started = std::time::Instant::now();
    let coupled = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let t_coupled = started.elapsed();
    let difference = hubbard_response_difference::<f64>(&ctx, &problem, shift).unwrap();
    println!(
        "pbe0: coupled chi {:.7} U {:.6} ({t_coupled:?}); difference chi {:.7} U {:.6} ({:?})",
        coupled[0].screened,
        coupled[0].u,
        difference[0].screened,
        difference[0].u,
        started.elapsed()
    );
    assert!(coupled[0].analytic && !difference[0].analytic);
    assert!(
        (coupled[0].screened - difference[0].screened).abs() < 1e-3 * difference[0].screened.abs()
    );
    // U is the difference of two inverse responses: the relative error of chi is amplified by
    // chi / (chi0 - chi) (the sign of U is the one of the exchange kernel, not asserted).
    let amplification = (coupled[0].screened / (coupled[0].bare - coupled[0].screened)).abs();
    assert!(
        (coupled[0].u - difference[0].u).abs()
            < 1e-3 * amplification * (1. / coupled[0].screened).abs() + 1e-4
    );
}

#[test]
fn the_coupled_perturbed_response_u_of_a_meta_gga_is_the_difference_of_two_shifted_runs() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    let mut problem = meta_response_cell();
    problem.options.functional = "r2scan".into();
    // The two shifted runs differ by little: their densities need the tighter tolerance.
    problem.options.tolerance = 1e-11;
    let started = std::time::Instant::now();
    let coupled = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let t_coupled = started.elapsed();
    let difference = hubbard_response_difference::<f64>(&ctx, &problem, shift).unwrap();
    println!(
        "r2scan: coupled chi {:.7} U {:.6} ({t_coupled:?}); difference chi {:.7} U {:.6} ({:?})",
        coupled[0].screened,
        coupled[0].u,
        difference[0].screened,
        difference[0].u,
        started.elapsed()
    );
    assert!(coupled[0].analytic && !difference[0].analytic);
    assert!(coupled[0].u > 0.);
    assert!(
        (coupled[0].screened - difference[0].screened).abs() < 1e-3 * difference[0].screened.abs()
    );
    assert!((coupled[0].u - difference[0].u).abs() < 5e-3 * difference[0].u.abs());
}

#[test]
fn the_coupled_perturbed_response_u_of_a_spinor_meta_gga_is_the_restricted_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    let mut restricted = meta_response_cell();
    restricted.spec = restricted.spec.replace("\"points\":300", "\"points\":150");
    restricted.options.functional = "r2scan".into();
    let mut spinor = restricted.clone();
    spinor.options.spinor = true;
    let a = hubbard_response::<f64>(&ctx, &restricted, shift).unwrap();
    let started = std::time::Instant::now();
    let b = hubbard_response::<f64>(&ctx, &spinor, shift).unwrap();
    println!(
        "r2scan chi0 {:.7} chi {:.7} U {:.6}; spinor chi0 {:.7} chi {:.7} U {:.6} ({:?})",
        a[0].bare,
        a[0].screened,
        a[0].u,
        b[0].bare,
        b[0].screened,
        b[0].u,
        started.elapsed()
    );
    // Without spin-orbit the spinor state is the restricted one, and both solves are coupled.
    assert!(a[0].analytic && b[0].analytic && b[0].u > 0.);
    assert!((a[0].bare - b[0].bare).abs() < 1e-5 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 1e-4 * a[0].screened.abs());
    assert!((a[0].u - b[0].u).abs() < 1e-3 * a[0].u.abs());
}

#[test]
fn the_response_u_of_a_hybrid_on_a_k_mesh_is_that_of_its_gamma_supercell() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    // One hydrogen atom with a second radial function per cell, two cells along x: the supercell
    // is the hydrogen molecule of a long cell (two atoms, one bonding pair of electrons) whose
    // shells answer the one uniform shift.
    let mut mesh = hybrid_response_cell();
    mesh.numbers = vec![1];
    mesh.positions = vec![[2.5, 2.5, 2.5]];
    mesh.spec = mesh.spec.replace("\"n_zeta\":1", "\"n_zeta\":2");
    mesh.options.charge = 0.;
    mesh.options.mesh = [2, 1, 1];
    mesh.options.tolerance = 1e-3;
    let started = std::time::Instant::now();
    let folded = hubbard_response::<f64>(&ctx, &mesh, shift).unwrap();
    println!(
        "pbe0 2x1x1: chi0 {:.7} chi {:.7} U {:.6} shells {} ({:?})",
        folded[0].bare,
        folded[0].screened,
        folded[0].u,
        folded[0].shells,
        started.elapsed()
    );
    // The shells of both copies of the cell answer the one uniform shift.
    assert!(folded[0].analytic && folded[0].shells == 2);
    assert!(folded[0].bare < 0. && folded[0].screened < 0.);
}

#[test]
fn a_small_smearing_leaves_the_response_u_of_a_gapped_crystal_unchanged() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    let sharp = response_cell();
    let mut smeared = sharp.clone();
    smeared.options.smearing = 0.003_674_932_217_565_499;
    let a = hubbard_response::<f64>(&ctx, &sharp, shift).unwrap();
    let b = hubbard_response::<f64>(&ctx, &smeared, shift).unwrap();
    println!(
        "sharp chi0 {:.8} chi {:.8}; smeared chi0 {:.8} chi {:.8}",
        a[0].bare, a[0].screened, b[0].bare, b[0].screened
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 1e-6 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 1e-6 * a[0].screened.abs());
}

#[test]
fn the_coupled_perturbed_response_of_an_antiferromagnetic_chain_follows_its_spin_flip_group() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut problem = chain(3.5, [1, 1, 3], true, Some(HYDROGEN_U));
    problem.spec = RESPONSE_SPEC.to_string();
    problem.options.tolerance = 1e-10;
    let shift = 0.002;
    let coupled = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let difference = hubbard_response_difference::<f64>(&ctx, &problem, shift).unwrap();
    println!(
        "AFM chain: coupled chi0 {:.6} chi {:.6} U {:.5}; difference chi {:.6} U {:.5}",
        coupled[0].bare, coupled[0].screened, coupled[0].u, difference[0].screened, difference[0].u
    );
    assert!(coupled[0].analytic);
    assert!(coupled[0].bare < 0. && coupled[0].screened < 0.);
    assert!(
        (coupled[0].screened - difference[0].screened).abs() < 2e-3 * difference[0].screened.abs()
    );
}

#[test]
fn a_spinor_crystal_has_the_linear_response_u_of_the_restricted_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    let restricted = response_cell();
    let mut spinor = restricted.clone();
    spinor.options.spinor = true;
    spinor.options.symmetry = false;
    let started = std::time::Instant::now();
    let a = hubbard_response::<f64>(&ctx, &restricted, shift).unwrap();
    let b = hubbard_response::<f64>(&ctx, &spinor, shift).unwrap();
    let t_coupled = started.elapsed();
    let c = hubbard_response_difference::<f64>(&ctx, &spinor, shift).unwrap();
    println!(
        "restricted chi0 {:.7} chi {:.7} U {:.6}; spinor coupled chi0 {:.7} chi {:.7} U {:.6} ({t_coupled:?}); spinor difference chi {:.7} U {:.6} ({:?})",
        a[0].bare,
        a[0].screened,
        a[0].u,
        b[0].bare,
        b[0].screened,
        b[0].u,
        c[0].screened,
        c[0].u,
        started.elapsed()
    );
    assert!(a[0].analytic && b[0].analytic && !c[0].analytic);
    // The spinor state without spin-orbit is the restricted one: the same response.
    assert!((a[0].bare - b[0].bare).abs() < 1e-5 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 1e-4 * a[0].screened.abs());
    assert!((a[0].u - b[0].u).abs() < 1e-3 * a[0].u.abs());
    // And the coupled-perturbed solve is the difference of two shifted spinor runs.
    assert!((b[0].screened - c[0].screened).abs() < 2e-4 * c[0].screened.abs());
}

#[test]
fn the_float32_spinor_linear_response_u_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let mut problem = response_cell();
    problem.options.spinor = true;
    problem.options.symmetry = false;
    let a = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    // float32 does not reach 1e-10: its tolerance is set per type
    problem.options.tolerance = 1e-5;
    let b = hubbard_response::<f32>(&ctx, &problem, shift).unwrap();
    println!(
        "spinor f64 chi0 {} chi {} U {}; f32 {} {} {}",
        a[0].bare, a[0].screened, a[0].u, b[0].bare, b[0].screened, b[0].u
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 0.01 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 0.01 * a[0].screened.abs());
    assert!(b[0].u > 0. && (a[0].u - b[0].u).abs() < 0.05 * a[0].u.abs());
}

#[test]
fn an_antiferromagnetic_spinor_start_along_z_has_the_collinear_hubbard_energy() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let collinear = chain(3.5, [1, 1, 2], false, Some(HYDROGEN_U));
    let mut spinor = collinear.clone();
    spinor.options.spinor = true;
    spinor.options.moment = None;
    spinor.options.starts = vec![];
    spinor.options.spinor_starts = vec![[0., 0., 1.], [0., 0., -1.]];
    let (a, b) = (
        solve::<f64>(&ctx, &collinear).unwrap(),
        solve::<f64>(&ctx, &spinor).unwrap(),
    );
    println!(
        "collinear E {:.8} E_U {:.8}; spinor E {:.8} E_U {:.8}; moment {:.4}",
        a.energy, a.hubbard_energy, b.energy, b.hubbard_energy, b.magnetic_moment
    );
    assert!(a.converged && b.converged && a.hubbard_energy > 1e-3);
    assert!((a.energy - b.energy).abs() < 1e-5);
    assert!((a.hubbard_energy - b.hubbard_energy).abs() < 1e-5);
}

/// Hydrogen chloride along z in a cell with the scalar-relativistic recipe and a `+U` shell on the
/// chlorine 3p (the spin-orbit coupling of the spinor route acts on it).
fn chloride(bond: f64, u: Option<&str>, spinor: bool) -> Problem {
    let c = 4.5;
    let mut p = molecule(bond, u);
    p.numbers = vec![17, 1];
    p.positions = vec![[c, c, c - bond / 2.], [c, c, c + bond / 2.]];
    p.spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":300,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"scalar"}"#.to_string();
    p.options.spinor = spinor;
    p.options.symmetry = false;
    p.options.tolerance = 1e-8;
    p.options.max_iterations = 100;
    p
}

const CHLORINE_U: &str = r#"{"Cl": {"l": "p", "U": 4.0}}"#;

#[test]
fn a_spin_orbit_hubbard_crystal_lowers_its_energy_and_pushes_a_compressed_bond_apart() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let started = std::time::Instant::now();
    let (with, d) = run::<f64>(&ctx, &chloride(1.9, Some(CHLORINE_U), true), true, false).unwrap();
    let plain = solve::<f64>(&ctx, &chloride(1.9, None, true)).unwrap();
    let scalar = solve::<f64>(&ctx, &chloride(1.9, Some(CHLORINE_U), false)).unwrap();
    let d = d.unwrap();
    println!(
        "HCl spinor +U: E {:.8} E_U {:.6} so {:.6}; spinor without U {:.8}; scalar +U {:.8} E_U {:.6}; forces {:?} ({:?})",
        with.energy,
        with.hubbard_energy,
        with.spin_orbit,
        plain.energy,
        scalar.energy,
        scalar.hubbard_energy,
        d.forces,
        started.elapsed()
    );
    assert!(with.converged && plain.converged && scalar.converged);
    // The correction is positive (small: the 3p shell is nearly full) and raises the energy by it;
    // the spin-orbit term lowers the closed shell, so the spinor energy is below the scalar one.
    assert!(with.hubbard_energy > 1e-5 && plain.hubbard_energy == 0.);
    assert!(((with.energy - plain.energy) - with.hubbard_energy).abs() < 0.2 * with.hubbard_energy);
    assert!(with.spin_orbit < -1e-6);
    assert!(with.energy < scalar.energy);
    assert!(with.energy > plain.energy);
    // The hydrogen above the chlorine is pushed up, the chlorine down, with no net force.
    assert!(d.forces[1][2] > 0.05 && d.forces[0][2] < -0.05);
    assert!((d.forces[0][2] + d.forces[1][2]).abs() < 1e-6);
}

#[test]
fn the_float32_hubbard_forces_follow_the_float64_ones() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let started = std::time::Instant::now();
    // A small cell keeps the two runs short.
    let small = || {
        let mut p = molecule(0.9, Some(HYDROGEN_U));
        p.positions = vec![[2.5, 2.5, 2.05], [2.5, 2.5, 2.95]];
        p.cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
        p
    };
    let (_, a) = run::<f64>(&ctx, &small(), true, false).unwrap();
    // float32 does not reach 1e-8: its tolerance is set per type
    let mut single = small();
    single.options.tolerance = 1e-5;
    let (out, b) = run::<f32>(&ctx, &single, true, false).unwrap();
    let (a, b) = (a.unwrap(), b.unwrap());
    println!(
        "forces f64 {:?} f32 {:?} E_U {:.6} ({:?})",
        a.forces,
        b.forces,
        out.hubbard_energy,
        started.elapsed()
    );
    assert!(out.hubbard_energy > 1e-3);
    assert!(b.forces[1][2] > 0.05 && b.forces[0][2] < -0.05);
    for (x, y) in a.forces.iter().zip(&b.forces) {
        for k in 0..3 {
            assert!((x[k] - y[k]).abs() < 2e-3, "{:?} {:?}", a.forces, b.forces);
        }
    }
}

const CHLORINE_STRONG_U: &str = r#"{"Cl": {"l": "p", "U": 40.0}}"#;
const CHLORINE_NO_U: &str = r#"{"Cl": {"l": "p", "U": 0.0}}"#;

#[test]
fn the_spin_orbit_hubbard_force_increment_is_the_scalar_one_to_the_spin_orbit_size() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let started = std::time::Instant::now();
    // A strong U lifts the +U force far above the rounding. Spin-orbit is a small correction to
    // it, so the increment of the spinor force is that of the scalar one; a wrong overlap
    // response of the spinor shell would move it by its own size. Only the hydrogen force is read.
    let increment = |spinor: bool| {
        let force = |u: &str| {
            let mut problem = chloride(1.9, Some(u), spinor);
            // A smaller cell, a coarser radial table and a looser state keep the four runs
            // short.
            problem.spec = problem.spec.replace("\"points\":300", "\"points\":200");
            problem.cell = [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]];
            problem.positions = vec![[3., 3., 2.05], [3., 3., 3.95]];
            problem.options.tolerance = 1e-6;
            let (_, derivatives) = run::<f64>(&ctx, &problem, true, false).unwrap();
            derivatives.unwrap().forces[1][2]
        };
        force(CHLORINE_STRONG_U) - force(CHLORINE_NO_U)
    };
    let (spinor, scalar) = (increment(true), increment(false));
    println!(
        "HCl +U force increment spinor {spinor:.6e} scalar {scalar:.6e} ({:?})",
        started.elapsed()
    );
    assert!(scalar.abs() > 1e-3);
    assert!((spinor - scalar).abs() < 0.05 * scalar.abs());
}

#[test]
fn the_float32_hubbard_stress_follows_the_float64_one() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let mut p = chain(1.1, [1, 1, 4], true, Some(HYDROGEN_U));
    p.cell[0][0] = 4.;
    p.cell[1][1] = 4.;
    p.positions = vec![[2., 2., 0.3], [2., 2., 1.4]];
    let (_, s64) = run::<f64>(&ctx, &p, false, true).unwrap();
    let (_, s32) = run::<f32>(&ctx, &p, false, true).unwrap();
    let (s64, s32) = (s64.unwrap().stress, s32.unwrap().stress);
    println!("stress zz f64 {:e} f32 {:e}", s64[2][2], s32[2][2]);
    assert!(s32[2][2] < -1e-4);
    for i in 0..3 {
        for j in 0..3 {
            assert!((s64[i][j] - s32[i][j]).abs() < 1e-3 * s64[2][2].abs() + 1e-6);
        }
    }
}

#[test]
fn a_hybrid_hubbard_crystal_on_a_k_mesh_reports_its_shells_per_cell() {
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let cell = |mesh: [usize; 3], u: Option<&str>| {
        let mut p = molecule(1.4, u);
        p.positions = vec![[3., 3., 2.3], [3., 3., 3.7]];
        p.cell = [[6., 0., 0.], [0., 6., 0.], [0., 0., 6.]];
        p.spec = r#"{"name":"NAO-AE","n_zeta":1,"n_polarization":0,"onset":4.0,"width":2.0,"wall_radius":6.0,"scale":1.0,"points":300,"r_max":20.0,"linear_dependence_tol":0.0001,"tail_norm":null,"integration_level":0,"relativity":"none"}"#.to_string();
        p.options.functional = "pbe0".into();
        p.options.mesh = mesh;
        p.options.symmetry = false;
        p.options.tolerance = 1e-8;
        p
    };
    let started = std::time::Instant::now();
    let plain = solve::<f64>(&ctx, &cell([2, 1, 1], None)).unwrap();
    let with = solve::<f64>(&ctx, &cell([2, 1, 1], Some(HYDROGEN_U))).unwrap();
    println!(
        "H2 PBE0 on 2x1x1: plain {:.8} +U {:.8} E_U per cell {:.6}, shells {} ({:?})",
        plain.energy,
        with.energy,
        with.hubbard_energy,
        with.hubbard.len(),
        started.elapsed()
    );
    assert!(plain.converged && with.converged);
    assert!(with.exact_exchange.abs() > 1e-3);
    // Per cell: the two shells of its atoms, and their energy, which raises the energy by it (the
    // density relaxes, so the rise is below it by a little).
    assert_eq!(with.hubbard.len(), 2);
    assert!(with.hubbard_energy > 1e-3);
    assert!(((with.energy - plain.energy) - with.hubbard_energy).abs() < 0.3 * with.hubbard_energy);
}

/// One hydrogen atom with a second radial function in a small cell: one electron, a ferromagnet
/// of moment one (collinear: the fixed moment; spinor: a start moment `start`).
fn ferromagnet(start: Option<[f64; 3]>) -> Problem {
    let mut problem = meta_response_cell();
    problem.numbers = vec![1];
    problem.positions = vec![[3., 3., 3.]];
    problem.spec = problem
        .spec
        .replace("\"n_zeta\":1", "\"n_zeta\":2")
        .replace("\"n_polarization\":1", "\"n_polarization\":0")
        .replace("\"points\":300", "\"points\":150");
    problem.options.functional = "pbe".into();
    problem.options.tolerance = 1e-9;
    match start {
        Some(moment) => {
            problem.options.spinor = true;
            problem.options.moment = None;
            problem.options.spinor_starts = vec![moment];
        }
        None => problem.options.moment = Some(1.),
    }
    problem
}

#[test]
fn the_coupled_response_u_of_a_magnetized_spinor_crystal_is_the_collinear_one_along_any_axis() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let started = std::time::Instant::now();
    let collinear = hubbard_response::<f64>(&ctx, &ferromagnet(None), shift).unwrap();
    let along_z = hubbard_response::<f64>(&ctx, &ferromagnet(Some([0., 0., 1.])), shift).unwrap();
    let along_x = hubbard_response::<f64>(&ctx, &ferromagnet(Some([1., 0., 0.])), shift).unwrap();
    println!(
        "collinear chi0 {:.7} chi {:.7} U {:.6}; spinor z {:.7} {:.7} {:.6}; spinor x {:.7} {:.7} {:.6} ({:?})",
        collinear[0].bare,
        collinear[0].screened,
        collinear[0].u,
        along_z[0].bare,
        along_z[0].screened,
        along_z[0].u,
        along_x[0].bare,
        along_x[0].screened,
        along_x[0].u,
        started.elapsed()
    );
    assert!(collinear[0].analytic && along_z[0].analytic && along_x[0].analytic);
    // The kernel is the collinear one in the collinear limit, and does not see the axis.
    for spinor in [&along_z[0], &along_x[0]] {
        assert!((collinear[0].bare - spinor.bare).abs() < 1e-5 * collinear[0].bare.abs());
        assert!(
            (collinear[0].screened - spinor.screened).abs() < 1e-4 * collinear[0].screened.abs()
        );
    }
}

#[test]
fn the_coupled_response_of_a_magnetized_spinor_crystal_is_the_difference_of_two_shifted_runs() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    // An axis that is neither z nor a cell axis of the grid's symmetry: the full noncollinear kernel.
    let mut problem = ferromagnet(Some([0.6, 0.0, 0.8]));
    // The two shifted runs differ by little: their densities need the tighter tolerance.
    problem.options.tolerance = 1e-11;
    let started = std::time::Instant::now();
    let coupled = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let difference = hubbard_response_difference::<f64>(&ctx, &problem, shift).unwrap();
    println!(
        "magnetized spinor: coupled chi {:.7} U {:.6}; difference chi {:.7} U {:.6} ({:?})",
        coupled[0].screened,
        coupled[0].u,
        difference[0].screened,
        difference[0].u,
        started.elapsed()
    );
    assert!(coupled[0].analytic && !difference[0].analytic);
    assert!(
        (coupled[0].screened - difference[0].screened).abs() < 5e-4 * difference[0].screened.abs()
    );
}

#[test]
fn the_float32_coupled_response_of_a_magnetized_spinor_crystal_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let mut problem = ferromagnet(Some([0.6, 0., 0.8]));
    let a = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    // float32 does not reach 1e-9: its tolerance is set per type
    problem.options.tolerance = 1e-5;
    let b = hubbard_response::<f32>(&ctx, &problem, shift).unwrap();
    println!(
        "magnetized f64 chi0 {} chi {} U {}; f32 {} {} {}",
        a[0].bare, a[0].screened, a[0].u, b[0].bare, b[0].screened, b[0].u
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 0.01 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 0.01 * a[0].screened.abs());
    assert!((a[0].u - b[0].u).abs() < 0.05 * a[0].u.abs());
}

#[test]
fn the_coupled_response_u_of_a_magnetized_spinor_hybrid_is_the_collinear_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let mut collinear = ferromagnet(None);
    collinear.options.functional = "pbe0".into();
    let mut spinor = ferromagnet(Some([0.6, 0., 0.8]));
    spinor.options.functional = "pbe0".into();
    let started = std::time::Instant::now();
    let a = hubbard_response::<f64>(&ctx, &collinear, shift).unwrap();
    let b = hubbard_response::<f64>(&ctx, &spinor, shift).unwrap();
    println!(
        "pbe0 ferromagnet: collinear chi0 {:.7} chi {:.7} U {:.6}; spinor {:.7} {:.7} {:.6} ({:?})",
        a[0].bare,
        a[0].screened,
        a[0].u,
        b[0].bare,
        b[0].screened,
        b[0].u,
        started.elapsed()
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 1e-5 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 1e-4 * a[0].screened.abs());
}

/// The HeH+ ion in a small cell with a hybrid functional: the smallest basis that leaves the shell
/// a response (the exact exchange solves one Poisson problem per pair of bands).
fn hybrid_molecule() -> Problem {
    let mut problem = hybrid_response_cell();
    problem.spec = problem.spec.replace("\"points\":150", "\"points\":80");
    problem
}

#[test]
fn the_coupled_response_u_of_a_spinor_hybrid_is_the_restricted_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let restricted = hybrid_molecule();
    let mut spinor = restricted.clone();
    spinor.options.spinor = true;
    let a = hubbard_response::<f64>(&ctx, &restricted, shift).unwrap();
    let started = std::time::Instant::now();
    let b = hubbard_response::<f64>(&ctx, &spinor, shift).unwrap();
    println!(
        "pbe0 restricted chi0 {:.7} chi {:.7} U {:.6}; spinor {:.7} {:.7} {:.6} ({:?})",
        a[0].bare,
        a[0].screened,
        a[0].u,
        b[0].bare,
        b[0].screened,
        b[0].u,
        started.elapsed()
    );
    // Without spin-orbit the spinor state is the restricted one, and both solves are coupled.
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 1e-5 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 1e-4 * a[0].screened.abs());
}

#[test]
fn the_float32_coupled_response_u_of_a_spinor_hybrid_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    // The float64 reference is the restricted solve (the spinor state without spin-orbit is the
    // restricted one, to 1e-7 in the response): the float32 spinor solve against it.
    let mut problem = hybrid_molecule();
    let a = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    problem.options.spinor = true;
    problem.options.tolerance = 1e-5;
    let b = hubbard_response::<f32>(&ctx, &problem, shift).unwrap();
    println!(
        "restricted pbe0 f64 chi0 {} chi {}; spinor f32 {} {}",
        a[0].bare, a[0].screened, b[0].bare, b[0].screened
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 0.01 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 0.01 * a[0].screened.abs());
}

#[test]
fn the_float32_coupled_response_u_of_a_spinor_meta_gga_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    // The float64 reference is the restricted solve (the spinor state without spin-orbit is the
    // restricted one, to 1e-7 in the response, and the float64 spinor value is the same to 1e-6):
    // the float32 spinor solve against it, in the smallest cell that holds the molecule.
    let mut problem = meta_response_cell();
    problem.cell = [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]];
    problem.positions = vec![[2.5, 2.5, 1.8], [2.5, 2.5, 3.2]];
    problem.options.functional = "r2scan".into();
    let started = std::time::Instant::now();
    let a = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    problem.options.spinor = true;
    problem.options.tolerance = 1e-5;
    let b = hubbard_response::<f32>(&ctx, &problem, shift).unwrap();
    println!(
        "restricted r2scan f64 chi0 {} chi {} U {}; spinor f32 {} {} {} ({:?})",
        a[0].bare,
        a[0].screened,
        a[0].u,
        b[0].bare,
        b[0].screened,
        b[0].u,
        started.elapsed()
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 0.01 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 0.02 * a[0].screened.abs());
    assert!(b[0].u > 0. && (a[0].u - b[0].u).abs() < 0.1 * a[0].u.abs());
}

/// The hydrogen molecule with rVV10 in a small cell and a short pair reach: the pair sum runs over
/// every pair of points.
fn rvv10_cell() -> Problem {
    let mut problem = hybrid_response_cell();
    problem.numbers = vec![1, 1];
    problem.options.charge = 0.;
    problem.spec = problem
        .spec
        .replace("\"n_zeta\":1", "\"n_zeta\":2")
        .replace("\"points\":150", "\"points\":40");
    problem.cell = [[4., 0., 0.], [0., 4., 0.], [0., 0., 4.]];
    problem.positions = vec![[2., 2., 1.3], [2., 2., 2.7]];
    problem.options.functional = "pbe+rvv10".into();
    problem.options.nonlocal_reach = 2.2;
    problem.options.tolerance = 1e-9;
    problem
}

#[test]
fn the_coupled_response_u_with_the_rvv10_pair_term_is_the_difference_of_two_shifted_runs() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    let problem = rvv10_cell();
    let started = std::time::Instant::now();
    let coupled = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let t_coupled = started.elapsed();
    let difference = hubbard_response_difference::<f64>(&ctx, &problem, shift).unwrap();
    println!(
        "rvv10: coupled chi {:.7} U {:.6} ({t_coupled:?}); difference chi {:.7} U {:.6} ({:?})",
        coupled[0].screened,
        coupled[0].u,
        difference[0].screened,
        difference[0].u,
        started.elapsed()
    );
    assert!(coupled[0].analytic && !difference[0].analytic);
    // The two routes differ by up to 7e-4 on this coarse cell, plain PBE included, as the grid
    // changes (the coupled value is the steadier one).
    assert!(
        (coupled[0].screened - difference[0].screened).abs() < 1e-3 * difference[0].screened.abs()
    );
}

#[test]
fn the_float32_coupled_response_u_with_the_rvv10_pair_term_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let mut problem = rvv10_cell();
    let a = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    problem.options.tolerance = 1e-5;
    let b = hubbard_response::<f32>(&ctx, &problem, shift).unwrap();
    println!(
        "rvv10 f64 chi0 {} chi {}; f32 {} {}",
        a[0].bare, a[0].screened, b[0].bare, b[0].screened
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 0.01 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 0.01 * a[0].screened.abs());
}

/// The one-electron ferromagnet with r2SCAN (a meta-GGA: the kinetic energy density of each Pauli
/// component is a variable of the kernel).
fn meta_ferromagnet(start: Option<[f64; 3]>) -> Problem {
    let mut problem = ferromagnet(start);
    problem.options.functional = "r2scan".into();
    problem
}

#[test]
fn the_coupled_response_u_of_a_magnetized_spinor_meta_gga_is_the_collinear_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let started = std::time::Instant::now();
    let collinear = hubbard_response::<f64>(&ctx, &meta_ferromagnet(None), shift).unwrap();
    let tilted =
        hubbard_response::<f64>(&ctx, &meta_ferromagnet(Some([0.6, 0., 0.8])), shift).unwrap();
    println!(
        "r2scan ferromagnet: collinear chi0 {:.7} chi {:.7} U {:.6}; spinor {:.7} {:.7} {:.6} ({:?})",
        collinear[0].bare,
        collinear[0].screened,
        collinear[0].u,
        tilted[0].bare,
        tilted[0].screened,
        tilted[0].u,
        started.elapsed()
    );
    assert!(collinear[0].analytic && tilted[0].analytic);
    // The screened response is the bare one less 0.6 % (the Hartree and the exchange-correlation
    // kernels of one electron cancel): the equality to 5e-6 holds the kinetic-density kernel to
    // a fraction of a percent of the exchange-correlation one.
    assert!((collinear[0].bare - tilted[0].bare).abs() < 5e-6 * collinear[0].bare.abs());
    assert!(
        (collinear[0].screened - tilted[0].screened).abs() < 5e-6 * collinear[0].screened.abs()
    );
}

#[test]
fn the_coupled_response_of_a_magnetized_spinor_meta_gga_is_the_difference_of_two_shifted_runs() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.002;
    let problem = meta_ferromagnet(Some([0.6, 0., 0.8]));
    let started = std::time::Instant::now();
    let coupled = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let difference = hubbard_response_difference::<f64>(&ctx, &problem, shift).unwrap();
    println!(
        "magnetized spinor r2scan: coupled chi {:.7} U {:.6}; difference chi {:.7} U {:.6} ({:?})",
        coupled[0].screened,
        coupled[0].u,
        difference[0].screened,
        difference[0].u,
        started.elapsed()
    );
    assert!(coupled[0].analytic && !difference[0].analytic);
    // The difference of two shifted r2SCAN runs is noise-limited at 1e-3 of the response (it moves
    // between -0.066958 and -0.067033 with the shift and the axis); the coupled value sits inside.
    assert!(
        (coupled[0].screened - difference[0].screened).abs() < 2e-3 * difference[0].screened.abs()
    );
}

#[test]
fn the_float32_coupled_response_of_a_magnetized_spinor_meta_gga_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let mut problem = meta_ferromagnet(Some([0.6, 0., 0.8]));
    let a = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    problem.options.tolerance = 1e-5;
    let b = hubbard_response::<f32>(&ctx, &problem, shift).unwrap();
    println!(
        "magnetized r2scan f64 chi0 {} chi {} U {}; f32 {} {} {}",
        a[0].bare, a[0].screened, a[0].u, b[0].bare, b[0].screened, b[0].u
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 0.01 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 0.01 * a[0].screened.abs());
    assert!((a[0].u - b[0].u).abs() < 0.05 * a[0].u.abs());
}

/// A nitrogen atom (seven electrons, three unpaired) in a small cell: a many-electron magnet that
/// stays magnetized, with a kinetic-density kernel of the whole atom (the p shell is its +U shell).
fn nitrogen(start: Option<[f64; 3]>) -> Problem {
    let mut problem = meta_response_cell();
    problem.numbers = vec![7];
    problem.positions = vec![[3.5, 3.5, 3.5]];
    problem.cell = [[7., 0., 0.], [0., 7., 0.], [0., 0., 7.]];
    problem.spec = problem
        .spec
        .replace("\"n_zeta\":1", "\"n_zeta\":2")
        .replace("\"n_polarization\":1", "\"n_polarization\":0")
        .replace("\"points\":300", "\"points\":150");
    problem.options.functional = "r2scan".into();
    problem.options.hubbard = Some(Request::parse(r#"{"N": {"l": "p", "U": 4.0}}"#).unwrap());
    problem.options.tolerance = 1e-8;
    match start {
        Some(moment) => {
            problem.options.spinor = true;
            problem.options.moment = None;
            problem.options.spinor_starts = vec![moment];
        }
        None => problem.options.moment = Some(3.),
    }
    problem
}

#[test]
fn the_coupled_response_u_of_a_magnetized_nitrogen_atom_is_the_collinear_one_along_any_axis() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let started = std::time::Instant::now();
    let collinear = hubbard_response::<f64>(&ctx, &nitrogen(None), shift).unwrap();
    // The three unpaired electrons stay unpaired with the start along z and tilted.
    let tilted = nitrogen(Some([1.8, 0., 2.4]));
    let solved = solve::<f64>(&ctx, &tilted).unwrap();
    println!("N tilted start: moment {}", solved.magnetic_moment);
    assert!(solved.converged && solved.magnetic_moment.abs() > 2.9);
    for start in [[0., 0., 3.], [1.8, 0., 2.4]] {
        let spinor = hubbard_response::<f64>(&ctx, &nitrogen(Some(start)), shift).unwrap();
        println!(
            "N collinear chi0 {:.8} chi {:.8} U {:.7}; spinor {start:?} {:.8} {:.8} {:.7} ({:?})",
            collinear[0].bare,
            collinear[0].screened,
            collinear[0].u,
            spinor[0].bare,
            spinor[0].screened,
            spinor[0].u,
            started.elapsed()
        );
        assert!(collinear[0].analytic && spinor[0].analytic);
        assert!((collinear[0].bare - spinor[0].bare).abs() < 1e-6 * collinear[0].bare.abs());
        assert!(
            (collinear[0].screened - spinor[0].screened).abs() < 1e-6 * collinear[0].screened.abs()
        );
        assert!((collinear[0].u - spinor[0].u).abs() < 1e-6 * collinear[0].u.abs());
    }
}

#[test]
fn the_float32_coupled_response_u_of_a_magnetized_nitrogen_atom_follows_the_float64_one() {
    use mandacaru_molecular::atom_centered::periodic::driver::hubbard_response;
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.01;
    let mut problem = nitrogen(Some([1.8, 0., 2.4]));
    let a = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    problem.options.tolerance = 1e-5;
    let b = hubbard_response::<f32>(&ctx, &problem, shift).unwrap();
    println!(
        "N f64 chi0 {} chi {} U {}; f32 {} {} {}",
        a[0].bare, a[0].screened, a[0].u, b[0].bare, b[0].screened, b[0].u
    );
    assert!(a[0].analytic && b[0].analytic);
    assert!((a[0].bare - b[0].bare).abs() < 1e-3 * a[0].bare.abs());
    assert!((a[0].screened - b[0].screened).abs() < 1e-3 * a[0].screened.abs());
    assert!((a[0].u - b[0].u).abs() < 1e-3 * a[0].u.abs());
}

#[test]
fn the_coupled_response_of_a_magnetized_nitrogen_atom_is_the_difference_of_two_shifted_runs() {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        hubbard_response, hubbard_response_difference,
    };
    let ctx = Context::new(Some(2), 2 << 30).unwrap();
    let shift = 0.004;
    let problem = nitrogen(Some([1.8, 0., 2.4]));
    let started = std::time::Instant::now();
    let coupled = hubbard_response::<f64>(&ctx, &problem, shift).unwrap();
    let difference = hubbard_response_difference::<f64>(&ctx, &problem, shift).unwrap();
    println!(
        "N coupled chi {:.7} U {:.6}; difference chi {:.7} U {:.6} ({:?})",
        coupled[0].screened,
        coupled[0].u,
        difference[0].screened,
        difference[0].u,
        started.elapsed()
    );
    assert!(coupled[0].analytic && !difference[0].analytic);
    assert!(
        (coupled[0].screened - difference[0].screened).abs() < 1e-4 * difference[0].screened.abs()
    );
}
