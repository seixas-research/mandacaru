//! The plane-wave ground state (`mandacaru_periodic::plane_waves`) on small cells: the operators
//! `H` and `S` of a k-point, the SCF of silicon at both precisions, the variational bound of the
//! basis, the diamond multiplets at Gamma, and what the route refuses.

use crate::setup_support::{self, Spec};
use mandacaru_math::{fft::Fft3, Context, Real};
use mandacaru_paw::record::PawDataset;
use mandacaru_periodic::{
    plane_waves::{self, Basis, KOperator, Projections, Request},
    real::PeriodicReal,
    setup::{
        parse::{create_medium_setup, SetupInput},
        PeriodicSetup,
    },
    Crystal, Options,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::Arc;

const EV: f64 = 27.211386245988;

/// The density grid points per axis that hold the products of the plane waves of `cutoff` (Hartree)
/// in the Si primitive cell (lattice vectors of length a / sqrt 2, a = 10.26 Bohr).
fn grid_for(cutoff: f64) -> usize {
    let length = 10.26 / 2f64.sqrt();
    let reach = ((2. * cutoff).sqrt() * length / (2. * std::f64::consts::PI)).ceil() as usize;
    4 * reach + 3
}

/// Silicon on the whole mesh `mesh`, with the grid for `cutoff`.
fn silicon(cutoff: f64, mesh: [usize; 3]) -> Spec {
    let mut spec = setup_support::silicon();
    spec.mesh = mesh;
    spec.reduce = false;
    let n = grid_for(cutoff);
    spec.grid = [n; 3];
    spec
}

fn medium<R: PeriodicReal>(
    ctx: &Context,
    input: SetupInput,
    datasets: Vec<Arc<PawDataset>>,
) -> (PeriodicSetup, Crystal<R>) {
    let setup = create_medium_setup(ctx, input, datasets).unwrap();
    let crystal = setup.medium_in::<R>(ctx).unwrap();
    (setup, crystal)
}

fn options(tolerance: f64, density: f64) -> Options {
    Options {
        tolerance,
        density_tolerance: density,
        max_iterations: 80,
        width: 0.02 / EV,
        ..Options::default()
    }
}

#[test]
fn h_and_s_of_a_k_point_are_hermitian_and_s_is_positive() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let cutoff = 4.;
    let spec = silicon(cutoff, [1, 1, 1]);
    let (input, datasets) = spec.input(&ctx);
    let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
    let basis = Basis::<f64>::new(&ctx, &setup, cutoff).unwrap();
    let tables = plane_waves::species_tables(&ctx, &setup, &basis).unwrap();
    let projections = Projections::new(&ctx, &setup, &basis, &tables).unwrap();
    let operators = setup.operators().unwrap();
    let n = basis.sphere(0).len();
    let p = crystal.p;
    // A smooth random real potential and a Hermitian coupling.
    let mut rng = mandacaru_math::random::Rng(7);
    let points = crystal.grid.index.points();
    let potential: Vec<f64> = (0..points).map(|_| 0.1 * rng.normal()).collect();
    let noise = DMatrix::from_fn(p, p, |_, _| Complex::new(rng.normal(), rng.normal()));
    let coupling = &operators.ion_operator + (&noise + noise.adjoint()) * Complex::new(0.05, 0.);
    let mut fft = Fft3::<f64>::new(&ctx, crystal.grid.index.shape()).unwrap();
    let mut operator = KOperator::new(
        &ctx,
        basis.sphere(0),
        basis.kinetic(0),
        projections.matrix(0),
        &coupling,
        &operators.augmentation,
        &potential,
        &mut fft,
    )
    .unwrap();
    use mandacaru_math::block_eigen::HermitianPair;
    let x = DMatrix::from_fn(n, 3, |_, _| Complex::new(rng.normal(), rng.normal()));
    let y = DMatrix::from_fn(n, 3, |_, _| Complex::new(rng.normal(), rng.normal()));
    let (mut hx, mut hy) = (x.clone(), y.clone());
    operator.apply_h(&x, &mut hx).unwrap();
    operator.apply_h(&y, &mut hy).unwrap();
    let left = y.adjoint() * &hx;
    let right = (x.adjoint() * &hy).adjoint();
    let scale = left.iter().map(|z| z.norm()).fold(0., f64::max);
    let defect = (&left - &right).iter().map(|z| z.norm()).fold(0., f64::max) / scale;
    println!("{n} plane waves, {p} projectors: H hermiticity defect {defect:.2e}");
    assert!(defect < 1e-12, "{defect}");
    let (mut sx, mut sy) = (x.clone(), y.clone());
    operator.apply_s(&x, &mut sx).unwrap();
    operator.apply_s(&y, &mut sy).unwrap();
    let left = y.adjoint() * &sx;
    let right = (x.adjoint() * &sy).adjoint();
    let scale = left.iter().map(|z| z.norm()).fold(0., f64::max);
    let defect = (&left - &right).iter().map(|z| z.norm()).fold(0., f64::max) / scale;
    assert!(defect < 1e-12, "{defect}");
    let gram = x.adjoint() * &sx;
    for j in 0..3 {
        assert!(gram[(j, j)].re > 0.);
    }
    let overlap = mandacaru_math::linalg::eigen((&gram + gram.adjoint()) * Complex::new(0.5, 0.))
        .unwrap()
        .0;
    assert!(overlap.iter().all(|&e| e > 0.), "{overlap:?}");
}

#[test]
fn silicon_converges_and_does_not_rise_with_the_cutoff() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    // One density grid for all three cutoffs, so that only the basis changes.
    let top = 9.;
    let mut energies = Vec::new();
    for cutoff in [4., 6.5, top] {
        let spec = silicon(top, [1, 1, 1]);
        let (input, datasets) = spec.input(&ctx);
        let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
        let start = std::time::Instant::now();
        let request = Request {
            cutoff,
            bands: None,
            forces: false,
            stress: false,
        };
        let result = plane_waves::solve(&setup, &crystal, &request, &options(1e-8, 1e-6)).unwrap();
        println!(
            "Si Gamma cutoff {:.1} eV: {} plane waves, E = {:?} Ha, {} iterations, converged {}, \
             {:.1} s",
            cutoff * EV,
            result.plane_waves[0],
            result.energy,
            result.iterations,
            result.converged,
            start.elapsed().as_secs_f64()
        );
        assert!(result.converged);
        let electrons: f64 = result
            .occupations
            .iter()
            .zip(&crystal.points)
            .map(|(f, k)| k.weight * f.iter().sum::<f64>())
            .sum();
        assert!((electrons - 8.).abs() < 1e-9, "{electrons}");
        if cutoff == top {
            let levels: Vec<f64> = result.eigenvalues[0].iter().map(|e| e * EV).collect();
            println!("Gamma levels (eV) {levels:.4?}");
            // Diamond at Gamma: 1 + 3 + 3 + 1.
            assert!((levels[1] - levels[2]).abs() < 2e-3 && (levels[2] - levels[3]).abs() < 2e-3);
            assert!(levels[4] - levels[3] > 1.);
        }
        energies.push(result.energy);
    }
    println!("energies (Ha) {energies:?}");
    assert!(energies[1] <= energies[0] + 1e-7 && energies[2] <= energies[1] + 1e-7);
    // The steps shrink: the second step of 2.5 Ha is under half the first (measured: 9.6 mHa
    // against 34 mHa for the two atoms of the cell). A route whose split of the local potential
    // moved with the grid, or whose tables lost the tail, would not shrink them.
    let (first, second) = (energies[0] - energies[1], energies[1] - energies[2]);
    assert!(second < 0.5 * first, "{first} {second}");
}

#[test]
fn a_float32_silicon_agrees_with_float64_to_its_rounding() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 6.5;
    let spec = silicon(cutoff, [1, 1, 1]);
    let (input, datasets) = spec.input(&ctx);
    let (setup, wide) = medium::<f64>(&ctx, input.clone(), datasets.clone());
    let (setup32, narrow) = medium::<f32>(&ctx, input, datasets);
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let a = plane_waves::solve(&setup, &wide, &request, &options(1e-8, 1e-6)).unwrap();
    let b = plane_waves::solve(&setup32, &narrow, &request, &options(1e-5, 5e-4)).unwrap();
    assert!(a.converged && b.converged);
    let difference = (a.energy - f64::from(b.energy)).abs();
    let bound = 64. * f64::from(f32::EPSILON) * a.energy.abs();
    println!(
        "float32 silicon: E {:?} against {:?}, |dE| = {difference:.3e} Ha (bound {bound:.3e}), \
         {} iterations, worst residual {:.2e}",
        b.energy, a.energy, b.iterations, b.worst_residual
    );
    assert!(difference < bound);
    for (x, y) in a.eigenvalues[0].iter().zip(&b.eigenvalues[0]) {
        assert!((x - f64::from(*y)).abs() < 1e-4, "{x} against {y}");
    }
    assert_eq!(a.plane_waves, b.plane_waves);
}

/// A d-metal at float32: the energy is a sum of terms of tens of hartree (the short-range local
/// potential against the density is +59 Ha for the 35937 grid points of copper at 40 Ha, the
/// electrostatic energy -213 Ha), and a plain float32 running sum of the grid made it 1.8 mHa off
/// its float64 value; the compensated sum leaves the rounding of the type.
#[test]
fn a_float32_copper_cell_agrees_with_float64_to_its_rounding() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 24.;
    let a = 3.60 / 0.529177210903 / 2.;
    let mut spec = setup_support::silicon();
    spec.library = "lda-sr";
    spec.functional = "lda";
    spec.mesh = [2, 2, 2];
    spec.reduce = true;
    spec.lattice = nalgebra::Matrix3::from_columns(&[
        nalgebra::Vector3::new(0., a, a),
        nalgebra::Vector3::new(a, 0., a),
        nalgebra::Vector3::new(a, a, 0.),
    ]);
    spec.moments = vec![0.];
    spec.symbols = vec!["Cu"];
    spec.fractional = vec![[0.; 3]];
    spec.grid = plane_waves::fitting_shape(&spec.lattice, cutoff).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let (sigma, filter) = plane_waves::cutoff_widths(&spec.lattice, cutoff).unwrap();
    let mut input = input;
    input.sigma = Some(sigma);
    input.filter_cutoff = Some(filter);
    let (setup, wide) = medium::<f64>(&ctx, input.clone(), datasets.clone());
    let (setup32, narrow) = medium::<f32>(&ctx, input, datasets);
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let mut hot = options(1e-8, 1e-6);
    hot.width = 0.1 / EV;
    hot.max_iterations = 120;
    let high = plane_waves::solve(&setup, &wide, &request, &hot).unwrap();
    let low = plane_waves::solve(&setup32, &narrow, &request, &hot).unwrap();
    assert!(high.converged && low.converged);
    let difference = (high.energy - f64::from(low.energy)).abs();
    println!(
        "float32 copper: E {:?} against {:?}, |dE| = {difference:.3e} Ha, {} iterations",
        low.energy, high.energy, low.iterations
    );
    // Some ten rounding units of 197 Ha; the plain sum was eighty.
    assert!(difference < 16. * f64::from(f32::EPSILON) * high.energy.abs());
}

#[test]
fn a_rigid_translation_off_the_grid_changes_the_energy_by_less_than_the_stated_bound() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 8.;
    let mut energies = Vec::new();
    for shift in [0., 0.5] {
        let mut spec = silicon(cutoff, [1, 1, 1]);
        let n = spec.grid[0] as f64;
        for f in &mut spec.fractional {
            for x in f.iter_mut() {
                *x += shift / n;
            }
        }
        let (input, datasets) = spec.input(&ctx);
        let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
        let request = Request {
            cutoff,
            bands: None,
            forces: false,
            stress: false,
        };
        let result = plane_waves::solve(&setup, &crystal, &request, &options(1e-9, 1e-7)).unwrap();
        assert!(result.converged);
        energies.push(result.energy);
    }
    let size = (energies[1] - energies[0]).abs();
    println!("egg-box size of a half grid step: {size:.3e} Ha");
    assert!(size < 1e-5, "{size}");
}

#[test]
fn the_pseudo_density_and_the_moments_carry_the_valence_charge() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 6.5;
    let spec = silicon(cutoff, [1, 1, 1]);
    let (input, datasets) = spec.input(&ctx);
    let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let result = plane_waves::solve(&setup, &crystal, &request, &options(1e-9, 1e-7)).unwrap();
    assert!(result.converged);
    let dv = crystal.grid.index.dv();
    let pseudo: f64 = result.density.iter().sum::<f64>() * dv;
    let monopoles: f64 = setup
        .channels
        .iter()
        .zip(&result.moments)
        .filter(|(channel, _)| channel.1 == 0)
        .map(|(_, q)| q.re)
        .sum();
    let total = pseudo + (4. * std::f64::consts::PI).sqrt() * monopoles;
    println!("pseudo charge {pseudo:.10}, monopoles {monopoles:.10}, total {total:.10}");
    assert!((total - 8.).abs() < 1e-8, "{total}");
}

#[test]
fn an_h2_molecule_in_a_box_has_no_level_below_the_reference_energies_of_its_channels() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 400. / EV;
    let mut spec = setup_support::silicon();
    spec.symbols = vec!["H", "H"];
    spec.lattice = nalgebra::Matrix3::from_diagonal(&nalgebra::Vector3::new(8., 8., 8.));
    let d = 1.4 / 8.;
    spec.fractional = vec![[0.5 - d / 2., 0.5, 0.5], [0.5 + d / 2., 0.5, 0.5]];
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    spec.grid =
        [4 * ((2. * cutoff).sqrt() * 8. / (2. * std::f64::consts::PI)).ceil() as usize + 3; 3];
    let (input, datasets) = spec.input(&ctx);
    let lowest_reference = datasets[0]
        .channels
        .values()
        .flat_map(|channel| channel.reference_energies.data().iter().copied())
        .fold(f64::INFINITY, f64::min);
    let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let result = plane_waves::solve(&setup, &crystal, &request, &options(1e-8, 1e-6)).unwrap();
    assert!(result.converged);
    let lowest = result.eigenvalues[0][0];
    println!(
        "H2: lowest level {lowest:.4} Ha, lowest reference energy {lowest_reference:.4} Ha, \
         levels {:.4?}",
        result.eigenvalues[0]
    );
    // A ghost state of a projector set lies Hartrees below the atom's own levels; the bonding
    // level of the molecule lies a fraction of one below.
    assert!(
        lowest > lowest_reference - 0.5,
        "{lowest} against {lowest_reference}"
    );
    // The two electrons fill the one bonding level: the next one is empty.
    assert!(result.occupations[0][0] > 1.99 && result.occupations[0][1] < 0.01);
}

/// The Si cell on the whole 2x2x2 mesh and on the mesh the setup reduces by the symmetry of the
/// cell and time reversal (8 points to 3): the same energy and compensation moments, at both
/// precisions.
fn a_reduced_mesh_against_the_whole<R: PeriodicReal>(tolerance: f64, density: f64, bound: f64)
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 4.;
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let mut results = Vec::new();
    for reduce in [false, true] {
        let mut spec = silicon(cutoff, [2, 2, 2]);
        spec.reduce = reduce;
        let (input, datasets) = spec.input(&ctx);
        let (setup, crystal) = medium::<R>(&ctx, input, datasets);
        let result =
            plane_waves::solve(&setup, &crystal, &request, &options(tolerance, density)).unwrap();
        assert!(result.converged);
        results.push(result);
    }
    let (whole, reduced) = (&results[0], &results[1]);
    assert!(reduced.plane_waves.len() < whole.plane_waves.len());
    let moments = whole
        .moments
        .iter()
        .zip(&reduced.moments)
        .map(|(a, b)| {
            (a.re.report() - b.re.report())
                .abs()
                .max((a.im.report() - b.im.report()).abs())
        })
        .fold(0., f64::max);
    let gap = (whole.energy.report() - reduced.energy.report()).abs();
    println!(
        "k points {} -> {}: energy gap {gap:.2e} Ha, moment gap {moments:.2e}",
        whole.plane_waves.len(),
        reduced.plane_waves.len()
    );
    assert!(gap < bound && moments < 10. * bound);
}

#[test]
fn a_mesh_reduced_by_symmetry_gives_the_energy_and_moments_of_the_whole_mesh() {
    a_reduced_mesh_against_the_whole::<f64>(1e-9, 1e-7, 1e-7);
}

#[test]
fn a_float32_mesh_reduced_by_symmetry_agrees_with_the_whole_mesh_to_its_rounding() {
    a_reduced_mesh_against_the_whole::<f32>(1e-5, 5e-4, 2e-4);
}

#[test]
fn what_the_route_does_not_build_raises_by_name() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 4.;
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    // A grid that cannot hold the products of the waves, whether it holds the sphere (9 points) or
    // not (5 points, a vector beyond the box): both are refused as too coarse with the spacing.
    for points in [9, 5] {
        let mut spec = silicon(cutoff, [1, 1, 1]);
        spec.grid = [points; 3];
        let (input, datasets) = spec.input(&ctx);
        let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
        let refused = plane_waves::solve(&setup, &crystal, &request, &options(1e-6, 1e-5))
            .err()
            .unwrap()
            .to_string();
        assert!(
            refused.contains("aliasing")
                && refused.contains("needs at least")
                && refused.contains("grid_spacing="),
            "{points} points: {refused}"
        );
    }
    // Fewer bands than occupied ones.
    let spec = silicon(cutoff, [1, 1, 1]);
    let (input, datasets) = spec.input(&ctx);
    let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
    let few = Request {
        cutoff,
        bands: Some(2),
        forces: false,
        stress: false,
    };
    assert!(plane_waves::solve(&setup, &crystal, &few, &options(1e-6, 1e-5)).is_err());
}

/// The request a calculator sends (a mesh the setup reduces itself, `symmetry` off) keeps the
/// pairs of k and -k that time reversal halves; the plane-wave ground state of the halved mesh is
/// the one of the whole mesh.
#[test]
fn a_mesh_halved_by_time_reversal_gives_the_energy_of_the_whole_mesh() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 4.;
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let whole = silicon(cutoff, [3, 1, 1]);
    let (input, datasets) = whole.input(&ctx);
    let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
    assert_eq!(setup.kpoints_cart.len(), 3);
    let whole = plane_waves::solve(&setup, &crystal, &request, &options(1e-9, 1e-7)).unwrap();

    let mut halved = silicon(cutoff, [3, 1, 1]);
    halved.reduce = true;
    let (mut input, datasets) = halved.input(&ctx);
    input.symmetry = false;
    let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
    assert_eq!(setup.kpoints_cart.len(), 2, "time reversal halves the mesh");
    let halved = plane_waves::solve(&setup, &crystal, &request, &options(1e-9, 1e-7)).unwrap();
    println!(
        "whole {:?} Ha, halved {:?} Ha, difference {:.3e}",
        whole.energy,
        halved.energy,
        (whole.energy - halved.energy).abs()
    );
    assert!(whole.converged && halved.converged);
    assert!((whole.energy - halved.energy).abs() < 1e-7);
}

#[test]
fn silicon_with_pbe_converges_and_differs_from_lda() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 6.5;
    let request = Request {
        cutoff,
        bands: None,
        forces: false,
        stress: false,
    };
    let mut energies = Vec::new();
    for (library, functional) in [("lda-sr", "lda"), ("pbe-sr", "pbe")] {
        let mut spec = silicon(cutoff, [1, 1, 1]);
        spec.library = library;
        spec.functional = functional;
        let (input, datasets) = spec.input(&ctx);
        let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
        let result = plane_waves::solve(&setup, &crystal, &request, &options(1e-8, 1e-6)).unwrap();
        println!(
            "{functional}: E = {:?} Ha, {} iterations, levels {:.4?}",
            result.energy, result.iterations, result.eigenvalues[0]
        );
        assert!(result.converged);
        let electrons: f64 = result.occupations[0].iter().sum();
        assert!((electrons - 8.).abs() < 1e-8, "{electrons}");
        energies.push(result.energy);
    }
    // A gradient correction lowers the atomization-scale exchange-correlation energy of the
    // valence density: the two totals differ by far more than the solver's tolerance.
    assert!((energies[0] - energies[1]).abs() > 1e-3, "{energies:?}");
}

/// One atom of `symbol` in a cubic box of `side` Bohr at Gamma, unpolarized with a smeared
/// frontier, on `library`. The levels come back with the reference energies of the dataset's
/// channels, per angular momentum.
fn atom_in_a_box(
    symbol: &'static str,
    library: &'static str,
    functional: &'static str,
    side: f64,
    cutoff: f64,
) -> (
    Vec<f64>,
    Vec<f64>,
    std::collections::BTreeMap<u32, Vec<f64>>,
) {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let mut spec = setup_support::silicon();
    spec.library = library;
    spec.functional = functional;
    spec.symbols = vec![symbol];
    spec.lattice = nalgebra::Matrix3::from_diagonal(&nalgebra::Vector3::new(side, side, side));
    spec.fractional = vec![[0.5; 3]];
    spec.moments = vec![0.];
    spec.mesh = [1, 1, 1];
    spec.reduce = false;
    let reach = ((2. * cutoff).sqrt() * side / (2. * std::f64::consts::PI)).ceil() as usize;
    spec.grid = [mandacaru_math::fft::fast_len(4 * reach + 1).unwrap(); 3];
    let (input, datasets) = spec.input(&ctx);
    let references = datasets[0]
        .channels
        .iter()
        .map(|(l, channel)| (*l, channel.reference_energies.data().to_vec()))
        .collect();
    let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
    let request = Request {
        cutoff,
        bands: Some(8),
        forces: false,
        stress: false,
    };
    let result = plane_waves::solve(&setup, &crystal, &request, &options(1e-8, 1e-6)).unwrap();
    assert!(result.converged, "{symbol}: not converged");
    (
        result.eigenvalues[0].clone(),
        result.occupations[0].clone(),
        references,
    )
}

/// The atom-in-a-box check of a dataset: no level below its channels' reference energies (a ghost
/// state of the projector set would lie below the 3s), the s and p levels where the atom has them
/// (their splitting is the reference splitting; the levels of a periodic box sit a constant 17 mHa
/// above the reference because the average potential of the box is zero, not the vacuum level),
/// and the p level a triplet. The box is 12 Bohr at 250 eV (a 16 Bohr box at 300 eV took over 30 s
/// with the exact sphere terms): the confined p level of aluminum then sits 10 mHa off the
/// reference splitting (3 mHa in 14 Bohr), so the splitting is held to 15 mHa; the ghost test
/// (no level below the references) and the triplet are as before.
fn assert_an_atom_without_a_ghost(symbol: &'static str, electrons: f64) {
    let side = 12.;
    let (levels, occupations, references) = atom_in_a_box(symbol, "lda-sr", "lda", side, 250. / EV);
    let (s, p) = (references[&0][0], references[&1][0]);
    println!(
        "{symbol} in a {side} Bohr box: levels {:.4?}, references s {s:.4} p {p:.4}, shift of the s \
         level {:.4} Ha, s-p splitting {:.4} against {:.4}",
        &levels[..5],
        levels[0] - s,
        levels[1] - levels[0],
        p - s
    );
    assert!(levels[0] > s - 0.02 && levels[0] < s + 0.05, "{levels:?}");
    assert!(
        ((levels[1] - levels[0]) - (p - s)).abs() < 0.015,
        "{levels:?}"
    );
    assert!(
        (levels[3] - levels[1]).abs() < 1e-3,
        "the p level is a triplet: {levels:?}"
    );
    assert!(levels[4] > levels[3] + 0.05, "{levels:?}");
    assert!((occupations.iter().sum::<f64>() - electrons).abs() < 1e-8);
}

#[test]
fn a_silicon_atom_in_a_box_has_no_ghost_level_and_its_levels_are_the_references() {
    assert_an_atom_without_a_ghost("Si", 4.);
}

#[test]
fn an_aluminum_atom_in_a_box_has_no_ghost_level_and_its_levels_are_the_references() {
    assert_an_atom_without_a_ghost("Al", 3.);
}

/// The ion width and the Fourier-filter cutoff of a setup follow its grid unless they are given;
/// the plane-wave route gives them from the cutoff (`plane_waves::cutoff_widths`), so a finer grid
/// refines the representation and leaves the energy where it was. Left to the grid, the same finer
/// grid leaves it too, since the dense reciprocal sums follow the ion width
/// (`setup::shapes::dense_cutoff`): silicon at 6 Ha on a grid of 19 and of 55 points gives the
/// pinned and the unpinned energies within 1e-5 Ha (measured 2e-7 Ha; the unfixed sums moved the
/// energy of a copper cell by up to 0.9 Ha with the grid).
#[test]
fn a_finer_grid_with_the_widths_of_the_cutoff_leaves_the_energy_where_it_was() {
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 6.;
    let energy = |n: usize, pinned: bool| {
        let mut spec = silicon(cutoff, [1, 1, 1]);
        spec.grid = [n; 3];
        let (mut input, datasets) = spec.input(&ctx);
        if pinned {
            let (sigma, filter) = plane_waves::cutoff_widths(&spec.lattice, cutoff).unwrap();
            input.sigma = Some(sigma);
            input.filter_cutoff = Some(filter);
        }
        let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
        let request = Request {
            cutoff,
            bands: None,
            forces: false,
            stress: false,
        };
        let result = plane_waves::solve(&setup, &crystal, &request, &options(1e-9, 1e-7)).unwrap();
        result.energy.report()
    };
    let fitting = grid_for(cutoff);
    // A grid 12 points finer than the fitting grid, with the widths of the cutoff pinned or not.
    let (kept, finer) = (energy(fitting, true), energy(fitting + 12, true));
    let unpinned = energy(fitting + 12, false);
    println!(
        "grid {fitting}: {kept:.8}; grid {}: pinned {finer:.8}, own widths {unpinned:.8}",
        fitting + 12
    );
    assert!((kept - finer).abs() < 1e-5, "{kept} {finer}");
    assert!((unpinned - kept).abs() < 1e-5, "{unpinned} {kept}");
}

/// The three band solvers reach the same ground state: RMM-DIIS (from the second iteration on)
/// and the mixed solver (Davidson until the density residual is small) give the energy and the
/// levels of Davidson's, in fewer applications of `H` per iteration once started.
#[test]
fn rmm_diis_and_the_mixed_solver_agree_with_davidson() {
    use mandacaru_periodic::solver::Eigensolver;
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let cutoff = 6.;
    let run = |eigensolver: Eigensolver| {
        let spec = silicon(cutoff, [2, 1, 1]);
        let (input, datasets) = spec.input(&ctx);
        let (setup, crystal) = medium::<f64>(&ctx, input, datasets);
        let request = Request {
            cutoff,
            bands: None,
            forces: false,
            stress: false,
        };
        let options = Options {
            eigensolver,
            ..options(1e-9, 1e-7)
        };
        let start = std::time::Instant::now();
        let result = plane_waves::solve(&setup, &crystal, &request, &options).unwrap();
        assert!(result.converged, "{eigensolver:?} did not converge");
        (result, start.elapsed().as_secs_f64())
    };
    let (davidson, t0) = run(Eigensolver::Davidson);
    let (rmm, t1) = run(Eigensolver::RmmDiis);
    let (mixed, t2) = run(Eigensolver::Mixed);
    println!(
        "Davidson E = {:.10} ({} iterations, {t0:.1} s); RMM-DIIS {:.10} ({}, {t1:.1} s); mixed {:.10} ({}, {t2:.1} s)",
        davidson.energy, davidson.iterations, rmm.energy, rmm.iterations, mixed.energy, mixed.iterations
    );
    for other in [&rmm, &mixed] {
        assert!((other.energy - davidson.energy).abs() < 1e-7);
        for (a, b) in other
            .eigenvalues
            .iter()
            .flatten()
            .zip(davidson.eigenvalues.iter().flatten())
        {
            assert!((*a - *b).abs() < 1e-5, "{a} {b}");
        }
    }
}
