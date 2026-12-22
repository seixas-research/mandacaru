//! The meta-GGA (r2SCAN) and rVV10 plane-wave ground states: the kinetic-energy density of the
//! bands integrates to their kinetic energy, the operator `-1/2 div (v_tau grad)` is Hermitian and
//! is `v_tau T` for a constant `v_tau`, a molecule binds, a crystal's energy falls with the cutoff
//! and differs from the PBE one, the forces and the stress of the functionals run, and float32
//! agrees.

use crate::plane_waves_forces::{forces, grid, hydrogen, options, silicon, EV};
use crate::setup_support::Spec;
use mandacaru_math::{block_eigen::HermitianPair, fft::Fft3, Context, Real};
use mandacaru_periodic::{
    plane_waves::{self, Basis, KOperator, PlaneWaveResult, Projections, Request},
    real::PeriodicReal,
    setup::parse::create_medium_setup,
};
use nalgebra::DMatrix;
use num_complex::Complex;

fn meta(mut spec: Spec, functional: &'static str) -> Spec {
    spec.library = "pbe-sr";
    spec.functional = functional;
    spec
}

fn solve<R: PeriodicReal>(spec: &Spec, cutoff: f64) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    solve_with(spec, cutoff, false, false)
}

fn solve_with<R: PeriodicReal>(
    spec: &Spec,
    cutoff: f64,
    forces: bool,
    stress: bool,
) -> PlaneWaveResult<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = Context::new(Some(2), 1 << 30).unwrap();
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<R>(&ctx).unwrap();
    let request = Request {
        cutoff,
        bands: None,
        forces,
        stress,
    };
    let (energy, density) = if std::mem::size_of::<R>() == 4 {
        (1e-5, 5e-4)
    } else {
        (1e-10, 1e-8)
    };
    plane_waves::solve(&setup, &medium, &request, &options(energy, density)).unwrap()
}

/// A hydrogen pair `d` Bohr apart in a 7 Bohr box on the functional `functional`.
fn pair(d: f64, functional: &'static str) -> Spec {
    let cutoff = 300. / EV;
    let mut spec = meta(
        hydrogen(cutoff, 7., &[[-d / 2., 0., 0.], [d / 2., 0., 0.]]),
        functional,
    );
    spec.grid = [grid(cutoff, 7.); 3];
    spec
}

const CUTOFF: f64 = 300. / EV;

#[test]
fn the_kinetic_energy_density_of_the_bands_integrates_to_their_kinetic_energy() {
    use mandacaru_periodic::plane_waves::{Accumulator, States};
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let cutoff = 4.;
    let spec = silicon(cutoff, 0.25, [2, 1, 1]);
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<f64>(&ctx).unwrap();
    let basis = Basis::<f64>::new(&ctx, &setup, cutoff)
        .unwrap()
        .with_momenta(&ctx)
        .unwrap();
    let n = medium.grid.index.points();
    let volume = setup.lattice.determinant().abs();
    let mut rng = mandacaru_math::random::Rng(11);
    let mut sums = Accumulator::<f64>::new(&ctx, n, 0, n).unwrap().with_tau();
    for k in 0..basis.len() {
        let waves = basis.sphere(k).len();
        let vectors = DMatrix::from_fn(waves, 3, |_, _| Complex::new(rng.normal(), rng.normal()));
        let projections = DMatrix::from_element(waves, 0, Complex::new(0., 0.));
        sums.add(
            &mut Fft3::new(&ctx, medium.grid.index.shape()).unwrap(),
            &States {
                sphere: basis.sphere(k),
                kinetic: basis.kinetic(k),
                projections: &projections,
                dual: None,
                momenta: basis.momenta(k),
                vectors: &vectors,
                occupations: &[2., 1., 0.5],
                weight: medium.points[k].weight,
            },
            volume,
        )
        .unwrap();
    }
    let tau = sums.tau.as_ref().unwrap();
    let integral = tau.iter().sum::<f64>() * medium.grid.index.dv();
    println!(
        "int tau = {integral:.10}, kinetic energy {:.10}",
        sums.kinetic
    );
    assert!(tau.iter().all(|&t| t >= 0.));
    assert!((integral - sums.kinetic).abs() < 1e-9 * sums.kinetic.abs());
}

#[test]
fn the_kinetic_operator_is_hermitian_and_is_a_multiple_of_the_kinetic_energy_for_a_constant() {
    let ctx = Context::new(Some(1), 512 << 20).unwrap();
    let cutoff = 4.;
    let spec = silicon(cutoff, 0.25, [2, 1, 1]);
    let (input, datasets) = spec.input(&ctx);
    let setup = create_medium_setup(&ctx, input, datasets).unwrap();
    let medium = setup.medium_in::<f64>(&ctx).unwrap();
    let basis = Basis::<f64>::new(&ctx, &setup, cutoff)
        .unwrap()
        .with_momenta(&ctx)
        .unwrap();
    let tables = plane_waves::species_tables(&ctx, &setup, &basis).unwrap();
    let projections = Projections::new(&ctx, &setup, &basis, &tables).unwrap();
    let operators = setup.operators().unwrap();
    let points = medium.grid.index.points();
    let k = 1;
    let n = basis.sphere(k).len();
    let mut rng = mandacaru_math::random::Rng(5);
    let v: Vec<f64> = (0..points).map(|_| 0.3 + 0.1 * rng.normal()).collect();
    let flat = vec![0.; points];
    let mut fft = Fft3::<f64>::new(&ctx, medium.grid.index.shape()).unwrap();
    let x = DMatrix::from_fn(n, 3, |_, _| Complex::new(rng.normal(), rng.normal()));
    let y = DMatrix::from_fn(n, 3, |_, _| Complex::new(rng.normal(), rng.normal()));
    let apply = |fft: &mut Fft3<f64>, tau: &[f64], with: bool, input: &DMatrix<Complex<f64>>| {
        let mut operator = KOperator::new(
            &ctx,
            basis.sphere(k),
            basis.kinetic(k),
            projections.matrix(k),
            &operators.ion_operator,
            &operators.augmentation,
            &flat,
            fft,
        )
        .unwrap();
        if with {
            operator = operator.with_kinetic_potential(tau, basis.momenta(k).unwrap());
        }
        let mut out = input.clone();
        operator.apply_h(input, &mut out).unwrap();
        out
    };
    let (hx, hy) = (apply(&mut fft, &v, true, &x), apply(&mut fft, &v, true, &y));
    let left = y.adjoint() * &hx;
    let right = (x.adjoint() * &hy).adjoint();
    let scale = left.iter().map(|z| z.norm()).fold(0., f64::max);
    let defect = (&left - &right).iter().map(|z| z.norm()).fold(0., f64::max) / scale;
    println!("hermiticity defect {defect:.2e}");
    assert!(defect < 1e-12, "{defect}");
    // A constant v_tau makes -1/2 div (v grad psi) = v T psi.
    let constant = vec![0.7; points];
    let with = apply(&mut fft, &constant, true, &x);
    let without = apply(&mut fft, &constant, false, &x);
    let mut worst = 0f64;
    for (band, (a, b)) in with.column_iter().zip(without.column_iter()).enumerate() {
        for (g, (a, b)) in a.iter().zip(b.iter()).enumerate() {
            let expected = x[(g, band)].scale(0.7 * basis.kinetic(k)[g]);
            worst = worst.max((a - b - expected).norm());
        }
    }
    println!("constant v_tau defect {worst:.2e}");
    assert!(worst < 1e-10, "{worst}");
}

fn binds(functional: &'static str) {
    let bound = solve::<f64>(&pair(1.4, functional), CUTOFF);
    let apart = solve::<f64>(&pair(4., functional), CUTOFF);
    println!(
        "{functional}: E(1.4) {:.6} E(4.0) {:.6} Ha, {} and {} iterations",
        bound.energy.report(),
        apart.energy.report(),
        bound.iterations,
        apart.iterations
    );
    assert!(bound.converged && apart.converged);
    assert!(bound.energy < apart.energy - 0.05, "{functional}");
}

#[test]
fn a_hydrogen_molecule_binds_in_r2scan() {
    binds("r2scan");
}

#[test]
fn a_hydrogen_molecule_binds_in_pbe_with_rvv10() {
    binds("pbe+rvv10");
}

#[test]
fn a_hydrogen_molecule_binds_in_r2scan_with_rvv10() {
    binds("r2scan+rvv10");
}

#[test]
fn r2scan_and_pbe_differ_and_both_fall_with_the_cutoff() {
    let top = 8.;
    let mut gaps = Vec::new();
    for cutoff in [4., 6., 8.] {
        let energy = |functional| {
            solve::<f64>(&meta(silicon(top, 0.25, [1, 1, 1]), functional), cutoff)
                .energy
                .report()
        };
        gaps.push((cutoff, energy("pbe"), energy("r2scan")));
    }
    println!("(cutoff, E pbe, E r2scan): {gaps:?}");
    for pair in gaps.windows(2) {
        assert!(pair[1].1 < pair[0].1 && pair[1].2 < pair[0].2);
    }
    assert!(gaps.iter().all(|g| (g.2 - g.1).abs() > 5e-4));
}

#[test]
fn the_forces_and_the_stress_of_r2scan_and_rvv10_obey_the_symmetry_of_the_pair() {
    for functional in ["r2scan", "pbe+rvv10"] {
        let result = solve_with::<f64>(&pair(1.0, functional), CUTOFF, true, true);
        let f = forces(&result);
        let s = result.stress.unwrap();
        println!(
            "{functional}: forces {f:?}, stress xx {:.3e} yy {:.3e}",
            s[0][0], s[1][1]
        );
        // A compressed pair is pushed apart, equally and oppositely, along the bond.
        assert!(f[1][0] > 1e-2 && f[0][0] < -1e-2, "{functional}");
        assert!((f[0][0] + f[1][0]).abs() < 1e-6 && f[0][1].abs() < 1e-8);
        // The cell is cubic and the bond along x: y and z are equivalent; the stress is symmetric.
        assert!((s[1][1] - s[2][2]).abs() < 1e-9 && (s[0][1] - s[1][0]).abs() < 1e-9);
    }
}

#[test]
fn a_float32_r2scan_pair_agrees_with_float64() {
    let wide = solve::<f64>(&pair(1.4, "r2scan"), CUTOFF);
    let narrow = solve::<f32>(&pair(1.4, "r2scan"), CUTOFF);
    println!(
        "float64 {:.6} Ha, float32 {:.6} Ha",
        wide.energy.report(),
        narrow.energy.report()
    );
    assert!(narrow.converged);
    assert!((wide.energy.report() - narrow.energy.report()).abs() < 2e-3);
}
