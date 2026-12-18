use super::*;
use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid, C64};
#[test]
fn paw_core_and_signed_compensation_fock_differentiate_the_same_energy() {
    use crate::{integrals::MolecularCorrections, integrals::PawKohnSham};
    use mandacaru_paw::pair_leaves::PairCorrection;
    use std::sync::Arc;
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    {
        let geometry = Geometry::new(
            vec![1, 1],
            vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
            [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let grid = SpatialGrid::from_geometry(&geometry, [1.; 3], false, false).unwrap();
        let n = grid.index.points();
        let mut integrals = MolecularIntegrals::new(
            &ctx,
            geometry,
            grid,
            r#"{"name":"HAO"}"#,
            "spectral",
            None,
            Default::default(),
        )
        .unwrap();
        let m = integrals.m();
        let mut core = ctx.allocate::<f64>(n).unwrap();
        let mut tau = ctx.allocate::<f64>(n).unwrap();
        for k in 0..n {
            let point = integrals.grid.point(k);
            let center = integrals.geometry.positions()[0];
            let r2 = (0..3).map(|a| (point[a] - center[a]).powi(2)).sum::<f64>();
            core.as_mut_slice()[k] = 0.2 * (-r2).exp();
            tau.as_mut_slice()[k] = 0.5 * r2 * core.as_slice()[k];
        }
        let one = DMatrix::from_row_slice(m, m, &[0.1, 0.03, 0.03, -0.2]);
        integrals.corrections = Some(Arc::new(MolecularCorrections {
            external: ctx.allocate(n).unwrap(),
            overlap: DMatrix::zeros(m, m),
            potential: DMatrix::zeros(m, m),
            charges: vec![1., 1.],
            electrons: 2,
            core_refusal: None,
            hybrid_core_supported: true,
            hubbard: None,
            spheres: None,
            projections: None,
            electrostatic: None,
            ionic: None,
            pairs: Arc::new(PairCorrection::dense_only(vec![], ctx.reserve(0).unwrap())),
            dft: Some(PawKohnSham {
                one: one.clone(),
                pairs: PairCorrection::dense_only(
                    vec![(-0.4, DMatrix::from_row_slice(m, m, &[0.2, 0.1, 0.1, -0.3]))],
                    ctx.reserve(32).unwrap(),
                ),
                core,
                core_tau: tau,
                constant: 0.17,
                relativistic_exchange: true,
                memory: ctx.reserve(32).unwrap(),
            }),
        }));
        let h = Matrix::from_fn(m, m, |a, b| {
            C64::new(integrals.one.as_slice()[a * m + b] + one[(a, b)], 0.)
        });
        let density = Matrix::from_row_slice(
            m,
            m,
            &[
                C64::new(0.45, 0.),
                C64::new(0.05, 0.01),
                C64::new(0.05, -0.01),
                C64::new(0.55, 0.),
            ],
        );
        let direction = Matrix::from_row_slice(
            m,
            m,
            &[
                C64::new(0.3, 0.),
                C64::new(0.2, 0.1),
                C64::new(0.2, -0.1),
                C64::new(-0.3, 0.),
            ],
        );
        let gradients = orbital_gradients(&integrals).unwrap();
        let mut poisson = Poisson::isolated(&ctx, &integrals.grid).unwrap();
        for functional in ["lda", "pbe", "r2scan"] {
            for unrestricted in [false, true] {
                let densities = if unrestricted {
                    vec![density.clone(), &density * C64::new(0.7, 0.)]
                } else {
                    vec![density.clone()]
                };
                let evaluated = evaluate(
                    &integrals,
                    &h,
                    &densities,
                    functional,
                    &mut poisson,
                    Some(&gradients),
                    None,
                )
                .unwrap();
                let expected =
                    (&evaluated.f[0] * &direction).trace().re * if unrestricted { 1. } else { 2. };
                let step = 1e-6;
                let mut plus = densities.clone();
                let mut minus = densities;
                plus[0] += &direction * C64::new(step, 0.);
                minus[0] -= &direction * C64::new(step, 0.);
                let ep = evaluate(
                    &integrals,
                    &h,
                    &plus,
                    functional,
                    &mut poisson,
                    Some(&gradients),
                    None,
                )
                .unwrap()
                .energy;
                let em = evaluate(
                    &integrals,
                    &h,
                    &minus,
                    functional,
                    &mut poisson,
                    Some(&gradients),
                    None,
                )
                .unwrap()
                .energy;
                assert!(
                    ((ep - em) / (2. * step) - expected).abs() < 2e-8,
                    "{functional} unrestricted={unrestricted}"
                );
            }
        }
    }
    assert_eq!(ctx.memory_used(), 0);
}
#[test]
fn meta_gga_fock_is_the_derivative_of_its_discrete_density_energy() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
        [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = super::super::SpatialGrid::from_geometry(
        &geometry,
        [0.5 / 0.529177210903; 3],
        false,
        false,
    )
    .unwrap();
    let integrals = MolecularIntegrals::new(
        &ctx,
        geometry,
        grid,
        r#"{"name":"HAO"}"#,
        "spectral",
        None,
        Default::default(),
    )
    .unwrap();
    let m = integrals.m();
    let gradients = orbital_gradients(&integrals).unwrap();
    let h = Matrix::from_fn(m, m, |a, b| {
        C64::new(integrals.one.as_slice()[a * m + b], 0.)
    });
    let density = Matrix::from_diagonal(&nalgebra::DVector::from_vec(vec![
        C64::new(0.45, 0.),
        C64::new(0.55, 0.),
    ]));
    let direction = Matrix::from_row_slice(
        2,
        2,
        &[
            C64::new(0.3, 0.),
            C64::new(0.2, 0.),
            C64::new(0.2, 0.),
            C64::new(-0.3, 0.),
        ],
    );
    let mut poisson = Poisson::isolated(&ctx, &integrals.grid).unwrap();
    let evaluate_density = |d: Matrix, p: &mut Poisson| {
        evaluate(&integrals, &h, &[d], "r2scan", p, Some(&gradients), None).unwrap()
    };
    let base = evaluate_density(density.clone(), &mut poisson);
    let step = 1e-5;
    let plus = evaluate_density(&density + &direction * C64::new(step, 0.), &mut poisson);
    let minus = evaluate_density(&density - &direction * C64::new(step, 0.), &mut poisson);
    let finite = (plus.energy - minus.energy) / (2. * step);
    let analytic = 2. * (&direction * &base.f[0]).trace().re;
    assert!((finite - analytic).abs() < 2e-7, "{finite} vs {analytic}");
}
#[test]
fn a_one_orbital_density_is_iso_orbital_with_the_orbital_product_rule_gradient() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
        [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = super::super::SpatialGrid::from_geometry(
        &geometry,
        [0.5 / 0.529177210903; 3],
        false,
        false,
    )
    .unwrap();
    let integrals = MolecularIntegrals::new(
        &ctx,
        geometry,
        grid,
        r#"{"name":"HAO"}"#,
        "spectral",
        None,
        Default::default(),
    )
    .unwrap();
    let n = integrals.grid.index.points();
    // One orbital per spin: rho = psi^2, so tau = |grad psi|^2 / 2 and the
    // Weizsaecker kinetic density |grad rho|^2 / 8 rho must equal it.
    let orbital = [0.6, 0.8];
    let density = Matrix::from_fn(2, 2, |a, b| C64::new(orbital[a] * orbital[b], 0.));
    let d = [density];
    let gradients = orbital_gradients(&integrals).unwrap();
    let tau = grid_kinetic(&integrals, &d, &gradients).unwrap();
    let product_rule = grid_density_gradients(&integrals, &d, &gradients).unwrap();
    let rho = grid_densities(&integrals, &d).unwrap();
    let mut stencil = vec![0.; 3 * n];
    for axis in 0..3 {
        xc::derivative(
            &integrals.grid,
            &rho.as_slice()[..n],
            axis,
            &mut stencil[axis * n..(axis + 1) * n],
        )
        .unwrap();
    }
    let weizsaecker = |gradient: &dyn Fn(usize) -> f64, k: usize| {
        (0..3)
            .map(|axis| gradient(axis * n + k).powi(2))
            .sum::<f64>()
            / (8. * rho.as_slice()[k])
    };
    let (mut worst, mut violated, mut counted) = (0f64, 0, 0);
    for k in 0..n {
        if rho.as_slice()[k] < 1e-12 {
            continue;
        }
        counted += 1;
        let t = tau.as_slice()[k];
        worst = worst.max((weizsaecker(&|i| product_rule.as_slice()[i], k) - t).abs() / t);
        if t - weizsaecker(&|i| stencil[i], k) < -1e-3 * t {
            violated += 1;
        }
    }
    assert!(counted > 1000);
    assert!(worst < 1e-9, "product rule: |tau_W - tau| / tau = {worst}");
    // The grid derivative of the sampled density breaks that identity
    // where the density is not resolved: the indicator would be negative.
    assert!(violated > 0, "the stencil should violate tau_W <= tau");
}

#[test]
fn gaussian_and_methfessel_paxton_smearing_converge_to_zero_width_energy() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let geometry = Geometry::new(
        vec![1, 1],
        vec![[2.5, 2.5, 2.13], [2.5, 2.5, 2.87]],
        [[5., 0., 0.], [0., 5., 0.], [0., 0., 5.]],
        [false; 3],
        LengthUnit::Angstrom,
    )
    .unwrap();
    let grid = SpatialGrid::from_geometry(&geometry, [0.4; 3], false, false).unwrap();
    let integrals = MolecularIntegrals::new(
        &ctx,
        geometry,
        grid,
        r#"{"name":"HAO"}"#,
        "spectral",
        None,
        Default::default(),
    )
    .unwrap();
    let particles = integrals.particles(0, 0., None).unwrap();
    let options = ScfOptions::default();
    let fd = integrals
        .kohn_sham_smeared("lda", particles, false, &options, "fermi-dirac", 1e-4)
        .unwrap();
    for scheme in ["gaussian", "methfessel-paxton"] {
        let mf = integrals
            .kohn_sham_smeared("lda", particles, false, &options, scheme, 1e-4)
            .unwrap();
        assert!(mf.converged, "{scheme} failed to converge");
        assert!(
            (mf.electronic_energy - fd.electronic_energy).abs() < 1e-10,
            "{scheme} energy mismatch: {} vs {}",
            mf.electronic_energy,
            fd.electronic_energy
        );
        assert!(
            (mf.free_energy() - (mf.electronic_energy + mf.entropy_energy)).abs() < 1e-14,
            "{scheme} free energy mismatch"
        );
    }
    // At a wide smearing width (0.2 Ha), Gaussian and MP1 produce nonzero entropy and distinct
    // free energies, with F = E + (-T S) exact.
    let wide_g = integrals
        .kohn_sham_smeared("lda", particles, false, &options, "gaussian", 0.2)
        .unwrap();
    let wide_mp = integrals
        .kohn_sham_smeared("lda", particles, false, &options, "methfessel-paxton", 0.2)
        .unwrap();
    assert!(wide_g.entropy_energy.abs() > 1e-4);
    assert!(
        (wide_g.free_energy() - (wide_g.electronic_energy + wide_g.entropy_energy)).abs() < 1e-14
    );
    assert!(
        (wide_mp.free_energy() - (wide_mp.electronic_energy + wide_mp.entropy_energy)).abs()
            < 1e-14
    );
}
