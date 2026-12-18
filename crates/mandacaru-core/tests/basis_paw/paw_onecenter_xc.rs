//! The exact one-center exchange-correlation of a sphere (`mandacaru_paw::onecenter_xc`): at the
//! reference occupation it is the stored sphere energy and the stored `Channel::xc` block (LDA, where
//! the radial scheme has no smoothed gradient), its potential is the derivative of its energy, an
//! unpolarized sphere is two equal spin channels, and the real-harmonic transform is unitary.
//! Needs `MANDACARU_PAW_PATH`.
use crate::paw_record_support::library;

use mandacaru_math::Context;
use mandacaru_models::spherical::exchange_correlation;
use mandacaru_paw::{
    atom_terms::view,
    data::Species,
    onecenter_xc::{real_from_complex, SphereXc},
    pair_tables::layout,
    record::PawDataset,
};
use nalgebra::DMatrix;

struct Case {
    ctx: Context,
    species: Species,
    xc: String,
    sphere: SphereXc,
    d0: DMatrix<f64>,
}

fn case() -> Case {
    case_of("lda-sr")
}

/// The sphere of the oxygen record of the library set `set`.
fn case_of(set: &str) -> Case {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let path = library().join(set).join("O.parquet");
    let ds = PawDataset::read(&ctx, &path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let species = Species::from_dataset(&ctx, &ds, false, true).unwrap();
    let sphere = SphereXc::new(&species, &ds.xc, 23).unwrap();
    let projectors = layout(&view(&species));
    let mut d0 = DMatrix::zeros(projectors.len(), projectors.len());
    for (k, q) in projectors.iter().enumerate() {
        let channel = &species.channels[q.channel];
        d0[(k, k)] = channel.reference[(q.radial, q.radial)];
    }
    Case {
        ctx,
        xc: ds.xc.clone(),
        species,
        sphere,
        d0,
    }
}

#[test]
fn reference_occupation_is_the_stored_sphere() {
    let c = case();
    let evaluation = c
        .sphere
        .evaluate(&c.ctx, std::slice::from_ref(&c.d0))
        .unwrap();
    let radial = |rho: &[f64]| {
        exchange_correlation(
            &c.ctx,
            c.species.ionic.knots.as_slice(),
            rho,
            &c.xc,
            c.species.relativistic_exchange,
        )
        .unwrap()
        .energy
    };
    let stored =
        radial(&c.species.xc_reference.all_electron) - radial(&c.species.xc_reference.smooth);
    assert!(
        (evaluation.energy - stored).abs() < 1e-7,
        "E(D0) {} against the radial scheme {stored}",
        evaluation.energy
    );
    let projectors = layout(&view(&c.species));
    let mut worst = 0f64;
    for (a, pa) in projectors.iter().enumerate() {
        for (b, pb) in projectors.iter().enumerate() {
            let block = if pa.channel == pb.channel && pa.m == pb.m {
                c.species.channels[pa.channel].xc[(pa.radial, pb.radial)]
            } else {
                0.
            };
            worst = worst.max((evaluation.potentials[0][(a, b)] - block).abs());
        }
    }
    assert!(worst < 1e-7, "V(D0) differs from Channel::xc by {worst}");
}

#[test]
fn potential_is_the_derivative_of_the_energy() {
    let c = case();
    let p = c.sphere.projectors();
    let mut d = c.d0.clone();
    d[(0, 1)] += 0.03;
    d[(1, 0)] += 0.03;
    d[(p - 1, p - 1)] += 0.02;
    let v = c
        .sphere
        .evaluate(&c.ctx, std::slice::from_ref(&d))
        .unwrap()
        .potentials[0]
        .clone();
    for (a, b) in [(0usize, 1usize), (p - 1, p - 1), (1, 1)] {
        let eps = 1e-5;
        let shifted = |sign: f64| {
            let mut e = d.clone();
            e[(a, b)] += sign * eps;
            if a != b {
                e[(b, a)] += sign * eps;
            }
            c.sphere.evaluate(&c.ctx, &[e]).unwrap().energy
        };
        let fd = (shifted(1.) - shifted(-1.)) / (2. * eps);
        let analytic = if a == b { v[(a, b)] } else { 2. * v[(a, b)] };
        assert!(
            (fd - analytic).abs() < 1e-6 * (1. + analytic.abs()),
            "({a},{b}): finite difference {fd}, analytic {analytic}"
        );
    }
}

#[test]
fn unpolarized_sphere_is_two_equal_spins() {
    let c = case();
    let summed = c
        .sphere
        .evaluate(&c.ctx, std::slice::from_ref(&c.d0))
        .unwrap();
    let half = 0.5 * &c.d0;
    let split = c.sphere.evaluate(&c.ctx, &[half.clone(), half]).unwrap();
    assert!((summed.energy - split.energy).abs() < 1e-10);
    assert!((&summed.potentials[0] - &split.potentials[0]).amax() < 1e-10);
    assert!((&split.potentials[0] - &split.potentials[1]).amax() < 1e-12);
}

#[test]
fn real_harmonics_transform_is_unitary() {
    for l in 0..=3 {
        let u = real_from_complex(l).unwrap();
        let product = &u * u.adjoint();
        let identity = DMatrix::<num_complex::Complex64>::identity(2 * l + 1, 2 * l + 1);
        assert!((product - identity).norm() < 1e-10, "l = {l}");
    }
}

/// The same derivative relation for a gradient-corrected functional and for two unequal spin
/// channels: `dE / dD_s[a, b]` is the potential of channel `s`.
#[test]
fn gradient_corrected_spin_potentials_are_the_derivatives_of_the_energy() {
    let c = case_of("pbe-sr");
    let p = c.sphere.projectors();
    let mut up = 0.6 * &c.d0;
    let mut down = 0.4 * &c.d0;
    up[(0, 1)] += 0.02;
    up[(1, 0)] += 0.02;
    down[(p - 1, p - 1)] += 0.015;
    down[(1, 2)] -= 0.01;
    down[(2, 1)] -= 0.01;
    let at = c
        .sphere
        .evaluate(&c.ctx, &[up.clone(), down.clone()])
        .unwrap();
    for (channel, (a, b)) in [
        (0usize, (0usize, 1usize)),
        (0, (1, 1)),
        (1, (p - 1, p - 1)),
        (1, (1, 2)),
    ] {
        let eps = 1e-5;
        let shifted = |sign: f64| {
            let (mut u, mut d) = (up.clone(), down.clone());
            let target = if channel == 0 { &mut u } else { &mut d };
            target[(a, b)] += sign * eps;
            if a != b {
                target[(b, a)] += sign * eps;
            }
            c.sphere.evaluate(&c.ctx, &[u, d]).unwrap().energy
        };
        let fd = (shifted(1.) - shifted(-1.)) / (2. * eps);
        let v = &at.potentials[channel];
        let analytic = if a == b { v[(a, b)] } else { 2. * v[(a, b)] };
        assert!(
            (fd - analytic).abs() < 1e-6 * (1. + analytic.abs()),
            "channel {channel} ({a},{b}): finite difference {fd}, analytic {analytic}"
        );
    }
    // And the spin-summed one, with the one-matrix shortcut for equal channels.
    let mut d = c.d0.clone();
    d[(0, 1)] += 0.03;
    d[(1, 0)] += 0.03;
    let one = c.sphere.evaluate(&c.ctx, std::slice::from_ref(&d)).unwrap();
    let halves = 0.5 * &d;
    let two = c
        .sphere
        .evaluate(&c.ctx, &[halves.clone(), halves])
        .unwrap();
    assert!((one.energy - two.energy).abs() < 1e-10);
    assert!((&one.potentials[0] - &two.potentials[0]).amax() < 1e-10);
    let eps = 1e-5;
    let shifted = |sign: f64| {
        let mut e = d.clone();
        e[(0, 1)] += sign * eps;
        e[(1, 0)] += sign * eps;
        c.sphere.evaluate(&c.ctx, &[e]).unwrap().energy
    };
    let fd = (shifted(1.) - shifted(-1.)) / (2. * eps);
    let analytic = 2. * one.potentials[0][(0, 1)];
    assert!(
        (fd - analytic).abs() < 1e-6 * (1. + analytic.abs()),
        "unpolarized PBE: finite difference {fd}, analytic {analytic}"
    );
}

/// The angular rule of the crystal's sphere (degree 17, 110 directions) is converged: against a
/// rule of degree 41, for a density off the reference atom (copper, PBE; a positive kick of the
/// reference), the energy differs by less than 1e-8 Ha and the potential by less than 1e-6 Ha
/// (measured 2.5e-9 and 1.9e-7; degree 23 gives 5e-11 and 1.2e-8).
#[test]
fn the_angular_rule_of_the_crystal_is_converged() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let path = library().join("pbe-sr").join("Cu.parquet");
    let ds = PawDataset::read(&ctx, &path).unwrap();
    let species = Species::from_dataset(&ctx, &ds, false, true).unwrap();
    let projectors = layout(&view(&species));
    let p = projectors.len();
    let mut d0 = DMatrix::zeros(p, p);
    for (k, q) in projectors.iter().enumerate() {
        d0[(k, k)] = species.channels[q.channel].reference[(q.radial, q.radial)];
    }
    let mut a = DMatrix::<f64>::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            a[(i, j)] = (((i * 7 + j * 13) % 11) as f64 - 5.) / 50.;
        }
    }
    let d = &d0 + &a * a.transpose();
    let at = |degree: usize| {
        SphereXc::new(&species, &ds.xc, degree)
            .unwrap()
            .evaluate(&ctx, std::slice::from_ref(&d))
            .unwrap()
    };
    let (fine, rule) = (at(41), at(mandacaru_paw::onecenter_xc::SPHERE_DEGREE));
    assert!((rule.energy - fine.energy).abs() < 1e-8);
    assert!((&rule.potentials[0] - &fine.potentials[0]).amax() < 1e-6);
}

/// The radial rule of the crystal's sphere (every fourth node of copper's grid) leaves the remainder
/// `E(D) - E(D0) - Tr[V(D0)(D - D0)]` and its potential where every node puts them: the energy
/// within 1e-8 Ha and the potential within 1e-7 Ha (measured 2.5e-9 and 7.4e-8), at a quarter of the
/// cost. The remainder is second order in `D - D0`, so the rule's own first-order error does not enter.
#[test]
fn the_radial_rule_of_the_crystal_keeps_the_remainder() {
    let ctx = Context::new(Some(1), 1 << 30).unwrap();
    let path = library().join("pbe-sr").join("Cu.parquet");
    let ds = PawDataset::read(&ctx, &path).unwrap();
    let species = Species::from_dataset(&ctx, &ds, false, true).unwrap();
    let projectors = layout(&view(&species));
    let p = projectors.len();
    let mut d0 = DMatrix::zeros(p, p);
    for (k, q) in projectors.iter().enumerate() {
        d0[(k, k)] = species.channels[q.channel].reference[(q.radial, q.radial)];
    }
    let mut a = DMatrix::<f64>::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            a[(i, j)] = (((i * 7 + j * 13) % 11) as f64 - 5.) / 50.;
        }
    }
    let d = &d0 + &a * a.transpose();
    let step = &d - &d0;
    let remainder = |stride: Option<usize>| {
        let sphere = SphereXc::with_radial_stride(&species, &ds.xc, 17, stride).unwrap();
        let at = |x: &DMatrix<f64>| sphere.evaluate(&ctx, std::slice::from_ref(x)).unwrap();
        let (state, reference) = (at(&d), at(&d0));
        let energy =
            state.energy - reference.energy - reference.potentials[0].component_mul(&step).sum();
        (energy, &state.potentials[0] - &reference.potentials[0])
    };
    let (full, rule) = (remainder(Some(1)), remainder(None));
    assert!(full.0.abs() > 1e-3, "the kick must leave the reference");
    assert!(
        (rule.0 - full.0).abs() < 1e-8,
        "{}",
        (rule.0 - full.0).abs()
    );
    assert!(
        (&rule.1 - &full.1).amax() < 1e-7,
        "{}",
        (&rule.1 - &full.1).amax()
    );
}

/// The second derivative of the sphere (`SphereXc::hessian`, analytic: the point functional's
/// second partials) is the derivative of its potential: a central difference of the potentials of
/// two unequal spin channels and of the spin-summed matrix, along a symmetric change of each,
/// equals `H . dD` (LDA and PBE; oxygen).
#[test]
fn the_hessian_is_the_derivative_of_the_potential() {
    for set in ["lda-sr", "pbe-sr"] {
        let c = case_of(set);
        let p = c.sphere.projectors();
        let mut up = 0.6 * &c.d0;
        let mut down = 0.4 * &c.d0;
        up[(0, 1)] += 0.02;
        up[(1, 0)] += 0.02;
        down[(p - 1, p - 1)] += 0.015;
        down[(1, 2)] -= 0.01;
        down[(2, 1)] -= 0.01;
        let change = |seed: usize| {
            let mut m = DMatrix::<f64>::zeros(p, p);
            for i in 0..p {
                for j in 0..=i {
                    let v = (((i * 5 + j * 3 + seed) % 7) as f64 - 3.) / 300.;
                    m[(i, j)] = v;
                    m[(j, i)] = v;
                }
            }
            m
        };
        let (du, dd) = (change(1), change(4));
        let hessian = c
            .sphere
            .hessian(&c.ctx, &[up.clone(), down.clone()])
            .unwrap();
        let vec_of = |m: &DMatrix<f64>| {
            nalgebra::DVector::from_iterator(p * p, m.transpose().iter().copied())
        };
        let eps = 1e-4;
        let potentials = |sign: f64| {
            c.sphere
                .evaluate(&c.ctx, &[&up + sign * eps * &du, &down + sign * eps * &dd])
                .unwrap()
                .potentials
        };
        let (plus, minus) = (potentials(1.), potentials(-1.));
        let response = [
            &hessian.uu * vec_of(&du) + &hessian.ud * vec_of(&dd),
            hessian.ud.transpose() * vec_of(&du) + &hessian.dd * vec_of(&dd),
        ];
        for s in 0..2 {
            let fd = vec_of(&((&plus[s] - &minus[s]) / (2. * eps)));
            let worst = (&fd - &response[s]).amax();
            assert!(
                worst < 1e-6 * (1. + fd.amax()),
                "{set}, spin {s}: finite difference of the potential differs from H dD by {worst:e} of {:e}",
                fd.amax()
            );
        }
        // The spin-summed matrix of an unpolarized sphere.
        let d = &up + &down;
        let kernel = c
            .sphere
            .hessian(&c.ctx, std::slice::from_ref(&d))
            .unwrap()
            .charge();
        let shifted = |sign: f64| {
            c.sphere
                .evaluate(&c.ctx, &[&d + sign * eps * &du])
                .unwrap()
                .potentials[0]
                .clone()
        };
        let fd = vec_of(&((shifted(1.) - shifted(-1.)) / (2. * eps)));
        let worst = (&fd - &kernel * vec_of(&du)).amax();
        assert!(
            worst < 1e-6 * (1. + fd.amax()),
            "{set}, spin-summed: differs from H dD by {worst:e} of {:e}",
            fd.amax()
        );
        // The kernel is symmetric.
        assert!((&hessian.uu - hessian.uu.transpose()).amax() < 1e-10);
        assert!((&hessian.dd - hessian.dd.transpose()).amax() < 1e-10);
    }
}

/// The second derivative at float32 is formed in float32 (the scalar `SphereXc<f32>` carries every
/// sum and product) and is the float64 one to float32 accuracy: the largest entry differs by
/// less than 2e-4 of the largest entry (PBE, oxygen, two unequal spin channels).
#[test]
fn the_float32_hessian_is_the_float64_one_to_float32_accuracy() {
    let c = case_of("pbe-sr");
    let p = c.sphere.projectors();
    let mut up = 0.6 * &c.d0;
    let mut down = 0.4 * &c.d0;
    up[(0, 1)] += 0.02;
    up[(1, 0)] += 0.02;
    down[(p - 1, p - 1)] += 0.015;
    let wide = c
        .sphere
        .hessian(&c.ctx, &[up.clone(), down.clone()])
        .unwrap();
    let narrow = SphereXc::<f32>::new(
        &c.species,
        &c.xc,
        mandacaru_paw::onecenter_xc::SPHERE_DEGREE,
    )
    .unwrap();
    let to32 = |m: &DMatrix<f64>| m.map(|x| x as f32);
    let single = narrow.hessian(&c.ctx, &[to32(&up), to32(&down)]).unwrap();
    let reference = SphereXc::<f64>::new(
        &c.species,
        &c.xc,
        mandacaru_paw::onecenter_xc::SPHERE_DEGREE,
    )
    .unwrap()
    .hessian(&c.ctx, &[up, down])
    .unwrap();
    // The case's own rule (degree 23) differs from the crystal's (17): compare like with like.
    assert!(wide.uu.amax() > 0.);
    for (f, d) in [
        (&single.uu, &reference.uu),
        (&single.ud, &reference.ud),
        (&single.dd, &reference.dd),
    ] {
        let widened = f.map(f64::from);
        let scale = d.amax();
        let worst = (&widened - d).amax();
        assert!(
            worst < 2e-4 * scale,
            "float32 against float64: {worst:e} of {scale:e}"
        );
    }
}

/// Two unequal spin channels of the oxygen sphere (a smooth off-diagonal and a diagonal change).
fn spin_pair(c: &Case) -> (DMatrix<f64>, DMatrix<f64>) {
    let p = c.sphere.projectors();
    let mut up = 0.6 * &c.d0;
    let mut down = 0.4 * &c.d0;
    up[(0, 1)] += 0.02;
    up[(1, 0)] += 0.02;
    down[(p - 1, p - 1)] += 0.015;
    (up, down)
}

/// A magnetization along `z` is the spin-polarized sphere: `n = u + d`, `m_z = u - d`, the
/// potentials `v_n = (v_u + v_d) / 2` and `v_z = (v_u - v_d) / 2`; a magnetization rotated to
/// another axis (the spin frame is local) changes nothing, and `m = 0` is the unpolarized sphere.
#[test]
fn the_noncollinear_sphere_is_the_spin_polarized_one_in_any_frame() {
    for set_functional in ["lda-sr", "pbe-sr"] {
        let c = case_of(set_functional);
        let (up, down) = spin_pair(&c);
        let zero = DMatrix::<f64>::zeros(up.nrows(), up.ncols());
        let polarized = c
            .sphere
            .evaluate(&c.ctx, &[up.clone(), down.clone()])
            .unwrap();
        let along_z = c
            .sphere
            .evaluate_pauli(
                &c.ctx,
                &[&up + &down, zero.clone(), zero.clone(), &up - &down],
            )
            .unwrap();
        assert!(
            (along_z.energy - polarized.energy).abs() < 1e-9,
            "{set_functional}: {} against {}",
            along_z.energy,
            polarized.energy
        );
        let charge = (&polarized.potentials[0] + &polarized.potentials[1]) * 0.5;
        let spin = (&polarized.potentials[0] - &polarized.potentials[1]) * 0.5;
        assert!((&along_z.potentials[0] - &charge).amax() < 1e-8);
        assert!((&along_z.potentials[3] - &spin).amax() < 1e-8);
        assert!(along_z.potentials[1].amax() < 1e-8 && along_z.potentials[2].amax() < 1e-8);
        // The same density with the magnetization along (x + y + z) / sqrt 3 of a rotated frame.
        let (mz, third) = (&up - &down, 1. / 3f64.sqrt());
        let tilted = c
            .sphere
            .evaluate_pauli(
                &c.ctx,
                &[&up + &down, &mz * third, &mz * third, &mz * third],
            )
            .unwrap();
        // The rotation leaves |m| and the gradient contractions alone only when it is global:
        // the length of the magnetization is `|m_z| sqrt 3 / sqrt 3`.
        assert!((tilted.energy - polarized.energy).abs() < 1e-8);
        let unpolarized = c
            .sphere
            .evaluate_pauli(
                &c.ctx,
                &[&up + &down, zero.clone(), zero.clone(), zero.clone()],
            )
            .unwrap();
        let whole = c.sphere.evaluate(&c.ctx, &[&up + &down]).unwrap();
        assert!((unpolarized.energy - whole.energy).abs() < 1e-9);
        assert!((&unpolarized.potentials[0] - &whole.potentials[0]).amax() < 1e-8);
    }
}

/// A symmetric change of a sphere density matrix (a fixed smooth pattern).
fn smooth_change(p: usize, seed: usize) -> DMatrix<f64> {
    let mut m = DMatrix::<f64>::zeros(p, p);
    for i in 0..p {
        for j in 0..=i {
            let v = (((i * 5 + j * 3 + seed) % 7) as f64 - 3.) / 300.;
            m[(i, j)] = v;
            m[(j, i)] = v;
        }
    }
    m
}

/// The first coefficient of the operator series (`SphereXc::operator_series`) is the kernel acting
/// on the change: `H . dD` of the analytic Hessian, spin by spin (LDA and PBE; oxygen); and the
/// second coefficient is the curvature of the potential, `V(D + dD) + V(D - dD) - 2 V(D) = 2 V2`
/// up to the fourth order of the change.
#[test]
fn the_operator_series_is_the_kernel_and_the_curvature_of_the_potential() {
    for set in ["lda-sr", "pbe-sr"] {
        let c = case_of(set);
        let p = c.sphere.projectors();
        let (up, down) = spin_pair(&c);
        let (du, dd) = (smooth_change(p, 1), smooth_change(p, 4));
        let series = c
            .sphere
            .operator_series(
                &c.ctx,
                &[up.clone(), down.clone()],
                &[du.clone(), dd.clone()],
                true,
            )
            .unwrap();
        let hessian = c
            .sphere
            .hessian(&c.ctx, &[up.clone(), down.clone()])
            .unwrap();
        let vec_of = |m: &DMatrix<f64>| {
            nalgebra::DVector::from_iterator(p * p, m.transpose().iter().copied())
        };
        let response = [
            &hessian.uu * vec_of(&du) + &hessian.ud * vec_of(&dd),
            hessian.ud.transpose() * vec_of(&du) + &hessian.dd * vec_of(&dd),
        ];
        for s in 0..2 {
            let worst = (vec_of(&series.first[s]) - &response[s]).amax();
            assert!(
                worst < 1e-9 * (1. + response[s].amax()),
                "{set}, spin {s}: the series differs from H dD by {worst:e}"
            );
        }
        // The symmetric second difference of the potentials is twice the second coefficient.
        let t = 0.5;
        let at = |sign: f64| {
            c.sphere
                .evaluate(&c.ctx, &[&up + sign * t * &du, &down + sign * t * &dd])
                .unwrap()
                .potentials
        };
        let (plus, minus) = (at(1.), at(-1.));
        let middle = c
            .sphere
            .evaluate(&c.ctx, &[up.clone(), down.clone()])
            .unwrap()
            .potentials;
        for s in 0..2 {
            let curvature = (&plus[s] + &minus[s] - 2. * &middle[s]) / (2. * t * t);
            let worst = (&curvature - &series.second[s]).amax();
            // The next term of the expansion is `O(t^2)` relative to the second coefficient.
            assert!(
                worst < 0.05 * (1e-12 + series.second[s].amax()),
                "{set}, spin {s}: curvature {worst:e} of {:e}",
                series.second[s].amax()
            );
        }
    }
}

/// A magnetization along `z` is the spin-polarized sphere also in its changes: the Pauli series of
/// the charge and `m_z` channels are the half sum and half difference of the collinear series,
/// and the transverse channels carry no change (LDA and PBE; oxygen).
#[test]
fn the_pauli_series_along_z_is_the_collinear_series() {
    for set in ["lda-sr", "pbe-sr"] {
        let c = case_of(set);
        let p = c.sphere.projectors();
        let (up, down) = spin_pair(&c);
        let (du, dd) = (smooth_change(p, 2), smooth_change(p, 5));
        let zero = DMatrix::<f64>::zeros(p, p);
        let collinear = c
            .sphere
            .operator_series(
                &c.ctx,
                &[up.clone(), down.clone()],
                &[du.clone(), dd.clone()],
                true,
            )
            .unwrap();
        let pauli = c
            .sphere
            .pauli_series(
                &c.ctx,
                &[&up + &down, zero.clone(), zero.clone(), &up - &down],
                &[&du + &dd, zero.clone(), zero.clone(), &du - &dd],
                true,
            )
            .unwrap();
        for (name, pauli, collinear) in [
            ("first", &pauli.first, &collinear.first),
            ("second", &pauli.second, &collinear.second),
        ] {
            let charge = (&collinear[0] + &collinear[1]) * 0.5;
            let spin = (&collinear[0] - &collinear[1]) * 0.5;
            let scale = 1e-12 + charge.amax().max(spin.amax());
            assert!(
                (&pauli[0] - &charge).amax() < 1e-8 * scale,
                "{set} {name} charge"
            );
            assert!(
                (&pauli[3] - &spin).amax() < 1e-8 * scale,
                "{set} {name} spin"
            );
            assert!(pauli[1].amax() < 1e-8 * scale && pauli[2].amax() < 1e-8 * scale);
        }
    }
}

/// The potential at float32 is formed in float32 and is the float64 one to float32 accuracy of its
/// scale (PBE, oxygen, two unequal spin channels): the noise floor of the sphere operators that the
/// molecule's float32 Fock carries (printed: it sets the stationarity a float32 state can reach).
#[test]
fn the_float32_potential_is_the_float64_one_to_float32_accuracy() {
    for set in ["lda-sr", "pbe-sr"] {
        let c = case_of(set);
        let (up, down) = spin_pair(&c);
        let degree = mandacaru_paw::onecenter_xc::SPHERE_DEGREE;
        let wide = SphereXc::<f64>::new(&c.species, &c.xc, degree).unwrap();
        let narrow = SphereXc::<f32>::new(&c.species, &c.xc, degree).unwrap();
        let reference = wide.evaluate(&c.ctx, &[up.clone(), down.clone()]).unwrap();
        let to32 = |m: &DMatrix<f64>| m.map(|x| x as f32);
        let single = narrow.evaluate(&c.ctx, &[to32(&up), to32(&down)]).unwrap();
        let energy = (f64::from(single.energy) - reference.energy).abs();
        for s in 0..2 {
            let scale = reference.potentials[s].amax();
            let worst = (single.potentials[s].map(f64::from) - &reference.potentials[s]).amax();
            println!("{set} spin {s}: potential {worst:.2e} of {scale:.2e}, energy {energy:.2e}");
            assert!(
                worst < 1e-4 * scale,
                "{set}: float32 against float64 {worst:e} of {scale:e}"
            );
        }
        assert!(energy < 1e-4 * reference.energy.abs());
    }
}
