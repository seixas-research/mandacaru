//! The one-center corrections of a PAW molecule formed in float32 arithmetic
//! (`Setup::at_geometry_float32`: the projections, the sphere quadratures, the partial cores, the
//! compensation field, the matrix products and the coupled eigenproblem are all `f32`) against the
//! float64 corrections of the same molecule. Each stored matrix or field is compared by its
//! largest entry difference over its largest entry, which must be a few float32 epsilons times
//! what the arithmetic that forms it carries (printed beside the bound).
use crate::{paw_forces_support, paw_molecular_support};

use mandacaru_math::Context;
use paw_forces_support::synthetic::{integrals, integrals_float32};

/// The largest difference of `a` and `b` over the largest entry of `b` (1 when `b` is all zero).
fn miss(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b
        .iter()
        .fold(0f64, |m, v| m.max(v.abs()))
        .max(f64::MIN_POSITIVE);
    let worst = a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((x - y).abs()));
    println!("    largest entry {scale:.3e}, largest difference {worst:.3e}");
    worst / scale
}

#[test]
fn the_float32_corrections_of_a_paw_molecule_are_the_float64_ones_to_float32_accuracy() {
    let ctx = Context::new(Some(2), 512 << 20).unwrap();
    let positions = [[0., 0.1, -0.8], [0.05, 0., 0.8]];
    let wide = integrals(&ctx, &positions, "lda");
    let narrow = integrals_float32(&ctx, &positions, "lda", 1);
    let (w, n) = (
        wide.corrections.as_ref().unwrap(),
        narrow.corrections.as_ref().unwrap(),
    );
    let (wk, nk) = (w.dft.as_ref().unwrap(), n.dft.as_ref().unwrap());
    let flat = |m: &nalgebra::DMatrix<f64>| m.as_slice().to_vec();
    let mut misses = vec![
        (
            "external",
            miss(n.external.as_slice(), w.external.as_slice()),
        ),
        ("overlap", miss(&flat(&n.overlap), &flat(&w.overlap))),
        ("potential", miss(&flat(&n.potential), &flat(&w.potential))),
        ("one-center", miss(&flat(&nk.one), &flat(&wk.one))),
        ("core", miss(nk.core.as_slice(), wk.core.as_slice())),
        (
            "core tau",
            miss(nk.core_tau.as_slice(), wk.core_tau.as_slice()),
        ),
    ];
    for (a, (cn, cw)) in n
        .projections
        .as_ref()
        .unwrap()
        .iter()
        .zip(w.projections.as_ref().unwrap())
        .enumerate()
    {
        misses.push((
            ["projection 0", "projection 1"][a],
            miss(&flat(cn), &flat(cw)),
        ));
    }
    misses.push((
        "electrostatic",
        miss(
            &flat(n.electrostatic.as_ref().unwrap()),
            &flat(w.electrostatic.as_ref().unwrap()),
        ),
    ));
    misses.push((
        "ionic",
        miss(n.ionic.as_ref().unwrap(), w.ionic.as_ref().unwrap()),
    ));
    // The orbitals on the grid: float32 samples (formed in float32 from grid points rounded once)
    // against the float64 samples, over the largest sample.
    let points = narrow.grid.index.points();
    let (mut sample32, mut sample64) = (vec![0f64; points], vec![0f64; points]);
    let mut worst = 0f64;
    for row in 0..narrow.m() {
        narrow
            .samples
            .widen_range(row * points, &mut sample32)
            .unwrap();
        wide.samples
            .widen_range(row * points, &mut sample64)
            .unwrap();
        worst = worst.max(miss(&sample32, &sample64));
    }
    misses.push(("orbital samples", worst));
    // The dense leaves of the pair correction, as an operator: `sum_k w_k L_k tr(L_k d)` for a fixed
    // symmetric `d` (the overlap-like matrix `S`), the quantity the Coulomb augmentation contracts.
    let density = {
        let m = narrow.m();
        nalgebra::DMatrix::<f64>::from_fn(m, m, |i, j| 1. / (1. + i.abs_diff(j) as f64))
    };
    let apply = |pairs: &mandacaru_paw::pair_leaves::PairCorrection| {
        let mut out = nalgebra::DMatrix::<f64>::zeros(density.nrows(), density.ncols());
        for (weight, leaf) in pairs.dense() {
            let t: f64 = leaf.component_mul(&density).sum();
            out += leaf * (weight * t);
        }
        out
    };
    let (wide_dense, narrow_dense) = (apply(&wk.pairs), apply(&nk.pairs));
    let weights = |pairs: &mandacaru_paw::pair_leaves::PairCorrection| {
        let mut w: Vec<f64> = pairs.dense().map(|(w, _)| w).collect();
        w.sort_by(f64::total_cmp);
        w
    };
    println!(
        "dense leaves: {} against {}; weights {:?} against {:?}",
        narrow_dense.len(),
        wide_dense.len(),
        weights(&nk.pairs),
        weights(&wk.pairs)
    );
    misses.push((
        "dense leaves applied to a fixed density",
        miss(&flat(&narrow_dense), &flat(&wide_dense)),
    ));
    for (name, value) in &misses {
        println!("float32 against float64 PAW H2 corrections, {name}: {value:.3e}");
    }
    let eps = f64::from(f32::EPSILON);
    for (name, value) in &misses {
        // The dense leaves are a sum of terms of both signs (the weights `+1` and `-1` of the
        // factorization of the pair form), so the operator they form loses the digits the leaves
        // cancel: 167 epsilons measured, 512 allowed. Every stored matrix follows to 64.
        let ulps = if name.starts_with("dense leaves") {
            512.
        } else {
            64.
        };
        assert!(*value < ulps * eps, "{name}: {value:e}");
    }
}

/// The screened hybrid's PAW pieces of a molecule formed in float32 (the compensation leaves `W`
/// and `U` with their coupled factorization, the frozen short-range one-body term, the spheres'
/// polarization and its linearization, the pair factors' traces) against the float64 pieces at
/// the same open-shell density: each piece within 8 float32 epsilons (1.0 measured) of the sum of the
/// pieces' magnitudes, the scale of what the sums that form them carry.
#[test]
fn the_float32_screened_exchange_pieces_are_the_float64_ones_to_float32_accuracy() {
    use mandacaru_molecular::ScfOptions;
    use nalgebra::DMatrix;
    use num_complex::Complex;
    let ctx = Context::new(Some(2), 768 << 20).unwrap();
    let wide = paw_molecular_support::integrals(&ctx, &paw_molecular_support::H2, "dual");
    let options = ScfOptions {
        tolerance: 1e-10,
        max_iterations: 300,
        guesses: 1,
        ..Default::default()
    };
    let state = wide.kohn_sham("hse06", [1, 0], true, &options).unwrap();
    assert!(state.converged);
    let narrow = wide.converted::<f32>().unwrap();
    let densities: Vec<DMatrix<Complex<f32>>> = state
        .densities
        .iter()
        .map(|d| d.map(|z| Complex::new(z.re as f32, z.im as f32)))
        .collect();
    let a = wide
        .exchange_pieces("hse06", &state.densities)
        .unwrap()
        .unwrap();
    let b = narrow
        .exchange_pieces("hse06", &densities)
        .unwrap()
        .unwrap();
    let pieces = |p: &mandacaru_molecular::ExchangePieces| {
        [
            ("grid", p.grid),
            ("one-center", p.one_center),
            ("compensation", p.compensation),
            ("frozen linear", p.frozen_linear),
            ("constant", p.constant),
            ("polarization", p.polarization),
            ("linearization", p.linearization),
        ]
    };
    let scale: f64 = pieces(&a).iter().map(|(_, v)| v.abs()).sum();
    let eps = f64::from(f32::EPSILON);
    for ((name, x), (_, y)) in pieces(&a).into_iter().zip(pieces(&b)) {
        let miss = (x - y).abs() / scale;
        println!("float32 against float64 {name}: {x:.9e} {y:.9e} ({miss:.3e} of the scale {scale:.3e}, {:.1} epsilons)", miss / eps);
        // Measured: at most 1.0 epsilon of the scale (the grid piece), the others below 0.5.
        assert!(miss < 8. * eps, "{name}: {miss:e}");
    }
    assert!(a.polarization.abs() > 1e-6, "the open shell is polarized");
}
