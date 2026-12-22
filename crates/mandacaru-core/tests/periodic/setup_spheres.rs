//! Projector spheres and the projections of the Bloch sums (`periodic::setup::spheres`):
//! the quadrature rule, `C(k) = <chi_k | p>` against a plain sum over the points, the refusals of
//! the projections and the weighted Gram of the short-range local matrix (Si, SZ, `lda-sr`, raw
//! projectors). Needs `MANDACARU_PAW_PATH`.
use crate::setup_shells_support;

use mandacaru_basis::table;
use mandacaru_math::Error;
use mandacaru_paw::local_split::long_range_potential;
use mandacaru_periodic::{
    setup::ions::LocalPotential, setup::spheres::add_projections, setup::spheres::chunk_size,
    setup::spheres::projections, setup::spheres::weighted_gram, setup::spheres::Sphere,
};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex64;
use setup_shells_support::*;
use std::f64::consts::PI;

/// A cell with no symmetry beyond inversion: the point group leaves the product rule as it is.
fn skew() -> Matrix3<f64> {
    Matrix3::new(9., 1.1, 0.7, 0., 10., 0.9, 0., 0., 11.)
}

#[test]
fn the_rule_integrates_the_ball_and_keeps_its_bins_sorted() {
    let ctx = context();
    let sphere = Sphere::projector(&ctx, &skew(), [0.3, -1.2, 2.5], 2.4).unwrap();
    assert_eq!(sphere.len(), 64 * 24 * 48);
    let all = 0..sphere.len();
    let volume: f64 = sphere.weights(all.clone()).iter().sum();
    let want = 4. * PI * 2.4f64.powi(3) / 3.;
    assert!((volume / want - 1.).abs() < 1e-13, "{volume} {want}");
    // Every point is on the shell of its radius, inside the ball.
    let [x, y, z] = sphere.points(all.clone());
    for (j, &r) in sphere.radii(all.clone()).iter().enumerate() {
        let d = Vector3::new(x[j] - 0.3, y[j] + 1.2, z[j] - 2.5).norm();
        assert!((d - r).abs() < 1e-13 && r < 2.4);
    }
    // 1-Bohr bins in order of x, then y, then z.
    let bin = |j: usize| {
        (
            x[j].floor() as i64,
            y[j].floor() as i64,
            z[j].floor() as i64,
        )
    };
    assert!((1..sphere.len()).all(|j| bin(j - 1) <= bin(j)));
    // A radial potential averages like the unit weights: int r^2 dr x 4 pi = the ball.
    let moment: f64 = sphere
        .weights(all.clone())
        .iter()
        .zip(sphere.radii(all))
        .map(|(w, r)| w * r * r)
        .sum();
    assert!((moment / (4. * PI * 2.4f64.powi(5) / 5.) - 1.).abs() < 1e-13);
    let chunks: Vec<_> = sphere.chunks(16384).collect();
    assert_eq!(chunks.len(), 5);
    assert_eq!(chunks.last().unwrap().end, sphere.len());
    assert!(chunks.windows(2).all(|w| w[0].end == w[1].start));
    // The chunk size follows the sizes alone, between 512 and 2048 points.
    assert_eq!(chunk_size(1, 8), 2048);
    assert_eq!(chunk_size(50, 2000), 512);
    assert!(matches!(
        Sphere::projector(&ctx, &skew(), [0.; 3], 0.),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn a_chunk_is_the_plain_sum_over_the_points() {
    let ctx = context();
    let cell = Cell::read("si_sz");
    let ds = dataset(&ctx, "lda-sr", "Si");
    let basis = minimal_basis(&ctx, &ds, &cell.centers, cell.filter_wavevector);
    let projectors = projector_list(&ctx, &ds, &cell.centers, true);
    let first = &projectors[0];
    let sphere = Sphere::rule(
        &ctx,
        &cell.lattice,
        first.center,
        first.r_cut,
        10,
        6,
        10,
        0.,
    )
    .unwrap();
    let range = 0..sphere.len();
    let points = sphere.points(range.clone());
    let weights = sphere.weights(range);
    let count = projectors.len();
    let n = weights.len();
    // Columns p(x) w(x): the table's radial value and the harmonic, written here.
    let mut columns = vec![Complex64::new(0., 0.); count * n];
    let column_of = |p: &mandacaru_periodic::setup::spheres::Projector, row: &mut [Complex64]| {
        let radius: Vec<f64> = (0..n)
            .map(|j| {
                (Vector3::new(points[0][j], points[1][j], points[2][j]) - Vector3::from(p.center))
                    .norm()
            })
            .collect();
        let tab = &projectors_table(&ctx, &ds, p);
        let radial = table::evaluate(&ctx, ds.r.as_slice(), tab, p.l, &radius, false).unwrap();
        for j in 0..n {
            let d = (Vector3::new(points[0][j], points[1][j], points[2][j])
                - Vector3::from(p.center))
                / radius[j];
            row[j] = mandacaru_math::angular::complex(p.l, p.m, [d[0], d[1], d[2]])
                * radial[j]
                * weights[j];
        }
    };
    for (row, p) in columns.chunks_mut(n).zip(&projectors) {
        column_of(p, row);
    }
    let kpoints = [[0.31, -0.27, 0.19], [-0.31, 0.27, -0.19], [0.1, 0.2, 0.3]];
    let region = sphere.region();
    let functions = basis.shells.functions();
    let mut got = vec![Complex64::new(0., 0.); kpoints.len() * functions * count];
    add_projections(
        &ctx,
        &basis.shells,
        &cell.lattice,
        &kpoints,
        &region,
        points,
        &columns,
        &mut got,
    )
    .unwrap();
    // The Bloch sums at the points by the plain image sum, contracted point by point.
    let pts: Vec<[f64; 3]> = (0..n)
        .map(|j| [points[0][j], points[1][j], points[2][j]])
        .collect();
    let chi = image_sum(&ctx, &basis, &cell.lattice, &kpoints, &pts);
    let mut want = vec![Complex64::new(0., 0.); got.len()];
    for k in 0..kpoints.len() {
        for mu in 0..functions {
            for p in 0..count {
                let mut sum = Complex64::new(0., 0.);
                for j in 0..n {
                    sum += chi[(k * functions + mu) * n + j].conj() * columns[p * n + j];
                }
                want[(k * functions + mu) * count + p] = sum;
            }
        }
    }
    let error = relative(&got, &want);
    eprintln!("projections against the plain sum over the points: {error:e}");
    assert!(error < 1e-12, "{error:e}");
    // The sign of k.R is pinned: the opposite sign is far away.
    let flipped: Vec<[f64; 3]> = kpoints.iter().map(|k| k.map(|x| -x)).collect();
    let mut wrong = vec![Complex64::new(0., 0.); got.len()];
    add_projections(
        &ctx,
        &basis.shells,
        &cell.lattice,
        &flipped,
        &region,
        points,
        &columns,
        &mut wrong,
    )
    .unwrap();
    assert!(
        relative(&wrong, &want) > 1e-2,
        "{}",
        relative(&wrong, &want)
    );
}

/// The radial table a projector was built from (its channel's raw table).
fn projectors_table(
    _ctx: &mandacaru_math::Context,
    ds: &mandacaru_paw::record::PawDataset,
    p: &mandacaru_periodic::setup::spheres::Projector,
) -> Vec<f64> {
    ds.channels[&(p.l as u32)].raw_projectors[p.index]
        .as_slice()
        .to_vec()
}

#[test]
fn the_dual_projectors_give_another_projection_than_the_raw_ones() {
    let ctx = context();
    let cell = Cell::read("si_sz");
    let ds = dataset(&ctx, "lda-sr", "Si");
    let basis = minimal_basis(&ctx, &ds, &cell.centers, cell.filter_wavevector);
    let raw = projector_list(&ctx, &ds, &cell.centers, true);
    let dual = projector_list(&ctx, &ds, &cell.centers, false);
    let ks = probe().kpoints;
    let c = projections::<f64>(&ctx, &basis.shells, &cell.lattice, &ks[..1], &raw).unwrap();
    let other = projections::<f64>(&ctx, &basis.shells, &cell.lattice, &ks[..1], &dual).unwrap();
    assert_eq!(c.as_slice().len(), basis.shells.functions() * raw.len());
    assert!(relative(other.as_slice(), c.as_slice()) > 1e-3);
}

/// The projections of the Bloch sums on the projectors are one sum per entry over the chunks of
/// each sphere's rule, in the order of the rule: formed on one lane or several, in a window of
/// chunks or one at a time, they are the same bits, and the chunks are on the lanes (two workers at
/// once). A context that has less free memory than the roomy run peaked at (it holds a
/// reservation of the rest of its limit) has fewer lanes and a smaller window, peaks lower and
/// still gives the same bits; one lane holds one chunk's blocks at a time.
#[test]
fn the_projections_are_bitwise_the_same_on_every_thread_count() {
    const LIMIT: usize = 1 << 30;
    // The projections on `threads` threads under `LIMIT`, with `reserved` bytes of it held before
    // anything is built: the bits, the workers at once and the context's peak.
    let run = |threads: usize, reserved: usize| {
        let ctx = mandacaru_math::Context::new(Some(threads), LIMIT).unwrap();
        let _held = ctx.reserve(reserved).unwrap();
        let cell = Cell::read("si_sz");
        let ds = dataset(&ctx, "lda-sr", "Si");
        let basis = minimal_basis(&ctx, &ds, &cell.centers, cell.filter_wavevector);
        let projectors = projector_list(&ctx, &ds, &cell.centers, true);
        let kpoints = probe().kpoints;
        let before = ctx.memory_used();
        let c =
            projections::<f64>(&ctx, &basis.shells, &cell.lattice, &kpoints, &projectors).unwrap();
        let bits: Vec<(u64, u64)> = c
            .as_slice()
            .iter()
            .map(|z| (z.re.to_bits(), z.im.to_bits()))
            .collect();
        drop(c);
        assert_eq!(
            ctx.memory_used(),
            before,
            "the projections leak their budget"
        );
        (bits, ctx.workers_peak(), ctx.memory_peak() - reserved)
    };
    let (reference, peak, one_lane) = run(1, 0);
    assert_eq!(peak, 0, "the reference ran a parallel region");
    let mut roomy = 0;
    for threads in [2, 4] {
        let (bits, peak, bytes) = run(threads, 0);
        assert!(peak > 1, "{threads} threads: no two workers at once");
        assert!(
            bits == reference,
            "{threads} threads: the projections differ"
        );
        roomy = bytes;
    }
    // Half way between what one lane peaks at and what four lanes in a roomy window peak at.
    assert!(roomy > one_lane, "four lanes hold more than one");
    let (bits, _, bytes) = run(4, LIMIT - (one_lane + roomy) / 2);
    println!("projections peak at {one_lane} bytes on one lane, {roomy} on four, {bytes} squeezed");
    assert!(bytes < roomy, "less free memory held no fewer chunks");
    assert!(
        bits == reference,
        "less free memory changed the projections"
    );
}

#[test]
fn bad_projections_raise_and_a_small_budget_is_released() {
    let ctx = context();
    let cell = Cell::read("si_sz");
    let ds = dataset(&ctx, "lda-sr", "Si");
    let basis = minimal_basis(&ctx, &ds, &cell.centers, cell.filter_wavevector);
    let mut raw = projector_list(&ctx, &ds, &cell.centers, true);
    let k = [[0.1, 0.2, 0.3]];
    assert!(projections::<f64>(&ctx, &basis.shells, &cell.lattice, &[], &raw).is_err());
    raw[3].r_cut = f64::NAN;
    assert!(matches!(
        projections::<f64>(&ctx, &basis.shells, &cell.lattice, &k, &raw),
        Err(Error::Invalid(_))
    ));
    raw[3].r_cut = raw[2].r_cut;
    let small = mandacaru_math::Context::new(Some(1), 1 << 20).unwrap();
    let result = projections::<f64>(&small, &basis.shells, &cell.lattice, &k, &raw);
    assert!(matches!(result, Err(Error::Budget { .. })), "{result:?}");
    assert_eq!(small.memory_used(), 0);
}

#[test]
fn the_weighted_gram_of_the_short_range_potential_is_the_same_with_the_set_as_its_own_ket() {
    let ctx = context();
    let cell = Cell::read("si_sz");
    let ds = dataset(&ctx, "lda-sr", "Si");
    let basis = minimal_basis(&ctx, &ds, &cell.centers, cell.filter_wavevector);
    // The Gaussian width of the local-potential split: 1.4 of the grid spacing.
    let sigma = 1.4 * cell.lattice.column(0).norm() / 10.;
    let potential = LocalPotential::from_dataset(&ctx, &ds).unwrap();
    let radius = potential.reach(sigma).unwrap();
    let m = basis.shells.functions();
    let ks: Vec<[f64; 3]> = probe().kpoints[..2].to_vec();
    let mut total = vec![Complex64::new(0., 0.); ks.len() * m * m];
    for center in &cell.centers {
        // 32 x 16 x 36 points on two panels split at the local cutoff.
        let sphere = Sphere::rule(
            &ctx,
            &cell.lattice,
            *center,
            radius,
            32,
            16,
            36,
            ds.r_cut_local,
        )
        .unwrap();
        let all = 0..sphere.len();
        let long = long_range_potential(ds.valence_charge, sigma, sphere.radii(all.clone()));
        let weights: Vec<f64> = sphere
            .weights(all.clone())
            .iter()
            .zip(sphere.radii(all))
            .zip(&long)
            .map(|((w, r), l)| w * (potential.value(*r) - l))
            .collect();
        let gram = weighted_gram(
            &ctx,
            &basis.shells,
            None,
            &cell.lattice,
            &ks,
            &sphere,
            &weights,
        )
        .unwrap();
        // The same set given as the ket is the same matrix.
        let cross = weighted_gram(
            &ctx,
            &basis.shells,
            Some(&basis.shells),
            &cell.lattice,
            &ks,
            &sphere,
            &weights,
        )
        .unwrap();
        assert_eq!(gram.rows, cross.rows);
        assert!(relative(gram.values.as_slice(), cross.values.as_slice()) < 1e-14);
        let (nr, nc) = (gram.rows.len(), gram.columns.len());
        for k in 0..ks.len() {
            for (i, &row) in gram.rows.iter().enumerate() {
                for (j, &column) in gram.columns.iter().enumerate() {
                    total[(k * m + row) * m + column] +=
                        gram.values.as_slice()[(k * nr + i) * nc + j];
                }
            }
        }
    }
    // The short-range matrix is Hermitian at every k (the weights are real).
    for k in 0..ks.len() {
        let block = &total[k * m * m..(k + 1) * m * m];
        let adjoint: Vec<Complex64> = (0..m * m)
            .map(|i| block[(i % m) * m + i / m].conj())
            .collect();
        assert!(relative(block, &adjoint) < 1e-10);
        assert!(block.iter().any(|v| v.norm() > 1e-6), "radius {radius:.4}");
    }
    // A weight per point is required.
    let sphere = Sphere::projector(&ctx, &skew(), [0.; 3], 1.).unwrap();
    assert!(weighted_gram::<f64>(
        &ctx,
        &basis.shells,
        None,
        &cell.lattice,
        &ks,
        &sphere,
        &[1.]
    )
    .is_err());
}
