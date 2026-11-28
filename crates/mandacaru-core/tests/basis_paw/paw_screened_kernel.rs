//! The radial pieces of the screened one-center terms for every multipole level
//! `L`, not only the monopole: the erfc-screened Coulomb energy of two
//! concentric `r^L exp(-a r^2) Y_LM` charges has a closed form, and the
//! compensation charge `g_L Y_LM`, its bare potential and its erf part must
//! agree with direct quadrature of the same radial kernel. A wrong factor in
//! the `L >= 1` channels (p and d shells make `L` up to 2 and 4) would show
//! here and nowhere in the unit-charge sum rule, which only sees `L = 0`.
use mandacaru_math::{radial::gauss_legendre, Context};
use mandacaru_paw::{
    multipole::shape_at, multipole::shape_function, multipole::shape_potential,
    multipole::shape_potential_at, onecenter_radial::long_range_radial_kernel,
    onecenter_radial::long_range_radial_kernel_rows, onecenter_radial::long_range_shape_potential,
};
use std::f64::consts::PI;

#[test]
fn the_compensation_shape_and_its_potentials_agree_with_the_radial_kernels() {
    let ctx = Context::new(Some(1), 256 << 20).unwrap();
    let (rc, omega) = (1.1, 0.11);
    let nodes = gauss_legendre(120).unwrap();
    let s: Vec<f64> = nodes.iter().map(|(x, _)| 0.5 * rc * (x + 1.)).collect();
    let r: Vec<f64> = [0.05, 0.3, 0.7, 1.0, 1.1, 1.4, 2.5, 4.0].to_vec();
    for l in 0..=4usize {
        let g = shape_function(&s, rc, l).unwrap();
        // The two implementations of the shape and of its bare potential agree.
        for (k, &s_k) in s.iter().enumerate() {
            assert!(
                (shape_at(s_k, rc, l) - g[k]).abs() < 1e-12 * (1. + g[k].abs()),
                "shape L {l}"
            );
        }
        let bare_other = shape_potential(&r, rc, l).unwrap();
        let long = long_range_shape_potential(&ctx, &r, rc, l, omega).unwrap();
        let kernel = &long_range_radial_kernel(&ctx, &r, &s, &[l], omega, None).unwrap()[0];
        let scale = 4. * PI / (2 * l + 1) as f64;
        let weight: Vec<f64> = nodes
            .iter()
            .zip(&s)
            .zip(&g)
            .map(|(((_, w), s), g)| 0.5 * rc * w * s * s * g)
            .collect();
        for (i, &r_i) in r.iter().enumerate() {
            // The bare potential by quadrature of r_<^L / r_>^(L+1), split at the
            // kink of the kernel (s = r) so that the Gauss rule converges.
            let direct: f64 = {
                let edge = r_i.min(rc);
                let mut total = 0.;
                for (lo, hi) in [(0., edge), (edge, rc)] {
                    if hi <= lo {
                        continue;
                    }
                    for (x, w) in &nodes {
                        let s = lo + 0.5 * (hi - lo) * (x + 1.);
                        let weight = 0.5 * (hi - lo) * w * s * s * shape_at(s, rc, l);
                        let (small, large) = (r_i.min(s), r_i.max(s));
                        total += small.powi(l as i32) / large.powi(l as i32 + 1) * weight;
                    }
                }
                scale * total
            };
            let analytic = shape_potential_at(r_i, rc, l);
            let erf_part: f64 = scale
                * (0..s.len())
                    .map(|j| kernel[i * s.len() + j] * weight[j])
                    .sum::<f64>();
            let size = 1. + analytic.abs();
            assert!(
                (analytic - direct).abs() < 1e-9 * size,
                "bare L {l} r {r_i}: {analytic} vs {direct}"
            );
            assert!(
                (bare_other[i] - analytic).abs() < 1e-12 * size,
                "multipole.rs L {l} r {r_i}"
            );
            assert!(
                (long[i] - erf_part).abs() < 2e-6 * size,
                "erf L {l} r {r_i}: {} vs {erf_part}",
                long[i]
            );
            assert!(
                long[i] <= analytic + 1e-12,
                "the erf part is part of the bare potential"
            );
        }
    }
}

/// A block of kernel rows holds the very numbers the whole kernel holds (the node count follows
/// the largest radius of the whole grid, not of the block), and only the block is reserved.
#[test]
fn a_block_of_kernel_rows_is_the_dense_kernels_rows_bit_for_bit() {
    let ctx = Context::new(Some(1), 64 << 20).unwrap();
    let r: Vec<f64> = (0..90).map(|i| 14. * i as f64 / 89.).collect();
    let levels = [0, 1, 3];
    let whole = long_range_radial_kernel(&ctx, &r, &r, &levels, 0.11, None).unwrap();
    for rows in [0..90, 0..1, 7..31, 31..90, 89..90, 40..40] {
        let block =
            long_range_radial_kernel_rows(&ctx, &r, &r, &levels, 0.11, None, rows.clone()).unwrap();
        for (level, part) in whole.iter().zip(&block) {
            assert_eq!(part.len(), rows.len() * r.len());
            assert_eq!(
                part.as_slice(),
                &level[rows.start * r.len()..rows.end * r.len()]
            );
        }
    }
    assert!(long_range_radial_kernel_rows(&ctx, &r, &r, &levels, 0.11, None, 80..91).is_err());
    let tight = Context::new(Some(1), 1 << 16).unwrap();
    assert!(long_range_radial_kernel_rows(&tight, &r, &r, &levels, 0.11, None, 0..2).is_ok());
    assert!(long_range_radial_kernel(&tight, &r, &r, &levels, 0.11, None).is_err());
    assert_eq!(ctx.memory_used(), 0);
}
