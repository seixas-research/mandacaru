//! The Fourier side of MPC and CCMH on a quadrature grid (an atom-centered grid, where no FFT of
//! the densities exists): the transforms of the orbital pairs, the difference of the minimum-image
//! and the periodic Coulomb kernels, and the two-body tensor of that difference.
//!
//! The wave vectors are those of the supercell lattice, `G = n . b`. The minimum-image kernel
//! `f(u) = 1/|u_min|` is split as `erfc(alpha u)/u`, whose transform `4 pi (1 - e^{-G^2/4 alpha^2})
//! / G^2` is analytic (it does not reach the Wigner-Seitz surface), plus `erf(alpha u_min)/u_min`,
//! smooth inside the cell, which is sampled on a uniform grid of the cell and transformed, with
//! a Richardson step for the kink at the surface (error `h^2`). The geometry
//! ([`super::geometry`]), the split constant, the Fourier factors, the samples and every sum over
//! the state are in `R`.
use super::{lit, FiniteReal};
use crate::invalid;
use mandacaru_math::{fft::Fft3, product, Context, Result};
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

/// The most points per axis of the coarse grid of the kernel's smooth part (the fine one is twice).
const MAX_COARSE: usize = 96;

/// Real-space orbitals on a quadrature: `orbitals` is `(m, points)` row-major.
pub struct Quadrature<'a, R> {
    pub points: &'a [[R; 3]],
    pub weights: &'a [R],
    pub orbitals: &'a [Complex<R>],
    pub m: usize,
}

/// `rho_pr(G) = sum_g w_g conj(phi_p(g)) phi_r(g) e^{-i G . r_g}` for the wave vectors
/// `indices . b` (`b` rows), as `(n_G, m, m)` row-major.
pub fn pair_transforms<R: FiniteReal>(
    ctx: &Context,
    quad: &Quadrature<'_, R>,
    b: &[[R; 3]; 3],
    indices: &[[i32; 3]],
) -> Result<Vec<Complex<R>>> {
    let (m, points) = (quad.m, quad.points.len());
    let mm = product(&[m, m])?;
    if m == 0 || quad.weights.len() != points || quad.orbitals.len() != product(&[m, points])? {
        return Err(invalid(
            "orbitals are (m, points) with one weight per point",
        ));
    }
    let _memory = ctx.reserve(product(&[
        indices.len(),
        mm,
        std::mem::size_of::<Complex<R>>(),
    ])?)?;
    let zero = Complex::new(R::ZERO, R::ZERO);
    let reach: [i32; 3] =
        std::array::from_fn(|i| indices.iter().map(|n| n[i].abs()).max().unwrap_or(0));
    let b = *b;
    let mut out = vec![zero; indices.len() * mm];
    ctx.run(|| {
        out.par_chunks_mut(64 * mm)
            .zip(indices.par_chunks(64))
            .for_each(|(block, waves)| {
                let mut powers: [Vec<Complex<R>>; 3] =
                    std::array::from_fn(|i| vec![zero; 2 * reach[i] as usize + 1]);
                let mut pair = vec![zero; mm];
                for (g, r) in quad.points.iter().enumerate() {
                    for p in 0..m {
                        let left = quad.orbitals[p * points + g].conj().scale(quad.weights[g]);
                        for q in 0..m {
                            pair[p * m + q] = left * quad.orbitals[q * points + g];
                        }
                    }
                    // e^{-i n theta} for every component, by powers of e^{-i theta}.
                    for (axis, table) in powers.iter_mut().enumerate() {
                        let theta = b[axis][0] * r[0] + b[axis][1] * r[1] + b[axis][2] * r[2];
                        let (sine, cosine) = nalgebra::ComplexField::sin_cos(theta);
                        let step = Complex::new(cosine, -sine);
                        let middle = reach[axis] as usize;
                        table[middle] = Complex::new(R::ONE, R::ZERO);
                        for n in 1..=middle {
                            table[middle + n] = table[middle + n - 1] * step;
                            table[middle - n] = table[middle + n].conj();
                        }
                    }
                    for (rho, n) in block.chunks_mut(mm).zip(waves) {
                        let phase = powers[0][(n[0] + reach[0]) as usize]
                            * powers[1][(n[1] + reach[1]) as usize]
                            * powers[2][(n[2] + reach[2]) as usize];
                        for (value, &density) in rho.iter_mut().zip(&pair) {
                            *value += phase * density;
                        }
                    }
                }
            })
    });
    Ok(out)
}

/// One of each pair `+-G` with `0 < |G| <= gmax` of the lattice `a` (rows) with reciprocal `b`.
pub fn half_sphere<R: FiniteReal>(a: &[[R; 3]; 3], b: &[[R; 3]; 3], gmax: R) -> Vec<[i32; 3]> {
    let reach: [i32; 3] = std::array::from_fn(|i| {
        let length =
            nalgebra::ComplexField::sqrt(a[i][0] * a[i][0] + a[i][1] * a[i][1] + a[i][2] * a[i][2]);
        nalgebra::ComplexField::floor(gmax * length / lit(2. * PI)).integer() as i32
    });
    let mut out = vec![];
    for h in 0..=reach[0] {
        for k in if h == 0 { 0 } else { -reach[1] }..=reach[1] {
            let first = if h == 0 && k == 0 { 1 } else { -reach[2] };
            for l in first..=reach[2] {
                let g = wave_vector(b, [h, k, l]);
                if g[0] * g[0] + g[1] * g[1] + g[2] * g[2] <= gmax * gmax {
                    out.push([h, k, l]);
                }
            }
        }
    }
    out
}

/// `G = n . b`.
pub fn wave_vector<R: FiniteReal>(b: &[[R; 3]; 3], n: [i32; 3]) -> [R; 3] {
    std::array::from_fn(|k| (0..3).map(|i| lit::<R>(n[i] as f64) * b[i][k]).sum())
}

/// The length of the shortest of `u - T` over the lattice translations within `shells` of the
/// wrapped fractional coordinates `s` of the cell `a`.
fn minimum_image<R: FiniteReal>(a: &[[R; 3]; 3], s: [R; 3], shells: i64) -> R {
    let s = s.map(|x| x - nalgebra::ComplexField::round(x));
    let mut best: R = lit(f64::INFINITY);
    for i in -shells..=shells {
        for j in -shells..=shells {
            for k in -shells..=shells {
                let n = [i, j, k];
                let t: [R; 3] = std::array::from_fn(|c| s[c] + lit(n[c] as f64));
                let mut r2 = R::ZERO;
                for c in 0..3 {
                    let x = t[0] * a[0][c] + t[1] * a[1][c] + t[2] * a[2][c];
                    r2 += x * x;
                }
                if r2 < best {
                    best = r2;
                }
            }
        }
    }
    best.root()
}

/// `(1 / points) sum_u erf(alpha u)/u e^{-i G . u}` over the uniform `shape` grid of the cell.
fn smooth_transform<R: FiniteReal>(
    ctx: &Context,
    a: &[[R; 3]; 3],
    alpha: R,
    shells: i64,
    shape: [usize; 3],
    indices: &[[i32; 3]],
) -> Result<(R, Vec<R>)> {
    let points = product(&shape)?;
    let _memory = ctx.reserve(product(&[points, std::mem::size_of::<Complex<R>>()])?)?;
    let mut values = vec![Complex::new(R::ZERO, R::ZERO); points];
    let cell = *a;
    let alpha_r = alpha;
    let at_origin: R = lit::<R>(2.) * alpha / lit(PI.sqrt());
    let tiny: R = lit(1e-12);
    let shape_r: [R; 3] = shape.map(|n| lit(n as f64));
    ctx.run(|| {
        values
            .par_chunks_mut(shape[1] * shape[2])
            .enumerate()
            .for_each(|(i, plane)| {
                for (node, value) in plane.iter_mut().enumerate() {
                    let index = [i, node / shape[2], node % shape[2]];
                    let s: [R; 3] = std::array::from_fn(|c| lit::<R>(index[c] as f64) / shape_r[c]);
                    let r = minimum_image(&cell, s, shells);
                    let g = if r < tiny {
                        at_origin
                    } else {
                        (alpha_r * r).erf() / r
                    };
                    *value = Complex::new(g, R::ZERO);
                }
            })
    });
    let mut fft = Fft3::<R>::new(ctx, shape)?;
    fft.transform(&mut values, false)?;
    let norm: R = lit(1. / points as f64);
    let at = |n: [i32; 3]| {
        let w: [usize; 3] =
            std::array::from_fn(|i| (n[i] as i64).rem_euclid(shape[i] as i64) as usize);
        values[(w[0] * shape[1] + w[1]) * shape[2] + w[2]].re * norm
    };
    Ok((at([0; 3]), indices.iter().map(|&n| at(n)).collect()))
}

/// `f(G) - v(G)`, per unit volume of the cell, of the minimum-image kernel `f` of the lattice `a`
/// (rows, reciprocal `b`) and the periodic kernel `v(G)` (its value per unit volume, `G != 0`;
/// its `G = 0` term is zero): the value at `G = 0` and at every `indices . b`. `shells` translations
/// each way are searched for the minimum image.
pub fn kernel_difference<R: FiniteReal>(
    ctx: &Context,
    (a, b): (&[[R; 3]; 3], &[[R; 3]; 3]),
    indices: &[[i32; 3]],
    shells: usize,
    periodic: &dyn Fn([R; 3]) -> R,
) -> Result<(R, Vec<R>)> {
    if !(1..=4).contains(&shells) {
        return Err(invalid("minimum-image shells must be in 1..=4"));
    }
    use super::geometry::{cross3 as cross, dot3};
    let norm = |u: [R; 3]| nalgebra::ComplexField::sqrt(dot3(u, u));
    let normal = cross(a[1], a[2]);
    let volume = nalgebra::ComplexField::abs(dot3(a[0], normal));
    if !(volume > lit(1e-8)) {
        return Err(invalid("the cell has no volume"));
    }
    // The radius of the sphere inside the Wigner-Seitz cell: half the closest lattice plane.
    let inner = (0..3)
        .map(|i| volume / norm(cross(a[(i + 1) % 3], a[(i + 2) % 3])))
        .fold(lit::<R>(f64::INFINITY), |m, x| if x < m { x } else { m })
        / lit(2.);
    // erfc(alpha inner) is below the rounding of the scalar.
    let alpha = lit::<R>(if std::mem::size_of::<R>() == 4 {
        4.
    } else {
        5.5
    }) / inner;
    let coarse: [usize; 3] = std::array::from_fn(|i| {
        let reach = indices
            .iter()
            .map(|n| n[i].unsigned_abs())
            .max()
            .unwrap_or(0) as usize;
        let resolve =
            nalgebra::ComplexField::ceil(lit::<R>(3.) * alpha * norm(a[i])).integer() as usize;
        (4 * reach)
            .max(resolve)
            .clamp(32, MAX_COARSE)
            .next_multiple_of(2)
    });
    let shells = shells as i64;
    let (zero_c, on_coarse) = smooth_transform::<R>(ctx, a, alpha, shells, coarse, indices)?;
    ctx.check_cancelled()?;
    let (zero_f, on_fine) =
        smooth_transform::<R>(ctx, a, alpha, shells, coarse.map(|n| 2 * n), indices)?;
    let (four, three): (R, R) = (lit(4.), lit(3.));
    let richardson = |fine: R, coarse: R| (four * fine - coarse) / three;
    let split = alpha;
    let zero = richardson(zero_f, zero_c) + lit::<R>(PI) / (split * split * volume);
    let values = indices
        .iter()
        .zip(on_fine.into_iter().zip(on_coarse))
        .map(|(&n, (f, c))| {
            let g: [R; 3] =
                std::array::from_fn(|k| (0..3).map(|i| lit::<R>(n[i] as f64) * b[i][k]).sum());
            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
            let analytic = lit::<R>(-4. * PI)
                * nalgebra::ComplexField::exp_m1(-g2 / (lit::<R>(4.) * split * split))
                / (volume * g2);
            richardson(f, c) + (analytic - periodic(g))
        })
        .collect();
    Ok((zero, values))
}

/// `<pq|d|rs> = sum_G d(G) rho_pr(G) rho_qs(-G)` over `G = 0` (`rho_zero`, `(m, m)`) and both
/// members of every pair `+-G` of the half sphere (`rho`, `(n_G, m, m)`), real part, `m^4`
/// row-major.
pub fn difference_tensor<R: FiniteReal>(
    ctx: &Context,
    (rho_zero, zero): (&[Complex<R>], R),
    (rho, values): (&[Complex<R>], &[R]),
    m: usize,
) -> Result<Vec<R>> {
    let mm = product(&[m, m])?;
    let m4 = product(&[mm, mm])?;
    if rho_zero.len() != mm || rho.len() != product(&[values.len(), mm])? {
        return Err(invalid("one (m, m) transform per kernel value"));
    }
    let _memory = ctx.reserve(product(&[
        m4,
        2 * ctx.width().max(1),
        std::mem::size_of::<R>(),
    ])?)?;
    let add = |tensor: &mut [R], one: &[Complex<R>], value: R, mirrored: bool| {
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        let mut term = (one[p * m + r] * one[s * m + q].conj()).re;
                        if mirrored {
                            term += (one[r * m + p].conj() * one[q * m + s]).re;
                        }
                        tensor[((p * m + q) * m + r) * m + s] += value * term;
                    }
                }
            }
        }
    };
    let chunk = values.len().div_ceil(ctx.width().max(1)).max(1);
    let parts: Vec<Vec<R>> = ctx.run(|| {
        values
            .par_chunks(chunk)
            .zip(rho.par_chunks(chunk * mm))
            .map(|(values, rho)| {
                let mut tensor = vec![R::ZERO; m4];
                for (&value, one) in values.iter().zip(rho.chunks(mm)) {
                    add(&mut tensor, one, value, true);
                }
                tensor
            })
            .collect()
    });
    let mut out = vec![R::ZERO; m4];
    add(&mut out, rho_zero, zero, false);
    for part in parts {
        for (sum, value) in out.iter_mut().zip(part) {
            *sum += value;
        }
    }
    Ok(out)
}
