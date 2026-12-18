//! Partial-wave pairs inside the augmentation sphere: the smooth waves rebuilt
//! from their Bessel expansions, the radial multipole moments and the part of
//! the pair density the compensation shape leaves, in the scalar `R` of the tables they are
//! given (`f32` or `f64`: one implementation).
use super::invalid;
use mandacaru_math::special::spherical_bessel as bessel;
use mandacaru_math::spline::simpson;
use mandacaru_math::{finite, product, Context, Real, Result};
use std::mem::size_of;

/// All-electron waves `ae[i][k] = R_i(r_k)` of one channel with the Bessel
/// expansion (`coefficients`, `wavevectors`, both `waves x terms`) of each
/// smooth wave.
pub struct ChannelWaves<'a, R: Real = f64> {
    pub l: usize,
    pub r_cut: R,
    pub ae: &'a [R],
    pub coefficients: &'a [R],
    pub wavevectors: &'a [R],
    pub waves: usize,
}

fn validate<R: Real>(r: &[R], waves: &ChannelWaves<'_, R>) -> Result<usize> {
    let (n, terms) = (r.len(), waves.coefficients.len() / waves.waves.max(1));
    if waves.waves == 0
        || n < 4
        || waves.ae.len() != product(&[waves.waves, n])?
        || waves.coefficients.len() != product(&[waves.waves, terms])?
        || waves.wavevectors.len() != waves.coefficients.len()
        || !waves.r_cut.is_finite()
    {
        return Err(invalid("inconsistent partial-wave arrays"));
    }
    finite(waves.ae, "all-electron partial waves")?;
    finite(waves.coefficients, "Bessel coefficients")?;
    finite(waves.wavevectors, "Bessel wave vectors")?;
    Ok(terms)
}

/// The smooth waves on `r`: the Bessel expansion inside the channel's
/// `r_cut`, the all-electron wave beyond it (they match there in value and
/// three derivatives; the expansion itself diverges outside).
pub fn smooth_waves<R: Real>(r: &[R], waves: &ChannelWaves<'_, R>) -> Result<Vec<R>> {
    let terms = validate(r, waves)?;
    let n = r.len();
    let mut out = waves.ae.to_vec();
    for i in 0..waves.waves {
        let (c, q) = (
            &waves.coefficients[i * terms..(i + 1) * terms],
            &waves.wavevectors[i * terms..(i + 1) * terms],
        );
        for (k, &x) in r.iter().enumerate() {
            if x <= waves.r_cut {
                // The sum starts from negative zero, as the sum of a float iterator does.
                let mut sum = -R::ZERO;
                for t in 0..terms {
                    sum += c[t] * bessel(waves.l as i32, q[t] * x);
                }
                out[i * n + k] = sum;
            }
        }
    }
    Ok(out)
}

/// The augmentation radius of a pair of channels: the larger of their two cutoff radii, so a
/// moment integrates both partial waves over the whole sphere either one occupies.
pub fn pair_cut<R: Real>(first: R, second: R) -> R {
    if first > second {
        first
    } else {
        second
    }
}

/// A pair of channels with their all-electron and smooth waves.
pub struct Pair<'a, R: Real = f64> {
    pub r: &'a [R],
    pub r_cut: R,
    pub ae: [&'a [R]; 2],
    pub smooth: [&'a [R]; 2],
    pub waves: [usize; 2],
}

fn density<R: Real>(pair: &Pair<'_, R>, i: usize, j: usize, inside: usize) -> Vec<R> {
    let n = pair.r.len();
    (0..inside)
        .map(|k| {
            pair.ae[0][i * n + k] * pair.ae[1][j * n + k]
                - pair.smooth[0][i * n + k] * pair.smooth[1][j * n + k]
        })
        .collect()
}

fn check<R: Real>(pair: &Pair<'_, R>) -> Result<usize> {
    let n = pair.r.len();
    for side in 0..2 {
        if pair.waves[side] == 0
            || pair.ae[side].len() != product(&[pair.waves[side], n])?
            || pair.smooth[side].len() != pair.ae[side].len()
        {
            return Err(invalid("inconsistent partial-wave pair"));
        }
    }
    Ok(pair.r.partition_point(|&x| x <= pair.r_cut))
}

/// `Delta^(L)_ij = int (R_i R_j - R~_i R~_j) r^(L+2) dr` over `r <= r_cut` for one partial-wave pair.
pub fn radial_moment<R: Real>(
    r: &[R],
    r_cut: R,
    ae: [&[R]; 2],
    smooth: [&[R]; 2],
    l: usize,
) -> Result<R> {
    let n = r.len();
    if n < 4 || ae.iter().chain(&smooth).any(|w| w.len() != n) || !r_cut.is_finite() {
        return Err(invalid("inconsistent partial-wave pair"));
    }
    let inside = r.partition_point(|&x| x <= r_cut);
    let integrand: Vec<R> = (0..inside)
        .map(|k| (ae[0][k] * ae[1][k] - smooth[0][k] * smooth[1][k]) * r[k].powi(l as i32 + 2))
        .collect();
    simpson(&r[..inside], &integrand)
}

/// `Delta^(L)_ij = int (R_i R_j - R~_i R~_j) r^(L+2) dr` over `r <= r_cut`.
pub fn radial_moments<R: Real>(pair: &Pair<'_, R>, l: usize) -> Result<Vec<R>> {
    let inside = check(pair)?;
    let weight: Vec<R> = pair.r[..inside]
        .iter()
        .map(|r| r.powi(l as i32 + 2))
        .collect();
    let mut out = Vec::with_capacity(pair.waves[0] * pair.waves[1]);
    for i in 0..pair.waves[0] {
        for j in 0..pair.waves[1] {
            let integrand: Vec<R> = density(pair, i, j, inside)
                .iter()
                .zip(&weight)
                .map(|(d, w)| *d * *w)
                .collect();
            out.push(simpson(&pair.r[..inside], &integrand)?);
        }
    }
    Ok(out)
}

/// `E^(L)_ij(q) = int (R_i R_j - R~_i R~_j) j_L(q r) r^2 dr - Delta_ij g(q)`,
/// laid out `[q][i][j]`; `delta` is `waves0 x waves1`, `shape` is `g(q)`.
pub fn radial_remainder<R: Real>(
    ctx: &Context,
    pair: &Pair<'_, R>,
    l: usize,
    q: &[R],
    delta: &[R],
    shape: &[R],
) -> Result<Vec<R>> {
    let inside = check(pair)?;
    let (n1, n2) = (pair.waves[0], pair.waves[1]);
    if delta.len() != product(&[n1, n2])? || shape.len() != q.len() {
        return Err(invalid(
            "moments and shape transform must match the waves and wave vectors",
        ));
    }
    finite(q, "wave vectors")?;
    finite(delta, "multipole moments")?;
    finite(shape, "shape transform")?;
    let _workspace = ctx.reserve(product(&[inside, n1 * n2 + 2, size_of::<R>()])?)?;
    let x = &pair.r[..inside];
    let densities = (0..n1 * n2)
        .map(|index| {
            density(pair, index / n2, index % n2, inside)
                .iter()
                .zip(x)
                .map(|(d, r)| *d * *r * *r)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut out = vec![R::ZERO; q.len() * n1 * n2];
    for (iq, &wavevector) in q.iter().enumerate() {
        let table = x
            .iter()
            .map(|r| bessel(l as i32, wavevector * *r))
            .collect::<Vec<_>>();
        for (index, d) in densities.iter().enumerate() {
            let integrand = d
                .iter()
                .zip(&table)
                .map(|(a, b)| *a * *b)
                .collect::<Vec<_>>();
            out[iq * n1 * n2 + index] = simpson(x, &integrand)? - delta[index] * shape[iq];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multipole::shape_function;
    use mandacaru_kernels::two_center::spherical_bessel as bessel;

    const R_CUT: f64 = 1.5;
    const R_G: f64 = 1.2;

    fn grid() -> Vec<f64> {
        (1..=6000).map(|i| i as f64 * 0.001).collect()
    }

    /// A d channel: all-electron `r^2 exp(-r)`, smooth `r^2 (A + B r^2)` inside the cutoff,
    /// matched to it in value and slope there, the all-electron wave beyond.
    fn d_waves(r: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let b = -(-R_CUT).exp() / (2. * R_CUT);
        let a = (-R_CUT).exp() - b * R_CUT * R_CUT;
        let ae = r.iter().map(|x| x * x * (-x).exp()).collect::<Vec<_>>();
        let smooth = r
            .iter()
            .zip(&ae)
            .map(|(x, w)| {
                if *x < R_CUT {
                    x * x * (a + b * x * x)
                } else {
                    *w
                }
            })
            .collect();
        (ae, smooth)
    }

    /// `g_L(q) = int g_L(r) j_L(q r) r^2 dr`, the transform of the shape carrying the moment.
    fn shape_transform(l: usize, q: &[f64]) -> Vec<f64> {
        let r = (0..1201)
            .map(|i| R_G * i as f64 / 1200.)
            .collect::<Vec<_>>();
        let g = shape_function(&r, R_G, l).unwrap();
        q.iter()
            .map(|q| {
                let f = (0..r.len())
                    .map(|i| g[i] * bessel(l as i32, q * r[i]) * r[i] * r[i])
                    .collect::<Vec<_>>();
                simpson(&r, &f).unwrap()
            })
            .collect()
    }

    /// The shape restores the moment, so what it leaves of the pair density vanishes with the
    /// wave vector (as `q^(L+2)`): zero at `q = 0`, below 2e-3 of its size at `q = 2` by 0.05.
    #[test]
    fn the_remainder_beyond_the_multipoles_has_no_moment() {
        let ctx = Context::new(Some(1), 64 << 20).unwrap();
        let r = grid();
        let (ae, smooth) = d_waves(&r);
        let pair = Pair {
            r: &r,
            r_cut: R_CUT,
            ae: [&ae, &ae],
            smooth: [&smooth, &smooth],
            waves: [1, 1],
        };
        let q = [0., 0.05, 2.];
        for l in [0, 2, 4] {
            let delta = radial_moments(&pair, l).unwrap();
            assert!(delta[0].abs() > 1e-3, "L = {l}: a moment worth restoring");
            let e = radial_remainder(&ctx, &pair, l, &q, &delta, &shape_transform(l, &q)).unwrap();
            assert!(e[0].abs() < 1e-6, "L = {l}: {}", e[0]);
            assert!(e[1].abs() < 2e-3 * e[2].abs(), "L = {l}: {e:?}");
        }
        assert_eq!(ctx.memory_used(), 0);
    }

    /// At a large wave vector the shape's transform has fallen away and the remainder is the
    /// pair density's own transform less the shape's, here by an independent trapezoid.
    #[test]
    fn the_remainder_is_the_pair_transform_less_the_shape() {
        let ctx = Context::new(Some(1), 64 << 20).unwrap();
        let r = grid();
        let (ae, smooth) = d_waves(&r);
        let pair = Pair {
            r: &r,
            r_cut: R_CUT,
            ae: [&ae, &ae],
            smooth: [&smooth, &smooth],
            waves: [1, 1],
        };
        let (l, q) = (2, [6.]);
        let delta = radial_moments(&pair, l).unwrap();
        let shape = shape_transform(l, &q);
        let e = radial_remainder(&ctx, &pair, l, &q, &delta, &shape).unwrap();
        let inside = r.partition_point(|x| *x <= R_CUT);
        let f = (0..inside)
            .map(|i| (ae[i] * ae[i] - smooth[i] * smooth[i]) * r[i] * r[i] * bessel(2, q[0] * r[i]))
            .collect::<Vec<_>>();
        let direct = (1..inside)
            .map(|i| 0.5 * (r[i] - r[i - 1]) * (f[i] + f[i - 1]))
            .sum::<f64>();
        assert!(
            (e[0] - (direct - shape[0] * delta[0])).abs() < 1e-6,
            "{} vs {}",
            e[0],
            direct - shape[0] * delta[0]
        );
    }
}
