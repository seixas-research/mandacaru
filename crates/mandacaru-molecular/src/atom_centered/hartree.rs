//! The Hartree potential of a density on the molecular grid by partitioned multipoles
//! (the construction of Delley, J. Chem. Phys. 92, 508 (1990), and Havu et al., J. Comput. Phys.
//! 228, 8367 (2009)): the density is split by the cell functions, each part is expanded in real
//! harmonics about its atom, the radial Poisson equation of every `(l, m)` is solved on the atom's
//! radial nodes, and the potential at any point is the sum over atoms of the interpolated radial
//! functions times the harmonics. No point charge is in the density: the nuclei enter the one-body
//! operator exactly.
use super::{
    angular::{count, harmonics},
    grid::Grid,
    radial::Radial,
    screened::Screened,
};
use crate::invalid;
use mandacaru_math::{Real, Result};
use rayon::prelude::*;
use std::f64::consts::PI;

/// `v_lm` of the radial Poisson equation for the density component `rho_lm` (`rho` per unit
/// volume, on the nodes of `radial`): `4 pi / (2l + 1) [ r^{-l-1} int_0^r rho r'^{l+2} dr' +
/// r^l int_r^inf rho r'^{1-l} dr' ]`, the two integrals carried with their powers of `r` folded
/// into the recursion so that no `r^{-l-1}` is formed.
pub(super) fn radial_poisson<R: Real>(radial: &Radial, r: &[R], l: usize, rho: &[R], out: &mut [R]) {
    let n = r.len();
    let step = R::constant(radial.step / 24.);
    let drdt: Vec<R> = radial.drdt.iter().map(|&v| R::constant(v)).collect();
    // The four nodes of segment `i` and their weights.
    let nodes = |i: usize| -> ([usize; 4], [f64; 4]) {
        if i == 0 {
            ([0, 1, 2, 3], [9., 19., -5., 1.])
        } else if i == n - 2 {
            ([n - 4, n - 3, n - 2, n - 1], [1., -5., 19., 9.])
        } else {
            ([i - 1, i, i + 1, i + 2], [-1., 13., 13., -1.])
        }
    };
    let l1 = (l + 1) as i32;
    let li = l as i32;
    let mut inner = vec![R::ZERO; n];
    inner[0] = rho[0] * r[0] * r[0] / R::constant((l + 3) as f64);
    for i in 0..n - 1 {
        let (index, weight) = nodes(i);
        let mut segment = R::ZERO;
        for (&j, &w) in index.iter().zip(&weight) {
            segment += R::constant(w) * rho[j] * r[j] * drdt[j] * (r[j] / r[i + 1]).powi(l1);
        }
        inner[i + 1] = inner[i] * (r[i] / r[i + 1]).powi(l1) + step * segment;
    }
    let mut outer = vec![R::ZERO; n];
    for i in (0..n - 1).rev() {
        let (index, weight) = nodes(i);
        let mut segment = R::ZERO;
        for (&j, &w) in index.iter().zip(&weight) {
            segment += R::constant(w) * rho[j] * r[j] * drdt[j] * (r[i] / r[j]).powi(li);
        }
        outer[i] = outer[i + 1] * (r[i] / r[i + 1]).powi(li) + step * segment;
    }
    let factor = R::constant(4. * PI / (2 * l + 1) as f64);
    for k in 0..n {
        out[k] = factor * (inner[k] + outer[k]);
    }
}

/// Where a distance falls on an atom's radial nodes.
#[derive(Clone, Copy)]
pub(super) enum Place<R> {
    /// Below the first node: `v(r) = v_0 (r / r_0)^l`.
    Inside(R),
    /// Above the last node: `v(r) = v_n (r_n / r)^{l+1}`.
    Outside(R),
    /// Between nodes: the weights on nodes `first..first + 6` of the cubic Hermite interpolant of
    /// the interval, whose end slopes are the five-point Lagrange slopes at its end nodes. The
    /// interpolant and its slope are continuous across the nodes, so a point moving through a node
    /// does not kink the energy (a four-point window that shifts at each node does).
    Between(usize, [R; 6]),
}

/// The five-point Lagrange slope weights at node `t` of the stencil starting at node `start`.
fn stencil_slopes<R: Real>(r: &[R], start: usize, t: usize) -> [R; 5] {
    let mut out = [R::ZERO; 5];
    let x = r[t];
    for (j, o) in out.iter_mut().enumerate() {
        let node = start + j;
        if node == t {
            let mut sum = R::ZERO;
            for m in 0..5 {
                if start + m != t {
                    sum += R::ONE / (x - r[start + m]);
                }
            }
            *o = sum;
        } else {
            let (mut numerator, mut denominator) = (R::ONE, R::ONE);
            for m in 0..5 {
                let other = start + m;
                if other == node {
                    continue;
                }
                denominator *= r[node] - r[other];
                if other != t {
                    numerator *= x - r[other];
                }
            }
            *o = numerator / denominator;
        }
    }
    out
}

/// The window start, the weights and (when asked) the slope weights of the Hermite interpolant
/// of the interval holding `d`, over six consecutive nodes.
pub(super) fn hermite<R: Real>(r: &[R], i: usize, d: R, slopes: bool) -> (usize, [R; 6], [R; 6]) {
    let n = r.len();
    let lo = if i < 2 { 0 } else { (i - 2).min(n - 6) };
    let si = i.saturating_sub(2).min(n - 5);
    let s_next = (i + 1).saturating_sub(2).min(n - 5);
    let height = r[i + 1] - r[i];
    let x = (d - r[i]) / height;
    let (x2, x3) = (x * x, x * x * x);
    let two = R::constant(2.);
    let three = R::constant(3.);
    let h00 = two * x3 - three * x2 + R::ONE;
    let h10 = x3 - two * x2 + x;
    let h01 = three * x2 - two * x3;
    let h11 = x3 - x2;
    let left = stencil_slopes(r, si, i);
    let right = stencil_slopes(r, s_next, i + 1);
    let mut w = [R::ZERO; 6];
    w[i - lo] += h00;
    w[i + 1 - lo] += h01;
    for j in 0..5 {
        w[si - lo + j] += height * h10 * left[j];
        w[s_next - lo + j] += height * h11 * right[j];
    }
    let mut sw = [R::ZERO; 6];
    if slopes {
        let (g00, g10, g01, g11) = (
            R::constant(6.) * x2 - R::constant(6.) * x,
            three * x2 - R::constant(4.) * x + R::ONE,
            R::constant(6.) * x - R::constant(6.) * x2,
            three * x2 - two * x,
        );
        sw[i - lo] += g00 / height;
        sw[i + 1 - lo] += g01 / height;
        for j in 0..5 {
            sw[si - lo + j] += g10 * left[j];
            sw[s_next - lo + j] += g11 * right[j];
        }
    }
    (lo, w, sw)
}

pub(super) fn place<R: Real>(r: &[R], radii: &[f64], d: f64) -> Place<R> {
    let n = r.len();
    if d < radii[0] {
        return Place::Inside(R::constant(d / radii[0]));
    }
    if d > radii[n - 1] {
        return Place::Outside(R::constant(radii[n - 1] / d));
    }
    let k = radii
        .partition_point(|&v| v <= d)
        .saturating_sub(1)
        .min(n - 2);
    let (lo, w, _) = hermite(r, k, R::constant(d), false);
    Place::Between(lo, w)
}

/// The radial potentials of every atom for `nb` densities (`v[atom][(b * nlm + lm) * nr + k]`)
/// and the radial nodes. With `screened` the kernel is the Coulomb one minus the long-range
/// error-function one: the short-range `erfc(w r) / r`.
fn solve_radial<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    nb: usize,
    screened: Option<&Screened<R>>,
) -> (Vec<Vec<R>>, Vec<Vec<R>>) {
    let n = grid.len();
    let nlm = count(lmax);
    let sphere = &grid.sphere;
    let na = sphere.weight.len();
    let mut ylm = vec![R::ZERO; na * nlm];
    for a in 0..na {
        let u = sphere.direction[a].map(R::constant);
        harmonics(lmax, u, &mut ylm[a * nlm..(a + 1) * nlm]);
    }
    let weights: Vec<R> = sphere.weight.iter().map(|&w| R::constant(w)).collect();
    let mut radial_potential: Vec<Vec<R>> = vec![];
    let mut nodes: Vec<Vec<R>> = vec![];
    for (ia, atom) in grid.atoms.iter().enumerate() {
        let nr = atom.radial.len();
        let r: Vec<R> = atom.radial.r.iter().map(|&v| R::constant(v)).collect();
        let mut v = vec![R::ZERO; nb * nlm * nr];
        let mut component = vec![R::ZERO; nr];
        let mut solved = vec![R::ZERO; nr];
        for b in 0..nb {
            for lm in 0..nlm {
                let l = ((lm as f64).sqrt().floor()) as usize;
                for k in 0..nr {
                    let mut sum = R::ZERO;
                    let base = atom.first + k * na;
                    for a in 0..na {
                        sum += weights[a]
                            * grid.cell[base + a]
                            * rho[b * n + base + a]
                            * ylm[a * nlm + lm];
                    }
                    component[k] = sum;
                }
                radial_poisson(&atom.radial, &r, l, &component, &mut solved);
                if let Some(kernel) = screened {
                    let matrix = &kernel.matrices[ia][l];
                    for j in 0..nr {
                        let mut long = R::ZERO;
                        for i in 0..nr {
                            long += matrix[j * nr + i] * component[i];
                        }
                        solved[j] -= long;
                    }
                }
                v[(b * nlm + lm) * nr..(b * nlm + lm + 1) * nr].copy_from_slice(&solved);
            }
        }
        radial_potential.push(v);
        nodes.push(r);
    }
    (radial_potential, nodes)
}

/// The Hartree potential at the grid points of `nb` densities (`rho[b * n + g]`), written to
/// `out` in the same layout. `lmax` is the highest multipole.
pub fn potentials<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    nb: usize,
    out: &mut [R],
) -> Result<()> {
    potentials_with(grid, lmax, rho, nb, out, None)
}

/// [`potentials`] for the short-range interaction `erfc(w r) / r` when `screened` is given.
pub fn potentials_with<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    nb: usize,
    out: &mut [R],
    screened: Option<&Screened<R>>,
) -> Result<()> {
    let n = grid.len();
    if rho.len() != nb * n || out.len() != nb * n {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    let nlm = count(lmax);
    let (radial_potential, nodes) = solve_radial(grid, lmax, rho, nb, screened);
    let chunk = 128;
    let blocks: Vec<Vec<R>> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|block| {
            let start = block * chunk;
            let end = (start + chunk).min(n);
            let mut result = vec![R::ZERO; nb * (end - start)];
            let mut y = vec![R::ZERO; nlm];
            for g in start..end {
                let point = grid.points[g];
                for (ia, atom) in grid.atoms.iter().enumerate() {
                    let delta: [f64; 3] = std::array::from_fn(|k| point[k] - atom.center[k]);
                    let d =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let u = if d > 0. {
                        delta.map(|v| R::constant(v / d))
                    } else {
                        [R::ZERO, R::ZERO, R::ONE]
                    };
                    harmonics(lmax, u, &mut y);
                    let nr = atom.radial.len();
                    let site = place(&nodes[ia], &atom.radial.r, d);
                    let v = &radial_potential[ia];
                    for b in 0..nb {
                        let mut total = R::ZERO;
                        for lm in 0..nlm {
                            let l = ((lm as f64).sqrt().floor()) as usize;
                            let row = &v[(b * nlm + lm) * nr..(b * nlm + lm + 1) * nr];
                            let value = match site {
                                Place::Inside(ratio) => row[0] * ratio.powi(l as i32),
                                Place::Outside(ratio) => row[nr - 1] * ratio.powi(l as i32 + 1),
                                Place::Between(first, c) => {
                                    let mut sum = R::ZERO;
                                    for j in 0..6 {
                                        sum += c[j] * row[first + j];
                                    }
                                    sum
                                }
                            };
                            total += y[lm] * value;
                        }
                        result[b * (end - start) + (g - start)] += total;
                    }
                }
            }
            result
        })
        .collect();
    for (block, result) in blocks.iter().enumerate() {
        let start = block * chunk;
        let len = (start + chunk).min(n) - start;
        for b in 0..nb {
            out[b * n + start..b * n + start + len]
                .copy_from_slice(&result[b * len..(b + 1) * len]);
        }
    }
    Ok(())
}

/// The gradient, at every grid point, of the potential of each atom's share of `rho`
/// (`out[atom][g]`): the multipole field the Hartree potential adds up.
pub fn atom_gradients<R: Real>(grid: &Grid<R>, lmax: usize, rho: &[R]) -> Result<Vec<Vec<[R; 3]>>> {
    atom_gradients_with(grid, lmax, rho, None)
}

/// [`atom_gradients`] for the short-range interaction `erfc(w r) / r` when `screened` is given.
pub fn atom_gradients_with<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    screened: Option<&Screened<R>>,
) -> Result<Vec<Vec<[R; 3]>>> {
    let n = grid.len();
    if rho.len() != n {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    let nlm = count(lmax);
    let (radial_potential, nodes) = solve_radial(grid, lmax, rho, 1, screened);
    let mut out = vec![];
    for (ia, atom) in grid.atoms.iter().enumerate() {
        let nr = atom.radial.len();
        let v = &radial_potential[ia];
        let field: Vec<[R; 3]> = (0..n)
            .into_par_iter()
            .map_init(
                || {
                    (
                        vec![R::ZERO; nlm],
                        [vec![R::ZERO; nlm], vec![R::ZERO; nlm], vec![R::ZERO; nlm]],
                    )
                },
                |(y, dy), g| {
                    let delta: [f64; 3] =
                        std::array::from_fn(|k| grid.points[g][k] - atom.center[k]);
                    let d =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let u = delta.map(|c| R::constant(c / d.max(1e-300)));
                    crate::atom_centered::angular::harmonics_with_gradient(lmax, u, y, dy);
                    let site = place(&nodes[ia], &atom.radial.r, d);
                    let dd = R::constant(d.max(1e-300));
                    let mut total = [R::ZERO; 3];
                    for lm in 0..nlm {
                        let l = ((lm as f64).sqrt().floor()) as usize;
                        let row = &v[lm * nr..(lm + 1) * nr];
                        let (value, slope) = match site {
                            Place::Inside(ratio) => {
                                let f = row[0] * ratio.powi(l as i32);
                                (
                                    f,
                                    if l == 0 {
                                        R::ZERO
                                    } else {
                                        f * R::constant(l as f64) / dd
                                    },
                                )
                            }
                            Place::Outside(ratio) => {
                                let f = row[nr - 1] * ratio.powi(l as i32 + 1);
                                (f, -(f * R::constant((l + 1) as f64)) / dd)
                            }
                            Place::Between(first, c) => {
                                let interval = atom
                                    .radial
                                    .r
                                    .partition_point(|&v| v <= d)
                                    .saturating_sub(1)
                                    .min(nr - 2);
                                let (_, _, s) = hermite(&nodes[ia], interval, dd, true);
                                let (mut value, mut slope) = (R::ZERO, R::ZERO);
                                for j in 0..6 {
                                    value += c[j] * row[first + j];
                                    slope += s[j] * row[first + j];
                                }
                                (value, slope)
                            }
                        };
                        for k in 0..3 {
                            total[k] += slope * y[lm] * u[k] + value / dd * dy[k][lm];
                        }
                    }
                    total
                },
            )
            .collect();
        out.push(field);
    }
    Ok(out)
}

/// The adjoint of the multipole Hartree map: `u = W^{-1} S^T R^T E^T (W rho)`, with `S` the moments
/// of the partitioned density, `R` the radial Poisson solves and `E` the evaluation at the points.
/// `1/2 (v + u)` is the potential whose matrix is the exact derivative of the discrete Hartree
/// energy `1/2 sum_p w_p rho_p v_p` (the map `v = E R S rho` is not symmetric: the points
/// interpolate between radial nodes, the moments are taken at the nodes).
pub fn adjoint_potential<R: Real>(grid: &Grid<R>, lmax: usize, rho: &[R]) -> Result<Vec<R>> {
    adjoint_potential_with(grid, lmax, rho, None)
}

/// [`adjoint_potential`] of the short-range interaction `erfc(w r) / r` when `screened` is given.
pub fn adjoint_potential_with<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    screened: Option<&Screened<R>>,
) -> Result<Vec<R>> {
    let n = grid.len();
    if rho.len() != n {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    let nlm = count(lmax);
    let sphere = &grid.sphere;
    let na = sphere.weight.len();
    let mut ylm = vec![R::ZERO; na * nlm];
    for a in 0..na {
        harmonics(
            lmax,
            sphere.direction[a].map(R::constant),
            &mut ylm[a * nlm..(a + 1) * nlm],
        );
    }
    let mut out = vec![R::ZERO; n];
    for (ia, atom) in grid.atoms.iter().enumerate() {
        let nr = atom.radial.len();
        let r: Vec<R> = atom.radial.r.iter().map(|&v| R::constant(v)).collect();
        // E^T (W rho): the weighted density spread over the nodes of this atom.
        let spread: Vec<Vec<R>> = (0..n.div_ceil(2048))
            .into_par_iter()
            .map(|block| {
                let mut t = vec![R::ZERO; nlm * nr];
                let mut y = vec![R::ZERO; nlm];
                for g in block * 2048..((block + 1) * 2048).min(n) {
                    let g_weight = grid.weight[g] * rho[g];
                    if g_weight == R::ZERO {
                        continue;
                    }
                    let delta: [f64; 3] =
                        std::array::from_fn(|k| grid.points[g][k] - atom.center[k]);
                    let d =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let u = if d > 0. {
                        delta.map(|v| R::constant(v / d))
                    } else {
                        [R::ZERO, R::ZERO, R::ONE]
                    };
                    harmonics(lmax, u, &mut y);
                    match place(&r, &atom.radial.r, d) {
                        Place::Inside(ratio) => {
                            for lm in 0..nlm {
                                let l = ((lm as f64).sqrt().floor()) as i32;
                                t[lm * nr] += g_weight * y[lm] * ratio.powi(l);
                            }
                        }
                        Place::Outside(ratio) => {
                            for lm in 0..nlm {
                                let l = ((lm as f64).sqrt().floor()) as i32;
                                t[lm * nr + nr - 1] += g_weight * y[lm] * ratio.powi(l + 1);
                            }
                        }
                        Place::Between(first, c) => {
                            for lm in 0..nlm {
                                for j in 0..6 {
                                    t[lm * nr + first + j] += g_weight * y[lm] * c[j];
                                }
                            }
                        }
                    }
                }
                t
            })
            .collect();
        let mut t = vec![R::ZERO; nlm * nr];
        for part in &spread {
            for (a, b) in t.iter_mut().zip(part) {
                *a += *b;
            }
        }
        // R^T: the transpose of each degree's radial solve, by its unit responses.
        let mut transposed = vec![R::ZERO; nlm * nr];
        let mut unit = vec![R::ZERO; nr];
        let mut solved = vec![R::ZERO; nr];
        for l in 0..=lmax {
            for k in 0..nr {
                unit[k] = R::ONE;
                radial_poisson(&atom.radial, &r, l, &unit, &mut solved);
                if let Some(kernel) = screened {
                    let matrix = &kernel.matrices[ia][l];
                    for j in 0..nr {
                        solved[j] -= matrix[j * nr + k];
                    }
                }
                unit[k] = R::ZERO;
                for m in 0..2 * l + 1 {
                    let lm = l * l + m;
                    let mut sum = R::ZERO;
                    for j in 0..nr {
                        sum += solved[j] * t[lm * nr + j];
                    }
                    transposed[lm * nr + k] = sum;
                }
            }
        }
        // S^T and the division by the weight.
        for k in 0..nr {
            for a in 0..na {
                let mut sum = R::ZERO;
                for lm in 0..nlm {
                    sum += ylm[a * nlm + lm] * transposed[lm * nr + k];
                }
                out[atom.first + k * na + a] = sum / R::constant(atom.radial.weight[k]);
            }
        }
    }
    Ok(out)
}
