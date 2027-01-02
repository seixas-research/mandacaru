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
use mandacaru_math::{Real, Result, SpillBuffer};
use rayon::prelude::*;
use std::f64::consts::PI;

/// `v_lm` of the radial Poisson equation for the density component `rho_lm` (`rho` per unit
/// volume, on the nodes of `radial`): `4 pi / (2l + 1) [ r^{-l-1} int_0^r rho r'^{l+2} dr' +
/// r^l int_r^inf rho r'^{1-l} dr' ]`, the two integrals carried with their powers of `r` folded
/// into the recursion so that no `r^{-l-1}` is formed.
pub(super) fn radial_poisson<R: Real>(
    radial: &Radial,
    r: &[R],
    l: usize,
    rho: &[R],
    out: &mut [R],
) {
    let drdt: Vec<R> = radial.drdt.iter().map(|&v| R::constant(v)).collect();
    let step = R::constant(radial.step / 24.);
    radial_poisson_in((step, &drdt), r, l, rho, out);
}

/// [`radial_poisson`] of a rule already in `R`: `step` is the rule's step over 24.
pub(super) fn radial_poisson_in<R: Real>(
    (step, drdt): (R, &[R]),
    r: &[R],
    l: usize,
    rho: &[R],
    out: &mut [R],
) {
    let n = r.len();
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
    hermite_with(r, i, d, slopes, &end_slopes(r, i))
}

/// The five-point slope weights at the two end nodes of the interval `i`.
fn end_slopes<R: Real>(r: &[R], i: usize) -> [[R; 5]; 2] {
    let n = r.len();
    let si = i.saturating_sub(2).min(n - 5);
    let s_next = (i + 1).saturating_sub(2).min(n - 5);
    [stencil_slopes(r, si, i), stencil_slopes(r, s_next, i + 1)]
}

/// The radial nodes of one atom with the end slopes of every interval, which depend on the nodes
/// alone: a map asks for them at every point of every atom.
pub(super) struct Nodes<R> {
    pub r: Vec<R>,
    ends: Vec<[[R; 5]; 2]>,
}

impl<R: Real> Nodes<R> {
    pub(super) fn new(radial: &Radial) -> Self {
        let r: Vec<R> = radial.r.iter().map(|&v| R::constant(v)).collect();
        let ends = (0..r.len() - 1).map(|i| end_slopes(&r, i)).collect();
        Self { r, ends }
    }

    pub(super) fn from_radii(r: Vec<R>) -> Self {
        let ends = (0..r.len() - 1).map(|i| end_slopes(&r, i)).collect();
        Self { r, ends }
    }

    /// [`place`] on these nodes.
    pub(super) fn place(&self, radii: &[f64], d: f64) -> Place<R> {
        match self.locate(radii, d) {
            Ok(k) => {
                let (lo, w, _) = hermite_with(&self.r, k, R::constant(d), false, &self.ends[k]);
                Place::Between(lo, w)
            }
            Err(outside) => outside,
        }
    }

    /// The interval of `d`, or its place below or above the nodes.
    fn locate(&self, radii: &[f64], d: f64) -> std::result::Result<usize, Place<R>> {
        let n = self.r.len();
        if d < radii[0] {
            return Err(Place::Inside(R::constant(d / radii[0])));
        }
        if d > radii[n - 1] {
            return Err(Place::Outside(R::constant(radii[n - 1] / d)));
        }
        Ok(radii
            .partition_point(|&v| v <= d)
            .saturating_sub(1)
            .min(n - 2))
    }

    /// The place and, between nodes, the slope weights of the interpolant there.
    pub(super) fn place_with_slopes(&self, radii: &[f64], d: f64) -> (Place<R>, [R; 6]) {
        match self.locate(radii, d) {
            Ok(k) => {
                let (lo, w, s) = hermite_with(&self.r, k, R::constant(d), true, &self.ends[k]);
                (Place::Between(lo, w), s)
            }
            Err(outside) => (outside, [R::ZERO; 6]),
        }
    }
}

fn hermite_with<R: Real>(
    r: &[R],
    i: usize,
    d: R,
    slopes: bool,
    [left, right]: &[[R; 5]; 2],
) -> (usize, [R; 6], [R; 6]) {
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

/// [`place`] with the distance and the node radii in `R` itself (a float32 run keeps its image
/// geometry in float32); for `f64` it is the same arithmetic as [`place`].
pub(super) fn place_in<R: Real>(r: &[R], d: R) -> Place<R> {
    let n = r.len();
    if d < r[0] {
        return Place::Inside(d / r[0]);
    }
    if d > r[n - 1] {
        return Place::Outside(r[n - 1] / d);
    }
    let k = r.partition_point(|&v| v <= d).saturating_sub(1).min(n - 2);
    let (lo, w, _) = hermite(r, k, d, false);
    Place::Between(lo, w)
}

/// `v[(b * nlm + lm) * nr + k]` with the harmonics innermost, `out[(b * nr + k) * nlm + lm]`:
/// the layout in which the values of all the harmonics at one point are read together.
fn by_node<R: Real>(v: &[R], nb: usize, nlm: usize, nr: usize) -> Vec<R> {
    let mut out = vec![R::ZERO; v.len()];
    for b in 0..nb {
        for lm in 0..nlm {
            for k in 0..nr {
                out[(b * nr + k) * nlm + lm] = v[(b * nlm + lm) * nr + k];
            }
        }
    }
    out
}

/// The value of every radial function `lm` at `site`, `rows` in the layout of [`by_node`] for one
/// density of `stride` harmonics; `out` holds the first `out.len()` of them.
fn values_at<R: Real>(rows: &[R], stride: usize, site: &Place<R>, out: &mut [R]) {
    let nlm = out.len();
    let nr = rows.len() / stride;
    match *site {
        Place::Inside(ratio) | Place::Outside(ratio) => {
            let outside = matches!(site, Place::Outside(_));
            let node = if outside { nr - 1 } else { 0 };
            let row = &rows[node * stride..node * stride + nlm];
            powers(row, ratio, i32::from(outside), out);
        }
        Place::Between(first, c) => {
            out.fill(R::ZERO);
            for (j, &w) in c.iter().enumerate() {
                let row = &rows[(first + j) * stride..(first + j) * stride + nlm];
                for (o, &v) in out.iter_mut().zip(row) {
                    *o += w * v;
                }
            }
        }
    }
}

/// `out_lm = row_lm ratio^{l + shift}`, one power per degree.
fn powers<R: Real>(row: &[R], ratio: R, shift: i32, out: &mut [R]) {
    let mut lm = 0;
    for l in 0.. {
        if lm >= out.len() {
            break;
        }
        let power = ratio.powi(l + shift);
        for _ in 0..2 * l + 1 {
            out[lm] = row[lm] * power;
            lm += 1;
        }
    }
}

/// `sum_lm y_lm v_lm(site)`, in the order of `lm`.
fn contract<R: Real>(y: &[R], value: &[R]) -> R {
    let mut total = R::ZERO;
    for (&y, &v) in y.iter().zip(value) {
        total += y * v;
    }
    total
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
) -> Vec<Vec<R>> {
    let n = grid.len();
    let nlm = count(lmax);
    let sphere = &grid.sphere;
    let na = sphere.weight.len();
    let owned_ylm;
    let ylm: &[R] = match grid.sphere_ylm(lmax) {
        Some(cached) => cached,
        None => {
            let mut tmp = vec![R::ZERO; na * nlm];
            for a in 0..na {
                let u = sphere.direction[a].map(R::constant);
                harmonics(lmax, u, &mut tmp[a * nlm..(a + 1) * nlm]);
            }
            owned_ylm = tmp;
            &owned_ylm
        }
    };
    let weights: Vec<R> = sphere.weight.iter().map(|&w| R::constant(w)).collect();
    grid.atoms
        .par_iter()
        .enumerate()
        .map(|(ia, atom)| {
            let nr = atom.radial.len();
            let r = &grid.nodes[ia].r;
            let mut v = vec![R::ZERO; nb * nlm * nr];
            let mut component = vec![R::ZERO; nr];
            let mut solved = vec![R::ZERO; nr];
            for b in 0..nb {
                for lm in 0..nlm {
                    let l = lm.isqrt();
                    for k in 0..nr {
                        let mut sum = R::ZERO;
                        let sh = atom.shells[k].clone();
                        if !sh.is_empty()
                            && l <= sphere.degree_of_dir(grid.direction[sh.start] as usize)
                        {
                            for p in sh {
                                let d = grid.direction[p] as usize;
                                sum +=
                                    weights[d] * grid.cell[p] * rho[b * n + p] * ylm[d * nlm + lm];
                            }
                        }
                        component[k] = sum;
                    }
                    radial_poisson(&atom.radial, r, l, &component, &mut solved);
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
            by_node(&v, nb, nlm, nr)
        })
        .collect()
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
/// Exact asymptotic exterior multipole table for an atom's radial potentials: beyond
/// `r_asymp` (node `k_asymp`), `v_{lm}(r) = v_{lm}(r_k) * (r_k / r)^{l+1}` to `< 1e-13`, so
/// both potential and field evaluations skip cubic-spline interpolation and truncate spherical
/// harmonics dynamically at `l_eff(d)`.
struct AsympTable {
    radius: Vec<Option<(f64, usize)>>,
    bound: Vec<Vec<f64>>,
}

fn build_asymp_table<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    potential: &[Vec<R>],
    nb: usize,
    screened: Option<&Screened<R>>,
) -> AsympTable {
    let nlm = count(lmax);
    let mut radius = Vec::with_capacity(grid.atoms.len());
    let mut bound = Vec::with_capacity(grid.atoms.len());
    for (ia, atom) in grid.atoms.iter().enumerate() {
        let nr = atom.radial.len();
        let radii = &atom.radial.r;
        let r_last = radii[nr - 1];
        let mut l_bound = vec![0.0_f64; lmax + 1];
        if screened.is_none() && nr > 4 {
            let rows = nlm * nr;
            let mut k_asymp = 1usize;
            for b in 0..nb {
                let v = &potential[ia][b * rows..(b + 1) * rows];
                let last_row = &v[(nr - 1) * nlm..nr * nlm];
                for lm in 0..nlm {
                    let l = lm.isqrt();
                    let v_last = last_row[lm].report();
                    let mut k_first = nr - 1;
                    while k_first > k_asymp {
                        let rk = radii[k_first - 1];
                        let v_exact = v_last * (r_last / rk).powi(l as i32 + 1);
                        let v_num = v[(k_first - 1) * nlm + lm].report();
                        if !v_exact.is_finite()
                            || (v_num - v_exact).abs() > 1e-13 * v_num.abs().max(1e-15)
                        {
                            break;
                        }
                        k_first -= 1;
                    }
                    if k_first > k_asymp {
                        k_asymp = k_first;
                    }
                }
            }
            let k_safe = (k_asymp + 1).min(nr - 1);
            let r_safe = radii[k_safe];
            for b in 0..nb {
                let v = &potential[ia][b * rows..(b + 1) * rows];
                let row = &v[k_safe * nlm..(k_safe + 1) * nlm];
                for lm in 0..nlm {
                    let l = lm.isqrt();
                    l_bound[l] = l_bound[l].max(row[lm].report().abs());
                }
            }
            radius.push(Some((r_safe, k_safe)));
        } else {
            radius.push(None);
        }
        bound.push(l_bound);
    }
    AsympTable { radius, bound }
}

/// Evaluate atom `ia`'s contribution to `nb` potentials at grid point `g`, using exact exterior
/// multipole decay with dynamic `l_eff(d)` when `d >= r_asymp` (skipping splines and high-`l`
/// harmonics to `< 1e-13` error).
#[inline]
#[allow(clippy::too_many_arguments)]
fn add_atom_potentials<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    nlm: usize,
    ia: usize,
    g: usize,
    idx: usize,
    nb: usize,
    blen: usize,
    local_i: usize,
    radial_v: &[R],
    map: Option<&PointMap<R>>,
    asymp: &AsympTable,
    harmonic: &mut [R],
    value: &mut [R],
    result: &mut [R],
) {
    let atom = &grid.atoms[ia];
    let nr = atom.radial.len();
    let rows = nr * nlm;
    if map.is_none() {
        if let Some((r_asymp, k_asymp)) = asymp.radius[ia] {
            let delta: [f64; 3] = std::array::from_fn(|k| grid.points[g][k] - atom.center[k]);
            let d2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
            if d2 >= r_asymp * r_asymp {
                let d = d2.sqrt();
                let u = delta.map(|c| R::constant(c / d));
                let ratio_f64 = atom.radial.r[k_asymp] / d;
                let bounds = &asymp.bound[ia];
                let mut l_eff = 0usize;
                let mut r_pow = ratio_f64;
                for (l, &vl) in bounds.iter().enumerate() {
                    if vl * r_pow > 1e-14 {
                        l_eff = l;
                    }
                    r_pow *= ratio_f64;
                }
                harmonics(l_eff, u, harmonic);
                let ratio = R::constant(ratio_f64);
                let mut pows = [R::ONE; 20];
                let mut cur = ratio;
                for p in pows.iter_mut().take(l_eff + 1) {
                    *p = cur;
                    cur *= ratio;
                }
                let base_row = k_asymp * nlm;
                for b in 0..nb {
                    let v = &radial_v[b * rows + base_row..b * rows + base_row + nlm];
                    let mut sum = R::ZERO;
                    for l in 0..=l_eff {
                        let p_l = pows[l];
                        let mut shell_sum = R::ZERO;
                        for lm in (l * l)..((l + 1) * (l + 1)) {
                            shell_sum += harmonic[lm] * v[lm];
                        }
                        sum += p_l * shell_sum;
                    }
                    result[b * blen + local_i] += sum;
                }
                return;
            }
        }
    }
    let (site, y) = match map {
        Some(map) => (map.site(ia, idx), map.harmonics(ia, idx, harmonic)),
        None => {
            let (site, _) = locate(grid, ia, g, lmax, &grid.nodes[ia], harmonic);
            (site, &*harmonic)
        }
    };
    for b in 0..nb {
        values_at(&radial_v[b * rows..(b + 1) * rows], nlm, &site, value);
        result[b * blen + local_i] += contract(y, value);
    }
}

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
    let radial_potential = solve_radial(grid, lmax, rho, nb, screened);
    let map = point_map(grid, lmax);
    let asymp = build_asymp_table(grid, lmax, &radial_potential, nb, screened);
    let chunk = 128;
    let blocks: Vec<Vec<R>> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|block| {
            let start = block * chunk;
            let end = (start + chunk).min(n);
            let blen = end - start;
            let mut result = vec![R::ZERO; nb * blen];
            let mut harmonic = vec![R::ZERO; nlm];
            let mut value = vec![R::ZERO; nlm];
            for g in start..end {
                for ia in 0..grid.atoms.len() {
                    add_atom_potentials(
                        grid,
                        lmax,
                        nlm,
                        ia,
                        g,
                        g,
                        nb,
                        blen,
                        g - start,
                        &radial_potential[ia],
                        map,
                        &asymp,
                        &mut harmonic,
                        &mut value,
                        &mut result,
                    );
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
    atom_gradients_at(grid, lmax, rho, None, screened)
}

/// The radial potential of every atom's share of a density, held for the evaluation of its
/// gradient at grid points: a force pass reads it batch by batch and holds no field of every atom
/// on every point. For unscreened Coulomb potentials beyond an atom's asymptotic multipole radius
/// `r_asymp`, exact `Q_{lm} / d^{l+1}` decay with dynamic `l_eff(d)` truncation avoids both
/// cubic-spline lookups and high-`l` spherical harmonics (error < 1e-12 Ha/Bohr).
pub(super) struct AtomFields<R> {
    potential: Vec<Vec<R>>,
    /// Per atom: `(r_asymp, k_asymp)` beyond which `v_{lm}(r) * r^{l+1}` is constant to < 1e-13
    /// (zero for screened kernels where asymptotic power-law decay does not apply).
    asymp_radius: Vec<Option<(f64, usize)>>,
    /// Per atom and `l`: `max_{b, m} |v_{lm}(r_last) * r_last^{l+1}|` for dynamic `l_eff(d)`.
    asymp_bound: Vec<Vec<f64>>,
    lmax: usize,
}

/// The scratch of [`AtomFields::gradient`].
pub(super) struct FieldScratch<R> {
    y: Vec<R>,
    dy: [Vec<R>; 3],
    value: Vec<R>,
    slope: Vec<R>,
}

impl<R: Real> AtomFields<R> {
    pub(super) fn new(
        grid: &Grid<R>,
        lmax: usize,
        rho: &[R],
        screened: Option<&Screened<R>>,
    ) -> Result<Self> {
        Self::batch(grid, lmax, rho, 1, screened)
    }

    /// Builds [`AtomFields`] and simultaneously evaluates the Hartree potential `v_h` of `rho`
    /// from the same single `solve_radial` call (used by analytic forces to avoid solving the
    /// radial Poisson equations twice).
    /// Builds [`AtomFields`] and simultaneously evaluates the Hartree potential `v_h` of `rho`
    /// from the same single `solve_radial` call, evaluating `v_h` only at `subset` when provided
    /// (writing zeros elsewhere, since wedge force sweeps only read `subset`).
    pub(super) fn new_with_potential_at(
        grid: &Grid<R>,
        lmax: usize,
        rho: &[R],
        subset: Option<&[usize]>,
        screened: Option<&Screened<R>>,
    ) -> Result<(Self, Vec<R>)> {
        let n = grid.len();
        if rho.len() != n {
            return Err(invalid("a Hartree solve needs one density value per point"));
        }
        let radial_potential = solve_radial(grid, lmax, rho, 1, screened);
        let nlm = count(lmax);
        let asymp = build_asymp_table(grid, lmax, &radial_potential, 1, screened);
        let map = match subset {
            Some(pts) => wedge_point_map(grid, lmax, pts),
            None => point_map(grid, lmax),
        };
        let np = subset.map_or(n, <[usize]>::len);
        let chunk = 128;
        let blocks: Vec<Vec<R>> = (0..np.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let start = block * chunk;
                let end = (start + chunk).min(np);
                let blen = end - start;
                let mut result = vec![R::ZERO; blen];
                let mut harmonic = vec![R::ZERO; nlm];
                let mut value = vec![R::ZERO; nlm];
                for local_i in 0..blen {
                    let idx = start + local_i;
                    let g = subset.map_or(idx, |pts| pts[idx]);
                    for ia in 0..grid.atoms.len() {
                        add_atom_potentials(
                            grid,
                            lmax,
                            nlm,
                            ia,
                            g,
                            idx,
                            1,
                            blen,
                            local_i,
                            &radial_potential[ia],
                            map,
                            &asymp,
                            &mut harmonic,
                            &mut value,
                            &mut result,
                        );
                    }
                }
                result
            })
            .collect();
        let mut pot = vec![R::ZERO; n];
        match subset {
            None => {
                for (block, result) in blocks.iter().enumerate() {
                    let start = block * chunk;
                    let len = (start + chunk).min(n) - start;
                    pot[start..start + len].copy_from_slice(&result[..len]);
                }
            }
            Some(pts) => {
                for (block, result) in blocks.iter().enumerate() {
                    let start = block * chunk;
                    for (local_i, &v) in result.iter().enumerate() {
                        pot[pts[start + local_i]] = v;
                    }
                }
            }
        }
        let fields = Self {
            potential: radial_potential,
            asymp_radius: asymp.radius,
            asymp_bound: asymp.bound,
            lmax,
        };
        Ok((fields, pot))
    }

    /// The radial potentials of the `nb` densities `rho[b * n + g]`.
    fn batch(
        grid: &Grid<R>,
        lmax: usize,
        rho: &[R],
        nb: usize,
        screened: Option<&Screened<R>>,
    ) -> Result<Self> {
        if rho.len() != nb * grid.len() {
            return Err(invalid("a Hartree solve needs one density value per point"));
        }
        let potential = solve_radial(grid, lmax, rho, nb, screened);
        Ok(Self::from_radial(grid, lmax, potential, nb, screened))
    }

    fn from_radial(
        grid: &Grid<R>,
        lmax: usize,
        potential: Vec<Vec<R>>,
        nb: usize,
        screened: Option<&Screened<R>>,
    ) -> Self {
        let asymp = build_asymp_table(grid, lmax, &potential, nb, screened);
        Self {
            potential,
            asymp_radius: asymp.radius,
            asymp_bound: asymp.bound,
            lmax,
        }
    }

    pub(super) fn scratch(&self) -> FieldScratch<R> {
        let zero = vec![R::ZERO; count(self.lmax)];
        FieldScratch {
            y: zero.clone(),
            dy: [zero.clone(), zero.clone(), zero.clone()],
            value: zero.clone(),
            slope: zero,
        }
    }

    /// The gradient of the potential of atom `ia`'s share of the first density at the grid point
    /// `g`.
    pub(super) fn gradient(
        &self,
        grid: &Grid<R>,
        ia: usize,
        g: usize,
        scratch: &mut FieldScratch<R>,
    ) -> [R; 3] {
        let mut total = [[R::ZERO; 3]];
        self.gradients(grid, ia, g, scratch, &mut total);
        total[0]
    }

    /// The gradients of the potentials of atom `ia`'s share of the first `out.len()` densities at
    /// the grid point `g`: one placement and one set of harmonics for all of them.
    fn gradients(
        &self,
        grid: &Grid<R>,
        ia: usize,
        g: usize,
        scratch: &mut FieldScratch<R>,
        out: &mut [[R; 3]],
    ) {
        let FieldScratch {
            y,
            dy,
            value,
            slope,
        } = scratch;
        let atom = &grid.atoms[ia];
        let delta: [f64; 3] = std::array::from_fn(|k| grid.points[g][k] - atom.center[k]);
        let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        let d_safe = d.max(1e-300);
        let u = delta.map(|c| R::constant(c / d_safe));
        let dd = R::constant(d_safe);
        let nlm = value.len();
        let nr = atom.radial.len();
        let rows = nlm * nr;
        if let Some((r_asymp, k_asymp)) = self.asymp_radius[ia] {
            if d >= r_asymp {
                // Exact exterior multipole power law `v_{lm}(d) = v_{lm}(r_k) * (r_k / d)^{l+1}`
                // truncated dynamically at `l_eff` where `(l+1) * |Q_l| / d^{l+2} < 1e-13`.
                let ratio_f64 = atom.radial.r[k_asymp] / d_safe;
                let bounds = &self.asymp_bound[ia];
                let mut l_eff = 0usize;
                let mut r_pow = ratio_f64;
                for (l, &vl) in bounds.iter().enumerate() {
                    if (l + 1) as f64 * vl * r_pow > 1e-13 * d_safe {
                        l_eff = l;
                    }
                    r_pow *= ratio_f64;
                }
                let nlm_eff = count(l_eff);
                crate::atom_centered::angular::harmonics_with_gradient(l_eff, u, y, dy);
                let ratio = R::constant(ratio_f64);
                let mut pows = [R::ONE; 20];
                let mut cur = ratio;
                for p in pows.iter_mut().take(l_eff + 1) {
                    *p = cur;
                    cur *= ratio;
                }
                let base_row = k_asymp * nlm;
                for (total_out, v) in out.iter_mut().zip(self.potential[ia].chunks_exact(rows)) {
                    let mut total = [R::ZERO; 3];
                    for l in 0..=l_eff {
                        let p_l = pows[l];
                        let neg_lp1_over_d = -R::constant((l + 1) as f64) / dd;
                        let start = l * l;
                        let end = (l + 1) * (l + 1);
                        for lm in start..end {
                            let val = v[base_row + lm] * p_l;
                            let slp = val * neg_lp1_over_d;
                            let val_over_d = val / dd;
                            for k in 0..3 {
                                total[k] += slp * y[lm] * u[k] + val_over_d * dy[k][lm];
                            }
                        }
                    }
                    *total_out = total;
                }
                let _ = nlm_eff;
                return;
            }
        }
        let (site, weights) = grid.nodes[ia].place_with_slopes(&atom.radial.r, d);
        crate::atom_centered::angular::harmonics_with_gradient(self.lmax, u, y, dy);
        for (total_out, v) in out.iter_mut().zip(self.potential[ia].chunks_exact(rows)) {
            values_at(v, nlm, &site, value);
            match site {
                Place::Between(first, _) => {
                    values_at(v, nlm, &Place::Between(first, weights), slope)
                }
                Place::Inside(_) => {
                    for lm in 0..nlm {
                        let l = lm.isqrt();
                        slope[lm] = if l == 0 {
                            R::ZERO
                        } else {
                            value[lm] * R::constant(l as f64) / dd
                        };
                    }
                }
                Place::Outside(_) => {
                    for lm in 0..nlm {
                        let l = lm.isqrt();
                        slope[lm] = -(value[lm] * R::constant((l + 1) as f64)) / dd;
                    }
                }
            }
            let mut total = [R::ZERO; 3];
            for lm in 0..nlm {
                for k in 0..3 {
                    total[k] += slope[lm] * y[lm] * u[k] + value[lm] / dd * dy[k][lm];
                }
            }
            *total_out = total;
        }
    }
}

/// [`atom_gradients_with`] at the grid points `subset` only (`out[atom][i]` at `subset[i]`), the
/// whole grid when `None`: the same arithmetic at each point.
pub fn atom_gradients_at<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    subset: Option<&[usize]>,
    screened: Option<&Screened<R>>,
) -> Result<Vec<Vec<[R; 3]>>> {
    if rho.len() != grid.len() {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    let mut out = atom_gradients_batch(grid, lmax, rho, 1, subset, screened)?;
    Ok(out.remove(0))
}

/// [`atom_gradients_at`] of `nb` densities (`rho[b * n + g]`), `out[b][atom][i]`: the placement
/// and the harmonics of a point against an atom are formed once for all of them.
pub(super) fn atom_gradients_batch<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    nb: usize,
    subset: Option<&[usize]>,
    screened: Option<&Screened<R>>,
) -> Result<Vec<Vec<Vec<[R; 3]>>>> {
    let count_points = subset.map_or(grid.len(), <[usize]>::len);
    let fields = AtomFields::batch(grid, lmax, rho, nb, screened)?;
    let mut out: Vec<Vec<Vec<[R; 3]>>> = (0..nb).map(|_| Vec::new()).collect();
    for ia in 0..grid.atoms.len() {
        let mut flat = vec![[R::ZERO; 3]; count_points * nb];
        flat.par_chunks_mut(nb).enumerate().for_each_init(
            || fields.scratch(),
            |scratch, (i, row)| {
                let g = subset.map_or(i, |s| s[i]);
                fields.gradients(grid, ia, g, scratch, row);
            },
        );
        for (b, per_atom) in out.iter_mut().enumerate() {
            per_atom.push(flat.iter().skip(b).step_by(nb).copied().collect());
        }
    }
    Ok(out)
}

/// The Hartree potential of `rho` at the grid points `subset` only (the values of
/// [`potentials`] at those points, with the same arithmetic): the wedge of a point group needs it
/// at one point of each orbit.
pub fn potentials_at<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    subset: &[usize],
) -> Result<Vec<R>> {
    let n = grid.len();
    if rho.len() != n {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    let nlm = count(lmax);
    let radial_potential = solve_radial(grid, lmax, rho, 1, None);
    let map = wedge_point_map(grid, lmax, subset);
    let chunk = 128;
    let values: Vec<R> = (0..subset.len().div_ceil(chunk))
        .into_par_iter()
        .flat_map_iter(|block| {
            let start = block * chunk;
            let end = (start + chunk).min(subset.len());
            let mut y_buf = vec![R::ZERO; nlm];
            let mut value = vec![R::ZERO; nlm];
            let mut out = Vec::with_capacity(end - start);
            for (idx, &g) in (start..end).zip(&subset[start..end]) {
                let mut total = R::ZERO;
                for ia in 0..grid.atoms.len() {
                    let (site, y) = match map {
                        Some(map) => (map.site(ia, idx), map.harmonics(ia, idx, &mut y_buf)),
                        None => {
                            let (site, _) = locate(grid, ia, g, lmax, &grid.nodes[ia], &mut y_buf);
                            (site, y_buf.as_slice())
                        }
                    };
                    values_at(&radial_potential[ia], nlm, &site, &mut value);
                    total += contract(y, &value);
                }
                out.push(total);
            }
            out
        })
        .collect();
    Ok(values)
}

/// Evaluate the molecular Hartree potential and its spatial gradient of `rho` at arbitrary
/// Cartesian `points` where `mask[i]` is true (skipping masked-out points, e.g. nuclear interiors
/// where the solvent dielectric is identically 1).
pub fn potential_and_gradient_at_points<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    points: &[[f64; 3]],
    mask: &[bool],
) -> Result<(Vec<f64>, [Vec<f64>; 3])> {
    let n = grid.len();
    if rho.len() != n {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    let np = points.len();
    if mask.len() != np {
        return Err(invalid("mask length must match points length"));
    }
    let nlm_full = count(lmax);
    let lmax_eff = lmax.min(4);
    let nlm = count(lmax_eff);
    let radial_potential = solve_radial(grid, lmax, rho, 1, None);
    let results: Vec<(f64, [f64; 3])> = (0..np)
        .into_par_iter()
        .map_init(
            || {
                (
                    vec![R::ZERO; nlm],
                    [vec![R::ZERO; nlm], vec![R::ZERO; nlm], vec![R::ZERO; nlm]],
                )
            },
            |(y, dy), idx| {
                if !mask[idx] {
                    return (0.0, [0.0; 3]);
                }
                let point = points[idx];
                let mut val_sum = 0.0f64;
                let mut grad_sum = [0.0f64; 3];
                for (ia, atom) in grid.atoms.iter().enumerate() {
                    let delta: [f64; 3] = std::array::from_fn(|k| point[k] - atom.center[k]);
                    let d =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let d_safe = d.max(1e-30);
                    let u = delta.map(|c| R::constant(c / d_safe));
                    super::angular::harmonics_with_gradient(lmax_eff, u, y, dy);
                    let nr = atom.radial.len();
                    let dd = R::constant(d_safe);
                    let site = grid.nodes[ia].place(&atom.radial.r, d);
                    let hermite_s = if let Place::Between(_, _) = site {
                        let interval = atom
                            .radial
                            .r
                            .partition_point(|&v| v <= d)
                            .saturating_sub(1)
                            .min(nr - 2);
                        Some(hermite(&grid.nodes[ia].r, interval, dd, true).2)
                    } else {
                        None
                    };
                    let v = &radial_potential[ia];
                    let _ = nlm_full;
                    for lm in 0..nlm {
                        let l = (lm as f64).sqrt().floor() as usize;
                        let row = |k: usize| v[k * nlm_full + lm];
                        let (value, slope) = match site {
                            Place::Inside(ratio) => {
                                let f = row(0) * ratio.powi(l as i32);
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
                                let f = row(nr - 1) * ratio.powi(l as i32 + 1);
                                (f, -f * R::constant((l + 1) as f64) / dd)
                            }
                            Place::Between(first, c) => {
                                let s = hermite_s.unwrap();
                                let (mut f, mut df) = (R::ZERO, R::ZERO);
                                for j in 0..6 {
                                    f += c[j] * row(first + j);
                                    df += s[j] * row(first + j);
                                }
                                (f, df)
                            }
                        };
                        val_sum += (value * y[lm]).report();
                        for k in 0..3 {
                            grad_sum[k] += (slope * y[lm] * u[k] + value / dd * dy[k][lm]).report();
                        }
                    }
                }
                (val_sum, grad_sum)
            },
        )
        .collect();
    let mut phi = vec![0.0; np];
    let mut grad = [vec![0.0; np], vec![0.0; np], vec![0.0; np]];
    for (i, (v, g)) in results.into_iter().enumerate() {
        phi[i] = v;
        grad[0][i] = g[0];
        grad[1][i] = g[1];
        grad[2][i] = g[2];
    }
    Ok((phi, grad))
}

/// The potentials of `nb` densities (`rho`, density-major) at the grid points `subset` only,
/// `out[b * subset.len() + i]` the potential of density `b` at `subset[i]` (the values of
/// [`potentials_with`] at those points): the pair classes of a point group need each pair
/// density's potential at one point of each orbit.
pub fn potentials_subset_with<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    nb: usize,
    subset: &[usize],
    screened: Option<&Screened<R>>,
) -> Result<Vec<R>> {
    let n = grid.len();
    if rho.len() != nb * n {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    let nlm = count(lmax);
    let radial_potential = solve_radial(grid, lmax, rho, nb, screened);
    let map = wedge_point_map(grid, lmax, subset);
    let asymp = build_asymp_table(grid, lmax, &radial_potential, nb, screened);
    let ns = subset.len();
    let chunk = 128;
    let blocks: Vec<Vec<R>> = (0..ns.div_ceil(chunk))
        .into_par_iter()
        .map(|block| {
            let start = block * chunk;
            let end = (start + chunk).min(ns);
            let blen = end - start;
            let mut result = vec![R::ZERO; nb * blen];
            let mut y_buf = vec![R::ZERO; nlm];
            let mut value = vec![R::ZERO; nlm];
            for (i, &g) in subset[start..end].iter().enumerate() {
                let idx = start + i;
                for ia in 0..grid.atoms.len() {
                    add_atom_potentials(
                        grid,
                        lmax,
                        nlm,
                        ia,
                        g,
                        idx,
                        nb,
                        blen,
                        i,
                        &radial_potential[ia],
                        map,
                        &asymp,
                        &mut y_buf,
                        &mut value,
                        &mut result,
                    );
                }
            }
            result
        })
        .collect();
    let mut out = vec![R::ZERO; nb * ns];
    let mut start = 0;
    for block in &blocks {
        let len = block.len() / nb.max(1);
        for b in 0..nb {
            out[b * ns + start..b * ns + start + len]
                .copy_from_slice(&block[b * len..(b + 1) * len]);
        }
        start += len;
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
    adjoint_potential_sweep(grid, lmax, rho, screened, None)
}

/// Where the point `g` falls on the radial `nodes` of atom `ia`, with its real harmonics written
/// to `y`.
fn locate<R: Real>(
    grid: &Grid<R>,
    ia: usize,
    g: usize,
    lmax: usize,
    nodes: &Nodes<R>,
    y: &mut [R],
) -> (Place<R>, f64) {
    let atom = &grid.atoms[ia];
    let delta: [f64; 3] = std::array::from_fn(|k| grid.points[g][k] - atom.center[k]);
    let d = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
    let u = if d > 0. {
        delta.map(|v| R::constant(v / d))
    } else {
        [R::ZERO, R::ZERO, R::ONE]
    };
    harmonics(lmax, u, y);
    (nodes.place(&atom.radial.r, d), d)
}

/// What the multipole maps need of every (point, atom) pair, which does not depend on the density:
/// the placement among the atom's radial nodes and the real harmonics of the direction (stored in a
/// single flat [`SpillBuffer`] that stays in RAM up to [`MAP_RAM_CAP`] and spills to a temporary
/// RAII scratch file up to [`MAP_DISK_CAP`]).
pub(super) struct PointMap<R: Real> {
    n_pts: usize,
    nlm: usize,
    /// Per atom: radial placements `[ia][idx]`.
    sites: Vec<Vec<Place<R>>>,
    /// Flat `[(ia * n_pts + idx) * nlm .. + nlm]` harmonics table (RAM or RAII scratch disk).
    harmonics: SpillBuffer<R>,
}

impl<R: Real> PointMap<R> {
    #[inline]
    fn site(&self, ia: usize, idx: usize) -> Place<R> {
        self.sites[ia][idx]
    }

    #[inline]
    fn harmonics<'a>(&'a self, ia: usize, idx: usize, scratch: &'a mut [R]) -> &'a [R] {
        let start = (ia * self.n_pts + idx) * self.nlm;
        if let Some(res) = self.harmonics.resident() {
            &res[start..start + self.nlm]
        } else {
            let _ = self.harmonics.read_range_into(start, scratch);
            scratch
        }
    }
}

/// RAM cap (bytes) for keeping a molecular [`PointMap`] resident in RAM. Above this cap
/// `PointMap` is skipped so callers recompute spherical harmonics in registers (`locate()`)
/// rather than issuing millions of small random `pread` syscalls to a disk spill file.
const MAP_RAM_CAP: usize = 64 << 20;

fn build_point_map<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    pts: Option<&[usize]>,
) -> Option<PointMap<R>> {
    let n_pts = pts.map_or_else(|| grid.len(), <[usize]>::len);
    let nlm = count(lmax);
    let n_atoms = grid.atoms.len();
    let total_floats = n_atoms.checked_mul(n_pts)?.checked_mul(nlm)?;
    let harm_bytes = total_floats.checked_mul(std::mem::size_of::<R>())?;
    if harm_bytes > MAP_RAM_CAP {
        return None;
    }
    let mut writer =
        SpillBuffer::<R>::create_empty_with_ram_cap(&grid.ctx, total_floats, MAP_RAM_CAP).ok()?;
    let mut sites = Vec::with_capacity(n_atoms);
    for ia in 0..n_atoms {
        let nodes = &grid.nodes[ia];
        let mut atom_sites = Vec::with_capacity(n_pts);
        const BLOCK: usize = 1024;
        for block_start in (0..n_pts).step_by(BLOCK) {
            let block_end = (block_start + BLOCK).min(n_pts);
            let blen = block_end - block_start;
            let pairs: Vec<(Place<R>, Vec<R>)> = (block_start..block_end)
                .into_par_iter()
                .map(|idx| {
                    let g = pts.map_or(idx, |s| s[idx]);
                    let mut y = vec![R::ZERO; nlm];
                    let site = locate(grid, ia, g, lmax, nodes, &mut y).0;
                    (site, y)
                })
                .collect();
            let mut flat = Vec::with_capacity(blen * nlm);
            for (site, y) in pairs {
                atom_sites.push(site);
                flat.extend_from_slice(&y);
            }
            let write_start = (ia * n_pts + block_start) * nlm;
            writer.write_range(write_start, &flat).ok()?;
        }
        sites.push(atom_sites);
    }
    let harmonics = writer.finish().ok()?;
    Some(PointMap {
        n_pts,
        nlm,
        sites,
        harmonics,
    })
}

/// The [`PointMap`] of `grid` up to degree `lmax`, formed on first use and kept in RAM when
/// smaller than [`MAP_RAM_CAP`] (larger grids compute harmonics on the fly in registers).
fn point_map<R: Real>(grid: &Grid<R>, lmax: usize) -> Option<&PointMap<R>> {
    let nlm = count(lmax);
    let harm_bytes = grid
        .len()
        .saturating_mul(grid.atoms.len())
        .saturating_mul(nlm)
        .saturating_mul(std::mem::size_of::<R>());
    if harm_bytes > MAP_RAM_CAP {
        return None;
    }
    if let Some((held, map)) = grid.point_map.get() {
        return (*held == lmax).then_some(map);
    }
    let built = build_point_map(grid, lmax, None)?;
    let _ = grid.point_map.set((lmax, built));
    grid.point_map
        .get()
        .and_then(|(held, map)| (*held == lmax).then_some(map))
}

/// Builds a [`PointMap`] for an arbitrary subset of grid point indices `pts`, indexed by
/// position `0..pts.len()` in `pts`.
fn wedge_point_map<'a, R: Real>(
    grid: &'a Grid<R>,
    lmax: usize,
    pts: &[usize],
) -> Option<&'a PointMap<R>> {
    let nlm = count(lmax);
    let n_sub = pts.len();
    let harm_bytes = n_sub
        .saturating_mul(grid.atoms.len())
        .saturating_mul(nlm)
        .saturating_mul(std::mem::size_of::<R>());
    if harm_bytes > MAP_RAM_CAP {
        return None;
    }
    if let Some((held_lmax, held_len, map)) = grid.wedge_point_map.get() {
        return (*held_lmax == lmax && *held_len == n_sub).then_some(map);
    }
    let built = build_point_map(grid, lmax, Some(pts))?;
    let _ = grid.wedge_point_map.set((lmax, n_sub, built));
    grid.wedge_point_map
        .get()
        .and_then(|(held_lmax, held_len, map)| {
            (*held_lmax == lmax && *held_len == n_sub).then_some(map)
        })
}

/// The most the kept unit responses of a grid may hold, bytes.
const RESPONSE_BUDGET: usize = 256 << 20;

/// The Coulomb kernel's unit responses of every atom's radial Poisson solves up to degree `lmax`
/// (`[atom][(l * nodes + k) * nodes + j]`, the solve of the unit density on node `k`), formed on
/// first use and kept with the grid. `None` when the table would pass [`RESPONSE_BUDGET`] or the
/// grid already holds the table of another `lmax`: the caller then solves them as it needs them.
fn unit_responses<R: Real>(grid: &Grid<R>, lmax: usize) -> Option<&Vec<Vec<R>>> {
    let bytes: usize = grid
        .atoms
        .iter()
        .map(|a| (lmax + 1) * a.radial.len() * a.radial.len() * std::mem::size_of::<R>())
        .sum();
    if bytes > RESPONSE_BUDGET {
        return None;
    }
    let (held, table) = grid.responses.get_or_init(|| {
        let table = grid
            .atoms
            .par_iter()
            .map(|atom| {
                let nr = atom.radial.len();
                let r: Vec<R> = atom.radial.r.iter().map(|&v| R::constant(v)).collect();
                let mut rows = vec![R::ZERO; (lmax + 1) * nr * nr];
                let mut unit = vec![R::ZERO; nr];
                let mut solved = vec![R::ZERO; nr];
                for l in 0..=lmax {
                    for k in 0..nr {
                        unit[k] = R::ONE;
                        radial_poisson(&atom.radial, &r, l, &unit, &mut solved);
                        unit[k] = R::ZERO;
                        rows[(l * nr + k) * nr..(l * nr + k + 1) * nr].copy_from_slice(&solved);
                    }
                }
                rows
            })
            .collect();
        (lmax, table)
    });
    (*held == lmax).then_some(table)
}

/// The points of a wedge for [`adjoint_potential_sweep`]: the orbit representatives with their
/// orbit weights, and the rule that turns the moments they spread (one `nlm x nodes` array per
/// atom, `lm`-major) into those of the whole grid.
pub struct Sweep<'a, R> {
    pub points: &'a [usize],
    pub weight: &'a [R],
    pub complete: &'a (dyn Fn(&mut Vec<Vec<R>>) + Sync),
}

/// [`adjoint_potential_with`] with the spread over `sweep`'s points when given (the density is
/// then invariant under the group `complete` averages over): the same arithmetic over the whole
/// grid when `None`.
pub fn adjoint_potential_sweep<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    screened: Option<&Screened<R>>,
    sweep: Option<&Sweep<R>>,
) -> Result<Vec<R>> {
    if rho.len() != grid.len() {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    adjoint_batch(grid, lmax, rho, 1, screened, sweep)
}

/// [`adjoint_potential_sweep`] of `nb` densities (`rho[b * n + g]`, `out` in the same layout):
/// the placement and the harmonics of a point against an atom are formed once for all of them,
/// and each density is spread with the same arithmetic as alone.
pub(crate) fn adjoint_batch<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    nb: usize,
    screened: Option<&Screened<R>>,
    sweep: Option<&Sweep<R>>,
) -> Result<Vec<R>> {
    let n = grid.len();
    if rho.len() != nb * n {
        return Err(invalid("a Hartree solve needs one density value per point"));
    }
    let nlm = count(lmax);
    let sphere = &grid.sphere;
    let na = sphere.weight.len();
    let owned_ylm;
    let ylm: &[R] = match grid.sphere_ylm(lmax) {
        Some(cached) => cached,
        None => {
            let mut tmp = vec![R::ZERO; na * nlm];
            for a in 0..na {
                harmonics(
                    lmax,
                    sphere.direction[a].map(R::constant),
                    &mut tmp[a * nlm..(a + 1) * nlm],
                );
            }
            owned_ylm = tmp;
            &owned_ylm
        }
    };
    let weight_cutoff = R::constant(1e-16);
    let list: Vec<(usize, usize, R)> = match sweep {
        Some(s) => s
            .points
            .iter()
            .copied()
            .zip(s.weight.iter().copied())
            .enumerate()
            .filter(|&(_, (g, w))| (0..nb).any(|b| (w * rho[b * n + g]).mag() > weight_cutoff))
            .map(|(idx, (g, w))| (idx, g, w))
            .collect(),
        None => (0..n)
            .filter(|&g| {
                let w = grid.weight[g];
                (0..nb).any(|b| (w * rho[b * n + g]).mag() > weight_cutoff)
            })
            .map(|g| (g, g, grid.weight[g]))
            .collect(),
    };
    let map = match sweep {
        Some(s) => wedge_point_map(grid, lmax, s.points),
        None => point_map(grid, lmax),
    };
    let spread_block = |ia: usize,
                        nr: usize,
                        held: &Nodes<R>,
                        block: &[(usize, usize, R)],
                        t: &mut [R],
                        harmonic: &mut [R],
                        weighted: &mut [R]| {
        for &(idx, g, point_weight) in block {
            let (site, y) = match map {
                Some(map) => (map.site(ia, idx), map.harmonics(ia, idx, harmonic)),
                None => {
                    let (site, _) = locate(grid, ia, g, lmax, held, harmonic);
                    (site, &*harmonic)
                }
            };
            for (b, tb) in t.chunks_exact_mut(nlm * nr).enumerate() {
                let g_weight = point_weight * rho[b * n + g];
                if g_weight.mag() <= weight_cutoff {
                    continue;
                }
                match site {
                    Place::Inside(ratio) => {
                        for lm in 0..nlm {
                            let l = lm.isqrt() as i32;
                            tb[lm] += g_weight * y[lm] * ratio.powi(l);
                        }
                    }
                    Place::Outside(ratio) => {
                        let mut p = ratio;
                        for l in 0..=lmax {
                            if p.mag() < R::constant(1e-16) {
                                break;
                            }
                            let start = l * l;
                            let end = (l + 1) * (l + 1);
                            let scale = g_weight * p;
                            for lm in start..end {
                                tb[(nr - 1) * nlm + lm] += scale * y[lm];
                            }
                            p *= ratio;
                        }
                    }
                    Place::Between(first, c) => {
                        for (w, &yv) in weighted.iter_mut().zip(y) {
                            *w = g_weight * yv;
                        }
                        for (j, &cj) in c.iter().enumerate() {
                            let row = &mut tb[(first + j) * nlm..(first + j + 1) * nlm];
                            for (dst, &w) in row.iter_mut().zip(weighted.iter()) {
                                *dst += w * cj;
                            }
                        }
                    }
                }
            }
        }
    };
    let per_atom: Vec<Vec<Vec<R>>> = if grid.atoms.len() >= 8 {
        // Parallelize across atoms directly: each thread keeps one L2-resident `nb * nlm * nr`
        // table (~66 KiB) with zero inter-thread reductions or barriers.
        grid.atoms
            .par_iter()
            .enumerate()
            .map(|(ia, atom)| {
                let nr = atom.radial.len();
                let held = &grid.nodes[ia];
                let mut t = vec![R::ZERO; nb * nlm * nr];
                let mut harmonic = vec![R::ZERO; nlm];
                let mut weighted = vec![R::ZERO; nlm];
                spread_block(ia, nr, held, &list, &mut t, &mut harmonic, &mut weighted);
                (0..nb)
                    .map(|b| {
                        let mut out = vec![R::ZERO; nlm * nr];
                        let part = &t[b * nlm * nr..(b + 1) * nlm * nr];
                        for k in 0..nr {
                            for lm in 0..nlm {
                                out[lm * nr + k] = part[k * nlm + lm];
                            }
                        }
                        out
                    })
                    .collect()
            })
            .collect()
    } else {
        grid.atoms
            .iter()
            .enumerate()
            .map(|(ia, atom)| {
                let nr = atom.radial.len();
                let held = &grid.nodes[ia];
                let spread: Vec<R> = list
                    .par_chunks(2048)
                    .fold(
                        || vec![R::ZERO; nb * nlm * nr],
                        |mut t, block| {
                            let mut harmonic = vec![R::ZERO; nlm];
                            let mut weighted = vec![R::ZERO; nlm];
                            spread_block(ia, nr, held, block, &mut t, &mut harmonic, &mut weighted);
                            t
                        },
                    )
                    .reduce(
                        || vec![R::ZERO; nb * nlm * nr],
                        |mut a, b| {
                            for (x, y) in a.iter_mut().zip(b) {
                                *x += y;
                            }
                            a
                        },
                    );
                (0..nb)
                    .map(|b| {
                        let mut out = vec![R::ZERO; nlm * nr];
                        let part = &spread[b * nlm * nr..(b + 1) * nlm * nr];
                        for k in 0..nr {
                            for lm in 0..nlm {
                                out[lm * nr + k] = part[k * nlm + lm];
                            }
                        }
                        out
                    })
                    .collect()
            })
            .collect()
    };
    let mut moments: Vec<Vec<Vec<R>>> = (0..nb)
        .map(|_| Vec::with_capacity(grid.atoms.len()))
        .collect();
    for atom_b in per_atom {
        for (b, t) in atom_b.into_iter().enumerate() {
            moments[b].push(t);
        }
    }
    let mut out = Vec::with_capacity(nb * n);
    for moments in &mut moments {
        // The moments of the representatives' share complete to those of the whole density.
        if let Some(s) = sweep {
            (s.complete)(moments);
        }
        out.extend(adjoint_tail(grid, lmax, screened, ylm, moments));
    }
    Ok(out)
}

/// The radial solves and the moments of [`adjoint_potential_sweep`] transposed: from the values
/// `moments` spread on the radial tables to the potential at the grid points.
fn adjoint_tail<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    screened: Option<&Screened<R>>,
    ylm: &[R],
    moments: &[Vec<R>],
) -> Vec<R> {
    let n = grid.len();
    let nlm = count(lmax);
    let mut out = vec![R::ZERO; n];
    let saved = if screened.is_none() {
        unit_responses(grid, lmax)
    } else {
        None
    };
    let atom_slices: Vec<(usize, Vec<R>)> = grid
        .atoms
        .par_iter()
        .enumerate()
        .map(|(ia, atom)| {
            let nr = atom.radial.len();
            let r: Vec<R> = atom.radial.r.iter().map(|&v| R::constant(v)).collect();
            let t = &moments[ia];
            // R^T: the transpose of each degree's radial solve, by its unit responses.
            let mut transposed = vec![R::ZERO; nlm * nr];
            let mut unit = vec![R::ZERO; nr];
            let mut solved = vec![R::ZERO; nr];
            for l in 0..=lmax {
                for k in 0..nr {
                    // The unit response does not depend on the density: the Coulomb kernel's are
                    // formed once per grid (the same arithmetic, so the same bits).
                    let response: &[R] = match saved {
                        Some(saved) => &saved[ia][(l * nr + k) * nr..(l * nr + k + 1) * nr],
                        None => {
                            unit[k] = R::ONE;
                            radial_poisson(&atom.radial, &r, l, &unit, &mut solved);
                            if let Some(kernel) = screened {
                                let matrix = &kernel.matrices[ia][l];
                                for j in 0..nr {
                                    solved[j] -= matrix[j * nr + k];
                                }
                            }
                            unit[k] = R::ZERO;
                            &solved
                        }
                    };
                    for m in 0..2 * l + 1 {
                        let lm = l * l + m;
                        let mut sum = R::ZERO;
                        for j in 0..nr {
                            sum += response[j] * t[lm * nr + j];
                        }
                        transposed[lm * nr + k] = sum;
                    }
                }
            }
            // S^T and the division by the weight.
            let mut local = vec![R::ZERO; atom.count];
            for k in 0..nr {
                let inv_rw = R::ONE / R::constant(atom.radial.weight[k]);
                let sh = atom.shells[k].clone();
                if sh.is_empty() {
                    continue;
                }
                let nlm_eff =
                    count(lmax.min(grid.sphere.degree_of_dir(grid.direction[sh.start] as usize)));
                for p in sh {
                    let d = grid.direction[p] as usize;
                    let mut sum = R::ZERO;
                    for lm in 0..nlm_eff {
                        sum += ylm[d * nlm + lm] * transposed[lm * nr + k];
                    }
                    local[p - atom.first] = sum * inv_rw;
                }
            }
            (atom.first, local)
        })
        .collect();
    for (first, local) in atom_slices {
        out[first..first + local.len()].copy_from_slice(&local);
    }
    out
}

/// The exact adjoint of [`potential_and_gradient_at_points`]: for an energy with the derivatives
/// `c` (with respect to the potential) and `d` (its gradient) at the points, the derivative with
/// respect to the density as a potential at the grid points.
pub fn adjoint_at_points<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    points: &[[f64; 3]],
    mask: &[bool],
    c: &[f64],
    d: &[Vec<f64>; 3],
) -> Result<Vec<R>> {
    let np = points.len();
    if mask.len() != np || c.len() != np || d.iter().any(|v| v.len() != np) {
        return Err(invalid(
            "the adjoint of the Hartree map needs one value per point",
        ));
    }
    let nlm = count(lmax);
    let lmax_eff = lmax.min(4);
    let nlm_eff = count(lmax_eff);
    let nodes: Vec<Vec<R>> = grid
        .atoms
        .iter()
        .map(|a| a.radial.r.iter().map(|&v| R::constant(v)).collect())
        .collect();
    let zeros = || -> Vec<Vec<R>> {
        grid.atoms
            .iter()
            .map(|a| vec![R::ZERO; nlm * a.radial.len()])
            .collect()
    };
    let chunk = 1024;
    // The transposed evaluation at the points: what each point spreads on the radial tables.
    let parts: Vec<Vec<Vec<R>>> = (0..np.div_ceil(chunk))
        .into_par_iter()
        .map(|block| {
            let mut t = zeros();
            let mut y = vec![R::ZERO; nlm_eff];
            let mut dy = [
                vec![R::ZERO; nlm_eff],
                vec![R::ZERO; nlm_eff],
                vec![R::ZERO; nlm_eff],
            ];
            for idx in block * chunk..((block + 1) * chunk).min(np) {
                if !mask[idx] {
                    continue;
                }
                let cv = R::constant(c[idx]);
                let dv = [d[0][idx], d[1][idx], d[2][idx]].map(R::constant);
                for (a, atom) in grid.atoms.iter().enumerate() {
                    let delta: [f64; 3] = std::array::from_fn(|k| points[idx][k] - atom.center[k]);
                    let dist =
                        (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
                    let d_safe = dist.max(1e-30);
                    let u = delta.map(|v| R::constant(v / d_safe));
                    super::angular::harmonics_with_gradient(lmax_eff, u, &mut y, &mut dy);
                    let nr = atom.radial.len();
                    let dd = R::constant(d_safe);
                    let site = place(&nodes[a], &atom.radial.r, dist);
                    let slopes = if let Place::Between(_, _) = site {
                        let interval = atom
                            .radial
                            .r
                            .partition_point(|&v| v <= dist)
                            .saturating_sub(1)
                            .min(nr - 2);
                        Some(hermite(&nodes[a], interval, dd, true).2)
                    } else {
                        None
                    };
                    for lm in 0..nlm_eff {
                        let l = (lm as f64).sqrt().floor() as usize;
                        let mut value = cv * y[lm];
                        let mut slope = R::ZERO;
                        for k in 0..3 {
                            value += dv[k] * dy[k][lm] / dd;
                            slope += dv[k] * u[k] * y[lm];
                        }
                        let at = lm * nr;
                        match site {
                            Place::Inside(ratio) => {
                                let extra = if l == 0 {
                                    R::ZERO
                                } else {
                                    slope * R::constant(l as f64) / dd
                                };
                                t[a][at] += (value + extra) * ratio.powi(l as i32);
                            }
                            Place::Outside(ratio) => {
                                let extra = slope * R::constant((l + 1) as f64) / dd;
                                t[a][at + nr - 1] += (value - extra) * ratio.powi(l as i32 + 1);
                            }
                            Place::Between(first, w) => {
                                let s = slopes.unwrap();
                                for j in 0..6 {
                                    t[a][at + first + j] += w[j] * value + s[j] * slope;
                                }
                            }
                        }
                    }
                }
            }
            t
        })
        .collect();
    let mut moments = zeros();
    for part in &parts {
        for (a, b) in moments.iter_mut().zip(part) {
            for (x, z) in a.iter_mut().zip(b) {
                *x += *z;
            }
        }
    }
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
    Ok(adjoint_tail(grid, lmax, None, &ylm, &moments))
}

/// The derivative of `sum_p c_p V(p) + d_p . grad V(p)` with respect to the atom positions, `V`
/// the potential of the density `rho` at its fixed moments (the atom's potential moves against
/// the points).
pub fn point_potential_gradient<R: Real>(
    grid: &Grid<R>,
    lmax: usize,
    rho: &[R],
    points: &[[f64; 3]],
    mask: &[bool],
    c: &[f64],
    d: &[Vec<f64>; 3],
) -> Result<Vec<[f64; 3]>> {
    let np = points.len();
    // The step of the Hessian's central differences, above the rounding of the working scalar.
    let step: f64 = if std::mem::size_of::<R>() == 4 {
        2e-3
    } else {
        1e-5
    };
    let atoms = grid.atoms.len();
    let lmax_eff = lmax.min(4);
    let nlm = count(lmax_eff);
    let potential = solve_radial(grid, lmax, rho, 1, None);
    let full = count(lmax);
    let potential: Vec<Vec<R>> = potential
        .iter()
        .zip(&grid.atoms)
        .map(|(v, a)| {
            let nr = a.radial.len();
            let mut out = vec![R::ZERO; v.len()];
            for k in 0..nr {
                for lm in 0..full {
                    out[lm * nr + k] = v[k * full + lm];
                }
            }
            out
        })
        .collect();
    // The gradient of atom `a`'s potential at the displacement `r` from it.
    let gradient = |a: usize, r: [f64; 3], y: &mut [R], dy: &mut [Vec<R>; 3]| -> [f64; 3] {
        let atom = &grid.atoms[a];
        let dist = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        let d_safe = dist.max(1e-30);
        let u = r.map(|v| R::constant(v / d_safe));
        super::angular::harmonics_with_gradient(lmax_eff, u, y, dy);
        let nr = atom.radial.len();
        let dd = R::constant(d_safe);
        let site = grid.nodes[a].place(&atom.radial.r, dist);
        let slopes = if let Place::Between(_, _) = site {
            let interval = atom
                .radial
                .r
                .partition_point(|&v| v <= dist)
                .saturating_sub(1)
                .min(nr - 2);
            Some(hermite(&grid.nodes[a].r, interval, dd, true).2)
        } else {
            None
        };
        let mut out = [0.0; 3];
        for lm in 0..nlm {
            let l = (lm as f64).sqrt().floor() as usize;
            let row = &potential[a][lm * nr..(lm + 1) * nr];
            let (value, slope) = match site {
                Place::Inside(ratio) => {
                    let f = row[0] * ratio.powi(l as i32);
                    let s = if l == 0 {
                        R::ZERO
                    } else {
                        f * R::constant(l as f64) / dd
                    };
                    (f, s)
                }
                Place::Outside(ratio) => {
                    let f = row[nr - 1] * ratio.powi(l as i32 + 1);
                    (f, -f * R::constant((l + 1) as f64) / dd)
                }
                Place::Between(first, w) => {
                    let s = slopes.unwrap();
                    let (mut f, mut df) = (R::ZERO, R::ZERO);
                    for j in 0..6 {
                        f += w[j] * row[first + j];
                        df += s[j] * row[first + j];
                    }
                    (f, df)
                }
            };
            for k in 0..3 {
                out[k] += (slope * y[lm] * u[k] + value / dd * dy[k][lm]).report();
            }
        }
        out
    };
    let chunk = 1024;
    let parts: Vec<Vec<[f64; 3]>> = (0..np.div_ceil(chunk))
        .into_par_iter()
        .map(|block| {
            let mut total = vec![[0.0f64; 3]; atoms];
            let mut y = vec![R::ZERO; nlm];
            let mut dy = [vec![R::ZERO; nlm], vec![R::ZERO; nlm], vec![R::ZERO; nlm]];
            for idx in block * chunk..((block + 1) * chunk).min(np) {
                if !mask[idx] {
                    continue;
                }
                let dv = [d[0][idx], d[1][idx], d[2][idx]];
                let length = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                for (a, atom) in grid.atoms.iter().enumerate() {
                    let r: [f64; 3] = std::array::from_fn(|k| points[idx][k] - atom.center[k]);
                    let g = gradient(a, r, &mut y, &mut dy);
                    let mut slope = g.map(|v| c[idx] * v);
                    if length > 0.0 {
                        // The Hessian of the potential along `d`, by central differences.
                        let along = dv.map(|v| v / length * step);
                        let plus =
                            gradient(a, std::array::from_fn(|k| r[k] + along[k]), &mut y, &mut dy);
                        let minus =
                            gradient(a, std::array::from_fn(|k| r[k] - along[k]), &mut y, &mut dy);
                        for k in 0..3 {
                            slope[k] += length * (plus[k] - minus[k]) / (2.0 * step);
                        }
                    }
                    for k in 0..3 {
                        total[a][k] -= slope[k];
                    }
                }
            }
            total
        })
        .collect();
    let mut out = vec![[0.0f64; 3]; atoms];
    for part in &parts {
        for (a, b) in out.iter_mut().zip(part) {
            for k in 0..3 {
                a[k] += b[k];
            }
        }
    }
    Ok(out)
}
