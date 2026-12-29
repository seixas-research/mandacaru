//! Diffuse quasi-Gaussian shells of a PAW-LCAO basis: width and support in
//! closed form, the radial function, the extended grid, the one-center
//! Gram-Schmidt and the geometry of the box diagnostic.
use super::{
    invalid,
    pao::{quasi_gaussian, radial_norm, trapezoid},
};
use mandacaru_math::{special::gamma_q_inverse_in, spline::Cubic, Context, Real, Result};
use nalgebra::{ComplexField, RealField};

/// The rms radius of the first diffuse shell over the free-atom valence rms radius of its `l` (the
/// default recipe), the ratio between the rms radii of successive shells of one channel (the Gaussian
/// families' exponent ratio 3.5 as a length), the squared norm of the uncut Gaussian left beyond
/// `r_cut` and the largest `cutoff_norm` accepted.
pub const DEFAULT_RMS_RATIO: f64 = 2.5;
pub const DEFAULT_CUTOFF_NORM: f64 = 1e-4;
pub const MAX_CUTOFF_NORM: f64 = 1e-2;
/// Default successive-shell ratio, `3.5^(1/2)`.
pub fn default_shell_ratio() -> f64 {
    3.5f64.powf(0.5)
}

/// Refuse an `"energy"`-ranked truncation of a basis with diffuse shells: they make the lowest
/// virtual orbitals, and the energy ranking keeps the lowest first, so a truncated register fills
/// with orbitals that carry almost none of the correlation.
pub fn refuse_energy_ranking(
    method: &str,
    n_diffuse: usize,
    n_virtual: usize,
    n_virtual_kept: usize,
) -> Result<()> {
    if n_diffuse > 0 && method == "energy" && n_virtual_kept < n_virtual {
        return Err(invalid(format!(
            "the basis has {n_diffuse} diffuse function(s) and the active_space keeps \
             {n_virtual_kept} of {n_virtual} virtual orbitals ranked by 'energy': diffuse shells \
             make the lowest virtual orbitals, so that ranking fills the register with them \
             whatever they contribute.  Rank the virtuals by occupation with 'method': 'mp2' or \
             'dlpno-mp2', or keep every virtual orbital"
        )));
    }
    Ok(())
}

/// Samples of the unit-`alpha` rms-radius integral.
const UNIT_SAMPLES: usize = 20_001;

/// `c_l` with `r_cut = c_l / sqrt(alpha)`: the radius leaving `cutoff_norm` of
/// the squared norm of `r^l exp(-alpha r^2)` outside.
pub fn gaussian_cut<R: Real>(l: usize, cutoff_norm: f64) -> Result<R> {
    let q = gamma_q_inverse_in(R::constant(l as f64 + 1.5), R::constant(cutoff_norm))?;
    Ok(ComplexField::sqrt(R::constant(0.5) * q))
}

/// rms radius `sqrt(<r^2>)` of the radial function `values` on `r`.
pub fn rms<R: Real>(r: &[R], values: &[R]) -> R {
    let density: Vec<R> = r.iter().zip(values).map(|(&r, &v)| v * v * r * r).collect();
    let weighted: Vec<R> = density.iter().zip(r).map(|(&d, &r)| d * r * r).collect();
    ComplexField::sqrt(trapezoid(r, &weighted) / trapezoid(r, &density))
}

/// numpy's `linspace(0, stop, count)`.
fn linspace<R: Real>(stop: R, count: usize) -> Vec<R> {
    let step = stop / R::constant((count - 1) as f64);
    let mut out: Vec<R> = (0..count).map(|i| R::constant(i as f64) * step).collect();
    out[count - 1] = stop;
    out
}

/// rms radius of the cut quasi-Gaussian at `alpha = 1` (Bohr).
pub fn unit_rms<R: Real>(l: usize, cutoff_norm: f64) -> Result<R> {
    let c = gaussian_cut::<R>(l, cutoff_norm)?;
    let r = linspace(c, UNIT_SAMPLES);
    let shape = quasi_gaussian(&r, R::ONE, c);
    let values: Vec<R> = r
        .iter()
        .zip(&shape)
        .map(|(&r, &g)| ComplexField::powi(r, l as i32) * g)
        .collect();
    Ok(rms(&r, &values))
}

fn check_recipe<R: Real>(rms: R, cutoff_norm: f64) -> Result<()> {
    if rms.is_finite_value()
        && rms > R::ZERO
        && cutoff_norm.is_finite()
        && cutoff_norm > 0.
        && cutoff_norm < 1.
    {
        Ok(())
    } else {
        Err(invalid(
            "a diffuse shell needs a positive rms radius and a cutoff norm in (0, 1)",
        ))
    }
}

/// `(alpha, r_cut)` (Bohr^-2, Bohr) of the cut quasi-Gaussian of angular
/// momentum `l` whose rms radius is `rms` (Bohr).
pub fn parameters<R: Real>(l: usize, rms: R, cutoff_norm: f64) -> Result<(R, R)> {
    check_recipe(rms, cutoff_norm)?;
    let alpha = ComplexField::powi(unit_rms::<R>(l, cutoff_norm)? / rms, 2);
    Ok((
        alpha,
        gaussian_cut::<R>(l, cutoff_norm)? / ComplexField::sqrt(alpha),
    ))
}

/// The unit-norm diffuse shell on `r`: `(R, alpha, r_cut)`.
pub fn radial<R: Real>(r: &[R], l: usize, rms: R, cutoff_norm: f64) -> Result<(Vec<R>, R, R)> {
    if r.len() < 4 || r.windows(2).any(|w| w[1] <= w[0]) || r[0] < R::ZERO {
        return Err(invalid("a diffuse shell needs an increasing radial grid"));
    }
    let (alpha, r_cut) = parameters(l, rms, cutoff_norm)?;
    let shape = quasi_gaussian(r, alpha, r_cut);
    let mut values: Vec<R> = r
        .iter()
        .zip(&shape)
        .map(|(&r, &g)| ComplexField::powi(r, l as i32) * g)
        .collect();
    let norm = ComplexField::sqrt(radial_norm(r, &values));
    for v in &mut values {
        *v /= norm;
    }
    Ok((values, alpha, r_cut))
}

/// `r` continued with its last spacing up to `reach` (Bohr).
pub fn extended_grid<R: Real>(r: &[R], reach: R) -> Result<Vec<R>> {
    if r.len() < 2 || r.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid("the radial grid must be increasing"));
    }
    let last = r[r.len() - 1];
    let mut out = r.to_vec();
    if reach <= last {
        return Ok(out);
    }
    let h = last - r[r.len() - 2];
    // An integer read off the quotient of `R` (`report` is exact).
    let count = ((reach - last) / h).report().ceil() as usize;
    if count > 100_000_000 {
        return Err(invalid("the diffuse grid would be too large"));
    }
    out.extend((1..=count).map(|i| last + h * R::constant(i as f64)));
    Ok(out)
}

/// A table on `r_old` resampled on `r_new`, zero past its end.
pub fn on_grid<R: Real>(ctx: &Context, r_new: &[R], r_old: &[R], values: &[R]) -> Result<Vec<R>> {
    if r_old.len() != values.len() {
        return Err(invalid("the table and its grid differ in length"));
    }
    if r_new.len() >= r_old.len() && r_new[..r_old.len()] == *r_old {
        let mut out = values.to_vec();
        out.resize(r_new.len(), R::ZERO);
        return Ok(out);
    }
    let curve = Cubic::<R>::new(ctx, ctx.copy_slice(r_old)?, ctx.copy_slice(values)?)?;
    let (first, last) = (r_old[0], r_old[r_old.len() - 1]);
    Ok(r_new
        .iter()
        .map(|&x| {
            if x > last {
                R::ZERO
            } else {
                let out = curve.value_slope(RealField::clamp(x, first, last)).0;
                if out.report().is_nan() {
                    R::ZERO
                } else {
                    out
                }
            }
        })
        .collect())
}

/// Squared norm below which a shell is dropped after the projection.
pub const LINEAR_DEPENDENCE_TOL: f64 = 1e-4;

/// One diffuse shell after the one-center Gram-Schmidt.
#[derive(Clone, Debug)]
pub struct Shell<R = f64> {
    /// Squared norm left after the projection.
    pub residual: R,
    pub accepted: bool,
    /// The orthonormalized shell (empty when rejected).
    pub values: Vec<R>,
}

fn weight<R: Real>(r: &[R], a: &[R], b: &[R]) -> R {
    let y: Vec<R> = (0..r.len()).map(|i| a[i] * b[i] * r[i] * r[i]).collect();
    trapezoid(r, &y)
}

/// Orthogonalize the shell `values` against the functions `same` of its
/// channel (modified Gram-Schmidt on an orthonormalized copy of them, twice).
/// `renormalize` rescales `values` to unit norm first (after a filter).
pub fn orthogonalize<R: Real>(
    r: &[R],
    same: &[&[R]],
    values: &[R],
    renormalize: bool,
    tolerance: f64,
) -> Result<Shell<R>> {
    let n = r.len();
    if values.len() != n || same.iter().any(|g| g.len() != n) {
        return Err(invalid(
            "the diffuse shell and its channel must share a grid",
        ));
    }
    let mut values = values.to_vec();
    if renormalize {
        let norm = ComplexField::sqrt(radial_norm(r, &values));
        for v in &mut values {
            *v /= norm;
        }
    }
    let mut candidate = values.clone();
    let mut ortho: Vec<Vec<R>> = Vec::new();
    for g in same {
        let norm = weight(r, g, g);
        if norm <= R::ZERO {
            continue;
        }
        let root = ComplexField::sqrt(norm);
        let mut g: Vec<R> = g.iter().map(|&v| v / root).collect();
        for _pass in 0..2 {
            for o in &ortho {
                let overlap = weight(r, o, &g);
                for (v, &o) in g.iter_mut().zip(o) {
                    *v -= overlap * o;
                }
            }
        }
        let norm = weight(r, &g, &g);
        if norm > R::constant(1e-12) {
            let root = ComplexField::sqrt(norm);
            ortho.push(g.iter().map(|&v| v / root).collect());
        }
    }
    for _pass in 0..2 {
        for o in &ortho {
            let overlap = weight(r, o, &candidate);
            for (v, &o) in candidate.iter_mut().zip(o) {
                *v -= overlap * o;
            }
        }
    }
    let residual = weight(r, &candidate, &candidate);
    let accepted = residual >= R::constant(tolerance);
    if !accepted {
        return Ok(Shell {
            residual,
            accepted,
            values: Vec::new(),
        });
    }
    let root = ComplexField::sqrt(residual);
    for v in &mut candidate {
        *v /= root;
    }
    if weight(r, &candidate, &values) < R::ZERO {
        for v in &mut candidate {
            *v = -*v;
        }
    }
    Ok(Shell {
        residual,
        accepted,
        values: candidate,
    })
}

fn inverse3(m: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let cof = |a: usize, b: usize| {
        let (r0, r1) = ((a + 1) % 3, (a + 2) % 3);
        let (c0, c1) = ((b + 1) % 3, (b + 2) % 3);
        m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0]
    };
    let det = m[0][0] * cof(0, 0) + m[0][1] * cof(0, 1) + m[0][2] * cof(0, 2);
    if !(det.is_finite() && det.abs() > 0.) {
        return Err(invalid("the grid steps are linearly dependent"));
    }
    let mut out = [[0.; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = cof(j, i) / det;
        }
    }
    Ok(out)
}

/// Distance from `center` to the nearest face of a grid whose node `0` is at
/// `origin`, whose steps are the rows of `step` (Bohr) and which has `shape`
/// nodes per axis.
pub fn face_distance(
    origin: [f64; 3],
    step: [[f64; 3]; 3],
    shape: [usize; 3],
    center: [f64; 3],
) -> Result<f64> {
    if shape.iter().any(|&n| n < 2) {
        return Err(invalid("a grid needs at least two nodes per axis"));
    }
    // span = step @ diag(shape - 1): column j scaled by shape_j - 1.
    let mut span = step;
    for row in &mut span {
        for (j, v) in row.iter_mut().enumerate() {
            *v *= (shape[j] - 1) as f64;
        }
    }
    let inverse = inverse3(span)?;
    let mut best = f64::INFINITY;
    for row in &inverse {
        let width = 1. / row.iter().map(|v| v * v).sum::<f64>().sqrt();
        let fraction: f64 = (0..3).map(|j| row[j] * (center[j] - origin[j])).sum();
        best = best.min(fraction.min(1. - fraction) * width);
    }
    Ok(best)
}

/// How one element's diffuse shells are sized: `count` shells per channel, rms radii `ratio` apart,
/// the first `rms_ratio` times the free-atom valence rms of the channel (or `rms_radius`, Bohr), each
/// cut where `cutoff_norm` of its squared norm is left outside.
#[derive(Clone, Debug)]
pub struct Recipe {
    pub count: usize,
    pub ratio: f64,
    pub cutoff_norm: f64,
    pub rms_radius: Option<f64>,
    pub rms_ratio: f64,
}

/// One diffuse shell as built, accepted or not (the run log's record of it).
#[derive(Clone, Debug)]
pub struct Row {
    pub l: usize,
    pub index: usize,
    pub n: usize,
    pub reference_l: usize,
    pub reference_rms: f64,
    pub rms: f64,
    pub alpha: f64,
    pub r_cut: f64,
    pub residual: f64,
    pub accepted: bool,
    pub r_max: f64,
}

/// An accepted shell: `(r, values, n, l)` on its own grid (the base grid continued past its end
/// when the support needs it).
pub type Table<R = f64> = (Vec<R>, Vec<R>, usize, usize);

/// The diffuse shells of one atom. `existing` are its ordinary radial functions `(n, l, r, values)`
/// in final (filtered) form; `channels` are `(l, reference l, reference rms in Bohr)`. Each channel's
/// shells are built compact first on a grid reaching `grid_reach` times the widest support, filtered
/// at `filter_wavevector`, and Gram-Schmidt orthogonalized against the atom's functions of the same
/// `l` and the shells accepted before them; one left with less than `linear_dependence_tol` of its
/// squared norm is recorded and dropped.
pub fn build_tables<R: Real>(
    ctx: &Context,
    r_base: &[R],
    existing: &[(usize, usize, &[R], &[R])],
    channels: &[(usize, usize, R)],
    recipe: &Recipe,
    filter_wavevector: Option<f64>,
    grid_reach: f64,
    linear_dependence_tol: f64,
) -> Result<(Vec<Table<R>>, Vec<Row>)> {
    if recipe.count == 0 {
        return Err(invalid(
            "a diffuse recipe needs at least one shell per channel",
        ));
    }
    let mut n_by_l = std::collections::BTreeMap::new();
    let mut existing_by_l: std::collections::BTreeMap<usize, Vec<(&[R], &[R])>> =
        std::collections::BTreeMap::new();
    for &(n, l, r, values) in existing {
        n_by_l
            .entry(l)
            .and_modify(|cur: &mut usize| *cur = (*cur).max(n))
            .or_insert(n);
        existing_by_l.entry(l).or_default().push((r, values));
    }
    let (mut tables, mut rows) = (Vec::new(), Vec::new());
    for &(l, reference_l, reference_rms) in channels {
        let first = match recipe.rms_radius {
            Some(value) => R::constant(value),
            None => R::constant(recipe.rms_ratio) * reference_rms,
        };
        let ratio = R::constant(recipe.ratio);
        let targets: Vec<R> = (0..recipe.count)
            .map(|k| first * ComplexField::powi(ratio, k as i32))
            .collect();
        let (_alpha, widest) = parameters(l, targets[recipe.count - 1], recipe.cutoff_norm)?;
        let r = extended_grid(r_base, R::constant(grid_reach) * widest)?;
        let mut same: Vec<Vec<R>> = Vec::new();
        for &(r_old, values) in existing_by_l.get(&l).map(Vec::as_slice).unwrap_or(&[]) {
            same.push(on_grid(ctx, &r, r_old, values)?);
        }
        let n_next = n_by_l.get(&l).copied().unwrap_or(l) + 1;
        for (k, &rms) in targets.iter().enumerate() {
            let (mut values, alpha, r_cut) = radial(&r, l, rms, recipe.cutoff_norm)?;
            if let Some(k_c) = filter_wavevector {
                values = super::filter::filter(
                    ctx,
                    &r,
                    &values,
                    l,
                    k_c,
                    &super::filter::Options::default(),
                )?
                .0;
            }
            let views: Vec<&[R]> = same.iter().map(Vec::as_slice).collect();
            let shell = orthogonalize(
                &r,
                &views,
                &values,
                filter_wavevector.is_some(),
                linear_dependence_tol,
            )?;
            rows.push(Row {
                l,
                index: k,
                n: n_next + k,
                reference_l,
                reference_rms: reference_rms.report(),
                rms: rms.report(),
                alpha: alpha.report(),
                r_cut: r_cut.report(),
                residual: shell.residual.report(),
                accepted: shell.accepted,
                r_max: r[r.len() - 1].report(),
            });
            if shell.accepted {
                tables.push((r.clone(), shell.values.clone(), n_next + k, l));
                same.push(shell.values);
            }
        }
    }
    Ok((tables, rows))
}
