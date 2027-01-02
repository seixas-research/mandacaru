//! The Bloch sums of the basis at the grid points: `chi_a^k(r) = sum_T e^{i k.T} phi_a(r - R_a - T)`
//! and their gradients, one `m x points` complex matrix per k-point and component, held as a real
//! plane and (away from Gamma) an imaginary one so every product is a real matrix product.
//!
//! [`BlochTable`] evaluates Bloch sums on demand in small point chunks from the real-space
//! orbitals so multi-k calculations never materialize all `nk x 8 x m x n` dense arrays at once.
use super::{
    grid::PeriodicGrid,
    lattice::{KPoint, Translation},
};
use crate::atom_centered::engine::column_scaled;
use mandacaru_basis::{shell::AtomShells, Basis, Orbital, RadialMemo};
use mandacaru_math::{
    gemm::{quadrature_product, quadrature_product_in, real_product},
    Context, Result,
};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

/// Default point chunk size for streaming Bloch evaluations (fits comfortably in L2/L3 cache).
pub const CHUNK: usize = 256;

/// Maximum total dense Bloch cache bytes kept inside [`BlochTable::full`] across k-points.
const FULL_CACHE_BUDGET: usize = 64 << 20;

/// A complex matrix as real and (when nonzero) imaginary planes.
#[derive(Clone)]
pub struct Cx<R: GridReal> {
    pub re: DMatrix<R>,
    pub im: Option<DMatrix<R>>,
}

impl<R: GridReal> Cx<R> {
    /// `conj(a) diag(f) b^T`: the Gram matrix of two Bloch sums under the weights `f`.
    pub fn cross(a: &Cx<R>, b: &Cx<R>, f: &[R]) -> DMatrix<Complex<R>> {
        let m = a.re.nrows();
        let ar = column_scaled(&a.re, f);
        let mut re = quadrature_product(&ar, &b.re.transpose());
        let mut im = DMatrix::<R>::zeros(m, m);
        if let Some(bi) = &b.im {
            im += quadrature_product(&ar, &bi.transpose());
        }
        if let Some(ai) = &a.im {
            let ai = column_scaled(ai, f);
            if let Some(bi) = &b.im {
                re += quadrature_product(&ai, &bi.transpose());
            }
            im -= quadrature_product(&ai, &b.re.transpose());
        }
        DMatrix::from_fn(m, m, |i, j| Complex::new(re[(i, j)], im[(i, j)]))
    }
    /// Like [`Self::cross`], dispatching dense products through `ctx` (GPU when available).
    pub fn cross_in(ctx: &Context, a: &Cx<R>, b: &Cx<R>, f: &[R]) -> DMatrix<Complex<R>> {
        let m = a.re.nrows();
        let ar = column_scaled(&a.re, f);
        let mut re = quadrature_product_in(ctx, &ar, &b.re.transpose());
        let mut im = DMatrix::<R>::zeros(m, m);
        if let Some(bi) = &b.im {
            im += quadrature_product_in(ctx, &ar, &bi.transpose());
        }
        if let Some(ai) = &a.im {
            let ai = column_scaled(ai, f);
            if let Some(bi) = &b.im {
                re += quadrature_product_in(ctx, &ai, &bi.transpose());
            }
            im -= quadrature_product_in(ctx, &ai, &b.re.transpose());
        }
        DMatrix::from_fn(m, m, |i, j| Complex::new(re[(i, j)], im[(i, j)]))
    }
    /// `sum_c f_c x_c` of three components under real point fields.
    pub fn combine(parts: &[Cx<R>; 3], f: &[Vec<R>; 3]) -> Cx<R> {
        let scale = |c: &Cx<R>, field: &[R]| Cx {
            re: column_scaled(&c.re, field),
            im: c.im.as_ref().map(|i| column_scaled(i, field)),
        };
        let mut out = scale(&parts[0], &f[0]);
        for k in 1..3 {
            let t = scale(&parts[k], &f[k]);
            out.re += &t.re;
            match (&mut out.im, t.im) {
                (Some(o), Some(i)) => *o += i,
                (None, Some(i)) => out.im = Some(i),
                _ => {}
            }
        }
        out
    }
    /// `sum_c f_c x_c` of three components under borrowed real slices.
    pub fn combine_slices(parts: &[Cx<R>; 3], f: [&[R]; 3]) -> Cx<R> {
        let scale = |c: &Cx<R>, field: &[R]| Cx {
            re: column_scaled(&c.re, field),
            im: c.im.as_ref().map(|i| column_scaled(i, field)),
        };
        let mut out = scale(&parts[0], f[0]);
        for k in 1..3 {
            let t = scale(&parts[k], f[k]);
            out.re += &t.re;
            match (&mut out.im, t.im) {
                (Some(o), Some(i)) => *o += i,
                (None, Some(i)) => out.im = Some(i),
                _ => {}
            }
        }
        out
    }
    /// `X^T C` for the columns `C` (`m x bands`, complex): the band values at the points
    /// (`points x bands`).
    pub fn bands(&self, c: &DMatrix<Complex<R>>) -> (DMatrix<R>, DMatrix<R>) {
        let cr = c.map(|z| z.re);
        let ci = c.map(|z| z.im);
        let xr = self.re.transpose();
        let mut re = real_product(&xr, &cr);
        let mut im = real_product(&xr, &ci);
        if let Some(xi) = &self.im {
            let xi = xi.transpose();
            re -= real_product(&xi, &ci);
            im += real_product(&xi, &cr);
        }
        (re, im)
    }

    fn zeros(m: usize, n: usize, complex: bool) -> Self {
        Self {
            re: DMatrix::<R>::zeros(m, n),
            im: complex.then(|| DMatrix::<R>::zeros(m, n)),
        }
    }

    fn clear(&mut self) {
        self.re.as_mut_slice().fill(R::ZERO);
        if let Some(im) = &mut self.im {
            im.as_mut_slice().fill(R::ZERO);
        }
    }
}

pub struct Bloch<R: GridReal> {
    pub fraction: [f64; 3],
    pub value: Cx<R>,
    pub gradient: [Cx<R>; 3],
}

impl<R: GridReal> Bloch<R> {
    pub fn zeros(
        fraction: [f64; 3],
        m: usize,
        n: usize,
        complex: bool,
        need_gradient: bool,
    ) -> Self {
        let g = if need_gradient { n } else { 0 };
        Self {
            fraction,
            value: Cx::zeros(m, n, complex),
            gradient: std::array::from_fn(|_| Cx::zeros(m, g, complex)),
        }
    }

    fn clear(&mut self) {
        self.value.clear();
        for g in &mut self.gradient {
            g.clear();
        }
    }
}

fn is_complex(k: &KPoint) -> bool {
    k.fraction.iter().any(|v| v.abs() > 1e-12)
}

pub(super) fn orbital_radius(orbital: &Orbital) -> f64 {
    match &orbital.radial {
        mandacaru_basis::Radial::Numerical(t) => t.radius(),
        mandacaru_basis::Radial::Tabulated(t) => t.knots.as_slice().last().copied().unwrap_or(0.),
        _ => f64::INFINITY,
    }
}

/// Real-space sparse orbital evaluations on one chunk of grid points, ready to be projected onto
/// any number of k-points with `e^{i k.T}`.
struct RealEntry<R> {
    col: u32,
    orb: u32,
    trans: u32,
    val: [R; 4],
}

pub struct RealChunk<R: GridReal> {
    len: usize,
    need_gradient: bool,
    translations: Vec<[i32; 3]>,
    entries: Vec<RealEntry<R>>,
}

/// Compact k-independent basis evaluator that streams Bloch sums on demand in small point chunks
/// instead of materializing all `nk x 8 x m x n` dense matrices simultaneously.
pub struct BlochTable<R: GridReal> {
    pub(super) orbitals: Vec<Orbital>,
    by_atom: Vec<Vec<usize>>,
    atom_centers: Vec<[f64; 3]>,
    radius: Vec<f64>,
    largest: Vec<f64>,
    pub(super) atom_shells: Vec<AtomShells>,
    pub(super) atom_translations: Vec<Vec<Translation>>,
    atom_phases: Vec<Vec<Vec<(R, R)>>>,
    kpoints: Vec<KPoint>,
    complex: Vec<bool>,
    cache: Vec<OnceLock<Arc<Bloch<R>>>>,
    cache_allowed: bool,
    dense_bytes: usize,
}

/// Computes the tight bounding sphere `(center, radius)` of `points`.
fn points_bounding_sphere(points: &[[f64; 3]]) -> ([f64; 3], f64) {
    if points.is_empty() {
        return ([0.0; 3], 0.0);
    }
    let inv = 1.0 / points.len() as f64;
    let mut c = [0.0_f64; 3];
    for p in points {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
    }
    c[0] *= inv;
    c[1] *= inv;
    c[2] *= inv;
    let mut r2 = 0.0_f64;
    for p in points {
        let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
        if d2 > r2 {
            r2 = d2;
        }
    }
    (c, r2.sqrt())
}

impl<R: GridReal> BlochTable<R> {
    pub fn new(orbitals: &[Orbital], grid: &PeriodicGrid<R>, kpoints: &[KPoint]) -> Self {
        let atoms = grid.rules.len();
        let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
        for (o, orbital) in orbitals.iter().enumerate() {
            by_atom[orbital.atom].push(o);
        }
        let atom_centers: Vec<[f64; 3]> = (0..atoms)
            .map(|at| {
                by_atom[at]
                    .first()
                    .map_or(grid.rules[at].center, |&o| orbitals[o].center)
            })
            .collect();
        let radius: Vec<f64> = orbitals.iter().map(orbital_radius).collect();
        let largest: Vec<f64> = by_atom
            .iter()
            .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0., f64::max))
            .collect();
        let atom_shells = mandacaru_basis::shell::group_by_atom(orbitals, atoms, &atom_centers);
        let (p_center, p_radius) = points_bounding_sphere(&grid.points);
        let atom_translations: Vec<Vec<Translation>> = (0..atoms)
            .map(|at| {
                if by_atom[at].is_empty() || !largest[at].is_finite() || largest[at] <= 0.0 {
                    vec![]
                } else {
                    let center = atom_shells[at].center;
                    let delta = [
                        p_center[0] - center[0],
                        p_center[1] - center[1],
                        p_center[2] - center[2],
                    ];
                    grid.cell
                        .translations_around(delta, p_radius + largest[at] + 1e-6)
                }
            })
            .collect();
        let atom_phases: Vec<Vec<Vec<(R, R)>>> = (0..atoms)
            .map(|at| {
                kpoints
                    .iter()
                    .map(|kp| {
                        let frac = kp.fraction;
                        atom_translations[at]
                            .iter()
                            .map(|t| {
                                let angle = 2.
                                    * PI
                                    * (frac[0] * t.n[0] as f64
                                        + frac[1] * t.n[1] as f64
                                        + frac[2] * t.n[2] as f64);
                                (R::constant(angle.cos()), R::constant(angle.sin()))
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let complex: Vec<bool> = kpoints.iter().map(is_complex).collect();
        let m = orbitals.len();
        let n = grid.len();
        let planes: usize = complex.iter().map(|&c| if c { 8 } else { 4 }).sum();
        let dense_bytes = planes
            .saturating_mul(m)
            .saturating_mul(n)
            .saturating_mul(std::mem::size_of::<R>());
        let cache_allowed = kpoints.len() <= 1 || dense_bytes <= FULL_CACHE_BUDGET;
        let cache = (0..kpoints.len()).map(|_| OnceLock::new()).collect();
        Self {
            orbitals: orbitals.to_vec(),
            by_atom,
            atom_centers,
            radius,
            largest,
            atom_shells,
            atom_translations,
            atom_phases,
            kpoints: kpoints.to_vec(),
            complex,
            cache,
            cache_allowed,
            dense_bytes,
        }
    }

    /// Whether the full dense Bloch tables across all k-points fit inside the small-system cache
    /// budget (`<= 64 MiB`). Larger solids stream in bounded point chunks.
    pub fn fast_cache(&self) -> bool {
        self.dense_bytes <= FULL_CACHE_BUDGET
    }

    pub fn m(&self) -> usize {
        self.orbitals.len()
    }

    pub fn nk(&self) -> usize {
        self.kpoints.len()
    }

    /// Estimated working RAM in bytes for Bloch evaluation: dense table size when within the
    /// small-system cache budget, otherwise per-chunk streaming buffers times Rayon threads.
    pub fn working_bytes(&self) -> usize {
        if self.fast_cache() {
            self.dense_bytes
        } else {
            let threads = rayon::current_num_threads().max(1);
            threads * 8 * self.orbitals.len() * CHUNK * std::mem::size_of::<R>()
        }
    }

    /// Evaluates real-space orbitals once for every point index in `pts` using shell-grouped
    /// simultaneous `(value, gradient)` evaluation and precomputed candidate translations.
    pub fn eval_real(
        &self,
        grid: &PeriodicGrid<R>,
        pts: &[usize],
        need_gradient: bool,
    ) -> RealChunk<R> {
        let mut trans_map: HashMap<[i32; 3], u32> = HashMap::new();
        let mut translations: Vec<[i32; 3]> = Vec::new();
        let mut entries: Vec<RealEntry<R>> = Vec::new();
        let mut memo = RadialMemo::<R>::default();
        for (col, &g) in pts.iter().enumerate() {
            let p = grid.points[g];
            for (at, shells) in self.atom_shells.iter().enumerate() {
                if self.by_atom[at].is_empty() {
                    continue;
                }
                let center = shells.center;
                let max_r2 = shells.max_radius * shells.max_radius;
                for t in &self.atom_translations[at] {
                    let q = [p[0] - t.vector[0], p[1] - t.vector[1], p[2] - t.vector[2]];
                    let d2 = (q[0] - center[0]).powi(2)
                        + (q[1] - center[1]).powi(2)
                        + (q[2] - center[2]).powi(2);
                    if d2 > max_r2 {
                        continue;
                    }
                    let mut tid: Option<u32> = None;
                    shells.evaluate_into(
                        &self.orbitals,
                        q,
                        d2,
                        need_gradient,
                        &mut memo,
                        |o, val| {
                            let trans = *tid.get_or_insert_with(|| {
                                *trans_map.entry(t.n).or_insert_with(|| {
                                    let id = translations.len() as u32;
                                    translations.push(t.n);
                                    id
                                })
                            });
                            entries.push(RealEntry {
                                col: col as u32,
                                orb: o as u32,
                                trans,
                                val,
                            });
                        },
                    );
                }
            }
        }
        RealChunk {
            len: pts.len(),
            need_gradient,
            translations,
            entries,
        }
    }

    /// Fused real-space evaluation and k-point phase projection directly into reusable per-thread
    /// `bufs` (one [`Bloch`] per entry of `ks`), avoiding any intermediate `RealEntry` allocation,
    /// `HashMap` lookup, or per-point `translations_around` call.
    pub fn eval_k_subset(
        &self,
        grid: &PeriodicGrid<R>,
        pts: &[usize],
        ks: &[usize],
        need_gradient: bool,
        bufs: &mut Vec<Bloch<R>>,
        orb_scratch: &mut Vec<(usize, [R; 4])>,
    ) {
        let m = self.orbitals.len();
        let n = pts.len();
        if bufs.len() != ks.len() {
            bufs.clear();
            bufs.reserve(ks.len());
            for &ik in ks {
                bufs.push(Bloch::zeros(
                    self.kpoints[ik].fraction,
                    m,
                    n,
                    self.complex[ik],
                    need_gradient,
                ));
            }
        } else {
            for (buf, &ik) in bufs.iter_mut().zip(ks) {
                let complex = self.complex[ik];
                if buf.value.re.nrows() != m
                    || buf.value.re.ncols() != n
                    || buf.value.im.is_some() != complex
                    || (need_gradient && buf.gradient[0].re.ncols() != n)
                {
                    *buf = Bloch::zeros(self.kpoints[ik].fraction, m, n, complex, need_gradient);
                } else {
                    buf.fraction = self.kpoints[ik].fraction;
                    buf.clear();
                }
            }
        }
        let mut memo = RadialMemo::<R>::default();
        for (col, &g) in pts.iter().enumerate() {
            let p = grid.points[g];
            let base = col * m;
            for (at, shells) in self.atom_shells.iter().enumerate() {
                if self.by_atom[at].is_empty() {
                    continue;
                }
                let center = shells.center;
                let max_r2 = shells.max_radius * shells.max_radius;
                let phases_at = &self.atom_phases[at];
                for (ti, t) in self.atom_translations[at].iter().enumerate() {
                    let q = [p[0] - t.vector[0], p[1] - t.vector[1], p[2] - t.vector[2]];
                    let d2 = (q[0] - center[0]).powi(2)
                        + (q[1] - center[1]).powi(2)
                        + (q[2] - center[2]).powi(2);
                    if d2 > max_r2 {
                        continue;
                    }
                    orb_scratch.clear();
                    shells.evaluate_into(
                        &self.orbitals,
                        q,
                        d2,
                        need_gradient,
                        &mut memo,
                        |o, val| orb_scratch.push((o, val)),
                    );
                    if orb_scratch.is_empty() {
                        continue;
                    }
                    if need_gradient {
                        for (buf, &ik) in bufs.iter_mut().zip(ks) {
                            let (c, s) = phases_at[ik][ti];
                            let vr = buf.value.re.as_mut_slice();
                            let [g0, g1, g2] = &mut buf.gradient;
                            let (g0r, g1r, g2r) = (
                                g0.re.as_mut_slice(),
                                g1.re.as_mut_slice(),
                                g2.re.as_mut_slice(),
                            );
                            if let Some(vi) = buf.value.im.as_mut().map(|x| x.as_mut_slice()) {
                                let g0i = g0.im.as_mut().unwrap().as_mut_slice();
                                let g1i = g1.im.as_mut().unwrap().as_mut_slice();
                                let g2i = g2.im.as_mut().unwrap().as_mut_slice();
                                for &(o, val) in orb_scratch.iter() {
                                    let idx = base + o;
                                    vr[idx] += c * val[0];
                                    g0r[idx] += c * val[1];
                                    g1r[idx] += c * val[2];
                                    g2r[idx] += c * val[3];
                                    vi[idx] += s * val[0];
                                    g0i[idx] += s * val[1];
                                    g1i[idx] += s * val[2];
                                    g2i[idx] += s * val[3];
                                }
                            } else {
                                for &(o, val) in orb_scratch.iter() {
                                    let idx = base + o;
                                    vr[idx] += c * val[0];
                                    g0r[idx] += c * val[1];
                                    g1r[idx] += c * val[2];
                                    g2r[idx] += c * val[3];
                                }
                            }
                        }
                    } else {
                        for (buf, &ik) in bufs.iter_mut().zip(ks) {
                            let (c, s) = phases_at[ik][ti];
                            let vr = buf.value.re.as_mut_slice();
                            if let Some(vi) = buf.value.im.as_mut().map(|x| x.as_mut_slice()) {
                                for &(o, val) in orb_scratch.iter() {
                                    let idx = base + o;
                                    vr[idx] += c * val[0];
                                    vi[idx] += s * val[0];
                                }
                            } else {
                                for &(o, val) in orb_scratch.iter() {
                                    let idx = base + o;
                                    vr[idx] += c * val[0];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Read-only view of the k-points this table was built on.
    pub fn kpoints_slice(&self) -> &[KPoint] {
        &self.kpoints
    }

    /// Projects a [`RealChunk`] onto an arbitrary fractional k-point `frac`, writing into `buf`.
    pub fn project_fraction(&self, chunk: &RealChunk<R>, frac: [f64; 3], buf: &mut Bloch<R>) {
        let m = self.orbitals.len();
        let n = chunk.len;
        let complex = frac.iter().any(|v| v.abs() > 1e-12);
        let need_grad = chunk.need_gradient;
        if buf.value.re.nrows() != m
            || buf.value.re.ncols() != n
            || buf.value.im.is_some() != complex
            || (need_grad && buf.gradient[0].re.ncols() != n)
        {
            *buf = Bloch::zeros(frac, m, n, complex, need_grad);
        } else {
            buf.fraction = frac;
            buf.clear();
        }
        let phases: Vec<(R, R)> = chunk
            .translations
            .iter()
            .map(|tn| {
                let angle = 2.
                    * PI
                    * (frac[0] * tn[0] as f64 + frac[1] * tn[1] as f64 + frac[2] * tn[2] as f64);
                (R::constant(angle.cos()), R::constant(angle.sin()))
            })
            .collect();
        let val_re = buf.value.re.as_mut_slice();
        let mut val_im = buf.value.im.as_mut().map(|m| m.as_mut_slice());
        if need_grad {
            let [g0, g1, g2] = &mut buf.gradient;
            let (g0r, g1r, g2r) = (
                g0.re.as_mut_slice(),
                g1.re.as_mut_slice(),
                g2.re.as_mut_slice(),
            );
            let mut g0i = g0.im.as_mut().map(|m| m.as_mut_slice());
            let mut g1i = g1.im.as_mut().map(|m| m.as_mut_slice());
            let mut g2i = g2.im.as_mut().map(|m| m.as_mut_slice());
            for e in &chunk.entries {
                let (c, s) = phases[e.trans as usize];
                let idx = e.col as usize * m + e.orb as usize;
                val_re[idx] += c * e.val[0];
                g0r[idx] += c * e.val[1];
                g1r[idx] += c * e.val[2];
                g2r[idx] += c * e.val[3];
                if let Some(im) = val_im.as_deref_mut() {
                    im[idx] += s * e.val[0];
                }
                if let Some(im) = g0i.as_deref_mut() {
                    im[idx] += s * e.val[1];
                }
                if let Some(im) = g1i.as_deref_mut() {
                    im[idx] += s * e.val[2];
                }
                if let Some(im) = g2i.as_deref_mut() {
                    im[idx] += s * e.val[3];
                }
            }
        } else {
            for e in &chunk.entries {
                let (c, s) = phases[e.trans as usize];
                let idx = e.col as usize * m + e.orb as usize;
                val_re[idx] += c * e.val[0];
                if let Some(im) = val_im.as_deref_mut() {
                    im[idx] += s * e.val[0];
                }
            }
        }
    }

    /// Projects a [`RealChunk`] onto k-point `ik`, writing into `buf` (allocated or cleared).
    pub fn project_k(&self, chunk: &RealChunk<R>, ik: usize, buf: &mut Bloch<R>) {
        let m = self.orbitals.len();
        let n = chunk.len;
        let complex = self.complex[ik];
        let need_grad = chunk.need_gradient;
        if buf.value.re.nrows() != m
            || buf.value.re.ncols() != n
            || buf.value.im.is_some() != complex
            || (need_grad && buf.gradient[0].re.ncols() != n)
        {
            *buf = Bloch::zeros(self.kpoints[ik].fraction, m, n, complex, need_grad);
        } else {
            buf.fraction = self.kpoints[ik].fraction;
            buf.clear();
        }
        let frac = self.kpoints[ik].fraction;
        let phases: Vec<(R, R)> = chunk
            .translations
            .iter()
            .map(|tn| {
                let angle = 2.
                    * PI
                    * (frac[0] * tn[0] as f64 + frac[1] * tn[1] as f64 + frac[2] * tn[2] as f64);
                (R::constant(angle.cos()), R::constant(angle.sin()))
            })
            .collect();
        let val_re = buf.value.re.as_mut_slice();
        let mut val_im = buf.value.im.as_mut().map(|m| m.as_mut_slice());
        if need_grad {
            let [g0, g1, g2] = &mut buf.gradient;
            let (g0r, g1r, g2r) = (
                g0.re.as_mut_slice(),
                g1.re.as_mut_slice(),
                g2.re.as_mut_slice(),
            );
            let mut g0i = g0.im.as_mut().map(|m| m.as_mut_slice());
            let mut g1i = g1.im.as_mut().map(|m| m.as_mut_slice());
            let mut g2i = g2.im.as_mut().map(|m| m.as_mut_slice());
            for e in &chunk.entries {
                let (c, s) = phases[e.trans as usize];
                let idx = e.col as usize * m + e.orb as usize;
                val_re[idx] += c * e.val[0];
                g0r[idx] += c * e.val[1];
                g1r[idx] += c * e.val[2];
                g2r[idx] += c * e.val[3];
                if let Some(im) = val_im.as_deref_mut() {
                    im[idx] += s * e.val[0];
                }
                if let Some(im) = g0i.as_deref_mut() {
                    im[idx] += s * e.val[1];
                }
                if let Some(im) = g1i.as_deref_mut() {
                    im[idx] += s * e.val[2];
                }
                if let Some(im) = g2i.as_deref_mut() {
                    im[idx] += s * e.val[3];
                }
            }
        } else {
            for e in &chunk.entries {
                let (c, s) = phases[e.trans as usize];
                let idx = e.col as usize * m + e.orb as usize;
                val_re[idx] += c * e.val[0];
                if let Some(im) = val_im.as_deref_mut() {
                    im[idx] += s * e.val[0];
                }
            }
        }
    }

    /// Evaluates a single chunk `pts` for a single k-point `ik`.
    pub fn chunk(
        &self,
        grid: &PeriodicGrid<R>,
        ik: usize,
        pts: &[usize],
        need_gradient: bool,
    ) -> Bloch<R> {
        let mut bufs = Vec::with_capacity(1);
        let mut scratch = Vec::with_capacity(self.orbitals.len());
        self.eval_k_subset(grid, pts, &[ik], need_gradient, &mut bufs, &mut scratch);
        bufs.pop().unwrap()
    }

    /// The functions of k-point `ik` at the points of `grid`, any set of points: nothing is
    /// cached.
    pub(super) fn values_at(
        &self,
        ctx: &Context,
        grid: &PeriodicGrid<R>,
        ik: usize,
    ) -> Result<Bloch<R>> {
        build_single_k(
            ctx,
            &self.orbitals,
            &self.by_atom,
            &self.atom_centers,
            &self.radius,
            &self.largest,
            grid,
            &self.kpoints[ik],
        )
    }

    /// Materializes a full `m x n` [`Bloch`] for k-point `ik` on demand (cached when within
    /// budget or at Gamma). Used by Gamma-only hybrid/RI/response/realtime callers.
    pub fn full(&self, ctx: &Context, grid: &PeriodicGrid<R>, ik: usize) -> Arc<Bloch<R>> {
        if self.cache_allowed {
            return Arc::clone(self.cache[ik].get_or_init(|| {
                let built = build_single_k::<R>(
                    ctx,
                    &self.orbitals,
                    &self.by_atom,
                    &self.atom_centers,
                    &self.radius,
                    &self.largest,
                    grid,
                    &self.kpoints[ik],
                )
                .unwrap_or_else(|_| {
                    build_single_k_unreserved::<R>(
                        &self.orbitals,
                        &self.by_atom,
                        &self.atom_centers,
                        &self.radius,
                        &self.largest,
                        grid,
                        &self.kpoints[ik],
                    )
                });
                Arc::new(built)
            }));
        }
        Arc::new(build_single_k_unreserved::<R>(
            &self.orbitals,
            &self.by_atom,
            &self.atom_centers,
            &self.radius,
            &self.largest,
            grid,
            &self.kpoints[ik],
        ))
    }
}

/// Builds a single k-point's `Bloch<R>` directly into its output planes with zero intermediate
/// `columns` duplicate allocation, using tight per-point `translations_around(..., largest[at])`.
#[allow(clippy::too_many_arguments)]
fn build_single_k<R: GridReal>(
    ctx: &Context,
    orbitals: &[Orbital],
    by_atom: &[Vec<usize>],
    atom_centers: &[[f64; 3]],
    radius: &[f64],
    largest: &[f64],
    grid: &PeriodicGrid<R>,
    k: &KPoint,
) -> Result<Bloch<R>> {
    let m = orbitals.len();
    let n = grid.len();
    let planes = if is_complex(k) { 8 } else { 4 };
    let _memory = ctx.reserve(planes * m * n * std::mem::size_of::<R>())?;
    Ok(build_single_k_unreserved(
        orbitals,
        by_atom,
        atom_centers,
        radius,
        largest,
        grid,
        k,
    ))
}

fn build_single_k_unreserved<R: GridReal>(
    orbitals: &[Orbital],
    by_atom: &[Vec<usize>],
    atom_centers: &[[f64; 3]],
    _radius: &[f64],
    largest: &[f64],
    grid: &PeriodicGrid<R>,
    k: &KPoint,
) -> Bloch<R> {
    let m = orbitals.len();
    let n = grid.len();
    let complex = is_complex(k);
    let frac = k.fraction;
    let total = m * n;
    let mut val_re = vec![R::ZERO; total];
    let mut g0_re = vec![R::ZERO; total];
    let mut g1_re = vec![R::ZERO; total];
    let mut g2_re = vec![R::ZERO; total];
    let mut val_im = if complex {
        vec![R::ZERO; total]
    } else {
        vec![]
    };
    let mut g0_im = if complex {
        vec![R::ZERO; total]
    } else {
        vec![]
    };
    let mut g1_im = if complex {
        vec![R::ZERO; total]
    } else {
        vec![]
    };
    let mut g2_im = if complex {
        vec![R::ZERO; total]
    } else {
        vec![]
    };

    let step = (CHUNK * m).max(1);
    if m > 0 && n > 0 {
        let atom_shells =
            mandacaru_basis::shell::group_by_atom(orbitals, by_atom.len(), atom_centers);
        let (p_center, p_radius) = points_bounding_sphere(&grid.points);
        let atom_translations: Vec<Vec<Translation>> = (0..by_atom.len())
            .map(|at| {
                if by_atom[at].is_empty() || !largest[at].is_finite() || largest[at] <= 0.0 {
                    vec![]
                } else {
                    let center = atom_shells[at].center;
                    let delta = [
                        p_center[0] - center[0],
                        p_center[1] - center[1],
                        p_center[2] - center[2],
                    ];
                    grid.cell
                        .translations_around(delta, p_radius + largest[at] + 1e-6)
                }
            })
            .collect();
        if complex {
            let atom_phases: Vec<Vec<(R, R)>> = atom_translations
                .iter()
                .map(|ts| {
                    ts.iter()
                        .map(|t| {
                            let angle = 2.
                                * PI
                                * (frac[0] * t.n[0] as f64
                                    + frac[1] * t.n[1] as f64
                                    + frac[2] * t.n[2] as f64);
                            (R::constant(angle.cos()), R::constant(angle.sin()))
                        })
                        .collect()
                })
                .collect();
            val_re
                .par_chunks_mut(step)
                .zip(g0_re.par_chunks_mut(step))
                .zip(g1_re.par_chunks_mut(step))
                .zip(g2_re.par_chunks_mut(step))
                .zip(val_im.par_chunks_mut(step))
                .zip(g0_im.par_chunks_mut(step))
                .zip(g1_im.par_chunks_mut(step))
                .zip(g2_im.par_chunks_mut(step))
                .enumerate()
                .for_each(
                    |(chunk_idx, (((((((vr, x0r), x1r), x2r), vi), x0i), x1i), x2i))| {
                        let start = chunk_idx * CHUNK;
                        let count = vr.len() / m;
                        let mut memo = RadialMemo::<R>::default();
                        for local in 0..count {
                            let p = grid.points[start + local];
                            let base = local * m;
                            for (at, shells) in atom_shells.iter().enumerate() {
                                if by_atom[at].is_empty() {
                                    continue;
                                }
                                let center = shells.center;
                                let max_r2 = shells.max_radius * shells.max_radius;
                                for (ti, t) in atom_translations[at].iter().enumerate() {
                                    let q = [
                                        p[0] - t.vector[0],
                                        p[1] - t.vector[1],
                                        p[2] - t.vector[2],
                                    ];
                                    let d2 = (q[0] - center[0]).powi(2)
                                        + (q[1] - center[1]).powi(2)
                                        + (q[2] - center[2]).powi(2);
                                    if d2 > max_r2 {
                                        continue;
                                    }
                                    let (c, s) = atom_phases[at][ti];
                                    shells.evaluate_into(
                                        orbitals,
                                        q,
                                        d2,
                                        true,
                                        &mut memo,
                                        |o, v| {
                                            let idx = base + o;
                                            vr[idx] += c * v[0];
                                            x0r[idx] += c * v[1];
                                            x1r[idx] += c * v[2];
                                            x2r[idx] += c * v[3];
                                            vi[idx] += s * v[0];
                                            x0i[idx] += s * v[1];
                                            x1i[idx] += s * v[2];
                                            x2i[idx] += s * v[3];
                                        },
                                    );
                                }
                            }
                        }
                    },
                );
        } else {
            val_re
                .par_chunks_mut(step)
                .zip(g0_re.par_chunks_mut(step))
                .zip(g1_re.par_chunks_mut(step))
                .zip(g2_re.par_chunks_mut(step))
                .enumerate()
                .for_each(|(chunk_idx, (((vr, x0r), x1r), x2r))| {
                    let start = chunk_idx * CHUNK;
                    let count = vr.len() / m;
                    let mut memo = RadialMemo::<R>::default();
                    for local in 0..count {
                        let p = grid.points[start + local];
                        let base = local * m;
                        for (at, shells) in atom_shells.iter().enumerate() {
                            if by_atom[at].is_empty() {
                                continue;
                            }
                            let center = shells.center;
                            let max_r2 = shells.max_radius * shells.max_radius;
                            for t in &atom_translations[at] {
                                let q =
                                    [p[0] - t.vector[0], p[1] - t.vector[1], p[2] - t.vector[2]];
                                let d2 = (q[0] - center[0]).powi(2)
                                    + (q[1] - center[1]).powi(2)
                                    + (q[2] - center[2]).powi(2);
                                if d2 > max_r2 {
                                    continue;
                                }
                                shells.evaluate_into(orbitals, q, d2, true, &mut memo, |o, v| {
                                    let idx = base + o;
                                    vr[idx] += v[0];
                                    x0r[idx] += v[1];
                                    x1r[idx] += v[2];
                                    x2r[idx] += v[3];
                                });
                            }
                        }
                    }
                });
        }
    }

    let make = |re: Vec<R>, im: Vec<R>| Cx {
        re: DMatrix::from_vec(m, n, re),
        im: complex.then(|| DMatrix::from_vec(m, n, im)),
    };
    Bloch {
        fraction: k.fraction,
        value: make(val_re, val_im),
        gradient: [make(g0_re, g0_im), make(g1_re, g1_im), make(g2_re, g2_im)],
    }
}

/// The Bloch sums at every point for every k-point.
pub fn build<R: GridReal>(
    ctx: &Context,
    basis: &Basis,
    grid: &PeriodicGrid<R>,
    kpoints: &[KPoint],
) -> Result<Vec<Bloch<R>>> {
    build_orbitals(ctx, &basis.orbitals, grid, kpoints)
}

/// [`build`] of a list of orbitals (the auxiliary densities of a density fit have no basis).
/// Writes directly into the output `DMatrix` planes with no duplicate intermediate buffer.
pub fn build_orbitals<R: GridReal>(
    ctx: &Context,
    orbitals: &[Orbital],
    grid: &PeriodicGrid<R>,
    kpoints: &[KPoint],
) -> Result<Vec<Bloch<R>>> {
    let m = orbitals.len();
    let n = grid.len();
    let planes: usize = kpoints
        .iter()
        .map(|k| if is_complex(k) { 8 } else { 4 })
        .sum();
    let _memory = ctx.reserve(planes * m * n * std::mem::size_of::<R>())?;
    let atoms = grid.rules.len();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (o, orbital) in orbitals.iter().enumerate() {
        by_atom[orbital.atom].push(o);
    }
    let atom_centers: Vec<[f64; 3]> = (0..atoms)
        .map(|at| {
            by_atom[at]
                .first()
                .map_or(grid.rules[at].center, |&o| orbitals[o].center)
        })
        .collect();
    let radius: Vec<f64> = orbitals.iter().map(orbital_radius).collect();
    let largest: Vec<f64> = by_atom
        .iter()
        .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0., f64::max))
        .collect();
    let mut result = Vec::with_capacity(kpoints.len());
    for k in kpoints {
        result.push(build_single_k_unreserved::<R>(
            orbitals,
            &by_atom,
            &atom_centers,
            &radius,
            &largest,
            grid,
            k,
        ));
    }
    Ok(result)
}

/// Like [`build_orbitals`], evaluating ONLY the orbital values (no gradient planes): uses 4x less
/// peak RAM and skips all spatial derivative evaluations (used by RI auxiliary potentials).
pub fn build_orbitals_values<R: GridReal>(
    ctx: &Context,
    orbitals: &[Orbital],
    grid: &PeriodicGrid<R>,
    kpoints: &[KPoint],
) -> Result<Vec<Cx<R>>> {
    let m = orbitals.len();
    let n = grid.len();
    let planes: usize = kpoints
        .iter()
        .map(|k| if is_complex(k) { 2 } else { 1 })
        .sum();
    let _memory = ctx.reserve(planes * m * n * std::mem::size_of::<R>())?;
    let atoms = grid.rules.len();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (o, orbital) in orbitals.iter().enumerate() {
        by_atom[orbital.atom].push(o);
    }
    let atom_centers: Vec<[f64; 3]> = (0..atoms)
        .map(|at| {
            by_atom[at]
                .first()
                .map_or(grid.rules[at].center, |&o| orbitals[o].center)
        })
        .collect();
    let radius: Vec<f64> = orbitals.iter().map(orbital_radius).collect();
    let largest: Vec<f64> = by_atom
        .iter()
        .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0., f64::max))
        .collect();
    let atom_shells = mandacaru_basis::shell::group_by_atom(orbitals, atoms, &atom_centers);
    let cell = &grid.cell;
    let atom_translations: Vec<Vec<super::lattice::Translation>> = (0..atoms)
        .map(|at| {
            if by_atom[at].is_empty() {
                vec![]
            } else {
                let mut r_cell = 0.0_f64;
                for p in &grid.points {
                    let d = ((p[0] - atom_centers[at][0]).powi(2)
                        + (p[1] - atom_centers[at][1]).powi(2)
                        + (p[2] - atom_centers[at][2]).powi(2))
                    .sqrt();
                    if d > r_cell {
                        r_cell = d;
                    }
                }
                cell.translations_around([0.0; 3], largest[at] + r_cell)
            }
        })
        .collect();

    let mut result = Vec::with_capacity(kpoints.len());
    for k in kpoints {
        let complex = is_complex(k);
        let mut val_re = vec![R::ZERO; m * n];
        let mut val_im = if complex {
            vec![R::ZERO; m * n]
        } else {
            vec![]
        };
        if m > 0 && n > 0 {
            let step = CHUNK * m;
            if complex {
                let atom_phases: Vec<Vec<(R, R)>> = atom_translations
                    .iter()
                    .map(|ts| {
                        ts.iter()
                            .map(|t| {
                                let angle = 2.
                                    * PI
                                    * (0..3).map(|i| k.fraction[i] * t.n[i] as f64).sum::<f64>();
                                (R::constant(angle.cos()), R::constant(angle.sin()))
                            })
                            .collect()
                    })
                    .collect();
                val_re
                    .par_chunks_mut(step)
                    .zip(val_im.par_chunks_mut(step))
                    .enumerate()
                    .for_each(|(chunk_idx, (vr, vi))| {
                        let start = chunk_idx * CHUNK;
                        let count = vr.len() / m;
                        let mut memo = RadialMemo::<R>::default();
                        for local in 0..count {
                            let p = grid.points[start + local];
                            let base = local * m;
                            for (at, shells) in atom_shells.iter().enumerate() {
                                if by_atom[at].is_empty() {
                                    continue;
                                }
                                let center = shells.center;
                                let max_r2 = shells.max_radius * shells.max_radius;
                                for (ti, t) in atom_translations[at].iter().enumerate() {
                                    let q = [
                                        p[0] - t.vector[0],
                                        p[1] - t.vector[1],
                                        p[2] - t.vector[2],
                                    ];
                                    let d2 = (q[0] - center[0]).powi(2)
                                        + (q[1] - center[1]).powi(2)
                                        + (q[2] - center[2]).powi(2);
                                    if d2 > max_r2 {
                                        continue;
                                    }
                                    let (c, s) = atom_phases[at][ti];
                                    shells.evaluate_into(
                                        orbitals,
                                        q,
                                        d2,
                                        false,
                                        &mut memo,
                                        |o, v| {
                                            let idx = base + o;
                                            vr[idx] += c * v[0];
                                            vi[idx] += s * v[0];
                                        },
                                    );
                                }
                            }
                        }
                    });
            } else {
                val_re
                    .par_chunks_mut(step)
                    .enumerate()
                    .for_each(|(chunk_idx, vr)| {
                        let start = chunk_idx * CHUNK;
                        let count = vr.len() / m;
                        let mut memo = RadialMemo::<R>::default();
                        for local in 0..count {
                            let p = grid.points[start + local];
                            let base = local * m;
                            for (at, shells) in atom_shells.iter().enumerate() {
                                if by_atom[at].is_empty() {
                                    continue;
                                }
                                let center = shells.center;
                                let max_r2 = shells.max_radius * shells.max_radius;
                                for t in &atom_translations[at] {
                                    let q = [
                                        p[0] - t.vector[0],
                                        p[1] - t.vector[1],
                                        p[2] - t.vector[2],
                                    ];
                                    let d2 = (q[0] - center[0]).powi(2)
                                        + (q[1] - center[1]).powi(2)
                                        + (q[2] - center[2]).powi(2);
                                    if d2 > max_r2 {
                                        continue;
                                    }
                                    shells.evaluate_into(
                                        orbitals,
                                        q,
                                        d2,
                                        false,
                                        &mut memo,
                                        |o, v| {
                                            vr[base + o] += v[0];
                                        },
                                    );
                                }
                            }
                        }
                    });
            }
        }
        result.push(Cx {
            re: DMatrix::from_vec(m, n, val_re),
            im: complex.then(|| DMatrix::from_vec(m, n, val_im)),
        });
    }
    Ok(result)
}

/// The atomic ZORA kernel `1 / (1 - V / 2c^2)` at every point, `V` the superposed free-atom
/// potentials of the atoms and their lattice images (empty for a nonrelativistic basis).
pub fn zora_kernel<R: GridReal>(basis: &Basis, grid: &PeriodicGrid<R>) -> Vec<f64> {
    zora_kernel_sym(basis, grid, None)
}

/// [`zora_kernel`] exploiting space-group invariance when `sym` is present (evaluating only on
/// `sym.irr` and unfolding along the orbits).
pub fn zora_kernel_sym<R: GridReal>(
    basis: &Basis,
    grid: &PeriodicGrid<R>,
    sym: Option<&super::grid::Symmetric>,
) -> Vec<f64> {
    if basis.zora.is_empty() {
        return vec![];
    }
    // Precompute all periodic lattice images within `potential.radius()` of any grid point ONCE
    // per atom instead of calling `translations_around` `N_grid * N_atoms` times.
    let mut max_g_r = 0.0_f64;
    for p in &grid.points {
        let d = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        if d > max_g_r {
            max_g_r = d;
        }
    }
    let atom_imgs: Vec<(usize, f64, Vec<[f64; 3]>)> = basis
        .zora
        .iter()
        .enumerate()
        .filter_map(|(at, pot)| {
            let pot = pot.as_ref()?;
            let center = grid.rules[at].center;
            let c_norm =
                (center[0] * center[0] + center[1] * center[1] + center[2] * center[2]).sqrt();
            let r_search = pot.radius() + max_g_r + c_norm + 1e-6;
            let centers: Vec<[f64; 3]> = grid
                .cell
                .translations_around([0.0; 3], r_search)
                .into_iter()
                .map(|t| std::array::from_fn(|k| center[k] + t.vector[k]))
                .collect();
            Some((at, pot.radius() * pot.radius(), centers))
        })
        .collect();
    let eval_at = |g: usize| -> f64 {
        let p = grid.points[g];
        let mut v = 0.;
        for (at, r2_max, centers) in &atom_imgs {
            let Some(potential) = basis.zora[*at].as_ref() else {
                continue;
            };
            for &c in centers {
                let dx = p[0] - c[0];
                let dy = p[1] - c[1];
                let dz = p[2] - c[2];
                if dx * dx + dy * dy + dz * dz < *r2_max {
                    v += mandacaru_basis::zora_source(potential, p, c).0;
                }
            }
        }
        mandacaru_basis::zora_kernel(v)
    };
    if let Some(s) = sym {
        let irr: Vec<f64> = s.irr.par_iter().map(|&p| eval_at(p as usize)).collect();
        let mut out = vec![0.0_f64; grid.len()];
        for perm in &s.perm {
            for (i, &p) in s.irr.iter().enumerate() {
                out[perm[p as usize] as usize] = irr[i];
            }
        }
        return out;
    }
    (0..grid.len()).into_par_iter().map(eval_at).collect()
}

/// The gradient of the superposed free-atom potential (atoms and lattice images) at every point
/// (empty for a nonrelativistic basis): the field the spin-orbit operator `sigma . (grad K x p)`
/// reads through `grad K = k^2 grad V / (4 c^2)`.
pub fn zora_gradient<R: GridReal>(basis: &Basis, grid: &PeriodicGrid<R>) -> Vec<[f64; 3]> {
    if basis.zora.is_empty() {
        return vec![];
    }
    (0..grid.len())
        .into_par_iter()
        .map(|g| {
            let p = grid.points[g];
            let mut v = [0.; 3];
            for (at, potential) in basis.zora.iter().enumerate() {
                let Some(potential) = potential else { continue };
                let center = grid.rules[at].center;
                let delta: [f64; 3] = std::array::from_fn(|k| p[k] - center[k]);
                for t in grid.cell.translations_around(delta, potential.radius()) {
                    let c: [f64; 3] = std::array::from_fn(|k| center[k] + t.vector[k]);
                    let d = mandacaru_basis::zora_source(potential, p, c).1;
                    for k in 0..3 {
                        v[k] += d[k];
                    }
                }
            }
            v
        })
        .collect()
}
