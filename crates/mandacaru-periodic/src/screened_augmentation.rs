//! The compensation charges of the pair densities of the periodic screened exact exchange.
//!
//! In PAW a pair density of two states is the smooth pair on the FFT grid plus the compensation
//! charges, one shape `g_a` per multipole channel `a = (atom, L, M)`:
//!
//! ```text
//! rho_{mu n}(r) = u_mu(k)^* u_n(q)(r) + sum_a Q^a_{mu n} g_a(r - R_atom)
//! Q^a_{mu n}   = sum_{ij} C(k)_{mu i} B_a[i, j] (C(q)^+ c_n)_j
//! ```
//!
//! `C(k)_{mu i} = <phi_mu(k) | p_i>` is the stored `projections` matrix, `B_a` the stored
//! compensation moments `Delta Q^{LM}_{ij}` (`blocks`, the matrices the Hartree term contracts
//! with the density: `q_a = tr(P B_a)`), and `c_n` the coefficients of the occupied state with the
//! square root of its occupation folded in. The Fourier component at `Q = q - k + G` is
//!
//! ```text
//! rho(Q) = e^{-i G.r0} DFT(G) / N  +  (1/Omega) sum_a Q^a hat_a(Q),   hat_a(Q) = 4 pi (-i)^L Y_LM F_L(|Q|) e^{-i Q.R}
//! ```
//!
//! and the grid code works with `N rho = DFT + sum_a Q^a T_a`, so [`Augmentation::pair_shapes`]
//! returns `T_a(G) = hat_a(Q) e^{+i G.r0} / dv`: the phase at `G` (the origin of the grid), the
//! transform at `Q` (the position of the atom). Its `Q = 0` entry is the unit-charge part:
//! the grid sum plus `sqrt(4 pi) Q^{00}` of a pair of normalized states integrates to their
//! overlap, which is the sum rule the tests gate.
//!
//! The one-center terms (`Delta W^SR`, `V`, the frozen semilocal exchange) are NOT here. They
//! plug in through [`OneCenter`].
//!
//! Two approximations are measured, not hidden. The shapes are
//! evaluated at the wrapped wave vector `Q` of each grid index, each alias with its own origin
//! phase, not averaged at one origin phase as the setup's `hats` are: that averaged form breaks
//! the exact translation invariance of `K` (the origin phase is at one alias, the atoms at the
//! others) and moves `K` by 2e-8 (Si) of itself. The tail of the shapes beyond the box (the
//! on-site `tail` of the Hartree `U`) is not added: 4e-9 of `K`, 4e-7 of the compensation's own
//! effect.
//!
//! An index has more than one wave vector where the operations of the grid's lattice
//! ([`reciprocal::shifted_aliases`]) pick more than one for it: `Q` moved by an operation,
//! wrapped into the box and moved back is not always `Q` wrapped. On a face of the box (where
//! `k_diff` has no fractional part along an axis of even size, the frequency `N/2` is its own
//! negative) either face alone breaks the reciprocity of the exchange (`tr(D1 K[D2]) = tr(D2
//! K[D1])`), since `hat(-Q) = hat(Q)^*` holds for the other face only; near the edge of a skewed
//! box (hexagonal, fcc) a single wrap is not moved by the operations onto the wrap of the image
//! index, which breaks the covariance of the exchange under the point group (wurtzite AlN with
//! HSE06: levels of related k-points 5.5e-9 Ha apart). Such an index takes the mean of its
//! aliases, each weighted by the fraction of the operations that pick it and with its own
//! origin phase `e^{+iG.r0}` at `G = Q - k_diff`, so that the translation invariance is kept
//! too. The aliases of an index move with the operations, and those of `-Q` at `-k_diff` are the
//! negatives of those of `Q` (the lattice group holds the inversion), so both properties hold by
//! construction. An index with one alias is evaluated as before, bit for bit.
mod strain;

pub use strain::ShapeStrain;

use super::{invalid, Crystal, KPoint};
use crate::{setup::shapes::Shapes, setup::shapes::Sites, setup::shapes::Transient};
use mandacaru_math::{reciprocal, Buffer, Context, Real, Result, C64};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// A float64 table value rounded once to the scalar `R` of the crystal that reads it.
pub(super) fn narrow<R: Real>(z: C64) -> Complex<R> {
    Complex::new(R::constant(z.re), R::constant(z.im))
}

/// What a one-center model adds to the exchange of the crystal, in the convention of the
/// grid part: every `K_s(k)` gains `C(k) O_s C(k)^+` and `energy` (Hartree, the fraction and the
/// constant included) is added to the exchange energy, so the Hamiltonian takes `-fraction K`.
/// The model works in the scalar `R` of the crystal; its on-site tables are float64 geometry
/// rounded once.
pub struct OneCenterTerms<R: Real = f64> {
    pub energy: R,
    /// `O_s`: `p x p` per spin channel, `2p x 2p` for the one block of a spinor.
    pub operators: Vec<DMatrix<Complex<R>>>,
}

/// What completes the exact exchange inside the PAW spheres, beyond the grid and the
/// compensation charges of [`Augmentation`]. A one-center model is a function of the projected
/// density, `P_s = sum_k w_k C(k)^+ D_s(k) C(k)` (`p x p`, the matrix `density` of the solver
/// contracts with `B_a`), and of nothing else: it sees all spin channels at once, since the
/// spheres' semilocal exchange couples them. It is `Sync`: the exchange of the target points
/// and of their states runs on the lanes of the layout, which share it.
pub trait OneCenter<R: Real = f64>: Sync {
    /// `projected[s]`: one matrix per spin channel as the solver stores it (a restricted
    /// crystal has one, holding both spins).
    fn collinear(&self, ctx: &Context, projected: &[Matrix<R>]) -> Result<OneCenterTerms<R>>;
    /// `projected`: the `2p x 2p` density of a spinor, the four spin blocks of `p x p`.
    fn spinor(&self, ctx: &Context, projected: &Matrix<R>) -> Result<OneCenterTerms<R>>;
}

/// The compensation charges of the pair densities of one crystal: where the atoms are (the
/// snapshot does not hold them) and the shape tables of its compensation radii. `R` is the scalar
/// of the crystal whose pair densities it completes.
pub struct Augmentation<'a, R: Real = f64> {
    sites: Sites<'a>,
    shapes: &'a Shapes,
    one_center: Option<&'a dyn OneCenter<R>>,
    reversal: Option<&'a [(usize, usize, f64)]>,
}

impl<'a, R: Real> Augmentation<'a, R> {
    /// `sites` must describe `crystal`: its channels are the stored moment blocks, in order,
    /// and its lattice is the cell of the grid.
    pub fn new(crystal: &Crystal<R>, sites: Sites<'a>, shapes: &'a Shapes) -> Result<Self> {
        sites.check()?;
        if sites.channels.len() != crystal.channels {
            return Err(invalid(format!(
                "the augmentation has {} channels, the crystal {}",
                sites.channels.len(),
                crystal.channels
            )));
        }
        let shape = crystal.grid.index.shape();
        let cell =
            crystal.grid.step * Matrix3::from_diagonal(&Vector3::from_fn(|i, _| shape[i] as f64));
        if (cell - sites.lattice).norm() > 1e-8 * cell.norm() {
            return Err(invalid(
                "the augmentation lattice is not the cell of the grid",
            ));
        }
        Ok(Self {
            sites,
            shapes,
            one_center: None,
            reversal: None,
        })
    }
    /// The same augmentation with a one-center model attached.
    pub fn with_one_center(mut self, model: &'a dyn OneCenter<R>) -> Self {
        self.one_center = Some(model);
        self
    }
    /// The same augmentation with the time reversal of the crystal's projectors, entries
    /// `(target, source, sign)`: `<p_target | psi_{-k}> = sign conj(<p_source | psi_k>)`. A
    /// time-reversal-halved mesh needs it to build the states at the missing `-k`.
    pub fn with_time_reversal(mut self, reversal: &'a [(usize, usize, f64)]) -> Self {
        self.reversal = Some(reversal);
        self
    }

    /// `<p | psi_{-k}>` from the output of [`Augmentation::project`] at `k`, every component.
    pub(super) fn reversed(
        &self,
        c: &Crystal<R>,
        projected: &[Complex<R>],
    ) -> Result<Vec<Complex<R>>> {
        let map = self.reversal.ok_or_else(|| {
            invalid("this augmentation carries no time reversal of its projectors")
        })?;
        reverse(map, c.p, projected)
    }

    /// The time reversal of the crystal's projectors, when attached.
    pub(super) fn reversal(&self) -> Option<&'a [(usize, usize, f64)]> {
        self.reversal
    }

    pub(super) fn one_center(&self) -> Option<&'a dyn OneCenter<R>> {
        self.one_center
    }
    /// The atoms, channels and cell the shapes are evaluated for.
    pub(super) fn sites(&self) -> &Sites<'a> {
        &self.sites
    }

    /// `T_a(G) = hat_a(Q) e^{+i G.r0} / dv`, `(channels, n)` row-major, for the pairs of two
    /// points whose wave vectors differ by `k_diff = q - k`. `Q` is the box vector of the grid
    /// index shifted by `k_diff` and wrapped into the FFT box, as the kernel's `Q` is; `G` is
    /// that `Q` minus `k_diff`. Rows are built in blocks reserved from the context and cached on
    /// `c.pair_shapes_cache` (spilling automatically to RAII temporary scratch files when total
    /// cached shapes exceed 128 MiB).
    pub fn pair_shapes(&self, c: &Crystal<R>, k_diff: [f64; 3]) -> Result<Buffer<Complex<R>>>
    where
        R: crate::real::PeriodicReal,
    {
        const PAIR_SHAPES_RAM_CAP: usize = 128 << 20;
        let key = k_diff.map(|v| (v * 1e9).round() as i64);
        if let Ok(cache) = c.pair_shapes_cache.lock() {
            if let Some(samples) = cache.get(&key) {
                let len = samples.len();
                let mut out = c.context.allocate::<Complex<R>>(len)?;
                if let Some(res) = R::resident(samples) {
                    out.as_mut_slice().copy_from_slice(res);
                } else {
                    let _ = R::rows(samples, 0, out.as_mut_slice())?;
                }
                return Ok(out);
            }
        }
        let out = self.shape_rows(c, k_diff, None)?;
        let len = out.as_slice().len();
        if len > 0 {
            let entry_bytes = len.saturating_mul(std::mem::size_of::<Complex<R>>());
            let ram_cap = PAIR_SHAPES_RAM_CAP.min(c.context.memory_limit() / 4);
            let existing = c.pair_shapes_cache.lock().map_or(0, |m| m.len());
            let spill = existing.saturating_add(1).saturating_mul(entry_bytes) > ram_cap;
            let stored = if spill {
                R::archived(&c.context, out.as_slice()).ok()
            } else {
                match c.context.allocate::<Complex<R>>(len) {
                    Ok(mut copy) => {
                        copy.as_mut_slice().copy_from_slice(out.as_slice());
                        Some(R::stored(copy))
                    }
                    Err(_) => R::archived(&c.context, out.as_slice()).ok(),
                }
            };
            if let (Some(samples), Ok(mut cache)) = (stored, c.pair_shapes_cache.lock()) {
                cache
                    .entry(key)
                    .or_insert_with(|| std::sync::Arc::new(samples));
            }
        }
        Ok(out)
    }

    /// `dT_a/dR_{atom(a)}^axis = -i Q_axis T_a`: the derivative of [`Augmentation::pair_shapes`]
    /// with respect to the center of the channel's atom, at the same wrapped `Q`.
    pub fn pair_shape_slopes(
        &self,
        c: &Crystal<R>,
        k_diff: [f64; 3],
        axis: usize,
    ) -> Result<Buffer<Complex<R>>> {
        if axis > 2 {
            return Err(invalid("a Cartesian axis is 0, 1 or 2"));
        }
        self.shape_rows(c, k_diff, Some(axis))
    }

    /// The rows of [`Augmentation::pair_shapes`], times `-i Q_axis` when `slope` names an axis.
    fn shape_rows(
        &self,
        c: &Crystal<R>,
        k_diff: [f64; 3],
        slope: Option<usize>,
    ) -> Result<Buffer<Complex<R>>> {
        let rows = self.sites.channels.len();
        let n = c.grid.index.points();
        let dv = c.grid.index.dv();
        let mut out = c.context.allocate::<Complex<R>>(rows * n)?;
        if rows == 0 {
            return Ok(out);
        }
        let b = reciprocal::reciprocal_cell(&c.grid)?;
        let aliases = reciprocal::shifted_aliases(&c.context, &c.grid, k_diff)?;
        // Per point of a block: the float64 rows of the transform and the same rows as the
        // scratch of the transform itself.
        let block = (Transient::of(&c.context).dense_bytes / (rows * 32 + 64 + 56)).max(1);
        let _scratch = c.context.reserve(mandacaru_math::product(&[
            block.min(n),
            rows * 32 + 64 + 56,
        ])?)?;
        let mut wide = vec![C64::default(); rows * block.min(n)];
        let mut vectors: Vec<[f64; 3]> = Vec::with_capacity(block.min(n));
        let mut phases: Vec<C64> = Vec::with_capacity(block.min(n));
        let mut faces: Vec<usize> = Vec::new();
        let kd = Vector3::from(k_diff);
        let phase_of = |q: &Vector3<f64>, weight: f64| {
            let g = q - kd;
            let angle = g[0] * c.grid.origin[0] + g[1] * c.grid.origin[1] + g[2] * c.grid.origin[2];
            C64::from_polar(weight / dv, angle)
        };
        for start in (0..n).step_by(block) {
            vectors.clear();
            phases.clear();
            faces.clear();
            let stop = (start + block).min(n);
            for at in start..stop {
                let (images, weights) = aliases.of(at);
                if images.len() > 1 {
                    faces.push(at);
                }
                let q = b * Vector3::from(images[0]);
                phases.push(phase_of(&q, weights[0]));
                vectors.push(q.into());
            }
            let width = stop - start;
            self.shapes
                .transforms(&self.sites, &vectors, &mut wide[..rows * width], width)?;
            for row in 0..rows {
                for (v, phase) in phases.iter().enumerate() {
                    let mut value = wide[row * width + v];
                    value *= phase;
                    if let Some(axis) = slope {
                        value *= C64::new(0., -vectors[v][axis]);
                    }
                    out.as_mut_slice()[row * n + start + v] = narrow(value);
                }
            }
            // The other images of the indices on a face, a few at a time.
            let mut pending: Vec<(usize, [f64; 3], C64)> = Vec::new();
            let flush =
                |pending: &mut Vec<(usize, [f64; 3], C64)>, out: &mut [Complex<R>]| -> Result<()> {
                    let width = pending.len();
                    let wave: Vec<[f64; 3]> = pending.iter().map(|p| p.1).collect();
                    let mut rows_of = vec![C64::default(); rows * width];
                    self.shapes
                        .transforms(&self.sites, &wave, &mut rows_of, width)?;
                    for row in 0..rows {
                        for (j, (at, q, phase)) in pending.iter().enumerate() {
                            let mut value = rows_of[row * width + j] * phase;
                            if let Some(axis) = slope {
                                value *= C64::new(0., -q[axis]);
                            }
                            out[row * n + at] += narrow::<R>(value);
                        }
                    }
                    pending.clear();
                    Ok(())
                };
            for &at in &faces {
                let (images, weights) = aliases.of(at);
                for (image, weight) in images.iter().zip(weights).skip(1) {
                    let q = b * Vector3::from(*image);
                    pending.push((at, q.into(), phase_of(&q, *weight)));
                    if pending.len() == (block / 2).max(1) {
                        flush(&mut pending, out.as_mut_slice())?;
                    }
                }
            }
            if !pending.is_empty() {
                flush(&mut pending, out.as_mut_slice())?;
            }
        }
        Ok(out)
    }

    /// `a_j = <p_j | psi>`, `C(q)^+ c` for every spin component of the coefficients `c`
    /// (`components * m`, the components of a spinor one after the other): `components * p`.
    pub fn project(
        &self,
        c: &Crystal<R>,
        source: &KPoint<R>,
        coefficients: &[Complex<R>],
    ) -> Vec<Complex<R>> {
        let (m, p) = (c.m, c.p);
        let mut out = vec![Complex::new(R::ZERO, R::ZERO); (coefficients.len() / m) * p];
        for (component, chunk) in coefficients.chunks(m).enumerate() {
            for i in 0..p {
                out[component * p + i] = (0..m)
                    .map(|mu| source.projections[(mu, i)].conj() * chunk[mu])
                    .sum();
            }
        }
        out
    }

    /// `Q^a_{mu n}` of one occupied state against every basis function of the target point:
    /// `(components * m) x channels`, row `component * m + mu`. `projected` is the output of
    /// [`Augmentation::project`] at the source point.
    pub fn moments(
        &self,
        c: &Crystal<R>,
        target: &KPoint<R>,
        projected: &[Complex<R>],
    ) -> DMatrix<Complex<R>> {
        let (m, p, channels) = (c.m, c.p, self.sites.channels.len());
        let components = projected.len() / p;
        let mut out = DMatrix::<Complex<R>>::zeros(components * m, channels);
        let mut by_channel = DMatrix::<Complex<R>>::zeros(p, channels);
        for component in 0..components {
            let a = &projected[component * p..(component + 1) * p];
            for channel in 0..channels {
                let block = &c.blocks.as_slice()[channel * p * p..(channel + 1) * p * p];
                for j in 0..p {
                    by_channel[(j, channel)] = (0..p).map(|i| block[j * p + i] * a[i]).sum();
                }
            }
            let rows = &target.projections * &by_channel;
            out.view_mut((component * m, 0), (m, channels))
                .copy_from(&rows);
        }
        out
    }
}

/// `out[target] = sign conj(a[source])` of every `p`-long component of `a`.
pub(super) fn reverse<R: Real>(
    map: &[(usize, usize, f64)],
    p: usize,
    a: &[Complex<R>],
) -> Result<Vec<Complex<R>>> {
    if map.len() != p {
        return Err(invalid(
            "the time reversal of the projectors does not cover the crystal's p",
        ));
    }
    let mut out = vec![Complex::new(R::ZERO, R::ZERO); a.len()];
    for (o, chunk) in out.chunks_mut(p).zip(a.chunks(p)) {
        for &(target, source, sign) in map {
            o[target] = chunk[source].conj() * R::constant(sign);
        }
    }
    Ok(out)
}

/// `row += sum_a moments[a] * shapes[a, :]`: the compensation charges of one pair, added to its
/// grid transform (`row` has `n` entries, `shapes` is [`Augmentation::pair_shapes`]).
pub fn add_compensation<R: Real>(
    row: &mut [Complex<R>],
    moments: &[Complex<R>],
    shapes: &[Complex<R>],
) {
    let n = row.len();
    for (a, &moment) in moments.iter().enumerate() {
        if moment == Complex::new(R::ZERO, R::ZERO) {
            continue;
        }
        for (value, shape) in row.iter_mut().zip(&shapes[a * n..(a + 1) * n]) {
            *value += moment * shape;
        }
    }
}
