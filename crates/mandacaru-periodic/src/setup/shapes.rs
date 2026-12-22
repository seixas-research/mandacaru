//! The compensation shapes of a crystal: the plain inputs the lattice sums take,
//! the transient-memory budget, the radial shape tables `F_L(q)` and the
//! channel transforms `4 pi (-i)^L Y_LM(G) F_L(|G|) exp(-i G.R)`.
use crate::invalid;
use crate::real::PeriodicReal;
use mandacaru_communications::Ranks;
use mandacaru_math::{
    angular, radial::integrate_in, special::spherical_bessel, storage::Precision, Context, Level,
    Real, Reservation, Result,
};
use mandacaru_paw::{multipole::shape_function, pseudize_tables::linspace};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex;
use std::{any::Any, collections::BTreeMap, f64::consts::PI, sync::Mutex};

/// Reciprocal radius (Bohr^-1) of the dense compensation sums.
pub const COMPENSATION_CUTOFF: f64 = 15.;

/// The radius of the dense reciprocal sums of ions of width `sigma`: [`COMPENSATION_CUTOFF`] or
/// where the ions' envelope is below 1e-10
/// ([`mandacaru_paw::local_split::ION_ENVELOPE_REACH`]), whichever is larger.
pub fn dense_cutoff(sigma: f64) -> f64 {
    COMPENSATION_CUTOFF.max(mandacaru_paw::local_split::ION_ENVELOPE_REACH / sigma)
}
/// A shape table spans at least this wave number, at this step.
pub const SHAPE_TABLE_MAX: f64 = 120.;
pub const SHAPE_TABLE_STEP: f64 = 0.01;
/// Radial points of the shape transforms and of the on-site integrals.
pub const SHAPE_POINTS: usize = 1201;

/// One atom: what the lattice sums need of its species.
#[derive(Clone, Copy, Debug)]
pub struct Atom {
    pub center: [f64; 3],
    pub charge: f64,
    pub compensation_radius: f64,
}
/// `(atom, L, M)` of one multipole channel.
pub type Channel = (usize, usize, i32);

/// The geometry of one cell: atoms, the channels in `sorted(multipole_blocks)`
/// order, the lattice vectors as COLUMNS (Bohr) and the Gaussian ion width.
#[derive(Clone, Copy)]
pub struct Sites<'a> {
    pub atoms: &'a [Atom],
    pub channels: &'a [Channel],
    pub lattice: Matrix3<f64>,
    pub sigma: f64,
}
impl Sites<'_> {
    pub fn check(&self) -> Result<()> {
        if !self.sigma.is_finite() || self.sigma <= 0. {
            return Err(invalid("the Gaussian ion width must be positive"));
        }
        if self.lattice.iter().any(|x| !x.is_finite()) || self.lattice.determinant().abs() < 1e-12 {
            return Err(invalid("the lattice must be finite and nonsingular"));
        }
        for atom in self.atoms {
            if atom.center.iter().any(|x| !x.is_finite())
                || !atom.charge.is_finite()
                || !(atom.compensation_radius.is_finite() && atom.compensation_radius > 0.)
            {
                return Err(invalid(
                    "atoms need finite centers and a positive compensation radius",
                ));
            }
        }
        // The Python crystal keeps the channels sorted; every consumer relies on it.
        if self.channels.windows(2).any(|w| w[0] >= w[1])
            || self
                .channels
                .iter()
                .any(|c| c.0 >= self.atoms.len() || c.2.unsigned_abs() as usize > c.1)
        {
            return Err(invalid(
                "channels must be distinct, sorted (atom, L, M) of known atoms",
            ));
        }
        Ok(())
    }
    pub fn volume(&self) -> f64 {
        self.lattice.determinant().abs()
    }
    /// Reciprocal vectors as columns (`2 pi A^-T`).
    pub fn reciprocal(&self) -> Result<Matrix3<f64>> {
        Ok(self
            .lattice
            .try_inverse()
            .ok_or_else(|| invalid("singular lattice"))?
            .transpose()
            * (2. * PI))
    }
}

/// The setup's transient memory: `min(limit / 16, 20 MiB)`, split into the
/// dense-sum block (8 of 20), the radial-transform chunk (8 of 20) and scratch.
///
/// The budget decides how many wave vectors a sum holds at a time (`chunk`), never where a
/// partial sum ends. A sum over the reciprocal lattice adds its terms in fixed units of
/// [`Transient::unit`] vectors, the units fixed by the problem (the unit's bytes are the constant
/// [`Transient::UNIT_BYTES`], the size of the block of a roomy context), and a smaller chunk only
/// cuts a unit into pieces over which the running sum of the unit is carried ([`Units`]).
#[derive(Clone, Copy, Debug)]
pub struct Transient {
    pub dense_bytes: usize,
    pub radial_bytes: usize,
}
impl Transient {
    /// The transient memory of a roomy context.
    const TOTAL_BYTES: usize = 20 << 20;
    /// The bytes of one unit of a dense sum, whatever the context's limit.
    pub const UNIT_BYTES: usize = Self::TOTAL_BYTES * 2 / 5;
    pub fn of(ctx: &Context) -> Self {
        let total = (ctx.memory_limit() / 16).min(Self::TOTAL_BYTES);
        Self {
            dense_bytes: total * 2 / 5,
            radial_bytes: total * 2 / 5,
        }
    }
    /// The vectors of one unit of a sum that holds `per_vector` bytes for each: a function of the
    /// problem alone.
    pub fn unit(per_vector: usize) -> usize {
        (Self::UNIT_BYTES / per_vector.max(1)).max(1)
    }
    /// The vectors this context's budget holds at a time of a sum that holds `per_vector` bytes for
    /// each: at most one unit.
    pub fn chunk(&self, per_vector: usize) -> usize {
        (self.dense_bytes / per_vector.max(1))
            .max(1)
            .min(Self::unit(per_vector))
    }
}

/// The cut of a stream of wave vectors into the fixed units of a sum: the vectors of a unit may
/// arrive in any number of pieces, and a sum that adds each term to a running sum of its unit
/// (carried across the pieces) and the unit's sum to its total when the unit closes groups its
/// additions by the problem, not by the size of the pieces.
pub struct Units {
    unit: usize,
    filled: usize,
}
impl Units {
    pub fn new(unit: usize) -> Self {
        Self {
            unit: unit.max(1),
            filled: 0,
        }
    }
    /// The next `count` vectors of the stream cut into pieces that each stay inside one unit: the
    /// range of each piece and whether it ends its unit.
    pub fn pieces(&mut self, count: usize) -> Vec<(std::ops::Range<usize>, bool)> {
        let mut pieces = Vec::new();
        let mut start = 0;
        while start < count {
            let take = (count - start).min(self.unit - self.filled);
            self.filled += take;
            let closes = self.filled == self.unit;
            if closes {
                self.filled = 0;
            }
            pieces.push((start..start + take, closes));
            start += take;
        }
        pieces
    }
    /// Whether vectors of a unit are waiting for its end: the last, short unit of a stream.
    pub fn open(&self) -> bool {
        self.filled > 0
    }
}

/// Every lattice vector `n . columns` of norm `<= radius` (`G = 0` kept unless
/// `skip_zero`), in blocks of at most `block` vectors, `n1` slowest.
pub fn visit_lattice(
    columns: &Matrix3<f64>,
    radius: f64,
    skip_zero: bool,
    block: usize,
    visit: &mut dyn FnMut(&[[f64; 3]]) -> Result<()>,
) -> Result<()> {
    let dual = columns
        .try_inverse()
        .ok_or_else(|| invalid("singular lattice"))?;
    let mut reach = [0i64; 3];
    for (a, r) in reach.iter_mut().enumerate() {
        let count = (radius * dual.row(a).norm()).ceil();
        if !count.is_finite() || count > 1e6 {
            return Err(mandacaru_math::Error::Overflow);
        }
        *r = count as i64;
    }
    let mut pending: Vec<[f64; 3]> = Vec::with_capacity(block.min(1 << 16));
    for i in -reach[0]..=reach[0] {
        for j in -reach[1]..=reach[1] {
            for k in -reach[2]..=reach[2] {
                let v = columns * Vector3::new(i as f64, j as f64, k as f64);
                if v.norm() > radius + 1e-12 || (skip_zero && v.norm_squared() == 0.) {
                    continue;
                }
                pending.push(v.into());
                if pending.len() == block {
                    visit(&pending)?;
                    pending.clear();
                }
            }
        }
    }
    if !pending.is_empty() {
        visit(&pending)?;
    }
    Ok(())
}

/// `F_L(q) = int_0^inf f(r) j_L(q r) r^2 dr` by the trapezoid rule on the table
/// `r`, for every `q`. The unit of work is one `q`: its integral is one serial sum over `r` and
/// no integral reads another, so the values do not depend on how the `q` are grouped or on which
/// lane forms them. The `q` are cut into tasks of rows of the Bessel matrix, run on the
/// context's lanes with one scratch each; the scratch of every lane together is reserved from the
/// context within `chunk_bytes` (a limit too small for one row raises `Budget`).
pub fn radial_transform<R: Real + std::iter::Sum>(
    ctx: &Context,
    r: &[R],
    values: &[R],
    l: usize,
    q: &[R],
    chunk_bytes: usize,
) -> Result<Vec<R>> {
    if q.is_empty() {
        return Ok(Vec::new());
    }
    let per_row = std::mem::size_of::<R>() * r.len().max(1);
    let lanes = ctx
        .lanes(Level::Threads, q.len())
        .min((chunk_bytes / per_row).max(1));
    let rows = (chunk_bytes / lanes / per_row).clamp(1, q.len());
    let tasks = q.len().div_ceil(rows);
    let lanes = lanes.min(tasks);
    let mut scratch = (0..lanes)
        .map(|_| ctx.allocate::<R>(rows * r.len()))
        .collect::<Result<Vec<_>>>()?;
    let weighted: Vec<R> = r.iter().zip(values).map(|(r, v)| *v * *r * *r).collect();
    let parts = ctx.map_tasks(Level::Threads, &mut scratch, tasks, |scratch, task| {
        let chunk = &q[task * rows..((task + 1) * rows).min(q.len())];
        for (row, &x) in scratch.as_mut_slice().chunks_mut(r.len()).zip(chunk) {
            for ((cell, &radius), &w) in row.iter_mut().zip(r).zip(&weighted) {
                *cell = spherical_bessel(l as i32, x * radius) * w;
            }
        }
        scratch
            .as_slice()
            .chunks(r.len())
            .take(chunk.len())
            .map(|row| integrate_in(r, row))
            .collect::<Result<Vec<R>>>()
    })?;
    Ok(parts.into_iter().flatten().collect())
}

/// `F_L(q)` of one shape on a smooth C^2 not-a-knot cubic spline table, in the scalar `R`.
#[derive(Clone, Debug)]
pub struct ShapeTable<R: Real = f64> {
    pub q: Vec<R>,
    pub f: Vec<R>,
    m: Vec<R>,
}

/// The process-wide shape tables, one set per scalar: `(float32?, radius key, L)`. A table is
/// stored type-erased and read back as the scalar of the caller.
type SharedTables = BTreeMap<(bool, i64, usize), Box<dyn Any + Send>>;
static CACHED_SHAPE_TABLES: Mutex<Option<SharedTables>> = Mutex::new(None);

pub fn clear_shape_cache() {
    if let Ok(mut lock) = CACHED_SHAPE_TABLES.lock() {
        if let Some(map) = lock.as_mut() {
            map.clear();
        }
    }
}
impl<R: Real> ShapeTable<R> {
    fn build(q: Vec<R>, f: Vec<R>) -> Self {
        let n = q.len();
        let mut m = vec![R::ZERO; n];
        if n >= 4 {
            let mut upper = vec![R::ZERO; n];
            mandacaru_math::spline::compute_not_a_knot_second_derivatives(
                &q, &f, &mut m, &mut upper,
            );
        }
        Self { q, f, m }
    }

    /// Cubic spline value clamped outside the table.
    pub fn at(&self, x: R) -> R {
        let n = self.q.len();
        if x <= self.q[0] {
            return self.f[0];
        }
        if x >= self.q[n - 1] {
            return self.f[n - 1];
        }
        mandacaru_math::spline::eval_cubic(&self.q, &self.f, &self.m, x).0
    }
    /// `d at / dx`: the smooth C^1 derivative of the cubic spline inside the table
    /// (zero outside `[q[0], q[n - 1]]`).
    pub fn slope(&self, x: R) -> R {
        let n = self.q.len();
        if x <= self.q[0] || x >= self.q[n - 1] {
            return R::ZERO;
        }
        mandacaru_math::spline::eval_cubic(&self.q, &self.f, &self.m, x).1
    }
}

/// The shape tables of a crystal's channels, built once per (radius, L).
pub struct Shapes<R: Real = f64> {
    tables: BTreeMap<(i64, usize), ShapeTable<R>>,
    top: f64,
    _storage: Reservation,
}
fn key(radius: f64, l: usize) -> (i64, usize) {
    ((radius * 1e12).round() as i64, l)
}
impl Shapes<f64> {
    /// Reuse precomputed shape tables, preserving their exact interpolation nodes.
    pub fn from_tables(
        ctx: &Context,
        sites: &Sites,
        source: Vec<(f64, usize, Vec<f64>, Vec<f64>)>,
    ) -> Result<Self> {
        sites.check()?;
        let mut tables = BTreeMap::new();
        let mut bytes = 0usize;
        let mut top = f64::INFINITY;
        for (radius, l, q, f) in source {
            if !(radius.is_finite() && radius > 0.)
                || q.len() < 2
                || q.len() != f.len()
                || q.iter().chain(&f).any(|v| !v.is_finite())
                || q.windows(2).any(|v| v[0] >= v[1])
                || q[0] > 0.
            {
                return Err(invalid("invalid compensation shape table"));
            }
            bytes = bytes
                .checked_add(mandacaru_math::product(&[q.len(), 16])?)
                .ok_or(mandacaru_math::Error::Overflow)?;
            if let Some(&last) = q.last() {
                top = top.min(last);
            }
            if tables
                .insert(key(radius, l), ShapeTable::build(q, f))
                .is_some()
            {
                return Err(invalid("duplicate compensation shape table"));
            }
        }
        for &(atom, l, _) in sites.channels {
            if !tables.contains_key(&key(sites.atoms[atom].compensation_radius, l)) {
                return Err(invalid("missing compensation shape table"));
            }
        }
        if tables.is_empty() {
            top = SHAPE_TABLE_MAX;
        }
        let storage = ctx.reserve(bytes)?;
        Ok(Self {
            tables,
            top,
            _storage: storage,
        })
    }
    /// Tables on `[0, max(q_max, 15, 120)]` at step 0.01 for every distinct
    /// (radius, L) of the channels.
    pub fn new(ctx: &Context, sites: &Sites, q_max: f64) -> Result<Self> {
        Self::new_on(Ranks::whole(), ctx, sites, q_max)
    }

    /// [`Shapes::new_on_in`] in float64.
    pub(crate) fn new_on(
        ranks: Ranks<'_>,
        ctx: &Context,
        sites: &Sites,
        q_max: f64,
    ) -> Result<Self> {
        Self::new_on_in(ranks, ctx, sites, q_max)
    }
}

impl<R: PeriodicReal> Shapes<R> {
    /// [`Shapes::new`] in the scalar `R`.
    pub fn new_in(ctx: &Context, sites: &Sites, q_max: f64) -> Result<Self> {
        Self::new_on_in(Ranks::whole(), ctx, sites, q_max)
    }

    /// [`Shapes::new`] in the scalar `R`, formed by the ranks of a group together: a rank evaluates a contiguous
    /// block of the wave numbers of each table (every wave number is an integral of its own, so
    /// the table is the one-process table by bits) and receives the others'. A group does not
    /// read or write the process-wide cache of tables: its ranks are separate processes under MPI
    /// and would not share it, and a table of the cache is no evidence of what the ranks form.
    /// Collective on a group.
    pub(crate) fn new_on_in(
        ranks: Ranks<'_>,
        ctx: &Context,
        sites: &Sites,
        q_max: f64,
    ) -> Result<Self> {
        sites.check()?;
        let top = q_max.max(COMPENSATION_CUTOFF).max(SHAPE_TABLE_MAX);
        let points = (top / SHAPE_TABLE_STEP) as usize + 1;
        // The wave numbers and the radial mesh are float64 geometry, rounded once into `R`.
        let q: Vec<R> = linspace(0., top, points)
            .into_iter()
            .map(R::constant)
            .collect();
        let mut tables = BTreeMap::new();
        let mut distinct: Vec<(f64, usize)> = Vec::new();
        for &(atom, l, _) in sites.channels {
            let radius = sites.atoms[atom].compensation_radius;
            if !distinct.iter().any(|d| key(d.0, d.1) == key(radius, l)) {
                distinct.push((radius, l));
            }
        }
        let storage = ctx.reserve(mandacaru_math::product(&[
            distinct.len(),
            points,
            2 * std::mem::size_of::<R>(),
        ])?)?;

        let mut needed: Vec<(f64, usize)> = Vec::new();
        if !ranks.is_whole() {
            needed = distinct.clone();
        } else if let Ok(mut cache_guard) = CACHED_SHAPE_TABLES.lock() {
            let cache = cache_guard.get_or_insert_with(BTreeMap::new);
            for &(radius, l) in &distinct {
                let k = key(radius, l);
                let held = cache
                    .get(&(R::PRECISION == Precision::Float32, k.0, k.1))
                    .and_then(|table| table.downcast_ref::<ShapeTable<R>>());
                if let Some(cached) = held {
                    if cached.q.last().map_or(0.0, |v| v.report()) >= top - 1e-9 {
                        tables.insert(k, cached.clone());
                        continue;
                    }
                }
                needed.push((radius, l));
            }
        } else {
            needed = distinct.clone();
        }

        if !needed.is_empty() {
            let _stage = ctx.stage("shape tables");
            let mut newly_computed = Vec::new();
            for (radius, l) in needed {
                let r: Vec<R> = linspace(0., radius, SHAPE_POINTS)
                    .into_iter()
                    .map(R::constant)
                    .collect();
                let shape = shape_function(&r, R::constant(radius), l)?;
                let bytes = Transient::of(ctx).radial_bytes;
                let f = if ranks.is_whole() {
                    radial_transform(ctx, &r, &shape, l, &q, bytes)?
                } else {
                    let own = ranks.block(0..q.len());
                    let part = radial_transform(ctx, &r, &shape, l, &q[own], bytes)?;
                    let _joined = ranks.hold(q.len())?;
                    let shared = ranks.exchange(&part)?;
                    drop(part);
                    shared.parts().concat()
                };
                let table = ShapeTable::build(q.clone(), f);
                newly_computed.push((key(radius, l), table));
            }
            if !ranks.is_whole() {
                for (k, table) in newly_computed {
                    tables.insert(k, table);
                }
            } else if let Ok(mut cache_guard) = CACHED_SHAPE_TABLES.lock() {
                let cache = cache_guard.get_or_insert_with(BTreeMap::new);
                for (k, table) in newly_computed {
                    cache.insert(
                        (R::PRECISION == Precision::Float32, k.0, k.1),
                        Box::new(table.clone()),
                    );
                    tables.insert(k, table);
                }
            } else {
                for (k, table) in newly_computed {
                    tables.insert(k, table);
                }
            }
        }

        Ok(Self {
            tables,
            top,
            _storage: storage,
        })
    }
}

impl<R: Real> Shapes<R> {
    /// Largest wave number the tables cover; a transform beyond it raises.
    pub fn top(&self) -> f64 {
        self.top
    }
    pub fn table(&self, radius: f64, l: usize) -> Result<&ShapeTable<R>> {
        self.tables
            .get(&key(radius, l))
            .ok_or_else(|| invalid("no shape table for this (radius, L)"))
    }
    /// `8 int_cutoff^inf F_L(q)^2 dq` on the table, trapezoid: the on-site
    /// self-energy of a unit `g_L Y_LM` beyond the dense sum's cutoff.
    pub fn tail(&self, radius: f64, l: usize, cutoff: f64) -> Result<R>
    where
        R: std::iter::Sum,
    {
        let table = self.table(radius, l)?;
        let cutoff = R::constant(cutoff);
        let from = table.q.partition_point(|v| *v < cutoff);
        let squares: Vec<R> = table.f[from..].iter().map(|f| *f * *f).collect();
        Ok(R::constant(8.) * integrate_in(&table.q[from..], &squares)?)
    }

    /// Every channel's compensation shape at `vectors`:
    /// `out[row * stride + v] = 4 pi (-i)^L Y_LM(G^) F_L(|G|) exp(-i G.R_atom)`.
    pub fn transforms(
        &self,
        sites: &Sites,
        vectors: &[[f64; 3]],
        out: &mut [Complex<R>],
        stride: usize,
    ) -> Result<()> {
        self.evaluate(sites, vectors, out, stride, false)
    }

    /// The gradient of [`Shapes::transforms`] with respect to the wave vector at a FIXED atom
    /// phase: `out[(row * 3 + b) * stride + v] = exp(-i G.R) d/dG_b [4 pi (-i)^L Y_LM(G^) F_L(|G|)]`,
    /// the radial part through [`ShapeTable::slope`] (the interpolant the shapes use, not the
    /// transform it tabulates). Zero at `G = 0`, where `L > 0` shapes have a direction-dependent
    /// slope that the strain derivative `-G_a d_b` multiplies by zero.
    ///
    /// Under the strain `x -> (1 + eps) x`, `G -> (1 - eps^T) G` and `G.R` is invariant, so the
    /// strain derivative of a shape is `d shape / d eps_ab = -G_a out[b]`.
    pub fn transform_gradients(
        &self,
        sites: &Sites,
        vectors: &[[f64; 3]],
        out: &mut [Complex<R>],
        stride: usize,
    ) -> Result<()> {
        self.evaluate(sites, vectors, out, stride, true)
    }

    fn evaluate(
        &self,
        sites: &Sites,
        vectors: &[[f64; 3]],
        out: &mut [Complex<R>],
        stride: usize,
        gradient: bool,
    ) -> Result<()> {
        let channels = sites.channels;
        let mut radial = Vec::new();
        let mut radial_keys: Vec<(i64, usize)> = Vec::new();
        for &(atom, l, _) in channels {
            let k = key(sites.atoms[atom].compensation_radius, l);
            if !radial_keys.contains(&k) {
                radial_keys.push(k);
                radial.push(self.table(sites.atoms[atom].compensation_radius, l)?);
            }
        }
        let mut lm: Vec<(usize, i32)> = Vec::new();
        for &(_, l, m) in channels {
            if !lm.contains(&(l, m)) {
                lm.push((l, m));
            }
        }
        let lm_of: Vec<usize> = channels
            .iter()
            .map(|&(_, l, m)| {
                lm.iter()
                    .position(|e| *e == (l, m))
                    .ok_or_else(|| invalid("missing (l, m) entry in shape table"))
            })
            .collect::<Result<_>>()?;
        let shape_of: Vec<usize> = channels
            .iter()
            .map(|&(atom, l, _)| {
                let k = key(sites.atoms[atom].compensation_radius, l);
                radial_keys
                    .iter()
                    .position(|e| *e == k)
                    .ok_or_else(|| invalid("missing radial shape key"))
            })
            .collect::<Result<_>>()?;
        let zero = Complex::new(R::ZERO, R::ZERO);
        let (mut harmonic, mut shape, mut phase) = (
            vec![zero; lm.len()],
            vec![R::ZERO; radial.len()],
            vec![zero; sites.atoms.len()],
        );
        let (mut harmonic_slope, mut shape_slope) =
            (vec![[zero; 3]; lm.len()], vec![R::ZERO; radial.len()]);
        // The wave vectors and the atom centers are float64 geometry, rounded once into `R`.
        let centers: Vec<[R; 3]> = sites
            .atoms
            .iter()
            .map(|atom| atom.center.map(R::constant))
            .collect();
        let top = R::constant(self.top);
        let four_pi = R::constant(4. * PI);
        let units = [
            Complex::new(R::ONE, R::ZERO),
            Complex::new(R::ZERO, -R::ONE),
            Complex::new(-R::ONE, R::ZERO),
            Complex::new(R::ZERO, R::ONE),
        ];
        for (v, g) in vectors.iter().enumerate() {
            let g = g.map(R::constant);
            let norm = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
            if norm > top {
                return Err(invalid(format!(
                    "wave number {} is beyond the shape tables ({}); build them with a larger q_max",
                    norm.report(),
                    self.top
                )));
            }
            // The zero vector reads as +x, as the spherical coordinates of the
            // oracle do; every L > 0 shape vanishes there.
            let direction = if norm > R::ZERO {
                [g[0] / norm, g[1] / norm, g[2] / norm]
            } else {
                [R::ONE, R::ZERO, R::ZERO]
            };
            for (value, &(l, m)) in harmonic.iter_mut().zip(&lm) {
                *value = angular::complex(l, m, direction);
            }
            for (value, table) in shape.iter_mut().zip(&radial) {
                *value = table.at(norm);
            }
            if gradient {
                for (value, &(l, m)) in harmonic_slope.iter_mut().zip(&lm) {
                    *value = angular::complex_gradient(l, m, g);
                }
                for (value, table) in shape_slope.iter_mut().zip(&radial) {
                    *value = table.slope(norm);
                }
            }
            for (value, center) in phase.iter_mut().zip(&centers) {
                let angle = -(g[0] * center[0] + g[1] * center[1] + g[2] * center[2]);
                *value = Complex::new(angle.cos(), angle.sin());
            }
            for (row, &(atom, l, _)) in channels.iter().enumerate() {
                let (h, s) = (harmonic[lm_of[row]], shape[shape_of[row]]);
                let unit = units[l % 4];
                if !gradient {
                    out[row * stride + v] = unit * h * phase[atom] * (four_pi * s);
                    continue;
                }
                for b in 0..3 {
                    // d(F Y)/dG_b = F' G^_b Y + F dY/dG_b; the direction gradient carries 1/|G|.
                    let radial_part = if norm > R::ZERO {
                        h * (shape_slope[shape_of[row]] * g[b] / norm)
                    } else {
                        zero
                    };
                    let angular_part = harmonic_slope[lm_of[row]][b] * s;
                    out[(row * 3 + b) * stride + v] =
                        unit * (radial_part + angular_part) * phase[atom] * four_pi;
                }
            }
        }
        Ok(())
    }
}
