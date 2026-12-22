//! Symmetry-averaged reciprocal aliases of a discrete periodic grid.
use super::{fft::frequency, invalid, SpatialGrid};
use crate::{finite, Buffer, Context, Reservation, Result};
use nalgebra::{Matrix3, Vector3};
use std::{
    collections::HashSet,
    f64::consts::PI,
    ops::{Add, Mul, Range, Sub},
};

/// `x` (FFT index units) moved by whole periods `n` into `[-n/2, n/2)`; a face
/// within 1e-9 reads as its lower side, so a zone-boundary image is read alike.
fn boxed(x: f64, n: f64) -> f64 {
    x - n * ((x + 0.5 * n + 1e-9) / n).floor()
}

fn key(w: &Matrix3<f64>) -> [i64; 9] {
    std::array::from_fn(|k| w[(k / 3, k % 3)].round() as i64)
}
/// Whether the integer matrix `w` (a map of lattice coordinates) carries the lattice onto itself
/// as an orthogonal operation, within the slack a mildly strained cell needs.
fn isometry(w: &Matrix3<f64>, cell: &Matrix3<f64>, inverse: &Matrix3<f64>) -> bool {
    if (w.determinant().abs() - 1.).abs() > 1e-9 {
        return false;
    }
    let r = cell * w * inverse;
    (r.transpose() * r - Matrix3::identity()).norm() <= 2e-2
}
fn allowed(
    w: &Matrix3<f64>,
    cell: &Matrix3<f64>,
    inverse: &Matrix3<f64>,
    shape: [usize; 3],
) -> bool {
    if !isometry(w, cell, inverse) {
        return false;
    }
    let Some(inverse) = w.try_inverse() else {
        return false;
    };
    let v = inverse.transpose();
    for i in 0..3 {
        for j in 0..3 {
            let nodes = w[(i, j)] * shape[i] as f64 / shape[j] as f64;
            let aliases = v[(i, j)] * shape[j] as f64 / shape[i] as f64;
            if (nodes - nodes.round()).abs() > 1e-9 || (aliases - aliases.round()).abs() > 1e-9 {
                return false;
            }
        }
    }
    true
}
/// The integer matrices with entries in `{-1, 0, 1}` that `accepts`, closed under products.
fn closure(accepts: &dyn Fn(&Matrix3<f64>) -> bool) -> Result<Vec<Matrix3<f64>>> {
    let mut group = Vec::new();
    let mut known = HashSet::new();
    for mut code in 0..3usize.pow(9) {
        let mut entries = [0.; 9];
        for value in &mut entries {
            *value = (code % 3) as f64 - 1.;
            code /= 3;
        }
        let w = Matrix3::from_row_slice(&entries);
        if accepts(&w) {
            known.insert(key(&w));
            group.push(w);
        }
    }
    loop {
        let n = group.len();
        for i in 0..n {
            for j in 0..n {
                let w = group[i] * group[j];
                if accepts(&w) && known.insert(key(&w)) {
                    if group.len() == 256 {
                        return Err(invalid(
                            "reciprocal symmetry closure exceeds 256 operations",
                        ));
                    }
                    group.push(w);
                }
            }
        }
        if group.len() == n {
            break;
        }
    }
    Ok(group)
}
struct Lattice {
    reciprocal: Matrix3<f64>,
    group: Vec<Matrix3<f64>>,
    operations: Vec<Matrix3<f64>>,
    _storage: Reservation,
}
fn lattice(ctx: &Context, grid: &SpatialGrid) -> Result<Lattice> {
    let shape = grid.index.shape();
    let cell = grid.step * Matrix3::from_diagonal(&Vector3::from_fn(|i, _| shape[i] as f64));
    let inverse = cell
        .try_inverse()
        .ok_or_else(|| invalid("singular reciprocal cell"))?;
    let reciprocal = inverse.transpose() * (2. * PI);
    // Cubic grids have at most 48 operations; a generous bound also covers
    // mildly strained/skew cells while preventing an unbounded closure.
    let _storage = ctx.reserve(256 * 512)?;
    let group = closure(&|w| allowed(w, &cell, &inverse, shape))?;
    let operations: Vec<_> = group
        .iter()
        .map(|w| {
            w.try_inverse()
                .map(|inv| inv.transpose())
                .ok_or_else(|| invalid("singular reciprocal symmetry operation"))
        })
        .collect::<Result<_>>()?;
    Ok(Lattice {
        reciprocal,
        group,
        operations,
        _storage,
    })
}

/// The point group of the Bravais lattice with the columns of `cell` as its vectors, as
/// orthogonal Cartesian matrices acting on column vectors (the identity included): the lattice
/// maps onto itself under each, within the slack of a mildly strained cell, which
/// the matrices then lose (polar factor). A rule that integrates over directions and is
/// invariant under these operations is invariant under the point group of any crystal on the
/// lattice, whatever its atoms and its k mesh. The identity is the first entry, exactly.
pub fn lattice_rotations(ctx: &Context, cell: &Matrix3<f64>) -> Result<Vec<Matrix3<f64>>> {
    let inverse = cell
        .try_inverse()
        .ok_or_else(|| invalid("singular lattice"))?;
    let _storage = ctx.reserve(256 * 512)?;
    let mut group = closure(&|w| isometry(w, cell, &inverse))?;
    let identity = key(&Matrix3::identity());
    let first = group
        .iter()
        .position(|w| key(w) == identity)
        .ok_or_else(|| invalid("the lattice group has no identity"))?;
    group.swap(0, first);
    group
        .iter()
        .map(|w| {
            if key(w) == identity {
                return Ok(Matrix3::identity());
            }
            let svd = (cell * w * inverse).svd(true, true);
            match (svd.u, svd.v_t) {
                (Some(u), Some(v_t)) => Ok(u * v_t),
                _ => Err(invalid("a lattice operation has no polar factor")),
            }
        })
        .collect()
}
/// Calls `visit(at, vectors)` for every flat grid index (C order) with the wave vectors whose
/// mean norm [`norms`] reports: the FFT-box vector alone when the grid's operations are signed
/// permutations, otherwise the image of the box vector under each operation of the lattice.
fn visit_norm_vectors(
    ctx: &Context,
    grid: &SpatialGrid,
    visit: &mut dyn FnMut(usize, &[Vector3<f64>]),
) -> Result<()> {
    let shape = grid.index.shape();
    let Lattice {
        reciprocal,
        group,
        operations,
        _storage,
    } = lattice(ctx, grid)?;
    let signed_permutations = operations
        .iter()
        .all(|v| (0..3).all(|i| (0..3).map(|j| v[(i, j)].abs()).sum::<f64>() == 1.));
    let mut vectors = Vec::with_capacity(group.len());
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let indices = [i, j, k];
                let m = Vector3::from_fn(|a, _| frequency(indices[a], shape[a]));
                vectors.clear();
                if signed_permutations {
                    vectors.push(reciprocal * m);
                } else {
                    for (w, v) in group.iter().zip(&operations) {
                        let image = v * m;
                        let wrapped = Vector3::from_fn(|a, _| {
                            let n = shape[a] as f64;
                            (image[a] + (shape[a] / 2) as f64).rem_euclid(n) - (shape[a] / 2) as f64
                        });
                        // v = w^-T, so v^-1 = w^T, exactly for integer operations.
                        vectors.push(reciprocal * (w.transpose() * wrapped));
                    }
                }
                visit((i * shape[1] + j) * shape[2] + k, &vectors);
            }
        }
    }
    Ok(())
}

pub fn norms(ctx: &Context, grid: &SpatialGrid) -> Result<Buffer<f64>> {
    let mut out = ctx.allocate::<f64>(grid.index.points())?;
    visit_norm_vectors(ctx, grid, &mut |at, vectors| {
        out.as_mut_slice()[at] = if vectors.len() == 1 {
            vectors[0].norm()
        } else {
            vectors.iter().map(|g| g.norm()).sum::<f64>() / vectors.len() as f64
        };
    })?;
    Ok(out)
}

/// `sum_i coefficient_i d norms_i / d eps_ab` (Bohr^-1 times the unit of `coefficient`), the
/// strain derivative of [`norms`] contracted with one weight per grid node. The strain
/// `x -> (1 + eps) x` moves a wave vector as `G -> (1 - eps^T) G`, so a norm moves as
/// `d |G| / d eps_ab = -G_a G_b / |G|` at each alias vector, and the mean norm's derivative is
/// the mean of these at the SAME alias vectors (the operations stay those of the reference
/// cell). `G = 0` contributes nothing.
pub fn norm_strain<S: crate::Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    coefficient: &[S],
) -> Result<[[S; 3]; 3]> {
    if coefficient.len() != grid.index.points() {
        return Err(invalid("one strain weight per grid node"));
    }
    if !coefficient.iter().all(|v| v.report().is_finite()) {
        return Err(invalid(
            "reciprocal norm weights must contain only finite values",
        ));
    }
    let mut out = [[S::ZERO; 3]; 3];
    visit_norm_vectors(ctx, grid, &mut |at, vectors| {
        let weight = coefficient[at];
        if weight == S::ZERO {
            return;
        }
        for g in vectors {
            let norm = g.norm();
            if norm > 0. {
                // The alias vectors are float64 geometry, rounded once into `S`.
                let scale = -weight / (S::constant(norm) * S::constant(vectors.len() as f64));
                for (a, row) in out.iter_mut().enumerate() {
                    for (b, entry) in row.iter_mut().enumerate() {
                        *entry += scale * S::constant(g[a]) * S::constant(g[b]);
                    }
                }
            }
        }
    })?;
    Ok(out)
}

/// Calls `each` with the vector (in units of the reciprocal basis) that each operation of the
/// grid's lattice picks for the frequency `q` (the FFT index plus the Bloch shift, in the same
/// units): `q` moved by the operation, wrapped into the FFT box, moved back. The operations
/// permute these vectors among the indices (`alias_vectors(V q)` is the same multiset moved by
/// `V`), so anything built as a mean over them is covariant under the grid's lattice group, which
/// a single wrap of `q` is not on a skewed grid or on a box edge.
fn alias_vectors(
    lattice: &Lattice,
    shape: [usize; 3],
    q: &Vector3<f64>,
    each: &mut dyn FnMut(Vector3<f64>),
) {
    for (w, v) in lattice.group.iter().zip(&lattice.operations) {
        let image = v * q;
        let wrapped = Vector3::from_fn(|a, _| boxed(image[a], shape[a] as f64));
        each(w.transpose() * wrapped);
    }
}

/// The distinct alias vectors of every grid index at one Bloch shift, with their weights (the
/// fraction of the lattice operations that pick each), `n + 1` offsets into the entries.
#[derive(Debug)]
pub struct ShiftedAliases {
    starts: Vec<usize>,
    vectors: Vec<[f64; 3]>,
    weights: Vec<f64>,
    _storage: Reservation,
}
impl ShiftedAliases {
    /// The vectors (units of the reciprocal basis) of the flat grid index `at` and their weights,
    /// which add up to one. An index no operation wraps has one vector, the plain `m + kappa`.
    pub fn of(&self, at: usize) -> (&[[f64; 3]], &[f64]) {
        let range = self.starts[at]..self.starts[at + 1];
        (&self.vectors[range.clone()], &self.weights[range])
    }
}

/// The alias vectors of every index of the grid at the Cartesian Bloch shift `k` (inverse Bohr),
/// the set [`bloch`] averages the squares of.
pub fn shifted_aliases(ctx: &Context, grid: &SpatialGrid, k: [f64; 3]) -> Result<ShiftedAliases> {
    finite(&k, "Bloch wave vector")?;
    let shape = grid.index.shape();
    let n = grid.index.points();
    let lattice = lattice(ctx, grid)?;
    let kappa = lattice
        .reciprocal
        .try_inverse()
        .ok_or_else(|| invalid("singular reciprocal cell"))?
        * Vector3::from(k);
    let count = lattice.operations.len() as f64;
    let storage = ctx.reserve(crate::product(&[n, 40])?)?;
    let mut starts = Vec::with_capacity(n + 1);
    let mut vectors: Vec<[f64; 3]> = Vec::with_capacity(n);
    let mut weights: Vec<f64> = Vec::with_capacity(n);
    for at in 0..n {
        let index = [
            at / (shape[1] * shape[2]),
            at / shape[2] % shape[1],
            at % shape[2],
        ];
        let q = Vector3::from_fn(|a, _| frequency(index[a], shape[a]) + kappa[a]);
        starts.push(vectors.len());
        let first = vectors.len();
        // The identity's alias leads: `q` wrapped into the box, the vector of the plain FFT.
        vectors.push(std::array::from_fn(|a| boxed(q[a], shape[a] as f64)));
        weights.push(0.);
        alias_vectors(&lattice, shape, &q, &mut |alias| {
            let same = (first..vectors.len())
                .find(|&j| (0..3).all(|a| (vectors[j][a] - alias[a]).abs() < 1e-7));
            match same {
                Some(j) => weights[j] += 1.,
                None => {
                    vectors.push(alias.into());
                    weights.push(1.);
                }
            }
        });
        // The counts of the operations that pick each alias, as fractions: an index that every
        // operation takes to the same vector weighs exactly one.
        for weight in &mut weights[first..] {
            *weight /= count;
        }
    }
    starts.push(vectors.len());
    Ok(ShiftedAliases {
        starts,
        vectors,
        weights,
        _storage: storage,
    })
}

/// Alias-averaged Bloch derivative symbols and kinetic-energy multipliers.
/// Cartesian k is in inverse Bohr. The mean square is retained separately
/// from the square of the mean vector, including on Nyquist faces.
pub struct BlochSymbols {
    pub vectors: Buffer<f64>,
    pub squares: Buffer<f64>,
}
pub fn bloch(ctx: &Context, grid: &SpatialGrid, k: [f64; 3]) -> Result<BlochSymbols> {
    finite(&k, "Bloch wave vector")?;
    let shape = grid.index.shape();
    let n = grid.index.points();
    let lattice = lattice(ctx, grid)?;
    let kappa = lattice
        .reciprocal
        .try_inverse()
        .ok_or_else(|| invalid("singular reciprocal cell"))?
        * Vector3::from(k);
    let mut vectors = ctx.allocate::<f64>(crate::product(&[3, n])?)?;
    let mut squares = ctx.allocate::<f64>(n)?;
    for at in 0..n {
        let index = [
            at / (shape[1] * shape[2]),
            at / shape[2] % shape[1],
            at % shape[2],
        ];
        let q = Vector3::from_fn(|a, _| frequency(index[a], shape[a]) + kappa[a]);
        let mut mean = Vector3::zeros();
        let mut mean_square = 0.;
        alias_vectors(&lattice, shape, &q, &mut |alias| {
            let wave = lattice.reciprocal * alias;
            mean += wave;
            mean_square += wave.norm_squared();
        });
        mean /= lattice.operations.len() as f64;
        squares.as_mut_slice()[at] = mean_square / lattice.operations.len() as f64;
        for a in 0..3 {
            vectors.as_mut_slice()[a * n + at] = mean[a];
        }
    }
    Ok(BlochSymbols { vectors, squares })
}

/// How many lattice operations the grid's alias average runs over. The strain derivatives hold
/// this set at the reference cell (a strained grid may keep fewer), so a caller that strains a
/// grid compares the two counts.
pub fn operation_count(ctx: &Context, grid: &SpatialGrid) -> Result<usize> {
    Ok(lattice(ctx, grid)?.group.len())
}

/// The lattice point operations V acting on FFT frequencies (m -> V m).
pub fn lattice_operations(ctx: &Context, grid: &SpatialGrid) -> Result<Vec<Matrix3<f64>>> {
    Ok(lattice(ctx, grid)?.operations)
}

/// The alias mean of the outer products `Q_a Q_b` of the vectors whose squares [`bloch`] averages,
/// `(6, n)` component-major in the order xx, yy, zz, yz, xz, xy (Bohr^-2). The strain derivative
/// of the mean square is `-2` times it: the mean of the products, not the product of the mean
/// vectors (`BlochSymbols::vectors`), which differ on the Nyquist faces; the first three rows
/// add up to `BlochSymbols::squares`.
pub fn bloch_outer(ctx: &Context, grid: &SpatialGrid, k: [f64; 3]) -> Result<Buffer<f64>> {
    finite(&k, "Bloch wave vector")?;
    let shape = grid.index.shape();
    let n = grid.index.points();
    let lattice = lattice(ctx, grid)?;
    let kappa = lattice
        .reciprocal
        .try_inverse()
        .ok_or_else(|| invalid("singular reciprocal cell"))?
        * Vector3::from(k);
    let mut out = ctx.allocate::<f64>(crate::product(&[6, n])?)?;
    let count = lattice.operations.len() as f64;
    for at in 0..n {
        let index = [
            at / (shape[1] * shape[2]),
            at / shape[2] % shape[1],
            at % shape[2],
        ];
        let q = Vector3::from_fn(|a, _| frequency(index[a], shape[a]) + kappa[a]);
        let mut sum = [0.; 6];
        alias_vectors(&lattice, shape, &q, &mut |alias| {
            let wave = lattice.reciprocal * alias;
            for (slot, (a, b)) in
                sum.iter_mut()
                    .zip([(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)])
            {
                *slot += wave[a] * wave[b];
            }
        });
        for (row, value) in sum.iter().enumerate() {
            out.as_mut_slice()[row * n + at] = value / count;
        }
    }
    Ok(out)
}

/// Reciprocal vectors of the grid's cell as the columns of a matrix (Bohr^-1).
pub fn reciprocal_cell(grid: &SpatialGrid) -> Result<Matrix3<f64>> {
    let shape = grid.index.shape();
    let cell = grid.step * Matrix3::from_diagonal(&Vector3::from_fn(|i, _| shape[i] as f64));
    Ok(cell
        .try_inverse()
        .ok_or_else(|| invalid("singular reciprocal cell"))?
        .transpose()
        * (2. * PI))
}

/// The FFT-box wave vector `B m` of the flat grid index `at` (C order).
pub fn box_vector(reciprocal: &Matrix3<f64>, shape: [usize; 3], at: usize) -> [f64; 3] {
    let index = [
        at / (shape[1] * shape[2]),
        at / shape[2] % shape[1],
        at % shape[2],
    ];
    (reciprocal * Vector3::from_fn(|a, _| frequency(index[a], shape[a]))).into()
}

/// The frequencies whose box wave vector an operation of the grid's lattice
/// does not carry onto the box vector of the image, with their other aliases.
/// Entries are sorted by `index`; each is one distinct (frequency, alias) pair
/// and `weights` is the fraction of the operations that pick it.
#[derive(Debug)]
pub struct AliasTable {
    pub index: Vec<usize>,
    pub vectors: Vec<[f64; 3]>,
    pub weights: Vec<f64>,
    _storage: Reservation,
}
impl AliasTable {
    pub fn len(&self) -> usize {
        self.index.len()
    }
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }
    /// Consecutive entry ranges of at most `most` entries, each ending where one
    /// frequency's entries end (a longer run stands alone), so `combine` can
    /// work one range at a time.
    pub fn blocks(&self, most: usize) -> Vec<Range<usize>> {
        let (mut out, mut start) = (Vec::new(), 0);
        while start < self.len() {
            let mut end = (start + most.max(1)).min(self.len());
            while end < self.len() && self.index[end] == self.index[end - 1] {
                end += 1;
            }
            out.push(start..end);
            start = end;
        }
        out
    }
    /// Mean over the aliases: `row[i] += sum w (f(alias) - f(box_i))` for the
    /// entries `range` (a range of `blocks`), `alias_values[k]` being the
    /// function at `vectors[range.start + k]`; `row` holds the box values.
    pub fn combine<T>(&self, row: &mut [T], range: Range<usize>, alias_values: &[T])
    where
        T: Copy + Add<Output = T> + Sub<Output = T> + Mul<f64, Output = T>,
    {
        self.combine_in::<f64, T>(row, range, alias_values)
    }

    /// [`Self::combine`] with the weights rounded once into the scalar `R` of the values: the
    /// whole update runs in `R` (at `f64` it is `combine`, operation for operation).
    pub fn combine_in<R: crate::Real, T>(
        &self,
        row: &mut [T],
        range: Range<usize>,
        alias_values: &[T],
    ) where
        T: Copy + Add<Output = T> + Sub<Output = T> + Mul<R, Output = T>,
    {
        let (mut last, mut base) = (usize::MAX, None);
        for (k, entry) in range.enumerate() {
            let at = self.index[entry];
            let current = match base {
                Some(b) if at == last => b,
                _ => {
                    last = at;
                    let b = row[at];
                    base = Some(b);
                    b
                }
            };
            row[at] = row[at] + (alias_values[k] - current) * R::constant(self.weights[entry]);
        }
    }
}

pub fn alias_table(ctx: &Context, grid: &SpatialGrid) -> Result<AliasTable> {
    let shape = grid.index.shape();
    let lattice = lattice(ctx, grid)?;
    let count = lattice.group.len() as f64;
    let moved = |at: usize, visit: &mut dyn FnMut(usize, [i64; 3])| {
        let index = [
            at / (shape[1] * shape[2]),
            at / shape[2] % shape[1],
            at % shape[2],
        ];
        let m = Vector3::from_fn(|a, _| frequency(index[a], shape[a]));
        for (w, v) in lattice.group.iter().zip(&lattice.operations) {
            let image = v * m;
            let wrap = Vector3::from_fn(|a, _| boxed(image[a], shape[a] as f64) - image[a]);
            if wrap.iter().any(|x| *x != 0.) {
                let alias = m + w.transpose() * wrap;
                visit(at, [0, 1, 2].map(|a| alias[a].round() as i64));
            }
        }
    };
    let points = grid.index.points();
    let mut raw = 0usize;
    for at in 0..points {
        moved(at, &mut |_, _| raw += 1);
    }
    let _scratch = ctx.reserve(crate::product(&[raw, 32])?)?;
    let mut entries: Vec<(usize, [i64; 3])> = Vec::new();
    entries
        .try_reserve_exact(raw)
        .map_err(|_| crate::Error::Allocation)?;
    for at in 0..points {
        moved(at, &mut |i, m| entries.push((i, m)));
    }
    entries.sort_unstable();
    let mut runs: Vec<(usize, [i64; 3], usize)> = Vec::new();
    for entry in entries {
        match runs.last_mut() {
            Some(last) if (last.0, last.1) == entry => last.2 += 1,
            _ => runs.push((entry.0, entry.1, 1)),
        }
    }
    let storage = ctx.reserve(crate::product(&[runs.len(), 40])?)?;
    let reciprocal = lattice.reciprocal;
    Ok(AliasTable {
        index: runs.iter().map(|r| r.0).collect(),
        vectors: runs
            .iter()
            .map(|r| (reciprocal * Vector3::from_fn(|a, _| r.1[a] as f64)).into())
            .collect(),
        weights: runs.iter().map(|r| r.2 as f64 / count).collect(),
        _storage: storage,
    })
}

/// A function of the wave vector on the grid's reciprocal set (C order), each
/// frequency's value the mean over the aliases the lattice operations pick.
/// A frequency every operation keeps inside the box is the plain `f(B m)`.
pub fn alias_mean<T>(
    ctx: &Context,
    grid: &SpatialGrid,
    function: impl Fn([f64; 3]) -> T,
) -> Result<Buffer<T>>
where
    T: Default + Copy + Add<Output = T> + Sub<Output = T> + Mul<f64, Output = T>,
{
    alias_mean_in::<f64, T>(ctx, grid, function)
}

/// [`alias_mean`] in the scalar `R`: the wave vectors (float64 geometry) and the alias weights
/// are rounded once into `R`, `function` and the averaging run in `R`. At `f64` it is
/// `alias_mean`, operation for operation.
pub fn alias_mean_in<R: crate::Real, T>(
    ctx: &Context,
    grid: &SpatialGrid,
    function: impl Fn([R; 3]) -> T,
) -> Result<Buffer<T>>
where
    T: Default + Copy + Add<Output = T> + Sub<Output = T> + Mul<R, Output = T>,
{
    let table = alias_table(ctx, grid)?;
    let b = reciprocal_cell(grid)?;
    let shape = grid.index.shape();
    let round = |v: [f64; 3]| v.map(R::constant);
    let mut out = ctx.allocate::<T>(grid.index.points())?;
    for (at, value) in out.as_mut_slice().iter_mut().enumerate() {
        *value = function(round(box_vector(&b, shape, at)));
    }
    let alias: Vec<T> = table.vectors.iter().map(|v| function(round(*v))).collect();
    table.combine_in::<R, T>(out.as_mut_slice(), 0..table.len(), &alias);
    Ok(out)
}

/// The box wave vectors averaged over the grid's lattice operations, `(3, n)`
/// component-major: the Nyquist planes of a signed-permutation lattice are
/// zeroed (the inversion averages `+-n/2`), a skewed one takes
/// `B (m + mean_V V^-1 (box(V m) - V m))`. Commutes with every operation.
pub fn symmetric_wavevectors(ctx: &Context, grid: &SpatialGrid) -> Result<Buffer<f64>> {
    symmetric_wavevectors_in::<f64>(ctx, grid)
}

/// [`symmetric_wavevectors`] stored in the scalar `R`: the vectors are a decision of the lattice
/// (the frequencies, their symmetrization and the cell), formed once and rounded once, as every
/// wave vector of the reciprocal fields is. For `R = f64` it is `symmetric_wavevectors`, bit for
/// bit.
pub fn symmetric_wavevectors_in<R: crate::Real>(
    ctx: &Context,
    grid: &SpatialGrid,
) -> Result<Buffer<R>> {
    let shape = grid.index.shape();
    let n = grid.index.points();
    let lattice = lattice(ctx, grid)?;
    let permutations = lattice
        .operations
        .iter()
        .all(|v| (0..3).all(|i| (0..3).map(|j| v[(i, j)].abs()).sum::<f64>() == 1.));
    let mut out = ctx.allocate::<R>(crate::product(&[3, n])?)?;
    for at in 0..n {
        let index = [
            at / (shape[1] * shape[2]),
            at / shape[2] % shape[1],
            at % shape[2],
        ];
        let mut m = Vector3::from_fn(|a, _| frequency(index[a], shape[a]));
        if permutations {
            for a in 0..3 {
                if 2. * m[a].abs() == shape[a] as f64 {
                    m[a] = 0.;
                }
            }
        } else {
            let mut shift = Vector3::zeros();
            for (w, v) in lattice.group.iter().zip(&lattice.operations) {
                let image = v * m;
                let wrap = Vector3::from_fn(|a, _| boxed(image[a], shape[a] as f64) - image[a]);
                shift += w.transpose() * wrap;
            }
            m += shift / lattice.group.len() as f64;
        }
        let wave = lattice.reciprocal * m;
        for a in 0..3 {
            out.as_mut_slice()[a * n + at] = R::constant(wave[a]);
        }
    }
    Ok(out)
}
