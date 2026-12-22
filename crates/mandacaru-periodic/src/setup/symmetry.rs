//! The space-group operations the grid and the k-mesh carry. The detection
//! (`space_group::detect`, the one owner of the tolerances, the lattice convention and the moment
//! filter) runs on the species and the moments; here an operation is kept when the detection keeps
//! it, maps grid nodes onto grid nodes, and, for the k-reduction, maps the mesh onto itself.
//! Kept operations stay in the factored form of `Operations` (one atom map per
//! distinct rotation and per pure translation), so no `n_ops x n_atoms` table is
//! built here. The grid is no exception: an operation moves the grid nodes by the affine
//! [`NodeMap`] of `Symmetry::node_map` (a 120-byte record), and the setup that assembles the
//! crystal keeps one per kept operation; the images are computed where a field is symmetrized.
//! Atomic units.
use super::shapes::Channel;
use crate::{
    invalid,
    node_map::NodeMap,
    space_group::detect::{detect, Detection, Magnetism, MagnetismKind, Structure, Tolerances},
    space_group::Operations,
    spectrum,
    spectrum::Mesh,
};
use mandacaru_math::{Buffer, Context, Result};
use mandacaru_paw::{multipole::angular_grid, multipole::directions};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::{Complex, Complex64};
use std::collections::{HashMap, HashSet};

/// How far `R e` may miss `e` for an operation to belong to the little group of a field along
/// `e`: the Cartesian rotation `L W L^-1` of an integer `W` is orthogonal to round-off, so this
/// separates the operations that fix `e` from those that move it (which miss by order one).
const FIELD_TOLERANCE: f64 = 1e-8;

/// The cell and the grid the operations must respect.
pub struct Geometry<'a> {
    /// Lattice vectors as COLUMNS (Bohr), as `shapes::Sites`.
    pub lattice: Matrix3<f64>,
    pub fractional: &'a [[f64; 3]],
    /// What the space-group search distinguishes atoms by (the atomic number).
    pub species: &'a [u32],
    pub grid: [usize; 3],
    /// The detection's tolerances: Cartesian (Bohr) for the search and the grid-shift rule, Bohr
    /// magneton for the moments.
    pub tolerances: Tolerances,
    /// Harmonic rotations are tabulated for `L <= max_l`.
    pub max_l: usize,
}

impl Geometry<'_> {
    /// The structure the detection reads (the one place the setup's column lattice enters it).
    pub fn structure(&self) -> Structure<'_> {
        Structure::from_columns(self.lattice, self.fractional, self.species)
    }
}

#[derive(Clone)]
pub struct Symmetry {
    detection: Detection,
    lattice: Matrix3<f64>,
    grid: [usize; 3],
    /// Operations of the space group before any filter.
    pub n_space_group: usize,
    /// Indices into the detection's operations of the kept operations, ascending.
    kept: Vec<usize>,
    shifts: Vec<[i64; 3]>,
    /// Per kept operation: whether it exchanges the two spin channels (a collinear magnet's
    /// spin flip, [`Detection::flips`]); all false unless the detection kept the flips.
    flips: Vec<bool>,
    /// For a magnetic spinor crystal: whether each kept operation includes time reversal `T`.
    anti_unitary: Option<Vec<bool>>,
    /// Grid matrix of each distinct rotation, `None` when the grid does not carry it.
    scales: Vec<Option<[[i64; 3]; 3]>>,
    /// `T^L` of each distinct rotation that has a kept operation, `L = 0..=max_l`.
    harmonics: Vec<Vec<DMatrix<Complex64>>>,
    /// Whether time reversal pairs `k` with `-k` when the mesh is reduced: true until
    /// [`Self::keeping_field`] (a uniform vector potential breaks it).
    time_reversal: bool,
}

impl Symmetry {
    /// Detect the space group of `geometry` for `magnetism` (`space_group::detect`) and keep the
    /// operations the grid carries.
    pub fn new(ctx: &Context, geometry: &Geometry, magnetism: &Magnetism) -> Result<Self> {
        Self::from_detection(Self::detect(ctx, geometry, magnetism)?, geometry)
    }

    /// The detection [`Self::new`] keeps operations of, for a caller that chooses which of them
    /// to keep (the setup decides on the spin flips).
    pub fn detect(ctx: &Context, geometry: &Geometry, magnetism: &Magnetism) -> Result<Detection> {
        check(geometry)?;
        detect(ctx, &geometry.structure(), magnetism, geometry.tolerances)
    }

    /// Keep, of an already made detection (of the same structure), the operations the grid
    /// carries: the grid-shift rule reads the geometry's position tolerance.
    pub fn from_detection(detection: Detection, geometry: &Geometry) -> Result<Self> {
        check(geometry)?;
        let ops = &detection.operations;
        let grid = geometry.grid.map(|v| v as i64);
        let mut rep_rotation = vec![Matrix3::identity(); ops.representative_maps.len()];
        for (s, &(r, _)) in ops.op_factors.iter().enumerate() {
            rep_rotation[r] = ops.rotations[s];
        }
        let scales: Vec<_> = rep_rotation.iter().map(|w| grid_matrix(w, grid)).collect();
        let inv_lattice = geometry
            .lattice
            .try_inverse()
            .ok_or_else(|| invalid("the lattice must be nonsingular"))?;
        let cartesian_of = |w: &Matrix3<i32>| geometry.lattice * w.map(f64::from) * inv_lattice;
        let spinor = detection.magnetism == MagnetismKind::Axial;
        let mut kept = vec![];
        let mut shifts = vec![];
        let mut flips = vec![];
        let mut anti_flags = spinor.then(Vec::new);
        for (s, anti) in detection.kept() {
            if scales[ops.op_factors[s].0].is_none() {
                continue;
            }
            let Some(shift) = grid_shift(&ops.translations[s], geometry) else {
                continue;
            };
            if let Some(flags) = &mut anti_flags {
                flags.push(anti);
            }
            kept.push(s);
            shifts.push(shift);
            flips.push(detection.flips[s]);
        }
        let mut harmonics: Vec<Vec<DMatrix<Complex64>>> = vec![Vec::new(); scales.len()];
        let shortest = (0..3)
            .map(|c| geometry.lattice.column(c).norm())
            .fold(f64::INFINITY, f64::min);
        for &s in &kept {
            let r = ops.op_factors[s].0;
            if harmonics[r].is_empty() {
                let cartesian = cartesian_of(&rep_rotation[r]);
                let bound = 10. * geometry.tolerances.position / shortest + 1e-12;
                harmonics[r] = rotation_tables(&cartesian, geometry.max_l, bound)?;
            }
        }
        Ok(Self {
            n_space_group: ops.len(),
            lattice: geometry.lattice,
            grid: geometry.grid,
            detection,
            kept,
            shifts,
            flips,
            anti_unitary: anti_flags,
            scales,
            harmonics,
            time_reversal: true,
        })
    }

    /// The detection the kept operations were drawn from: the log and the views read this one.
    pub fn detection(&self) -> &Detection {
        &self.detection
    }

    fn ops(&self) -> &Operations {
        &self.detection.operations
    }

    /// For a magnetic spinor symmetry: per kept operation flag (`true` if `T * g`, `false` if `g`).
    pub fn anti_unitary_flags(&self) -> Option<&[bool]> {
        self.anti_unitary.as_deref()
    }

    /// Per kept operation, whether it exchanges the two spin channels; `None` when no kept
    /// operation does (every field is then symmetrized channel by channel).
    pub fn spin_flips(&self) -> Option<&[bool]> {
        self.flips
            .iter()
            .any(|&f| f)
            .then_some(self.flips.as_slice())
    }

    /// How many kept operations exchange the two spin channels.
    pub fn flipped_operations(&self) -> usize {
        self.flips.iter().filter(|&&f| f).count()
    }

    /// Number of kept operations.
    pub fn len(&self) -> usize {
        self.kept.len()
    }
    pub fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }
    /// Nothing beyond the identity survives: no field is symmetrized.
    pub fn is_trivial(&self) -> bool {
        self.kept.len() <= 1
    }
    pub fn rotation(&self, k: usize) -> &Matrix3<i32> {
        &self.ops().rotations[self.kept[k]]
    }
    pub fn translation(&self, k: usize) -> [f64; 3] {
        self.ops().translations[self.kept[k]]
    }
    /// The atom at which operation `k` sends each atom.
    pub fn atom_map(&self, k: usize, out: &mut [usize]) {
        self.ops().atom_map(self.kept[k], out)
    }
    /// `T^L` of operation `k`: `Y_LM(R u) = sum_M' Y_LM'(u) T[(M' + L, M + L)]`.
    pub fn harmonic(&self, k: usize, l: usize) -> &DMatrix<Complex64> {
        &self.harmonics[self.ops().op_factors[self.kept[k]].0][l]
    }
    /// How operation `k` moves the grid nodes.
    pub fn node_map(&self, k: usize) -> Result<NodeMap> {
        let scale = self.scales[self.ops().op_factors[self.kept[k]].0].unwrap_or_default();
        NodeMap::new(self.grid, scale, self.shifts[k])
    }
    /// The distinct rotations of the kept operations, row-major `W`, in
    /// ascending order of the first operation that has them.
    pub fn distinct_rotations(&self) -> Vec<[i32; 9]> {
        self.rotations_where(|_| true)
    }

    /// The distinct rotations of the kept operations `keep` accepts (by index into the kept
    /// list), in ascending order of the first operation that has them.
    fn rotations_where(&self, keep: impl Fn(usize) -> bool) -> Vec<[i32; 9]> {
        let mut seen = HashSet::new();
        let mut out = vec![];
        for (index, &s) in self.kept.iter().enumerate() {
            if keep(index) && seen.insert(self.ops().op_factors[s].0) {
                let w = &self.ops().rotations[s];
                out.push(std::array::from_fn(|i| w[(i / 3, i % 3)]));
            }
        }
        out
    }

    /// Drop the operations whose rotation does not map the Monkhorst-Pack mesh
    /// onto itself (the mesh of `spectrum::mesh`, `k' = +- k W`).
    pub fn keeping_mesh(mut self, size: [usize; 3], gamma: bool) -> Result<Self> {
        let points = MeshIntegers::new(size, gamma)?;
        let mut verdict: HashMap<(usize, bool), bool> = HashMap::new();
        let (mut kept, mut shifts, mut flips) = (vec![], vec![], vec![]);
        let mut kept_flags = self.anti_unitary.as_ref().map(|_| vec![]);
        for (index, &s) in self.kept.iter().enumerate() {
            let r = self.ops().op_factors[s].0;
            let anti = self.anti_unitary.as_ref().is_some_and(|flags| flags[index]);
            let keep = *verdict
                .entry((r, anti))
                .or_insert_with(|| points.preserved_by_signed(&self.ops().rotations[s], anti));
            if keep {
                kept.push(s);
                shifts.push(self.shifts[index]);
                flips.push(self.flips[index]);
                if let Some(flags) = &mut kept_flags {
                    flags.push(anti);
                }
            }
        }
        self.kept = kept;
        self.shifts = shifts;
        self.flips = flips;
        self.anti_unitary = kept_flags;
        Ok(self)
    }

    /// The little group of a uniform vector potential along `axis` (any nonzero vector): the
    /// unitary operations whose Cartesian rotation leaves `axis` fixed, `R e = e`. An operation
    /// with time reversal is dropped, and so is the time-reversal pairing of the mesh
    /// ([`Self::mesh`]): a real-time field breaks time reversal, which turns the evolution
    /// backward, so `T g` is no symmetry of the kicked state whatever `R e` is. Call before
    /// [`Self::keeping_mesh`]. An operation that exchanges the spin channels is dropped too: the
    /// propagation symmetrizes no spin-resolved field with a channel swap, so it keeps the
    /// operations that preserve each moment.
    pub fn keeping_field(mut self, axis: [f64; 3]) -> Result<Self> {
        let norm = axis.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.) {
            return Err(invalid("the field direction must be finite and nonzero"));
        }
        let e = Vector3::from(axis) / norm;
        let inverse = self
            .lattice
            .try_inverse()
            .ok_or_else(|| invalid("the lattice must be nonsingular"))?;
        let (mut kept, mut shifts) = (vec![], vec![]);
        for (index, &s) in self.kept.iter().enumerate() {
            let unitary = self.anti_unitary.as_ref().is_none_or(|flags| !flags[index]);
            let rotation = self.lattice * self.ops().rotations[s].map(f64::from) * inverse;
            if unitary && !self.flips[index] && (rotation * e - e).norm() < FIELD_TOLERANCE {
                kept.push(s);
                shifts.push(self.shifts[index]);
            }
        }
        self.anti_unitary = self.anti_unitary.map(|_| vec![false; kept.len()]);
        self.flips = vec![false; kept.len()];
        self.kept = kept;
        self.shifts = shifts;
        self.time_reversal = false;
        Ok(self)
    }

    /// The irreducible mesh under the kept operations (and time reversal when nonmagnetic and
    /// not [`Self::keeping_field`]): a pure translation moves no k. Call [`Self::keeping_mesh`]
    /// first.
    pub fn mesh(&self, ctx: &Context, size: [usize; 3], gamma: bool) -> Result<Mesh> {
        match &self.anti_unitary {
            Some(flags) => {
                let mut seen = HashSet::new();
                let mut ops = Vec::new();
                for (index, &s) in self.kept.iter().enumerate() {
                    let anti = flags[index];
                    if seen.insert((self.ops().op_factors[s].0, anti)) {
                        let w = &self.ops().rotations[s];
                        let mat = std::array::from_fn(|i| w[(i / 3, i % 3)]);
                        ops.push((mat, anti));
                    }
                }
                spectrum::magnetic_mesh(ctx, size, gamma, &ops)
            }
            None => spectrum::mesh(
                ctx,
                size,
                gamma,
                &self.distinct_rotations(),
                self.time_reversal,
            ),
        }
    }

    /// The irreducible mesh the kept operations that keep every moment leave, the ones that
    /// exchange the spin channels set aside: what [`Self::mesh`] would list without the exchange,
    /// the baseline the flips are measured against. Call after [`Self::keeping_mesh`]; a magnetic
    /// spinor symmetry has no flip, so it is [`Self::mesh`] itself.
    pub fn mesh_without_flips(&self, ctx: &Context, size: [usize; 3], gamma: bool) -> Result<Mesh> {
        if self.anti_unitary.is_some() {
            return self.mesh(ctx, size, gamma);
        }
        let rotations = self.rotations_where(|index| !self.flips[index]);
        spectrum::mesh(ctx, size, gamma, &rotations, self.time_reversal)
    }

    /// `1/n_ops sum_s T^L(s)` over the channels: the average that sends the
    /// multipoles `q[(atom, L, M)]` to their symmetrized values, row `a` of the
    /// returned `(n_ch, n_ch)` matrix. `channels` is sorted; the identity when trivial.
    pub fn qsym(&self, ctx: &Context, channels: &[Channel]) -> Result<Buffer<Complex64>> {
        self.qsym_in::<f64>(ctx, channels)
    }

    /// [`Self::qsym`] in the scalar `R`: the rotation tables of the harmonics are the group's
    /// (formed once from its geometry, each entry rounded once) and the weight `1 / n_ops` is
    /// rounded once; the products and the sum over the operations are `R`'s.
    pub fn qsym_in<R: mandacaru_math::Real>(
        &self,
        ctx: &Context,
        channels: &[Channel],
    ) -> Result<Buffer<Complex<R>>> {
        let count = channels.len();
        if channels.windows(2).any(|w| w[0] >= w[1]) {
            return Err(invalid("channels must be sorted and distinct"));
        }
        let mut out = ctx.allocate::<Complex<R>>(
            count
                .checked_mul(count)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let rows = out.as_mut_slice();
        if self.is_trivial() {
            for a in 0..count {
                rows[a * count + a] = Complex::new(R::ONE, R::ZERO);
            }
            return Ok(out);
        }
        let mut slots: HashMap<(usize, usize), Vec<Option<usize>>> = HashMap::new();
        for (i, &(atom, l, m)) in channels.iter().enumerate() {
            if m.unsigned_abs() as usize > l || l >= self.harmonic_degrees() {
                return Err(invalid(
                    "a channel has |M| > L or L above the rotation tables",
                ));
            }
            slots
                .entry((atom, l))
                .or_insert_with(|| vec![None; 2 * l + 1])[(m + l as i32) as usize] = Some(i);
        }
        let weight = R::constant(1. / self.len() as f64);
        let mut image = vec![0; self.ops().representative_maps.first().map_or(0, Vec::len)];
        for k in 0..self.len() {
            self.atom_map(k, &mut image);
            for (a, &(atom, l, m)) in channels.iter().enumerate() {
                let Some(source) = image.get(atom).and_then(|&b| slots.get(&(b, l))) else {
                    continue;
                };
                let table = self.harmonic(k, l);
                for (other, slot) in source.iter().enumerate() {
                    if let Some(j) = slot {
                        let entry = table[((m + l as i32) as usize, other)];
                        rows[a * count + j] +=
                            Complex::new(R::constant(entry.re), R::constant(entry.im)) * weight;
                    }
                }
            }
        }
        Ok(out)
    }

    fn harmonic_degrees(&self) -> usize {
        self.harmonics
            .iter()
            .find(|h| !h.is_empty())
            .map_or(usize::MAX, Vec::len)
    }

    /// The lattice vectors (columns, Bohr) the operations were found for.
    pub fn lattice(&self) -> &Matrix3<f64> {
        &self.lattice
    }

    /// Convert the kept symmetry operations to a [`PointGroup`](crate::point_group::PointGroup).
    pub fn to_point_group(&self, n_atoms: usize) -> Result<crate::point_group::PointGroup> {
        crate::point_group::PointGroup::from_kept(
            &self.lattice,
            self.ops(),
            self.kept.iter().copied(),
            n_atoms,
        )
    }
}

fn check(geometry: &Geometry) -> Result<()> {
    let n = geometry.fractional.len();
    if n == 0 || geometry.species.len() != n {
        return Err(invalid("atoms and species must have the same length"));
    }
    let position = geometry.tolerances.position;
    if geometry.grid.contains(&0) || !(position.is_finite() && position > 0.) {
        return Err(invalid(
            "the grid and the symmetry tolerance must be positive",
        ));
    }
    Ok(())
}

/// `W_ij N_i / N_j` as integers when all are integral (the grid carries the rotation).
fn grid_matrix(w: &Matrix3<i32>, grid: [i64; 3]) -> Option<[[i64; 3]; 3]> {
    let mut out = [[0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, value) in row.iter_mut().enumerate() {
            let numerator = i64::from(w[(i, j)]) * grid[i];
            if numerator % grid[j] != 0 {
                return None;
            }
            *value = numerator / grid[j];
        }
    }
    Some(out)
}

/// `round(N t)` when the translation is a grid shift to within the position tolerance: the
/// Cartesian length of the fractional miss `(N t - round(N t)) / N`.
fn grid_shift(t: &[f64; 3], geometry: &Geometry) -> Option<[i64; 3]> {
    let mut shift = [0; 3];
    let mut miss = Vector3::zeros();
    for i in 0..3 {
        let node = t[i] * geometry.grid[i] as f64;
        shift[i] = node.round() as i64;
        miss[i] = (node - node.round()) / geometry.grid[i] as f64;
    }
    ((geometry.lattice * miss).norm() <= geometry.tolerances.position).then_some(shift)
}

/// Integers `q` with `k = q / (2 N)` of the mesh points of `spectrum::mesh`.
pub(crate) struct MeshIntegers {
    size: [i64; 3],
    points: HashSet<[i64; 3]>,
}
impl MeshIntegers {
    pub(crate) fn new(size: [usize; 3], gamma: bool) -> Result<Self> {
        if size.contains(&0) {
            return Err(invalid("k-mesh dimensions must be positive"));
        }
        let n = size.map(|v| v as i64);
        let q = |a: usize, i: i64| {
            (2 * i + 1 - n[a] + i64::from(gamma && n[a] % 2 == 0)).rem_euclid(2 * n[a])
        };
        let mut points = HashSet::new();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    points.insert([q(0, i), q(1, j), q(2, k)]);
                }
            }
        }
        Ok(Self { size: n, points })
    }
    /// Whether `k -> +- k W` sends every mesh point to a mesh point (modulo a reciprocal vector).
    pub(crate) fn preserved_by_signed(&self, w: &Matrix3<i32>, anti_unitary: bool) -> bool {
        let n = self.size;
        let common = n.iter().fold(1i128, |l, &v| lcm(l, v as i128));
        let sign = if anti_unitary { -1i128 } else { 1i128 };
        self.points.iter().all(|q| {
            let mut image = [0i64; 3];
            for a in 0..3 {
                let total: i128 = sign
                    * (0..3)
                        .map(|b| {
                            i128::from(q[b])
                                * i128::from(w[(b, a)])
                                * i128::from(n[a])
                                * (common / n[b] as i128)
                        })
                        .sum::<i128>();
                if total % common != 0 {
                    return false;
                }
                image[a] = ((total / common) as i64).rem_euclid(2 * n[a]);
            }
            self.points.contains(&image)
        })
    }
}
fn lcm(a: i128, b: i128) -> i128 {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}

/// `T^L` for `L = 0..=max_l` of the Cartesian operation `r` (orthogonal to within
/// `bound`; the nearest orthogonal matrix is used), by the exact product
/// quadrature `T_{M'M} = int conj(Y_LM'(u)) Y_LM(R u) dOmega`.
pub fn rotation_tables(
    r: &Matrix3<f64>,
    max_l: usize,
    bound: f64,
) -> Result<Vec<DMatrix<Complex64>>> {
    let svd = r.svd(true, true);
    let (u, vt) = (
        svd.u.ok_or_else(|| invalid("SVD failed"))?,
        svd.v_t.ok_or_else(|| invalid("SVD failed"))?,
    );
    let q = u * vt;
    if (r - q).amax() > bound {
        return Err(invalid(
            "the lattice does not carry the operation as a rotation",
        ));
    }
    let mut tables = Vec::with_capacity(max_l + 1);
    for l in 0..=max_l {
        let (theta, phi, weight) = angular_grid(l + 2, 2 * l + 2)?;
        let points = directions(&theta, &phi);
        let width = 2 * l + 1;
        let order = |m: usize| m as i32 - l as i32;
        let harmonics = |direction: [f64; 3]| -> Vec<Complex64> {
            (0..width)
                .map(|m| mandacaru_math::angular::complex(l, order(m), direction))
                .collect()
        };
        let mut table = DMatrix::<Complex64>::zeros(width, width);
        for (p, w) in points.iter().zip(&weight) {
            let moved = q * Vector3::from(*p);
            let (y, yr) = (harmonics(*p), harmonics([moved[0], moved[1], moved[2]]));
            for (mp, y) in y.iter().enumerate() {
                for (m, yr) in yr.iter().enumerate() {
                    table[(mp, m)] += y.conj() * yr * *w;
                }
            }
        }
        let defect = (table.adjoint() * &table - DMatrix::<Complex64>::identity(width, width))
            .iter()
            .map(|v| v.norm())
            .fold(0., f64::max);
        if defect > 1e-10 {
            return Err(invalid(format!(
                "the L = {l} rotation is not unitary ({defect:.1e})"
            )));
        }
        tables.push(table);
    }
    Ok(tables)
}
