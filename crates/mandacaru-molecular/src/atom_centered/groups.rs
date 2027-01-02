//! The point group of an all-electron numerical-orbital molecule on the atom-centered grid, and
//! the sweeps it shortens.
//!
//! An operation `S` of the molecule's point group (about the center of the atoms) is kept only if
//! it maps the grid onto itself: it permutes atoms of one element, charge and rule, its image of
//! each angular direction of the atom's sphere is a direction of the rule, the partition weights
//! agree, and the orbitals at the image point are the matrix `D(S)` times the orbitals at the
//! point (the real-harmonic rotation of each shell, with the permutation of the atoms): all
//! checked on the grid itself, so an operation the grid does not keep is dropped and the group is
//! a smaller one, never a wrong one. The operations kept are closed under products.
//!
//! The grid points then fall into orbits. A *wedge* holds one point of each orbit; for a density
//! matrix that is invariant under the group (`D d D^T = d`, checked at every call) the density, its
//! gradient and kinetic density, the exchange-correlation point functional and the matrices of the
//! Hartree and exchange-correlation potentials need only the wedge: `V = sum_g D(g) V_wedge
//! D(g)^T` with the wedge weights divided by the point's stabilizer order. A density that is not
//! invariant (an antiferromagnetic start, a broken state) is swept over the whole grid, as before.
//!
//! The classification of the operations of a magnetic molecule (unitary, antiunitary,
//! spin-flipping) and the lift of an operation to the spinor (`su2`) are here too, for the
//! spin-orbit and noncollinear routes.
use super::engine::Engine;
use super::gradient::xc_fields;
use crate::point_group::PointGroup;
use crate::symmetry::image_atoms;
use mandacaru_math::{gemm::real_product, Real, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::{DMatrix, Matrix3, Vector3};
use std::sync::{atomic::Ordering, OnceLock};

/// The tolerance (bohr) at which the operations of the geometry are found.
pub const GROUP_TOLERANCE: f64 = 1e-6;
/// The relative size of the invariance defect of a density matrix above which it is swept over the
/// whole grid (kept comfortably above `cond(S) * eps` eigensolver roundoff on large bases while
/// staying orders of magnitude below any real symmetry-breaking state).
const DENSITY_TOLERANCE: f64 = 1e-7;
/// How many points the representation of an operation is checked on.
const SAMPLES: usize = 48;

/// One-line facts about the group of an engine, for the run log.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupSummary {
    /// The Schoenflies label of the geometric group.
    pub label: String,
    /// The order of the group the grid keeps.
    pub order: usize,
    /// The order of the geometric group (the operations the grid dropped are the difference).
    pub geometric_order: usize,
    /// The points of the wedge.
    pub wedge: usize,
    /// The points of the grid.
    pub points: usize,
}

impl GroupSummary {
    /// The group, its order and the wedge's share of the grid, as the run log states them.
    pub fn describe(&self) -> String {
        format!(
            "{}, order {} ({} of {} points)",
            self.label, self.order, self.wedge, self.points
        )
    }
}

/// The point group of the grid and its wedge of points.
pub struct Wedge<R: GridReal> {
    pub label: String,
    pub geometric_order: usize,
    /// `D(g)` for every operation kept, the identity first: `phi(S p) = D phi(p)`.
    pub ops: Vec<DMatrix<R>>,
    /// The rotation `S` (about the center) of each operation, in the order of `ops`.
    pub rotations: Vec<Matrix3<f64>>,
    /// The atom each atom goes to under each operation: `S x_a = x_map[a]`.
    pub atom_maps: Vec<Vec<usize>>,
    /// The operations that generate the group (indices into `ops`).
    pub generators: Vec<usize>,
    /// One grid point of each orbit.
    pub rep: Vec<usize>,
    /// The slot of the wedge each grid point belongs to.
    pub orbit: Vec<u32>,
    /// `w / |stabilizer|` at the wedge points.
    pub share: Vec<R>,
    /// `w |orbit|` at the wedge points (the energy weight).
    pub orbit_weight: Vec<R>,
    /// Lazily materialized dense orbitals/gradients at the wedge points (used only by legacy
    /// full-wedge callers such as exact-exchange gradients; hot DFT/force sweeps stream instead).
    dense: OnceLock<(DMatrix<R>, [DMatrix<R>; 3])>,
    /// The real-harmonic rotation `W_l(g)` of every operation and degree up to the engine's
    /// highest multipole: `Y_l(S u) = W_l Y_l(u)`.
    pub harmonic_rotations: Vec<Vec<DMatrix<R>>>,
}

impl<R: GridReal> Wedge<R> {
    pub fn order(&self) -> usize {
        self.ops.len()
    }

    /// Lazily materialized `(phi, dphi)` on the wedge points.
    pub(super) fn dense_basis(&self, engine: &Engine<R>) -> &(DMatrix<R>, [DMatrix<R>; 3]) {
        self.dense.get_or_init(|| {
            let (phi, dphi) = engine.eval_dense_chunk(&self.rep, true);
            (phi, dphi.expect("gradients requested"))
        })
    }
}

/// The tolerance on a quantity of this scalar: `base` for float64, raised to what the scalar's
/// rounding resolves.
fn floor<R: Real>(base: f64) -> R {
    let eps = R::EPS * R::constant(1e3);
    let t = R::constant(base);
    if t > eps {
        t
    } else {
        eps
    }
}

/// The real-harmonic rotation of shell `l`: `phi_lm(S p) = sum_m' W[m][m'] phi_lm'(p)` for the
/// engine's harmonics, fitted on points of the sphere in the arithmetic of the calculation.
fn wigner<R: GridReal>(s: &Matrix3<f64>, l: usize) -> DMatrix<R> {
    let d = 2 * l + 1;
    let count = 4 * d + 8;
    let (mut y, mut r) = (DMatrix::<R>::zeros(count, d), DMatrix::<R>::zeros(count, d));
    let mut row = vec![R::ZERO; (l + 1) * (l + 1)];
    for p in 0..count {
        let z = 1. - 2. * (p as f64 + 0.5) / count as f64;
        let phi = p as f64 * 2.399963229728653;
        let rho = (1. - z * z).sqrt();
        let v = Vector3::new(rho * phi.cos(), rho * phi.sin(), z);
        let moved = s * v;
        super::angular::harmonics::<R>(l, v.map(R::constant).into(), &mut row);
        for m in 0..d {
            y[(p, m)] = row[l * l + m];
        }
        super::angular::harmonics::<R>(l, moved.map(R::constant).into(), &mut row);
        for m in 0..d {
            r[(p, m)] = row[l * l + m];
        }
    }
    // `Y(S v) = W Y(v)`: least squares for `W^T` from the rows `Y(v) W^T = Y(S v)`.
    let solved = (y.transpose() * &y)
        .lu()
        .solve(&(y.transpose() * r))
        .unwrap_or_else(|| DMatrix::identity(d, d));
    solved.transpose()
}

/// The shells of the basis, per atom: `(l, first orbital)`. A shell starts at `m = -l`.
fn shells(layout: &[(usize, usize, i32)], atoms: usize) -> Vec<Vec<(usize, usize)>> {
    let mut out = vec![vec![]; atoms];
    for (j, &(a, l, m)) in layout.iter().enumerate() {
        if m == -(l as i32) {
            out[a].push((l, j));
        }
    }
    out
}

impl<R: GridReal> Engine<R> {
    /// The point group of this engine's grid, built on the first call (at `tolerance` bohr) and
    /// kept; the sweeps use it from now on. Returns what the group is, or `None` when the grid
    /// keeps no operation but the identity.
    pub fn enable_group(&self, tolerance: f64) -> Option<GroupSummary> {
        let built = self
            .group
            .get_or_init(|| self.build_wedge(tolerance).ok().flatten());
        self.group_on.store(built.is_some(), Ordering::Relaxed);
        self.group_swept.store(false, Ordering::Relaxed);
        built.as_ref().map(|w| self.summary(w))
    }

    fn summary(&self, w: &Wedge<R>) -> GroupSummary {
        GroupSummary {
            label: w.label.clone(),
            order: w.order(),
            geometric_order: w.geometric_order,
            wedge: w.rep.len(),
            points: self.grid.len(),
        }
    }

    /// The group whose wedge a sweep has run on since it was turned on, `None` when every sweep
    /// covered the whole grid.
    pub fn swept_group(&self) -> Option<GroupSummary> {
        if !self.group_swept.load(Ordering::Relaxed) {
            return None;
        }
        self.group.get()?.as_ref().map(|w| self.summary(w))
    }

    fn sweeps<T>(&self, wedge: T) -> Option<T> {
        self.group_swept.store(true, Ordering::Relaxed);
        Some(wedge)
    }

    /// Whether the exchange-correlation sweep of the spin densities `ds` runs on the wedge now
    /// (the group is on and the densities are invariant, or exchanged, under every operation).
    pub fn group_applies(&self, ds: &[DMatrix<R>]) -> bool {
        self.symmetric_wedge_spins(ds).is_some()
    }

    /// Whether the group is on with more than the identity: the spinor Fock matrices are then
    /// solved in the blocks of its operations, which fix every orbital's irrep.
    pub fn group_blocks_active(&self) -> bool {
        self.group_on.load(Ordering::Relaxed)
            && self
                .group
                .get()
                .and_then(|w| w.as_ref())
                .is_some_and(|w| w.ops.len() > 1)
    }

    /// Back to the sweeps over the whole grid.
    pub fn disable_group(&self) {
        self.group_on.store(false, Ordering::Relaxed);
        self.group_swept.store(false, Ordering::Relaxed);
    }

    /// The wedge, when the group is on and every density matrix of `ds` is invariant under it.
    pub(super) fn symmetric_wedge(&self, ds: &[DMatrix<R>]) -> Option<&Wedge<R>> {
        if !self.group_on.load(Ordering::Relaxed) {
            return None;
        }
        let wedge = self.group.get()?.as_ref()?;
        let tolerance = floor::<R>(DENSITY_TOLERANCE);
        for d in ds {
            let scale = d.amax() + R::TINY;
            for &g in &wedge.generators {
                let op = &wedge.ops[g];
                let moved = real_product(&real_product(op, d), &op.transpose());
                if (moved - d).amax() > tolerance * scale {
                    return None;
                }
            }
        }
        self.sweeps(wedge)
    }

    /// [`Self::symmetric_wedge`] for the spin densities of an exchange-correlation sweep, with
    /// the operations that exchange the two spin channels (`D d_up D^T = d_down`, an
    /// antiferromagnetic pair): the wedge and, per operation, whether it flips the spin.
    pub(super) fn symmetric_wedge_spins(
        &self,
        ds: &[DMatrix<R>],
    ) -> Option<(&Wedge<R>, Vec<bool>)> {
        if ds.len() != 2 {
            return self
                .symmetric_wedge(ds)
                .map(|w| (w, vec![false; w.ops.len()]));
        }
        if !self.group_on.load(Ordering::Relaxed) {
            return None;
        }
        let wedge = self.group.get()?.as_ref()?;
        let tolerance = floor::<R>(DENSITY_TOLERANCE);
        let scale = ds[0].amax().max(ds[1].amax()) + R::TINY;
        let mut flips = vec![false; wedge.ops.len()];
        for (i, op) in wedge.ops.iter().enumerate().skip(1) {
            let moved: Vec<DMatrix<R>> = ds
                .iter()
                .map(|d| real_product(&real_product(op, d), &op.transpose()))
                .collect();
            let near = |a: &DMatrix<R>, b: &DMatrix<R>| (a - b).amax() <= tolerance * scale;
            if near(&moved[0], &ds[0]) && near(&moved[1], &ds[1]) {
            } else if near(&moved[0], &ds[1]) && near(&moved[1], &ds[0]) {
                flips[i] = true;
            } else {
                return None;
            }
        }
        self.sweeps((wedge, flips))
    }

    /// The wedge for the nuclear gradient of a collinear state: [`Self::symmetric_wedge_spins`]
    /// without spin-flipping operations (a flipped pair would exchange the channels' forces) and
    /// with the energy-weighted densities `weighted` invariant too (the overlap term sums them).
    /// `None` runs the gradient over the whole grid.
    pub(super) fn symmetric_wedge_force(
        &self,
        spins: &[DMatrix<R>],
        weighted: &[DMatrix<R>],
    ) -> Option<&Wedge<R>> {
        let (wedge, flips) = self.symmetric_wedge_spins(spins)?;
        if flips.iter().any(|&f| f) {
            return None;
        }
        let tolerance = floor::<R>(DENSITY_TOLERANCE);
        for w in weighted {
            let scale = w.amax() + R::TINY;
            for &g in &wedge.generators {
                if (self.conjugate(wedge, g, w) - w).amax() > tolerance * scale {
                    return None;
                }
            }
        }
        Some(wedge)
    }

    /// For the AO-frame Pauli channel matrices `ao` of a spinor state, `+1` per operation of the
    /// group that is unitary on it and `-1` per operation that is antiunitary (time reversal
    /// times the operation); `None` when the group is off or the state breaks it.
    pub fn spinor_group_signs(&self, ao: &[DMatrix<R>]) -> Option<Vec<i8>> {
        let (wedge, actions) = self.symmetric_wedge_spinor(ao)?;
        Some(
            actions
                .iter()
                .zip(&wedge.rotations)
                .map(|(a, s)| {
                    let det = s.determinant();
                    let mut dot = 0.;
                    for i in 0..3 {
                        for j in 0..3 {
                            dot += a[i][j].report() * det * s[(i, j)];
                        }
                    }
                    if dot > 0. {
                        1
                    } else {
                        -1
                    }
                })
                .collect(),
        )
    }

    /// The wedge for the nuclear gradient of a spinor state: [`Self::symmetric_wedge_spinor`]
    /// and, beyond the real channels `ao`, the energy-weighted density `weighted` (invariant) and
    /// the three imaginary parts `imaginary` of the magnetization channels (the spin-orbit
    /// energy reads them), which turn with the operation's axial action and the opposite time
    /// reversal sign. `None` runs the gradient over the whole grid.
    pub(super) fn symmetric_wedge_gradient(
        &self,
        ao: &[DMatrix<R>],
        imaginary: &[DMatrix<R>],
        weighted: &DMatrix<R>,
    ) -> Option<&Wedge<R>> {
        let (wedge, actions) = self.symmetric_wedge_spinor(ao)?;
        let tolerance = floor::<R>(DENSITY_TOLERANCE);
        let scale = ao
            .iter()
            .fold(weighted.amax() + R::TINY, |s, a| s.max(a.amax()));
        for (op, (action, s)) in wedge.ops.iter().zip(actions.iter().zip(&wedge.rotations)) {
            let det = s.determinant();
            let moved = real_product(&real_product(&op.transpose(), weighted), op);
            if (moved - weighted).amax() > tolerance * scale {
                return None;
            }
            if imaginary.len() == 3 {
                // The imaginary part turns with `s A` where `A` carries the sign `s`: the
                // proper axial action `det(S) S` without the time reversal sign.
                let dot: f64 = (0..3)
                    .map(|i| {
                        (0..3)
                            .map(|j| action[i][j].report() * det * s[(i, j)])
                            .sum::<f64>()
                    })
                    .sum();
                let sign = if dot > 0. { 1. } else { -1. };
                let moved: Vec<DMatrix<R>> = imaginary
                    .iter()
                    .map(|g| real_product(&real_product(&op.transpose(), g), op))
                    .collect();
                for i in 0..3 {
                    let mut target =
                        DMatrix::<R>::zeros(imaginary[0].nrows(), imaginary[0].ncols());
                    for j in 0..3 {
                        target += &imaginary[j] * (action[i][j] * R::constant(sign));
                    }
                    if (&moved[i] - target).amax() > tolerance * scale {
                        return None;
                    }
                }
            }
        }
        Some(wedge)
    }

    /// The average over the group of a per-atom force vector (`3 atoms`): `F'_b = 1/|G| sum_g
    /// S_g F_a` with `b` the image of `a`. The forces of a wedge sweep are a group average of the
    /// sums over the orbit representatives with their orbit weights.
    pub(super) fn average_over_group(&self, wedge: &Wedge<R>, f: &mut [R]) {
        let atoms = self.grid.centers.len();
        let mut out = vec![R::ZERO; 3 * atoms];
        for (s, map) in wedge.rotations.iter().zip(&wedge.atom_maps) {
            for a in 0..atoms {
                let b = map[a];
                for i in 0..3 {
                    let mut t = R::ZERO;
                    for j in 0..3 {
                        t += R::constant(s[(i, j)]) * f[3 * a + j];
                    }
                    out[3 * b + i] += t;
                }
            }
        }
        let order = R::constant(wedge.order() as f64);
        for (x, y) in f.iter_mut().zip(out) {
            *x = y / order;
        }
    }

    /// The wedge and the action of every operation on the four Pauli channels `(n, m)` of a
    /// spinor state, when the group is on and the AO-frame channel matrices `ao` (charge first,
    /// then the three magnetization components) are invariant under every operation: the axial
    /// vector `m` goes to `s det(S) S m`, with `s = +1` for a unitary operation and `s = -1` for
    /// an antiunitary one (time reversal times the operation, which reverses `m`). `None` when an
    /// operation fits neither sign (a broken state: the sweep then runs on the whole grid).
    pub(super) fn symmetric_wedge_spinor(
        &self,
        ao: &[DMatrix<R>],
    ) -> Option<(&Wedge<R>, Vec<[[R; 3]; 3]>)> {
        if !self.group_on.load(Ordering::Relaxed) || ao.len() != 4 {
            return None;
        }
        let wedge = self.group.get()?.as_ref()?;
        let tolerance = floor::<R>(DENSITY_TOLERANCE);
        let scale = ao.iter().fold(R::TINY, |s, a| s.max(a.amax()));
        let magnetic = ao[1..].iter().any(|a| a.amax() > tolerance * scale);
        let mut actions = vec![];
        for (op, s) in wedge.ops.iter().zip(&wedge.rotations) {
            let det = s.determinant();
            let channels = if magnetic { 4 } else { 1 };
            let moved: Vec<DMatrix<R>> = (0..channels)
                .map(|c| real_product(&real_product(&op.transpose(), &ao[c]), op))
                .collect();
            if (&moved[0] - &ao[0]).amax() > tolerance * scale {
                return None;
            }
            let mut found = None;
            for sign in [1., -1.] {
                let a: [[R; 3]; 3] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| R::constant(sign * det * s[(i, j)]))
                });
                let ok = !magnetic
                    || (0..3).all(|i| {
                        let mut target = DMatrix::<R>::zeros(ao[0].nrows(), ao[0].ncols());
                        for j in 0..3 {
                            target += &ao[j + 1] * a[i][j];
                        }
                        (&moved[i + 1] - target).amax() <= tolerance * scale
                    });
                if ok {
                    found = Some(a);
                    break;
                }
            }
            actions.push(found?);
        }
        self.sweeps((wedge, actions))
    }
}

impl<R: GridReal + crate::real::MolecularReal> Engine<R> {
    /// The exchange-correlation energy and the four channel potential matrices (charge, then
    /// `m_x`, `m_y`, `m_z`; AO frame, gradient and kinetic terms included) of the invariant
    /// spinor channels `ao`, evaluated on the wedge: the noncollinear point functional at the
    /// wedge points, then `V_c = sum_g sum_c' A_g[c][c'] D_g W_c' D_g^T` with `actions` the
    /// axial action of [`Self::symmetric_wedge_spinor`].
    pub(super) fn spinor_exchange_correlation_in(
        &self,
        wedge: &Wedge<R>,
        actions: &[[[R; 3]; 3]],
        functional: &str,
        ao: &[DMatrix<R>],
    ) -> Result<(R, Vec<DMatrix<R>>)> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        let (gradient, meta) = (kind.gradient(), kind.meta());
        let fields = self.spinor_xc_fields_in(wedge, functional, ao)?;
        let scalar: Vec<Option<&[R]>> = (0..4)
            .map(|c| Some(fields.potential[c].as_slice()))
            .collect();
        let vector: Vec<Option<[&[R]; 3]>> = (0..4)
            .map(|c| {
                gradient.then(|| {
                    [
                        fields.flux[c][0].as_slice(),
                        fields.flux[c][1].as_slice(),
                        fields.flux[c][2].as_slice(),
                    ]
                })
            })
            .collect();
        let kinetic: Vec<Option<&[R]>> = (0..4)
            .map(|c| meta.then_some(fields.tau[c].as_slice()))
            .collect();
        let (raw, _) = self.accumulate_weighted_matrices(
            Some(&wedge.rep),
            &wedge.share,
            &scalar,
            &vector,
            &kinetic,
            &[],
        );
        let mut out: Vec<DMatrix<R>> = (0..4)
            .map(|_| DMatrix::zeros(raw[0].nrows(), raw[0].ncols()))
            .collect();
        for (g, action) in actions.iter().enumerate() {
            let moved: Vec<DMatrix<R>> = raw
                .iter()
                .map(|x| {
                    if g == 0 {
                        x.clone()
                    } else {
                        self.conjugate(wedge, g, x)
                    }
                })
                .collect();
            out[0] += &moved[0];
            for i in 0..3 {
                for j in 0..3 {
                    if action[i][j] != R::ZERO {
                        out[i + 1] += &moved[j + 1] * action[i][j];
                    }
                }
            }
        }
        Ok((fields.energy, out))
    }

    /// The point-functional fields of the invariant spinor channels `ao` at the wedge points
    /// (energy weights: the orbit weights; arrays of the wedge's length).
    pub(super) fn spinor_xc_fields_in(
        &self,
        wedge: &Wedge<R>,
        functional: &str,
        ao: &[DMatrix<R>],
    ) -> Result<super::spinor::XcFields<R>> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        let (gradient, meta) = (kind.gradient(), kind.meta());
        let (rho, slope, tau, _) =
            self.eval_density_fields(Some(&wedge.rep), ao, gradient, meta, &[]);
        let fields = super::spinor::xc_point_fields_weighted(
            &wedge.orbit_weight,
            functional,
            gradient,
            &rho,
            &slope,
            &tau,
        )?;
        Ok(fields)
    }
}

impl<R: GridReal> Engine<R> {
    /// `sum_g D(g) x D(g)^T`.
    fn group_sum(&self, wedge: &Wedge<R>, x: &DMatrix<R>) -> DMatrix<R> {
        // `D(g)` moves the orbital shells of an atom onto those of its image: one block of
        // `(2l+1)^2` per shell, so `D x D^T` is applied block by block (`m^2 (2l+1)` operations
        // against the `m^3` of the dense product).
        let mut out = x.clone();
        for g in 1..wedge.ops.len() {
            out += self.conjugate(wedge, g, x);
        }
        out
    }

    /// The adjoint Hartree potential of the invariant density `rho`, spread from the orbit
    /// representatives only: the multipole moments they spread (with their orbit weights) are
    /// rotated onto the equivalent atoms and averaged over the group,
    /// `t_a = 1/|G| sum_g W(g) t_{c}` for the atom `c` that `g` takes to `a`.
    pub(super) fn adjoint_in(&self, wedge: &Wedge<R>, rho: &[R]) -> Result<Vec<R>> {
        let complete = |moments: &mut Vec<Vec<R>>| {
            let atoms = moments.len();
            let part = moments.clone();
            for t in moments.iter_mut() {
                t.iter_mut().for_each(|v| *v = R::ZERO);
            }
            for (g, map) in wedge.atom_maps.iter().enumerate() {
                for c in 0..atoms {
                    let a = map[c];
                    let nr = part[c].len() / (self.lmax + 1).pow(2);
                    for l in 0..=self.lmax {
                        let w = &wedge.harmonic_rotations[g][l];
                        for i in 0..2 * l + 1 {
                            for j in 0..2 * l + 1 {
                                let factor = w[(i, j)];
                                let (to, from) = ((l * l + i) * nr, (l * l + j) * nr);
                                for k in 0..nr {
                                    moments[a][to + k] += factor * part[c][from + k];
                                }
                            }
                        }
                    }
                }
            }
            let order = R::constant(wedge.order() as f64);
            for t in moments.iter_mut() {
                t.iter_mut().for_each(|v| *v /= order);
            }
        };
        let sweep = super::hartree::Sweep {
            points: &wedge.rep,
            weight: &wedge.orbit_weight,
            complete: &complete,
        };
        super::hartree::adjoint_potential_sweep(&self.grid, self.lmax, rho, None, Some(&sweep))
    }

    /// `D(g) x D(g)^T`, applied shell block by shell block.
    fn conjugate(&self, wedge: &Wedge<R>, g: usize, x: &DMatrix<R>) -> DMatrix<R> {
        let (op, map) = (&wedge.ops[g], &wedge.atom_maps[g]);
        let (m, atoms) = (x.nrows(), self.grid.centers.len());
        let shell = shells(&self.layout, atoms);
        let mut left = DMatrix::<R>::zeros(m, m);
        for a in 0..atoms {
            for (sx, sy) in shell[a].iter().zip(&shell[map[a]]) {
                let k = 2 * sx.0 + 1;
                let w = op.view((sy.1, sx.1), (k, k));
                let part = w * x.view((sx.1, 0), (k, m));
                left.view_mut((sy.1, 0), (k, m)).copy_from(&part);
            }
        }
        let mut out = DMatrix::<R>::zeros(m, m);
        for a in 0..atoms {
            for (sx, sy) in shell[a].iter().zip(&shell[map[a]]) {
                let k = 2 * sx.0 + 1;
                let w = op.view((sy.1, sx.1), (k, k));
                let part = left.view((0, sx.1), (m, k)) * w.transpose();
                out.view_mut((0, sy.1), (m, k)).copy_from(&part);
            }
        }
        out
    }

    /// The density of `d` at every point, from its values on the wedge (streamed in chunks).
    pub(super) fn density_in(&self, wedge: &Wedge<R>, d: &DMatrix<R>) -> Vec<R> {
        let on_wedge = self
            .eval_density_fields(Some(&wedge.rep), std::slice::from_ref(d), false, false, &[])
            .0
            .into_iter()
            .next()
            .unwrap_or_default();
        wedge.orbit.iter().map(|&o| on_wedge[o as usize]).collect()
    }

    /// `int f phi_a phi_b` of a function `f` that is invariant under the group, given at every
    /// point, summed over the wedge and the group (streamed in chunks).
    pub(super) fn matrix_in(&self, wedge: &Wedge<R>, f: &[R]) -> DMatrix<R> {
        let vals: Vec<R> = wedge.rep.iter().map(|&p| f[p]).collect();
        let x = self
            .accumulate_weighted_matrices(
                Some(&wedge.rep),
                &wedge.share,
                &[Some(vals.as_slice())],
                &[],
                &[],
                &[],
            )
            .0
            .into_iter()
            .next()
            .unwrap_or_else(|| DMatrix::zeros(self.m(), self.m()));
        self.group_sum(wedge, &x)
    }

    /// The exchange-correlation energy and potential matrices of the invariant spin densities
    /// `d`, evaluated on the wedge (streamed in chunks, zero dense `m x n` allocations).
    pub(super) fn exchange_correlation_in(
        &self,
        wedge: &Wedge<R>,
        flips: &[bool],
        functional: &str,
        d: &[DMatrix<R>],
    ) -> Result<(R, Vec<DMatrix<R>>)> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        let gradient = kind.gradient();
        let meta = kind.meta();
        let (rho, grho, tau, _) =
            self.eval_density_fields(Some(&wedge.rep), d, gradient, meta, &[]);
        let (energy, scalar, vector, slope, _) =
            xc_fields(functional, &wedge.orbit_weight, &rho, &grho, &tau)?;
        let sc: Vec<Option<&[R]>> = (0..d.len()).map(|s| Some(scalar[s].as_slice())).collect();
        let vc: Vec<Option<[&[R]; 3]>> = (0..d.len())
            .map(|s| {
                gradient.then(|| {
                    [
                        vector[s][0].as_slice(),
                        vector[s][1].as_slice(),
                        vector[s][2].as_slice(),
                    ]
                })
            })
            .collect();
        let kc: Vec<Option<&[R]>> = (0..d.len())
            .map(|s| meta.then_some(slope[s].as_slice()))
            .collect();
        let (raw, _) =
            self.accumulate_weighted_matrices(Some(&wedge.rep), &wedge.share, &sc, &vc, &kc, &[]);
        // A spin-flipping operation maps the up channel's points onto the down channel's: the
        // potential matrix of one channel takes the other channel's wedge matrix through it.
        let mut out = vec![];
        for s in 0..raw.len() {
            let mut total = raw[s].clone();
            for (g, &flip) in flips.iter().enumerate().skip(1) {
                let source = if flip { &raw[1 - s] } else { &raw[s] };
                total += self.conjugate(wedge, g, source);
            }
            out.push(total);
        }
        Ok((energy, out))
    }

    /// Fused Coulomb + exchange-correlation evaluation on the point-group wedge: evaluates spin
    /// densities and gradients ONCE on `wedge.rep`, solves the multipole Hartree potential and
    /// adjoint on the wedge, adds `v_H` directly into the XC scalar potential, and runs ONE
    /// matrix accumulation + ONE `group_sum` pass per spin channel (2× fewer wedge sweeps than
    /// calling `coulomb` and `exchange_correlation_in` separately).
    pub(super) fn coulomb_and_xc_in(
        &self,
        wedge: &Wedge<R>,
        flips: &[bool],
        functional: &str,
        d: &[DMatrix<R>],
    ) -> Result<(R, R, Vec<DMatrix<R>>)> {
        let kind = mandacaru_models::functional(functional)?.semilocal;
        let gradient = kind.gradient();
        let meta = kind.meta();
        let restricted = d.len() == 1;
        let (rho, grho, tau, _) =
            self.eval_density_fields(Some(&wedge.rep), d, gradient, meta, &[]);
        let n_wedge = wedge.rep.len();
        let rho_tot_wedge: Vec<R> = if restricted {
            let two = R::constant(2.);
            rho[0].iter().map(|&r| two * r).collect()
        } else {
            rho[0].iter().zip(&rho[1]).map(|(&a, &b)| a + b).collect()
        };
        let rho_total: Vec<R> = wedge
            .orbit
            .iter()
            .map(|&o| rho_tot_wedge[o as usize])
            .collect();
        let v_h_wedge = super::hartree::potentials_subset_with(
            &self.grid, self.lmax, &rho_total, 1, &wedge.rep, None,
        )?;
        let e_h = mandacaru_math::projection::long_sum(
            rho_tot_wedge
                .iter()
                .zip(&v_h_wedge)
                .zip(&wedge.orbit_weight)
                .map(|((&r, &v), &w)| r * v * w),
        ) * R::constant(0.5);
        let u_full = self.adjoint_in(wedge, &rho_total)?;
        let half = R::constant(0.5);
        let (e_xc, mut scalar, vector, slope, _) =
            xc_fields(functional, &wedge.orbit_weight, &rho, &grho, &tau)?;
        for s in 0..d.len() {
            for q in 0..n_wedge {
                scalar[s][q] += half * (v_h_wedge[q] + u_full[wedge.rep[q]]);
            }
        }
        let sc: Vec<Option<&[R]>> = (0..d.len()).map(|s| Some(scalar[s].as_slice())).collect();
        let vc: Vec<Option<[&[R]; 3]>> = (0..d.len())
            .map(|s| {
                gradient.then(|| {
                    [
                        vector[s][0].as_slice(),
                        vector[s][1].as_slice(),
                        vector[s][2].as_slice(),
                    ]
                })
            })
            .collect();
        let kc: Vec<Option<&[R]>> = (0..d.len())
            .map(|s| meta.then_some(slope[s].as_slice()))
            .collect();
        let (raw, _) =
            self.accumulate_weighted_matrices(Some(&wedge.rep), &wedge.share, &sc, &vc, &kc, &[]);
        let mut out = Vec::with_capacity(raw.len());
        for s in 0..raw.len() {
            let mut total = raw[s].clone();
            for (g, &flip) in flips.iter().enumerate().skip(1) {
                let source = if flip { &raw[1 - s] } else { &raw[s] };
                total += self.conjugate(wedge, g, source);
            }
            out.push(total);
        }
        Ok((e_h, e_xc, out))
    }

    /// The group the grid keeps, found on the geometry.
    fn build_wedge(&self, tolerance: f64) -> Result<Option<Wedge<R>>> {
        let centers = &self.grid.centers;
        let n = self.grid.len();
        let m = self.m();
        let max_l = self.layout.iter().map(|o| o.1).max().unwrap_or(0);
        let group = match PointGroup::of(centers, &self.numbers, tolerance, max_l) {
            Ok(group) => group,
            Err(_) => return Ok(None),
        };
        if group.operations.len() == 1 {
            return Ok(None);
        }
        let center = group.center;
        let centered: Vec<Vector3<f64>> =
            centers.iter().map(|c| Vector3::from(*c) - center).collect();
        let atoms = centers.len();
        let shell = shells(&self.layout, atoms);
        let sphere = &self.grid.sphere;
        let angular = sphere.weight.len();
        let tol_phi = floor::<R>(1e-9);
        let tol_weight = floor::<R>(1e-10);
        let samples: Vec<usize> = (0..SAMPLES.min(n))
            .map(|i| (i * n) / SAMPLES.min(n))
            .collect();
        let mut kept: Vec<(usize, DMatrix<R>, Vec<u32>, Vec<usize>)> = vec![];
        'operations: for (index, s) in group.operations.iter().enumerate() {
            let identity = index == 0;
            // The atoms.
            let map = match image_atoms(&centered, &self.numbers, s) {
                Some(map) => map,
                None => continue,
            };
            let mut seen = vec![false; atoms];
            for (a, &b) in map.iter().enumerate() {
                let same = self.grid.atoms[a].level == self.grid.atoms[b].level
                    && self.charges[a] == self.charges[b]
                    && self.grid.atoms[a].radial.len() == self.grid.atoms[b].radial.len()
                    && shell[a].len() == shell[b].len()
                    && shell[a].iter().zip(&shell[b]).all(|(x, y)| x.0 == y.0);
                if std::mem::replace(&mut seen[b], true) || !same {
                    continue 'operations;
                }
            }
            // The directions of the sphere (each radial block maps onto itself).
            let mut direction = vec![0u32; angular];
            let mut block_start = 0usize;
            for &(_, block_end) in &sphere.blocks {
                let block = &sphere.direction[block_start..block_end];
                for (local, v) in block.iter().enumerate() {
                    let moved = s * Vector3::from(*v);
                    let found = block
                        .iter()
                        .position(|u| (Vector3::from(*u) - moved).norm() < 1e-9);
                    match found {
                        Some(e) => direction[block_start + local] = (block_start + e) as u32,
                        None => continue 'operations,
                    }
                }
                block_start = block_end;
            }
            // The points, their weights and the radial nodes.
            let mut perm = vec![0u32; n];
            let mut dir_slot = vec![-1i32; angular];
            for (a, atom) in self.grid.atoms.iter().enumerate() {
                let image = &self.grid.atoms[map[a]];
                for k in 0..atom.radial.len() {
                    if (atom.radial.r[k] - image.radial.r[k]).abs() > 1e-12
                        || atom.shells[k].len() != image.shells[k].len()
                    {
                        continue 'operations;
                    }
                    for q in image.shells[k].clone() {
                        dir_slot[self.grid.direction[q] as usize] = q as i32;
                    }
                    let mut ok = true;
                    for p in atom.shells[k].clone() {
                        let dp = self.grid.direction[p] as usize;
                        let dq = direction[dp] as usize;
                        let q = dir_slot[dq];
                        if q < 0 {
                            ok = false;
                            break;
                        }
                        let q = q as usize;
                        let reference = R::constant(atom.radial.weight[k] * sphere.weight[dp]);
                        if (self.grid.weight[p] - self.grid.weight[q]).abs()
                            > tol_weight * reference
                        {
                            ok = false;
                            break;
                        }
                        perm[p] = q as u32;
                    }
                    for q in image.shells[k].clone() {
                        dir_slot[self.grid.direction[q] as usize] = -1;
                    }
                    if !ok {
                        continue 'operations;
                    }
                }
            }
            // The representation on the orbitals.
            let mut op = DMatrix::<R>::zeros(m, m);
            if identity {
                op = DMatrix::identity(m, m);
            } else {
                let mut cache: Vec<Option<DMatrix<R>>> = vec![None; max_l + 1];
                for a in 0..atoms {
                    for (x, y) in shell[a].iter().zip(&shell[map[a]]) {
                        let l = x.0;
                        let w = cache[l].get_or_insert_with(|| wigner::<R>(s, l));
                        for i in 0..2 * l + 1 {
                            for j in 0..2 * l + 1 {
                                op[(y.1 + i, x.1 + j)] = w[(i, j)];
                            }
                        }
                    }
                }
            }
            for &p in &samples {
                let image = perm[p] as usize;
                let moved = &op * self.eval_point_column(p);
                let target = self.eval_point_column(image);
                let scale = target.amax() + R::ONE;
                if (moved - target).amax() > tol_phi * scale {
                    continue 'operations;
                }
                if !self.kernel.is_empty()
                    && (self.kernel[p] - self.kernel[image]).abs() > tol_phi * self.kernel[p].abs()
                {
                    continue 'operations;
                }
            }
            kept.push((index, op, perm, map));
        }
        // The largest subset closed under products.
        let mut alive: Vec<bool> = group
            .operations
            .iter()
            .enumerate()
            .map(|(i, _)| kept.iter().any(|k| k.0 == i))
            .collect();
        loop {
            let mut changed = false;
            for a in 0..alive.len() {
                for b in 0..alive.len() {
                    if alive[a] && alive[b] && !alive[group.table[a][b]] {
                        alive[b] = false;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        kept.retain(|k| alive[k.0]);
        if kept.len() <= 1 {
            return Ok(None);
        }
        // Generators.
        let mut generators = vec![];
        let mut generated = vec![kept[0].0];
        for position in 1..kept.len() {
            let index = kept[position].0;
            if generated.contains(&index) {
                continue;
            }
            generators.push(position);
            generated.push(index);
            loop {
                let mut added = false;
                for a in generated.clone() {
                    for b in generated.clone() {
                        let c = group.table[a][b];
                        if !generated.contains(&c) {
                            generated.push(c);
                            added = true;
                        }
                    }
                }
                if !added {
                    break;
                }
            }
        }
        // The orbits.
        let order = kept.len();
        let mut orbit = vec![u32::MAX; n];
        let (mut rep, mut share, mut orbit_weight) = (vec![], vec![], vec![]);
        for p in 0..n {
            if orbit[p] != u32::MAX {
                continue;
            }
            let slot = rep.len() as u32;
            let mut stabilizer = 0usize;
            for (_, _, perm, _) in &kept {
                let q = perm[p] as usize;
                orbit[q] = slot;
                if q == p {
                    stabilizer += 1;
                }
            }
            rep.push(p);
            share.push(self.grid.weight[p] / R::constant(stabilizer as f64));
            orbit_weight.push(self.grid.weight[p] * R::constant((order / stabilizer) as f64));
        }
        let rotations: Vec<Matrix3<f64>> = kept.iter().map(|k| group.operations[k.0]).collect();
        let harmonic_rotations: Vec<Vec<DMatrix<R>>> = rotations
            .iter()
            .map(|s| (0..=self.lmax).map(|l| wigner::<R>(s, l)).collect())
            .collect();
        let atom_maps = kept.iter().map(|k| k.3.clone()).collect();
        Ok(Some(Wedge {
            label: group.label.clone(),
            geometric_order: group.operations.len(),
            rotations,
            atom_maps,
            ops: kept.into_iter().map(|k| k.1).collect(),
            generators,
            rep,
            orbit,
            share,
            orbit_weight,
            dense: OnceLock::new(),
            harmonic_rotations,
        }))
    }
}

/// How an operation of the geometric group acts on the spin of a magnetic molecule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OperationKind {
    /// Maps every atom to an atom of the same moment (axial: `det(S) S m = m'`).
    Unitary,
    /// Maps every atom to an atom of the opposite moment: time reversal times the operation.
    Antiunitary,
    /// A collinear operation that exchanges the spin channels (up and down).
    SpinFlip,
    /// Maps the moments onto no moments: not a symmetry of the magnetic state.
    Broken,
}

/// The kind of every rotation `rotations[i]` (acting about the center, atoms mapped by
/// `partners[i]`) for the start moments `moments` (one vector per atom).
///
/// Without spin-orbit and with all moments along one axis (a collinear state) the spin is
/// decoupled from the space: an operation is unitary when it keeps every moment, and a spin flip
/// when it reverses every moment. With spin-orbit, or with moments off a common axis, the moments
/// are axial vectors: unitary when `det(S) S m_a = m_partner(a)`, antiunitary when it equals
/// `-m_partner(a)`. A nonmagnetic molecule (every moment below `tolerance`) has every operation
/// unitary; the time reversal of a spin-orbit molecule is the extra antiunitary element.
pub fn classify_operations(
    rotations: &[Matrix3<f64>],
    partners: &[Vec<usize>],
    moments: &[[f64; 3]],
    spin_orbit: bool,
    tolerance: f64,
) -> Vec<OperationKind> {
    let vectors: Vec<Vector3<f64>> = moments.iter().map(|m| Vector3::from(*m)).collect();
    let magnetic = vectors.iter().any(|m| m.norm() > tolerance);
    let axis = vectors
        .iter()
        .find(|m| m.norm() > tolerance)
        .map(|m| m.normalize());
    let collinear = axis.is_some_and(|a| {
        vectors
            .iter()
            .all(|m| m.cross(&a).norm() <= tolerance.max(1e-12))
    });
    rotations
        .iter()
        .zip(partners)
        .map(|(s, partner)| {
            if !magnetic {
                return OperationKind::Unitary;
            }
            let det = s.determinant();
            let test = |sign: f64, axial: bool| -> bool {
                vectors.iter().enumerate().all(|(a, m)| {
                    let moved = if axial { det * (s * m) } else { *m };
                    (sign * moved - vectors[partner[a]]).norm() <= tolerance
                })
            };
            if spin_orbit || !collinear {
                if test(1., true) {
                    OperationKind::Unitary
                } else if test(-1., true) {
                    OperationKind::Antiunitary
                } else {
                    OperationKind::Broken
                }
            } else if test(1., false) {
                OperationKind::Unitary
            } else if test(-1., false) {
                OperationKind::SpinFlip
            } else {
                OperationKind::Broken
            }
        })
        .collect()
}

/// The magnetic group of a molecule: the operations of its geometric point group (found at
/// `tolerance` bohr) with their kinds and the atom each sends every atom to.
pub struct MagneticOperations {
    pub label: String,
    pub rotations: Vec<Matrix3<f64>>,
    pub partners: Vec<Vec<usize>>,
    pub kinds: Vec<OperationKind>,
}

impl MagneticOperations {
    /// `(unitary, antiunitary or flipping)` operation counts; broken ones are in neither.
    pub fn counts(&self) -> (usize, usize) {
        let unitary = self
            .kinds
            .iter()
            .filter(|k| **k == OperationKind::Unitary)
            .count();
        let other = self
            .kinds
            .iter()
            .filter(|k| matches!(k, OperationKind::Antiunitary | OperationKind::SpinFlip))
            .count();
        (unitary, other)
    }
}

/// The geometric group of the atoms and the kind of each operation for `moments`.
pub fn magnetic_operations(
    positions: &[[f64; 3]],
    numbers: &[u8],
    moments: &[[f64; 3]],
    spin_orbit: bool,
    tolerance: f64,
) -> Result<MagneticOperations> {
    let group = PointGroup::of(positions, numbers, tolerance, 3)?;
    let centered: Vec<Vector3<f64>> = positions
        .iter()
        .map(|p| Vector3::from(*p) - group.center)
        .collect();
    let mut rotations = vec![];
    let mut partners = vec![];
    for s in &group.operations {
        if let Some(map) = image_atoms(&centered, numbers, s) {
            rotations.push(*s);
            partners.push(map);
        }
    }
    let kinds = classify_operations(&rotations, &partners, moments, spin_orbit, 1e-4);
    Ok(MagneticOperations {
        label: group.label,
        rotations,
        partners,
        kinds,
    })
}
