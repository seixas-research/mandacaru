//! Spinor & Bloch band irrep classification, connectivity tracking, irrep-projected eigensolver,
//! double-group optical transition selection rules, and live PAW crystal
//! double-group adapters.
use super::setup::{symmetry::rotation_tables, PeriodicSetup};
use super::space_group::{
    detect::{detect, Magnetism, Structure, Tolerances},
    double_group::{CorepKind, DoubleElement, DoubleGroup},
};
use super::wannier::sampling::lattice as crystal_lattice;
use super::{invalid, solver, Crystal, KPoint, PeriodicResult};
use crate::real::PeriodicReal;
use mandacaru_math::linalg::eigen;
use mandacaru_math::storage::MatrixSource;
use mandacaru_math::C64;
use mandacaru_math::{product, raised_tolerance, Context, Real, Reservation, Result};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;
use std::collections::HashMap;
use std::f64::consts::PI;

/// The largest entry of `H` between two irrep blocks (Hartree) that a block solve drops. A
/// Hamiltonian that couples the blocks more than this is not the Hamiltonian of the symmetric
/// crystal, and its `k`-point is solved whole. The dropped part turns a state by about
/// `coupling / gap` (a level moves by `coupling^2 / gap`), so 1e-11 keeps the density of a gap of
/// 0.01 Ha within 1e-9, the force gate; the measured couplings of the symmetric crystals are
/// 1e-14 to 1e-13.
pub const COUPLING_TOLERANCE: f64 = 1e-11;
/// How far an irrep projector's eigenvalues may be from 0 and 1: the representation matrices of
/// the operations must close, with the lattice phases of `k`, to the projective product of the
/// double group.
const PROJECTOR_TOLERANCE: f64 = 1e-8;
/// `max |D^H S D - S|` over the operations: the Bloch basis must be mapped onto itself.
const OVERLAP_TOLERANCE: f64 = 1e-8;
/// The most unitary operations a little group may hold to be blocked. The group algebra
/// (`DoubleGroup`) costs about the cube of the double-group order at every `k`, and a
/// non-primitive cell lists its pure translations among the operations.
pub const MAX_LITTLE_GROUP: usize = 96;
/// The `n x n` complex matrices the construction of the projectors of one point holds at once, at
/// most, besides the blocks it returns (counted in [`IrrepProjectors::from_source`]): the
/// Loewdin matrices and their product with the overlap, the sum over the group of one irrep, the
/// projector with its temporaries, and the eigensolve of the projector. A bound with room: a
/// counting allocator (`memory_alloc::periodic_irrep_blocks_memory`) measures 9.7 matrices at the
/// peak, the two of the blocks included, for silicon at `n` = 8 and `n` = 16 (little group of 96
/// elements).
const CONSTRUCTION_MATRICES: usize = 24;

/// A tolerance of this file as the scalar `R` resolves it: as entered at float64, and never below
/// 64 roundings of the quantity it bounds (a sum over the basis of products of entries of order
/// one) at float32.
fn bound<R: Real>(tolerance: f64) -> f64 {
    raised_tolerance::<R>(tolerance, 64).report()
}

/// The bytes the tables of `group` hold: the elements, the products and the lattice phases of
/// every pair, the inverses and the characters.
fn group_bytes(group: &DoubleGroup) -> usize {
    table_bytes(
        group.unitary.len(),
        group.anti_unitary.len(),
        group.irreps.len(),
    )
}

/// The most bytes the tables of the double group of a little group of `order` operations can hold,
/// known before the group is built: at most `2 * order` unitary elements (each operation and its
/// `bar_E` partner), as many anti-unitary ones and as many irreps (a group has no more classes
/// than elements). `build` reserves it ahead of [`DoubleGroup::from_description`], whose tables
/// are the first allocation of a point; `order` is at most [`MAX_LITTLE_GROUP`], so the bound is a
/// fixed, small number of megabytes.
fn group_bytes_bound(order: usize) -> usize {
    table_bytes(2 * order, 2 * order, 2 * order)
}

/// The tables of a double group with `unitary` unitary and `anti_unitary` anti-unitary elements and
/// `irreps` irreps: the elements, the products and the lattice phases of every pair, the inverses
/// and the characters.
fn table_bytes(unitary: usize, anti_unitary: usize, irreps: usize) -> usize {
    let elements = (unitary + anti_unitary) * std::mem::size_of::<DoubleElement>();
    let pairs = unitary * unitary * (std::mem::size_of::<usize>() + std::mem::size_of::<C64>());
    let characters = irreps * unitary * std::mem::size_of::<C64>();
    elements + pairs + characters + unitary * std::mem::size_of::<usize>()
}

/// Why one `k`-point is diagonalized whole, with no irrep blocks.
#[derive(Clone, Debug, PartialEq)]
pub enum WholeReason {
    /// The solve was asked to run without blocks.
    Off,
    /// The crystal kept no symmetry operation (`symmetry=False`, or none survived the grid).
    NoOperations,
    /// A hybrid, scalar or spinor: its exact-exchange operator is not symmetrized, and hybrids
    /// keep the whole solve at every `k`-point.
    Hybrid,
    /// The little group of `k` is the identity: one block, nothing to save.
    LittleGroupIdentity,
    /// The little group of `k` is larger than [`MAX_LITTLE_GROUP`].
    LittleGroupTooLarge { order: usize },
    /// The operations do not map the Bloch basis onto itself (`max |D^H S D - S|`).
    OverlapNotInvariant { residual: f64 },
    /// The bare one-body operator `fixed(k)` (with the spin-orbit term of a spinor) has a part
    /// between the blocks.
    BareOperatorCoupled { coupling: f64 },
    /// The irrep projectors could not be built; the message says which check refused.
    Refused(String),
    /// The projectors did not fit in the memory budget.
    Budget,
    /// The blocks were built, but the Hamiltonian of the last iteration has a part between them
    /// above [`COUPLING_TOLERANCE`], so that iteration solved the point whole.
    HamiltonianCoupled { coupling: f64 },
    /// The point belongs to another rank of a group the crystal is split across: this rank did
    /// not solve it, so it holds no record of how.
    OtherRank,
}

impl std::fmt::Display for WholeReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Off => write!(f, "blocks switched off"),
            Self::NoOperations => write!(f, "the crystal kept no symmetry operation"),
            Self::Hybrid => write!(f, "a hybrid keeps the whole solve"),
            Self::LittleGroupIdentity => write!(f, "the little group of k is the identity"),
            Self::LittleGroupTooLarge { order } => write!(
                f,
                "the little group of k has {order} operations (more than {MAX_LITTLE_GROUP})"
            ),
            Self::OverlapNotInvariant { residual } => write!(
                f,
                "the operations do not map the Bloch basis onto itself (|D^H S D - S| {residual:.2e})"
            ),
            Self::BareOperatorCoupled { coupling } => write!(
                f,
                "the bare one-body operator couples the blocks by {coupling:.2e} Ha"
            ),
            Self::Refused(message) => write!(f, "{message}"),
            Self::Budget => write!(f, "the projectors do not fit in the memory budget"),
            Self::HamiltonianCoupled { coupling } => write!(
                f,
                "the Hamiltonian couples the blocks by {coupling:.2e} Ha (more than \
                 {COUPLING_TOLERANCE:.0e})"
            ),
            Self::OtherRank => write!(f, "the point belongs to another rank"),
        }
    }
}

/// How one `k`-point was diagonalized in the last iteration of a finished solve (the record
/// [`KBlocking`] gives of the setup, with the per-iteration fallback added).
#[derive(Clone, Debug, PartialEq)]
pub enum PointBlocking {
    Blocked,
    Whole(WholeReason),
}

/// How one `k`-point of a crystal is diagonalized: block by block, or whole with the reason.
#[derive(Clone, Debug)]
pub enum KBlocking<R: Real = f64> {
    Blocked(IrrepProjectors<R>),
    Whole(WholeReason),
}

impl<R: Real> KBlocking<R> {
    pub fn projectors(&self) -> Option<&IrrepProjectors<R>> {
        match self {
            Self::Blocked(projectors) => Some(projectors),
            Self::Whole(_) => None,
        }
    }

    /// How the point was solved in the last iteration: `coupled` is the part of its Hamiltonian
    /// between the blocks when that iteration found it above [`COUPLING_TOLERANCE`] and solved
    /// the point whole (`None` when the blocks solved it).
    pub fn outcome(&self, coupled: Option<f64>) -> PointBlocking {
        match (self, coupled) {
            (Self::Blocked(_), None) => PointBlocking::Blocked,
            (Self::Blocked(_), Some(coupling)) => {
                PointBlocking::Whole(WholeReason::HamiltonianCoupled { coupling })
            }
            (Self::Whole(reason), _) => PointBlocking::Whole(reason.clone()),
        }
    }
}

/// What a block solve of one Hamiltonian gives: `Ok((eigenvalues, AO eigenvectors, Lowdin
/// eigenvectors))`, or `Err(coupling)` when the Hamiltonian has that part (Hartree) between the
/// blocks and must be solved whole.
pub(super) type ExactSolve<R> =
    std::result::Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>), f64>;

/// One degenerate band cluster at `k` classified under [`DoubleGroup`].
#[derive(Clone, Debug)]
pub struct BandCluster {
    pub lo: usize,
    pub hi: usize,
    pub energy: f64,
    pub irreps: Vec<(usize, f64)>,
    pub dominant_irrep: usize,
    pub corep: CorepKind,
}

/// Band irrep assignment and unitarity residuals for one `k`-point.
#[derive(Clone, Debug)]
pub struct BandIrreps {
    pub clusters: Vec<BandCluster>,
    pub max_unitarity_error: f64,
}

/// Output of [`IrrepProjectors::solve_hamiltonian`]: sorted eigenvalues, AO eigenvectors, Loewdin
/// eigenvectors, and per-band irrep index.
#[derive(Clone, Debug)]
pub struct IrrepSolved<R: Real = f64> {
    pub eigenvalues: Vec<R>,
    pub eigenvectors: DMatrix<Complex<R>>,
    pub lowdin_eigenvectors: DMatrix<Complex<R>>,
    pub band_irreps: Vec<usize>,
    /// The largest entry of `H` between two blocks, which the block solve dropped (reported in
    /// float64).
    pub coupling: f64,
}

/// One invariant double-group irrep subspace for a single `k`-point (`q_ao = S^{-1/2} q_low`).
#[derive(Clone, Debug)]
pub struct IrrepBlock<R: Real = f64> {
    pub irrep: usize,
    pub q_low: DMatrix<Complex<R>>,
    pub q_ao: DMatrix<Complex<R>>,
}

/// Precomputed Loewdin-orthonormal symmetry projectors reused across SCF iterations to
/// block-diagonalize `H(k)` under `DoubleGroup`.
#[derive(Clone, Debug)]
pub struct IrrepProjectors<R: Real = f64> {
    pub double_group: DoubleGroup,
    pub blocks: Vec<IrrepBlock<R>>,
    pub basis_dim: usize,
}

impl<R: Real> IrrepProjectors<R> {
    /// The projectors of the little group `dg_k` on the basis of `overlap`, with the matrix of
    /// each element produced on demand by `action(dg_k, g)` (element `g` of `dg_k.unitary`), so
    /// that no more than one of them is alive at a time: the construction holds about
    /// [`CONSTRUCTION_MATRICES`] matrices of the basis dimension whatever the order of the group,
    /// where the whole list of them takes `|G|` of them. What it holds (that, the blocks it
    /// returns and the group) is reserved from `ctx` before this function allocates it, and a
    /// budget that cannot hold it gives [`WholeReason::Budget`]; the reservation is released on
    /// return, and [`Self::bytes`] is what the caller keeps. The group itself is built by the
    /// caller before the call: the crystal's `build` reserves `group_bytes_bound` for it first. An overlap that the operations do not map onto
    /// itself (`OVERLAP_TOLERANCE`) gives [`WholeReason::OverlapNotInvariant`].
    pub fn from_source(
        ctx: &Context,
        dg_k: DoubleGroup,
        overlap: &DMatrix<Complex<R>>,
        action: impl Fn(&DoubleGroup, usize) -> Result<DMatrix<Complex<R>>>,
    ) -> Result<std::result::Result<Self, WholeReason>> {
        let n = overlap.nrows();
        if overlap.ncols() != n {
            return Err(invalid(
                "irrep-projector construction dimensions do not match",
            ));
        }
        let bytes = product(&[
            CONSTRUCTION_MATRICES + 2,
            n,
            n,
            2 * std::mem::size_of::<R>(),
        ])?
        .checked_add(group_bytes(&dg_k))
        .ok_or(mandacaru_math::Error::Overflow)?;
        let _held = match ctx.reserve(bytes) {
            Ok(held) => held,
            Err(mandacaru_math::Error::Budget { .. }) => return Ok(Err(WholeReason::Budget)),
            Err(error) => return Err(error),
        };
        let mut residual = 0.0_f64;
        for g in 0..dg_k.unitary.len() {
            let d = action(&dg_k, g)?;
            if d.shape() != (n, n) {
                return Err(invalid(
                    "irrep-projector construction dimensions do not match",
                ));
            }
            residual = residual.max(overlap_defect(overlap, &d));
        }
        if residual > bound::<R>(OVERLAP_TOLERANCE) {
            return Ok(Err(WholeReason::OverlapNotInvariant { residual }));
        }
        let blocks = Self::assemble(&dg_k, overlap, &mut |g| action(&dg_k, g))?;
        Ok(Ok(Self {
            double_group: dg_k,
            blocks,
            basis_dim: n,
        }))
    }

    /// The blocks of `dg_k` on the basis of `overlap`, the matrix of element `g` coming from
    /// `action(g)` as many times as an irrep asks for it: the sum over the group of an irrep is
    /// one `n x n` matrix, so the peak is a fixed number of them (the Loewdin matrices, the sum,
    /// the projector and the eigensolve), not the group's order.
    fn assemble(
        dg_k: &DoubleGroup,
        overlap: &DMatrix<Complex<R>>,
        action: &mut dyn FnMut(usize) -> Result<DMatrix<Complex<R>>>,
    ) -> Result<Vec<IrrepBlock<R>>> {
        let n = overlap.nrows();
        let one = |x: R| Complex::new(x, R::ZERO);
        let s_herm = (overlap + overlap.adjoint()) * one(R::constant(0.5));
        let (s_vals, s_vecs) = eigen(s_herm)?;
        if s_vals.iter().any(|&v| v <= R::constant(1e-10)) {
            return Err(invalid("overlap matrix is singular in irrep projectors"));
        }
        let inv_sqrt = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            n,
            s_vals
                .iter()
                .map(|&v| one(R::ONE / nalgebra::ComplexField::sqrt(v))),
        ));
        let lowdin = &s_vecs * inv_sqrt * s_vecs.adjoint();
        drop(s_vecs);
        // The unitary Lowdin representation is `U_low[g] = S^{-1/2} (S D_ao[g]) S^{-1/2}`, and
        // the projector is linear in it: sum the actions of an irrep first, then transform once.
        let lowdin_overlap = &lowdin * overlap;
        let inv_order = 1. / dg_k.unitary.len() as f64;
        let mut blocks = Vec::new();
        let mut total_cols = 0usize;
        for irrep in &dg_k.irreps {
            let scale = irrep.dimension as f64 * inv_order;
            let mut summed = DMatrix::<Complex<R>>::zeros(n, n);
            for (g, &chi) in irrep.characters.iter().enumerate().take(dg_k.unitary.len()) {
                let d = action(g)?;
                if d.shape() != (n, n) {
                    return Err(invalid(
                        "irrep-projector construction dimensions do not match",
                    ));
                }
                // A character of the group's table, rounded once to the scalar of the run.
                let chi = Complex::new(R::constant(chi.re), R::constant(-chi.im));
                for (sum, value) in summed.iter_mut().zip(d.iter()) {
                    *sum += *value * chi;
                }
            }
            // The projector of an irrep the basis does not carry is zero (the spinor irreps of a
            // scalar basis, on which `bar_E` acts as the identity); a nonzero one has norm >= 1.
            if summed.norm() * R::constant(scale) < R::constant(1e-6) {
                continue;
            }
            let p_alpha = &lowdin_overlap * summed * &lowdin * one(R::constant(scale));
            let p_alpha = (&p_alpha + p_alpha.adjoint()) * one(R::constant(0.5));
            let (p_vals, p_vecs) = eigen(p_alpha)?;
            let half = R::constant(0.5);
            let deviation = p_vals
                .iter()
                .map(|&v| {
                    let (from_zero, from_one) = (v.mag(), (v - R::ONE).mag());
                    if from_zero < from_one {
                        from_zero
                    } else {
                        from_one
                    }
                })
                .fold(R::ZERO, |m, v| if v > m { v } else { m })
                .report();
            if deviation > bound::<R>(PROJECTOR_TOLERANCE) {
                return Err(invalid(format!(
                    "irrep projector eigenvalues are {deviation:.2e} from 0 and 1; the basis \
                     actions do not close to the projective product of the little group"
                )));
            }
            let cols: Vec<usize> = (0..n).filter(|&i| p_vals[i] > half).collect();
            if cols.is_empty() {
                continue;
            }
            let q_low = DMatrix::from_fn(n, cols.len(), |r, c| p_vecs[(r, cols[c])]);
            let q_ao = &lowdin * &q_low;
            total_cols += cols.len();
            blocks.push(IrrepBlock {
                irrep: irrep.index,
                q_low,
                q_ao,
            });
        }
        if total_cols != n {
            return Err(invalid(
                "irrep subspaces do not span the full basis dimension; check D_ao compatibility with S",
            ));
        }
        Ok(blocks)
    }

    /// The bytes a point of the crystal keeps: the blocks (`q_low` and `q_ao`, complex) and the
    /// tables of the group.
    pub fn bytes(&self) -> usize {
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| 2 * b.q_low.len() * 2 * std::mem::size_of::<R>())
            .sum();
        blocks + group_bytes(&self.double_group)
    }
}

impl<R: PeriodicReal> IrrepProjectors<R> {
    /// How `point` of the crystal `c` is diagonalized, scalar or spinor: block by block when its
    /// little group (the operations that keep every moment; `R k = k` up to a reciprocal lattice
    /// vector) has more than the identity, the Bloch basis is mapped onto itself and the
    /// projectors close; otherwise whole, with the reason. A hybrid crystal, scalar or spinor, is
    /// whole at every point (its exact-exchange operator is not symmetrized, and the hybrid work is
    /// held where it is). A refusal of the group algebra or of the projectors is a reason, never
    /// an error of the run (the whole solve is exact); only a resource error propagates.
    pub fn for_crystal_point(c: &Crystal<R>, point: &KPoint<R>) -> Result<KBlocking<R>> {
        if c.screened_exchange()?.is_some() {
            return Ok(KBlocking::Whole(WholeReason::Hybrid));
        }
        let Some(ops) = kept_operations(c)? else {
            return Ok(KBlocking::Whole(WholeReason::NoOperations));
        };
        match Self::build(c, point, &ops) {
            Ok(Ok(projectors)) => Ok(KBlocking::Blocked(projectors)),
            Ok(Err(reason)) => Ok(KBlocking::Whole(reason)),
            Err(
                error @ (mandacaru_math::Error::Budget { .. }
                | mandacaru_math::Error::Allocation
                | mandacaru_math::Error::LayoutBudget(_)
                | mandacaru_math::Error::Overflow
                | mandacaru_math::Error::Interrupted(_)),
            ) => Err(error),
            Err(refusal) => Ok(KBlocking::Whole(WholeReason::Refused(refusal.to_string()))),
        }
    }

    fn build(
        c: &Crystal<R>,
        point: &KPoint<R>,
        ops: &crate::description::Operations,
    ) -> Result<std::result::Result<Self, WholeReason>> {
        let lattice = crystal_lattice(&c.grid);
        let order = DoubleGroup::little_group_order(ops, &lattice, point.fractional)?;
        if order <= 1 {
            return Ok(Err(WholeReason::LittleGroupIdentity));
        }
        if order > MAX_LITTLE_GROUP {
            return Ok(Err(WholeReason::LittleGroupTooLarge { order }));
        }
        // The group's tables are reserved at their bound before they are built; `from_source`
        // reserves the actual tables with the rest of its work, and this one is returned after it.
        let group_held = match c.context.reserve(group_bytes_bound(order)) {
            Ok(held) => held,
            Err(mandacaru_math::Error::Budget { .. }) => return Ok(Err(WholeReason::Budget)),
            Err(error) => return Err(error),
        };
        let dg_k = DoubleGroup::from_description(ops, &lattice, Some(point.fractional))?;
        let layout = crystal_ao_layout(c)?;
        let overlap = full_overlap(c, point);
        // The matrices of the operations on the basis are formed in the scalar of the crystal
        // (the group's tables are rounded once).
        let projectors = match Self::from_source(&c.context, dg_k, &overlap, |dg, g| {
            layout.action::<R>(dg, &dg.unitary[g])
        })? {
            Ok(projectors) => projectors,
            Err(reason) => return Ok(Err(reason)),
        };
        drop(group_held);
        // The density-independent operator (kinetic, ions, spin-orbit) must not couple the blocks:
        // its copy and the products of the coupling are a few matrices of the basis dimension.
        let n = overlap.nrows();
        let _held = match c
            .context
            .reserve(product(&[4, n, n, 2 * std::mem::size_of::<R>()])?)
        {
            Ok(held) => held,
            Err(mandacaru_math::Error::Budget { .. }) => return Ok(Err(WholeReason::Budget)),
            Err(error) => return Err(error),
        };
        let coupling = projectors.coupling(&bare_operator(c, point));
        if coupling > bound::<R>(COUPLING_TOLERANCE) {
            return Ok(Err(WholeReason::BareOperatorCoupled { coupling }));
        }
        Ok(Ok(projectors))
    }

    /// The largest entry of `hamiltonian` between two blocks (Hartree): what a block solve drops.
    pub fn coupling(&self, hamiltonian: &DMatrix<Complex<R>>) -> f64 {
        let mut coupling = 0.0_f64;
        for (position, block) in self.blocks.iter().enumerate() {
            let h_q = hamiltonian * &block.q_ao;
            for later in &self.blocks[position + 1..] {
                let between = later.q_ao.adjoint() * &h_q;
                coupling = between
                    .iter()
                    .map(|v| nalgebra::ComplexField::modulus(*v).report())
                    .fold(coupling, f64::max);
            }
        }
        coupling
    }

    /// The solve of `hamiltonian` by blocks, or the part of it between the blocks when that is
    /// more than [`COUPLING_TOLERANCE`] (a Hamiltonian that is not the symmetric crystal's: the
    /// caller solves it whole and records the coupling).
    ///
    /// The blocks are solved densely whatever `Options::eigensolver` says. The iterative
    /// eigensolvers (Davidson, RMM-DIIS) of the whole solve both end in a Rayleigh-Ritz step over
    /// the full `n`-dimensional space, which is one dense `n x n` eigenproblem, so they return the
    /// dense spectrum (to rounding) at no lower cost than `sum n_i^3` of the blocks.
    pub(super) fn solve_exact(&self, hamiltonian: &DMatrix<Complex<R>>) -> Result<ExactSolve<R>> {
        let solved = self.solve_hamiltonian(hamiltonian)?;
        Ok(if solved.coupling <= bound::<R>(COUPLING_TOLERANCE) {
            Ok((
                solved.eigenvalues,
                solved.eigenvectors,
                solved.lowdin_eigenvectors,
            ))
        } else {
            Err(solved.coupling)
        })
    }

    /// Block-diagonalize `hamiltonian` in the precomputed invariant irrep subspaces and reconstruct
    /// energy-sorted AO and Loewdin eigenvectors. `coupling` reports the part of `hamiltonian`
    /// between the blocks, which this solve drops.
    pub fn solve_hamiltonian(&self, hamiltonian: &DMatrix<Complex<R>>) -> Result<IrrepSolved<R>> {
        let n = self.basis_dim;
        if hamiltonian.shape() != (n, n) {
            return Err(invalid(
                "Hamiltonian dimension mismatch in IrrepProjectors::solve_hamiltonian",
            ));
        }
        let mut collected: Vec<(R, Vec<Complex<R>>, Vec<Complex<R>>, usize)> =
            Vec::with_capacity(n);
        let mut coupling = 0.0_f64;
        for (position, block) in self.blocks.iter().enumerate() {
            let h_q = hamiltonian * &block.q_ao;
            let h_sub = block.q_ao.adjoint() * &h_q;
            for later in &self.blocks[position + 1..] {
                let between = later.q_ao.adjoint() * &h_q;
                coupling = between
                    .iter()
                    .map(|v| nalgebra::ComplexField::modulus(*v).report())
                    .fold(coupling, f64::max);
            }
            let h_sub = (&h_sub + h_sub.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
            let (vals, vecs) = eigen(h_sub)?;
            let ao_vecs = &block.q_ao * &vecs;
            let low_vecs = &block.q_low * &vecs;
            for b in 0..vals.len() {
                let ao_col: Vec<Complex<R>> = (0..n).map(|r| ao_vecs[(r, b)]).collect();
                let low_col: Vec<Complex<R>> = (0..n).map(|r| low_vecs[(r, b)]).collect();
                collected.push((vals[b], ao_col, low_col, block.irrep));
            }
        }
        collected.sort_by(|a, b| a.0.total_order(b.0));
        let mut eigenvalues = Vec::with_capacity(n);
        let mut eigenvectors = DMatrix::<Complex<R>>::zeros(n, n);
        let mut lowdin_eigenvectors = DMatrix::<Complex<R>>::zeros(n, n);
        let mut band_irreps = Vec::with_capacity(n);
        for (col_idx, (e, ao_col, low_col, irr)) in collected.into_iter().enumerate() {
            eigenvalues.push(e);
            band_irreps.push(irr);
            for r in 0..n {
                eigenvectors[(r, col_idx)] = ao_col[r];
                lowdin_eigenvectors[(r, col_idx)] = low_col[r];
            }
        }
        Ok(IrrepSolved {
            eigenvalues,
            eigenvectors,
            lowdin_eigenvectors,
            band_irreps,
            coupling,
        })
    }
}

/// How every `k`-point of `c` is diagonalized (`KBlocking`, in the order of `c.points`): the one
/// record of which points the SCF solves by irrep blocks and why the others are solved whole.
/// A blocked point's projectors are reserved from the context as soon as they are built, and the
/// reservations are returned with the record (hold them as long as the blocks are used); a point
/// whose projectors do not fit in what the budget has left is whole, [`WholeReason::Budget`].
pub fn irrep_blocking<R: PeriodicReal>(
    c: &Crystal<R>,
) -> Result<(Vec<KBlocking<R>>, Vec<Reservation>)> {
    irrep_blocking_among(c, 0..c.points.len())
}

/// [`irrep_blocking`] of the points `owned` of a crystal split across ranks: the other points are
/// [`WholeReason::OtherRank`], with no projectors. `owned` is within the crystal's share.
pub(crate) fn irrep_blocking_among<R: PeriodicReal>(
    c: &Crystal<R>,
    owned: std::ops::Range<usize>,
) -> Result<(Vec<KBlocking<R>>, Vec<Reservation>)> {
    c.require_listed_share()?;
    if owned.start > owned.end || owned.end > c.points.len() {
        return Err(invalid(format!(
            "the points {}..{} are not points of a crystal of {} k-points",
            owned.start,
            owned.end,
            c.points.len()
        )));
    }
    if owned.start < c.share.points.start || owned.end > c.share.points.end {
        c.require_whole("the irrep blocking of points this rank does not hold")?;
    }
    let first = owned.start;
    let points = c.context.map_independent(owned.len(), |offset| {
        let index = first + offset;
        let how = IrrepProjectors::for_crystal_point(c, &c.points[index])?;
        let KBlocking::Blocked(projectors) = &how else {
            return Ok((how, None));
        };
        match c.context.reserve(projectors.bytes()) {
            Ok(held) => Ok((how, Some(held))),
            Err(mandacaru_math::Error::Budget { .. }) => {
                Ok((KBlocking::Whole(WholeReason::Budget), None))
            }
            Err(error) => Err(error),
        }
    })?;
    let elsewhere = || KBlocking::Whole(WholeReason::OtherRank);
    let mut blocking = Vec::with_capacity(c.points.len());
    blocking.extend((0..owned.start).map(|_| elsewhere()));
    let mut held = Vec::new();
    for (how, reservation) in points {
        blocking.push(how);
        held.extend(reservation);
    }
    blocking.extend((owned.end..c.points.len()).map(|_| elsewhere()));
    Ok((blocking, held))
}

/// Build unitary representation matrices `U_band[g] = C^H * S * D_ao[g] * C` on a degenerate cluster
/// and classify it against `dg_k.irreps` (`ao_actions[g]` corresponds to `dg_k.unitary[g]`).
pub fn classify_bloch_bands<R: PeriodicReal>(
    dg_k: &DoubleGroup,
    energies: &[R],
    overlap: &DMatrix<Complex<R>>,
    coeffs: &DMatrix<Complex<R>>,
    ao_actions: &[DMatrix<Complex<R>>],
    degeneracy_tol: f64,
) -> Result<BandIrreps> {
    let n_basis = overlap.nrows();
    let n_bands = coeffs.ncols();
    if overlap.ncols() != n_basis
        || coeffs.nrows() != n_basis
        || energies.len() != n_bands
        || ao_actions.len() != dg_k.unitary.len()
        || ao_actions.iter().any(|m| m.shape() != (n_basis, n_basis))
    {
        return Err(invalid(
            "band irrep classification inputs have inconsistent dimensions",
        ));
    }
    let s_d_ops: Vec<DMatrix<Complex<R>>> = ao_actions.iter().map(|d| overlap * d).collect();
    let degeneracy = raised_tolerance::<R>(degeneracy_tol, 16);
    let mut clusters = Vec::new();
    let mut max_unitarity_error = 0.0_f64;
    let mut lo = 0;
    while lo < n_bands {
        let mut hi = lo + 1;
        while hi < n_bands && (energies[hi] - energies[lo]).mag() <= degeneracy {
            hi += 1;
        }
        let d = hi - lo;
        let c_sub = coeffs.columns(lo, d);
        let mut mats = Vec::with_capacity(dg_k.unitary.len());
        for sd in &s_d_ops {
            let m_g = c_sub.adjoint() * sd * c_sub;
            let err = (&m_g * m_g.adjoint() - DMatrix::<Complex<R>>::identity(d, d))
                .iter()
                .map(|c| nalgebra::ComplexField::modulus(*c).report())
                .fold(0., f64::max);
            max_unitarity_error = max_unitarity_error.max(err);
            mats.push(m_g);
        }
        let irreps = dg_k.classify_representation(&mats)?;
        let dominant_irrep = irreps
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
            .ok_or_else(|| invalid("band cluster failed to match any double-group irrep"))?;
        let corep = dg_k.irreps[dominant_irrep].corep;
        clusters.push(BandCluster {
            lo,
            hi,
            energy: (energies[lo..hi].iter().copied().sum::<R>() / R::constant(d as f64)).report(),
            irreps,
            dominant_irrep,
            corep,
        });
        lo = hi;
    }
    Ok(BandIrreps {
        clusters,
        max_unitarity_error,
    })
}

/// Track band-cluster connectivity between two nearby `k`-points via Bloch overlap `|C_a^H S C_b|`,
/// returning `(cluster_a, cluster_b, total_overlap_weight)` pairs.
pub fn track_band_connectivity<R: PeriodicReal>(
    clusters_a: &BandIrreps,
    coeffs_a: &DMatrix<Complex<R>>,
    overlap_ab: &DMatrix<Complex<R>>,
    clusters_b: &BandIrreps,
    coeffs_b: &DMatrix<Complex<R>>,
) -> Vec<(usize, usize, f64)> {
    let over = coeffs_a.adjoint() * overlap_ab * coeffs_b;
    let mut matches = Vec::with_capacity(clusters_a.clusters.len());
    for (ia, ca) in clusters_a.clusters.iter().enumerate() {
        let mut best_b = 0;
        let mut best_w = -R::ONE;
        for (ib, cb) in clusters_b.clusters.iter().enumerate() {
            let mut w = R::ZERO;
            for r in ca.lo..ca.hi {
                for c in cb.lo..cb.hi {
                    w += over[(r, c)].norm_sqr();
                }
            }
            let norm_w = w / R::constant((ca.hi - ca.lo).max(1) as f64);
            if norm_w > best_w {
                best_w = norm_w;
                best_b = ib;
            }
        }
        matches.push((ia, best_b, best_w.report()));
    }
    matches
}

/// Optical/multipole double-group selection mask (row-major `nv x nc`) for transitions
/// `v_irrep -> c_irrep` mediated by any operator component transforming as `dipole_irreps`.
pub fn dipole_selection_mask(
    dg: &DoubleGroup,
    v_irreps: &[usize],
    c_irreps: &[usize],
    dipole_irreps: &[usize],
) -> Result<Vec<bool>> {
    let mut out = Vec::with_capacity(v_irreps.len() * c_irreps.len());
    for &vi in v_irreps {
        for &ci in c_irreps {
            let mut allowed = false;
            for &di in dipole_irreps {
                if dg.allows_transition(vi, di, ci)? {
                    allowed = true;
                    break;
                }
            }
            out.push(allowed);
        }
    }
    Ok(out)
}

/// Result of classifying a converged PAW crystal `k`-point under its crystallographic or magnetic
/// double little group.
#[derive(Clone, Debug)]
pub struct CrystalBandIrreps {
    pub double_group: DoubleGroup,
    pub irreps: BandIrreps,
    /// `max_g ||D_ao[g]^H S D_ao[g] - S||_inf` verifying PAW overlap invariance.
    pub overlap_residual: f64,
}

/// Full `(n_basis, n_basis)` Bloch overlap matrix (`I_2 \otimes S` for spinor crystals,
/// `S` for scalar crystals).
pub fn full_overlap<R: PeriodicReal>(c: &Crystal<R>, point: &KPoint<R>) -> DMatrix<Complex<R>> {
    if !c.spinor {
        return point.overlap.clone();
    }
    let m = c.m;
    let mut s_full = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
    for s in 0..2 {
        s_full
            .view_mut((s * m, s * m), (m, m))
            .copy_from(&point.overlap);
    }
    s_full
}

/// Maximum `||D_ao[g]^H S D_ao[g] - S||_inf` across all unitary little-group operations `g`
/// (reported in float64 whatever the scalar of the matrices).
pub fn paw_overlap_residual<R: Real>(
    overlap: &DMatrix<Complex<R>>,
    ao_actions: &[DMatrix<Complex<R>>],
) -> f64 {
    ao_actions
        .iter()
        .map(|d| overlap_defect(overlap, d))
        .fold(0.0_f64, f64::max)
}

/// `max |D^H S D - S|` of one operation.
fn overlap_defect<R: Real>(overlap: &DMatrix<Complex<R>>, d: &DMatrix<Complex<R>>) -> f64 {
    (d.adjoint() * overlap * d - overlap)
        .iter()
        .map(|c| nalgebra::ComplexField::modulus(*c).report())
        .fold(0.0_f64, f64::max)
}

/// The density-independent one-body operator at `point`: `fixed(k)` (once per spin block for a
/// spinor) and the spin-orbit term.
fn bare_operator<R: PeriodicReal>(c: &Crystal<R>, point: &KPoint<R>) -> DMatrix<Complex<R>> {
    if !c.spinor {
        return point.fixed.clone();
    }
    let m = c.m;
    let mut bare = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
    for spin in 0..2 {
        bare.view_mut((spin * m, spin * m), (m, m))
            .copy_from(&point.fixed);
    }
    if let Some(soc) = point
        .spin_orbit
        .as_ref()
        .filter(|s| s.shape() == (2 * m, 2 * m))
    {
        bare += soc;
    }
    bare
}

/// The operations the crystal's fields are symmetrized with, which keep every moment: a band of
/// one spin channel is not an eigenvector of an operation that exchanges the channels. `None`
/// when the crystal kept no operation.
fn kept_operations<R: PeriodicReal>(
    c: &Crystal<R>,
) -> Result<Option<crate::description::Operations>> {
    let Some(ops) = c.description.as_ref().and_then(|d| d.operations.as_ref()) else {
        return Ok(None);
    };
    Ok(Some(match super::solver::spin_flips(c)? {
        Some(flips) => ops.without(flips),
        None => ops.clone(),
    }))
}

/// Build `DoubleGroup` at `k_frac` from `Crystal` (uses `description.operations` when present,
/// otherwise derives spatial space-group operations on `description.centers` for nonmagnetic or
/// time-reversal-invariant crystals).
pub fn crystal_double_group<R: PeriodicReal>(
    c: &Crystal<R>,
    k_frac: [f64; 3],
) -> Result<DoubleGroup> {
    let desc = c.description.as_ref().ok_or_else(|| {
        invalid("crystal double-group analysis needs the setup description block")
    })?;
    let lattice = crystal_lattice(&c.grid);
    if let Some(ops) = kept_operations(c)? {
        return DoubleGroup::from_description(&ops, &lattice, Some(k_frac));
    }
    if c.spinor && !c.time_reversal {
        return Err(invalid(
            "magnetic spinor crystals without stored operations require magnetic symmetry classification",
        ));
    }
    let mut labels = Vec::with_capacity(desc.centers.len());
    let mut kind_ids: HashMap<&str, u32> = HashMap::new();
    let mut fractional = Vec::with_capacity(desc.centers.len());
    let inv = lattice
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice"))?;
    for (i, center) in desc.centers.iter().enumerate() {
        let next_id = kind_ids.len() as u32 + 1;
        let id = *kind_ids
            .entry(desc.datasets[i].0.as_str())
            .or_insert(next_id);
        labels.push(id);
        let f = inv * Vector3::from(*center);
        fractional.push([f[0], f[1], f[2]]);
    }
    // The one detection; the lattice is the grid's (vectors as columns), as `Structure` takes it.
    let structure = Structure::from_columns(lattice, &fractional, &labels);
    let detection = detect(
        &c.context,
        &structure,
        &Magnetism::None,
        Tolerances::DEFAULT,
    )?;
    DoubleGroup::from_operations(&detection.operations, &lattice, None, Some(k_frac))
}

/// The basis layout the exact PAW AO transformation matrices `D_ao[g]` are built from
/// ([`AoLayout::action`] gives the matrix of one element): the atoms' images, the shells and the
/// slot of each function, prepared once, so that a caller that needs the matrices one at a time
/// (the irrep projectors) never holds the whole list of a little group.
#[derive(Debug)]
pub struct AoLayout {
    m: usize,
    lattice: Matrix3<f64>,
    centers: Vec<[f64; 3]>,
    frac_centers: Vec<Vector3<f64>>,
    atom_of: Vec<usize>,
    l_of: Vec<usize>,
    m_of: Vec<i32>,
    shell_rank: Vec<usize>,
    slot_by_key: HashMap<(usize, usize, usize, i32), Vec<usize>>,
    max_l: usize,
    spinor: bool,
}

/// The layout of the AO metadata: per function the atom, the angular momentum `l`, the order `m`
/// and the radial table, in the basis order of the crystal.
pub fn ao_layout(
    lattice: &Matrix3<f64>,
    centers: &[[f64; 3]],
    atom_of: &[usize],
    l_of: &[usize],
    m_of: &[i32],
    radial_of: &[usize],
    spinor: bool,
) -> Result<AoLayout> {
    let m = atom_of.len();
    if l_of.len() != m || m_of.len() != m || radial_of.len() != m {
        return Err(invalid(
            "PAW AO basis metadata slices must have equal length",
        ));
    }
    if centers.is_empty() || m == 0 {
        return Err(invalid("PAW AO basis cannot be empty"));
    }
    let inv_lattice = lattice
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice in PAW AO action"))?;
    let frac_centers: Vec<Vector3<f64>> = centers
        .iter()
        .map(|c| inv_lattice * Vector3::from(*c))
        .collect();
    // Rank distinct radial shells within each `(atom, l)` so DZ/TZ shells stay uniquely matched.
    let mut shell_rank = vec![0usize; m];
    let mut seen_tables: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut slot_by_key: HashMap<(usize, usize, usize, i32), Vec<usize>> = HashMap::new();
    for orb in 0..m {
        let key_al = (atom_of[orb], l_of[orb]);
        let tables = seen_tables.entry(key_al).or_default();
        let rank = match tables.iter().position(|&t| t == radial_of[orb]) {
            Some(pos) => pos,
            None => {
                tables.push(radial_of[orb]);
                tables.len() - 1
            }
        };
        shell_rank[orb] = rank;
        slot_by_key
            .entry((atom_of[orb], l_of[orb], rank, m_of[orb]))
            .or_default()
            .push(orb);
    }
    let max_l = *l_of.iter().max().unwrap_or(&0);
    Ok(AoLayout {
        m,
        lattice: *lattice,
        centers: centers.to_vec(),
        frac_centers,
        atom_of: atom_of.to_vec(),
        l_of: l_of.to_vec(),
        m_of: m_of.to_vec(),
        shell_rank,
        slot_by_key,
        max_l,
        spinor,
    })
}

impl AoLayout {
    /// The matrix `D_ao[g]` of the element `el` of `dg_k` on the basis: `(2m, 2m)` spin-major for a
    /// spinor layout, `(m, m)` otherwise, from the complex Condon-Shortley harmonic rotations
    /// (`Y_lm(R^-1 u) = sum_{m'} Y_{lm'}(u) T^l_{m m'}(R)^*`), the Bloch lattice shifts
    /// `exp(-2 pi i k . n_a)` and the `SU(2)` spinor matrices.
    pub fn action<R: Real>(
        &self,
        dg_k: &DoubleGroup,
        el: &DoubleElement,
    ) -> Result<DMatrix<Complex<R>>> {
        let Self {
            m,
            lattice,
            centers,
            frac_centers,
            atom_of,
            l_of,
            m_of,
            shell_rank,
            slot_by_key,
            max_l,
            spinor,
        } = self;
        let (m, max_l, spinor) = (*m, *max_l, *spinor);
        let w_f = el.rotation.map(f64::from);
        let tau = Vector3::from(el.translation);
        let tables = rotation_tables(&el.cartesian, max_l, 1e-6)?;
        let mut atom_map = Vec::with_capacity(centers.len());
        let mut atom_phase = Vec::with_capacity(centers.len());
        for frac_a in frac_centers {
            let moved = w_f * frac_a + tau;
            let mut best = None;
            let mut best_dist = f64::INFINITY;
            let mut best_shift = Vector3::zeros();
            for (b, frac_b) in frac_centers.iter().enumerate() {
                let diff = moved - frac_b;
                let shift = diff.map(f64::round);
                let dist = (lattice * (diff - shift)).norm();
                if dist < best_dist {
                    best_dist = dist;
                    best = Some(b);
                    best_shift = shift;
                }
            }
            if best_dist > 1e-3 {
                return Err(invalid(
                    "symmetry operation does not map crystal atomic centers onto themselves",
                ));
            }
            atom_map.push(best.ok_or_else(|| invalid("crystal has no atomic centers"))?);
            let dot = dg_k.k_frac[0] * best_shift[0]
                + dg_k.k_frac[1] * best_shift[1]
                + dg_k.k_frac[2] * best_shift[2];
            let angle = R::constant(-2. * PI * dot);
            atom_phase.push(Complex::new(angle.cos(), angle.sin()));
        }

        let mut d_spatial = DMatrix::<Complex<R>>::zeros(m, m);
        for orb_a in 0..m {
            let (a, l, m_a, rank) = (atom_of[orb_a], l_of[orb_a], m_of[orb_a], shell_rank[orb_a]);
            let b = atom_map[a];
            let phase = atom_phase[a];
            let t_l = &tables[l];
            let col_a = (m_a + l as i32) as usize;
            for m_b in -(l as i32)..=(l as i32) {
                let row_b = (m_b + l as i32) as usize;
                let table = t_l[(col_a, row_b)].conj();
                let coeff = phase * Complex::new(R::constant(table.re), R::constant(table.im));
                if nalgebra::ComplexField::modulus(coeff) < R::constant(1e-14) {
                    continue;
                }
                let targets = slot_by_key.get(&(b, l, rank, m_b)).ok_or_else(|| {
                    invalid("mapped atom lacks matching PAW basis shell under symmetry")
                })?;
                if targets.len() != 1 {
                    return Err(invalid("ambiguous PAW basis shell slot under symmetry"));
                }
                d_spatial[(targets[0], orb_a)] = coeff;
            }
        }

        if spinor {
            let mut d_full = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
            for s_out in 0..2 {
                for s_in in 0..2 {
                    let table = el.su2[s_out][s_in];
                    if table == C64::new(0., 0.) {
                        continue;
                    }
                    let spin_coeff = Complex::new(R::constant(table.re), R::constant(table.im));
                    let mut view = d_full.view_mut((s_out * m, s_in * m), (m, m));
                    view.copy_from(&(&d_spatial * spin_coeff));
                }
            }
            Ok(d_full)
        } else {
            Ok(d_spatial)
        }
    }
}

/// The [`AoLayout`] of a [`Crystal`], read from its `Description`.
pub fn crystal_ao_layout<R: PeriodicReal>(c: &Crystal<R>) -> Result<AoLayout> {
    let desc = c
        .description
        .as_ref()
        .ok_or_else(|| invalid("PAW AO actions require the crystal description block"))?;
    let lattice = crystal_lattice(&c.grid);
    let l_of: Vec<usize> = desc
        .function_table
        .iter()
        .map(|&t| desc.tables[t].l)
        .collect();
    ao_layout(
        &lattice,
        &desc.centers,
        &desc.function_atom,
        &l_of,
        &desc.function_m,
        &desc.function_table,
        c.spinor,
    )
}

/// The matrices `D_ao[g]` of every element of `dg_k` on the basis of a [`Crystal`], held at once
/// (a classification, which needs them all; the projectors take them one at a time).
pub fn paw_ao_actions<R: PeriodicReal>(
    dg_k: &DoubleGroup,
    c: &Crystal<R>,
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let layout = crystal_ao_layout(c)?;
    dg_k.unitary
        .iter()
        .map(|element| layout.action(dg_k, element))
        .collect()
}

fn point_exchange<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    point: &KPoint<R>,
    spin: usize,
) -> Result<Option<DMatrix<Complex<R>>>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    if c.screened_exchange()?.is_some() {
        Ok(Some(c.hybrid_exchange_at_k(
            &result.matrices,
            point,
            spin,
            result.options.exxdiv_treatment,
        )?))
    } else {
        Ok(None)
    }
}

/// Assemble `(hamiltonian, full_overlap)` in the AO (or spin-major spinor AO) basis for `point`
/// and spin channel `spin` from a converged `PeriodicResult`.
pub fn crystal_hamiltonian_and_overlap<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    point: &KPoint<R>,
    spin: usize,
) -> Result<(DMatrix<Complex<R>>, DMatrix<Complex<R>>)>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    if spin >= c.spins {
        return Err(invalid(format!(
            "spin index {spin} out of range for crystal with {} spin channel(s)",
            c.spins
        )));
    }
    let n = c.grid.index.points();
    let exchange = point_exchange(c, result, point, spin)?;
    let potential = result.potential.as_slice();
    let kinetic = super::optics::momentum::kinetic_potential(c, result, spin)?;
    let hubbard = result.projector_operator(spin);
    let potentials = |local| super::terms::Potentials {
        local,
        moments: result.moment_potential.as_slice(),
        kinetic,
        hubbard,
        sphere: None,
        exchange: exchange.as_ref(),
    };
    let h = if c.spinor {
        super::terms::spinor_hamiltonian(c, point, &potentials(potential))?
    } else {
        super::terms::hamiltonian(
            c,
            point,
            &potentials(&potential[spin * n..(spin + 1) * n]),
            None,
        )?
    };
    Ok((h, full_overlap(c, point)))
}

/// Classify a `KPoint`'s converged eigenvalues and AO eigenvectors under `dg_k`.
fn classify_point_states<R: PeriodicReal>(
    c: &Crystal<R>,
    point: &KPoint<R>,
    k_frac: [f64; 3],
    energies: &[R],
    coeffs: &DMatrix<Complex<R>>,
    degeneracy_tol: f64,
) -> Result<CrystalBandIrreps> {
    let dg_k = crystal_double_group(c, k_frac)?;
    let ao_actions = paw_ao_actions(&dg_k, c)?;
    let overlap = full_overlap(c, point);
    let overlap_residual = paw_overlap_residual(&overlap, &ao_actions);
    let irreps = classify_bloch_bands(
        &dg_k,
        energies,
        &overlap,
        coeffs,
        &ao_actions,
        degeneracy_tol,
    )?;
    Ok(CrystalBandIrreps {
        double_group: dg_k,
        irreps,
        overlap_residual,
    })
}

/// Classify the converged Bloch bands at mesh point `k_index` (`spin` channel) under `dg_k`.
pub fn classify_crystal_kpoint<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    spin: usize,
    k_index: usize,
    degeneracy_tol: f64,
) -> Result<CrystalBandIrreps>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    if spin >= c.spins || k_index >= c.points.len() {
        return Err(invalid("spin or k_index out of bounds for crystal result"));
    }
    let point = &c.points[k_index];
    let idx = spin * c.points.len() + k_index;
    let coeffs = result.coefficients[idx].matrix(&c.context)?;
    classify_point_states(
        c,
        point,
        point.fractional,
        &result.eigenvalues[idx],
        &coeffs,
        degeneracy_tol,
    )
}

/// Solve converged eigenvalues (including `c.reference`) and AO eigenvectors at an assembled
/// off-mesh `point` for `spin` channel.
fn solve_point_states<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    point: &KPoint<R>,
    spin: usize,
) -> Result<(Vec<R>, DMatrix<Complex<R>>)>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    if spin >= c.spins {
        return Err(invalid("spin index out of range for crystal"));
    }
    let n = c.grid.index.points();
    let exchange = point_exchange(c, result, point, spin)?;
    let potential = result.potential.as_slice();
    let (eps, coeffs, _) = solver::diagonalize_with_exchange(
        c,
        point,
        if c.spinor {
            potential
        } else {
            &potential[spin * n..(spin + 1) * n]
        },
        result.moment_potential.as_slice(),
        super::optics::momentum::kinetic_potential(c, result, spin)?,
        result.projector_operator(spin),
        exchange.as_ref(),
    )?;
    let energies: Vec<R> = eps.iter().map(|&e| e + c.reference).collect();
    Ok((energies, coeffs))
}

/// Solve converged states at an arbitrary high-symmetry `k_frac` using `setup` and classify
/// every degenerate Bloch band cluster under the crystallographic/magnetic double little group.
pub fn classify_crystal_at<R: PeriodicReal>(
    c: &Crystal<R>,
    setup: &PeriodicSetup,
    result: &PeriodicResult<R>,
    spin: usize,
    k_frac: [f64; 3],
    degeneracy_tol: f64,
) -> Result<(CrystalBandIrreps, Vec<R>, DMatrix<Complex<R>>)>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    if spin >= c.spins {
        return Err(invalid("spin index out of range for crystal"));
    }
    let points = setup.matrices_at::<R>(&c.context, &[k_frac], &[1.0])?;
    let point = &points[0];
    let (energies, coeffs) = solve_point_states(c, result, point, spin)?;
    let classified = classify_point_states(c, point, k_frac, &energies, &coeffs, degeneracy_tol)?;
    Ok((classified, energies, coeffs))
}

/// One point along a symmetry-labeled Bloch band path (`links_from_prev` gives
/// `(cluster_prev, cluster_cur, overlap_weight)` from the previous step via [`track_band_connectivity`]).
#[derive(Clone, Debug)]
pub struct KPathStepIrreps {
    pub k_frac: [f64; 3],
    pub classification: CrystalBandIrreps,
    pub energies: Vec<f64>,
    pub links_from_prev: Vec<(usize, usize, f64)>,
}

/// Solve converged Bloch states along `path_k`, classify every step under its crystallographic or
/// magnetic double little group `G_k`, and track continuous band-cluster connectivity across
/// consecutive steps along the path.
pub fn classify_kpath<R: PeriodicReal>(
    c: &Crystal<R>,
    setup: &PeriodicSetup,
    result: &PeriodicResult<R>,
    spin: usize,
    path_k: &[[f64; 3]],
    degeneracy_tol: f64,
) -> Result<Vec<KPathStepIrreps>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    if spin >= c.spins {
        return Err(invalid("spin index out of range for crystal"));
    }
    if path_k.is_empty() {
        return Err(invalid("band path k-point list cannot be empty"));
    }
    let weights = vec![1.0 / path_k.len() as f64; path_k.len()];
    let points = setup.matrices_at::<R>(&c.context, path_k, &weights)?;
    let mut out = Vec::with_capacity(path_k.len());
    let mut prev: Option<(BandIrreps, DMatrix<Complex<R>>)> = None;
    for (&k_frac, point) in path_k.iter().zip(&points) {
        let (energies, coeffs) = solve_point_states(c, result, point, spin)?;
        let classification =
            classify_point_states(c, point, k_frac, &energies, &coeffs, degeneracy_tol)?;
        let links_from_prev = match &prev {
            Some((prev_irreps, prev_coeffs)) => {
                let overlap = full_overlap(c, point);
                track_band_connectivity(
                    prev_irreps,
                    prev_coeffs,
                    &overlap,
                    &classification.irreps,
                    &coeffs,
                )
            }
            None => Vec::new(),
        };
        prev = Some((classification.irreps.clone(), coeffs));
        out.push(KPathStepIrreps {
            k_frac,
            classification,
            energies: energies.iter().map(|e| e.report()).collect(),
            links_from_prev,
        });
    }
    Ok(out)
}

/// Cartesian electric-dipole selection masks between valence `[0..n_valence]` and conduction
/// `[n_valence..n_valence + n_conduction]` Bloch states at wavevector `k`.
#[derive(Clone, Debug)]
pub struct DipoleSelection {
    pub double_group: DoubleGroup,
    pub irreps: BandIrreps,
    pub overlap_residual: f64,
    pub n_valence: usize,
    pub n_conduction: usize,
    /// Per-axis dipole weights (`W_xx, W_yy, W_zz`, row-major `n_valence x n_conduction`).
    pub weights: Vec<[f64; 3]>,
    /// Per-axis selection masks (`[x, y, z]`, each row-major `n_valence x n_conduction`).
    pub allowed_axes: [Vec<bool>; 3],
    /// Combined mask (`allowed_x || allowed_y || allowed_z`, row-major `n_valence x n_conduction`).
    pub allowed: Vec<bool>,
}

/// Build Cartesian dipole selection rules (`nv x nc`) from an already-classified `k`-point.
pub fn dipole_selection_from_classification(
    classified: &CrystalBandIrreps,
    n_valence: usize,
) -> Result<DipoleSelection> {
    let n_bands = classified.irreps.clusters.last().map_or(0, |cl| cl.hi);
    if n_valence == 0 || n_valence >= n_bands {
        return Err(invalid(format!(
            "dipole selection needs 0 < n_valence < n_bands; got n_valence={n_valence}, n_bands={n_bands}"
        )));
    }
    let n_conduction = n_bands - n_valence;
    let mut band_decomp: Vec<&[(usize, f64)]> = vec![&[]; n_bands];
    for cl in &classified.irreps.clusters {
        for b in cl.lo..cl.hi {
            band_decomp[b] = &cl.irreps;
        }
    }
    let total = n_valence * n_conduction;
    let mut weights = Vec::with_capacity(total);
    let mut allowed_axes: [Vec<bool>; 3] = [
        Vec::with_capacity(total),
        Vec::with_capacity(total),
        Vec::with_capacity(total),
    ];
    let mut allowed = Vec::with_capacity(total);
    const WEIGHT_TOL: f64 = 1e-6;
    for v in 0..n_valence {
        for c in n_valence..n_bands {
            let mut w_vc = [0.0_f64; 3];
            for &(vi, wv) in band_decomp[v] {
                if wv <= 1e-4 {
                    continue;
                }
                for &(ci, wc) in band_decomp[c] {
                    if wc <= 1e-4 {
                        continue;
                    }
                    let ax = classified.double_group.dipole_axis_weights(vi, ci)?;
                    for a in 0..3 {
                        w_vc[a] += wv * wc * ax[a].max(0.0);
                    }
                }
            }
            let ax_ok = [
                w_vc[0] > WEIGHT_TOL,
                w_vc[1] > WEIGHT_TOL,
                w_vc[2] > WEIGHT_TOL,
            ];
            for a in 0..3 {
                allowed_axes[a].push(ax_ok[a]);
            }
            allowed.push(ax_ok[0] || ax_ok[1] || ax_ok[2]);
            weights.push(w_vc);
        }
    }
    Ok(DipoleSelection {
        double_group: classified.double_group.clone(),
        irreps: classified.irreps.clone(),
        overlap_residual: classified.overlap_residual,
        n_valence,
        n_conduction,
        weights,
        allowed_axes,
        allowed,
    })
}

fn default_valence_count<R: PeriodicReal, T>(c: &Crystal<R>, energies: &[T]) -> usize {
    if c.spinor || c.spins == 2 {
        (c.electrons.report().round() as usize).clamp(1, energies.len().saturating_sub(1))
    } else {
        ((c.electrons.report() / 2.0).round() as usize).clamp(1, energies.len().saturating_sub(1))
    }
}

/// Classify a converged mesh `k_index` and compute its Cartesian dipole selection masks between
/// occupied and unoccupied bands.
pub fn crystal_dipole_selection<R: PeriodicReal>(
    c: &Crystal<R>,
    result: &PeriodicResult<R>,
    spin: usize,
    k_index: usize,
    degeneracy_tol: f64,
) -> Result<DipoleSelection>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let classified = classify_crystal_kpoint(c, result, spin, k_index, degeneracy_tol)?;
    let idx = spin * c.points.len() + k_index;
    let nv = default_valence_count(c, &result.eigenvalues[idx]);
    dipole_selection_from_classification(&classified, nv)
}

/// Solve converged states at arbitrary `k_frac` using `setup` and compute its double-group
/// Cartesian dipole selection masks.
pub fn crystal_dipole_selection_at<R: PeriodicReal>(
    c: &Crystal<R>,
    setup: &PeriodicSetup,
    result: &PeriodicResult<R>,
    spin: usize,
    k_frac: [f64; 3],
    degeneracy_tol: f64,
) -> Result<DipoleSelection>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let (classified, energies, _) =
        classify_crystal_at(c, setup, result, spin, k_frac, degeneracy_tol)?;
    let nv = default_valence_count(c, &energies);
    dipole_selection_from_classification(&classified, nv)
}
