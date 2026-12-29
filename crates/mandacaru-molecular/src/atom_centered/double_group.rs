//! The double-group block diagonalization of the `2m x 2m` spinor Fock matrix (a molecule's, and a
//! crystal's at each k-point).
//!
//! An operation `g` of the point group acts on the spin-blocked orthonormal orbitals as
//! `U_g = su2(g) x (c^{-1} D(g) c)` (the spin lift of the rotation times the real representation
//! on the Loewdin functions; at a k-point of a crystal the Bloch-sum representation of the
//! operations that keep `k`). When the state is invariant under `g` the Fock matrix commutes with
//! `U_g`, so it is block diagonal in the eigenspaces of any set of commuting `U_g`: the joint
//! eigenspaces of an Abelian subgroup of the double group, the `m_j` blocks of an axial molecule
//! (`C_n`: `n` blocks of about `2m / n`), the parity blocks of an inversion centre, and so on.
//! The eigenspaces are found once (one Hermitian eigenproblem of a generic combination of the
//! operators' Hermitian and anti-Hermitian parts) and kept; each solve then diagonalizes the
//! blocks (`sum d^3` against `(2m)^3`).
//!
//! Time reversal `T = (i sigma_y) K` commutes with every rotation, so it maps the eigenspace of
//! eigenvalue `lambda` onto the one of `lambda^*`; where the Fock matrix is time-reversal invariant
//! (no magnetization, a real basis) the two blocks are Kramers partners with equal levels, and only
//! one of each pair is diagonalized: the other's orbitals are the time reversal of the first's. A
//! state that is not invariant under an operation, or not time-reversal invariant, simply has
//! fewer blocks; a Fock matrix with a part between the blocks above the tolerance is solved whole.
use super::engine::Engine;
use crate::real::MolecularReal;
use mandacaru_math::{linalg::eigen, Result};
use mandacaru_periodic::space_group::double_group::su2;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Matrix<R> = DMatrix<Complex<R>>;

/// The key of the block solver among the engine's held objects (a NaN bit pattern: never the bits
/// of a range-separation parameter).
const KEY: u64 = u64::MAX - 1;
/// The largest part between blocks (relative to the larger of the Fock entries and 1) that the
/// blocked solve drops.
const BLOCK_TOLERANCE: f64 = 1e-9;
/// The number of commuting operators whose joint eigenspaces are the blocks.
const GENERATORS: usize = 3;
/// The failed attempts (a Fock matrix with no usable blocks, or coupled blocks) after which the
/// run solves whole.
const MISSES: usize = 3;

/// What the eigensolves of the spinor Fock matrices did, for the run log and the tests.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EigensolveReport {
    /// The solves through the plain whole-matrix eigensolver (no group, or no blocks found), and
    /// their seconds.
    pub whole_calls: usize,
    pub whole_seconds: f64,
    /// The blocked solves and their seconds.
    pub blocked_calls: usize,
    pub blocked_seconds: f64,
    /// The dimensions of the blocks of the last blocked solve and how many of them were
    /// derived from a Kramers partner instead of diagonalized.
    pub dimensions: Vec<usize>,
    pub kramers_blocks: usize,
    /// The operations whose joint eigenspaces are the blocks.
    pub generators: usize,
}

pub(crate) struct Blocks<R: MolecularReal> {
    /// Orthonormal columns, grouped by block.
    basis: Matrix<R>,
    ranges: Vec<(usize, usize)>,
    /// The block whose time reversal is this block (not itself), when the blocks pair up.
    partner: Vec<Option<usize>>,
    generators: usize,
}

struct State<R: MolecularReal> {
    blocks: Option<Arc<Blocks<R>>>,
    misses: usize,
    dimensions: Vec<usize>,
    kramers_blocks: usize,
    generators: usize,
}

/// The eigensolver of one family of Fock matrices (a molecule's, or one k-point's): the blocks
/// found from the first Fock matrix, the plain solver as the fallback, and the time of each.
pub(crate) struct Solver<R: MolecularReal> {
    state: Mutex<State<R>>,
    whole_nanos: AtomicU64,
    whole_calls: AtomicU64,
    blocked_nanos: AtomicU64,
    blocked_calls: AtomicU64,
}

fn tolerance<R: MolecularReal>() -> R {
    R::constant(BLOCK_TOLERANCE).larger(R::COUPLING_FLOOR)
}

fn size<R: MolecularReal>(f: &Matrix<R>) -> R {
    f.iter().map(|v| v.re.hyp(v.im)).fold(R::ONE, R::larger)
}

/// `op(a) b` of complex matrices by the platform product (nalgebra's generic complex loops are
/// several times slower), `op` the identity or the adjoint.
fn product<R: MolecularReal>(a: &Matrix<R>, adjoint: bool, b: &Matrix<R>) -> Result<Matrix<R>> {
    mandacaru_math::gemm::complex_product(a.as_view(), adjoint, b.as_view())
}

/// One step of eigenvector refinement (Ogita and Aishima) of the eigenvectors `x` of the
/// Hermitian `f`, returning the refined pairs in the order given. An eigensolver is accurate to
/// the rounding unit times the norm of the matrix: with the core levels of a heavy atom (500 Ha
/// for bromine) over a gap of 0.2 Ha that is a density noise of 1e-4 in float32, above what the
/// SCF resolves. The projected `x^H f x` rounds with each vector's own components on the core,
/// so the first-order correction of the vectors from it brings them to the rounding of their own
/// levels. A pair whose correction would not be small (its square below the rounding), a Kramers
/// or other degenerate pair, is only orthonormalized.
fn refined<R: MolecularReal>(f: &Matrix<R>, x: Matrix<R>) -> Result<(Vec<R>, Matrix<R>)> {
    let n = x.ncols();
    let s = product(&x, true, &product(f, false, &x)?)?;
    let defect = Matrix::<R>::identity(n, n) - product(&x, true, &x)?;
    let levels: Vec<R> = (0..n)
        .map(|i| s[(i, i)].re / (R::ONE - defect[(i, i)].re))
        .collect();
    let small = R::EPS.sqrt();
    let half = R::constant(0.5);
    let coupled = |i: usize, j: usize| s[(i, j)] + defect[(i, j)] * levels[j];
    let correction = Matrix::<R>::from_fn(n, n, |i, j| {
        let gap = levels[j] - levels[i];
        // Both halves of a rotation or neither: one alone would break the orthonormality.
        let largest = coupled(i, j)
            .re
            .hyp(coupled(i, j).im)
            .larger(coupled(j, i).re.hyp(coupled(j, i).im));
        if i != j && largest < small * gap.mag() {
            coupled(i, j) / Complex::new(gap, R::ZERO)
        } else {
            defect[(i, j)] * half
        }
    });
    let refined = &x + product(&x, false, &correction)?;
    Ok((levels, refined))
}

/// `T v` for the columns of `v` in the spin-blocked layout: `(i sigma_y) K`.
fn reversed<R: MolecularReal>(v: &Matrix<R>) -> Matrix<R> {
    let m = v.nrows() / 2;
    Matrix::<R>::from_fn(v.nrows(), v.ncols(), |i, j| {
        if i < m {
            v[(i + m, j)].conj()
        } else {
            -v[(i - m, j)].conj()
        }
    })
}

/// A fixed pseudo-random vector (a probe for commutation tests): entries from integer residues,
/// built in `R` (no 64-bit trigonometry in the float32 route).
fn probe<R: MolecularReal>(n: usize, seed: usize) -> Matrix<R> {
    let entry = |a: usize, b: usize| {
        let residue = (a * 7919 + b * 104_729 + 13) % 2003;
        (R::constant(residue as f64) - R::constant(1001.)) * R::constant(1. / 1001.)
    };
    Matrix::<R>::from_fn(n, 1, |i, _| {
        Complex::new(entry(i + 1, seed), entry(i + 2, 3 * seed + 1))
    })
}

fn commutes<R: MolecularReal>(
    u: &Matrix<R>,
    f: &Matrix<R>,
    scale: R,
    probes: &[Matrix<R>],
) -> bool {
    probes.iter().all(|v| {
        let a = u * (f * v);
        let b = f * (u * v);
        (a - b)
            .iter()
            .map(|z| z.re.hyp(z.im))
            .fold(R::ZERO, R::larger)
            <= tolerance::<R>() * scale * R::constant(10.)
    })
}

/// The order of the rotation of an operation (its proper part): the larger, the more blocks.
pub(crate) fn rotation_order(s: &nalgebra::Matrix3<f64>) -> (usize, bool) {
    let proper = if s.determinant() < 0. { -s } else { *s };
    let angle = ((proper.trace() - 1.) / 2.).clamp(-1., 1.).acos();
    let order = if angle < 1e-6 {
        1
    } else {
        (2. * std::f64::consts::PI / angle).round() as usize
    };
    (order, s.determinant() > 0.)
}

/// The spin-blocked lift `su2(S) x spatial` (or the adjoint of the spin part), `2m x 2m`.
pub(crate) fn spinor_lift<R: MolecularReal>(
    rotation: &nalgebra::Matrix3<f64>,
    spatial: &Matrix<R>,
    adjoint: bool,
) -> Matrix<R> {
    let m = spatial.nrows();
    let s = su2(rotation);
    Matrix::<R>::from_fn(2 * m, 2 * m, |r, c| {
        let z = if adjoint {
            s[c / m][r / m].conj()
        } else {
            s[r / m][c / m]
        };
        Complex::new(R::constant(z.re), R::constant(z.im)) * spatial[(r % m, c % m)]
    })
}

impl<R: MolecularReal> Blocks<R> {
    /// The blocks of the Fock matrix `f`: the operations `order` (best first) that commute with
    /// it, `make(g, adjoint)` the operator of operation `g` with the spin part or its adjoint, and
    /// the joint eigenspaces of up to [`GENERATORS`] of them that commute with each other. `None`
    /// when no operation does.
    fn build(
        f: &Matrix<R>,
        order: &[usize],
        make: &dyn Fn(usize, bool) -> Matrix<R>,
    ) -> Result<Option<Self>> {
        let n = f.nrows();
        let scale = size(f);
        let probes: Vec<Matrix<R>> = (0..2).map(|k| probe::<R>(n, 1 + k)).collect();
        let mut chosen: Vec<Matrix<R>> = vec![];
        for &g in order {
            if chosen.len() == GENERATORS {
                break;
            }
            for adjoint in [false, true] {
                let u = make(g, adjoint);
                if !commutes(&u, f, scale, &probes) {
                    continue;
                }
                if chosen.iter().all(|w| {
                    let a = &u * w;
                    let b = w * &u;
                    (a - b)
                        .iter()
                        .all(|z| z.re.hyp(z.im) <= tolerance::<R>() * R::constant(10.))
                }) {
                    chosen.push(u);
                }
                break;
            }
        }
        if chosen.is_empty() {
            return Ok(None);
        }
        // A generic Hermitian combination of the operators' Hermitian and anti-Hermitian parts: its
        // eigenvalue on a joint eigenspace of phases `phi_j` is `sum_j w_j cos(phi_j - theta_j)`.
        let mut x = Matrix::<R>::zeros(n, n);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let minus_half_i = Complex::new(R::ZERO, R::constant(-0.5));
        for (j, u) in chosen.iter().enumerate() {
            let theta = 0.9 + 1.7 * j as f64;
            let w = 1. / (1. + 0.618_033_988_7 * j as f64);
            let (c, s) = (R::constant(w * theta.cos()), R::constant(w * theta.sin()));
            let ud = u.adjoint();
            x += (u + &ud) * (half * Complex::new(c, R::ZERO));
            x += (u - &ud) * (minus_half_i * Complex::new(s, R::ZERO));
        }
        let (values, vectors) = eigen(x)?;
        let gap = R::constant(1e-7).larger(R::constant(1e3) * R::EPS);
        let mut ranges = vec![];
        let mut start = 0;
        for i in 1..=n {
            if i == n || values[i] - values[i - 1] > gap {
                ranges.push((start, i));
                start = i;
            }
        }
        // The time-reversal partner of each block.
        let mut partner = vec![None; ranges.len()];
        let overlaps = product(&vectors, true, &reversed(&vectors))?;
        let close = R::constant(1e-6).larger(R::constant(1e3) * R::EPS);
        for (k, &(a, b)) in ranges.iter().enumerate() {
            for (k2, &(a2, b2)) in ranges.iter().enumerate() {
                if k2 == k {
                    continue;
                }
                let mut weight = R::ZERO;
                for col in a..b {
                    for row in a2..b2 {
                        let z = overlaps[(row, col)];
                        weight += z.re * z.re + z.im * z.im;
                    }
                }
                let dimension = R::constant((b - a) as f64);
                if (weight - dimension).mag() < close * dimension {
                    partner[k] = Some(k2);
                    break;
                }
            }
        }
        Ok(Some(Self {
            basis: vectors,
            ranges,
            partner,
            generators: chosen.len(),
        }))
    }

    /// The eigenpairs of `f` block by block (ascending levels) and the number of blocks taken
    /// from a Kramers partner, or `None` when `f` has a part between the blocks above the
    /// tolerance.
    fn solve(&self, f: &Matrix<R>) -> Result<Option<(Vec<R>, Matrix<R>, usize)>> {
        let n = f.nrows();
        let scale = size(f);
        let tol = tolerance::<R>() * scale;
        // Time-reversal invariance of the Fock matrix: `f = J conj(f) J^T`.
        let paired = self.partner.iter().any(Option::is_some) && {
            let m = n / 2;
            let mut worst = R::ZERO;
            for i in 0..n {
                for j in 0..n {
                    let (si, ti) = if i < m { (i + m, 1.) } else { (i - m, -1.) };
                    let (sj, tj) = if j < m { (j + m, 1.) } else { (j - m, -1.) };
                    let moved = f[(si, sj)].conj() * Complex::new(R::constant(ti * tj), R::ZERO);
                    let d = moved - f[(i, j)];
                    worst = worst.larger(d.re.hyp(d.im));
                }
            }
            worst <= tol
        };
        let mut solved: Vec<Option<(Vec<R>, Matrix<R>)>> = vec![None; self.ranges.len()];
        let mut derived = 0;
        for (k, &(a, b)) in self.ranges.iter().enumerate() {
            if solved[k].is_some() {
                continue;
            }
            let columns = self.basis.columns(a, b - a).into_owned();
            let fb = product(f, false, &columns)?;
            let w = product(&columns, true, &fb)?;
            let residual = &fb - product(&columns, false, &w)?;
            if residual
                .iter()
                .map(|z| z.re.hyp(z.im))
                .fold(R::ZERO, R::larger)
                > tol
            {
                return Ok(None);
            }
            let w = (&w + w.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
            let (levels, vectors) = eigen(w)?;
            let orbitals = product(&columns, false, &vectors)?;
            if paired {
                if let Some(k2) = self.partner[k] {
                    if solved[k2].is_none() && k2 > k {
                        solved[k2] = Some((levels.clone(), reversed(&orbitals)));
                        derived += 1;
                    }
                }
            }
            solved[k] = Some((levels, orbitals));
        }
        let mut order: Vec<(R, usize, usize)> = vec![];
        for (k, entry) in solved.iter().enumerate() {
            if let Some((levels, _)) = entry {
                order.extend(levels.iter().enumerate().map(|(j, &e)| (e, k, j)));
            }
        }
        order.sort_by(|x, y| x.0.total_order(y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let levels: Vec<R> = order.iter().map(|o| o.0).collect();
        let c = Matrix::<R>::from_fn(n, n, |i, j| {
            let (_, k, col) = order[j];
            solved[k]
                .as_ref()
                .map_or(Complex::new(R::ZERO, R::ZERO), |s| s.1[(i, col)])
        });
        Ok(Some((levels, c, derived)))
    }
}

impl<R: MolecularReal> Default for Solver<R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: MolecularReal> Solver<R> {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(State {
                blocks: None,
                misses: 0,
                dimensions: vec![],
                kramers_blocks: 0,
                generators: 0,
            }),
            whole_nanos: AtomicU64::new(0),
            whole_calls: AtomicU64::new(0),
            blocked_nanos: AtomicU64::new(0),
            blocked_calls: AtomicU64::new(0),
        }
    }

    /// The eigenpairs (ascending) of the Hermitian spinor Fock matrix `f`. With `enabled`, block by
    /// block through the operations `order` (`make(g, adjoint)` builds the operator of operation
    /// `g`) and Kramers pairing; the plain eigensolver when not enabled, when no operation
    /// commutes with the matrix, or when the blocks do not hold.
    pub(crate) fn eigen(
        &self,
        f: Matrix<R>,
        enabled: bool,
        order: &[usize],
        make: &dyn Fn(usize, bool) -> Matrix<R>,
    ) -> Result<(Vec<R>, Matrix<R>)> {
        let started = Instant::now();
        if enabled && !order.is_empty() {
            let (mut blocks, may_build) = {
                let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                (state.blocks.clone(), state.misses < MISSES)
            };
            if blocks.is_none() && may_build {
                let built = Blocks::build(&f, order, make)?.map(Arc::new);
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if built.is_none() {
                    state.misses += 1;
                }
                state.blocks.clone_from(&built);
                blocks = built;
            }
            if let Some(blocks) = blocks {
                match blocks.solve(&f)? {
                    Some((levels, c, derived)) => {
                        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        state.dimensions = blocks.ranges.iter().map(|r| r.1 - r.0).collect();
                        state.kramers_blocks = derived;
                        state.generators = blocks.generators;
                        drop(state);
                        self.blocked_nanos
                            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        self.blocked_calls.fetch_add(1, Ordering::Relaxed);
                        return Ok((levels, c));
                    }
                    None => {
                        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                        state.blocks = None;
                        state.misses += 1;
                    }
                }
            }
        }
        let out = eigen(f)?;
        self.whole_nanos
            .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.whole_calls.fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }

    /// What the solves did so far.
    pub(crate) fn report(&self) -> EigensolveReport {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        EigensolveReport {
            whole_calls: self.whole_calls.load(Ordering::Relaxed) as usize,
            whole_seconds: self.whole_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
            blocked_calls: self.blocked_calls.load(Ordering::Relaxed) as usize,
            blocked_seconds: self.blocked_nanos.load(Ordering::Relaxed) as f64 * 1e-9,
            dimensions: state.dimensions.clone(),
            kramers_blocks: state.kramers_blocks,
            generators: state.generators,
        }
    }
}

impl<R: MolecularReal> Engine<R> {
    fn double_group_solver(&self) -> Arc<Solver<R>> {
        let mut held = self.factors.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, any)) = held.iter().find(|(key, _)| *key == KEY) {
            if let Ok(solver) = any.clone().downcast::<Solver<R>>() {
                return solver;
            }
        }
        let solver = Arc::new(Solver::<R>::new());
        held.retain(|(key, _)| *key != KEY);
        held.push((KEY, solver.clone()));
        solver
    }

    /// The eigenpairs (ascending) of the Hermitian spinor Fock matrix `f` (`2m x 2m`, spin-blocked
    /// Loewdin functions `lowdin`): block by block through the double group of the grid and
    /// Kramers pairing when the group is on, and the plain eigensolver otherwise or when the
    /// blocks do not hold. In float32 the pairs are refined once against `f` ([`refined`]).
    pub(crate) fn spinor_eigen(
        &self,
        f: Matrix<R>,
        lowdin: &DMatrix<R>,
    ) -> Result<(Vec<R>, Matrix<R>)> {
        if std::mem::size_of::<R>() != 4 {
            return self.spinor_eigen_once(f, lowdin);
        }
        let (_, c) = self.spinor_eigen_once(f.clone(), lowdin)?;
        refined(&f, c)
    }

    fn spinor_eigen_once(&self, f: Matrix<R>, lowdin: &DMatrix<R>) -> Result<(Vec<R>, Matrix<R>)> {
        let solver = self.double_group_solver();
        let wedge = (self.group_on.load(Ordering::Relaxed) && f.nrows() == 2 * lowdin.nrows())
            .then(|| self.group.get().and_then(|w| w.as_ref()))
            .flatten()
            .filter(|w| w.ops.len() > 1);
        let Some(wedge) = wedge else {
            return solver.eigen(f, false, &[], &|_, _| Matrix::<R>::zeros(0, 0));
        };
        let Some(inverse) = lowdin.clone().try_inverse() else {
            return solver.eigen(f, false, &[], &|_, _| Matrix::<R>::zeros(0, 0));
        };
        let keys: Vec<(usize, bool)> = wedge.rotations.iter().map(rotation_order).collect();
        let mut order: Vec<usize> = (1..wedge.ops.len()).collect();
        order.sort_by(|&a, &b| keys[b].cmp(&keys[a]));
        let make = |g: usize, adjoint: bool| -> Matrix<R> {
            let spatial = (&inverse * &wedge.ops[g] * lowdin).map(|v| Complex::new(v, R::ZERO));
            spinor_lift(&wedge.rotations[g], &spatial, adjoint)
        };
        solver.eigen(f, true, &order, &make)
    }

    /// What the spinor eigensolves of this engine did so far.
    pub fn eigensolve_report(&self) -> EigensolveReport {
        self.double_group_solver().report()
    }
}
