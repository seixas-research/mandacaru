//! The leaves of a signed separable Coulomb correction, `(pq|rs) += sum_P w_P L^P_pq L^P_rs`, in
//! the compact form of their two classes.
//!
//! * A **centered** leaf is one atom's one-center term, `L = F K F^T`: `F` is the `m x r` block of
//!   the atom's projections (`r` = its projectors, 8 for every element of the shipped sets) and
//!   `K` a small `r x r` core. Its rank is at most `r` at every basis size, so the leaf is kept as
//!   the atom's frame (one `Arc` per atom, shared by all its leaves) and its core, never as an
//!   `m x m` matrix. Every operation below applies it in that factored form.
//! * A **dense** leaf is a full `m x m` matrix: the compensation multipoles mixed with the grid
//!   integrals of the shape potentials, of rank `m`. It is held once, behind an `Arc`, so the
//!   Kohn-Sham store can borrow the same matrices as the Hartree-Fock store.
//!
//! No operation here forms the dense matrix of a centered leaf.
use super::invalid;
use mandacaru_math::C64;
use mandacaru_math::{Real, Reservation, Result};
use nalgebra::{ComplexField, DMatrix, DVector};
use num_complex::Complex;
use std::borrow::Cow;
use std::sync::Arc;

/// A scalar the leaf operations apply to: `f64` borrows the stored real matrices, every other
/// scalar lifts them (a lifted copy of a centered leaf's frame is `m x r`, of a dense leaf `m x m`),
/// each value rounded once from the float64 the leaves are built in. The complex scalars are the
/// real ones with a zero imaginary part.
pub trait Element: ComplexField + Copy {
    fn lift(matrix: &DMatrix<f64>) -> Cow<'_, DMatrix<Self>>;
}
impl Element for f64 {
    fn lift(matrix: &DMatrix<f64>) -> Cow<'_, DMatrix<f64>> {
        Cow::Borrowed(matrix)
    }
}
impl Element for f32 {
    fn lift(matrix: &DMatrix<f64>) -> Cow<'_, DMatrix<f32>> {
        Cow::Owned(matrix.map(<f32 as Real>::constant))
    }
}
impl Element for C64 {
    fn lift(matrix: &DMatrix<f64>) -> Cow<'_, DMatrix<C64>> {
        Cow::Owned(matrix.map(|v| C64::new(v, 0.)))
    }
}
impl Element for Complex<f32> {
    fn lift(matrix: &DMatrix<f64>) -> Cow<'_, DMatrix<Complex<f32>>> {
        Cow::Owned(matrix.map(|v| Complex::new(<f32 as Real>::constant(v), 0.)))
    }
}

/// One stored leaf of a correction.
#[derive(Clone)]
pub enum Leaf {
    /// A full `m x m` matrix.
    Dense(Arc<DMatrix<f64>>),
    /// `F K F^T` with the `m x r` frame `F` shared by the leaves of one atom and the `r x r` core.
    Centered {
        frame: Arc<DMatrix<f64>>,
        core: DMatrix<f64>,
    },
}

impl Leaf {
    pub fn dense(matrix: DMatrix<f64>) -> Self {
        Self::Dense(Arc::new(matrix))
    }
    /// A centered leaf; the core must be square on the frame's columns.
    pub fn centered(frame: Arc<DMatrix<f64>>, core: DMatrix<f64>) -> Result<Self> {
        if core.shape() != (frame.ncols(), frame.ncols()) {
            return Err(invalid(
                "a centered pair leaf needs an r x r core on its m x r frame",
            ));
        }
        Ok(Self::Centered { frame, core })
    }
    pub fn view(&self) -> PairFactor<'_> {
        match self {
            Self::Dense(matrix) => PairFactor::Dense(matrix),
            Self::Centered { frame, core } => PairFactor::Centered { frame, core },
        }
    }
    pub fn is_centered(&self) -> bool {
        matches!(self, Self::Centered { .. })
    }
}

/// A borrowed pair factor `L`, a stored leaf or a transient Cholesky column, with the operations
/// the contractions need. All of them are exact for a centered leaf and none forms its `m x m`
/// matrix.
#[derive(Clone, Copy)]
pub enum PairFactor<'a> {
    Dense(&'a DMatrix<f64>),
    Centered {
        frame: &'a DMatrix<f64>,
        core: &'a DMatrix<f64>,
    },
}

impl PairFactor<'_> {
    /// `L_ab`.
    pub fn get(&self, a: usize, b: usize) -> f64 {
        match *self {
            PairFactor::Dense(matrix) => matrix[(a, b)],
            PairFactor::Centered { frame, core } => {
                let mut sum = 0.;
                for i in 0..core.nrows() {
                    let mut inner = 0.;
                    for j in 0..core.ncols() {
                        inner += core[(i, j)] * frame[(b, j)];
                    }
                    sum += frame[(a, i)] * inner;
                }
                sum
            }
        }
    }
    /// `left^H L right`.
    pub fn block<T: Element>(&self, left: &DMatrix<T>, right: &DMatrix<T>) -> DMatrix<T> {
        match *self {
            PairFactor::Dense(matrix) => left.adjoint() * &*T::lift(matrix) * right,
            PairFactor::Centered { frame, core } => {
                let (f, k) = (T::lift(frame), T::lift(core));
                (left.adjoint() * &*f) * &*k * (f.transpose() * right)
            }
        }
    }
    /// `sum_ab L_ab y_ab` (no conjugation).
    pub fn dot<T: Element>(&self, y: &DMatrix<T>) -> T {
        match *self {
            PairFactor::Dense(matrix) => T::lift(matrix).dot(y),
            PairFactor::Centered { frame, core } => {
                let f = T::lift(frame);
                let projected = f.transpose() * y * &*f;
                T::lift(core).dot(&projected)
            }
        }
    }
    /// `tr(d L) = sum_pq d_pq L_qp`.
    pub fn trace_with<T: Element>(&self, d: &DMatrix<T>) -> T {
        match *self {
            PairFactor::Dense(matrix) => {
                let b = T::lift(matrix);
                let m = d.nrows();
                let mut sum = T::zero();
                for p in 0..m {
                    for q in 0..m {
                        sum += d[(p, q)] * b[(q, p)];
                    }
                }
                sum
            }
            PairFactor::Centered { frame, core } => {
                let f = T::lift(frame);
                let projected = f.transpose() * d * &*f;
                T::lift(core).dot(&projected.transpose())
            }
        }
    }
    /// `out += scale L`.
    pub fn add_scaled<T: Element>(&self, out: &mut DMatrix<T>, scale: T) {
        match *self {
            PairFactor::Dense(matrix) => *out += &*T::lift(matrix) * scale,
            PairFactor::Centered { frame, core } => {
                let f = T::lift(frame);
                let left = &*f * (&*T::lift(core) * scale);
                out.gemm(T::one(), &left, &f.transpose(), T::one());
            }
        }
    }
    /// `out += scale L d L`.
    pub fn add_conjugate<T: Element>(&self, d: &DMatrix<T>, out: &mut DMatrix<T>, scale: T) {
        match *self {
            PairFactor::Dense(matrix) => {
                let b = T::lift(matrix);
                *out += (&*b * (d * &*b)) * scale;
            }
            PairFactor::Centered { frame, core } => {
                let (f, k) = (T::lift(frame), T::lift(core));
                let projected = f.transpose() * d * &*f;
                let inner = (&*k * projected * &*k) * scale;
                out.gemm(T::one(), &(&*f * inner), &f.transpose(), T::one());
            }
        }
    }
    /// `tr(d L d L)` of a real `d`, in the scalar `T` of `d` (the leaf is lifted, each value
    /// rounded once).
    pub fn trace_square<T: Element>(&self, d: &DMatrix<T>) -> T {
        match *self {
            PairFactor::Dense(matrix) => {
                let product = d * &*T::lift(matrix);
                (&product * &product).trace()
            }
            PairFactor::Centered { frame, core } => {
                let (f, k) = (T::lift(frame), T::lift(core));
                let inner = &*k * (f.transpose() * d * &*f);
                inner.component_mul(&inner.transpose()).sum()
            }
        }
    }
    /// `L x` of a vector.
    pub fn apply<T: Element>(&self, x: &DVector<T>) -> DVector<T> {
        match *self {
            PairFactor::Dense(matrix) => &*T::lift(matrix) * x,
            PairFactor::Centered { frame, core } => {
                let f = T::lift(frame);
                &*f * (&*T::lift(core) * (f.transpose() * x))
            }
        }
    }
}

/// The key of a shared `Arc` matrix while a transform visits it: the matrices a transform has
/// already mapped, so that a matrix held by two stores (or a frame held by every leaf of an atom)
/// is mapped once and stays shared.
struct Mapped {
    from: Arc<DMatrix<f64>>,
    to: Arc<DMatrix<f64>>,
}
fn mapped(
    done: &mut Vec<Mapped>,
    source: &Arc<DMatrix<f64>>,
    map: impl FnOnce(&DMatrix<f64>) -> DMatrix<f64>,
) -> Arc<DMatrix<f64>> {
    if let Some(found) = done.iter().find(|entry| Arc::ptr_eq(&entry.from, source)) {
        return found.to.clone();
    }
    // Already a result of this transform (another store mapped it and shared it).
    if done.iter().any(|entry| Arc::ptr_eq(&entry.to, source)) {
        return source.clone();
    }
    let to = Arc::new(map(source));
    done.push(Mapped {
        from: source.clone(),
        to: to.clone(),
    });
    to
}

/// The signed leaves `(w_P, L^P)` of a Coulomb pair correction `(pq|rs) += sum_P w_P L^P_pq L^P_rs`
/// in the basis of the integrals, the centered class first and the dense class after it; each
/// weight lives with its leaf, so no consumer can pair a weight with the wrong matrix.
pub struct PairCorrection {
    leaves: Vec<(f64, Leaf)>,
    centered: usize,
    pub memory: Reservation,
}

impl PairCorrection {
    /// The leaves in order: every centered leaf must precede every dense one.
    pub fn new(leaves: Vec<(f64, Leaf)>, memory: Reservation) -> Result<Self> {
        let centered = leaves.iter().take_while(|(_, l)| l.is_centered()).count();
        if leaves[centered..].iter().any(|(_, l)| l.is_centered()) {
            return Err(invalid(
                "the centered pair leaves of a correction must precede its dense ones",
            ));
        }
        Ok(Self {
            leaves,
            centered,
            memory,
        })
    }
    /// A correction of dense leaves only.
    pub fn dense_only(leaves: Vec<(f64, DMatrix<f64>)>, memory: Reservation) -> Self {
        Self {
            leaves: leaves
                .into_iter()
                .map(|(w, matrix)| (w, Leaf::dense(matrix)))
                .collect(),
            centered: 0,
            memory,
        }
    }
    pub fn len(&self) -> usize {
        self.leaves.len()
    }
    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }
    /// How many of the leaves (the first ones) are centered.
    pub fn centered_count(&self) -> usize {
        self.centered
    }
    pub fn iter(&self) -> impl Iterator<Item = (f64, PairFactor<'_>)> {
        self.leaves.iter().map(|(w, l)| (*w, l.view()))
    }
    /// The centered class `(w, L)`.
    pub fn centered(&self) -> impl Iterator<Item = (f64, PairFactor<'_>)> {
        self.leaves[..self.centered]
            .iter()
            .map(|(w, l)| (*w, l.view()))
    }
    /// The dense class `(w, L)`, as the matrices they are.
    pub fn dense(&self) -> impl Iterator<Item = (f64, &DMatrix<f64>)> {
        self.leaves[self.centered..]
            .iter()
            .filter_map(|(w, l)| match l {
                Leaf::Dense(matrix) => Some((*w, &**matrix)),
                Leaf::Centered { .. } => None,
            })
    }
    /// The Coulomb and exchange terms of the real density `d`, added to `j` and `k`: for every
    /// leaf `charge = tr(d L)`, `j += w charge L`, `k += w L d L`. The same operations in the
    /// same order as calling [`PairFactor::trace_with`], [`PairFactor::add_scaled`] and
    /// [`PairFactor::add_conjugate`] leaf by leaf (so the same bits): the projection
    /// `F^T d F` of a centered leaf is held for the next leaf that shares its frame instead of
    /// being formed twice per leaf, and the two sums, which share nothing but `d`, run side by
    /// side on the workers of the calling thread, each in leaf order.
    pub fn add_real_jk(&self, d: &DMatrix<f64>, j: &mut DMatrix<f64>, k: &mut DMatrix<f64>) {
        self.add_real_jk_in(d, j, k);
    }
    /// [`Self::add_real_jk`] in the scalar `R` of the density: the leaves are lifted (each value
    /// rounded once from the float64 they are stored in, an exact number when they were formed in
    /// `R`) and every trace, projection and product is `R`'s. At `f64` the leaves are borrowed and
    /// the operations are those of the float64 route.
    pub fn add_real_jk_in<R: Real + Element>(
        &self,
        d: &DMatrix<R>,
        j: &mut DMatrix<R>,
        k: &mut DMatrix<R>,
    ) {
        // The projection of the leaf's frame, formed again only when the frame changes.
        type Held<R> = Option<(*const DMatrix<f64>, DMatrix<R>)>;
        fn projection<'a, R: Real + Element>(
            held: &'a mut Held<R>,
            frame: &DMatrix<f64>,
            d: &DMatrix<R>,
        ) -> &'a DMatrix<R> {
            if held
                .as_ref()
                .is_none_or(|(at, _)| !std::ptr::eq(*at, frame))
            {
                let lifted = R::lift(frame);
                *held = Some((
                    frame as *const DMatrix<f64>,
                    lifted.transpose() * d * &*lifted,
                ));
            }
            &held.as_ref().expect("held").1
        }
        let coulomb = || {
            let mut held = None;
            for (weight, factor) in self.iter() {
                let weight = R::constant(weight);
                match factor {
                    PairFactor::Dense(_) => {
                        let charge = factor.trace_with(d);
                        factor.add_scaled(j, charge * weight);
                    }
                    PairFactor::Centered { frame, core } => {
                        let projected = projection(&mut held, frame, d);
                        let (lifted, core) = (R::lift(frame), R::lift(core));
                        let charge = core.dot(&projected.transpose());
                        let left = &*lifted * (&*core * (charge * weight));
                        j.gemm(R::ONE, &left, &lifted.transpose(), R::ONE);
                    }
                }
            }
        };
        let exchange = || {
            let mut held = None;
            for (weight, factor) in self.iter() {
                let weight = R::constant(weight);
                match factor {
                    PairFactor::Dense(_) => factor.add_conjugate(d, k, weight),
                    PairFactor::Centered { frame, core } => {
                        let projected = projection(&mut held, frame, d);
                        let (lifted, core) = (R::lift(frame), R::lift(core));
                        let inner = (&*core * projected * &*core) * weight;
                        k.gemm(R::ONE, &(&*lifted * inner), &lifted.transpose(), R::ONE);
                    }
                }
            }
        };
        let sums: Vec<Box<dyn FnOnce() + Send + '_>> = vec![Box::new(coulomb), Box::new(exchange)];
        mandacaru_kernels::runtime::run_tasks(sums);
    }
    pub fn weights(&self) -> impl Iterator<Item = f64> + '_ {
        self.leaves.iter().map(|(w, _)| *w)
    }
    /// The dense class as a correction of its own: the same matrices, held once.
    pub fn dense_part(&self, memory: Reservation) -> Self {
        Self {
            leaves: self.leaves[self.centered..].to_vec(),
            centered: 0,
            memory,
        }
    }
    /// How many dense leaves of this correction are the very allocations of `other`'s.
    pub fn dense_shared_with(&self, other: &Self) -> usize {
        self.leaves[self.centered..]
            .iter()
            .filter(|(_, mine)| match mine {
                Leaf::Dense(a) => other
                    .leaves
                    .iter()
                    .any(|(_, theirs)| matches!(theirs, Leaf::Dense(b) if Arc::ptr_eq(a, b))),
                Leaf::Centered { .. } => false,
            })
            .count()
    }
    /// `sum_P w_P L^P_ab L^P_cd`.
    pub fn value(&self, a: usize, b: usize, c: usize, d: usize) -> f64 {
        self.iter()
            .map(|(w, leaf)| w * leaf.get(a, b) * leaf.get(c, d))
            .sum()
    }
    /// The bytes the leaves hold: each dense matrix, each frame once, each core.
    pub fn stored_bytes(&self) -> usize {
        let mut frames: Vec<&Arc<DMatrix<f64>>> = Vec::new();
        let mut bytes = 0;
        for (_, leaf) in &self.leaves {
            match leaf {
                Leaf::Dense(matrix) => bytes += 8 * matrix.len(),
                Leaf::Centered { frame, core } => {
                    bytes += 8 * core.len();
                    if !frames.iter().any(|seen| Arc::ptr_eq(seen, frame)) {
                        bytes += 8 * frame.len();
                        frames.push(frame);
                    }
                }
            }
        }
        bytes
    }
    /// How many leaves are dense matrices.
    pub fn dense_count(&self) -> usize {
        self.leaves.len() - self.centered
    }
    /// Shape and finiteness of every leaf over `m` basis functions.
    pub fn check(&self, m: usize) -> Result<()> {
        for (weight, leaf) in &self.leaves {
            let shaped = match leaf {
                Leaf::Dense(matrix) => matrix.shape() == (m, m),
                Leaf::Centered { frame, core } => {
                    frame.nrows() == m && core.shape() == (frame.ncols(), frame.ncols())
                }
            };
            if !shaped {
                return Err(invalid(
                    "a Coulomb correction leaf does not match the basis size",
                ));
            }
            let finite = weight.is_finite()
                && match leaf {
                    Leaf::Dense(matrix) => matrix.iter().all(|v| v.is_finite()),
                    Leaf::Centered { frame, core } => {
                        frame.iter().chain(core.iter()).all(|v| v.is_finite())
                    }
                };
            if !finite {
                return Err(invalid("Coulomb correction factors must be finite"));
            }
        }
        Ok(())
    }
    /// The leaves in the basis `c^T . c` (columns of `c`): a dense leaf `c^T B c`, a centered
    /// one `(c^T F) K (c^T F)^T`, the frame of an atom rotated once.
    pub fn rotated(&self, c: &DMatrix<f64>) -> Vec<(f64, Leaf)> {
        self.rotated_in(c)
    }
    /// [`Self::rotated`] with the products formed in the scalar `R` of `c`, stored widened (as
    /// [`Self::congruence_in`]).
    pub fn rotated_in<R: Real + Element>(&self, c: &DMatrix<R>) -> Vec<(f64, Leaf)> {
        let widen = |m: DMatrix<R>| m.map(|x| x.report());
        let mut done = Vec::new();
        self.leaves
            .iter()
            .map(|(w, leaf)| {
                let rotated = match leaf {
                    Leaf::Dense(matrix) => {
                        Leaf::Dense(Arc::new(widen(c.transpose() * &*R::lift(matrix) * c)))
                    }
                    Leaf::Centered { frame, core } => Leaf::Centered {
                        frame: mapped(&mut done, frame, |f| widen(c.transpose() * &*R::lift(f))),
                        core: core.clone(),
                    },
                };
                (*w, rotated)
            })
            .collect()
    }
    /// Maps the leaves of every store in `stores` into the basis `l^T . l` in place. A matrix
    /// held by two stores, or a frame held by many leaves, is mapped once and stays shared; the
    /// old dense matrix is released as soon as every holder has the new one, so the transform
    /// holds one extra matrix at a time.
    pub fn congruence(stores: &mut [&mut PairCorrection], l: &DMatrix<f64>) {
        Self::congruence_in(stores, l);
    }
    /// [`Self::congruence`] with the products formed in the scalar `R` of `l` (the calculation's
    /// frame): each stored matrix enters `R` rounded once (an exact number when it was formed in
    /// `R`), `l^T B l` is `R`'s, and the result is stored as its exact float64 widening, the
    /// convention of the leaves. At `f64` the same operations as before.
    pub fn congruence_in<R: Real + Element>(stores: &mut [&mut PairCorrection], l: &DMatrix<R>) {
        let widen = |m: DMatrix<R>| m.map(|x| x.report());
        let mut frames = Vec::new();
        // The results held so far: a store reached later finds them already mapped and shared.
        let mut results: Vec<Arc<DMatrix<f64>>> = Vec::new();
        for s in 0..stores.len() {
            let (head, tail) = stores.split_at_mut(s + 1);
            let current = &mut head[s].leaves;
            for i in 0..current.len() {
                let (earlier, later) = current.split_at_mut(i + 1);
                match &mut earlier[i].1 {
                    Leaf::Dense(matrix) => {
                        if results.iter().any(|done| Arc::ptr_eq(done, matrix)) {
                            continue;
                        }
                        let new = Arc::new(widen(l.transpose() * &*R::lift(matrix) * l));
                        results.push(new.clone());
                        let others = later
                            .iter_mut()
                            .chain(tail.iter_mut().flat_map(|other| other.leaves.iter_mut()));
                        for (_, leaf) in others {
                            if let Leaf::Dense(other) = leaf {
                                if Arc::ptr_eq(other, matrix) {
                                    *other = new.clone();
                                }
                            }
                        }
                        *matrix = new;
                    }
                    Leaf::Centered { frame, .. } => {
                        *frame =
                            mapped(&mut frames, frame, |f| widen(l.transpose() * &*R::lift(f)));
                    }
                }
            }
        }
    }
}

/// The Coulomb pair matrix `(pr|qs)` of `m` real orbitals, read one Cholesky column at a time
/// (pairs packed as `molecular::integrals::pair`, `p >= r`): the two-body source a Hamiltonian that has no orbital
/// samples to integrate on its grid factors through `molecular::integrals::cholesky_from_columns`.
///
/// `R` is the scalar the columns are formed in (`f64` unless a source says otherwise).
pub trait PairColumns<R: Real = f64>: Send + Sync {
    fn m(&self) -> usize;
    /// `(pr|pr)` of every packed pair.
    fn diagonal(&self) -> Result<Vec<R>>;
    /// `(pr|qs)` of the packed pair `pivot = pair(p, r)` against every packed pair `(q, s)`.
    fn column(&self, pivot: usize) -> Result<Vec<R>>;
    /// The largest imaginary part and the largest departure from the pair symmetry the columns
    /// read so far carried before they were made real and symmetric (Hartree).
    fn departures(&self) -> (f64, f64);
}
