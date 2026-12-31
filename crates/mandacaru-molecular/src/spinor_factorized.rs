//! The double-factorized two-body representation of a spinor (generalized Hartree-Fock) model.
//!
//! The spinor tensor of the model is `<pq|rs> = (pr|qs) = sum_l s_l L^l_pr L^l_qs` with the
//! spin-traced leaf `L^l_pr = sum_sigma <p sigma| F_l |r sigma>`: each first-factorization leaf
//! `F_l` of the basis (a Cholesky vector, or a signed augmentation factor of a PAW basis, exactly
//! the leaves of [`super::double_factorized`]) is a real symmetric matrix over the orthonormal
//! frame, so projected on the complex spinors `V` (`2m x n`, spin-blocked rows) the leaf is a
//! complex Hermitian `n x n` matrix. There is no Cholesky factorization of a complex pair matrix:
//! the real one of the basis is the first factorization, and the spinors only complexify the
//! rotation. The second factorization diagonalizes each leaf, `L^l = sum_t lambda_t u_t u_t^+`
//! (`lambda` real, `u` complex).
//!
//! The qubit Hamiltonian is `constant + sum h_pq a^+_p a_q + (1/2) sum_l s_l (O_l^2 - Q_l)` with
//! `O_l = sum_pr L~^l_pr a^+_p a_r` over the `n` spinor modes (no spin sum) of the truncated leaf
//! `L~^l`, and `Q_l = sum_ps (L~^l L~^l)_ps a^+_p a_s`: the accumulation of the spin-free route
//! ([`super::double_factorized::accumulate_leaves`]), on one block of complex Hermitian
//! matrices. `O_l` is Hermitian, so its Pauli coefficients are real.
//!
//! The truncation `tau` (Hartree) bounds what is dropped. The two-body operator of a leaf is
//! `(1/2) s_l sum_{t != u} lambda_t lambda_u n_t n_u` in the rotated modes, with `n_t n_u` of norm
//! at most 1 (a spinor has no spin sum, against 4 for a spin-free orbital), so dropping the pairs
//! that are not both kept changes it by at most `(1/2)(S_l^2 - R_l^2)`, `S_l` the sum of the
//! `|lambda_t|` and `R_l` that of the kept ones; the bound of the model is the sum over leaves.
//! Eigenpairs are dropped smallest first over all the Cholesky leaves while the bound stays at
//! or below `tau`; the augmentation leaves are kept whole (their eigenvector basis is a gauge),
//! only the roundoff pairs ([`WEIGHT_FLOOR`]) go.
//!
//! Over momentum-pure Bloch spinors ([`SpinorFactorized::from_eri_in_blocks`]) the operator pairs
//! a leaf with itself only where the momentum rule allows, through
//! [`SpinorFactorized::pairings`] (the split by momentum transfer of
//! [`super::double_factorized`]), and so does the frozen core's mean field: the leaves stay the
//! ones a model without the rule has, and the same truncation is applied to them.
use super::double_factorized::{
    accumulate_leaves, dropped_prefix, momentum_pairings, Crossing, Pairing, ONE_BODY_FLOOR,
    PAULI_FLOOR,
};
use super::integrals::Eri;
use super::invalid;
use super::real::MolecularReal;
use mandacaru_algebra::{Encoding, MomentumBlocks, Operator, Term};
use mandacaru_math::linalg::eigen;
use mandacaru_math::C64;
use mandacaru_math::{product, raised_tolerance, Context, Error, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::{Arc, Mutex};

/// One leaf after its second factorization: the kept eigenvalues (square root of Hartree) and
/// their complex eigenvectors (`n x kept`, columns), with the sign of the leaf.
pub struct SpinorLeaf<R = f64> {
    pub sign: R,
    pub values: Vec<R>,
    pub vectors: DMatrix<Complex<R>>,
}
impl<R: MolecularReal> SpinorLeaf<R> {
    /// `sum_t lambda_t u_t u_t^+`, the truncated leaf (`n x n`, Hermitian).
    pub fn matrix(&self) -> DMatrix<Complex<R>> {
        let scaled = DMatrix::from_fn(self.vectors.nrows(), self.vectors.ncols(), |i, t| {
            self.vectors[(i, t)] * self.values[t]
        });
        &scaled * self.vectors.adjoint()
    }
}

/// One first-factorization leaf with every complex spinor eigenpair, kept or dropped.
pub struct SpinorLeafSplit<R = f64> {
    pub sign: R,
    pub augmentation: bool,
    pub values: Vec<R>,
    pub vectors: DMatrix<Complex<R>>,
    pub kept: Vec<bool>,
}
impl<R: MolecularReal> SpinorLeafSplit<R> {
    /// The rotated leaf `A = U diag(values) U^+`, every eigenpair.
    pub fn full(&self) -> DMatrix<Complex<R>> {
        self.rebuild(|_| true)
    }
    /// The truncated leaf: the kept eigenpairs only.
    pub fn truncated(&self) -> DMatrix<Complex<R>> {
        self.rebuild(|t| self.kept[t])
    }
    fn rebuild(&self, keep: impl Fn(usize) -> bool) -> DMatrix<Complex<R>> {
        let n = self.values.len();
        let scaled = DMatrix::from_fn(n, n, |i, t| {
            if keep(t) {
                self.vectors[(i, t)] * self.values[t]
            } else {
                Complex::default()
            }
        });
        &scaled * self.vectors.adjoint()
    }
}

/// The truncated double factorization of a spinor model's two-electron tensor.
pub struct SpinorFactorized<R: MolecularReal = f64> {
    /// Spinor modes.
    pub n: usize,
    /// The bound on the change of any energy, Hartree.
    pub truncation: f64,
    pub leaves: Vec<SpinorLeaf<R>>,
    /// First-factorization leaves considered (Cholesky rank plus augmentation factors).
    pub candidates: usize,
    /// Eigenpairs before the truncation, `n * candidates`.
    pub eigenpairs: usize,
    /// Eigenpairs kept.
    pub kept: usize,
    /// `(1/2) sum_l (S_l^2 - R_l^2)` Hartree: a bound on the operator norm of the change of the
    /// two-body Hamiltonian, hence on the change of any energy.
    pub error_bound: R,
    /// How many of the last leaves are augmentation factors (kept whole).
    pub augmentation: usize,
    /// Eigenpairs kept per first-factorization leaf (zeros included).
    pub kept_counts: Vec<usize>,
    /// The momentum rule of the active spinors when they are Bloch spinors ([`Self::pairings`]).
    blocks: Option<MomentumBlocks>,
    crossing: Arc<Mutex<Option<Crossing>>>,
    _memory: Reservation,
}

/// Every first-factorization leaf of `eri` projected on the spinors `v` (`2m x n`): the complex
/// Hermitian `L_pr = sum_sigma V_sigma^+ F V_sigma`, its sign, and whether it is an augmentation
/// factor.
fn visit<R: MolecularReal>(
    eri: &Eri<R>,
    v: &DMatrix<Complex<R>>,
    push: &mut dyn FnMut(DMatrix<Complex<R>>, R, bool) -> Result<()>,
) -> Result<()> {
    let m = eri.m();
    let (up, down) = (v.rows(0, m).into_owned(), v.rows(m, m).into_owned());
    match eri {
        Eri::Cholesky { .. } | Eri::Translated { .. } => {
            for column in 0..eri.factor_count().unwrap_or(0) {
                let factor = eri.factor(column).map(|x| Complex::new(x, R::ZERO));
                let leaf = up.adjoint() * &factor * &up + down.adjoint() * &factor * &down;
                push(leaf, R::ONE, false)?;
            }
            Ok(())
        }
        Eri::Augmented {
            base, correction, ..
        } => {
            visit(base, v, push)?;
            // The augmentation's tables are float64 data of the setup: the leaf block of the
            // (small) spinors is formed on their widened copy and rounded once.
            let wide = |x: &DMatrix<Complex<R>>| x.map(|z| C64::new(z.re.report(), z.im.report()));
            let (wide_up, wide_down) = (wide(&up), wide(&down));
            for (weight, factor) in correction.iter() {
                if weight != 0. {
                    let leaf = (factor.block(&wide_up, &wide_up)
                        + factor.block(&wide_down, &wide_down))
                        * C64::new(weight.abs().sqrt(), 0.);
                    push(
                        leaf.map(|z| Complex::new(R::constant(z.re), R::constant(z.im))),
                        R::constant(weight.signum()),
                        true,
                    )?;
                }
            }
            Ok(())
        }
        Eri::Signed {
            positive, negative, ..
        } => {
            visit(positive, v, push)?;
            for factor in negative {
                let factor = factor.map(|x| Complex::new(x, R::ZERO));
                let leaf = up.adjoint() * &factor * &up + down.adjoint() * &factor * &down;
                push(leaf, -R::ONE, false)?;
            }
            Ok(())
        }
        Eri::Packed { .. } => Err(Error::Unsupported(
            "the double-factorized two-body representation needs Cholesky two-electron \
             factors; these integrals are a packed tensor: use representation 'dense'"
                .into(),
        )),
    }
}

/// What a frozen core adds to the active model, from the untruncated leaves: the one-body
/// operator `sum_i (g_piqi - g_piiq)` (`n x n` of the active spinors, row-major) and the constant
/// `1/2 sum_ij (g_ijij - g_ijji)` (Hartree; the one-body energy of the core is not in it).
pub struct CoreTerms<R = f64> {
    pub one: Vec<Complex<R>>,
    pub constant: R,
}

impl<R: MolecularReal> SpinorFactorized<R> {
    /// The representation in the scalar `S`: every number rounded once, the kept sets and the
    /// momentum rule unchanged.
    pub fn converted<S: MolecularReal>(&self, ctx: &Context) -> Result<SpinorFactorized<S>> {
        let to = |v: R| S::constant(v.widen());
        let leaves: Vec<SpinorLeaf<S>> = self
            .leaves
            .iter()
            .map(|leaf| SpinorLeaf {
                sign: to(leaf.sign),
                values: leaf.values.iter().map(|&v| to(v)).collect(),
                vectors: leaf.vectors.map(|c| Complex::new(to(c.re), to(c.im))),
            })
            .collect();
        let stored = leaves
            .iter()
            .map(|l| l.values.len() * (self.n + 1))
            .sum::<usize>();
        Ok(SpinorFactorized {
            n: self.n,
            truncation: self.truncation,
            leaves,
            candidates: self.candidates,
            eigenpairs: self.eigenpairs,
            kept: self.kept,
            error_bound: to(self.error_bound),
            augmentation: self.augmentation,
            kept_counts: self.kept_counts.clone(),
            blocks: self.blocks.clone(),
            crossing: Arc::new(Mutex::new(
                *self.crossing.lock().unwrap_or_else(|e| e.into_inner()),
            )),
            _memory: ctx.reserve(product(&[stored.max(1), 2 * std::mem::size_of::<S>()])?)?,
        })
    }

    /// The representation of `eri` over the active spinors, the columns of `spinors` (`2m x
    /// (core + n)`, over the spin-blocked orthonormal frame) after its first `core` columns, which
    /// are the frozen core: their mean field is folded into [`CoreTerms`] with the leaves whole,
    /// and the leaves of the active block are truncated at `truncation` Hartree.
    pub fn from_eri(
        ctx: &Context,
        eri: &Eri<R>,
        spinors: &DMatrix<Complex<R>>,
        core: usize,
        truncation: f64,
    ) -> Result<(Self, CoreTerms<R>)> {
        Self::build(ctx, eri, spinors, core, truncation, None, None)
    }

    /// [`Self::from_eri`] replaying the kept eigenpair counts `replay` of another spinor model.
    pub fn from_eri_replaying(
        ctx: &Context,
        eri: &Eri<R>,
        spinors: &DMatrix<Complex<R>>,
        core: usize,
        truncation: f64,
        replay: &[usize],
    ) -> Result<(Self, CoreTerms<R>)> {
        Self::build(ctx, eri, spinors, core, truncation, Some(replay), None)
    }

    /// The momentum rule of the active spinors, when they are Bloch spinors.
    pub fn blocks(&self) -> Option<&MomentumBlocks> {
        self.blocks.as_ref()
    }

    /// The kept set, to replay at another geometry.
    pub fn replay(&self) -> super::double_factorized::Replay {
        super::double_factorized::Replay {
            truncation: self.truncation,
            kept: self.kept_counts.clone(),
        }
    }

    /// Restrict this double factorization to the spinor `slots` (`0..self.n`) without expanding a
    /// dense `(2m)^4` tensor.
    pub fn reduce(&self, ctx: &Context, slots: &[usize]) -> Result<Self> {
        let size = slots.len();
        if size == 0 || slots.iter().any(|&s| s >= self.n) {
            return Err(invalid(
                "invalid active spinor slots for double factorization",
            ));
        }
        let word = 2 * std::mem::size_of::<R>();
        let _work = ctx.reserve(product(&[self.leaves.len().max(1), size, size + 1, word])?)?;
        let mut leaves = Vec::with_capacity(self.leaves.len());
        let mut kept = 0usize;
        let mut kept_counts = Vec::with_capacity(self.leaves.len());
        for leaf in &self.leaves {
            let cols = leaf.vectors.ncols();
            let v_sub = DMatrix::from_fn(size, cols, |a, t| leaf.vectors[(slots[a], t)]);
            let scaled = DMatrix::from_fn(size, cols, |a, t| v_sub[(a, t)] * leaf.values[t]);
            let sub = &scaled * v_sub.adjoint();
            let sub = (&sub + sub.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
            let (values, vectors) = eigen(sub)?;
            let keep: Vec<usize> = (0..size)
                .filter(|&t| values[t] * values[t] > R::FACTOR_WEIGHT_FLOOR)
                .collect();
            kept += keep.len();
            kept_counts.push(keep.len());
            if !keep.is_empty() {
                leaves.push(SpinorLeaf {
                    sign: leaf.sign,
                    values: keep.iter().map(|&t| values[t]).collect(),
                    vectors: DMatrix::from_fn(size, keep.len(), |i, j| vectors[(i, keep[j])]),
                });
            }
        }
        let blocks = self.blocks.as_ref().map(|b| b.select(slots)).transpose()?;
        let stored = leaves
            .iter()
            .map(|l| l.values.len() * (size + 1))
            .sum::<usize>();
        let memory = ctx.reserve(product(&[stored.max(1), word])?)?;
        Ok(Self {
            n: size,
            truncation: self.truncation,
            leaves,
            candidates: self.candidates,
            eigenpairs: self.candidates * size,
            kept,
            error_bound: self.error_bound,
            augmentation: self.augmentation,
            kept_counts,
            blocks,
            crossing: Arc::new(Mutex::new(None)),
            _memory: memory,
        })
    }

    fn build(
        ctx: &Context,
        eri: &Eri<R>,
        spinors: &DMatrix<Complex<R>>,
        core: usize,
        truncation: f64,
        replay: Option<&[usize]>,
        blocks: Option<&MomentumBlocks>,
    ) -> Result<(Self, CoreTerms<R>)> {
        if !truncation.is_finite() || truncation < 0. {
            return Err(invalid(
                "the double-factorized truncation must be a finite, nonnegative energy",
            ));
        }
        let (rows, columns) = spinors.shape();
        if rows != 2 * eri.m() || columns <= core {
            return Err(invalid("the spinors do not match the two-electron factors"));
        }
        let n = columns - core;
        let active_blocks = blocks
            .map(|b| b.select(&(core..columns).collect::<Vec<_>>()))
            .transpose()?;
        let half = R::constant(0.5);
        let mut core_one = vec![Complex::<R>::default(); n * n];
        let mut core_constant = R::ZERO;
        // Every projected leaf's eigen decomposition `(sign, values, vectors, augmentation)`.
        let mut decomposed: Vec<(R, Vec<R>, DMatrix<Complex<R>>, bool)> = Vec::new();
        visit(eri, spinors, &mut |leaf, sign, augmentation| {
            let leaf = (&leaf + leaf.adjoint()) * Complex::new(half, R::ZERO);
            if core > 0 {
                // J - K of the core in the leaf: s (tr_core L) L_aa' - s sum_i L_ai L_ia', each a
                // product of two elements of the leaf, taken over the pairings the momentum rule
                // allows (the leaf itself without it).
                for part in momentum_pairings(blocks, sign, leaf.clone()) {
                    let leaf = &part.matrix;
                    let trace: R = (0..core).map(|i| leaf[(i, i)].re).sum();
                    let exchange: R = (0..core)
                        .flat_map(|i| (0..core).map(move |j| (i, j)))
                        .map(|(i, j)| leaf[(i, j)].norm_sqr())
                        .sum();
                    core_constant += half * sign * (trace * trace - exchange);
                    for p in 0..n {
                        for q in 0..n {
                            let mut value = leaf[(core + p, core + q)] * trace;
                            for i in 0..core {
                                value -= leaf[(core + p, i)] * leaf[(i, core + q)];
                            }
                            core_one[p * n + q] += value * sign;
                        }
                    }
                }
            }
            let active = leaf.view((core, core), (n, n)).into_owned();
            let (values, vectors) = eigen(active)?;
            decomposed.push((sign, values, vectors, augmentation));
            Ok(())
        })?;
        let out = Self::truncate(ctx, n, decomposed, truncation, replay, active_blocks)?;
        Ok((
            out,
            CoreTerms {
                one: core_one,
                constant: core_constant,
            },
        ))
    }

    /// The representation of given Hermitian leaves `L_pr` over the `n` spinors, with positive
    /// sign (no frozen core): the truncation of [`Self::from_eri`] applied to them.
    pub(crate) fn from_leaves(
        ctx: &Context,
        n: usize,
        leaves: Vec<DMatrix<Complex<R>>>,
        truncation: f64,
    ) -> Result<Self> {
        if !truncation.is_finite() || truncation < 0. {
            return Err(invalid(
                "the double-factorized truncation must be a finite, nonnegative energy",
            ));
        }
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut decomposed = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            ctx.check_cancelled()?;
            let (values, vectors) = eigen((&leaf + leaf.adjoint()) * half)?;
            decomposed.push((R::ONE, values, vectors, false));
        }
        Self::truncate(ctx, n, decomposed, truncation, None, None)
    }

    /// The truncation of the eigendecomposed leaves `(sign, values, vectors, augmentation)`.
    fn truncate(
        ctx: &Context,
        n: usize,
        decomposed: Vec<(R, Vec<R>, DMatrix<Complex<R>>, bool)>,
        truncation: f64,
        replay: Option<&[usize]>,
        blocks: Option<MomentumBlocks>,
    ) -> Result<Self> {
        let half = R::constant(0.5);
        let candidates = decomposed.len();
        if let Some(kept) = replay {
            if kept.len() != candidates || kept.iter().any(|&k| k > n) {
                return Err(invalid(format!(
                    "the replayed kept counts do not match the leaves: {} counts for {candidates} \
                     leaves of {n} eigenpairs",
                    kept.len()
                )));
            }
        }
        let word = 2 * std::mem::size_of::<R>();
        let _work = ctx.reserve(product(&[candidates.max(1), n, n + 1, word])?)?;
        // Eigenvalues of one leaf that agree to the degeneracy tolerance (a Kramers doublet of a
        // time-reversal symmetric reference: the leaf is even under time reversal, so its
        // spectrum is doubly degenerate) are one group, kept or dropped together: the eigenvectors
        // inside a degenerate eigenvalue are the eigensolver's choice, so dropping one of them
        // would make the truncated operator depend on it (and break time reversal).
        let mut groups: Vec<(R, usize, Vec<usize>)> = Vec::new();
        for (l, (_, values, _, _)) in decomposed.iter().enumerate() {
            let scale = values
                .iter()
                .fold(R::ZERO, |a, v| a.larger(v.mag()))
                .larger(R::TINY);
            let mut by_size: Vec<usize> = (0..n).collect();
            by_size.sort_by(|&a, &b| values[a].mag().total_order(values[b].mag()).then(a.cmp(&b)));
            let mut current: Vec<usize> = Vec::new();
            for &t in &by_size {
                if current.last().is_some_and(|&u| {
                    (values[t].mag() - values[u].mag()) > R::DEGENERATE_GROUP * scale
                }) {
                    groups.push((
                        values[current[0]] * values[current[0]],
                        l,
                        std::mem::take(&mut current),
                    ));
                }
                current.push(t);
            }
            if !current.is_empty() {
                groups.push((values[current[0]] * values[current[0]], l, current));
            }
        }
        groups.sort_by(|a, b| {
            a.0.total_order(b.0)
                .then(a.1.cmp(&b.1))
                .then(a.2[0].cmp(&b.2[0]))
        });
        let mut retained: Vec<R> = decomposed
            .iter()
            .map(|(_, values, _, _)| values.iter().map(|v| v.mag()).sum())
            .collect();
        let mut dropped = vec![vec![false; n]; candidates];
        let mut bound = R::ZERO;
        let (two, request) = (R::constant(2.), R::constant(truncation));
        if let Some(kept) = replay {
            for (l, &keep) in kept.iter().enumerate() {
                let mask = dropped_prefix(&decomposed[l].1, keep);
                for (t, &is_dropped) in mask.iter().enumerate() {
                    if is_dropped {
                        let size = decomposed[l].1[t].mag();
                        bound += half * size * (two * retained[l] - size);
                        retained[l] -= size;
                        dropped[l][t] = true;
                    }
                }
            }
        } else {
            for (w, l, members) in &groups {
                // Dropping `t` from leaf `l` raises (1/2)(S^2 - R^2) by (1/2) |lambda| (2 R - |lambda|);
                // a group drops its members one after the other.
                let (mut cost, mut left) = (R::ZERO, retained[*l]);
                for &t in members {
                    let size = decomposed[*l].1[t].mag();
                    cost += half * size * (two * left - size);
                    left -= size;
                }
                if *w <= R::FACTOR_WEIGHT_FLOOR || (!decomposed[*l].3 && bound + cost <= request) {
                    bound += cost;
                    retained[*l] = left;
                    for &t in members {
                        dropped[*l][t] = true;
                    }
                }
            }
        }
        let augmentation = decomposed.iter().filter(|d| d.3).count();
        let mut leaves = Vec::new();
        let mut kept = 0usize;
        let mut kept_counts = Vec::with_capacity(candidates);
        for (l, (sign, values, vectors, _)) in decomposed.into_iter().enumerate() {
            let keep: Vec<usize> = (0..n).filter(|&t| !dropped[l][t]).collect();
            kept += keep.len();
            kept_counts.push(keep.len());
            if !keep.is_empty() {
                leaves.push(SpinorLeaf {
                    sign,
                    values: keep.iter().map(|&t| values[t]).collect(),
                    vectors: DMatrix::from_fn(n, keep.len(), |i, j| vectors[(i, keep[j])]),
                });
            }
        }
        let stored = leaves
            .iter()
            .map(|l| l.values.len() * (n + 1))
            .sum::<usize>();
        let memory = ctx.reserve(product(&[stored.max(1), word])?)?;
        Ok(Self {
            n,
            truncation,
            leaves,
            candidates,
            eigenpairs: candidates * n,
            kept,
            error_bound: bound,
            augmentation,
            kept_counts,
            blocks,
            crossing: Arc::new(Mutex::new(None)),
            _memory: memory,
        })
    }

    pub(crate) fn crossing_slot(&self) -> Arc<Mutex<Option<Crossing>>> {
        Arc::clone(&self.crossing)
    }

    /// Reconstruct every first-factorization leaf's full and truncated complex eigenpairs over
    /// the active `spinors` (`2m x n`, spin-blocked rows), checking against the stored leaves.
    pub fn split_leaves(
        &self,
        eri: &Eri<R>,
        spinors: &DMatrix<Complex<R>>,
    ) -> Result<Vec<SpinorLeafSplit<R>>> {
        let n = self.n;
        if spinors.ncols() != n || spinors.nrows() != 2 * eri.m() {
            return Err(invalid(
                "the active spinors do not match the spinor double-factorized model",
            ));
        }
        let mut decomposed = Vec::new();
        visit(eri, spinors, &mut |leaf, sign, augmentation| {
            let leaf = (&leaf + leaf.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
            let (values, vectors) = eigen(leaf)?;
            decomposed.push((sign, values, vectors, augmentation));
            Ok(())
        })?;
        if decomposed.len() != self.kept_counts.len() {
            return Err(invalid(
                "the integrals do not have the leaves of the spinor double-factorized model",
            ));
        }
        let mut stored = self.leaves.iter();
        let mut out = Vec::with_capacity(decomposed.len());
        let mut worst = R::ZERO;
        for ((sign, values, vectors, augmentation), &keep) in
            decomposed.into_iter().zip(&self.kept_counts)
        {
            let dropped = dropped_prefix(&values, keep);
            let split = SpinorLeafSplit {
                sign,
                augmentation,
                values,
                vectors,
                kept: dropped.iter().map(|d| !d).collect(),
            };
            if keep > 0 {
                let leaf = stored.next().ok_or_else(|| {
                    invalid("the spinor double-factorized model has fewer leaves than its counts")
                })?;
                let diff = split.truncated() - leaf.matrix();
                worst = diff.iter().fold(worst, |a, v| a.larger(v.re.hyp(v.im)));
            }
            out.push(split);
        }
        if worst > R::LEAF_MATCH_TOLERANCE {
            return Err(invalid(format!(
                "the leaves of the active spinors differ from the spinor double-factorized \
                 model's by {worst:.2e}: the force needs the spinors and integrals the model was \
                 built on"
            )));
        }
        Ok(out)
    }

    /// The numbers the representation stores: each kept eigenvalue and its eigenvector (the
    /// vector complex).
    pub fn stored_numbers(&self) -> usize {
        self.kept * (2 * self.n + 1)
    }
}

impl<R: MolecularReal> SpinorFactorized<R> {
    /// [`Self::from_eri`] over Bloch spinors whose momenta `blocks` gives (one mesh point per
    /// column of `spinors`, the frozen core first): the leaves and the truncation are the same;
    /// the operator and the core's mean field pair a leaf with itself only where the momentum rule
    /// allows ([`Self::pairings`]).
    pub fn from_eri_in_blocks(
        ctx: &Context,
        eri: &Eri<R>,
        spinors: &DMatrix<Complex<R>>,
        core: usize,
        truncation: f64,
        blocks: &MomentumBlocks,
    ) -> Result<(Self, CoreTerms<R>)> {
        if blocks.orbitals() != spinors.ncols() {
            return Err(invalid("the momentum rule does not describe the spinors"));
        }
        Self::build(ctx, eri, spinors, core, truncation, None, Some(blocks))
    }

    /// The Hermitian parts the two-body operator pairs with themselves: each kept leaf, or, over
    /// Bloch spinors, its parts by momentum transfer (`momentum_pairings` of
    /// [`super::double_factorized`]).
    pub fn pairings(&self) -> impl Iterator<Item = Pairing<R>> + '_ {
        self.leaves
            .iter()
            .flat_map(move |leaf| momentum_pairings(self.blocks.as_ref(), leaf.sign, leaf.matrix()))
    }

    /// The qubit operator `constant + sum h_pq a^+_p a_q + (1/2) sum_l s_l (O_l^2 - Q_l)` in
    /// `encoding` (one mode per spinor), with the dense route's decomposition: the one-body
    /// terms, then the two-body terms.
    pub fn operator(
        &self,
        ctx: &Context,
        encoding: &Encoding,
        one: &[Complex<R>],
        constant: R,
    ) -> Result<Operator<R>> {
        let n = self.n;
        if one.len() != n * n || encoding.modes != n {
            return Err(invalid(
                "the spinor double-factorized operator dimensions disagree",
            ));
        }
        let _excitations = ctx.reserve(product(&[n, n, 4 * 32])?)?;
        let mut excitations: Vec<Vec<Term<R>>> = Vec::with_capacity(n * n);
        for p in 0..n {
            for r in 0..n {
                excitations.push(
                    encoding
                        .monomial::<R>(ctx, &[(p, true), (r, false)])?
                        .terms
                        .clone(),
                );
            }
        }
        let one_body = |matrix: &dyn Fn(usize, usize) -> Complex<R>, floor: R| -> Vec<Term<R>> {
            let mut out = Vec::new();
            for p in 0..n {
                for r in 0..n {
                    let h = matrix(p, r);
                    if h.re.hyp(h.im) > floor {
                        out.extend(excitations[p * n + r].iter().map(|t| Term {
                            coefficient: t.coefficient * h,
                            ..*t
                        }));
                    }
                }
            }
            out
        };
        let first = one_body(
            &|p, r| one[p * n + r],
            raised_tolerance::<R>(ONE_BODY_FLOOR, 16),
        );
        let _accumulator = ctx.reserve(product(&[n, n, n, n, 16])?)?;
        let two = accumulate_leaves(self.pairings().map(|p| (p.sign, p.matrix)), &one_body);
        let pauli_floor = raised_tolerance::<R>(PAULI_FLOOR, 16);
        let second: Vec<Term<R>> = two
            .into_iter()
            .filter(|(_, c)| c.re.hyp(c.im) > pauli_floor)
            .map(|((x, z), coefficient)| Term { x, z, coefficient })
            .collect();
        let qubits = encoding.n_qubits();
        let identity = encoding.monomial::<R>(ctx, &[])?;
        let mut terms: Vec<Term<R>> = identity
            .terms
            .iter()
            .map(|t| Term {
                coefficient: t.coefficient * constant,
                ..*t
            })
            .collect();
        terms.extend_from_slice(&first);
        terms.extend_from_slice(&second);
        let mut operator = Operator::from_terms(ctx, qubits, terms)?;
        for group in [first, second] {
            let group = Operator::from_terms(ctx, qubits, group)?;
            if !group.terms.is_empty() {
                operator.decomposition.push(group);
            }
        }
        Ok(operator)
    }
}
