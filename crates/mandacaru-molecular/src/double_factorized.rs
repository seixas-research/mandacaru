//! The double-factorized two-body representation of an active-space Hamiltonian.
//!
//! The two-electron tensor of the active orbitals `c` (physicists' order) is
//! `<pq|rs> = (pr|qs) = sum_l s_l L^l_pr L^l_qs`. The leaves `L^l` are the first factorization,
//! taken as it comes: each Cholesky vector of the basis rotated into the active orbitals
//! (`s_l = +1`) and each signed augmentation factor of a PAW basis, scaled by the square root of
//! its weight (`s_l` the sign of the weight). The second factorization diagonalizes each leaf,
//! `L^l = sum_t lambda_t u_t u_t^T`. The truncation `tau` (Hartree) bounds what is dropped: the
//! truncated two-body operator is `(1/2) sum_l s_l sum_tu lambda_t lambda_u N_tu` over the kept
//! pairs, with `N_tu = sum_{sigma tau} a^dag_t,sigma a^dag_u,tau a_u,tau a_t,sigma` of norm at
//! most 4, so its change has norm at most `2 sum_l (S_l^2 - R_l^2)` (`S_l` the sum of the leaf's
//! `|lambda_t|`, `R_l` that of the kept ones). Eigenpairs of the Cholesky leaves are dropped
//! smallest first, over all of them, while that bound stays at or below `tau`: no energy of the
//! model moves by more than `tau`, plus the roundoff of the Pauli coefficients at or below
//! [`PAULI_FLOOR`] that the operator drops. A leaf left with no eigenpair disappears. What is
//! stored is the kept `lambda` and `u`: at most `L n^2` numbers, never the `n^4` tensor.
//!
//! The augmentation leaves are never truncated: only their roundoff pairs ([`WEIGHT_FLOOR`])
//! go. Their factors are `q v + ws v` over the eigenvectors `v` of a geometry-dependent matrix,
//! so a leaf's eigenvector basis is a gauge, arbitrary inside a degenerate eigenvalue (equivalent
//! atoms), and a truncation by the spectrum of such a leaf would depend on the eigensolver's
//! choice and have no derivative with the geometry. The Cholesky leaves are unique given the
//! pivots. Measured on the PAW water of `tests/double_factorized_force.rs` (20 active orbitals,
//! 153 augmentation leaves of 363, 0.01 to 1 eV): truncating every leaf lost a pair in 74 to 121
//! of the augmentation leaves; keeping them whole costs 0.6 to 4.7 percent more stored numbers,
//! and the peak resident set of the operator build is the same within its noise.
//!
//! The qubit Hamiltonian is built leaf by leaf. The one-body operator
//! `O_l = sum_sigma sum_pr L~^l_pr a^dag_p,sigma a_r,sigma` of the truncated leaf `L~^l` is mapped
//! once, and its square is accumulated into the result one pair of Pauli strings at a time.
//! Since `O_l^2` is the normal-ordered two-body operator of the leaf plus
//! `sum_sigma sum_ps (L~^l L~^l)_ps a^dag_p,sigma a_s,sigma`, the two-body Hamiltonian is
//! `(1/2) sum_l s_l (O_l^2 - Q_l)` with `Q_l` that one-body piece. No list of `n^4` fermion
//! monomials is formed. With nothing truncated it equals the dense route's operator to roundoff.
//!
//! Over momentum-pure Bloch orbitals ([`DoubleFactorized::from_eri_in_blocks`]) a leaf is not one
//! momentum transfer: a Cholesky vector of the supercell Coulomb pair matrix has an element
//! `(p, r)` at every transfer `Q = k_p - k_r`, and only the sum over leaves conserves crystal
//! momentum. The operator of the model pairs a leaf with itself only where the transfers are
//! opposite, `O_l^2 -> sum_Q O_l^Q O_l^-Q`, exactly the elements the momentum rule allows
//! ([`MomentumBlocks::allows`]). Every reader takes the leaves through
//! [`DoubleFactorized::pairings`], which splits a stored leaf `L` by transfer into Hermitian
//! parts: `L^Q` for a self-conjugate `Q = -Q`, and for a pair `+-Q` the two parts
//! `(L^Q + L^-Q) / sqrt 2` and `i (L^Q - L^-Q) / sqrt 2`, whose squares add to
//! `L^Q L^-Q + L^-Q L^Q`. The parts are ordinary leaves for the accumulation, and the forbidden
//! pairings are never formed. The split acts on the truncated leaf, not before the second
//! factorization: the eigenvectors of one transfer part spread over the momenta it connects, so
//! truncating the eigenpairs of a part would give back a leaf with the other transfers. The
//! masked operator is the translation average (a contraction in the operator norm) of the
//! truncated one, so the bound above covers it.
use super::integrals::{packed_len, pair, unpack_pair, Eri, DEFAULT_CHOLESKY_TOLERANCE_HA};
use super::{invalid, real::MolecularReal};
use mandacaru_algebra::{Encoding, MomentumBlocks, Operator, Term};
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::storage::Precision;
use mandacaru_math::{product, raised_tolerance, Context, Error, Reservation, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Eigenpair weights `lambda^2` at or below this (Hartree; `|lambda| <= 1e-12`) are roundoff and
/// are dropped whatever the truncation, so that `truncation = 0` keeps every eigenpair that
/// carries a number. They enter the error bound like any other dropped pair. The float64 value of
/// [`MolecularReal::FACTOR_WEIGHT_FLOOR`].
pub const WEIGHT_FLOOR: f64 = <f64 as MolecularReal>::FACTOR_WEIGHT_FLOOR;
/// Two-body Pauli coefficients at or below this (Hartree) are dropped from the operator: the
/// residue of strings the dense tensor has as exact zeros, at the level the dense route drops
/// tensor elements.
pub const PAULI_FLOOR: f64 = 1e-12;
/// One-body coefficients at or below this are not mapped, as on the dense route.
pub(super) const ONE_BODY_FLOOR: f64 = 1e-12;

/// How an active-space model holds its two-electron integrals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Representation {
    /// The `n^4` tensor (the default).
    Dense,
    /// [`DoubleFactorized`]: the smallest eigenpairs of the Cholesky leaves dropped while the bound
    /// on the change of any energy stays at or below `truncation` Hartree.
    DoubleFactorized { truncation: f64 },
}

impl Representation {
    /// The representation named `name` (`"dense"` or `"double-factorized"`); `truncation`
    /// (Hartree) is required by the double-factorized one and refused by the dense one.
    pub fn parse(name: &str, truncation: Option<f64>) -> Result<Self> {
        match (name, truncation) {
            ("dense", None) => Ok(Self::Dense),
            ("dense", Some(_)) => Err(invalid(
                "a two_body truncation applies only to representation 'double-factorized'",
            )),
            ("double-factorized", Some(t)) if t.is_finite() && t >= 0. => {
                Ok(Self::DoubleFactorized { truncation: t })
            }
            ("double-factorized", Some(_)) => Err(invalid(
                "the double-factorized truncation must be a finite, nonnegative energy",
            )),
            ("double-factorized", None) => Err(invalid(
                "representation 'double-factorized' needs a truncation: it changes energies, \
                 so it is never implied",
            )),
            (other, _) => Err(invalid(format!(
                "unknown two_body representation {other:?}; choose 'dense' or 'double-factorized'"
            ))),
        }
    }
}

/// The Cholesky factors of the real two-electron integrals `value(p, r, q, s) = (pr|qs)` of `n`
/// orbitals: the first factorization of a model that holds its tensor rather than the factors of
/// molecular integrals (a crystal's).
pub(crate) fn pair_eri<R: MolecularReal>(
    ctx: &Context,
    n: usize,
    value: impl Fn(usize, usize, usize, usize) -> R,
) -> Result<Eri<R>> {
    let pairs = packed_len(n)?;
    let mut values = ctx.allocate::<R>(packed_len(pairs)?)?;
    for a in 0..pairs {
        let (p, r) = unpack_pair(a);
        for b in 0..=a {
            let (q, s) = unpack_pair(b);
            values.as_mut_slice()[pair(a, b)] = value(p, r, q, s);
        }
    }
    Eri::Packed { m: n, values }.cholesky(ctx, DEFAULT_CHOLESKY_TOLERANCE_HA / 10.)
}

/// The largest negative eigenvalue of a pair matrix, relative to its largest, that is taken as the
/// quadrature error of the integrals; anything larger is refused.
const DISCRETIZATION_DEFECT: f64 = 1e-2;

/// [`pair_eri`] for integrals that are differentiated as they stand (a crystal's variational
/// force). The quadrature of an atom-centered grid does not give the cell average of a potential
/// exactly, so the discrete Coulomb pair matrix is positive semidefinite only to that error. The
/// energy is that of the tensor itself, so a pair matrix with a negative eigenvalue is factored
/// with its sign ([`Eri::Signed`]): the Cholesky factors of its positive part, and the
/// eigenvectors of its negative part.
///
/// Float64 takes this route only where [`pair_eri`] refuses the matrix. A float32 Cholesky accepts
/// (its slack is that of its rounding) and drops the negative part, which the reconstruction of the
/// variational energy does not accept, so float32 takes it for every eigenvalue below the pivot
/// floor [`MolecularReal::CHOLESKY_FLOOR`], the least that the factorization resolves.
pub(crate) fn response_eri<R: MolecularReal>(
    ctx: &Context,
    n: usize,
    value: impl Fn(usize, usize, usize, usize) -> R,
) -> Result<Eri<R>> {
    let factored = pair_eri(ctx, n, &value);
    if factored.is_ok() && R::precision() == Precision::Float64 {
        return factored;
    }
    let pairs = packed_len(n)?;
    let _memory = ctx.reserve(product(&[pairs, pairs, 4, std::mem::size_of::<R>()])?)?;
    let matrix = DMatrix::from_fn(pairs, pairs, |a, b| {
        let (p, r) = unpack_pair(a.max(b));
        let (q, s) = unpack_pair(a.min(b));
        value(p, r, q, s)
    });
    let (eigenvalues, vectors) = real_eigen(matrix)?;
    let (Some(&lowest), Some(&highest)) = (eigenvalues.first(), eigenvalues.last()) else {
        return factored;
    };
    let resolved = if factored.is_ok() {
        R::CHOLESKY_FLOOR
    } else {
        R::ZERO
    };
    if lowest >= -resolved || -lowest > R::constant(DISCRETIZATION_DEFECT) * highest {
        return factored;
    }
    let mut values = ctx.allocate::<R>(packed_len(pairs)?)?;
    for (l, &e) in eigenvalues.iter().enumerate().filter(|(_, &e)| e > R::ZERO) {
        for a in 0..pairs {
            for b in 0..=a {
                values.as_mut_slice()[pair(a, b)] += e * vectors[(a, l)] * vectors[(b, l)];
            }
        }
    }
    let positive =
        Eri::Packed { m: n, values }.cholesky(ctx, DEFAULT_CHOLESKY_TOLERANCE_HA / 10.)?;
    let below = eigenvalues.iter().filter(|&&e| e < R::ZERO).count();
    let memory = ctx.reserve(product(&[below, n, n, std::mem::size_of::<R>()])?)?;
    let negative = eigenvalues
        .iter()
        .enumerate()
        .filter(|(_, &e)| e < R::ZERO)
        .map(|(l, &e)| {
            let scale = nalgebra::ComplexField::sqrt(-e);
            DMatrix::from_fn(n, n, |p, r| vectors[(pair(p, r), l)] * scale)
        })
        .collect();
    Ok(Eri::Signed {
        m: n,
        positive: Arc::new(positive),
        negative,
        memory,
    })
}

/// The kept eigenvalue and the dropped one of a leaf nearest in magnitude, `(t, s, gap)` with the
/// relative magnitude gap `gap = ||lambda_t| - |lambda_s|| / |lambda_t|` (`kept[t]`, not `kept[s]`):
/// how close the kept set is to a crossing, where the truncated energy jumps (a `+` and a `-`
/// eigenvalue of one magnitude swap in the replay). `None` when the leaf keeps nothing or drops
/// nothing. The one definition of the gap: the model records it ([`CutGap`]), the Frechet map and
/// the crossing probes read it.
pub fn straddling_gap<R: MolecularReal>(values: &[R], kept: &[bool]) -> Option<(usize, usize, R)> {
    let mut nearest: Option<(usize, usize, R)> = None;
    for (t, _) in kept.iter().enumerate().filter(|(_, &k)| k) {
        for (s, _) in kept.iter().enumerate().filter(|(_, &k)| !k) {
            let kept_size = values[t].mag();
            let gap = (kept_size - values[s].mag()).mag() / kept_size.larger(R::TINY);
            if nearest.is_none_or(|(_, _, best)| gap < best) {
                nearest = Some((t, s, gap));
            }
        }
    }
    nearest
}

/// The smallest relative magnitude gap between a kept and a dropped eigenvalue over the Cholesky
/// leaves of a truncated model ([`straddling_gap`]), and where it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CutGap<R = f64> {
    /// The Cholesky leaf (its pivot).
    pub leaf: usize,
    /// The gap, relative to the kept eigenvalue.
    pub relative: R,
}

/// How near the cut leaf of the smallest gap is to a crossing along the geometry, as one analytic
/// force measured it (`cholesky_force`): its relative gap, the largest rate `|d gap / dx|` over the
/// atoms and directions (per Bohr) of the Hellmann-Feynman derivative of its two eigenvalues at
/// fixed orbital coefficients (the response of the orbitals is not in it), and the distance
/// `gap / rate` at which the gap would close linearly. A report: the force is refused by gap,
/// not by this distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Crossing {
    pub leaf: usize,
    pub gap: f64,
    /// Per Bohr.
    pub rate: f64,
    /// Bohr: `gap / rate`, infinite for a rate of zero.
    pub distance: f64,
}

/// One leaf after its second factorization: the kept eigenvalues (square root of Hartree) and
/// their eigenvectors (`n x kept`, columns), with the sign of the leaf.
pub struct Leaf<R = f64> {
    pub sign: R,
    pub values: Vec<R>,
    pub vectors: DMatrix<R>,
}
impl<R: MolecularReal> Leaf<R> {
    /// `sum_t lambda_t u_t u_t^T`, the truncated leaf (`n x n`).
    pub fn matrix(&self) -> DMatrix<R> {
        let scaled = DMatrix::from_fn(self.vectors.nrows(), self.vectors.ncols(), |i, t| {
            self.vectors[(i, t)] * self.values[t]
        });
        &scaled * self.vectors.transpose()
    }
}

/// One Hermitian part of a leaf as the two-body operator pairs it with itself: the leaf itself
/// (`transfer` is `None`), or its part at the momentum transfer of mesh point `transfer` (the
/// smaller point of a pair `+-Q`), over Bloch orbitals ([`momentum_pairings`]).
pub struct Pairing<R = f64> {
    pub sign: R,
    pub transfer: Option<usize>,
    pub matrix: DMatrix<Complex<R>>,
}

/// The parts of the Hermitian leaf `leaf` (`n x n`, over the orbitals `blocks` describes) that the
/// two-body operator pairs with themselves: `sum_parts s P_pr P_qs` is `s L_pr L_qs` where
/// [`MomentumBlocks::allows`] `(p, q, r, s)` and zero elsewhere. Without `blocks` the leaf is its
/// own and only part. A transfer with no element contributes none. No element is dropped: each
/// lies in exactly one transfer, and a pair `+-Q` combines its two parts with `1 / sqrt 2`.
pub fn momentum_pairings<R: MolecularReal>(
    blocks: Option<&MomentumBlocks>,
    sign: R,
    leaf: DMatrix<Complex<R>>,
) -> Vec<Pairing<R>> {
    let Some(blocks) = blocks else {
        return vec![Pairing {
            sign,
            transfer: None,
            matrix: leaf,
        }];
    };
    let n = leaf.nrows();
    let mut by_transfer: Vec<Option<DMatrix<Complex<R>>>> = vec![None; blocks.points()];
    for p in 0..n {
        for r in 0..n {
            let value = leaf[(p, r)];
            if value != Complex::default() {
                by_transfer[blocks.transfer(p, r)].get_or_insert_with(|| DMatrix::zeros(n, n))
                    [(p, r)] = value;
            }
        }
    }
    let scale = R::constant(std::f64::consts::FRAC_1_SQRT_2);
    let mut parts = Vec::new();
    for point in 0..by_transfer.len() {
        let opposite = blocks.opposite(point);
        if point > opposite {
            continue;
        }
        let forward = by_transfer[point].take();
        if point == opposite {
            parts.extend(forward.map(|matrix| Pairing {
                sign,
                transfer: Some(point),
                matrix,
            }));
            continue;
        }
        let backward = by_transfer[opposite].take();
        if forward.is_none() && backward.is_none() {
            continue;
        }
        let forward = forward.unwrap_or_else(|| DMatrix::zeros(n, n));
        let backward = backward.unwrap_or_else(|| DMatrix::zeros(n, n));
        parts.push(Pairing {
            sign,
            transfer: Some(point),
            matrix: (&forward + &backward) * Complex::new(scale, R::ZERO),
        });
        parts.push(Pairing {
            sign,
            transfer: Some(point),
            matrix: (&forward - &backward) * Complex::new(R::ZERO, scale),
        });
    }
    parts
}

/// The kept set of a truncated model, to replay on the same active space at another geometry
/// (`MeanField::active_model_replaying`): the truncation it was requested at and the eigenpairs
/// kept of each leaf. The energy of the replayed model is the one a finite difference of the
/// truncated energy needs, smooth until a kept and a dropped eigenvalue of one leaf cross.
#[derive(Clone, Debug, PartialEq)]
pub struct Replay {
    /// The requested truncation, Hartree.
    pub truncation: f64,
    /// [`DoubleFactorized::kept_counts`].
    pub kept: Vec<usize>,
}

/// One first-factorization leaf with every eigenpair, kept or dropped: the rotated leaf
/// `A = V diag(values) V^T` (`n x n`) and whether the model keeps pair `t` (`kept[t]`).
pub struct LeafSplit<R = f64> {
    pub sign: R,
    /// An augmentation factor (kept whole, whatever the truncation) rather than a Cholesky vector.
    pub augmentation: bool,
    pub values: Vec<R>,
    pub vectors: DMatrix<R>,
    pub kept: Vec<bool>,
}
impl<R: MolecularReal> LeafSplit<R> {
    /// The rotated leaf `A = V diag(values) V^T`, every eigenpair.
    pub fn full(&self) -> DMatrix<R> {
        self.rebuild(|_| true)
    }
    /// The truncated leaf: the kept eigenpairs only.
    pub fn truncated(&self) -> DMatrix<R> {
        self.rebuild(|t| self.kept[t])
    }
    fn rebuild(&self, keep: impl Fn(usize) -> bool) -> DMatrix<R> {
        let n = self.values.len();
        let scaled = DMatrix::from_fn(n, n, |i, t| {
            if keep(t) {
                self.vectors[(i, t)] * self.values[t]
            } else {
                R::ZERO
            }
        });
        &scaled * self.vectors.transpose()
    }
}

/// The truncated double factorization of an active-space two-electron tensor.
pub struct DoubleFactorized<R: MolecularReal = f64> {
    /// Active spatial orbitals.
    pub n: usize,
    /// The bound on the change of any energy, Hartree.
    pub truncation: f64,
    pub leaves: Vec<Leaf<R>>,
    /// First-factorization vectors considered (Cholesky rank plus augmentation factors).
    pub candidates: usize,
    /// Eigenpairs before the truncation, `n * candidates`.
    pub eigenpairs: usize,
    /// Eigenpairs kept.
    pub kept: usize,
    /// `2 sum_l (S_l^2 - R_l^2)` Hartree, with `S_l` the sum of a leaf's `|lambda_t|` and `R_l`
    /// that of its kept ones: a bound on the operator norm of the change of the two-body
    /// Hamiltonian, hence on the change of any energy. At most the truncation, plus the roundoff
    /// below [`WEIGHT_FLOOR`].
    pub error_bound: R,
    /// The eigenpairs kept of each first-factorization leaf, in the order the leaves are
    /// visited (the Cholesky vectors, then the augmentation factors) and zeros included: a leaf
    /// left with no eigenpair is absent from `leaves` and present here. It is the plan
    /// [`Self::from_eri`] replays.
    pub kept_counts: Vec<usize>,
    /// How many of the last leaves in `kept_counts` are augmentation factors (kept whole), the
    /// rest being Cholesky vectors.
    pub augmentation: usize,
    /// Whether a Cholesky leaf drops an eigenpair that carries weight (`lambda^2` above
    /// [`WEIGHT_FLOOR`]): the model then differs from the dense one by more than roundoff, however
    /// it came to be (a truncation above zero, or a replayed kept set cut at a truncation of
    /// zero). The analytic force asks this, not the requested truncation.
    pub cut: bool,
    /// The smallest kept/dropped gap of the Cholesky leaves; `None` while no leaf drops a pair
    /// that carries weight ([`Self::cut`] is false).
    pub truncation_gap: Option<CutGap<R>>,
    /// The crossing distance of the last analytic force on this model, written by the force
    /// ([`Self::crossing`]).
    crossing: Arc<Mutex<Option<Crossing>>>,
    /// The momentum rule of the orbitals when they are Bloch orbitals ([`Self::pairings`]).
    blocks: Option<MomentumBlocks>,
    _memory: Reservation,
}

impl<R: MolecularReal> DoubleFactorized<R> {
    /// The representation of `eri` in the active orbitals `orbitals` (`m x n`, columns over the
    /// orthonormal basis), truncated at `truncation` Hartree. Refuses complex orbitals and a
    /// packed (non-factorized) tensor by name rather than densifying it.
    ///
    /// `replay` is the kept counts of another model ([`Self::kept_counts`]), for a finite
    /// difference of the truncated energy: each leaf keeps its `replay[l]` largest eigenvalues in
    /// magnitude, whatever `truncation` would drop at this geometry, as the Coulomb pivots of
    /// `MolecularIntegrals::at_geometry_with_fixed_pivots` are replayed. The energy is smooth along the replay until a kept and a dropped eigenvalue of
    /// one leaf cross. A count list that does not match the leaves raises by name.
    pub fn from_eri(
        ctx: &Context,
        eri: &Eri<R>,
        orbitals: &DMatrix<Complex<R>>,
        truncation: f64,
        replay: Option<&[usize]>,
    ) -> Result<Self> {
        Self::build(ctx, eri, orbitals, truncation, replay, None)
    }

    /// The representation in the scalar `S`: every number rounded once, the kept sets and the
    /// momentum rule unchanged.
    pub fn converted<S: MolecularReal>(&self, ctx: &Context) -> Result<DoubleFactorized<S>> {
        let to = |v: R| S::constant(v.widen());
        let leaves: Vec<Leaf<S>> = self
            .leaves
            .iter()
            .map(|leaf| Leaf {
                sign: to(leaf.sign),
                values: leaf.values.iter().map(|&v| to(v)).collect(),
                vectors: leaf.vectors.map(to),
            })
            .collect();
        let stored = leaves
            .iter()
            .map(|l| l.values.len() * (self.n + 1))
            .sum::<usize>();
        Ok(DoubleFactorized {
            n: self.n,
            truncation: self.truncation,
            leaves,
            candidates: self.candidates,
            eigenpairs: self.eigenpairs,
            kept: self.kept,
            error_bound: to(self.error_bound),
            kept_counts: self.kept_counts.clone(),
            augmentation: self.augmentation,
            cut: self.cut,
            truncation_gap: self.truncation_gap.map(|g| CutGap {
                leaf: g.leaf,
                relative: to(g.relative),
            }),
            crossing: Arc::new(Mutex::new(self.crossing())),
            blocks: self.blocks.clone(),
            _memory: ctx.reserve(product(&[stored.max(1), std::mem::size_of::<S>()])?)?,
        })
    }

    /// The momentum rule of the model's orbitals, when they are Bloch orbitals.
    pub fn blocks(&self) -> Option<&MomentumBlocks> {
        self.blocks.as_ref()
    }

    fn build(
        ctx: &Context,
        eri: &Eri<R>,
        orbitals: &DMatrix<Complex<R>>,
        truncation: f64,
        replay: Option<&[usize]>,
        blocks: Option<MomentumBlocks>,
    ) -> Result<Self> {
        if !truncation.is_finite() || truncation < 0. {
            return Err(invalid(
                "the double-factorized truncation must be a finite, nonnegative energy",
            ));
        }
        let (m, n) = orbitals.shape();
        if m != eri.m() || n == 0 {
            return Err(invalid(
                "the active orbitals do not match the two-electron factors",
            ));
        }
        let scale = orbitals
            .iter()
            .fold(R::ONE, |a: R, v| a.larger(v.re.hyp(v.im)));
        if orbitals
            .iter()
            .any(|v| v.im.mag() > R::IMAGINARY_TOLERANCE * scale)
        {
            return Err(Error::Unsupported(
                "the double-factorized two-body representation needs real active orbitals; \
                 these are complex: use representation 'dense'"
                    .into(),
            ));
        }
        let c = orbitals.map(|v| v.re);
        // Every rotated leaf's eigen decomposition, then one global truncation over all of them.
        let decomposed = decompose(eri, &c)?;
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
        let word = std::mem::size_of::<R>();
        let _work = ctx.reserve(product(&[candidates.max(1), n, n + 1, word])?)?;
        let mut order: Vec<(R, usize, usize)> = decomposed
            .iter()
            .enumerate()
            .flat_map(|(l, (_, values, _, _))| {
                values.iter().enumerate().map(move |(t, v)| (*v * *v, l, t))
            })
            .collect();
        order.sort_by(|a, b| a.0.total_order(b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        // The bound 2 sum_l (S_l^2 - R_l^2), S_l = sum_t |lambda_t| and R_l over the kept ones:
        // dropping `t` from leaf `l` raises it by 2 |lambda_t| (2 R_l - |lambda_t|).
        let mut retained: Vec<R> = decomposed
            .iter()
            .map(|(_, values, _, _)| values.iter().map(|v| v.mag()).sum())
            .collect();
        let mut dropped = vec![vec![false; n]; candidates];
        let mut bound = R::ZERO;
        let (two, request) = (R::constant(2.), R::constant(truncation));
        // A leaf drops a prefix of its ascending order (the cost of a drop grows with its size at
        // a fixed retained sum), so a replay drops the first `n - kept` of each
        // ([`dropped_prefix`]).
        let replayed: Option<Vec<Vec<bool>>> = replay.map(|kept| {
            decomposed
                .iter()
                .zip(kept)
                .map(|((_, values, _, _), &keep)| dropped_prefix(values, keep))
                .collect()
        });
        for &(w, l, t) in &order {
            let size = w.root();
            let cost = two * size * (two * retained[l] - size);
            let drop = match &replayed {
                Some(mask) => mask[l][t],
                None => {
                    w <= R::FACTOR_WEIGHT_FLOOR || (!decomposed[l].3 && bound + cost <= request)
                }
            };
            if drop {
                bound += cost;
                retained[l] -= size;
                dropped[l][t] = true;
            }
        }
        let augmentation = decomposed.iter().filter(|d| d.3).count();
        let cut = decomposed
            .iter()
            .zip(&dropped)
            .any(|((_, values, _, whole), d)| {
                !whole
                    && values
                        .iter()
                        .zip(d)
                        .any(|(v, &dropped)| dropped && *v * *v > R::FACTOR_WEIGHT_FLOOR)
            });
        let kept_counts: Vec<usize> = dropped
            .iter()
            .map(|d| d.iter().filter(|&&dropped| !dropped).count())
            .collect();
        let truncation_gap = if cut {
            decomposed
                .iter()
                .zip(&dropped)
                .enumerate()
                .filter(|(_, ((_, _, _, whole), _))| !whole)
                .filter_map(|(leaf, ((_, values, _, _), d))| {
                    let kept: Vec<bool> = d.iter().map(|&dropped| !dropped).collect();
                    straddling_gap(values, &kept).map(|(_, _, relative)| CutGap { leaf, relative })
                })
                .min_by(|a, b| a.relative.total_order(b.relative))
        } else {
            None
        };
        let mut leaves = Vec::new();
        let mut kept = 0usize;
        for (l, (sign, values, vectors, _)) in decomposed.into_iter().enumerate() {
            let keep: Vec<usize> = (0..n).filter(|&t| !dropped[l][t]).collect();
            kept += keep.len();
            if !keep.is_empty() {
                leaves.push(Leaf {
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
            kept_counts,
            augmentation,
            cut,
            truncation_gap,
            crossing: Arc::new(Mutex::new(None)),
            blocks,
            _memory: memory,
        })
    }

    /// The crossing distance measured by the last analytic force on this model; `None` before
    /// one (the energy needs no geometry derivative, so none is taken for it) and for a model
    /// that cuts nothing.
    pub fn crossing(&self) -> Option<Crossing> {
        *self.crossing.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The slot a force writes its [`Crossing`] to.
    pub(crate) fn crossing_slot(&self) -> Arc<Mutex<Option<Crossing>>> {
        Arc::clone(&self.crossing)
    }

    /// Every first-factorization leaf of `eri` in the active orbitals `orbitals` (`m x n`, real
    /// columns over the orthonormal basis), decomposed as [`Self::from_eri`] decomposed it, with
    /// the eigenpairs this model keeps marked: the analytic derivative of the truncated operator
    /// needs the dropped eigenpairs of each leaf as well as the kept ones. The leaves are in the
    /// order of [`Self::kept_counts`]; the mask is the replay's ([`dropped_prefix`] of each leaf),
    /// which equals the model's own because a leaf drops a prefix of its ascending order. The
    /// kept eigenpairs are checked against the model's stored leaves, so orbitals or integrals the
    /// model was not built on are refused rather than differentiated.
    pub fn split_leaves(&self, eri: &Eri<R>, orbitals: &DMatrix<R>) -> Result<Vec<LeafSplit<R>>> {
        let n = self.n;
        if orbitals.ncols() != n || orbitals.nrows() != eri.m() {
            return Err(invalid(
                "the active orbitals do not match the double-factorized model",
            ));
        }
        let decomposed = decompose(eri, orbitals)?;
        if decomposed.len() != self.kept_counts.len() {
            return Err(invalid(
                "the integrals do not have the leaves of the double-factorized model",
            ));
        }
        let mut stored = self.leaves.iter();
        let mut out = Vec::with_capacity(decomposed.len());
        let mut worst = R::ZERO;
        for ((sign, values, vectors, augmentation), &keep) in
            decomposed.into_iter().zip(&self.kept_counts)
        {
            let dropped = dropped_prefix(&values, keep);
            let split = LeafSplit {
                sign,
                augmentation,
                values,
                vectors,
                kept: dropped.iter().map(|d| !d).collect(),
            };
            if keep > 0 {
                let leaf = stored.next().ok_or_else(|| {
                    invalid("the double-factorized model has fewer leaves than its counts")
                })?;
                worst = (split.truncated() - leaf.matrix())
                    .iter()
                    .fold(worst, |a, v| a.larger(v.mag()));
            }
            out.push(split);
        }
        if worst > R::LEAF_MATCH_TOLERANCE {
            return Err(invalid(format!(
                "the leaves of the active orbitals differ from the double-factorized model's by \
                 {worst:.2e}: the force needs the orbitals and integrals the model was built on"
            )));
        }
        Ok(out)
    }

    /// The kept set, to replay at another geometry.
    pub fn replay(&self) -> Replay {
        Replay {
            truncation: self.truncation,
            kept: self.kept_counts.clone(),
        }
    }

    /// The numbers the representation stores: each kept eigenvalue and its eigenvector.
    pub fn stored_numbers(&self) -> usize {
        self.kept * (self.n + 1)
    }
}

impl<R: MolecularReal> DoubleFactorized<R> {
    /// [`Self::from_eri`] over Bloch orbitals whose momenta `blocks` gives (one mesh point per
    /// column of `orbitals`): the leaves are the same, and the operator pairs them only where the
    /// momentum rule allows ([`Self::pairings`]). The orbitals must still be real (a mesh of
    /// extent two or less); a complex Bloch orbital is refused by name, as without the rule.
    pub fn from_eri_in_blocks(
        ctx: &Context,
        eri: &Eri<R>,
        orbitals: &DMatrix<Complex<R>>,
        truncation: f64,
        blocks: &MomentumBlocks,
    ) -> Result<Self> {
        if blocks.orbitals() != orbitals.ncols() {
            return Err(invalid(
                "the momentum rule does not describe the active orbitals",
            ));
        }
        Self::build(ctx, eri, orbitals, truncation, None, Some(blocks.clone()))
    }

    /// The Hermitian parts the two-body operator pairs with themselves: each kept leaf, or, over
    /// Bloch orbitals, its parts by momentum transfer ([`momentum_pairings`]). The one way the
    /// leaves are read for the operator and for the momentum characters of the tensor they
    /// represent.
    pub fn pairings(&self) -> impl Iterator<Item = Pairing<R>> + '_ {
        self.leaves.iter().flat_map(move |leaf| {
            momentum_pairings(
                self.blocks.as_ref(),
                leaf.sign,
                leaf.matrix().map(|v| Complex::new(v, R::ZERO)),
            )
        })
    }

    /// The qubit operator `constant + sum h_pq E_pq + (1/2) sum_l s_l (O_l^2 - Q_l)` in
    /// `encoding` (spin-block modes `p + sigma n`), with the dense route's decomposition: the
    /// one-body terms, then the two-body terms.
    pub fn operator(
        &self,
        ctx: &Context,
        encoding: &Encoding,
        one: &[Complex<R>],
        constant: R,
    ) -> Result<Operator<R>> {
        let n = self.n;
        if one.len() != n * n || encoding.modes != 2 * n {
            return Err(invalid(
                "the double-factorized operator dimensions disagree",
            ));
        }
        // The mapped excitation E^sigma_pr for every pair, once.
        let _excitations = ctx.reserve(product(&[2 * n, 2 * n, 4 * 32])?)?;
        let mut excitations: Vec<Vec<Term<R>>> = Vec::with_capacity(2 * n * n);
        for spin in 0..2 {
            for p in 0..n {
                for r in 0..n {
                    let mapped = encoding
                        .monomial::<R>(ctx, &[(p + spin * n, true), (r + spin * n, false)])?;
                    excitations.push(mapped.terms.clone());
                }
            }
        }
        let excitation = |spin: usize, p: usize, r: usize| &excitations[(spin * n + p) * n + r];
        let one_body = |matrix: &dyn Fn(usize, usize) -> Complex<R>, floor: R| -> Vec<Term<R>> {
            let mut out = Vec::new();
            for spin in 0..2 {
                for p in 0..n {
                    for r in 0..n {
                        let h = matrix(p, r);
                        if h.re.hyp(h.im) > floor {
                            out.extend(excitation(spin, p, r).iter().map(|t| Term {
                                coefficient: t.coefficient * h,
                                ..*t
                            }));
                        }
                    }
                }
            }
            out
        };
        let first = one_body(
            &|p, r| one[p * n + r],
            raised_tolerance::<R>(ONE_BODY_FLOOR, 16),
        );
        // The two-body accumulator: one entry per Pauli string, bounded by the dense route's
        // count of distinct spin-orbital quartets.
        let _accumulator = ctx.reserve(product(&[2 * n, 2 * n, 2 * n, 2 * n, 16])?)?;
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

/// The mapped one-body operator of a matrix: `sum_pr matrix(p, r) E_pr` over the entries above
/// the floor, as Pauli terms.
pub(super) type OneBody<'a, R> =
    &'a (dyn Fn(&dyn Fn(usize, usize) -> Complex<R>, R) -> Vec<Term<R>> + Sync);

/// A fast hasher of the `(x, z)` Pauli-string keys: the accumulation below makes hundreds of
/// millions of updates, and the default hasher costs several times the update. A key's sum does
/// not depend on the hash (each key is summed in the order the updates arrive), only the map's
/// iteration order does, and the operator that is built from the sums merges them by string.
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);

impl std::hash::Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        (self.0 ^ (self.0 >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(23) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

type KeyMap<V> = HashMap<(u64, u64), V, std::hash::BuildHasherDefault<KeyHasher>>;

/// The shard of a Pauli string: the strings are split by this, each shard summed by one worker.
fn shard_of(x: u64, z: u64, shards: usize) -> usize {
    let mixed = (x.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ z.wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    ((mixed >> 32) % shards as u64) as usize
}

/// The leaves of one chunk, prepared: the strings of `O_l`, the factor `half = sign / 2`, and the
/// strings of `Q_l`.
struct Prepared<R: MolecularReal> {
    strings: Vec<Term<R>>,
    half: R,
    twice: R,
    correction: Vec<Term<R>>,
}

/// Leaves prepared (and then accumulated) together: a few thousand strings each.
const LEAF_CHUNK: usize = 64;

/// The two-body Pauli terms `(1/2) sum_l s_l (O_l^2 - Q_l)` of the leaves `(s_l, L_l)` (Hermitian
/// matrices over the modes `one_body` maps): `O_l` is the mapped one-body operator of the leaf and
/// `Q_l` that of its square. One entry per Pauli string `(x, z)`; the spin-free route passes real
/// leaves over its spatial orbitals (one-body operator summed over both spins), the spinor route
/// complex ones over its spinors.
///
/// The leaves are prepared in parallel and then summed by shards of the Pauli strings: every
/// worker runs through all the leaves of the chunk in their order and updates only the strings of
/// its shard, so each string's coefficient is the same floating-point sum, in the same order, as
/// the sequential accumulation, whatever the number of workers.
pub(super) fn accumulate_leaves<R: MolecularReal>(
    mut leaves: impl Iterator<Item = (R, DMatrix<Complex<R>>)>,
    one_body: OneBody<R>,
) -> Vec<((u64, u64), Complex<R>)> {
    let cancelled = raised_tolerance::<R>(1e-14, 16);
    let shards = rayon::current_num_threads().max(1);
    let mut sums: Vec<KeyMap<Complex<R>>> = (0..shards).map(|_| KeyMap::default()).collect();
    loop {
        let chunk: Vec<(R, DMatrix<Complex<R>>)> = leaves.by_ref().take(LEAF_CHUNK).collect();
        if chunk.is_empty() {
            break;
        }
        let prepared: Vec<Prepared<R>> = chunk
            .into_par_iter()
            .map(|(sign, l)| {
                let square = &l * &l;
                let mut strings: KeyMap<Complex<R>> = KeyMap::default();
                for t in one_body(&|p, r| l[(p, r)], R::ZERO) {
                    *strings.entry((t.x, t.z)).or_default() += t.coefficient;
                }
                let mut strings: Vec<Term<R>> = strings
                    .into_iter()
                    .filter(|(_, c)| c.re.hyp(c.im) > cancelled)
                    .map(|((x, z), coefficient)| Term { x, z, coefficient })
                    .collect();
                strings.sort_unstable_by_key(|t| (t.x, t.z));
                let half = R::constant(0.5) * sign;
                Prepared {
                    strings,
                    half,
                    twice: R::constant(2.) * half,
                    correction: one_body(&|p, s| square[(p, s)], R::ZERO),
                }
            })
            .collect();
        sums.par_iter_mut().enumerate().for_each(|(shard, two)| {
            for leaf in &prepared {
                let (half, twice) = (leaf.half, leaf.twice);
                let owns_identity = shard_of(0, 0, shards) == shard;
                // O^2 = sum_i c_i^2 + sum_{i<j} c_i c_j {S_i, S_j}; anticommuting pairs cancel.
                for (i, a) in leaf.strings.iter().enumerate() {
                    if owns_identity {
                        *two.entry((0, 0)).or_default() += a.coefficient * half * a.coefficient;
                    }
                    for b in &leaf.strings[i + 1..] {
                        if ((a.x & b.z).count_ones() + (a.z & b.x).count_ones()) % 2 == 1 {
                            continue;
                        }
                        let (x, z) = (a.x ^ b.x, a.z ^ b.z);
                        if shard_of(x, z, shards) != shard {
                            continue;
                        }
                        let exponent = (a.x & a.z).count_ones() as i32
                            + (b.x & b.z).count_ones() as i32
                            - (x & z).count_ones() as i32
                            + 2 * (a.z & b.x).count_ones() as i32;
                        *two.entry((x, z)).or_default() +=
                            a.coefficient * twice * b.coefficient * phase(exponent);
                    }
                }
                for t in &leaf.correction {
                    if shard_of(t.x, t.z, shards) == shard {
                        *two.entry((t.x, t.z)).or_default() -= t.coefficient * half;
                    }
                }
            }
        });
    }
    sums.into_iter().flatten().collect()
}

/// Every rotated leaf's eigen decomposition `(sign, values, vectors, augmentation)` (`n^2 + n`
/// numbers per leaf, the size of the rotated factors). The verified solver: the tridiagonal QR
/// iteration alone can stop at a wrong decomposition of a clustered spectrum (a PAW leaf of H2O
/// was off by 1e-4).
fn decompose<R: MolecularReal>(
    eri: &Eri<R>,
    c: &DMatrix<R>,
) -> Result<Vec<(R, Vec<R>, DMatrix<R>, bool)>> {
    let mut decomposed = Vec::new();
    let mut failure = None;
    visit(eri, c, &mut |rotated, sign, correction| {
        if failure.is_some() {
            return;
        }
        match real_eigen((&rotated + rotated.transpose()) * R::constant(0.5)) {
            Ok((values, vectors)) => decomposed.push((sign, values, vectors, correction)),
            Err(e) => failure = Some(e),
        }
    })?;
    match failure {
        Some(e) => Err(e),
        None => Ok(decomposed),
    }
}

/// The eigenpairs of a leaf with eigenvalues `values` that a kept count `keep` drops: the
/// `values.len() - keep` smallest in magnitude, ties by index (the order `from_eri` drops in).
pub(crate) fn dropped_prefix<R: MolecularReal>(values: &[R], keep: usize) -> Vec<bool> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        (values[a] * values[a])
            .total_order(values[b] * values[b])
            .then(a.cmp(&b))
    });
    let mut dropped = vec![false; n];
    for &t in order.iter().take(n.saturating_sub(keep)) {
        dropped[t] = true;
    }
    dropped
}

fn phase<R: MolecularReal>(n: i32) -> Complex<R> {
    match n.rem_euclid(4) {
        0 => Complex::new(R::ONE, R::ZERO),
        1 => Complex::new(R::ZERO, R::ONE),
        2 => Complex::new(-R::ONE, R::ZERO),
        _ => Complex::new(R::ZERO, -R::ONE),
    }
}

/// Every first-factorization leaf of `eri` rotated into `c` (`m x n`), with its sign and whether it
/// is an augmentation factor (the last ones) rather than a Cholesky vector.
fn visit<R: MolecularReal>(
    eri: &Eri<R>,
    c: &DMatrix<R>,
    push: &mut dyn FnMut(DMatrix<R>, R, bool),
) -> Result<()> {
    match eri {
        Eri::Cholesky { .. } | Eri::Translated { .. } => {
            for column in 0..eri.factor_count().unwrap_or(0) {
                push(c.transpose() * eri.factor(column) * c, R::ONE, false);
            }
            Ok(())
        }
        Eri::Augmented {
            base, correction, ..
        } => {
            visit(base, c, push)?;
            // The augmentation's tables are float64 data of the setup: the leaf block of the
            // (small) rotation is formed on its widened copy and rounded once, as the
            // augmentation's Coulomb and exchange sums of the SCF are.
            let wide = c.map(|v| v.report());
            for (weight, factor) in correction.iter() {
                if weight != 0. {
                    let block = factor.block(&wide, &wide) * weight.abs().sqrt();
                    push(block.map(R::constant), R::constant(weight.signum()), true);
                }
            }
            Ok(())
        }
        Eri::Signed {
            positive, negative, ..
        } => {
            visit(positive, c, push)?;
            for factor in negative {
                push(c.transpose() * factor * c, -R::ONE, false);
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
