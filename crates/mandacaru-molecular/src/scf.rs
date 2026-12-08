//! RHF, UHF and complex spinor GHF with bounded Pulay DIIS and level shifting.
use super::periodic::momentum::BlochBasis;
use super::real::MolecularReal;
use super::{
    invalid,
    transform::{self, Model},
    MolecularIntegrals,
};
use mandacaru_math::gemm::real_product;
use mandacaru_math::linalg::{eigen, real_eigen};
use mandacaru_math::storage::Sample;
use mandacaru_math::C64;
use mandacaru_math::{product, Reservation, Result};
use mandacaru_models::spin::SpinRep;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use std::sync::{Arc, Mutex};

/// A complex matrix of the calculation's scalar.
type Matrix<R = f64> = DMatrix<Complex<R>>;
/// `m` as float64 numbers: the PAW pair factors an augmented Coulomb operator carries are float64
/// tables (an outside interface), so a calculation in another scalar crosses to them here.
fn widened<R: MolecularReal>(m: &DMatrix<R>) -> DMatrix<f64> {
    m.map(Sample::widen)
}
/// [`widened`] of a complex matrix.
fn widened_complex<R: MolecularReal>(m: &Matrix<R>) -> Matrix<f64> {
    m.map(|v| C64::new(v.re.widen(), v.im.widen()))
}
/// The inverse of [`widened`], from the float64 factors back to the calculation's scalar.
fn narrowed<R: MolecularReal>(m: &DMatrix<f64>) -> DMatrix<R> {
    m.map(R::narrow)
}
/// The inverse of [`widened_complex`].
fn narrowed_complex<R: MolecularReal>(m: &Matrix<f64>) -> Matrix<R> {
    m.map(|v| Complex::new(R::narrow(v.re), R::narrow(v.im)))
}
/// The refusal of a mean-field request: an unknown method name or invalid controls.
const INVALID_SCF: &str = "invalid SCF method, occupation, iteration budget or tolerance";
#[derive(Clone, Debug)]
pub struct ScfOptions {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub diis: bool,
    pub guesses: usize,
    /// Project the density onto the molecule's point group at every iteration (`symmetrize`; see
    /// [`symmetrize`]). Off by default, so that every number of an unprojected run is unchanged;
    /// a route that does not project (a spinor or generalized state, a hybrid functional, a
    /// supercell, a PAW molecule) refuses it by name rather than ignoring it. The projected Fock
    /// matrix is diagonalized irrep by irrep ([`symmetrize::FockBlocking`]).
    pub symmetrize: bool,
}
impl Default for ScfOptions {
    fn default() -> Self {
        Self {
            max_iterations: 300,
            tolerance: 1e-9,
            diis: true,
            guesses: 3,
            symmetrize: false,
        }
    }
}
impl ScfOptions {
    /// An error naming `route` when `symmetrize` is set: the routes that never project call it,
    /// so the option is refused where it cannot be honored.
    pub(super) fn refuse_symmetrize(&self, route: &str) -> Result<()> {
        if self.symmetrize {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "SCF symmetrization (scf_options symmetrize=True) is refused: {route} does not \
                 project its density onto the point group"
            )));
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct Iteration<R = f64> {
    pub iteration: usize,
    pub energy: R,
    pub delta: Option<R>,
    pub residual: R,
}
pub struct MeanField<R: MolecularReal = f64> {
    /// The spin representation; [`SpinRep::name`] is the method name (`"rhf"`, `"uhf"`,
    /// `"ghf"`) that Kohn-Sham states share with Hartree-Fock ones (`functional` tells them apart).
    pub method: SpinRep,
    pub electronic_energy: R,
    pub reference_energy: R,
    pub converged: bool,
    pub iterations: Vec<Iteration<R>>,
    pub particles: [usize; 2],
    pub energies: Vec<Vec<R>>,
    pub coefficients: Vec<Matrix<R>>,
    pub densities: Vec<Matrix<R>>,
    /// Occupations (0 to 1 per spin orbital) of each channel's orbitals, in the order of
    /// `energies`: aufbau for Hartree-Fock, Fermi-Dirac for Kohn-Sham
    /// ([`super::occupation::fermi_dirac`]), which is exactly 0 or 1 on a gapped molecule.
    pub occupations: Vec<Vec<R>>,
    /// Kohn-Sham: `-width S` of the occupations, in Hartree (0 when they are integer). The
    /// Mermin free energy, whose derivative the analytic forces are, is
    /// `electronic_energy + entropy_energy`.
    pub entropy_energy: R,
    /// Kohn-Sham: the Fermi-Dirac width of the occupations, in Hartree.
    pub smearing_width: Option<R>,
    /// Hartree by which an occupied level lies above an empty one when the Kohn-Sham state
    /// is not aufbau (a near-degenerate frontier off a symmetry axis); `None` when it is.
    pub aufbau_inversion: Option<R>,
    pub natural_occupations: Vec<R>,
    pub model_orbitals: Matrix<R>,
    /// Why the degenerate clusters of `model_orbitals` could not be put into a deterministic
    /// frame ([`super::frame`]); a model or active space built on them refuses.
    pub(super) frame_error: Option<String>,
    model: Mutex<Option<Arc<Model>>>,
    pub kramers_pairing: R,
    pub functional: Option<String>,
    pub hartree_energy: R,
    pub xc_energy: R,
    pub hubbard_energy: Option<R>,
    pub hubbard: Option<Vec<crate::hubbard::MolecularHubbardReport>>,
    /// The point group the density was projected onto (`ScfOptions::symmetrize`); `None` when the
    /// SCF did not project. The one record of the group, which the run log reports.
    pub projection: Option<ProjectionGroup>,
    pub(crate) periodic_reference: Option<Arc<super::periodic::paw::PeriodicReference>>,
    _memory: Reservation,
}
pub(super) fn density<R: MolecularReal>(c: &Matrix<R>, n: usize) -> Matrix<R> {
    let occupied = c.columns(0, n);
    occupied * occupied.adjoint()
}
pub(super) fn hermitian<R: MolecularReal>(m: Matrix<R>) -> Matrix<R> {
    (&m + m.adjoint()) * Complex::new(R::constant(0.5), R::ZERO)
}
pub(super) fn energy<R: MolecularReal>(
    d: &[Matrix<R>],
    f: &[Matrix<R>],
    h: &Matrix<R>,
    method: SpinRep,
) -> R {
    let multiplier = if method == SpinRep::Restricted {
        R::constant(1.)
    } else {
        R::constant(0.5)
    };
    d.iter()
        .zip(f)
        .map(|(d, f)| {
            d.iter()
                .enumerate()
                .map(|(k, d)| {
                    let i = k % h.nrows();
                    let j = k / h.nrows();
                    (*d * (h[(j, i)] + f[(j, i)])).re
                })
                .sum::<R>()
        })
        .sum::<R>()
        * multiplier
}
pub(super) fn jk<R: MolecularReal>(
    eri: &super::integrals::Eri<R>,
    m: usize,
    d: &Matrix<R>,
) -> (Matrix<R>, Matrix<R>) {
    // Collinear real densities stay in real arithmetic. No imaginary part
    // is discarded: genuinely complex and spinor densities use the complex
    // path below. Pair factors are intrinsically real in this engine.
    if d.iter().all(|v| v.im == R::ZERO) {
        let (j, k) = real_jk(eri, m, &d.map(|v| v.re));
        return (
            j.map(|v| Complex::new(v, R::ZERO)),
            k.map(|v| Complex::new(v, R::ZERO)),
        );
    }
    if let super::integrals::Eri::Augmented {
        base, correction, ..
    } = eri
    {
        let (j, k) = jk(base, m, d);
        let (mut j, mut k) = (widened_complex(&j), widened_complex(&k));
        let wide = widened_complex(d);
        for (weight, factor) in correction.iter() {
            let charge = factor.trace_with(&wide);
            factor.add_scaled(&mut j, charge * weight);
            factor.add_conjugate(&wide, &mut k, C64::new(weight, 0.));
        }
        return (narrowed_complex(&j), narrowed_complex(&k));
    }
    let mut j = Matrix::<R>::zeros(m, m);
    let mut k = Matrix::<R>::zeros(m, m);
    if let Some(rank) = eri.factor_count() {
        for column in 0..rank {
            let b = eri.factor(column).map(|v| Complex::new(v, R::ZERO));
            let weight = (0..m)
                .flat_map(|p| (0..m).map(move |q| (p, q)))
                .map(|(p, q)| d[(p, q)] * b[(q, p)])
                .sum::<Complex<R>>();
            j += &b * weight;
            k += &b * d * &b;
        }
        return (j, k);
    }
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    j[(p, q)] += d[(s, r)] * eri.value(p, r, q, s);
                    k[(p, q)] += d[(s, r)] * eri.value(p, r, s, q);
                }
            }
        }
    }
    (j, k)
}
pub(super) fn real_jk<R: MolecularReal>(
    eri: &super::integrals::Eri<R>,
    m: usize,
    d: &DMatrix<R>,
) -> (DMatrix<R>, DMatrix<R>) {
    use super::integrals::Eri;
    if let Eri::Augmented {
        base, correction, ..
    } = eri
    {
        let (mut j, mut k) = real_jk(base, m, d);
        add_correction(&mut j, &mut k, d, correction);
        return (j, k);
    }
    let mut j = DMatrix::<R>::zeros(m, m);
    let mut k = DMatrix::<R>::zeros(m, m);
    if let Some(rank) = eri.factor_count() {
        add_columns(&mut j, &mut k, 0..rank, d, &|column| Ok(eri.factor(column)))
            .expect("the vectors of a factored base are all present");
        return (j, k);
    }
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    j[(p, q)] += d[(s, r)] * eri.value(p, r, q, s);
                    k[(p, q)] += d[(s, r)] * eri.value(p, r, s, q);
                }
            }
        }
    }
    (j, k)
}
/// The contribution of one Cholesky vector `b` (the symmetric matrix `L_pq` of one pivot) to the
/// Coulomb and exchange matrices of the real density `d`: `J += b <b, d>`, `K += b d b`. A
/// factored base adds its vectors one after another in pivot order ([`add_columns`]), so the bits
/// of `J` and `K` are those of this left fold.
///
/// The terms one Cholesky vector `b` adds to `J` and `K`: `b <b, d>` and `b d b`. They depend on
/// `b` and `d` alone, which is what lets [`add_columns`] form many at once and add them in order.
fn column_terms<R: MolecularReal>(b: &DMatrix<R>, d: &DMatrix<R>) -> (DMatrix<R>, DMatrix<R>) {
    let m = b.nrows();
    let charge = (0..m)
        .flat_map(|p| (0..m).map(move |q| (p, q)))
        .map(|(p, q)| d[(p, q)] * b[(q, p)])
        .sum::<R>();
    (b * charge, real_product(&real_product(b, d), b))
}
/// The bytes of the terms [`add_columns`] holds at a time, which bound its window.
const TERM_WINDOW_BYTES: usize = 64 << 20;
/// Adds the vectors `columns` (`factor` gives each as its `m x m` matrix) to `J` and `K`, one
/// after another in column order: a left fold, so that its bits are those of adding the vectors
/// one by one, whatever happens in between, and a group of ranks continues the fold of the rank
/// before it. The terms of a window of consecutive vectors are formed on the calling thread's
/// workers (each is one serial computation on its own vector) and added in order afterwards.
pub(crate) fn add_columns<R: MolecularReal>(
    j: &mut DMatrix<R>,
    k: &mut DMatrix<R>,
    columns: std::ops::Range<usize>,
    d: &DMatrix<R>,
    factor: &(dyn Fn(usize) -> Result<DMatrix<R>> + Sync),
) -> Result<()> {
    let m = d.nrows();
    let workers = mandacaru_kernels::runtime::parallelism();
    let per_column = 2 * std::mem::size_of::<R>() * m * m;
    let window = (workers * 4)
        .min((TERM_WINDOW_BYTES / per_column.max(1)).max(1))
        .max(1);
    let mut start = columns.start;
    while start < columns.end {
        let end = (start + window).min(columns.end);
        let terms = mandacaru_kernels::runtime::run_tasks((start..end).map(|column| {
            move || -> Result<(DMatrix<R>, DMatrix<R>)> { Ok(column_terms(&factor(column)?, d)) }
        }));
        for term in terms {
            let (jb, kb) = term?;
            *j += jb;
            *k += kb;
        }
        start = end;
    }
    Ok(())
}
/// The augmentation of a factored base (the one-center pair terms) added to `J` and `K`.
pub(crate) fn add_correction<R: MolecularReal>(
    j: &mut DMatrix<R>,
    k: &mut DMatrix<R>,
    d: &DMatrix<R>,
    correction: &mandacaru_paw::pair_leaves::PairCorrection,
) {
    let (mut wide_j, mut wide_k, wide_d) = (widened(j), widened(k), widened(d));
    for (weight, factor) in correction.iter() {
        let charge = factor.trace_with(&wide_d);
        factor.add_scaled(&mut wide_j, charge * weight);
        factor.add_conjugate(&wide_d, &mut wide_k, weight);
    }
    *j = narrowed(&wide_j);
    *k = narrowed(&wide_k);
}
/// The two-electron operator a Fock matrix is built from: the Coulomb and exchange matrices of
/// a density. The whole factors of one process ([`Eri`](super::integrals::Eri)) and one rank's
/// share of a distributed factorization (`SharedCholesky`) both are one, so the
/// SCF, its stability analysis and its second-order steps run the same statements on either.
pub(crate) trait TwoBody<R: MolecularReal = f64> {
    fn m(&self) -> usize;
    fn jk(&self, d: &Matrix<R>) -> Result<(Matrix<R>, Matrix<R>)>;
}
impl<R: MolecularReal> TwoBody<R> for super::integrals::Eri<R> {
    fn m(&self) -> usize {
        super::integrals::Eri::m(self)
    }
    fn jk(&self, d: &Matrix<R>) -> Result<(Matrix<R>, Matrix<R>)> {
        Ok(jk(self, TwoBody::m(self), d))
    }
}
/// The molecule and the two-electron operator one SCF builds its Fock matrices from: the whole
/// factors of the molecule's integrals ([`FockSource::whole`]) or one rank's share of a
/// distributed factorization.
pub(super) struct FockSource<'a, R: MolecularReal = f64> {
    pub(super) integrals: &'a MolecularIntegrals<R>,
    pub(super) two_body: Arc<dyn TwoBody<R> + 'a>,
    /// The checkpoint of the run, when it writes or resumes one.
    pub(super) session: Option<checkpoint::Session<'a, R>>,
}
impl<'a, R: MolecularReal> FockSource<'a, R> {
    /// The whole factors of `integrals`, built when this is first asked for.
    pub(super) fn whole(integrals: &'a MolecularIntegrals<R>) -> Result<Self> {
        Ok(Self {
            integrals,
            two_body: R::whole_eri(integrals)?,
            session: None,
        })
    }
}
pub(super) fn fock<R: MolecularReal>(
    eri: &dyn TwoBody<R>,
    h: &Matrix<R>,
    d: &[Matrix<R>],
    method: SpinRep,
) -> Result<Vec<Matrix<R>>> {
    let m = eri.m();
    if method == SpinRep::Restricted {
        let (j, k) = eri.jk(&d[0])?;
        return Ok(vec![hermitian(
            h + j * Complex::new(R::constant(2.), R::ZERO) - k,
        )]);
    }
    if method == SpinRep::Unrestricted {
        let (j, k_a) = eri.jk(&d[0])?;
        let (j_b, k_b) = eri.jk(&d[1])?;
        return Ok(vec![
            hermitian(h + &j + &j_b - k_a),
            hermitian(h + j + j_b - k_b),
        ]);
    }
    let d = &d[0];
    let total = d.view((0, 0), (m, m)).into_owned() + d.view((m, m), (m, m));
    let (j, _) = eri.jk(&total)?;
    let mut f = h.clone();
    for alpha in 0..2 {
        for beta in 0..2 {
            let (_, exchange) = eri.jk(&d.view((alpha * m, beta * m), (m, m)).into_owned())?;
            for p in 0..m {
                for q in 0..m {
                    f[(alpha * m + p, beta * m + q)] -= exchange[(p, q)];
                    if alpha == beta {
                        f[(alpha * m + p, beta * m + q)] += j[(p, q)];
                    }
                }
            }
        }
    }
    Ok(vec![hermitian(f)])
}
/// The relative size below which a mode of the normalized Pulay system is dropped from its
/// solution (see `Diis::weights`). The system is built from the Gram matrix of the errors, so
/// its entries are squares of error amplitudes and carry the rounding unit `2.2e-16` of that
/// square. A mode of relative size `t` is a direction in which the normalized errors differ by
/// about `sqrt(t)` in amplitude (`1e-6` at the cutoff), and its eigenvalue is known to
/// `2.2e-16` only, a relative `2.2e-16 / t` of itself: `2.2e-4` at the cutoff, so a kept
/// mode is known to better than a part in a thousand. The modes between the rounding floor
/// and the square root of the rounding unit (`1.5e-8`) are the secant information of a
/// slowly, nearly linearly converging window (errors that differ by `1e-4` to `1e-6` in
/// amplitude): a cutoff at the square root of the rounding unit drops them, and the solve
/// then takes the weights of least norm, close to the latest Fock, instead of the
/// extrapolation. The choice is by this argument and by the sweeps recorded in
/// `dev_plan/LOG/PARALLEL_LOG.md`, not a derived optimum: a dropped mode is a direction the
/// minimization gives up (the error rises by about `sqrt(t)` of its size where the mode was a
/// true minimizer).
pub(super) struct Diis<R: MolecularReal = f64> {
    focks: Vec<Vec<Matrix<R>>>,
    errors: Vec<Vec<Matrix<R>>>,
}
impl<R: MolecularReal> Diis<R> {
    pub(super) fn new() -> Self {
        Self {
            focks: vec![],
            errors: vec![],
        }
    }
    /// The Fock matrix of the next iteration: the Pulay combination of the stored Fock matrices
    /// of the window ([`Self::weights`]), or `f` itself, the latest one, when the window gives no
    /// weights that can be trusted.
    pub(super) fn extrapolate(&mut self, f: &[Matrix<R>], d: &[Matrix<R>]) -> Vec<Matrix<R>> {
        self.record(f, d);
        let Some(weights) = self.weights() else {
            return f.to_vec();
        };
        (0..f.len())
            .map(|spin| {
                self.focks
                    .iter()
                    .zip(&weights)
                    .map(|(f, w)| &f[spin] * Complex::new(*w, R::ZERO))
                    .fold(
                        Matrix::<R>::zeros(f[spin].nrows(), f[spin].ncols()),
                        |a, b| a + b,
                    )
            })
            .collect()
    }
    /// Store the Fock matrix `f` and its error, the commutator with the density `d`, as the
    /// newest of the window of 8.
    fn record(&mut self, f: &[Matrix<R>], d: &[Matrix<R>]) {
        let errors: Vec<_> = f.iter().zip(d).map(|(f, d)| f * d - d * f).collect();
        self.errors.push(errors);
        self.focks.push(f.to_vec());
        if self.focks.len() > 8 {
            self.focks.remove(0);
            self.errors.remove(0);
        }
    }
    /// The Gram matrix `B_ij = <e_i, e_j>` of the stored errors, over every channel.
    fn gram(&self) -> DMatrix<R> {
        let n = self.errors.len();
        DMatrix::from_fn(n, n, |i, j| {
            self.errors[i]
                .iter()
                .zip(&self.errors[j])
                .map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a.conj() * b).re).sum::<R>())
                .sum()
        })
    }
    /// The Pulay weights of the window, minimizing `|sum_i w_i e_i|` under `sum_i w_i = 1`, or
    /// `None` for no extrapolation (the caller takes the latest Fock). The window is not
    /// changed by the solve. Two guards, each of a different failure:
    ///
    /// 1. **Minimum norm** (this solve). The weights minimizing the error are not unique when a
    ///    direction `n` of the weights has `sum n_i = 0` and `sum n_i e_i` zero or small against
    ///    the errors (two stored errors equal or nearly equal, or more stored errors than the
    ///    error space has dimensions): along `n` the error does not change and the constraint
    ///    holds, but the Fock matrix `sum n_i F_i` does, and a solve that follows a large
    ///    component of `n` returns a *true* minimizer whose Fock is garbage, however accurately
    ///    it is computed. Among the minimizers the solve returns the one of least norm,
    ///    orthogonal to every such `n`: the system is normalized (`B~ = D^(-1/2) B D^(-1/2)`
    ///    with `D` the diagonal of the Gram matrix `B`, so that errors falling by ten orders
    ///    of magnitude, as a converging window's do, do not look like small modes), bordered
    ///    with the constraint, `K x = r`, and solved with the pseudo-inverse of the symmetric
    ///    matrix `K` that drops the modes with `|lambda| <= PULAY_TRUNCATION max |lambda|`. The
    ///    null modes of `K` are exactly these directions `n` (a null mode has no component
    ///    along the constraint, since `B~ n = mu c` and `c . n = 0` give `n B~ n = 0`), so the
    ///    right side `r`, which lives on the constraint row, has no part in them and dropping
    ///    them leaves the constraint satisfied to the order of the cutoff. A window with no
    ///    such direction is solved to rounding as the plain equations would be.
    ///
    ///    The minimum is taken in the normalized variables `y_i = |e_i| w_i`, the ones of `B~`
    ///    (`w B w = y B~ y`), not in the weights: along a null direction `n` the solve returns
    ///    the `w` with `sum_i |e_i|^2 w_i n_i = 0`. Stored errors of equal norm split their
    ///    weight evenly; where the null direction joins errors of different norms the split is
    ///    not even, and the error of larger norm moves less (three parallel errors of norms 1,
    ///    2 and 3 have `n = (1, -2, 1)` and the weights `(21, -3, -5) / 13`, where the least
    ///    `sum w_i^2` would give `(4/3, 1/3, -2/3)`).
    ///
    ///    The weights are bounded, in exact arithmetic. An eigenvector `(y, s)` of `K` (`s` the
    ///    constraint component, `|y|^2 + s^2 = 1`, the constraint row of unit norm) of
    ///    eigenvalue `lambda` has `y B~ y = lambda (|y|^2 - s^2)` and `c . y = -lambda s`, so
    ///    `s (1 - lambda^2) = c . B~ y <= sqrt(c B~ c) sqrt(y B~ y) <= sqrt(n |lambda|)`
    ///    (`c B~ c <= tr B~ = n`): the constraint component of a mode is of the order of
    ///    `sqrt(n |lambda|)`, not 1, and its share of the solution `s / lambda` of the order of
    ///    `sqrt(n / |lambda|)`. Every kept mode has `|lambda| > PULAY_TRUNCATION` (the largest
    ///    `|lambda|` is at least 1, the diagonal of `B~` being 1), there are at most `n + 1`
    ///    of them, and `1 / (|e_i| |c|) <= 1`, so `|raw_i| <= 4/3 (n + 1) sqrt(n /
    ///    PULAY_TRUNCATION)`. The weights are the raw ones divided by their sum, which is
    ///    accepted only above one half, so
    ///    `|w_i| <= 8/3 (n + 1) sqrt(n / PULAY_TRUNCATION)` (`weight_bound` in the tests asserts
    ///    it; `6.8e7` for the window of 8; a mode of `|lambda| >= 1/2` adds at most 2, below the
    ///    bound). The bound `2 / PULAY_TRUNCATION` that follows from `|x| <= |r| / (cutoff max
    ///    |lambda|)` alone is also true and looser by a factor of `3e4` at the window of 8.
    ///
    ///    The weight sum divided by is `total = 1 - sum_dropped s_k^2` in exact arithmetic (the
    ///    last row of `K x = r` holds for the kept modes, `s_k` the constraint components, and
    ///    `s_k^2 <= n |lambda_k| / (1 - lambda_k^2)^2`), within about `1e-10` of 1 for the window
    ///    of 8 and never negative. A sum of one half or less, or not finite, is therefore a
    ///    broken solve and is refused.
    /// 2. **Accuracy** ([`Self::minimizes`]). A solve that passes (1) can still return weights
    ///    that do not minimize anything (a failed eigensolve, a lost constraint). Such a step is
    ///    refused and the window is kept as it is: nothing in it is known to be redundant, and
    ///    the next iteration adds a vector that changes the matrix. Stored near-duplicates are
    ///    never removed either: guard (1) ignores their null direction at every step, and they
    ///    leave with the age of the window.
    ///
    /// A failed eigensolve, a weight sum of one half or less or not finite, and a refusal by
    /// (2) all return
    /// `None`: the step is the plain Fock matrix, as it is for a window of one. This is the
    /// only fallback left, and it is the plain iteration, not a different calculation.
    fn weights(&mut self) -> Option<Vec<R>> {
        let n = self.errors.len();
        if n < 2 {
            return None;
        }
        if !R::PULAY_MINIMUM_NORM {
            return self.plain_weights();
        }
        let gram = self.gram();
        // `|e_i|`; a zero or non-finite error has no direction to normalize by.
        let scale: Vec<R> = (0..n).map(|i| gram[(i, i)].root()).collect();
        if scale.iter().any(|s| !(*s > R::ZERO && s.is_finite_value())) {
            return None;
        }
        // `|c|` of the constraint row `c_i = 1 / |e_i|`.
        let norm = scale.iter().map(|s| R::ONE / (*s * *s)).sum::<R>().root();
        let bordered = DMatrix::from_fn(n + 1, n + 1, |i, j| match (i < n, j < n) {
            (true, true) => gram[(i, j)] / (scale[i] * scale[j]),
            (false, false) => R::ZERO,
            (true, false) => -R::ONE / (scale[i] * norm),
            (false, true) => -R::ONE / (scale[j] * norm),
        });
        let (values, vectors) = real_eigen(bordered).ok()?;
        let largest = values.iter().fold(R::ZERO, |m: R, v| m.larger(v.mag()));
        let mut solution = DVector::<R>::zeros(n + 1);
        for (k, lambda) in values.iter().enumerate() {
            if lambda.mag() > R::PULAY_TRUNCATION * largest {
                // `r = (0, ..., 0, -1 / |c|)`.
                let overlap = -vectors[(n, k)] / norm;
                solution += vectors.column(k) * (overlap / *lambda);
            }
        }
        let raw: Vec<R> = (0..n).map(|i| solution[i] / scale[i]).collect();
        // The sum is 1 less the constraint weight of the dropped modes (see above), so it is
        // within rounding of 1 for a sound solve; the division only makes `sum w = 1` exact.
        // One half or less (a negative sum included) is a broken solve, not a solution.
        let total: R = raw.iter().copied().sum();
        if !(total.is_finite_value() && total > R::constant(0.5)) {
            return None;
        }
        let weights: Vec<R> = raw.iter().map(|w| *w / total).collect();
        self.minimizes(&weights).then_some(weights)
    }
    /// The Pulay weights of the float64 driver: the LU solve of the bordered system of the Gram
    /// matrix of the errors, `None` when it has no solution or a weight is not finite or exceeds
    /// `1e12`, in which case the step is the plain Fock matrix. This is the solve the driver had
    /// before the scalar became a parameter, kept for float64 so that its iterations are the
    /// same to the bit ([`MolecularReal::PULAY_MINIMUM_NORM`]).
    fn plain_weights(&self) -> Option<Vec<R>> {
        let n = self.errors.len();
        let mut b = DMatrix::<R>::zeros(n + 1, n + 1);
        for i in 0..n {
            for j in 0..n {
                b[(i, j)] = self.errors[i]
                    .iter()
                    .zip(&self.errors[j])
                    .map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a.conj() * b).re).sum::<R>())
                    .sum();
            }
            b[(i, n)] = -R::ONE;
            b[(n, i)] = -R::ONE;
        }
        let mut rhs = DVector::<R>::zeros(n + 1);
        rhs[n] = -R::ONE;
        let weights = b.lu().solve(&rhs)?;
        let bound = R::constant(1e12);
        if weights
            .iter()
            .any(|w| !w.is_finite_value() || w.mag() > bound)
        {
            return None;
        }
        Some(weights.iter().take(n).copied().collect())
    }
    /// Whether `weights`, solved from the Pulay equations, minimize the extrapolated error
    /// `|sum_i w_i e_i|` under `sum_i w_i = 1`, the one thing a valid solve must do. The weights
    /// that pick the smallest stored error alone (`w_i = 1` at that `i`, 0 elsewhere) are
    /// admissible, so the minimum cannot exceed `min_i |e_i|`: a solve that returns a larger
    /// combined error did not minimize anything, whatever its weights look like, and no tuned
    /// constant enters the test (the relative `1e-6` on the squared norms only absorbs the
    /// rounding of the equality case, a solve that picks the smallest error itself).
    ///
    /// It catches an *inaccurate* solve (weights that do not cancel the error as a minimizer
    /// would), not an *ill-conditioned* one: an accurate solve that follows a null direction of
    /// the Gram matrix has a small combined error and passes, which is what the minimum-norm
    /// solve of [`Self::weights`] is for. A NaN combined error (a non-finite weight) compares
    /// false and is refused.
    fn minimizes(&self, weights: &[R]) -> bool {
        let spins = self.errors.last().map_or(0, Vec::len);
        let combined: R = (0..spins)
            .map(|spin| {
                let first = &self.errors[0][spin];
                let mut sum = Matrix::<R>::zeros(first.nrows(), first.ncols());
                for (stored, w) in self.errors.iter().zip(weights) {
                    sum += &stored[spin] * Complex::new(*w, R::ZERO);
                }
                sum.norm_squared()
            })
            .sum();
        let smallest = self
            .errors
            .iter()
            .map(|e| e.iter().map(|m| m.norm_squared()).sum::<R>())
            .fold(R::constant(f64::INFINITY), |a, b| a.smaller(b));
        combined <= smallest * (R::ONE + R::PULAY_MARGIN)
    }
}
pub(super) struct Candidate<R: MolecularReal = f64> {
    pub(super) energy: R,
    pub(super) converged: bool,
    pub(super) history: Vec<Iteration<R>>,
    pub(super) coefficients: Vec<Matrix<R>>,
    pub(super) densities: Vec<Matrix<R>>,
    pub(super) energies: Vec<Vec<R>>,
    /// For RHF, the (occupied, empty) columns of an occupation that is not aufbau: an occupied
    /// orbital whose unshifted Fock energy lies above an empty one's by more than
    /// [`AUFBAU_TOLERANCE`]. Such a stationary point is not a minimum (a level shift can hold
    /// one), so the candidate is not converged.
    pub(super) unstable_pair: Option<(usize, usize)>,
    /// Occupations of each channel's columns when they are not aufbau (a Kohn-Sham ensemble of
    /// a degenerate shell); `None` for the aufbau determinant.
    pub(super) occupations: Option<Vec<Vec<R>>>,
    /// Kohn-Sham: Hartree by which an occupied level lies above an empty one, when the state
    /// is not aufbau (kept and labeled, see `kohn_sham`); `None` for an aufbau state.
    pub(super) aufbau_inversion: Option<R>,
    /// Kohn-Sham: `-width S` of the Fermi-Dirac occupations (0 for integer ones); the Mermin
    /// free energy is `energy + entropy`.
    pub(super) entropy: R,
}
/// The density change below which two unconverged candidates are equally stationary, whatever
/// the tolerance asked: the rounding of a last SCF step.
const RESIDUAL_FLOOR: f64 = 1e-12;
impl<R: MolecularReal> Candidate<R> {
    /// The largest density change of the last iteration: how far the run was from a fixed point
    /// when it stopped (infinite for a run that made no iteration).
    pub(super) fn final_residual(&self) -> R {
        self.history
            .last()
            .map_or(R::constant(f64::INFINITY), |i| i.residual)
    }
    /// The free energy of this candidate, `energy + entropy`.
    fn free_energy(&self) -> R {
        self.energy + self.entropy
    }
    /// The margin by which a lower free energy beats another: 1e-12 Hartree, or the energy
    /// the scalar cannot resolve when that is larger (never, in float64).
    fn margin(&self) -> R {
        R::constant(1e-12).larger(R::SCF_ENERGY_ULPS * R::EPS * self.energy.mag())
    }
    /// Whether this candidate beats `best` among candidates of the same standing (the callers
    /// rank the standing first, converged above unconverged): converged ones by the lower free
    /// energy, `energy + entropy`, with a 1e-12 margin; unconverged ones, whose energy is that
    /// of an iterate still moving (one that oscillates can sit below a nearly stationary one),
    /// by the smaller final residual, a residual below `tolerance` (and below
    /// [`RESIDUAL_FLOOR`], the rounding of a last step) counting as that floor: two stationary
    /// points are not told apart by it, and the lower energy decides between them.
    pub(super) fn beats_at_equal_standing(&self, best: &Candidate<R>, tolerance: f64) -> bool {
        let margin = self.margin();
        if self.converged {
            self.free_energy() < best.free_energy() - margin
        } else {
            let floor = R::constant(tolerance)
                .larger(R::constant(RESIDUAL_FLOOR))
                .larger(R::SCF_RESIDUAL_FLOOR);
            let (own, other) = (
                self.final_residual().larger(floor),
                best.final_residual().larger(floor),
            );
            own < other || (own == other && self.free_energy() < best.free_energy() - margin)
        }
    }
    /// Whether this candidate replaces `best`: a converged candidate beats an unconverged one,
    /// then [`Self::beats_at_equal_standing`].
    pub(super) fn beats(&self, best: &Candidate<R>, tolerance: f64) -> bool {
        (self.converged && !best.converged)
            || (self.converged == best.converged && self.beats_at_equal_standing(best, tolerance))
    }
}
/// The largest entry of the commutators `[F, D]` of each spin channel (orthonormal basis): the
/// orbital gradient, zero exactly at a stationary point. A small step (energy change and density
/// change) does not bound it, and an analytic force is first order in it, so convergence also
/// asks it to fall below the tolerance.
pub(super) fn stationarity<R: MolecularReal>(f: &[Matrix<R>], d: &[Matrix<R>]) -> R {
    f.iter()
        .zip(d)
        .flat_map(|(f, d)| {
            (f * d - d * f)
                .iter()
                .map(|v| v.re.hyp(v.im))
                .collect::<Vec<_>>()
        })
        .fold(R::ZERO, |worst, v| worst.larger(v))
}
/// [`stationarity`] within the subspace a `projector` keeps: the commutator of the density with the
/// totally symmetric part of the Fock matrix. The Fock matrix of a projected density still breaks
/// the group by about 2.5e-10 (measured, 0.35 Angstrom water; the two-body integrals are the
/// suspect), a floor the full commutator of a projected density cannot go below; the symmetric part is what a symmetrized SCF is stationary in. Without a projector it
/// is [`stationarity`].
pub(super) fn stationarity_in<R: MolecularReal>(
    projector: Option<&Arc<DensityProjector<R>>>,
    f: &[Matrix<R>],
    d: &[Matrix<R>],
) -> R {
    match projector {
        Some(projector) => {
            let symmetric: Vec<Matrix<R>> = f.iter().map(|f| projector.project(f)).collect();
            stationarity(&symmetric, d)
        }
        None => stationarity(f, d),
    }
}
/// Hartree by which an occupied RHF orbital may lie above an empty one (a degenerate shell at
/// the Fermi level passes).
pub const AUFBAU_TOLERANCE: f64 = 1e-6;
/// The highest occupied and the lowest empty column of `c` by the diagonal of `f`, when the
/// first lies above the second by more than [`AUFBAU_TOLERANCE`].
fn non_aufbau<R: MolecularReal>(
    f: &Matrix<R>,
    c: &Matrix<R>,
    occupied: usize,
) -> Option<(usize, usize)> {
    let level = |j: usize| (c.column(j).adjoint() * f * c.column(j))[(0, 0)].re;
    let n = c.ncols();
    if occupied == 0 || occupied >= n {
        return None;
    }
    let (i, high) = (0..occupied)
        .map(|j| (j, level(j)))
        .max_by(|a, b| a.1.total_order(b.1))?;
    let (a, low) = (occupied..n)
        .map(|j| (j, level(j)))
        .min_by(|a, b| a.1.total_order(b.1))?;
    // Hartree-scale levels of a float32 calculation are known to its rounding unit times the
    // energy scale, so the margin is never below that.
    let margin = R::constant(AUFBAU_TOLERANCE)
        .larger(R::SCF_ENERGY_ULPS * R::EPS * high.mag().larger(low.mag()));
    (high > low + margin).then_some((i, a))
}
/// The SCF from the orbitals `c`. The first `settle` iterations take the level-shifted Fock
/// without DIIS ([`SETTLE_SHIFT`]; a restart off a saddle); DIIS then starts from an empty history.
/// With a `projector` every density the Fock matrix is built from is first projected onto the
/// point group. The residual is the change of the projected density, the stationarity is taken on
/// the totally symmetric part of the Fock matrix ([`stationarity_in`]), and a state whose own
/// density is not symmetric to the gate's tolerance (a partly filled degenerate shell) does not
/// converge. With `None` nothing changes.
fn iterate<R: MolecularReal>(
    source: &FockSource<'_, R>,
    method: SpinRep,
    h: &Matrix<R>,
    particles: [usize; 2],
    mut c: Vec<Matrix<R>>,
    options: &ScfOptions,
    projector: Option<&Arc<DensityProjector<R>>>,
    settle: usize,
) -> Result<Candidate<R>> {
    let integrals = source.integrals;
    let occupations = if method == SpinRep::Spinor {
        vec![particles.iter().sum()]
    } else if method == SpinRep::Restricted {
        vec![particles[0]]
    } else {
        particles.to_vec()
    };
    let project = |d: Vec<Matrix<R>>| DensityProjector::project_all(projector, d);
    let mut d = project(
        c.iter()
            .zip(&occupations)
            .map(|(c, &n)| density(c, n))
            .collect(),
    );
    let mut previous: Option<R> = None;
    let mut converged = false;
    let mut history = Vec::new();
    let mut mixer = Diis::<R>::new();
    let mut shift = R::ZERO;
    // The thresholds the run asks, met at what the scalar resolves when they are below it.
    let tolerance = R::constant(options.tolerance);
    let residual_tolerance = tolerance.larger(R::SCF_RESIDUAL_FLOOR);
    // A run with a checkpoint replays the calls the checkpoint finished and continues the one it
    // was written in; every other call runs from its start.
    let session = source.session.as_ref();
    let mut first_iteration = 1;
    match session.map(|s| s.enter()).transpose()? {
        Some(checkpoint::Entry::Done(candidate)) => return Ok(candidate),
        Some(checkpoint::Entry::Resumed(saved)) => {
            first_iteration = saved.iteration + 1;
            d = saved.d;
            previous = saved.previous;
            shift = saved.shift;
            history = saved.history;
            mixer = saved.mixer;
        }
        Some(checkpoint::Entry::Fresh) | None => {}
    }
    for iteration in first_iteration..=options.max_iterations {
        let f = {
            let _stage = integrals.context.stage("Fock build");
            fock(source.two_body.as_ref(), h, &d, method)?
        };
        let current = energy(&d, &f, h, method);
        if !current.is_finite_value() {
            return Err(mandacaru_math::Error::Kernel("nonfinite SCF energy".into()));
        }
        // The energy the scalar cannot resolve at this size (zero in float64).
        let unresolved = R::SCF_ENERGY_ULPS * R::EPS * current.mag();
        let settling = iteration <= settle;
        if settling {
            shift = R::constant(SETTLE_SHIFT);
        } else if iteration == settle + 1 {
            shift = R::ZERO;
        }
        if previous.is_some_and(|e| current > e + R::constant(1e-10).larger(unresolved))
            && shift == R::ZERO
        {
            shift = R::constant(0.5);
        }
        let gradient = stationarity_in(projector, &f, &d);
        let mut effective = if options.diis && !settling {
            mixer.extrapolate(&f, &d)
        } else {
            f
        };
        for (f, d) in effective.iter_mut().zip(&d) {
            if shift > R::ZERO {
                *f += (Matrix::<R>::identity(h.nrows(), h.nrows()) - d)
                    * Complex::new(shift, R::ZERO);
            }
        }
        c = effective
            .into_iter()
            .map(|f| DensityProjector::diagonalize(projector, hermitian(f)).map(|(_, c)| c))
            .collect::<Result<_>>()?;
        let raw: Vec<_> = c
            .iter()
            .zip(&occupations)
            .map(|(c, &n)| density(c, n))
            .collect();
        let next = project(raw.clone());
        let residual = DensityProjector::asymmetry(&d, &next);
        // How far the orbitals' own density is from the group (zero without a projector): a state
        // whose occupied space is not symmetric (a partly filled degenerate shell) is an ensemble
        // after the projection and must not be called converged. The two-body integrals keep
        // their symmetry only to about 1e-10 (measured), so the test is the gate's tolerance.
        let asymmetry = DensityProjector::asymmetry(&raw, &next);
        let delta = previous.map(|energy| current - energy);
        history.push(Iteration {
            iteration,
            energy: current,
            delta,
            residual,
        });
        d = next;
        previous = Some(current);
        if delta.is_some_and(|de: R| de.mag() < tolerance.larger(unresolved))
            && residual < residual_tolerance
            && gradient < residual_tolerance
            && asymmetry
                < R::constant(options.tolerance.max(symmetrize::SYMMETRIZE_TOLERANCE))
                    .larger(R::SCF_RESIDUAL_FLOOR)
        {
            converged = true;
            break;
        }
        if let Some(session) = session {
            session.step(
                iteration,
                (d.as_slice(), previous, shift, history.as_slice(), &mixer),
            )?;
        }
    }
    let final_f = fock(source.two_body.as_ref(), h, &d, method)?;
    let final_energy = energy(&d, &final_f, h, method);
    let unstable_pair = if method == SpinRep::Restricted {
        non_aufbau(&final_f[0], &c[0], occupations[0])
    } else {
        None
    };
    converged &= unstable_pair.is_none();
    let mut energies = Vec::new();
    for (spin, f) in final_f.into_iter().enumerate() {
        let (eps, canonical) = DensityProjector::diagonalize(projector, f)?;
        energies.push(eps);
        if method != SpinRep::Restricted {
            c[spin] = canonical;
        }
    }
    let candidate = Candidate {
        energy: final_energy,
        converged,
        history,
        coefficients: c,
        densities: d,
        energies,
        unstable_pair,
        occupations: None,
        aufbau_inversion: None,
        entropy: R::ZERO,
    };
    if let Some(session) = session {
        session.exit(&candidate);
    }
    Ok(candidate)
}
mod checkpoint;
mod driver;
mod stability;
mod symmetrize;
use stability::{
    follow_instabilities, lowest_mode, second_order_descent, HESSIAN_TOLERANCE, SETTLE_ITERATIONS,
    SETTLE_SHIFT,
};
pub use stability::{OrbitalHessian, DENSE_HESSIAN_LIMIT, STABILITY_TOLERANCE};
pub(crate) use symmetrize::DensityProjector;
pub use symmetrize::{FockBlocking, ProjectionGroup, SYMMETRIZE_TOLERANCE};

impl MolecularIntegrals {
    /// The orbital Hessian ([`OrbitalHessian`]) of a Hartree-Fock `state` (RHF, UHF or GHF);
    /// `None` for a Kohn-Sham state or a determinant without rotations. The Hessian is never
    /// constrained: for a state whose density was projected onto the point group
    /// ([`MeanField::projection`]) it is the Hessian of the full space, whose lowest root can be
    /// negative (the symmetric state is then a saddle that a mirror-breaking rotation lowers).
    pub fn orbital_hessian(&self, state: &MeanField) -> Result<Option<OrbitalHessian<'static>>> {
        if state.functional.is_some() {
            return Ok(None);
        }
        OrbitalHessian::new(
            self.eri()?,
            &self.core_operator(state.method)?,
            state.method,
            &state.densities,
            state.particles,
        )
    }
    /// The lowest root (Hartree) of the orbital Hessian of a Hartree-Fock `state`: negative for a
    /// saddle; `None` for a Kohn-Sham state or no rotation. Raises when the root solve is not
    /// shown converged. As for [`Self::orbital_hessian`], a projected state reports the root of
    /// the full space, which can be negative where the symmetric state is a saddle.
    pub fn stability(&self, state: &MeanField) -> Result<Option<f64>> {
        let Some(hessian) = self.orbital_hessian(state)? else {
            return Ok(None);
        };
        let Some(root) = mandacaru_math::davidson::lowest_root(
            &hessian,
            DENSE_HESSIAN_LIMIT,
            HESSIAN_TOLERANCE,
        )?
        else {
            return Ok(None);
        };
        if !root.converged {
            return Err(mandacaru_math::Error::Kernel(
                "the lowest root of the orbital Hessian did not converge: the state's stability is not shown".into(),
            ));
        }
        Ok(Some(root.value))
    }
}

/// `c` with columns `i` and `a` rotated into each other by `angle` (radians).
fn rotated(c: &Matrix, i: usize, a: usize, angle: f64) -> Matrix {
    let mut out = c.clone();
    let (cos, sin) = (angle.cos(), angle.sin());
    for k in 0..c.nrows() {
        out[(k, i)] = c[(k, i)] * cos + c[(k, a)] * sin;
        out[(k, a)] = -c[(k, i)] * sin + c[(k, a)] * cos;
    }
    out
}
fn collinear(ca: &Matrix, cb: &Matrix, particles: [usize; 2]) -> Matrix {
    let m = ca.nrows();
    let mut out = Matrix::zeros(2 * m, 2 * m);
    let mut column = 0;
    for occupied in [true, false] {
        for (spin, (c, &n)) in [ca, cb].into_iter().zip(&particles).enumerate() {
            let range = if occupied { 0..n } else { n..m };
            for j in range {
                for i in 0..m {
                    out[(spin * m + i, column)] = c[(i, j)];
                }
                column += 1;
            }
        }
    }
    out
}
impl MolecularIntegrals {
    /// Follow the same collinear stationary state under a small geometry
    /// displacement. The old orthonormal orbitals are a starting guess;
    /// Fock matrices and convergence tests use the new integrals throughout.
    pub fn continue_mean_field(
        &self,
        previous: &MeanField,
        options: &ScfOptions,
    ) -> Result<MeanField> {
        let m = self.m();
        let method = previous.method;
        let channels = if method == SpinRep::Restricted { 1 } else { 2 };
        if method == SpinRep::Spinor
            || previous.functional.is_some()
            || !previous.converged
            || previous.coefficients.len() != channels
            || previous.particles.iter().any(|p| *p > m)
            || options.max_iterations == 0
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
            || previous.coefficients.iter().any(|c| {
                c.shape() != (m, m)
                    || c.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
                    || (c.adjoint() * c - Matrix::identity(m, m))
                        .iter()
                        .any(|v| v.norm() > 1e-8)
            })
        {
            return Err(invalid("SCF continuation needs a converged collinear HF frame with matching orthonormal orbitals and valid controls"));
        }
        self.require_hartree_fock_core()?;
        self.require_no_supercell_hubbard()?;
        self.context.run(|| {
            // Factorization and SCF mixing do not run simultaneously. Release
            // the factorization's FFT/column scratch before reserving DIIS
            // workspace, rather than charging both peaks at the same time.
            let source = FockSource::whole(self)?;
            let workspace = self.context.reserve(
                product(&[2 * m, 2 * m, 16, 160])?
                    .checked_add(product(&[options.max_iterations, 128, 4])?)
                    .ok_or(mandacaru_math::Error::Overflow)?,
            )?;
            let h = Matrix::from_fn(m, m, |i, j| C64::new(self.one.as_slice()[i * m + j], 0.));
            let projector = self.density_projector(method, options)?;
            let mut candidate = iterate(
                &source,
                method,
                &h,
                previous.particles,
                previous.coefficients.clone(),
                options,
                projector.as_ref(),
                0,
            )?;
            // The same state is followed, never left for another: a continuation that lands on a
            // saddle, or whose stability is not shown, is reported not converged.
            if candidate.converged {
                let shown = lowest_mode(
                    source.two_body.clone(),
                    &h,
                    method,
                    &candidate.densities,
                    previous.particles,
                    projector.as_ref(),
                )?
                .is_none_or(|(_, root)| root.converged && root.value >= -STABILITY_TOLERANCE);
                candidate.converged = shown;
            }
            self.finish(
                method,
                previous.particles,
                options,
                candidate,
                workspace,
                None,
                None,
                projector.as_ref(),
                None,
            )
        })
    }
    pub fn mean_field(
        &self,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<MeanField> {
        self.mean_field_with(method, particles, options, None)
    }
    /// [`Self::mean_field`] with the checkpoint `schedule` of the run, if it has one.
    fn mean_field_with(
        &self,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
        schedule: Option<&mandacaru_math::checkpoint::Schedule>,
    ) -> Result<MeanField> {
        self.context.run(|| {
            let method = SpinRep::parse(method).ok_or_else(|| invalid(INVALID_SCF))?;
            let session = match schedule {
                Some(schedule) => Some(checkpoint::Session::new(
                    self,
                    mandacaru_transport::Ranks::whole(),
                    schedule,
                    method,
                    particles,
                    options,
                )?),
                None => None,
            };
            self.mean_field_inner_session(method, particles, options, false, None, None, session)
        })
    }
    /// The restricted or unrestricted Hartree-Fock SCF of this molecule on a group of `ranks`,
    /// its Fock matrices built from the rank's share of the Cholesky vectors
    /// ([`MolecularIntegrals::cholesky_on`]). Every rank of the group calls it and ends with the
    /// same state, bit for bit the single process's: each iteration's Coulomb and exchange
    /// matrices are the left fold over the vectors in pivot order, passed from rank to rank, and
    /// everything else (the guesses, DIIS, the stability analysis, the second-order steps) is
    /// computed alike on every rank from those matrices. A generalized (spinor) method, a
    /// symmetrized SCF and a complex density are refused by name.
    pub fn mean_field_on(
        &self,
        shared: &crate::SharedCholesky,
        ranks: mandacaru_transport::Ranks<'_>,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<MeanField> {
        self.mean_field_on_with(shared, ranks, method, particles, options, None)
    }
    /// [`Self::mean_field_on`] with the checkpoint `schedule` of the run, if it has one.
    fn mean_field_on_with(
        &self,
        shared: &crate::SharedCholesky,
        ranks: mandacaru_transport::Ranks<'_>,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
        schedule: Option<&mandacaru_math::checkpoint::Schedule>,
    ) -> Result<MeanField> {
        self.require_share(shared, ranks)?;
        self.context.run(|| {
            let method = SpinRep::parse(method).ok_or_else(|| invalid(INVALID_SCF))?;
            if method == SpinRep::Spinor {
                return Err(mandacaru_math::Error::Unsupported(
                    "generalized Hartree-Fock is not run on a group of ranks".into(),
                ));
            }
            if options.symmetrize {
                return Err(mandacaru_math::Error::Unsupported(
                    "an SCF symmetrized onto the point group is not run on a group of ranks".into(),
                ));
            }
            // The share holds the group's endpoint, which is not `Sync`: the `Arc` only counts
            // the owners on this thread (the SCF runs on the calling thread of `context.run`).
            #[allow(clippy::arc_with_non_send_sync)]
            let two_body = Arc::new(crate::shared_cholesky::SharedFock::new(shared, ranks));
            let session = match schedule {
                Some(schedule) => Some(checkpoint::Session::new(
                    self, ranks, schedule, method, particles, options,
                )?),
                None => None,
            };
            self.mean_field_inner_session(
                method,
                particles,
                options,
                false,
                None,
                Some(two_body),
                session,
            )
        })
    }
    /// Generalized Hartree-Fock (`method="ghf"`) from a noncollinear start: one moment vector per
    /// atom (Bohr magneton). Collinear UHF runs first with the moments' lengths (using the scalar
    /// core operator), each Loewdin function's share of the spin density is rotated onto its atom's
    /// direction to form a `2m x 2m` spinor density, and GHF starts from the orbitals of its Fock
    /// matrix. Collinear methods (`rhf`, `uhf`) are rejected as invalid input.
    pub fn mean_field_noncollinear(
        &self,
        method: &str,
        charge: i32,
        moments: &[[f64; 3]],
        electrons: Option<usize>,
        options: &ScfOptions,
    ) -> Result<MeanField> {
        self.context.run(|| {
            let rep = SpinRep::parse(method).ok_or_else(|| invalid(INVALID_SCF))?;
            if rep != SpinRep::Spinor {
                return Err(invalid(format!(
                    "noncollinear initial moments (one vector per atom) require method='ghf', \
                     not '{}'",
                    method
                )));
            }
            options.refuse_symmetrize("generalized Hartree-Fock")?;
            self.require_hartree_fock_core()?;
            self.require_no_supercell_hubbard()?;
            let lengths = self.validate_moment_vectors(moments)?;
            let particles = self.particles_from_moments(charge, &lengths, electrons)?;
            let uhf = self.mean_field_inner_with(
                SpinRep::Unrestricted,
                particles,
                options,
                true,
                None,
                None,
            )?;
            let start_density = self.rotate_collinear_density_to_spinor(
                &uhf.densities[0],
                &uhf.densities[1],
                moments,
                &lengths,
            );
            let h = self.core_operator(SpinRep::Spinor)?;
            let f = fock(self.eri()?.as_ref(), &h, &[start_density], SpinRep::Spinor)?.remove(0);
            let (_, c) = eigen(hermitian(f))?;
            self.mean_field_inner_with(
                SpinRep::Spinor,
                particles,
                options,
                false,
                Some(vec![vec![c]]),
                None,
            )
        })
    }
    fn mean_field_inner(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<MeanField> {
        self.mean_field_inner_with(method, particles, options, false, None, None)
    }
    /// The SCF of `method`, its Fock matrices built from `shared` (one rank's share of a
    /// distributed factorization) or, with `None`, from the whole factors of these integrals.
    fn mean_field_inner_with(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        allow_scalar_so_guess: bool,
        custom_starts: Option<Vec<Vec<Matrix>>>,
        shared: Option<Arc<dyn TwoBody + '_>>,
    ) -> Result<MeanField> {
        self.mean_field_inner_session(
            method,
            particles,
            options,
            allow_scalar_so_guess,
            custom_starts,
            shared,
            None,
        )
    }
    /// [`Self::mean_field_inner_with`] that writes and resumes the checkpoint of `session`.
    fn mean_field_inner_session(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        allow_scalar_so_guess: bool,
        custom_starts: Option<Vec<Vec<Matrix>>>,
        shared: Option<Arc<dyn TwoBody + '_>>,
        session: Option<checkpoint::Session<'_>>,
    ) -> Result<MeanField> {
        let m = self.m();
        let ctx = &self.context;
        if particles.iter().any(|n| *n > m)
            || (method == SpinRep::Restricted && particles[0] != particles[1])
            || options.max_iterations == 0
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
        {
            return Err(invalid(INVALID_SCF));
        }
        self.require_hartree_fock_core()?;
        self.require_no_supercell_hubbard()?;
        let has_spin_orbit = self.has_spin_orbit();
        if !allow_scalar_so_guess && method != SpinRep::Spinor && has_spin_orbit {
            return Err(mandacaru_math::Error::Unsupported(
                "spin-collinear Hartree-Fock of a molecule with spin-orbit datasets is not \
                 available: use generalized Hartree-Fock (ghf), a variational solver, or \
                 spinor Kohn-Sham (spinor_kohn_sham)"
                    .into(),
            ));
        }
        // Refused (or built) before the integrals: a request the projection cannot serve costs
        // nothing.
        let projector = self.density_projector(method, options)?;
        let projector = projector.as_ref();
        let source = match shared {
            Some(two_body) => FockSource {
                integrals: self,
                two_body,
                session,
            },
            None => FockSource {
                session,
                ..FockSource::whole(self)?
            },
        };
        let workspace = ctx.reserve(
            product(&[2 * m, 2 * m, 16, 160])?
                .checked_add(product(&[options.max_iterations, 128, 4])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let h = self.core_operator(method)?;
        let starts = if let Some(custom) = custom_starts {
            custom
        } else {
            let (_, core) = eigen(h.clone())?;
            let mut starts = vec![if method == SpinRep::Unrestricted {
                vec![core.clone(), core.clone()]
            } else {
                vec![core.clone()]
            }];
            if options.guesses >= 2 {
                if method == SpinRep::Unrestricted {
                    let da = density(&core, particles[0]);
                    let db = density(&core, particles[1]);
                    let f = fock(
                        source.two_body.as_ref(),
                        &h,
                        &[da, db],
                        SpinRep::Unrestricted,
                    )?;
                    let mut spin_starts = Vec::with_capacity(2);
                    for f_s in f {
                        let (_, c) = eigen(hermitian((&h + f_s) * C64::new(0.5, 0.)))?;
                        spin_starts.push(c);
                    }
                    starts.push(spin_starts);
                } else {
                    let d = density(
                        &core,
                        if method == SpinRep::Restricted {
                            particles[0]
                        } else {
                            particles.iter().sum()
                        },
                    );
                    let f = fock(source.two_body.as_ref(), &h, &[d], method)?.remove(0);
                    let (_, c) = eigen(hermitian((&h + f) * C64::new(0.5, 0.)))?;
                    starts.push(vec![c]);
                }
            }
            if method == SpinRep::Unrestricted
                && options.guesses >= 3
                && particles[0] == particles[1]
                && particles[0] > 0
                && particles[0] < m
            {
                let i = particles[0] - 1;
                let a = particles[0];
                let mut ca = core.clone();
                let mut cb = core.clone();
                for k in 0..m {
                    ca[(k, i)] = core[(k, i)] * 0.3f64.cos() + core[(k, a)] * 0.3f64.sin();
                    ca[(k, a)] = -core[(k, i)] * 0.3f64.sin() + core[(k, a)] * 0.3f64.cos();
                    cb[(k, i)] = core[(k, i)] * 0.3f64.cos() - core[(k, a)] * 0.3f64.sin();
                    cb[(k, a)] = core[(k, i)] * 0.3f64.sin() + core[(k, a)] * 0.3f64.cos();
                }
                starts.push(vec![ca, cb]);
            }
            if method == SpinRep::Spinor && options.guesses >= 3 && !has_spin_orbit {
                let uhf = self.mean_field_inner(SpinRep::Unrestricted, particles, options)?;
                starts.push(vec![collinear(
                    &uhf.coefficients[0],
                    &uhf.coefficients[1],
                    particles,
                )]);
            }
            starts
        };
        // A converged candidate beats an unconverged one; then the lower energy wins among the
        // converged and the smaller final residual among the unconverged (`Candidate::beats`).
        let better = |candidate: &Candidate, best: Option<&Candidate>| {
            best.is_none_or(|best| candidate.beats(best, options.tolerance))
        };
        let mut best: Option<Candidate> = None;
        let mut restarts = Vec::new();
        for start in &starts {
            let candidate = iterate(
                &source,
                method,
                &h,
                particles,
                start.clone(),
                options,
                projector,
                0,
            )?;
            // A non-aufbau RHF stationary point (held by the level shift) is a saddle: restart
            // once from it with the offending pair mixed, the same 0.3 rad the UHF start uses,
            // and the shift off. The selector keeps whichever is lower and converged.
            if let Some((i, a)) = candidate.unstable_pair {
                restarts.push(vec![rotated(&candidate.coefficients[0], i, a, 0.3)]);
            }
            if better(&candidate, best.as_ref()) {
                best = Some(candidate);
            }
        }
        for start in restarts {
            let candidate = iterate(&source, method, &h, particles, start, options, projector, 0)?;
            if better(&candidate, best.as_ref()) {
                best = Some(candidate);
            }
        }
        if !best.as_ref().is_some_and(|b| b.converged) {
            for start in starts.into_iter().rev() {
                let candidate = iterate(
                    &source,
                    method,
                    &h,
                    particles,
                    start,
                    options,
                    projector,
                    SETTLE_ITERATIONS,
                )?;
                if better(&candidate, best.as_ref()) {
                    best = Some(candidate);
                }
            }
            let current = best
                .take()
                .ok_or_else(|| invalid("SCF requires at least one start"))?;
            if !current.converged {
                let second = second_order_descent(
                    &source,
                    method,
                    &h,
                    particles,
                    options,
                    projector,
                    current.coefficients.clone(),
                )?;
                best = Some(if better(&second, Some(&current)) {
                    second
                } else {
                    current
                });
            } else {
                best = Some(current);
            }
        }
        let best = best.ok_or_else(|| invalid("SCF requires at least one start"))?;
        let best = follow_instabilities(&source, method, &h, particles, options, projector, best)?;
        self.finish(
            method,
            particles,
            options,
            best,
            workspace,
            None,
            None,
            projector,
            Some(source.two_body.as_ref()),
        )
    }
    /// The state of the converged `best`. A `projector` (the projected run's) diagonalizes the
    /// density of the natural orbitals as it did the Fock matrices, and its record of the run
    /// becomes the state's [`MeanField::projection`].
    pub(super) fn finish(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        best: Candidate,
        mut workspace: Reservation,
        xc: Option<(&str, f64, f64)>,
        hubbard: Option<(f64, Vec<crate::hubbard::MolecularHubbardReport>)>,
        projector: Option<&Arc<DensityProjector>>,
        two_body: Option<&dyn TwoBody>,
    ) -> Result<MeanField> {
        let m = self.m();
        let h = self.core_operator(method)?;
        let mut natural_occupations = vec![];
        let model_orbitals = if method == SpinRep::Unrestricted {
            let (mut occupations, c) =
                DensityProjector::diagonalize(projector, &best.densities[0] + &best.densities[1])?;
            occupations.reverse();
            natural_occupations = occupations;
            Matrix::from_fn(m, m, |i, j| c[(i, m - 1 - j)])
        } else if method == SpinRep::Spinor {
            Matrix::from_fn(2 * m, 2 * m, |i, j| {
                best.coefficients[0][(i, if j < m { 2 * j } else { 2 * (j - m) + 1 })]
            })
        } else {
            best.coefficients[0].clone()
        };
        let reference_energy = if method == SpinRep::Unrestricted && xc.is_none() {
            let d = vec![
                density(&model_orbitals, particles[0]),
                density(&model_orbitals, particles[1]),
            ];
            let f = match two_body {
                Some(two_body) => fock(two_body, &h, &d, method)?,
                None => fock(self.eri()?.as_ref(), &h, &d, method)?,
            };
            energy(&d, &f, &h, method)
        } else {
            best.energy
        };
        let model_particles = if method == SpinRep::Spinor {
            let n: usize = particles.iter().sum();
            [n.div_ceil(2), n / 2]
        } else {
            particles
        };
        let kramers_pairing = if method == SpinRep::Spinor {
            (0..particles.iter().sum::<usize>() / 2)
                .map(|i| best.energies[0][2 * i + 1] - best.energies[0][2 * i])
                .fold(0f64, f64::max)
        } else {
            0.
        };
        let occupations = match &best.occupations {
            Some(occupations) => occupations.clone(),
            None => {
                let filled: Vec<usize> = match method {
                    SpinRep::Spinor => vec![particles.iter().sum()],
                    SpinRep::Restricted => vec![particles[0]],
                    SpinRep::Unrestricted => particles.to_vec(),
                };
                best.energies
                    .iter()
                    .zip(filled)
                    .map(|(levels, n)| super::occupation::aufbau(levels.len(), n))
                    .collect()
            }
        };
        workspace.shrink_to(
            product(&[2 * m, 2 * m, 16, 24])?
                .checked_add(product(&[options.max_iterations, 128])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let mut state = MeanField {
            method,
            electronic_energy: best.energy,
            reference_energy,
            converged: best.converged,
            iterations: best.history,
            particles: model_particles,
            energies: best.energies,
            coefficients: best.coefficients,
            densities: best.densities,
            occupations,
            aufbau_inversion: best.aufbau_inversion,
            entropy_energy: best.entropy,
            smearing_width: None,
            natural_occupations,
            model_orbitals,
            frame_error: None,
            model: Mutex::new(None),
            kramers_pairing,
            functional: xc.map(|v| v.0.to_string()),
            hartree_energy: xc.map_or(0., |v| v.1),
            xc_energy: xc.map_or(0., |v| v.2),
            hubbard_energy: hubbard.as_ref().map(|v| v.0),
            hubbard: hubbard.map(|v| v.1),
            projection: projector.map(|projector| projector.record()),
            periodic_reference: None,
            _memory: workspace,
        };
        state.fix_frame(self)?;
        Ok(state)
    }
}

impl MolecularIntegrals {
    /// Electronic Hartree-Fock energy of orthonormal-frame spin densities,
    /// which need not be idempotent. Nuclear repulsion is not included.
    pub fn hartree_fock_energy(&self, method: SpinRep, d: &[Matrix]) -> Result<f64> {
        let (h, f) = self.hartree_fock_operators(method, d)?;
        Ok(energy(d, &f, &h, method))
    }
    /// The core operator and the Fock matrices (one per spin channel) of
    /// orthonormal-frame densities, for the collinear methods.
    pub(super) fn hartree_fock_operators(
        &self,
        method: SpinRep,
        d: &[Matrix],
    ) -> Result<(Matrix, Vec<Matrix>)> {
        let m = self.m();
        let channels = if method == SpinRep::Restricted { 1 } else { 2 };
        // A spinor (`ghf`) density is one `2m x 2m` matrix over the two-component basis.
        let spinor = method == SpinRep::Spinor;
        if spinor && (d.len() != 1 || d[0].shape() != (2 * m, 2 * m)) {
            return Err(invalid(
                "spinor Hartree-Fock needs one 2m x 2m density in the molecular basis",
            ));
        }
        if !spinor && (d.len() != channels || d.iter().any(|d| d.shape() != (m, m))) {
            return Err(invalid(
                "Hartree-Fock energy needs collinear spin densities in the molecular basis",
            ));
        }
        let h = self.core_operator(method)?;
        let f = fock(self.eri()?.as_ref(), &h, d, method)?;
        Ok((h, f))
    }
}
impl<R: MolecularReal> MeanField<R> {
    /// Whether some occupation is fractional (Fermi-Dirac occupations of a degenerate or nearly
    /// degenerate frontier) rather than a determinant's 0 or 1.
    pub fn is_ensemble(&self) -> bool {
        !self
            .occupations
            .iter()
            .all(|o| super::occupation::is_integer(o))
    }
}
impl MeanField {
    /// How the state occupies its orbitals, as the run log writes it: `aufbau` (every
    /// occupation 0 or 1), `fractional (Fermi-Dirac, width W Ha, -TS X Ha)` (a Kohn-Sham state
    /// with a degenerate or nearly degenerate frontier), or `not aufbau (inversion X Ha)` when
    /// a level holds more than one below it, `X` Hartree lower (a state a level shift held).
    pub fn occupation_label(&self) -> String {
        match (self.is_ensemble(), self.aufbau_inversion) {
            (_, Some(inversion)) => format!("not aufbau (inversion {inversion:.3e} Ha)"),
            (true, None) => format!(
                "fractional (Fermi-Dirac, width {:.1e} Ha, -TS {:.3e} Ha)",
                self.smearing_width.unwrap_or(0.),
                self.entropy_energy
            ),
            (false, None) => "aufbau".into(),
        }
    }
    /// The electronic Mermin free energy `E - width S` (Hartree; `electronic_energy` when the
    /// occupations are integer).
    pub fn free_energy(&self) -> f64 {
        self.electronic_energy + self.entropy_energy
    }
    /// The total Mermin free energy, nuclear repulsion included (Hartree).
    pub fn total_free_energy(&self, integrals: &MolecularIntegrals) -> f64 {
        self.free_energy() + integrals.nuclear_for(self.particles[0] + self.particles[1])
    }
    /// An error for a consumer that needs a determinant (`what` names it) when the state is an
    /// ensemble; `Ok` otherwise.
    pub fn require_determinant(&self, what: &str) -> Result<()> {
        if self.is_ensemble() {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "{what} needs an integer-occupation reference, and this Kohn-Sham state has \
                 fractional occupations (a degenerate or nearly degenerate frontier shell, \
                 Fermi-Dirac with one Fermi level per spin); request the spin state explicitly \
                 instead: initial magnetic moments or unrestricted=True"
            )));
        }
        Ok(())
    }
    /// Electrons per orbital of each channel, in the order of `energies`: 0 to 2 for a
    /// spin-restricted channel, 0 to 1 otherwise (the ASE convention).
    pub fn occupation_numbers(&self) -> Vec<Vec<f64>> {
        let degeneracy = if self.method == SpinRep::Restricted {
            2.
        } else {
            1.
        };
        self.occupations
            .iter()
            .map(|o| o.iter().map(|f| degeneracy * f).collect())
            .collect()
    }
    pub fn has_model(&self) -> bool {
        self.model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
    /// The one- and two-body tensors of the model over `orbitals` (columns over the orthonormal
    /// frame; spin-blocked rows for a spinor reference). `bloch` describes Bloch `orbitals`: the
    /// two-body elements their crystal momenta forbid are not computed.
    pub(super) fn model_tensors(
        &self,
        integrals: &MolecularIntegrals,
        orbitals: &Matrix,
        bloch: Option<&BlochBasis>,
    ) -> Result<(mandacaru_math::Buffer<C64>, crate::two_body::TwoBody)> {
        let ctx = &integrals.context;
        let m = integrals.m();
        let n = orbitals.ncols();
        let eri = integrals.eri()?;
        let h = integrals.core_operator(self.method)?;
        let transformed = orbitals.adjoint() * h * orbitals;
        let mut one = ctx.allocate::<C64>(product(&[n, n])?)?;
        for i in 0..n {
            for j in 0..n {
                one.as_mut_slice()[i * n + j] = transformed[(i, j)];
            }
        }
        let two = if self.method == SpinRep::Spinor {
            let momentum = bloch.map(|b| b.blocks(orbitals)).transpose()?;
            let mut out = ctx.allocate::<C64>(product(&[n, n, n, n])?)?;
            for alpha in 0..2 {
                for beta in 0..2 {
                    let ca = orbitals.rows(alpha * m, m).into_owned();
                    let cb = orbitals.rows(beta * m, m).into_owned();
                    let coefficients = [&ca, &cb, &ca, &cb];
                    let block = match &momentum {
                        Some(blocks) => transform::four_in_blocks(ctx, &eri, coefficients, blocks)?,
                        None => transform::four(ctx, &eri, coefficients)?,
                    };
                    for (a, b) in out.as_mut_slice().iter_mut().zip(block.as_slice()) {
                        *a += b;
                    }
                }
            }
            crate::two_body::TwoBody::from_dense(n, out)?
        } else {
            match bloch {
                Some(bloch) => bloch.two_electron(ctx, &eri, orbitals)?,
                None => transform::two_electron(ctx, &eri, orbitals)?,
            }
        };
        Ok((one, two))
    }
    pub(super) fn build_model_from_orbitals(
        &self,
        integrals: &MolecularIntegrals,
        orbitals: &Matrix,
        bloch: Option<&BlochBasis>,
    ) -> Result<Model> {
        let ctx = &integrals.context;
        let n = orbitals.ncols();
        let (one, two) = self.model_tensors(integrals, orbitals, bloch)?;
        let n_spatial = if self.method == SpinRep::Spinor {
            n / 2
        } else {
            n
        };
        let mut model = Model::with_two(
            ctx,
            n_spatial,
            self.particles,
            one,
            two,
            integrals.nuclear_for(self.particles[0] + self.particles[1]),
            self.method == SpinRep::Spinor,
        )?;
        model.exchange_madelung = integrals.exchange_madelung()?;
        Ok(model)
    }

    pub fn model(&self, integrals: &MolecularIntegrals) -> Result<Arc<Model>> {
        integrals.require_hartree_fock_core()?;
        self.require_frame()?;
        let mut cache = self.model.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(model) = cache.as_ref() {
            return Ok(model.clone());
        }
        let model = self.build_model_from_orbitals(integrals, &self.model_orbitals, None)?;
        let model = Arc::new(model);
        *cache = Some(model.clone());
        Ok(model)
    }
}

impl MeanField {
    /// The state vector of this reference in its model frame under `mapping`: the reference
    /// determinant of a restricted state; for an unrestricted one, every determinant of the
    /// `2m` model spin orbitals weighted by the product of the two spins' overlap determinants
    /// with the occupied spin orbitals.
    pub fn reference_state(
        &self,
        integrals: &MolecularIntegrals,
        mapping: &str,
    ) -> Result<mandacaru_math::Buffer<C64>> {
        let m = integrals.m();
        let particles = self.particles;
        let encoding = mandacaru_algebra::Encoding::new(mapping, 2 * m, particles)?;
        let mut state = integrals.context.allocate::<C64>(
            1usize
                .checked_shl(encoding.n_qubits() as u32)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        if self.method != SpinRep::Unrestricted {
            state.as_mut_slice()[encoding.reference() as usize] = C64::new(1., 0.);
            return Ok(state);
        }
        let occupation_encoding =
            mandacaru_algebra::Encoding::new("jordan_wigner", 2 * m, particles)?;
        let basis = mandacaru_algebra::Basis::new(&integrals.context, &occupation_encoding, true)?;
        let rotations: Vec<_> = self
            .coefficients
            .iter()
            .map(|c| self.model_orbitals.adjoint() * c)
            .collect();
        for &occupation in basis.indices.as_slice() {
            let mut amplitude = C64::new(1., 0.);
            for spin in 0..2 {
                let occupied: Vec<_> = (0..m)
                    .filter(|&i| occupation & (1u64 << (2 * m - 1 - spin * m - i)) != 0)
                    .collect();
                let determinant =
                    nalgebra::DMatrix::from_fn(particles[spin], particles[spin], |i, j| {
                        rotations[spin][(occupied[i], j)]
                    })
                    .determinant();
                amplitude *= determinant;
            }
            state.as_mut_slice()[encoding.encode(occupation) as usize] = amplitude;
        }
        Ok(state)
    }

    /// The one-body density of each spin in the model frame, `(2m, 2m)` row-major.
    pub fn model_rdm(&self, integrals: &MolecularIntegrals) -> Result<mandacaru_math::Buffer<C64>> {
        let m = integrals.m();
        let _work = integrals
            .context
            .reserve(mandacaru_math::product(&[m, m, 16, 8])?)?;
        let mut out = integrals
            .context
            .allocate::<C64>(mandacaru_math::product(&[2 * m, 2 * m])?)?;
        if self.densities.len() == 1 && self.densities[0].nrows() == 2 * m {
            let transformed =
                self.model_orbitals.adjoint() * &self.densities[0] * &self.model_orbitals;
            for p in 0..2 * m {
                for q in 0..2 * m {
                    out.as_mut_slice()[p * 2 * m + q] = transformed[(p, q)];
                }
            }
            return Ok(out);
        }
        for spin in 0..2 {
            let density = &self.densities[if self.densities.len() == 1 { 0 } else { spin }];
            let transformed = self.model_orbitals.adjoint() * density * &self.model_orbitals;
            for p in 0..m {
                for q in 0..m {
                    out.as_mut_slice()[(spin * m + p) * 2 * m + spin * m + q] = transformed[(p, q)];
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A candidate that stopped with `residual`, at `energy`, converged or not; no orbitals (the
    /// selection reads only these).
    fn candidate(energy: f64, residual: Option<f64>, converged: bool) -> Candidate {
        Candidate {
            energy,
            converged,
            history: residual
                .into_iter()
                .map(|residual| Iteration {
                    iteration: 1,
                    energy,
                    delta: None,
                    residual,
                })
                .collect(),
            coefficients: vec![],
            densities: vec![],
            energies: vec![],
            unstable_pair: None,
            occupations: None,
            aufbau_inversion: None,
            entropy: 0.,
        }
    }

    /// The selection that the Hartree-Fock, Kohn-Sham and spinor Kohn-Sham multi-start SCFs share
    /// (`Candidate::beats`): a converged candidate first, then the lower energy among converged
    /// ones (1e-12 margin) and the smaller final residual among unconverged ones, residuals
    /// below the tolerance counting as equal (then the lower energy).
    #[test]
    fn selection_prefers_converged_then_energy_then_residual() {
        let tolerance = 1e-9;
        let oscillating = candidate(-2.74, Some(5e-3), false);
        let stationary = candidate(-2.70, Some(1e-12), false);
        assert!(
            stationary.beats(&oscillating, tolerance) && !oscillating.beats(&stationary, tolerance)
        );
        let converged = candidate(-2.60, Some(1e-13), true);
        assert!(
            converged.beats(&oscillating, tolerance) && !oscillating.beats(&converged, tolerance)
        );
        let lower = candidate(-2.65, Some(1e-14), true);
        assert!(lower.beats(&converged, tolerance) && !converged.beats(&lower, tolerance));
        let tied = candidate(-2.60 - 1e-13, Some(1e-14), true);
        assert!(!tied.beats(&converged, tolerance) && !converged.beats(&tied, tolerance));
        let none = candidate(-3., None, false);
        assert!(oscillating.beats(&none, tolerance) && !none.beats(&oscillating, tolerance));
        // Two stationary points below the tolerance: the rounding of the last step does not
        // decide, the energy does (a symmetric saddle at 1e-16 against the minimum at 2e-15).
        let saddle = candidate(-1.0355, Some(1.7e-16), false);
        let minimum = candidate(-1.1136, Some(2.2e-15), false);
        assert!(minimum.beats(&saddle, tolerance) && !saddle.beats(&minimum, tolerance));
        // An unreachable tolerance does not make the rounding of the last step a criterion.
        assert!(minimum.beats(&saddle, 1e-30) && !saddle.beats(&minimum, 1e-30));
    }

    /// A real 2 x 2 matrix.
    fn real(rows: [[f64; 2]; 2]) -> Matrix {
        Matrix::from_fn(2, 2, |i, j| C64::new(rows[i][j], 0.))
    }

    /// A real 4 x 4 Fock matrix with the diagonal `(p, p + 1, p + 2, p + 3)` and `q` along the
    /// first row and column. Against the density of [`reference_density`] its commutator
    /// (`q` below the diagonal, `-q` above) is a function of `q` alone, of norm `sqrt 2 |q|`:
    /// the errors of a window are the vectors `q`, and the Fock matrices differ by the diagonal.
    fn fock_with_error(p: f64, q: [f64; 3]) -> Matrix {
        Matrix::from_fn(4, 4, |i, j| {
            C64::new(
                match (i, j) {
                    (i, j) if i == j => p + i as f64,
                    (0, j) => q[j - 1],
                    (i, 0) => q[i - 1],
                    _ => 0.,
                },
                0.,
            )
        })
    }

    /// The density `diag(1, 0, 0, 0)`.
    fn reference_density() -> Matrix {
        Matrix::from_fn(4, 4, |i, j| C64::new(f64::from(i == 0 && j == 0), 0.))
    }

    /// The stored errors `q` of a window of Focks, each a single-channel set of one matrix.
    fn window(errors: &[f64]) -> Diis {
        Diis {
            focks: vec![],
            errors: errors
                .iter()
                .map(|q| vec![real([[0., -q], [*q, 0.]])])
                .collect(),
        }
    }

    /// The accuracy guard on weights themselves: two stored errors that agree to `1e-9` make the
    /// Pulay matrix singular to rounding, and the weights `+-1e9` that an inaccurate solve of it
    /// returns give a combined error (here 2) above the smallest stored one (1). That is not a
    /// minimizer and is refused, however the weights look; a combined error below the smallest
    /// stored one, and the weights that pick the smallest one alone, are accepted.
    #[test]
    fn extrapolation_refuses_weights_that_do_not_minimize_the_error() {
        let stored = window(&[1., 1. + 1e-9, 3.]);
        assert!(!stored.minimizes(&[1e9, -1e9, 1.]));
        assert!(!stored.minimizes(&[f64::NAN, 0., 1.]));
        assert!(stored.minimizes(&[1., 0., 0.]));
        let pair = window(&[1., -3.]);
        assert!(pair.minimizes(&[0.75, 0.25]));
        assert!(!pair.minimizes(&[0.25, 0.75]));
    }

    /// Two stored errors that do not overlap (`(1, 0, 0)` and `(0, 2, 0)`) give the Pulay weights
    /// `(4/5, 1/5)` (`B = diag(2, 8)`, `w` proportional to `1 / B`), and the extrapolated Fock
    /// is `4/5 F_1 + 1/5 F_2`: a window with no null direction is extrapolated with the weights
    /// of the plain equations.
    #[test]
    fn extrapolation_of_a_well_conditioned_window_keeps_its_weights() {
        let d = reference_density();
        let (first, second) = (
            fock_with_error(1., [1., 0., 0.]),
            fock_with_error(3., [0., 2., 0.]),
        );
        let mut diis = Diis::new();
        let latest = diis.extrapolate(std::slice::from_ref(&first), std::slice::from_ref(&d));
        assert_eq!(latest[0], first);
        let mixed = diis.extrapolate(std::slice::from_ref(&second), std::slice::from_ref(&d));
        let want = &first * C64::new(0.8, 0.) + &second * C64::new(0.2, 0.);
        assert!((&mixed[0] - &want).norm() < 1e-12, "{}", mixed[0]);
        let weights = diis.weights().unwrap();
        assert!((weights[0] - 0.8).abs() < 1e-12 && (weights[1] - 0.2).abs() < 1e-12);
        assert_eq!(diis.errors.len(), 2);
    }

    /// Stored errors equal to the bit leave a null direction `(1, -1, 0)` of the Gram matrix with
    /// no weight sum: the error is the same whatever the split between the two, and the solve
    /// takes the split of least norm, one half each, instead of following the direction. The
    /// third, independent error then gives the weights `(2/5, 2/5, 1/5)` (`B = diag-block((2, 2;
    /// 2, 2), 8)`, the error `2 s^2 + 8 (1 - s)^2` of `s = w_1 + w_2` is least at `4/5`). The
    /// window keeps both duplicates.
    #[test]
    fn extrapolation_of_duplicate_errors_splits_their_weight_evenly() {
        let d = reference_density();
        let mut diis = Diis::new();
        let focks = [
            fock_with_error(1., [1., 0., 0.]),
            fock_with_error(3., [1., 0., 0.]),
            fock_with_error(7., [0., 2., 0.]),
        ];
        let out: Vec<_> = focks
            .iter()
            .map(|f| diis.extrapolate(std::slice::from_ref(f), std::slice::from_ref(&d)))
            .collect();
        let half = (&focks[0] + &focks[1]) * C64::new(0.5, 0.);
        assert!((&out[1][0] - &half).norm() < 1e-12, "{}", out[1][0]);
        let weights = diis.weights().unwrap();
        for (w, want) in weights.iter().zip([0.4, 0.4, 0.2]) {
            assert!((w - want).abs() < 1e-12, "{weights:?}");
        }
        assert_eq!(diis.errors.len(), 3);
    }

    /// The bound on the weights of a window of `n` stored errors that `Diis::weights` documents,
    /// `8/3 (n + 1) sqrt(n / PULAY_TRUNCATION)`.
    fn weight_bound(n: usize) -> f64 {
        8. / 3. * (n as f64 + 1.) * (n as f64 / <f64 as MolecularReal>::PULAY_TRUNCATION).sqrt()
    }

    /// The same three Focks, errors `(1, 0, 0)`, `(1 + a, a / 2, 0)` and `(0, 0, 1)`, for stored
    /// error offsets `a` from `1e-2` down to one unit in the last place of 1. The first two are
    /// nearly parallel, at an angle of about `a / 2`, and their difference is a mode of the
    /// Pulay system of size `0.26 a^2` (`0.16 a^2` with the third error), above the cutoff
    /// from `a` of about `2e-6`. Two regimes, at the second step (two errors):
    /// - `a >= 1e-5`, the mode above the cutoff: the solve is the minimizer of the kept modes,
    ///   with large weights because the two errors differ little (the exact ones,
    ///   `1 + 1 / (1.25 a)` and `-1 / (1.25 a)`, `-800` on the second at `a = 1e-3`, for
    ///   `a >= 1e-3`);
    /// - `a <= 1e-7`: the mode dropped and the weights, about one half each, accepted.
    ///
    /// At the third step (an orthogonal error added) the weights are bounded by `weight_bound`
    /// in every regime. Every step after the first is accepted and its Fock is the combination
    /// of weights that minimize the error.
    #[test]
    fn extrapolation_of_near_parallel_errors_keeps_its_weights_bounded() {
        let d = reference_density();
        for a in OFFSETS {
            let focks = [
                fock_with_error(1., [1., 0., 0.]),
                fock_with_error(2., [1. + a, 0.5 * a, 0.]),
                fock_with_error(4., [0., 0., 1.]),
            ];
            let mut diis = Diis::new();
            for (step, f) in focks.iter().enumerate() {
                let out = diis.extrapolate(std::slice::from_ref(f), std::slice::from_ref(&d));
                let refused = step == 0;
                let Some(weights) = diis.weights() else {
                    assert!(refused, "offset {a:e}, step {step}: no weights");
                    assert_eq!(out[0], *f, "offset {a:e}, step {step}");
                    continue;
                };
                assert!(!refused, "offset {a:e}, step {step}: {weights:?}");
                let bound = weight_bound(diis.errors.len());
                assert!(
                    weights.iter().all(|w| w.abs() <= bound),
                    "offset {a:e}, step {step}: {weights:?}"
                );
                if a <= 1e-7 {
                    assert!(
                        weights.iter().all(|w| w.abs() < 10.),
                        "offset {a:e}, step {step}: {weights:?}"
                    );
                }
                assert!(diis.minimizes(&weights), "offset {a:e}, step {step}");
                let mixed = diis
                    .focks
                    .iter()
                    .zip(&weights)
                    .fold(Matrix::zeros(4, 4), |sum, (f, w)| {
                        sum + &f[0] * C64::new(*w, 0.)
                    });
                assert!(
                    (&out[0] - &mixed).norm() < 1e-9,
                    "offset {a:e}, step {step}"
                );
                if step == 1 && a >= 1e-3 {
                    let null = -1. / (1.25 * a);
                    assert!((weights[1] - null).abs() < 1e-6 * null.abs(), "{weights:?}");
                }
            }
            assert_eq!(
                diis.errors.len(),
                3,
                "offset {a:e}: the window keeps its vectors"
            );
        }
    }

    /// Three parallel stored errors of norms 1, 2 and 3 (`(1, 0, 0)`, `(2, 0, 0)`, `(3, 0, 0)`)
    /// have the null direction `(1, -2, 1)` and a zero-error minimizer for every point of the
    /// line it spans. The solve takes the point of least `sum |e_i|^2 w_i^2`, the minimum norm
    /// of the normalized variables `|e_i| w_i`: the weights `(21, -3, -5) / 13`, not the
    /// `(4/3, 1/3, -2/3)` of the least `sum w_i^2`. The extrapolated Fock is their combination.
    #[test]
    fn extrapolation_of_parallel_errors_of_unequal_norm_minimizes_in_the_normalized_variables() {
        let d = reference_density();
        let mut diis = Diis::new();
        let focks = [
            fock_with_error(1., [1., 0., 0.]),
            fock_with_error(3., [2., 0., 0.]),
            fock_with_error(7., [3., 0., 0.]),
        ];
        let out: Vec<_> = focks
            .iter()
            .map(|f| diis.extrapolate(std::slice::from_ref(f), std::slice::from_ref(&d)))
            .collect();
        let weights = diis.weights().unwrap();
        for (w, want) in weights.iter().zip([21. / 13., -3. / 13., -5. / 13.]) {
            assert!((w - want).abs() < 1e-9, "{weights:?}");
        }
        let want = focks
            .iter()
            .zip(&weights)
            .fold(Matrix::zeros(4, 4), |sum, (f, w)| {
                sum + f * C64::new(*w, 0.)
            });
        assert!((&out[2][0] - &want).norm() < 1e-9, "{}", out[2][0]);
    }

    /// The stored error offsets of the near-parallel sweep: the mode of the first two errors is
    /// above the cutoff from `1e-2` down to `1e-5`, below it from `1e-7` down to one unit in
    /// the last place of 1.
    const OFFSETS: [f64; 8] = [1e-2, 1e-3, 1e-4, 1e-5, 1e-7, 1e-9, 1e-11, f64::EPSILON];
}
