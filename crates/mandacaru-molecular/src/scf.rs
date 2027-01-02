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
use mandacaru_math::storage::Precision;
use mandacaru_math::C64;
use mandacaru_math::{product, Reservation, Result};
use mandacaru_models::spin::SpinRep;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use std::sync::{Arc, Mutex};

/// A complex matrix of the calculation's scalar.
type Matrix<R = f64> = DMatrix<Complex<R>>;
/// The refusal of a mean-field request: an unknown method name or invalid controls.
const INVALID_SCF: &str = "invalid SCF method, occupation, iteration budget or tolerance";
/// Multi-level integration-grid SCF strategy for `NAO`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MultigridScf {
    /// Automatic policy (default): activates 2-level FAS `VCycle` (`L2 <-> L0`) whenever
    /// `integration_level == 2` (both molecules and crystals), and stays single-level on `L0`/`L1`.
    #[default]
    Auto,
    /// Standard single-level SCF directly on the requested `integration_level`.
    Off,
    /// One-way Cascadic Multigrid (`L0 -> L_target`): pre-converge on `integration_level = 0`
    /// sharing the same built `Basis`, drop `L0`, then converge tightly on `L_target`.
    Cascadic,
    /// Two-level Full Approximation Scheme (FAS) Defect-Correction V-Cycle (`L_target <-> L0`):
    /// alternate exact fine-grid Fock defect evaluations `Delta_F = F_f[D] - F_c[D]` with cheap
    /// coarse-grid solves of `(F_c[D] + Delta_F) C = S_f C E` until the fine grid converges.
    VCycle,
}

impl MultigridScf {
    pub fn parse(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" | "default" => Ok(Self::Auto),
            "off" | "none" | "false" | "single" => Ok(Self::Off),
            "cascadic" | "fmg" | "nested" => Ok(Self::Cascadic),
            "vcycle" | "v-cycle" | "v_cycle" | "fas" => Ok(Self::VCycle),
            other => Err(invalid(format!(
                "unknown multigrid_scf mode '{other}' (expected 'auto', 'off', 'cascadic', or 'vcycle')"
            ))),
        }
    }

    /// Resolve `Auto` to a concrete strategy for `target_level` (`VCycle` on `L2`, `Off` otherwise).
    pub fn resolve(self, target_level: u8) -> Self {
        match self {
            Self::Auto => {
                if target_level >= 2 {
                    Self::VCycle
                } else {
                    Self::Off
                }
            }
            other => other,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
            Self::Cascadic => "cascadic",
            Self::VCycle => "vcycle",
        }
    }
}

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
/// The thresholds float32 put above the ones asked for, `(asked, used)`, for the run log; both
/// `None` in float64.
#[derive(Clone, Copy, Debug, Default)]
pub struct Raised<R = f64> {
    /// The residual threshold of the SCF.
    pub residual: Option<(R, R)>,
    /// What a requested multigrid mode did (`None` when none was requested).
    pub multigrid: Option<MultigridNote>,
}
/// The run log's account of an explicit `multigrid_scf` request: the mode, the Fock builds it
/// made on each grid and, when the mode could not run or cannot gain, why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultigridNote {
    pub mode: &'static str,
    /// Fock builds of the target grid and of the level-0 grid inside the multigrid cycle
    /// (both zero when it did not run).
    pub target: usize,
    pub coarse: usize,
    pub reason: Option<&'static str>,
}
impl MultigridNote {
    pub fn not_run(mode: &'static str, reason: &'static str) -> Self {
        Self {
            mode,
            target: 0,
            coarse: 0,
            reason: Some(reason),
        }
    }
    pub fn line(&self) -> String {
        let reason = self.reason.map_or(String::new(), |r| format!("; {r}"));
        if self.target == 0 && self.coarse == 0 {
            format!("{} not run{reason}", self.mode)
        } else if self.target == 0 {
            format!(
                "{}: {} level-0 Fock builds, then DIIS on the target grid{reason}",
                self.mode, self.coarse
            )
        } else {
            format!(
                "{}: {} target-grid and {} level-0 Fock builds{reason}",
                self.mode, self.target, self.coarse
            )
        }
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
    /// float32: what was put above the thresholds asked for.
    pub raised: Raised<R>,
    /// Hartree by which an occupied level lies above an empty one when the Kohn-Sham state
    /// is not aufbau (a near-degenerate frontier off a symmetry axis); `None` when it is.
    pub aufbau_inversion: Option<R>,
    pub natural_occupations: Vec<R>,
    pub model_orbitals: Matrix<R>,
    /// Why the degenerate clusters of `model_orbitals` could not be put into a deterministic
    /// frame ([`super::frame`]); a model or active space built on them refuses.
    pub(super) frame_error: Option<String>,
    /// Whether `model_orbitals` was put into the point-group-adapted frame rather than the
    /// lab-frame operator gauge (analytic frame response is unavailable for adapted frames).
    pub(super) frame_adapted: bool,
    /// A degenerate cluster of a supercell's orbitals that no periodic operator separated
    /// ([`Self::fix_frame`]).
    pub(super) frame_unresolved: bool,
    model: Mutex<Option<Arc<Model<R>>>>,
    pub kramers_pairing: R,
    pub functional: Option<String>,
    pub hartree_energy: R,
    pub xc_energy: R,
    pub hubbard_energy: Option<R>,
    pub hubbard: Option<Vec<crate::hubbard::MolecularHubbardReport>>,
    /// The point group the density was projected onto (`ScfOptions::symmetrize`); `None` when the
    /// SCF did not project. The one record of the group, which the run log reports.
    pub projection: Option<ProjectionGroup>,
    /// The point-group wedge of the integration grid a Kohn-Sham SCF swept (`NAO`, whose
    /// `symmetrize` projects no density); `None` when every sweep covered the whole grid.
    pub grid_wedge: Option<crate::atom_centered::groups::GroupSummary>,
    pub(crate) periodic_reference: Option<Arc<super::periodic::paw::PeriodicReference<R>>>,
    /// Implicit continuum solvation summary (present when solved with `solvent=...` on `NAO`).
    pub solvation: Option<mandacaru_periodic::solvation::SolvationState>,
    /// Self-Interaction Correction summary (present when solved with `sic=...` on `NAO`).
    pub sic: Option<crate::sic::SicReport>,
    _memory: Reservation,
}
pub(super) fn density<R: MolecularReal>(c: &Matrix<R>, n: usize) -> Matrix<R> {
    let occupied = c.columns(0, n);
    occupied * occupied.adjoint()
}
/// `solve` of the Fock matrix `f` as passed; when the eigensolver refuses it, of its Hermitian
/// part. A device's products sum in another order than the conjugate element, and the SCF's
/// extrapolation can carry that rounding past what the eigensolver accepts. A matrix it accepts
/// is solved unchanged.
pub(crate) fn solve_fock<R: MolecularReal, T>(
    f: Matrix<R>,
    solve: impl Fn(Matrix<R>) -> Result<T>,
) -> Result<T> {
    solve(f.clone()).or_else(|_| solve(hermitian(f)))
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
        let (mut j, mut k) = jk(base, m, d);
        for (weight, factor) in correction.iter() {
            R::add_pair_jk(factor, weight, d, &mut j, &mut k);
        }
        return (j, k);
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
    if let Eri::Signed {
        positive, negative, ..
    } = eri
    {
        let (mut j, mut k) = real_jk(positive, m, d);
        for factor in negative {
            let (jn, kn) = column_terms(factor, d);
            j -= jn;
            k -= kn;
        }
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
    // The leaves are lifted into the scalar of the calculation (rounded once from their float64
    // storage) and every trace, projection and product is formed in it.
    correction.add_real_jk_in(d, j, k);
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
        self.push(f, errors);
    }
    /// The Pulay combination of the stored values of any fixed-point iteration: `values` is the
    /// newest iterate, `errors` its distance from a solution (the amplitude equations use the
    /// change of the sweep); the newest iterate itself when the window gives no weights.
    pub(super) fn mix(&mut self, values: &[Matrix<R>], errors: Vec<Matrix<R>>) -> Vec<Matrix<R>> {
        self.push(values, errors);
        let Some(weights) = self.weights() else {
            return values.to_vec();
        };
        (0..values.len())
            .map(|block| {
                self.focks
                    .iter()
                    .zip(&weights)
                    .map(|(f, w)| &f[block] * Complex::new(*w, R::ZERO))
                    .fold(
                        Matrix::<R>::zeros(values[block].nrows(), values[block].ncols()),
                        |a, b| a + b,
                    )
            })
            .collect()
    }
    /// Store an iterate and its error as the newest of the window of 8.
    fn push(&mut self, f: &[Matrix<R>], errors: Vec<Matrix<R>>) {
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
        // The solve is `mandacaru_math::pulay::pulay_weights`: the LU of float64 (bound `1e12`)
        // or the minimum-norm solve, by `PULAY_MINIMUM_NORM`; `minimizes` is guard (2).
        mandacaru_math::pulay::pulay_weights(
            &self.gram(),
            R::PULAY_MINIMUM_NORM,
            R::PULAY_TRUNCATION,
            |weights| self.minimizes(weights),
        )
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
/// A converged determinant that a level shift holds above an empty level: the orbitals its
/// `density` spans are put first (levels along), since every response takes the first `n` columns
/// as the occupied ones. Returns by how much the highest occupied level lies above the lowest
/// empty one; `None`, with nothing moved, for an aufbau state.
fn occupied_first<R: MolecularReal>(
    c: &mut Matrix<R>,
    levels: &mut [R],
    density: &Matrix<R>,
    n: usize,
) -> Option<R> {
    let held = density * &*c;
    let (occupied, empty): (Vec<usize>, Vec<usize>) =
        (0..c.ncols()).partition(|&k| c.column(k).dotc(&held.column(k)).re > R::constant(0.5));
    if occupied.len() != n || occupied.iter().copied().eq(0..n) {
        return None;
    }
    let inversion = levels[*occupied.last()?] - levels[*empty.first()?];
    let order: Vec<usize> = occupied.into_iter().chain(empty).collect();
    let (columns, values) = (c.clone(), levels.to_vec());
    for (to, &from) in order.iter().enumerate() {
        c.set_column(to, &columns.column(from));
        levels[to] = values[from];
    }
    Some(inversion)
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
    let (resolved_residual, resolved_energy) = integrals.scf_resolution();
    let residual_tolerance = tolerance.larger(resolved_residual);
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
        integrals.context.check_cancelled()?;
        let f = {
            let _stage = integrals.context.stage("Fock build");
            fock(source.two_body.as_ref(), h, &d, method)?
        };
        let current = energy(&d, &f, h, method);
        if !current.is_finite_value() {
            return Err(mandacaru_math::Error::Kernel("nonfinite SCF energy".into()));
        }
        // The energy the scalar cannot resolve at this size (zero in float64).
        let unresolved = resolved_energy * current.mag();
        // A commutator of matrices whose elements carry core energies has their rounding: for a
        // heavy atom in float32 the residual floor is a quarter of the energy's, above the fixed
        // one from about 130 Ha of total energy on. float64 keeps the threshold as it was.
        let residual_tolerance = if std::mem::size_of::<R>() == 4 {
            integrals.residual_threshold(tolerance, current)
        } else {
            residual_tolerance
        };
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
        integrals.context.report(|| {
            mandacaru_math::progress::Progress::new("scf")
                .count("iteration", iteration)
                .energy("energy", current.report())
                .energy_if("delta", delta.map(|d| d.report()))
                .number("residual", residual.report())
        });
        d = next;
        previous = Some(current);
        if delta.is_some_and(|de: R| de.mag() < tolerance.larger(unresolved))
            && residual < residual_tolerance
            && gradient < residual_tolerance
            && asymmetry
                < R::constant(options.tolerance.max(symmetrize::SYMMETRIZE_TOLERANCE))
                    .larger(resolved_residual)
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
    let mut aufbau_inversion: Option<R> = None;
    if method == SpinRep::Unrestricted && converged {
        for (spin, (c, levels)) in c.iter_mut().zip(&mut energies).enumerate() {
            if let Some(inversion) = occupied_first(c, levels, &d[spin], occupations[spin]) {
                aufbau_inversion =
                    Some(aufbau_inversion.map_or(inversion, |a| a.larger(inversion)));
            }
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
        aufbau_inversion,
        entropy: R::ZERO,
    };
    if let Some(session) = session {
        session.exit(&candidate);
    }
    Ok(candidate)
}
impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The Hermitian part of a Fock matrix of the stored samples: a matrix formed from float32
    /// samples is Hermitian to float32 rounding only, which the eigensolver of a wider scalar
    /// would refuse. Float64 samples give exactly the matrix passed.
    pub(crate) fn fock_hermitian(&self, f: Matrix<R>) -> Matrix<R> {
        match self.precision() {
            Precision::Float64 => f,
            Precision::Float32 => hermitian(f),
        }
    }
    /// The energy per unit of its size within which two evaluations of one state agree
    /// ([`MolecularReal::STATE_ENERGY_ULPS`]), that of float32 when the orbital samples are
    /// stored in float32 under a wider arithmetic.
    pub(crate) fn state_energy_resolution(&self) -> R {
        let own = R::STATE_ENERGY_ULPS * R::EPS;
        match self.precision() {
            Precision::Float64 => own,
            Precision::Float32 => own.larger(R::constant(f64::from(
                <f32 as MolecularReal>::STATE_ENERGY_ULPS * <f32 as mandacaru_math::Real>::EPS,
            ))),
        }
    }
    /// What an SCF on these integrals cannot resolve: the density and orbital-gradient change
    /// (Hartree-scale) below which a threshold is met at it, and the energy per unit of its size.
    /// Those of the scalar `R`, and those of float32 when the orbital samples (and so every
    /// density, potential and Poisson solve built from them) are stored in float32 under a wider
    /// arithmetic; zero for float64 samples in float64.
    /// The residual threshold of a float32 SCF at an energy of this size: the one asked for,
    /// the fixed floor, or a quarter of the energy's floor (the rounding of a commutator of
    /// matrices that carry core energies), whichever is largest.
    pub(crate) fn residual_threshold(&self, asked: R, energy: R) -> R {
        let (residual, per_energy) = self.scf_resolution();
        asked
            .larger(residual)
            .larger(R::constant(0.25) * (per_energy * energy.mag()))
    }

    /// The residual threshold of a Kohn-Sham SCF at an energy of this size: the one asked for
    /// or the fixed floor, and in float32 also one rounding unit of the energy (the orbital
    /// gradient of a Fock matrix with core energies carries noise of a fraction of that unit:
    /// 6e-5 to 9e-5 Ha at the 2584 Ha of HBr, against a fixed floor of 3e-5).
    pub(crate) fn kohn_sham_threshold(&self, asked: R, energy: R) -> R {
        let floor = asked.larger(self.scf_resolution().0);
        if std::mem::size_of::<R>() != 4 {
            return floor;
        }
        floor.larger(R::EPS * energy.mag())
    }

    /// `(asked, used)` when the float32 threshold is above the one asked for.
    pub(crate) fn raised_residual(&self, tolerance: f64, energy: R) -> Option<(R, R)> {
        if std::mem::size_of::<R>() != 4 {
            return None;
        }
        let asked = R::constant(tolerance);
        let used = self.residual_threshold(asked, energy);
        (used > asked).then_some((asked, used))
    }

    pub(crate) fn scf_resolution(&self) -> (R, R) {
        let own = (R::SCF_RESIDUAL_FLOOR, R::SCF_ENERGY_ULPS * R::EPS);
        match self.precision() {
            Precision::Float64 => own,
            Precision::Float32 => (
                own.0.larger(R::constant(f64::from(
                    <f32 as MolecularReal>::SCF_RESIDUAL_FLOOR,
                ))),
                own.1.larger(R::constant(f64::from(
                    <f32 as MolecularReal>::SCF_ENERGY_ULPS * <f32 as mandacaru_math::Real>::EPS,
                ))),
            ),
        }
    }
}
mod checkpoint;
mod convert;
pub(crate) mod diagnostics;
mod driver;
pub(crate) mod eigen;
pub(crate) mod linalg;
pub(crate) mod mixer;
mod stability;
mod symmetrize;
use stability::{
    follow_instabilities, lowest_mode, second_order_descent, shifted_descent, HESSIAN_TOLERANCE,
    SETTLE_ITERATIONS, SETTLE_SHIFT,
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
}
impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The state of the converged `best`. A `projector` (the projected run's) diagonalizes the
    /// density of the natural orbitals as it did the Fock matrices, and its record of the run
    /// becomes the state's [`MeanField::projection`].
    pub(super) fn finish(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        best: Candidate<R>,
        workspace: Reservation,
        xc: Option<(&str, R, R)>,
        hubbard: Option<(R, Vec<crate::hubbard::MolecularHubbardReport>)>,
        projector: Option<&Arc<DensityProjector<R>>>,
        two_body: Option<&dyn TwoBody<R>>,
    ) -> Result<MeanField<R>> {
        self.finish_framed(
            method, particles, options, best, workspace, xc, hubbard, projector, two_body, true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_framed(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        best: Candidate<R>,
        mut workspace: Reservation,
        xc: Option<(&str, R, R)>,
        hubbard: Option<(R, Vec<crate::hubbard::MolecularHubbardReport>)>,
        projector: Option<&Arc<DensityProjector<R>>>,
        two_body: Option<&dyn TwoBody<R>>,
        fix_frame: bool,
    ) -> Result<MeanField<R>> {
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
                None => fock(R::whole_eri(self)?.as_ref(), &h, &d, method)?,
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
                .fold(R::ZERO, R::larger)
        } else {
            R::ZERO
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
        let mat_dim = if method == SpinRep::Spinor { 2 * m } else { m };
        let mat_channels = if method == SpinRep::Unrestricted {
            2
        } else {
            1
        };
        workspace.shrink_to(
            product(&[
                mat_dim,
                mat_dim,
                2 * std::mem::size_of::<R>(),
                6 * mat_channels,
            ])?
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
            raised: Raised {
                residual: match xc {
                    None => self.raised_residual(options.tolerance, best.energy),
                    Some(_) => {
                        let asked = R::constant(options.tolerance);
                        let used = self.kohn_sham_threshold(asked, best.energy);
                        (std::mem::size_of::<R>() == 4 && used > asked).then_some((asked, used))
                    }
                },
                multigrid: None,
            },
            natural_occupations,
            model_orbitals,
            frame_error: None,
            frame_adapted: false,
            frame_unresolved: false,
            model: Mutex::new(None),
            kramers_pairing,
            functional: xc.map(|v| v.0.to_string()),
            hartree_energy: xc.map_or(R::ZERO, |v| v.1),
            xc_energy: xc.map_or(R::ZERO, |v| v.2),
            hubbard_energy: hubbard.as_ref().map(|v| v.0),
            hubbard: hubbard.map(|v| v.1),
            projection: projector.map(|projector| projector.record()),
            grid_wedge: xc.and_then(|_| self.atomic.as_ref()?.swept_group()),
            periodic_reference: None,
            solvation: self.solvent.as_ref().and_then(|s| s.last_state()),
            sic: None,
            _memory: workspace,
        };
        if fix_frame {
            state.fix_frame(self)?;
        }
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
}
impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The core operator and the Fock matrices (one per spin channel) of
    /// orthonormal-frame densities, for the collinear methods.
    pub(super) fn hartree_fock_operators(
        &self,
        method: SpinRep,
        d: &[Matrix<R>],
    ) -> Result<(Matrix<R>, Vec<Matrix<R>>)> {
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
        let f = fock(R::whole_eri(self)?.as_ref(), &h, d, method)?;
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
impl<R: MolecularReal> MeanField<R> {
    /// The lines of `[SCF SETUP]` for the thresholds float32 raised (none in float64).
    pub fn raised_labels(&self) -> Vec<(&'static str, String)> {
        let line = |(asked, used): (R, R), unit: &str, reason: &str| {
            format!(
                "requested {:.1e}{unit}, used {:.1e}{unit} ({reason})",
                asked.report(),
                used.report()
            )
        };
        // Smeared (Kohn-Sham) occupations only: the shells that share one occupation.
        let window = self.smearing_width.and_then(|_| {
            let mut levels = self.energies.iter().flatten().copied();
            let first = levels.next()?;
            let deepest = levels.fold(first, |a, b| if b < a { b } else { a });
            let used = super::occupation::degeneracy_window(deepest);
            let asked = R::constant(super::occupation::DEGENERACY_WINDOW);
            let reason = "float32: levels closer than 16 rounding units of the deepest one \
                          share their occupation";
            (used > asked).then(|| {
                (
                    "float32_degeneracy_window",
                    line((asked, used), " Ha", reason),
                )
            })
        });
        let residual = self.raised.residual.map(|pair| {
            let reason = "float32 floor: what the SCF residual resolves";
            ("float32_scf_residual", line(pair, "", reason))
        });
        let multigrid = self
            .raised
            .multigrid
            .map(|note| ("multigrid_scf", note.line()));
        window
            .into_iter()
            .chain(residual)
            .chain(multigrid)
            .collect()
    }
    /// How the state occupies its orbitals, as the run log writes it: `aufbau` (every
    /// occupation 0 or 1), `fractional (Fermi-Dirac, width W Ha, -TS X Ha)` (a Kohn-Sham state
    /// with a degenerate or nearly degenerate frontier), or `not aufbau (inversion X Ha)` when
    /// a level holds more than one below it, `X` Hartree lower (a state a level shift held).
    pub fn occupation_label(&self) -> String {
        match (self.is_ensemble(), self.aufbau_inversion) {
            (_, Some(inversion)) => {
                format!("not aufbau (inversion {:.3e} Ha)", inversion.report())
            }
            (true, None) => format!(
                "fractional (Fermi-Dirac, width {:.1e} Ha, -TS {:.3e} Ha)",
                self.smearing_width.map_or(0., R::report),
                self.entropy_energy.report()
            ),
            (false, None) => "aufbau".into(),
        }
    }
    /// The electronic Mermin free energy `E - width S` (Hartree; `electronic_energy` when the
    /// occupations are integer).
    pub fn free_energy(&self) -> R {
        self.electronic_energy + self.entropy_energy
    }
    /// The total Mermin free energy, nuclear repulsion included (Hartree).
    pub fn total_free_energy(&self, integrals: &MolecularIntegrals<R>) -> R {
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
        let degeneracy = R::constant(if self.method == SpinRep::Restricted {
            2.
        } else {
            1.
        });
        self.occupations
            .iter()
            .map(|o| o.iter().map(|f| (degeneracy * *f).report()).collect())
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
        integrals: &MolecularIntegrals<R>,
        orbitals: &Matrix<R>,
        bloch: Option<&BlochBasis<R>>,
    ) -> Result<(
        mandacaru_math::Buffer<Complex<R>>,
        crate::two_body::TwoBody<R>,
    )> {
        let ctx = &integrals.context;
        let m = integrals.m();
        let n = orbitals.ncols();
        let eri = R::whole_eri(integrals)?;
        let h = integrals.core_operator(self.method)?;
        let transformed = orbitals.adjoint() * h * orbitals;
        let mut one = ctx.allocate::<Complex<R>>(product(&[n, n])?)?;
        for i in 0..n {
            for j in 0..n {
                one.as_mut_slice()[i * n + j] = transformed[(i, j)];
            }
        }
        let two = if self.method == SpinRep::Spinor {
            let momentum = bloch.map(|b| b.blocks(orbitals)).transpose()?;
            let mut out = ctx.allocate::<Complex<R>>(product(&[n, n, n, n])?)?;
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
        integrals: &MolecularIntegrals<R>,
        orbitals: &Matrix<R>,
        bloch: Option<&BlochBasis<R>>,
    ) -> Result<Model<R>> {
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
        model.frame_adapted = self.frame_adapted;
        model.exchange_madelung = R::constant(integrals.exchange_madelung()?);
        Ok(model)
    }

    pub fn model(&self, integrals: &MolecularIntegrals<R>) -> Result<Arc<Model<R>>> {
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

    /// Build a second-quantized `Model<R>` in an explicit orthonormal-frame orbital basis
    /// `orbitals` (e.g., gauge-matched displaced orbitals for finite-difference response).
    pub fn model_in_orbitals(
        &self,
        integrals: &MolecularIntegrals<R>,
        orbitals: &Matrix<R>,
    ) -> Result<Model<R>> {
        integrals.require_hartree_fock_core()?;
        self.require_frame()?;
        self.build_model_from_orbitals(integrals, orbitals, None)
    }
}

impl<R: MolecularReal> MeanField<R> {
    /// The state vector of this reference in its model frame under `mapping`: the reference
    /// determinant of a restricted state; for an unrestricted one, every determinant of the
    /// `2m` model spin orbitals weighted by the product of the two spins' overlap determinants
    /// with the occupied spin orbitals.
    pub fn reference_state(
        &self,
        integrals: &MolecularIntegrals<R>,
        mapping: &str,
    ) -> Result<mandacaru_math::Buffer<Complex<R>>> {
        let m = integrals.m();
        let particles = self.particles;
        let encoding = mandacaru_algebra::Encoding::new(mapping, 2 * m, particles)?;
        let mut state = integrals.context.allocate::<Complex<R>>(
            1usize
                .checked_shl(encoding.n_qubits() as u32)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        if self.method != SpinRep::Unrestricted {
            state.as_mut_slice()[encoding.reference() as usize] = Complex::new(R::ONE, R::ZERO);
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
            let mut amplitude = Complex::new(R::ONE, R::ZERO);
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
    pub fn model_rdm(
        &self,
        integrals: &MolecularIntegrals<R>,
    ) -> Result<mandacaru_math::Buffer<Complex<R>>> {
        let m = integrals.m();
        let width = std::mem::size_of::<R>();
        let _work = integrals
            .context
            .reserve(mandacaru_math::product(&[m, m, 2 * width, 8])?)?;
        let mut out = integrals
            .context
            .allocate::<Complex<R>>(mandacaru_math::product(&[2 * m, 2 * m])?)?;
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
    fn fock_with_error<R: MolecularReal>(p: f64, q: [f64; 3]) -> Matrix<R> {
        Matrix::from_fn(4, 4, |i, j| {
            Complex::new(
                R::constant(match (i, j) {
                    (i, j) if i == j => p + i as f64,
                    (0, j) => q[j - 1],
                    (i, 0) => q[i - 1],
                    _ => 0.,
                }),
                R::ZERO,
            )
        })
    }

    /// The density `diag(1, 0, 0, 0)`.
    fn reference_density<R: MolecularReal>() -> Matrix<R> {
        Matrix::from_fn(4, 4, |i, j| {
            Complex::new(R::constant(f64::from(i == 0 && j == 0)), R::ZERO)
        })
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
        let d = reference_density::<f64>();
        let (first, second) = (
            fock_with_error::<f64>(1., [1., 0., 0.]),
            fock_with_error::<f64>(3., [0., 2., 0.]),
        );
        let mut diis = Diis::<f64>::new();
        let latest = diis.extrapolate(std::slice::from_ref(&first), std::slice::from_ref(&d));
        assert_eq!(latest[0], first);
        let mixed = diis.extrapolate(std::slice::from_ref(&second), std::slice::from_ref(&d));
        let want = &first * C64::new(0.8, 0.) + &second * C64::new(0.2, 0.);
        assert!((&mixed[0] - &want).norm() < 1e-12, "{}", mixed[0]);
        let weights = diis.weights().unwrap();
        assert!((weights[0] - 0.8).abs() < 1e-12 && (weights[1] - 0.2).abs() < 1e-12);
        assert_eq!(diis.errors.len(), 2);
    }

    /// A Fock matrix times a real weight.
    fn scaled<R: MolecularReal>(f: &Matrix<R>, weight: f64) -> Matrix<R> {
        f * Complex::new(R::constant(weight), R::ZERO)
    }

    /// The three tests below run the minimum-norm solve of the Pulay weights, which is the
    /// solve of float32 (`Real::PULAY_MINIMUM_NORM`: float64 keeps the plain LU solve, which
    /// refuses a window with a null direction). They run at `f32`, where it is the solve of the
    /// driver, and their tolerances are those of float32 arithmetic on matrices of entries up to
    /// ten.
    ///
    /// Stored errors equal to the bit leave a null direction `(1, -1, 0)` of the Gram matrix with
    /// no weight sum: the error is the same whatever the split between the two, and the solve
    /// takes the split of least norm, one half each, instead of following the direction. The
    /// third, independent error then gives the weights `(2/5, 2/5, 1/5)` (`B = diag-block((2, 2;
    /// 2, 2), 8)`, the error `2 s^2 + 8 (1 - s)^2` of `s = w_1 + w_2` is least at `4/5`). The
    /// window keeps both duplicates.
    #[test]
    fn extrapolation_of_duplicate_errors_splits_their_weight_evenly() {
        let d = reference_density::<f32>();
        let mut diis = Diis::<f32>::new();
        let focks = [
            fock_with_error::<f32>(1., [1., 0., 0.]),
            fock_with_error::<f32>(3., [1., 0., 0.]),
            fock_with_error::<f32>(7., [0., 2., 0.]),
        ];
        let out: Vec<_> = focks
            .iter()
            .map(|f| diis.extrapolate(std::slice::from_ref(f), std::slice::from_ref(&d)))
            .collect();
        let half = scaled(&(&focks[0] + &focks[1]), 0.5);
        let gap = (&out[1][0] - &half).norm();
        println!("duplicate errors: the half-and-half Fock differs by {gap:.3e}");
        assert!(gap < 1e-5, "{}", out[1][0]);
        let weights = diis.weights().unwrap();
        for (w, want) in weights.iter().zip([0.4, 0.4, 0.2]) {
            assert!((f64::from(*w) - want).abs() < 1e-5, "{weights:?}");
        }
        assert_eq!(diis.errors.len(), 3);
    }

    /// The bound on the weights of a window of `n` stored errors that `Diis::weights` documents,
    /// `8/3 (n + 1) sqrt(n / PULAY_TRUNCATION)`, of the scalar `R`.
    fn weight_bound<R: MolecularReal>(n: usize) -> f64 {
        8. / 3. * (n as f64 + 1.) * (n as f64 / R::PULAY_TRUNCATION.report()).sqrt()
    }

    /// The same three Focks, errors `(1, 0, 0)`, `(1 + a, a / 2, 0)` and `(0, 0, 1)`, for stored
    /// error offsets `a` from `1e-1` down to one unit in the last place of 1. The first two are
    /// nearly parallel, at an angle of about `a / 2`, and their difference is a mode of the
    /// Pulay system of size `0.26 a^2` (`0.16 a^2` with the third error), above the float32
    /// cutoff (`1e-4`) from `a` of about `2e-2`. Three regimes, at the second step (two errors):
    /// - `a = 1e-1`, the mode above the cutoff: the solve is the minimizer of the kept modes,
    ///   with large weights because the two errors differ little (the exact ones,
    ///   `1 + 1 / (1.25 a)` and `-1 / (1.25 a)`, `-8` on the second);
    /// - `a` from `1e-3` to `1e-2`, between the margin of the guard (`1e-4`) and the cutoff: the
    ///   mode is dropped, and the weights of about one half each combine to an error `a` (first
    ///   order) above the smallest stored one, so the guard refuses them and the latest Fock is
    ///   taken, the plain iteration;
    /// - `a <= 1e-5`: the mode dropped and the weights, about one half each, accepted.
    ///
    /// Wherever weights are given (every step after the first, except in the refused band) they
    /// are bounded by `weight_bound`, minimize the error, and the Fock is their combination.
    #[test]
    fn extrapolation_of_near_parallel_errors_keeps_its_weights_bounded() {
        let d = reference_density::<f32>();
        for a in OFFSETS {
            let refusable = (1e-4..2e-2).contains(&a);
            let focks = [
                fock_with_error::<f32>(1., [1., 0., 0.]),
                fock_with_error::<f32>(2., [1. + a, 0.5 * a, 0.]),
                fock_with_error::<f32>(4., [0., 0., 1.]),
            ];
            let mut diis = Diis::<f32>::new();
            for (step, f) in focks.iter().enumerate() {
                let out = diis.extrapolate(std::slice::from_ref(f), std::slice::from_ref(&d));
                let Some(weights) = diis.weights() else {
                    assert!(
                        step == 0 || refusable,
                        "offset {a:e}, step {step}: no weights"
                    );
                    assert_eq!(out[0], *f, "offset {a:e}, step {step}");
                    continue;
                };
                assert!(step > 0, "offset {a:e}, step {step}: {weights:?}");
                let bound = weight_bound::<f32>(diis.errors.len());
                assert!(
                    weights.iter().all(|w| f64::from(w.abs()) <= bound),
                    "offset {a:e}, step {step}: {weights:?}"
                );
                if a <= 1e-5 {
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
                    .fold(Matrix::<f32>::zeros(4, 4), |sum, (f, w)| {
                        sum + scaled(&f[0], f64::from(*w))
                    });
                let gap = (&out[0] - &mixed).norm();
                assert!(gap < 1e-4, "offset {a:e}, step {step}: gap {gap:e}");
                if step == 1 && a >= 1e-1 {
                    let null = -1. / (1.25 * a);
                    let found = f64::from(weights[1]);
                    println!("offset {a:e}: null weight {found:.6} against {null:.6}");
                    assert!((found - null).abs() < 1e-3 * null.abs(), "{weights:?}");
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
        let d = reference_density::<f32>();
        let mut diis = Diis::<f32>::new();
        let focks = [
            fock_with_error::<f32>(1., [1., 0., 0.]),
            fock_with_error::<f32>(3., [2., 0., 0.]),
            fock_with_error::<f32>(7., [3., 0., 0.]),
        ];
        let out: Vec<_> = focks
            .iter()
            .map(|f| diis.extrapolate(std::slice::from_ref(f), std::slice::from_ref(&d)))
            .collect();
        let weights = diis.weights().unwrap();
        for (w, want) in weights.iter().zip([21. / 13., -3. / 13., -5. / 13.]) {
            let gap = (f64::from(*w) - want).abs();
            println!("parallel errors: weight {w:.7} differs from {want:.7} by {gap:.3e}");
            assert!(gap < 1e-4, "{weights:?}");
        }
        let want = focks
            .iter()
            .zip(&weights)
            .fold(Matrix::<f32>::zeros(4, 4), |sum, (f, w)| {
                sum + scaled(f, f64::from(*w))
            });
        let gap = (&out[2][0] - &want).norm();
        assert!(gap < 1e-4, "{}", out[2][0]);
    }

    /// The stored error offsets of the near-parallel sweep: the mode of the first two errors is
    /// above the float32 cutoff at `1e-1`, below it from `1e-2` down to one unit in the last
    /// place of 1 (where the two errors are equal to the bit); the weights of the dropped mode
    /// are refused at `1e-2` and `1e-3` and accepted from `1e-5`.
    const OFFSETS: [f64; 6] = [1e-1, 1e-2, 1e-3, 1e-5, 1e-7, f32::EPSILON as f64];
}
