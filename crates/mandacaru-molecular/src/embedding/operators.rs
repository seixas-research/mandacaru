//! The operators of projection-based embedding that depend on matrices alone: the Huzinaga
//! projector, the space orthogonal to the environment, and the checks that go with them.
//!
//! Every function takes the metric `S` explicitly. The mean-field matrices of a molecule are in
//! the orthonormal (Lowdin) frame, where `S` is the identity ([`identity_metric`]); the formulas
//! are written for a general `S` so that a non-orthogonal frame (and, later, the metric `S(k)` of
//! a Bloch basis) uses the same code, and a covariance test holds them to it.
use crate::real::MolecularReal;
use mandacaru_math::{linalg::eigen, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// A complex matrix of the calculation's scalar.
pub type Matrix<R = f64> = DMatrix<Complex<R>>;

/// The metric of an orthonormal frame, `S = 1`.
pub fn identity_metric<R: MolecularReal>(m: usize) -> Matrix<R> {
    Matrix::<R>::identity(m, m)
}

/// `scale * matrix`, for a real scale.
pub(crate) fn scaled<R: MolecularReal>(matrix: &Matrix<R>, scale: R) -> Matrix<R> {
    matrix * Complex::new(scale, R::ZERO)
}

/// The Hermitian part of `matrix`, `(M + M^+) / 2`.
pub(crate) fn hermitian_part<R: MolecularReal>(matrix: &Matrix<R>) -> Matrix<R> {
    scaled(&(matrix + matrix.adjoint()), R::constant(0.5))
}

/// The largest entry of `matrix` in magnitude.
pub(crate) fn largest<R: MolecularReal>(matrix: &Matrix<R>) -> R {
    matrix.iter().fold(R::ZERO, |a, v| a.larger(v.re.hyp(v.im)))
}

/// The largest entry of `matrix - matrix^+`: zero for a Hermitian matrix.
pub fn hermiticity_error<R: MolecularReal>(matrix: &Matrix<R>) -> R {
    largest(&(matrix - matrix.adjoint()))
}

/// The real part of `Tr[a b]`.
pub fn trace_product<R: MolecularReal>(a: &Matrix<R>, b: &Matrix<R>) -> R {
    // Tr[a b] = sum_ij a_ij b_ji.
    let mut sum = R::ZERO;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            sum += (a[(i, j)] * b[(j, i)]).re;
        }
    }
    sum
}

/// The default level-shift parameter `mu` (Hartree) for the Manby-Miller projector `mu S gamma_B S`.
pub const DEFAULT_LEVEL_SHIFT: f64 = 1e6;

/// The level-shift or Huzinaga projector that enforces Pauli orthogonality between active
/// subsystem A and frozen environment B.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub enum ProjectorKind {
    /// Shifted Huzinaga projector `P_B = -((F - mu_ref S) gamma_B S + S gamma_B (F - mu_ref S))`.
    #[default]
    Huzinaga,
    /// Manby-Miller level-shift projector `P_B = mu * S gamma_B S` (`mu > 0`, Hartree).
    ManbyMiller { level_shift: f64 },
}

impl ProjectorKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Huzinaga => "huzinaga",
            Self::ManbyMiller { .. } => "manby-miller",
        }
    }

    pub fn level_shift(self) -> Option<f64> {
        match self {
            Self::Huzinaga => None,
            Self::ManbyMiller { level_shift } => Some(level_shift),
        }
    }

    pub fn parse(name: &str, level_shift: Option<f64>) -> Result<Self> {
        match name {
            "huzinaga" => {
                if level_shift.is_some() {
                    return Err(crate::invalid(
                        "embedding level_shift applies only to \"projector\": \"manby-miller\" (or \"level-shift\")",
                    ));
                }
                Ok(Self::Huzinaga)
            }
            "manby-miller" | "level-shift" => {
                let mu = level_shift.unwrap_or(DEFAULT_LEVEL_SHIFT);
                if !(mu.is_finite() && mu > 0.0) {
                    return Err(crate::invalid(
                        "embedding level_shift must be a positive finite number in Hartree",
                    ));
                }
                Ok(Self::ManbyMiller { level_shift: mu })
            }
            other => Err(crate::invalid(format!(
                "unknown embedding projector {other:?} (huzinaga or manby-miller)"
            ))),
        }
    }
}

/// The Huzinaga projector of the environment density `gamma_b`, `P_B = -(F gamma_B S + S gamma_B F)`
/// (Hermitian for a Hermitian `F`, `gamma_B` and `S`). `F` is the Fock matrix of the whole system
/// and is held fixed while the active subsystem is solved, so that an orbital of B, at the energy
/// `epsilon` it has in the whole system (measured from the level the caller subtracts from `F`),
/// lies at `-epsilon` in the embedded problem and an orbital
/// orthogonal to B is not touched.
pub fn huzinaga<R: MolecularReal>(
    fock: &Matrix<R>,
    gamma_b: &Matrix<R>,
    metric: &Matrix<R>,
) -> Matrix<R> {
    let sum = fock * gamma_b * metric + metric * gamma_b * fock;
    scaled(&sum, -R::ONE)
}

/// The Manby-Miller level-shift projector of the environment density `gamma_b`,
/// `P_B = mu * S gamma_B S` (Hermitian positive semidefinite for `mu > 0`, Hermitian `gamma_B`
/// and `S`). An orbital in the span of B is pushed up by `mu` Hartree; an orbital `S`-orthogonal
/// to B is not touched.
pub fn manby_miller<R: MolecularReal>(
    gamma_b: &Matrix<R>,
    metric: &Matrix<R>,
    level_shift: R,
) -> Matrix<R> {
    scaled(&(metric * gamma_b * metric), level_shift)
}

/// Build the projection operator `P_B` specified by `kind` for environment density `gamma_b`,
/// whole-system Fock matrix `fock`, metric `metric`, and Huzinaga reference level
/// `reference_level`.
pub fn build_projector<R: MolecularReal>(
    kind: ProjectorKind,
    fock: &Matrix<R>,
    gamma_b: &Matrix<R>,
    metric: &Matrix<R>,
    reference_level: R,
) -> Matrix<R> {
    match kind {
        ProjectorKind::Huzinaga => {
            let measured = fock - scaled(metric, reference_level);
            huzinaga(&measured, gamma_b, metric)
        }
        ProjectorKind::ManbyMiller { level_shift } => {
            manby_miller(gamma_b, metric, R::constant(level_shift))
        }
    }
}

/// `S^(1/2)` and `S^(-1/2)` of a Hermitian positive-definite metric.
pub(crate) fn metric_roots<R: MolecularReal>(metric: &Matrix<R>) -> Result<(Matrix<R>, Matrix<R>)> {
    let (values, vectors) = eigen(metric.clone())?;
    let m = values.len();
    let build = |power: fn(R) -> R| {
        let diagonal = Matrix::<R>::from_fn(m, m, |i, j| {
            if i == j {
                Complex::new(power(values[i]), R::ZERO)
            } else {
                Complex::default()
            }
        });
        &vectors * diagonal * vectors.adjoint()
    };
    Ok((build(|s| s.root()), build(|s| R::ONE / s.root())))
}

/// An `S`-orthonormal basis (columns `C` with `C^+ S C = 1`) of the space `S`-orthogonal to the
/// occupied orbitals of the environment: `gamma_B S C = 0`. Its dimension is `m` minus the rank of
/// `gamma_B S`. In this space the Huzinaga projector has no matrix elements, and an active space
/// built in it holds no weight of the environment.
pub fn complement_basis<R: MolecularReal>(
    gamma_b: &Matrix<R>,
    metric: &Matrix<R>,
) -> Result<Matrix<R>> {
    let m = metric.nrows();
    let (root, inverse_root) = metric_roots(metric)?;
    // In the orthonormal frame `S^(1/2) C` the environment is the projector `S^(1/2) gamma S^(1/2)`
    // and its complement `1 - S^(1/2) gamma S^(1/2)` has the eigenvalues 1 (kept) and 0.
    let projector = &root * gamma_b * &root;
    let complement = Matrix::<R>::identity(m, m) - projector;
    let (values, vectors) = eigen(hermitian_part(&complement))?;
    let half = R::constant(0.5);
    let kept: Vec<usize> = (0..m).filter(|&i| values[i] > half).collect();
    let columns = Matrix::<R>::from_fn(m, kept.len(), |i, j| vectors[(i, kept[j])]);
    Ok(inverse_root * columns)
}

/// `X^+ M X` for each matrix: `M` carried to the frame whose basis is the columns of `X`.
pub fn congruence<R: MolecularReal>(matrix: &Matrix<R>, x: &Matrix<R>) -> Matrix<R> {
    x.adjoint() * matrix * x
}
