//! The `O(M)` basis-rotation measurement of a molecular energy.
//!
//! Double factorization ([`super::factorization`]) writes the Hamiltonian as a constant, a one-body
//! term and `L` squares of one-body terms. Each of those `L + 1` terms is a function of
//! occupation numbers in an orbital basis of its own, so after the orbital rotation `U` it is a
//! **diagonal** observable (`I` and `Z` only): one computational-basis measurement of the rotated
//! register answers for the whole term. This module owns everything between the factorization and
//! the executor: the Givens network that realizes each `U` on adjacent modes, the diagonal
//! observable after it, and the energy assembled from the per-basis values.
//!
//! Conventions (Jordan-Wigner, spin-block order, qubit zero leftmost in a label):
//!
//! * mode `P = p + sigma * M` is qubit `P`; the factorization's rotations are block diagonal in
//!   spin, so the elimination never mixes the two blocks;
//! * a rotation of modes `p, p + 1` by `theta` is `exp(theta A)` with the anti-Hermitian
//!   `A = a^dag_p a_{p+1} - a^dag_{p+1} a_p = (i/2)(X_p Y_{p+1} - Y_p X_{p+1})`; the two Pauli
//!   strings commute, so the exponential is exactly two Pauli rotations of angle
//!   `theta * (+-1/2)`, the pair `(label, angle)` the circuit emitter takes for any generator;
//! * the circuit applies the rotations in the order the elimination found them. Two reversals
//!   cancel here: the identity `W = exp(A_{r_1}) ... exp(A_{r_K})` runs over the *reversed*
//!   elimination order, and a circuit given `[g_1, ..., g_K]` applies `g_1` first, so it realizes
//!   `exp(g_K) ... exp(g_1)`. Reversing the list once more is silently wrong (0.15 Ha low on LiH);
//!   `tests/factorized_measurement.rs` pins the single-particle matrix the circuit induces.
//!
//! Two sources give the plan its leaves. A model that holds the dense two-body tensor is factorized
//! here ([`FactorizedMeasurement::from_integrals`], [`FactorizedMeasurement::from_spinor`]): the
//! plan has its own leaf cutoff. A model that already holds a double factorization is not
//! factorized again: its plan reads the model's own leaves, in the parts the model's operator
//! pairs ([`FactorizedMeasurement::from_pairings`], [`FactorizedMeasurement::from_spinor_pairings`]),
//! so the measured operator and the classical one are the same operator by construction, the
//! truncation is the model's (the plan applies no cutoff of its own) and, over Bloch orbitals, the
//! parts are the momentum-conserving ones. Each part is a Hermitian one-body matrix `P`, measured
//! as `(sum_k c_k n_k)^2` after the orbital rotation that diagonalizes `P`.
use super::factorization::{spatial_double_factorization, DoubleFactorizationData};
use super::{algebra::Term, tapering::Taper, Encoding, Operator};
use mandacaru_algebra::Scalar;
use mandacaru_math::{product, Context, Error, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Leaves whose weight is below this fraction of the largest are dropped.
pub const LEAF_TOLERANCE: f64 = 1e-8;
/// Orbital coefficients below this are dropped from a leaf's sum.
pub const COEFFICIENT_TOLERANCE: f64 = 1e-10;
/// Rotation angles below this are dropped: the gate would be the identity.
pub const GIVENS_TOLERANCE: f64 = 1e-12;
/// A coefficient below this is not written into an observable.
const ZERO: f64 = 1e-15;

/// The modulus of a complex number (hypot, the same value `Complex::norm` gives at float64).
fn cnorm<R: Scalar>(c: Complex<R>) -> R {
    c.re.hyp(c.im)
}

/// The argument of a complex number.
fn carg<R: Scalar>(c: Complex<R>) -> R {
    c.im.atan2(c.re)
}

/// A tolerance entered in float64, kept at float64 and raised to sixty-four epsilons at float32,
/// where a smaller one asks for more than the arithmetic holds.
fn reachable<R: Scalar>(tolerance: f64) -> R {
    match R::PRECISION {
        mandacaru_math::storage::Precision::Float64 => R::constant(tolerance),
        mandacaru_math::storage::Precision::Float32 => {
            R::constant(tolerance).max(R::constant(64.) * R::EPS)
        }
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// Factor a real orthogonal `m x m` matrix (row major) into **adjacent** Givens rotations.
///
/// Returns `(rotations, signs)`: `rotations` is a list of `(p, theta)` -- a rotation mixing modes
/// `p` and `p + 1` by `theta`, in elimination order -- and `signs` the diagonal `+-1` left over,
/// so that `U = G_1(-theta_1) ... G_K(-theta_K) D` with `G_p(theta)` the rotation
/// `[[cos, sin], [-sin, cos]]` on rows `(p, p + 1)`.
///
/// The elimination is the ordinary Givens QR restricted to neighboring rows, so that every
/// rotation is a nearest-neighbor gate under Jordan-Wigner: column by column, each sub-diagonal
/// entry is zeroed against the row above it. What is left is orthogonal and upper triangular,
/// hence diagonal with entries `+-1`. The signs are not needed to measure occupations (`D` sends
/// `b_k -> +-b_k`, which leaves `b^dag_k b_k` unchanged); they are returned to check the
/// decomposition against its input.
pub fn givens_decomposition<R: Scalar>(
    unitary: &[R],
    m: usize,
    tol: R,
) -> Result<(Vec<(usize, R)>, Vec<R>)> {
    if unitary.len() != m * m {
        return Err(invalid(format!(
            "expected a square matrix, got {} elements for {m} rows",
            unitary.len()
        )));
    }
    if unitary.iter().any(|v| !v.is_finite()) {
        return Err(invalid("the Givens decomposition needs finite entries"));
    }
    let mut u = unitary.to_vec();
    for i in 0..m {
        for j in 0..m {
            let dot: R = (0..m).fold(R::ZERO, |a, k| a + u[i * m + k] * u[j * m + k]);
            if (dot - (if i == j { R::ONE } else { R::ZERO })).mag() > reachable::<R>(1e-8) {
                return Err(invalid(
                    "the Givens decomposition needs a real orthogonal matrix; this one is not",
                ));
            }
        }
    }
    let mut rotations = Vec::new();
    for column in 0..m.saturating_sub(1) {
        for row in (column + 1..m).rev() {
            let below = u[row * m + column];
            let above = u[(row - 1) * m + column];
            if below.mag() <= tol {
                continue;
            }
            let theta = below.atan2(above);
            let (sin, cos) = theta.sin_cos();
            for col in 0..m {
                let first = u[(row - 1) * m + col];
                let second = u[row * m + col];
                u[(row - 1) * m + col] = cos * first + sin * second;
                u[row * m + col] = -sin * first + cos * second;
            }
            rotations.push((row - 1, theta));
        }
    }
    let signs = (0..m).map(|i| u[i * m + i]).collect();
    Ok((rotations, signs))
}

/// The anti-Hermitian generator `a^dag_p a_{p+1} - a^dag_{p+1} a_p` of a Givens rotation of
/// modes `p, p + 1` in an `n_modes` register, Jordan-Wigner: the two commuting Pauli strings with
/// their imaginary coefficients, `(X_p Y_{p+1}, +1/2)` and `(Y_p X_{p+1}, -1/2)`.
pub fn givens_generator<R: Scalar>(n_modes: usize, p: usize) -> Result<[(String, R); 2]> {
    if p + 1 >= n_modes {
        return Err(invalid(format!(
            "a Givens rotation of modes {p} and {} needs more than {n_modes} modes",
            p + 1
        )));
    }
    let label = |first: char, second: char| {
        (0..n_modes)
            .map(|k| match k {
                k if k == p => first,
                k if k == p + 1 => second,
                _ => 'I',
            })
            .collect::<String>()
    };
    Ok([
        (label('X', 'Y'), R::constant(0.5)),
        (label('Y', 'X'), -R::constant(0.5)),
    ])
}

/// The circuit of one basis change: `(label, angle)` Pauli rotations in circuit order, from the
/// Givens decomposition of `orbitals` (`m x m`, row major). The angle is `theta` times the
/// generator's imaginary coefficient, exactly what the executor writes for an ansatz generator.
pub fn basis_rotation<R: Scalar>(orbitals: &[R], m: usize) -> Result<Vec<(String, R)>> {
    let (rotations, _signs) = givens_decomposition(orbitals, m, R::constant(GIVENS_TOLERANCE))?;
    let mut circuit = Vec::with_capacity(2 * rotations.len());
    for (p, theta) in rotations {
        for (label, coefficient) in givens_generator(m, p)? {
            circuit.push((label, theta * coefficient));
        }
    }
    Ok(circuit)
}

/// Factor a unitary `n x n` matrix (row major, complex) into adjacent complex Givens steps, the
/// counterpart of [`givens_decomposition`] for the spinors of a spinor model.
///
/// Returns `(steps, phases)`: each step `(p, phi, theta)` first multiplies row `p + 1` by
/// `e^{i phi}` (the phase that aligns its entry with the one above) and then rotates rows
/// `(p, p + 1)` by the real `theta`, zeroing the lower entry; `phases` is the unimodular diagonal
/// left over. With `P_k` and `G_k` the step's phase and rotation,
/// `G_K P_K ... G_1 P_1 U = diag(phases)`. The phases are not needed to measure occupations.
pub fn complex_givens_decomposition<R: Scalar>(
    unitary: &[Complex<R>],
    n: usize,
    tol: R,
) -> Result<(Vec<(usize, R, R)>, Vec<Complex<R>>)> {
    if unitary.len() != n * n {
        return Err(invalid(format!(
            "expected a square matrix, got {} elements for {n} rows",
            unitary.len()
        )));
    }
    if unitary
        .iter()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(invalid("the Givens decomposition needs finite entries"));
    }
    let mut u = unitary.to_vec();
    for i in 0..n {
        for j in 0..n {
            let dot: Complex<R> = (0..n).map(|k| u[i * n + k] * u[j * n + k].conj()).sum();
            if cnorm(dot - Complex::<R>::new(if i == j { R::ONE } else { R::ZERO }, R::ZERO))
                > reachable::<R>(1e-8)
            {
                return Err(invalid(
                    "the complex Givens decomposition needs a unitary matrix; this one is not",
                ));
            }
        }
    }
    let mut steps = Vec::new();
    for column in 0..n.saturating_sub(1) {
        for row in (column + 1..n).rev() {
            let below = u[row * n + column];
            let above = u[(row - 1) * n + column];
            if cnorm(below) <= tol {
                continue;
            }
            let reference = if cnorm(above) <= tol {
                R::constant(0.)
            } else {
                carg(above)
            };
            let phi = reference - carg(below);
            let turn = Complex::<R>::new(phi.cos(), phi.sin());
            for col in 0..n {
                u[row * n + col] *= turn;
            }
            let theta = cnorm(below).atan2(cnorm(above));
            let (sin, cos) = theta.sin_cos();
            for col in 0..n {
                let first = u[(row - 1) * n + col];
                let second = u[row * n + col];
                u[(row - 1) * n + col] = first * cos + second * sin;
                u[row * n + col] = -first * sin + second * cos;
            }
            steps.push((row - 1, phi, theta));
        }
    }
    let phases = (0..n).map(|i| u[i * n + i]).collect();
    Ok((steps, phases))
}

/// The circuit of one spinor basis change: `(label, angle)` Pauli rotations in circuit order, from
/// the complex Givens decomposition of `orbitals` (`n x n`, row major, unitary). Each step is the
/// phase `exp(i phi n_{p+1})`, written as the `Z_{p+1}` rotation of angle `-phi / 2` (a global
/// phase apart), then the real Givens rotation of [`basis_rotation`]; the steps run in elimination
/// order, as there.
pub fn complex_basis_rotation<R: Scalar>(
    orbitals: &[Complex<R>],
    n: usize,
) -> Result<Vec<(String, R)>> {
    let (steps, _phases) =
        complex_givens_decomposition(orbitals, n, R::constant(GIVENS_TOLERANCE))?;
    let mut circuit = Vec::with_capacity(3 * steps.len());
    for (p, phi, theta) in steps {
        if phi.mag() > R::constant(GIVENS_TOLERANCE) {
            let label: String = (0..n).map(|k| if k == p + 1 { 'Z' } else { 'I' }).collect();
            circuit.push((label, -R::constant(0.5) * phi));
        }
        if theta.mag() > R::constant(GIVENS_TOLERANCE) {
            for (label, coefficient) in givens_generator(n, p)? {
                circuit.push((label, theta * coefficient));
            }
        }
    }
    Ok(circuit)
}

/// The entries `(p, r, value)` of the `a`-th member of the orthonormal (Frobenius) basis of the
/// `n x n` Hermitian matrices: `E_pp` for `a < n`, then per pair `p < r` the real
/// `(E_pr + E_rp)/sqrt 2` and the imaginary `i (E_pr - E_rp)/sqrt 2`.
fn hermitian_unit<R: Scalar>(n: usize, a: usize) -> Vec<(usize, usize, Complex<R>)> {
    if a < n {
        return vec![(a, a, Complex::<R>::new(R::constant(1.), R::constant(0.)))];
    }
    let (index, imaginary) = ((a - n) / 2, (a - n) % 2 == 1);
    let mut k = index;
    let mut p = 0;
    while k >= n - p - 1 {
        k -= n - p - 1;
        p += 1;
    }
    let r = p + 1 + k;
    let s = R::constant(std::f64::consts::FRAC_1_SQRT_2);
    if imaginary {
        vec![
            (p, r, Complex::<R>::new(R::constant(0.), s)),
            (r, p, Complex::<R>::new(R::constant(0.), -s)),
        ]
    } else {
        vec![
            (p, r, Complex::<R>::new(s, R::constant(0.))),
            (r, p, Complex::<R>::new(s, R::constant(0.))),
        ]
    }
}

/// `weight * (sum_k c_k n_k)` (`square = false`) or its square, as `(label, coefficient)` of
/// `I`/`Z` strings, with `n_k = (I - Z_k) / 2`.
///
/// `n_j n_k = (I - Z_j - Z_k + Z_j Z_k) / 4` for `j != k` and `n_k^2 = n_k`, so the square is
/// `sum_k c_k^2 n_k + 2 sum_{j<k} c_j c_k n_j n_k`. The result is diagonal by construction: the
/// whole claim of the scheme is that one computational-basis measurement answers for the leaf.
pub fn diagonal_observable<R: Scalar>(
    coefficients: &[R],
    weight: R,
    square: bool,
) -> Vec<(String, R)> {
    let n = coefficients.len();
    let label = |sites: &[usize]| {
        (0..n)
            .map(|k| if sites.contains(&k) { 'Z' } else { 'I' })
            .collect::<String>()
    };
    let mut identity = R::constant(0.);
    let mut single = vec![R::constant(0.); n];
    let mut pair = vec![R::constant(0.); n * n];
    if square {
        for (k, &c) in coefficients.iter().enumerate() {
            // c_k^2 n_k
            identity += R::constant(0.5) * c * c;
            single[k] -= R::constant(0.5) * c * c;
        }
        for j in 0..n {
            for k in j + 1..n {
                let c = R::constant(2.) * coefficients[j] * coefficients[k] / R::constant(4.);
                identity += c;
                single[j] -= c;
                single[k] -= c;
                pair[j * n + k] += c;
            }
        }
    } else {
        for (k, &c) in coefficients.iter().enumerate() {
            identity += R::constant(0.5) * c;
            single[k] -= R::constant(0.5) * c;
        }
    }
    let mut terms = vec![(label(&[]), weight * identity)];
    terms.extend((0..n).map(|k| (label(&[k]), weight * single[k])));
    for j in 0..n {
        for k in j + 1..n {
            terms.push((label(&[j, k]), weight * pair[j * n + k]));
        }
    }
    terms.retain(|(_, c)| c.mag() > R::constant(ZERO));
    terms
}

/// One measurement basis: the Givens circuit that rotates into it and the diagonal observable
/// read off the rotated register.
pub struct FactorizedBasis<R: Scalar = f64> {
    /// `(label, angle)` Pauli rotations, in circuit order, appended after the ansatz.
    pub rotation: Vec<(String, R)>,
    /// `weight * (sum_k c_k n_k)^2` or the one-body `sum_k e_k n_k`, `I` and `Z` only.
    pub observable: Operator<R>,
}

/// The basis of the real Givens network of `orbitals` (`n x n`, orthogonal, one eigenvector per
/// column) with the diagonal observable `weight * (sum_k coefficients_k n_k)`, or its square.
fn real_basis<R: Scalar>(
    ctx: &Context,
    orbitals: &DMatrix<R>,
    coefficients: &[R],
    weight: R,
    square: bool,
) -> Result<FactorizedBasis<R>> {
    let n = orbitals.nrows();
    let row_major: Vec<R> = (0..n)
        .flat_map(|r| (0..n).map(move |c| (r, c)))
        .map(|(r, c)| orbitals[(r, c)])
        .collect();
    let terms: Vec<_> = diagonal_observable(coefficients, weight, square)
        .into_iter()
        .map(|(label, c)| (label, Complex::<R>::new(c, R::constant(0.))))
        .collect();
    Ok(FactorizedBasis::<R> {
        rotation: basis_rotation(&row_major, n)?,
        observable: Operator::new(ctx, n, &terms)?,
    })
}

/// The basis of a real symmetric `m x m` one-body matrix of a spin-free model, over `2m` modes:
/// the eigenvectors of `matrix` rotate each spin block alike and every eigenvalue is the
/// coefficient of both its modes. The eigensolver checks its own residual
/// ([`mandacaru_math::linalg::checked_symmetric`]); no coefficient is cut.
fn spin_free_basis<R: Scalar>(
    ctx: &Context,
    matrix: &DMatrix<R>,
    weight: R,
    square: bool,
) -> Result<FactorizedBasis<R>> {
    let m = matrix.nrows();
    let (values, vectors) = mandacaru_math::linalg::checked_symmetric(matrix.clone())?;
    let orbitals = DMatrix::from_fn(2 * m, 2 * m, |r, c| {
        if (r < m) == (c < m) {
            vectors[(r % m, c % m)]
        } else {
            R::constant(0.)
        }
    });
    let coefficients: Vec<R> = values.iter().chain(values.iter()).copied().collect();
    real_basis(ctx, &orbitals, &coefficients, weight, square)
}

/// The basis of a Hermitian `n x n` one-body matrix over `n` modes: the complex Givens network of
/// its eigenvectors, and the diagonal observable of its eigenvalues, those at or below `tolerance`
/// in magnitude taken as zero.
fn complex_basis<R: Scalar>(
    ctx: &Context,
    matrix: DMatrix<Complex<R>>,
    weight: R,
    square: bool,
    tolerance: R,
) -> Result<FactorizedBasis<R>> {
    let n = matrix.nrows();
    let (coefficients, orbitals) = mandacaru_math::linalg::eigen(matrix)?;
    let coefficients: Vec<R> = coefficients
        .iter()
        .map(|&c| {
            if c.mag() > tolerance {
                c
            } else {
                R::constant(0.)
            }
        })
        .collect();
    let row_major: Vec<Complex<R>> = (0..n)
        .flat_map(|r| (0..n).map(move |c| (r, c)))
        .map(|(r, c)| orbitals[(r, c)])
        .collect();
    let terms: Vec<_> = diagonal_observable(&coefficients, weight, square)
        .into_iter()
        .map(|(label, c)| (label, Complex::<R>::new(c, R::constant(0.))))
        .collect();
    Ok(FactorizedBasis::<R> {
        rotation: complex_basis_rotation(&row_major, n)?,
        observable: Operator::new(ctx, n, &terms)?,
    })
}

/// The real symmetric `m x m` matrix whose element `(r, c)` is `at(r, c)`, refused by name when an
/// element has an imaginary part above `1e-10 * scale` or the matrix is not symmetric: the
/// spin-free plan rotates real orbitals only (`what` names the matrix).
fn real_part<R: Scalar>(
    m: usize,
    scale: R,
    what: &str,
    at: impl Fn(usize, usize) -> Complex<R>,
) -> Result<DMatrix<R>> {
    if (0..m).any(|r| (0..m).any(|c| at(r, c).im.mag() > reachable::<R>(1e-10) * scale)) {
        return Err(invalid(format!(
            "the factorized measurement of a spin-free model needs real integrals, and {what} has \
             an imaginary part (complex Bloch orbitals): use the spinor model"
        )));
    }
    let matrix = DMatrix::from_fn(m, m, |r, c| at(r, c).re);
    if (&matrix - matrix.transpose()).amax() > reachable::<R>(1e-9) * scale {
        return Err(invalid(format!("{what} is not symmetric")));
    }
    Ok(matrix)
}

/// The factorized measurement plan of a molecular Hamiltonian: a constant and `L + 1` bases, the
/// one-body term first and then one per leaf. `<H> = constant + sum_b <observable_b>_b`.
pub struct FactorizedMeasurement<R: Scalar = f64> {
    pub constant: R,
    pub bases: Vec<FactorizedBasis<R>>,
    /// Frobenius norm of the two-body tensor the plan's own leaf cutoff discarded. Zero for a plan
    /// read from the leaves of a double-factorized model: it cuts nothing, and the model's
    /// truncation is that model's (`DoubleFactorized::error_bound`).
    pub truncation_error: R,
}

impl<R: Scalar> FactorizedBasis<R> {
    /// The rotation as the `(label, angle)` pairs a circuit request takes (float64 by that interface).
    pub fn reported_rotation(&self) -> Vec<(String, f64)> {
        self.rotation
            .iter()
            .map(|(label, angle)| (label.clone(), angle.report()))
            .collect()
    }
}

impl<R: Scalar> FactorizedMeasurement<R> {
    /// Measurement plan of a spin-free, real Hamiltonian from its spatial integrals: the
    /// `m x m` one-body matrix `h`, the physicists' tensor `eri[p][q][r][s] = <pq|rs>` and the
    /// scalar `constant`, over `m` spatial orbitals (`2m` spin orbitals, spin-block order).
    ///
    /// Refuses what the scheme cannot express rather than measuring a different Hamiltonian: a
    /// wrong size, a non-symmetric one-body matrix, or a two-body tensor without the pair
    /// symmetry `<pq|rs> = <qp|sr>` the factorization assumes.
    pub fn from_integrals(
        ctx: &Context,
        m: usize,
        h: &[R],
        eri: &[R],
        constant: R,
    ) -> Result<Self> {
        if h.len() != m * m || eri.len() != product(&[m, m, m, m])? {
            return Err(invalid("the integrals have the wrong size"));
        }
        let scale = h
            .iter()
            .chain(eri)
            .fold(R::constant(1.), |a: R, v| a.max(v.mag()));
        // The pair matrix (m^2 x m^2) and its eigenvectors.
        let _memory = ctx.reserve(product(&[m, m, m, m, 8 * 3])?)?;
        for p in 0..m {
            for q in 0..m {
                if (h[p * m + q] - h[q * m + p]).mag() > reachable::<R>(1e-9) * scale {
                    return Err(invalid("the one-body matrix is not symmetric"));
                }
                for r in 0..m {
                    for s in 0..m {
                        let a = eri[((p * m + q) * m + r) * m + s];
                        let b = eri[((q * m + p) * m + s) * m + r];
                        if (a - b).mag() > reachable::<R>(1e-9) * scale {
                            return Err(invalid(
                                "the two-body tensor lacks the symmetry <pq|rs> = <qp|sr> the \
                                 factorization needs",
                            ));
                        }
                    }
                }
            }
        }
        let factorization = spatial_double_factorization(
            h,
            m,
            Some((eri, m)),
            None,
            None,
            None,
            R::constant(LEAF_TOLERANCE),
            R::constant(COEFFICIENT_TOLERANCE),
            None,
            constant,
        )
        .map_err(invalid)?;
        Self::from_factorization(ctx, &factorization)
    }

    /// Measurement plan of a spinor model over its `n` spinor modes (qubit `j` is mode `j`): the
    /// complex Hermitian one-body matrix `h` (`n x n`), the tensor `g` of
    /// `H_2 = 1/2 sum g_pqrs a^+_p a^+_q a_s a_r` (`g_pqrs = (pr|qs)`) and the constant.
    ///
    /// The pair matrix, projected on the orthonormal basis of the Hermitian `n x n` matrices, is
    /// real symmetric; its eigenvectors are Hermitian leaves `L_k` of weight `lambda_k`, so
    /// `H_2 = 1/2 sum_k lambda_k (O_k^2 - Q_k)` with `O_k = sum L_pr a^+_p a_r` and the one-body
    /// `Q_k` of `L_k^2` folded into the one-body basis. Each leaf and the one-body term is a
    /// diagonal observable after the complex Givens network of its eigenvectors
    /// ([`complex_basis_rotation`]). Refuses a tensor without the pair symmetry
    /// `g_pqrs = g_qpsr` or the Hermiticity `g_pqrs = conj g_rspq`, and a non-Hermitian `h`.
    pub fn from_spinor(
        ctx: &Context,
        n: usize,
        h: &[Complex<R>],
        g: &[Complex<R>],
        constant: R,
    ) -> Result<Self> {
        use mandacaru_math::linalg::real_eigen;
        if h.len() != n * n || g.len() != product(&[n, n, n, n])? || n == 0 {
            return Err(invalid("the spinor integrals have the wrong size"));
        }
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
        let scale = h
            .iter()
            .chain(g)
            .fold(R::constant(1.), |a: R, v| a.max(cnorm(*v)));
        // The pair matrix over the Hermitian basis (`n^4` reals) and the leaves.
        let _memory = ctx.reserve(product(&[n, n, n, n, 8 * 3])?)?;
        for p in 0..n {
            for q in 0..n {
                if cnorm(h[p * n + q] - h[q * n + p].conj()) > reachable::<R>(1e-9) * scale {
                    return Err(invalid("the spinor one-body matrix is not Hermitian"));
                }
                for r in 0..n {
                    for s in 0..n {
                        let value = g[at(p, q, r, s)];
                        if cnorm(value - g[at(q, p, s, r)]) > reachable::<R>(1e-9) * scale
                            || cnorm(value - g[at(r, s, p, q)].conj())
                                > reachable::<R>(1e-9) * scale
                        {
                            return Err(invalid(
                                "the spinor two-body tensor lacks the pair symmetry or the \
                                 Hermiticity the factorization needs",
                            ));
                        }
                    }
                }
            }
        }
        let size = n * n;
        let units: Vec<Vec<(usize, usize, Complex<R>)>> =
            (0..size).map(|a| hermitian_unit(n, a)).collect();
        let mut pairs = DMatrix::<R>::zeros(size, size);
        let mut imaginary = R::ZERO;
        for (a, left) in units.iter().enumerate() {
            for (b, right) in units.iter().enumerate() {
                let mut value = Complex::<R>::default();
                for &(p, r, x) in left {
                    for &(q, s, y) in right {
                        value += x.conj() * y.conj() * g[at(p, q, r, s)];
                    }
                }
                imaginary = imaginary.max(value.im.mag());
                pairs[(a, b)] = value.re;
            }
        }
        if imaginary > reachable::<R>(1e-9) * scale {
            return Err(invalid(
                "the spinor two-body tensor is not a sum of products of Hermitian pair densities",
            ));
        }
        let (weights, vectors) = real_eigen((&pairs + pairs.transpose()) * R::constant(0.5))?;
        let largest = weights.iter().fold(R::ZERO, |a, w| a.max(w.mag()));
        let mut effective = DMatrix::from_row_slice(n, n, h);
        let mut leaves = Vec::new();
        let mut dropped = R::constant(0.);
        for (k, &weight) in weights.iter().enumerate() {
            if weight.mag() <= R::constant(LEAF_TOLERANCE) * largest {
                dropped += weight * weight;
                continue;
            }
            let mut leaf = DMatrix::<Complex<R>>::zeros(n, n);
            for (a, unit) in units.iter().enumerate() {
                for &(p, r, x) in unit {
                    leaf[(p, r)] += x * vectors[(a, k)];
                }
            }
            let leaf =
                (&leaf + leaf.adjoint()) * Complex::<R>::new(R::constant(0.5), R::constant(0.));
            effective -=
                &leaf * &leaf * Complex::<R>::new(R::constant(0.5) * weight, R::constant(0.));
            leaves.push((weight, leaf));
        }
        let effective = (&effective + effective.adjoint())
            * Complex::<R>::new(R::constant(0.5), R::constant(0.));
        let mut bases = Vec::with_capacity(leaves.len() + 1);
        bases.push(complex_basis(
            ctx,
            effective,
            R::constant(1.),
            false,
            R::constant(COEFFICIENT_TOLERANCE),
        )?);
        for (weight, leaf) in leaves {
            bases.push(complex_basis(
                ctx,
                leaf,
                R::constant(0.5) * weight,
                true,
                R::constant(COEFFICIENT_TOLERANCE),
            )?);
        }
        Ok(Self {
            constant,
            bases,
            truncation_error: dropped.root(),
        })
    }

    /// The plan of a spin-free model that holds its own double factorization, from the parts its
    /// operator pairs (`DoubleFactorized::pairings`, as `(sign, matrix)`): the `m x m` one-body
    /// matrix `h` (the model's, complex storage), the parts `P` (Hermitian, over the `m` spatial
    /// orbitals) and the scalar `constant`. The model's Hamiltonian is
    /// `constant + sum_pr h_pr E_pr + (1/2) sum_P s_P (O_P^2 - Q_P)` with `O_P = sum_sigma sum_pr
    /// P_pr a^+_{p sigma} a_{r sigma}` and `Q_P` the one-body operator of `P^2`; the plan measures
    /// `O_P^2` as `(sum_k lambda_k (n_{k up} + n_{k down}))^2` in the eigenorbitals of `P`, and
    /// folds `-(1/2) sum_P s_P P^2` into the one-body basis, so `<H>` is the model's energy exactly,
    /// whatever its truncation (the plan cuts nothing: [`Self::truncation_error`] is zero).
    ///
    /// The rotations are the real Givens networks of `P`'s eigenvectors, block diagonal in spin:
    /// a part or a one-body matrix with an imaginary element (complex Bloch orbitals) is refused by
    /// name, and the spinor route ([`Self::from_spinor_pairings`]) takes it.
    pub fn from_pairings(
        ctx: &Context,
        m: usize,
        h: &[Complex<R>],
        pairings: impl IntoIterator<Item = (R, DMatrix<Complex<R>>)>,
        constant: R,
    ) -> Result<Self> {
        if m == 0 || h.len() != m * m {
            return Err(invalid("the integrals have the wrong size"));
        }
        let scale = h.iter().fold(R::constant(1.), |a: R, v| a.max(cnorm(*v)));
        let _memory = ctx.reserve(product(&[m, m, 8 * 16])?)?;
        let mut effective = real_part(m, scale, "the one-body matrix", |r, c| h[r * m + c])?;
        let mut bases = Vec::new();
        for (sign, part) in pairings {
            if part.shape() != (m, m) {
                return Err(invalid("a pairing does not match the model's orbitals"));
            }
            let part = real_part(m, scale, "a pairing of the leaves", |r, c| part[(r, c)])?;
            effective -= &part * &part * (R::constant(0.5) * sign);
            let basis = spin_free_basis(ctx, &part, R::constant(0.5) * sign, true)?;
            // A part whose square has no coefficient above the observable's floor measures
            // nothing: its one-body piece is folded above all the same.
            if !basis.observable.terms.is_empty() {
                bases.push(basis);
            }
        }
        let symmetric = (&effective + effective.transpose()) * R::constant(0.5);
        bases.insert(0, spin_free_basis(ctx, &symmetric, R::constant(1.), false)?);
        Ok(Self {
            constant,
            bases,
            truncation_error: R::constant(0.),
        })
    }

    /// The plan of a spinor model that holds its own double factorization, from the parts its
    /// operator pairs (`SpinorFactorized::pairings`, as `(sign, matrix)`), over its `n` spinor
    /// modes (qubit `j` is mode `j`): the Hermitian one-body matrix `h` (`n x n`), the Hermitian
    /// parts `P` and the constant. As [`Self::from_pairings`] with no spin sum, `O_P = sum_pr P_pr
    /// a^+_p a_r`, and the complex Givens network of each part's eigenvectors
    /// ([`complex_basis_rotation`]): the combinations `(L^Q + L^-Q) / sqrt 2` and `i (L^Q - L^-Q) /
    /// sqrt 2` a momentum split gives are complex Hermitian, which that network takes. The plan
    /// applies no cutoff of its own.
    pub fn from_spinor_pairings(
        ctx: &Context,
        n: usize,
        h: &[Complex<R>],
        pairings: impl IntoIterator<Item = (R, DMatrix<Complex<R>>)>,
        constant: R,
    ) -> Result<Self> {
        if n == 0 || h.len() != n * n {
            return Err(invalid("the spinor integrals have the wrong size"));
        }
        let scale = h.iter().fold(R::constant(1.), |a: R, v| a.max(cnorm(*v)));
        let _memory = ctx.reserve(product(&[n, n, 16 * 16])?)?;
        let mut effective = DMatrix::from_row_slice(n, n, h);
        if (&effective - effective.adjoint())
            .iter()
            .any(|v| cnorm(*v) > reachable::<R>(1e-9) * scale)
        {
            return Err(invalid("the spinor one-body matrix is not Hermitian"));
        }
        let mut bases = Vec::new();
        for (sign, part) in pairings {
            if part.shape() != (n, n)
                || (&part - part.adjoint())
                    .iter()
                    .any(|v| cnorm(*v) > reachable::<R>(1e-9) * scale)
            {
                return Err(invalid(
                    "a pairing of the leaves is not a Hermitian matrix over the model's spinors",
                ));
            }
            effective -=
                &part * &part * Complex::<R>::new(R::constant(0.5) * sign, R::constant(0.));
            let basis = complex_basis(ctx, part, R::constant(0.5) * sign, true, R::constant(0.))?;
            if !basis.observable.terms.is_empty() {
                bases.push(basis);
            }
        }
        let hermitian = (&effective + effective.adjoint())
            * Complex::<R>::new(R::constant(0.5), R::constant(0.));
        bases.insert(
            0,
            complex_basis(ctx, hermitian, R::constant(1.), false, R::constant(0.))?,
        );
        Ok(Self {
            constant,
            bases,
            truncation_error: R::constant(0.),
        })
    }

    /// The plan of an existing factorization (see [`Self::from_integrals`] for the conventions).
    pub fn from_factorization(
        ctx: &Context,
        factorization: &DoubleFactorizationData<R>,
    ) -> Result<Self> {
        let mut bases = Vec::with_capacity(factorization.leaves.len() + 1);
        bases.push(real_basis(
            ctx,
            &factorization.one_body_orbitals,
            factorization.one_body_energies.as_slice(),
            R::constant(1.),
            false,
        )?);
        for leaf in &factorization.leaves {
            bases.push(real_basis(
                ctx,
                &leaf.orbitals,
                leaf.coefficients.as_slice(),
                R::constant(0.5) * leaf.weight,
                true,
            )?);
        }
        Ok(Self {
            constant: factorization.constant,
            bases,
            truncation_error: factorization.truncation_error,
        })
    }

    /// An independent copy of the plan in `ctx`: the rotations are cloned and the observables
    /// copied (and charged to `ctx`). A derived problem that measures the same Hamiltonian
    /// carries its plan this way.
    pub fn copy_into(&self, ctx: &Context) -> Result<Self> {
        let mut bases = Vec::with_capacity(self.bases.len());
        for basis in &self.bases {
            bases.push(FactorizedBasis::<R> {
                rotation: basis.rotation.clone(),
                observable: basis.observable.copy_into(ctx)?,
            });
        }
        Ok(Self {
            constant: self.constant,
            bases,
            truncation_error: self.truncation_error,
        })
    }

    /// The plan at the scalar `U`: every angle, weight and observable coefficient rounded once into
    /// `U` (a plan is the same plan, unmoved, at its own scalar).
    pub fn rounded<U: Scalar>(&self, ctx: &Context) -> Result<FactorizedMeasurement<U>> {
        let mut bases = Vec::with_capacity(self.bases.len());
        for basis in &self.bases {
            bases.push(FactorizedBasis::<U> {
                rotation: basis
                    .rotation
                    .iter()
                    .map(|(label, angle)| (label.clone(), U::constant(angle.report())))
                    .collect(),
                observable: basis.observable.rounded::<U>(ctx)?,
            });
        }
        Ok(FactorizedMeasurement {
            constant: U::constant(self.constant.report()),
            bases,
            truncation_error: U::constant(self.truncation_error.report()),
        })
    }

    /// `L + 1`: one basis per leaf plus one for the one-body term. Each basis is a single
    /// qubit-wise commuting group (`I` and `Z` only), so this is also the number of measurement
    /// bases the energy costs.
    pub fn measurement_bases(&self) -> usize {
        self.bases.len()
    }

    /// `<H>` from the readings of a device (Python floats: the one 64-bit interface), the
    /// plan's constant reported to the same type.
    pub fn energy_reported(&self, values: &[f64]) -> Result<f64> {
        if values.len() != self.bases.len() || values.iter().any(|v| !v.is_finite()) {
            return Err(invalid(format!(
                "the factorized energy needs {} finite basis values, got {}",
                self.bases.len(),
                values.len()
            )));
        }
        Ok(self.constant.report() + values.iter().sum::<f64>())
    }

    /// `<H>` from the expectation value of each basis's observable, in basis order.
    pub fn energy(&self, values: &[R]) -> Result<R> {
        if values.len() != self.bases.len() || values.iter().any(|v| !v.is_finite()) {
            return Err(invalid(format!(
                "the factorized energy needs {} finite basis values, got {}",
                self.bases.len(),
                values.len()
            )));
        }
        Ok(self.constant + values.iter().fold(R::ZERO, |a, v| a + *v))
    }

    /// Map this Jordan-Wigner plan onto `encoding` (`jordan_wigner`, `parity`, `parity_reduced`,
    /// or `bravyi_kitaev`). Every diagonal observable stays diagonal (`I`/`Z` only), and each
    /// Givens rotation maps to the corresponding Pauli rotation on `encoding.n_qubits()`.
    pub fn map_encoding(&self, ctx: &Context, encoding: &Encoding) -> Result<Self> {
        if encoding.mapping == "jordan_wigner" {
            return self.copy_into(ctx);
        }
        let mut bases = Vec::with_capacity(self.bases.len());
        for basis in &self.bases {
            if basis.observable.n != encoding.modes {
                return Err(invalid("the measurement plan is not for this register"));
            }
            let observable = encoding.map_operator(ctx, &basis.observable)?;
            let mut rotation = Vec::with_capacity(basis.rotation.len());
            for (label, angle) in &basis.rotation {
                let op = Operator::new(
                    ctx,
                    encoding.modes,
                    &[(
                        label.clone(),
                        Complex::<R>::new(R::constant(1.), R::constant(0.)),
                    )],
                )?;
                let mapped = encoding.map_operator(ctx, &op)?;
                if let Some(t) = mapped.terms.first() {
                    if (t.x, t.z) != (0, 0) {
                        rotation.push((t.label(encoding.n_qubits()), *angle * t.coefficient.re));
                    }
                }
            }
            bases.push(FactorizedBasis::<R> {
                rotation,
                observable,
            });
        }
        Ok(Self {
            constant: self.constant,
            bases,
            truncation_error: self.truncation_error,
        })
    }

    /// Map this plan onto the Z2-tapered register `taper`. Bases whose Givens rotations commute
    /// with all Z2 symmetries keep their rotated diagonal measurement on `taper.width()` qubits;
    /// bases with a rotation that leaves the Z2 sector are conjugated back into the tapered
    /// operator so only commuting terms remain.
    pub fn map_taper(&self, ctx: &Context, taper: &Taper) -> Result<Self> {
        let mut bases = Vec::with_capacity(self.bases.len());
        let width = taper.width();
        for basis in &self.bases {
            if basis.observable.n != taper.n {
                return Err(invalid("the measurement plan is not for this register"));
            }
            let mut mapped_rot = Vec::with_capacity(basis.rotation.len());
            let mut all_commute = true;
            for (label, angle) in &basis.rotation {
                let op = Operator::new(
                    ctx,
                    taper.n,
                    &[(
                        label.clone(),
                        Complex::<R>::new(R::constant(1.), R::constant(0.)),
                    )],
                )?;
                let Some(term) = op.terms.first() else {
                    continue;
                };
                match taper.map_term(term)? {
                    Some(mapped) => {
                        if (mapped.x, mapped.z) != (0, 0) {
                            mapped_rot.push((mapped.label(width), *angle * mapped.coefficient.re));
                        }
                    }
                    None => {
                        all_commute = false;
                        break;
                    }
                }
            }
            if all_commute {
                let mut terms = Vec::with_capacity(basis.observable.terms.len());
                for t in &basis.observable.terms {
                    if let Some(m) = taper.map_term(t)? {
                        terms.push(m);
                    }
                }
                bases.push(FactorizedBasis::<R> {
                    rotation: mapped_rot,
                    observable: Operator::from_terms(ctx, width, terms)?,
                });
            } else {
                let rotated = conjugate_by_rotations::<R>(ctx, &basis.observable, &basis.rotation)?;
                let mut terms = Vec::with_capacity(rotated.terms.len());
                for t in &rotated.terms {
                    if let Some(m) = taper.map_term(t)? {
                        terms.push(m);
                    }
                }
                bases.push(FactorizedBasis::<R> {
                    rotation: Vec::new(),
                    observable: Operator::from_terms(ctx, width, terms)?,
                });
            }
        }
        Ok(Self {
            constant: self.constant,
            bases,
            truncation_error: self.truncation_error,
        })
    }
}

/// Conjugate `op` by the circuit `rotation` (`exp(-i angle P) op exp(i angle P)` for each
/// `(label, angle)` in reverse circuit order).
fn conjugate_by_rotations<R: Scalar>(
    ctx: &Context,
    op: &Operator<R>,
    rotation: &[(String, R)],
) -> Result<Operator<R>> {
    let mut current = op.copy_into(ctx)?;
    for (label, angle) in rotation.iter().rev() {
        let rot_op = Operator::new(
            ctx,
            current.n,
            &[(
                label.clone(),
                Complex::<R>::new(R::constant(1.), R::constant(0.)),
            )],
        )?;
        let Some(&p) = rot_op.terms.first() else {
            continue;
        };
        let (sin2, cos2) = (R::constant(2.) * *angle).sin_cos();
        let mut next_terms = Vec::with_capacity(current.terms.len() * 2);
        for q in &current.terms {
            let anticommutes = ((p.x & q.z).count_ones() + (p.z & q.x).count_ones()) % 2 == 1;
            if !anticommutes {
                next_terms.push(*q);
            } else {
                next_terms.push(Term {
                    coefficient: q.coefficient * cos2,
                    ..*q
                });
                let mut pq = p.times(q);
                pq.coefficient *= Complex::<R>::new(R::constant(0.), -sin2);
                next_terms.push(pq);
            }
        }
        current = Operator::from_terms(ctx, current.n, next_terms)?;
    }
    Ok(current)
}
