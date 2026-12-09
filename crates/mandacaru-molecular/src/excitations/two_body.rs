//! The effective two-body density of a Hartree-Fock excited state as Coulomb forms, built without
//! an `m^4` object or an `m^2 x m^2` eigenproblem.
//!
//! The explicit derivative of a CIS or TDHF Lagrangian (`Ground::hartree_fock_explicit`) contracts
//! `C[D, D] + C[D, P] + C[P, D] + 2 C[T, T] + 2 C[iT', iT']`, the bilinear
//! `C[x, y] = J(x, y) - sum_s K(x_s, y_s)` of the occupied density `D`, the relaxed difference
//! density `P`, the symmetric transition density `T` and the antisymmetric imaginary one `iT'`
//! (every matrix in the raw atomic basis, per spin). Each term is a product of two `m x m`
//! matrices, so each has a form structure of its own and an eigenproblem of size `m` at most:
//!
//! * the Coulomb part `(D | D / 2 + P) + (T | T)` (`T` summed over the spins, `a = D` summed):
//!   [`cross_forms`] and one dense form;
//! * the exchange of `D` with `D / 2 + P`, `-K(D, D / 2 + P)`: [`exchange_forms`], one form per
//!   eigenpair of `D / 2 + P` and occupied orbital;
//! * the exchange of a transition density with itself, `K(x, x) = sum_ij w_i w_j (l_i r_j | r_i
//!   l_j)` for `x = sum_i w_i l_i r_i^T`: [`exchange_self_forms`], with the eigenpairs of `T`
//!   (`l = r`: one form per pair of eigenvectors) or the singular pairs of the occupied-virtual
//!   block of `iT'` (`x = sum_k s_k (l_k r_k^T - r_k l_k^T)`: two forms per pair of terms). The
//!   eigenpairs of the symmetric matrix `[[0, B], [B^T, 0]]` give the singular pairs without a
//!   singular value decomposition (nalgebra's is wrong by 1e-5 on a wide, nearly rank-deficient
//!   block).
//!
//! A closed shell's two spins have the same exchange (the transition and imaginary densities
//! enter quadratically), so it is built once and counted twice. A form stores `2 m c` numbers, so
//! the density holds `forms x m` numbers where the dense tensor held `m^4`.
//!
//! Everything is generic in the scalar `R` of the calculation, the thresholds that bound
//! eigenvalue noise raised to a few roundings of `R` (at `f64` they are the values as written).
use crate::invalid;
use crate::real::MolecularReal;
use crate::{
    variational_gradient::forms::cross_forms, variational_gradient::forms::exchange_forms,
    variational_gradient::forms::Form, variational_gradient::forms::FormSet,
};
use mandacaru_math::gemm::raised_tolerance;
use mandacaru_math::{linalg::real_eigen, Result};
use nalgebra::{DMatrix, DVector};

/// One spin channel of the excited state: its canonical orbitals in the raw atomic basis
/// (columns, `m x m`), its occupied count and the densities of that spin as canonical-orbital
/// matrices (`m x m`): the relaxed difference density `P`, the symmetric transition density `T`
/// (occupied-virtual) and the antisymmetric imaginary one `T'` (`[[0, B], [-B^T, 0]]`).
pub struct SpinDensities<'a, R = f64> {
    pub raw: &'a DMatrix<R>,
    pub occupied: usize,
    pub relaxed: &'a DMatrix<R>,
    pub transition: &'a DMatrix<R>,
    pub imaginary: &'a DMatrix<R>,
}

/// The eigenvalues of a decomposition below this fraction of the largest are dropped.
fn negligible<R: MolecularReal>() -> R {
    raised_tolerance::<R>(1e-14, 16)
}

/// `weight * left right^T`, the vectors over the raw atomic basis.
struct Term<R> {
    weight: R,
    left: DVector<R>,
    right: DVector<R>,
    /// `left == right`: the term is a symmetric matrix.
    symmetric: bool,
}

fn sym<R: MolecularReal>(x: &DMatrix<R>) -> DMatrix<R> {
    (x + x.transpose()) * R::constant(0.5)
}

/// The terms `mu_j a_j a_j^T` of the symmetric part of the canonical-orbital matrix `x`.
fn symmetric_terms<R: MolecularReal>(raw: &DMatrix<R>, x: &DMatrix<R>) -> Result<Vec<Term<R>>> {
    let (values, vectors) = real_eigen(sym(x))?;
    let largest = values.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
    let negligible = negligible::<R>();
    let mut terms = Vec::new();
    for (j, &weight) in values.iter().enumerate() {
        if weight.mag() > negligible * largest {
            let a = raw * vectors.column(j);
            terms.push(Term {
                weight,
                left: a.clone(),
                right: a,
                symmetric: true,
            });
        }
    }
    Ok(terms)
}

/// The terms of an occupied-virtual antisymmetric canonical-orbital matrix `[[0, B], [-B^T, 0]]`
/// (`o` occupied): `sum_k s_k (l_k r_k^T - r_k l_k^T)` over the singular triples `(s_k, l_k, r_k)`
/// of `B`, each positive eigenpair `(s_k, (l_k; r_k) / sqrt 2)` of `[[0, B], [B^T, 0]]`.
fn antisymmetric_terms<R: MolecularReal>(
    raw: &DMatrix<R>,
    o: usize,
    x: &DMatrix<R>,
) -> Result<Vec<Term<R>>> {
    let m = x.nrows();
    let v = m - o;
    let mut symmetric = DMatrix::<R>::zeros(m, m);
    let mut miss = x.view((0, 0), (o, o)).norm_squared() + x.view((o, o), (v, v)).norm_squared();
    for i in 0..o {
        for a in 0..v {
            let b = x[(i, o + a)];
            let gap = b + x[(o + a, i)];
            miss += gap * gap;
            symmetric[(i, o + a)] = b;
            symmetric[(o + a, i)] = b;
        }
    }
    if miss.root() > raised_tolerance::<R>(1e-10, 64) * (R::ONE + x.norm()) {
        return Err(invalid(
            "the imaginary transition density must be antisymmetric and occupied-virtual",
        ));
    }
    let (values, vectors) = real_eigen(symmetric)?;
    let largest = values.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
    let negligible = negligible::<R>();
    let root_two = R::constant(std::f64::consts::SQRT_2);
    let mut terms = Vec::new();
    for (j, &s) in values.iter().enumerate() {
        if s <= negligible * largest {
            continue;
        }
        let w = vectors.column(j);
        let left = raw.columns(0, o) * (w.rows(0, o) * root_two);
        let right = raw.columns(o, v) * (w.rows(o, v) * root_two);
        terms.push(Term {
            weight: s,
            left: left.clone(),
            right: right.clone(),
            symmetric: false,
        });
        terms.push(Term {
            weight: -s,
            left: right,
            right: left,
            symmetric: false,
        });
    }
    Ok(terms)
}

/// `|lambda| ||sym(U V^T)||^2`, the size the drop rule of [`FormSet`] reads, in `O(m c^2)`:
/// `||sym(U V^T)||^2 = (tr(U^T U V^T V) + tr((V^T U)^2)) / 2`.
fn size<R: MolecularReal>(lambda: R, u: &DMatrix<R>, v: &DMatrix<R>) -> R {
    let (uu, vv, vu) = (u.tr_mul(u), v.tr_mul(v), v.tr_mul(u));
    lambda.mag() * R::constant(0.5) * (uu.component_mul(&vv).sum() + (&vu * &vu).trace())
}

fn column<R: MolecularReal>(x: &DVector<R>) -> DMatrix<R> {
    DMatrix::from_column_slice(x.len(), 1, x.as_slice())
}

/// The forms of the energy `kappa K(x, x)`, `K(x, y) = sum x_ab y_dc (ac|bd)`, of the matrix
/// `x = sum_i w_i l_i r_i^T`: `K(x, x) = sum_ij w_i w_j (l_i r_j | r_i l_j)`, the pair `(i, j)`
/// equal to `(j, i)`. A pair whose two densities are the same function is one form; a pair of
/// two different densities `(rho_1 | rho_2) = [(rho_1 + rho_2 | rho_1 + rho_2) - (rho_1 - rho_2 |
/// rho_1 - rho_2)] / 4` is two, each of rank two.
fn exchange_self_forms<R: MolecularReal>(set: &mut FormSet<R>, terms: &[Term<R>], kappa: R) {
    for (i, a) in terms.iter().enumerate() {
        for b in &terms[i..] {
            let weight = kappa
                * a.weight
                * b.weight
                * if std::ptr::eq(a, b) {
                    R::ONE
                } else {
                    R::constant(2.)
                };
            if std::ptr::eq(a, b) || (a.symmetric && b.symmetric) {
                let (u, v) = (column(&a.left), column(&b.right));
                let lambda = R::constant(2.) * weight;
                set.push(
                    Form {
                        lambda,
                        u: u.clone(),
                        v: v.clone(),
                    },
                    size(lambda, &u, &v),
                );
                continue;
            }
            let v = DMatrix::from_columns(&[b.right.clone(), b.left.clone()]);
            let half = R::constant(0.5);
            for (sign, lambda) in [(R::ONE, half * weight), (-R::ONE, -half * weight)] {
                let u = DMatrix::from_columns(&[a.left.clone(), &a.right * sign]);
                let s = size(lambda, &u, &v);
                set.push(
                    Form {
                        lambda,
                        u,
                        v: v.clone(),
                    },
                    s,
                );
            }
        }
    }
}

/// The Coulomb forms of the Hartree-Fock excited state's effective two-body density, over the raw
/// atomic basis (`E_2 = 1/2 sum_k lambda_k (rho_k | rho_k)`, `rho_k = sum_c (phi u_c)(phi v_c)`):
/// `C[D, D] / 2 + C[D, P] + C[T, T] + C[iT', iT']` of the module documentation, with `D` the
/// occupied orbitals of each spin. A closed shell (`closed`) takes its beta channel as the alpha
/// one's in the exchange (its Coulomb part reads both channels).
pub fn forms<R: MolecularReal>(
    spins: [SpinDensities<'_, R>; 2],
    closed: bool,
) -> Result<Vec<Form<R>>> {
    let m = spins[0].raw.nrows();
    for s in &spins {
        let matrices = [s.raw, s.relaxed, s.transition, s.imaginary];
        if s.occupied > m || matrices.iter().any(|x| x.shape() != (m, m)) {
            return Err(invalid(
                "the spin densities of an excited state must be m x m over m orbitals",
            ));
        }
    }
    let half = R::constant(0.5);
    let atomic =
        |s: &SpinDensities<'_, R>, x: &DMatrix<R>| sym(&(s.raw * x * s.raw.transpose()));
    let occupied: [DMatrix<R>; 2] =
        [0, 1].map(|k| spins[k].raw.columns(0, spins[k].occupied).into_owned());
    let density = |k: usize| &occupied[k] * occupied[k].transpose();
    let (d, p, t) = (
        density(0) + density(1),
        atomic(&spins[0], spins[0].relaxed) + atomic(&spins[1], spins[1].relaxed),
        atomic(&spins[0], spins[0].transition) + atomic(&spins[1], spins[1].transition),
    );
    let mut set = FormSet::<R>::new();
    // (D | D / 2 + P) + (T | T): the energies `C[D, D] / 2 + C[D, P] + C[T, T]`'s Coulomb part.
    cross_forms(&mut set, &d, &(&d * half + p), R::ONE);
    if t.norm() > R::ZERO {
        set.keep(Form::from_matrix(R::constant(2.), &t));
    }
    let (channels, count) = if closed {
        (1, R::constant(2.))
    } else {
        (2, R::ONE)
    };
    for k in 0..channels {
        let spin = &spins[k];
        // -K(D, D / 2 + P) of this spin.
        let l = density(k) * half + atomic(spin, spin.relaxed);
        exchange_forms(&mut set, &l, &occupied[k], -count)?;
        // -K(T, T) and +K(iT', iT').
        exchange_self_forms(
            &mut set,
            &symmetric_terms(spin.raw, spin.transition)?,
            -count,
        );
        exchange_self_forms(
            &mut set,
            &antisymmetric_terms(spin.raw, spin.occupied, spin.imaginary)?,
            count,
        );
    }
    set.finish()
}
