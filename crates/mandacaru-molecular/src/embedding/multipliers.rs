//! The orbital multipliers of an embedded force that do not depend on how the integrals and the
//! Fock operator are built (a molecule, or a crystal at Gamma): the localization conditions and
//! the conjugate-gradient solve of the coupled-perturbed equations.
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{Context, Result};
use nalgebra::{DMatrix, DVector};

fn sym<R: MolecularReal>(x: &DMatrix<R>) -> DMatrix<R> {
    (x + x.transpose()) * R::constant(0.5)
}

fn largest<R: MolecularReal>(x: &DMatrix<R>) -> R {
    x.iter().fold(R::ZERO, |m, v| m.larger(v.mag()))
}

/// The multipliers of the localization conditions `g(st) = 0` among the occupied orbitals
/// `basis_l[0..nocc]` (the first `na` are A's): Pipek-Mezey (one region per atom) or SPADE (one
/// region of all active atoms, only A-B pairs), with Loewdin (`lowdin`) or Mulliken populations
/// of `regions` (a mask of basis functions each). Their orbital derivative is added to the
/// columns of `w`; the returned matrix is their derivative with respect to the overlap.
pub(crate) fn localization_multipliers<R: MolecularReal>(
    overlap: &DMatrix<R>,
    regions: &[Vec<bool>],
    (lowdin, spade): (bool, bool),
    (na, nocc): (usize, usize),
    basis_l: &DMatrix<R>,
    w: &mut DMatrix<R>,
) -> Result<DMatrix<R>> {
    let single = std::mem::size_of::<R>() == 4;
    let m = overlap.nrows();
    let half = R::constant(0.5);
    let two_ = R::constant(2.);
    let (root, root_vectors, root_values) = {
        let (values, vectors) = mandacaru_math::linalg::checked_lower_symmetric(sym(overlap))?;
        let roots: Vec<R> = values.iter().map(|v| v.root()).collect();
        let scaled = DMatrix::from_fn(m, m, |i, j| vectors[(i, j)] * roots[j]);
        (&scaled * vectors.transpose(), vectors, roots)
    };
    let projected = |x: &DMatrix<R>, rows: &[bool]| -> DMatrix<R> {
        DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| {
            if rows[i] {
                x[(i, j)]
            } else {
                R::ZERO
            }
        })
    };
    let operators: Vec<DMatrix<R>> = regions
        .iter()
        .map(|rows| {
            if lowdin {
                sym(&(&root * projected(&root, rows)))
            } else {
                sym(&projected(overlap, rows))
            }
        })
        .collect();
    let occupied_l = basis_l.columns(0, nocc).into_owned();
    let q: Vec<DMatrix<R>> = operators
        .iter()
        .map(|o| sym(&(occupied_l.transpose() * o * &occupied_l)))
        .collect();
    let pairs: Vec<(usize, usize)> = (0..nocc)
        .flat_map(|s| (s + 1..nocc).map(move |u| (s, u)))
        .filter(|&(s, u)| !spade || (s < na && u >= na))
        .collect();
    let np = pairs.len();
    let mut z_loc = vec![R::ZERO; np];
    if np > 0 {
        let mut jacobian = DMatrix::<R>::zeros(np, np);
        for (col, &(u, v)) in pairs.iter().enumerate() {
            let mut theta = DMatrix::<R>::zeros(nocc, nocc);
            theta[(u, v)] = R::ONE;
            theta[(v, u)] = -R::ONE;
            for qa in &q {
                let dq = qa * &theta - &theta * qa;
                for (row, &(s, o)) in pairs.iter().enumerate() {
                    jacobian[(row, col)] += if spade {
                        dq[(s, o)]
                    } else {
                        dq[(s, o)] * (qa[(s, s)] - qa[(o, o)])
                            + qa[(s, o)] * (dq[(s, s)] - dq[(o, o)])
                    };
                }
            }
        }
        let rhs = DVector::from_fn(np, |i, _| {
            let (s, u) = pairs[i];
            -(w[(s, u)] - w[(u, s)])
        });
        let (values, vectors) = mandacaru_math::linalg::checked_lower_symmetric(sym(&jacobian))?;
        let top = values.iter().fold(R::ZERO, |m, v| m.larger(v.mag()));
        let cut = top * R::constant(if single { 1e-4 } else { 1e-8 });
        let mut z = DVector::<R>::zeros(np);
        for (k, &value) in values.iter().enumerate() {
            let v = vectors.column(k);
            let along = v.dot(&rhs);
            if value.mag() > cut {
                z += v * (along / value);
            } else if along.mag() > R::constant(if single { 1e-2 } else { 1e-6 }) {
                return Err(invalid(
                    "the energy depends on a flat direction of the localization: the embedded force is not defined",
                ));
            }
        }
        z_loc = z.iter().copied().collect();
    }
    let mut overlap_weight = DMatrix::<R>::zeros(m, m);
    for (atom, qa) in q.iter().enumerate() {
        let mut grad = DMatrix::<R>::zeros(nocc, nocc);
        for (&z, &(s, u)) in z_loc.iter().zip(&pairs) {
            if spade {
                grad[(s, u)] += half * z;
                grad[(u, s)] += half * z;
            } else {
                let d = half * z * (qa[(s, s)] - qa[(u, u)]);
                grad[(s, u)] += d;
                grad[(u, s)] += d;
                grad[(s, s)] += z * qa[(s, u)];
                grad[(u, u)] -= z * qa[(s, u)];
            }
        }
        let image = basis_l.transpose() * &operators[atom] * &occupied_l * &grad * two_;
        for p in 0..nocc {
            for row in 0..m {
                w[(row, p)] += image[(row, p)];
            }
        }
        let n = &occupied_l * &grad * occupied_l.transpose();
        let rows = &regions[atom];
        if lowdin {
            let pn = projected(&(&root * &n), rows);
            let z = &pn + pn.transpose();
            let mut inner = root_vectors.transpose() * z * &root_vectors;
            for i in 0..m {
                for j in 0..m {
                    inner[(i, j)] /= root_values[i] + root_values[j];
                }
            }
            overlap_weight += sym(&(&root_vectors * inner * root_vectors.transpose()));
        } else {
            overlap_weight += sym(&projected(&n, rows));
        }
    }
    Ok(overlap_weight)
}

/// Preconditioned conjugate gradients for the coupled-perturbed equations `apply(z) = rhs`, to
/// `tolerance` in the largest residual element. `may_stall` accepts a residual that no longer
/// halves (a float32 or a solvated kernel).
pub(crate) fn conjugate_gradient<R: MolecularReal>(
    ctx: &Context,
    rhs: &DMatrix<R>,
    apply: impl Fn(&DMatrix<R>) -> Result<DMatrix<R>>,
    precondition: impl Fn(&DMatrix<R>) -> DMatrix<R>,
    tolerance: R,
    may_stall: bool,
) -> Result<DMatrix<R>> {
    let dot = |a: &DMatrix<R>, b: &DMatrix<R>| a.dot(b);
    let mut z = DMatrix::<R>::zeros(rhs.nrows(), rhs.ncols());
    if largest(rhs) > R::ZERO {
        let mut r = rhs.clone();
        let mut s = precondition(&r);
        let mut p = s.clone();
        let mut rs = dot(&r, &s);
        let mut best = largest(&r);
        let mut stalled = 0;
        for _ in 0..200 {
            ctx.check_cancelled()?;
            let ap = apply(&p)?;
            let curvature = dot(&p, &ap);
            if curvature <= R::ZERO {
                if largest(&r) <= tolerance.root() {
                    break;
                }
                return Err(invalid(
                    "the orbital Hessian of the Kohn-Sham state is not positive definite",
                ));
            }
            let step = rs / curvature;
            z += &p * step;
            r -= ap * step;
            let size = largest(&r);
            if size <= tolerance {
                break;
            }
            if size < best * R::constant(0.5) {
                (best, stalled) = (size, 0);
            } else {
                stalled += 1;
                if may_stall && stalled > 12 {
                    break;
                }
            }
            s = precondition(&r);
            let next = dot(&r, &s);
            p = &s + p * (next / rs);
            rs = next;
        }
    }
    Ok(z)
}
