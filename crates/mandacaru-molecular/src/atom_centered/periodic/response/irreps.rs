//! The real irreducible representations of a finite group given by its multiplication table,
//! found numerically: a symmetric element of the right regular representation commutes with the
//! left one, so each of its eigenspaces carries one irreducible representation of the left action.
//! A representation whose commutant is the real numbers gives partner projectors, and the
//! response splits into one block per row of it (the other rows repeat its roots); one whose
//! commutant is the complex numbers (a conjugate pair of complex irreps, as of a three-fold axis
//! alone) gives the projector on its whole isotypic component.
use crate::invalid;
use crate::real::MolecularReal;
use mandacaru_math::{linalg::real_eigen, Result};
use nalgebra::DMatrix;

/// One block of the response per representation: the coefficients of its projectors on the group
/// elements. `partners[j][k][g]` is the operator taking row `k` to row `j`; a representation
/// without partners has one row, its isotypic projector.
pub(super) struct Irrep<R> {
    pub partners: Vec<Vec<Vec<R>>>,
}

/// The representations of the group with the product `table[g][h]` of the elements `g` and `h`
/// (element 0 the identity).
pub(super) fn irreps<R: MolecularReal>(table: &[Vec<usize>]) -> Result<Vec<Irrep<R>>> {
    for seed in 1..8 {
        if let Some(found) = attempt(table, seed)? {
            return Ok(found);
        }
    }
    Err(invalid(
        "the irreducible representations of the little group were not separated",
    ))
}

fn attempt<R: MolecularReal>(table: &[Vec<usize>], seed: usize) -> Result<Option<Vec<Irrep<R>>>> {
    let n = table.len();
    // A symmetric commutant element with unrelated coefficients.
    let mut m = DMatrix::<R>::zeros(n, n);
    for g in 0..n {
        let c = R::constant(((g * g * 7 + g * 13 * seed + 3 * seed) % 101) as f64 / 101. + 0.05);
        for h in 0..n {
            let to = table[h][g];
            m[(to, h)] += c;
            m[(h, to)] += c;
        }
    }
    let (values, vectors) = real_eigen(m)?;
    let largest = values.iter().fold(R::ONE, |a, v| a.larger(v.mag()));
    let close = largest * R::constant(1e-6).larger(R::constant(1e3) * R::EPS);
    let loose = R::constant(1e-3);
    let order = R::constant(n as f64);
    let mut found: Vec<(Vec<R>, Irrep<R>)> = vec![];
    let mut first = 0;
    while first < n {
        let mut last = first + 1;
        while last < n && (values[last] - values[last - 1]).mag() <= close {
            last += 1;
        }
        let dim = last - first;
        let space = vectors.columns(first, dim).into_owned();
        // The representation on this space: `D(g) = U^T L(g) U`.
        let matrices: Vec<DMatrix<R>> = (0..n)
            .map(|g| {
                let turned = {
                    let mut out = DMatrix::<R>::zeros(n, dim);
                    for h in 0..n {
                        out.row_mut(table[g][h]).copy_from(&space.row(h));
                    }
                    out
                };
                space.transpose() * turned
            })
            .collect();
        first = last;
        let character: Vec<R> = matrices.iter().map(|d| d.trace()).collect();
        let norm = character.iter().map(|&c| c * c).sum::<R>() / order;
        let real = (norm - R::ONE).mag() < loose;
        if !real && (norm - R::constant(2.)).mag() >= loose {
            return Ok(None);
        }
        let seen = found.iter().any(|(c, _)| {
            c.iter()
                .zip(&character)
                .all(|(&a, &b)| (a - b).mag() < loose)
        });
        if seen {
            continue;
        }
        let partners = if real {
            (0..dim)
                .map(|j| {
                    (0..dim)
                        .map(|k| {
                            matrices
                                .iter()
                                .map(|d| d[(j, k)] * R::constant(dim as f64) / order)
                                .collect()
                        })
                        .collect()
                })
                .collect()
        } else {
            vec![vec![character
                .iter()
                .map(|&c| c * R::constant(dim as f64 / 2.) / order)
                .collect()]]
        };
        found.push((character, Irrep { partners }));
    }
    // Every element of the regular representation belongs to one representation.
    let total: R = found
        .iter()
        .map(|(c, irrep)| {
            let d = c[0];
            if irrep.partners.len() > 1 || (d - R::ONE).mag() < loose {
                d * d
            } else {
                d * d / R::constant(2.)
            }
        })
        .sum();
    if (total - order).mag() >= loose * order {
        return Ok(None);
    }
    Ok(Some(found.into_iter().map(|(_, irrep)| irrep).collect()))
}
