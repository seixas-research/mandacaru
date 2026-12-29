//! The pairs of a density fit sampled on a k mesh whose bra points are the irreducible ones of
//! the space or magnetic group (and of time reversal) and whose ket points run over the whole
//! mesh: the orbitals at a ket point are those of its irreducible point carried by the operation
//! that takes it there ([`super::exact_k`] builds that map), and at each bra point `k` the ket
//! points are further reduced by the little group of `k`, the operator then being completed by the
//! average over that group. A list without reduction (no group, or a group that maps no point of
//! the mesh onto another) keeps the bra points as the ket points: the fit is then the plain sum
//! over every pair of k-points.
use super::{bloch::Bloch, solid::Solid};
use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::Arc;

type Matrix<R> = DMatrix<Complex<R>>;

/// The ket points of the mesh and the pairs of every irreducible point with them.
pub(super) struct MeshPairs {
    /// The bra points are the irreducible ones and the ket points the whole mesh.
    pub reduced: bool,
    /// The fractional coordinates of the ket points.
    pub fraction: Vec<[f64; 3]>,
    /// For each irreducible point, `(ket point, weight)`: the weight includes the size of the
    /// little-group orbit the ket point stands for.
    pub pairs: Vec<Vec<(usize, f64)>>,
}

/// The occupied orbitals of one ket point and their occupations (empty for a point no pair uses).
pub(super) type Ket<R> = (Matrix<R>, Vec<R>);

impl<R: MolecularReal> Solid<R> {
    /// Whether the irreducible points of this solid stand for more points of the mesh, so the ket
    /// points of a fit are images of them: a star reduction, or a list in which `k` and `-k` are
    /// merged by time reversal.
    pub(super) fn mesh_reduced(&self) -> bool {
        self.kpoints.len() != self.full_kpoints.len()
            || (self.time_reversal
                && self.full_kpoints.iter().any(|k| {
                    !self.full_kpoints.iter().any(|q| {
                        (0..3).all(|i| {
                            let d = q.fraction[i] + k.fraction[i];
                            (d - d.round()).abs() < 1e-8
                        })
                    })
                }))
    }

    /// The ket points of the mesh and the pairs of every irreducible point.
    pub(super) fn mesh_pairs(&self) -> Result<MeshPairs> {
        if !self.mesh_reduced() {
            let all: Vec<(usize, f64)> = self
                .kpoints
                .iter()
                .enumerate()
                .map(|(j, k)| (j, k.weight))
                .collect();
            return Ok(MeshPairs {
                reduced: false,
                fraction: self.kpoints.iter().map(|k| k.fraction).collect(),
                pairs: vec![all; self.kpoints.len()],
            });
        }
        let mesh = self.pair_mesh()?;
        Ok(MeshPairs {
            reduced: true,
            fraction: mesh.points.iter().map(|p| p.fraction).collect(),
            pairs: mesh
                .little
                .iter()
                .map(|little| {
                    little
                        .reps
                        .iter()
                        .map(|&(j, size)| (j, mesh.points[j].weight * size as f64))
                        .collect()
                })
                .collect(),
        })
    }

    /// The Bloch sums of the basis at the ket point `j`.
    pub(super) fn ket_bloch(&self, pairs: &MeshPairs, j: usize) -> Result<Arc<Bloch<R>>> {
        if !pairs.reduced {
            return Ok(self.bloch_k(j));
        }
        let mesh = self.pair_mesh()?;
        Ok(mesh.table.full(&self.ctx, &self.grid, j))
    }

    /// The occupied orbitals of every ket point of a reduced mesh, channel-major over the ket
    /// points: those of the irreducible points (channel-major over them, `coefficients` and
    /// `occupations`) carried by the operation that takes each to its ket point.
    pub(super) fn reduced_kets(
        &self,
        pairs: &MeshPairs,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
    ) -> Result<Vec<Ket<R>>> {
        let mesh = self.pair_mesh()?;
        let nk = self.kpoints.len();
        let nc = coefficients[0].nrows() / self.m();
        let mut needed = vec![false; pairs.fraction.len()];
        for (j, _) in pairs.pairs.iter().flatten() {
            needed[*j] = true;
        }
        let mut out = vec![];
        for channel in 0..coefficients.len() / nk {
            let sources = (0..nk)
                .map(|r| {
                    let b = channel * nk + r;
                    self.invariant_source(mesh, r, &coefficients[b], &occupations[b], nc)
                })
                .collect::<Result<Vec<_>>>()?;
            for (j, &need) in needed.iter().enumerate() {
                self.ctx.check_cancelled()?;
                let (r, e) = mesh.carrier[j];
                let source = &sources[r];
                out.push(if need && !source.occupations.is_empty() {
                    (
                        self.carried_orbitals(r, e, &source.coefficients, nc),
                        source.occupations.clone(),
                    )
                } else {
                    (Matrix::<R>::zeros(coefficients[0].nrows(), 0), vec![])
                });
            }
        }
        Ok(out)
    }

    /// The values (one `points x bands` pair per spin component) of the orbitals of the ket point
    /// `j`.
    pub(super) fn ket_values(
        &self,
        pairs: &MeshPairs,
        j: usize,
        c: &Matrix<R>,
    ) -> Result<Vec<(DMatrix<R>, DMatrix<R>)>> {
        let m = self.m();
        let bloch = self.ket_bloch(pairs, j)?;
        Ok((0..c.nrows() / m)
            .map(|s| {
                let part = DMatrix::from_fn(m, c.ncols(), |a, i| c[(s * m + a, i)]);
                bloch.value.bands(&part)
            })
            .collect())
    }

    /// An operator on the basis at the irreducible point `r` completed over its little group (the
    /// operator itself on a mesh that is not reduced).
    pub(super) fn mesh_average(
        &self,
        pairs: &MeshPairs,
        r: usize,
        op: Matrix<R>,
    ) -> Result<Matrix<R>> {
        if !pairs.reduced {
            return Ok(op);
        }
        let mesh = self.pair_mesh()?;
        let nc = op.nrows() / self.m();
        let group = &mesh.little[r].group;
        let mut sum = Matrix::<R>::zeros(op.nrows(), op.ncols());
        for &e in group {
            sum += self.carried_operator(r, e, &op, nc);
        }
        Ok(sum * Complex::new(R::constant(1. / group.len() as f64), R::ZERO))
    }
}
