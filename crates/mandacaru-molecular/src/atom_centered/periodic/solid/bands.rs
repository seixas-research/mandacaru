//! The bands of a crystal at k-points other than the ones it was solved on (a path through the
//! Brillouin zone): one non-self-consistent pass that builds the Fock matrix of each k-point from
//! the converged point fields of a solved state (Hartree, scalar and gradient exchange-correlation,
//! and the meta-GGA kinetic slope) on this solid's own Bloch sums, then diagonalizes it.
use super::super::bloch::Cx;
use super::{hermitian, Matrix, Solid, State};
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{linalg::eigen, Result};

impl<R: MolecularReal> Solid<R> {
    /// The eigenvalues (Hartree) of every channel and k-point of this solid, from the fields of
    /// `state`, which must come from a solid on the same atoms, cell and grid. A hybrid state
    /// (exact exchange needs the density matrix at the new k-points) raises.
    pub fn bands(&self, state: &State<R>) -> Result<Vec<Vec<Vec<f64>>>> {
        if state.exchange_fraction > 0. {
            return Err(invalid(
                "the bands along a path need the point fields of the state: a hybrid functional's exact exchange has no such field",
            ));
        }
        let n = self.grid.len();
        if state.hartree.len() != n {
            return Err(invalid(
                "the state belongs to another grid than this solid's",
            ));
        }
        let half = R::constant(0.5);
        let ones = vec![R::ONE; n];
        let mut out = vec![];
        for ch in 0..state.channels {
            let v_eff: Vec<R> = (0..n)
                .map(|g| (state.hartree[g] + state.scalar[ch][g]) * self.weight[g])
                .collect();
            let field: Option<[Vec<R>; 3]> =
                state.vector.get(ch).filter(|v| v[0].len() == n).map(|v| {
                    std::array::from_fn(|a| (0..n).map(|g| v[a][g] * self.weight[g]).collect())
                });
            let mut channel = vec![];
            for k in 0..self.kpoints.len() {
                let b = &self.bloch[k];
                let mut f =
                    &self.kinetic[k] + &self.nuclear[k] + Cx::cross(&b.value, &b.value, &v_eff);
                if let Some(u) = &field {
                    let grad = Cx::combine(&b.gradient, u);
                    f += Cx::cross(&b.value, &grad, &ones);
                    f += Cx::cross(&grad, &b.value, &ones);
                }
                if !state.tau_slope.is_empty() {
                    let w: Vec<R> = (0..n)
                        .map(|g| half * state.tau_slope[ch][g] * self.weight[g])
                        .collect();
                    for ax in 0..3 {
                        f += Cx::cross(&b.gradient[ax], &b.gradient[ax], &w);
                    }
                }
                let x = self.orthogonalizer(k)?;
                let transformed: Matrix<R> = hermitian(&(x.adjoint() * hermitian(&f) * &x));
                let (values, _) = eigen(transformed)?;
                channel.push(values.iter().map(|v| v.report()).collect::<Vec<f64>>());
            }
            out.push(channel);
        }
        Ok(out)
    }
}
