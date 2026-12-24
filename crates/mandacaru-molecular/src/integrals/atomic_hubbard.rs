//! DFT+U on an all-electron numerical-orbital basis: the correlated shell of an atom is the
//! Loewdin-orthonormalized first radial function of its channel, so the occupation matrix of the
//! shell is the block of `S^(1/2) D S^(1/2)` of that function's `2l+1` components.
use super::*;
use crate::hubbard::{MolecularHubbard, MolecularHubbardShell};
use mandacaru_models::{elements::SYMBOLS, hubbard_request::Request};
use num_complex::Complex;

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// These integrals carrying the `hubbard_u` request: every atom of a named element gets the
    /// shell of the entry's angular momentum. An element the request names that the molecule
    /// lacks, or a channel its basis has no function of, raises (the request is never partly
    /// applied). Only an `NAO-AE` basis has such shells.
    pub fn with_atomic_hubbard(mut self, request: &Request) -> Result<Self> {
        if self.atomic.is_none() {
            return Err(invalid(
                "the Loewdin shell of hubbard_u is built for the NAO-AE basis only",
            ));
        }
        if request.entries.is_empty() {
            return Err(invalid("hubbard_u names no element"));
        }
        let m = self.m();
        let root = self
            .lowdin
            .clone()
            .try_inverse()
            .ok_or_else(|| invalid("the Loewdin matrix of the basis is singular"))?;
        let mut shells = Vec::new();
        for (a, &z) in self.geometry.numbers().iter().enumerate() {
            let Some(symbol) = (z != 0).then(|| SYMBOLS.get(z as usize - 1)).flatten() else {
                continue;
            };
            let Some(entry) = request.entries.iter().find(|e| e.symbol == *symbol) else {
                continue;
            };
            let p = 2 * entry.l + 1;
            let mut q = DMatrix::<f64>::zeros(m, p);
            let mut q_ao = DMatrix::<f64>::zeros(m, p);
            for column in 0..p {
                let wanted = column as i32 - entry.l as i32;
                let index = self
                    .basis
                    .orbitals
                    .iter()
                    .position(|o| o.atom == a && o.l == entry.l && o.m == wanted)
                    .ok_or_else(|| {
                        invalid(format!(
                            "the basis has no l = {} function on the {symbol} atom {a}",
                            entry.l
                        ))
                    })?;
                q[(index, column)] = 1.;
                for mu in 0..m {
                    q_ao[(mu, column)] = root[(mu, index)].report();
                }
            }
            shells.push(MolecularHubbardShell {
                atom: a,
                symbol: (*symbol).to_string(),
                l: entry.l,
                u: entry.u,
                j: entry.j,
                ratios: entry.ratios,
                weights: Vec::new(),
                sphere_fraction: None,
                q,
                q_ao,
                metric: None,
            });
        }
        if let Some(entry) = request
            .entries
            .iter()
            .find(|e| !shells.iter().any(|s| s.symbol == e.symbol))
        {
            return Err(invalid(format!(
                "hubbard_u names {}, which is not in the system",
                entry.symbol
            )));
        }
        self.atomic_hubbard = Some(Arc::new(MolecularHubbard {
            form: request.form(),
            projector: request.projector(),
            shells,
        }));
        Ok(self)
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The `+U` shells of the molecule, whichever basis carries them: the Loewdin shells of an
    /// all-electron basis (`with_atomic_hubbard`), else those of the PAW corrections.
    pub(crate) fn hubbard(&self) -> Option<&MolecularHubbard> {
        self.atomic_hubbard
            .as_deref()
            .or_else(|| self.corrections.as_ref().and_then(|c| c.hubbard.as_ref()))
    }

    /// The overlap response of the `+U` energy of a spinor state: as
    /// [`Self::atomic_hubbard_overlap_response`] with `M = L sum_st D^st V^ts + (.)^T` over the
    /// spin blocks of the density and of the shell potential; one spin-traced matrix.
    pub(crate) fn atomic_hubbard_spinor_overlap_response(
        &self,
        d: &DMatrix<Complex<R>>,
    ) -> Result<Option<DMatrix<R>>> {
        let Some(hubbard) = self.atomic_hubbard.as_ref() else {
            return Ok(None);
        };
        let (_, shift, _) = hubbard.evaluate_spinor(&self.context, d)?;
        let (lambda, u) = mandacaru_math::linalg::real_eigen(self.lowdin.clone())?;
        let m = self.m();
        // X = L sum_st D^st V^ts, the spin blocks of the density and of the shell potential.
        let mut x = DMatrix::<Complex<R>>::zeros(m, m);
        for s in 0..2 {
            for t in 0..2 {
                let density = d.view((s * m, t * m), (m, m)).into_owned();
                let potential = shift.view((t * m, s * m), (m, m)).into_owned();
                x += density * potential;
            }
        }
        let product = (&self.lowdin * x.map(|c| c.re)).into_owned();
        let sym = &product + product.transpose();
        let rotated = u.transpose() * sym * &u;
        let divided = DMatrix::from_fn(m, m, |a, b| {
            rotated[(a, b)] / (R::ONE / lambda[a] + R::ONE / lambda[b])
        });
        Ok(Some(&u * divided * u.transpose()))
    }

    /// The overlap response of the `+U` energy at fixed AO density: `E_U` depends on the overlap
    /// through the Loewdin occupations `n = [S^(1/2) D S^(1/2)]_shell`, so the gradient carries
    /// `tr[Z_s dS]` per spin with `Z = U [(U^T M U)_ab / (sqrt s_a + sqrt s_b)] U^T`,
    /// `M = L D V + (L D V)^T` (`L = S^(-1/2)`, `D` the orthonormal density, `V` the shell
    /// potential in the orthonormal basis, `S = U s U^T`): the eigenbasis Frechet derivative of the
    /// square root. Returns one matrix per spin, in the AO basis; `None` without a request.
    pub(crate) fn atomic_hubbard_overlap_response(
        &self,
        densities: &[DMatrix<Complex<R>>],
    ) -> Result<Option<Vec<DMatrix<R>>>> {
        let Some(hubbard) = self.atomic_hubbard.as_ref() else {
            return Ok(None);
        };
        let (_, shifts, _) = hubbard.evaluate(&self.context, densities)?;
        let (lambda, u) = mandacaru_math::linalg::real_eigen(self.lowdin.clone())?;
        let m = self.m();
        let mut out = Vec::with_capacity(densities.len());
        for (d, v) in densities.iter().zip(&shifts) {
            let product = &self.lowdin * d.map(|c| c.re) * v;
            let sym = &product + product.transpose();
            let rotated = u.transpose() * sym * &u;
            let divided = DMatrix::from_fn(m, m, |a, b| {
                rotated[(a, b)] / (R::ONE / lambda[a] + R::ONE / lambda[b])
            });
            out.push(&u * divided * u.transpose());
        }
        Ok(Some(out))
    }
}
