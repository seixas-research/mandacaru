//! The `+U` terms of the excited-state Lagrangian of an all-electron molecule.
//!
//! The Dudarev and Liechtenstein energy is a function of the shell occupations `n_s = Q^T S^(1/2)
//! D_s S^(1/2) Q` (the Loewdin frame), polynomial of second degree, and `Q` selects fixed
//! orthonormal functions, so the explicit geometry derivative of every `+U` term at fixed
//! coefficients is a derivative with respect to the overlap through `S^(1/2)` alone
//! ([`MolecularIntegrals::atomic_hubbard_overlap_response`] for the ground state). The terms of the
//! Lagrangian are polynomial in the densities, so the derivative along the relaxed difference
//! density `P` and the second one along the transition density `X` are the same bilinear forms
//! with one argument changed; with `V` the shell potentials (affine in the occupations), `V'` their
//! linear part and `M(Y, W) = L Y W^T + (L Y W^T)^T` the overlap derivative of `tr[W^T n(Y)]`
//! (`L = S^(-1/2)`):
//!
//! ```text
//! M = M(D, V[D]) + M(P, V[D]) + M(D, V'[P]) + 1/2 M(X, V'[X]) + 1/2 M(A, V'[A]),
//! ```
//!
//! per spin, with `A` the antisymmetric (imaginary) transition density the `A - B` channel acts on.
//! Its Frechet map through the square root of the overlap is the matrix `Z` whose trace with `dS`
//! is the derivative, subtracted from the energy-weighted density as for the ground state.
use super::*;

/// The `+U` shells of a molecule and the frame they live in.
pub(super) struct AtomicHubbard<'a, R: MolecularReal> {
    integrals: &'a MolecularIntegrals<R>,
    /// `S^(1/2)`, the matrix taking an atomic-basis density into the Loewdin frame.
    root: DMatrix<R>,
    /// The shell projections `Q` (`m x (2l + 1)` per shell) in `R`.
    shells: Vec<DMatrix<R>>,
}

type Pair<R> = [DMatrix<R>; 2];

impl<'a, R: MolecularReal> AtomicHubbard<'a, R> {
    /// The terms of a molecule that carries a `+U` request, `None` without one.
    pub(super) fn new(integrals: &'a MolecularIntegrals<R>) -> Result<Option<Self>> {
        let Some(model) = integrals.hubbard() else {
            return Ok(None);
        };
        let root = integrals
            .lowdin
            .clone()
            .try_inverse()
            .ok_or_else(|| invalid("the orthonormal frame of the reference is singular"))?;
        let shells = model.shells.iter().map(|s| s.q.map(R::constant)).collect();
        Ok(Some(Self {
            integrals,
            root,
            shells,
        }))
    }

    fn model(&self) -> &crate::hubbard::MolecularHubbard {
        // `new` checked the request.
        self.integrals.hubbard().expect("a +U request")
    }

    /// An atomic-basis density in the Loewdin frame.
    fn frame(&self, d: &DMatrix<R>) -> DMatrix<R> {
        &self.root * d * &self.root
    }

    fn complex(a: &DMatrix<R>, imaginary: bool) -> DMatrix<Complex<R>> {
        a.map(|v| {
            if imaginary {
                Complex::new(R::ZERO, v)
            } else {
                Complex::new(v, R::ZERO)
            }
        })
    }

    /// The first-order Fock change of the changes `c` of the two spin densities (atomic basis,
    /// symmetric, or antisymmetric with `antisymmetric`), as atomic-basis matrices.
    pub(super) fn fock(&self, c: [&DMatrix<R>; 2], antisymmetric: bool) -> Result<Pair<R>> {
        let m = c[0].nrows();
        let mut out = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
        let framed = [self.frame(c[0]), self.frame(c[1])];
        for (shell, q) in self.model().shells.iter().zip(&self.shells) {
            let changes: Vec<DMatrix<Complex<R>>> = framed
                .iter()
                .map(|f| Self::complex(&(q.transpose() * f * q), antisymmetric))
                .collect();
            let potentials = self
                .model()
                .shell_linear(&self.integrals.context, shell, &changes)?;
            for (o, v) in out.iter_mut().zip(&potentials) {
                let part = v.map(|z| if antisymmetric { z.im } else { z.re });
                *o += q * part * q.transpose();
            }
        }
        Ok(out.map(|f| &self.root * f * &self.root))
    }

    /// The shell potentials, in the Loewdin frame, of the densities `d` (`V[d]`, constant part
    /// included) and of the linear part of the potential along `d` (`V'[d]`).
    fn potentials(&self, d: [&DMatrix<R>; 2], linear: bool) -> Result<Pair<R>> {
        let ctx = &self.integrals.context;
        let model = self.model();
        let m = d[0].nrows();
        let framed: Vec<DMatrix<Complex<R>>> = d
            .iter()
            .map(|x| Self::complex(&self.frame(x), false))
            .collect();
        let (_, mut shifts, _) = model.evaluate(ctx, &framed)?;
        if linear {
            let zeros = vec![DMatrix::<Complex<R>>::zeros(m, m); 2];
            let (_, origin, _) = model.evaluate(ctx, &zeros)?;
            for (s, o) in shifts.iter_mut().zip(&origin) {
                *s -= o;
            }
        }
        let mut shifts = shifts.into_iter();
        let first = shifts.next().ok_or_else(|| invalid("no +U channel"))?;
        let second = shifts.next().ok_or_else(|| invalid("no +U channel"))?;
        Ok([first, second])
    }

    /// The potentials, in the Loewdin frame, of the antisymmetric changes `a` of the spin densities
    /// (real antisymmetric matrices, atomic basis): the antisymmetric part of `V'` at the
    /// imaginary occupation change.
    fn antisymmetric_potentials(&self, a: [&DMatrix<R>; 2]) -> Result<Pair<R>> {
        let framed: Vec<DMatrix<Complex<R>>> = a
            .iter()
            .map(|x| Self::complex(&self.frame(x), true))
            .collect();
        let (_, shifts) = self
            .model()
            .evaluate_complex(&self.integrals.context, &framed)?;
        let mut shifts = shifts.into_iter().map(|f| f.map(|z| z.im));
        let first = shifts.next().ok_or_else(|| invalid("no +U channel"))?;
        let second = shifts.next().ok_or_else(|| invalid("no +U channel"))?;
        Ok([first, second])
    }

    /// `M(Y, W) = L Y W^T + (L Y W^T)^T` with `Y` an atomic-basis density change and `W` a
    /// potential of the Loewdin frame.
    fn bilinear(&self, y: &DMatrix<R>, w: &DMatrix<R>) -> DMatrix<R> {
        let product = &self.integrals.lowdin * self.frame(y) * w.transpose();
        &product + product.transpose()
    }

    /// The matrices `Z` (one per spin, atomic basis) with `tr[Z dS]` the geometry derivative of
    /// the `+U` terms of the Lagrangian: the ground state's `E_U`, its first change along the
    /// relaxed difference density `relaxed`, a quarter of its second along the transition density
    /// `transition` and a quarter of the antisymmetric form of `antisymmetric`.
    pub(super) fn overlap_response(
        &self,
        ground: [&DMatrix<R>; 2],
        relaxed: [&DMatrix<R>; 2],
        transition: [&DMatrix<R>; 2],
        antisymmetric: [&DMatrix<R>; 2],
    ) -> Result<Pair<R>> {
        let m = ground[0].nrows();
        let half = R::constant(0.5);
        let v_ground = self.potentials(ground, false)?;
        let v_relaxed = self.potentials(relaxed, true)?;
        let v_transition = self.potentials(transition, true)?;
        let v_antisymmetric = self.antisymmetric_potentials(antisymmetric)?;
        let (lambda, u) = real_eigen(self.integrals.lowdin.clone())?;
        let mut out = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
        for s in 0..2 {
            let total = self.bilinear(ground[s], &v_ground[s])
                + self.bilinear(relaxed[s], &v_ground[s])
                + self.bilinear(ground[s], &v_relaxed[s])
                + self.bilinear(transition[s], &v_transition[s]) * half
                + self.bilinear(antisymmetric[s], &v_antisymmetric[s]) * half;
            let rotated = u.transpose() * total * &u;
            let divided = DMatrix::from_fn(m, m, |a, b| {
                rotated[(a, b)] / (R::ONE / lambda[a] + R::ONE / lambda[b])
            });
            out[s] = &u * divided * u.transpose();
        }
        Ok(out)
    }
}
