//! The analytic gradient of a converged spinor (generalized) Hartree-Fock state, `method = "ghf"`.
//!
//! The energy is `E = 1/2 tr D (h + F)` with the Fock of the Coulomb factors ([`scf::fock`]) and the
//! core operator with the spin-orbit term. Its derivative at fixed density splits as for the
//! spinor Kohn-Sham state ([`MolecularIntegrals::spinor_gradient_of`]) into the shared PAW
//! contraction of the charge channel (the pseudo-orbitals of `Re D_0`, the `W = D F D` of the spinor
//! Fock, the Hartree potential), the spin-orbit term's projection derivative
//! (`Setup::spin_orbit_gradient`), and the exact exchange of the four spin blocks, contracted over
//! the occupied spinors themselves ([`MolecularIntegrals::spinor_exchange_terms`] with no
//! screening and the whole fraction). No exchange-correlation term exists.
use super::Frozen;
use crate::{
    dft, forces::Gradient, invalid, paw::gradient::Occupied, real::MolecularReal, scf, MeanField,
    MolecularIntegrals,
};
use mandacaru_math::{fft::Poisson, Result};
use mandacaru_models::noncollinear;
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R = f64> = DMatrix<Complex<R>>;

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The analytic gradient `dE/dR` (`3 x atoms`) of a converged spinor Hartree-Fock state
    /// ([`Self::mean_field`] with `"ghf"`).
    pub fn spinor_hartree_fock_gradient(&self, state: &MeanField<R>) -> Result<Gradient<R>> {
        if state.method != SpinRep::Spinor || state.functional.is_some() {
            return Err(invalid(
                "a spinor Hartree-Fock gradient needs a spinor Hartree-Fock state",
            ));
        }
        let d = state
            .densities
            .first()
            .ok_or_else(|| invalid("a spinor state holds one density"))?;
        self.spinor_hartree_fock_gradient_of(d, state.electronic_energy)
    }

    /// [`Self::spinor_hartree_fock_gradient`] of a stationary spinor density `d` (orthonormal
    /// frame, `2m x 2m`, a projector) with electronic energy `energy`: it must reproduce `energy`
    /// on these integrals and be stationary. For a state that is not a `MeanField` of this crate
    /// (a collinear one turned in spin, in the tests).
    #[doc(hidden)]
    pub fn spinor_hartree_fock_gradient_of(&self, d: &Matrix<R>, energy: R) -> Result<Gradient<R>> {
        self.require_hartree_fock_core()?;
        let setup = self
            .paw_setup
            .as_ref()
            .ok_or_else(|| invalid("forces need a PAW setup"))?;
        let (m, n) = (self.m(), self.grid.index.points());
        if d.shape() != (2 * m, 2 * m) {
            return Err(invalid("a spinor state holds one 2m x 2m density"));
        }
        self.context.run(|| {
            let ctx = &self.context;
            let (core, fock) =
                self.hartree_fock_operators(SpinRep::Spinor, std::slice::from_ref(d))?;
            let f = &fock[0];
            let reproduced = scf::energy(std::slice::from_ref(d), &fock, &core, SpinRep::Spinor);
            // The energy of the state is reproduced to what its precision resolves in an energy
            // (1e-7 Hartree, or the scalar's agreement of two evaluations at its size).
            let agreement = R::constant(1e-7)
                .larger(self.state_energy_resolution() * energy.mag().larger(R::ONE));
            if (reproduced - energy).mag() > agreement {
                return Err(invalid(
                    "the spinor state does not reproduce its energy on these integrals",
                ));
            }
            let stationarity = (f * d - d * f)
                .iter()
                .fold(R::ZERO, |a, v| a.larger(v.re.hyp(v.im)))
                .report();
            let limit = super::stationarity_limit(
                self.precision() == mandacaru_math::storage::Precision::Float32,
            );
            if stationarity > limit {
                return Err(invalid(format!(
                    "the spinor state is not stationary: [F, D] reaches {stationarity:.2e}, \
                     above the {limit:.0e} that its precision allows"
                )));
            }
            // The charge on the grid (the two diagonal spin blocks sum to it) and its Hartree
            // potential.
            let blocks = [
                d.view((0, 0), (m, m)).into_owned(),
                d.view((m, m), (m, m)).into_owned(),
            ];
            let valence = dft::grid_densities(self, &blocks)?;
            let mut source = ctx.allocate::<Complex<R>>(n)?;
            let mut solved = ctx.allocate::<Complex<R>>(n)?;
            for k in 0..n {
                source.as_mut_slice()[k] =
                    Complex::new(valence.as_slice()[k] + valence.as_slice()[n + k], R::ZERO);
            }
            Poisson::<R>::isolated(ctx, &self.grid)?
                .solve_into(source.as_slice(), solved.as_mut_slice())?;
            let mut hartree = ctx.allocate::<R>(n)?;
            for (to, from) in hartree.as_mut_slice().iter_mut().zip(solved.as_slice()) {
                *to = from.re;
            }
            drop((source, solved));
            // The pseudo-orbitals of the charge channel and of W = D F D (spin-traced). The
            // eigenvalues of a matrix of this precision below its rounding unit are noise.
            let l = &self.lowdin;
            let (weight_floor, w_floor, occupation_floor) = (
                R::constant(1e-13).larger(R::EPS),
                R::constant(1e-15).larger(R::EPS),
                R::constant(1e-12).larger(R::EPS),
            );
            let mut orbitals = Vec::new();
            let charge = noncollinear::component(d, m, 0).map(|v| v.re);
            let (values, vectors) = mandacaru_math::linalg::real_eigen(
                (&charge + charge.transpose()) * R::constant(0.5),
            )?;
            for (i, &weight) in values.iter().enumerate() {
                if weight.mag() > weight_floor {
                    let ao = l * vectors.column(i);
                    orbitals.push(Occupied {
                        spin: 0,
                        weight,
                        energy: R::ZERO,
                        w_weight: R::ZERO,
                        ao: ao.iter().copied().collect(),
                    });
                }
            }
            let df = (d * f + f * d) * Complex::new(R::constant(0.5), R::ZERO);
            let w = noncollinear::component(&df, m, 0).map(|v| v.re);
            let (values, vectors) =
                mandacaru_math::linalg::real_eigen((&w + w.transpose()) * R::constant(0.5))?;
            for (i, &w_weight) in values.iter().enumerate() {
                if w_weight.mag() > w_floor {
                    let ao = l * vectors.column(i);
                    orbitals.push(Occupied {
                        spin: 0,
                        weight: R::ZERO,
                        energy: R::ZERO,
                        w_weight,
                        ao: ao.iter().copied().collect(),
                    });
                }
            }
            // The Hartree-Fock model (frozen-core exchange, one-center tensor) of the charge
            // channel; the exchange pairs of the occupied spinors are contracted below.
            let frozen = Frozen {
                functional: None,
                unrestricted: false,
                hf: true,
                valence,
                hartree,
                xc: None,
                orbitals,
                stationarity,
                exact_exchange: false,
                hubbard: false,
            };
            // The spinor's own pieces join the term loop of the force (`paw_forces::terms`).
            let mut extra = Vec::new();
            // Each natural spinor enters scaled by sqrt(f_k) so pair exchange carries f_i f_j.
            let (occupations, vectors) = mandacaru_math::linalg::eigen(d.clone())?;
            let li = l.map(|v| Complex::new(v, R::ZERO));
            let mut spinors = Vec::new();
            for (k, &occupation) in occupations.iter().enumerate() {
                if occupation > occupation_floor {
                    let scale = Complex::new(occupation.root(), R::ZERO);
                    let column = vectors.column(k);
                    let up = (&li * column.rows(0, m)) * scale;
                    let down = (&li * column.rows(m, m)) * scale;
                    spinors.push([up.iter().copied().collect(), down.iter().copied().collect()]);
                }
            }
            // The full-range limit (omega = 0) of the screened-exchange derivative; its terms carry
            // the names of the collinear Hartree-Fock exchange.
            extra.extend(self.spinor_exchange_terms(setup, &spinors, 0., 1.)?);
            if super::super::spinor_dft::spin_orbit_term(self)?.is_some() {
                let (ao, mut lift) = (l.nrows(), Matrix::<R>::zeros(2 * l.nrows(), 2 * m));
                lift.view_mut((0, 0), (ao, m)).copy_from(&li);
                lift.view_mut((ao, m), (ao, m)).copy_from(&li);
                let d_ao = &lift * d * lift.transpose();
                let so = setup.spin_orbit_gradient(ctx, self.geometry.positions(), &d_ao)?;
                extra.push(("spin_orbit/projections", so.into_iter().flatten().collect()));
            }
            self.contract_frozen_with(frozen, setup, extra)
        })
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The electronic Hartree-Fock energy (Hartree, without the nuclear repulsion) of a spinor
    /// density `d` (orthonormal frame, `2m x 2m`) on these integrals.
    #[doc(hidden)]
    pub fn spinor_hartree_fock_energy(&self, d: &Matrix<R>) -> Result<R> {
        let (core, fock) = self.hartree_fock_operators(SpinRep::Spinor, std::slice::from_ref(d))?;
        Ok(scf::energy(
            std::slice::from_ref(d),
            &fock,
            &core,
            SpinRep::Spinor,
        ))
    }
}
