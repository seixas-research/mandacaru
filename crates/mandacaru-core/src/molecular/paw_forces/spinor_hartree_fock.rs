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
    math::fft::Poisson,
    models::noncollinear,
    molecular::{dft, forces::Gradient, invalid, scf, MeanField, MolecularIntegrals},
    paw::molecular::gradient::Occupied,
    quantum::C64,
    Result,
};
use nalgebra::DMatrix;

type Matrix = DMatrix<C64>;

impl MolecularIntegrals {
    /// The analytic gradient `dE/dR` (`3 x atoms`) of a converged spinor Hartree-Fock state
    /// ([`Self::mean_field`] with `"ghf"`).
    pub fn spinor_hartree_fock_gradient(&self, state: &MeanField) -> Result<Gradient> {
        if state.method != "ghf" || state.functional.is_some() {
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
    pub fn spinor_hartree_fock_gradient_of(&self, d: &Matrix, energy: f64) -> Result<Gradient> {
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
            let (core, fock) = self.hartree_fock_operators("ghf", std::slice::from_ref(d))?;
            let f = &fock[0];
            let reproduced = scf::energy(std::slice::from_ref(d), &fock, &core, "ghf");
            if (reproduced - energy).abs() > 1e-7 {
                return Err(invalid(
                    "the spinor state does not reproduce its energy on these integrals",
                ));
            }
            let stationarity = ((Matrix::identity(2 * m, 2 * m) - d) * f * d)
                .iter()
                .fold(0f64, |a, v| a.max(v.norm()));
            if stationarity > 1e-6 {
                return Err(invalid(format!(
                    "the spinor state is not stationary: (1 - D) F D reaches {stationarity:.2e}"
                )));
            }
            // The charge on the grid (the two diagonal spin blocks sum to it) and its Hartree
            // potential.
            let blocks = [
                d.view((0, 0), (m, m)).into_owned(),
                d.view((m, m), (m, m)).into_owned(),
            ];
            let valence = dft::grid_densities(self, &blocks)?;
            let mut source = ctx.allocate::<C64>(n)?;
            let mut solved = ctx.allocate::<C64>(n)?;
            for k in 0..n {
                source.as_mut_slice()[k] =
                    C64::new(valence.as_slice()[k] + valence.as_slice()[n + k], 0.);
            }
            Poisson::isolated(ctx, &self.grid)?
                .solve_into(source.as_slice(), solved.as_mut_slice())?;
            let mut hartree = ctx.allocate::<f64>(n)?;
            for (to, from) in hartree.as_mut_slice().iter_mut().zip(solved.as_slice()) {
                *to = from.re;
            }
            drop((source, solved));
            // The pseudo-orbitals of the charge channel and of W = D F D (spin-traced).
            let l = &self.lowdin;
            let mut orbitals = Vec::new();
            let charge = noncollinear::component(d, m, 0).map(|v| v.re);
            let (values, vectors) = crate::math::linalg::real_eigen((&charge + charge.transpose()) * 0.5)?;
            for (i, &weight) in values.iter().enumerate() {
                if weight.abs() > 1e-13 {
                    let ao = l * vectors.column(i);
                    orbitals.push(Occupied { spin: 0, weight, energy: 0., w_weight: 0., ao: ao.iter().copied().collect() });
                }
            }
            let dfd = d * f * d;
            let w = noncollinear::component(&dfd, m, 0).map(|v| v.re);
            let (values, vectors) = crate::math::linalg::real_eigen((&w + w.transpose()) * 0.5)?;
            for (i, &w_weight) in values.iter().enumerate() {
                if w_weight.abs() > 1e-15 {
                    let ao = l * vectors.column(i);
                    orbitals.push(Occupied { spin: 0, weight: 0., energy: 0., w_weight, ao: ao.iter().copied().collect() });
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
            let mut gradient = self.contract_frozen(frozen, setup)?;
            let atoms = self.geometry.numbers().len();
            let mut extra = Vec::new();
            // The exchange pairs need the occupied spinors themselves: D must be a projector.
            let (occupations, vectors) = crate::math::linalg::eigen(d.clone())?;
            let li = l.map(|v| C64::new(v, 0.));
            let mut spinors = Vec::new();
            for (k, &occupation) in occupations.iter().enumerate() {
                if (occupation * (1. - occupation)).abs() > 1e-8 {
                    return Err(invalid(format!(
                        "a spinor Hartree-Fock force needs unit occupations; the density has one of {occupation:.3e}"
                    )));
                }
                if occupation > 0.5 {
                    let column = vectors.column(k);
                    let up = &li * column.rows(0, m);
                    let down = &li * column.rows(m, m);
                    spinors.push([up.iter().copied().collect(), down.iter().copied().collect()]);
                }
            }
            // The full-range limit (omega = 0) of the screened-exchange derivative; its terms carry
            // the names of the collinear Hartree-Fock exchange.
            extra.extend(self.spinor_exchange_terms(setup, &spinors, 0., 1.)?);
            if super::super::spinor_dft::spin_orbit_term(self)?.is_some() {
                let (ao, mut lift) = (l.nrows(), Matrix::zeros(2 * l.nrows(), 2 * m));
                lift.view_mut((0, 0), (ao, m)).copy_from(&li);
                lift.view_mut((ao, m), (ao, m)).copy_from(&li);
                let d_ao = &lift * d * lift.transpose();
                let so = setup.spin_orbit_gradient(ctx, self.geometry.positions(), &d_ao)?;
                extra.push(("spin_orbit/projections", so.into_iter().flatten().collect()));
            }
            for (name, values) in extra {
                for (t, v) in gradient.total.as_mut_slice().iter_mut().zip(&values) {
                    *t += v;
                }
                let mut buffer = ctx.allocate::<f64>(3 * atoms)?;
                buffer.as_mut_slice().copy_from_slice(&values);
                gradient.terms.push((name, buffer));
            }
            Ok(gradient)
        })
    }
}

impl MolecularIntegrals {
    /// The electronic Hartree-Fock energy (Hartree, without the nuclear repulsion) of a spinor
    /// density `d` (orthonormal frame, `2m x 2m`) on these integrals.
    #[doc(hidden)]
    pub fn spinor_hartree_fock_energy(&self, d: &Matrix) -> Result<f64> {
        let (core, fock) = self.hartree_fock_operators("ghf", std::slice::from_ref(d))?;
        Ok(scf::energy(std::slice::from_ref(d), &fock, &core, "ghf"))
    }
}
