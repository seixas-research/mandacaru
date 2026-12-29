//! The exact-exchange energy of a converged hybrid Kohn-Sham state of an all-electron molecule,
//! reported on its own: `-(f/2) sum_s w_s tr[D_s K_s]` of the screened or full interaction, whatever
//! two-body route (pivoted Cholesky or density fit) built the factors. It is the `ExactExchange`
//! slot of the energy at the converged density, so it is the term the total energy carries.
use super::{kohn_sham, spinor};
use crate::{real::MolecularReal, scf::MeanField, MolecularIntegrals};
use mandacaru_math::Result;
use mandacaru_models::{spin::SpinRep, term::EnergySlot};

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The method name and auxiliary basis options `(method, threshold, l_max)` when the
    /// two-electron integrals are a density fit (`two_body` method `"ri-v"` or `"ri-lvl"`),
    /// `None` for the pivoted Cholesky route.
    pub fn fit_options(&self) -> Option<(&'static str, f64, usize)> {
        use mandacaru_basis::auxiliary::FitMethod;
        self.basis.fit.as_ref().map(|fit| {
            let name = match fit.method {
                FitMethod::CoulombMetric => "ri-v",
                FitMethod::Local => "ri-lvl",
            };
            (name, fit.options.threshold, fit.options.l_max)
        })
    }
    /// The exact-exchange energy (Hartree) of `state`, `None` for a state with no exact exchange
    /// (a pure functional) or on a route without an atom-centered engine.
    pub fn exact_exchange_energy(&self, state: &MeanField<R>) -> Result<Option<R>> {
        if self.atomic.is_none() {
            return Ok(None);
        }
        let Some(name) = state.functional.as_deref() else {
            return Ok(None);
        };
        if mandacaru_models::functional(name)?
            .screened_exchange
            .is_none()
        {
            return Ok(None);
        }
        // A spinor state has one `2m x 2m` density and its own evaluator.
        let energies = if state.method == SpinRep::Spinor {
            let h = spinor::one_body(self)?;
            spinor::evaluate(self, &h, &state.densities[0], name)?.terms
        } else {
            let h = self.core_operator(state.method)?;
            kohn_sham::evaluate(self, &h, &state.densities, name, None)?.1
        };
        Ok(energies.get(EnergySlot::ExactExchange))
    }
}
