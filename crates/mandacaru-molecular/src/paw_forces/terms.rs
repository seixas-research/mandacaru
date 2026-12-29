//! The molecular force as a loop over term hooks
//! (`models::term::DerivativeTerm::nuclear`): every physical term claims its named pieces of the
//! derivative. The system shares what is computed once: the implicit pass (the basis functions
//! moving, one streamed contraction of every grid potential, the exchange's included) and the
//! PAW setup's one-center contributions (one call); the ion-ion term computes its own. The pieces
//! are summed in the order the terms emit them; a piece no term claims raises.
//!
//! The claims routing of the term hooks carries float64 vectors. A piece of the calculation's
//! scalar is widened exactly on the way in and rounded back on the way out (no arithmetic happens
//! in between: the routing only names and orders the pieces), and the ion-ion piece, which is the
//! geometry's, is rounded once.
use super::nuclear_gradient;
use crate::integrals::MolecularCorrections;
use crate::real::MolecularReal;
use crate::MolecularIntegrals;
use mandacaru_math::{Result, C64};
use mandacaru_models::term::{
    derivative, Claims, DerivativeTerm, Differentiable, Energies, EnergyTerm, Matrices, Owner,
    Pieces, System,
};
use nalgebra::DMatrix;

/// The force of one frozen molecular state.
pub(super) struct Forces<'a, R: MolecularReal = f64> {
    pub(super) integrals: &'a MolecularIntegrals<R>,
    pub(super) corrections: &'a MolecularCorrections,
}

impl<R: MolecularReal> System for Forces<'_, R> {
    type Real = f64;
    type State = ();
    type Fields = ();
    type Matrix = DMatrix<C64>;
}

impl<R: MolecularReal> Differentiable for Forces<'_, R> {
    type Frozen = Claims;
}

/// The ion-ion repulsion: the one explicit term that computes its own piece.
struct Ions;

impl<'a, R: MolecularReal> EnergyTerm<Forces<'a, R>> for Ions {
    fn matrices(
        &self,
        _system: &Forces<'a, R>,
        _state: &(),
        _fields: &(),
        _energies: &mut Energies,
        _matrices: &mut Matrices<DMatrix<C64>>,
    ) -> Result<()> {
        Ok(())
    }
}

impl<'a, R: MolecularReal> DerivativeTerm<Forces<'a, R>> for Ions {
    fn nuclear(
        &self,
        system: &Forces<'a, R>,
        _frozen: &Claims,
        pieces: &mut Pieces<Vec<f64>>,
    ) -> Result<()> {
        pieces.push(
            "nuclear/ion_ion",
            nuclear_gradient(system.integrals, system.corrections)
                .into_iter()
                .map(|v| v.report())
                .collect(),
        )
    }
}

/// The one-body Hamiltonian: the kinetic energy, the external (local ionic) potential, the
/// projector potential of the spheres, the overlap (Pulay) terms, the frame of the occupied
/// orbitals and the spin-orbit term.
const ONE_BODY: Owner = Owner {
    prefixes: &[
        "kinetic/",
        "external/",
        "projector_potential/",
        "pulay_grid/",
        "pulay_projector/",
        "frame/",
        "spin_orbit/",
    ],
};
/// The Hartree energy: the grid, the compensation pairs and the spheres' two-body terms.
const HARTREE: Owner = Owner {
    prefixes: &["hartree/", "pairs_coulomb/", "two_body/"],
};
/// The exchange-correlation energy (the magnetization of a spinor included).
const XC: Owner = Owner { prefixes: &["xc/"] };
/// The exact exchange: Hartree-Fock's and a screened hybrid's, with its spheres.
const EXCHANGE: Owner = Owner {
    prefixes: &[
        "exchange/",
        "pairs_exchange/",
        "hybrid_grid/",
        "hybrid_pairs/",
        "hybrid_polarization/",
        "hybrid_one_body/",
    ],
};
/// The +U correction.
const HUBBARD: Owner = Owner {
    prefixes: &["hubbard/"],
};
/// The spheres' exact Hartree and exchange-correlation remainders ([`crate::sphere_terms`]).
const SPHERES: Owner = Owner {
    prefixes: &["sphere_remainders/"],
};

/// The named pieces of the force, term by term: every shared piece claimed by its term, the
/// ion-ion term last.
pub(super) fn run<R: MolecularReal>(
    system: &Forces<R>,
    shared: Vec<(&'static str, Vec<R>)>,
) -> Result<Vec<(&'static str, Vec<R>)>> {
    let terms: [&dyn DerivativeTerm<Forces<R>>; 7] = [
        &ONE_BODY, &HARTREE, &XC, &EXCHANGE, &HUBBARD, &SPHERES, &Ions,
    ];
    let claims = Claims {
        nuclear: shared
            .into_iter()
            .map(|(name, values)| (name, values.into_iter().map(|v| v.report()).collect()))
            .collect::<Vec<_>>()
            .into(),
        ..Default::default()
    };
    Ok(derivative(system, claims, &terms)?
        .0
        .into_iter()
        .map(|(name, values)| (name, values.into_iter().map(R::constant).collect()))
        .collect())
}
