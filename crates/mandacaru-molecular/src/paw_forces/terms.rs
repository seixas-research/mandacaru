//! The molecular force as a loop over term hooks
//! (`models::term::DerivativeTerm::nuclear`): every physical term claims its named pieces of the
//! derivative. The system shares what is computed once: the implicit pass (the basis functions
//! moving, one streamed contraction of every grid potential, the exchange's included) and the
//! PAW setup's one-center contributions (one call); the ion-ion term computes its own. The pieces
//! are summed in the order the terms emit them; a piece no term claims raises.
use super::nuclear_gradient;
use crate::integrals::MolecularCorrections;
use crate::MolecularIntegrals;
use mandacaru_math::{Result, C64};
use mandacaru_models::term::{
    derivative, Claims, DerivativeTerm, Differentiable, Energies, EnergyTerm, Matrices, Owner,
    Pieces, System,
};
use nalgebra::DMatrix;

/// The force of one frozen molecular state.
pub(super) struct Forces<'a> {
    pub(super) integrals: &'a MolecularIntegrals,
    pub(super) corrections: &'a MolecularCorrections,
}

impl System for Forces<'_> {
    type Real = f64;
    type State = ();
    type Fields = ();
    type Matrix = DMatrix<C64>;
}

impl Differentiable for Forces<'_> {
    type Frozen = Claims;
}

/// The ion-ion repulsion: the one explicit term that computes its own piece.
struct Ions;

impl<'a> EnergyTerm<Forces<'a>> for Ions {
    fn matrices(
        &self,
        _system: &Forces<'a>,
        _state: &(),
        _fields: &(),
        _energies: &mut Energies,
        _matrices: &mut Matrices<DMatrix<C64>>,
    ) -> Result<()> {
        Ok(())
    }
}

impl<'a> DerivativeTerm<Forces<'a>> for Ions {
    fn nuclear(
        &self,
        system: &Forces<'a>,
        _frozen: &Claims,
        pieces: &mut Pieces<Vec<f64>>,
    ) -> Result<()> {
        pieces.push(
            "nuclear/ion_ion",
            nuclear_gradient(system.integrals, system.corrections),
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

/// The named pieces of the force, term by term: every shared piece claimed by its term, the
/// ion-ion term last.
pub(super) fn run(
    system: &Forces,
    shared: Vec<(&'static str, Vec<f64>)>,
) -> Result<Vec<(&'static str, Vec<f64>)>> {
    let terms: [&dyn DerivativeTerm<Forces>; 6] =
        [&ONE_BODY, &HARTREE, &XC, &EXCHANGE, &HUBBARD, &Ions];
    let claims = Claims {
        nuclear: shared.into(),
        ..Default::default()
    };
    Ok(derivative(system, claims, &terms)?.0)
}
