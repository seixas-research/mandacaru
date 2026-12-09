//! The explicit terms of the force: everything that differentiates the energy at the frozen
//! state without moving a basis function (E1-E5). The matrix terms live in `pulay.rs`.
use super::{core, electrostatic, Derivatives, Frozen};
use mandacaru_math::{Real, Result};

/// `dE/dtau` per atom, term by term.
pub struct Explicit<R: Real = f64> {
    pub hats: Vec<[R; 3]>,
    pub ion: Vec<[R; 3]>,
    pub dense: Vec<[R; 3]>,
    pub constants: Vec<[R; 3]>,
    pub core: Vec<[R; 3]>,
}

pub fn explicit<R: Real, D: Derivatives<R>>(
    d: &D,
    frozen: &Frozen<D::Fields, R>,
) -> Result<Explicit<R>> {
    let es = electrostatic::contract(d, frozen)?;
    Ok(Explicit {
        hats: es.hats,
        ion: es.ion,
        dense: es.dense,
        constants: es.constants,
        core: core::contract(d, frozen)?,
    })
}
