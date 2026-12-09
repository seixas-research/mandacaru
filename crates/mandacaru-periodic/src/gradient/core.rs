//! E5: the partial-core density against the xc potential.
//!
//! The xc energy is evaluated on `rho + rho_core(X)`, so at the frozen output density the
//! position enters through the core alone: `dE_xc = <v_xc | d rho_core>`. The provider samples
//! the analytic radial slope of the core on its mesh; the engine only collects the atoms.
use super::{Derivatives, Frozen};
use mandacaru_math::{Real, Result};

pub fn contract<R: Real, D: Derivatives<R>>(
    d: &D,
    frozen: &Frozen<D::Fields, R>,
) -> Result<Vec<[R; 3]>> {
    let atoms = d.layout().atoms;
    let mut out = vec![[R::ZERO; 3]; atoms];
    for (atom, row) in out.iter_mut().enumerate() {
        for (axis, x) in row.iter_mut().enumerate() {
            *x = d.core_overlap(&frozen.fields, atom, axis)?;
        }
    }
    Ok(out)
}

/// E6, a meta-GGA's partial-core kinetic density against `v_tau` (`Derivatives::core_kinetic_overlap`);
/// zeros for every other functional.
pub fn kinetic<R: Real, D: Derivatives<R>>(
    d: &D,
    frozen: &Frozen<D::Fields, R>,
) -> Result<Vec<[R; 3]>> {
    let atoms = d.layout().atoms;
    let mut out = vec![[R::ZERO; 3]; atoms];
    if !mandacaru_models::functional(&d.layout().request.functional)?.requires_tau {
        return Ok(out);
    }
    for (atom, row) in out.iter_mut().enumerate() {
        for (axis, x) in row.iter_mut().enumerate() {
            *x = d.core_kinetic_overlap(&frozen.fields, atom, axis)?;
        }
    }
    Ok(out)
}
