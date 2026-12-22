//! The crystal force and stress as loops over term hooks
//! (`models::term::DerivativeTerm`): the system runs the one implicit pass (the basis functions
//! and projectors moving through the k-sum, [`gradient::pulay`] / [`stress_terms::pulay`]) and,
//! for the force, the one electrostatic contraction both the Hartree and the partial-core terms
//! read; every physical term claims its pieces of those and computes its explicit ones. The
//! [`Breakdown`]s keep their slots and their declared sum order (`terms()`, like
//! `System::MATRIX_ORDER`), so the totals are what they were bit for bit.
use crate::gradient::{self, Breakdown, Derivatives, Frozen};
use crate::stress_terms::{self, Strain, Tensor};
use mandacaru_communications::Ranks;
use mandacaru_math::{Error, Real, Result};
use mandacaru_models::term::{
    derivative, Claims, DerivativeTerm, Differentiable, Energies, EnergyTerm, Matrices, Owner,
    Pieces, System,
};

/// The force of one frozen crystal state.
struct Force<'a, R: Real, D: Derivatives<R>> {
    d: &'a D,
    frozen: &'a Frozen<D::Fields, R>,
}

/// The strain derivative of one frozen crystal state.
struct Stress<'a, R: Real, S: Strain<R>> {
    s: &'a S,
    frozen: &'a Frozen<S::Fields, R>,
}

impl<R: Real, D: Derivatives<R>> System for Force<'_, R, D> {
    type Real = f64;
    type State = ();
    type Fields = ();
    type Matrix = f64;
}
impl<R: Real, D: Derivatives<R>> Differentiable for Force<'_, R, D> {
    type Frozen = Claims;
}
impl<R: Real, S: Strain<R>> System for Stress<'_, R, S> {
    type Real = f64;
    type State = ();
    type Fields = ();
    type Matrix = f64;
}
impl<R: Real, S: Strain<R>> Differentiable for Stress<'_, R, S> {
    type Frozen = Claims;
}

/// The one-body Hamiltonian: the overlap, kinetic and local terms of the implicit pass, the
/// projector (sphere) terms, the spin-orbit term.
const ONE_BODY: Owner = Owner {
    prefixes: &[
        "overlap",
        "kinetic",
        "local",
        "short_range",
        "projection",
        "projection_rows",
        "projection_columns",
        "spin_orbit",
        "spin_orbit_rows",
        "spin_orbit_columns",
    ],
};
/// The electrostatics: the Hartree energy, the compensation charges, the ions, the dense and
/// constant terms.
const HARTREE: Owner = Owner {
    prefixes: &["hats", "ion", "dense", "constants"],
};
/// The exchange-correlation terms the shared passes produce: the partial core moving and a
/// meta-GGA's kinetic-density term.
const XC: Owner = Owner {
    prefixes: &["core", "kinetic_density"],
};

/// A term with the pieces it claims and a hook computing its explicit ones.
struct Term<F> {
    owner: Owner,
    explicit: F,
}

impl<'a, R, D, F> EnergyTerm<Force<'a, R, D>> for Term<F>
where
    R: Real,
    D: Derivatives<R>,
{
    fn matrices(
        &self,
        _system: &Force<'a, R, D>,
        _state: &(),
        _fields: &(),
        _energies: &mut Energies,
        _matrices: &mut Matrices<f64>,
    ) -> Result<()> {
        Ok(())
    }
}

impl<'a, R, D, F> DerivativeTerm<Force<'a, R, D>> for Term<F>
where
    R: Real,
    D: Derivatives<R>,
    F: Fn(&Force<'a, R, D>, &mut Pieces<Vec<f64>>) -> Result<()>,
{
    fn nuclear(
        &self,
        system: &Force<'a, R, D>,
        frozen: &Claims,
        pieces: &mut Pieces<Vec<f64>>,
    ) -> Result<()> {
        DerivativeTerm::<Force<'a, R, D>>::nuclear(&self.owner, system, frozen, pieces)?;
        (self.explicit)(system, pieces)
    }
}

impl<'a, R, S, F> EnergyTerm<Stress<'a, R, S>> for Term<F>
where
    R: Real,
    S: Strain<R>,
{
    fn matrices(
        &self,
        _system: &Stress<'a, R, S>,
        _state: &(),
        _fields: &(),
        _energies: &mut Energies,
        _matrices: &mut Matrices<f64>,
    ) -> Result<()> {
        Ok(())
    }
}

impl<'a, R, S, F> DerivativeTerm<Stress<'a, R, S>> for Term<F>
where
    R: Real,
    S: Strain<R>,
    F: Fn(&Stress<'a, R, S>, &mut Pieces<Tensor<f64>>) -> Result<()>,
{
    fn strain(
        &self,
        system: &Stress<'a, R, S>,
        frozen: &Claims,
        pieces: &mut Pieces<Tensor<f64>>,
    ) -> Result<()> {
        DerivativeTerm::<Stress<'a, R, S>>::strain(&self.owner, system, frozen, pieces)?;
        (self.explicit)(system, pieces)
    }
}

/// A strain tensor widened to float64 (an `R` widens exactly).
fn wide<R: Real>(x: Tensor<R>) -> Tensor<f64> {
    x.map(|row| row.map(R::report))
}

/// A per-atom term as the flat float64 numbers of a piece (an `R` widens exactly).
fn flat<R: Real>(v: Vec<[R; 3]>) -> Vec<f64> {
    v.into_iter().flatten().map(R::report).collect()
}

/// The term-by-term force of a consistent frozen state, before the point-group average.
pub(crate) fn forces<R: Real, D: Derivatives<R>>(
    d: &D,
    ranks: Ranks<'_>,
    frozen: &Frozen<D::Fields, R>,
) -> Result<Breakdown> {
    let atoms = d.layout().atoms;
    // The shared passes, computed once.
    let matrix = gradient::pulay::contract_on(d, ranks, frozen)?;
    let explicit = {
        let _stage = d.context().map(|c| c.stage("force explicit terms"));
        gradient::hellmann_feynman::explicit(d, frozen)?
    };
    let claims = Claims {
        nuclear: vec![
            ("overlap", flat(matrix.overlap)),
            ("kinetic", flat(matrix.kinetic)),
            ("local", flat(matrix.local)),
            ("short_range", flat(matrix.short_range)),
            ("projection_rows", flat(matrix.rows)),
            ("projection_columns", flat(matrix.columns)),
            ("hats", flat(explicit.hats)),
            ("ion", flat(explicit.ion)),
            ("dense", flat(explicit.dense)),
            ("constants", flat(explicit.constants)),
            ("core", flat(explicit.core)),
            ("kinetic_density", flat(matrix.kinetic_density)),
            ("spin_orbit_rows", flat(matrix.spin_orbit.rows)),
            ("spin_orbit_columns", flat(matrix.spin_orbit.columns)),
        ]
        .into(),
        ..Default::default()
    };
    type Hook<'a, R, D> = fn(&Force<'a, R, D>, &mut Pieces<Vec<f64>>) -> Result<()>;
    let none: Hook<R, D> = |_, _| Ok(());
    let one_body = Term {
        owner: ONE_BODY,
        explicit: none,
    };
    let hartree = Term {
        owner: HARTREE,
        explicit: none,
    };
    // A meta-GGA's partial-core kinetic density moving (zeros for every other functional).
    let xc = Term {
        owner: XC,
        explicit: (|f: &Force<R, D>, pieces: &mut Pieces<Vec<f64>>| {
            pieces.push(
                "core_kinetic",
                flat(gradient::core::kinetic(f.d, f.frozen)?),
            )
        }) as Hook<R, D>,
    };
    // The screened exact exchange of a hybrid (zeros for a semilocal functional).
    let exchange = Term {
        owner: Owner { prefixes: &[] },
        explicit: (|f: &Force<R, D>, pieces: &mut Pieces<Vec<f64>>| {
            let layout = f.d.layout();
            let terms = if gradient::is_hybrid(&layout.request)? {
                gradient::exchange::contract(f.d, &f.frozen.state)?
            } else {
                gradient::exchange::Terms::new(layout.atoms)
            };
            pieces.push("exchange_phase", flat(terms.phase))?;
            pieces.push("exchange_functions", flat(terms.functions))?;
            pieces.push("exchange_rows", flat(terms.rows))?;
            pieces.push("exchange_columns", flat(terms.columns))
        }) as Hook<R, D>,
    };
    let system = Force { d, frozen };
    let terms: [&dyn DerivativeTerm<Force<R, D>>; 4] = [&one_body, &hartree, &xc, &exchange];
    let (pieces, _) = derivative(&system, claims, &terms)?;
    let mut slots = Slots(pieces);
    let mut take = |name| -> Result<Vec<[f64; 3]>> {
        let flat = slots.take(name)?;
        if flat.len() != 3 * atoms {
            return Err(Error::Invalid(format!(
                "the crystal force piece {name} has {} entries for {atoms} atoms",
                flat.len()
            )));
        }
        Ok(flat.chunks(3).map(|c| [c[0], c[1], c[2]]).collect())
    };
    Ok(Breakdown {
        overlap: take("overlap")?,
        kinetic: take("kinetic")?,
        local: take("local")?,
        short_range: take("short_range")?,
        projection_rows: take("projection_rows")?,
        projection_columns: take("projection_columns")?,
        hats: take("hats")?,
        ion: take("ion")?,
        dense: take("dense")?,
        constants: take("constants")?,
        core: take("core")?,
        kinetic_density: take("kinetic_density")?,
        core_kinetic: take("core_kinetic")?,
        spin_orbit_rows: take("spin_orbit_rows")?,
        spin_orbit_columns: take("spin_orbit_columns")?,
        exchange_phase: take("exchange_phase")?,
        exchange_functions: take("exchange_functions")?,
        exchange_rows: take("exchange_rows")?,
        exchange_columns: take("exchange_columns")?,
    })
}

/// The term-by-term strain derivative of a consistent frozen state, projected on the strain
/// directions (the exact exchange of a hybrid enters after, [`stress_terms::stress_hybrid`]).
pub(crate) fn stress<R: Real, S: Strain<R>>(
    s: &S,
    ranks: Ranks<'_>,
    frozen: &Frozen<S::Fields, R>,
) -> Result<stress_terms::Breakdown> {
    let directions = s.directions();
    if directions.is_empty() {
        return Err(Error::Invalid("crystal stress: no strain direction".into()));
    }
    // The shared implicit pass, computed once.
    let matrix = stress_terms::pulay::contract_on(s, ranks, frozen)?;
    let claims = Claims {
        strain: vec![
            ("overlap", matrix.overlap),
            ("kinetic", matrix.kinetic),
            ("local", matrix.local),
            ("short_range", matrix.short_range),
            ("projection", matrix.projection),
            ("kinetic_density", matrix.kinetic_density),
            ("spin_orbit", matrix.spin_orbit),
        ]
        .into(),
        ..Default::default()
    };
    type Hook<'a, R, S> = fn(&Stress<'a, R, S>, &mut Pieces<Tensor<f64>>) -> Result<()>;
    let none: Hook<R, S> = |_, _| Ok(());
    let one_body = Term {
        owner: ONE_BODY,
        explicit: none,
    };
    // The explicit terms form every entry `g_ab` at once; the part along the directions is the
    // one the matrix terms carry.
    let hartree = Term {
        owner: Owner { prefixes: &[] },
        explicit: (|t: &Stress<R, S>, pieces: &mut Pieces<Tensor<f64>>| {
            let project = |x: Tensor<R>| wide(t.s.directions().project_in(&x));
            let hartree = t.s.hartree(&t.frozen.fields, &t.frozen.q)?;
            pieces.push("hartree", project(hartree.jacobian))?;
            pieces.push("kernel", project(hartree.kernel))?;
            pieces.push("hats", project(hartree.hats))?;
            pieces.push("ions", project(hartree.ions))?;
            let dense = stress_terms::electrostatic::dense_terms(&t.s.dense()?, &t.frozen.q)?;
            pieces.push("dense", project(dense.dense))?;
            pieces.push("linear", project(dense.linear))?;
            pieces.push("constants", project(t.s.constants()?))
        }) as Hook<R, S>,
    };
    let xc = Term {
        owner: Owner {
            prefixes: &["kinetic_density"],
        },
        explicit: (|t: &Stress<R, S>, pieces: &mut Pieces<Tensor<f64>>| {
            let project = |x: Tensor<R>| wide(t.s.directions().project_in(&x));
            let xc = t.s.xc(&t.frozen.fields)?;
            pieces.push("xc_jacobian", project(xc.jacobian))?;
            pieces.push("xc_gradient", project(xc.gradient))?;
            pieces.push("xc_core", project(xc.core))?;
            pieces.push("xc_core_kinetic", project(xc.core_kinetic))?;
            pieces.push("xc_nonlocal", project(xc.nonlocal))
        }) as Hook<R, S>,
    };
    let system = Stress { s, frozen };
    let terms: [&dyn DerivativeTerm<Stress<R, S>>; 3] = [&one_body, &hartree, &xc];
    let (_, pieces) = derivative(&system, claims, &terms)?;
    let mut slots = Slots(pieces);
    Ok(stress_terms::Breakdown {
        overlap: slots.take("overlap")?,
        kinetic: slots.take("kinetic")?,
        local: slots.take("local")?,
        short_range: slots.take("short_range")?,
        projection: slots.take("projection")?,
        hartree: slots.take("hartree")?,
        kernel: slots.take("kernel")?,
        hats: slots.take("hats")?,
        ions: slots.take("ions")?,
        dense: slots.take("dense")?,
        linear: slots.take("linear")?,
        constants: slots.take("constants")?,
        xc_jacobian: slots.take("xc_jacobian")?,
        xc_gradient: slots.take("xc_gradient")?,
        xc_core: slots.take("xc_core")?,
        kinetic_density: slots.take("kinetic_density")?,
        xc_core_kinetic: slots.take("xc_core_kinetic")?,
        xc_nonlocal: slots.take("xc_nonlocal")?,
        spin_orbit: slots.take("spin_orbit")?,
        exchange: [[0.; 3]; 3],
        exchange_parts: None,
    })
}

/// The named pieces the terms emitted, taken into the slots of a breakdown one by one.
struct Slots<T>(Vec<(&'static str, T)>);

impl<T> Slots<T> {
    fn take(&mut self, name: &str) -> Result<T> {
        let at =
            self.0.iter().position(|(n, _)| *n == name).ok_or_else(|| {
                Error::Invalid(format!("no term emitted the crystal piece {name}"))
            })?;
        Ok(self.0.remove(at).1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every slot of the force and stress breakdowns has exactly one owner among the shared
    /// pieces' terms (the explicit hooks emit the rest by name).
    #[test]
    fn every_shared_piece_has_one_owner() {
        let force = [
            "overlap",
            "kinetic",
            "local",
            "short_range",
            "projection_rows",
            "projection_columns",
            "hats",
            "ion",
            "dense",
            "constants",
            "core",
            "kinetic_density",
            "spin_orbit_rows",
            "spin_orbit_columns",
        ];
        for name in force {
            let owners = [&ONE_BODY, &HARTREE, &XC]
                .iter()
                .filter(|o| o.prefixes.contains(&name))
                .count();
            assert_eq!(owners, 1, "{name}");
        }
    }
}
