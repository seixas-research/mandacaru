//! The stress of a REAL converged SCF crystal: the entry that ties the strain provider to
//! the SCF crystal the way the force engine ties its provider ([`SetupDerivatives::with_scf`]).
//!
//! The state is frozen by the force engine's own [`crate::gradient::freeze`]: the channel moments, the potentials
//! and the +U operator of the OUTPUT density of the converged bands, and the bands re-diagonalized
//! with them (the Fermi level over the whole mesh, Mermin occupations, eigenvalues unshifted). The
//! geometry tie of `with_scf` (sizes, k-points and weights, reference, functional, the lattice
//! that generates the crystal's cell, the Gaussian ions that reproduce the crystal's ion table,
//! the sphere rules) raises on any mismatch. What the strain terms read beyond the force fields is
//! formed here from the same density with the crystal's own functions: the reciprocal density
//! `rho_G` (`solver::reciprocal`), the xc energy and, for a GGA, the gradients and the flux of
//! `solver::exchange_correlation` (the arrays the xc potential is made of).
//!
//! A spinor crystal additionally needs the spin-orbit union projectors and couplings of its
//! datasets ([`SpinOrbitInputs`]): both the force provider (whose `with_spin_orbit` ties `h^SO(k)`
//! of these projections and this operator to the matrix the crystal diagonalized with, at every
//! k-point) and the strain provider are built from them. Without them a spinor request raises, it is
//! never differentiated without its spin-orbit term. A hybrid spinor adds the exchange terms of
//! [`hybrid`] on top.
//!
//! The stress is that of the discretized functional at the crystal's pins (node counts, ion
//! width, filter cutoff, alias operations and the dense list of the crystal's own cell): the
//! dense sums run over the ball of the crystal's reference cell, which is the list its `U`,
//! `U_ion` and `E_ion` were summed over.
use super::{
    check_hybrid_request, check_request, hybrid, stress, stress_hybrid, Directions, Strain, Stress,
};
use crate::{
    gradient::freeze_on, gradient::Frozen, gradient::Layout, gradient::State, invalid,
    real::PeriodicReal, setup::projection_table::SetupTables, setup::provider::Fields,
    setup::provider::Inputs, setup::provider::Operators, setup::provider::SetupDerivatives,
    setup::spheres::Projector, setup::strain_provider::StrainFields,
    setup::strain_provider::StrainSetup, setup::strain_provider::XcFields, solver, Crystal,
    Options,
};
use mandacaru_communications::Ranks;
use mandacaru_math::{archive::Scalar, Context, Error, Real, Reservation, Result};
use num_complex::Complex;
use std::{collections::BTreeMap, sync::Arc};

/// The spin-orbit union projectors (every atom's, `Projector::atom` the owner) and the radial
/// couplings `D^SO` per `(atom, l)` of a spinor crystal's datasets.
#[derive(Clone, Copy)]
pub struct SpinOrbitInputs<'a> {
    pub projectors: &'a [Projector],
    pub couplings: &'a BTreeMap<(usize, usize), mandacaru_models::spin_orbit::Coupling>,
}

fn copy<R: Real>(o: &Operators<R>) -> Operators<R> {
    Operators {
        blocks: o.blocks.clone(),
        augmentation: o.augmentation.clone(),
        ion_operator: o.ion_operator.clone(),
    }
}

/// What [`output_data`] forms: `rho_G`, the xc energy, the gradients and the flux (a GGA) and the
/// rVV10 kernel's strain derivative.
#[doc(hidden)]
pub struct OutputData<R: Real = f64> {
    density: Vec<Complex<R>>,
    energy: R,
    gradients: Option<Vec<R>>,
    flux: Option<Vec<R>>,
    nonlocal: Option<[[R; 3]; 3]>,
}

/// `rho_G`, the xc energy, the gradients and the flux of the density matrices of `state`, on the
/// grid transform of the crystal's scalar `R`, the rVV10 kernel's wave numbers included.
pub(crate) fn output_data_in<R: PeriodicReal>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    state: &State<R>,
) -> Result<OutputData<R>>
where
    Complex<R>: Scalar,
{
    let n = c.grid.index.points();
    let densities = crate::gradient::scf::densities(c, &state.bands)?;
    let (rho, _) = solver::density_on(c, ranks, &densities)?;
    let mut fft = mandacaru_math::fft::Fft3::<R>::new(&c.context, c.grid.index.shape())?;
    // A meta-GGA is evaluated on the output density's own kinetic density, as the force's fields are.
    let tau = if mandacaru_models::functional(&c.functional)?.requires_tau {
        Some(crate::fields::kinetic_density(c, &densities)?)
    } else {
        None
    };
    let terms = solver::exchange_correlation_in(
        c,
        &mut fft,
        rho.as_slice(),
        tau.as_ref().map(|t| t.as_slice()),
    )?;
    let mut total = vec![R::ZERO; n];
    for s in 0..c.spins {
        for (t, r) in total.iter_mut().zip(&rho.as_slice()[s * n..(s + 1) * n]) {
            *t += *r;
        }
    }
    let density = solver::reciprocal_in(c, &mut fft, &total)?;
    if density.as_slice().len() != n {
        return Err(invalid(
            "crystal stress: the reciprocal density has one value per node",
        ));
    }
    let nonlocal = match (
        &terms.nonlocal_source,
        mandacaru_models::functional(&c.functional)?.nonlocal_b,
    ) {
        (Some(source), Some(b)) => Some(mandacaru_models::nonlocal::strain(
            &c.context,
            &c.grid,
            source.density.as_slice(),
            source.sigma.as_slice(),
            mandacaru_models::nonlocal::Options {
                b,
                ..Default::default()
            },
        )?),
        (None, None) => None,
        _ => {
            return Err(invalid(
                "crystal stress: the rVV10 source fields and the functional disagree",
            ))
        }
    };
    Ok(OutputData {
        density: density.as_slice().to_vec(),
        energy: terms.energy,
        gradients: terms.gradients.map(|b| b.as_slice().to_vec()),
        flux: terms.flux.map(|b| b.as_slice().to_vec()),
        nonlocal,
    })
}

/// The strain provider of a crystal's geometry with the frozen output-density state of its
/// converged bands: everything [`stress`] contracts. [`crystal_stress`] is `stress` of this; a
/// test that damages one ingredient (the bands, a field) contracts the damaged copy itself.
pub struct CrystalStrain<'a, R: PeriodicReal = f64> {
    pub strain: StrainSetup<'a, R>,
    pub frozen: Frozen<StrainFields<R>, R>,
    _held: Reservation,
}

/// What a stress may read from an earlier force of the same converged crystal instead of
/// forming it again: the frozen output-density state and the quadrature of the projections.
pub struct Reuse<'s, R: PeriodicReal = f64> {
    pub frozen: Option<&'s Frozen<Fields<R>, R>>,
    pub projections: Option<Arc<SetupTables>>,
}

impl<R: PeriodicReal> Default for Reuse<'_, R> {
    fn default() -> Self {
        Self {
            frozen: None,
            projections: None,
        }
    }
}

/// [`crystal_strain_reusing`] with nothing reused.
pub fn crystal_strain<'a>(
    ctx: &'a Context,
    inputs: Inputs<'a>,
    (layout, operators): (Layout, Operators),
    crystal: &'a Crystal,
    (options, state): (&Options, &State),
    spin_orbit: Option<SpinOrbitInputs<'a>>,
) -> Result<CrystalStrain<'a>> {
    crystal_strain_reusing(
        ctx,
        inputs,
        (layout, operators),
        crystal,
        (options, state),
        spin_orbit,
        Reuse::default(),
    )
}

/// Ties the geometry to the SCF crystal, freezes the output-density state of `state` and forms
/// the strain data beyond the force fields. Raises when the setup is not the crystal's, and for
/// everything [`check_request`] and [`refuse`] name. `spin_orbit` is required for a spinor crystal
/// and refused for a scalar one.
pub fn crystal_strain_reusing<'a>(
    ctx: &'a Context,
    inputs: Inputs<'a>,
    (layout, operators): (Layout, Operators),
    crystal: &'a Crystal,
    (options, state): (&Options, &State),
    spin_orbit: Option<SpinOrbitInputs<'a>>,
    reuse: Reuse<'_>,
) -> Result<CrystalStrain<'a>> {
    crystal_strain_reusing_on(
        ctx,
        Ranks::whole(),
        inputs,
        (layout, operators),
        crystal,
        (options, state),
        spin_orbit,
        reuse,
    )
}

/// [`crystal_strain_reusing`] of a crystal split across `ranks`: `state` holds the bands of the
/// points this rank owns, and the frozen state and the density of the strain terms are formed on
/// the group.
pub(crate) fn crystal_strain_reusing_on<'a, R: PeriodicReal>(
    ctx: &'a Context,
    ranks: Ranks<'_>,
    inputs: Inputs<'a>,
    (layout, operators): (Layout, Operators<R>),
    crystal: &'a Crystal<R>,
    (options, state): (&Options, &State<R>),
    spin_orbit: Option<SpinOrbitInputs<'a>>,
    reuse: Reuse<'_, R>,
) -> Result<CrystalStrain<'a, R>>
where
    Complex<R>: Scalar,
{
    if hybrid::is_hybrid(&layout)? {
        check_hybrid_request(&layout)?;
    } else {
        check_request(&layout)?;
    }
    crate::scope::stress(crystal)?;
    if layout.spins != crystal.spins {
        return Err(invalid(format!(
            "crystal stress: the layout has {} spin channels, the crystal {}",
            layout.spins, crystal.spins
        )));
    }
    if layout.request.spinor != spin_orbit.is_some() {
        return Err(Error::Unsupported(if layout.request.spinor {
            "the analytic crystal stress of a spinor crystal needs its spin-orbit projectors \
             and couplings"
                .into()
        } else {
            "spin-orbit projectors belong to a spinor crystal".into()
        }));
    }
    let formed;
    let frozen: &Frozen<Fields<R>, R> = match reuse.frozen {
        Some(frozen) => frozen,
        None => {
            let mut forces = SetupDerivatives::new(ctx, inputs, layout.clone(), copy(&operators))?;
            if let Some(so) = spin_orbit {
                forces = forces.with_spin_orbit(so.projectors, so.couplings)?;
            }
            let forces = forces.with_scf(crystal, options.clone())?;
            formed = freeze_on(&forces, ranks, state, crystal.hubbard_hook())?;
            &formed
        }
    };
    let n = crystal.grid.index.points();
    // The copies the strain terms keep: the density, the xc gradients and flux (a GGA).
    let held = ctx.reserve(mandacaru_math::product(&[
        n,
        std::mem::size_of::<R>() * 18,
    ])?)?;
    let output = R::stress_output_data(crystal, ranks, state)?;
    let fields = StrainFields {
        local: frozen.fields.local.clone(),
        moments: frozen.fields.moments.clone(),
        weights: frozen.fields.weights.clone(),
        density: output.density,
        xc: XcFields {
            energy: output.energy,
            potential: frozen.fields.xc.clone(),
            gradients: output.gradients,
            flux: output.flux,
            nonlocal: output.nonlocal,
        },
        kinetic: frozen.fields.kinetic.clone(),
    };
    let frozen = Frozen {
        state: frozen.state.clone(),
        fields,
        q: frozen.q.clone(),
        hubbard: frozen.hubbard.clone(),
        hubbard_orthonormal: frozen.hubbard_orthonormal.clone(),
    };
    let sum_z: f64 = inputs.sites.atoms.iter().map(|a| a.charge).sum();
    let net_charge = sum_z - crystal.electrons.report();
    let mut strain = StrainSetup::new(ctx, inputs, layout, operators)?
        .with_net_charge(net_charge)
        .with_point_group(
            crystal
                .description
                .as_ref()
                .and_then(|d| d.point_group.clone()),
        )?;
    if let Some(cache) = reuse.projections {
        strain = strain.with_projections(cache);
    }
    if let Some(so) = spin_orbit {
        strain = strain.with_spin_orbit(so.projectors, so.couplings)?;
    }
    Ok(CrystalStrain {
        strain,
        frozen,
        _held: held,
    })
}

/// The analytic stress of the converged `state` of `crystal`, whose geometry is described by
/// `inputs`, `layout` and `operators` (the Rust setup of the same structure): [`stress`] of
/// [`crystal_strain`], contracted along the strain directions invariant under the crystal's
/// symmetry operations.
pub fn crystal_stress<'a>(
    ctx: &'a Context,
    inputs: Inputs<'a>,
    (layout, operators): (Layout, Operators),
    crystal: &'a Crystal,
    (options, state): (&Options, &State),
    spin_orbit: Option<SpinOrbitInputs<'a>>,
) -> Result<Stress> {
    crystal_stress_along(
        ctx,
        inputs,
        (layout, operators),
        crystal,
        (options, state),
        (spin_orbit, None),
        Reuse::default(),
    )
}

/// The nine unit directions averaged over the crystal's own symmetry operations: what the old
/// nine-tangent contraction reported, for the finite-difference tests.
#[doc(hidden)]
pub fn all_entries(crystal: &Crystal) -> Directions {
    Directions::all_entries(
        crystal
            .description
            .as_ref()
            .and_then(|d| d.point_group.clone()),
    )
}

/// [`crystal_stress`] along `directions` instead of the invariant ones: the nine entries of
/// `g_ab` ([`Directions::all_entries`]) for the finite-difference tests. Not a production entry.
#[doc(hidden)]
pub fn crystal_stress_along<'a, R: PeriodicReal>(
    ctx: &'a Context,
    inputs: Inputs<'a>,
    (layout, operators): (Layout, Operators<R>),
    crystal: &'a Crystal<R>,
    (options, state): (&Options, &State<R>),
    (spin_orbit, directions): (Option<SpinOrbitInputs<'a>>, Option<Directions>),
    reuse: Reuse<'_, R>,
) -> Result<Stress<R>>
where
    Complex<R>: Scalar,
{
    let hybrid = hybrid::is_hybrid(&layout)?;
    let mut c = crystal_strain_reusing_on(
        ctx,
        Ranks::whole(),
        inputs,
        (layout, operators),
        crystal,
        (options, state),
        spin_orbit,
        reuse,
    )?;
    if let Some(directions) = directions {
        c.strain.set_directions(directions);
    }
    if hybrid {
        let tangents = hybrid::Tangents::new(ctx, &inputs)?;
        let terms = hybrid::exchange_terms(
            crystal,
            &c.frozen.state.bands,
            options.exxdiv_treatment,
            &tangents,
            c.strain.directions(),
        )?;
        return stress_hybrid(&c.strain, &c.frozen, terms);
    }
    stress(&c.strain, &c.frozen)
}
