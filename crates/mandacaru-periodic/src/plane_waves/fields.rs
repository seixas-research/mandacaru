//! The grid fields of a converged plane-wave state that a file or a picture reads: the pseudo
//! density of the occupied states (the solve's own) and the one-particle density `|psi_nk(r)|^2`
//! of one state.
//!
//! Both are the smooth parts of the PAW fields: the plane waves hold the pseudo wave functions, so
//! a field integrates to the electrons minus the augmentation charge the one-center terms hold
//! inside the spheres ([`Field::augmentation`]). A field of one state is the density of that
//! state only: it is never called the wave function (it has no phase).

use super::{
    basis::Basis,
    density::{Accumulator, States},
    projectors::{species_tables, Projections},
    scf::PlaneWaveResult,
    Request,
};
use crate::{input::Crystal, invalid, real::PeriodicReal, setup::PeriodicSetup};
use mandacaru_math::{fft::Fft3, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// A real field on the density grid with its integrals.
pub struct Field<R> {
    /// The values on the grid nodes, `x` slowest (electrons per Bohr^3).
    pub values: Vec<R>,
    /// `int f dV` over the cell (electrons).
    pub integral: R,
    /// `int |f| dV` over the cell (electrons).
    pub norm: R,
}

impl<R: PeriodicReal> Field<R> {
    /// `values` with their integrals over a cell whose grid nodes weigh `dv` (Bohr^3 each),
    /// summed with the compensated sum of the solve's energy terms.
    pub fn new(values: Vec<R>, dv: R) -> Self {
        let mut plain = mandacaru_math::Accumulator::new(-R::ZERO);
        let mut absolute = mandacaru_math::Accumulator::new(-R::ZERO);
        for &v in &values {
            plain.add(v);
            absolute.add(v.mag());
        }
        Self {
            integral: plain.total() * dv,
            norm: absolute.total() * dv,
            values,
        }
    }

    /// The electrons that `electrons` leave out of the smooth field: the charge the PAW spheres
    /// hold.
    pub fn augmentation(&self, electrons: R) -> R {
        electrons - self.integral
    }
}

/// The total pseudo density of the converged `ground` state, summed over the spin channels.
pub fn total_density<R: PeriodicReal>(
    medium: &Crystal<R>,
    ground: &PlaneWaveResult<R>,
) -> Field<R> {
    let n = medium.grid.index.points();
    let dv = R::constant(medium.grid.index.dv());
    let values = (0..n)
        .map(|node| (0..ground.spins).fold(R::ZERO, |sum, s| sum + ground.density[s * n + node]))
        .collect();
    Field::new(values, dv)
}

/// The density `|psi(r)|^2` of band `band` of k-point `kpoint` in spin channel `spin` of the
/// converged `ground` state (a state of the solved, possibly symmetry-reduced, mesh), normalized in
/// the overlap metric: the smooth field integrates to one minus the augmentation charge of the
/// state. A spinor state's density is the sum of its two components.
pub fn orbital_density<R: PeriodicReal>(
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    ground: &PlaneWaveResult<R>,
    request: &Request,
    spin: usize,
    kpoint: usize,
    band: usize,
) -> Result<Field<R>> {
    let nk = medium.points.len();
    if ground.states.is_empty() {
        return Err(mandacaru_math::Error::Unsupported(
            "the converged state holds no states: no orbital density".into(),
        ));
    }
    if spin >= ground.spins || kpoint >= nk {
        return Err(invalid(format!(
            "spin {spin} and k-point {kpoint} are not in a state of {} spin channels and {nk} k-points",
            ground.spins
        )));
    }
    let block = &ground.states[spin * nk + kpoint];
    if band >= block.ncols() {
        return Err(invalid(format!(
            "band {band} is not among the {} bands of the state",
            block.ncols()
        )));
    }
    let ctx = &medium.context;
    let column: DMatrix<Complex<R>> = block.columns(band, 1).into_owned();
    if medium.spinor {
        // The two components add: the density of the state is `|psi_up|^2 + |psi_down|^2`.
        let values = super::spinor::band_charge(setup, medium, request, kpoint, &column)?;
        return Ok(Field::new(values, R::constant(medium.grid.index.dv())));
    }
    let basis = Basis::<R>::new(ctx, setup, request.cutoff)?;
    let tables = species_tables(ctx, setup, &basis)?;
    let projections = Projections::new(ctx, setup, &basis, &tables)?;
    let mut fft = Fft3::<R>::new(ctx, medium.grid.index.shape())?;
    let n = medium.grid.index.points();
    let mut sum = Accumulator::<R>::new(ctx, n, medium.p, medium.grid.index.points())?;
    sum.add(
        &mut fft,
        &States {
            sphere: basis.sphere(kpoint),
            kinetic: basis.kinetic(kpoint),
            projections: projections.matrix(kpoint),
            dual: None,
            vectors: &column,
            momenta: None,
            occupations: &[R::ONE],
            weight: R::ONE,
        },
        R::constant(setup.lattice.determinant().abs()),
    )?;
    Ok(Field::new(sum.rho, R::constant(medium.grid.index.dv())))
}
