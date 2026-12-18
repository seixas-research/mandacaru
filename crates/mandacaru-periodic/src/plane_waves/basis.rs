//! The plane-wave basis of every k-point of a crystal: one [`WaveSphere`] per point and the
//! kinetic energies `|k + G|^2 / 2`.

use crate::{invalid, setup::PeriodicSetup};
use mandacaru_math::{fft::fast_len, wave_sphere::WaveSphere, Buffer, Context, Real, Result};
use nalgebra::Matrix3;

/// The smallest FFT box that holds the products of the plane waves of `cutoff` (Hartree) in the
/// cell with lattice vectors `cell` (columns, Bohr) without aliasing, at any k-point of the first
/// Brillouin zone: along axis `i`, `n_i >= 4 g_i + 1` with `g_i = ceil(sqrt(2 cutoff) |a_i| /
/// 2 pi + 1/2)` (the largest index a vector of the sphere can have, a half index of a shifted
/// k-point included), rounded up to a length the FFT handles.
pub fn fitting_shape(cell: &Matrix3<f64>, cutoff: f64) -> Result<[usize; 3]> {
    if !(cutoff.is_finite() && cutoff > 0.) {
        return Err(invalid("the plane-wave cutoff energy must be positive"));
    }
    let reach = (2. * cutoff).sqrt() / (2. * std::f64::consts::PI);
    let mut shape = [0usize; 3];
    for (n, axis) in shape.iter_mut().zip(cell.column_iter()) {
        let g = (reach * axis.norm() + 0.5).ceil() as usize;
        *n = fast_len(4 * g + 1)?;
    }
    Ok(shape)
}

/// The cutoff (Hartree) above which the Gaussian ion width stops shrinking. The width is a free
/// split of the local potential, and the energy is exact in it only if the short-range table is
/// exact at every wavenumber reached; for a hard core (Cu, 30 Hartree) the energy converges as the
/// width grows (-197.12585 and -197.12587 Hartree at 1.36 and 1.15 times the width of the fitting
/// grid, -197.12674 at 1.0, -197.1335 at 0.91, -197.34 at 0.75), so the width of the grid of 16
/// Hartree is kept at every higher cutoff.
const WIDTH_CUTOFF: f64 = 16.;

/// The Gaussian ion width and the Fourier-filter cutoff (Bohr, 1/Bohr) the setup uses with a
/// plane-wave basis of `cutoff` in `cell`. The setup derives them from the spacing of its density
/// grid, so a finer grid asked for would change the energy; here they follow the cutoff instead:
/// the filter cutoff is that of the grid that fits `cutoff`, the width that of the grid that fits
/// `min(cutoff, WIDTH_CUTOFF)`. The grid asked for only refines the representation.
pub fn cutoff_widths(cell: &Matrix3<f64>, cutoff: f64) -> Result<(f64, f64)> {
    let spacing = |cutoff: f64| -> Result<f64> {
        let shape = fitting_shape(cell, cutoff)?;
        Ok(cell
            .column_iter()
            .zip(&shape)
            .map(|(axis, &n)| axis.norm() / n as f64)
            .fold(0., f64::max))
    };
    Ok((
        mandacaru_paw::local_split::ion_width(spacing(cutoff.min(WIDTH_CUTOFF))?),
        std::f64::consts::PI / spacing(cutoff)?,
    ))
}

/// The refusal of a grid `shape` that cannot hold the products of the plane waves of `cutoff`: the
/// shape it needs and the grid spacing (Angstrom, rounded down) at which the grid has those nodes.
fn too_coarse(
    setup: &PeriodicSetup,
    cutoff: f64,
    shape: [usize; 3],
    needed: [usize; 3],
) -> mandacaru_math::Error {
    let fits = setup
        .lattice
        .column_iter()
        .zip(&needed)
        .map(|(axis, &need)| axis.norm() / need as f64 * mandacaru_math::units::BOHR_TO_ANGSTROM)
        .fold(f64::INFINITY, f64::min);
    let fits = (fits * 1e3).floor() / 1e3;
    invalid(format!(
        "the density grid {shape:?} cannot hold the products of the plane waves of a cutoff of \
         {cutoff} Hartree without aliasing: it needs at least {needed:?} points; \
         grid_spacing={fits:.3} Angstrom (or less) fits"
    ))
}

/// The spheres and the kinetic energies of the k-points of a setup, at one cutoff.
pub struct Basis<R: Real> {
    cutoff: f64,
    spheres: Vec<WaveSphere>,
    kinetic: Vec<Buffer<R>>,
    /// `k + G` of every vector (three numbers each) of the k-points, when a meta-GGA asked for
    /// them ([`Basis::with_momenta`]); empty otherwise.
    momenta: Vec<Buffer<R>>,
}

impl<R: Real> Basis<R> {
    /// The basis of every k-point of `setup` up to the kinetic energy `cutoff` (Hartree), in the
    /// FFT box of the setup's density grid. The grid must hold the products of two waves of the
    /// sphere without aliasing: `n >= 4 g_max + 1` along every axis, `g_max` the largest index
    /// of the vectors of the sphere; a grid that does not raises, naming the shape it needs.
    pub fn new(ctx: &Context, setup: &PeriodicSetup, cutoff: f64) -> Result<Self> {
        let shape = setup.grid.index.shape();
        let mut spheres = Vec::with_capacity(setup.kpoints_cart.len());
        let mut kinetic = Vec::with_capacity(setup.kpoints_cart.len());
        for &k in &setup.kpoints_cart {
            // A grid below the fitting one that cannot even hold the sphere is refused as too
            // coarse, with the shape that fits, rather than as a vector beyond the box.
            let sphere = match WaveSphere::new(ctx, &setup.lattice, k, cutoff, shape) {
                Ok(sphere) => sphere,
                Err(error) => {
                    let fit = fitting_shape(&setup.lattice, cutoff)?;
                    return Err(if shape.iter().zip(&fit).any(|(have, need)| have < need) {
                        too_coarse(setup, cutoff, shape, fit)
                    } else {
                        error
                    });
                }
            };
            let mut energies = sphere.norm_squared::<R>(ctx)?;
            for e in energies.as_mut_slice() {
                *e = R::constant(0.5) * *e;
            }
            spheres.push(sphere);
            kinetic.push(energies);
        }
        let mut reach = [0usize; 3];
        for sphere in &spheres {
            for g in sphere.vectors() {
                for (r, &component) in reach.iter_mut().zip(g) {
                    *r = (*r).max(component.unsigned_abs() as usize);
                }
            }
        }
        let needed = reach.map(|g| 4 * g + 1);
        if needed.iter().zip(&shape).any(|(need, have)| have < need) {
            return Err(too_coarse(setup, cutoff, shape, needed));
        }
        Ok(Self {
            cutoff,
            spheres,
            kinetic,
            momenta: Vec::new(),
        })
    }

    /// The same basis with `k + G` of every vector held: what the kinetic-energy density and its
    /// operator (a meta-GGA) differentiate the waves with.
    pub fn with_momenta(mut self, ctx: &Context) -> Result<Self> {
        self.momenta = self
            .spheres
            .iter()
            .map(|sphere| sphere.cartesian::<R>(ctx))
            .collect::<Result<Vec<_>>>()?;
        Ok(self)
    }

    /// `k + G` of the vectors of k-point `k`, three consecutive numbers each (1/Bohr), when built.
    pub fn momenta(&self, k: usize) -> Option<&[R]> {
        self.momenta.get(k).map(|m| m.as_slice())
    }

    /// The cutoff (Hartree).
    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    /// The number of k-points.
    pub fn len(&self) -> usize {
        self.spheres.len()
    }

    /// Whether the basis has no k-point.
    pub fn is_empty(&self) -> bool {
        self.spheres.is_empty()
    }

    /// The sphere of k-point `k`.
    pub fn sphere(&self, k: usize) -> &WaveSphere {
        &self.spheres[k]
    }

    /// `|k + G|^2 / 2` of the vectors of k-point `k` (Hartree).
    pub fn kinetic(&self, k: usize) -> &[R] {
        self.kinetic[k].as_slice()
    }

    /// The number of plane waves of every k-point.
    pub fn counts(&self) -> Vec<usize> {
        self.spheres.iter().map(WaveSphere::len).collect()
    }
}
