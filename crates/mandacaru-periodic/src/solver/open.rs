//! The Coulomb interaction of a cluster alone in its box: the interaction of the box's charge with
//! itself in open space, on the grid of the plane-wave density.
//!
//! The kernel of a cell with periodic images that is cut at half its shortest translation is the
//! open-space interaction only for charge that lies within a quarter of that translation. The
//! density of an atom does not: its tail reaches the faces of the box, and every pair of tail
//! electrons farther apart than the cut loses its repulsion, which lowered the energy of a carbon
//! atom by 17 meV in a box of 8 Angstrom, falling by a factor of three per Angstrom (the product of
//! two tail densities, `exp(-kappa L)`). The interaction here is instead that of the density *in
//! the box alone*, every pair inside the box with its full `1 / r`: the isolated-grid solver the
//! molecular route uses ([`Poisson::isolated`], the density in the corner of a doubled box, the
//! kernel the exact Hockney kernel of that box), with no image and no cut. What it leaves out is
//! the density's tail beyond the box, which enters as the product of that tail with the charge
//! on the other side of the box, not the product of two tails.
//!
//! The box is not translation invariant under this interaction (the periodic one is), so the
//! cluster is placed in the middle of the box before the solve: the density is moved by a whole
//! number of grid steps so that the center of the atoms' bounding arc on every axis falls on the
//! middle plane, and moved back after it. The shift is fixed by the geometry at setup, so the
//! energy is one smooth function of the density and the Hellmann-Feynman force is its exact
//! derivative.
use crate::invalid;
use mandacaru_math::{fft::Poisson, product, Buffer, Context, Real, Result, SpatialGrid};
use nalgebra::Matrix3;
use num_complex::Complex;
use std::sync::Mutex;

/// The open-space Coulomb solver of a cluster in the grid's box ([`Crystal::open`]).
///
/// [`Crystal::open`]: crate::Crystal
pub struct OpenCoulomb<R: Real> {
    shape: [usize; 3],
    shift: [usize; 3],
    context: Context,
    grid: SpatialGrid,
    solver: Mutex<Poisson<R>>,
    /// The solver of the screened interaction `erfc(omega r) / r` of the exact exchange, built on
    /// its first use for the `omega` it is asked for.
    screened: Mutex<Option<(f64, Poisson<R>)>>,
}

/// `to[at(i, j, k)] = from[at((i + s0) % n0, ...)]` for `forward`, and the inverse move
/// otherwise: the whole-step shift of a grid.
fn roll<T: Copy>(from: &[T], to: &mut [T], shape: [usize; 3], shift: [usize; 3], forward: bool) {
    let [n0, n1, n2] = shape;
    let at = |i: usize, j: usize, k: usize| (i * n1 + j) * n2 + k;
    for i in 0..n0 {
        for j in 0..n1 {
            for k in 0..n2 {
                let moved = at(
                    (i + shift[0]) % n0,
                    (j + shift[1]) % n1,
                    (k + shift[2]) % n2,
                );
                if forward {
                    to[moved] = from[at(i, j, k)];
                } else {
                    to[at(i, j, k)] = from[moved];
                }
            }
        }
    }
}

/// The whole-step shift along each axis that puts the middle of the atoms' bounding arc on the
/// middle plane of the grid: the arc is the complement of the largest gap between the atoms'
/// fractional coordinates on the circle of the axis.
pub fn cluster_shift(shape: [usize; 3], fractional: &[[f64; 3]]) -> [usize; 3] {
    let mut shift = [0; 3];
    for axis in 0..3 {
        let mut at: Vec<f64> = fractional.iter().map(|f| f[axis].rem_euclid(1.)).collect();
        if at.is_empty() {
            continue;
        }
        at.sort_by(f64::total_cmp);
        // The arc opens after the largest gap (the last gap wraps to the first atom).
        let (mut start, mut gap) = (at[0], at[0] + 1. - at[at.len() - 1]);
        for pair in at.windows(2) {
            if pair[1] - pair[0] > gap {
                gap = pair[1] - pair[0];
                start = pair[1];
            }
        }
        let center = start + 0.5 * (1. - gap);
        let n = shape[axis] as f64;
        let steps = (n * (0.5 - center)).round();
        shift[axis] = steps.rem_euclid(n) as usize;
    }
    shift
}

impl<R: Real> OpenCoulomb<R> {
    /// The solver of `grid` for atoms at the Cartesian `centers` of a cell with the columns of
    /// `lattice` as its translations.
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        lattice: &Matrix3<f64>,
        centers: &[[f64; 3]],
    ) -> Result<Self> {
        let inverse = lattice
            .try_inverse()
            .ok_or_else(|| invalid("the cell of a cluster has no finite volume"))?;
        let fractional: Vec<[f64; 3]> = centers
            .iter()
            .map(|c| {
                let f = inverse
                    * nalgebra::Vector3::new(
                        c[0] - grid.origin[0],
                        c[1] - grid.origin[1],
                        c[2] - grid.origin[2],
                    );
                [f[0], f[1], f[2]]
            })
            .collect();
        Self::shifted(ctx, grid, cluster_shift(grid.index.shape(), &fractional))
    }

    /// The solver of `grid` with the shift `shift` ([`OpenCoulomb::shift`]).
    pub fn shifted(ctx: &Context, grid: &SpatialGrid, shift: [usize; 3]) -> Result<Self> {
        let shape = grid.index.shape();
        if shift.iter().zip(&shape).any(|(s, n)| s >= n) {
            return Err(invalid("the shift of a cluster must lie inside its grid"));
        }
        Ok(Self {
            shape,
            shift,
            context: ctx.clone(),
            grid: grid.clone(),
            solver: Mutex::new(Poisson::<R>::isolated(ctx, grid)?),
            screened: Mutex::new(None),
        })
    }

    /// The whole-step shift that puts the cluster in the middle of the box.
    pub fn shift(&self) -> [usize; 3] {
        self.shift
    }

    /// The solver at another scalar `S`, for the same box and shift (a crystal converted between
    /// precisions).
    pub fn converted<S: Real>(&self, grid: &SpatialGrid) -> Result<OpenCoulomb<S>> {
        OpenCoulomb::<S>::shifted(&self.context, grid, self.shift)
    }

    /// The potential `V(r) = int rho(r') / |r - r'| dr'` of the density `rho` (per volume) of the
    /// box in open space, at the grid's points.
    pub fn potential(&self, rho: &[R]) -> Result<Buffer<R>> {
        let n = product(&self.shape)?;
        if rho.len() != n {
            return Err(invalid("the density of a cluster must match its grid"));
        }
        let mut field = self.context.allocate::<R>(n)?;
        roll(rho, field.as_mut_slice(), self.shape, self.shift, true);
        self.solver
            .lock()
            .map_err(|_| invalid("the Coulomb solver of a cluster was poisoned by a failed solve"))?
            .solve_real_in_place(field.as_mut_slice())?;
        let mut out = self.context.allocate::<R>(n)?;
        roll(
            field.as_slice(),
            out.as_mut_slice(),
            self.shape,
            self.shift,
            false,
        );
        Ok(out)
    }

    /// The potential of the interaction `erfc(omega r) / r` (the bare `1 / r` for `omega = 0`) of
    /// the complex density `rho` (per volume) of the box in open space, in place: the exact
    /// exchange of a cluster, whose pair density is as wide as the orbitals' tails.
    pub fn screened_potential(&self, omega: f64, rho: &mut [Complex<R>]) -> Result<()> {
        let n = product(&self.shape)?;
        if rho.len() != n {
            return Err(invalid("the density of a cluster must match its grid"));
        }
        let mut moved = self.context.allocate::<Complex<R>>(n)?;
        roll(rho, moved.as_mut_slice(), self.shape, self.shift, true);
        let mut out = self.context.allocate::<Complex<R>>(n)?;
        let poisoned =
            || invalid("the exchange solver of a cluster was poisoned by a failed solve");
        if omega == 0. {
            self.solver
                .lock()
                .map_err(|_| poisoned())?
                .solve_into(moved.as_slice(), out.as_mut_slice())?;
        } else {
            let mut slot = self.screened.lock().map_err(|_| poisoned())?;
            if slot.as_ref().is_none_or(|(w, _)| *w != omega) {
                *slot = Some((
                    omega,
                    Poisson::<R>::screened_open(&self.context, &self.grid, omega)?,
                ));
            }
            let (_, solver) = slot.as_mut().ok_or_else(poisoned)?;
            solver.solve_into(moved.as_slice(), out.as_mut_slice())?;
        }
        roll(out.as_slice(), rho, self.shape, self.shift, false);
        Ok(())
    }
}
