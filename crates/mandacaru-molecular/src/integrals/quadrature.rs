//! Where a molecule's orbitals are integrated. An all-electron `NAO` basis integrates on the
//! atom-centered points of its engine and builds no uniform grid; every other basis integrates on
//! its uniform grid. The uniform grid of a `NAO` molecule is only the default of its sampled
//! output ([`MolecularIntegrals::output_grid`]).
use super::MolecularIntegrals;
use crate::real::MolecularReal;
use mandacaru_basis::Basis;
use mandacaru_math::{
    storage::{Precision, RealSamples},
    Context, Geometry, Result, SpatialGrid,
};
use nalgebra::DMatrix;

/// The spacing (Angstrom) of the default output grid of an all-electron molecule.
pub const OUTPUT_GRID_SPACING: f64 = 0.2;

/// The uniform grid of the sampled fields of an all-electron molecule at `spacing_bohr`: the
/// cell's, or a box padded by 4 Angstrom around a molecule without one.
pub fn output_grid_of(geometry: &Geometry, spacing_bohr: f64) -> Result<SpatialGrid> {
    let zero_cell = !geometry.pbc().iter().any(|&p| p)
        && geometry
            .cell()
            .iter()
            .all(|row| row.iter().all(|&v| v == 0.0));
    if zero_cell {
        SpatialGrid::from_geometry_padded(
            geometry,
            [spacing_bohr; 3],
            4.0 * mandacaru_math::units::ANGSTROM_TO_BOHR,
        )
    } else {
        SpatialGrid::from_geometry(geometry, [spacing_bohr; 3], false, false)
    }
}

/// The orbital samples of `basis` on `grid`, none for an all-electron basis (which integrates on
/// its atom-centered points).
pub fn orbital_samples(
    ctx: &Context,
    basis: &Basis,
    grid: &SpatialGrid,
    precision: Precision,
) -> Result<RealSamples> {
    match basis.atomic_grid {
        Some(_) => RealSamples::zeros(ctx, precision, 0),
        None => basis.sample(ctx, grid, precision),
    }
}

/// The grid that stands in the integrals of an all-electron molecule, which integrate on none:
/// too small to sample anything meaningful, with no orbital samples beside it.
pub(super) fn no_grid() -> Result<SpatialGrid> {
    SpatialGrid::new(
        [2, 2, 2],
        [0.; 3],
        [1., 0., 0., 0., 1., 0., 0., 0., 1.],
        false,
    )
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The uniform grid sampled fields default to.
    pub fn output_grid(&self) -> &SpatialGrid {
        self.output.as_ref().unwrap_or(&self.grid)
    }

    /// The grid of a sampled field at `spacing_bohr`: the padded box of an all-electron molecule
    /// without a cell, the geometry's grid otherwise.
    pub fn sampling_grid(&self, spacing_bohr: f64) -> Result<SpatialGrid> {
        if !spacing_bohr.is_finite() || spacing_bohr <= 0. {
            return Err(mandacaru_math::Error::Invalid(
                "field grid spacing must be positive and finite".into(),
            ));
        }
        match self.atomic {
            Some(_) => output_grid_of(&self.geometry, spacing_bohr),
            None => SpatialGrid::from_geometry(&self.geometry, [spacing_bohr; 3], false, false),
        }
    }

    /// The number of integration points.
    pub fn quadrature_points(&self) -> usize {
        match &self.atomic {
            Some(engine) => engine.grid.points.len(),
            None => self.grid.index.points(),
        }
    }

    /// The position (Bohr) of integration point `k`.
    pub fn quadrature_point(&self, k: usize) -> [f64; 3] {
        match &self.atomic {
            Some(engine) => engine.grid.points[k],
            None => self.grid.point(k),
        }
    }

    /// The factor of point `k` in a sum over the points: the engine's weight, or one on the
    /// uniform grid (whose volume element is [`Self::quadrature_measure`]).
    pub fn quadrature_weight(&self, k: usize) -> R {
        match &self.atomic {
            Some(engine) => engine.grid.weight[k],
            None => R::ONE,
        }
    }

    /// The factor of a whole sum over the points.
    pub fn quadrature_measure(&self) -> R {
        match &self.atomic {
            Some(_) => R::ONE,
            None => R::constant(self.grid.index.dv()),
        }
    }

    /// The orthonormal orbitals at the points `start..start + count`, `count x m`.
    pub fn orthonormal_values(&self, start: usize, count: usize) -> DMatrix<R> {
        match self.atomic_values(start, count) {
            Some(raw) => raw * &self.lowdin,
            None => {
                let points = self.grid.index.points();
                DMatrix::from_fn(count, self.m(), |i, j| {
                    R::constant(self.orthonormal_samples.value(j * points + start + i))
                })
            }
        }
    }

    /// The raw atomic orbitals at the points `start..start + count` of an all-electron molecule,
    /// `count x m`; `None` for a basis on a uniform grid, whose samples are stored.
    pub fn atomic_values(&self, start: usize, count: usize) -> Option<DMatrix<R>> {
        self.atomic.as_ref().map(|engine| {
            let pts: Vec<usize> = (start..start + count).collect();
            engine.eval_dense_chunk(&pts, false).0.transpose()
        })
    }
}
