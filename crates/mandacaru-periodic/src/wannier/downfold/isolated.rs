//! The fragment alone in its box: `coulomb="isolated"`.
//!
//! Each function, Born-von Karman periodic on the supercell, is kept on the supercell's
//! Wigner-Seitz cell centered on the fragment and set in a supercell twice as large in every
//! direction, zero elsewhere; each atom copy's projector coefficients are kept the same way. The
//! truncation radius of that box is the original supercell's shortest lattice vector, twice the
//! plain one, so the fragment's charge stays clear of its copies up to that diameter. The grid has
//! eight times the points.
use super::{
    coulomb::Cell,
    functions::{axis_sources, shifted_coefficients, Functions},
    pairs::Mode,
};
use crate::{
    invalid, real::PeriodicReal, response::setup::Setup, setup::remainder::projector_columns,
    Crystal,
};
use mandacaru_math::{product, raised_tolerance, Result};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex;

/// The relative difference of two squared distances below which two images are equally near: a
/// float64 center is exact to `1e-9` of the distance, a float32 one (the localized center of a
/// float32 crystal, one unit of its last place off a symmetric point) to `1e-5`. A tie broken by the
/// rounding of the center moves a whole shell of grid points between the two images, which is
/// not a difference the functions have.
fn tie_tolerance<R: PeriodicReal>(precision: mandacaru_math::storage::Precision) -> R {
    R::constant(
        if precision == mandacaru_math::storage::Precision::Float32 {
            1e-5
        } else {
            1e-9
        },
    )
}

/// For each point, `1 / (number of equally near images)` when the point is (one of) the nearest
/// image(s) of `center` among its translations by the supercell's lattice vectors, within the
/// double supercell `period`; `0` otherwise: the Wigner-Seitz cell of the supercell centered
/// there, ties shared.
fn nearest_image<R: PeriodicReal>(
    points: impl Iterator<Item = Vector3<R>>,
    center: Vector3<R>,
    supercell: &Matrix3<R>,
    period: &Matrix3<R>,
    tie: R,
) -> Result<Vec<R>> {
    let inverse = period
        .try_inverse()
        .ok_or_else(|| invalid("a singular doubled supercell"))?;
    let shifts: Vec<Vector3<R>> = (-1..=1)
        .flat_map(|a| (-1..=1).flat_map(move |b| (-1..=1).map(move |c| (a, b, c))))
        .map(|(a, b, c)| {
            supercell
                * Vector3::new(
                    R::constant(a as f64),
                    R::constant(b as f64),
                    R::constant(c as f64),
                )
        })
        .collect();
    // The slack in the squared distances (Bohr^2) that keeps a tie a tie: `1e-12` at float64.
    let slack = raised_tolerance::<R>(1e-12, 16);
    Ok(points
        .map(|x| {
            let f = inverse * (x - center);
            let d = period * f.map(|v| v - v.round());
            let own = d.norm_squared();
            let others: Vec<R> = shifts.iter().map(|s| (d + s).norm_squared()).collect();
            let nearest = others
                .iter()
                .cloned()
                .fold(R::constant(f64::INFINITY), |a, b| if b < a { b } else { a });
            let ties = others
                .iter()
                .filter(|o| **o <= own * (R::ONE + tie) + slack)
                .count()
                .max(1);
            if own <= nearest * (R::ONE + tie) + slack {
                R::ONE / R::constant(ties as f64)
            } else {
                R::ZERO
            }
        })
        .collect())
}

/// The fragment `modes` of `functions` in the doubled box centered at `center` (Bohr): the doubled
/// cell, the padded functions (the modes of the new set are `0..modes.len()` at the origin cell)
/// and their identity modes.
pub(crate) fn padded<R: PeriodicReal>(
    crystal: &Crystal<R>,
    setup: &Setup,
    cell: &Cell,
    functions: &Functions<R>,
    modes: &[Mode],
    center: [R; 3],
    precision: mandacaru_math::storage::Precision,
) -> Result<(Cell, Functions<R>, Vec<Mode>)> {
    let ctx = &crystal.context;
    let big = Cell::new(
        cell.lattice,
        cell.shape,
        std::array::from_fn(|a| 2 * cell.size[a]),
        cell.dv,
        cell.origin,
    )?;
    let center = Vector3::from(center);
    let period = big.supercell.map(R::constant);
    // the mask of the grid points
    let [nx, ny, nz] = big.total;
    let step = crystal.grid.step.map(R::constant);
    let origin = Vector3::from(cell.origin).map(R::constant);
    let points = (0..big.points()).map(|i| {
        let x = Vector3::new(
            R::constant((i / (ny * nz)) as f64),
            R::constant(((i / nz) % ny) as f64),
            R::constant((i % nz) as f64),
        );
        origin + step * x
    });
    let _ = nx;
    let tie = tie_tolerance::<R>(precision);
    let supercell = cell.supercell.map(R::constant);
    let mask = nearest_image(points, center, &supercell, &period, tie)?;
    // the mask of the atom copies
    let atoms = setup.sites().atoms.len();
    let owners = setup.projector_atoms();
    let lattice = cell.lattice.map(R::constant);
    let cells: Vec<Vector3<R>> = (0..big.cells)
        .map(|t| {
            let v = big.cell_vector(t);
            lattice
                * Vector3::new(
                    R::constant(v[0] as f64),
                    R::constant(v[1] as f64),
                    R::constant(v[2] as f64),
                )
        })
        .collect();
    let mut column_mask = vec![R::ZERO; big.cells * crystal.p];
    for atom in 0..atoms {
        let position = Vector3::from(setup.sites().atoms[atom].center).map(R::constant);
        let weights = nearest_image(
            cells.iter().map(|t| position + t),
            center,
            &supercell,
            &period,
            tie,
        )?;
        for (t, w) in weights.iter().enumerate() {
            for j in projector_columns(&owners, atom) {
                column_mask[t * crystal.p + j] = *w;
            }
        }
    }
    let n = modes.len();
    let p = crystal.p;
    let components = functions.components;
    let mut values = (0..n)
        .map(|_| ctx.allocate::<Complex<R>>(product(&[components, big.points()])?))
        .collect::<Result<Vec<_>>>()?;
    let mut coefficients = (0..n)
        .map(|_| ctx.allocate::<Complex<R>>(product(&[components, big.cells, p])?))
        .collect::<Result<Vec<_>>>()?;
    let small_points = cell.points();
    let big_points = big.points();
    for (i, mode) in modes.iter().enumerate() {
        let source = axis_sources(cell, mode.cell);
        let small = cell.total;
        let shifted = shifted_coefficients(functions, cell, mode.at, mode.cell);
        for comp in 0..components {
            let home = &functions.values[mode.at].as_slice()
                [comp * small_points..(comp + 1) * small_points];
            let out = &mut values[i].as_mut_slice()[comp * big_points..(comp + 1) * big_points];
            for x0 in 0..big.total[0] {
                for x1 in 0..big.total[1] {
                    for x2 in 0..big.total[2] {
                        let at = (x0 * big.total[1] + x1) * big.total[2] + x2;
                        if mask[at] == R::ZERO {
                            continue;
                        }
                        let s = (source[0][x0 % small[0]] * small[1] + source[1][x1 % small[1]])
                            * small[2]
                            + source[2][x2 % small[2]];
                        out[at] = home[s].scale(mask[at]);
                    }
                }
            }
            let src_coeff = &shifted[comp * cell.cells * p..(comp + 1) * cell.cells * p];
            let dst_coeff = &mut coefficients[i].as_mut_slice()
                [comp * big.cells * p..(comp + 1) * big.cells * p];
            for t in 0..big.cells {
                let v = big.cell_vector(t);
                let wrapped = cell.cell_of(v);
                for j in 0..p {
                    dst_coeff[t * p + j] = src_coeff[wrapped * p + j].scale(column_mask[t * p + j]);
                }
            }
        }
    }
    let padded = Functions {
        ids: (0..n).collect(),
        values,
        coefficients,
        projectors: p,
        components,
    };
    let identity = (0..n).map(|at| Mode { at, cell: [0; 3] }).collect();
    Ok((big, padded, identity))
}
