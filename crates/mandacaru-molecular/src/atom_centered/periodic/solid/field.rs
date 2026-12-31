//! The electron density of a solved crystal at arbitrary points (a regular grid of the cell for a
//! volumetric file): `rho_s(r) = sum_k w_k sum_n f_n |psi_nk(r)|^2` per spin channel from the
//! Bloch sums of the basis at those points, the same sum the self-consistent loop does on its own
//! integration points.
use super::{Solid, SpinorState, State};
use crate::atom_centered::periodic::driver::Held;
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::{Basis, RadialMemo};
use mandacaru_math::{Geometry, LengthUnit, Result, SpatialGrid};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

/// A periodic volumetric scalar field (`"density"` or `"spin_density"`) evaluated on a regular
/// unit-cell grid in Bohr, with column-stored voxel step vectors matching [`mandacaru_math::SpatialGrid`].
#[derive(Clone, Debug)]
pub struct VolumetricFieldData {
    pub shape: [usize; 3],
    pub data: Vec<f64>,
    pub origin_bohr: [f64; 3],
    /// Column-stored voxel step vectors (`step_bohr[cart * 3 + axis] = cell[axis][cart] / shape[axis]`).
    pub step_bohr: [f64; 9],
    pub numbers: Vec<u8>,
    pub positions_bohr: Vec<[f64; 3]>,
    pub charges: Vec<f64>,
    pub integral: f64,
    pub norm: f64,
    pub n_electrons: f64,
}

impl<R: MolecularReal> Held<R> {
    /// The points along each vector of the cell that [`Self::volumetric_field`] samples for a step
    /// of about `spacing_bohr`: the counts of a periodic grid of that cell.
    pub fn volumetric_shape(&self, spacing_bohr: f64) -> Result<[usize; 3]> {
        let cell = match self {
            Held::Folded { held, .. } => return held.volumetric_shape(spacing_bohr),
            Held::Refold { mesh, .. } => return mesh.volumetric_shape(spacing_bohr),
            Held::Collinear { solid, .. } | Held::Spinor { solid, .. } => {
                solid.grid.cell.given_vectors()
            }
        };
        let geometry = Geometry::new(vec![1], vec![[0.; 3]], cell, [false; 3], LengthUnit::Bohr)?;
        let grid = SpatialGrid::from_geometry(&geometry, [spacing_bohr; 3], true, false)?;
        Ok(grid.index.shape())
    }

    /// Evaluate `"density"` or `"spin_density"` on a regular unit-cell grid of `shape` (defaulting
    /// to ~0.2 Bohr spacing per lattice vector, minimum 4 points per axis) directly on the
    /// converged crystal state without re-running SCF.
    pub fn volumetric_field(
        &self,
        quantity: &str,
        shape: Option<[usize; 3]>,
        charge: f64,
    ) -> Result<VolumetricFieldData> {
        if quantity != "density" && quantity != "spin_density" {
            return Err(invalid(format!(
                "a NAO crystal has the volumetric fields 'density' and (spin-polarized only) 'spin_density', not {quantity:?}"
            )));
        }
        match self {
            Held::Folded { held, .. } => held.volumetric_field(quantity, shape, charge),
            Held::Refold { mesh, .. } => mesh.volumetric_field(quantity, shape, charge),
            Held::Collinear {
                basis,
                solid,
                state,
            } => {
                let (grid_shape, points, step_bohr, dv) =
                    build_regular_cell_grid(&solid.grid.cell.given_vectors(), shape)?;
                let fields = solid
                    .ctx
                    .install_pool(|| solid.density_at(basis, state, &points))?;
                let data = match quantity {
                    "density" => (0..points.len())
                        .map(|g| fields.iter().map(|c| c[g]).sum::<f64>())
                        .collect::<Vec<_>>(),
                    "spin_density" if fields.len() == 2 => (0..points.len())
                        .map(|g| fields[0][g] - fields[1][g])
                        .collect::<Vec<_>>(),
                    _ => {
                        return Err(invalid(format!(
                            "a NAO crystal has the volumetric fields 'density' and (spin-polarized only) 'spin_density', not {quantity:?}"
                        )));
                    }
                };
                finalize_volumetric_field(solid, grid_shape, data, step_bohr, dv, charge)
            }
            Held::Spinor {
                basis,
                solid,
                state,
            } => {
                if quantity != "density" {
                    return Err(invalid(format!(
                        "a spinor NAO crystal supports the volumetric field 'density', not {quantity:?}"
                    )));
                }
                let (grid_shape, points, step_bohr, dv) =
                    build_regular_cell_grid(&solid.grid.cell.given_vectors(), shape)?;
                let data = solid
                    .ctx
                    .install_pool(|| solid.spinor_density_at(basis, state, &points))?;
                finalize_volumetric_field(solid, grid_shape, data, step_bohr, dv, charge)
            }
        }
    }
}

fn build_regular_cell_grid(
    cell: &[[f64; 3]; 3],
    shape: Option<[usize; 3]>,
) -> Result<([usize; 3], Vec<[f64; 3]>, [f64; 9], f64)> {
    let shape = match shape {
        Some(s) => {
            if s.contains(&0) {
                return Err(invalid("volumetric field grid shape must be positive"));
            }
            s
        }
        None => std::array::from_fn(|axis| {
            let norm = (0..3)
                .map(|c| cell[axis][c] * cell[axis][c])
                .sum::<f64>()
                .sqrt();
            ((norm / 0.2).ceil() as usize).max(4)
        }),
    };
    let npts = shape[0] * shape[1] * shape[2];
    let mut points = Vec::with_capacity(npts);
    for ix in 0..shape[0] {
        let fx = ix as f64 / shape[0] as f64;
        for iy in 0..shape[1] {
            let fy = iy as f64 / shape[1] as f64;
            for iz in 0..shape[2] {
                let fz = iz as f64 / shape[2] as f64;
                points.push(std::array::from_fn(|cart| {
                    fx * cell[0][cart] + fy * cell[1][cart] + fz * cell[2][cart]
                }));
            }
        }
    }
    // Column-stored voxel vectors: step[cart][axis] = cell[axis][cart] / shape[axis].
    let mut step_bohr = [0.0f64; 9];
    for axis in 0..3 {
        let inv = 1.0 / shape[axis] as f64;
        for cart in 0..3 {
            step_bohr[cart * 3 + axis] = cell[axis][cart] * inv;
        }
    }
    let det = step_bohr[0] * (step_bohr[4] * step_bohr[8] - step_bohr[5] * step_bohr[7])
        - step_bohr[1] * (step_bohr[3] * step_bohr[8] - step_bohr[5] * step_bohr[6])
        + step_bohr[2] * (step_bohr[3] * step_bohr[7] - step_bohr[4] * step_bohr[6]);
    Ok((shape, points, step_bohr, det.abs()))
}

fn finalize_volumetric_field<R: MolecularReal>(
    solid: &Solid<R>,
    shape: [usize; 3],
    data: Vec<f64>,
    step_bohr: [f64; 9],
    dv: f64,
    charge: f64,
) -> Result<VolumetricFieldData> {
    let integral = data.iter().copied().sum::<f64>() * dv;
    let norm = data.iter().map(|v| v.abs()).sum::<f64>() * dv;
    let n_electrons = solid.charges.iter().copied().sum::<f64>() - charge;
    let positions_bohr = solid.grid.rules.iter().map(|r| r.center).collect();
    Ok(VolumetricFieldData {
        shape,
        data,
        origin_bohr: [0.0, 0.0, 0.0],
        step_bohr,
        numbers: solid.numbers.clone(),
        positions_bohr,
        charges: solid.charges.clone(),
        integral,
        norm,
        n_electrons,
    })
}

impl<R: MolecularReal> Solid<R> {
    /// The density per spin channel (electrons per cubic Bohr; the spin-summed density for one
    /// restricted channel) at `points`.
    pub fn density_at(
        &self,
        basis: &Basis,
        state: &State<R>,
        points: &[[f64; 3]],
    ) -> Result<Vec<Vec<f64>>> {
        // The orbitals are those of the irreducible k-points: the density of the whole mesh is
        // the average over the operations of the density at the images of the point.
        let Some(sym) = self
            .sym
            .as_ref()
            .filter(|_| self.kpoints.len() < self.full_kpoints.len())
        else {
            return self.density_of_orbitals_at(basis, state, points);
        };
        let images: Vec<[f64; 3]> = points
            .iter()
            .flat_map(|p| {
                sym.rotations.iter().zip(&sym.translations).map(|(s, t)| {
                    std::array::from_fn(|i| (0..3).map(|j| s[i][j] * p[j]).sum::<f64>() + t[i])
                })
            })
            .collect();
        let rows = self.density_of_orbitals_at(basis, state, &images)?;
        let inverse = 1. / sym.len() as f64;
        Ok(rows
            .iter()
            .map(|channel| {
                channel
                    .chunks(sym.len())
                    .map(|c| c.iter().sum::<f64>() * inverse)
                    .collect()
            })
            .collect())
    }

    fn density_of_orbitals_at(
        &self,
        basis: &Basis,
        state: &State<R>,
        points: &[[f64; 3]],
    ) -> Result<Vec<Vec<f64>>> {
        let m = self.m();
        let nk = self.kpoints.len();
        // The density matrix of each block: `sum_n f_n w_k c_n c_n^dagger`.
        let densities: Vec<DMatrix<Complex<R>>> = (0..state.channels * nk)
            .map(|b| {
                let (c, f) = (&state.coefficients[b], &state.occupations[b]);
                let weight = R::constant(self.kpoints[b % nk].weight);
                DMatrix::from_fn(m, m, |a, d| {
                    let mut s = Complex::new(R::ZERO, R::ZERO);
                    for n in 0..m {
                        s += c[(a, n)] * c[(d, n)].conj() * (weight * f[n]);
                    }
                    s
                })
            })
            .collect();
        let radius: Vec<f64> = basis
            .orbitals
            .iter()
            .map(|o| match &o.radial {
                mandacaru_basis::Radial::Numerical(t) => t.radius(),
                _ => f64::INFINITY,
            })
            .collect();
        let mut by_atom: Vec<Vec<usize>> = vec![vec![]; self.grid.rules.len()];
        for (o, orbital) in basis.orbitals.iter().enumerate() {
            by_atom[orbital.atom].push(o);
        }
        let largest: Vec<f64> = by_atom
            .iter()
            .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0., f64::max))
            .collect();
        let rows: Vec<Vec<f64>> = points
            .par_iter()
            .map(|p| {
                // chi[k][a] = sum_T e^{i k.T} phi_a(p - T)
                let mut chi = vec![vec![Complex::new(R::ZERO, R::ZERO); m]; nk];
                let mut memo = RadialMemo::<R>::default();
                for (at, orbs) in by_atom.iter().enumerate() {
                    let c = &self.grid.rules[at].center;
                    let delta: [f64; 3] = std::array::from_fn(|i| p[i] - c[i]);
                    for t in self.grid.cell.translations_around(delta, largest[at]) {
                        let q: [f64; 3] = std::array::from_fn(|i| p[i] - t.vector[i]);
                        for &o in orbs {
                            let orbital = &basis.orbitals[o];
                            let d: f64 = (0..3).map(|i| (q[i] - orbital.center[i]).powi(2)).sum();
                            if d > radius[o] * radius[o] {
                                continue;
                            }
                            let v = orbital.evaluate_from_in(q, &mut memo);
                            for (k, point) in self.kpoints.iter().enumerate() {
                                let angle = 2.
                                    * PI
                                    * (0..3)
                                        .map(|i| point.fraction[i] * t.n[i] as f64)
                                        .sum::<f64>();
                                chi[k][o] += Complex::new(
                                    R::constant(angle.cos()) * v,
                                    R::constant(angle.sin()) * v,
                                );
                            }
                        }
                    }
                }
                (0..state.channels)
                    .map(|ch| {
                        (0..nk)
                            .map(|k| {
                                let x = &chi[k];
                                let d = &densities[ch * nk + k];
                                let mut s = R::ZERO;
                                for a in 0..m {
                                    for b in 0..m {
                                        s += (x[a].conj() * d[(a, b)] * x[b]).re;
                                    }
                                }
                                s
                            })
                            .sum::<R>()
                            .report()
                    })
                    .collect()
            })
            .collect();
        Ok((0..state.channels)
            .map(|ch| rows.iter().map(|r| r[ch]).collect())
            .collect())
    }

    /// Total electron density of a spinor state at `points` (electrons per cubic Bohr).
    pub fn spinor_density_at(
        &self,
        basis: &Basis,
        state: &SpinorState<R>,
        points: &[[f64; 3]],
    ) -> Result<Vec<f64>> {
        let Some(sym) = self
            .sym
            .as_ref()
            .filter(|_| self.kpoints.len() < self.full_kpoints.len())
        else {
            return self.spinor_density_of_orbitals_at(basis, state, points);
        };
        let images: Vec<[f64; 3]> = points
            .iter()
            .flat_map(|p| {
                sym.rotations.iter().zip(&sym.translations).map(|(s, t)| {
                    std::array::from_fn(|i| (0..3).map(|j| s[i][j] * p[j]).sum::<f64>() + t[i])
                })
            })
            .collect();
        let vals = self.spinor_density_of_orbitals_at(basis, state, &images)?;
        let inverse = 1. / sym.len() as f64;
        Ok(vals
            .chunks(sym.len())
            .map(|c| c.iter().sum::<f64>() * inverse)
            .collect())
    }

    fn spinor_density_of_orbitals_at(
        &self,
        basis: &Basis,
        state: &SpinorState<R>,
        points: &[[f64; 3]],
    ) -> Result<Vec<f64>> {
        let m = self.m();
        let nk = self.kpoints.len();
        let densities: Vec<DMatrix<Complex<R>>> = (0..nk)
            .map(|k| {
                let (c, f) = (&state.coefficients[k], &state.occupations[k]);
                let weight = R::constant(self.kpoints[k].weight);
                DMatrix::from_fn(m, m, |a, d| {
                    let mut s = Complex::new(R::ZERO, R::ZERO);
                    for n in 0..(2 * m) {
                        let scale = weight * f[n];
                        let up = c[(a, n)] * c[(d, n)].conj();
                        let dn = c[(m + a, n)] * c[(m + d, n)].conj();
                        s += (up + dn) * scale;
                    }
                    s
                })
            })
            .collect();
        let radius: Vec<f64> = basis
            .orbitals
            .iter()
            .map(|o| match &o.radial {
                mandacaru_basis::Radial::Numerical(t) => t.radius(),
                _ => f64::INFINITY,
            })
            .collect();
        let mut by_atom: Vec<Vec<usize>> = vec![vec![]; self.grid.rules.len()];
        for (o, orbital) in basis.orbitals.iter().enumerate() {
            by_atom[orbital.atom].push(o);
        }
        let largest: Vec<f64> = by_atom
            .iter()
            .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0., f64::max))
            .collect();
        Ok(points
            .par_iter()
            .map(|p| {
                let mut chi = vec![vec![Complex::new(R::ZERO, R::ZERO); m]; nk];
                let mut memo = RadialMemo::<R>::default();
                for (at, orbs) in by_atom.iter().enumerate() {
                    let c = &self.grid.rules[at].center;
                    let delta: [f64; 3] = std::array::from_fn(|i| p[i] - c[i]);
                    for t in self.grid.cell.translations_around(delta, largest[at]) {
                        let q: [f64; 3] = std::array::from_fn(|i| p[i] - t.vector[i]);
                        for &o in orbs {
                            let orbital = &basis.orbitals[o];
                            let d: f64 = (0..3).map(|i| (q[i] - orbital.center[i]).powi(2)).sum();
                            if d > radius[o] * radius[o] {
                                continue;
                            }
                            let v = orbital.evaluate_from_in(q, &mut memo);
                            for (k, point) in self.kpoints.iter().enumerate() {
                                let angle = 2.
                                    * PI
                                    * (0..3)
                                        .map(|i| point.fraction[i] * t.n[i] as f64)
                                        .sum::<f64>();
                                chi[k][o] += Complex::new(
                                    R::constant(angle.cos()) * v,
                                    R::constant(angle.sin()) * v,
                                );
                            }
                        }
                    }
                }
                (0..nk)
                    .map(|k| {
                        let x = &chi[k];
                        let d = &densities[k];
                        let mut s = R::ZERO;
                        for a in 0..m {
                            for b in 0..m {
                                s += (x[a].conj() * d[(a, b)] * x[b]).re;
                            }
                        }
                        s
                    })
                    .sum::<R>()
                    .report()
            })
            .collect())
    }
}
