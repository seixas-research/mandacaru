//! What the finite-size corrections of a variational state read of a converged Gamma supercell:
//! the orbitals of the quantum model on the atom-centered quadrature, their two-body integrals,
//! the lattices and the isolated-hole constant `v_M`.
use super::super::{bloch::BlochTable, truncation::FiniteCell};
use super::density_quadrature::DensityQuadrature;
use super::{Matrix, Solid, State};
use crate::atom_centered::{angular::Sphere, grid::Level};
use crate::{real::MolecularReal, transform::Model};
use mandacaru_basis::Basis;
use mandacaru_math::{product, Buffer, Context, Result};
use num_complex::Complex;
use std::f64::consts::PI;

/// The frame of the cell as given: `e1` along the first vector, `e2` in the plane of the first
/// two, `e3` normal to it (rows; the identity for the usual orientation of a cell).
fn frame(given: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let unit = |a: [f64; 3]| {
        let norm = dot(a, a).sqrt();
        a.map(|x| x / norm)
    };
    let e1 = unit(given[0]);
    let along = dot(given[1], e1);
    let e2 = unit(std::array::from_fn(|k| given[1][k] - along * e1[k]));
    let e3 = [
        e1[1] * e2[2] - e1[2] * e2[1],
        e1[2] * e2[0] - e1[0] * e2[2],
        e1[0] * e2[1] - e1[1] * e2[0],
    ];
    [e1, e2, e3]
}

/// The finite-size view of a supercell, in the orbitals of its quantum model (before any active
/// space).
pub struct FiniteSizeData<R: MolecularReal> {
    /// The cell of the periodic Coulomb operator and the cell as given, in `R`.
    pub cell: FiniteCell<R>,
    /// Grid points (Bohr) and quadrature weights (Bohr^3).
    pub points: Buffer<[R; 3]>,
    pub weights: Buffer<R>,
    /// The `m` orbitals, `(m, points)` row-major.
    pub orbitals: Buffer<Complex<R>>,
    pub m: usize,
    /// `<pq|rs>` of the periodic operator, `m^4` row-major (real orbitals at Gamma).
    pub two: Buffer<R>,
    /// The Madelung constant `v_M` of the supercell, Hartree.
    pub madelung: R,
    /// The quadrature of a functional of the density with jumps (KZK), which depends on the
    /// density.
    pub density: DensityQuadrature<R>,
    /// The spinors of a spin-orbit model over these (then Loewdin, spatial) orbitals, spin
    /// blocked (`2m x N`): `None` for a model of spatial orbitals.
    pub spinors: Option<Matrix<R>>,
}

impl<R: MolecularReal> FiniteSizeData<R> {
    /// The spin-summed density matrices (`m^2`, `m^4`) over these orbitals of a state of the
    /// spin-orbit `model`, from its density matrices `one` (`n^2`) and `two` (`n^4`) over the
    /// model's active spinors: the frozen Kramers pairs folded in, the active spinors turned into
    /// the orbitals and the spin traced out.
    pub fn spinor_rdms(
        &self,
        model: &Model<R>,
        one: &[Complex<R>],
        two: &[Complex<R>],
    ) -> Result<(Vec<R>, Vec<R>)>
    where
        R: mandacaru_periodic::finite_size::FiniteReal,
    {
        let spinors = self
            .spinors
            .as_ref()
            .ok_or_else(|| crate::invalid("the finite-size view is not of a spin-orbit model"))?;
        let (dim, n) = (spinors.nrows(), spinors.ncols());
        let (full_one, full_two) =
            crate::variational_gradient::embed_active_state(model, n, one, two)?;
        // The transformation takes square coefficients: the spinors a linearly dependent basis
        // does not hold are zero columns of zero occupation.
        let zero = Complex::new(R::ZERO, R::ZERO);
        let v: Vec<Complex<R>> = (0..dim * dim)
            .map(|k| {
                if k % dim < n {
                    spinors[(k / dim, k % dim)]
                } else {
                    zero
                }
            })
            .collect();
        let mut gamma = vec![zero; dim * dim];
        let mut gamma2 = vec![zero; dim.pow(4)];
        for p in 0..n {
            for q in 0..n {
                gamma[p * dim + q] = full_one[p * n + q];
                for r in 0..n {
                    for s in 0..n {
                        gamma2[((p * dim + q) * dim + r) * dim + s] =
                            full_two[((p * n + q) * n + r) * n + s];
                    }
                }
            }
        }
        let (d, g) = mandacaru_periodic::finite_size::two_body::spinor_spatial_rdms(
            &gamma,
            Some(&gamma2),
            &v,
            self.m,
        )?;
        Ok((
            d,
            g.ok_or_else(|| crate::invalid("the two-body density matrix is missing"))?,
        ))
    }

    /// The periodic kernel `v(G)` per unit volume, `G != 0`: `4 pi m(G) / (G^2 volume)` with the
    /// truncation factor `m` of a chain or a layer (one for a bulk crystal).
    pub fn periodic_kernel(&self, g: [R; 3]) -> R {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        R::constant(4. * PI) * self.cell.kernel_factor(g, g2) / (g2 * self.cell.lattice.volume)
    }
}

impl<R: MolecularReal> Solid<R> {
    /// The finite-size view of `state` (the Gamma solution `model` was built from) of the atoms
    /// at `positions` with the functions of `basis`.
    pub(crate) fn finite_size_data(
        &self,
        ctx: &Context,
        state: &State<R>,
        model: &Model<R>,
        (positions, basis): (&[[f64; 3]], &Basis),
    ) -> Result<FiniteSizeData<R>> {
        let c = self.model_orbitals(state)?;
        let m = c.ncols();
        let dense = model.dense_two(ctx, "the finite-size corrections")?;
        let mut two = ctx.allocate::<R>(product(&[m, m, m, m])?)?;
        for (out, value) in two.as_mut_slice().iter_mut().zip(dense.iter()) {
            *out = value.re;
        }
        self.finite_size_view(ctx, c, two, None, (positions, basis))
    }

    /// The finite-size view over the orbitals `c` with their integrals `two` (`<pq|rs>`, `m^4`).
    pub(super) fn finite_size_view(
        &self,
        ctx: &Context,
        c: Matrix<R>,
        two: Buffer<R>,
        spinors: Option<Matrix<R>>,
        (positions, basis): (&[[f64; 3]], &Basis),
    ) -> Result<FiniteSizeData<R>> {
        let reach = basis
            .orbitals
            .iter()
            .map(super::super::bloch::orbital_radius)
            .fold(0., f64::max);
        let cell = FiniteCell::<R>::new(&self.grid.cell, positions, reach)?;
        let (m, n) = (c.ncols(), self.grid.len());
        let (pr, pi) = self.bloch_k(0).value.bands(&c);
        let mut points = ctx.allocate::<[R; 3]>(n)?;
        for (out, point) in points.as_mut_slice().iter_mut().zip(&self.grid.points) {
            *out = point.map(R::constant);
        }
        let mut weights = ctx.allocate::<R>(n)?;
        weights.as_mut_slice().copy_from_slice(&self.weight);
        let mut orbitals = ctx.allocate::<Complex<R>>(product(&[m, n])?)?;
        for (p, row) in orbitals.as_mut_slice().chunks_mut(n).enumerate() {
            for (g, value) in row.iter_mut().enumerate() {
                *value = Complex::new(pr[(g, p)], pi[(g, p)]);
            }
        }
        let madelung = super::super::exchange::madelung_in(&cell, super::super::ewald::GCUT);
        let density = self.density_quadrature(c, basis)?;
        Ok(FiniteSizeData {
            cell,
            points,
            weights,
            orbitals,
            m,
            two,
            madelung,
            density,
            spinors,
        })
    }

    /// The quadrature of the densities of the orbitals `c`, its angular rule turned into the
    /// frame of the cell.
    fn density_quadrature(
        &self,
        c: nalgebra::DMatrix<Complex<R>>,
        basis: &Basis,
    ) -> Result<DensityQuadrature<R>> {
        let level = basis
            .atomic_grid
            .ok_or_else(|| crate::invalid("the periodic engine takes the NAO-AE basis"))?;
        let levels = self
            .numbers
            .iter()
            .map(|&z| Level::preset(level, z))
            .collect::<Result<Vec<_>>>()?;
        let degree = levels.iter().map(|l| l.degree).max().unwrap_or(0);
        let mut sphere = Sphere::new(degree)?;
        let frame = frame(self.grid.cell.given_vectors());
        for d in &mut sphere.direction {
            *d = std::array::from_fn(|k| {
                d[0] * frame[0][k] + d[1] * frame[1][k] + d[2] * frame[2][k]
            });
        }
        Ok(DensityQuadrature {
            table: BlochTable::new(&self.bloch.orbitals, &self.grid, &self.kpoints),
            coefficients: c,
            cell: self.grid.cell.clone(),
            images: self.grid.images.clone(),
            levels,
            sphere,
        })
    }
}
