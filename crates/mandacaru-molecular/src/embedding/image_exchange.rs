//! The second-order image error of the exact exchange in a periodic supercell, and the operator
//! that restores it.
//!
//! The periodic Coulomb kernel without its `G = 0` term expands about the origin as
//! `v_per(r) = 1/r + v_M + c_ab r_a r_b + ...` ([`crate::periodic::exchange_quadrupole`]). The
//! exchange of the electrons of A in a Gamma supercell is `-1/2 sum_s int int |g_s(1, 2)|^2
//! v_per(r_12)`, so against the isotropic kernel of an isolated system it lacks, for orthonormal
//! orbitals, `1/2 v_M N_A` (the monopole, [`super::hamiltonian::HamiltonianReport::madelung`]) and
//! `c_ab sum_s Tr[g_s r_a (1 - g_s) r_b]` (the quadrupole: the electron-localization tensor of A,
//! gauge invariant, hole form: the exchange hole lies outside the occupied space of the spin).
//! Left out, the wavefunction energy of one cell of a chain keeps a term that falls only as the
//! inverse of the number of cells.
//!
//! The hole form is `c_ab Cov(D_a, D_b)` of the dipole `D = sum_i r_i` of A's electrons, with
//! the intermediate states of the full space. Its operator in the model space of the frozen and
//! active orbitals (`M_ab = <p| r_a r_b |q>` carries the full space of the intermediate states):
//!
//! `H_c = c_ab [ sum_pq M_ab,pq a+p aq + sum_(i != j) D_a(i) D_b(j) - d_a D_b - d_b D_a + d_a d_b ]`
//!
//! with `d` the dipole of the reference determinant. For a determinant it is the hole form
//! exactly; for a correlated state it is the second-order dipole fluctuation, and the term
//! `c_ab (<D_a> - d_a)(<D_b> - d_b)` (the periodic dipole-dipole energy of a shift of A's charge)
//! is the one thing the operator adds that the determinant does not have, second order in the
//! shift. The Hartree-like quadrupole of the pair operator is not restored: the supercell's
//! electrostatics are the crystal's own, as for the monopole.
//!
//! The position matrices wrap each grid point to its minimum image about the center of A, and on
//! a PAW-LCAO supercell add the augmentation of the one-center pair densities: the charge at the
//! atom (the overlap correction `Delta S^A`) and the dipole of the compensation charges, from the
//! crystal of the supercell (`periodic::paw_fock`); the intra-sphere second moment of the
//! partial waves is not in these moments (its weight is the augmentation charge times the
//! squared radius of the sphere, tens of micro-Hartree for hydrogen).
use crate::real::MolecularReal;
use crate::{invalid, MolecularIntegrals};
use mandacaru_math::{product, storage::SampleBlocks, Result};
use nalgebra::{DMatrix, Matrix3, Vector3};

/// The position moments of the orthonormal frame about a center, minimum image on the periodic
/// cell, and the cell's quadrupole coefficients.
pub struct ImageMoments<R: MolecularReal> {
    /// `<p| (r - O)_a |q>`.
    pub dipole: [DMatrix<R>; 3],
    /// `<p| (r - O)_a (r - O)_b |q>`, `second[a][b] == second[b][a]`.
    pub second: [[DMatrix<R>; 3]; 3],
    /// `c_ab`, Hartree per Bohr squared.
    pub quadrupole: [[f64; 3]; 3],
}

/// The grid part of the moments over the orthonormal frame, with the grid overlap `G` of the
/// orthonormal functions (what the augmentation completes to the identity).
pub(crate) struct GridMoments<R: MolecularReal> {
    pub dipole: [DMatrix<R>; 3],
    pub second: [[DMatrix<R>; 3]; 3],
    pub overlap: DMatrix<R>,
}

/// The displacement of `point` from `center` to the nearest image on the lattice `cell` (rows
/// are the lattice vectors).
pub(crate) fn minimum_image(cell: &[[f64; 3]; 3], point: [f64; 3], center: [f64; 3]) -> [f64; 3] {
    let a = Matrix3::from_fn(|i, j| cell[i][j]);
    let delta = Vector3::new(
        point[0] - center[0],
        point[1] - center[1],
        point[2] - center[2],
    );
    // delta = f^T A  =>  f = A^-T delta
    let Some(inverse) = a.try_inverse() else {
        return [delta[0], delta[1], delta[2]];
    };
    let fractional = inverse.transpose() * delta;
    let folded = fractional.map(|f| f - f.round());
    let wrapped = a.transpose() * folded;
    [wrapped[0], wrapped[1], wrapped[2]]
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The grid part of the position moments about `center` (Bohr), minimum image on the cell.
    pub(crate) fn grid_moments(&self, center: [f64; 3]) -> Result<GridMoments<R>> {
        let ctx = &self.context;
        let m = self.m();
        let n = self.grid.index.points();
        let dv = R::constant(self.grid.index.dv());
        let cell = self.geometry.cell();
        let _work = ctx.reserve(product(&[m, m, 8, 12])?)?;
        let mut blocks = SampleBlocks::<R>::new_in(ctx, &self.orthonormal_samples, m, n)?;
        let stride = blocks.stride();
        let zero = || DMatrix::<R>::zeros(m, m);
        let mut dipole = [zero(), zero(), zero()];
        let mut second: [[DMatrix<R>; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| zero()));
        let mut overlap = zero();
        for start in (0..n).step_by(stride) {
            let count = blocks.load(start)?;
            let samples = nalgebra::DMatrixView::from_slice_with_strides_generic(
                blocks.values(),
                nalgebra::Dyn(count),
                nalgebra::Dyn(m),
                nalgebra::Const::<1>,
                nalgebra::Dyn(stride),
            );
            let offsets: Vec<[f64; 3]> = (0..count)
                .map(|i| minimum_image(cell, self.grid.point(start + i), center))
                .collect();
            overlap += samples.transpose() * samples;
            for a in 0..3 {
                let weighted = DMatrix::from_fn(count, m, |i, p| {
                    samples[(i, p)] * R::constant(offsets[i][a])
                });
                dipole[a] += samples.transpose() * weighted;
                for b in a..3 {
                    let weighted = DMatrix::from_fn(count, m, |i, p| {
                        samples[(i, p)] * R::constant(offsets[i][a] * offsets[i][b])
                    });
                    second[a][b] += samples.transpose() * weighted;
                }
            }
        }
        let symmetric = |x: &DMatrix<R>| (x + x.transpose()) * (R::constant(0.5) * dv);
        let dipole = dipole.map(|x| symmetric(&x));
        let mut full: [[DMatrix<R>; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| zero()));
        for a in 0..3 {
            for b in a..3 {
                let x = symmetric(&second[a][b]);
                full[b][a] = x.clone();
                full[a][b] = x;
            }
        }
        Ok(GridMoments {
            dipole,
            second: full,
            overlap: symmetric(&overlap),
        })
    }

    /// The position moments of the orthonormal frame about `center` and the periodic kernel's
    /// quadrupole coefficients: `None` for a molecule, where the isolated kernel has no image
    /// error. The PAW-LCAO supercell adds the augmentation of its pair densities through the
    /// crystal of the supercell ([`MolecularReal::supercell_augmentation`]).
    pub fn image_moments(
        &self,
        functional: &str,
        center: [f64; 3],
    ) -> Result<Option<ImageMoments<R>>> {
        use crate::periodic::paw::HamiltonianKind;
        let kind = self.kind();
        if !matches!(
            kind,
            HamiltonianKind::AllElectronSupercell | HamiltonianKind::PawSupercell
        ) {
            return Ok(None);
        }
        let quadrupole = crate::periodic::exchange_quadrupole(self.geometry.cell())?;
        let mut grid = self.grid_moments(center)?;
        if kind == HamiltonianKind::PawSupercell {
            let (dipole, second) =
                R::supercell_augmentation(self, functional, center, &grid.overlap)?;
            for a in 0..3 {
                grid.dipole[a] += &dipole[a];
                for b in 0..3 {
                    grid.second[a][b] += &second[a][b];
                }
            }
        }
        if grid
            .dipole
            .iter()
            .any(|d| d.iter().any(|v| !v.is_finite_value()))
        {
            return Err(invalid(
                "the position moments of the supercell are not finite",
            ));
        }
        Ok(Some(ImageMoments {
            dipole: grid.dipole,
            second: grid.second,
            quadrupole,
        }))
    }
}
