//! The Born-von Karman supercell Hamiltonian of a crystal on the hydrogen-like basis (the Bloch methods).
//!
//! A Gamma-centered `n1 x n2 x n3` Monkhorst-Pack mesh of a primitive cell is the Gamma point of
//! the `n1 x n2 x n3` supercell. The correlated solvers act on that supercell, so its
//! Hamiltonian has to be a crystal's, not a cluster's. Four terms change from the molecular one:
//!
//! - **Coulomb kernel.** The grid is the supercell, one period exactly, and the electron-electron
//!   kernel is `4 pi / G^2` with `G = 0` dropped (`Poisson::periodic`).
//! - **External potential and ion-ion energy.** The potential of the ion lattice is the grid's
//!   own Fourier series, `-4 pi / (Omega G^2)` times the structure factor with `G = 0` dropped
//!   (the zero-mean Ewald potential truncated at the grid, with no real-space sum and no
//!   softening); the ion-ion energy is the jellium-convention Ewald energy (`periodic::ewald`).
//!   Each of the three electrostatic terms drops its own `G = 0` against a uniform background;
//!   for a neutral cell the backgrounds cancel, and for a charged cell the dropped `G = 0`
//!   provides the uniform neutralizing background (`MolecularIntegrals::nuclear_for` adjusts the
//!   Madelung term to `1/2 N_e v_M`).
//! - **Madelung term.** Dropping `G = 0` also removes every point electron's interaction with its
//!   own periodic images and the background, which nothing cancels: `1/2 N_e v_M`, with `v_M`
//!   twice the Ewald energy of one unit charge in the supercell. It is a constant in a fixed
//!   particle-number sector and is carried in `MolecularIntegrals::nuclear`.
//! - **Basis.** Every orbital is replaced by its Fourier series over the supercell, truncated at
//!   `|G| < pi / (2 max h_i)` (`sample_images`): the series sums every periodic image, and the
//!   truncation keeps every product of two orbitals inside the grid's frequency box. The
//!   matrix elements are then exact grid quadratures of band-limited functions, and a rigid
//!   translation of the crystal by any vector, not only by whole grid steps, changes nothing but
//!   phases: the energy no longer depends on where the atoms sit on the grid.
//!
//! The grid holds `n_i` times a whole number of nodes per primitive vector, so a primitive
//! translation is a whole number of grid steps and the Hamiltonian keeps the translation
//! symmetry Bloch's theorem rests on. The kinetic operator is the spectral one, periodic on the
//! grid. The kernel is periodic along all three axes: a chain or a slab is a crystal of chains
//! or slabs separated by the cell's vacuum, whose neutral images interact through multipoles only;
//! a slab with a dipole would need a two-dimensional truncated kernel, which this module does not
//! build.
//!
//! The same module unfolds supercell matrices back onto the primitive cell: the Bloch creation
//! operators `c+_{k nu} = N^{-1/2} sum_R exp(2 pi i k.R) c+_{R nu}` the spectral function needs,
//! and the mean-field band structure at any `k` (exact at the mesh points, a Fourier
//! interpolation between them).
pub(crate) mod momentum;
pub mod paw;
pub(crate) mod paw_fock;
pub mod symmetry;

use super::integrals::{MolecularIntegrals, PeriodicElectrostatics};
use super::invalid;
use super::real::MolecularReal;
use mandacaru_basis::{Basis, Orbital};
use mandacaru_math::linalg::eigen;
use mandacaru_math::storage::RealSamples;
use mandacaru_math::SpatialGrid;
use mandacaru_math::C64;
use mandacaru_math::{product, Context, Geometry, LengthUnit, Result};
use mandacaru_models::spin::SpinRep;
use mandacaru_periodic::ewald::Ewald;
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;
use std::f64::consts::PI;
use std::sync::Arc;

/// Home orbital indices and minimum-image displacement vectors per orbital pair.
type PairImages = (Vec<usize>, Vec<Vec<[f64; 3]>>);

/// The radial quadrature of an orbital's Fourier transform stops where `|R(r)|` stays below this.
pub const RADIAL_TOLERANCE: f64 = 1e-12;
/// Accuracy of the Ewald sums (absolute, per unit charge squared).
pub const EWALD_ACCURACY: f64 = 1e-12;
/// Radial scan step and limit (Bohr) for an orbital's support, and the quadrature step.
const RADIUS_STEP: f64 = 0.05;
const RADIUS_LIMIT: f64 = 150.;
const QUADRATURE_STEP: f64 = 0.004;
/// Knots of the tabulated radial transform `F_l(k)` on `[0, k_c]`.
const TRANSFORM_KNOTS: usize = 1025;

/// The supercell of a Gamma-centered mesh and the map from its atoms to the primitive cell.
#[derive(Clone, Debug)]
pub struct Supercell {
    /// The mesh `(n1, n2, n3)`, also the repetition of the primitive cell.
    pub mesh: [usize; 3],
    pub primitive: Geometry,
    /// The primitive cell `(i, j, k)` of every supercell atom. Atoms are cell-major, the first
    /// index slowest, the primitive atoms in order inside each cell.
    pub cells: Vec<[usize; 3]>,
    /// The primitive atom of every supercell atom.
    pub atoms: Vec<usize>,
}
/// Where each supercell orbital sits: its primitive cell (flat index, first axis slowest) and
/// its primitive orbital.
#[derive(Clone, Debug)]
pub struct OrbitalCells {
    pub cell: Vec<usize>,
    pub orbital: Vec<usize>,
    pub n_primitive: usize,
}
/// A mean-field band structure unfolded onto the primitive cell.
pub struct UnfoldedBands<R = f64> {
    /// `(spins, nk, bands)` eigenvalues, Hartree, ascending per k.
    pub eigenvalues: Vec<R>,
    /// `(spins, nk, bands, n_primitive orbital)` Lowdin weights of each band on the primitive
    /// orbitals (a spinor band's summed over its two spin components); each band's weights sum
    /// to 1.
    pub weights: Vec<R>,
    pub spins: usize,
    /// Bands per k-point and spin channel: `n_primitive`, or `2 n_primitive` for the one channel
    /// of a spinor reference.
    pub bands: usize,
    pub n_primitive: usize,
}

fn lattice(cell: &[[f64; 3]; 3]) -> Matrix3<f64> {
    // Columns are the lattice vectors.
    Matrix3::from_fn(|row, axis| cell[axis][row])
}

impl Supercell {
    /// The `mesh` supercell of `primitive` and its geometry (Bohr).
    pub fn new(primitive: &Geometry, mesh: [usize; 3]) -> Result<(Self, Geometry)> {
        let pbc = primitive.pbc();
        if !pbc.iter().any(|&p| p) {
            return Err(invalid(
                "a Bloch calculation needs a periodic geometry: set pbc along at least one lattice vector",
            ));
        }
        for axis in 0..3 {
            if mesh[axis] == 0 {
                return Err(invalid("every mesh size must be a positive integer"));
            }
            if !pbc[axis] && mesh[axis] != 1 {
                return Err(invalid(format!(
                    "the mesh has {} k-points along lattice vector {}, which is not periodic: use 1 there",
                    mesh[axis], axis
                )));
            }
        }
        let a = lattice(primitive.cell());
        if !a.determinant().is_finite() || a.determinant().abs() <= 1e-10 {
            return Err(invalid(
                "the cell must have three nonzero, independent lattice vectors: the cell is also the vacuum box along the directions that are not periodic",
            ));
        }
        let cells_count = product(&mesh)?;
        let n_atoms = primitive.numbers().len();
        let mut numbers = Vec::with_capacity(cells_count * n_atoms);
        let mut positions = Vec::with_capacity(cells_count * n_atoms);
        let mut cells = Vec::with_capacity(cells_count * n_atoms);
        let mut atoms = Vec::with_capacity(cells_count * n_atoms);
        for i in 0..mesh[0] {
            for j in 0..mesh[1] {
                for k in 0..mesh[2] {
                    let shift = a * Vector3::new(i as f64, j as f64, k as f64);
                    for (atom, (&z, r)) in primitive
                        .numbers()
                        .iter()
                        .zip(primitive.positions())
                        .enumerate()
                    {
                        numbers.push(z);
                        positions.push([r[0] + shift[0], r[1] + shift[1], r[2] + shift[2]]);
                        cells.push([i, j, k]);
                        atoms.push(atom);
                    }
                }
            }
        }
        let p = primitive.cell();
        let cell: [[f64; 3]; 3] =
            std::array::from_fn(|axis| std::array::from_fn(|c| p[axis][c] * mesh[axis] as f64));
        let geometry = Geometry::new(numbers, positions, cell, pbc, LengthUnit::Bohr)?;
        Ok((
            Self {
                mesh,
                primitive: primitive.clone(),
                cells,
                atoms,
            },
            geometry,
        ))
    }
    pub fn n_cells(&self) -> usize {
        self.mesh.iter().product()
    }
    /// The flat index of primitive cell `(i, j, k)`, the first index slowest.
    pub fn cell_index(&self, cell: [usize; 3]) -> usize {
        (cell[0] * self.mesh[1] + cell[1]) * self.mesh[2] + cell[2]
    }
    /// The mesh points the supercell realizes, fractional coordinates of the primitive
    /// reciprocal lattice folded into `(-1/2, 1/2]`, in the order of the cell index.
    pub fn kpoints(&self) -> Vec<[f64; 3]> {
        let fold = |j: usize, n: usize| {
            let f = j as f64 / n as f64;
            if f > 0.5 + 1e-12 {
                f - 1.
            } else {
                f
            }
        };
        let mut out = Vec::with_capacity(self.n_cells());
        for i in 0..self.mesh[0] {
            for j in 0..self.mesh[1] {
                for k in 0..self.mesh[2] {
                    out.push([
                        fold(i, self.mesh[0]),
                        fold(j, self.mesh[1]),
                        fold(k, self.mesh[2]),
                    ]);
                }
            }
        }
        out
    }
    /// The commensurate periodic grid of the supercell `geometry`: `round(|a_i| / spacing)`
    /// nodes per primitive vector (at least one), times `n_i`, the origin at the lattice origin.
    pub fn grid(&self, geometry: &Geometry, spacing: f64) -> Result<SpatialGrid> {
        if !spacing.is_finite() || spacing <= 0. {
            return Err(invalid("grid spacing must be positive and finite"));
        }
        let primitive = self.primitive.cell();
        let mut shape = [0usize; 3];
        for axis in 0..3 {
            let length = primitive[axis].iter().map(|v| v * v).sum::<f64>().sqrt();
            let nodes = (length / spacing).round_ties_even().max(1.);
            if nodes > 1e6 {
                return Err(mandacaru_math::Error::Overflow);
            }
            shape[axis] = (nodes as usize)
                .checked_mul(self.mesh[axis])
                .ok_or(mandacaru_math::Error::Overflow)?;
        }
        let cell = geometry.cell();
        let mut step = [0.; 9];
        for axis in 0..3 {
            for row in 0..3 {
                step[row * 3 + axis] = cell[axis][row] / shape[axis] as f64;
            }
        }
        SpatialGrid::new(shape, [0.; 3], step, true)
    }
    /// The cell and primitive orbital of every supercell orbital, checked against the orbital
    /// centers and shapes rather than assumed from the build order.
    pub fn orbital_cells(&self, basis: &Basis) -> Result<OrbitalCells> {
        let n_atoms = self.primitive.numbers().len();
        if basis.orbitals.iter().any(|o| o.atom >= self.atoms.len()) {
            return Err(invalid("the basis does not belong to this supercell"));
        }
        // Orbitals of each supercell atom, in basis order.
        let mut by_atom: Vec<Vec<usize>> = vec![Vec::new(); self.atoms.len()];
        for (index, orbital) in basis.orbitals.iter().enumerate() {
            by_atom[orbital.atom].push(index);
        }
        // The primitive orbitals: those of the atoms of cell (0, 0, 0), primitive atom order.
        let mut offset = vec![0usize; n_atoms];
        let mut n_primitive = 0;
        for atom in 0..n_atoms {
            offset[atom] = n_primitive;
            n_primitive += by_atom[atom].len();
        }
        let a = lattice(self.primitive.cell());
        let mut cell = vec![0; basis.orbitals.len()];
        let mut orbital = vec![0; basis.orbitals.len()];
        for (atom, indices) in by_atom.iter().enumerate() {
            let primitive_atom = self.atoms[atom];
            let reference = &by_atom[primitive_atom];
            if indices.len() != reference.len() {
                return Err(invalid(
                    "every copy of a primitive atom must carry the same orbitals",
                ));
            }
            let c = self.cells[atom];
            let shift = a * Vector3::new(c[0] as f64, c[1] as f64, c[2] as f64);
            for (local, (&index, &source)) in indices.iter().zip(reference).enumerate() {
                let (o, s): (&Orbital, &Orbital) =
                    (&basis.orbitals[index], &basis.orbitals[source]);
                let moved = (0..3).all(|j| (o.center[j] - s.center[j] - shift[j]).abs() <= 1e-8);
                if o.l != s.l || o.m != s.m || !moved {
                    return Err(invalid(
                        "a supercell orbital is not a lattice translate of its primitive orbital",
                    ));
                }
                cell[index] = self.cell_index(c);
                orbital[index] = offset[primitive_atom] + local;
            }
        }
        Ok(OrbitalCells {
            cell,
            orbital,
            n_primitive,
        })
    }
    /// Bloch creation operators in a supercell orbital basis: for each `k`, the
    /// `(n_primitive, n)` matrix `w` with `c+_{k nu} = sum_p w[nu, p] a+_p`, where `a+_p`
    /// creates the column `p` of `orthonormal` (the supercell orbitals in the Lowdin basis,
    /// orthonormal columns) and `c+_{R nu}` the Lowdin orbital `nu` of cell `R`.
    pub fn bloch_operators<R: MolecularReal>(
        &self,
        cells: &OrbitalCells,
        orthonormal: &DMatrix<Complex<R>>,
        kpoints: &[[f64; 3]],
    ) -> Result<Vec<DMatrix<Complex<R>>>> {
        let m = cells.cell.len();
        if orthonormal.nrows() != m {
            return Err(invalid(
                "the orbital coefficients do not match the supercell basis",
            ));
        }
        let n = orthonormal.ncols();
        let norm = R::ONE / R::constant(self.n_cells() as f64).root();
        let translations = self.cell_translations();
        kpoints
            .iter()
            .map(|k| {
                mandacaru_math::finite(k, "k-point")?;
                let mut w = DMatrix::<Complex<R>>::zeros(cells.n_primitive, n);
                for mu in 0..m {
                    let t = translations[cells.cell[mu]];
                    // The angle is geometry (a lattice phase of the mesh), rounded once; the
                    // phase itself is formed in the scalar of the run.
                    let angle = R::constant(2. * PI * (k[0] * t[0] + k[1] * t[1] + k[2] * t[2]));
                    let phase = Complex::new(norm * angle.cos(), norm * angle.sin());
                    for p in 0..n {
                        // c+_mu = sum_p conj(C[mu, p]) a+_p for a unitary C.
                        w[(cells.orbital[mu], p)] += phase * orthonormal[(mu, p)].conj();
                    }
                }
                Ok(w)
            })
            .collect()
    }
    /// The integer translation of every primitive cell, in cell-index order.
    fn cell_translations(&self) -> Vec<[f64; 3]> {
        let mut out = Vec::with_capacity(self.n_cells());
        for i in 0..self.mesh[0] {
            for j in 0..self.mesh[1] {
                for k in 0..self.mesh[2] {
                    out.push([i as f64, j as f64, k as f64]);
                }
            }
        }
        out
    }
    /// Unfold supercell mean-field matrices onto the primitive cell and diagonalize at `kpoints`.
    ///
    /// `overlap` and `fock[s]` are `m x m` matrices of the supercell's (image-summed) atomic
    /// orbitals; `centers` their centers (Bohr). The matrix element of the pair
    /// `(0, nu), (R, nu')` is assigned to the image of `R` modulo the supercell that is closest
    /// to orbital `(0, nu)`, shared equally between equidistant images, and
    /// `H(k) = sum_R exp(2 pi i k.R) F_{(0,nu),(R,nu')}`. At a mesh point the phase of every
    /// supercell image is 1, so the result is the supercell spectrum exactly (the Born-von Karman
    /// identity); between mesh points it is a Fourier interpolation whose error falls with the
    /// supercell size as the matrix elements decay.
    pub fn unfold<R: MolecularReal>(
        &self,
        cells: &OrbitalCells,
        centers: &[[f64; 3]],
        overlap: &DMatrix<R>,
        fock: &[DMatrix<R>],
        kpoints: &[[f64; 3]],
    ) -> Result<UnfoldedBands<R>> {
        let m = cells.cell.len();
        let np = cells.n_primitive;
        if centers.len() != m
            || overlap.shape() != (m, m)
            || fock.is_empty()
            || fock.iter().any(|f| f.shape() != (m, m))
        {
            return Err(invalid("unfolding needs m x m overlap and Fock matrices"));
        }
        let (home, images) = self.pair_images(cells, centers)?;
        let spins = fock.len();
        let nk = kpoints.len();
        let mut eigenvalues = Vec::with_capacity(product(&[spins, nk, np])?);
        let mut weights = Vec::with_capacity(product(&[spins, nk, np, np])?);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let hermitian = |x: DMatrix<Complex<R>>| (&x + x.adjoint()) * half;
        let real = |v: R| Complex::new(v, R::ZERO);
        for f in fock {
            for k in kpoints {
                mandacaru_math::finite(k, "k-point")?;
                let s = hermitian(assemble(
                    &home,
                    &images,
                    cells,
                    |i, j| real(overlap[(i, j)]),
                    k,
                ));
                let h = hermitian(assemble(&home, &images, cells, |i, j| real(f[(i, j)]), k));
                let (bands, states) = orthonormal_bands(s, h)?;
                eigenvalues.extend_from_slice(&bands);
                for b in 0..np {
                    for nu in 0..np {
                        weights.push(states[(nu, b)].norm_sqr());
                    }
                }
            }
        }
        Ok(UnfoldedBands {
            eigenvalues,
            weights,
            spins,
            bands: np,
            n_primitive: np,
        })
    }

    /// [`Self::unfold`] of a spinor reference: `fock` is the `2m x 2m` (spin-major, complex
    /// Hermitian) atomic-orbital Fock matrix, each spin block unfolded the same way, `H(k)`
    /// assembled `2n x 2n` against `I2 x S(k)`; one channel of `2n` bands per k-point, each band's
    /// weight on a primitive orbital summed over its two spin components.
    pub fn unfold_spinor<R: MolecularReal>(
        &self,
        cells: &OrbitalCells,
        centers: &[[f64; 3]],
        overlap: &DMatrix<R>,
        fock: &DMatrix<Complex<R>>,
        kpoints: &[[f64; 3]],
    ) -> Result<UnfoldedBands<R>> {
        let m = cells.cell.len();
        let np = cells.n_primitive;
        if centers.len() != m || overlap.shape() != (m, m) || fock.shape() != (2 * m, 2 * m) {
            return Err(invalid(
                "unfolding a spinor reference needs an m x m overlap and a 2m x 2m Fock matrix",
            ));
        }
        let (home, images) = self.pair_images(cells, centers)?;
        let nk = kpoints.len();
        let mut eigenvalues = Vec::with_capacity(product(&[nk, 2 * np])?);
        let mut weights = Vec::with_capacity(product(&[nk, 2 * np, np])?);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        for k in kpoints {
            mandacaru_math::finite(k, "k-point")?;
            let block = assemble(
                &home,
                &images,
                cells,
                |i, j| Complex::new(overlap[(i, j)], R::ZERO),
                k,
            );
            let mut s = DMatrix::<Complex<R>>::zeros(2 * np, 2 * np);
            let mut h = DMatrix::<Complex<R>>::zeros(2 * np, 2 * np);
            for a in 0..2 {
                s.view_mut((a * np, a * np), (np, np)).copy_from(&block);
                for b in 0..2 {
                    let part = assemble(
                        &home,
                        &images,
                        cells,
                        |i, j| fock[(a * m + i, b * m + j)],
                        k,
                    );
                    h.view_mut((a * np, b * np), (np, np)).copy_from(&part);
                }
            }
            let hermitian = |x: DMatrix<Complex<R>>| (&x + x.adjoint()) * half;
            let (bands, states) = orthonormal_bands(hermitian(s), hermitian(h))?;
            eigenvalues.extend_from_slice(&bands);
            for b in 0..2 * np {
                for nu in 0..np {
                    weights.push(states[(nu, b)].norm_sqr() + states[(np + nu, b)].norm_sqr());
                }
            }
        }
        Ok(UnfoldedBands {
            eigenvalues,
            weights,
            spins: 1,
            bands: 2 * np,
            n_primitive: np,
        })
    }

    /// The orbital of cell 0 for each primitive orbital, and for each pair `(nu, mu)` the
    /// supercell images of `mu` closest to orbital `(0, nu)` as primitive translations
    /// ([`Self::unfold`]).
    fn pair_images(&self, cells: &OrbitalCells, centers: &[[f64; 3]]) -> Result<PairImages> {
        let m = cells.cell.len();
        let np = cells.n_primitive;
        // The orbitals of cell 0, by primitive orbital.
        let mut home = vec![usize::MAX; np];
        for mu in 0..m {
            if cells.cell[mu] == 0 {
                home[cells.orbital[mu]] = mu;
            }
        }
        if home.contains(&usize::MAX) {
            return Err(invalid("cell 0 lacks a primitive orbital"));
        }
        let translations = self.cell_translations();
        let super_lattice = lattice(&std::array::from_fn(|axis| {
            std::array::from_fn(|c| self.primitive.cell()[axis][c] * self.mesh[axis] as f64)
        }));
        // For each (nu, mu): the supercell images closest to orbital (0, nu), as integer
        // primitive translations of the pair.
        let mut images: Vec<Vec<[f64; 3]>> = Vec::with_capacity(np * m);
        for &origin in &home {
            for mu in 0..m {
                let d0 = Vector3::from(centers[mu]) - Vector3::from(centers[origin]);
                let mut best = f64::INFINITY;
                let mut chosen = Vec::new();
                for l0 in -2i32..=2 {
                    for l1 in -2i32..=2 {
                        for l2 in -2i32..=2 {
                            let l = [l0, l1, l2];
                            if (0..3)
                                .any(|a| self.mesh[a] == 1 && l[a] != 0 && !self.primitive.pbc()[a])
                            {
                                continue;
                            }
                            let d =
                                d0 + super_lattice * Vector3::new(l0 as f64, l1 as f64, l2 as f64);
                            let length = d.norm();
                            let t = translations[cells.cell[mu]];
                            let shift =
                                std::array::from_fn(|a| t[a] + (l[a] as f64) * self.mesh[a] as f64);
                            if length < best - 1e-6 {
                                best = length;
                                chosen.clear();
                                chosen.push(shift);
                            } else if (length - best).abs() <= 1e-6 {
                                chosen.push(shift);
                            }
                        }
                    }
                }
                images.push(chosen);
            }
        }
        Ok((home, images))
    }

    /// Minimum-image Wigner-Seitz supercell vectors `R` (fractional primitive coordinates) and
    /// their tie-breaking weights (summing to 1 per primitive cell translation).
    pub(crate) fn wigner_seitz_vectors(&self) -> Vec<([f64; 3], f64)> {
        let super_lattice = lattice(&std::array::from_fn(|axis| {
            std::array::from_fn(|c| self.primitive.cell()[axis][c] * self.mesh[axis] as f64)
        }));
        let prim_lattice = lattice(self.primitive.cell());
        let mut out = Vec::new();
        for t in self.cell_translations() {
            let d0 = prim_lattice * Vector3::new(t[0], t[1], t[2]);
            let mut best = f64::INFINITY;
            let mut chosen = Vec::new();
            for l0 in -2i32..=2 {
                for l1 in -2i32..=2 {
                    for l2 in -2i32..=2 {
                        let l = [l0, l1, l2];
                        if (0..3)
                            .any(|a| self.mesh[a] == 1 && l[a] != 0 && !self.primitive.pbc()[a])
                        {
                            continue;
                        }
                        let d = d0 + super_lattice * Vector3::new(l0 as f64, l1 as f64, l2 as f64);
                        let length = d.norm();
                        let shift =
                            std::array::from_fn(|a| t[a] + (l[a] as f64) * self.mesh[a] as f64);
                        if length < best - 1e-6 {
                            best = length;
                            chosen.clear();
                            chosen.push(shift);
                        } else if (length - best).abs() <= 1e-6 {
                            chosen.push(shift);
                        }
                    }
                }
            }
            let weight = 1.0 / (chosen.len() as f64);
            for shift in chosen {
                out.push((shift, weight));
            }
        }
        out
    }
}

/// `sum_R exp(2 pi i k.R) X_{(0,nu),(R,nu')}` of the supercell matrix `source(i, j)` over the
/// pair images of [`Supercell::pair_images`] (`n x n`, not symmetrized: a spinor's off-diagonal
/// spin blocks are Hermitized as a whole by the caller). A real entry takes the same arithmetic
/// as before the complex blocks existed.
fn assemble<R: MolecularReal>(
    home: &[usize],
    images: &[Vec<[f64; 3]>],
    cells: &OrbitalCells,
    source: impl Fn(usize, usize) -> Complex<R>,
    k: &[f64; 3],
) -> DMatrix<Complex<R>> {
    let (m, np) = (cells.cell.len(), cells.n_primitive);
    let mut out = DMatrix::<Complex<R>>::zeros(np, np);
    let zero = Complex::new(R::ZERO, R::ZERO);
    for (nu, &origin) in home.iter().enumerate() {
        for mu in 0..m {
            let value = source(origin, mu);
            if value == zero {
                continue;
            }
            let list = &images[nu * m + mu];
            let count = R::constant(list.len() as f64);
            for t in list {
                // The angle is geometry rounded once; the phase is formed in the run's scalar.
                let angle = R::constant(2. * PI * (k[0] * t[0] + k[1] * t[1] + k[2] * t[2]));
                let (cos, sin) = (angle.cos(), angle.sin());
                out[(nu, cells.orbital[mu])] += if value.im == R::ZERO {
                    let length = value.re / count;
                    Complex::new(length * cos, length * sin)
                } else {
                    value / count * Complex::new(cos, sin)
                };
            }
        }
    }
    out
}

/// The eigenvalues and eigenvectors of `h` in the Lowdin-orthonormalized frame of `s` (both
/// Hermitian); a singular `s` raises by name.
fn orthonormal_bands<R: MolecularReal>(
    s: DMatrix<Complex<R>>,
    h: DMatrix<Complex<R>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>)> {
    let n = s.nrows();
    let (values, vectors) = eigen(s)?;
    if values[0] <= R::OVERLAP_FLOOR {
        return Err(invalid(
            "the unfolded overlap is singular at this k-point: the basis is linearly dependent",
        ));
    }
    let inverse_root = &vectors
        * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            n,
            values
                .iter()
                .map(|v| Complex::new(R::ONE / v.root(), R::ZERO)),
        ))
        * vectors.adjoint();
    let orthonormal = &inverse_root * h * &inverse_root;
    let half = Complex::new(R::constant(0.5), R::ZERO);
    let (bands, states) = eigen((&orthonormal + orthonormal.adjoint()) * half)?;
    Ok((bands, states))
}

/// The largest radius at which the radial factor of `orbital` exceeds `RADIAL_TOLERANCE`.
fn support_radius(orbital: &Orbital) -> Result<f64> {
    let steps = (RADIUS_LIMIT / RADIUS_STEP) as usize;
    let mut radius = RADIUS_STEP;
    for step in 1..=steps {
        let r = step as f64 * RADIUS_STEP;
        if orbital.radial_value(r).abs() > RADIAL_TOLERANCE {
            radius = r + RADIUS_STEP;
        }
    }
    if radius >= RADIUS_LIMIT {
        return Err(invalid(format!(
            "an orbital still exceeds {RADIAL_TOLERANCE:e} at {RADIUS_LIMIT} Bohr from its center"
        )));
    }
    Ok(radius)
}

/// The band limit of a periodic grid: half the radius `pi / max(h_i)` of the sphere inscribed in
/// its frequency box, so that a product of two band-limited orbitals stays inside the box.
pub fn band_limit(grid: &SpatialGrid) -> f64 {
    PI / (2. * grid.spacings().into_iter().fold(0f64, f64::max))
}

/// The grid's reciprocal-lattice vectors: `(flat index, G)` for every node of the FFT grid.
fn wavevectors(grid: &SpatialGrid) -> Result<Vec<(usize, Vector3<f64>)>> {
    let shape = grid.index.shape();
    let cell = grid.step
        * Matrix3::from_diagonal(&Vector3::new(
            shape[0] as f64,
            shape[1] as f64,
            shape[2] as f64,
        ));
    let reciprocal = cell
        .try_inverse()
        .ok_or_else(|| invalid("the periodic cell is singular"))?
        .transpose()
        * (2. * PI);
    let mut out = Vec::with_capacity(grid.index.points());
    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for k in 0..shape[2] {
                let m = Vector3::new(
                    mandacaru_math::fft::frequency(i, shape[0]),
                    mandacaru_math::fft::frequency(j, shape[1]),
                    mandacaru_math::fft::frequency(k, shape[2]),
                );
                out.push(((i * shape[1] + j) * shape[2] + k, reciprocal * m));
            }
        }
    }
    Ok(out)
}

/// `sum_G c(G) exp(i G . r_n)` on the grid nodes `r_n = origin + step n` (real part), in the
/// scalar `R` of the coefficients.
fn synthesize<R: mandacaru_math::Real>(
    ctx: &Context,
    grid: &SpatialGrid,
    coefficients: &mut [Complex<R>],
    out: &mut [R],
) -> Result<()> {
    let n = R::constant(coefficients.len() as f64);
    mandacaru_math::fft::Fft3::<R>::new(ctx, grid.index.shape())?.transform(coefficients, true)?;
    for (value, c) in out.iter_mut().zip(coefficients.iter()) {
        *value = c.re * n;
    }
    Ok(())
}

/// The Fourier transform of a radial factor, `F_l(k) = int R(r) j_l(k r) r^2 dr`, tabulated on
/// `[0, k_c]` (Simpson in `r`, a cubic spline in `k`), formed in the scalar `R`: the radius, the
/// step and the cutoff are geometry rounded once, the orbital's radial factor, the Bessel
/// function, the weights and the sum are `R`'s (at `f64` the same operations as before).
fn radial_transform<R: mandacaru_math::Real>(
    ctx: &Context,
    orbital: &Orbital,
    cutoff: f64,
) -> Result<mandacaru_math::spline::Cubic<R>> {
    let radius = support_radius(orbital)?;
    let intervals = 2 * (radius / QUADRATURE_STEP / 2.).ceil() as usize;
    let dr = R::constant(radius / intervals as f64);
    let third = R::constant(3.);
    let weighted: Vec<R> = (0..=intervals)
        .map(|j| {
            let r = R::constant(j as f64) * dr;
            let simpson = if j == 0 || j == intervals {
                R::ONE
            } else if j % 2 == 1 {
                R::constant(4.)
            } else {
                R::constant(2.)
            };
            simpson * dr / third * orbital.radial_value_in(r) * r * r
        })
        .collect();
    let mut knots = ctx.allocate::<R>(TRANSFORM_KNOTS)?;
    let mut values = ctx.allocate::<R>(TRANSFORM_KNOTS)?;
    for i in 0..TRANSFORM_KNOTS {
        let k =
            R::constant(cutoff) * R::constant(i as f64) / R::constant((TRANSFORM_KNOTS - 1) as f64);
        knots.as_mut_slice()[i] = k;
        values.as_mut_slice()[i] = weighted
            .iter()
            .enumerate()
            .map(|(j, w)| {
                *w * mandacaru_math::special::spherical_bessel(
                    orbital.l as i32,
                    k * R::constant(j as f64) * dr,
                )
            })
            .fold(-R::ZERO, |sum, x| sum + x);
    }
    mandacaru_math::spline::Cubic::new(ctx, knots, values)
}

/// Band-limited, image-summed orbitals sampled on the periodic `grid` (float64).
///
/// Each orbital `R(r) Y_lm` is replaced by its Fourier series over the supercell truncated at
/// `|G| < k_c` (`band_limit`): `c(G) = 4 pi (-i)^l Y_lm(G^) F_l(|G|) exp(-i G . R) / Omega`.
/// The series sums every periodic image exactly, and sampling it is exact: a sub-grid shift of
/// an atom only changes the phases, so the matrix elements are invariant under any rigid
/// translation of the crystal, not only under whole grid steps. Point sampling of the
/// unfiltered orbital aliases its cusp and made the energy depend on where the atoms sat on the
/// grid (by up to 0.65 eV per cell on an H2 chain at grid_spacing 0.2 A). `primitive[a]` names
/// the primitive orbital of orbital `a`, whose copies share one radial transform.
pub fn sample_images<R: mandacaru_math::Real>(
    ctx: &Context,
    basis: &Basis,
    grid: &SpatialGrid,
    primitive: &[usize],
) -> Result<RealSamples> {
    if !grid.periodic {
        return Err(invalid("image sums need a periodic grid"));
    }
    if primitive.len() != basis.orbitals.len() {
        return Err(invalid("one primitive label per orbital"));
    }
    let g = grid.index.points();
    let m = basis.orbitals.len();
    let cutoff = band_limit(grid);
    let volume = grid.index.dv() * g as f64;
    let inside: Vec<(usize, Vector3<f64>)> = wavevectors(grid)?
        .into_iter()
        .filter(|(_, q)| q.norm() < cutoff)
        .collect();
    let origin = Vector3::from(grid.origin);
    let _memory = ctx.reserve(product(&[inside.len(), 16, 2])?)?;
    // The angular and radial factor of each primitive orbital on the inside wavevectors. The
    // geometry (wavevectors, directions, phase angles, the cell volume) is formed in float64
    // and rounded once into `R`; the radial transform, the products and the FFT are `R`'s.
    let mut shapes: Vec<Option<Vec<Complex<R>>>> =
        vec![None; primitive.iter().max().map_or(0, |p| p + 1)];
    let mut out = RealSamples::zeros(ctx, R::PRECISION, product(&[m, g])?)?;
    let mut coefficients = ctx.allocate::<Complex<R>>(g)?;
    let mut row = ctx.allocate::<R>(g)?;
    for (index, orbital) in basis.orbitals.iter().enumerate() {
        let slot = &mut shapes[primitive[index]];
        if slot.is_none() {
            let transform = radial_transform::<R>(ctx, orbital, cutoff)?;
            let phase = Complex::<R>::new(R::ZERO, -R::ONE).powu(orbital.l as u32)
                * R::constant(4. * PI / volume);
            *slot = Some(
                inside
                    .iter()
                    .map(|(_, q)| {
                        let k = q.norm();
                        let direction = if k > 0. {
                            [q[0] / k, q[1] / k, q[2] / k]
                        } else {
                            [0., 0., 1.]
                        }
                        .map(R::constant);
                        phase
                            * mandacaru_math::angular::normalized(orbital.l, orbital.m, direction)
                            * transform.value_slope(R::constant(k)).0
                    })
                    .collect(),
            );
        }
        let shape = slot
            .as_ref()
            .ok_or_else(|| invalid("missing cached reciprocal orbital shape"))?;
        let center = Vector3::from(orbital.center);
        coefficients
            .as_mut_slice()
            .fill(Complex::new(R::ZERO, R::ZERO));
        for ((at, q), value) in inside.iter().zip(shape) {
            let angle = R::constant(q.dot(&(origin - center)));
            coefficients.as_mut_slice()[*at] = *value * Complex::new(angle.cos(), angle.sin());
        }
        synthesize(ctx, grid, coefficients.as_mut_slice(), row.as_mut_slice())?;
        out.fill_row(index, g, row.as_slice())?;
    }
    Ok(out)
}

/// `v_M`: twice the jellium Ewald energy of one unit charge per cell.
pub fn madelung_constant(ctx: &Context, cell: &[[f64; 3]; 3]) -> Result<f64> {
    let flat: [f64; 9] = std::array::from_fn(|i| cell[i / 3][i % 3]);
    Ok(2.
        * Ewald::new(ctx, &[[0.; 3]], &[1.], flat, EWALD_ACCURACY, None)?
            .evaluate(ctx)?
            .energy)
}

/// `c_ab`: the second-order coefficient of the periodic Coulomb kernel of the cell, `v_per(r) =
/// 1/r + v_M + c_ab r_a r_b + ...` for the kernel without its `G = 0` term (`v_M` is
/// [`madelung_constant`]). The trace is `2 pi / Omega` (the Laplacian of the kernel away from the
/// lattice), the tensor is anisotropic in a chain or a slab cell. From the Ewald split of the
/// kernel at `eta`: the Hessian of `erfc(eta x) / x` summed over the lattice vectors `R != 0`,
/// the `-erf(eta r) / r` of the origin term (`2 eta^3 / (3 sqrt(pi))` on the diagonal), and the
/// reciprocal sum `-1/2 sum_{G != 0} (4 pi / Omega) e^(-G^2 / 4 eta^2) G_a G_b / G^2`. The trace
/// check raises when the sums are not converged.
pub fn exchange_quadrupole(cell: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let a = Matrix3::from_fn(|i, j| cell[i][j]);
    let volume = a.determinant().abs();
    if !(volume.is_finite() && volume > 0.) {
        return Err(invalid(
            "the cell of a periodic kernel needs a positive volume",
        ));
    }
    let eta = 2. / volume.cbrt();
    let reach = 6.5;
    let vectors: Vec<Vector3<f64>> = (0..3)
        .map(|i| Vector3::new(a[(i, 0)], a[(i, 1)], a[(i, 2)]))
        .collect();
    // Reciprocal vectors b_i with a_i . b_j = 2 pi delta_ij.
    let reciprocal: Vec<Vector3<f64>> = (0..3)
        .map(|i| {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            vectors[j].cross(&vectors[k])
                * (2. * PI / vectors[i].dot(&vectors[j].cross(&vectors[k])))
        })
        .collect();
    let mut c = Matrix3::<f64>::zeros();
    // Real space, R != 0: |n_i| <= R_max |b_i| / 2 pi.
    let r_max = reach / eta;
    let ranges: Vec<i64> = reciprocal
        .iter()
        .map(|b| (r_max * b.norm() / (2. * PI)).ceil() as i64 + 1)
        .collect();
    for n0 in -ranges[0]..=ranges[0] {
        for n1 in -ranges[1]..=ranges[1] {
            for n2 in -ranges[2]..=ranges[2] {
                if n0 == 0 && n1 == 0 && n2 == 0 {
                    continue;
                }
                let x = vectors[0] * n0 as f64 + vectors[1] * n1 as f64 + vectors[2] * n2 as f64;
                let r = x.norm();
                if r > r_max {
                    continue;
                }
                let erfc = libm::erfc(eta * r);
                let gauss = (2. * eta / PI.sqrt()) * (-(eta * r).powi(2)).exp();
                let first = -erfc / (r * r) - gauss / r;
                let second = 2. * erfc / r.powi(3) + gauss * (2. * eta * eta + 2. / (r * r));
                let unit = x / r;
                c += 0.5
                    * (unit * unit.transpose() * second
                        + (Matrix3::identity() - unit * unit.transpose()) * (first / r));
            }
        }
    }
    for i in 0..3 {
        c[(i, i)] += 2. * eta.powi(3) / (3. * PI.sqrt());
    }
    // Reciprocal space, G != 0.
    let g_max = 2. * eta * reach;
    let ranges: Vec<i64> = vectors
        .iter()
        .map(|v| (g_max * v.norm() / (2. * PI)).ceil() as i64 + 1)
        .collect();
    for n0 in -ranges[0]..=ranges[0] {
        for n1 in -ranges[1]..=ranges[1] {
            for n2 in -ranges[2]..=ranges[2] {
                if n0 == 0 && n1 == 0 && n2 == 0 {
                    continue;
                }
                let g = reciprocal[0] * n0 as f64
                    + reciprocal[1] * n1 as f64
                    + reciprocal[2] * n2 as f64;
                let g2 = g.norm_squared();
                if g2.sqrt() > g_max {
                    continue;
                }
                c -= 0.5 * (4. * PI / volume) * (-g2 / (4. * eta * eta)).exp() / g2
                    * (g * g.transpose());
            }
        }
    }
    let trace = c.trace();
    let exact = 2. * PI / volume;
    if (trace - exact).abs() > 1e-8 * exact {
        return Err(invalid(format!(
            "the second-order coefficient of the periodic kernel has trace {trace:e}, not 2 pi / Omega = {exact:e}: the Ewald sums did not converge"
        )));
    }
    Ok(std::array::from_fn(|i| {
        std::array::from_fn(|j| 0.5 * (c[(i, j)] + c[(j, i)]))
    }))
}

fn electrostatics(
    ctx: &Context,
    geometry: &Geometry,
    grid: &SpatialGrid,
    supercell: Arc<Supercell>,
) -> Result<PeriodicElectrostatics> {
    let cell = geometry.cell();
    let flat: [f64; 9] = std::array::from_fn(|i| cell[i / 3][i % 3]);
    let charges: Vec<f64> = geometry.numbers().iter().map(|&z| z as f64).collect();
    let ions = Ewald::new(
        ctx,
        geometry.positions(),
        &charges,
        flat,
        EWALD_ACCURACY,
        None,
    )?
    .evaluate(ctx)?
    .energy;
    // The potential of the ion lattice as the grid's own Fourier series, G = 0 dropped (the
    // uniform background): exact for the band-limited orbitals, with no real-space sum and no
    // softening, so it moves with the ions by phases only.
    let g = grid.index.points();
    let volume = grid.index.dv() * g as f64;
    let origin = Vector3::from(grid.origin);
    let mut coefficients = ctx.allocate::<C64>(g)?;
    for (at, q) in wavevectors(grid)? {
        let q2 = q.norm_squared();
        if q2 <= 0. {
            continue;
        }
        let structure: C64 = geometry
            .positions()
            .iter()
            .zip(&charges)
            .map(|(r, z)| C64::from_polar(*z, q.dot(&(origin - Vector3::from(*r)))))
            .sum();
        coefficients.as_mut_slice()[at] = structure * (-4. * PI / (volume * q2));
    }
    let mut external = ctx.allocate::<f64>(g)?;
    synthesize::<f64>(
        ctx,
        grid,
        coefficients.as_mut_slice(),
        external.as_mut_slice(),
    )?;
    let electrons: f64 = charges.iter().sum();
    Ok(PeriodicElectrostatics {
        external,
        ions,
        madelung: 0.5 * electrons * madelung_constant(ctx, cell)?,
        supercell,
    })
}

/// The commensurability of `grid` with `supercell` and its primitive cell, and the cell of every
/// orbital of `basis`.
fn commensurate(
    supercell: &Supercell,
    geometry: &Geometry,
    grid: &SpatialGrid,
    basis: &Basis,
) -> Result<OrbitalCells> {
    let shape = grid.index.shape();
    let spanned = grid.step
        * Matrix3::from_diagonal(&Vector3::new(
            shape[0] as f64,
            shape[1] as f64,
            shape[2] as f64,
        ));
    let cell = lattice(geometry.cell());
    if (spanned - cell).abs().max() > 1e-8 * cell.abs().max() {
        return Err(invalid(
            "the periodic grid does not span the supercell exactly",
        ));
    }
    for axis in 0..3 {
        if shape[axis] % supercell.mesh[axis] != 0 {
            return Err(invalid(
                "the periodic grid is not commensurate with the primitive cell",
            ));
        }
    }
    supercell.orbital_cells(basis)
}

/// The float64 integrals of `supercell` on its commensurate `grid` from an assembled `basis`.
pub(super) fn build(
    ctx: &Context,
    supercell: Arc<Supercell>,
    geometry: Geometry,
    grid: SpatialGrid,
    basis: Basis,
    cholesky: Option<f64>,
) -> Result<MolecularIntegrals> {
    let cells = commensurate(&supercell, &geometry, &grid, &basis)?;
    let samples = sample_images::<f64>(ctx, &basis, &grid, &cells.orbital)?;
    let terms = electrostatics(ctx, &geometry, &grid, supercell)?;
    MolecularIntegrals::assemble(
        ctx,
        (geometry, grid, basis),
        samples,
        ("spectral", cholesky),
        None,
        Some(terms),
    )
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// [`MolecularIntegrals::supercell`] in the scalar `R`: the image-summed orbital stack is
    /// formed in `R` and stored as `R`, and the one-body matrices, the Lowdin frame and the
    /// orthonormal rows are contracted from the stored rows in `R`. The grid, the lattice sums
    /// (Ewald potential, Madelung term) are geometry, formed in float64 and rounded once.
    pub fn supercell_in(
        ctx: &Context,
        primitive: &Geometry,
        mesh: [usize; 3],
        basis_spec: &str,
        spacing: f64,
        cholesky: Option<f64>,
    ) -> Result<Self> {
        ctx.run(|| {
            let (supercell, geometry) = Supercell::new(primitive, mesh)?;
            let grid = supercell.grid(&geometry, spacing)?;
            let basis = Basis::build(ctx, &geometry, basis_spec)?;
            let supercell = Arc::new(supercell);
            build_in::<R>(ctx, supercell, geometry, grid, basis, cholesky)
        })
    }
}

/// The integrals of `supercell` in the scalar `R` (see [`MolecularIntegrals::supercell_in`]).
pub(super) fn build_in<R: MolecularReal>(
    ctx: &Context,
    supercell: Arc<Supercell>,
    geometry: Geometry,
    grid: SpatialGrid,
    basis: Basis,
    cholesky: Option<f64>,
) -> Result<MolecularIntegrals<R>> {
    let cells = commensurate(&supercell, &geometry, &grid, &basis)?;
    let samples = sample_images::<R>(ctx, &basis, &grid, &cells.orbital)?;
    let terms = electrostatics(ctx, &geometry, &grid, supercell)?;
    MolecularIntegrals::<R>::build_periodic(ctx, (geometry, grid, basis), samples, cholesky, terms)
}

impl MolecularIntegrals {
    /// The Born-von Karman supercell Hamiltonian of the Gamma-centered `mesh` of `primitive`,
    /// on the commensurate periodic grid of `spacing` (Bohr), in float64. The orbital stack is
    /// image-summed once and the one-body matrices are contracted from it. A float32 supercell
    /// is the same request in the scalar `f32`: [`MolecularIntegrals::supercell_in`].
    pub fn supercell(
        ctx: &Context,
        primitive: &Geometry,
        mesh: [usize; 3],
        basis_spec: &str,
        spacing: f64,
        cholesky: Option<f64>,
    ) -> Result<Self> {
        ctx.run(|| {
            let (supercell, geometry) = Supercell::new(primitive, mesh)?;
            let grid = supercell.grid(&geometry, spacing)?;
            let basis = Basis::build(ctx, &geometry, basis_spec)?;
            build(ctx, Arc::new(supercell), geometry, grid, basis, cholesky)
        })
    }
}

/// The mean-field bands of a supercell calculation on the primitive cell, at any `kpoints`.
///
/// The Fock matrix of each spin channel is rebuilt from the converged orbitals and energies in
/// the Lowdin frame, `F = C diag(e) C+`, taken back to the atomic orbitals,
/// `F_AO = S^{1/2} F S^{1/2}`, and unfolded with [`Supercell::unfold`].
pub fn mean_field_bands<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    mean_field: &super::MeanField<R>,
    kpoints: &[[f64; 3]],
) -> Result<UnfoldedBands<R>> {
    let supercell = integrals.supercell.as_ref().ok_or_else(|| {
        invalid("bands on the primitive cell need a periodic supercell calculation")
    })?;
    let m = integrals.m();
    let cells = supercell.orbital_cells(&integrals.basis)?;
    let centers: Vec<[f64; 3]> = integrals.basis.orbitals.iter().map(|o| o.center).collect();
    let overlap = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
    // S^{1/2} = S S^{-1/2}; `lowdin` is the symmetric S^{-1/2}.
    let root = &overlap * &integrals.lowdin;
    let level = |v: &R| Complex::new(*v, R::ZERO);
    if mean_field.method == SpinRep::Spinor {
        // The generalized reference of a spin-orbit crystal: one 2m x 2m Fock in the Lowdin
        // frame, each spin block taken back to the atomic orbitals.
        let (c, e) = match (&mean_field.coefficients[..], &mean_field.energies[..]) {
            ([c], [e]) if c.shape() == (2 * m, 2 * m) && e.len() == 2 * m => (c, e),
            _ => {
                return Err(invalid(
                    "the spinor mean field does not span the supercell basis",
                ))
            }
        };
        let diagonal = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            2 * m,
            e.iter().map(level),
        ));
        let lowdin_fock = c * diagonal * c.adjoint();
        let mut lift = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
        let complex_root = root.map(|v| Complex::new(v, R::ZERO));
        lift.view_mut((0, 0), (m, m)).copy_from(&complex_root);
        lift.view_mut((m, m), (m, m)).copy_from(&complex_root);
        let fock = &lift * lowdin_fock * &lift;
        return integrals
            .context
            .run(|| supercell.unfold_spinor(&cells, &centers, &overlap, &fock, kpoints));
    }
    let mut fock = Vec::with_capacity(mean_field.coefficients.len());
    for (c, e) in mean_field.coefficients.iter().zip(&mean_field.energies) {
        if c.shape() != (m, m) || e.len() != m {
            return Err(invalid("the mean field does not span the supercell basis"));
        }
        let diagonal =
            DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(m, e.iter().map(level)));
        let lowdin_fock = c * diagonal * c.adjoint();
        let half = R::constant(0.5);
        let real = DMatrix::from_fn(m, m, |i, j| {
            half * (lowdin_fock[(i, j)].re + lowdin_fock[(j, i)].re)
        });
        fock.push(&root * real * &root);
    }
    integrals
        .context
        .run(|| supercell.unfold(&cells, &centers, &overlap, &fock, kpoints))
}

mod spectral;
pub use spectral::{bloch_spectral, correlated_bands, BlochSpectral, CorrelatedBands};
