//! What the Bloch views (mean-field bands, spectral function) read of a Born-von Karman supercell
//! calculation, whichever engine made it: the map of the supercell orbitals onto the primitive
//! cell, their overlap and the converged orbitals.
use super::{invalid, MolecularReal, OrbitalCells, Supercell, UnfoldedBands};
use crate::integrals::MolecularIntegrals;
use crate::MeanField;
use mandacaru_basis::Basis;
use mandacaru_math::linalg::eigen;
use mandacaru_math::{Context, Result};
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::sync::Arc;

/// A supercell mean-field solution as the Bloch views read it.
pub struct BlochReference<R: MolecularReal = f64> {
    pub context: Context,
    pub supercell: Arc<Supercell>,
    pub cells: OrbitalCells,
    /// The angular momentum of every primitive orbital and the primitive atom it sits on.
    pub primitive_l: Vec<usize>,
    pub primitive_atom: Vec<usize>,
    /// The orbital centers (Bohr).
    pub centers: Vec<[f64; 3]>,
    /// The Madelung energy of the supercell (Hartree).
    pub madelung: f64,
    /// The overlap of the image-summed supercell orbitals and its square root.
    pub overlap: DMatrix<R>,
    pub root: DMatrix<R>,
    pub method: SpinRep,
    /// Per spin channel, the orbitals in the Lowdin frame (columns) and their energies.
    pub coefficients: Vec<DMatrix<Complex<R>>>,
    pub energies: Vec<Vec<R>>,
    /// The orbitals of the second-quantized model, in the Lowdin frame.
    pub model_orbitals: DMatrix<Complex<R>>,
    /// Interpolate the bands on the Fock matrix of the Lowdin orbitals ([`Self::bands`]).
    pub lowdin_interpolation: bool,
    /// The highest occupied level (Hartree), where the engine that made the reference set it.
    pub highest_occupied: Option<R>,
}

/// The orbital map of `supercell` over `basis` and the atom and `l` of every primitive orbital.
fn labels(supercell: &Supercell, basis: &Basis) -> Result<(OrbitalCells, Vec<usize>, Vec<usize>)> {
    let cells = supercell.orbital_cells(basis)?;
    let mut atom = vec![0usize; cells.n_primitive];
    let mut l = vec![0usize; cells.n_primitive];
    for (index, orbital) in basis.orbitals.iter().enumerate() {
        atom[cells.orbital[index]] = supercell.atoms[orbital.atom];
        l[cells.orbital[index]] = orbital.l;
    }
    Ok((cells, atom, l))
}

impl<R: MolecularReal> BlochReference<R> {
    /// The number of supercell orbitals (of one spin).
    pub fn m(&self) -> usize {
        self.cells.cell.len()
    }

    /// The reference of a supercell calculation on the molecular integrals.
    pub fn from_molecular(
        integrals: &MolecularIntegrals<R>,
        mean_field: &MeanField<R>,
    ) -> Result<Self> {
        let supercell = integrals.supercell.clone().ok_or_else(|| {
            invalid("a view on the Brillouin zone needs a periodic supercell calculation")
        })?;
        let m = integrals.m();
        let (cells, primitive_atom, primitive_l) = labels(&supercell, &integrals.basis)?;
        let overlap = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
        // S^{1/2} = S S^{-1/2}; `lowdin` is the symmetric S^{-1/2}.
        let root = &overlap * &integrals.lowdin;
        Ok(Self {
            context: integrals.context.clone(),
            supercell,
            cells,
            primitive_l,
            primitive_atom,
            centers: integrals.basis.orbitals.iter().map(|o| o.center).collect(),
            madelung: integrals.madelung,
            overlap,
            root,
            method: mean_field.method,
            coefficients: mean_field.coefficients.clone(),
            energies: mean_field.energies.clone(),
            model_orbitals: mean_field.model_orbitals.clone(),
            lowdin_interpolation: false,
            highest_occupied: None,
        })
    }

    /// The reference of a closed-shell Gamma solution given in the atomic orbitals: `orbitals`
    /// (columns, orthonormal under `overlap`) with their `energies`.
    pub fn from_orbitals(
        context: Context,
        supercell: Arc<Supercell>,
        basis: &Basis,
        madelung: f64,
        overlap: DMatrix<R>,
        orbitals: &DMatrix<Complex<R>>,
        energies: Vec<R>,
    ) -> Result<Self> {
        let m = overlap.nrows();
        if orbitals.shape() != (m, m) || energies.len() != m || basis.orbitals.len() != m {
            return Err(invalid(
                "the bands need every orbital of the supercell basis: it is linearly dependent here",
            ));
        }
        let (cells, primitive_atom, primitive_l) = labels(&supercell, basis)?;
        let (values, vectors) = eigen(overlap.map(|v| Complex::new(v, R::ZERO)))?;
        if values[0] <= R::OVERLAP_FLOOR {
            return Err(invalid("the supercell overlap is singular"));
        }
        let diagonal = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            m,
            values.iter().map(|v| Complex::new(v.root(), R::ZERO)),
        ));
        let root = (&vectors * diagonal * vectors.adjoint()).map(|z| z.re);
        let model_orbitals = root.map(|v| Complex::new(v, R::ZERO)) * orbitals;
        Ok(Self {
            context,
            supercell,
            cells,
            primitive_l,
            primitive_atom,
            centers: basis.orbitals.iter().map(|o| o.center).collect(),
            madelung,
            overlap,
            root,
            method: SpinRep::Restricted,
            coefficients: vec![model_orbitals.clone()],
            energies: vec![energies],
            model_orbitals,
            lowdin_interpolation: true,
            highest_occupied: None,
        })
    }

    /// The mean-field bands on the primitive cell at any `kpoints`.
    ///
    /// The Fock matrix of each spin channel is rebuilt from the converged orbitals and energies
    /// in the Lowdin frame, `F = C diag(e) C+`, taken back to the atomic orbitals,
    /// `F_AO = S^{1/2} F S^{1/2}`, and unfolded with [`Supercell::unfold`].
    pub fn bands(&self, kpoints: &[[f64; 3]]) -> Result<UnfoldedBands<R>> {
        let supercell = &self.supercell;
        let (m, cells, centers) = (self.m(), &self.cells, &self.centers);
        // Atom-centered numerical orbitals reach past a small supercell, where the interpolated
        // overlap need not stay positive: interpolate the Fock matrix of the Lowdin orbitals,
        // whose overlap is the identity (the same levels at the mesh points).
        let identity;
        let (overlap, root) = if self.lowdin_interpolation {
            identity = DMatrix::<R>::identity(m, m);
            (&identity, &identity)
        } else {
            (&self.overlap, &self.root)
        };
        let level = |v: &R| Complex::new(*v, R::ZERO);
        if self.method == SpinRep::Spinor {
            // The generalized reference of a spin-orbit crystal: one 2m x 2m Fock in the Lowdin
            // frame, each spin block taken back to the atomic orbitals.
            let (c, e) = match (&self.coefficients[..], &self.energies[..]) {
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
            return self
                .context
                .run(|| supercell.unfold_spinor(cells, centers, overlap, &fock, kpoints));
        }
        let mut fock = Vec::with_capacity(self.coefficients.len());
        for (c, e) in self.coefficients.iter().zip(&self.energies) {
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
            fock.push(root * real * root);
        }
        self.context
            .run(|| supercell.unfold(cells, centers, overlap, &fock, kpoints))
    }
}
