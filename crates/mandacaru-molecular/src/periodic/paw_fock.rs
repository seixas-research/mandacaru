//! The Kohn-Sham matrices and energy of a PAW-LCAO supercell at a density given from outside
//! (an embedding's subsystem densities), in the orthonormal frame of the supercell's functions.
//!
//! The crystal engine of `mandacaru-periodic` is translation invariant, so a density that is not
//! (a subsystem of the supercell) belongs to the crystal whose unit cell is the supercell:
//! [`mandacaru_periodic::fock_at::supercell_setup`] builds it from the primitive setup, its
//! basis functions are the supercell's, and [`mandacaru_periodic::fock_at::fock_at`] composes
//! the matrices and the energy of a density matrix. This module only changes frames. The
//! crystal's rows are the complex harmonics `chi`; the supercell's are the real ones,
//! `chi^real = chi U`, orthonormalized by the Lowdin matrix `L = S^(-1/2)` of the supercell's
//! overlap: a density `gamma` of the Lowdin frame is `D = U (L gamma L) U^H` in the crystal's rows,
//! and a crystal matrix `H` is `L (U^H H U) L` in the Lowdin frame. The crystal is built in the
//! scalar of the calculation (`f32` stays `f32`).
use super::paw::real_harmonics;
use crate::integrals::PawSupercellSource;
use crate::real::MolecularReal;
use crate::{invalid, MolecularIntegrals};
use mandacaru_math::archive::Scalar;
use mandacaru_math::Result;
use mandacaru_periodic::fock_at::{core_with, fock_at, supercell_setup, SphereZero};
use mandacaru_periodic::real::PeriodicReal;
use mandacaru_periodic::Crystal;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::any::Any;
use std::sync::{Arc, Mutex};

type Matrix<R> = DMatrix<Complex<R>>;

/// The crystal of a supercell as its own unit cell, with its frames.
pub struct BigCell<R: PeriodicReal> {
    crystal: Crystal<R>,
    /// `chi^real = chi U`, `(N m) x (N m)`.
    harmonics: Matrix<R>,
    functional: String,
    spins: usize,
    /// `(atom, l, m)` of every compensation channel of the crystal's blocks.
    channels: Vec<(usize, usize, i32)>,
    /// The crystal's PAW spheres at zero valence density, the point the model expands their
    /// exchange-correlation about (`None` for a crystal without sphere terms).
    zero: Option<SphereZero<R>>,
}

/// The big cell the supercell integrals last built, for the functional and spin channels it
/// was built for (any scalar): an embedding asks for hundreds of matrices of one cell.
#[derive(Default)]
pub struct Cache(Mutex<Option<Arc<dyn Any + Send + Sync>>>);

fn complex<R: MolecularReal>(m: &DMatrix<mandacaru_math::C64>) -> Matrix<R> {
    m.map(|z| Complex::new(R::constant(z.re), R::constant(z.im)))
}

impl<R: MolecularReal + PeriodicReal> MolecularIntegrals<R>
where
    Complex<R>: Scalar,
{
    fn big_cell(&self, functional: &str, spins: usize) -> Result<Arc<BigCell<R>>> {
        let source: &PawSupercellSource<R> = self.paw_supercell.as_ref().ok_or_else(|| {
            invalid("the Kohn-Sham matrix at a density needs a PAW-LCAO supercell")
        })?;
        let mut held = source
            .fock
            .0
            .lock()
            .map_err(|_| invalid("the big cell's lock"))?;
        if let Some(cell) = held
            .as_ref()
            .and_then(|any| any.clone().downcast::<BigCell<R>>().ok())
        {
            if cell.functional == functional && cell.spins == spins {
                return Ok(cell);
            }
        }
        mandacaru_models::functional(functional)?;
        let mut setup = supercell_setup(&self.context, &source.setup, source.mesh)?;
        setup.functional = functional.to_string();
        setup.spins = spins;
        setup.spinor = false;
        let crystal = setup.build_in::<R>(&self.context)?;
        let size = self.m();
        if crystal.m != size {
            return Err(invalid(
                "the big cell's basis is not the supercell's: the functions differ in number",
            ));
        }
        let description = crystal.description.as_ref().ok_or_else(|| {
            invalid("the PAW-LCAO supercell needs the description of the crystal's basis")
        })?;
        let harmonics = complex::<R>(&real_harmonics(description, crystal.m)?);
        // The first gate: the crystal's overlap in the real rows is the supercell's.
        let rows = harmonics.adjoint() * &crystal.points[0].overlap * &harmonics;
        let own = self.overlap.as_slice();
        let miss =
            (0..size)
                .flat_map(|a| (0..size).map(move |b| (a, b)))
                .fold(R::ZERO, |w, (a, b)| {
                    let d = rows[(a, b)] - Complex::new(own[a * size + b], R::ZERO);
                    let size = d.re.hyp(d.im);
                    if size > w {
                        size
                    } else {
                        w
                    }
                });
        let allowed = R::constant(if std::mem::size_of::<R>() == 4 {
            1e-3
        } else {
            1e-8
        });
        if miss > allowed {
            return Err(invalid(format!(
                "the big cell's overlap differs from the supercell's by {:e}: the frames are not aligned",
                miss.report()
            )));
        }
        let zero = SphereZero::of(&crystal)?;
        let cell = Arc::new(BigCell {
            crystal,
            zero,
            harmonics,
            functional: functional.to_string(),
            spins,
            channels: setup.channels.clone(),
        });
        *held = Some(cell.clone());
        Ok(cell)
    }

    /// The spin channels of the big cell held for `functional` (one when none is held).
    fn held_spins(&self, functional: &str) -> Result<usize> {
        let source = self.paw_supercell.as_ref().ok_or_else(|| {
            invalid("the model of a supercell's crystal needs a PAW-LCAO supercell")
        })?;
        let held = source
            .fock
            .0
            .lock()
            .map_err(|_| invalid("the big cell's lock"))?;
        Ok(held
            .as_ref()
            .and_then(|any| any.clone().downcast::<BigCell<R>>().ok())
            .filter(|cell| cell.functional == functional)
            .map_or(1, |cell| cell.spins))
    }

    /// The crystal's densities of the Lowdin-frame spin densities `d`: `U (L gamma L) U^H`, the
    /// closed-shell one holding both spins.
    fn crystal_densities(&self, cell: &BigCell<R>, d: &[Matrix<R>]) -> Vec<Matrix<R>> {
        let l = self.lowdin.map(|v| Complex::new(v, R::ZERO));
        let weight = Complex::new(R::constant(if d.len() == 1 { 2. } else { 1. }), R::ZERO);
        d.iter()
            .map(|g| &cell.harmonics * (&l * g * &l) * cell.harmonics.adjoint() * weight)
            .collect()
    }

    /// The Kohn-Sham matrices (Lowdin frame, one per density) and the electronic energy
    /// (Hartree; the nuclear repulsion of the integrals is removed) of the Lowdin-frame spin
    /// densities `d` of this PAW-LCAO supercell: one restricted density (the density of one spin
    /// channel) or alpha and beta.
    pub fn paw_supercell_fock(
        &self,
        functional: &str,
        d: &[Matrix<R>],
    ) -> Result<(Vec<Matrix<R>>, R)> {
        let cell = self.big_cell(functional, d.len())?;
        let l = self.lowdin.map(|v| Complex::new(v, R::ZERO));
        let densities = self.crystal_densities(&cell, d);
        let fock = fock_at(&cell.crystal, &densities)?;
        let matrices = fock
            .matrices
            .iter()
            .map(|h| {
                let rows = cell.harmonics.adjoint() * h * &cell.harmonics;
                let low = &l * rows * &l;
                (&low + low.adjoint()) * Complex::new(R::constant(0.5), R::ZERO)
            })
            .collect();
        Ok((matrices, fock.energy - self.nuclear))
    }

    /// The energy of the crystal at the Lowdin-frame spin densities `d` without its
    /// exchange-correlation slot, but with the first-order part of the spheres' exact
    /// exchange-correlation about zero valence density: the part the embedded Hamiltonian
    /// reproduces with its own one-body operator and Coulomb integrals,
    /// `E - E_xc + xc_sph^(1) = X0 + Tr[h d] + 1/2 (d|d)`. The grid's exchange-correlation and
    /// the spheres' beyond first order are what the wavefunction replaces. Hartree; the nuclear
    /// repulsion of the integrals is not removed (the constant of the model is part of it).
    pub fn paw_supercell_energy_without_xc(&self, functional: &str, d: &[Matrix<R>]) -> Result<R> {
        let cell = self.big_cell(functional, d.len())?;
        let densities = self.crystal_densities(&cell, d);
        let fock = fock_at(&cell.crystal, &densities)?;
        let first_order = match &cell.zero {
            Some(zero) => zero.xc_first_order(&fock.sphere_blocks)?,
            None => R::ZERO,
        };
        Ok(fock.energy - fock.xc + first_order)
    }

    /// The constant `X0` of the Kohn-Sham model of this supercell: its energy without
    /// exchange-correlation at zero density (the ions' electrostatics and the setup's
    /// constants), which the one-body operator and the Coulomb integrals do not carry. The
    /// big cell held for `functional` serves whatever its spin channels.
    pub fn paw_supercell_constant(&self, functional: &str) -> Result<R> {
        let spins = self.held_spins(functional)?;
        let zero = vec![DMatrix::<Complex<R>>::zeros(self.m(), self.m()); spins];
        self.paw_supercell_energy_without_xc(functional, &zero)
    }

    /// The one-body operator of the crystal whose unit cell is this supercell, in the Lowdin
    /// frame: the part of its Kohn-Sham matrix that does not depend on the density (its kinetic and
    /// PAW terms, the Gaussian ions' field and the compensation charges' coupling to it, and the
    /// spheres' operator at zero valence density: `-DeltaW X0` of the Hartree term and the
    /// first-order slope of the exact exchange-correlation), with no Hartree of the density and no
    /// grid exchange-correlation. The supercell's own `one` is the folded primitive
    /// mesh's; the two differ by the big cell's reference of the potential and by what its grid
    /// resolves differently, which the crystal's energy at every electron count fixes: the embedded
    /// Hamiltonian takes this one, so that its energy is the crystal's.
    pub fn paw_supercell_core(&self, functional: &str) -> Result<Matrix<R>> {
        let cell = self.big_cell(functional, self.held_spins(functional)?)?;
        let h = core_with(&cell.crystal, cell.zero.as_ref())?;
        let l = self.lowdin.map(|v| Complex::new(v, R::ZERO));
        let low = &l * (cell.harmonics.adjoint() * h * &cell.harmonics) * &l;
        Ok((&low + low.adjoint()) * Complex::new(R::constant(0.5), R::ZERO))
    }

    /// The augmentation of the position moments about `center` (Bohr) of the pair densities of
    /// this PAW-LCAO supercell, in the Lowdin frame: what the all-electron pair densities have
    /// inside the spheres beyond the smooth grid density, as point multipoles at the atoms,
    /// `Delta S^A` (charge) and `d^A` (the L = 1 compensation dipole). Returns
    /// `sum_A [R_a Delta S^A + d^A_a]` and `sum_A [R_a R_b Delta S^A + R_a d^A_b + d^A_a R_b]`
    /// with `R = R_A - center` the minimum image. The compensation blocks of the crystal are
    /// `Delta^(L)` up to one common scale `f0` (`Delta S = f0 Delta^(0)`, `d = f0 / sqrt(3)
    /// Delta^(1)`, the convention of the molecular route's position blocks), which the
    /// completion of the grid overlap `G` to the identity fixes: `I - G = f0 sum_A Delta^(0)_A`;
    /// the fit must close to the rounding of the scalar.
    pub(crate) fn paw_supercell_augmentation(
        &self,
        functional: &str,
        center: [f64; 3],
        grid_overlap: &DMatrix<R>,
    ) -> Result<([DMatrix<R>; 3], [[DMatrix<R>; 3]; 3])> {
        let cell = self.big_cell(functional, self.held_spins(functional)?)?;
        let c = &cell.crystal;
        let (p, m) = (c.p, self.m());
        let point = &c.points[0];
        let l = self.lowdin.map(|v| Complex::new(v, R::ZERO));
        let real = |x: Matrix<R>| -> DMatrix<R> {
            let low = &l * (cell.harmonics.adjoint() * x * &cell.harmonics) * &l;
            DMatrix::from_fn(m, m, |i, j| {
                R::constant(0.5) * (low[(i, j)].re + low[(j, i)].re)
            })
        };
        let atoms = self.geometry.positions().len();
        let block = |channel: usize| -> Matrix<R> {
            let b = DMatrix::<Complex<R>>::from_fn(p, p, |i, j| {
                c.blocks.as_slice()[(channel * p + i) * p + j]
            });
            &point.projections * b * point.projections.adjoint()
        };
        let mut charge = vec![DMatrix::<R>::zeros(m, m); atoms];
        let mut dipole = vec![
            [
                DMatrix::<R>::zeros(m, m),
                DMatrix::zeros(m, m),
                DMatrix::zeros(m, m)
            ];
            atoms
        ];
        for (index, &(atom, order, projection)) in cell.channels.iter().enumerate() {
            if atom >= atoms {
                return Err(invalid(
                    "a compensation channel names an atom the supercell lacks",
                ));
            }
            match order {
                0 => charge[atom] += real(block(index)),
                1 => {
                    let axis = match projection {
                        -1 => 1,
                        0 => 2,
                        _ => 0,
                    };
                    dipole[atom][axis] += real(block(index));
                }
                _ => {}
            }
        }
        // The common scale of the blocks, from the completion of the grid overlap.
        let total = charge
            .iter()
            .fold(DMatrix::<R>::zeros(m, m), |sum, x| sum + x);
        let target = DMatrix::<R>::identity(m, m) - grid_overlap;
        let f0 = target.component_mul(&total).sum() / total.component_mul(&total).sum();
        let residual = (&target - &total * f0).norm() / target.norm();
        let allowed = R::constant(if std::mem::size_of::<R>() == 4 {
            5e-2
        } else {
            1e-4
        });
        if !(residual <= allowed) {
            return Err(invalid(format!(
                "the compensation charges of the crystal do not complete the grid overlap to the identity (relative miss {:e}): the position moments of the PAW-LCAO supercell are not available",
                residual.report()
            )));
        }
        let cell_vectors = self.geometry.cell();
        let zero = || DMatrix::<R>::zeros(m, m);
        let mut first = [zero(), zero(), zero()];
        let mut second: [[DMatrix<R>; 3]; 3] =
            std::array::from_fn(|_| std::array::from_fn(|_| zero()));
        for atom in 0..atoms {
            let r = super::super::embedding::image_exchange::minimum_image(
                cell_vectors,
                self.geometry.positions()[atom],
                center,
            );
            let ds = &charge[atom] * f0;
            let d: Vec<DMatrix<R>> = (0..3)
                .map(|a| &dipole[atom][a] * (f0 / R::constant(3f64.sqrt())))
                .collect();
            for a in 0..3 {
                first[a] += &ds * R::constant(r[a]) + &d[a];
                for b in 0..3 {
                    second[a][b] += &ds * R::constant(r[a] * r[b])
                        + &d[b] * R::constant(r[a])
                        + &d[a] * R::constant(r[b]);
                }
            }
        }
        Ok((first, second))
    }
}
