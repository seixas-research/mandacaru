//! The kernel of the spheres' exact one-center remainders in the linear response.
//!
//! A Kohn-Sham energy carries, beyond the dataset's linearized one-center terms, the exact
//! Hartree and exchange-correlation remainders of each atom's sphere
//! ([`crate::sphere_terms`]). Their second derivative is part of the response kernel, the same
//! way their first derivative is part of the Fock matrix: [`SphereKernel`] returns
//! `<i| F1[dD] |a>` of the spheres' Fock matrices, `dD = co y cv^T + (co y cv^T)^T` for a trial
//! `y` in the occupied-empty block of each spin. A singlet changes the charge only (both spins
//! by `dD`), a triplet the spin only (`+dD` and `-dD`), an unrestricted reference each spin by
//! its own change. The same change of the Fock matrix, and its second order, are what the
//! excited-state gradient asks of the spheres (`super::gradient`).
use crate::real::MolecularReal;
use crate::{MeanField, MolecularIntegrals};
use mandacaru_math::Result;
use nalgebra::{DMatrix, DMatrixView};
use num_complex::Complex;

/// The ground state's spin densities and the sphere remainders they are evaluated with.
pub(super) struct SphereKernel<'a, R: MolecularReal> {
    integrals: &'a MolecularIntegrals<R>,
    functional: String,
    /// Whether the exchange-correlation remainder takes part (a Hartree-only kernel leaves it
    /// at the ground state's potential).
    xc: bool,
    /// The two spins' densities (a closed shell's is held twice).
    densities: [DMatrix<Complex<R>>; 2],
    /// The spheres' Hessians at those densities, formed at the first application.
    hessians: crate::sphere_terms::SphereHessians<R>,
}

type Block<'b, R> = DMatrixView<'b, R>;

impl<'a, R: MolecularReal> SphereKernel<'a, R> {
    /// The kernel of `reference` (a Kohn-Sham state of `integrals`), or `None` for molecules
    /// whose spheres carry no remainder.
    pub(super) fn new(
        integrals: &'a MolecularIntegrals<R>,
        reference: &MeanField<R>,
        xc: bool,
    ) -> Option<Self> {
        let functional = reference.functional.clone()?;
        integrals
            .corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())?;
        let densities = &reference.densities;
        let atoms = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())?
            .len();
        Some(Self {
            hessians: crate::sphere_terms::SphereHessians::new(atoms),
            integrals,
            functional,
            xc,
            densities: [
                densities.first()?.clone(),
                densities.get(1).unwrap_or(&densities[0]).clone(),
            ],
        })
    }

    /// The symmetric density change `co y cv^T + (co y cv^T)^T` of one spin.
    fn change(co: &Block<'_, R>, cv: &Block<'_, R>, y: &DMatrix<R>) -> DMatrix<Complex<R>> {
        let d = co * y * cv.transpose();
        (&d + d.transpose()).map(|x| Complex::new(x, R::ZERO))
    }

    /// `co^T F cv` of the real part of `fock`.
    fn block(co: &Block<'_, R>, cv: &Block<'_, R>, fock: &DMatrix<Complex<R>>) -> DMatrix<R> {
        co.transpose() * fock.map(|z| z.re) * cv
    }

    /// The first-order Fock change of the two spins' density changes.
    fn first(&self, delta: &[DMatrix<Complex<R>>; 2]) -> Result<[DMatrix<Complex<R>>; 2]> {
        Ok(self
            .spheres()
            .changes_with(
                &self.integrals.context,
                &self.functional,
                self.xc,
                false,
                &self.densities,
                delta,
                Some(&self.hessians),
            )?
            .0)
    }

    /// The restricted reference's kernel on `y`: the singlet (a charge change) or the triplet
    /// (a spin change).
    pub(super) fn restricted(
        &self,
        triplet: bool,
        co: &Block<'_, R>,
        cv: &Block<'_, R>,
        y: &DMatrix<R>,
    ) -> Result<DMatrix<R>> {
        let change = Self::change(co, cv, y);
        let opposite = if triplet {
            change.map(|z| -z)
        } else {
            change.clone()
        };
        let focks = self.first(&[change, opposite])?;
        Ok(Self::block(co, cv, &focks[0]))
    }

    /// The unrestricted reference's kernel on the two spins' `y`, one block per spin.
    pub(super) fn unrestricted(
        &self,
        channels: [(&Block<'_, R>, &Block<'_, R>, &DMatrix<R>); 2],
    ) -> Result<[DMatrix<R>; 2]> {
        let changes: [DMatrix<Complex<R>>; 2] =
            std::array::from_fn(|s| Self::change(channels[s].0, channels[s].1, channels[s].2));
        let focks = self.first(&changes)?;
        Ok([
            Self::block(channels[0].0, channels[0].1, &focks[0]),
            Self::block(channels[1].0, channels[1].1, &focks[1]),
        ])
    }

    fn spheres(&self) -> &crate::sphere_terms::MolecularSpheres {
        self.integrals
            .corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())
            .expect("a kernel is built only with spheres")
    }
}
