//! The Hartree and semilocal exchange-correlation response of an all-electron atom-centered
//! reference, on the points, weights and multipole map of the SCF itself: the exact second
//! derivative of the energy the engine minimized ([`crate::atom_centered::kernel`]). A change of
//! the orbitals of one spin rotates the occupied ones towards the empty ones, so its density
//! change in the orthonormal frame is `C_o y C_v^T + (.)^T`, `L (.) L^T` in the atomic orbitals
//! (`L` the Loewdin matrix of the SCF), and the Fock change is `L^T (J + F_xc) L` projected on the
//! same pairs. No second (uniform) grid is read, so the poles do not depend on `grid_spacing`.
//!
//! Applies to a LDA, GGA, meta-GGA or hybrid whose semilocal part is a point function, with the
//! rVV10 nonlocal correlation's pair-sum response on the coarse rule the SCF sums it on
//! ([`NonlocalResponse`]).
use super::invalid;
use crate::atom_centered::{kernel::XcKernel, nonlocal_kernel::NonlocalResponse};
use crate::real::MolecularReal;
use crate::MolecularIntegrals;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;

/// The point kernel of the ground state, and whether the semilocal part is on.
pub(super) struct EngineKernel<R: MolecularReal> {
    xc: Option<XcKernel<R>>,
    nonlocal: Option<NonlocalResponse<R>>,
}

impl<R: MolecularReal> EngineKernel<R> {
    /// The kernel of the converged Kohn-Sham state `densities` (orthonormal frame; one spin's
    /// density for a closed shell, or both), or `None` when the integrals carry no engine.
    /// `adiabatic` adds the exchange-correlation kernel to the Hartree one.
    pub(super) fn new(
        integrals: &MolecularIntegrals<R>,
        name: &str,
        densities: &[DMatrix<Complex<R>>],
        adiabatic: bool,
    ) -> Result<Option<Self>> {
        let Some(engine) = integrals.atomic.as_ref() else {
            return Ok(None);
        };
        let definition = mandacaru_models::functional(name)?;
        let (xc, nonlocal) = if adiabatic {
            let l = &integrals.lowdin;
            let ao: Vec<DMatrix<R>> = densities
                .iter()
                .map(|d| l * d.map(|z| z.re) * l.transpose())
                .collect();
            let nonlocal = match definition.nonlocal_b {
                Some(b) => Some(NonlocalResponse::new(
                    crate::atom_centered::kohn_sham::nonlocal_engine(integrals)?,
                    b,
                    &ao,
                )),
                None => None,
            };
            (Some(engine.xc_kernel(name, &ao)?), nonlocal)
        } else {
            (None, None)
        };
        Ok(Some(Self { xc, nonlocal }))
    }

    fn engine(integrals: &MolecularIntegrals<R>) -> Result<&crate::atom_centered::Engine<R>> {
        integrals
            .atomic
            .as_deref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))
    }

    /// The change of a spin's density matrix of the amplitudes `y` (`o x v`) of the orbitals
    /// `orbitals` (occupied first), in the atomic orbitals.
    fn change(
        integrals: &MolecularIntegrals<R>,
        orbitals: &DMatrix<R>,
        o: usize,
        y: &DMatrix<R>,
    ) -> DMatrix<R> {
        let v = orbitals.ncols() - o;
        let d = orbitals.columns(0, o) * y * orbitals.columns(o, v).transpose();
        let orthonormal = &d + d.transpose();
        let l = &integrals.lowdin;
        l * orthonormal * l.transpose()
    }

    /// `<i| F1 |a>` of a Fock change `fock` (atomic orbitals) in the pairs of a spin channel.
    fn elements(
        integrals: &MolecularIntegrals<R>,
        orbitals: &DMatrix<R>,
        o: usize,
        fock: &DMatrix<R>,
    ) -> DMatrix<R> {
        let v = orbitals.ncols() - o;
        let l = &integrals.lowdin;
        orbitals.columns(0, o).transpose() * (l.transpose() * fock * l) * orbitals.columns(o, v)
    }

    /// The kernel of the closed-shell amplitudes `y` of a singlet (`+`, Hartree and both spins'
    /// exchange-correlation change) or a triplet (`-`, no Hartree change).
    pub(super) fn restricted(
        &self,
        integrals: &MolecularIntegrals<R>,
        orbitals: &DMatrix<R>,
        o: usize,
        y: &DMatrix<R>,
        singlet: bool,
    ) -> Result<DMatrix<R>> {
        let engine = Self::engine(integrals)?;
        let change = Self::change(integrals, orbitals, o, y);
        let mut fock = DMatrix::zeros(change.nrows(), change.ncols());
        if singlet {
            fock += engine.hartree_matrix(&(&change * R::constant(2.)))?;
        }
        if let Some(xc) = &self.xc {
            let mirror = if singlet { change.clone() } else { -&change };
            let [up, _] = xc.apply(engine, [&change, &mirror])?;
            fock += up;
        }
        // The nonlocal correlation sees the total density change: twice a singlet's, none of a
        // triplet's.
        if let (Some(nonlocal), true) = (&self.nonlocal, singlet) {
            fock += nonlocal.apply(&(&change * R::constant(2.)));
        }
        Ok(Self::elements(integrals, orbitals, o, &fock))
    }

    /// The spin-conserving kernel of the amplitudes `ys` of both spins' channels
    /// `(orbitals, o)`: the Hartree change of the total density and each spin's
    /// exchange-correlation change.
    pub(super) fn unrestricted(
        &self,
        integrals: &MolecularIntegrals<R>,
        channels: [(&DMatrix<R>, usize); 2],
        ys: [&DMatrix<R>; 2],
    ) -> Result<[DMatrix<R>; 2]> {
        let engine = Self::engine(integrals)?;
        let up = Self::change(integrals, channels[0].0, channels[0].1, ys[0]);
        let down = Self::change(integrals, channels[1].0, channels[1].1, ys[1]);
        let hartree = engine.hartree_matrix(&(&up + &down))?;
        let mut fock = [hartree.clone(), hartree];
        if let Some(xc) = &self.xc {
            let [a, b] = xc.apply(engine, [&up, &down])?;
            fock[0] += a;
            fock[1] += b;
        }
        if let Some(nonlocal) = &self.nonlocal {
            let both = nonlocal.apply(&(&up + &down));
            fock[0] += &both;
            fock[1] += both;
        }
        Ok([
            Self::elements(integrals, channels[0].0, channels[0].1, &fock[0]),
            Self::elements(integrals, channels[1].0, channels[1].1, &fock[1]),
        ])
    }
}
