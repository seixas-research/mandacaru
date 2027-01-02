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
use std::sync::Arc;

/// The engine the meta-GGA kernel of the transition densities is integrated on: the rule one level
/// finer than the SCF's (the SCF's own when it is the finest), built once and kept with the
/// engine; `None` for a functional that is not a meta-GGA or integrals without an engine. The
/// ground state, its orbital Hessian (the Z-vector) and every other functional stay on the SCF's
/// rule. A meta-GGA's kernel oscillates more strongly in space than its potential, so a root on
/// the SCF's rule scatters with the geometry by about a millihartree.
pub(super) fn transition_engine<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    name: &str,
) -> Result<Option<Arc<crate::atom_centered::Engine<R>>>> {
    use crate::atom_centered::{Engine, Level};
    const KEY: u64 = u64::MAX - 7;
    let Some(engine) = integrals.atomic.as_ref() else {
        return Ok(None);
    };
    if !mandacaru_models::functional(name)?.requires_tau {
        return Ok(None);
    }
    let level = integrals.basis.atomic_grid.unwrap_or(0);
    if level >= 2 || engine.paw_core.is_some() {
        return Ok(Some(engine.clone()));
    }
    let mut held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, any)) = held.iter().find(|(key, _)| *key == KEY) {
        if let Ok(fine) = any.clone().downcast::<Engine<R>>() {
            return Ok(Some(fine));
        }
    }
    let levels = engine
        .numbers
        .iter()
        .map(|&z| Level::preset(level + 1, z))
        .collect::<Result<Vec<_>>>()?;
    let fine = Arc::new(
        Engine::<R>::new(
            &integrals.context,
            &integrals.basis,
            &engine.numbers,
            &engine.grid.centers,
            &levels,
        )?
        .with_charges(engine.charges.clone()),
    );
    held.push((KEY, fine.clone()));
    Ok(Some(fine))
}

/// The point kernel of the ground state, and whether the semilocal part is on.
pub(super) struct EngineKernel<R: MolecularReal> {
    xc: Option<XcKernel<R>>,
    nonlocal: Option<NonlocalResponse<R>>,
    /// The [`transition_engine`] the Hartree and exchange-correlation changes are integrated on
    /// (`None`: the SCF's).
    fine: Option<Arc<crate::atom_centered::Engine<R>>>,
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
        Self::on(integrals, name, densities, adiabatic, None)
    }

    /// [`Self::new`] for the transition densities of the excitations: a meta-GGA's on the
    /// [`transition_engine`] (`None` for another functional, whose kernel
    /// is [`Self::new`]'s).
    pub(super) fn transition(
        integrals: &MolecularIntegrals<R>,
        name: &str,
        densities: &[DMatrix<Complex<R>>],
    ) -> Result<Option<Self>> {
        match transition_engine(integrals, name)? {
            Some(fine) => Self::on(integrals, name, densities, true, Some(fine)),
            None => Ok(None),
        }
    }

    fn on(
        integrals: &MolecularIntegrals<R>,
        name: &str,
        densities: &[DMatrix<Complex<R>>],
        adiabatic: bool,
        fine: Option<Arc<crate::atom_centered::Engine<R>>>,
    ) -> Result<Option<Self>> {
        let Some(engine) = fine.as_ref().or(integrals.atomic.as_ref()) else {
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
        Ok(Some(Self { xc, nonlocal, fine }))
    }

    fn engine<'a>(
        &'a self,
        integrals: &'a MolecularIntegrals<R>,
    ) -> Result<&'a crate::atom_centered::Engine<R>> {
        self.fine
            .as_deref()
            .or(integrals.atomic.as_deref())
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
        let engine = self.engine(integrals)?;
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

    /// The Hartree and exchange-correlation change of the Fock matrices (orthonormal frame,
    /// one per matrix of `changes`) under the spin density changes `changes` (orthonormal frame,
    /// symmetric): one change of a closed shell, the other spin's being `sign` times it, or both
    /// spins'. `hartree` adds the potential of the total change.
    pub(super) fn fock_change(
        &self,
        integrals: &MolecularIntegrals<R>,
        changes: &[DMatrix<R>],
        sign: R,
        hartree: bool,
    ) -> Result<Vec<DMatrix<R>>> {
        let engine = self.engine(integrals)?;
        let l = &integrals.lowdin;
        let ao: Vec<DMatrix<R>> = changes.iter().map(|d| l * d * l.transpose()).collect();
        let down = match ao.get(1) {
            Some(down) => down.clone(),
            None => &ao[0] * sign,
        };
        let total = &ao[0] + &down;
        let mut common = DMatrix::zeros(total.nrows(), total.ncols());
        if hartree {
            common += engine.hartree_matrix(&total)?;
        }
        let mut fock = vec![common; ao.len()];
        if let Some(xc) = &self.xc {
            for (f, v) in fock.iter_mut().zip(xc.apply(engine, [&ao[0], &down])?) {
                *f += v;
            }
        }
        if let Some(nonlocal) = &self.nonlocal {
            let v = nonlocal.apply(&total);
            for f in &mut fock {
                *f += &v;
            }
        }
        Ok(fock.iter().map(|f| l.transpose() * f * l).collect())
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
        let engine = self.engine(integrals)?;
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

    /// Whether the underlying XC kernel is a meta-GGA carrying `v_tau` current weights.
    pub(super) fn is_meta(&self) -> bool {
        self.xc.as_ref().is_some_and(|xc| xc.is_meta())
    }

    /// Antisymmetric transition density matrix in AO basis: `L (C_o y C_v^T - C_v y^T C_o^T) L^T`.
    fn anti_change(
        integrals: &MolecularIntegrals<R>,
        orbitals: &DMatrix<R>,
        o: usize,
        y: &DMatrix<R>,
    ) -> DMatrix<R> {
        let v = orbitals.ncols() - o;
        let d = orbitals.columns(0, o) * y * orbitals.columns(o, v).transpose();
        let orthonormal = &d - d.transpose();
        let l = &integrals.lowdin;
        l * orthonormal * l.transpose()
    }

    /// The meta-GGA paramagnetic current-density contribution to `(A - B) y` for one spin channel.
    pub(super) fn current_channel(
        &self,
        integrals: &MolecularIntegrals<R>,
        spin: usize,
        orbitals: &DMatrix<R>,
        o: usize,
        y: &DMatrix<R>,
    ) -> Result<Option<DMatrix<R>>> {
        let Some(xc) = &self.xc else {
            return Ok(None);
        };
        if !xc.is_meta() {
            return Ok(None);
        }
        let engine = self.engine(integrals)?;
        let anti = Self::anti_change(integrals, orbitals, o, y);
        Ok(xc
            .current_apply(engine, spin, &anti)
            .map(|f| Self::elements(integrals, orbitals, o, &f)))
    }
}
