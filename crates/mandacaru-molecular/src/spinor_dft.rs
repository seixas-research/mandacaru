//! Spinor (generalized, noncollinear) Kohn-Sham for molecules.
//!
//! A spinor state is one `2m x 2m` density matrix `D` in the orthonormal frame, alpha block first.
//! Its Pauli components `D_a = noncollinear::component(D, m, a)` give the charge `n` (`a = 0`) and the
//! magnetization `m_a` on the grid. LDA, PBE, PBE+rVV10 and the semilocal part of HSE06 are
//! evaluated on those four channels by the noncollinear gradient reduction
//! ([`mandacaru_models::noncollinear_xc`]): the collinear functional made exact for collinear states
//! and smooth at every node of `m`, with no frame and no axis; a meta-GGA (r2SCAN) by its
//! four-branch extension on the Pauli fields and kinetic densities
//! ([`mandacaru_models::noncollinear_meta`]).
//!
//! Everything else the molecular PAW Kohn-Sham energy holds (the core Hamiltonian, Hartree, the
//! PAW pair, one-body and core corrections) depends on the total density alone. So
//! [`spinor_response`] evaluates the restricted state `D_0 / 2` with [`super::dft`] and replaces
//! its exchange-correlation part:
//! `E = E[D_0 / 2] - E_xc[n/2, n/2] + E_xc[n_up, n_dn]`, `F_0 = F[D_0 / 2] - V[v_xc] + V[v_0]`,
//! `F_a = V[v_a]`, with `V[v]_ab = dv sum_x v phi_a phi_b`. LDA, PBE and their rVV10 forms reach
//! the Fock through the multiplicative potential alone. A meta-GGA (r2SCAN) also has, per channel,
//! the kinetic density `tau_a = 1/2 sum Re D_a grad phi . grad phi` and the product-rule density
//! gradient `grad n_a = 2 sum Re D_a phi grad phi` (the molecular scalar meta-GGA's own choice),
//! and its channel matrices carry
//! `1/2 v_tau grad phi . grad phi + F . (phi grad phi + grad phi phi)` as the scalar Fock does.
//! A screened hybrid (HSE06) keeps the restricted evaluation's frozen sphere terms (linear in
//! the charge) and replaces its exact exchange by that of the four spin blocks,
//! `-(a/2) sum_st tr(D_ts K[D_st])` (spin-flip blocks included), and adds the spheres' vector
//! polarization (`SpinTerms::vector_polarization`): the same function of the Pauli fields as the
//! grid's, on each sphere's radial fields, so its operators are the whole derivative of its energy
//! and the Fock stays the derivative of the whole energy (the local frame's cone at
//! every node of `m` had stalled the Au-Be HSE06 SCF). Its force contracts the occupied
//! spinors themselves (`molecular::paw::gradient::spinor_screened`), so it needs unit occupations.
//! A semilocal functional takes DFT+U; a screened hybrid with DFT+U raises by name.
use super::integrals::MolecularIntegrals;
use super::real::MolecularReal;
use crate::invalid;
use mandacaru_math::{storage::RealSamples, storage::SampleBlocks, Buffer, Result};
use mandacaru_models::{noncollinear, spin::SpinRep, xc};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// The energy and `2m x 2m` Fock of a spinor density.
pub struct SpinorEvaluation<R: MolecularReal = f64> {
    pub fock: Matrix<R>,
    pub energy: R,
    /// The exchange-correlation energy of the grid (the noncollinear gradient reduction, or its
    /// four-branch extension for a meta-GGA), without the spheres' polarization of a screened
    /// hybrid.
    pub xc: R,
    /// The Hartree energy (of the charge alone).
    pub hartree: R,
    pub hubbard_energy: Option<R>,
    pub hubbard_report: Option<Vec<super::hubbard::MolecularHubbardReport>>,
    /// The energy of each term, by slot (`models::term`).
    pub terms: mandacaru_models::term::Energies<R>,
    /// `dE_xc / dA` at fixed `D` (nonzero for a spinor meta-GGA with a partial core on the
    /// real-time path; zero otherwise).
    pub xc_current: [R; 3],
}

/// Checks whether the spinor Kohn-Sham calculation stays within the supported scope.
pub fn check<R: MolecularReal>(integrals: &MolecularIntegrals<R>, name: &str) -> Result<()> {
    mandacaru_models::functional(name)?;
    integrals.require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::Spinor)?;
    Ok(())
}

/// `n_c(x) = sum_ab M_c[a, b] phi_a(x) phi_b(x)` for real symmetric `matrices` (unclamped: a
/// magnetization channel takes either sign), one block of the grid each.
pub(crate) fn channel_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    matrices: &[DMatrix<R>],
) -> Result<Buffer<R>> {
    let (m, n) = (integrals.m(), integrals.grid.index.points());
    let mut out = integrals
        .context
        .allocate::<R>(mandacaru_math::product(&[matrices.len(), n])?)?;
    let block = n.min(SampleBlocks::BLOCK);
    super::dft::sample_blocks(
        integrals,
        0,
        mandacaru_math::product(&[matrices.len(), block, 8])?,
        |phi, w, _, count, _| {
            let mut values = vec![R::ZERO; matrices.len() * count];
            for (c, matrix) in matrices.iter().enumerate() {
                for i in 0..count {
                    let mut value = R::ZERO;
                    for a in 0..m {
                        let row: R = (0..m).map(|b| matrix[(a, b)] * phi[b * w + i]).sum::<R>();
                        value += phi[a * w + i] * row;
                    }
                    values[c * count + i] = value;
                }
            }
            Ok(values)
        },
        |t, values| {
            let (start, count) = (t * block, values.len() / matrices.len().max(1));
            for c in 0..matrices.len() {
                out.as_mut_slice()[c * n + start..c * n + start + count]
                    .copy_from_slice(&values[c * count..(c + 1) * count]);
            }
            Ok(())
        },
    )?;
    Ok(out)
}

/// `V[v]_ab = dv sum_x v(x) phi_a(x) phi_b(x)`, the matrix of a multiplicative potential.
pub(crate) fn local_matrix<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    v: &[R],
) -> Result<DMatrix<R>> {
    let (m, n) = (integrals.m(), integrals.grid.index.points());
    if v.len() != n {
        return Err(invalid("a local potential has one value per grid point"));
    }
    let dv = R::constant(integrals.grid.index.dv());
    let mut out = DMatrix::<R>::zeros(m, m);
    // Each block's dots, added to the matrix in block order (the serial loop's order).
    super::dft::sample_blocks(
        integrals,
        0,
        mandacaru_math::product(&[m, m + 1, 4])?,
        |phi, w, start, count, _| {
            let mut dots = Vec::with_capacity(m * (m + 1) / 2);
            for b in 0..m {
                for a in 0..=b {
                    dots.push(
                        (0..count)
                            .map(|i| phi[a * w + i] * phi[b * w + i] * v[start + i])
                            .sum::<R>(),
                    );
                }
            }
            Ok(dots)
        },
        |_, dots| {
            let mut k = 0;
            for b in 0..m {
                for a in 0..=b {
                    let dot = dots[k];
                    k += 1;
                    out[(a, b)] += dot * dv;
                    if a != b {
                        out[(b, a)] += dot * dv;
                    }
                }
            }
            Ok(())
        },
    )?;
    Ok(out)
}

/// A meta-GGA's kinetic densities (`[tau_0 | T]`) and product-rule gradients (`[channel][axis]
/// [n]`) of the four Pauli channels `channels` (real `m x m`), with the partial core in the charge
/// channel (its kinetic density, and its gradient by the grid, as the scalar's) when `core`: the
/// SCF's fields, and without the core a change of them.
pub(crate) fn meta_channels<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    channels: &[DMatrix<R>],
    gradients: &mandacaru_math::storage::RealSamples,
    core: bool,
) -> Result<(Buffer<R>, Buffer<R>)> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let complex: Vec<Matrix<R>> = channels
        .iter()
        .map(|c| c.map(|v| Complex::new(v, R::ZERO)))
        .collect();
    let mut tau = super::dft::kinetic_channels(integrals, &complex, gradients)?;
    let mut slopes = ctx.allocate::<R>(12 * n)?;
    for pair in 0..2 {
        let half = super::dft::grid_density_gradients(
            integrals,
            &complex[2 * pair..2 * pair + 2],
            gradients,
        )?;
        slopes.as_mut_slice()[6 * pair * n..6 * (pair + 1) * n].copy_from_slice(half.as_slice());
    }
    let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
    if let (true, Some(paw)) = (core, paw) {
        for k in 0..n {
            tau.as_mut_slice()[k] += R::constant(paw.core_tau.as_slice()[k]);
        }
        // The partial core is a float64 table of the setup: its grid derivative is the table's,
        // rounded once where it meets the density's gradient.
        let mut gradient = ctx.allocate::<f64>(n)?;
        for axis in 0..3 {
            xc::derivative(
                &integrals.grid,
                paw.core.as_slice(),
                axis,
                gradient.as_mut_slice(),
            )?;
            for k in 0..n {
                slopes.as_mut_slice()[axis * n + k] += R::constant(gradient.as_slice()[k]);
            }
        }
    }
    Ok((tau, slopes))
}

/// [`local_matrix`] of a meta-GGA channel: `dv sum_x [v phi_a phi_b + 1/2 v_tau grad phi_a . grad
/// phi_b + F . (phi_a grad phi_b + grad phi_a phi_b)]`, the derivative of the energy by the
/// channel's density matrix through `n`, `tau` and the product-rule gradient (`flux` is
/// `[axis][point]`).
pub(crate) fn meta_matrix<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    gradients: &mandacaru_math::storage::RealSamples,
    v: &[R],
    tau: &[R],
    flux: &[R],
) -> Result<DMatrix<R>> {
    let (m, n) = (integrals.m(), integrals.grid.index.points());
    if v.len() != n || tau.len() != n || flux.len() != 3 * n {
        return Err(invalid(
            "a meta-GGA channel has a potential, a kinetic potential and three fluxes per point",
        ));
    }
    let ctx = &integrals.context;
    let dv = R::constant(integrals.grid.index.dv());
    let half = R::constant(0.5);
    let mut out = DMatrix::<R>::zeros(m, m);
    let mut orbitals = SampleBlocks::<R>::new_in(ctx, &integrals.orthonormal_samples, m, n)?;
    let mut slopes = SampleBlocks::<R>::new_in(ctx, gradients, 3 * m, n)?;
    for start in (0..n).step_by(orbitals.block()) {
        let count = orbitals.load(start)?;
        slopes.load(start)?;
        let (phi, g, w) = (orbitals.values(), slopes.values(), orbitals.stride());
        for b in 0..m {
            for a in 0..=b {
                let mut dot = R::ZERO;
                for i in 0..count {
                    let k = start + i;
                    let mut value = v[k] * phi[a * w + i] * phi[b * w + i];
                    for axis in 0..3 {
                        let (ga, gb) = (g[(axis * m + a) * w + i], g[(axis * m + b) * w + i]);
                        value += half * tau[k] * ga * gb
                            + flux[axis * n + k] * (phi[a * w + i] * gb + ga * phi[b * w + i]);
                    }
                    dot += value;
                }
                out[(a, b)] += dot * dv;
                if a != b {
                    out[(b, a)] += dot * dv;
                }
            }
        }
    }
    Ok(out)
}

/// The imaginary-antisymmetric current matrix of a meta-GGA channel:
/// `F^j_ab = i dv sum_x weight . (phi_a grad phi_b - phi_b grad phi_a)` (returned as the real
/// antisymmetric matrix `C_ab` so `i C` is Hermitian; `weight` is `[axis][point]`, carrying the
/// `1/2` factor from `current_tau_derivatives`).
pub(crate) fn current_matrix<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    gradients: &mandacaru_math::storage::RealSamples,
    weights: &[R],
) -> Result<DMatrix<R>> {
    let (m, n) = (integrals.m(), integrals.grid.index.points());
    if weights.len() != 3 * n {
        return Err(invalid(
            "a meta-GGA current channel has three weights per point",
        ));
    }
    let ctx = &integrals.context;
    let dv = R::constant(integrals.grid.index.dv());
    let mut out = DMatrix::<R>::zeros(m, m);
    let mut orbitals = SampleBlocks::<R>::new_in(ctx, &integrals.orthonormal_samples, m, n)?;
    let mut slopes = SampleBlocks::<R>::new_in(ctx, gradients, 3 * m, n)?;
    for start in (0..n).step_by(orbitals.block()) {
        let count = orbitals.load(start)?;
        slopes.load(start)?;
        let (phi, g, w) = (orbitals.values(), slopes.values(), orbitals.stride());
        for a in 0..m {
            for b in 0..a {
                let mut value = R::ZERO;
                for i in 0..count {
                    let k = start + i;
                    for axis in 0..3 {
                        value += weights[axis * n + k]
                            * (phi[a * w + i] * g[(axis * m + b) * w + i]
                                - phi[b * w + i] * g[(axis * m + a) * w + i]);
                    }
                }
                out[(a, b)] += value * dv;
                out[(b, a)] -= value * dv;
            }
        }
    }
    Ok(out)
}
/// The spin-orbit term of the PAW setup of `integrals` in the orthonormal frame, `(I_2 x L)^T
/// h^SO (I_2 x L)` with the integrals' Loewdin transform, or `None` for a molecule without one. A PAW-LCAO supercell keeps
/// the term it folded from its crystal ([`crate::periodic::paw::PawSupercell`]).
pub fn spin_orbit_term<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<Option<DMatrix<Complex<R>>>> {
    if integrals.atomic.is_some() && integrals.paw_setup.is_none() {
        if let Some(term) = integrals.spin_orbit.get() {
            return Ok(term.clone());
        }
        let term = crate::atom_centered::spinor::spin_orbit_term(integrals)?;
        return Ok(integrals.spin_orbit.get_or_init(|| term).clone());
    }
    // A supercell holds its folded term already (a float64 table of the setup, joined once to the
    // scalar of the calculation).
    if let Some(source) = integrals.paw_supercell.as_ref() {
        return Ok(source.spin_orbit.as_ref().map(|term| (**term).clone()));
    }
    // A molecule's is formed once per integrals (the SCF, its final operator, the response and the
    // gradients all ask for it); an error is not kept, so a failed build is retried and raises again.
    if let Some(term) = integrals.spin_orbit.get() {
        return Ok(term.clone());
    }
    let term = molecular_spin_orbit_term(integrals)?;
    Ok(integrals.spin_orbit.get_or_init(|| term).clone())
}

fn molecular_spin_orbit_term<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<Option<DMatrix<Complex<R>>>> {
    let Some(setup) = integrals.paw_setup.as_ref() else {
        return Ok(None);
    };
    let Some(h) = setup.spin_orbit::<R>(&integrals.context, integrals.geometry.positions())? else {
        return Ok(None);
    };
    let lowdin = &integrals.lowdin;
    let (ao, m) = (lowdin.nrows(), lowdin.ncols());
    if h.shape() != (2 * ao, 2 * ao) {
        return Err(invalid(
            "the spin-orbit term does not match the basis of the integrals",
        ));
    }
    let l = lowdin.map(|v| Complex::new(v, R::ZERO));
    let mut out = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
    for s in 0..2 {
        for t in 0..2 {
            let block = h.view((s * ao, t * ao), (ao, ao));
            out.view_mut((s * m, t * m), (m, m))
                .copy_from(&(l.transpose() * block * &l));
        }
    }
    Ok(Some(out))
}

/// The energy and Fock of the spinor density `d` (`2m x 2m`, orthonormal frame) for `name`, with
/// the spin-orbit term `spin_orbit` ([`spin_orbit_term`]) as a fixed one-body operator when given.
pub fn spinor_response<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &Matrix<R>,
    name: &str,
    spin_orbit: Option<&Matrix<R>>,
) -> Result<SpinorEvaluation<R>> {
    if integrals.atomic.is_some() {
        check(integrals, name)?;
        return crate::atom_centered::spinor::evaluate(
            integrals,
            &crate::atom_centered::spinor::one_body(integrals)?,
            d,
            name,
        );
    }
    let shared = Shared::new(integrals, name)?;
    Ok(spinor_parts(integrals, d, name, spin_orbit, &shared)?.0)
}

/// What every evaluation of one functional on one geometry shares, built once per SCF rather
/// than per iteration: a meta-GGA's orbital gradients, a screened hybrid's pair integrals and the
/// isolated Poisson solver of the grid (its kernel is a transform of the padded box).
pub(crate) struct Shared<R: MolecularReal = f64> {
    pub(crate) gradients: Option<RealSamples>,
    pub(crate) screening: Option<super::dft::Screening<R>>,
    /// An evaluation holds it for its Hartree solve; evaluations of one `Shared` do not overlap.
    pub(crate) poisson: std::sync::Mutex<mandacaru_math::fft::Poisson<R>>,
}
impl<R: MolecularReal> Shared<R> {
    pub(crate) fn new(integrals: &MolecularIntegrals<R>, name: &str) -> Result<Self> {
        check(integrals, name)?;
        let gradients = mandacaru_models::functional(name)?
            .requires_tau
            .then(|| super::dft::orbital_gradients(integrals))
            .transpose()?;
        Ok(Self {
            gradients,
            screening: integrals.screening(name)?,
            poisson: std::sync::Mutex::new(mandacaru_math::fft::Poisson::<R>::isolated(
                &integrals.context,
                &integrals.grid,
            )?),
        })
    }
}

/// The Pauli-channel exchange-correlation potentials of a spinor density, frame terms included:
/// `v` (`4 n`) and, for a meta-GGA, `(v_tau, flux)` (`4 n`, `4 x 3 n`).
pub(crate) struct ChannelPotentials<R: MolecularReal = f64> {
    pub v: Buffer<R>,
    pub meta: Option<(Buffer<R>, Buffer<R>)>,
}

/// [`spinor_response`] and what its force needs: the grid fields of the charge (the valence of
/// `D_0 / 2` per spin, its Hartree potential, the charge channel's exchange-correlation
/// potentials) and the Pauli-channel exchange-correlation potentials. One loop over the spinor
/// terms (`crate::spinor_terms`).
pub(crate) fn spinor_parts<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &Matrix<R>,
    name: &str,
    spin_orbit: Option<&Matrix<R>>,
    shared: &Shared<R>,
) -> Result<(
    SpinorEvaluation<R>,
    super::dft::Fields<R>,
    ChannelPotentials<R>,
)> {
    spinor_parts_with(integrals, d, name, spin_orbit, shared, false, None)
}

/// [`spinor_parts`] on the real-time path: reads `Im D` for a meta-GGA's gauge-invariant kinetic
/// density `(\tilde{\tau}_0, \tilde{\mathbf{T}})` and current Fock operator, in the optional
/// uniform vector potential `field` (Bohr^-1).
pub(crate) fn spinor_parts_realtime<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &Matrix<R>,
    name: &str,
    spin_orbit: Option<&Matrix<R>>,
    shared: &Shared<R>,
    field: Option<[f64; 3]>,
) -> Result<SpinorEvaluation<R>> {
    if integrals.atomic.is_some() {
        // The atom-centered evaluation of the complex density: a functional enters through the
        // real part of each Pauli channel, the exact exchange and the shell terms through the
        // whole matrix, and the spin-orbit term is in the one-body operator. A meta-GGA would
        // need the current of the imaginary part in its kinetic density.
        let definition = mandacaru_models::functional(name)?;
        if definition.requires_tau {
            return Err(mandacaru_math::Error::Unsupported(
                "the real-time propagation of a spinor meta-GGA on the NAO basis needs the \
                 current of the complex spinor density in its kinetic density, which is not built"
                    .into(),
            ));
        }
        return crate::atom_centered::spinor::evaluate(
            integrals,
            &crate::atom_centered::spinor::one_body(integrals)?,
            d,
            name,
        );
    }
    Ok(spinor_parts_with(integrals, d, name, spin_orbit, shared, true, field)?.0)
}

fn spinor_parts_with<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &Matrix<R>,
    name: &str,
    spin_orbit: Option<&Matrix<R>>,
    shared: &Shared<R>,
    complex_density: bool,
    field: Option<[f64; 3]>,
) -> Result<(
    SpinorEvaluation<R>,
    super::dft::Fields<R>,
    ChannelPotentials<R>,
)> {
    if integrals.atomic.is_some() {
        return Err(mandacaru_math::Error::Unsupported(
            "the grid fields, forces and response of the spinor Kohn-Sham of the NAO basis are not implemented"
                .into(),
        ));
    }
    use crate::spinor_terms::{
        ConstantTerm, ExchangeTerm, HartreeTerm, HubbardTerm, OneBodyTerm, PauliXcTerm, SphereTerm,
        Spinor, SpinorFields,
    };
    use mandacaru_models::term::{Energies, EnergySlot, EnergyTerm, Matrices};
    let system = Spinor {
        integrals,
        h: integrals.kohn_sham_core(),
        name,
        shared,
        spin_orbit,
        complex_density,
        field,
    };
    let hubbard = HubbardTerm {
        report: std::cell::RefCell::new(None),
    };
    let terms: [&dyn EnergyTerm<Spinor<R>>; 7] = [
        &HartreeTerm,
        &PauliXcTerm,
        &OneBodyTerm,
        &SphereTerm,
        &hubbard,
        &ExchangeTerm,
        &ConstantTerm,
    ];
    let mut fields = SpinorFields::new(integrals, d)?;
    for term in terms {
        term.fields(&system, d, &mut fields)?;
    }
    let mut energies = Energies::default();
    let mut matrices = Matrices::new::<Spinor<R>>(1);
    for term in terms {
        term.matrices(&system, d, &fields, &mut energies, &mut matrices)?;
    }
    let fock = matrices
        .sum(0)
        .ok_or_else(|| invalid("a spinor evaluation without a Fock matrix"))?;
    let xc_current = fields.xc_current;
    let (fields, pauli) = fields.into_parts(integrals)?;
    Ok((
        SpinorEvaluation {
            fock,
            energy: energies.total(),
            xc: pauli.energy,
            hartree: energies.get(EnergySlot::Hartree).unwrap_or(R::ZERO),
            hubbard_energy: energies.get(EnergySlot::Hubbard),
            hubbard_report: hubbard.report.into_inner(),
            terms: energies,
            xc_current,
        },
        fields,
        ChannelPotentials {
            v: pauli.potentials,
            meta: pauli.meta,
        },
    ))
}

/// The Fermi-Dirac width (Hartree) of the smeared run that settles an integer-occupation spinor SCF
/// which did not converge ([`MolecularIntegrals::spinor_kohn_sham`]).
const SETTLING_WIDTH: f64 = 2e-3;

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// Spinor Kohn-Sham with `electrons` in one `2m x 2m` set of orbitals (the `ghf` state shape
    /// with a functional). One start, the core guess (the orbitals of the core Hamiltonian with the
    /// spin-orbit term), run through the SCF iteration [`MolecularIntegrals::iterate_start`] shared with
    /// restricted and unrestricted Kohn-Sham.
    pub fn spinor_kohn_sham(
        &self,
        functional: &str,
        electrons: usize,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField<R>> {
        let plain = self.spinor_kohn_sham_from(functional, electrons, options, None)?;
        if plain.converged {
            return Ok(plain);
        }
        self.settled_by_smearing(functional, electrons, options, None, plain)
    }
    /// The state an integer-occupation spinor SCF that did not converge reaches from the density of
    /// a lightly smeared run: an open shell of a heavy atom (a hole among the near-degenerate
    /// spin-orbit sublevels of a p shell, whose orientation is a flat mode) leaves the plain
    /// iteration creeping along it, while the ensemble of width [`SETTLING_WIDTH`] converges in a
    /// few steps to the neighborhood of the same state. Its density starts the integer run, which
    /// then only has to refine it. `plain`, the run that did not converge, is returned when this
    /// does not converge either (the state of every earlier release).
    fn settled_by_smearing(
        &self,
        functional: &str,
        electrons: usize,
        options: &super::scf::ScfOptions,
        start: Option<Matrix<R>>,
        plain: super::scf::MeanField<R>,
    ) -> Result<super::scf::MeanField<R>> {
        let smeared = self.spinor_kohn_sham_solve(
            functional,
            electrons,
            options,
            start,
            None,
            Some((
                mandacaru_math::smearing::Smearing::FermiDirac,
                SETTLING_WIDTH,
            )),
            super::MultigridScf::Off,
        )?;
        if !smeared.converged {
            return Ok(plain);
        }
        let refined = self.spinor_kohn_sham_from(
            functional,
            electrons,
            options,
            Some(smeared.densities[0].clone()),
        )?;
        Ok(if refined.converged {
            let mut refined = refined;
            refined.raised.multigrid = plain.raised.multigrid.as_ref().map(|note| {
                super::scf::MultigridNote::not_run(note.mode, super::multigrid::SETTLED)
            });
            refined
        } else {
            plain
        })
    }
    /// Validate per-atom initial moment vectors and return their Euclidean lengths.
    pub(crate) fn validate_moment_vectors(&self, moments: &[[f64; 3]]) -> Result<Vec<f64>> {
        let atoms = self.geometry.numbers().len();
        if moments.len() != atoms || moments.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid(
                "noncollinear initial moments need one finite vector per atom",
            ));
        }
        Ok(moments
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .collect())
    }
    /// Rotate collinear spin densities `(p_up, p_dn)` into a `2m x 2m` spinor density matrix
    /// aligned along per-atom `moments` (with precomputed `lengths`).
    pub(crate) fn rotate_collinear_density_to_spinor(
        &self,
        p_up: &Matrix<R>,
        p_dn: &Matrix<R>,
        moments: &[[f64; 3]],
        lengths: &[f64],
    ) -> Matrix<R> {
        let atoms = self.geometry.numbers().len();
        let m = self.m();
        // The atom of each Loewdin function: the one holding most of its weight (a choice among
        // atoms: made on the widened weights).
        let lowdin = &self.lowdin;
        let directions: Vec<[f64; 3]> = (0..m)
            .map(|j| {
                let mut weights = vec![0f64; atoms];
                for (mu, orbital) in self.basis.orbitals.iter().enumerate() {
                    weights[orbital.atom] += lowdin[(mu, j)].widen().powi(2);
                }
                let atom = (0..atoms)
                    .max_by(|&a, &b| weights[a].total_cmp(&weights[b]))
                    .unwrap_or(0);
                let length = lengths[atom];
                if length > 0. {
                    moments[atom].map(|v| v / length)
                } else {
                    [0.; 3]
                }
            })
            .collect();
        let (p, pm) = (p_up + p_dn, p_up - p_dn);
        // m_k = (W_k P_m + P_m W_k) / 2, W_k = diag of the k-th direction component.
        let channel = |k: usize| {
            Matrix::<R>::from_fn(m, m, |a, b| {
                pm[(a, b)]
                    * Complex::new(
                        R::constant(0.5 * (directions[a][k] + directions[b][k])),
                        R::ZERO,
                    )
            })
        };
        let (mx, my, mz) = (channel(0), channel(1), channel(2));
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut start = Matrix::<R>::zeros(2 * m, 2 * m);
        start
            .view_mut((0, 0), (m, m))
            .copy_from(&((&p + &mz) * half));
        start
            .view_mut((m, m), (m, m))
            .copy_from(&((&p - &mz) * half));
        let off = (&mx - &my * Complex::new(R::ZERO, R::ONE)) * half;
        start.view_mut((0, m), (m, m)).copy_from(&off);
        start.view_mut((m, 0), (m, m)).copy_from(&off.adjoint());
        start
    }
    /// Spinor Kohn-Sham from a noncollinear start: one moment vector per atom (Bohr magneton).
    /// Collinear unrestricted Kohn-Sham runs first with the moments' lengths (the scalar part of
    /// a spin-orbit dataset), then each Loewdin function's share of its magnetization is turned
    /// to its atom's direction and the spinor SCF starts from that density (its first
    /// diagonalization makes it a projector). Without a spin-orbit term the collinear solution is
    /// a stable fixed point of the spinor SCF, so a noncollinear state is reached only from such
    /// a start.
    pub fn spinor_kohn_sham_noncollinear(
        &self,
        functional: &str,
        charge: i32,
        moments: &[[f64; 3]],
        electrons: Option<usize>,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField<R>> {
        self.spinor_kohn_sham_noncollinear_inner(
            functional,
            charge,
            moments,
            electrons,
            options,
            None,
            super::occupation::DEFAULT_WIDTH,
            super::MultigridScf::Off,
        )
    }
    /// [`Self::spinor_kohn_sham_noncollinear_with_smearing`] (or without smearing) with an
    /// explicit integration-grid strategy for the collinear start.
    #[allow(clippy::too_many_arguments)]
    pub fn spinor_kohn_sham_noncollinear_multigrid(
        &self,
        functional: &str,
        charge: i32,
        moments: &[[f64; 3]],
        electrons: Option<usize>,
        smearing: Option<(mandacaru_math::smearing::Smearing, f64)>,
        options: &super::scf::ScfOptions,
        multigrid: super::MultigridScf,
    ) -> Result<super::scf::MeanField<R>> {
        self.spinor_kohn_sham_noncollinear_inner(
            functional,
            charge,
            moments,
            electrons,
            options,
            smearing,
            super::occupation::DEFAULT_WIDTH,
            multigrid,
        )
    }
    /// Spinor Kohn-Sham from a noncollinear start with `smearing` ensemble occupations at
    /// `width` Hartree.
    pub fn spinor_kohn_sham_noncollinear_with_smearing(
        &self,
        functional: &str,
        charge: i32,
        moments: &[[f64; 3]],
        electrons: Option<usize>,
        smearing: mandacaru_math::smearing::Smearing,
        width: f64,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField<R>> {
        self.spinor_kohn_sham_noncollinear_inner(
            functional,
            charge,
            moments,
            electrons,
            options,
            Some((smearing, width)),
            super::occupation::DEFAULT_WIDTH,
            super::MultigridScf::Off,
        )
    }
    /// [`Self::spinor_kohn_sham_noncollinear_with_smearing`] with the collinear stage at its own
    /// Fermi-Dirac width `start_width`: a wide one spreads an open shell's last electrons over the
    /// degenerate orbitals, so the spinor stage starts from a nearly spherical shell instead of
    /// the real orbital the collinear stage happened to settle in.
    pub fn spinor_kohn_sham_noncollinear_wide_start(
        &self,
        functional: &str,
        charge: i32,
        moments: &[[f64; 3]],
        electrons: Option<usize>,
        (smearing, width): (mandacaru_math::smearing::Smearing, f64),
        start_width: f64,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField<R>> {
        self.spinor_kohn_sham_noncollinear_inner(
            functional,
            charge,
            moments,
            electrons,
            options,
            Some((smearing, width)),
            start_width,
            super::MultigridScf::Off,
        )
    }
    fn spinor_kohn_sham_noncollinear_inner(
        &self,
        functional: &str,
        charge: i32,
        moments: &[[f64; 3]],
        electrons: Option<usize>,
        options: &super::scf::ScfOptions,
        smearing: Option<(mandacaru_math::smearing::Smearing, f64)>,
        collinear_width: f64,
        multigrid: super::MultigridScf,
    ) -> Result<super::scf::MeanField<R>> {
        // The atom-centered engine sweeps the wedge of its point group in the spinor stage (a
        // state that is not invariant is swept whole); the grid route has no projection.
        if self.atomic.is_none() {
            options.refuse_symmetrize("noncollinear spinor Kohn-Sham")?;
        }
        // The collinear start stage never projects: a start that carries moments is not
        // invariant under every operation of the geometry, and a projection would erase them.
        let staged = super::scf::ScfOptions {
            symmetrize: false,
            ..options.clone()
        };
        let lengths = self.validate_moment_vectors(moments)?;
        let particles = self.particles_from_moments(charge, &lengths, electrons)?;
        // Both stages take an explicit mode; the run log reports the spinor stage.
        let collinear = self.collinear_kohn_sham_solve(
            functional,
            particles,
            true,
            &staged,
            ("fermi-dirac", collinear_width),
            (None, None),
            match multigrid {
                super::MultigridScf::Auto => super::MultigridScf::Off,
                other => other,
            },
        )?;
        let start = self.rotate_collinear_density_to_spinor(
            &collinear.densities[0],
            &collinear.densities[1],
            moments,
            &lengths,
        );
        let plain = self.spinor_kohn_sham_solve(
            functional,
            particles[0] + particles[1],
            options,
            Some(start.clone()),
            None,
            smearing,
            multigrid,
        )?;
        if plain.converged || smearing.is_some() {
            return Ok(plain);
        }
        self.settled_by_smearing(
            functional,
            particles[0] + particles[1],
            options,
            Some(start),
            plain,
        )
    }
    /// Spinor Kohn-Sham with ensemble occupations at `width` Hartree (`U3`).
    pub fn spinor_kohn_sham_smeared(
        &self,
        functional: &str,
        electrons: usize,
        width: f64,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField<R>> {
        self.spinor_kohn_sham_with_smearing(
            functional,
            electrons,
            mandacaru_math::smearing::Smearing::FermiDirac,
            width,
            options,
        )
    }
    /// Spinor Kohn-Sham with `smearing` ensemble occupations at `width` Hartree.
    pub fn spinor_kohn_sham_with_smearing(
        &self,
        functional: &str,
        electrons: usize,
        smearing: mandacaru_math::smearing::Smearing,
        width: f64,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField<R>> {
        if !width.is_finite() || width <= 0. {
            return Err(invalid("the smearing width must be positive and finite"));
        }
        self.spinor_kohn_sham_solve(
            functional,
            electrons,
            options,
            None,
            None,
            Some((smearing, width)),
            super::MultigridScf::Off,
        )
    }
    /// Spinor Kohn-Sham with an explicit integration-grid strategy: `multigrid` cascadic or
    /// V-cycle start on the level-0 grid (`off` and `auto` are the single-level SCF), `smearing`
    /// as `(scheme, width in Hartree)`.
    pub fn spinor_kohn_sham_multigrid(
        &self,
        functional: &str,
        electrons: usize,
        smearing: Option<(mandacaru_math::smearing::Smearing, f64)>,
        options: &super::scf::ScfOptions,
        multigrid: super::MultigridScf,
    ) -> Result<super::scf::MeanField<R>> {
        if let Some((_, width)) = smearing {
            if !width.is_finite() || width <= 0. {
                return Err(invalid("the smearing width must be positive and finite"));
            }
        }
        let plain = self.spinor_kohn_sham_solve(
            functional, electrons, options, None, None, smearing, multigrid,
        )?;
        if plain.converged || smearing.is_some() {
            return Ok(plain);
        }
        self.settled_by_smearing(functional, electrons, options, None, plain)
    }
    /// Restarts a converged spinor Kohn-Sham calculation from `ground_state` under an optional
    /// `2m x 2m` Hermitian one-body potential shift, holding `electrons` and optional `width` fixed.
    pub fn spinor_kohn_sham_shifted(
        &self,
        functional: &str,
        ground_state: &super::scf::MeanField<R>,
        shift: Option<&Matrix<R>>,
        width: Option<f64>,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField<R>> {
        if ground_state.method != SpinRep::Spinor || !ground_state.converged {
            return Err(invalid(
                "spinor_kohn_sham_shifted needs a converged spinor Kohn-Sham reference",
            ));
        }
        let m2 = 2 * self.m();
        if let Some(s) = shift {
            if s.shape() != (m2, m2) {
                return Err(invalid("spinor shift operator must have shape (2m, 2m)"));
            }
        }
        let electrons = ground_state.particles[0] + ground_state.particles[1];
        let eff_width = width
            .or(ground_state.smearing_width.map(|w| w.widen()))
            .map(|w| (mandacaru_math::smearing::Smearing::FermiDirac, w));
        self.spinor_kohn_sham_solve(
            functional,
            electrons,
            options,
            Some(ground_state.densities[0].clone()),
            shift,
            eff_width,
            super::MultigridScf::Off,
        )
    }
    /// Spinor Kohn-Sham from the default starts, or from the orbitals of the Fock matrix of
    /// `density` (a `2m x 2m` start density) when one is given.
    fn spinor_kohn_sham_from(
        &self,
        functional: &str,
        electrons: usize,
        options: &super::scf::ScfOptions,
        density: Option<Matrix<R>>,
    ) -> Result<super::scf::MeanField<R>> {
        self.spinor_kohn_sham_solve(
            functional,
            electrons,
            options,
            density,
            None,
            None,
            super::MultigridScf::Off,
        )
    }
    /// Spinor Kohn-Sham started from `density` (a `2m x 2m` density matrix in the frame of
    /// [`super::scf::MeanField::densities`]): the first orbitals are those of its Fock matrix and
    /// are filled by the aufbau rule, so a density of an excited hole is a start and not a
    /// constraint.
    pub fn spinor_kohn_sham_from_density(
        &self,
        functional: &str,
        electrons: usize,
        options: &super::scf::ScfOptions,
        density: &Matrix<R>,
    ) -> Result<super::scf::MeanField<R>> {
        self.spinor_kohn_sham_from(functional, electrons, options, Some(density.clone()))
    }
    /// Evaluates the `2m x 2m` spinor Fock matrix and energy at `density`.
    pub(crate) fn spinor_kohn_sham_fock(
        &self,
        functional: &str,
        density: &Matrix<R>,
    ) -> Result<(Matrix<R>, R)> {
        check(self, functional)?;
        if self.atomic.is_some() {
            let e = crate::atom_centered::spinor::evaluate(
                self,
                &crate::atom_centered::spinor::one_body(self)?,
                density,
                functional,
            )?;
            return Ok((e.fock, e.energy));
        }
        let spin_orbit = spin_orbit_term(self)?;
        let shared = Shared::new(self, functional)?;
        let e = spinor_parts(self, density, functional, spin_orbit.as_ref(), &shared)?.0;
        Ok((e.fock, e.energy))
    }
    /// The eigenpairs of a spinor Fock matrix: through the double-group blocks of the
    /// atom-centered engine when its group is on, the plain eigensolver otherwise.
    fn spinor_eigen(&self, f: Matrix<R>) -> Result<(Vec<R>, Matrix<R>)> {
        super::scf::solve_fock(f, |f| match self.atomic.as_ref() {
            Some(engine) if f.nrows() == 2 * self.m() => engine.spinor_eigen(f, &self.lowdin),
            _ => mandacaru_math::linalg::eigen(f),
        })
    }
    fn spinor_kohn_sham_solve(
        &self,
        functional: &str,
        electrons: usize,
        options: &super::scf::ScfOptions,
        density: Option<Matrix<R>>,
        shift: Option<&Matrix<R>>,
        smearing: Option<(mandacaru_math::smearing::Smearing, f64)>,
        multigrid: super::MultigridScf,
    ) -> Result<super::scf::MeanField<R>> {
        match self.atomic.as_ref() {
            Some(engine) if options.symmetrize => {
                // The exchange-correlation sweeps the wedge of the point group (double group and
                // time reversal included) while the state is invariant.
                engine.enable_group(crate::atom_centered::groups::GROUP_TOLERANCE);
            }
            Some(engine) => engine.disable_group(),
            None => options.refuse_symmetrize("spinor Kohn-Sham")?,
        }
        if self.paw_supercell.is_some() {
            if density.is_some() || shift.is_some() {
                return Err(mandacaru_math::Error::Unsupported(
                    "shifted or restarted spinor Kohn-Sham SCF on a PAW-LCAO supercell is not implemented"
                        .into(),
                ));
            }
            let (scheme, width) = match smearing {
                Some((s, w)) => (s.name(), w),
                None => ("fermi-dirac", super::occupation::DEFAULT_WIDTH),
            };
            let mut out = R::supercell_spinor_kohn_sham(
                self,
                functional,
                electrons,
                options,
                (scheme, width),
            )?;
            out.raised.multigrid = super::dft::multigrid_name(multigrid).map(|mode| {
                super::scf::MultigridNote::not_run(mode, super::multigrid::NO_HIERARCHY)
            });
            return Ok(out);
        }
        check(self, functional)?;
        if let Some((_, w)) = smearing {
            if !w.is_finite() || w <= 0. {
                return Err(invalid("the smearing width must be positive and finite"));
            }
        }
        let m = self.m();
        if electrons == 0
            || electrons > 2 * m
            || options.max_iterations == 0
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
        {
            return Err(invalid(
                "invalid spinor Kohn-Sham occupation, iteration budget or tolerance",
            ));
        }
        self.context.run(|| {
            let ctx = &self.context;
            let workspace = ctx.reserve(
                mandacaru_math::product(&[2 * m, 2 * m, 16, 160])?
                    .checked_add(mandacaru_math::product(&[options.max_iterations, 128, 4])?)
                    .ok_or(mandacaru_math::Error::Overflow)?,
            )?;
            let core_h = self.kohn_sham_core();
            let mut h = Matrix::<R>::zeros(2 * m, 2 * m);
            h.view_mut((0, 0), (m, m)).copy_from(&core_h);
            h.view_mut((m, m), (m, m)).copy_from(&core_h);
            // The spin-orbit term, built once: a fixed one-body operator of every iteration.
            let spin_orbit = spin_orbit_term(self)?;
            if let Some(so) = &spin_orbit {
                h += so;
            }
            let atomic_h = self.atomic.is_some().then(|| h.clone());
            let (core_levels, core) = mandacaru_math::linalg::eigen(h)?;
            let shared = if self.atomic.is_some() {
                None
            } else {
                Some(Shared::new(self, functional)?)
            };
            let evaluate = |d: &Matrix<R>| -> Result<SpinorEvaluation<R>> {
                let mut e = match (atomic_h.as_ref(), shared.as_ref()) {
                    (Some(h), _) => crate::atom_centered::spinor::evaluate(self, h, d, functional)?,
                    (None, Some(shared)) => {
                        spinor_parts(self, d, functional, spin_orbit.as_ref(), shared)?.0
                    }
                    _ => return Err(invalid("a spinor evaluation without its shared state")),
                };
                if let Some(sh) = shift {
                    e.fock += sh;
                    e.energy += (d * sh).trace().re;
                }
                Ok(e)
            };
            // One start: the orbitals of the core Hamiltonian (with the spin-orbit term), or of the
            // Fock matrix of the given density. A second start with the frontier spinors turned in
            // spin space was tried beside it and removed: it never gave the lower state (15 cells)
            // and on Au-Be it did not converge in 600 iterations.
            let (mut start, mut start_levels) = match &density {
                Some(d) => {
                    let (levels, orbitals) =
                        self.spinor_eigen(self.fock_hermitian(evaluate(d)?.fock))?;
                    (orbitals, levels)
                }
                None => (core, core_levels),
            };
            // Cascadic or V-cycle on the level-0 engine, from the core or the given start (see
            // `crate::multigrid`). Explicit modes only: `auto` keeps a spinor run single-level.
            let requested = super::dft::multigrid_name(multigrid);
            let blocked = if self.atomic.is_none() {
                Some(super::multigrid::NO_HIERARCHY)
            } else if self.basis.atomic_grid.unwrap_or(0) == 0 {
                Some(super::multigrid::NO_COARSER_GRID)
            } else {
                None
            };
            let mut note = requested
                .zip(blocked)
                .map(|(mode, why)| super::scf::MultigridNote::not_run(mode, why));
            let mg_mode = requested.filter(|_| blocked.is_none());
            if let (Some(name), Some(h_atomic)) = (mg_mode, atomic_h.as_ref()) {
                let coarse =
                    crate::atom_centered::kohn_sham::build_coarse_engine(self, options.symmetrize)?;
                let (mut target_builds, mut coarse_builds) = (0, 0);
                let outcome = self.multigrid(
                    multigrid,
                    &[(vec![start.clone()], vec![start_levels.clone()])],
                    &crate::multigrid::Channels {
                        electrons: &[electrons],
                        smearing: smearing.map(|(scheme, _)| scheme),
                        width: smearing.map_or(super::occupation::DEFAULT_WIDTH, |(_, w)| w),
                        degeneracy: 1.,
                        every_start: false,
                    },
                    options,
                    None,
                    |d: &[Matrix<R>]| {
                        coarse_builds += 1;
                        let mut e = crate::atom_centered::spinor::evaluate_on_engine(
                            self, &coarse, h_atomic, &d[0], functional,
                        )?;
                        if let Some(sh) = shift {
                            e.fock += sh;
                            e.energy += (&d[0] * sh).trace().re;
                        }
                        Ok((vec![e.fock], e.energy))
                    },
                    |d: &[Matrix<R>]| {
                        target_builds += 1;
                        let e = evaluate(&d[0])?;
                        let hubbard = e.hubbard_energy.zip(e.hubbard_report);
                        Ok((vec![e.fock], e.energy, (e.hartree, e.xc, hubbard)))
                    },
                    |f| self.spinor_eigen(self.fock_hermitian(f)),
                )?;
                drop(coarse);
                let stalled = multigrid == super::MultigridScf::VCycle
                    && matches!(outcome, super::multigrid::Outcome::Warm(..));
                let hybrid = mandacaru_models::functional(functional)?
                    .screened_exchange
                    .is_some();
                note = Some(super::scf::MultigridNote {
                    mode: name,
                    target: target_builds,
                    coarse: coarse_builds,
                    reason: super::multigrid::reason(stalled, hybrid),
                });
                match outcome {
                    crate::multigrid::Outcome::Warm(c, levels) => {
                        if let (Some(c), Some(l)) =
                            (c.into_iter().next(), levels.into_iter().next())
                        {
                            start = c;
                            start_levels = l;
                        }
                    }
                    crate::multigrid::Outcome::Converged(cycle) => {
                        let fractional = !cycle
                            .occupations
                            .iter()
                            .all(|f| super::occupation::is_integer(f));
                        let (eh, exc, hubbard_data) = cycle.parts;
                        let candidate = super::scf::Candidate {
                            energy: cycle.energy,
                            converged: true,
                            history: cycle.history,
                            coefficients: cycle.coefficients,
                            densities: cycle.densities,
                            energies: cycle.levels,
                            unstable_pair: None,
                            occupations: fractional.then_some(cycle.occupations),
                            aufbau_inversion: None,
                            entropy: cycle.entropy,
                        };
                        let mut out = self.finish(
                            SpinRep::Spinor,
                            [electrons.div_ceil(2), electrons / 2],
                            options,
                            candidate,
                            workspace,
                            Some((functional, eh, exc)),
                            hubbard_data,
                            None,
                            None,
                        )?;
                        out.smearing_width = smearing.map(|(_, w)| R::constant(w));
                        out.raised.multigrid = note;
                        return Ok(out);
                    }
                }
            }
            let level_buf = [start_levels];
            let filling = smearing.map(|(scheme, w)| super::dft::Filling {
                levels: &level_buf,
                width: w,
                degeneracy: 1.,
                smearing: scheme,
                density_mixing: None,
            });
            // A cold start runs on the linearized sphere terms until it settles; one from a given
            // density has the exact ones from the first iteration.
            let _cold = if density.is_none() {
                self.defer_sphere_terms()
            } else {
                None
            };
            let run = self.iterate_start(&[start], &[electrons], filling, options, None, |d| {
                let e = evaluate(&d[0])?;
                Ok((vec![e.fock], e.energy))
            })?;
            let (c, d, history, converged) =
                (run.coefficients, run.densities, run.history, run.converged);
            let value = evaluate(&d[0])?;
            let (energies, _) = self.spinor_eigen(self.fock_hermitian(value.fock.clone()))?;
            let column_levels: Vec<R> = (0..c[0].ncols())
                .map(|j| (c[0].column(j).adjoint() * &value.fock * c[0].column(j))[(0, 0)].re)
                .collect();
            let inversion = if smearing
                .is_some_and(|(s, _)| s == mandacaru_math::smearing::Smearing::MethfesselPaxton)
            {
                None
            } else {
                // The levels of a float32 calculation are known to its rounding unit times the
                // energy scale, so the margin is never below that.
                let scale = column_levels.iter().fold(R::ZERO, |s, l| s.larger(l.mag()));
                let margin = R::constant(super::scf::AUFBAU_TOLERANCE)
                    .larger(R::SCF_ENERGY_ULPS * R::EPS * scale);
                super::occupation::non_aufbau(&column_levels, &run.occupations[0], margin)
                    .map(|(i, a)| column_levels[i] - column_levels[a])
            };
            let mut order: Vec<usize> = (0..column_levels.len()).collect();
            order.sort_by(|&a, &b| column_levels[a].total_order(column_levels[b]));
            let ordered: Vec<R> = order.into_iter().map(|j| run.occupations[0][j]).collect();
            let fractional = !super::occupation::is_integer(&ordered);
            let candidate = super::scf::Candidate {
                energy: value.energy,
                converged,
                history,
                coefficients: c,
                densities: d,
                energies: vec![energies],
                unstable_pair: None,
                occupations: fractional.then_some(vec![ordered]),
                aufbau_inversion: inversion,
                entropy: run.entropy,
            };
            let hubbard_data = value.hubbard_energy.zip(value.hubbard_report);
            let (eh, exc) = (value.hartree, value.xc);
            let mut out = self.finish(
                SpinRep::Spinor,
                [electrons.div_ceil(2), electrons / 2],
                options,
                candidate,
                workspace,
                Some((functional, eh, exc)),
                hubbard_data,
                None,
                None,
            )?;
            out.smearing_width = smearing.map(|(_, w)| R::constant(w));
            out.raised.multigrid = note;
            Ok(out)
        })
    }
}

/// The magnetization channels' explicit exchange-correlation gradient at fixed AO-frame densities
/// `D_a,ao = L Re(D_a) L^T` (`a = 1, 2, 3`): `dE/dR_X = -2 sum_a sum_{mu in X, nu} D_a,ao[mu, nu]
/// dv sum_k grad chi_mu(k) (O_a chi_nu)(k)` (`3 x atoms`, atom-major), with `O_a` the channel's
/// operator on the grid: `v_a`, and for a meta-GGA `- 1/2 D (v_tau,a D) + F_a . D - D (F_a .)`
/// with `D` the grid derivative (the scalar contraction's `kinetic_density_action` and
/// `density_gradient_action`). The charge channel is the shared contraction's, with channel 0.
pub(super) fn magnetization_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &Matrix<R>,
    potentials: &ChannelPotentials<R>,
) -> Result<Vec<R>> {
    let (n, m) = (integrals.grid.index.points(), integrals.m());
    let ao = integrals.basis.orbitals.len();
    let atoms = integrals.geometry.numbers().len();
    let positions = integrals.geometry.positions();
    let dv = R::constant(integrals.grid.index.dv());
    let l = &integrals.lowdin;
    let ctx = &integrals.context;
    let mut out = vec![R::ZERO; 3 * atoms];
    let owner: Vec<usize> = (0..ao)
        .map(|mu| {
            let center = integrals.basis.orbitals[mu].center;
            let gap = |a: usize| {
                (0..3)
                    .map(|k| (positions[a][k] - center[k]).powi(2))
                    .sum::<f64>()
            };
            (0..atoms)
                .min_by(|&a, &b| gap(a).total_cmp(&gap(b)))
                .unwrap_or(0)
        })
        .collect();
    // chi_nu(k) for every AO function, and T_a = D_a,ao chi (ao x n) per channel.
    let _memory = ctx.reserve(mandacaru_math::product(&[4 * ao, n, 8])?)?;
    let mut samples = vec![R::ZERO; ao * n];
    let mut row = ctx.allocate::<R>(n)?;
    for nu in 0..ao {
        integrals.samples.read_range(nu * n, row.as_mut_slice())?;
        samples[nu * n..(nu + 1) * n].copy_from_slice(row.as_slice());
    }
    let mut weighted = vec![vec![R::ZERO; ao * n]; 3];
    let mut field = vec![R::ZERO; n];
    let (mut slope, mut product, mut derivative) =
        (vec![R::ZERO; n], vec![R::ZERO; n], vec![R::ZERO; n]);
    for a in 1..4 {
        let channel = noncollinear::component(d, m, a).map(|v| v.re);
        let dao = l * ((&channel + channel.transpose()) * R::constant(0.5)) * l.transpose();
        let v = &potentials.v.as_slice()[a * n..(a + 1) * n];
        for mu in 0..ao {
            // u_mu = sum_nu D_a,ao[mu, nu] chi_nu, then O_a u_mu.
            field.fill(R::ZERO);
            for nu in 0..ao {
                let c = dao[(mu, nu)];
                if c != R::ZERO {
                    for (k, t) in field.iter_mut().enumerate() {
                        *t += c * samples[nu * n + k];
                    }
                }
            }
            if field.iter().all(|&u| u == R::ZERO) {
                continue;
            }
            let target = &mut weighted[a - 1][mu * n..(mu + 1) * n];
            for k in 0..n {
                target[k] = v[k] * field[k];
            }
            if let Some((kinetic, flux)) = &potentials.meta {
                let tau = &kinetic.as_slice()[a * n..(a + 1) * n];
                for axis in 0..3 {
                    let w = &flux.as_slice()[(3 * a + axis) * n..(3 * a + axis + 1) * n];
                    xc::derivative(&integrals.grid, &field, axis, &mut slope)?;
                    for k in 0..n {
                        product[k] = tau[k] * slope[k];
                    }
                    xc::derivative(&integrals.grid, &product, axis, &mut derivative)?;
                    for k in 0..n {
                        target[k] += w[k] * slope[k] - R::constant(0.5) * derivative[k];
                        product[k] = w[k] * field[k];
                    }
                    xc::derivative(&integrals.grid, &product, axis, &mut derivative)?;
                    for k in 0..n {
                        target[k] -= derivative[k];
                    }
                }
            }
        }
    }
    for mu in 0..ao {
        let orbital = &integrals.basis.orbitals[mu];
        let x = owner[mu];
        for k in 0..n {
            let s: R = (0..3).map(|a| weighted[a][mu * n + k]).sum::<R>();
            if s == R::ZERO {
                continue;
            }
            // The basis function's gradient is a table of the geometry, rounded once.
            let g = orbital.gradient(integrals.grid.point(k));
            for axis in 0..3 {
                out[3 * x + axis] -= R::constant(2.) * dv * R::constant(g[axis]) * s;
            }
        }
    }
    Ok(out)
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The analytic gradient `dE/dR` (`3 x atoms`) of a converged spinor Kohn-Sham state
    /// ([`Self::spinor_kohn_sham`]): the shared PAW contraction of the charge (pseudo-orbitals of
    /// `Re(D_0)`, the W of the full spinor Fock, the exchange-correlation potential `v_0`), plus
    /// the magnetization channels' explicit term and the spin-orbit term's
    /// (`Setup::spin_orbit_gradient`). LDA, PBE, PBE+rVV10, r2SCAN and HSE06.
    pub fn spinor_gradient(
        &self,
        state: &super::scf::MeanField<R>,
    ) -> Result<super::forces::Gradient<R>> {
        let name = state
            .functional
            .as_deref()
            .filter(|_| state.method == SpinRep::Spinor)
            .ok_or_else(|| invalid("a spinor gradient needs a spinor Kohn-Sham state"))?;
        let d = state
            .densities
            .first()
            .ok_or_else(|| invalid("a spinor state holds one density"))?;
        self.spinor_gradient_of(d, name, state.electronic_energy)
    }

    /// [`Self::spinor_gradient`] of a stationary spinor density `d` (orthonormal frame, `2m x 2m`)
    /// with electronic energy `energy`: the same checks (it must reproduce `energy` and be
    /// stationary), for a state that is not a `MeanField` of this crate (an embedded collinear
    /// one in the tests).
    #[doc(hidden)]
    pub fn spinor_gradient_of(
        &self,
        d: &Matrix<R>,
        name: &str,
        energy: R,
    ) -> Result<super::forces::Gradient<R>> {
        use super::paw_forces::Frozen;
        use crate::paw::gradient::Occupied;
        check(self, name)?;
        let hybrid = mandacaru_models::functional(name)?.screened_exchange;
        let setup = self
            .paw_setup
            .as_ref()
            .ok_or_else(|| invalid("forces need a PAW setup"))?;
        let m = self.m();
        if d.shape() != (2 * m, 2 * m) {
            return Err(invalid("a spinor state holds one 2m x 2m density"));
        }
        let electronic_energy = energy;
        self.context.run(|| {
            let spin_orbit = spin_orbit_term(self)?;
            let (evaluation, fields, potentials) = spinor_parts(
                self,
                d,
                name,
                spin_orbit.as_ref(),
                &Shared::new(self, name)?,
            )?;
            // The energy of the state is reproduced to what its precision resolves in an energy
            // (1e-7 Hartree, or the scalar's agreement of two evaluations at its size).
            let agreement = R::constant(1e-7)
                .larger(self.state_energy_resolution() * electronic_energy.mag().larger(R::ONE));
            if (evaluation.energy - electronic_energy).mag() > agreement {
                return Err(invalid(
                    "the spinor state does not reproduce its energy on these integrals",
                ));
            }
            let f = &evaluation.fock;
            let stationarity = (f * d - d * f)
                .iter()
                .fold(R::ZERO, |a, v| a.larger(v.re.hyp(v.im)))
                .report();
            let limit = crate::paw_forces::stationarity_limit(
                self.precision() == mandacaru_math::storage::Precision::Float32,
            );
            if stationarity > limit {
                return Err(invalid(format!(
                    "the spinor state is not stationary: [F, D] reaches {stationarity:.2e}, \
                     above the {limit:.0e} that its precision allows"
                )));
            }
            let l = &self.lowdin;
            // The eigenvalues of a matrix of this precision below its rounding unit are noise.
            let (weight_floor, w_floor, occupation_floor) = (
                R::constant(1e-13).larger(R::EPS),
                R::constant(1e-15).larger(R::EPS),
                R::constant(1e-12).larger(R::EPS),
            );
            let mut orbitals = Vec::new();
            let charge = noncollinear::component(d, m, 0).map(|v| v.re);
            let (values, vectors) = mandacaru_math::linalg::real_eigen(
                (&charge + charge.transpose()) * R::constant(0.5),
            )?;
            for (i, &weight) in values.iter().enumerate() {
                if weight.mag() > weight_floor {
                    let ao = l * vectors.column(i);
                    orbitals.push(Occupied {
                        spin: 0,
                        weight,
                        energy: R::ZERO,
                        w_weight: R::ZERO,
                        ao: ao.iter().copied().collect(),
                    });
                }
            }
            // W = 1/2 (D F + F D) (F with h^SO and the magnetization potentials), spin-traced.
            let df = (d * f + f * d) * Complex::new(R::constant(0.5), R::ZERO);
            let w = noncollinear::component(&df, m, 0).map(|v| v.re);
            let (values, vectors) =
                mandacaru_math::linalg::real_eigen((&w + w.transpose()) * R::constant(0.5))?;
            for (i, &w_weight) in values.iter().enumerate() {
                if w_weight.mag() > w_floor {
                    let ao = l * vectors.column(i);
                    orbitals.push(Occupied {
                        spin: 0,
                        weight: R::ZERO,
                        energy: R::ZERO,
                        w_weight,
                        ao: ao.iter().copied().collect(),
                    });
                }
            }
            let frozen = Frozen {
                functional: Some(name.to_string()),
                unrestricted: false,
                hf: false,
                valence: fields.valence,
                hartree: fields.hartree,
                xc: Some(fields.terms),
                orbitals,
                stationarity,
                exact_exchange: false,
                hubbard: false,
            };
            // The spinor's own pieces join the term loop of the force (`paw_forces::terms`).
            let mut extra = vec![(
                "xc/magnetization_basis",
                magnetization_gradient(self, d, &potentials)?,
            )];
            if let Some((omega, fraction)) = hybrid {
                // Each natural spinor enters scaled by sqrt(f_k) so pair exchange carries f_i f_j.
                let (occupations, vectors) = mandacaru_math::linalg::eigen(d.clone())?;
                let mut spinors = Vec::new();
                let li = l.map(|v| Complex::new(v, R::ZERO));
                for (k, &occupation) in occupations.iter().enumerate() {
                    if occupation > occupation_floor {
                        let scale = Complex::new(occupation.root(), R::ZERO);
                        let column = vectors.column(k);
                        let up = (&li * column.rows(0, m)) * scale;
                        let down = (&li * column.rows(m, m)) * scale;
                        spinors
                            .push([up.iter().copied().collect(), down.iter().copied().collect()]);
                    }
                }
                for (term, values) in
                    self.spinor_exchange_terms(setup, &spinors, omega, fraction)?
                {
                    extra.push((term, values));
                }
            }
            let has_hubbard = self
                .corrections
                .as_ref()
                .is_some_and(|c| c.hubbard.is_some());
            let has_spheres = self
                .corrections
                .as_ref()
                .is_some_and(|c| c.spheres.is_some());
            if spin_orbit.is_some() || has_hubbard || has_spheres {
                let (ao, li) = (l.nrows(), l.map(|v| Complex::new(v, R::ZERO)));
                let mut lift = Matrix::<R>::zeros(2 * ao, 2 * m);
                lift.view_mut((0, 0), (ao, m)).copy_from(&li);
                lift.view_mut((ao, m), (ao, m)).copy_from(&li);
                let d_ao = &lift * d * lift.transpose();
                if spin_orbit.is_some() {
                    let so = setup.spin_orbit_gradient(
                        &self.context,
                        self.geometry.positions(),
                        &d_ao,
                    )?;
                    extra.push(("spin_orbit/projections", so.into_iter().flatten().collect()));
                }
                if let Some(hubbard_grad) =
                    crate::paw::gradient::hubbard_spinor_force(setup, self, &d_ao)?
                {
                    extra.push(("hubbard/projection", hubbard_grad));
                }
                if let Some(grad) =
                    crate::paw::gradient::sphere_spinor_force(setup, self, &d_ao, name)?
                {
                    extra.push(("sphere_remainders/projection", grad));
                }
            }
            self.contract_frozen_with(frozen, setup, extra)
        })
    }
}
