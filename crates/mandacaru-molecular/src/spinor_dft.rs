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
use mandacaru_math::{storage::RealSamples, storage::SampleBlocks, Buffer, Result, C64};
use mandacaru_models::{noncollinear, spin::SpinRep, xc};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix = DMatrix<C64>;

/// A float64 complex table of an outside interface (the setup's spin-orbit term) in the scalar of
/// the calculation: each entry rounded once.
fn narrowed<R: MolecularReal>(table: &DMatrix<C64>) -> DMatrix<Complex<R>> {
    table.map(|v| Complex::new(R::narrow(v.re), R::narrow(v.im)))
}

/// The energy and `2m x 2m` Fock of a spinor density.
pub struct SpinorEvaluation {
    pub fock: Matrix,
    pub energy: f64,
    /// The exchange-correlation energy of the grid (the noncollinear gradient reduction, or its
    /// four-branch extension for a meta-GGA), without the spheres' polarization of a screened
    /// hybrid.
    pub xc: f64,
    /// The Hartree energy (of the charge alone).
    pub hartree: f64,
    pub hubbard_energy: Option<f64>,
    pub hubbard_report: Option<Vec<super::hubbard::MolecularHubbardReport>>,
    /// The energy of each term, by slot (`models::term`).
    pub terms: mandacaru_models::term::Energies,
    /// `dE_xc / dA` at fixed `D` (nonzero for a spinor meta-GGA with a partial core on the
    /// real-time path; zero otherwise).
    pub xc_current: [f64; 3],
}

/// Checks whether the spinor Kohn-Sham calculation stays within the supported scope.
pub fn check(integrals: &MolecularIntegrals, name: &str) -> Result<()> {
    mandacaru_models::functional(name)?;
    integrals.require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::Spinor)?;
    Ok(())
}

/// `n_c(x) = sum_ab M_c[a, b] phi_a(x) phi_b(x)` for real symmetric `matrices` (unclamped: a
/// magnetization channel takes either sign), one block of the grid each.
pub(crate) fn channel_densities(
    integrals: &MolecularIntegrals,
    matrices: &[DMatrix<f64>],
) -> Result<Buffer<f64>> {
    let (m, n) = (integrals.m(), integrals.grid.index.points());
    let mut out = integrals
        .context
        .allocate::<f64>(mandacaru_math::product(&[matrices.len(), n])?)?;
    let block = n.min(SampleBlocks::BLOCK);
    super::dft::sample_blocks(
        integrals,
        0,
        mandacaru_math::product(&[matrices.len(), block, 8])?,
        |phi, w, _, count, _| {
            let mut values = vec![0.; matrices.len() * count];
            for (c, matrix) in matrices.iter().enumerate() {
                for i in 0..count {
                    let mut value = 0.;
                    for a in 0..m {
                        let row: f64 = (0..m).map(|b| matrix[(a, b)] * phi[b * w + i]).sum();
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
pub(crate) fn local_matrix(integrals: &MolecularIntegrals, v: &[f64]) -> Result<DMatrix<f64>> {
    let (m, n) = (integrals.m(), integrals.grid.index.points());
    if v.len() != n {
        return Err(invalid("a local potential has one value per grid point"));
    }
    let dv = integrals.grid.index.dv();
    let mut out = DMatrix::<f64>::zeros(m, m);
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
                            .sum::<f64>(),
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
pub(crate) fn meta_channels(
    integrals: &MolecularIntegrals,
    channels: &[DMatrix<f64>],
    gradients: &mandacaru_math::storage::RealSamples,
    core: bool,
) -> Result<(Buffer<f64>, Buffer<f64>)> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let complex: Vec<Matrix> = channels
        .iter()
        .map(|c| c.map(|v| C64::new(v, 0.)))
        .collect();
    let mut tau = super::dft::kinetic_channels(integrals, &complex, gradients)?;
    let mut slopes = ctx.allocate::<f64>(12 * n)?;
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
            tau.as_mut_slice()[k] += paw.core_tau.as_slice()[k];
        }
        let mut gradient = ctx.allocate::<f64>(n)?;
        for axis in 0..3 {
            xc::derivative(
                &integrals.grid,
                paw.core.as_slice(),
                axis,
                gradient.as_mut_slice(),
            )?;
            for k in 0..n {
                slopes.as_mut_slice()[axis * n + k] += gradient.as_slice()[k];
            }
        }
    }
    Ok((tau, slopes))
}

/// [`local_matrix`] of a meta-GGA channel: `dv sum_x [v phi_a phi_b + 1/2 v_tau grad phi_a . grad
/// phi_b + F . (phi_a grad phi_b + grad phi_a phi_b)]`, the derivative of the energy by the
/// channel's density matrix through `n`, `tau` and the product-rule gradient (`flux` is
/// `[axis][point]`).
pub(crate) fn meta_matrix(
    integrals: &MolecularIntegrals,
    gradients: &mandacaru_math::storage::RealSamples,
    v: &[f64],
    tau: &[f64],
    flux: &[f64],
) -> Result<DMatrix<f64>> {
    let (m, n) = (integrals.m(), integrals.grid.index.points());
    if v.len() != n || tau.len() != n || flux.len() != 3 * n {
        return Err(invalid(
            "a meta-GGA channel has a potential, a kinetic potential and three fluxes per point",
        ));
    }
    let ctx = &integrals.context;
    let dv = integrals.grid.index.dv();
    let mut out = DMatrix::<f64>::zeros(m, m);
    let mut orbitals = SampleBlocks::new(ctx, &integrals.orthonormal_samples, m, n)?;
    let mut slopes = SampleBlocks::new(ctx, gradients, 3 * m, n)?;
    for start in (0..n).step_by(orbitals.block()) {
        let count = orbitals.load(start)?;
        slopes.load(start)?;
        let (phi, g, w) = (orbitals.values(), slopes.values(), orbitals.stride());
        for b in 0..m {
            for a in 0..=b {
                let mut dot = 0.;
                for i in 0..count {
                    let k = start + i;
                    let mut value = v[k] * phi[a * w + i] * phi[b * w + i];
                    for axis in 0..3 {
                        let (ga, gb) = (g[(axis * m + a) * w + i], g[(axis * m + b) * w + i]);
                        value += 0.5 * tau[k] * ga * gb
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
pub(crate) fn current_matrix(
    integrals: &MolecularIntegrals,
    gradients: &mandacaru_math::storage::RealSamples,
    weights: &[f64],
) -> Result<DMatrix<f64>> {
    let (m, n) = (integrals.m(), integrals.grid.index.points());
    if weights.len() != 3 * n {
        return Err(invalid(
            "a meta-GGA current channel has three weights per point",
        ));
    }
    let ctx = &integrals.context;
    let dv = integrals.grid.index.dv();
    let mut out = DMatrix::<f64>::zeros(m, m);
    let mut orbitals = SampleBlocks::new(ctx, &integrals.orthonormal_samples, m, n)?;
    let mut slopes = SampleBlocks::new(ctx, gradients, 3 * m, n)?;
    for start in (0..n).step_by(orbitals.block()) {
        let count = orbitals.load(start)?;
        slopes.load(start)?;
        let (phi, g, w) = (orbitals.values(), slopes.values(), orbitals.stride());
        for a in 0..m {
            for b in 0..a {
                let mut value = 0.;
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
/// integrals' Loewdin transform, or `None` for a molecule without one. A PAW-LCAO supercell keeps
/// the term it folded from its crystal ([`crate::periodic::paw::PawSupercell`]).
pub fn spin_orbit_term<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<Option<DMatrix<Complex<R>>>> {
    // A supercell holds its folded term already (a float64 table of the setup, joined once to the
    // scalar of the calculation).
    if let Some(source) = integrals.paw_supercell.as_ref() {
        return Ok(source.spin_orbit.as_ref().map(|term| narrowed(term)));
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
    let Some(h) = setup.spin_orbit(&integrals.context, integrals.geometry.positions())? else {
        return Ok(None);
    };
    let lowdin = &integrals.lowdin;
    let (ao, m) = (lowdin.nrows(), lowdin.ncols());
    if h.shape() != (2 * ao, 2 * ao) {
        return Err(invalid(
            "the spin-orbit term does not match the basis of the integrals",
        ));
    }
    // The setup's term is a float64 table (an outside interface): it joins the scalar of the
    // calculation here, once.
    let h = narrowed(&h);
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
pub fn spinor_response(
    integrals: &MolecularIntegrals,
    d: &Matrix,
    name: &str,
    spin_orbit: Option<&Matrix>,
) -> Result<SpinorEvaluation> {
    let shared = Shared::new(integrals, name)?;
    Ok(spinor_parts(integrals, d, name, spin_orbit, &shared)?.0)
}

/// What every evaluation of one functional on one geometry shares, built once per SCF rather
/// than per iteration: a meta-GGA's orbital gradients, a screened hybrid's pair integrals and the
/// isolated Poisson solver of the grid (its kernel is a transform of the padded box).
pub(crate) struct Shared {
    pub(crate) gradients: Option<RealSamples>,
    pub(crate) screening: Option<super::dft::Screening>,
    /// An evaluation holds it for its Hartree solve; evaluations of one `Shared` do not overlap.
    pub(crate) poisson: std::sync::Mutex<mandacaru_math::fft::Poisson>,
}
impl Shared {
    pub(crate) fn new(integrals: &MolecularIntegrals, name: &str) -> Result<Self> {
        check(integrals, name)?;
        let gradients = mandacaru_models::functional(name)?
            .requires_tau
            .then(|| super::dft::orbital_gradients(integrals))
            .transpose()?;
        Ok(Self {
            gradients,
            screening: integrals.screening(name)?,
            poisson: std::sync::Mutex::new(mandacaru_math::fft::Poisson::isolated(
                &integrals.context,
                &integrals.grid,
            )?),
        })
    }
}

/// The Pauli-channel exchange-correlation potentials of a spinor density, frame terms included:
/// `v` (`4 n`) and, for a meta-GGA, `(v_tau, flux)` (`4 n`, `4 x 3 n`).
pub(crate) struct ChannelPotentials {
    pub v: Buffer<f64>,
    pub meta: Option<(Buffer<f64>, Buffer<f64>)>,
}

/// [`spinor_response`] and what its force needs: the grid fields of the charge (the valence of
/// `D_0 / 2` per spin, its Hartree potential, the charge channel's exchange-correlation
/// potentials) and the Pauli-channel exchange-correlation potentials. One loop over the spinor
/// terms (`crate::spinor_terms`).
pub(crate) fn spinor_parts(
    integrals: &MolecularIntegrals,
    d: &Matrix,
    name: &str,
    spin_orbit: Option<&Matrix>,
    shared: &Shared,
) -> Result<(SpinorEvaluation, super::dft::Fields, ChannelPotentials)> {
    spinor_parts_with(integrals, d, name, spin_orbit, shared, false, None)
}

/// [`spinor_parts`] on the real-time path: reads `Im D` for a meta-GGA's gauge-invariant kinetic
/// density `(\tilde{\tau}_0, \tilde{\mathbf{T}})` and current Fock operator, in the optional
/// uniform vector potential `field` (Bohr^-1).
pub(crate) fn spinor_parts_realtime(
    integrals: &MolecularIntegrals,
    d: &Matrix,
    name: &str,
    spin_orbit: Option<&Matrix>,
    shared: &Shared,
    field: Option<[f64; 3]>,
) -> Result<SpinorEvaluation> {
    Ok(spinor_parts_with(integrals, d, name, spin_orbit, shared, true, field)?.0)
}

fn spinor_parts_with(
    integrals: &MolecularIntegrals,
    d: &Matrix,
    name: &str,
    spin_orbit: Option<&Matrix>,
    shared: &Shared,
    complex_density: bool,
    field: Option<[f64; 3]>,
) -> Result<(SpinorEvaluation, super::dft::Fields, ChannelPotentials)> {
    use crate::spinor_terms::{
        ConstantTerm, ExchangeTerm, HartreeTerm, HubbardTerm, OneBodyTerm, PauliXcTerm, Spinor,
        SpinorFields,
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
    let terms: [&dyn EnergyTerm<Spinor>; 6] = [
        &HartreeTerm,
        &PauliXcTerm,
        &OneBodyTerm,
        &hubbard,
        &ExchangeTerm,
        &ConstantTerm,
    ];
    let mut fields = SpinorFields::new(integrals, d)?;
    for term in terms {
        term.fields(&system, d, &mut fields)?;
    }
    let mut energies = Energies::default();
    let mut matrices = Matrices::new::<Spinor>(1);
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
            hartree: energies.get(EnergySlot::Hartree).unwrap_or(0.),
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

impl MolecularIntegrals {
    /// Spinor Kohn-Sham with `electrons` in one `2m x 2m` set of orbitals (the `ghf` state shape
    /// with a functional). One start, the core guess (the orbitals of the core Hamiltonian with the
    /// spin-orbit term), run through the SCF iteration [`MolecularIntegrals::iterate_start`] shared with
    /// restricted and unrestricted Kohn-Sham.
    pub fn spinor_kohn_sham(
        &self,
        functional: &str,
        electrons: usize,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField> {
        self.spinor_kohn_sham_from(functional, electrons, options, None)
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
        p_up: &Matrix,
        p_dn: &Matrix,
        moments: &[[f64; 3]],
        lengths: &[f64],
    ) -> Matrix {
        let atoms = self.geometry.numbers().len();
        let m = self.m();
        // The atom of each Loewdin function: the one holding most of its weight.
        let lowdin = &self.lowdin;
        let directions: Vec<[f64; 3]> = (0..m)
            .map(|j| {
                let mut weights = vec![0f64; atoms];
                for (mu, orbital) in self.basis.orbitals.iter().enumerate() {
                    weights[orbital.atom] += lowdin[(mu, j)].powi(2);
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
            Matrix::from_fn(m, m, |a, b| {
                pm[(a, b)] * C64::new(0.5 * (directions[a][k] + directions[b][k]), 0.)
            })
        };
        let (mx, my, mz) = (channel(0), channel(1), channel(2));
        let half = C64::new(0.5, 0.);
        let mut start = Matrix::zeros(2 * m, 2 * m);
        start
            .view_mut((0, 0), (m, m))
            .copy_from(&((&p + &mz) * half));
        start
            .view_mut((m, m), (m, m))
            .copy_from(&((&p - &mz) * half));
        let off = (&mx - &my * C64::new(0., 1.)) * half;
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
    ) -> Result<super::scf::MeanField> {
        self.spinor_kohn_sham_noncollinear_inner(
            functional, charge, moments, electrons, options, None,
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
    ) -> Result<super::scf::MeanField> {
        self.spinor_kohn_sham_noncollinear_inner(
            functional,
            charge,
            moments,
            electrons,
            options,
            Some((smearing, width)),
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
    ) -> Result<super::scf::MeanField> {
        // Before the collinear stage, which would otherwise run projected and refuse afterwards.
        options.refuse_symmetrize("noncollinear spinor Kohn-Sham")?;
        let lengths = self.validate_moment_vectors(moments)?;
        let particles = self.particles_from_moments(charge, &lengths, electrons)?;
        let collinear = self.collinear_kohn_sham(
            functional,
            particles,
            true,
            options,
            "fermi-dirac",
            super::occupation::DEFAULT_WIDTH,
        )?;
        let start = self.rotate_collinear_density_to_spinor(
            &collinear.densities[0],
            &collinear.densities[1],
            moments,
            &lengths,
        );
        self.spinor_kohn_sham_solve(
            functional,
            particles[0] + particles[1],
            options,
            Some(start),
            None,
            smearing,
        )
    }
    /// Spinor Kohn-Sham with ensemble occupations at `width` Hartree (`U3`).
    pub fn spinor_kohn_sham_smeared(
        &self,
        functional: &str,
        electrons: usize,
        width: f64,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField> {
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
    ) -> Result<super::scf::MeanField> {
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
        )
    }
    /// Restarts a converged spinor Kohn-Sham calculation from `ground_state` under an optional
    /// `2m x 2m` Hermitian one-body potential shift, holding `electrons` and optional `width` fixed.
    pub fn spinor_kohn_sham_shifted(
        &self,
        functional: &str,
        ground_state: &super::scf::MeanField,
        shift: Option<&Matrix>,
        width: Option<f64>,
        options: &super::scf::ScfOptions,
    ) -> Result<super::scf::MeanField> {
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
            .or(ground_state.smearing_width)
            .map(|w| (mandacaru_math::smearing::Smearing::FermiDirac, w));
        self.spinor_kohn_sham_solve(
            functional,
            electrons,
            options,
            Some(ground_state.densities[0].clone()),
            shift,
            eff_width,
        )
    }
    /// Spinor Kohn-Sham from the default starts, or from the orbitals of the Fock matrix of
    /// `density` (a `2m x 2m` start density) when one is given.
    fn spinor_kohn_sham_from(
        &self,
        functional: &str,
        electrons: usize,
        options: &super::scf::ScfOptions,
        density: Option<Matrix>,
    ) -> Result<super::scf::MeanField> {
        self.spinor_kohn_sham_solve(functional, electrons, options, density, None, None)
    }
    /// Evaluates the `2m x 2m` spinor Fock matrix and energy at `density`.
    pub(crate) fn spinor_kohn_sham_fock(
        &self,
        functional: &str,
        density: &Matrix,
    ) -> Result<(Matrix, f64)> {
        check(self, functional)?;
        let spin_orbit = spin_orbit_term(self)?;
        let shared = Shared::new(self, functional)?;
        let e = spinor_parts(self, density, functional, spin_orbit.as_ref(), &shared)?.0;
        Ok((e.fock, e.energy))
    }
    fn spinor_kohn_sham_solve(
        &self,
        functional: &str,
        electrons: usize,
        options: &super::scf::ScfOptions,
        density: Option<Matrix>,
        shift: Option<&Matrix>,
        smearing: Option<(mandacaru_math::smearing::Smearing, f64)>,
    ) -> Result<super::scf::MeanField> {
        options.refuse_symmetrize("spinor Kohn-Sham")?;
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
            return crate::periodic::paw::spinor_kohn_sham_supercell(
                self, functional, electrons, options, scheme, width,
            );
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
            let mut h = Matrix::zeros(2 * m, 2 * m);
            h.view_mut((0, 0), (m, m)).copy_from(&core_h);
            h.view_mut((m, m), (m, m)).copy_from(&core_h);
            // The spin-orbit term, built once: a fixed one-body operator of every iteration.
            let spin_orbit = spin_orbit_term(self)?;
            if let Some(so) = &spin_orbit {
                h += so;
            }
            let (core_levels, core) = mandacaru_math::linalg::eigen(h)?;
            let shared = Shared::new(self, functional)?;
            let evaluate = |d: &Matrix| -> Result<SpinorEvaluation> {
                let mut e = spinor_parts(self, d, functional, spin_orbit.as_ref(), &shared)?.0;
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
            let (start, start_levels) = match &density {
                Some(d) => {
                    let (levels, orbitals) = mandacaru_math::linalg::eigen(evaluate(d)?.fock)?;
                    (orbitals, levels)
                }
                None => (core, core_levels),
            };
            let level_buf = [start_levels];
            let filling = smearing.map(|(scheme, w)| super::dft::Filling {
                levels: &level_buf,
                width: w,
                degeneracy: 1.,
                smearing: scheme,
            });
            let run = self.iterate_start(&[start], &[electrons], filling, options, None, |d| {
                let e = evaluate(&d[0])?;
                Ok((vec![e.fock], e.energy))
            })?;
            let (c, d, history, converged) =
                (run.coefficients, run.densities, run.history, run.converged);
            let value = evaluate(&d[0])?;
            let (energies, _) = mandacaru_math::linalg::eigen(value.fock.clone())?;
            let column_levels: Vec<f64> = (0..c[0].ncols())
                .map(|j| (c[0].column(j).adjoint() * &value.fock * c[0].column(j))[(0, 0)].re)
                .collect();
            let inversion = if smearing
                .is_some_and(|(s, _)| s == mandacaru_math::smearing::Smearing::MethfesselPaxton)
            {
                None
            } else {
                super::occupation::non_aufbau(
                    &column_levels,
                    &run.occupations[0],
                    super::scf::AUFBAU_TOLERANCE,
                )
                .map(|(i, a)| column_levels[i] - column_levels[a])
            };
            let mut order: Vec<usize> = (0..column_levels.len()).collect();
            order.sort_by(|&a, &b| column_levels[a].total_cmp(&column_levels[b]));
            let ordered: Vec<f64> = order.into_iter().map(|j| run.occupations[0][j]).collect();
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
            out.smearing_width = smearing.map(|(_, w)| w);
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
pub(super) fn magnetization_gradient(
    integrals: &MolecularIntegrals,
    d: &Matrix,
    potentials: &ChannelPotentials,
) -> Result<Vec<f64>> {
    let (n, m) = (integrals.grid.index.points(), integrals.m());
    let ao = integrals.basis.orbitals.len();
    let atoms = integrals.geometry.numbers().len();
    let positions = integrals.geometry.positions();
    let dv = integrals.grid.index.dv();
    let l = &integrals.lowdin;
    let ctx = &integrals.context;
    let mut out = vec![0.; 3 * atoms];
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
    let mut samples = vec![0.; ao * n];
    let mut row = ctx.allocate::<f64>(n)?;
    for nu in 0..ao {
        integrals.samples.widen_range(nu * n, row.as_mut_slice())?;
        samples[nu * n..(nu + 1) * n].copy_from_slice(row.as_slice());
    }
    let mut weighted = vec![vec![0.; ao * n]; 3];
    let mut field = vec![0.; n];
    let (mut slope, mut product, mut derivative) = (vec![0.; n], vec![0.; n], vec![0.; n]);
    for a in 1..4 {
        let channel = noncollinear::component(d, m, a).map(|v| v.re);
        let dao = l * ((&channel + channel.transpose()) * 0.5) * l.transpose();
        let v = &potentials.v.as_slice()[a * n..(a + 1) * n];
        for mu in 0..ao {
            // u_mu = sum_nu D_a,ao[mu, nu] chi_nu, then O_a u_mu.
            field.fill(0.);
            for nu in 0..ao {
                let c = dao[(mu, nu)];
                if c != 0. {
                    for (k, t) in field.iter_mut().enumerate() {
                        *t += c * samples[nu * n + k];
                    }
                }
            }
            if field.iter().all(|&u| u == 0.) {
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
                        target[k] += w[k] * slope[k] - 0.5 * derivative[k];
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
            let s: f64 = (0..3).map(|a| weighted[a][mu * n + k]).sum();
            if s == 0. {
                continue;
            }
            let g = orbital.gradient(integrals.grid.point(k));
            for axis in 0..3 {
                out[3 * x + axis] -= 2. * dv * g[axis] * s;
            }
        }
    }
    Ok(out)
}

impl MolecularIntegrals {
    /// The analytic gradient `dE/dR` (`3 x atoms`) of a converged spinor Kohn-Sham state
    /// ([`Self::spinor_kohn_sham`]): the shared PAW contraction of the charge (pseudo-orbitals of
    /// `Re(D_0)`, the W of the full spinor Fock, the exchange-correlation potential `v_0`), plus
    /// the magnetization channels' explicit term and the spin-orbit term's
    /// (`Setup::spin_orbit_gradient`). LDA, PBE, PBE+rVV10, r2SCAN and HSE06.
    pub fn spinor_gradient(
        &self,
        state: &super::scf::MeanField,
    ) -> Result<super::forces::Gradient> {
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
        d: &Matrix,
        name: &str,
        energy: f64,
    ) -> Result<super::forces::Gradient> {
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
            if (evaluation.energy - electronic_energy).abs() > 1e-7 {
                return Err(invalid(
                    "the spinor state does not reproduce its energy on these integrals",
                ));
            }
            let f = &evaluation.fock;
            let stationarity = (f * d - d * f).iter().fold(0f64, |a, v| a.max(v.norm()));
            if stationarity > 1e-6 {
                return Err(invalid(format!(
                    "the spinor state is not stationary: [F, D] reaches {stationarity:.2e}"
                )));
            }
            let l = &self.lowdin;
            let mut orbitals = Vec::new();
            let charge = noncollinear::component(d, m, 0).map(|v| v.re);
            let (values, vectors) =
                mandacaru_math::linalg::real_eigen((&charge + charge.transpose()) * 0.5)?;
            for (i, &weight) in values.iter().enumerate() {
                if weight.abs() > 1e-13 {
                    let ao = l * vectors.column(i);
                    orbitals.push(Occupied {
                        spin: 0,
                        weight,
                        energy: 0.,
                        w_weight: 0.,
                        ao: ao.iter().copied().collect(),
                    });
                }
            }
            // W = 1/2 (D F + F D) (F with h^SO and the magnetization potentials), spin-traced.
            let df = (d * f + f * d) * C64::new(0.5, 0.);
            let w = noncollinear::component(&df, m, 0).map(|v| v.re);
            let (values, vectors) = mandacaru_math::linalg::real_eigen((&w + w.transpose()) * 0.5)?;
            for (i, &w_weight) in values.iter().enumerate() {
                if w_weight.abs() > 1e-15 {
                    let ao = l * vectors.column(i);
                    orbitals.push(Occupied {
                        spin: 0,
                        weight: 0.,
                        energy: 0.,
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
                let li = l.map(|v| C64::new(v, 0.));
                for (k, &occupation) in occupations.iter().enumerate() {
                    if occupation > 1e-12 {
                        let scale = C64::new(occupation.sqrt(), 0.);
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
            if spin_orbit.is_some() || has_hubbard {
                let (ao, li) = (l.nrows(), l.map(|v| C64::new(v, 0.)));
                let mut lift = Matrix::zeros(2 * ao, 2 * m);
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
            }
            self.contract_frozen_with(frozen, setup, extra)
        })
    }
}
