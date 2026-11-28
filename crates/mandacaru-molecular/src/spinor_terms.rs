//! The spinor mean-field energy as two-stage terms (REFACTOR P4, `models::term`): one `2m x 2m`
//! channel. The charge enters through the one-body Hamiltonian, the Hartree energy and the PAW
//! pairs. The exchange-correlation is the noncollinear functional of the four Pauli channels.
//! The screened exchange takes the four spin blocks, with the frozen sphere terms linear in the
//! charge. The spin-orbit term, the spinor `+U` and the PAW constant are fixed operators. No
//! restricted evaluation is subtracted and replaced: every term is the spinor one.
use crate::dft::{grid_currents, grid_densities, Fields, Screening};
use crate::hubbard::MolecularHubbardReport;
use crate::spinor_dft::{
    channel_densities, current_matrix, local_matrix, meta_channels, meta_matrix, Shared,
};
use crate::{invalid, scf, MolecularIntegrals};
use mandacaru_math::fft::Poisson;
use mandacaru_math::{product, Buffer, Result, C64};
use mandacaru_models::term::{Energies, EnergySlot, EnergyTerm, Matrices, MatrixSlot, System};
use mandacaru_models::{noncollinear, noncollinear_xc, xc};
use nalgebra::DMatrix;
use std::cell::RefCell;

type Matrix = DMatrix<C64>;

/// One spinor evaluation as the [`System`] of the terms.
pub(crate) struct Spinor<'a> {
    pub(crate) integrals: &'a MolecularIntegrals,
    /// The one-body Hamiltonian of each spin (`m x m`).
    pub(crate) h: Matrix,
    pub(crate) name: &'a str,
    pub(crate) shared: &'a Shared,
    pub(crate) spin_orbit: Option<&'a Matrix>,
    pub(crate) poisson: RefCell<Poisson>,
    /// The real-time path reads `Im D` for a meta-GGA's gauge-invariant kinetic density and
    /// antisymmetric current Fock operator.
    pub(crate) complex_density: bool,
    /// The velocity gauge's uniform vector potential (Bohr^-1), which a meta-GGA's kinetic fields
    /// carry on the real-time path.
    pub(crate) field: Option<[f64; 3]>,
}

impl System for Spinor<'_> {
    type State = Matrix;
    type Fields = SpinorFields;
    type Matrix = Matrix;
}

/// The Pauli-channel exchange-correlation of a spinor density.
pub(crate) struct PauliXc {
    pub(crate) energy: f64,
    /// `dE / dn_a` (`4 n`).
    pub(crate) potentials: Buffer<f64>,
    /// A meta-GGA's kinetic potentials (`4 n`) and fluxes (`4 x 3 n`).
    pub(crate) meta: Option<(Buffer<f64>, Buffer<f64>)>,
    /// A meta-GGA's paramagnetic current Fock weights (`4 x 3 n`, carrying the `1/2` factor).
    pub(crate) current_weights: Option<Buffer<f64>>,
}

/// The grid fields of a spinor evaluation.
pub(crate) struct SpinorFields {
    /// The real parts of the four Pauli components of `D` (`m x m`).
    channels: Vec<DMatrix<f64>>,
    /// The charge component `D_0` (complex on the real-time path).
    charge: Matrix,
    /// The spin densities of `D_0 / 2` (both spins), the valence the force contracts.
    valence: Buffer<f64>,
    total: Buffer<C64>,
    hartree: Buffer<C64>,
    xc: Option<PauliXc>,
    /// `dE_xc / dA` at fixed `D` (meta-GGA with partial core on the real-time path; zero else).
    pub(crate) xc_current: [f64; 3],
}

impl SpinorFields {
    pub(crate) fn new(integrals: &MolecularIntegrals, d: &Matrix) -> Result<Self> {
        let (m, n) = (integrals.m(), integrals.grid.index.points());
        if d.shape() != (2 * m, 2 * m) {
            return Err(invalid("a spinor density is 2m x 2m"));
        }
        let ctx = &integrals.context;
        let charge = noncollinear::component(d, m, 0);
        let half = &charge * C64::new(0.5, 0.);
        let mut channels: Vec<DMatrix<f64>> = (0..4)
            .map(|a| noncollinear::component(d, m, a).map(|v| v.re))
            .collect();
        // Scrub pure eigensolver round-off (~1e-15) on Kramers-unpolarized densities so tail
        // points with tiny n do not see spurious |m|/n >> 0 in meta-GGA branch quotients.
        if channels[1..4].iter().all(|c| c.amax() < 1e-11) {
            for c in &mut channels[1..4] {
                c.fill(0.);
            }
        }
        Ok(Self {
            channels,
            charge,
            valence: grid_densities(integrals, std::slice::from_ref(&half))?,
            total: ctx.allocate::<C64>(n)?,
            hartree: ctx.allocate::<C64>(n)?,
            xc: None,
            xc_current: [0.; 3],
        })
    }
    /// The grid fields a force contracts: the valence, the Hartree potential and the charge
    /// channel's exchange-correlation potentials in both spin blocks; and the four channels'.
    pub(crate) fn into_parts(self, integrals: &MolecularIntegrals) -> Result<(Fields, PauliXc)> {
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        let pauli = self
            .xc
            .ok_or_else(|| invalid("the spinor evaluation has no exchange-correlation"))?;
        let both = |values: &[f64]| -> Result<Buffer<f64>> {
            let mut out = ctx.allocate::<f64>(2 * values.len())?;
            out.as_mut_slice()[..values.len()].copy_from_slice(values);
            out.as_mut_slice()[values.len()..].copy_from_slice(values);
            Ok(out)
        };
        let (tau_potentials, gradient_potentials) = match &pauli.meta {
            Some((kinetic, flux)) => (
                Some(both(&kinetic.as_slice()[..n])?),
                Some(both(&flux.as_slice()[..3 * n])?),
            ),
            None => (None, None),
        };
        let mut hartree = ctx.allocate::<f64>(n)?;
        for (to, from) in hartree
            .as_mut_slice()
            .iter_mut()
            .zip(self.hartree.as_slice())
        {
            *to = from.re;
        }
        let fields = Fields {
            valence: self.valence,
            hartree,
            terms: xc::Xc {
                energy: pauli.energy,
                potentials: both(&pauli.potentials.as_slice()[..n])?,
                tau_potentials,
                gradient_potentials,
            },
        };
        Ok((fields, pauli))
    }
}

/// The `2m x 2m` operator `sum_a sigma_a x V_a` of channel matrices.
fn lift(channels: &[Matrix], m: usize) -> Matrix {
    let mut out = Matrix::zeros(2 * m, 2 * m);
    noncollinear::assemble_into(&mut out, channels, m);
    out
}

fn complex(matrix: &DMatrix<f64>) -> Matrix {
    matrix.map(|v| C64::new(v, 0.))
}

fn paw(integrals: &MolecularIntegrals) -> Option<&crate::integrals::PawKohnSham> {
    integrals.corrections.as_ref().and_then(|c| c.dft.as_ref())
}

/// `E_1 = tr(D_0 h) + tr(D h^SO)` and the one-body operators.
pub(crate) struct OneBodyTerm;

impl EnergyTerm<Spinor<'_>> for OneBodyTerm {
    fn matrices(
        &self,
        system: &Spinor,
        d: &Matrix,
        fields: &SpinorFields,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let m = system.integrals.m();
        energies.add(EnergySlot::OneBody, (&fields.charge * &system.h).trace().re);
        matrices.add(
            0,
            MatrixSlot::OneBody,
            lift(std::slice::from_ref(&system.h), m),
        );
        if let Some(h) = system.spin_orbit {
            if h.shape() != (2 * m, 2 * m) {
                return Err(invalid("the spin-orbit term is 2m x 2m"));
            }
            energies.add(EnergySlot::OneBody, (d * h).trace().re);
            matrices.add(0, MatrixSlot::OneBody, h.clone());
        }
        Ok(())
    }
}

/// The Hartree energy of the charge on the grid and the PAW compensation pairs.
pub(crate) struct HartreeTerm;

impl EnergyTerm<Spinor<'_>> for HartreeTerm {
    fn fields(&self, system: &Spinor, _d: &Matrix, fields: &mut SpinorFields) -> Result<()> {
        let n = system.integrals.grid.index.points();
        let rho = fields.valence.as_slice();
        for k in 0..n {
            fields.total.as_mut_slice()[k] = C64::new(rho[k] + rho[n + k], 0.);
        }
        system
            .poisson
            .borrow_mut()
            .solve_into(fields.total.as_slice(), fields.hartree.as_mut_slice())
    }
    fn matrices(
        &self,
        system: &Spinor,
        _d: &Matrix,
        fields: &SpinorFields,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let (m, dv) = (integrals.m(), integrals.grid.index.dv());
        energies.add(
            EnergySlot::Hartree,
            0.5 * fields
                .total
                .as_slice()
                .iter()
                .zip(fields.hartree.as_slice())
                .map(|(r, v)| (r * v).re)
                .sum::<f64>()
                * dv,
        );
        if let Some(paw) = paw(integrals) {
            let real = fields.charge.map(|z| z.re);
            let mut augmentation = Matrix::zeros(m, m);
            for (weight, factor) in paw.pairs.iter() {
                let moment = factor.trace_with(&real);
                energies.add(EnergySlot::Hartree, 0.5 * weight * moment * moment);
                factor.add_scaled(&mut augmentation, C64::new(weight * moment, 0.));
            }
            matrices.add(0, MatrixSlot::Augmentation, lift(&[augmentation], m));
        }
        Ok(())
    }
}

/// The noncollinear exchange-correlation of the four Pauli channels, the partial core in the
/// charge: the gradient reduction for LDA, PBE, their rVV10 forms and HSE06's semilocal part, its
/// four-branch extension for a meta-GGA (`models::noncollinear_xc`, RD3.24). Its matrices are the
/// single projection of the channel potentials, the Hartree potential in the charge channel.
pub(crate) struct PauliXcTerm;

impl EnergyTerm<Spinor<'_>> for PauliXcTerm {
    fn fields(&self, system: &Spinor, d: &Matrix, fields: &mut SpinorFields) -> Result<()> {
        let integrals = system.integrals;
        let (ctx, name) = (&integrals.context, system.name);
        let (m, n, dv) = (
            integrals.m(),
            integrals.grid.index.points(),
            integrals.grid.index.dv(),
        );
        let mut grid = channel_densities(integrals, &fields.channels)?;
        let paw = paw(integrals);
        if let Some(paw) = paw {
            for k in 0..n {
                grid.as_mut_slice()[k] += paw.core.as_slice()[k];
            }
        }
        let relativistic = paw.is_some_and(|p| p.relativistic_exchange)
            && mandacaru_models::functional(name)?
                .semilocal
                .relativistic_exchange();
        fields.xc = Some(match system.shared.gradients.as_ref() {
            None => {
                if !mandacaru_models::functional(name)?.semilocal.noncollinear() {
                    return Err(invalid(
                        "a spinor functional that is not a meta-GGA takes the noncollinear gradient reduction",
                    ));
                }
                let pauli = noncollinear_xc::evaluate(
                    ctx,
                    &integrals.grid,
                    grid.as_slice(),
                    name,
                    relativistic,
                )?;
                PauliXc {
                    energy: pauli.energy,
                    potentials: pauli.potentials,
                    meta: None,
                    current_weights: None,
                }
            }
            Some(gradients) => {
                // The kinetic densities and product-rule gradients of the four channels, the
                // partial core in the charge channel; the flux is contracted with the orbital
                // products in the projection.
                let (mut tau, slopes) =
                    meta_channels(integrals, &fields.channels, gradients, true)?;
                for value in &mut tau.as_mut_slice()[..n] {
                    *value = value.max(0.);
                }
                let shifted_currents = if system.complex_density {
                    let mut pauli_d: Vec<Matrix> =
                        (0..4).map(|a| noncollinear::component(d, m, a)).collect();
                    if pauli_d[1..4]
                        .iter()
                        .all(|c| c.iter().all(|z| z.norm() < 1e-11))
                    {
                        for c in &mut pauli_d[1..4] {
                            c.fill(C64::new(0., 0.));
                        }
                    }
                    let mut j_u = ctx.allocate::<f64>(product(&[12, n])?)?;
                    for pair in 0..2 {
                        let half =
                            grid_currents(integrals, &pauli_d[2 * pair..2 * pair + 2], gradients)?;
                        j_u.as_mut_slice()[6 * pair * n..6 * (pair + 1) * n]
                            .copy_from_slice(half.as_slice());
                    }
                    let a_vec = system.field.unwrap_or([0.; 3]);
                    let a2: f64 = a_vec.iter().map(|v| v * v).sum();
                    for k in 0..n {
                        let core = paw.map_or(0., |p| p.core.as_slice()[k]);
                        for axis in 0..3 {
                            j_u.as_mut_slice()[axis * n + k] -= core * a_vec[axis];
                        }
                        let n_pauli = [
                            grid.as_slice()[k].max(0.),
                            grid.as_slice()[n + k],
                            grid.as_slice()[2 * n + k],
                            grid.as_slice()[3 * n + k],
                        ];
                        let u: [[f64; 3]; 4] = std::array::from_fn(|c| {
                            std::array::from_fn(|axis| j_u.as_slice()[(3 * c + axis) * n + k])
                        });
                        let shift = noncollinear::current_tau_shift(n_pauli, u);
                        tau.as_mut_slice()[k] =
                            (tau.as_slice()[k] - shift[0] + 0.5 * core * a2).max(0.);
                        for a in 1..4 {
                            tau.as_mut_slice()[a * n + k] -= shift[a];
                        }
                    }
                    Some(j_u)
                } else {
                    None
                };
                let mut lifted = noncollinear_xc::evaluate_meta_on(
                    ctx,
                    &integrals.grid,
                    &mut mandacaru_models::grid_xc::Stencil(&integrals.grid),
                    (grid.as_slice(), tau.as_slice(), Some(slopes.as_slice())),
                    name,
                    (relativistic, false),
                )?;
                let current_weights = if let Some(j_u) = shifted_currents.as_ref() {
                    let mut weights = ctx.allocate::<f64>(product(&[12, n])?)?;
                    let a_vec = system.field.unwrap_or([0.; 3]);
                    let mut xc_current = [0.; 3];
                    for k in 0..n {
                        let n_pauli = [
                            grid.as_slice()[k].max(0.),
                            grid.as_slice()[n + k],
                            grid.as_slice()[2 * n + k],
                            grid.as_slice()[3 * n + k],
                        ];
                        let u: [[f64; 3]; 4] = std::array::from_fn(|c| {
                            std::array::from_fn(|axis| j_u.as_slice()[(3 * c + axis) * n + k])
                        });
                        let v_tau = [
                            lifted.kinetic.as_slice()[k],
                            lifted.kinetic.as_slice()[n + k],
                            lifted.kinetic.as_slice()[2 * n + k],
                            lifted.kinetic.as_slice()[3 * n + k],
                        ];
                        let (delta_v, w) = noncollinear::current_tau_derivatives(n_pauli, u, v_tau);
                        for a in 0..4 {
                            lifted.potentials.as_mut_slice()[a * n + k] += delta_v[a];
                            for axis in 0..3 {
                                weights.as_mut_slice()[(3 * a + axis) * n + k] = 0.5 * w[a][axis];
                            }
                        }
                        if let Some(paw) = paw {
                            let core = paw.core.as_slice()[k];
                            if core != 0. {
                                for axis in 0..3 {
                                    xc_current[axis] +=
                                        dv * core * (w[0][axis] + v_tau[0] * a_vec[axis]);
                                }
                            }
                        }
                    }
                    fields.xc_current = xc_current;
                    Some(weights)
                } else {
                    None
                };
                // The four Pauli channels' fluxes (an rVV10 total density's is in the potentials).
                let flux = ctx.copy_slice(&lifted.flux.as_slice()[..12 * n])?;
                PauliXc {
                    energy: lifted.energy,
                    potentials: lifted.potentials,
                    meta: Some((lifted.kinetic, flux)),
                    current_weights,
                }
            }
        });
        Ok(())
    }
    fn matrices(
        &self,
        system: &Spinor,
        _d: &Matrix,
        fields: &SpinorFields,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let (m, n) = (integrals.m(), integrals.grid.index.points());
        let pauli = fields
            .xc
            .as_ref()
            .ok_or_else(|| invalid("the spinor exchange-correlation fields are missing"))?;
        energies.add(EnergySlot::Xc, pauli.energy);
        let p = pauli.potentials.as_slice();
        let mut channels = Vec::with_capacity(4);
        for a in 0..4 {
            let mut v = p[a * n..(a + 1) * n].to_vec();
            if a == 0 {
                for (to, h) in v.iter_mut().zip(fields.hartree.as_slice()) {
                    *to += h.re;
                }
            }
            let mut channel = match (&pauli.meta, system.shared.gradients.as_ref()) {
                (Some((kinetic, flux)), Some(gradients)) => {
                    let k_slice = &kinetic.as_slice()[a * n..(a + 1) * n];
                    let f_slice = &flux.as_slice()[3 * a * n..3 * (a + 1) * n];
                    if a > 0
                        && v.iter().all(|&x| x == 0.)
                        && k_slice.iter().all(|&x| x == 0.)
                        && f_slice.iter().all(|&x| x == 0.)
                    {
                        Matrix::zeros(m, m)
                    } else {
                        complex(&meta_matrix(integrals, gradients, &v, k_slice, f_slice)?)
                    }
                }
                _ => {
                    if a > 0 && v.iter().all(|&x| x == 0.) {
                        Matrix::zeros(m, m)
                    } else {
                        complex(&local_matrix(integrals, &v)?)
                    }
                }
            };
            if let (Some(weights), Some(gradients)) = (
                pauli.current_weights.as_ref(),
                system.shared.gradients.as_ref(),
            ) {
                let w_slice = &weights.as_slice()[3 * a * n..3 * (a + 1) * n];
                if w_slice.iter().any(|&x| x != 0.) {
                    let curr = current_matrix(integrals, gradients, w_slice)?;
                    channel += curr.map(|val| C64::new(0., val));
                }
            }
            channels.push(channel);
        }
        matrices.add(0, MatrixSlot::Local, lift(&channels, m));
        Ok(())
    }
}

/// The screened exact exchange of the four spin blocks, `-(a/2) sum_st tr(D_ts K[D_st])`, the
/// frozen sphere terms linear in the charge and the spheres' noncollinear polarization of the
/// short-range semilocal exchange the hybrid replaces.
pub(crate) struct ExchangeTerm;

impl EnergyTerm<Spinor<'_>> for ExchangeTerm {
    fn matrices(
        &self,
        system: &Spinor,
        d: &Matrix,
        fields: &SpinorFields,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let Some(screening) = system.shared.screening.as_ref() else {
            return Ok(());
        };
        let Screening { fraction: a, .. } = *screening;
        let (ctx, m) = (&system.integrals.context, system.integrals.m());
        let mut operator = Matrix::zeros(2 * m, 2 * m);
        for s in 0..2 {
            for t in 0..2 {
                let block = d.view((s * m, t * m), (m, m)).into_owned();
                let (_, k) = scf::jk(&screening.eri, m, &block);
                energies.add(
                    EnergySlot::ExactExchange,
                    -(0.5 * a * (d.view((t * m, s * m), (m, m)) * &k).trace().re),
                );
                let mut view = operator.view_mut((s * m, t * m), (m, m));
                view -= k * C64::new(a, 0.);
            }
        }
        matrices.add(0, MatrixSlot::Exchange, operator);
        if let Some(frozen) = &screening.one_body {
            let frozen = complex(frozen);
            energies.add(
                EnergySlot::ExactExchange,
                -(a * (&fields.charge * &frozen).trace().re),
            );
            matrices.add(
                0,
                MatrixSlot::Exchange,
                lift(&[-(frozen * C64::new(a, 0.))], m),
            );
        }
        energies.add(EnergySlot::ExactExchange, -(a * screening.constant));
        if let (Some(spin), None) = (screening.spin.as_ref(), system.shared.gradients.as_ref()) {
            let pauli: [DMatrix<f64>; 4] = std::array::from_fn(|c| fields.channels[c].clone());
            let (polarization, operators) = spin.vector_polarization(ctx, &pauli)?;
            energies.add(EnergySlot::ExactExchange, -(a * polarization));
            let channels: Vec<Matrix> = operators.iter().map(|o| complex(&(o * -a))).collect();
            matrices.add(0, MatrixSlot::Exchange, lift(&channels, m));
        }
        Ok(())
    }
}

/// The spinor `+U` correction of the shells' `2p x 2p` occupations.
pub(crate) struct HubbardTerm {
    pub(crate) report: RefCell<Option<Vec<MolecularHubbardReport>>>,
}

impl EnergyTerm<Spinor<'_>> for HubbardTerm {
    fn matrices(
        &self,
        system: &Spinor,
        d: &Matrix,
        _fields: &SpinorFields,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let Some(hubbard) = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.hubbard.as_ref())
        else {
            return Ok(());
        };
        let (energy, delta, report) = hubbard.evaluate_spinor(&integrals.context, d)?;
        energies.add(EnergySlot::Hubbard, energy);
        matrices.add(0, MatrixSlot::Hubbard, delta);
        *self.report.borrow_mut() = Some(report);
        Ok(())
    }
}

/// The PAW constant.
pub(crate) struct ConstantTerm;

impl EnergyTerm<Spinor<'_>> for ConstantTerm {
    fn matrices(
        &self,
        system: &Spinor,
        _d: &Matrix,
        _fields: &SpinorFields,
        energies: &mut Energies,
        _matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        if let Some(paw) = paw(system.integrals) {
            energies.add(EnergySlot::Constant, paw.constant);
        }
        Ok(())
    }
}
