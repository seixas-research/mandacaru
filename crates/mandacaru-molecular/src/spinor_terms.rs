//! The spinor mean-field energy as two-stage terms (`models::term`): one `2m x 2m`
//! channel. The charge enters through the one-body Hamiltonian, the Hartree energy and the PAW
//! pairs. The exchange-correlation is the noncollinear functional of the four Pauli channels.
//! The screened exchange takes the four spin blocks, with the frozen sphere terms linear in the
//! charge. The spin-orbit term, the spinor `+U` and the PAW constant are fixed operators. No
//! restricted evaluation is subtracted and replaced: every term is the spinor one.
//!
//! The evaluation is in the scalar `R` of the integrals (as `terms`): the fields, the
//! potentials, the projections and the energies are `R`; the setup tables (the partial core, the
//! PAW pair leaves, the screened one-body part) are float64 and are rounded once where they meet
//! state data; the spinor `+U` shell algebra, the spheres' polarization functional and the
//! real-time current's per-point algebra (`models::noncollinear`) are float64 islands that take
//! values widened exactly and give theirs rounded once.
use crate::dft::{grid_currents, grid_densities, Fields, Screening};
use crate::hubbard::MolecularHubbardReport;
use crate::real::MolecularReal;
use crate::spinor_dft::{
    channel_densities, current_matrix, local_matrix, meta_channels, meta_matrix, Shared,
};
use crate::{invalid, scf, MolecularIntegrals};
use mandacaru_math::{product, Buffer, Result, C64};
use mandacaru_models::term::{Energies, EnergySlot, EnergyTerm, Matrices, MatrixSlot, System};
use mandacaru_models::{noncollinear, noncollinear_xc, xc};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::cell::RefCell;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// One spinor evaluation as the [`System`] of the terms.
pub(crate) struct Spinor<'a, R: MolecularReal = f64> {
    pub(crate) integrals: &'a MolecularIntegrals<R>,
    /// The one-body Hamiltonian of each spin (`m x m`).
    pub(crate) h: Matrix<R>,
    pub(crate) name: &'a str,
    pub(crate) shared: &'a Shared<R>,
    pub(crate) spin_orbit: Option<&'a Matrix<R>>,
    /// The real-time path reads `Im D` for a meta-GGA's gauge-invariant kinetic density and
    /// antisymmetric current Fock operator.
    pub(crate) complex_density: bool,
    /// The velocity gauge's uniform vector potential (Bohr^-1), which a meta-GGA's kinetic fields
    /// carry on the real-time path.
    pub(crate) field: Option<[f64; 3]>,
}

impl<R: MolecularReal> System for Spinor<'_, R> {
    type Real = R;
    type State = Matrix<R>;
    type Fields = SpinorFields<R>;
    type Matrix = Matrix<R>;
}

/// The Pauli-channel exchange-correlation of a spinor density.
pub(crate) struct PauliXc<R: MolecularReal = f64> {
    pub(crate) energy: R,
    /// `dE / dn_a` (`4 n`).
    pub(crate) potentials: Buffer<R>,
    /// A meta-GGA's kinetic potentials (`4 n`) and fluxes (`4 x 3 n`).
    pub(crate) meta: Option<(Buffer<R>, Buffer<R>)>,
    /// A meta-GGA's paramagnetic current Fock weights (`4 x 3 n`, carrying the `1/2` factor).
    pub(crate) current_weights: Option<Buffer<R>>,
}

/// The grid fields of a spinor evaluation.
pub(crate) struct SpinorFields<R: MolecularReal = f64> {
    /// The real parts of the four Pauli components of `D` (`m x m`).
    channels: Vec<DMatrix<R>>,
    /// The charge component `D_0` (complex on the real-time path).
    charge: Matrix<R>,
    /// The spin densities of `D_0 / 2` (both spins), the valence the force contracts.
    valence: Buffer<R>,
    total: Buffer<Complex<R>>,
    hartree: Buffer<Complex<R>>,
    xc: Option<PauliXc<R>>,
    /// `dE_xc / dA` at fixed `D` (meta-GGA with partial core on the real-time path; zero else).
    pub(crate) xc_current: [R; 3],
}

/// `x` when positive, else zero (a number's `max(x, 0)`, a NaN's zero).
fn positive<R: MolecularReal>(x: R) -> R {
    if x > R::ZERO {
        x
    } else {
        R::ZERO
    }
}

impl<R: MolecularReal> SpinorFields<R> {
    pub(crate) fn new(integrals: &MolecularIntegrals<R>, d: &Matrix<R>) -> Result<Self> {
        let (m, n) = (integrals.m(), integrals.grid.index.points());
        if d.shape() != (2 * m, 2 * m) {
            return Err(invalid("a spinor density is 2m x 2m"));
        }
        let ctx = &integrals.context;
        let charge = noncollinear::component(d, m, 0);
        let half = &charge * Complex::new(R::constant(0.5), R::ZERO);
        let mut channels: Vec<DMatrix<R>> = (0..4)
            .map(|a| noncollinear::component(d, m, a).map(|v| v.re))
            .collect();
        // Scrub pure eigensolver round-off (~1e-15 in float64, the scalar's frame noise in
        // float32) on Kramers-unpolarized densities so tail points with tiny n do not see
        // spurious |m|/n >> 0 in meta-GGA branch quotients.
        let scrub = R::constant(1e-11).larger(R::FRAME_NOISE);
        if channels[1..4]
            .iter()
            .all(|c| c.iter().fold(R::ZERO, |largest, v| largest.larger(v.mag())) < scrub)
        {
            for c in &mut channels[1..4] {
                c.fill(R::ZERO);
            }
        }
        Ok(Self {
            channels,
            charge,
            valence: grid_densities(integrals, std::slice::from_ref(&half))?,
            total: ctx.allocate::<Complex<R>>(n)?,
            hartree: ctx.allocate::<Complex<R>>(n)?,
            xc: None,
            xc_current: [R::ZERO; 3],
        })
    }
    /// The grid fields a force contracts: the valence, the Hartree potential and the charge
    /// channel's exchange-correlation potentials in both spin blocks; and the four channels'.
    pub(crate) fn into_parts(
        self,
        integrals: &MolecularIntegrals<R>,
    ) -> Result<(Fields<R>, PauliXc<R>)> {
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        let pauli = self
            .xc
            .ok_or_else(|| invalid("the spinor evaluation has no exchange-correlation"))?;
        let both = |values: &[R]| -> Result<Buffer<R>> {
            let mut out = ctx.allocate::<R>(2 * values.len())?;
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
        let mut hartree = ctx.allocate::<R>(n)?;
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
fn lift<R: MolecularReal>(channels: &[Matrix<R>], m: usize) -> Matrix<R> {
    let mut out = Matrix::<R>::zeros(2 * m, 2 * m);
    noncollinear::assemble_into(&mut out, channels, m);
    out
}

fn complex<R: MolecularReal>(matrix: &DMatrix<R>) -> Matrix<R> {
    matrix.map(|v| Complex::new(v, R::ZERO))
}

/// A float64 real table of the setup, rounded once into the scalar `R` as a complex matrix.
fn round_real<R: MolecularReal>(matrix: &DMatrix<f64>) -> Matrix<R> {
    matrix.map(|v| Complex::new(R::constant(v), R::ZERO))
}

/// A float64 complex matrix rounded once into the scalar `R`.
fn round_matrix<R: MolecularReal>(matrix: &Matrix) -> Matrix<R> {
    matrix.map(|z| Complex::new(R::constant(z.re), R::constant(z.im)))
}

fn paw<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Option<&crate::integrals::PawKohnSham> {
    integrals.corrections.as_ref().and_then(|c| c.dft.as_ref())
}

/// `E_1 = tr(D_0 h) + tr(D h^SO)` and the one-body operators.
pub(crate) struct OneBodyTerm;

impl<R: MolecularReal> EnergyTerm<Spinor<'_, R>> for OneBodyTerm {
    fn matrices(
        &self,
        system: &Spinor<R>,
        d: &Matrix<R>,
        fields: &SpinorFields<R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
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

impl<R: MolecularReal> EnergyTerm<Spinor<'_, R>> for HartreeTerm {
    fn fields(
        &self,
        system: &Spinor<R>,
        _d: &Matrix<R>,
        fields: &mut SpinorFields<R>,
    ) -> Result<()> {
        let n = system.integrals.grid.index.points();
        let rho = fields.valence.as_slice();
        for k in 0..n {
            fields.total.as_mut_slice()[k] = Complex::new(rho[k] + rho[n + k], R::ZERO);
        }
        system
            .shared
            .poisson
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .solve_into(fields.total.as_slice(), fields.hartree.as_mut_slice())
    }
    fn matrices(
        &self,
        system: &Spinor<R>,
        _d: &Matrix<R>,
        fields: &SpinorFields<R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let (m, dv) = (integrals.m(), R::constant(integrals.grid.index.dv()));
        energies.add(
            EnergySlot::Hartree,
            R::constant(0.5)
                * fields
                    .total
                    .as_slice()
                    .iter()
                    .zip(fields.hartree.as_slice())
                    .map(|(r, v)| (r * v).re)
                    .sum::<R>()
                * dv,
        );
        if let Some(paw) = paw(integrals) {
            let real = fields.charge.map(|z| z.re.widen());
            let mut augmentation = Matrix::zeros(m, m);
            for (weight, factor) in paw.pairs.iter() {
                let moment = factor.trace_with(&real);
                energies.add(
                    EnergySlot::Hartree,
                    R::constant(0.5 * weight * moment * moment),
                );
                factor.add_scaled(&mut augmentation, C64::new(weight * moment, 0.));
            }
            matrices.add(
                0,
                MatrixSlot::Augmentation,
                lift(&[round_matrix::<R>(&augmentation)], m),
            );
        }
        Ok(())
    }
}

/// The noncollinear exchange-correlation of the four Pauli channels, the partial core in the
/// charge: the gradient reduction for LDA, PBE, their rVV10 forms and HSE06's semilocal part, its
/// four-branch extension for a meta-GGA (`models::noncollinear_xc`). Its matrices are the
/// single projection of the channel potentials, the Hartree potential in the charge channel.
pub(crate) struct PauliXcTerm;

impl<R: MolecularReal> EnergyTerm<Spinor<'_, R>> for PauliXcTerm {
    fn fields(
        &self,
        system: &Spinor<R>,
        d: &Matrix<R>,
        fields: &mut SpinorFields<R>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let (ctx, name) = (&integrals.context, system.name);
        let (m, n, dv) = (
            integrals.m(),
            integrals.grid.index.points(),
            R::constant(integrals.grid.index.dv()),
        );
        let mut grid = channel_densities(integrals, &fields.channels)?;
        let paw = paw(integrals);
        if let Some(paw) = paw {
            for k in 0..n {
                grid.as_mut_slice()[k] += R::constant(paw.core.as_slice()[k]);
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
                let pauli = noncollinear_xc::evaluate_on(
                    ctx,
                    &integrals.grid,
                    &mut mandacaru_models::grid_xc::Stencil(&integrals.grid),
                    grid.as_slice(),
                    name,
                    relativistic,
                    false,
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
                    *value = positive(*value);
                }
                // The point algebra of the current's shift is a float64 island (its API is
                // float64): the fields of one point widened exactly, its results rounded once.
                let point_fields = |grid: &[R], j_u: &[R], k: usize| -> ([f64; 4], [[f64; 3]; 4]) {
                    (
                        [
                            positive(grid[k]).widen(),
                            grid[n + k].widen(),
                            grid[2 * n + k].widen(),
                            grid[3 * n + k].widen(),
                        ],
                        std::array::from_fn(|c| {
                            std::array::from_fn(|axis| j_u[(3 * c + axis) * n + k].widen())
                        }),
                    )
                };
                let shifted_currents = if system.complex_density {
                    let mut pauli_d: Vec<Matrix<R>> =
                        (0..4).map(|a| noncollinear::component(d, m, a)).collect();
                    let silent = R::constant(1e-11).larger(R::FRAME_NOISE);
                    if pauli_d[1..4]
                        .iter()
                        .all(|c| c.iter().all(|z| z.re.hyp(z.im) < silent))
                    {
                        for c in &mut pauli_d[1..4] {
                            c.fill(Complex::new(R::ZERO, R::ZERO));
                        }
                    }
                    let mut j_u = ctx.allocate::<R>(product(&[12, n])?)?;
                    for pair in 0..2 {
                        let half =
                            grid_currents(integrals, &pauli_d[2 * pair..2 * pair + 2], gradients)?;
                        j_u.as_mut_slice()[6 * pair * n..6 * (pair + 1) * n]
                            .copy_from_slice(half.as_slice());
                    }
                    let a_vec = system.field.unwrap_or([0.; 3]);
                    let a2: f64 = a_vec.iter().map(|v| v * v).sum();
                    for k in 0..n {
                        let core = paw.map_or(R::ZERO, |p| R::constant(p.core.as_slice()[k]));
                        for axis in 0..3 {
                            j_u.as_mut_slice()[axis * n + k] -= core * R::constant(a_vec[axis]);
                        }
                        let (n_pauli, u) = point_fields(grid.as_slice(), j_u.as_slice(), k);
                        let shift = noncollinear::current_tau_shift(n_pauli, u);
                        tau.as_mut_slice()[k] = positive(
                            tau.as_slice()[k] - R::constant(shift[0])
                                + R::constant(0.5) * core * R::constant(a2),
                        );
                        for a in 1..4 {
                            tau.as_mut_slice()[a * n + k] -= R::constant(shift[a]);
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
                    let mut weights = ctx.allocate::<R>(product(&[12, n])?)?;
                    let a_vec = system.field.unwrap_or([0.; 3]);
                    let mut xc_current = [R::ZERO; 3];
                    for k in 0..n {
                        let (n_pauli, u) = point_fields(grid.as_slice(), j_u.as_slice(), k);
                        let v_tau: [f64; 4] =
                            std::array::from_fn(|a| lifted.kinetic.as_slice()[a * n + k].widen());
                        let (delta_v, w) = noncollinear::current_tau_derivatives(n_pauli, u, v_tau);
                        for a in 0..4 {
                            lifted.potentials.as_mut_slice()[a * n + k] += R::constant(delta_v[a]);
                            for axis in 0..3 {
                                weights.as_mut_slice()[(3 * a + axis) * n + k] =
                                    R::constant(0.5 * w[a][axis]);
                            }
                        }
                        if let Some(paw) = paw {
                            let core = paw.core.as_slice()[k];
                            if core != 0. {
                                for axis in 0..3 {
                                    xc_current[axis] += dv
                                        * R::constant(core)
                                        * (R::constant(w[0][axis])
                                            + R::constant(v_tau[0]) * R::constant(a_vec[axis]));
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
        system: &Spinor<R>,
        _d: &Matrix<R>,
        fields: &SpinorFields<R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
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
                        && v.iter().all(|&x| x == R::ZERO)
                        && k_slice.iter().all(|&x| x == R::ZERO)
                        && f_slice.iter().all(|&x| x == R::ZERO)
                    {
                        Matrix::<R>::zeros(m, m)
                    } else {
                        complex(&meta_matrix(integrals, gradients, &v, k_slice, f_slice)?)
                    }
                }
                _ => {
                    if a > 0 && v.iter().all(|&x| x == R::ZERO) {
                        Matrix::<R>::zeros(m, m)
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
                if w_slice.iter().any(|&x| x != R::ZERO) {
                    let curr = current_matrix(integrals, gradients, w_slice)?;
                    channel += curr.map(|val| Complex::new(R::ZERO, val));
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

impl<R: MolecularReal> EnergyTerm<Spinor<'_, R>> for ExchangeTerm {
    fn matrices(
        &self,
        system: &Spinor<R>,
        d: &Matrix<R>,
        fields: &SpinorFields<R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        let Some(screening) = system.shared.screening.as_ref() else {
            return Ok(());
        };
        let Screening { fraction, .. } = *screening;
        let a = R::constant(fraction);
        let (ctx, m) = (&system.integrals.context, system.integrals.m());
        let mut operator = Matrix::<R>::zeros(2 * m, 2 * m);
        for s in 0..2 {
            for t in 0..2 {
                let block = d.view((s * m, t * m), (m, m)).into_owned();
                let (_, k) = scf::jk(&screening.eri, m, &block);
                energies.add(
                    EnergySlot::ExactExchange,
                    -(R::constant(0.5) * a * (d.view((t * m, s * m), (m, m)) * &k).trace().re),
                );
                let mut view = operator.view_mut((s * m, t * m), (m, m));
                view -= k * Complex::new(a, R::ZERO);
            }
        }
        matrices.add(0, MatrixSlot::Exchange, operator);
        if let Some(frozen) = &screening.one_body {
            let frozen = round_real::<R>(frozen);
            energies.add(
                EnergySlot::ExactExchange,
                -(a * (&fields.charge * &frozen).trace().re),
            );
            matrices.add(
                0,
                MatrixSlot::Exchange,
                lift(&[-(frozen * Complex::new(a, R::ZERO))], m),
            );
        }
        energies.add(
            EnergySlot::ExactExchange,
            -R::constant(fraction * screening.constant),
        );
        if let (Some(spin), None) = (screening.spin.as_ref(), system.shared.gradients.as_ref()) {
            // The spheres' polarization functional is float64: the channels widened exactly, its
            // operators rounded once.
            let pauli: [DMatrix<f64>; 4] =
                std::array::from_fn(|c| fields.channels[c].map(|v| v.widen()));
            let (polarization, operators) = spin.vector_polarization(ctx, &pauli)?;
            energies.add(
                EnergySlot::ExactExchange,
                -R::constant(fraction * polarization),
            );
            let channels: Vec<Matrix<R>> = operators
                .iter()
                .map(|o| round_real::<R>(&(o * -fraction)))
                .collect();
            matrices.add(0, MatrixSlot::Exchange, lift(&channels, m));
        }
        Ok(())
    }
}

/// The spinor `+U` correction of the shells' `2p x 2p` occupations.
pub(crate) struct HubbardTerm {
    pub(crate) report: RefCell<Option<Vec<MolecularHubbardReport>>>,
}

impl<R: MolecularReal> EnergyTerm<Spinor<'_, R>> for HubbardTerm {
    fn matrices(
        &self,
        system: &Spinor<R>,
        d: &Matrix<R>,
        _fields: &SpinorFields<R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let Some(hubbard) = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.hubbard.as_ref())
        else {
            return Ok(());
        };
        // The shell algebra runs in the arithmetic of the run, on the projectors rounded once.
        let (energy, delta, report) = hubbard.evaluate_spinor(&integrals.context, d)?;
        energies.add(EnergySlot::Hubbard, energy);
        matrices.add(0, MatrixSlot::Hubbard, delta);
        *self.report.borrow_mut() = Some(report);
        Ok(())
    }
}

/// The spheres' exact Hartree and exchange-correlation remainders of the spinor
/// ([`crate::sphere_terms`]): the Hartree of the charge channel and the exchange-correlation of the
/// four Pauli channels through the noncollinear sphere
/// ([`mandacaru_paw::onecenter_xc::SphereXc::evaluate_pauli`]), the same point reduction the grid
/// takes. A zero magnetization is the collinear unpolarized evaluation. A molecule without the
/// spheres adds nothing.
pub(crate) struct SphereTerm;

impl<R: MolecularReal> EnergyTerm<Spinor<'_, R>> for SphereTerm {
    fn matrices(
        &self,
        system: &Spinor<R>,
        d: &Matrix<R>,
        _fields: &SpinorFields<R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let Some(spheres) = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())
        else {
            return Ok(());
        };
        let (hartree, xc, fock) = spheres.evaluate_spinor(&integrals.context, system.name, d)?;
        energies.add(EnergySlot::Hartree, hartree);
        energies.add(EnergySlot::Xc, xc);
        matrices.add(0, MatrixSlot::Augmentation, fock);
        Ok(())
    }
}

/// The PAW constant.
pub(crate) struct ConstantTerm;

impl<R: MolecularReal> EnergyTerm<Spinor<'_, R>> for ConstantTerm {
    fn matrices(
        &self,
        system: &Spinor<R>,
        _d: &Matrix<R>,
        _fields: &SpinorFields<R>,
        energies: &mut Energies<R>,
        _matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        if let Some(paw) = paw(system.integrals) {
            energies.add(EnergySlot::Constant, R::constant(paw.constant));
        }
        Ok(())
    }
}
