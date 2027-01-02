//! The linear-response operator of an unrestricted (collinear, spin-polarized) molecular
//! reference: spin-conserving excitations of both spins in the spin-orbital form.
//!
//! A trial vector holds an alpha block `y_a` (occupied x empty alpha orbitals, index
//! `i * v_a + a`) followed by a beta block `y_b`. It stands for the change of each spin's density
//! matrix `dD_s = sum_ia y_s,ia (|i_s><a_s| + |a_s><i_s|)`, and [`Unrestricted::sum`] returns
//! `(A + B) y = (e_a - e_i) y + <i_s| F1_s[dD_a, dD_b] |a_s>`, with `F1_s` the first-order change
//! of the reference's own Fock matrix of spin `s`: the exact second derivative of the energy the
//! unrestricted SCF minimizes, piece by piece, as for the closed shell ([`super::Response`]):
//!
//! - Kohn-Sham: the Hartree potential of the total transition density by the SCF's isolated
//!   Poisson solver, the PAW compensation pairs (quadratic in the total density matrix), the
//!   spin-resolved adiabatic XC kernel at the polarized ground density, and for HSE06 the
//!   short-range exact exchange of each spin and the second derivative of the spheres' spin
//!   polarization at the polarized reference (`molecular::paw::SpinTerms::polarization_kernel`);
//! - Hartree-Fock: the Coulomb kernel of both spins and each spin's exchange, on the SCF's pair
//!   factors transformed to each spin's canonical orbitals.
//!
//! [`Unrestricted::difference`] is `(A - B) y`: the gaps and the exchange and +U parts. A spin
//! channel with no occupied or no empty orbital contributes no transitions.
use super::{
    invalid,
    lane::{GridLane, GridWork, Kernels, Lanes},
    packed::{GridUse, Group, View},
    response::{check_reference, local_elements, mo_samples, pair_density, Factors},
    restricted::{
        add_pair_density_on, contract, exchange_products, local_elements_on, spread, Products,
        Selection,
    },
    Operator, Spin,
};
use crate::real::MolecularReal;
use crate::{dft, MeanField, MolecularIntegrals};
use mandacaru_math::{product, raised_tolerance, Buffer, Result};
use mandacaru_models::realtime;
use mandacaru_models::{xc_kernel, xc_kernel::Kernel};
use nalgebra::DMatrix;
use num_complex::Complex;

/// One spin's orbitals and the pieces of the kernel transformed to them.
pub(super) struct SpinChannel<R: MolecularReal = f64> {
    pub(super) o: usize,
    pub(super) v: usize,
    pub(super) orbitals: DMatrix<R>,
    pub(super) energies: Vec<R>,
    /// Canonical orbitals on the grid, `[orbital][point]` (Kohn-Sham with a grid kernel only).
    samples: Option<Buffer<R>>,
    /// Their gradients, `[axis][orbital][point]` (r2SCAN only).
    gradients: Option<Buffer<R>>,
    /// The PAW compensation pair factors' occupied-empty blocks (their weights are shared).
    pairs: Vec<DMatrix<R>>,
    factors: Option<Factors<R>>,
}
impl<R: MolecularReal> SpinChannel<R> {
    fn size(&self) -> usize {
        self.o * self.v
    }
    fn active(&self) -> bool {
        self.o > 0 && self.v > 0
    }
}

/// The spin-conserving response operator of an unrestricted reference.
pub struct Unrestricted<'a, R: MolecularReal = f64> {
    integrals: &'a MolecularIntegrals<R>,
    pub(super) channels: [SpinChannel<R>; 2],
    delta: Vec<R>,
    poisson: bool,
    pair_weights: Vec<f64>,
    xc: Option<Kernel<R>>,
    factor_coulomb: bool,
    exchange: R,
    polarization: Option<crate::paw::SphereKernels<R>>,
    meta: Option<xc_kernel::MetaKernel<R>>,
    /// The weights `v_tau,s / n_s` of the current-density term of `A - B` (`[spin][point]`,
    /// r2SCAN only).
    current: Option<Buffer<R>>,
    hubbard: Option<super::hubbard::HubbardKernel<R>>,
    /// The kernel of the spheres' exact Hartree and exchange-correlation remainders.
    sphere: Option<super::sphere_kernel::SphereKernel<'a, R>>,
    /// The rVV10 correlation's reference fields (`pbe+rvv10`): its kernel acts on the total
    /// density change `dn_up + dn_dn`, the same potential change for both spins.
    nonlocal: Option<mandacaru_models::nonlocal::Reference>,
    /// The Hartree and semilocal exchange-correlation response on the atom-centered grid of an
    /// all-electron reference (`super::engine_kernel`): it replaces the uniform-grid pipeline.
    engine: Option<super::engine_kernel::EngineKernel<R>>,
    /// The orbital-pair products applied so far (`super::restricted`).
    products: Products,
    /// The grid lanes of the operator and the whole-grid work they have done (`super::lane`).
    lanes: Lanes<R>,
}

impl<'a, R: MolecularReal> Unrestricted<'a, R> {
    /// The kernel of the eigenvalue problem: a meta-GGA's transition densities are integrated on
    /// the finer rule of [`super::engine_kernel::EngineKernel::transition`]. The operator built
    /// without it is the orbital Hessian of the SCF, which the Z-vector solves with.
    pub(super) fn refine_kernel(
        &mut self,
        integrals: &crate::MolecularIntegrals<R>,
        reference: &crate::MeanField<R>,
    ) -> mandacaru_math::Result<()> {
        let (Some(_), Some(name)) = (&self.engine, reference.functional.as_deref()) else {
            return Ok(());
        };
        let densities = &reference.densities;
        if let Some(fine) =
            super::engine_kernel::EngineKernel::transition(integrals, name, densities)?
        {
            self.engine = Some(fine);
        }
        Ok(())
    }

    /// The operator of `reference` (a converged unrestricted Hartree-Fock or Kohn-Sham state of
    /// `integrals`, open shell or not) for `coupling`.
    pub fn new(
        integrals: &'a MolecularIntegrals<R>,
        reference: &MeanField<R>,
        coupling: realtime::Kernel,
    ) -> Result<Self> {
        check_reference(integrals, reference)?;
        if reference.method != mandacaru_models::spin::SpinRep::Unrestricted
            || reference.densities.len() != 2
        {
            return Err(invalid(
                "the unrestricted response needs an unrestricted reference with two spin densities",
            ));
        }
        let ctx = &integrals.context;
        let m = integrals.m();
        let densities: Vec<DMatrix<Complex<R>>> = reference.densities.clone();
        let imaginary_limit = raised_tolerance::<R>(1e-12, 64);
        if densities
            .iter()
            .any(|d| d.shape() != (m, m) || d.iter().any(|z| z.im.mag() > imaginary_limit))
        {
            return Err(invalid("linear response needs real spin density matrices"));
        }
        // The reference's own Fock matrices; a screened hybrid's screening is built once.
        let functional = reference.functional.clone();
        let mut screening = match functional.as_deref() {
            Some(name) => integrals.screening(name)?,
            None => None,
        };
        let (focks, fields) = match functional.as_deref() {
            Some(name) => {
                let (focks, fields, _, _) = dft::response_with_shared(
                    integrals,
                    &densities,
                    name,
                    // A meta-GGA's Fock matrix needs the orbital gradients, as in the SCF.
                    if mandacaru_models::functional(name)?.requires_tau {
                        Some(dft::orbital_gradients(integrals)?)
                    } else {
                        None
                    }
                    .as_ref(),
                    screening.as_ref(),
                )?;
                (focks, Some(fields))
            }
            None => (
                super::reference_fock(integrals, reference, &densities)?,
                None,
            ),
        };
        let mut channels = Vec::with_capacity(2);
        for spin in 0..2 {
            let o = reference.particles[spin];
            if o > m {
                return Err(invalid("a spin channel holds more electrons than orbitals"));
            }
            let fock = focks[spin].map(|z| z.re);
            let label = format!("spin {spin}");
            let (energies, orbitals) = super::response::partition_stationary_real(
                &fock,
                &densities[spin].map(|z| z.re),
                o,
                &label,
            )?;
            if o > 0 && o < m {
                let energies_ref = &energies;
                let min_gap = (0..o)
                    .flat_map(|i| (o..m).map(move |a| (energies_ref[a] - energies_ref[i]).mag()))
                    .fold(R::constant(f64::INFINITY), |least, gap| {
                        if gap < least {
                            gap
                        } else {
                            least
                        }
                    });
                if min_gap <= raised_tolerance::<R>(1e-6, 64) {
                    return Err(invalid(format!(
                        "linear response needs a gap between the occupied and empty orbitals of \
                         spin {spin}"
                    )));
                }
            }
            channels.push(SpinChannel {
                o,
                v: m - o,
                orbitals,
                energies,
                samples: None,
                gradients: None,
                pairs: vec![],
                factors: None,
            });
        }
        // The degenerate multiplets of an all-electron molecule are turned into the frame of the
        // point group's Abelian subgroup (one for both spins), so that the orbitals carry irreps.
        if integrals.atomic.is_some() {
            let adapted = crate::irreps::OrbitalIrreps::adapted_frames(
                integrals,
                &[
                    (&channels[0].orbitals, channels[0].energies.as_slice()),
                    (&channels[1].orbitals, channels[1].energies.as_slice()),
                ],
            )?;
            if let Some(adapted) = adapted {
                for (channel, orbitals) in channels.iter_mut().zip(adapted) {
                    channel.orbitals = orbitals;
                }
            }
        }
        let delta: Vec<R> = channels
            .iter()
            .flat_map(|c| {
                (0..c.o)
                    .flat_map(move |i| (c.o..c.o + c.v).map(move |a| c.energies[a] - c.energies[i]))
            })
            .collect();
        if delta.is_empty() {
            return Err(invalid(
                "linear response needs at least one occupied and one empty orbital",
            ));
        }
        let [alpha, beta]: [SpinChannel<R>; 2] = channels
            .try_into()
            .map_err(|_| invalid("two spin channels expected"))?;
        let mut operator = Self {
            integrals,
            channels: [alpha, beta],
            delta,
            poisson: false,
            pair_weights: vec![],
            xc: None,
            factor_coulomb: false,
            exchange: R::ZERO,
            polarization: None,
            meta: None,
            current: None,
            hubbard: None,
            sphere: None,
            nonlocal: None,
            engine: None,
            products: Products::default(),
            lanes: Lanes::default(),
        };
        if coupling == realtime::Kernel::Independent {
            return Ok(operator);
        }
        // The spheres' polarization functional runs in the scalar of the calculation.
        let real: Vec<DMatrix<R>> = densities.iter().map(|d| d.map(|z| z.re)).collect();
        match (functional.as_deref(), fields) {
            (Some(name), Some(fields)) => {
                let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
                operator.sphere = super::sphere_kernel::SphereKernel::new(
                    integrals,
                    reference,
                    coupling == realtime::Kernel::Adiabatic,
                );
                operator.engine = super::engine_kernel::EngineKernel::new(
                    integrals,
                    name,
                    &densities,
                    coupling == realtime::Kernel::Adiabatic,
                )?;
                let on_grid = operator.engine.is_none();
                operator.poisson = on_grid;
                if let Some(paw) = paw {
                    operator.pair_weights = paw.pairs.weights().collect();
                    for channel in &mut operator.channels {
                        let (co, cv) = (
                            channel.orbitals.columns(0, channel.o).into_owned(),
                            channel.orbitals.columns(channel.o, channel.v).into_owned(),
                        );
                        channel.pairs = paw.pairs.iter().map(|(_, b)| b.block(&co, &cv)).collect();
                    }
                }
                let requires_tau = mandacaru_models::functional(name)?.requires_tau;
                if coupling == realtime::Kernel::Adiabatic && requires_tau && on_grid {
                    operator.meta = Some(super::meta::ground_kernel(
                        integrals,
                        &densities,
                        fields.valence.as_slice(),
                    )?);
                    operator.current = Some(super::meta::current_weights(
                        integrals,
                        name,
                        &densities,
                        fields.valence.as_slice(),
                    )?);
                }
                if coupling == realtime::Kernel::Adiabatic && !requires_tau && on_grid {
                    operator.xc = Some(super::lane::semilocal_kernel(
                        integrals,
                        name,
                        fields.valence.as_slice(),
                    )?);
                }
                // The rVV10 kernel of the total change, beside the semilocal or the meta-GGA
                // kernel alike (`super::lane`).
                if let (Some(b), true, realtime::Kernel::Adiabatic) = (
                    mandacaru_models::functional(name)?.nonlocal_b,
                    on_grid,
                    coupling,
                ) {
                    operator.nonlocal = Some(super::lane::nonlocal_reference(
                        integrals,
                        fields.valence.as_slice(),
                        paw.map(|p| p.core.as_slice()),
                        b,
                    )?);
                }
                if coupling == realtime::Kernel::Adiabatic {
                    if let Some(screening) = screening.take() {
                        let _memory = ctx.reserve(product(&[m, m, 8, 8])?)?;
                        for channel in &mut operator.channels {
                            channel.factors = Some(Factors::new(
                                &screening.eri,
                                &channel.orbitals,
                                channel.o,
                                true,
                            )?);
                        }
                        operator.exchange = R::constant(screening.fraction);
                        if let Some(terms) = screening.spin.as_ref() {
                            operator.polarization =
                                Some(terms.polarization_kernel(ctx, &real[0], &real[1])?);
                        }
                    }
                }
                let meta = operator.meta.is_some();
                for channel in &mut operator.channels {
                    if channel.active() && on_grid {
                        channel.samples = Some(mo_samples(integrals, &channel.orbitals)?);
                        if meta {
                            channel.gradients =
                                Some(super::meta::gradient_samples(integrals, &channel.orbitals)?);
                        }
                    }
                }
                if coupling == realtime::Kernel::Adiabatic {
                    if let Some(model) = integrals.hubbard() {
                        let [a, b] = &operator.channels;
                        operator.hubbard = Some(super::hubbard::HubbardKernel::new(
                            model,
                            &[(&a.orbitals, a.o), (&b.orbitals, b.o)],
                        ));
                    }
                }
            }
            (None, _) => {
                let exchange = coupling == realtime::Kernel::Adiabatic;
                let eri = R::whole_eri(integrals)?;
                let _memory = ctx.reserve(product(&[eri.m(), eri.m(), 8, 8])?)?;
                for channel in &mut operator.channels {
                    channel.factors =
                        Some(Factors::new(&eri, &channel.orbitals, channel.o, exchange)?);
                }
                operator.factor_coulomb = true;
                operator.exchange = if exchange { R::ONE } else { R::ZERO };
            }
            _ => return Err(invalid("a Kohn-Sham reference returned no grid fields")),
        }
        Ok(operator)
    }
    pub fn dimension(&self) -> usize {
        self.delta.len()
    }
    /// `e_a - e_i` of every transition, alpha then beta.
    pub fn delta(&self) -> &[R] {
        &self.delta
    }
    /// The occupied and empty orbital counts of spin `spin` (0 alpha, 1 beta).
    pub fn channel(&self, spin: usize) -> (usize, usize) {
        (self.channels[spin].o, self.channels[spin].v)
    }
    /// The canonical orbitals of spin `spin` in the orthonormal frame (columns, ascending energy).
    pub fn orbitals(&self, spin: usize) -> &DMatrix<R> {
        &self.channels[spin].orbitals
    }
    pub fn orbital_energies(&self, spin: usize) -> &[R] {
        &self.channels[spin].energies
    }
    /// The two spin blocks of the trial vector `y` (alpha then beta).
    pub fn matrices(&self, y: &[R]) -> [DMatrix<R>; 2] {
        let (a, b) = (&self.channels[0], &self.channels[1]);
        [
            DMatrix::from_row_slice(a.o, a.v, &y[..a.size()]),
            DMatrix::from_row_slice(b.o, b.v, &y[a.size()..a.size() + b.size()]),
        ]
    }
    fn flat(&self, k: &[DMatrix<R>; 2]) -> Vec<R> {
        let mut out = Vec::with_capacity(self.dimension());
        for (channel, k) in self.channels.iter().zip(k) {
            for i in 0..channel.o {
                for a in 0..channel.v {
                    out.push(k[(i, a)]);
                }
            }
        }
        out
    }
    /// The kernel terms of the shared grid pipeline (`super::lane`).
    fn kernels(&self) -> Kernels<'_, R> {
        Kernels {
            xc: self.xc.as_ref(),
            meta: self.meta.as_ref(),
            nonlocal: self.nonlocal.as_ref(),
        }
    }
    /// The grid part of the kernel of one trial vector: Hartree and XC, both spins.
    fn grid_kernel(&self, y: &[DMatrix<R>; 2], lane: &mut GridLane<R>) -> Result<[DMatrix<R>; 2]> {
        if self.meta.is_some() {
            return self.meta_grid_kernel(y, lane);
        }
        let grid = &self.integrals.grid;
        let n = grid.index.points();
        let densities = lane.densities.as_mut_slice();
        densities.fill(R::ZERO);
        for (s, channel) in self.channels.iter().enumerate() {
            if let Some(samples) = channel.samples.as_ref() {
                pair_density(
                    samples.as_slice(),
                    n,
                    channel.o,
                    channel.v,
                    &y[s],
                    &mut densities[s * n..(s + 1) * n],
                )?;
            }
        }
        lane.potential(self.integrals, &self.kernels())?;
        let potential = lane.potentials.as_slice();
        let dv = R::constant(grid.index.dv());
        let mut out = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        for (s, channel) in self.channels.iter().enumerate() {
            out[s] = match channel.samples.as_ref() {
                Some(samples) => local_elements(
                    samples.as_slice(),
                    n,
                    channel.o,
                    channel.v,
                    &potential[s * n..(s + 1) * n],
                    dv,
                )?,
                None => DMatrix::zeros(channel.o, channel.v),
            };
        }
        Ok(out)
    }
    /// The grid part of the kernel of one trial vector for r2SCAN: Hartree and the meta-GGA
    /// kernel of both spins' density, gradient and kinetic-density changes (`super::meta`).
    fn meta_grid_kernel(
        &self,
        y: &[DMatrix<R>; 2],
        lane: &mut GridLane<R>,
    ) -> Result<[DMatrix<R>; 2]> {
        let grid = &self.integrals.grid;
        let n = grid.index.points();
        {
            let [d_gradient, d_tau, _, _] = lane
                .meta
                .as_mut()
                .ok_or_else(|| invalid("a meta-GGA lane has no work arrays"))?;
            let densities = lane.densities.as_mut_slice();
            densities.fill(R::ZERO);
            d_gradient.as_mut_slice().fill(R::ZERO);
            d_tau.as_mut_slice().fill(R::ZERO);
            for (s, channel) in self.channels.iter().enumerate() {
                if let (Some(samples), Some(gradients)) =
                    (channel.samples.as_ref(), channel.gradients.as_ref())
                {
                    super::meta::changes(
                        super::meta::MetaBasis {
                            samples: samples.as_slice(),
                            gradients: gradients.as_slice(),
                            n,
                            m: channel.o + channel.v,
                        },
                        channel.o,
                        &y[s],
                        &mut densities[s * n..(s + 1) * n],
                        &mut d_gradient.as_mut_slice()[s * 3 * n..(s + 1) * 3 * n],
                        &mut d_tau.as_mut_slice()[s * n..(s + 1) * n],
                    )?;
                }
            }
        }
        lane.potential(self.integrals, &self.kernels())?;
        let potential = lane.potentials.as_slice();
        let [_, _, tau_out, flux] = lane
            .meta
            .as_ref()
            .ok_or_else(|| invalid("a meta-GGA lane has no work arrays"))?;
        let dv = R::constant(grid.index.dv());
        let mut out = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        for (s, channel) in self.channels.iter().enumerate() {
            out[s] = match (channel.samples.as_ref(), channel.gradients.as_ref()) {
                (Some(samples), Some(gradients)) => super::meta::elements(
                    super::meta::MetaBasis {
                        samples: samples.as_slice(),
                        gradients: gradients.as_slice(),
                        n,
                        m: channel.o + channel.v,
                    },
                    channel.o,
                    &potential[s * n..(s + 1) * n],
                    &tau_out.as_slice()[s * n..(s + 1) * n],
                    &flux.as_slice()[s * 3 * n..(s + 1) * 3 * n],
                    dv,
                )?,
                _ => DMatrix::zeros(channel.o, channel.v),
            };
        }
        Ok(out)
    }
    /// `<i_s| F1_s[dD_sym(y)] |a_s>` of every column: `(A + B) y - (e_a - e_i) y`.
    pub fn symmetric_kernel(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        if block.nrows() != self.dimension() {
            return Err(invalid(
                "a trial block does not match the response dimension",
            ));
        }
        let count = block.ncols();
        let ys: Vec<[DMatrix<R>; 2]> = (0..count)
            .map(|c| self.matrices(block.column(c).as_slice()))
            .collect();
        let mut kernels: Vec<[DMatrix<R>; 2]> = ys
            .iter()
            .map(|y| {
                [
                    DMatrix::zeros(y[0].nrows(), y[0].ncols()),
                    DMatrix::zeros(y[1].nrows(), y[1].ncols()),
                ]
            })
            .collect();
        if self.channels.iter().any(|c| c.samples.is_some()) {
            let grid = self.lanes.columns(
                self.integrals,
                self.poisson,
                &self.kernels(),
                count,
                |lane, c| self.grid_kernel(&ys[c], lane),
            )?;
            for (k, g) in kernels.iter_mut().zip(grid) {
                k[0] += &g[0];
                k[1] += &g[1];
            }
        }
        for (k, y) in kernels.iter_mut().zip(&ys) {
            if let Some(engine) = &self.engine {
                let [a, b] = &self.channels;
                let parts = engine.unrestricted(
                    self.integrals,
                    [(&a.orbitals, a.o), (&b.orbitals, b.o)],
                    [&y[0], &y[1]],
                )?;
                k[0] += &parts[0];
                k[1] += &parts[1];
            }
            // tr(dD_total B) = 2 sum_s B_s . y_s for each pair factor.
            for (p, &w) in self.pair_weights.iter().enumerate() {
                let moment: R = (0..2)
                    .map(|s| R::constant(2.) * self.channels[s].pairs[p].dot(&y[s]))
                    .sum();
                for s in 0..2 {
                    k[s] += &self.channels[s].pairs[p] * (R::constant(w) * moment);
                }
            }
            if self.factor_coulomb {
                let (fa, fb) = match (&self.channels[0].factors, &self.channels[1].factors) {
                    (Some(a), Some(b)) => (a, b),
                    _ => return Err(invalid("the Coulomb kernel lost its factors")),
                };
                for (p, &w) in fa.weights.iter().enumerate() {
                    let charge = R::constant(2.) * (fa.ov[p].dot(&y[0]) + fb.ov[p].dot(&y[1]));
                    k[0] += &fa.ov[p] * (w * charge);
                    k[1] += &fb.ov[p] * (w * charge);
                }
            }
            if self.exchange != R::ZERO {
                for s in 0..2 {
                    if let Some(factors) = &self.channels[s].factors {
                        k[s] -= factors.exchange(&y[s], R::ONE) * self.exchange;
                    }
                }
            }
            if let Some(hubbard) = &self.hubbard {
                let ctx = &self.integrals.context;
                let parts = hubbard.apply(ctx, super::hubbard::Mode::Unrestricted, y, false)?;
                k[0] += &parts[0];
                k[1] += &parts[1];
            }
            if let Some(sphere) = &self.sphere {
                let [a, b] = &self.channels;
                let parts = sphere.unrestricted([
                    (
                        &a.orbitals.columns(0, a.o),
                        &a.orbitals.columns(a.o, a.v),
                        &y[0],
                    ),
                    (
                        &b.orbitals.columns(0, b.o),
                        &b.orbitals.columns(b.o, b.v),
                        &y[1],
                    ),
                ])?;
                k[0] += &parts[0];
                k[1] += &parts[1];
            }
            if let Some(kernels) = &self.polarization {
                let change: Vec<DMatrix<R>> = (0..2)
                    .map(|s| {
                        let c = &self.channels[s];
                        let (co, cv) = (c.orbitals.columns(0, c.o), c.orbitals.columns(c.o, c.v));
                        let d = co * &y[s] * cv.transpose();
                        &d + d.transpose()
                    })
                    .collect();
                let focks = kernels.apply(&change[0], &change[1])?;
                for s in 0..2 {
                    let c = &self.channels[s];
                    let (co, cv) = (c.orbitals.columns(0, c.o), c.orbitals.columns(c.o, c.v));
                    k[s] -= co.transpose() * &focks[s] * cv * self.exchange;
                }
            }
        }
        self.count_symmetric(count);
        let mut out = DMatrix::zeros(self.dimension(), count);
        for (c, k) in kernels.iter().enumerate() {
            out.set_column(c, &nalgebra::DVector::from_vec(self.flat(k)));
        }
        Ok(out)
    }
    /// The orbital-pair products of `count` whole-space applications of the symmetric kernel
    /// (`super::restricted`): the restricted operator's count with every pair.
    fn count_symmetric(&self, count: usize) {
        let n = self.integrals.grid.index.points();
        let sizes = [self.channels[0].size(), self.channels[1].size()];
        if self.meta.is_none() {
            for (channel, &size) in self.channels.iter().zip(&sizes) {
                if channel.samples.is_some() {
                    self.products.add(count * 2 * size * n);
                }
            }
        }
        self.products
            .add(count * 2 * (sizes[0] + sizes[1]) * self.pair_weights.len());
        if self.factor_coulomb {
            let factor_count = self.channels[0]
                .factors
                .as_ref()
                .map_or(0, |f| f.weights.len());
            self.products
                .add(count * 2 * (sizes[0] + sizes[1]) * factor_count);
        }
        if self.exchange != R::ZERO {
            self.count_exchange(count);
        }
    }
    /// The orbital-pair products of the exchange of `count` whole-space applications.
    fn count_exchange(&self, count: usize) {
        for channel in &self.channels {
            if let Some(factors) = &channel.factors {
                self.products.add(
                    count
                        * exchange_products(
                            factors.weights.len(),
                            channel.size(),
                            channel.o,
                            channel.v,
                        ),
                );
            }
        }
    }
    /// `<i_s| F1_s[dD_anti(y)] |a_s>` of every column: `(A - B) y - (e_a - e_i) y` (exchange and
    /// +U).
    pub fn antisymmetric_kernel(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        if block.nrows() != self.dimension() {
            return Err(invalid(
                "a trial block does not match the response dimension",
            ));
        }
        let mut out = DMatrix::zeros(self.dimension(), block.ncols());
        let has_engine_meta = self.integrals.corrections.is_some()
            && self.engine.as_ref().is_some_and(|e| e.is_meta());
        if self.exchange == R::ZERO
            && self.hubbard.is_none()
            && self.current.is_none()
            && !has_engine_meta
        {
            return Ok(out);
        }
        for c in 0..block.ncols() {
            let y = self.matrices(block.column(c).as_slice());
            let mut k = [
                DMatrix::zeros(y[0].nrows(), y[0].ncols()),
                DMatrix::zeros(y[1].nrows(), y[1].ncols()),
            ];
            if self.exchange != R::ZERO {
                for s in 0..2 {
                    if let Some(factors) = &self.channels[s].factors {
                        k[s] = factors.exchange(&y[s], -R::ONE) * -self.exchange;
                    }
                }
            }
            if let Some(hubbard) = &self.hubbard {
                let parts = hubbard.apply(
                    &self.integrals.context,
                    super::hubbard::Mode::Unrestricted,
                    &y,
                    true,
                )?;
                k[0] += &parts[0];
                k[1] += &parts[1];
            }
            // The current-density term of tau~, each spin with its own weights.
            if let Some(weights) = &self.current {
                let n = self.integrals.grid.index.points();
                for (s, channel) in self.channels.iter().enumerate() {
                    if let (Some(samples), Some(gradients)) = (&channel.samples, &channel.gradients)
                    {
                        k[s] += super::meta::current_elements(
                            super::meta::MetaBasis {
                                samples: samples.as_slice(),
                                gradients: gradients.as_slice(),
                                n,
                                m: channel.o + channel.v,
                            },
                            channel.o,
                            &y[s],
                            &weights.as_slice()[s * n..(s + 1) * n],
                            R::constant(self.integrals.grid.index.dv()),
                        )?;
                    }
                }
            }
            if has_engine_meta {
                if let Some(engine) = &self.engine {
                    for (s, channel) in self.channels.iter().enumerate() {
                        if let Some(part) = engine.current_channel(
                            self.integrals,
                            s,
                            &channel.orbitals,
                            channel.o,
                            &y[s],
                        )? {
                            k[s] += part;
                        }
                    }
                }
            }
            out.set_column(c, &nalgebra::DVector::from_vec(self.flat(&k)));
        }
        if self.exchange != R::ZERO {
            self.count_exchange(block.ncols());
        }
        Ok(out)
    }
    /// `(A + B) block`.
    pub fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.symmetric_kernel(block)?,
        ))
    }
    /// `(A - B) block`.
    pub fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.antisymmetric_kernel(block)?,
        ))
    }
    /// `A block` (the Tamm-Dancoff operator).
    pub fn resonant(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let symmetric = self.symmetric_kernel(block)?;
        let antisymmetric = self.antisymmetric_kernel(block)?;
        Ok(super::with_gaps(
            &self.delta,
            block,
            (symmetric + antisymmetric) * R::constant(0.5),
        ))
    }
}

impl<R: MolecularReal> Operator<R> for Unrestricted<'_, R> {
    fn dimension(&self) -> usize {
        Unrestricted::dimension(self)
    }
    fn delta(&self) -> &[R] {
        Unrestricted::delta(self)
    }
    fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Unrestricted::sum(self, block)
    }
    fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Unrestricted::difference(self, block)
    }
    fn resonant(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Unrestricted::resonant(self, block)
    }
    fn spin(&self) -> Spin {
        Spin::Unrestricted
    }
    fn frames(&self) -> Vec<super::blocks::Frame<'_, R>> {
        self.channels
            .iter()
            .filter(|c| c.active())
            .map(|c| super::blocks::Frame {
                orbitals: &c.orbitals,
                occupied: c.o,
                empty: c.v,
            })
            .collect()
    }
    fn products(&self) -> u64 {
        self.products.get()
    }
    fn work(&self) -> GridWork {
        self.lanes.work()
    }
    fn release(&self) {
        self.lanes.release();
    }
}

impl<'a, R: MolecularReal> Group<R> for Unrestricted<'a, R> {
    type View<'s>
        = UnrestrictedView<'s, 'a, R>
    where
        Self: 's;
    fn view<'s>(&'s self, members: &[usize]) -> Result<Self::View<'s>> {
        let refuse = |term: &str| {
            Err(mandacaru_math::Error::Unsupported(format!(
                "the response operator has a {term} term with no pair-restricted form, so its \
                 applications cannot be taken apart by irrep"
            )))
        };
        if self.meta.is_some() {
            return refuse("meta-GGA");
        }
        if self.hubbard.is_some() {
            return refuse("+U");
        }
        if self.polarization.is_some() {
            return refuse("spin-polarization of a screened hybrid");
        }
        if self.exchange != R::ZERO && !self.factor_coulomb {
            return refuse("screened-hybrid exchange");
        }
        // Checked once here: a view's applications return plain vectors and cannot refuse, so a
        // Coulomb kernel without its factors would otherwise drop its term in silence.
        if self.factor_coulomb && self.channels.iter().any(|c| c.factors.is_none()) {
            return Err(invalid("the Coulomb kernel lost its factors"));
        }
        if members.iter().any(|&t| t >= self.dimension()) {
            return Err(invalid("an irrep names a transition out of range"));
        }
        let alpha = self.channels[0].size();
        let split = members.partition_point(|&t| t < alpha);
        let [a, b] = &self.channels;
        Ok(UnrestrictedView {
            parent: self,
            split,
            selections: [
                Selection::new(a.o, a.v, members[..split].iter().copied()),
                Selection::new(b.o, b.v, members[split..].iter().map(|&t| t - alpha)),
            ],
        })
    }
    fn grid(&self) -> Option<GridUse<'_, R>> {
        self.channels
            .iter()
            .any(|c| c.samples.is_some())
            .then(|| GridUse {
                integrals: self.integrals,
                poisson: self.poisson,
                kernels: self.kernels(),
                lanes: &self.lanes,
                mirror: None,
            })
    }
}

/// The spin-conserving response kernel over the orbital pairs of one irrep's transitions: the
/// same terms as [`Unrestricted`], each over only those pairs of each spin
/// (`super::restricted`), on vectors of their number (the alpha pairs, then the beta ones).
pub struct UnrestrictedView<'s, 'a, R: MolecularReal = f64> {
    parent: &'s Unrestricted<'a, R>,
    /// How many of the pairs are alpha.
    split: usize,
    selections: [Selection; 2],
}

impl<R: MolecularReal> UnrestrictedView<'_, '_, R> {
    /// The two spins' parts of a vector over the view's pairs.
    fn spins<'c>(&self, vector: &'c [R]) -> [&'c [R]; 2] {
        let (alpha, beta) = vector.split_at(self.split);
        [alpha, beta]
    }
    /// The orbital-pair products of one application of the exchange over the view's pairs.
    fn count_exchange(&self) {
        for (channel, selection) in self.parent.channels.iter().zip(&self.selections) {
            if let Some(factors) = &channel.factors {
                self.parent.products.add(exchange_products(
                    factors.weights.len(),
                    selection.pairs.len(),
                    selection.rows.len(),
                    selection.cols.len(),
                ));
            }
        }
    }
}

impl<R: MolecularReal> View<R> for UnrestrictedView<'_, '_, R> {
    fn symmetric(&self, y: &[R]) -> Vec<R> {
        let (p, sel) = (self.parent, &self.selections);
        let y = self.spins(y);
        let mut k = [vec![R::ZERO; self.split], vec![R::ZERO; y[1].len()]];
        // tr(dD_total B) = 2 sum_s B_s . y_s for each pair factor.
        for (q, &w) in p.pair_weights.iter().enumerate() {
            let moment: R = (0..2)
                .map(|s| R::constant(2.) * contract(&p.channels[s].pairs[q], &sel[s], y[s]))
                .sum();
            for s in 0..2 {
                spread(
                    &p.channels[s].pairs[q],
                    &sel[s],
                    R::constant(w) * moment,
                    &mut k[s],
                );
            }
        }
        if let Some(engine) = &p.engine {
            let [a, b] = &p.channels;
            let mut blocks = [DMatrix::zeros(a.o, a.v), DMatrix::zeros(b.o, b.v)];
            for s in 0..2 {
                for (&(i, e), &value) in sel[s].pairs.iter().zip(y[s]) {
                    blocks[s][(i, e)] = value;
                }
            }
            let parts = engine
                .unrestricted(
                    p.integrals,
                    [(&a.orbitals, a.o), (&b.orbitals, b.o)],
                    [&blocks[0], &blocks[1]],
                )
                .expect("the engine's response kernel of a converged reference");
            for s in 0..2 {
                for (x, &(i, e)) in k[s].iter_mut().zip(&sel[s].pairs) {
                    *x += parts[s][(i, e)];
                }
            }
        }
        if let Some(sphere) = &p.sphere {
            // The spheres' kernel works on each spin's whole occupied-empty block: the selected
            // pairs are placed in it and read back.
            let [a, b] = &p.channels;
            let mut blocks = [DMatrix::zeros(a.o, a.v), DMatrix::zeros(b.o, b.v)];
            for s in 0..2 {
                for (&(i, e), &value) in sel[s].pairs.iter().zip(y[s]) {
                    blocks[s][(i, e)] = value;
                }
            }
            let parts = sphere
                .unrestricted([
                    (
                        &a.orbitals.columns(0, a.o),
                        &a.orbitals.columns(a.o, a.v),
                        &blocks[0],
                    ),
                    (
                        &b.orbitals.columns(0, b.o),
                        &b.orbitals.columns(b.o, b.v),
                        &blocks[1],
                    ),
                ])
                .expect("the spheres' response kernel of a converged reference");
            for s in 0..2 {
                for (x, &(i, e)) in k[s].iter_mut().zip(&sel[s].pairs) {
                    *x += parts[s][(i, e)];
                }
            }
        }
        let pairs = y[0].len() + y[1].len();
        p.products.add(2 * pairs * p.pair_weights.len());
        if p.factor_coulomb {
            // `view` refused a kernel whose factors are missing, so both spins have them here.
            if let (Some(fa), Some(fb)) = (&p.channels[0].factors, &p.channels[1].factors) {
                for (q, &w) in fa.weights.iter().enumerate() {
                    let charge = R::constant(2.)
                        * (contract(&fa.ov[q], &sel[0], y[0]) + contract(&fb.ov[q], &sel[1], y[1]));
                    spread(&fa.ov[q], &sel[0], w * charge, &mut k[0]);
                    spread(&fb.ov[q], &sel[1], w * charge, &mut k[1]);
                }
                p.products.add(2 * pairs * fa.weights.len());
            }
        }
        if p.exchange != R::ZERO {
            for s in 0..2 {
                if let Some(factors) = &p.channels[s].factors {
                    for (x, e) in k[s]
                        .iter_mut()
                        .zip(factors.exchange_on(&sel[s], y[s], R::ONE))
                    {
                        *x -= e * p.exchange;
                    }
                }
            }
            self.count_exchange();
        }
        let [alpha, beta] = k;
        alpha.into_iter().chain(beta).collect()
    }
    fn antisymmetric(&self, y: &[R]) -> Vec<R> {
        let p = self.parent;
        let y = self.spins(y);
        let mut out = vec![R::ZERO; self.split + y[1].len()];
        if p.exchange == R::ZERO {
            return out;
        }
        for s in 0..2 {
            if let Some(factors) = &p.channels[s].factors {
                let offset = if s == 0 { 0 } else { self.split };
                for (r, e) in factors
                    .exchange_on(&self.selections[s], y[s], -R::ONE)
                    .into_iter()
                    .enumerate()
                {
                    out[offset + r] = e * -p.exchange;
                }
            }
        }
        self.count_exchange();
        out
    }
    fn put_density(&self, y: &[R], densities: &mut [R]) -> Result<()> {
        let p = self.parent;
        let n = p.integrals.grid.index.points();
        let y = self.spins(y);
        for (s, channel) in p.channels.iter().enumerate() {
            if let Some(samples) = channel.samples.as_ref() {
                add_pair_density_on(
                    samples.as_slice(),
                    n,
                    channel.o,
                    &self.selections[s],
                    y[s],
                    &mut densities[s * n..(s + 1) * n],
                )?;
                p.products.add(self.selections[s].pairs.len() * n);
            }
        }
        Ok(())
    }
    fn take_elements(&self, potentials: &[R]) -> Result<Vec<R>> {
        let p = self.parent;
        let grid = &p.integrals.grid.index;
        let n = grid.points();
        let mut out = Vec::new();
        for (s, channel) in p.channels.iter().enumerate() {
            match channel.samples.as_ref() {
                Some(samples) => {
                    out.extend(local_elements_on(
                        samples.as_slice(),
                        n,
                        channel.o,
                        &self.selections[s],
                        &potentials[s * n..(s + 1) * n],
                        R::constant(grid.dv()),
                    )?);
                    p.products.add(self.selections[s].pairs.len() * n);
                }
                None => out.extend(std::iter::repeat_n(R::ZERO, self.selections[s].pairs.len())),
            }
        }
        Ok(out)
    }
}
