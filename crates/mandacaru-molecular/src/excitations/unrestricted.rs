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
    lane::{GridLane, Kernels},
    response::{check_reference, local_elements, mo_samples, pair_density, Factors},
    restricted::{
        columns, contract, exchange_products, local_elements_on, pair_density_on, spread, Products,
        Selection,
    },
    Operator, Spin,
};
use crate::{dft, MeanField, MolecularIntegrals};
use mandacaru_math::{linalg::real_eigen, product, Buffer, Result, C64};
use mandacaru_models::realtime;
use mandacaru_models::{xc_kernel, xc_kernel::Kernel};
use nalgebra::DMatrix;

/// One spin's orbitals and the pieces of the kernel transformed to them.
pub(super) struct SpinChannel {
    pub(super) o: usize,
    pub(super) v: usize,
    pub(super) orbitals: DMatrix<f64>,
    pub(super) energies: Vec<f64>,
    /// Canonical orbitals on the grid, `[orbital][point]` (Kohn-Sham with a grid kernel only).
    samples: Option<Buffer<f64>>,
    /// Their gradients, `[axis][orbital][point]` (r2SCAN only).
    gradients: Option<Buffer<f64>>,
    /// The PAW compensation pair factors' occupied-empty blocks (their weights are shared).
    pairs: Vec<DMatrix<f64>>,
    factors: Option<Factors>,
}
impl SpinChannel {
    fn size(&self) -> usize {
        self.o * self.v
    }
    fn active(&self) -> bool {
        self.o > 0 && self.v > 0
    }
}

/// The spin-conserving response operator of an unrestricted reference.
pub struct Unrestricted<'a> {
    integrals: &'a MolecularIntegrals,
    pub(super) channels: [SpinChannel; 2],
    delta: Vec<f64>,
    poisson: bool,
    pair_weights: Vec<f64>,
    xc: Option<Kernel>,
    factor_coulomb: bool,
    exchange: f64,
    polarization: Option<crate::paw::SphereKernels>,
    meta: Option<xc_kernel::MetaKernel>,
    /// The weights `v_tau,s / n_s` of the current-density term of `A - B` (`[spin][point]`,
    /// r2SCAN only).
    current: Option<Buffer<f64>>,
    hubbard: Option<super::hubbard::HubbardKernel>,
    /// The rVV10 correlation's reference fields (`pbe+rvv10`): its kernel acts on the total
    /// density change `dn_up + dn_dn`, the same potential change for both spins.
    nonlocal: Option<mandacaru_models::nonlocal::Reference>,
    /// The orbital-pair products applied so far (`super::restricted`).
    products: Products,
}

impl<'a> Unrestricted<'a> {
    /// The operator of `reference` (a converged unrestricted Hartree-Fock or Kohn-Sham state of
    /// `integrals`, open shell or not) for `coupling`.
    pub fn new(
        integrals: &'a MolecularIntegrals,
        reference: &MeanField,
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
        let densities: Vec<DMatrix<C64>> = reference.densities.clone();
        if densities
            .iter()
            .any(|d| d.shape() != (m, m) || d.iter().any(|z| z.im.abs() > 1e-12))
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
            let (energies, orbitals) = real_eigen((&fock + fock.transpose()) * 0.5)?;
            let projector = orbitals.columns(0, o) * orbitals.columns(0, o).transpose();
            let stationarity = (projector - densities[spin].map(|z| z.re)).amax();
            if stationarity > 1e-6 {
                return Err(invalid(format!(
                    "the reference is not stationary: the occupied orbitals of spin {spin} differ \
                     from the lowest eigenvectors of its Fock matrix by {stationarity:.2e} (above 1e-6)"
                )));
            }
            if o > 0 && o < m && energies[o] - energies[o - 1] <= 1e-6 {
                return Err(invalid(format!(
                    "linear response needs a gap between the highest occupied and lowest empty \
                     orbital of spin {spin}"
                )));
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
        let delta: Vec<f64> = channels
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
        let [alpha, beta]: [SpinChannel; 2] = channels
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
            exchange: 0.,
            polarization: None,
            meta: None,
            current: None,
            hubbard: None,
            nonlocal: None,
            products: Products::default(),
        };
        if coupling == realtime::Kernel::Independent {
            return Ok(operator);
        }
        let real: Vec<DMatrix<f64>> = densities.iter().map(|d| d.map(|z| z.re)).collect();
        match (functional.as_deref(), fields) {
            (Some(name), Some(fields)) => {
                let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
                operator.poisson = true;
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
                if coupling == realtime::Kernel::Adiabatic && requires_tau {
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
                if coupling == realtime::Kernel::Adiabatic && !requires_tau {
                    operator.xc = Some(super::lane::semilocal_kernel(
                        integrals,
                        name,
                        fields.valence.as_slice(),
                    )?);
                }
                // The rVV10 kernel of the total change, beside the semilocal or the meta-GGA
                // kernel alike (`super::lane`).
                if let (Some(b), realtime::Kernel::Adiabatic) =
                    (mandacaru_models::functional(name)?.nonlocal_b, coupling)
                {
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
                        operator.exchange = screening.fraction;
                        if let Some(terms) = screening.spin.as_ref() {
                            operator.polarization =
                                Some(terms.polarization_kernel(ctx, &real[0], &real[1])?);
                        }
                    }
                }
                let meta = operator.meta.is_some();
                for channel in &mut operator.channels {
                    if channel.active() {
                        channel.samples = Some(mo_samples(integrals, &channel.orbitals)?);
                        if meta {
                            channel.gradients =
                                Some(super::meta::gradient_samples(integrals, &channel.orbitals)?);
                        }
                    }
                }
                if coupling == realtime::Kernel::Adiabatic {
                    if let Some(model) = integrals
                        .corrections
                        .as_ref()
                        .and_then(|c| c.hubbard.as_ref())
                    {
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
                let eri = integrals.eri()?;
                let _memory = ctx.reserve(product(&[eri.m(), eri.m(), 8, 8])?)?;
                for channel in &mut operator.channels {
                    channel.factors =
                        Some(Factors::new(&eri, &channel.orbitals, channel.o, exchange)?);
                }
                operator.factor_coulomb = true;
                operator.exchange = if exchange { 1. } else { 0. };
            }
            _ => return Err(invalid("a Kohn-Sham reference returned no grid fields")),
        }
        Ok(operator)
    }
    pub fn dimension(&self) -> usize {
        self.delta.len()
    }
    /// `e_a - e_i` of every transition, alpha then beta.
    pub fn delta(&self) -> &[f64] {
        &self.delta
    }
    /// The occupied and empty orbital counts of spin `spin` (0 alpha, 1 beta).
    pub fn channel(&self, spin: usize) -> (usize, usize) {
        (self.channels[spin].o, self.channels[spin].v)
    }
    /// The canonical orbitals of spin `spin` in the orthonormal frame (columns, ascending energy).
    pub fn orbitals(&self, spin: usize) -> &DMatrix<f64> {
        &self.channels[spin].orbitals
    }
    pub fn orbital_energies(&self, spin: usize) -> &[f64] {
        &self.channels[spin].energies
    }
    /// The two spin blocks of the trial vector `y` (alpha then beta).
    pub fn matrices(&self, y: &[f64]) -> [DMatrix<f64>; 2] {
        let (a, b) = (&self.channels[0], &self.channels[1]);
        [
            DMatrix::from_row_slice(a.o, a.v, &y[..a.size()]),
            DMatrix::from_row_slice(b.o, b.v, &y[a.size()..a.size() + b.size()]),
        ]
    }
    fn flat(&self, k: &[DMatrix<f64>; 2]) -> Vec<f64> {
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
    fn kernels(&self) -> Kernels<'_> {
        Kernels {
            xc: self.xc.as_ref(),
            meta: self.meta.as_ref(),
            nonlocal: self.nonlocal.as_ref(),
        }
    }
    /// The grid part of the kernel of one trial vector: Hartree and XC, both spins.
    fn grid_kernel(&self, y: &[DMatrix<f64>; 2], lane: &mut GridLane) -> Result<[DMatrix<f64>; 2]> {
        if self.meta.is_some() {
            return self.meta_grid_kernel(y, lane);
        }
        let grid = &self.integrals.grid;
        let n = grid.index.points();
        let densities = lane.densities.as_mut_slice();
        densities.fill(0.);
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
        let dv = grid.index.dv();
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
        y: &[DMatrix<f64>; 2],
        lane: &mut GridLane,
    ) -> Result<[DMatrix<f64>; 2]> {
        let grid = &self.integrals.grid;
        let n = grid.index.points();
        {
            let [d_gradient, d_tau, _, _] = lane
                .meta
                .as_mut()
                .ok_or_else(|| invalid("a meta-GGA lane has no work arrays"))?;
            let densities = lane.densities.as_mut_slice();
            densities.fill(0.);
            d_gradient.as_mut_slice().fill(0.);
            d_tau.as_mut_slice().fill(0.);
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
        let dv = grid.index.dv();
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
    pub fn symmetric_kernel(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        if block.nrows() != self.dimension() {
            return Err(invalid(
                "a trial block does not match the response dimension",
            ));
        }
        let count = block.ncols();
        let ys: Vec<[DMatrix<f64>; 2]> = (0..count)
            .map(|c| self.matrices(block.column(c).as_slice()))
            .collect();
        let mut kernels: Vec<[DMatrix<f64>; 2]> = ys
            .iter()
            .map(|y| {
                [
                    DMatrix::zeros(y[0].nrows(), y[0].ncols()),
                    DMatrix::zeros(y[1].nrows(), y[1].ncols()),
                ]
            })
            .collect();
        if self.channels.iter().any(|c| c.samples.is_some()) {
            let grid = GridLane::columns(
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
            // tr(dD_total B) = 2 sum_s B_s . y_s for each pair factor.
            for (p, &w) in self.pair_weights.iter().enumerate() {
                let moment: f64 = (0..2)
                    .map(|s| 2. * self.channels[s].pairs[p].dot(&y[s]))
                    .sum();
                for s in 0..2 {
                    k[s] += &self.channels[s].pairs[p] * (w * moment);
                }
            }
            if self.factor_coulomb {
                let (fa, fb) = match (&self.channels[0].factors, &self.channels[1].factors) {
                    (Some(a), Some(b)) => (a, b),
                    _ => return Err(invalid("the Coulomb kernel lost its factors")),
                };
                for (p, &w) in fa.weights.iter().enumerate() {
                    let charge = 2. * (fa.ov[p].dot(&y[0]) + fb.ov[p].dot(&y[1]));
                    k[0] += &fa.ov[p] * (w * charge);
                    k[1] += &fb.ov[p] * (w * charge);
                }
            }
            if self.exchange != 0. {
                for s in 0..2 {
                    if let Some(factors) = &self.channels[s].factors {
                        k[s] -= factors.exchange(&y[s], 1.) * self.exchange;
                    }
                }
            }
            if let Some(hubbard) = &self.hubbard {
                let ctx = &self.integrals.context;
                let parts = hubbard.apply(ctx, super::hubbard::Mode::Unrestricted, y, false)?;
                k[0] += &parts[0];
                k[1] += &parts[1];
            }
            if let Some(kernels) = &self.polarization {
                let change: Vec<DMatrix<f64>> = (0..2)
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
        if self.exchange != 0. {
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
    pub fn antisymmetric_kernel(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        if block.nrows() != self.dimension() {
            return Err(invalid(
                "a trial block does not match the response dimension",
            ));
        }
        let mut out = DMatrix::zeros(self.dimension(), block.ncols());
        if self.exchange == 0. && self.hubbard.is_none() && self.current.is_none() {
            return Ok(out);
        }
        for c in 0..block.ncols() {
            let y = self.matrices(block.column(c).as_slice());
            let mut k = [
                DMatrix::zeros(y[0].nrows(), y[0].ncols()),
                DMatrix::zeros(y[1].nrows(), y[1].ncols()),
            ];
            if self.exchange != 0. {
                for s in 0..2 {
                    if let Some(factors) = &self.channels[s].factors {
                        k[s] = factors.exchange(&y[s], -1.) * -self.exchange;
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
                            self.integrals.grid.index.dv(),
                        )?;
                    }
                }
            }
            out.set_column(c, &nalgebra::DVector::from_vec(self.flat(&k)));
        }
        if self.exchange != 0. {
            self.count_exchange(block.ncols());
        }
        Ok(out)
    }
    /// `(A + B) block`.
    pub fn sum(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.symmetric_kernel(block)?,
        ))
    }
    /// `(A - B) block`.
    pub fn difference(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.antisymmetric_kernel(block)?,
        ))
    }
    /// `A block` (the Tamm-Dancoff operator).
    pub fn resonant(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let symmetric = self.symmetric_kernel(block)?;
        let antisymmetric = self.antisymmetric_kernel(block)?;
        Ok(super::with_gaps(
            &self.delta,
            block,
            (symmetric + antisymmetric) * 0.5,
        ))
    }
}

impl Operator for Unrestricted<'_> {
    fn dimension(&self) -> usize {
        Unrestricted::dimension(self)
    }
    fn delta(&self) -> &[f64] {
        Unrestricted::delta(self)
    }
    fn sum(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Unrestricted::sum(self, block)
    }
    fn difference(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Unrestricted::difference(self, block)
    }
    fn resonant(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Unrestricted::resonant(self, block)
    }
    fn spin(&self) -> Spin {
        Spin::Unrestricted
    }
    fn frames(&self) -> Vec<super::blocks::Frame<'_>> {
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
}

impl<'a> super::Restrict for Unrestricted<'a> {
    type On<'s>
        = RestrictedUnrestricted<'s, 'a>
    where
        Self: 's;
    fn restrict<'s>(&'s self, members: &[usize]) -> Result<Self::On<'s>> {
        let refuse = |term: &str| {
            Err(mandacaru_math::Error::Unsupported(format!(
                "the response operator has a {term} term with no pair-restricted form, so it \
                 cannot be solved by irrep"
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
        if members.iter().any(|&t| t >= self.dimension()) {
            return Err(invalid("an irrep block names a transition out of range"));
        }
        let alpha = self.channels[0].size();
        let split = members.partition_point(|&t| t < alpha);
        let [a, b] = &self.channels;
        Ok(RestrictedUnrestricted {
            parent: self,
            delta: members.iter().map(|&t| self.delta[t]).collect(),
            split,
            selections: [
                Selection::new(a.o, a.v, members[..split].iter().copied()),
                Selection::new(b.o, b.v, members[split..].iter().map(|&t| t - alpha)),
            ],
        })
    }
}

/// The spin-conserving response operator over the orbital pairs of one irrep's block: the same
/// kernel as [`Unrestricted`], each pass over only the block's pairs of each spin
/// (`super::restricted`), on vectors of the block's length (the alpha pairs, then the beta ones).
pub struct RestrictedUnrestricted<'s, 'a> {
    parent: &'s Unrestricted<'a>,
    delta: Vec<f64>,
    /// How many of the block's pairs are alpha.
    split: usize,
    selections: [Selection; 2],
}

impl Unrestricted<'_> {
    /// The grid part of the kernel of one trial vector over the pairs of `selections` (`y` at
    /// those pairs, per spin): Hartree and XC, both spins.
    fn grid_kernel_on(
        &self,
        selections: &[Selection; 2],
        y: [&[f64]; 2],
        lane: &mut GridLane,
    ) -> Result<[Vec<f64>; 2]> {
        let grid = &self.integrals.grid;
        let n = grid.index.points();
        let densities = lane.densities.as_mut_slice();
        densities.fill(0.);
        for (s, channel) in self.channels.iter().enumerate() {
            if let Some(samples) = channel.samples.as_ref() {
                pair_density_on(
                    samples.as_slice(),
                    n,
                    channel.o,
                    &selections[s],
                    y[s],
                    &mut densities[s * n..(s + 1) * n],
                )?;
            }
        }
        lane.potential(self.integrals, &self.kernels())?;
        let potential = lane.potentials.as_slice();
        let dv = grid.index.dv();
        let one = |s: usize| match self.channels[s].samples.as_ref() {
            Some(samples) => local_elements_on(
                samples.as_slice(),
                n,
                self.channels[s].o,
                &selections[s],
                &potential[s * n..(s + 1) * n],
                dv,
            ),
            None => Ok(vec![0.; selections[s].pairs.len()]),
        };
        Ok([one(0)?, one(1)?])
    }
}

impl RestrictedUnrestricted<'_, '_> {
    /// The two spins' slices of a column of the block.
    fn spins<'c>(&self, column: &'c [f64]) -> [&'c [f64]; 2] {
        let (alpha, beta) = column.split_at(self.split);
        [alpha, beta]
    }
    fn check(&self, block: &DMatrix<f64>) -> Result<()> {
        if block.nrows() != self.delta.len() {
            return Err(invalid(
                "a trial block does not match the irrep's dimension",
            ));
        }
        Ok(())
    }
    /// The orbital-pair products of the exchange of `count` applications over the block.
    fn count_exchange(&self, count: usize) {
        for (channel, selection) in self.parent.channels.iter().zip(&self.selections) {
            if let Some(factors) = &channel.factors {
                self.parent.products.add(
                    count
                        * exchange_products(
                            factors.weights.len(),
                            selection.pairs.len(),
                            selection.rows.len(),
                            selection.cols.len(),
                        ),
                );
            }
        }
    }
    /// `<i_s| F1_s[dD_sym(y)] |a_s>` at the pairs of the block, of every column.
    fn symmetric_kernel(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        self.check(block)?;
        let (p, sel) = (self.parent, &self.selections);
        let count = block.ncols();
        let size = self.delta.len();
        let ys: Vec<[&[f64]; 2]> = columns(block)
            .into_iter()
            .map(|column| self.spins(column))
            .collect();
        let mut kernels: Vec<[Vec<f64>; 2]> =
            vec![[vec![0.; self.split], vec![0.; size - self.split]]; count];
        if p.channels.iter().any(|c| c.samples.is_some()) {
            let grid =
                GridLane::columns(p.integrals, p.poisson, &p.kernels(), count, |lane, c| {
                    p.grid_kernel_on(sel, ys[c], lane)
                })?;
            for (k, g) in kernels.iter_mut().zip(grid) {
                for (kernel, part) in k.iter_mut().zip(g) {
                    for (x, y) in kernel.iter_mut().zip(part) {
                        *x += y;
                    }
                }
            }
            for (channel, selection) in p.channels.iter().zip(sel) {
                if channel.samples.is_some() {
                    p.products
                        .add(count * 2 * selection.pairs.len() * p.integrals.grid.index.points());
                }
            }
        }
        for (k, y) in kernels.iter_mut().zip(&ys) {
            // tr(dD_total B) = 2 sum_s B_s . y_s for each pair factor.
            for (q, &w) in p.pair_weights.iter().enumerate() {
                let moment: f64 = (0..2)
                    .map(|s| 2. * contract(&p.channels[s].pairs[q], &sel[s], y[s]))
                    .sum();
                for s in 0..2 {
                    spread(&p.channels[s].pairs[q], &sel[s], w * moment, &mut k[s]);
                }
            }
            if p.factor_coulomb {
                let (fa, fb) = match (&p.channels[0].factors, &p.channels[1].factors) {
                    (Some(a), Some(b)) => (a, b),
                    _ => return Err(invalid("the Coulomb kernel lost its factors")),
                };
                for (q, &w) in fa.weights.iter().enumerate() {
                    let charge = 2.
                        * (contract(&fa.ov[q], &sel[0], y[0]) + contract(&fb.ov[q], &sel[1], y[1]));
                    spread(&fa.ov[q], &sel[0], w * charge, &mut k[0]);
                    spread(&fb.ov[q], &sel[1], w * charge, &mut k[1]);
                }
            }
            if p.exchange != 0. {
                for s in 0..2 {
                    if let Some(factors) = &p.channels[s].factors {
                        for (x, e) in k[s].iter_mut().zip(factors.exchange_on(&sel[s], y[s], 1.)) {
                            *x -= e * p.exchange;
                        }
                    }
                }
            }
        }
        let pairs = size;
        p.products.add(count * 2 * pairs * p.pair_weights.len());
        if p.factor_coulomb {
            let factor_count = p.channels[0]
                .factors
                .as_ref()
                .map_or(0, |f| f.weights.len());
            p.products.add(count * 2 * pairs * factor_count);
        }
        if p.exchange != 0. {
            self.count_exchange(count);
        }
        Ok(DMatrix::from_fn(size, count, |r, c| {
            if r < self.split {
                kernels[c][0][r]
            } else {
                kernels[c][1][r - self.split]
            }
        }))
    }
    /// `<i_s| F1_s[dD_anti(y)] |a_s>` at the pairs of the block, of every column (the exchange).
    fn antisymmetric_kernel(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        self.check(block)?;
        let p = self.parent;
        let mut out = DMatrix::zeros(self.delta.len(), block.ncols());
        if p.exchange == 0. {
            return Ok(out);
        }
        for (c, column) in columns(block).into_iter().enumerate() {
            let y = self.spins(column);
            for s in 0..2 {
                if let Some(factors) = &p.channels[s].factors {
                    let offset = if s == 0 { 0 } else { self.split };
                    for (r, e) in factors
                        .exchange_on(&self.selections[s], y[s], -1.)
                        .into_iter()
                        .enumerate()
                    {
                        out[(offset + r, c)] = e * -p.exchange;
                    }
                }
            }
        }
        self.count_exchange(block.ncols());
        Ok(out)
    }
}

impl Operator for RestrictedUnrestricted<'_, '_> {
    fn dimension(&self) -> usize {
        self.delta.len()
    }
    fn delta(&self) -> &[f64] {
        &self.delta
    }
    fn sum(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.symmetric_kernel(block)?,
        ))
    }
    fn difference(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.antisymmetric_kernel(block)?,
        ))
    }
    fn resonant(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let symmetric = self.symmetric_kernel(block)?;
        let antisymmetric = self.antisymmetric_kernel(block)?;
        Ok(super::with_gaps(
            &self.delta,
            block,
            (symmetric + antisymmetric) * 0.5,
        ))
    }
    fn spin(&self) -> Spin {
        Spin::Unrestricted
    }
}
