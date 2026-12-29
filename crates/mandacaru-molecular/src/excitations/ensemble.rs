//! Fractional-occupation (ensemble) linear-response excitations for molecular references.
//!
//! Each orbital pair `(i, a)` with occupation difference `f_i - f_a > 0` and positive energy gap
//! `eps_a - eps_i > 0` enters with symmetric Casida weight `s_{ia} = sqrt(f_i - f_a)`:
//! - `(A + B)` acts on `dD_sym = C (Y + Y^dagger) C^dagger` with `Y_{ia} = s_{ia} y_{ia}`;
//! - `(A - B)` acts on `dD_anti = C (Y - Y^dagger) C^dagger`;
//! - transition dipoles and velocities carry `s_{ia}`.
use super::{
    invalid,
    lane::{semilocal_kernel, GridLane, Kernels, Lanes},
    meta,
    response::stationary_eigenstates_complex,
    response::stationary_eigenstates_real,
    spinor::{
        blocks::{Blocked, Turnable},
        Spinors,
    },
    Approximation, Blocking, Channel, ExcitationSymmetry, Excitations, Operator, Request, Spin,
    Transition, IRREP_PURITY, MIXED,
};
use crate::real::MolecularReal;
use crate::spinor_irreps::double_generators;
use crate::{
    dft,
    integrals::Eri,
    multipoles::{gradient_integrals, position_integrals},
    scf, spinor_dft, MeanField, MolecularIntegrals,
};
use mandacaru_math::{fft::Poisson, product, raised_tolerance, Buffer, Result};
use mandacaru_models::{
    noncollinear,
    noncollinear_xc::SpinorMetaKernel,
    nonlocal,
    realtime::Kernel as Coupling,
    spin::SpinRep,
    xc_kernel::{Kernel as SemilocalKernel, NoncollinearKernel},
};
use nalgebra::{DMatrix, RealField};
use num_complex::Complex;

const OCC_DIFF_TOL: f64 = 1e-12;
const GAP_TOL: f64 = 1e-6;

#[derive(Clone, Copy)]
struct Pair<R = f64> {
    i: usize,
    a: usize,
    weight: R,
    gap: R,
}

fn collect_pairs<R: MolecularReal>(energies: &[R], occs: &[R]) -> Vec<Pair<R>> {
    let m = energies.len();
    let mut pairs = Vec::new();
    let (occupation_floor, gap_floor) = (
        R::constant(OCC_DIFF_TOL),
        raised_tolerance::<R>(GAP_TOL, 64),
    );
    for i in 0..m {
        for a in 0..m {
            let df = occs[i] - occs[a];
            let gap = energies[a] - energies[i];
            if df > occupation_floor && gap > gap_floor {
                pairs.push(Pair {
                    i,
                    a,
                    weight: df.root(),
                    gap,
                });
            }
        }
    }
    pairs
}

struct CollinearChannel<R: MolecularReal = f64> {
    orbitals: DMatrix<R>,
    energies: Vec<R>,
    pairs: Vec<Pair<R>>,
    offset: usize,
    samples: Option<Buffer<R>>,
    gradients: Option<Buffer<R>>,
}

struct EnsembleCollinear<'a, R: MolecularReal = f64> {
    integrals: &'a MolecularIntegrals<R>,
    spin: Spin,
    coupling: Coupling,
    channels: Vec<CollinearChannel<R>>,
    delta: Vec<R>,
    poisson: bool,
    xc: Option<SemilocalKernel<R>>,
    nonlocal: Option<nonlocal::Reference>,
    meta_kernel: Option<mandacaru_models::xc_kernel::MetaKernel<R>>,
    /// The kernel of an all-electron reference on the engine's points; no field is sampled.
    engine: Option<super::engine_kernel::EngineKernel<R>>,
    eri: Option<std::sync::Arc<Eri<R>>>,
    factor_coulomb: bool,
    exchange: R,
    polarization: Option<crate::paw::SphereKernels<R>>,
    pairs: Vec<(f64, DMatrix<R>)>,
    ao_samples: Option<Buffer<R>>,
    lanes: Lanes<R>,
}

impl<'a, R: MolecularReal> EnsembleCollinear<'a, R> {
    fn new(
        integrals: &'a MolecularIntegrals<R>,
        reference: &MeanField<R>,
        request: &Request,
    ) -> Result<Self> {
        let unrestricted = reference.method == SpinRep::Unrestricted;
        let spin = if unrestricted {
            if request.spin.is_some() {
                return Err(invalid(
                    "an unrestricted reference has spin-conserving excitations of both spins; \
                     spin='singlet' or 'triplet' is the spin adaptation of a closed shell (leave \
                     spin unset)",
                ));
            }
            Spin::Unrestricted
        } else {
            if request.spin == Some(Spin::Unrestricted) {
                return Err(invalid(
                    "a closed-shell reference is spin-adapted: ask for singlets or triplets",
                ));
            }
            request.spin.unwrap_or(Spin::Singlet)
        };
        let m = integrals.m();
        let n_channels = if unrestricted { 2 } else { 1 };
        if reference.densities.len() != n_channels
            || reference.densities.iter().any(|d| d.shape() != (m, m))
        {
            return Err(invalid("reference density dimensions do not match basis"));
        }
        let functional = reference.functional.clone();
        let mut screening = match functional.as_deref() {
            Some(name) => integrals.screening(name)?,
            None => None,
        };
        let (focks, fields) = match functional.as_deref() {
            Some(name) => {
                let orb_grads = if mandacaru_models::functional(name)?.requires_tau {
                    Some(dft::orbital_gradients(integrals)?)
                } else {
                    None
                };
                let (fock, fields, _, _) = dft::response_with_shared(
                    integrals,
                    &reference.densities,
                    name,
                    orb_grads.as_ref(),
                    screening.as_ref(),
                )?;
                (
                    fock.into_iter()
                        .map(|f| f.map(|z| z.re))
                        .collect::<Vec<_>>(),
                    Some(fields),
                )
            }
            None => (
                super::reference_fock(integrals, reference, &reference.densities)?
                    .into_iter()
                    .map(|f| f.map(|z| z.re))
                    .collect(),
                None,
            ),
        };
        let mut channels = Vec::with_capacity(n_channels);
        let mut delta = Vec::new();
        let mut offset = 0;
        for (s, (fock, density)) in focks.iter().zip(&reference.densities).enumerate() {
            let label = format!("channel {s}");
            let (energies, orbitals, occs) =
                stationary_eigenstates_real(fock, &density.map(|z| z.re), &label)?;
            let pairs = collect_pairs(&energies, &occs);
            for p in &pairs {
                delta.push(p.gap);
            }
            let n_pairs = pairs.len();
            channels.push(CollinearChannel {
                orbitals,
                energies,
                pairs,
                offset,
                samples: None,
                gradients: None,
            });
            offset += n_pairs;
        }
        if delta.is_empty() {
            return Err(invalid(
                "linear response needs at least one transition with nonzero occupation difference \
                 and positive gap",
            ));
        }

        let mut xc = None;
        let mut engine = None;
        let mut nonlocal = None;
        let mut meta_kernel = None;
        let mut eri = None;
        let mut factor_coulomb = false;
        let mut exchange = R::ZERO;
        let mut polarization = None;
        let singlet = spin == Spin::Singlet;
        // The grid Hartree kernel belongs to a functional: Hartree-Fock takes the Coulomb term
        // (the one-center corrections included) from its four-index integrals.
        let poisson = functional.is_some()
            && request.coupling != Coupling::Independent
            && (singlet || unrestricted);

        if request.coupling != Coupling::Independent {
            match (functional.as_deref(), fields) {
                (Some(name), Some(fields)) => {
                    let def = mandacaru_models::functional(name)?;
                    let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
                    engine = super::engine_kernel::EngineKernel::new(
                        integrals,
                        name,
                        &reference.densities,
                        request.coupling == Coupling::Adiabatic,
                    )?;
                    let on_grid = engine.is_none();
                    if request.coupling == Coupling::Adiabatic {
                        if on_grid && def.requires_tau {
                            meta_kernel = Some(meta::ground_kernel(
                                integrals,
                                &reference.densities,
                                fields.valence.as_slice(),
                            )?);
                            for ch in &mut channels {
                                ch.gradients =
                                    Some(meta::gradient_samples(integrals, &ch.orbitals)?);
                            }
                        } else if on_grid {
                            xc = Some(semilocal_kernel(
                                integrals,
                                name,
                                fields.valence.as_slice(),
                            )?);
                        }
                        if let (Some(b), true) = (def.nonlocal_b, on_grid) {
                            if singlet || unrestricted {
                                nonlocal = Some(super::lane::nonlocal_reference(
                                    integrals,
                                    fields.valence.as_slice(),
                                    paw.map(|p| p.core.as_slice()),
                                    b,
                                )?);
                            }
                        }
                        if let Some(scr) = screening.take() {
                            eri = Some(scr.eri.clone());
                            exchange = R::constant(scr.fraction);
                            if let Some(terms) = scr.spin.as_ref() {
                                // The spheres' polarization functional runs in the scalar of the
                                // calculation.
                                if unrestricted {
                                    let d0 = reference.densities[0].map(|z| z.re);
                                    let d1 = reference.densities[1].map(|z| z.re);
                                    polarization = Some(terms.polarization_kernel(
                                        &integrals.context,
                                        &d0,
                                        &d1,
                                    )?);
                                } else if !singlet {
                                    let d = reference.densities[0].map(|z| z.re);
                                    polarization = Some(terms.polarization_kernel(
                                        &integrals.context,
                                        &d,
                                        &d,
                                    )?);
                                }
                            }
                        }
                    }
                    if poisson || xc.is_some() || meta_kernel.is_some() {
                        for ch in &mut channels {
                            ch.samples =
                                Some(super::response::mo_samples(integrals, &ch.orbitals)?);
                        }
                    }
                }
                (None, _) => {
                    eri = Some(R::whole_eri(integrals)?);
                    factor_coulomb = singlet || unrestricted;
                    exchange = if request.coupling == Coupling::Adiabatic {
                        R::ONE
                    } else {
                        R::ZERO
                    };
                }
                _ => return Err(invalid("a Kohn-Sham reference returned no grid fields")),
            }
        }

        let ao_samples = if poisson || xc.is_some() || meta_kernel.is_some() {
            Some(super::response::mo_samples(
                integrals,
                &DMatrix::identity(m, m),
            )?)
        } else {
            None
        };
        let pairs = if poisson {
            if let Some(paw) = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref()) {
                let id = DMatrix::identity(m, m);
                paw.pairs
                    .iter()
                    .map(|(w, b)| (w, b.block(&id, &id)))
                    .collect()
            } else {
                vec![]
            }
        } else {
            vec![]
        };

        Ok(Self {
            integrals,
            spin,
            coupling: request.coupling,
            channels,
            delta,
            poisson,
            xc,
            nonlocal,
            meta_kernel,
            engine,
            eri,
            factor_coulomb,
            exchange,
            polarization,
            pairs,
            ao_samples,
            lanes: Lanes::default(),
        })
    }

    fn ao_density_change(&self, col: &[R], s: usize, antisymmetric: bool) -> DMatrix<R> {
        let ch = &self.channels[s];
        let m = ch.orbitals.nrows();
        let mut y_mo = DMatrix::zeros(m, m);
        for (idx, p) in ch.pairs.iter().enumerate() {
            y_mo[(p.i, p.a)] += p.weight * col[ch.offset + idx];
        }
        let sym = if antisymmetric {
            &y_mo - y_mo.transpose()
        } else {
            &y_mo + y_mo.transpose()
        };
        &ch.orbitals * sym * ch.orbitals.transpose()
    }

    fn grid_fock_change(
        &self,
        dd: &[DMatrix<R>],
        lane: &mut GridLane<R>,
    ) -> Result<Vec<DMatrix<R>>> {
        let m = self.integrals.m();
        let n = self.integrals.grid.index.points();
        let dv = R::constant(self.integrals.grid.index.dv());
        let ao_samples = self
            .ao_samples
            .as_ref()
            .ok_or_else(|| invalid("missing AO samples for grid kernel"))?;
        let (up, down) = lane.densities.as_mut_slice().split_at_mut(n);
        if dd.len() == 1 {
            let sign = if self.spin == Spin::Singlet {
                R::ONE
            } else {
                -R::ONE
            };
            fill_grid_density(ao_samples.as_slice(), n, m, &dd[0], up);
            for (d, u) in down.iter_mut().zip(up.iter()) {
                *d = sign * *u;
            }
        } else {
            fill_grid_density(ao_samples.as_slice(), n, m, &dd[0], up);
            fill_grid_density(ao_samples.as_slice(), n, m, &dd[1], down);
        }
        let kernels = Kernels {
            xc: self.xc.as_ref(),
            meta: self.meta_kernel.as_ref(),
            nonlocal: self.nonlocal.as_ref(),
        };
        lane.potential(self.integrals, &kernels)?;
        let mut out = Vec::with_capacity(dd.len());
        for s in 0..dd.len() {
            let pot = &lane.potentials.as_slice()[s * n..(s + 1) * n];
            out.push(integrate_ao_potential(ao_samples.as_slice(), n, m, pot, dv));
        }
        Ok(out)
    }

    fn apply_symmetric(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let mut out = DMatrix::zeros(self.dimension(), block.ncols());
        if self.coupling == Coupling::Independent {
            return Ok(out);
        }
        let m = self.integrals.m();
        let kernels = Kernels {
            xc: self.xc.as_ref(),
            meta: self.meta_kernel.as_ref(),
            nonlocal: self.nonlocal.as_ref(),
        };
        for c in 0..block.ncols() {
            let col = block.column(c);
            let dd: Vec<DMatrix<R>> = (0..self.channels.len())
                .map(|s| self.ao_density_change(col.as_slice(), s, false))
                .collect();
            let mut f1 = vec![DMatrix::<R>::zeros(m, m); self.channels.len()];
            if let Some(engine) = &self.engine {
                let sign = match self.spin {
                    Spin::Triplet => -R::ONE,
                    _ => R::ONE,
                };
                for (dst, src) in f1.iter_mut().zip(engine.fock_change(
                    self.integrals,
                    &dd,
                    sign,
                    self.poisson,
                )?) {
                    *dst += src;
                }
            } else if self.integrals.atomic.is_none()
                && (self.poisson || self.xc.is_some() || self.meta_kernel.is_some())
            {
                let grid_f1 =
                    self.lanes
                        .columns(self.integrals, self.poisson, &kernels, 1, |lane, _| {
                            self.grid_fock_change(&dd, lane)
                        })?;
                for (dst, src) in f1
                    .iter_mut()
                    .zip(grid_f1.into_iter().next().unwrap_or_default())
                {
                    *dst += src;
                }
            }
            if self.poisson && !self.pairs.is_empty() {
                let tot = if dd.len() == 1 {
                    &dd[0] * R::constant(2.)
                } else {
                    &dd[0] + &dd[1]
                };
                for (w, mat) in &self.pairs {
                    let val = mat.dot(&tot);
                    for f in &mut f1 {
                        *f += mat * (R::constant(*w) * val);
                    }
                }
            }
            if let Some(eri) = &self.eri {
                let tot = if dd.len() == 1 {
                    if self.spin == Spin::Singlet {
                        &dd[0] * R::constant(2.)
                    } else {
                        DMatrix::zeros(m, m)
                    }
                } else {
                    &dd[0] + &dd[1]
                };
                if self.factor_coulomb {
                    let tot_c = tot.map(|v| Complex::new(v, R::ZERO));
                    let (j, _) = scf::jk(eri, m, &tot_c);
                    let jr = j.map(|v| v.re);
                    for f in &mut f1 {
                        *f += &jr;
                    }
                }
                if self.exchange != R::ZERO {
                    for (s, d) in dd.iter().enumerate() {
                        let dc = d.map(|v| Complex::new(v, R::ZERO));
                        let (_, k) = scf::jk(eri, m, &dc);
                        f1[s] -= k.map(|v| v.re * self.exchange);
                    }
                }
            }
            if let Some(pol) = &self.polarization {
                let (d0, d1) = if dd.len() == 1 {
                    (dd[0].clone(), -&dd[0])
                } else {
                    (dd[0].clone(), dd[1].clone())
                };
                let [u0, u1] = pol.apply(&d0, &d1)?;
                f1[0] -= u0 * self.exchange;
                if dd.len() == 2 {
                    f1[1] -= u1 * self.exchange;
                }
            }
            for (s, ch) in self.channels.iter().enumerate() {
                let mo = ch.orbitals.transpose() * &f1[s] * &ch.orbitals;
                for (idx, p) in ch.pairs.iter().enumerate() {
                    out[(ch.offset + idx, c)] = p.weight * mo[(p.i, p.a)];
                }
            }
        }
        Ok(out)
    }

    fn apply_antisymmetric(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let mut out = DMatrix::zeros(self.dimension(), block.ncols());
        if self.coupling != Coupling::Adiabatic || self.exchange == R::ZERO {
            return Ok(out);
        }
        let m = self.integrals.m();
        if let Some(eri) = &self.eri {
            for c in 0..block.ncols() {
                let col = block.column(c);
                for (s, ch) in self.channels.iter().enumerate() {
                    let dd_anti = self.ao_density_change(col.as_slice(), s, true);
                    let dc = dd_anti.map(|v| Complex::new(v, R::ZERO));
                    let (_, k) = scf::jk(eri, m, &dc);
                    let f1 = k.map(|v| -v.re * self.exchange);
                    let mo = ch.orbitals.transpose() * f1 * &ch.orbitals;
                    for (idx, p) in ch.pairs.iter().enumerate() {
                        out[(ch.offset + idx, c)] = p.weight * mo[(p.i, p.a)];
                    }
                }
            }
        }
        Ok(out)
    }
}

impl<R: MolecularReal> Operator<R> for EnsembleCollinear<'_, R> {
    fn dimension(&self) -> usize {
        self.delta.len()
    }
    fn delta(&self) -> &[R] {
        &self.delta
    }
    fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.apply_symmetric(block)?,
        ))
    }
    fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.apply_antisymmetric(block)?,
        ))
    }
    fn resonant(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let sym = self.apply_symmetric(block)?;
        let anti = self.apply_antisymmetric(block)?;
        Ok(super::with_gaps(
            &self.delta,
            block,
            (sym + anti) * R::constant(0.5),
        ))
    }
    fn spin(&self) -> Spin {
        self.spin
    }
}

fn fill_grid_density<R: MolecularReal>(
    ao_samples: &[R],
    n: usize,
    m: usize,
    d: &DMatrix<R>,
    out: &mut [R],
) {
    let skip = R::constant(1e-16);
    out.fill(R::ZERO);
    for a in 0..m {
        let sa = &ao_samples[a * n..(a + 1) * n];
        let diag = d[(a, a)];
        if diag.mag() > skip {
            for k in 0..n {
                out[k] += diag * sa[k] * sa[k];
            }
        }
        for b in (a + 1)..m {
            let w = d[(a, b)] + d[(b, a)];
            if w.mag() > skip {
                let sb = &ao_samples[b * n..(b + 1) * n];
                for k in 0..n {
                    out[k] += w * sa[k] * sb[k];
                }
            }
        }
    }
}

fn integrate_ao_potential<R: MolecularReal>(
    ao_samples: &[R],
    n: usize,
    m: usize,
    pot: &[R],
    dv: R,
) -> DMatrix<R> {
    let mut out = DMatrix::zeros(m, m);
    for a in 0..m {
        let sa = &ao_samples[a * n..(a + 1) * n];
        for b in a..m {
            let sb = &ao_samples[b * n..(b + 1) * n];
            let val: R = (0..n).map(|k| sa[k] * pot[k] * sb[k]).sum::<R>() * dv;
            out[(a, b)] = val;
            out[(b, a)] = val;
        }
    }
    out
}

/// What an ensemble's excitations need of the reference and the molecule, spinor or collinear.
fn check_ensemble<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
) -> Result<()> {
    if integrals.grid.periodic || integrals.supercell.is_some() {
        return Err(invalid(
            "molecular linear response needs an isolated molecule, not a periodic supercell",
        ));
    }
    if !reference.converged {
        return Err(invalid(
            "linear response needs a converged reference; the SCF did not converge",
        ));
    }
    if let Some(name) = reference.functional.as_deref() {
        integrals
            .require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::Excitation)?;
    }
    Ok(())
}

/// The excitations of a spinor ensemble, in the precision of its integrals.
pub(super) fn spinor_excitations<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<Excitations<R>> {
    check_ensemble(integrals, reference)?;
    spinor_ensemble_excitations(integrals, reference, request)
}

pub(super) fn excitations<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<Excitations<R>> {
    check_ensemble(integrals, reference)?;
    let op = EnsembleCollinear::new(integrals, reference, request)?;
    let (solved, count) = super::roots(&op, request)?;
    let unrestricted = reference.method == SpinRep::Unrestricted;
    let singlet = op.spin == Spin::Singlet;
    let r = position_integrals(integrals, [0.; 3])?;
    let g = gradient_integrals(integrals)?;

    let mut energies = Vec::with_capacity(count);
    let mut oscillator_strengths = Vec::with_capacity(count);
    let mut transition_dipoles = Vec::with_capacity(count);
    let mut transition_velocities = Vec::with_capacity(count);
    let mut velocity_oscillator_strengths = Vec::with_capacity(count);
    let mut transitions = Vec::with_capacity(count);

    let factor = if unrestricted {
        R::ONE
    } else {
        R::constant(std::f64::consts::SQRT_2)
    };
    let (two_thirds, listed) = (R::constant(2. / 3.), R::constant(0.01));
    let r_mo: Vec<[DMatrix<R>; 3]> = op
        .channels
        .iter()
        .map(|ch| {
            r.clone()
                .map(|m_r| ch.orbitals.transpose() * m_r * &ch.orbitals)
        })
        .collect();
    let g_mo: Vec<[DMatrix<R>; 3]> = op
        .channels
        .iter()
        .map(|ch| {
            g.clone()
                .map(|m_g| ch.orbitals.transpose() * m_g * &ch.orbitals)
        })
        .collect();

    for root in 0..count {
        let omega = solved.values[root];
        let plus = solved.plus.column(root);
        let minus = solved.minus.column(root);
        let mut mu = [R::ZERO; 3];
        let mut vel = [R::ZERO; 3];
        let mut root_trans = Vec::new();
        for (s, ch) in op.channels.iter().enumerate() {
            for (idx, p) in ch.pairs.iter().enumerate() {
                let vp = plus[ch.offset + idx];
                let vm = minus[ch.offset + idx];
                let w = p.weight * factor;
                if singlet || unrestricted {
                    for axis in 0..3 {
                        mu[axis] += w * vp * r_mo[s][axis][(p.i, p.a)];
                        vel[axis] += w * vm * g_mo[s][axis][(p.i, p.a)];
                    }
                }
                let weight = vp * vm;
                if weight.mag() > listed {
                    root_trans.push(Transition {
                        channel: s,
                        occupied: p.i,
                        virtual_orbital: p.a,
                        weight,
                    });
                }
            }
        }
        root_trans.sort_by(|a, b| b.weight.mag().total_order(a.weight.mag()));
        energies.push(omega);
        oscillator_strengths.push(two_thirds * omega * mu.iter().map(|&x| x * x).sum::<R>());
        transition_dipoles.push(mu);
        velocity_oscillator_strengths
            .push(two_thirds * vel.iter().map(|&x| x * x).sum::<R>() / omega);
        transition_velocities.push(vel);
        transitions.push(root_trans);
    }

    let channels = op
        .channels
        .iter()
        .map(|ch| Channel {
            occupied: ch.orbitals.ncols(),
            virtual_orbitals: 0,
            orbital_energies: ch.energies.clone(),
            atomic_orbitals: &integrals.lowdin * &ch.orbitals,
        })
        .collect();

    Ok(Excitations {
        approximation: request.approximation,
        spin: op.spin,
        coupling: request.coupling,
        functional: reference.functional.clone(),
        energies,
        oscillator_strengths,
        transition_dipoles,
        transition_velocities,
        velocity_oscillator_strengths,
        plus: vec![],
        minus: vec![],
        transitions,
        nto_weights: vec![vec![]; count],
        one_center_hartree: None,
        one_center_xc: None,
        channels,
        spin_squared: None,
        reference_spin_squared: None,
        requested: request.num_states,
        added: count - request.num_states,
        residuals: solved.residuals[..count].to_vec(),
        iterations: solved.iterations,
        applications: solved.applications,
        products: solved.products,
        work: solved.work,
        symmetry: ExcitationSymmetry::unavailable("fractional-occupation ensemble"),
        spinor: None,
    })
}

struct EnsembleSpinor<'a, R: MolecularReal = f64> {
    integrals: &'a MolecularIntegrals<R>,
    coupling: Coupling,
    orbitals: DMatrix<Complex<R>>,
    energies: Vec<R>,
    occupations: Vec<R>,
    pairs: Vec<Pair<R>>,
    delta: Vec<R>,
    ao_samples: Buffer<R>,
    kernel: Option<NoncollinearKernel<R>>,
    meta_kernel: Option<(SpinorMetaKernel<R>, Buffer<R>, Buffer<R>)>,
    engine_kernel: Option<crate::atom_centered::kernel::SpinorXcKernel<R>>,
    engine_meta: Option<crate::atom_centered::spinor_meta::SpinorMetaXc<R>>,
    engine_nonlocal: Option<(
        f64,
        crate::atom_centered::nonlocal_kernel::NonlocalResponse<R>,
    )>,
    eri: Option<std::sync::Arc<Eri<R>>>,
    exchange: R,
    factor_coulomb: bool,
    pairs_paw: Vec<(f64, DMatrix<f64>)>,
}

impl<'a, R: MolecularReal> EnsembleSpinor<'a, R> {
    fn new(
        integrals: &'a MolecularIntegrals<R>,
        reference: &MeanField<R>,
        request: &Request,
    ) -> Result<Self> {
        let m = integrals.m();
        let d = reference
            .densities
            .first()
            .filter(|d| reference.densities.len() == 1 && d.shape() == (2 * m, 2 * m))
            .ok_or_else(|| invalid("a spinor reference has one 2m x 2m density matrix"))?;
        let spin_orbit = spinor_dft::spin_orbit_term(integrals)?;
        let fock = match reference.functional.as_deref() {
            Some(name) => {
                spinor_dft::spinor_response(integrals, d, name, spin_orbit.as_ref())?.fock
            }
            None => integrals
                .hartree_fock_operators(SpinRep::Spinor, std::slice::from_ref(d))?
                .1
                .remove(0),
        };
        let (energies, orbitals, occs) = stationary_eigenstates_complex(&fock, d, "spinor")?;
        let pairs = collect_pairs(&energies, &occs);
        if pairs.is_empty() {
            return Err(invalid(
                "spinor linear response needs at least one transition with nonzero occupation \
                 difference and positive gap",
            ));
        }
        let delta: Vec<R> = (0..2).flat_map(|_| pairs.iter().map(|p| p.gap)).collect();
        let ao_samples = super::response::mo_samples(integrals, &DMatrix::identity(m, m))?;
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();

        let mut kernel = None;
        let mut meta_kernel = None;
        let mut engine_kernel = None;
        let mut engine_meta = None;
        let mut engine_nonlocal = None;
        let mut eri = None;
        let mut exchange = R::ZERO;
        let mut factor_coulomb = false;

        if request.coupling != Coupling::Independent {
            if let Some(name) = reference.functional.as_deref() {
                let def = mandacaru_models::functional(name)?;
                let mut channels: Vec<DMatrix<R>> = (0..4)
                    .map(|a| noncollinear::component(d, m, a).map(|z| z.re))
                    .collect();
                if channels[1..4]
                    .iter()
                    .all(|c| c.amax() < super::spinor::per_type(1e-11, 1e-5))
                {
                    for c in &mut channels[1..4] {
                        c.fill(R::ZERO);
                    }
                }
                if let Some(engine) = integrals.atomic.as_deref() {
                    if request.coupling == Coupling::Adiabatic {
                        let l = &integrals.lowdin;
                        let ao: Vec<DMatrix<R>> =
                            channels.iter().map(|c| l * c * l.transpose()).collect();
                        if def.requires_tau {
                            engine_meta = Some(engine.spinor_meta_kernel(&ao)?);
                        } else {
                            engine_kernel = Some(engine.spinor_xc_kernel(name, &ao)?);
                        }
                        engine_nonlocal = super::spinor::engine_nonlocal_response(
                            integrals,
                            def.nonlocal_b,
                            &ao[0],
                        )?;
                        if let Some(scr) = integrals.screening(name)? {
                            eri = Some(scr.eri.clone());
                            exchange = R::constant(scr.fraction);
                        }
                    }
                } else {
                    let mut fields = ctx.allocate::<R>(product(&[4, n])?)?;
                    for (a, matrix) in channels.iter().enumerate() {
                        fill_grid_density(
                            ao_samples.as_slice(),
                            n,
                            m,
                            matrix,
                            &mut fields.as_mut_slice()[a * n..(a + 1) * n],
                        );
                    }
                    let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
                    if let Some(paw) = paw {
                        for k in 0..n {
                            fields.as_mut_slice()[k] += R::constant(paw.core.as_slice()[k]);
                        }
                    }
                    let relativistic = paw.is_some_and(|p| p.relativistic_exchange)
                        && def.semilocal.relativistic_exchange();
                    if request.coupling == Coupling::Adiabatic {
                        if def.requires_tau {
                            let gradients = dft::orbital_gradients(integrals)?;
                            let (tau, slopes) =
                                spinor_dft::meta_channels(integrals, &channels, &gradients, true)?;
                            let built = SpinorMetaKernel::new_relativistic(
                                ctx,
                                &integrals.grid,
                                fields.as_slice(),
                                tau.as_slice(),
                                slopes.as_slice(),
                                def.nonlocal_b,
                                relativistic,
                            )?;
                            let evaluated = mandacaru_models::noncollinear_xc::evaluate_meta_on(
                                ctx,
                                &integrals.grid,
                                &mut mandacaru_models::grid_xc::Stencil(&integrals.grid),
                                (fields.as_slice(), tau.as_slice(), Some(slopes.as_slice())),
                                name,
                                (relativistic, false),
                            )?;
                            let grad_samples =
                                meta::gradient_samples(integrals, &DMatrix::identity(m, m))?;
                            meta_kernel = Some((built, grad_samples, evaluated.kinetic));
                        } else {
                            kernel = Some(NoncollinearKernel::new(
                                ctx,
                                &integrals.grid,
                                fields.as_slice(),
                                name,
                                relativistic,
                            )?);
                        }
                        if let Some(scr) = integrals.screening(name)? {
                            eri = Some(scr.eri.clone());
                            exchange = R::constant(scr.fraction);
                        }
                    }
                }
            } else {
                eri = Some(R::whole_eri(integrals)?);
                factor_coulomb = true;
                exchange = if request.coupling == Coupling::Adiabatic {
                    R::ONE
                } else {
                    R::ZERO
                };
            }
        }

        let pairs_paw = if request.coupling != Coupling::Independent {
            if let Some(paw) = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref()) {
                let id = DMatrix::identity(m, m);
                paw.pairs
                    .iter()
                    .map(|(w, b)| (w, b.block(&id, &id)))
                    .collect()
            } else {
                vec![]
            }
        } else {
            vec![]
        };

        Ok(Self {
            integrals,
            coupling: request.coupling,
            orbitals,
            energies,
            occupations: occs,
            pairs,
            delta,
            ao_samples,
            kernel,
            meta_kernel,
            engine_kernel,
            engine_meta,
            engine_nonlocal,
            eri,
            exchange,
            factor_coulomb,
            pairs_paw,
        })
    }

    fn spinor_density_change(&self, col: &[R], antisymmetric: bool) -> DMatrix<Complex<R>> {
        let dim = self.orbitals.nrows();
        let half = self.pairs.len();
        let mut y_mo = DMatrix::zeros(dim, dim);
        for (idx, p) in self.pairs.iter().enumerate() {
            y_mo[(p.i, p.a)] += Complex::new(p.weight * col[idx], p.weight * col[half + idx]);
        }
        let op = if antisymmetric {
            &y_mo - y_mo.adjoint()
        } else {
            &y_mo + y_mo.adjoint()
        };
        &self.orbitals * op * self.orbitals.adjoint()
    }

    fn apply_symmetric(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let mut out = DMatrix::zeros(self.dimension(), block.ncols());
        if self.coupling == Coupling::Independent {
            return Ok(out);
        }
        let m = self.integrals.m();
        let n = self.integrals.grid.index.points();
        let dv = R::constant(self.integrals.grid.index.dv());
        let ctx = &self.integrals.context;
        let half = self.pairs.len();

        for c in 0..block.ncols() {
            let dd = self.spinor_density_change(block.column(c).as_slice(), false);
            let mut f1 = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);

            // Hartree + XC on grid, or on the engine's points of an all-electron reference.
            let has_kernel = self.kernel.is_some()
                || self.meta_kernel.is_some()
                || self.engine_kernel.is_some()
                || self.engine_meta.is_some();
            if self.integrals.atomic.is_some() {
                if self.eri.is_none() || has_kernel {
                    f1 = super::spinor::engine_change(
                        self.integrals,
                        self.engine_kernel.as_ref(),
                        self.engine_meta.as_ref(),
                        self.engine_nonlocal.as_ref().map(|n| &n.1),
                        &dd,
                    )?;
                }
            } else if self.eri.is_none() || has_kernel {
                let mut dn = ctx.allocate::<R>(4 * n)?;
                for a in 0..4 {
                    let comp = noncollinear::component(&dd, m, a).map(|z| z.re);
                    fill_grid_density(
                        self.ao_samples.as_slice(),
                        n,
                        m,
                        &comp,
                        &mut dn.as_mut_slice()[a * n..(a + 1) * n],
                    );
                }
                let mut poisson = Poisson::isolated(ctx, &self.integrals.grid)?;
                let mut src = ctx.allocate::<Complex<R>>(n)?;
                let mut vh = ctx.allocate::<Complex<R>>(n)?;
                for k in 0..n {
                    src.as_mut_slice()[k] = Complex::new(dn.as_slice()[k], R::ZERO);
                }
                poisson.solve_into(src.as_slice(), vh.as_mut_slice())?;
                let vh_re: Vec<R> = vh.as_slice().iter().map(|z| z.re).collect();
                let j_mat = integrate_ao_potential(self.ao_samples.as_slice(), n, m, &vh_re, dv)
                    .map(|v| Complex::new(v, R::ZERO));
                noncollinear::assemble_into(&mut f1, &[j_mat], m);

                // The PAW pair factors are held in float64 (`PawKohnSham::pairs`): each term is
                // taken there and rounded once.
                if !self.pairs_paw.is_empty() {
                    let charge = noncollinear::component(&dd, m, 0).map(|z| z.re.report());
                    for (w, mat) in &self.pairs_paw {
                        let val = mat.dot(&charge);
                        let p_mat = mat.map(|v| Complex::new(R::constant(v * *w * val), R::ZERO));
                        noncollinear::assemble_into(&mut f1, &[p_mat], m);
                    }
                }
                if let Some(kernel) = &self.kernel {
                    let mut dv_xc = ctx.allocate::<R>(4 * n)?;
                    let mut scratch = kernel.scratch(ctx)?;
                    kernel.apply(
                        ctx,
                        &self.integrals.grid,
                        dn.as_slice(),
                        dv_xc.as_mut_slice(),
                        &mut scratch,
                    )?;
                    let comps: Vec<DMatrix<Complex<R>>> = (0..4)
                        .map(|a| {
                            integrate_ao_potential(
                                self.ao_samples.as_slice(),
                                n,
                                m,
                                &dv_xc.as_slice()[a * n..(a + 1) * n],
                                dv,
                            )
                            .map(|v| Complex::new(v, R::ZERO))
                        })
                        .collect();
                    noncollinear::assemble_into(&mut f1, &comps, m);
                }
            }
            if let Some(eri) = &self.eri {
                if self.factor_coulomb {
                    let charge = dd.view((0, 0), (m, m)).into_owned() + dd.view((m, m), (m, m));
                    let (j, _) = scf::jk(eri, m, &charge);
                    let mut top = f1.view_mut((0, 0), (m, m));
                    top += &j;
                    let mut bot = f1.view_mut((m, m), (m, m));
                    bot += &j;
                }
                if self.exchange != R::ZERO {
                    for sb in 0..2 {
                        for sk in 0..2 {
                            let block_dd = dd.view((sb * m, sk * m), (m, m)).into_owned();
                            let (_, k) = scf::jk(eri, m, &block_dd);
                            let mut dst = f1.view_mut((sb * m, sk * m), (m, m));
                            dst -= &k * Complex::new(self.exchange, R::ZERO);
                        }
                    }
                }
            }
            let mo = self.orbitals.adjoint() * f1 * &self.orbitals;
            for (idx, p) in self.pairs.iter().enumerate() {
                let val = mo[(p.i, p.a)] * Complex::new(p.weight, R::ZERO);
                out[(idx, c)] = val.re;
                out[(half + idx, c)] = val.im;
            }
        }
        Ok(out)
    }

    fn apply_antisymmetric(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let mut out = DMatrix::zeros(self.dimension(), block.ncols());
        if self.coupling != Coupling::Adiabatic || self.exchange == R::ZERO {
            return Ok(out);
        }
        let m = self.integrals.m();
        let half = self.pairs.len();
        if let Some(eri) = &self.eri {
            for c in 0..block.ncols() {
                let dd = self.spinor_density_change(block.column(c).as_slice(), true);
                let mut f1 = DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
                for sb in 0..2 {
                    for sk in 0..2 {
                        let block_dd = dd.view((sb * m, sk * m), (m, m)).into_owned();
                        let (_, k) = scf::jk(eri, m, &block_dd);
                        let mut dst = f1.view_mut((sb * m, sk * m), (m, m));
                        dst -= &k * Complex::new(self.exchange, R::ZERO);
                    }
                }
                let mo = self.orbitals.adjoint() * f1 * &self.orbitals;
                for (idx, p) in self.pairs.iter().enumerate() {
                    let val = mo[(p.i, p.a)] * Complex::new(p.weight, R::ZERO);
                    out[(idx, c)] = val.re;
                    out[(half + idx, c)] = val.im;
                }
            }
        }
        Ok(out)
    }
}

impl<R: MolecularReal> Operator<R> for EnsembleSpinor<'_, R> {
    fn dimension(&self) -> usize {
        self.delta.len()
    }
    fn delta(&self) -> &[R] {
        &self.delta
    }
    fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.apply_symmetric(block)?,
        ))
    }
    fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        Ok(super::with_gaps(
            &self.delta,
            block,
            self.apply_antisymmetric(block)?,
        ))
    }
    fn resonant(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let sym = self.apply_symmetric(block)?;
        let anti = self.apply_antisymmetric(block)?;
        Ok(super::with_gaps(
            &self.delta,
            block,
            (sym + anti) * R::constant(0.5),
        ))
    }
    fn spin(&self) -> Spin {
        Spin::Spinor
    }
}

/// The pairs' complex amplitudes `K` sit in a matrix over all the spinors, so a turn of the
/// spinors within a level of one occupation turns them among themselves.
impl<R: MolecularReal> Turnable<R> for EnsembleSpinor<'_, R> {
    fn complex_len(&self) -> usize {
        self.pairs.len()
    }
    fn part_on(&self, block: &DMatrix<R>, plus: bool, minus: bool) -> Result<DMatrix<R>> {
        match (plus, minus) {
            (true, false) => self.sum(block),
            (false, true) => self.difference(block),
            _ => self.resonant(block),
        }
    }
    fn rotate(
        &self,
        column: &[R],
        left: &DMatrix<Complex<R>>,
        right: &DMatrix<Complex<R>>,
    ) -> Vec<R> {
        let half = self.pairs.len();
        let n = self.orbitals.ncols();
        let mut k = DMatrix::zeros(n, n);
        for (idx, p) in self.pairs.iter().enumerate() {
            k[(p.i, p.a)] = Complex::new(column[idx], column[half + idx]);
        }
        let turned = left * k * right;
        let mut out = vec![R::ZERO; 2 * half];
        for (idx, p) in self.pairs.iter().enumerate() {
            out[idx] = turned[(p.i, p.a)].re;
            out[half + idx] = turned[(p.i, p.a)].im;
        }
        out
    }
}

/// The double-group labels of the roots, or the reason there are none: a root's amplitudes in the
/// turned spinors lie in one irrep.
fn labels<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    blocked: &Blocked<'_, R, EnsembleSpinor<'_, R>>,
    plus: &DMatrix<R>,
    taken: &[usize],
) -> Result<ExcitationSymmetry> {
    let generators = match double_generators(integrals)? {
        Ok(generators) => generators,
        Err(reason) => return Ok(ExcitationSymmetry::unavailable(reason)),
    };
    let turned = blocked.adapted(plus);
    let (mut names, mut impurity) = (vec![], vec![]);
    let mut transitions: Vec<(String, usize)> = vec![];
    for &column in taken {
        let (bits, weight) = blocked.irrep_of(&turned, column);
        let rest = (R::ONE - weight).report().max(0.);
        let name = if rest <= IRREP_PURITY {
            generators.irrep_names[bits].clone()
        } else {
            MIXED.to_string()
        };
        match transitions.iter_mut().find(|(held, _)| *held == name) {
            Some((_, count)) => *count += 1,
            None => transitions.push((name.clone(), 1)),
        }
        names.push(name);
        impurity.push(rest);
    }
    Ok(ExcitationSymmetry {
        subgroup: generators.subgroup,
        transitions,
        labels: names,
        impurity,
        blocked: true,
        reason: None,
        leakage: Some(blocked.leakage.report()),
    })
}

fn spinor_ensemble_excitations<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<Excitations<R>> {
    if request.spin.is_some() {
        return Err(invalid("a spinor reference mixes spins: leave spin unset"));
    }
    let op = EnsembleSpinor::new(integrals, reference, request)?;
    if request.num_states > op.pairs.len() {
        return Err(invalid(format!(
            "num_states={} exceeds the {} occupied-to-empty spinor transitions of this basis",
            request.num_states,
            op.pairs.len()
        )));
    }
    let mut doubled = request.clone();
    doubled.num_states = (2 * request.num_states).min(op.dimension());
    // The operator applied by double-group irrep where the molecule allows it.
    let parts: &[(bool, bool)] = match request.approximation {
        Approximation::TammDancoff => &[(true, true)],
        Approximation::Casida => &[(true, false), (false, true)],
    };
    let (blocked, not_blocked) = match request.irrep_blocks {
        Blocking::Auto => {
            let pairs: Vec<(usize, usize)> = op.pairs.iter().map(|p| (p.i, p.a)).collect();
            let reference = (&op.orbitals, &op.energies[..], &op.occupations[..]);
            match Blocked::over_orbitals(integrals, &op, reference, &pairs, parts)? {
                Ok(blocked) => (Some(blocked), None),
                Err(reason) => (None, Some(reason)),
            }
        }
        Blocking::Off => (None, Some("irrep blocking is off".to_string())),
    };
    // A search that fails inside the blocks solves the operator whole, with the reason.
    let (mut solved, count, blocked, not_blocked) = match blocked {
        Some(b) => match super::roots(&b, &doubled) {
            Ok((solved, count)) => (solved, count, Some(b), not_blocked),
            Err(error) => {
                let (solved, count) = super::roots(&op, &doubled)?;
                let why = format!("the search by irrep failed ({error})");
                (solved, count, None, Some(why))
            }
        },
        None => {
            let (solved, count) = super::roots(&op, &doubled)?;
            (solved, count, None, not_blocked)
        }
    };
    if let Some(blocked) = &blocked {
        solved.plus = blocked.canonical(&solved.plus);
        solved.minus = blocked.canonical(&solved.minus);
    }
    // The solved column of each state.
    let mut taken = vec![];

    let m = integrals.m();
    let r = position_integrals(integrals, [0.; 3])?;
    let g = gradient_integrals(integrals)?;
    let r_mo: [DMatrix<Complex<R>>; 3] = r.map(|mat| {
        let mut full = DMatrix::zeros(2 * m, 2 * m);
        noncollinear::assemble_into(&mut full, &[mat.map(|x| Complex::new(x, R::ZERO))], m);
        op.orbitals.adjoint() * full * &op.orbitals
    });
    let g_mo: [DMatrix<Complex<R>>; 3] = g.map(|mat| {
        let mut full = DMatrix::zeros(2 * m, 2 * m);
        noncollinear::assemble_into(&mut full, &[mat.map(|x| Complex::new(x, R::ZERO))], m);
        op.orbitals.adjoint() * full * &op.orbitals
    });

    let half = op.pairs.len();
    let mut energies = Vec::new();
    let mut oscillator_strengths = Vec::new();
    let mut transition_dipoles = Vec::new();
    let mut transition_velocities = Vec::new();
    let mut velocity_oscillator_strengths = Vec::new();
    let mut spinor_dipoles = Vec::new();
    let mut spinor_velocities = Vec::new();
    let mut residuals = Vec::new();
    let mut transitions = Vec::new();

    let mut idx = 0;
    while idx < count && energies.len() < request.num_states {
        let omega = solved.values[idx];
        let plus = solved.plus.column(idx);
        let minus = solved.minus.column(idx);
        let mut mu = [Complex::new(R::ZERO, R::ZERO); 3];
        let mut vel = [Complex::new(R::ZERO, R::ZERO); 3];
        let mut root_trans = Vec::new();
        for (k, p) in op.pairs.iter().enumerate() {
            let vp = Complex::new(plus[k], plus[half + k]);
            let vm = Complex::new(minus[k], minus[half + k]);
            let half = Complex::new(R::constant(0.5), R::ZERO);
            let x = (vp + vm) * half;
            let y = (vp - vm) * half;
            for axis in 0..3 {
                let wr = r_mo[axis][(p.i, p.a)] * Complex::new(p.weight, R::ZERO);
                let wg = g_mo[axis][(p.i, p.a)] * Complex::new(p.weight, R::ZERO);
                mu[axis] += wr * x + (wr * y).conj();
                vel[axis] += wg * x - (wg * y).conj();
            }
            let weight = RealField::max(vp.norm_sqr(), R::ZERO);
            if weight > R::constant(0.01) {
                root_trans.push(Transition {
                    channel: 0,
                    occupied: p.i,
                    virtual_orbital: p.a,
                    weight,
                });
            }
        }
        let mu_re = mu.map(|z| z.re.hyp(z.im));
        let vel_re = vel.map(|z| z.re.hyp(z.im));
        taken.push(idx);
        energies.push(omega);
        oscillator_strengths
            .push(R::constant(2. / 3.) * omega * mu.iter().map(|z| z.norm_sqr()).sum::<R>());
        transition_dipoles.push(mu_re);
        velocity_oscillator_strengths
            .push(R::constant(2. / 3.) * vel.iter().map(|z| z.norm_sqr()).sum::<R>() / omega);
        transition_velocities.push(vel_re);
        spinor_dipoles.push(mu);
        spinor_velocities.push(vel);
        residuals.push(solved.residuals[idx]);
        transitions.push(root_trans);
        // Each complex spinor root appears as a real pair `(k, i k)`.
        if idx + 1 < count
            && (solved.values[idx + 1] - omega).mag() < super::spinor::per_type(1e-6, 1e-4)
        {
            idx += 2;
        } else {
            idx += 1;
        }
    }

    let mut lowdin = DMatrix::zeros(2 * m, 2 * m);
    noncollinear::assemble_into(
        &mut lowdin,
        &[integrals.lowdin.map(|x| Complex::new(x, R::ZERO))],
        m,
    );
    let symmetry = match &blocked {
        Some(blocked) => labels(integrals, blocked, &solved.plus, &taken)?,
        None => ExcitationSymmetry::unavailable(
            not_blocked.unwrap_or_else(|| "fractional-occupation ensemble".into()),
        ),
    };

    Ok(Excitations {
        approximation: request.approximation,
        spin: Spin::Spinor,
        coupling: request.coupling,
        functional: reference.functional.clone(),
        energies: energies.clone(),
        oscillator_strengths,
        transition_dipoles,
        transition_velocities,
        velocity_oscillator_strengths,
        plus: vec![],
        minus: vec![],
        transitions,
        nto_weights: vec![vec![]; energies.len()],
        one_center_hartree: None,
        one_center_xc: None,
        channels: vec![Channel {
            occupied: op.orbitals.ncols(),
            virtual_orbitals: 0,
            orbital_energies: op.energies,
            atomic_orbitals: DMatrix::zeros(0, 0),
        }],
        spin_squared: None,
        reference_spin_squared: None,
        requested: request.num_states,
        added: 0,
        residuals,
        iterations: solved.iterations,
        applications: solved.applications,
        products: solved.products,
        work: solved.work,
        symmetry,
        spinor: Some(Spinors {
            transition_dipoles: spinor_dipoles,
            transition_velocities: spinor_velocities,
            plus: vec![],
            minus: vec![],
            atomic_orbitals: lowdin * &op.orbitals,
        }),
    })
}
