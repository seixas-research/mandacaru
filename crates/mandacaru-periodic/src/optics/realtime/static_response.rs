use super::*;

/// The adiabatic ramp of [`Prepared::ramp_response`], the cross-check of the static response:
/// `A` rises over `RAMP` a.u. (sin^2), is held for `SETTLE` a.u., and the current is
/// averaged over the next `AVERAGE` a.u. (the window's error is 0.23 % on LiH; a 20 a.u. window
/// left 1.1 %).
const RAMP: f64 = 100.;
const SETTLE: f64 = 20.;
const AVERAGE: f64 = 80.;
/// The largest density-matrix change at which the static self-consistency stops.
pub const STATIC_TOLERANCE: f64 = 1e-12;
/// The iterations the static self-consistency may take at each sign of the field.
pub const STATIC_ITERATIONS: usize = 300;
/// The densities the static self-consistency extrapolates from (Pulay's DIIS).
const STATIC_HISTORY: usize = 8;

/// One DIIS step of the static self-consistency: the combination `sum c_i (d_i + beta r_i)` of
/// the kept inputs `d_i` and residuals `r_i = F(d_i) - d_i` (each a list of per-point density
/// matrices) whose residual `sum c_i r_i` is shortest in the Frobenius norm, with
/// `sum c_i = 1`. With one input, or with linearly dependent residuals (the history then
/// restarts from the newest), it is linear mixing by `beta`.
fn diis_step(history: &mut Vec<(Vec<Matrix>, Vec<Matrix>)>, beta: f64) -> Vec<Matrix> {
    let combine = |coefficients: &[f64], history: &[(Vec<Matrix>, Vec<Matrix>)]| -> Vec<Matrix> {
        (0..history[0].0.len())
            .map(|p| {
                history
                    .iter()
                    .zip(coefficients)
                    .map(|((d, r), c)| (&d[p] + &r[p] * C64::new(beta, 0.)) * C64::new(*c, 0.))
                    .fold(
                        Matrix::zeros(history[0].0[p].nrows(), history[0].0[p].ncols()),
                        |t, x| t + x,
                    )
            })
            .collect()
    };
    let m = history.len();
    if m >= 2 {
        let mut system = DMatrix::<f64>::zeros(m + 1, m + 1);
        for i in 0..m {
            for j in i..m {
                let value: f64 = history[i]
                    .1
                    .iter()
                    .zip(&history[j].1)
                    .map(|(a, b)| {
                        a.iter()
                            .zip(b.iter())
                            .map(|(x, y)| (x.conj() * y).re)
                            .sum::<f64>()
                    })
                    .sum();
                system[(i, j)] = value;
                system[(j, i)] = value;
            }
            system[(i, m)] = 1.;
            system[(m, i)] = 1.;
        }
        let mut rhs = nalgebra::DVector::<f64>::zeros(m + 1);
        rhs[m] = 1.;
        if let Some(c) = system
            .lu()
            .solve(&rhs)
            .filter(|c| c.iter().all(|v| v.is_finite()))
        {
            return combine(&c.as_slice()[..m], history);
        }
        history.drain(..m - 1);
    }
    combine(&[1.], history)
}

/// The grid fields of [`Prepared::kinetic_fields`].
#[derive(Clone, Debug)]
pub struct KineticFields {
    pub valence: Vec<f64>,
    pub density: Vec<f64>,
    pub current: Vec<f64>,
    pub gauge_invariant: Vec<f64>,
}

/// The static paramagnetic response of [`Prepared::static_response`].
#[derive(Clone, Copy, Debug)]
pub struct StaticResponse {
    /// `N_dia e` (Cartesian).
    pub vector: [f64; 3],
    /// `e . N_dia e` by the energy route: `N - (E(+A_0) + E(-A_0) - 2 E(0)) / A_0^2`, the energy
    /// of each fixed point with its field terms, flat to second order in `A` for an insulator.
    /// Equal to `e . vector` to the `A_0^2` order and the fixed points' tolerance.
    pub energy: f64,
    /// The iterations the slower of the two signs took.
    pub iterations: usize,
}

impl Prepared {
    /// The run of `request` from this start; `sampler` gives the band sum on the same mesh. A
    /// DFT+U or meta-GGA crystal with the adiabatic or Hartree kernel first measures its static response
    /// `N_dia e` by self-consistency at `+-A_0` ([`Self::static_response`]; module
    /// documentation).
    pub fn propagate(&self, sampler: &Sampler<'_>, request: &Request) -> Result<CrystalRealTime> {
        // The kernels with an Im D channel: DFT+U's shell occupations and the meta-GGA current
        // term of tau~ (the band sum is exact for a density-only kernel).
        let channel = self.crystal.hubbard.as_ref().is_some_and(|h| h.is_active())
            || mandacaru_models::functional(&self.crystal.functional)?.requires_tau;
        let ramp = channel
            && matches!(request.kernel, Kernel::Adiabatic | Kernel::Hartree)
            && self.formulation == Formulation::Fixed;
        if let Some(given) = request.statics {
            return self.trace(sampler, request, Some(given));
        }
        if !ramp {
            return self.trace(sampler, request, None);
        }
        let measured = self.static_response(request)?.vector;
        let mut run = self.trace(sampler, request, Some(measured))?;
        run.self_consistent = true;
        Ok(run)
    }

    /// The oracle of the derivative gates (the adiabatic kernel): at the orthonormal-frame
    /// `densities` (index `s * nk + k`, any Hermitian matrices) in the uniform vector potential
    /// `field`, the matrices `H_o(k; A)` with the field's one-body terms, the energy `E(D, A)` with
    /// them, and `dE / dA` at fixed `D`, `sum_{s,k} w_k tr[D P_o] + N A + dE_xc / dA` (the run's
    /// current is `-1 / Omega` of it).
    pub fn evaluate(
        &self,
        densities: &[Matrix],
        field: [f64; 3],
    ) -> Result<(Vec<Matrix>, f64, [f64; 3])> {
        self.check_densities(densities)?;
        let request = Request::new(self.direction, 1., 1., 1);
        let mut map = CrystalMap::new(
            &self.crystal,
            &self.momenta,
            &request,
            self.direction,
            self.exxdiv,
        )?;
        self.crystal.context.run(|| {
            let (matrices, energy) = map.in_field(densities, field)?;
            let paramagnetic = map.momentum(densities);
            let slope = std::array::from_fn(|axis| {
                paramagnetic[axis] + self.crystal.electrons * field[axis] + map.xc_current[axis]
            });
            Ok((matrices, energy, slope))
        })
    }

    /// A meta-GGA's grid fields at `densities` in the field `field`, as the build forms them
    /// (the oracle of the partial core's share of `tau~`), each `[spin][point]` (the current
    /// `[spin][axis][point]`): the valence `n_v,s`, `n_s` with half the partial core, the kinetic
    /// current `j_s + n_v,s A` per spin channel (half the total when unpolarized), and `tau~` as
    /// the functional reads it (for one channel, the total of both spins).
    pub fn kinetic_fields(&self, densities: &[Matrix], field: [f64; 3]) -> Result<KineticFields> {
        self.check_densities(densities)?;
        let c = &self.crystal;
        if !mandacaru_models::functional(&c.functional)?.requires_tau {
            return Err(invalid("kinetic_fields needs a meta-GGA crystal"));
        }
        c.context.run(|| {
            let matrices = basis_densities(c, densities)?;
            let (rho, _) = density(c, &matrices)?;
            let gradients = Gradients::new(c, true)?;
            let fields = gauge_invariant_kinetic(c, &matrices, rho.as_slice(), &gradients, field)?;
            let n = c.grid.index.points();
            let valence = if c.spinor {
                rho.as_slice().to_vec()
            } else {
                let share = if c.spins == 1 { 0.5 } else { 1. };
                (0..c.spins * n)
                    .map(|i| share * rho.as_slice()[i])
                    .collect()
            };
            Ok(KineticFields {
                valence,
                density: fields.density,
                current: fields.current,
                gauge_invariant: fields.tau.as_slice().to_vec(),
            })
        })
    }

    fn check_densities(&self, densities: &[Matrix]) -> Result<()> {
        let m = self.crystal.bands();
        if densities.len() != self.channels.len() || densities.iter().any(|d| d.shape() != (m, m)) {
            return Err(invalid(format!(
                "one {m} x {m} density matrix per (spin, k) channel is needed ({} of {m} x {m})",
                self.channels.len()
            )));
        }
        Ok(())
    }

    fn attach_hartree_frozen(&self, map: &mut CrystalMap<'_>) -> Result<()> {
        let c = &self.crystal;
        let densities: Vec<Matrix> = self.channels.iter().map(Channel::density).collect();
        let matrices = basis_densities(c, &densities)?;
        let (rho0, _) = density(c, &matrices)?;
        let tau0 = if map.meta {
            Some(
                gauge_invariant_kinetic(c, &matrices, rho0.as_slice(), &map.gradients, [0.; 3])?
                    .tau,
            )
        } else {
            None
        };
        let xc0 = exchange_correlation(
            c,
            &mut map.fft,
            rho0.as_slice(),
            tau0.as_ref().map(|t| t.as_slice()),
        )?;
        let e0 = if c.spinor || !matches!(c.functional.as_str(), "lda" | "pbe") {
            xc0.energy
        } else {
            crate::fields::energy(c, map.fft.as_ref(), rho0.as_slice(), c.spins)?
        };
        map.frozen_xc = Some(FrozenXc {
            local: xc0.potential,
            kinetic: xc0.kinetic_potential,
            energy: e0,
            density: rho0,
            tau: tau0,
        });
        Ok(())
    }

    /// The static paramagnetic response `N_dia e` along `request`'s direction by self-consistency
    /// at a fixed field: at `A = +-A_0 e` the occupied bands of
    /// `H_o[D] + A . P_o` of every channel are iterated to a fixed point, and
    /// `N_dia e = -(t(+A_0) - t(-A_0)) / (2 A_0)` with `t_axis = sum_{s,k} w_k tr[D P_o,axis]` and,
    /// for a meta-GGA with a partial core, the exchange-correlation current `dE_xc / dA_axis` (the
    /// static current is `-A_0 (N e - N_dia e) / Omega`). Exact for any kernel at the order the
    /// symmetric pair leaves (`A_0^2`), and the state the adiabatic ramp tends to. The iteration
    /// extrapolates from its last [`STATIC_HISTORY`] densities and their changes (DIIS,
    /// [`diis_step`]), each taken whole; when the change grows three times in a row they are
    /// taken half from then on. It raises when the change is still above [`STATIC_TOLERANCE`]
    /// after [`STATIC_ITERATIONS`].
    pub fn static_response(&self, request: &Request) -> Result<StaticResponse> {
        if self.formulation == Formulation::Moved {
            return Err(invalid(
                "formulation='moved' takes a kick (a constant A); a static field needs \
                 formulation='fixed'",
            ));
        }
        let mut statics = request.clone();
        if statics.kernel == Kernel::Independent {
            statics.kernel = Kernel::Adiabatic;
        }
        let mut map = CrystalMap::new(
            &self.crystal,
            &self.momenta,
            &statics,
            self.direction,
            self.exxdiv,
        )?;
        if statics.kernel == Kernel::Hartree {
            self.attach_hartree_frozen(&mut map)?;
        }
        let lowest = |focks: &[Matrix], a: f64| -> Result<Vec<Matrix>> {
            focks
                .iter()
                .enumerate()
                .map(|(idx, f)| {
                    let mut h = f.clone();
                    for axis in 0..3 {
                        h += &self.momenta[idx][axis] * C64::new(a * self.direction[axis], 0.);
                    }
                    let (_, vectors) = eigen((&h + h.adjoint()) * C64::new(0.5, 0.))?;
                    let channel = &self.channels[idx];
                    Ok(Channel {
                        orbitals: vectors.columns(0, channel.orbitals.ncols()).into_owned(),
                        occupations: channel.occupations.clone(),
                    }
                    .density())
                })
                .collect()
        };
        let mut traces = [[0f64; 3]; 2];
        let mut energies = [0f64; 2];
        let mut iterations = 0usize;
        for (side, sign) in [1f64, -1.].into_iter().enumerate() {
            let a = sign * request.strength;
            let field = self.direction.map(|e| a * e);
            let mut d = lowest(&self.ground, a)?;
            let (mut previous, mut rising, mut mixing) = (f64::INFINITY, 0usize, 1f64);
            let mut converged = false;
            let mut history: Vec<(Vec<Matrix>, Vec<Matrix>)> = Vec::with_capacity(STATIC_HISTORY);
            for iteration in 1..=STATIC_ITERATIONS {
                let (focks, _) = map.bare(&d, field)?;
                let next = lowest(&focks, a)?;
                let change = next
                    .iter()
                    .zip(&d)
                    .flat_map(|(x, y)| x.iter().zip(y.iter()).map(|(p, q)| (p - q).norm()))
                    .fold(0f64, f64::max);
                rising = if change > previous { rising + 1 } else { 0 };
                if rising >= 3 {
                    mixing = 0.5;
                }
                previous = change;
                let residual: Vec<Matrix> = next.iter().zip(&d).map(|(x, y)| x - y).collect();
                if history.len() == STATIC_HISTORY {
                    history.remove(0);
                }
                history.push((d, residual));
                d = diis_step(&mut history, mixing);
                iterations = iterations.max(iteration);
                if change < STATIC_TOLERANCE {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err(Error::Kernel(format!(
                    "the static response at a fixed field did not converge in \
                     {STATIC_ITERATIONS} iterations (last density change {previous:.3e})"
                )));
            }
            let paramagnetic = map.momentum(&d);
            let along: f64 = (0..3)
                .map(|axis| self.direction[axis] * paramagnetic[axis])
                .sum();
            energies[side] =
                map.bare(&d, field)?.1 + a * along + 0.5 * a * a * self.crystal.electrons;
            // The fixed point's dE/dA less N A: the trace and the build's exchange-correlation
            // current at this density.
            traces[side] = std::array::from_fn(|axis| paramagnetic[axis] + map.xc_current[axis]);
        }
        // `E(0)` from the same map at the start's density (the lowest bands of `H_o[D_0]`).
        let start = map.bare(&lowest(&self.ground, 0.)?, [0.; 3])?.1;
        let curvature = (energies[0] + energies[1] - 2. * start) / request.strength.powi(2);
        Ok(StaticResponse {
            vector: std::array::from_fn(|axis| {
                -(traces[0][axis] - traces[1][axis]) / (2. * request.strength)
            }),
            energy: self.crystal.electrons - curvature,
            iterations,
        })
    }

    /// The static paramagnetic response `N_dia e` measured by two adiabatic ramps of `request`'s
    /// strength to `+-A_0` along its direction, the cross-check of
    /// [`Self::static_response`]: `A` rises over `RAMP` a.u. (sin^2) and is held, and the odd
    /// current averaged over `AVERAGE` a.u. after `SETTLE` more is `-A_0 (N e - N_dia e) / Omega`.
    /// Exact for any kernel in the adiabatic limit, up to the ramp's own error (2e-4 relative on
    /// LiH r2SCAN, 0.23 % on LiH LDA, where the band sum is exact).
    pub fn ramp_response(&self, sampler: &Sampler<'_>, request: &Request) -> Result<[f64; 3]> {
        if self.formulation == Formulation::Moved {
            return Err(invalid(
                "formulation='moved' takes a kick (a constant A); a ramp needs formulation='fixed'",
            ));
        }
        let mut up = request.clone();
        up.field = Field::Ramp { duration: RAMP };
        up.steps = ((RAMP + SETTLE + AVERAGE) / request.time_step).ceil() as usize;
        let mut down = up.clone();
        down.strength = -up.strength;
        let (plus, minus) = (
            self.trace(sampler, &up, None)?,
            self.trace(sampler, &down, None)?,
        );
        let mut late = [0f64; 3];
        let mut count = 0usize;
        for ((t, a), b) in plus.times.iter().zip(&plus.current).zip(&minus.current) {
            if *t >= RAMP + SETTLE {
                count += 1;
                for axis in 0..3 {
                    late[axis] += 0.5 * (a[axis] - b[axis]);
                }
            }
        }
        Ok(std::array::from_fn(|axis| {
            plus.electrons * self.direction[axis]
                + plus.volume * late[axis] / (count as f64 * request.strength)
        }))
    }

    /// The run of `request` with the static response `N_dia e` given (`None`: the band sum).
    fn trace(
        &self,
        sampler: &Sampler<'_>,
        request: &Request,
        measured: Option<[f64; 3]>,
    ) -> Result<CrystalRealTime> {
        let c = &self.crystal;
        let ctx = &c.context;
        let direction = self.direction;
        let size = self.mesh;
        let nk = c.points.len();
        let ground_energy = self.ground_energy;
        let mut momentum_residual = self.momentum_residual;
        let mut map = CrystalMap::new(c, &self.momenta, request, direction, self.exxdiv)?;
        match request.kernel {
            Kernel::Independent => map.frozen = Some(self.ground.clone()),
            Kernel::Hartree => self.attach_hartree_frozen(&mut map)?,
            Kernel::Adiabatic => {}
        }
        // The field adds A . P_o to the width the stability bound reads.
        let width_stage = ctx.stage("real-time start");
        let largest_momentum = self
            .momenta
            .iter()
            .flat_map(|p| p.iter())
            .map(|p| eigen(p.clone()).map(|(e, _)| e[e.len() - 1] - e[0]))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .fold(0., f64::max);
        drop(width_stage);
        let width = self.width + request.strength.abs() * largest_momentum;
        let limit = request.scheme.step_width_bound();
        if request.time_step * width > limit {
            return Err(invalid(format!(
            "time_step = {} gives dt W = {:.3} with the basis width W = {width:.3} Hartree, above \
             the stability bound {limit} of propagator='{}'; lower time_step",
            request.time_step,
            request.time_step * width,
            request.scheme.name()
        )));
        }
        // The band sum along e at the propagation's own points, from the SCF's own frames: its
        // scalars are the whole mesh's, and its vector, a sum over stars, is completed by the
        // group like the momentum.
        let band_stage = ctx.stage("real-time band sum");
        // The propagation's crystal holds the matrices of these points already.
        let lines = transitions_formed(sampler, &self.band_stars, direction, &c.points)?;
        momentum_residual = momentum_residual.max(lines.residual);
        let mut band_sum = lines.diamagnetic(sampler.channels());
        band_sum.vector = sym_vector(c, band_sum.vector)?;
        drop(band_stage);
        let nyquist = std::f64::consts::PI / request.time_step;
        let aliased: f64 = lines
            .gaps
            .iter()
            .zip(&lines.weights)
            .filter(|(gap, _)| **gap > nyquist)
            .map(|(gap, w)| 2. * lines.degeneracy * w / gap)
            .sum();
        let aliased_weight = if band_sum.total > 0. {
            aliased / band_sum.total
        } else {
            0.
        };
        let volume = lines.volume;
        let electrons = c.electrons;
        let statics = measured.unwrap_or(band_sum.vector);
        let diamagnetic: f64 = (0..3).map(|axis| statics[axis] * direction[axis]).sum();
        let deficit = electrons - diamagnetic;
        let offset_along: f64 = (0..3).map(|axis| self.offset[axis] * direction[axis]).sum();
        let initial_density_change = self.initial_density_change;
        let channels = self.channels.clone();

        let mut options = Options::new(request.scheme, request.time_step);
        options.corrector_tolerance = request.effective_corrector_tolerance();
        options.max_corrector_iterations = request.max_corrector_iterations;
        let mut propagator = Propagator::new(ctx, map, channels, 0., options)?;
        let observe = |propagator: &Propagator<CrystalMap<'_>>, time: f64| {
            let map = propagator.map();
            let a = map.field(time);
            let state_stage = ctx.stage("real-time state");
            let densities = propagator.densities();
            drop(state_stage);
            let paramagnetic = map.momentum(&densities);
            // -dE/dA / Omega at the state of the propagator's last build (this one).
            let j: [f64; 3] = std::array::from_fn(|axis| {
                -(paramagnetic[axis] + electrons * a[axis] + map.xc_current[axis]) / volume
            });
            let along: f64 = (0..3).map(|axis| j[axis] * direction[axis]).sum();
            let potential: f64 = (0..3).map(|axis| a[axis] * direction[axis]).sum();
            let corrected = match self.formulation {
                Formulation::Fixed => along + potential * deficit / volume,
                Formulation::Moved => along + offset_along / volume,
            };
            let vector: [f64; 3] = std::array::from_fn(|axis| match self.formulation {
                Formulation::Fixed => {
                    j[axis] + potential * (electrons * direction[axis] - statics[axis]) / volume
                }
                Formulation::Moved => j[axis] + self.offset[axis] / volume,
            });
            let potential = match self.formulation {
                Formulation::Fixed => potential,
                Formulation::Moved => request.strength * request.field.profile(time),
            };
            (j, along, corrected, vector, potential)
        };
        let trace = mandacaru_math::propagator::drive(
            &mut propagator,
            request.steps,
            ground_energy,
            mandacaru_math::propagator::energy_resolution(c.precision, ground_energy),
            request.field == Field::Kick,
            request.max_energy_drift,
            |propagator, time| observe(propagator, time),
        )?;
        let mut out = CrystalRealTime {
            times: trace.times,
            current: trace.observed.iter().map(|o| o.0).collect(),
            along: trace.observed.iter().map(|o| o.1).collect(),
            corrected: trace.observed.iter().map(|o| o.2).collect(),
            corrected_current: trace.observed.iter().map(|o| o.3).collect(),
            vector_potential: trace.observed.iter().map(|o| o.4).collect(),
            energy: trace.energy,
            norm_error: trace.norm_error,
            ground_energy,
            kick_energy: trace.kick_energy,
            energy_drift: trace.energy_drift,
            width,
            largest_width: trace.largest_width,
            step_width: request.time_step * width,
            worst_norm_error: trace.worst_norm_error,
            corrector_tolerance: request.effective_corrector_tolerance(),
            aliased_weight,
            builds: 0,
            corrector_iterations: trace.corrector_iterations,
            electrons,
            diamagnetic,
            deficit,
            diamagnetic_vector: statics,
            self_consistent: false,
            band_sum: band_sum.total,
            momentum_residual,
            volume,
            mesh: size,
            kpoints: nk,
            kpoints_whole: self.kpoints_whole,
            operations: c.permutations.len().max(1),
            whole_because: self.whole_because,
            initial_density_change,
            formulation: self.formulation,
            static_current: -offset_along / volume,
            transfer_defect: self.transfer_defect,
        };
        // Two bare builds before the propagator's own.
        out.builds = propagator.builds() + 2;
        Ok(out)
    }
}
