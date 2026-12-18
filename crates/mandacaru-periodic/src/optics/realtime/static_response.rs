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
/// [`STATIC_TOLERANCE`] of a float32 crystal: the exact sphere terms of its density are evaluated
/// in float32, and their rounding leaves the change at 1e-8 (measured, LiH), above the float64
/// tolerance; a float32 crystal is held to one rounding unit of its scalar.
pub const STATIC_TOLERANCE_FLOAT32: f64 = 1.2e-7;
/// The float32 static self-consistency also stops at the floor of its arithmetic: when the least
/// density change of the last [`FLOOR_WINDOW`] iterations is no lower than half that of the
/// window before and is below [`FLOOR_CEILING`] (a thousand of the tolerances' units: the
/// rounding of the exact sphere terms of the density, measured at 1e-8 on LiH on a
/// 14 x 13 x 15 grid and 3.7e-6 on a 12 x 11 x 13 one), no iteration lowers it.
pub const FLOOR_WINDOW: usize = 20;
pub const FLOOR_CEILING: f64 = 1e-4;
/// The iterations the static self-consistency may take at each sign of the field.
pub const STATIC_ITERATIONS: usize = 300;
/// The densities the static self-consistency extrapolates from (Pulay's DIIS).
const STATIC_HISTORY: usize = 8;

/// One DIIS step of the static self-consistency: the combination `sum c_i (d_i + beta r_i)` of
/// the kept inputs `d_i` and residuals `r_i = F(d_i) - d_i` (each a list of per-point density
/// matrices) whose residual `sum c_i r_i` is shortest in the Frobenius norm, with
/// `sum c_i = 1`. With one input, or with linearly dependent residuals (the history then
/// restarts from the newest), it is linear mixing by `beta`.
fn diis_step<R: PeriodicReal>(
    history: &mut Vec<(Vec<Matrix<R>>, Vec<Matrix<R>>)>,
    beta: R,
) -> Vec<Matrix<R>> {
    type History<R> = [(Vec<Matrix<R>>, Vec<Matrix<R>>)];
    let combine = |coefficients: &[R], history: &History<R>| -> Vec<Matrix<R>> {
        (0..history[0].0.len())
            .map(|p| {
                history
                    .iter()
                    .zip(coefficients)
                    .map(|((d, r), c)| {
                        (&d[p] + &r[p] * Complex::new(beta, R::ZERO)) * Complex::new(*c, R::ZERO)
                    })
                    .fold(
                        Matrix::zeros(history[0].0[p].nrows(), history[0].0[p].ncols()),
                        |t, x| t + x,
                    )
            })
            .collect()
    };
    let m = history.len();
    if m >= 2 {
        let mut system = DMatrix::<R>::zeros(m + 1, m + 1);
        for i in 0..m {
            for j in i..m {
                let value: R = history[i]
                    .1
                    .iter()
                    .zip(&history[j].1)
                    .map(|(a, b)| {
                        a.iter()
                            .zip(b.iter())
                            .map(|(x, y)| (x.conj() * *y).re)
                            .sum::<R>()
                    })
                    .sum();
                system[(i, j)] = value;
                system[(j, i)] = value;
            }
            system[(i, m)] = R::ONE;
            system[(m, i)] = R::ONE;
        }
        let mut rhs = nalgebra::DVector::<R>::zeros(m + 1);
        rhs[m] = R::ONE;
        if let Some(c) = system
            .lu()
            .solve(&rhs)
            .filter(|c| c.iter().all(|v| v.is_finite_value()))
        {
            return combine(&c.as_slice()[..m], history);
        }
        history.drain(..m - 1);
    }
    combine(&[R::ONE], history)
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

impl<R: PeriodicReal> Prepared<R>
where
    Complex<R>: Scalar,
{
    /// The run of `request` from this start; `sampler` gives the band sum on the same mesh. A
    /// DFT+U or meta-GGA crystal with the adiabatic or Hartree kernel first measures its static response
    /// `N_dia e` by self-consistency at `+-A_0` ([`Self::static_response`]; module
    /// documentation).
    pub fn propagate(
        &self,
        sampler: &Sampler<'_, R>,
        request: &Request,
    ) -> Result<CrystalRealTime> {
        // The kernels with an Im D channel: DFT+U's shell occupations and the meta-GGA current
        // term of tau~ (the band sum is exact for a density-only kernel).
        let channel = self.crystal.hubbard.as_ref().is_some_and(|h| h.is_active())
            || self.crystal.has_sphere()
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
        densities: &[Matrix<R>],
        field: [R; 3],
    ) -> Result<(Vec<Matrix<R>>, R, [R; 3])> {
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
    pub fn kinetic_fields(&self, densities: &[Matrix<R>], field: [R; 3]) -> Result<KineticFields> {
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
            let valence: Vec<R> = if c.spinor {
                rho.as_slice().to_vec()
            } else {
                let share = R::constant(if c.spins == 1 { 0.5 } else { 1. });
                (0..c.spins * n)
                    .map(|i| share * rho.as_slice()[i])
                    .collect()
            };
            // The grid fields leave the scalar of the run here, as the report of the oracle.
            let report = |values: &[R]| values.iter().map(|v| v.report()).collect::<Vec<f64>>();
            Ok(KineticFields {
                valence: report(&valence),
                density: report(&fields.density),
                current: report(&fields.current),
                gauge_invariant: report(fields.tau.as_slice()),
            })
        })
    }

    fn check_densities(&self, densities: &[Matrix<R>]) -> Result<()> {
        let m = self.crystal.bands();
        if densities.len() != self.channels.len() || densities.iter().any(|d| d.shape() != (m, m)) {
            return Err(invalid(format!(
                "one {m} x {m} density matrix per (spin, k) channel is needed ({} of {m} x {m})",
                self.channels.len()
            )));
        }
        Ok(())
    }

    fn attach_hartree_frozen(&self, map: &mut CrystalMap<'_, R>) -> Result<()> {
        let c = &self.crystal;
        let densities: Vec<Matrix<R>> = self.channels.iter().map(Channel::density).collect();
        let matrices = basis_densities(c, &densities)?;
        let (rho0, _) = density(c, &matrices)?;
        let tau0 = if map.meta {
            Some(
                gauge_invariant_kinetic(
                    c,
                    &matrices,
                    rho0.as_slice(),
                    &map.gradients,
                    [R::ZERO; 3],
                )?
                .tau,
            )
        } else {
            None
        };
        let xc0 = exchange_correlation_in(
            c,
            &mut map.fft,
            rho0.as_slice(),
            tau0.as_ref().map(|t| t.as_slice()),
        )?;
        let e0 = if c.spinor || !matches!(c.functional.as_str(), "lda" | "pbe") {
            xc0.energy
        } else {
            crate::fields::energy_in(c, &mut map.fft, rho0.as_slice(), c.spins)?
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
    /// taken half from then on. It raises when the change is still above [`STATIC_TOLERANCE`] ([`STATIC_TOLERANCE_FLOAT32`] for a float32 crystal)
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
        let tolerance = if R::PRECISION == Precision::Float32 {
            STATIC_TOLERANCE_FLOAT32
        } else {
            STATIC_TOLERANCE
        };
        let direction = self.direction.map(R::constant);
        let lowest = |focks: &[Matrix<R>], a: R| -> Result<Vec<Matrix<R>>> {
            focks
                .iter()
                .enumerate()
                .map(|(idx, f)| {
                    let mut h = f.clone();
                    for axis in 0..3 {
                        h += &self.momenta[idx][axis] * Complex::new(a * direction[axis], R::ZERO);
                    }
                    let (_, vectors) =
                        eigen((&h + h.adjoint()) * Complex::new(R::constant(0.5), R::ZERO))?;
                    let channel = &self.channels[idx];
                    Ok(Channel {
                        orbitals: vectors.columns(0, channel.orbitals.ncols()).into_owned(),
                        occupations: channel.occupations.clone(),
                    }
                    .density())
                })
                .collect()
        };
        let mut traces = [[R::ZERO; 3]; 2];
        let mut energies = [R::ZERO; 2];
        let mut iterations = 0usize;
        for (side, sign) in [1f64, -1.].into_iter().enumerate() {
            let a = R::constant(sign * request.strength);
            let field = direction.map(|e| a * e);
            let mut d = lowest(&self.ground, a)?;
            let (mut previous, mut rising, mut mixing) =
                (R::constant(f64::INFINITY), 0usize, R::ONE);
            let mut converged = false;
            let mut changes: Vec<f64> = Vec::new();
            let mut history: Vec<(Vec<Matrix<R>>, Vec<Matrix<R>>)> =
                Vec::with_capacity(STATIC_HISTORY);
            for iteration in 1..=STATIC_ITERATIONS {
                let (focks, _) = map.bare(&d, field)?;
                let next = lowest(&focks, a)?;
                let change = next
                    .iter()
                    .zip(&d)
                    .flat_map(|(x, y)| {
                        x.iter().zip(y.iter()).map(|(p, q)| {
                            let d = *p - *q;
                            d.re.hyp(d.im)
                        })
                    })
                    .fold(R::ZERO, |t, v| if v > t { v } else { t });
                rising = if change > previous { rising + 1 } else { 0 };
                if rising >= 3 {
                    mixing = R::constant(0.5);
                }
                previous = change;
                changes.push(change.report());
                let residual: Vec<Matrix<R>> = next.iter().zip(&d).map(|(x, y)| x - y).collect();
                if history.len() == STATIC_HISTORY {
                    history.remove(0);
                }
                history.push((d, residual));
                d = diis_step(&mut history, mixing);
                iterations = iterations.max(iteration);
                if change.report() < tolerance
                    || (R::PRECISION == Precision::Float32 && at_floor(&changes))
                {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err(Error::Kernel(format!(
                    "the static response at a fixed field did not converge in \
                     {STATIC_ITERATIONS} iterations (last density change {:.3e})",
                    previous.report()
                )));
            }
            let paramagnetic = map.momentum(&d);
            let along: R = (0..3)
                .map(|axis| direction[axis] * paramagnetic[axis])
                .sum();
            energies[side] = map.bare(&d, field)?.1
                + a * along
                + R::constant(0.5) * a * a * self.crystal.electrons;
            // The fixed point's dE/dA less N A: the trace and the build's exchange-correlation
            // current at this density.
            traces[side] = std::array::from_fn(|axis| paramagnetic[axis] + map.xc_current[axis]);
        }
        // `E(0)` from the same map at the start's density (the lowest bands of `H_o[D_0]`).
        let start = map.bare(&lowest(&self.ground, R::ZERO)?, [R::ZERO; 3])?.1;
        let curvature = (energies[0] + energies[1] - R::constant(2.) * start)
            / R::constant(request.strength.powi(2));
        let doubled = R::constant(2. * request.strength);
        Ok(StaticResponse {
            vector: std::array::from_fn(|axis| {
                (-(traces[0][axis] - traces[1][axis]) / doubled).report()
            }),
            energy: (self.crystal.electrons - curvature).report(),
            iterations,
        })
    }

    /// The static paramagnetic response `N_dia e` measured by two adiabatic ramps of `request`'s
    /// strength to `+-A_0` along its direction, the cross-check of
    /// [`Self::static_response`]: `A` rises over `RAMP` a.u. (sin^2) and is held, and the odd
    /// current averaged over `AVERAGE` a.u. after `SETTLE` more is `-A_0 (N e - N_dia e) / Omega`.
    /// Exact for any kernel in the adiabatic limit, up to the ramp's own error (2e-4 relative on
    /// LiH r2SCAN, 0.23 % on LiH LDA, where the band sum is exact).
    pub fn ramp_response(&self, sampler: &Sampler<'_, R>, request: &Request) -> Result<[f64; 3]> {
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
        sampler: &Sampler<'_, R>,
        request: &Request,
        measured: Option<[f64; 3]>,
    ) -> Result<CrystalRealTime> {
        let c = &self.crystal;
        let ctx = &c.context;
        let direction = self.direction;
        let along_axis = direction.map(R::constant);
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
            .fold(R::ZERO, |t, v| if v > t { v } else { t })
            .report();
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
        momentum_residual = momentum_residual.max(lines.residual.report());
        let mut band_sum = lines.diamagnetic(sampler.channels());
        band_sum.vector = sym_vector(c, band_sum.vector)?;
        drop(band_stage);
        let nyquist = R::constant(std::f64::consts::PI / request.time_step);
        let aliased: R = lines
            .gaps
            .iter()
            .zip(&lines.weights)
            .filter(|(gap, _)| **gap > nyquist)
            .map(|(gap, w)| R::constant(2. * lines.degeneracy) * *w / *gap)
            .sum();
        let aliased_weight = if band_sum.total > R::ZERO {
            aliased / band_sum.total
        } else {
            R::ZERO
        };
        let volume = R::constant(lines.volume);
        let electrons = c.electrons;
        // A measured response is a float64 report of the run that made it, or the request's own
        // input: rounded once to the scalar of this run.
        let statics: [R; 3] = measured.map_or(band_sum.vector, |given| given.map(R::constant));
        let diamagnetic: R = (0..3).map(|axis| statics[axis] * along_axis[axis]).sum();
        let deficit = electrons - diamagnetic;
        let offset_along: R = (0..3)
            .map(|axis| self.offset[axis] * along_axis[axis])
            .sum();
        let initial_density_change = self.initial_density_change;
        let channels = self.channels.clone();

        let mut options = Options::new(request.scheme, request.time_step);
        options.corrector_tolerance = request.effective_corrector_tolerance();
        options.max_corrector_iterations = request.max_corrector_iterations;
        let mut propagator = Propagator::new(ctx, map, channels, 0., options)?;
        let observe = |propagator: &Propagator<CrystalMap<'_, R>, R>, time: f64| {
            let map = propagator.map();
            let a = map.field(time);
            let state_stage = ctx.stage("real-time state");
            let densities = propagator.densities();
            drop(state_stage);
            let paramagnetic = map.momentum(&densities);
            // -dE/dA / Omega at the state of the propagator's last build (this one).
            let j: [R; 3] = std::array::from_fn(|axis| {
                -(paramagnetic[axis] + electrons * a[axis] + map.xc_current[axis]) / volume
            });
            let along: R = (0..3).map(|axis| j[axis] * along_axis[axis]).sum();
            let potential: R = (0..3).map(|axis| a[axis] * along_axis[axis]).sum();
            let corrected = match self.formulation {
                Formulation::Fixed => along + potential * deficit / volume,
                Formulation::Moved => along + offset_along / volume,
            };
            let vector: [R; 3] = std::array::from_fn(|axis| match self.formulation {
                Formulation::Fixed => {
                    j[axis] + potential * (electrons * along_axis[axis] - statics[axis]) / volume
                }
                Formulation::Moved => j[axis] + self.offset[axis] / volume,
            });
            let potential = match self.formulation {
                Formulation::Fixed => potential,
                Formulation::Moved => R::constant(request.strength * request.field.profile(time)),
            };
            // The record of the run leaves the scalar here.
            (
                j.map(|v| v.report()),
                along.report(),
                corrected.report(),
                vector.map(|v| v.report()),
                potential.report(),
            )
        };
        let trace = mandacaru_math::propagator::drive(
            &mut propagator,
            request.steps,
            ground_energy,
            mandacaru_math::propagator::energy_resolution(R::PRECISION, ground_energy),
            request.field == Field::Kick,
            request.max_energy_drift,
            |propagator, time| observe(propagator, time),
        )?;
        let mut out = CrystalRealTime {
            precision: R::PRECISION,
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
            aliased_weight: aliased_weight.report(),
            builds: 0,
            corrector_iterations: trace.corrector_iterations,
            electrons: electrons.report(),
            diamagnetic: diamagnetic.report(),
            deficit: deficit.report(),
            diamagnetic_vector: statics.map(|v| v.report()),
            self_consistent: false,
            band_sum: band_sum.total.report(),
            momentum_residual,
            volume: lines.volume,
            mesh: size,
            kpoints: nk,
            kpoints_whole: self.kpoints_whole,
            operations: c.permutations.len().max(1),
            whole_because: self.whole_because,
            initial_density_change,
            formulation: self.formulation,
            static_current: (-offset_along / volume).report(),
            transfer_defect: self.transfer_defect,
        };
        // Two bare builds before the propagator's own.
        out.builds = propagator.builds() + 2;
        Ok(out)
    }
}

/// Whether the density changes of a float32 static self-consistency have stopped falling above
/// the tolerance (see [`FLOOR_WINDOW`]): the arithmetic's floor, not a slow iteration.
fn at_floor(changes: &[f64]) -> bool {
    let n = changes.len();
    if n < 2 * FLOOR_WINDOW {
        return false;
    }
    let least = |w: &[f64]| w.iter().copied().fold(f64::INFINITY, f64::min);
    let (recent, before) = (
        least(&changes[n - FLOOR_WINDOW..]),
        least(&changes[n - 2 * FLOOR_WINDOW..n - FLOOR_WINDOW]),
    );
    recent < FLOOR_CEILING && recent >= 0.5 * before
}
