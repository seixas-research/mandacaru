//! Ordered Pauli product formulas and finite-register phase estimation.
use super::{
    algebra::Term,
    amplitude::{finite, inner, stack, Amplitude, State},
    Basis, Operator, C64,
};
use mandacaru_math::{product, Buffer, Context, Error, Reservation, Result};
use rustfft::FftPlanner;

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
pub fn check_state<A: Amplitude>(state: &[A], dimension: usize, normalized: bool) -> Result<()> {
    if state.len() != dimension || !finite(state) {
        return Err(invalid(
            "state must have finite amplitudes and match the basis",
        ));
    }
    if normalized && (inner(state, state).re - 1.).abs() > A::INPUT_NORM_TOLERANCE {
        return Err(invalid("initial state must be normalized"));
    }
    Ok(())
}
pub struct Propagator {
    basis: Basis,
    h: Operator,
    rotations: Vec<(Term, f64)>,
    constant: f64,
    _memory: Reservation,
}
impl Propagator {
    /// The same ordered Pauli rotations used by propagation, for SDK export.
    pub fn schedule(&self) -> (f64, Vec<(String, f64)>) {
        let n = self.h.n;
        let rotations = self
            .rotations
            .iter()
            .map(|(term, weight)| {
                let label = (0..n)
                    .map(|j| {
                        let bit = 1u64 << (n - 1 - j);
                        match (term.x & bit != 0, term.z & bit != 0) {
                            (false, false) => 'I',
                            (true, false) => 'X',
                            (false, true) => 'Z',
                            (true, true) => 'Y',
                        }
                    })
                    .collect();
                (label, *weight)
            })
            .collect();
        (self.constant, rotations)
    }

    /// What an exported circuit of `steps` slices of `time` is made of: the global phase
    /// `-time constant` of the identity part and, for one slice, each ordered Pauli rotation as
    /// `(label, time weight / steps)`; the circuit repeats the slice `steps` times.
    pub fn circuit_plan(&self, time: f64, steps: usize) -> Result<(f64, Vec<(String, f64)>)> {
        if steps == 0 || !time.is_finite() {
            return Err(invalid(
                "a circuit needs a finite time and at least one step",
            ));
        }
        let (constant, rotations) = self.schedule();
        let angles = rotations
            .into_iter()
            .map(|(label, weight)| (label, time * weight / steps as f64))
            .collect();
        Ok((-time * constant, angles))
    }

    pub fn new(ctx: &Context, n: usize, terms: &[(String, C64)], order: usize) -> Result<Self> {
        if order != 1 && (order == 0 || order % 2 != 0) {
            return Err(invalid("order must be 1 or a positive even integer"));
        }
        // Refuse exponential schedule growth before allocating or recursing.
        let stage_count = if order <= 2 {
            1
        } else {
            5usize
                .checked_pow(u32::try_from(order / 2 - 1).map_err(|_| Error::Overflow)?)
                .ok_or(Error::Overflow)?
        };
        let count = product(&[terms.len(), stage_count, 2])?;
        if count > 1_000_000 {
            return Err(invalid(
                "Suzuki rotation schedule exceeds one million entries",
            ));
        }
        let memory = ctx.reserve(product(&[count, std::mem::size_of::<(Term, f64)>()])?)?;
        let h = Operator::new(ctx, n, terms)?;
        if !h.is_hermitian() || terms.iter().any(|(_, c)| c.im.abs() > 1e-12) {
            return Err(invalid("propagation requires a Hermitian Hamiltonian"));
        }
        let mut active = Vec::new();
        let mut constant = 0.;
        for (label, coefficient) in terms {
            let op = Operator::new(ctx, n, &[(label.clone(), *coefficient)])?;
            for t in op.terms {
                if t.x == 0 && t.z == 0 {
                    constant += t.coefficient.re;
                } else {
                    active.push(t);
                }
            }
        }
        let mut rotations = Vec::new();
        fn stages(order: usize, scale: f64, active: &[Term], out: &mut Vec<(Term, f64)>) {
            if order > 2 {
                let p = 1. / (4. - 4f64.powf(1. / (order - 1) as f64));
                for w in [p, p, 1. - 4. * p, p, p] {
                    stages(order - 2, scale * w, active, out);
                }
            } else {
                for t in active.iter().chain(active.iter().rev()) {
                    let weight = t.coefficient.re * scale / 2.;
                    if let Some((last, w)) = out.last_mut() {
                        if last.x == t.x && last.z == t.z {
                            *w += weight;
                            continue;
                        }
                    }
                    out.push((
                        Term {
                            x: t.x,
                            z: t.z,
                            coefficient: C64::new(1., 0.),
                        },
                        weight,
                    ));
                }
            }
        }
        if order == 1 || active.len() <= 1 {
            for t in active {
                let weight = t.coefficient.re;
                rotations.push((
                    Term {
                        coefficient: C64::new(1., 0.),
                        ..t
                    },
                    weight,
                ));
            }
        } else {
            stages(order, 1., &active, &mut rotations);
        }
        Ok(Self {
            basis: Basis::register(ctx, n)?,
            h,
            rotations,
            constant,
            _memory: memory,
        })
    }
    /// Ordered Pauli rotations on a stored state of either precision; each
    /// rotation is evaluated in float64 and rounded once into the stored state.
    pub fn evolve<A: Amplitude>(
        &self,
        ctx: &Context,
        state: &[A],
        time: f64,
        steps: usize,
        inverse: bool,
        normalized: bool,
    ) -> Result<Buffer<A>> {
        ctx.run(|| {
            check_state(state, self.basis.len(), normalized)?;
            if !time.is_finite() || steps == 0 {
                return Err(invalid("finite time and positive steps required"));
            }
            let mut out = ctx.allocate::<A>(state.len())?;
            out.as_mut_slice().copy_from_slice(state);
            let signed_time = if inverse { -time } else { time };
            let dt = signed_time / steps as f64;
            if self.rotations.iter().any(|(_, w)| !(dt * w).is_finite())
                || !(signed_time * self.constant).is_finite()
            {
                return Err(invalid("propagation angle overflow"));
            }
            if time != 0. {
                let mut scratch = ctx.allocate::<A>(state.len())?;
                for _ in 0..steps {
                    for k in 0..self.rotations.len() {
                        let (term, w) = &self.rotations[if inverse {
                            self.rotations.len() - 1 - k
                        } else {
                            k
                        }];
                        let (sine, cosine) = (dt * w).sin_cos();
                        for ket in 0..state.len() {
                            let target = ket ^ term.x as usize;
                            scratch.as_mut_slice()[target] = A::narrow(
                                cosine * out.as_slice()[target].widen()
                                    - C64::new(0., sine)
                                        * term.amplitude(ket as u64)
                                        * out.as_slice()[ket].widen(),
                            );
                        }
                        std::mem::swap(&mut out, &mut scratch);
                    }
                }
                let phase = C64::from_polar(1., -signed_time * self.constant);
                for c in out.as_mut_slice() {
                    *c = A::narrow(c.widen() * phase);
                }
            }
            if !finite(out.as_slice()) {
                return Err(Error::Kernel(
                    "propagation produced nonfinite amplitudes".into(),
                ));
            }
            Ok(out)
        })
    }
    pub fn apply<A: Amplitude>(&self, ctx: &Context, state: &[A]) -> Result<Buffer<A>> {
        ctx.run(|| {
            if self.h.n != self.basis.n || state.len() != self.basis.len() || !finite(state) {
                return Err(invalid("state must be finite and match the operator basis"));
            }
            let mut out = ctx.allocate::<A>(state.len())?;
            let mut acc = ctx.allocate::<C64>(A::accumulator_len(state.len()))?;
            A::with_wide(out.as_mut_slice(), acc.as_mut_slice(), |wide| {
                self.h.add_into(&self.basis, state, C64::new(1., 0.), wide)
            });
            Ok(out)
        })
    }
}

impl Propagator {
    /// `C(t_i) = <U(t_i) V psi | V U(t_i) psi>` at `t_i = i dt`, `i < samples`, with `V` the operator
    /// of `kick` and `U` this propagator sliced into `steps` per interval: the echo correlation of
    /// the linear response, with both vectors evolved incrementally (cost linear in `samples`).
    pub fn echo_correlation<A: Amplitude>(
        &self,
        ctx: &Context,
        kick: &Propagator,
        state: &[A],
        dt: f64,
        samples: usize,
        steps: usize,
    ) -> Result<Vec<C64>> {
        if samples == 0 || !(dt.is_finite() && dt > 0.) {
            return Err(invalid(
                "echo sampling needs a positive time step and samples",
            ));
        }
        let mut state = ctx.copy_slice(state)?;
        let mut perturbed = kick.apply(ctx, state.as_slice())?;
        let mut out = Vec::with_capacity(samples);
        for i in 0..samples {
            let kicked = kick.apply(ctx, state.as_slice())?;
            out.push(super::amplitude::inner(
                perturbed.as_slice(),
                kicked.as_slice(),
            ));
            if i + 1 < samples {
                state = self.evolve(ctx, state.as_slice(), dt, steps, false, false)?;
                perturbed = self.evolve(ctx, perturbed.as_slice(), dt, steps, false, false)?;
            }
        }
        Ok(out)
    }

    /// `U_k psi` with `U_k = B(t) [M B(t)]^(k-1)` and `B(t) = U(t)^dagger B U(t)`, each backward
    /// leg the exact adjoint of its discrete forward leg.
    fn otoc_sequence<A: Amplitude>(
        &self,
        ctx: &Context,
        b: &Propagator,
        m: &Propagator,
        state: &[A],
        time: f64,
        steps: usize,
        k: usize,
    ) -> Result<Buffer<A>> {
        let mut out = ctx.copy_slice(state)?;
        for index in 0..k {
            if index > 0 {
                out = m.apply(ctx, out.as_slice())?;
            }
            out = self.evolve(ctx, out.as_slice(), time, steps, false, false)?;
            out = b.apply(ctx, out.as_slice())?;
            out = self.evolve(ctx, out.as_slice(), time, steps, true, false)?;
        }
        Ok(out)
    }

    /// The nested OTOC `C^(2k)(t) = <U_k psi | M U_k M psi>` with butterfly `b` and measurement
    /// `m`. An initial `M` eigenstate (`|M psi - s psi| <= tolerance`, `s = +-1`) needs one branch,
    /// `C = s <U_k psi | M U_k psi>`. Returns the sequence state `U_k psi`, the correlator, the
    /// final `<M>` and the eigenvalue.
    #[allow(clippy::too_many_arguments)]
    pub fn nested_otoc<A: Amplitude>(
        &self,
        ctx: &Context,
        b: &Propagator,
        m: &Propagator,
        psi: &[A],
        time: f64,
        steps: usize,
        k: usize,
        tolerance: f64,
    ) -> Result<(Buffer<A>, C64, f64, Option<i8>)> {
        if k == 0 || !(tolerance.is_finite() && tolerance >= 0.) {
            return Err(invalid(
                "a nested OTOC needs a positive order and a finite tolerance",
            ));
        }
        let m_psi = m.apply(ctx, psi)?;
        let eigenvalue = [1i8, -1].into_iter().find(|&sign| {
            let distance: f64 = m_psi
                .as_slice()
                .iter()
                .zip(psi)
                .map(|(x, y)| (x.widen() - f64::from(sign) * y.widen()).norm_sqr())
                .sum();
            distance <= tolerance * tolerance
        });
        let state = self.otoc_sequence(ctx, b, m, psi, time, steps, k)?;
        let m_state = m.apply(ctx, state.as_slice())?;
        let measured = super::amplitude::inner(state.as_slice(), m_state.as_slice()).re;
        let correlator = match eigenvalue {
            Some(sign) => C64::new(f64::from(sign) * measured, 0.),
            None => {
                let branch = self.otoc_sequence(ctx, b, m, m_psi.as_slice(), time, steps, k)?;
                super::amplitude::inner(m_state.as_slice(), branch.as_slice())
            }
        };
        Ok((state, correlator, measured, eigenvalue))
    }

    /// `C^(2k)(j dt)` for `j < samples`, every leg of sample `j` sliced into `max(1, j steps)` steps
    /// so the Trotter step stays fixed as the observation time grows.
    #[allow(clippy::too_many_arguments)]
    pub fn nested_otoc_series<A: Amplitude>(
        &self,
        ctx: &Context,
        b: &Propagator,
        m: &Propagator,
        psi: &[A],
        dt: f64,
        samples: usize,
        steps: usize,
        k: usize,
        tolerance: f64,
    ) -> Result<Vec<C64>> {
        if samples == 0 || steps == 0 || !(dt.is_finite() && dt > 0.) {
            return Err(invalid(
                "OTOC sampling needs a positive time step, samples and steps",
            ));
        }
        (0..samples)
            .map(|j| {
                self.nested_otoc(
                    ctx,
                    b,
                    m,
                    psi,
                    j as f64 * dt,
                    (j * steps).max(1),
                    k,
                    tolerance,
                )
                .map(|outcome| outcome.1)
            })
            .collect()
    }
}

/// The excitation spectrum of a uniformly sampled correlation: `(energies, amplitudes)`, with
/// `amplitudes = dt fftshift(fft(w (C - elastic)))` (`w` the Hann window `0.5 - 0.5 cos(2 pi n /
/// (N - 1))` or ones) and `energies = 2 pi fftshift(fftfreq(N, dt))`: positive-phase oscillations at
/// positive energy, as NumPy's convention.
pub fn fourier_spectrum(
    ctx: &Context,
    signal: &[C64],
    dt: f64,
    elastic: f64,
    hann: bool,
) -> Result<(Vec<f64>, Vec<C64>)> {
    let n = signal.len();
    if !(n >= 4 && dt.is_finite() && dt > 0. && elastic.is_finite() && finite(signal)) {
        return Err(invalid(
            "a spectrum needs at least four finite samples and a positive time step",
        ));
    }
    let weight = |k: usize| {
        if hann {
            0.5 - 0.5 * (2. * std::f64::consts::PI * k as f64 / (n - 1) as f64).cos()
        } else {
            1.
        }
    };
    let mut values: Vec<C64> = signal
        .iter()
        .enumerate()
        .map(|(k, &c)| (c - elastic) * weight(k))
        .collect();
    let mut fft = mandacaru_math::fft::Fft3::new(ctx, [n, 1, 1])?;
    fft.transform(&mut values, false)?;
    let shift = n / 2;
    let amplitudes: Vec<C64> = (0..n).map(|k| values[(k + n - shift) % n] * dt).collect();
    let energies: Vec<f64> = (0..n)
        .map(|k| {
            let index = (k + n - shift) % n;
            let frequency = if index < n.div_ceil(2) {
                index as f64
            } else {
                index as f64 - n as f64
            };
            2. * std::f64::consts::PI * frequency / (n as f64 * dt)
        })
        .collect();
    Ok((energies, amplitudes))
}

/// Registers of at most this many system qubits are diagonalized densely by [`qpe`].
pub const QPE_DENSE_LIMIT: usize = 12;
/// The working set of a QPE simulation, in state vectors of the full register.
pub const QPE_WORKING_SET_FACTOR: u128 = 3;

/// What a QPE simulation of `system + evaluation` qubits allocates, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QpeMemory {
    pub statevector: u128,
    pub working: u128,
    pub unitary: u128,
    pub dense: bool,
}

impl QpeMemory {
    /// The bytes a run claims: the working set and the dense unitary (the state is part of it).
    pub fn total(&self) -> u128 {
        self.working + self.unitary
    }
}

/// `(shift, time)` of the unitary `exp(-i time (H + shift))` whose phases read the energies of
/// the window `[lo, hi]`: the Hamiltonian is shifted by `-lo` and evolved for `-2 pi / (hi - lo)`,
/// so an energy `E` has the phase `(E - lo) / (hi - lo)`.
pub fn qpe_unitary(lo: f64, hi: f64) -> Result<(f64, f64)> {
    if !lo.is_finite() || !hi.is_finite() || hi <= lo {
        return Err(invalid("the QPE window must be finite with hi above lo"));
    }
    Ok((-lo, -2.0 * std::f64::consts::PI / (hi - lo)))
}

/// `(width, system wires)` of a QPE circuit of `evaluation` evaluation qubits and `system` system
/// qubits: the evaluation register first, then the system register on the wires after it.
pub fn qpe_layout(evaluation: usize, system: usize) -> Result<(usize, Vec<usize>)> {
    if evaluation == 0 || system == 0 {
        return Err(invalid("need at least one system and one evaluation qubit"));
    }
    let width = evaluation.checked_add(system).ok_or(Error::Overflow)?;
    Ok((width, (evaluation..width).collect()))
}

/// The qubits of a state vector of `amplitudes` entries: `n` for `2^n`; any other length raises.
pub fn state_qubits(amplitudes: usize) -> Result<usize> {
    if amplitudes == 0 || !amplitudes.is_power_of_two() {
        return Err(Error::Invalid(format!(
            "a state vector needs 2^n amplitudes, got {amplitudes}"
        )));
    }
    Ok(amplitudes.trailing_zeros() as usize)
}

/// The global phase of a Pauli string with the real sign `sign`: `pi` for a negative sign (the
/// string multiplies the state by `-1 = exp(i pi)`), else zero.
pub fn sign_phase(sign: f64) -> f64 {
    if sign < 0. {
        std::f64::consts::PI
    } else {
        0.
    }
}

/// Size a QPE simulation before allocating anything: `amplitude_bytes 2^(n+t)` for the state,
/// [`QPE_WORKING_SET_FACTOR`] of those for the working set and, when the system is diagonalized
/// densely (`dense`, or by default `n <= QPE_DENSE_LIMIT`), `16 4^n` for its complex128 unitary.
pub fn qpe_memory(
    system: usize,
    evaluation: usize,
    dense: Option<bool>,
    amplitude_bytes: u128,
) -> Result<QpeMemory> {
    if system == 0 || evaluation == 0 {
        return Err(invalid("need at least one system and one evaluation qubit"));
    }
    let power = |exponent: usize| {
        u32::try_from(exponent)
            .ok()
            .and_then(|e| 1u128.checked_shl(e).filter(|_| e < 128))
            .ok_or(Error::Overflow)
    };
    let dense = dense.unwrap_or(system <= QPE_DENSE_LIMIT);
    let statevector = power(system.checked_add(evaluation).ok_or(Error::Overflow)?)?
        .checked_mul(amplitude_bytes)
        .ok_or(Error::Overflow)?;
    let unitary = if dense {
        power(system.checked_mul(2).ok_or(Error::Overflow)?)?
            .checked_mul(16)
            .ok_or(Error::Overflow)?
    } else {
        0
    };
    Ok(QpeMemory {
        statevector,
        working: statevector
            .checked_mul(QPE_WORKING_SET_FACTOR)
            .ok_or(Error::Overflow)?,
        unitary,
        dense,
    })
}

/// What a QPE run reports of its evaluation register.
#[derive(Debug, Clone, PartialEq)]
pub struct QpeReadout {
    /// The phase `m / 2^t` of every bin.
    pub phases: Vec<f64>,
    /// The energy `lo + (hi - lo) phase` of every bin (Hartree).
    pub energies: Vec<f64>,
    /// `(energy, probability)` of the most probable bins, the most probable first, those of zero
    /// probability left out.
    pub peaks: Vec<(f64, f64)>,
    /// The width `(hi - lo) / 2^t` of a bin (Hartree).
    pub resolution: f64,
}

/// The readout of the evaluation-register `probabilities` (`2^t` of them) for the window
/// `(lo, hi)`: the bins' phases and energies, the resolution, and the `max(8, 2^min(t, 4))` most
/// probable bins, ordered as `np.argsort(probabilities)[::-1]` orders them (equal probabilities
/// included).
pub fn qpe_readout(
    probabilities: &[f64],
    evaluation: usize,
    window: [f64; 2],
) -> Result<QpeReadout> {
    let n = probabilities.len();
    if evaluation == 0 || evaluation >= 64 || n != 1usize << evaluation {
        return Err(invalid("a QPE register of t qubits has 2^t probabilities"));
    }
    let [lo, hi] = window;
    let width = hi - lo;
    let phases: Vec<f64> = (0..n).map(|m| m as f64 / n as f64).collect();
    let energies: Vec<f64> = phases.iter().map(|p| lo + width * p).collect();
    let order = mandacaru_math::numpy_rules::argsort(probabilities);
    let wanted = 8usize.max(1usize << evaluation.min(4));
    let peaks = order
        .iter()
        .rev()
        .take(wanted)
        .filter(|&&m| probabilities[m] > 0.)
        .map(|&m| (energies[m], probabilities[m]))
        .collect();
    Ok(QpeReadout {
        phases,
        energies,
        peaks,
        resolution: width / n as f64,
    })
}

/// The probability of the ground eigenspace: the sum of the `overlaps` of the levels within
/// `1e-10` Hartree of the lowest one (`np.isclose(E, E.min(), rtol=0, atol=1e-10)`), added as NumPy
/// adds. `exact` is in Hartree, or in eV when `hartree` is false.
pub fn qpe_ground_overlap(exact: &[f64], overlaps: &[f64], hartree: bool) -> Result<f64> {
    use mandacaru_math::{numpy_rules, units::energy_factor, units::EnergyConversion};
    if exact.is_empty() || exact.len() != overlaps.len() {
        return Err(invalid("one overlap per exact level"));
    }
    let to_hartree = EnergyConversion::ToHartree(energy_factor("eV")?);
    let energies: Vec<f64> = exact
        .iter()
        .map(|&e| if hartree { e } else { to_hartree.apply(e) })
        .collect();
    let lowest = numpy_rules::minimum(&energies).unwrap_or(f64::NAN);
    let (atol, rtol) = (1e-10, 0.0);
    let ground: Vec<f64> = energies
        .iter()
        .zip(overlaps)
        .filter(|(&e, _)| {
            ((e - lowest).abs() <= atol + rtol * lowest.abs() && lowest.is_finite()) || e == lowest
        })
        .map(|(_, &o)| o)
        .collect();
    Ok(numpy_rules::pairwise_sum(&ground))
}

/// The indices of the positive-energy peaks of an echo spectrum: local maxima of `intensities` at
/// least `relative_threshold` times its largest value over the positive energies, in increasing
/// energy order (none for an all-zero positive side).
pub fn echo_peaks(
    energies: &[f64],
    intensities: &[f64],
    relative_threshold: f64,
) -> Result<Vec<usize>> {
    if energies.len() != intensities.len() {
        return Err(invalid("one intensity per energy"));
    }
    let positive: Vec<f64> = energies
        .iter()
        .zip(intensities)
        .filter(|(&e, _)| e > 0.)
        .map(|(_, &i)| i)
        .collect();
    let scale = mandacaru_math::numpy_rules::maximum(&positive)
        .ok_or_else(|| invalid("a spectrum needs a positive-energy bin"))?;
    if scale == 0. {
        return Ok(Vec::new());
    }
    Ok(
        mandacaru_math::peaks::find_peaks(intensities, relative_threshold * scale)
            .into_iter()
            .filter(|&i| energies[i] > 0.)
            .collect(),
    )
}

/// The QPE energy window `(lo, hi)`: `explicit`, or the Gershgorin bound `c_I -+ sum |c_P|` over
/// the non-identity terms (`c_I -+ 1/2` when that is empty), widened by `1 + 2 / 2^t` so that no
/// phase reaches 1.
pub fn qpe_window(
    h: &Operator,
    evaluation_qubits: usize,
    explicit: Option<[f64; 2]>,
) -> Result<[f64; 2]> {
    let [mut lo, mut hi] = match explicit {
        Some(window) => window,
        None => {
            let identity: f64 = h
                .terms
                .iter()
                .filter(|t| t.x == 0 && t.z == 0)
                .map(|t| t.coefficient.re)
                .sum();
            let radius: f64 = h
                .terms
                .iter()
                .filter(|t| t.x != 0 || t.z != 0)
                .map(|t| t.coefficient.norm())
                .sum();
            [identity - radius, identity + radius]
        }
    };
    if explicit.is_none() && hi <= lo {
        let centre = (lo + hi) / 2.;
        (lo, hi) = (centre - 0.5, centre + 0.5);
    }
    let bins = u32::try_from(evaluation_qubits)
        .ok()
        .filter(|&t| t > 0 && t < 64)
        .ok_or_else(|| invalid("evaluation qubits must be in 1..64"))?;
    let width = (hi - lo) * (1. + 2. / (1u64 << bins) as f64);
    if !(lo.is_finite() && width.is_finite()) {
        return Err(invalid("the QPE energy window must be finite"));
    }
    Ok([lo, lo + width])
}

pub struct QpeResult {
    pub probabilities: Buffer<f64>,
    pub amplitudes: Option<State>,
    pub exact_energies: Option<Vec<f64>>,
    pub overlaps: Option<Vec<f64>>,
    _memory: Reservation,
}
/// Exact finite-register simulation: powers of exp(2πi(H-lo)/width), then DFT.
pub fn qpe<A: Amplitude>(
    ctx: &Context,
    h: &Operator,
    state: &[A],
    evaluation_qubits: usize,
    window: [f64; 2],
    keep: bool,
) -> Result<QpeResult> {
    ctx.run(|| {
        if !h.is_hermitian()
            || !window.iter().all(|x| x.is_finite())
            || window[1] <= window[0]
            || !(window[1] - window[0]).is_finite()
        {
            return Err(invalid(
                "QPE needs a Hermitian Hamiltonian and a finite increasing energy window",
            ));
        }
        if evaluation_qubits == 0 {
            return Err(invalid("evaluation qubits must be positive"));
        }
        let bins = 1usize
            .checked_shl(u32::try_from(evaluation_qubits).map_err(|_| Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        let basis = Basis::register(ctx, h.n)?;
        let d = basis.len();
        check_state(state, d, true)?;
        let memory = ctx.reserve(if h.n <= QPE_DENSE_LIMIT {
            product(&[d, 16])?
        } else {
            0
        })?;
        let mut columns = stack::<A>(ctx, bins, d)?;
        let mut exact_energies = None;
        let mut overlaps = None;
        let width = window[1] - window[0];
        if h.n <= QPE_DENSE_LIMIT {
            let _workspace = ctx.reserve(product(&[d, d, 16, 10])?)?;
            let dense = h.dense(ctx, &basis)?;
            let (energies, vectors) = mandacaru_math::linalg::eigen(
                nalgebra::DMatrix::from_row_slice(d, d, dense.as_slice()),
            )?;
            let c: Vec<C64> = (0..d)
                .map(|j| {
                    (0..d)
                        .map(|i| vectors[(i, j)].conj() * state[i].widen())
                        .sum()
                })
                .collect();
            let mut row = ctx.allocate::<C64>(d)?;
            for k in 0..bins {
                row.as_mut_slice().fill(C64::default());
                for j in 0..d {
                    let phase = C64::from_polar(
                        1.,
                        std::f64::consts::TAU * k as f64 * (energies[j] - window[0]) / width,
                    ) * c[j];
                    for i in 0..d {
                        row.as_mut_slice()[i] += vectors[(i, j)] * phase;
                    }
                }
                for (to, &from) in columns.as_mut_slice()[k * d..(k + 1) * d]
                    .iter_mut()
                    .zip(row.as_slice())
                {
                    *to = A::narrow(from);
                }
            }
            overlaps = Some(c.iter().map(|x| x.norm_sqr()).collect());
            exact_energies = Some(energies);
        } else {
            let mut terms: Vec<Term> = h
                .terms
                .iter()
                .map(|t| Term {
                    x: t.x,
                    z: t.z,
                    coefficient: t.coefficient * C64::new(0., 1.),
                })
                .collect();
            terms.push(Term {
                x: 0,
                z: 0,
                coefficient: C64::new(0., -window[0]),
            });
            let generator = Operator::from_terms(ctx, h.n, terms)?;
            columns.as_mut_slice()[..d].copy_from_slice(state);
            let mut acc = ctx.allocate::<C64>(A::accumulator_len(d))?;
            for k in 1..bins {
                let (previous, next) = columns.as_mut_slice().split_at_mut(k * d);
                next[..d].copy_from_slice(&previous[(k - 1) * d..k * d]);
                super::evolution::exponential(
                    ctx,
                    &basis,
                    &[&generator],
                    &[std::f64::consts::TAU / width],
                    &mut next[..d],
                    1,
                    &[],
                    acc.as_mut_slice(),
                )?;
            }
        }
        // Cover planner tables and its temporary construction workspace as well.
        let _fft_plan = ctx.reserve(product(&[bins, 128])?)?;
        let fft = FftPlanner::new().plan_fft_forward(bins);
        let mut line = ctx.allocate::<C64>(bins)?;
        let mut scratch = ctx.allocate::<C64>(fft.get_inplace_scratch_len())?;
        for i in 0..d {
            for k in 0..bins {
                line.as_mut_slice()[k] = columns.as_slice()[k * d + i].widen();
            }
            fft.process_with_scratch(line.as_mut_slice(), scratch.as_mut_slice());
            for k in 0..bins {
                columns.as_mut_slice()[k * d + i] = A::narrow(line.as_slice()[k] / bins as f64);
            }
        }
        let mut probabilities = ctx.allocate::<f64>(bins)?;
        for (k, p) in probabilities.as_mut_slice().iter_mut().enumerate() {
            *p = inner(
                &columns.as_slice()[k * d..(k + 1) * d],
                &columns.as_slice()[k * d..(k + 1) * d],
            )
            .re;
        }
        if probabilities.as_slice().iter().any(|p| !p.is_finite())
            || (probabilities.as_slice().iter().sum::<f64>() - 1.).abs()
                > A::norm_tolerance(bins).max(1e-9)
        {
            return Err(Error::Kernel("QPE lost probability normalization".into()));
        }
        Ok(QpeResult {
            probabilities,
            amplitudes: if keep { Some(A::wrap(columns)) } else { None },
            exact_energies,
            overlaps,
            _memory: memory,
        })
    })
}
