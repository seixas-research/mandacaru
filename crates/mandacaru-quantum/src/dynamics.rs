//! Ordered Pauli product formulas and finite-register phase estimation. Every kernel is generic
//! over the real type `T` of the state (`Complex<T>` amplitudes): the schedule, the angles, the
//! phases and the probabilities are of that same type. The dense phase estimation of a small
//! system is the one exception, named at [`qpe`]: it diagonalizes in 64 bits.
use super::{
    algebra::Term,
    amplitude::{finite, inner, stack, Scalar, State},
    Basis, Operator,
};
use mandacaru_math::{product, Buffer, Context, Error, Reservation, Result};
use num_complex::Complex;
use rustfft::FftPlanner;

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}
/// `a1 b1 + a2 b2` rounded once: the product `a2 b2` and its exact error (a fused multiply-add
/// gives it) are added after the fused `a1 b1 + (a2 b2)`, so the sum carries about half an epsilon
/// of rounding where the plain one carries one and a half. Used where `T::COMPENSATED_SERIES`.
fn dot2<T: Scalar>(a1: T, b1: T, a2: T, b2: T) -> T {
    let product = a2 * b2;
    let error = nalgebra::ComplexField::mul_add(a2, b2, -product);
    nalgebra::ComplexField::mul_add(a1, b1, product) + error
}
/// The unit complex number `exp(i angle)`.
pub(crate) fn unit_phase<T: Scalar>(angle: T) -> Complex<T> {
    let (sine, cosine) = angle.sin_cos();
    Complex::new(cosine, sine)
}
pub fn check_state<T: Scalar>(
    state: &[Complex<T>],
    dimension: usize,
    normalized: bool,
) -> Result<()> {
    if state.len() != dimension || !finite(state) {
        return Err(invalid(
            "state must have finite amplitudes and match the basis",
        ));
    }
    if normalized && (inner(state, state).re - T::ONE).mag() > T::INPUT_NORM_TOLERANCE {
        return Err(invalid("initial state must be normalized"));
    }
    Ok(())
}
pub struct Propagator<T: Scalar = f64> {
    basis: Basis,
    h: Operator<T>,
    rotations: Vec<(Term<T>, T)>,
    constant: T,
    _memory: Reservation,
}
impl<T: Scalar> Propagator<T> {
    /// The same ordered Pauli rotations used by propagation, for SDK export.
    pub fn schedule(&self) -> (T, Vec<(String, T)>) {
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
    pub fn circuit_plan(&self, time: T, steps: usize) -> Result<(T, Vec<(String, T)>)> {
        if steps == 0 || !time.is_finite_value() {
            return Err(invalid(
                "a circuit needs a finite time and at least one step",
            ));
        }
        let (constant, rotations) = self.schedule();
        let angles = rotations
            .into_iter()
            .map(|(label, weight)| (label, time * weight / T::constant(steps as f64)))
            .collect();
        Ok((-time * constant, angles))
    }

    pub fn new(
        ctx: &Context,
        n: usize,
        terms: &[(String, Complex<T>)],
        order: usize,
    ) -> Result<Self> {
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
        let memory = ctx.reserve(product(&[count, std::mem::size_of::<(Term<T>, T)>()])?)?;
        let h = Operator::new(ctx, n, terms)?;
        if !h.is_hermitian() || terms.iter().any(|(_, c)| c.im.mag() > T::ZERO_COEFFICIENT) {
            return Err(invalid("propagation requires a Hermitian Hamiltonian"));
        }
        let mut active = Vec::new();
        let mut constant = T::ZERO;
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
        fn stages<T: Scalar>(
            order: usize,
            scale: T,
            active: &[Term<T>],
            out: &mut Vec<(Term<T>, T)>,
        ) {
            if order > 2 {
                let four = T::constant(4.);
                let p = T::ONE / (four - four.powf(T::ONE / T::constant((order - 1) as f64)));
                for w in [p, p, T::ONE - four * p, p, p] {
                    stages(order - 2, scale * w, active, out);
                }
            } else {
                for t in active.iter().chain(active.iter().rev()) {
                    let weight = t.coefficient.re * scale / T::constant(2.);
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
                            coefficient: Complex::new(T::ONE, T::ZERO),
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
                        coefficient: Complex::new(T::ONE, T::ZERO),
                        ..t
                    },
                    weight,
                ));
            }
        } else {
            stages(order, T::ONE, &active, &mut rotations);
        }
        Ok(Self {
            basis: Basis::register(ctx, n)?,
            h,
            rotations,
            constant,
            _memory: memory,
        })
    }
    /// Ordered Pauli rotations on a stored state.
    pub fn evolve(
        &self,
        ctx: &Context,
        state: &[Complex<T>],
        time: T,
        steps: usize,
        inverse: bool,
        normalized: bool,
    ) -> Result<Buffer<Complex<T>>> {
        ctx.run(|| {
            check_state(state, self.basis.len(), normalized)?;
            if !time.is_finite_value() || steps == 0 {
                return Err(invalid("finite time and positive steps required"));
            }
            let mut out = ctx.allocate::<Complex<T>>(state.len())?;
            out.as_mut_slice().copy_from_slice(state);
            let signed_time = if inverse { -time } else { time };
            let dt = signed_time / T::constant(steps as f64);
            if self
                .rotations
                .iter()
                .any(|(_, w)| !(dt * *w).is_finite_value())
                || !(signed_time * self.constant).is_finite_value()
            {
                return Err(invalid("propagation angle overflow"));
            }
            if time != T::ZERO {
                let mut scratch = ctx.allocate::<Complex<T>>(state.len())?;
                for _ in 0..steps {
                    for k in 0..self.rotations.len() {
                        let (term, w) = &self.rotations[if inverse {
                            self.rotations.len() - 1 - k
                        } else {
                            k
                        }];
                        let (sine, cosine) = (dt * *w).sin_cos();
                        // `cos - 1 = -2 sin^2(angle / 2)` has the relative accuracy that `cos`
                        // lacks near one: the rounding of `cos` itself is the same error at every
                        // application of a rotation, and adds up coherently over a long schedule.
                        let half_sine = (dt * *w * T::constant(0.5)).sin();
                        let cosine_less_one = -(T::constant(2.) * half_sine * half_sine);
                        for ket in 0..state.len() {
                            let target = ket ^ term.x as usize;
                            scratch.as_mut_slice()[target] = if T::COMPENSATED_SERIES {
                                // `a + (cos - 1) a - sin (i amp b)`, each part rounded twice by
                                // fused steps instead of three times.
                                let amp = term.amplitude(ket as u64);
                                let rotated = Complex::new(-amp.im, amp.re) * out.as_slice()[ket];
                                let kept = out.as_slice()[target];
                                let fused = nalgebra::ComplexField::mul_add;
                                Complex::new(
                                    fused(
                                        -sine,
                                        rotated.re,
                                        fused(cosine_less_one, kept.re, kept.re),
                                    ),
                                    fused(
                                        -sine,
                                        rotated.im,
                                        fused(cosine_less_one, kept.im, kept.im),
                                    ),
                                )
                            } else {
                                out.as_slice()[target] * cosine
                                    - Complex::new(T::ZERO, sine)
                                        * term.amplitude(ket as u64)
                                        * out.as_slice()[ket]
                            };
                        }
                        std::mem::swap(&mut out, &mut scratch);
                    }
                }
                let phase = unit_phase(-signed_time * self.constant);
                for c in out.as_mut_slice() {
                    *c = if T::COMPENSATED_SERIES {
                        Complex::new(
                            dot2(c.re, phase.re, -c.im, phase.im),
                            dot2(c.re, phase.im, c.im, phase.re),
                        )
                    } else {
                        *c * phase
                    };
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
    pub fn apply(&self, ctx: &Context, state: &[Complex<T>]) -> Result<Buffer<Complex<T>>> {
        ctx.run(|| {
            if self.h.n != self.basis.n || state.len() != self.basis.len() || !finite(state) {
                return Err(invalid("state must be finite and match the operator basis"));
            }
            let mut out = ctx.allocate::<Complex<T>>(state.len())?;
            out.as_mut_slice().fill(Complex::default());
            self.h.add_into(
                &self.basis,
                state,
                Complex::new(T::ONE, T::ZERO),
                out.as_mut_slice(),
            );
            Ok(out)
        })
    }
}

impl<T: Scalar> Propagator<T> {
    /// `C(t_i) = <U(t_i) V psi | V U(t_i) psi>` at `t_i = i dt`, `i < samples`, with `V` the operator
    /// of `kick` and `U` this propagator sliced into `steps` per interval: the echo correlation of
    /// the linear response, with both vectors evolved incrementally (cost linear in `samples`).
    pub fn echo_correlation(
        &self,
        ctx: &Context,
        kick: &Propagator<T>,
        state: &[Complex<T>],
        dt: T,
        samples: usize,
        steps: usize,
    ) -> Result<Vec<Complex<T>>> {
        if samples == 0 || !(dt.is_finite_value() && dt > T::ZERO) {
            return Err(invalid(
                "echo sampling needs a positive time step and samples",
            ));
        }
        let mut state = ctx.copy_slice(state)?;
        let mut perturbed = kick.apply(ctx, state.as_slice())?;
        let mut out = Vec::with_capacity(samples);
        for i in 0..samples {
            let kicked = kick.apply(ctx, state.as_slice())?;
            out.push(inner(perturbed.as_slice(), kicked.as_slice()));
            if i + 1 < samples {
                state = self.evolve(ctx, state.as_slice(), dt, steps, false, false)?;
                perturbed = self.evolve(ctx, perturbed.as_slice(), dt, steps, false, false)?;
            }
        }
        Ok(out)
    }

    /// `U_k psi` with `U_k = B(t) [M B(t)]^(k-1)` and `B(t) = U(t)^dagger B U(t)`, each backward
    /// leg the exact adjoint of its discrete forward leg.
    #[allow(clippy::too_many_arguments)]
    fn otoc_sequence(
        &self,
        ctx: &Context,
        b: &Propagator<T>,
        m: &Propagator<T>,
        state: &[Complex<T>],
        time: T,
        steps: usize,
        k: usize,
    ) -> Result<Buffer<Complex<T>>> {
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
    #[allow(clippy::type_complexity)]
    pub fn nested_otoc(
        &self,
        ctx: &Context,
        (b, m): (&Propagator<T>, &Propagator<T>),
        psi: &[Complex<T>],
        (time, steps): (T, usize),
        (k, tolerance): (usize, T),
    ) -> Result<(Buffer<Complex<T>>, Complex<T>, T, Option<i8>)> {
        if k == 0 || !(tolerance.is_finite_value() && tolerance >= T::ZERO) {
            return Err(invalid(
                "a nested OTOC needs a positive order and a finite tolerance",
            ));
        }
        let m_psi = m.apply(ctx, psi)?;
        let eigenvalue = [1i8, -1].into_iter().find(|&sign| {
            let (applied, sign) = (m_psi.as_slice(), T::constant(f64::from(sign)));
            let distance: T = super::amplitude::sum_by(applied.len().min(psi.len()), |k| {
                (applied[k] - psi[k] * sign).norm_sqr()
            });
            distance <= tolerance * tolerance
        });
        let state = self.otoc_sequence(ctx, b, m, psi, time, steps, k)?;
        let m_state = m.apply(ctx, state.as_slice())?;
        let measured = inner(state.as_slice(), m_state.as_slice()).re;
        let correlator = match eigenvalue {
            Some(sign) => Complex::new(T::constant(f64::from(sign)) * measured, T::ZERO),
            None => {
                let branch = self.otoc_sequence(ctx, b, m, m_psi.as_slice(), time, steps, k)?;
                inner(m_state.as_slice(), branch.as_slice())
            }
        };
        Ok((state, correlator, measured, eigenvalue))
    }

    /// `C^(2k)(j dt)` for `j < samples`, every leg of sample `j` sliced into `max(1, j steps)` steps
    /// so the Trotter step stays fixed as the observation time grows.
    pub fn nested_otoc_series(
        &self,
        ctx: &Context,
        (b, m): (&Propagator<T>, &Propagator<T>),
        psi: &[Complex<T>],
        (dt, samples, steps): (T, usize, usize),
        (k, tolerance): (usize, T),
    ) -> Result<Vec<Complex<T>>> {
        if samples == 0 || steps == 0 || !(dt.is_finite_value() && dt > T::ZERO) {
            return Err(invalid(
                "OTOC sampling needs a positive time step, samples and steps",
            ));
        }
        (0..samples)
            .map(|j| {
                self.nested_otoc(
                    ctx,
                    (b, m),
                    psi,
                    (T::constant(j as f64) * dt, (j * steps).max(1)),
                    (k, tolerance),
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
pub fn fourier_spectrum<T: Scalar>(
    ctx: &Context,
    signal: &[Complex<T>],
    dt: T,
    elastic: T,
    hann: bool,
) -> Result<(Vec<T>, Vec<Complex<T>>)> {
    let n = signal.len();
    if !(n >= 4
        && dt.is_finite_value()
        && dt > T::ZERO
        && elastic.is_finite_value()
        && finite(signal))
    {
        return Err(invalid(
            "a spectrum needs at least four finite samples and a positive time step",
        ));
    }
    let weight = |k: usize| {
        if hann {
            T::constant(0.5)
                - T::constant(0.5)
                    * (T::constant(2.) * T::constant(std::f64::consts::PI) * T::constant(k as f64)
                        / T::constant((n - 1) as f64))
                    .cos()
        } else {
            T::ONE
        }
    };
    let mut values: Vec<Complex<T>> = signal
        .iter()
        .enumerate()
        .map(|(k, &c)| (c - elastic) * weight(k))
        .collect();
    let mut fft = mandacaru_math::fft::Fft3::<T>::new(ctx, [n, 1, 1])?;
    fft.transform(&mut values, false)?;
    let shift = n / 2;
    let amplitudes: Vec<Complex<T>> = (0..n).map(|k| values[(k + n - shift) % n] * dt).collect();
    let energies: Vec<T> = (0..n)
        .map(|k| {
            let index = (k + n - shift) % n;
            let frequency = if index < n.div_ceil(2) {
                T::constant(index as f64)
            } else {
                T::constant(index as f64) - T::constant(n as f64)
            };
            T::constant(2.) * T::constant(std::f64::consts::PI) * frequency
                / (T::constant(n as f64) * dt)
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
pub fn qpe_unitary<T: Scalar>(lo: T, hi: T) -> Result<(T, T)> {
    if !lo.is_finite_value() || !hi.is_finite_value() || hi <= lo {
        return Err(invalid("the QPE window must be finite with hi above lo"));
    }
    Ok((
        -lo,
        -T::constant(2.0) * T::constant(std::f64::consts::PI) / (hi - lo),
    ))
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
pub fn sign_phase<T: Scalar>(sign: T) -> T {
    if sign < T::ZERO {
        T::constant(std::f64::consts::PI)
    } else {
        T::ZERO
    }
}

/// Size a QPE simulation before allocating anything: `amplitude_bytes 2^(n+t)` for the state,
/// [`QPE_WORKING_SET_FACTOR`] of those for the working set and, when the system is diagonalized
/// densely (`dense`, or by default `n <= QPE_DENSE_LIMIT`), `amplitude_bytes * 4^n` bytes for its
/// unitary (a matrix of the run's own amplitudes: 16 bytes at float64, 8 at float32).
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
            .checked_mul(amplitude_bytes)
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

/// What a QPE run reports of its evaluation register (values as the `f64` an outside format
/// holds).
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
/// included). This is a report: it orders and tabulates numbers a calculation already produced.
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
/// adds. `exact` is in Hartree, or in eV when `hartree` is false. A report of numbers a
/// calculation already produced.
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
/// energy order (none for an all-zero positive side). A report of a finished spectrum.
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
pub fn qpe_window<T: Scalar>(
    h: &Operator<T>,
    evaluation_qubits: usize,
    explicit: Option<[T; 2]>,
) -> Result<[T; 2]> {
    let [mut lo, mut hi] = match explicit {
        Some(window) => window,
        None => {
            let identity: T = h
                .terms
                .iter()
                .filter(|t| t.x == 0 && t.z == 0)
                .map(|t| t.coefficient.re)
                .fold(-T::ZERO, |sum, term| sum + term);
            let radius: T = h
                .terms
                .iter()
                .filter(|t| t.x != 0 || t.z != 0)
                .map(|t| t.coefficient.re.hyp(t.coefficient.im))
                .fold(-T::ZERO, |sum, term| sum + term);
            [identity - radius, identity + radius]
        }
    };
    if explicit.is_none() && hi <= lo {
        let centre = (lo + hi) / T::constant(2.);
        (lo, hi) = (centre - T::constant(0.5), centre + T::constant(0.5));
    }
    let bins = u32::try_from(evaluation_qubits)
        .ok()
        .filter(|&t| t > 0 && t < 64)
        .ok_or_else(|| invalid("evaluation qubits must be in 1..64"))?;
    let width = (hi - lo) * (T::ONE + T::constant(2.) / T::constant((1u64 << bins) as f64));
    if !(lo.is_finite_value() && width.is_finite_value()) {
        return Err(invalid("the QPE energy window must be finite"));
    }
    Ok([lo, lo + width])
}

pub struct QpeResult<T: Scalar = f64> {
    pub probabilities: Buffer<T>,
    pub amplitudes: Option<State<T>>,
    /// The exact energies and the overlaps of the state with the eigenvectors (the dense route
    /// only), in the precision of the run.
    pub exact_energies: Option<Vec<T>>,
    pub overlaps: Option<Vec<T>>,
    _memory: Reservation,
}
/// Exact finite-register simulation: powers of exp(2πi(H-lo)/width), then DFT.
///
/// The Hamiltonian `h` is given in its own precision `H` (the operator an outside caller enters,
/// 64-bit coefficients as a rule) and is rounded once into the precision `T` of the run, as the
/// window is; the state, the eigenproblem of a system small enough to diagonalize densely
/// (`n <= QPE_DENSE_LIMIT`), the phases `exp(2 pi i k (E - lo) / width)`, the columns, the
/// transform and the probabilities are all of `T`. At float32 an eigenvalue error of one epsilon
/// is multiplied by up to `2^t` revolutions of the phase, so the probabilities of a long
/// evaluation register carry that much error: the caller's tolerance is the per-type one.
pub fn qpe<T: Scalar, H: Scalar>(
    ctx: &Context,
    h: &Operator<H>,
    state: &[Complex<T>],
    evaluation_qubits: usize,
    window: [H; 2],
    keep: bool,
) -> Result<QpeResult<T>> {
    ctx.run(|| {
        if !h.is_hermitian()
            || !window.iter().all(|x| x.is_finite_value())
            || window[1] <= window[0]
            || !(window[1] - window[0]).is_finite_value()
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
        // The operator and the window rounded once into the precision of the run.
        let same: Option<&Operator<T>> = (h as &dyn std::any::Any).downcast_ref();
        let own;
        let h: &Operator<T> = match same {
            Some(same) => same,
            None => {
                own = h.rounded::<T>(ctx)?;
                &own
            }
        };
        let window = [
            T::constant(window[0].report()),
            T::constant(window[1].report()),
        ];
        let element = std::mem::size_of::<Complex<T>>();
        let memory = ctx.reserve(if h.n <= QPE_DENSE_LIMIT {
            product(&[d, element])?
        } else {
            0
        })?;
        let mut columns = stack::<T>(ctx, bins, d)?;
        let mut exact_energies = None;
        let mut overlaps = None;
        let tau = T::constant(std::f64::consts::TAU);
        if h.n <= QPE_DENSE_LIMIT {
            let _workspace = ctx.reserve(product(&[d, d, element, 10])?)?;
            let dense = h.dense(ctx, &basis)?;
            let (energies, vectors) = mandacaru_math::linalg::eigen(
                nalgebra::DMatrix::from_row_slice(d, d, dense.as_slice()),
            )?;
            let (lo, width) = (window[0], window[1] - window[0]);
            let zero = Complex::new(T::ZERO, T::ZERO);
            let c: Vec<Complex<T>> = (0..d)
                .map(|j| {
                    (0..d)
                        .map(|i| vectors[(i, j)].conj() * state[i])
                        .fold(zero, |sum, term| sum + term)
                })
                .collect();
            let mut row = ctx.allocate::<Complex<T>>(d)?;
            for k in 0..bins {
                row.as_mut_slice().fill(zero);
                for j in 0..d {
                    let phase =
                        unit_phase(tau * T::constant(k as f64) * (energies[j] - lo) / width) * c[j];
                    for i in 0..d {
                        row.as_mut_slice()[i] += vectors[(i, j)] * phase;
                    }
                }
                columns.as_mut_slice()[k * d..(k + 1) * d].copy_from_slice(row.as_slice());
            }
            overlaps = Some(c.iter().map(|x| x.re * x.re + x.im * x.im).collect());
            exact_energies = Some(energies);
        } else {
            // The matrix-free route.
            let width = window[1] - window[0];
            let mut terms: Vec<Term<T>> = h
                .terms
                .iter()
                .map(|t| Term {
                    x: t.x,
                    z: t.z,
                    coefficient: t.coefficient * Complex::new(T::ZERO, T::ONE),
                })
                .collect();
            terms.push(Term {
                x: 0,
                z: 0,
                coefficient: Complex::new(T::ZERO, -window[0]),
            });
            let generator = Operator::from_terms(ctx, h.n, terms)?;
            columns.as_mut_slice()[..d].copy_from_slice(state);
            for k in 1..bins {
                let (previous, next) = columns.as_mut_slice().split_at_mut(k * d);
                next[..d].copy_from_slice(&previous[(k - 1) * d..k * d]);
                super::evolution::exponential(
                    ctx,
                    &basis,
                    (&[&generator], &[tau / width]),
                    &mut next[..d],
                    1,
                    &[],
                )?;
            }
        }
        // Cover planner tables and its temporary construction workspace as well.
        let _fft_plan = ctx.reserve(product(&[bins, 128])?)?;
        let fft = FftPlanner::<T>::new().plan_fft_forward(bins);
        let mut line = ctx.allocate::<Complex<T>>(bins)?;
        let mut scratch = ctx.allocate::<Complex<T>>(fft.get_inplace_scratch_len())?;
        for i in 0..d {
            for k in 0..bins {
                line.as_mut_slice()[k] = columns.as_slice()[k * d + i];
            }
            fft.process_with_scratch(line.as_mut_slice(), scratch.as_mut_slice());
            for k in 0..bins {
                columns.as_mut_slice()[k * d + i] = line.as_slice()[k] / T::constant(bins as f64);
            }
        }
        let mut probabilities = ctx.allocate::<T>(bins)?;
        for (k, p) in probabilities.as_mut_slice().iter_mut().enumerate() {
            *p = inner(
                &columns.as_slice()[k * d..(k + 1) * d],
                &columns.as_slice()[k * d..(k + 1) * d],
            )
            .re;
        }
        let total = probabilities
            .as_slice()
            .iter()
            .fold(-T::ZERO, |sum, &term| sum + term);
        let tolerance = T::norm_tolerance(bins);
        let tolerance = if tolerance > T::constant(1e-9) {
            tolerance
        } else {
            T::constant(1e-9)
        };
        if probabilities
            .as_slice()
            .iter()
            .any(|p| !p.is_finite_value())
            || (total - T::ONE).mag() > tolerance
        {
            return Err(Error::Kernel("QPE lost probability normalization".into()));
        }
        Ok(QpeResult {
            probabilities,
            amplitudes: if keep {
                Some(State::new(columns))
            } else {
                None
            },
            exact_energies,
            overlaps,
            _memory: memory,
        })
    })
}
