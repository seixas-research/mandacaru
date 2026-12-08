//! Random circuit fidelities and the binned Haar KL divergence.
use super::{amplitude, amplitude::State, QuantumProblem, Scalar};
use mandacaru_math::{product, Buffer, Context, Error, Result};
pub fn dimension(qubits: usize, particles: Option<[usize; 2]>) -> Result<usize> {
    if qubits > 62 {
        return Err(Error::Invalid(
            "expressibility supports at most 62 qubits".into(),
        ));
    }
    if let Some([a, b]) = particles {
        if qubits % 2 != 0 || a > qubits / 2 || b > qubits / 2 {
            return Err(Error::Invalid(
                "particle-sector dimension needs an even register and valid spin counts".into(),
            ));
        }
        product(&[
            super::algebra::choose(qubits / 2, a)?,
            super::algebra::choose(qubits / 2, b)?,
        ])
    } else {
        1usize.checked_shl(qubits as u32).ok_or(Error::Overflow)
    }
}
/// The binned KL divergence of `fidelities` from the Haar distribution of `dimension`, in the
/// precision of the fidelities.
pub fn kl<T: Scalar>(
    ctx: &Context,
    fidelities: &[T],
    bins: usize,
    dimension: usize,
) -> Result<T> {
    let (zero, one) = (T::ZERO, T::ONE);
    let slack = T::constant(1e-12);
    if fidelities.is_empty()
        || bins < 2
        || dimension == 0
        || fidelities
            .iter()
            .any(|&f| !f.is_finite_value() || !(zero - slack..=one + slack).contains(&f))
    {
        return Err(Error::Invalid(
            "KL divergence needs fidelities in [0,1], at least two bins and a positive dimension"
                .into(),
        ));
    }
    if dimension == 1 {
        if fidelities
            .iter()
            .all(|&f| (f - one).mag() < T::constant(1e-10))
        {
            return Ok(zero);
        }
        return Err(Error::Invalid(
            "a one-dimensional ansatz must have unit fidelities".into(),
        ));
    }
    let bin_count = T::constant(bins as f64);
    let mut counts = ctx.allocate::<usize>(bins)?;
    for &f in fidelities {
        let clamped = if f < zero {
            zero
        } else if f > one {
            one
        } else {
            f
        };
        // The bin is an index: the position of the fidelity among the bins.
        let bin = ((clamped * bin_count).report() as usize).min(bins - 1);
        counts.as_mut_slice()[bin] += 1;
    }
    let less_one = T::constant(dimension as f64) - one;
    let total = T::constant(fidelities.len() as f64);
    let mut value = zero;
    for (i, &count) in counts.as_slice().iter().enumerate() {
        if count == 0 {
            continue;
        }
        let a = T::constant(i as f64) / bin_count;
        let b = T::constant((i + 1) as f64) / bin_count;
        let lo = less_one * (-a).ln_1p();
        let hi = less_one * (-b).ln_1p();
        let log_haar = lo + (-(hi - lo).exp_m1()).ln();
        let p = T::constant(count as f64) / total;
        value += p * (p.ln() - log_haar);
    }
    Ok(if value > zero { value } else { zero })
}
impl<T: Scalar> QuantumProblem<T> {
    pub fn sample_fidelities(
        &self,
        indices: &[usize],
        pairs: usize,
        seed: u64,
        product_form: bool,
    ) -> Result<Buffer<T>> {
        if pairs == 0 {
            return Err(Error::Invalid(
                "fidelity sampling needs a positive pair count".into(),
            ));
        }
        self.context.run(|| {
            let _work = self.context.reserve(product(&[indices.len(), 16])?)?;
            let mut samples = self.context.allocate::<T>(pairs)?;
            let mut state = seed;
            let mut parameters = vec![T::ZERO; indices.len()];
            let mut sample = || -> Result<State<T>> {
                for theta in &mut parameters {
                    state = state.wrapping_add(0x9e3779b97f4a7c15);
                    let mut z = state;
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    z ^= z >> 31;
                    // The angle `2 pi u`, `u` the 53 high bits as a number of `[0, 1)`.
                    *theta = T::constant(2. * std::f64::consts::PI)
                        * T::constant((z >> 11) as f64)
                        / T::constant((1u64 << 53) as f64);
                }
                self.prepare_state(indices, &parameters, product_form)
            };
            for value in samples.as_mut_slice() {
                let a = sample()?;
                let b = sample()?;
                let fidelity = amplitude::inner(a.as_slice(), b.as_slice()).norm_sqr();
                *value = if fidelity < T::ZERO {
                    T::ZERO
                } else if fidelity > T::ONE {
                    T::ONE
                } else {
                    fidelity
                };
            }
            Ok(samples)
        })
    }
}
