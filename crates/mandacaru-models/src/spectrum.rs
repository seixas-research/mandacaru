//! Spectral broadening shared by molecular and crystal observables.
use super::invalid;
use mandacaru_math::{derived::check_dos_width, finite, product, Buffer, Context, Real, Result};

pub struct DosInput<'a> {
    pub shape: [usize; 3],
    pub levels: &'a [f64],
    pub weights: &'a [f64],
}

pub fn gaussian_dos(
    ctx: &Context,
    input: DosInput<'_>,
    axis: &[f64],
    width: f64,
    degeneracy: f64,
) -> Result<Buffer<f64>> {
    let [spins, points, bands] = input.shape;
    check_dos_width(width)?;
    if input.shape.contains(&0)
        || input.levels.len() != product(&input.shape)?
        || input.weights.len() != points
        || axis.is_empty()
        || !degeneracy.is_finite()
        || degeneracy <= 0.
        || input.weights.iter().any(|w| *w < 0.)
        || (input.weights.iter().sum::<f64>() - 1.).abs() > 1e-10
    {
        return Err(invalid(
            "DOS needs matching spectral arrays, normalized weights and a positive degeneracy",
        ));
    }
    finite(input.levels, "spectral levels")?;
    finite(input.weights, "spectral weights")?;
    finite(axis, "spectral axis")?;
    let mut out = ctx.allocate::<f64>(axis.len())?;
    let norm = degeneracy / (width * (2. * std::f64::consts::PI).sqrt());
    if !norm.is_finite() {
        return Err(invalid(
            "DOS width or degeneracy overflows its normalization",
        ));
    }
    for (i, &energy) in axis.iter().enumerate() {
        for s in 0..spins {
            for (k, &weight) in input.weights.iter().enumerate() {
                for b in 0..bands {
                    let delta = (energy - input.levels[(s * points + k) * bands + b]) / width;
                    out.as_mut_slice()[i] += weight * norm * (-0.5 * delta * delta).exp();
                }
            }
        }
    }
    finite(out.as_slice(), "density of states")?;
    Ok(out)
}

/// The shape of each line of [`line_spectrum`]: unit area, `width` its standard deviation
/// (Gaussian) or its half width at half maximum (Lorentzian).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineShape {
    Gaussian,
    Lorentzian,
}
impl LineShape {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "gaussian" => Ok(Self::Gaussian),
            "lorentzian" => Ok(Self::Lorentzian),
            _ => Err(invalid(format!(
                "unknown line shape {name:?}; expected 'gaussian' or 'lorentzian'"
            ))),
        }
    }
}

/// `S(x) = sum_n s_n g(x - x_n)` on `axis`: discrete lines (excitation energies and their
/// oscillator strengths, for example) broadened into unit-area shapes of `width`, so
/// `int S dx = sum_n s_n` when the axis covers the lines. Units are the caller's.
pub fn line_spectrum<R: Real>(
    ctx: &Context,
    positions: &[R],
    strengths: &[R],
    axis: &[R],
    width: R,
    shape: LineShape,
) -> Result<Buffer<R>> {
    if positions.len() != strengths.len() || !width.is_finite_value() || width <= R::ZERO {
        return Err(invalid(
            "a line spectrum needs one strength per line and a positive finite width",
        ));
    }
    let all_finite = |values: &[R], name: &str| -> Result<()> {
        if values.iter().all(|v| v.is_finite_value()) {
            Ok(())
        } else {
            Err(mandacaru_math::Error::Invalid(format!(
                "{name} must contain only finite values"
            )))
        }
    };
    all_finite(positions, "line positions")?;
    all_finite(strengths, "line strengths")?;
    all_finite(axis, "spectrum axis")?;
    let mut out = ctx.allocate::<R>(axis.len())?;
    let gaussian = R::ONE / (width * R::constant((2. * std::f64::consts::PI).sqrt()));
    let lorentzian = width / R::constant(std::f64::consts::PI);
    let half = R::constant(-0.5);
    for (value, &x) in out.as_mut_slice().iter_mut().zip(axis) {
        for (&center, &strength) in positions.iter().zip(strengths) {
            let delta = x - center;
            *value += strength
                * match shape {
                    LineShape::Gaussian => {
                        let scaled = delta / width;
                        gaussian * (half * (scaled * scaled)).exp()
                    }
                    LineShape::Lorentzian => lorentzian / (delta * delta + width * width),
                };
        }
    }
    all_finite(out.as_slice(), "line spectrum")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn broadened_spectrum_conserves_state_count_and_spin_weight() {
        let ctx = Context::new(Some(1), 1 << 20).unwrap();
        let axis: Vec<_> = (0..4001).map(|i| -2. + i as f64 * 0.001).collect();
        let levels = [-0.3, 0.4, -0.2, 0.6];
        let weights = [0.25, 0.75];
        let out = gaussian_dos(
            &ctx,
            DosInput {
                shape: [1, 2, 2],
                levels: &levels,
                weights: &weights,
            },
            &axis,
            0.1,
            2.,
        )
        .unwrap();
        let integral = out
            .as_slice()
            .windows(2)
            .map(|w| (w[0] + w[1]) * 0.0005)
            .sum::<f64>();
        assert!((integral - 4.).abs() < 1e-12);
        assert!(gaussian_dos(
            &ctx,
            DosInput {
                shape: [1, 2, 2],
                levels: &levels,
                weights: &weights
            },
            &axis,
            0.,
            2.
        )
        .is_err());
    }
}
