use super::scalar::Scf;
use super::*;
use mandacaru_math::pulay::pulay_weights;
use mandacaru_math::Real;

pub(super) fn pack<R: Scf>(
    c: &Crystal<R>,
    rho: &[R],
    q: &[Complex<R>],
    tau: Option<&[R]>,
) -> Vec<Complex<R>> {
    let n = c.grid.index.points();
    let fields = c.field_channels() * n;
    let end = fields + c.channels;
    let mut x = vec![Complex::<R>::default(); end + tau.map_or(0, |t| t.len())];
    if c.spinor {
        for (to, &from) in x[..fields].iter_mut().zip(rho) {
            *to = Complex::new(from, R::ZERO);
        }
    } else {
        for k in 0..n {
            x[k] = Complex::new(
                if c.spins == 1 {
                    rho[k]
                } else {
                    rho[k] + rho[n + k]
                },
                R::ZERO,
            );
            if c.spins == 2 {
                x[n + k] = Complex::new(rho[k] - rho[n + k], R::ZERO);
            }
        }
    }
    x[fields..end].copy_from_slice(q);
    if let Some(tau) = tau {
        for (to, &from) in x[end..].iter_mut().zip(tau) {
            *to = Complex::new(from, R::ZERO);
        }
    }
    x
}
pub(super) fn unpack<R: Scf>(
    c: &Crystal<R>,
    x: &[Complex<R>],
    rho: &mut [R],
    q: &mut [Complex<R>],
    tau: Option<&mut [R]>,
) {
    let n = c.grid.index.points();
    let fields = c.field_channels() * n;
    if c.spinor {
        for (to, from) in rho.iter_mut().zip(&x[..fields]) {
            *to = from.re;
        }
    } else {
        let half = R::constant(0.5);
        for k in 0..n {
            if c.spins == 1 {
                rho[k] = x[k].re;
            } else {
                rho[k] = half * (x[k] + x[n + k]).re;
                rho[n + k] = half * (x[k] - x[n + k]).re;
            }
        }
    }
    let end = fields + c.channels;
    q.copy_from_slice(&x[fields..end]);
    if let Some(tau) = tau {
        for (to, from) in tau.iter_mut().zip(&x[end..]) {
            *to = from.re;
        }
    }
}
/// The growth of the squared residual, over the smallest one the history holds, at which a
/// restarting mixer drops its history ([`Crystal::solve_with`]): 4 is a doubling of the norm.
/// Measured on the flipped-moment Ni triangle with U (`periodic_magnetic_symmetry`): a doubling
/// converges the stalled run in 116 iterations, tripling it in 189, and 1.4 times not within 200.
pub(crate) const MIXER_RESTART: f64 = 4.;

pub(super) struct Mixer<R: PeriodicReal = f64> {
    pub(super) history: Vec<(StoredMatrix<R>, StoredMatrix<R>)>,
    pub(super) gram: Vec<Vec<R>>,
    pub(super) spec: Option<Buffer<Complex<R>>>,
    /// `Some(factor)`: start the history again when the residual grows past `factor` times the
    /// smallest squared residual in it. `None` is the plain mixer.
    pub(super) restart: Option<f64>,
}
impl<R: Scf> Mixer<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    pub(super) fn next(
        &mut self,
        c: &Crystal<R>,
        fft: &mut R::Fft,
        input: Vec<Complex<R>>,
        output: Vec<Complex<R>>,
        options: &Options,
        warmup: bool,
        unit_from: usize,
    ) -> Result<Vec<Complex<R>>> {
        let residual = output
            .iter()
            .zip(&input)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let use_diis = options.algorithm == ScfAlgorithm::Diis && options.history > 1 && !warmup;
        let (mut x, mut r) = if !use_diis {
            (input, residual)
        } else {
            if self.history.len() >= options.history {
                self.history.remove(0);
                self.gram.remove(0);
                for row in &mut self.gram {
                    row.remove(0);
                }
            }
            let archive = c
                .context
                .offloads(product(&[input.len(), 16, 2, options.history])?);
            let field_limit = c.grid.index.points() * c.field_channels();
            let channel_limit = field_limit + c.channels;
            let dv = R::constant(c.grid.index.dv());
            // The metric of the mixer: the grid fields (and the moments past `unit_from`'s
            // reach) weigh `dv`, the rest of the state one.
            let weight = |k: usize| {
                if (k < field_limit || k >= channel_limit) && k < unit_from {
                    dv
                } else {
                    R::ONE
                }
            };
            let mut new_row = Vec::with_capacity(self.history.len() + 1);
            for (i, hist) in self.history.iter().enumerate() {
                let old_r = hist.1.matrix(&c.context)?;
                let dot = running_sum(
                    old_r
                        .iter()
                        .zip(residual.iter())
                        .enumerate()
                        .map(|(k, (a, b))| (a.conj() * b).re * weight(k)),
                );
                self.gram[i].push(dot);
                new_row.push(dot);
            }
            let self_dot = running_sum(
                residual
                    .iter()
                    .enumerate()
                    .map(|(k, a)| a.norm_sqr() * weight(k)),
            );
            new_row.push(self_dot);
            // A residual that has grown past the best one stored means the steps in the history
            // describe a region the iteration has left (an unstable direction of the mixed
            // state): the extrapolation from them is no longer a descent. Start the history again.
            if let Some(factor) = self.restart {
                let smallest = self
                    .gram
                    .iter()
                    .enumerate()
                    .map(|(i, row)| row[i])
                    .fold(R::constant(f64::INFINITY), |a, b| if b < a { b } else { a });
                if self_dot > R::constant(factor) * smallest {
                    self.history.clear();
                    self.gram.clear();
                    new_row = vec![self_dot];
                }
            }
            self.gram.push(new_row);

            self.history.push((
                StoredMatrix::new(
                    &c.context,
                    DMatrix::from_vec(input.len(), 1, input),
                    archive,
                )?,
                StoredMatrix::new(
                    &c.context,
                    DMatrix::from_vec(residual.len(), 1, residual),
                    archive,
                )?,
            ));
            let h = self.history.len();
            let gram = DMatrix::from_fn(h, h, |i, j| self.gram[i][j]);
            let alpha = pulay_weights(&gram, R::PULAY_MINIMUM_NORM, R::PULAY_TRUNCATION, |w| {
                minimizes(&gram, w, R::PULAY_MARGIN)
            });
            let mut x = vec![Complex::<R>::default(); output.len()];
            let mut r = x.clone();
            for i in 0..h {
                let a = alpha
                    .as_ref()
                    .map_or(if i == h - 1 { R::ONE } else { R::ZERO }, |a| a[i]);
                let input = self.history[i].0.matrix(&c.context)?;
                let residual = self.history[i].1.matrix(&c.context)?;
                for k in 0..x.len() {
                    x[k] += input[k].scale(a);
                    r[k] += residual[k].scale(a);
                }
            }
            (x, r)
        };
        let n = c.grid.index.points();
        R::kerker(c, fft, &mut self.spec, &mut r)?;
        // Adaptive damping for `ScfAlgorithm::Damped`: scale the linear step down when the
        // residual norm exceeds the previous iteration's (stored in `self.gram`).
        let damp_scale = if options.algorithm == ScfAlgorithm::Damped {
            let norm_sq = running_sum(r.iter().map(|v| v.norm_sqr()));
            let prev = self.gram.last().and_then(|row| row.last().copied());
            self.gram.clear();
            self.gram.push(vec![norm_sq]);
            match prev {
                Some(p) if p > R::ZERO && norm_sq > p => 0.5,
                _ => 1.0,
            }
        } else {
            1.0
        };
        let mixing_val = options.mixing * damp_scale;
        let mixing = R::constant(mixing_val);
        let spin_beta_val = options.spin_mixing.unwrap_or(options.mixing) * damp_scale;
        let spin_end = if c.spinor {
            4 * n
        } else if c.spins == 2 {
            2 * n
        } else {
            n
        };
        if spin_end > n && (spin_beta_val - mixing_val).abs() > 1e-12 {
            let spin_beta = R::constant(spin_beta_val);
            for (x_val, r_val) in x[..n].iter_mut().zip(&r[..n]) {
                *x_val += r_val.scale(mixing);
            }
            for (x_val, r_val) in x[n..spin_end].iter_mut().zip(&r[n..spin_end]) {
                *x_val += r_val.scale(spin_beta);
            }
            for (x_val, r_val) in x[spin_end..].iter_mut().zip(&r[spin_end..]) {
                *x_val += r_val.scale(mixing);
            }
        } else {
            for (x_val, r_val) in x.iter_mut().zip(&r) {
                *x_val += r_val.scale(mixing);
            }
        }
        if x.iter()
            .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
        {
            return Err(mandacaru_math::Error::Kernel(
                "nonfinite periodic density mixing".into(),
            ));
        }
        Ok(x)
    }
}

/// Whether the Pulay weights `w` of the Gram matrix `gram` minimize the extrapolated residual
/// `w B w`, the one thing a valid solve must do: the weights that pick the smallest stored
/// residual alone are admissible, so the minimum cannot exceed `min_i B_ii`, and a solve that
/// returns more (beyond the relative `margin`, the rounding of the equality case) did not
/// minimize anything. The molecular driver asks the same of its solve, from the stored matrices.
pub(crate) fn minimizes<R: Real>(gram: &DMatrix<R>, w: &[R], margin: R) -> bool {
    let n = w.len();
    let combined =
        running_sum((0..n).map(|i| w[i] * running_sum((0..n).map(|j| gram[(i, j)] * w[j]))));
    let smallest = (0..n)
        .map(|i| gram[(i, i)])
        .fold(R::constant(f64::INFINITY), |a, b| if b < a { b } else { a });
    combined <= smallest * (R::ONE + margin)
}
