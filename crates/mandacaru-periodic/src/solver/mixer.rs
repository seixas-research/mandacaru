use super::*;

pub(super) fn pack(c: &Crystal, rho: &[f64], q: &[C64], tau: Option<&[f64]>) -> Vec<C64> {
    let n = c.grid.index.points();
    let fields = c.field_channels() * n;
    let end = fields + c.channels;
    let mut x = vec![C64::default(); end + tau.map_or(0, |t| t.len())];
    if c.spinor {
        for (to, &from) in x[..fields].iter_mut().zip(rho) {
            *to = C64::new(from, 0.);
        }
    } else {
        for k in 0..n {
            x[k] = C64::new(
                if c.spins == 1 {
                    rho[k]
                } else {
                    rho[k] + rho[n + k]
                },
                0.,
            );
            if c.spins == 2 {
                x[n + k] = C64::new(rho[k] - rho[n + k], 0.);
            }
        }
    }
    x[fields..end].copy_from_slice(q);
    if let Some(tau) = tau {
        for (to, &from) in x[end..].iter_mut().zip(tau) {
            *to = C64::new(from, 0.);
        }
    }
    x
}
pub(super) fn unpack(
    c: &Crystal,
    x: &[C64],
    rho: &mut [f64],
    q: &mut [C64],
    tau: Option<&mut [f64]>,
) {
    let n = c.grid.index.points();
    let fields = c.field_channels() * n;
    if c.spinor {
        for (to, from) in rho.iter_mut().zip(&x[..fields]) {
            *to = from.re;
        }
    } else {
        for k in 0..n {
            if c.spins == 1 {
                rho[k] = x[k].re;
            } else {
                rho[k] = 0.5 * (x[k] + x[n + k]).re;
                rho[n + k] = 0.5 * (x[k] - x[n + k]).re;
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
pub(super) const MIXER_RESTART: f64 = 4.;

pub(super) struct Mixer {
    pub(super) history: Vec<(StoredMatrix, StoredMatrix)>,
    pub(super) gram: Vec<Vec<f64>>,
    pub(super) spec: Option<Buffer<C64>>,
    pub(super) spec32: Option<Buffer<num_complex::Complex32>>,
    /// `Some(factor)`: start the history again when the residual grows past `factor` times the
    /// smallest squared residual in it. `None` is the plain mixer.
    pub(super) restart: Option<f64>,
}
impl Mixer {
    pub(super) fn next(
        &mut self,
        c: &Crystal,
        fft: &mut super::GridFft,
        input: Vec<C64>,
        output: Vec<C64>,
        options: &Options,
        warmup: bool,
        unit_from: usize,
    ) -> Result<Vec<C64>> {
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
            let dv = c.grid.index.dv();
            let mut new_row = Vec::with_capacity(self.history.len() + 1);
            for (i, hist) in self.history.iter().enumerate() {
                let old_r = hist.1.matrix(&c.context)?;
                let dot: f64 = old_r
                    .iter()
                    .zip(residual.iter())
                    .enumerate()
                    .map(|(k, (a, b))| {
                        (a.conj() * b).re
                            * if (k < field_limit || k >= channel_limit) && k < unit_from {
                                dv
                            } else {
                                1.
                            }
                    })
                    .sum();
                self.gram[i].push(dot);
                new_row.push(dot);
            }
            let self_dot: f64 = residual
                .iter()
                .enumerate()
                .map(|(k, a)| {
                    a.norm_sqr()
                        * if (k < field_limit || k >= channel_limit) && k < unit_from {
                            dv
                        } else {
                            1.
                        }
                })
                .sum();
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
                    .fold(f64::INFINITY, f64::min);
                if self_dot > factor * smallest {
                    self.history.clear();
                    self.gram.clear();
                    new_row = vec![self_dot];
                }
            }
            self.gram.push(new_row);

            self.history.push((
                StoredMatrix::new(&c.context, Matrix::from_vec(input.len(), 1, input), archive)?,
                StoredMatrix::new(
                    &c.context,
                    Matrix::from_vec(residual.len(), 1, residual),
                    archive,
                )?,
            ));
            let h = self.history.len();
            let mut b = DMatrix::<f64>::zeros(h + 1, h + 1);
            for i in 0..h {
                for j in 0..h {
                    b[(i, j)] = self.gram[i][j];
                }
                b[(i, h)] = -1.;
                b[(h, i)] = -1.;
            }
            let mut rhs = DVector::zeros(h + 1);
            rhs[h] = -1.;
            let alpha = b
                .lu()
                .solve(&rhs)
                .filter(|a| a.iter().all(|v| v.is_finite() && v.abs() < 1e12));
            let mut x = vec![C64::default(); output.len()];
            let mut r = x.clone();
            for i in 0..h {
                let a = alpha
                    .as_ref()
                    .map_or(if i == h - 1 { 1. } else { 0. }, |a| a[i]);
                let input = self.history[i].0.matrix(&c.context)?;
                let residual = self.history[i].1.matrix(&c.context)?;
                for k in 0..x.len() {
                    x[k] += a * input[k];
                    r[k] += a * residual[k];
                }
            }
            (x, r)
        };
        let n = c.grid.index.points();
        match fft {
            super::GridFft::Float64(fft) => {
                let spec = match self.spec.as_mut() {
                    Some(b) if b.as_slice().len() == n => b,
                    _ => self.spec.insert(c.context.allocate::<C64>(n)?),
                };
                spec.as_mut_slice().copy_from_slice(&r[..n]);
                fft.transform(spec.as_mut_slice(), false)?;
                for k in 0..n {
                    spec.as_mut_slice()[k] *= c.kerker.as_slice()[k];
                }
                fft.transform(spec.as_mut_slice(), true)?;
                for (k, r) in r.iter_mut().enumerate().take(n) {
                    *r = C64::new(spec.as_slice()[k].re, 0.);
                }
            }
            super::GridFft::Float32(fft) => {
                let spec = match self.spec32.as_mut() {
                    Some(b) if b.as_slice().len() == n => b,
                    _ => self
                        .spec32
                        .insert(c.context.allocate::<num_complex::Complex32>(n)?),
                };
                for (dst, &src) in spec.as_mut_slice().iter_mut().zip(&r[..n]) {
                    *dst = num_complex::Complex32::new(src.re as f32, src.im as f32);
                }
                fft.transform(spec.as_mut_slice(), false)?;
                for k in 0..n {
                    spec.as_mut_slice()[k] *= c.kerker.as_slice()[k] as f32;
                }
                fft.transform(spec.as_mut_slice(), true)?;
                for (k, r) in r.iter_mut().enumerate().take(n) {
                    *r = C64::new(f64::from(spec.as_slice()[k].re), 0.);
                }
            }
        }
        let spin_beta = options.spin_mixing.unwrap_or(options.mixing);
        if c.spins == 2 && (spin_beta - options.mixing).abs() > 1e-12 {
            for (x_val, r_val) in x[..n].iter_mut().zip(&r[..n]) {
                *x_val += options.mixing * r_val;
            }
            for (x_val, r_val) in x[n..2 * n].iter_mut().zip(&r[n..2 * n]) {
                *x_val += spin_beta * r_val;
            }
            for (x_val, r_val) in x[2 * n..].iter_mut().zip(&r[2 * n..]) {
                *x_val += options.mixing * r_val;
            }
        } else {
            for (x_val, r_val) in x.iter_mut().zip(&r) {
                *x_val += options.mixing * r_val;
            }
        }
        if x.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(mandacaru_math::Error::Kernel(
                "nonfinite periodic density mixing".into(),
            ));
        }
        Ok(x)
    }
}
