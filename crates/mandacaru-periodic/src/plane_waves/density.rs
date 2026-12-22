//! The density of the occupied plane-wave states: the pseudo density on the grid
//! `rho(r) = sum_k w_k sum_n f_n |psi_nk(r)|^2` and the occupation matrix of the projectors
//! `rho_ij = sum_k w_k sum_n f_n <p_i|psi_nk><psi_nk|p_j>`, which the compensation moments
//! `q_a = sum_ij rho_ij B_a[j, i]` are read from (the orbital crystal's own formulas,
//! `solver::density`).
//!
//! `psi(r_j) = N u_j / sqrt(Omega)` with `u` the backward transform of the box of coefficients (it
//! carries `1 / N`), so `|psi|^2 = N^2 |u|^2 / Omega` and the density integrates to `sum f |c|^2`.

use mandacaru_math::{fft::Fft3, wave_sphere::WaveSphere, Buffer, Context, Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The running sums of a density over k-points.
pub struct Accumulator<R: Real> {
    /// The density on the grid (electrons per Bohr^3).
    pub rho: Vec<R>,
    /// `rho_ij` (`p x p`).
    pub projected: DMatrix<Complex<R>>,
    /// The same sum formed from the dual projections ([`States::dual`]), when a float32 run in a
    /// raw projector basis forms its sphere density in the dual layout.
    pub dual_projected: Option<DMatrix<Complex<R>>>,
    /// `sum w f <psi| T |psi>` (Hartree).
    pub kinetic: R,
    /// The kinetic-energy density `tau(r) = 1/2 sum_k w_k sum_n f_n |grad psi_nk(r)|^2` (a meta-GGA
    /// asks for it, [`Accumulator::with_tau`]); with the degeneracy in `f`, it is the density's
    /// partner: a total for one spin channel pair, a channel's for a spin-resolved run.
    pub tau: Option<Vec<R>>,
    boxes: Buffer<Complex<R>>,
}

/// One k-point's states and what the sums need of them.
pub struct States<'a, R: Real> {
    pub sphere: &'a WaveSphere,
    pub kinetic: &'a [R],
    pub projections: &'a DMatrix<Complex<R>>,
    /// The dual projections of the point, for [`Accumulator::dual_projected`].
    pub dual: Option<&'a DMatrix<Complex<R>>>,
    /// The `n_G x bands` coefficients.
    pub vectors: &'a DMatrix<Complex<R>>,
    /// `k + G` of the vectors (three numbers each), needed for `tau`.
    pub momenta: Option<&'a [R]>,
    /// The occupation of every band, degeneracy included.
    pub occupations: &'a [R],
    /// The weight of the k-point.
    pub weight: R,
}

/// How many bands one pass transforms together.
const CHUNK: usize = 4;

impl<R: Real> Accumulator<R> {
    /// An empty sum on the grid of `points` nodes with `p` projectors and boxes of `box_len`.
    pub fn new(ctx: &Context, points: usize, p: usize, box_len: usize) -> Result<Self> {
        Ok(Self {
            rho: vec![R::ZERO; points],
            projected: DMatrix::from_element(p, p, Complex::new(R::ZERO, R::ZERO)),
            dual_projected: None,
            kinetic: R::ZERO,
            tau: None,
            boxes: ctx.allocate::<Complex<R>>(CHUNK * box_len)?,
        })
    }

    /// The same sum, also forming the occupation matrix of the dual projections.
    pub fn with_dual(mut self) -> Self {
        let p = self.projected.nrows();
        self.dual_projected = Some(DMatrix::from_element(p, p, Complex::new(R::ZERO, R::ZERO)));
        self
    }

    /// The same sum, also forming the kinetic-energy density.
    pub fn with_tau(mut self) -> Self {
        self.tau = Some(vec![R::ZERO; self.rho.len()]);
        self
    }

    /// The numbers of the sums, as the scalar travels between ranks: the density, the kinetic-energy
    /// density if any, the occupation matrix as (real, imaginary) pairs and the kinetic energy.
    pub fn wire_len(&self) -> usize {
        self.rho.len() * (1 + usize::from(self.tau.is_some()))
            + 2 * self.projected.len()
            + self.dual_projected.as_ref().map_or(0, |d| 2 * d.len())
            + 1
    }

    /// The sums written into `out` (`wire_len()` numbers), in the order [`Accumulator::unpack`]
    /// reads them. A copy, no arithmetic.
    pub fn pack(&self, out: &mut [R]) {
        let n = self.rho.len();
        out[..n].copy_from_slice(&self.rho);
        let mut at = n;
        if let Some(tau) = &self.tau {
            out[at..at + n].copy_from_slice(tau);
            at += n;
        }
        for z in self
            .projected
            .iter()
            .chain(self.dual_projected.iter().flatten())
        {
            out[at] = z.re;
            out[at + 1] = z.im;
            at += 2;
        }
        out[at] = self.kinetic;
    }

    /// The sums read back from `from` (as written by [`Accumulator::pack`]), so that the next
    /// k-points are added to them in the order of the serial loop.
    pub fn unpack(&mut self, from: &[R]) {
        let n = self.rho.len();
        self.rho.copy_from_slice(&from[..n]);
        let mut at = n;
        if let Some(tau) = &mut self.tau {
            tau.copy_from_slice(&from[at..at + n]);
            at += n;
        }
        for z in self
            .projected
            .iter_mut()
            .chain(self.dual_projected.iter_mut().flatten())
        {
            *z = Complex::new(from[at], from[at + 1]);
            at += 2;
        }
        self.kinetic = from[at];
    }

    /// Add the states of one k-point; `volume` is the cell's volume (Bohr^3).
    pub fn add(&mut self, fft: &mut Fft3<R>, states: &States<'_, R>, volume: R) -> Result<()> {
        let (n, bands) = states.vectors.shape();
        let box_len = states.sphere.box_len();
        let scale = R::constant(box_len as f64);
        let factor = scale * scale / volume;
        let mut start = 0;
        while start < bands {
            let count = CHUNK.min(bands - start);
            let source = &states.vectors.as_slice()[start * n..(start + count) * n];
            let boxes = &mut self.boxes.as_mut_slice()[..count * box_len];
            states.sphere.scatter(count, source, boxes)?;
            for (band, one) in boxes.chunks_exact_mut(box_len).enumerate() {
                let f = states.occupations[start + band];
                if f == R::ZERO {
                    continue;
                }
                fft.transform_sphere(one, true, states.sphere.support())?;
                let w = states.weight * f * factor;
                for (rho, u) in self.rho.iter_mut().zip(one.iter()) {
                    *rho += w * u.norm_sqr();
                }
            }
            if let (Some(tau), Some(momenta)) = (&mut self.tau, states.momenta) {
                let half = R::constant(0.5);
                let mut source = vec![Complex::new(R::ZERO, R::ZERO); count * n];
                for axis in 0..3 {
                    for (band, column) in source.chunks_exact_mut(n).enumerate() {
                        let c =
                            &states.vectors.as_slice()[(start + band) * n..(start + band + 1) * n];
                        for ((to, from), q) in column.iter_mut().zip(c).zip(momenta.chunks_exact(3))
                        {
                            // i (k + G)_axis c
                            *to = Complex::new(-q[axis] * from.im, q[axis] * from.re);
                        }
                    }
                    let boxes = &mut self.boxes.as_mut_slice()[..count * box_len];
                    states.sphere.scatter(count, &source, boxes)?;
                    for (band, one) in boxes.chunks_exact_mut(box_len).enumerate() {
                        fft.transform(one, true)?;
                        let f = states.occupations[start + band];
                        if f == R::ZERO {
                            continue;
                        }
                        let w = half * states.weight * f * factor;
                        for (t, u) in tau.iter_mut().zip(one.iter()) {
                            *t += w * u.norm_sqr();
                        }
                    }
                }
            }
            start += count;
        }
        // The kinetic energy and the occupation matrix of the projectors.
        for (band, column) in states.vectors.column_iter().enumerate() {
            let f = states.occupations[band];
            let t: R = column
                .iter()
                .zip(states.kinetic)
                .map(|(c, &t)| c.norm_sqr() * t)
                .fold(R::ZERO, |a, b| a + b);
            self.kinetic += states.weight * f * t;
        }
        let a = states.projections.adjoint() * states.vectors;
        let weighted = DMatrix::from_fn(a.nrows(), a.ncols(), |i, band| {
            a[(i, band)].scale(states.weight * states.occupations[band])
        });
        self.projected += weighted * a.adjoint();
        if let (Some(sum), Some(dual)) = (&mut self.dual_projected, states.dual) {
            let a = dual.adjoint() * states.vectors;
            let weighted = DMatrix::from_fn(a.nrows(), a.ncols(), |i, band| {
                a[(i, band)].scale(states.weight * states.occupations[band])
            });
            *sum += weighted * a.adjoint();
        }
        Ok(())
    }

    /// The compensation moments of the occupation matrix: `q_a = sum_b qsym[a, b] sum_ij
    /// rho_ij B_b[j, i]`, `blocks` laid out `(channel, i, j)` row-major as the crystal holds them.
    pub fn moments(
        &self,
        blocks: &[Complex<R>],
        qsym: &[Complex<R>],
        channels: usize,
    ) -> Vec<Complex<R>> {
        moments(&self.projected, blocks, qsym, channels)
    }
}

/// The compensation moments of the occupation matrix `projected` (see [`Accumulator::moments`]).
pub(super) fn moments<R: Real>(
    projected: &DMatrix<Complex<R>>,
    blocks: &[Complex<R>],
    qsym: &[Complex<R>],
    channels: usize,
) -> Vec<Complex<R>> {
    let p = projected.nrows();
    let raw: Vec<Complex<R>> = (0..channels)
        .map(|a| {
            let mut sum = Complex::new(R::ZERO, R::ZERO);
            for i in 0..p {
                for j in 0..p {
                    sum += projected[(i, j)] * blocks[(a * p + j) * p + i];
                }
            }
            sum
        })
        .collect();
    (0..channels)
        .map(|a| {
            let mut sum = Complex::new(R::ZERO, R::ZERO);
            for b in 0..channels {
                sum += qsym[a * channels + b] * raw[b];
            }
            sum
        })
        .collect()
}
