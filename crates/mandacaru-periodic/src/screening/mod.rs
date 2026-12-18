//! Static independent-particle response and the symmetric RPA Dyson equation.
//! Transition densities include the caller's complete PAW augmentation. The response is held in
//! the scalar `R` of the calculation: the states, the transition densities, the polarizability
//! and its Dyson solution; the options of the caller (the Fermi level, the width, the cell) are
//! float64 numbers rounded once, and so are the Coulomb factors of the reciprocal vectors.
pub mod bloch;
pub mod interaction;
pub mod medium;
pub mod transitions;

use super::{invalid, spectrum::Smearing};
use mandacaru_math::{
    gemm, gemm::raised_tolerance, gemm::MatrixMut, gemm::MatrixRef, linalg::eigen, product,
    smearing::Erfc, Buffer, Context, Reservation, Result,
};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::mem::size_of;

/// Columns of the polarizability one product computes.
const COLUMN_BLOCK: usize = 24;

/// Two states whose energies differ by less than this (Hartree, `1e-9` at float64, never below
/// this many roundings of an energy at float32) are a degenerate pair, which takes the slope of
/// the smearing.
const DEGENERATE_UNITS: u32 = 1024;

pub struct Options {
    pub cell_volume: f64,
    pub kpoints: usize,
    pub fermi: f64,
    pub width: f64,
    pub degeneracy: f64,
    pub smearing: Smearing,
    pub constrained: bool,
}
/// Energy and fractional target-space weight of a single Kohn-Sham state.
#[derive(Clone, Copy)]
pub struct State<R: Erfc = f64> {
    pub energy: R,
    pub target: R,
}
pub struct Polarizability<R: Erfc = f64> {
    context: Context,
    options: Options,
    /// The options that enter a weight, rounded once into `R`.
    fermi: R,
    width: R,
    degeneracy: R,
    /// `kpoints * cell_volume`.
    norm: R,
    omega_imag: f64,
    vectors: usize,
    count: usize,
    densities: Buffer<Complex<R>>,
    weights: Buffer<R>,
    left: Buffer<R>,
    right: Buffer<R>,
    real: Buffer<R>,
    imaginary: Buffer<R>,
    _packing: Reservation,
}
pub struct ScreenedInteraction<R: Erfc = f64> {
    pub inverse_dielectric: DMatrix<Complex<R>>,
    pub correction: DMatrix<Complex<R>>,
    _memory: Reservation,
}
impl<R: Erfc> Polarizability<R> {
    pub fn new(ctx: &Context, vectors: usize, options: Options) -> Result<Self> {
        Self::new_at(ctx, vectors, options, 0.0)
    }

    pub fn new_at(
        ctx: &Context,
        vectors: usize,
        options: Options,
        omega_imag: f64,
    ) -> Result<Self> {
        if vectors == 0
            || options.kpoints == 0
            || !options.cell_volume.is_finite()
            || options.cell_volume <= 0.
            || !options.fermi.is_finite()
            || !options.width.is_finite()
            || options.width <= 0.
            || !options.degeneracy.is_finite()
            || options.degeneracy <= 0.
            || !omega_imag.is_finite()
        {
            return Err(invalid(
                "invalid response dimensions, frequency, or occupations",
            ));
        }
        let batch = 128;
        Ok(Self {
            context: ctx.clone(),
            fermi: R::constant(options.fermi),
            width: R::constant(options.width),
            degeneracy: R::constant(options.degeneracy),
            norm: R::constant(options.kpoints as f64 * options.cell_volume),
            omega_imag,
            options,
            vectors,
            count: 0,
            densities: ctx.allocate(product(&[batch, vectors])?)?,
            weights: ctx.allocate(batch)?,
            left: ctx.allocate(product(&[batch, vectors])?)?,
            right: ctx.allocate(product(&[batch, vectors])?)?,
            real: ctx.allocate(product(&[vectors, vectors])?)?,
            imaginary: ctx.allocate(product(&[vectors, vectors])?)?,
            _packing: ctx.reserve(product(&[batch, vectors, size_of::<Complex<R>>()])?)?,
        })
    }
    /// The static weight of the transition `first -> second` before the mesh and cell
    /// normalization: `degeneracy (f_1 - f_2) / (e_1 - e_2)` (the slope of the smearing for a
    /// degenerate pair, which includes the intraband response), times `1 - p_1 p_2` for
    /// constrained RPA. Zero (or below `1e-12`) means the transition does not screen and its
    /// density need not be computed.
    pub fn transition_weight(&self, first: State<R>, second: State<R>) -> Result<R> {
        let slack = R::constant(1e-10);
        for state in [first, second] {
            if !state.energy.is_finite_value()
                || !state.target.is_finite_value()
                || state.target < -slack
                || state.target > R::ONE + slack
            {
                return Err(invalid(
                    "invalid static response energy or target-space weight",
                ));
            }
        }
        let options = &self.options;
        let delta = first.energy - second.energy;
        let half = R::constant(0.5);
        let mut weight = if self.omega_imag != 0.0 {
            let f1 = options
                .smearing
                .occupation((first.energy - self.fermi) / self.width);
            let f2 = options
                .smearing
                .occupation((second.energy - self.fermi) / self.width);
            let w2 = R::constant(self.omega_imag * self.omega_imag);
            self.degeneracy * (f1 - f2) * delta / (delta * delta + w2)
        } else if delta.mag() < raised_tolerance::<R>(1e-9, DEGENERATE_UNITS) {
            self.degeneracy
                * options
                    .smearing
                    .slope((half * first.energy + half * second.energy - self.fermi) / self.width)
                / self.width
        } else {
            self.degeneracy
                * (options
                    .smearing
                    .occupation((first.energy - self.fermi) / self.width)
                    - options
                        .smearing
                        .occupation((second.energy - self.fermi) / self.width))
                / delta
        };
        if options.constrained {
            let clamped = |p: R| {
                if p < R::ZERO {
                    R::ZERO
                } else if p > R::ONE {
                    R::ONE
                } else {
                    p
                }
            };
            weight *= R::ONE - clamped(first.target) * clamped(second.target);
        }
        if !weight.is_finite_value() {
            return Err(invalid("nonfinite static response transition weight"));
        }
        Ok(weight)
    }
    /// Both directions of the band-pair sum must be supplied. Degenerate
    /// transitions take the analytic smearing derivative, including intraband
    /// response; constrained RPA removes the product of target weights.
    pub fn add(&mut self, first: State<R>, second: State<R>, density: &[Complex<R>]) -> Result<()> {
        let weight = self.transition_weight(first, second)?;
        if density.len() != self.vectors
            || density
                .iter()
                .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
        {
            return Err(invalid(
                "transition density must match the response reciprocal space",
            ));
        }
        if weight.mag() <= R::constant(1e-12) {
            return Ok(());
        }
        let start = self.count * self.vectors;
        self.densities.as_mut_slice()[start..start + self.vectors].copy_from_slice(density);
        self.weights.as_mut_slice()[self.count] = weight / self.norm;
        self.count += 1;
        if self.count == self.weights.as_slice().len() {
            self.flush()?;
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        if self.count == 0 {
            return Ok(());
        }
        let n = self.vectors;
        let batch = self.weights.as_slice().len();
        for (left_imag, right_imag, imaginary, sign) in [
            (false, false, false, R::ONE),
            (true, true, false, R::ONE),
            (true, false, true, R::ONE),
            (false, true, true, -R::ONE),
        ] {
            for t in 0..self.count {
                for g in 0..n {
                    let rho = self.densities.as_slice()[t * n + g];
                    self.left.as_mut_slice()[t * n + g] = if left_imag { rho.im } else { rho.re };
                    self.right.as_mut_slice()[g * batch + t] =
                        self.weights.as_slice()[t] * if right_imag { rho.im } else { rho.re };
                }
            }
            let target = if imaginary {
                &mut self.imaginary
            } else {
                &mut self.real
            };
            // The result splits into fixed blocks of columns, whatever the thread count: each
            // block is one product on one worker, so the bits do not depend on how many workers
            // share them.
            let (left, right, count) = (self.left.as_slice(), self.right.as_slice(), self.count);
            let block = |first: usize, out: &mut [R]| -> Result<()> {
                let columns = out.len() / n;
                gemm::multiply(
                    MatrixRef {
                        values: left,
                        rows: n,
                        columns: count,
                        leading: n,
                    },
                    MatrixRef {
                        values: &right[first * batch..],
                        rows: count,
                        columns,
                        leading: batch,
                    },
                    MatrixMut {
                        values: out,
                        rows: n,
                        columns,
                        leading: n,
                    },
                    sign,
                    R::ONE,
                )
            };
            let width = COLUMN_BLOCK * n;
            match self.context.pool() {
                Some(pool) if n > COLUMN_BLOCK => pool.install(|| {
                    target
                        .as_mut_slice()
                        .par_chunks_mut(width)
                        .enumerate()
                        .try_for_each(|(k, out)| block(k * COLUMN_BLOCK, out))
                })?,
                _ => {
                    for (k, out) in target.as_mut_slice().chunks_mut(width).enumerate() {
                        block(k * COLUMN_BLOCK, out)?;
                    }
                }
            }
        }
        self.count = 0;
        Ok(())
    }
    pub fn finish(mut self) -> Result<(DMatrix<Complex<R>>, Reservation)> {
        self.flush()?;
        let memory = self.context.reserve(product(&[
            self.vectors,
            self.vectors,
            size_of::<Complex<R>>(),
        ])?)?;
        let values = DMatrix::from_fn(self.vectors, self.vectors, |i, j| {
            Complex::new(
                self.real.as_slice()[i + j * self.vectors],
                self.imaginary.as_slice()[i + j * self.vectors],
            )
        });
        Ok((values, memory))
    }
}

/// The G=0 periodic Coulomb component is excluded here. A truncated fragment
/// interaction's head is determined separately from small nonzero q states.
pub fn dyson<R: Erfc>(
    ctx: &Context,
    chi: &DMatrix<Complex<R>>,
    wavevectors: &[[R; 3]],
) -> Result<ScreenedInteraction<R>> {
    let coulomb: Vec<R> = wavevectors
        .iter()
        .map(|v| {
            let q2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if q2 < R::constant(1e-14) {
                R::ZERO
            } else {
                (R::constant(4.) * R::constant(PI) / q2).root()
            }
        })
        .collect();
    dyson_with_kernel(ctx, chi, wavevectors, &coulomb)
}

/// Dyson solve with caller-supplied square-root Coulomb kernel `v^{1/2}(q + G)` (supporting
/// 2D/0D Coulomb truncation).
pub fn dyson_with_kernel<R: Erfc>(
    ctx: &Context,
    chi: &DMatrix<Complex<R>>,
    wavevectors: &[[R; 3]],
    coulomb: &[R],
) -> Result<ScreenedInteraction<R>> {
    let n = wavevectors.len();
    let larger = |a: R, b: R| if a > b { a } else { b };
    let deviation: R = if chi.shape() == (n, n) {
        (chi - chi.adjoint()).norm()
    } else {
        R::ZERO
    };
    if n == 0
        || chi.shape() != (n, n)
        || coulomb.len() != n
        || wavevectors.iter().flatten().any(|v| !v.is_finite())
        || chi
            .iter()
            .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
        || deviation > raised_tolerance::<R>(1e-9, 64) * larger(chi.norm(), R::ONE)
    {
        return Err(invalid(
            "static response must be finite and Hermitian on its reciprocal vectors",
        ));
    }
    let _stage = ctx.stage("screened Dyson solve");
    let complex = size_of::<Complex<R>>();
    let memory = ctx.reserve(product(&[n, n, complex, 2])?)?;
    let _work = ctx.reserve(product(&[n, n, complex, 10])?)?;
    ctx.run(|| {
        let identity =
            |i: usize, j: usize| Complex::new(if i == j { R::ONE } else { R::ZERO }, R::ZERO);
        let dielectric = DMatrix::from_fn(n, n, |i, j| {
            identity(i, j) - chi[(i, j)] * coulomb[i] * coulomb[j]
        });
        let (e, u) = eigen(dielectric)?;
        if e[0] <= raised_tolerance::<R>(1e-12, 64) {
            return Err(invalid(
                "static dielectric response is singular or unstable",
            ));
        }
        let inverse =
            &u * DMatrix::from_diagonal(&DVector::from_iterator(
                n,
                e.iter().map(|v| Complex::new(R::ONE / *v, R::ZERO)),
            )) * u.adjoint();
        let correction = DMatrix::from_fn(n, n, |i, j| {
            (inverse[(i, j)] - identity(i, j)) * coulomb[i] * coulomb[j]
        });
        Ok(ScreenedInteraction {
            inverse_dielectric: inverse,
            correction,
            _memory: memory,
        })
    })
}
