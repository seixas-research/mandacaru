//! The float32 form of the complex local-field projection of [`super::projection`]: the samples,
//! the field, the products and their sums are all float32 (the products go through
//! [`multiply_in`], so a tile large enough runs on the device). The tiling and the order of the
//! sums are those of the float64 projector, so the numbers do not depend on the thread count. The
//! real projections and the Hermitian density of a tiled stack are generic over the precision
//! and live in [`super::projection`].
use super::gemm::{multiply_in, MatrixMut, MatrixRef};
use crate::{product, Buffer, Context, Error, Reservation, Result};
use num_complex::Complex32;

/// Points of a tile of every projection here.
const TILE_POINTS: usize = 2048;

fn finite_f32(values: &[f32], name: &str) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(Error::Invalid(format!(
            "{name} must contain only finite values"
        )))
    }
}

/// Local scalar-field projection into complex float32 Bloch orbitals, row-major
/// `(orbitals, points)`. Real products accumulate both components without a grid-sized pair
/// tensor.
pub struct ComplexProjectorF32<'a> {
    context: Context,
    samples: &'a [Complex32],
    orbitals: usize,
    points: usize,
    tile: usize,
    left: Buffer<f32>,
    right: Buffer<f32>,
    real: Buffer<f32>,
    imaginary: Buffer<f32>,
    matrix: Buffer<Complex32>,
    _packing: Reservation,
}
impl<'a> ComplexProjectorF32<'a> {
    pub fn new(
        ctx: &Context,
        samples: &'a [Complex32],
        orbitals: usize,
        points: usize,
    ) -> Result<Self> {
        if orbitals == 0
            || points == 0
            || samples.len() != product(&[orbitals, points])?
            || samples
                .iter()
                .any(|v| !v.re.is_finite() || !v.im.is_finite())
        {
            return Err(Error::Invalid(
                "complex orbital samples have inconsistent dimensions or values".into(),
            ));
        }
        let tile = points.min(TILE_POINTS);
        Ok(Self {
            context: ctx.clone(),
            samples,
            orbitals,
            points,
            tile,
            left: ctx.allocate(product(&[orbitals, tile])?)?,
            right: ctx.allocate(product(&[orbitals, tile])?)?,
            real: ctx.allocate(product(&[orbitals, orbitals])?)?,
            imaginary: ctx.allocate(product(&[orbitals, orbitals])?)?,
            matrix: ctx.allocate(product(&[orbitals, orbitals])?)?,
            _packing: ctx.reserve(product(&[orbitals, tile, 8])?)?,
        })
    }
    /// Column-major matrix `sum_k conj(phi[a,k]) field[k] phi[b,k]`.
    pub fn project(&mut self, field: &[f32]) -> Result<&[Complex32]> {
        if field.len() != self.points {
            return Err(Error::Invalid(
                "local field does not match the complex orbital grid".into(),
            ));
        }
        finite_f32(field, "local field")?;
        let m = self.orbitals;
        self.real.as_mut_slice().fill(0.);
        self.imaginary.as_mut_slice().fill(0.);
        for start in (0..self.points).step_by(self.tile) {
            let count = self.tile.min(self.points - start);
            for (left_imag, right_imag, imaginary, sign) in [
                (false, false, false, 1.),
                (true, true, false, 1.),
                (false, true, true, 1.),
                (true, false, true, -1.),
            ] {
                for a in 0..m {
                    let row =
                        &self.samples[a * self.points + start..a * self.points + start + count];
                    for k in 0..count {
                        let sample = row[k];
                        self.left.as_mut_slice()[k * m + a] =
                            if left_imag { sample.im } else { sample.re };
                        self.right.as_mut_slice()[a * self.tile + k] =
                            (if right_imag { sample.im } else { sample.re }) * field[start + k];
                    }
                }
                let target = if imaginary {
                    &mut self.imaginary
                } else {
                    &mut self.real
                };
                multiply_in(
                    &self.context,
                    false,
                    MatrixRef {
                        values: self.left.as_slice(),
                        rows: m,
                        columns: count,
                        leading: m,
                    },
                    MatrixRef {
                        values: self.right.as_slice(),
                        rows: count,
                        columns: m,
                        leading: self.tile,
                    },
                    MatrixMut {
                        values: target.as_mut_slice(),
                        rows: m,
                        columns: m,
                        leading: m,
                    },
                    sign,
                    1.,
                )?;
            }
        }
        for (i, value) in self.matrix.as_mut_slice().iter_mut().enumerate() {
            *value = Complex32::new(self.real.as_slice()[i], self.imaginary.as_slice()[i]);
        }
        Ok(self.matrix.as_slice())
    }
}
