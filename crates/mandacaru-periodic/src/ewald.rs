//! Jellium-convention Ewald sums with analytic forces and strain derivatives.
//!
//! The cell, the positions, the lattice vectors and the choice of the two cutoffs are geometry,
//! formed from the float64 numbers of the request and rounded once into the scalar; the error
//! functions, exponentials, phases, products and sums are the scalar's.
use super::invalid;
use mandacaru_math::{finite, product, smearing::Erfc, Buffer, Context, Reservation, Result};
use nalgebra::{Complex, ComplexField, Matrix3, Vector3};
use std::f64::consts::PI;
struct Vectors {
    values: Vec<Vector3<f64>>,
    _memory: Reservation,
}
fn vectors(ctx: &Context, a: &Matrix3<f64>, cutoff: f64) -> Result<Vectors> {
    let b = a
        .try_inverse()
        .ok_or_else(|| invalid("singular Ewald lattice"))?
        .transpose();
    let mut limits = [0i32; 3];
    for (i, limit) in limits.iter_mut().enumerate() {
        let count = (cutoff * b.column(i).norm()).ceil() + 1.;
        if count > i32::MAX as f64 / 2. {
            return Err(mandacaru_math::Error::Overflow);
        }
        *limit = count as i32;
    }
    let n = product(&limits.map(|n| 2 * n as usize + 1))?;
    let memory = ctx.reserve(product(&[n, 24])?)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|_| mandacaru_math::Error::Allocation)?;
    for i in -limits[0]..=limits[0] {
        for j in -limits[1]..=limits[1] {
            for k in -limits[2]..=limits[2] {
                values.push(a * Vector3::new(i as f64, j as f64, k as f64));
            }
        }
    }
    Ok(Vectors {
        values,
        _memory: memory,
    })
}
/// `q e^{i angle}`, the phase taken in the scalar.
fn polar<R: Erfc>(q: R, angle: R) -> Complex<R> {
    Complex::new(q * ComplexField::cos(angle), q * ComplexField::sin(angle))
}
/// The Ewald system of point charges in the float64 arithmetic of [`EwaldIn`].
pub type Ewald = EwaldIn<f64>;
/// The Ewald system of point charges, summed in the scalar `R`.
pub struct EwaldIn<R> {
    positions: Vec<Vector3<f64>>,
    charges: Vec<R>,
    eta: f64,
    volume: f64,
    real: Vectors,
    reciprocal: Vectors,
    rcut: f64,
    gcut: f64,
    a: Matrix3<f64>,
    _memory: Reservation,
}
pub struct EwaldResult<R = f64> {
    pub energy: R,
    pub forces: Buffer<R>,
    pub stress: [R; 9],
}
impl<R: Erfc> EwaldIn<R> {
    pub fn new(
        ctx: &Context,
        positions: &[[f64; 3]],
        charges: &[f64],
        cell: [f64; 9],
        accuracy: f64,
        eta: Option<f64>,
    ) -> Result<Self> {
        finite(&cell, "Ewald cell")?;
        finite(charges, "Ewald charges")?;
        for r in positions {
            finite(r, "Ewald positions")?;
        }
        if positions.len() != charges.len()
            || !accuracy.is_finite()
            || accuracy <= 0.
            || accuracy >= 1.
        {
            return Err(invalid("invalid Ewald dimensions or accuracy"));
        }
        let a = Matrix3::from_row_slice(&cell).transpose();
        let volume = a.determinant().abs();
        let inverse = a
            .try_inverse()
            .ok_or_else(|| invalid("Ewald cell must be nonsingular"))?;
        if !volume.is_finite() || volume <= 0. {
            return Err(invalid("invalid Ewald cell volume"));
        }
        let eta = eta
            .unwrap_or(PI.sqrt() * (charges.len().max(1) as f64 / (volume * volume)).powf(1. / 6.));
        if !eta.is_finite() || eta <= 0. {
            return Err(invalid("Ewald eta must be finite and positive"));
        }
        let scale = charges
            .iter()
            .map(|q| q * q)
            .fold(0f64, f64::max)
            .max(f64::MIN_POSITIVE);
        let tolerance = accuracy
            / if scale < f64::MIN_POSITIVE * 2. {
                1.
            } else {
                scale
            };
        // The tail of each sum in the scalar: a term the scalar cannot hold has vanished.
        let narrow = R::constant(eta);
        let mut rcut = 1. / eta;
        let mut gcut = 2. * eta;
        for _ in 0..200 {
            if (narrow * R::constant(rcut)).erfc().report() / rcut < tolerance {
                break;
            }
            rcut *= 1.25;
        }
        for _ in 0..200 {
            let g = R::constant(gcut);
            let gauss = ComplexField::exp(-g * g / (R::constant(4.) * narrow * narrow));
            if gauss.report() / (gcut * gcut) < tolerance * volume {
                break;
            }
            gcut *= 1.25;
        }
        let memory = ctx.reserve(product(&[positions.len(), 32])?)?;
        let positions = positions
            .iter()
            .map(|r| {
                let f = inverse * Vector3::from(*r);
                a * f.map(|v| v - v.floor())
            })
            .collect();
        Ok(Self {
            positions,
            charges: charges.iter().map(|&q| R::constant(q)).collect(),
            eta,
            volume,
            real: vectors(ctx, &a, rcut)?,
            reciprocal: vectors(ctx, &(inverse.transpose() * (2. * PI)), gcut)?,
            rcut,
            gcut,
            a,
            _memory: memory,
        })
    }
    pub fn evaluate(&self, ctx: &Context) -> Result<EwaldResult<R>> {
        let [half, two, four] = [0.5, 2., 4.].map(R::constant);
        let (pi, root_pi) = (R::constant(PI), R::constant(PI.sqrt()));
        let mut energy = R::ZERO;
        let mut forces = ctx.allocate::<R>(3 * self.charges.len())?;
        let mut stress = [[R::ZERO; 3]; 3];
        let eta = R::constant(self.eta);
        let volume = R::constant(self.volume);
        for (i, (ri, &qi)) in self.positions.iter().zip(&self.charges).enumerate() {
            for (j, (rj, &qj)) in self.positions.iter().zip(&self.charges).enumerate() {
                for shift in &self.real.values {
                    let delta = ri - rj + shift;
                    let distance = delta.norm();
                    if distance <= 1e-12 {
                        if i != j {
                            return Err(invalid(
                                "Ewald charges must not coincide modulo the lattice",
                            ));
                        }
                        continue;
                    }
                    if distance >= self.rcut {
                        continue;
                    }
                    let r = R::constant(distance);
                    let delta: [R; 3] = std::array::from_fn(|axis| R::constant(delta[axis]));
                    let erfc = (eta * r).erfc();
                    energy += half * qi * qj * erfc / r;
                    let weight = qi
                        * qj
                        * (erfc / ComplexField::powi(r, 3)
                            + two * eta / root_pi
                                * ComplexField::exp(-ComplexField::powi(eta * r, 2))
                                / (r * r));
                    for axis in 0..3 {
                        forces.as_mut_slice()[3 * i + axis] += weight * delta[axis];
                    }
                    let scaled = half * weight;
                    for (a, row) in stress.iter_mut().enumerate() {
                        for (b, value) in row.iter_mut().enumerate() {
                            *value -= delta[a] * delta[b] * scaled;
                        }
                    }
                }
            }
        }
        for g in &self.reciprocal.values {
            let norm = g.norm_squared();
            if norm <= 1e-12 || norm >= self.gcut * self.gcut {
                continue;
            }
            let g2 = R::constant(norm);
            let structure = self
                .positions
                .iter()
                .zip(&self.charges)
                .map(|(r, &q)| polar(q, R::constant(g.dot(r))))
                .fold(Complex::new(R::ZERO, R::ZERO), |a, b| a + b);
            let weight = ComplexField::exp(-g2 / (four * eta * eta)) / g2;
            let term = two * pi / volume * weight * structure.norm_sqr();
            energy += term;
            let factor = two * (R::ONE / g2 + R::ONE / (four * eta * eta));
            let g_narrow: [R; 3] = std::array::from_fn(|axis| R::constant(g[axis]));
            for (a, row) in stress.iter_mut().enumerate() {
                for (b, value) in row.iter_mut().enumerate() {
                    let identity = if a == b { R::ONE } else { R::ZERO };
                    *value += (g_narrow[a] * g_narrow[b] * factor - identity) * term;
                }
            }
            for (i, (r, &q)) in self.positions.iter().zip(&self.charges).enumerate() {
                let f = four * pi / volume
                    * q
                    * weight
                    * (polar(R::ONE, R::constant(g.dot(r))) * structure.conj()).im;
                for axis in 0..3 {
                    forces.as_mut_slice()[3 * i + axis] += f * g_narrow[axis];
                }
            }
        }
        // A float sum starts from negative zero.
        let total = self.charges.iter().fold(-R::ZERO, |a, &q| a + q);
        let squares = self.charges.iter().fold(-R::ZERO, |a, &q| a + q * q);
        let background = pi / (two * eta * eta * volume) * ComplexField::powi(total, 2);
        energy -= eta / root_pi * squares + background;
        let values: [R; 9] = std::array::from_fn(|i| {
            let identity = if i / 3 == i % 3 { R::ONE } else { R::ZERO };
            (stress[i / 3][i % 3] + identity * background) / volume
        });
        finite(&[energy], "Ewald energy")?;
        finite(forces.as_slice(), "Ewald forces")?;
        finite(&values, "Ewald stress")?;
        Ok(EwaldResult {
            energy,
            forces,
            stress: values,
        })
    }
    pub fn potential(
        &self,
        ctx: &Context,
        points: &[[f64; 3]],
        softening: f64,
    ) -> Result<Buffer<R>> {
        if !softening.is_finite() || softening < 0. {
            return Err(invalid("invalid Ewald softening"));
        }
        let four = R::constant(4.);
        let pi = R::constant(PI);
        let eta = R::constant(self.eta);
        let volume = R::constant(self.volume);
        let mut out = ctx.allocate::<R>(points.len())?;
        let inverse = self
            .a
            .try_inverse()
            .ok_or_else(|| invalid("singular Ewald cell"))?;
        // A float sum starts from negative zero.
        let total = self.charges.iter().fold(-R::ZERO, |a, &q| a + q);
        for (i, point) in points.iter().enumerate() {
            finite(point, "Ewald points")?;
            let f = inverse * Vector3::from(*point);
            let point = self.a * f.map(|v| v - v.floor());
            let mut value = R::ZERO;
            for (r, &q) in self.positions.iter().zip(&self.charges) {
                for shift in &self.real.values {
                    let distance = (point - r - shift).norm();
                    if distance < self.rcut {
                        let distance = distance.max(softening);
                        if distance <= 1e-12 {
                            return Err(invalid(
                                "Ewald potential diverges at a charge; supply positive softening",
                            ));
                        }
                        let distance = R::constant(distance);
                        value += q * (eta * distance).erfc() / distance;
                    }
                }
            }
            for g in &self.reciprocal.values {
                let norm = g.norm_squared();
                if norm <= 1e-12 || norm >= self.gcut * self.gcut {
                    continue;
                }
                let g2 = R::constant(norm);
                let structure = self
                    .positions
                    .iter()
                    .zip(&self.charges)
                    .map(|(r, &q)| polar(q, R::constant(-g.dot(r))))
                    .fold(Complex::new(R::ZERO, R::ZERO), |a, b| a + b);
                value += four * pi / volume * ComplexField::exp(-g2 / (four * eta * eta)) / g2
                    * (polar(R::ONE, R::constant(g.dot(&point))) * structure).re;
            }
            out.as_mut_slice()[i] = value - pi * total / (eta * eta * volume);
        }
        finite(out.as_slice(), "Ewald potential")?;
        Ok(out)
    }
}
