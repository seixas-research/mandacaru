//! The kinetic energy density and the electron localization function of a mean-field state.
//!
//! The density matrix of each spin channel is diagonalized, `D = sum_i w_i v_i v_i^+`, so the
//! channel is a sum of weighted orbitals `psi_i = sum_a c_ia chi_a` over the raw atomic basis and
//! the three fields come from the same sum:
//!
//! ```text
//! n(r)   = sum_i w_i |psi_i|^2
//! grad n = 2 sum_i w_i Re(psi_i^* grad psi_i)
//! tau(r) = 1/2 sum_i w_i |grad psi_i|^2
//! ```
//!
//! The gradients are the analytic gradients of the basis functions at the point, not differences
//! of a sampled grid, so the field may be sampled on any isolated grid. Each term of `tau` is
//! non-negative, which makes the von Weizsaecker bound `tau >= |grad n|^2 / (8 n)` hold for every
//! channel to round-off.
//!
//! `tau` is in Hartree per cubic Bohr. The ELF is Becke and Edgecombe's, in Savin's form: with the
//! spin channels `s`,
//!
//! ```text
//! D_s   = tau_s - |grad n_s|^2 / (8 n_s)          (clamped at zero, a round-off of the bound)
//! D_h,s = 3/10 (6 pi^2)^(2/3) n_s^(5/3)           (the uniform gas of density n_s)
//! ELF   = 1 / (1 + (sum_s D_s / sum_s D_h,s)^2)
//! ```
//!
//! The constant of `D_h,s` is for the `1/2` of `tau_s` above; a closed shell sums two equal
//! channels, which is the closed-shell `3/10 (3 pi^2)^(2/3) n^(5/3)` of the total density, so a
//! restricted and an unrestricted run of one closed-shell state give the same ELF. Where the total
//! density is below [`DENSITY_CUTOFF`] the ratio is not defined and the ELF is set to zero; a
//! channel holding less than [`CHANNEL_CUTOFF`] contributes nothing to either sum.
//!
//! For a PAW calculation the density the field route shows is the smooth valence density with no
//! one-center part, so `tau` is the kinetic energy density of the same smooth orbitals: the two
//! are one convention, and the ELF combines them without mixing.
use super::Field;
use crate::real::MolecularReal;
use crate::{invalid, MeanField, MolecularIntegrals};
use mandacaru_basis::RadialMemo;
use mandacaru_math::{
    linalg::eigen, product, raised_tolerance, Buffer, Error, Result, SpatialGrid,
};
use mandacaru_models::spin::SpinRep;
use nalgebra::{ComplexField, DMatrix};
use num_complex::Complex;

/// The multiples of the rounding unit of the scalar that the occupation tolerances are never
/// under (float64: the values as entered, whose unit is zero).
const TOLERANCE_UNITS: u32 = 64;

/// The two quantities of this module, in the names of `volumetric_field`.
pub const QUANTITIES: [&str; 2] = ["kinetic_energy_density", "elf"];
/// Total electron density (per cubic Bohr) below which the ELF is set to zero.
pub const DENSITY_CUTOFF: f64 = 1e-8;
/// Spin-channel density below which the channel adds nothing to the ELF sums.
pub const CHANNEL_CUTOFF: f64 = 1e-14;
/// Occupation of a natural orbital of a channel below which it is not summed.
const OCCUPATION_FLOOR: f64 = 1e-12;
/// A negative eigenvalue of a density matrix beyond this is not round-off.
const NEGATIVE_TOLERANCE: f64 = 1e-8;
/// Grid points of one task, and tasks of one wave.
const CHUNK: usize = 1024;
const WAVE: usize = 64;

/// Whether `quantity` is one of [`QUANTITIES`].
pub fn is_kinetic(quantity: &str) -> bool {
    QUANTITIES.contains(&quantity)
}

/// The weighted orbitals of one spin channel over the raw atomic basis.
struct Channel<R: MolecularReal> {
    /// Spin channels this one stands for: two for a restricted state, one otherwise.
    multiplicity: R,
    weights: Vec<R>,
    /// `weights.len() x m`, row per orbital; reserved from the `Context` like every array of the
    /// basis dimension.
    real: Buffer<R>,
    imaginary: Buffer<R>,
}

/// What a channel holds at one point.
#[derive(Clone, Copy)]
struct Local<R: MolecularReal> {
    density: R,
    gradient: [R; 3],
    tau: R,
}

/// Spin channels one stored density stands for: two for a restricted state, one otherwise.
fn spin_multiplicity<R: MolecularReal>(reference: &MeanField<R>) -> R {
    if reference.densities.len() == 1 {
        R::constant(2.)
    } else {
        R::ONE
    }
}

fn channel<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    density: &DMatrix<Complex<R>>,
    multiplicity: R,
) -> Result<Channel<R>> {
    let m = integrals.m();
    if density.shape() != (m, m) {
        return Err(invalid("the density matrix does not match the basis"));
    }
    let hermitian = (density + density.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
    let (values, vectors) = eigen(hermitian)?;
    let negative = raised_tolerance::<R>(NEGATIVE_TOLERANCE, TOLERANCE_UNITS);
    if values.iter().any(|&w| w < -negative) {
        return Err(invalid(
            "the density matrix is not positive semidefinite, so it has no kinetic energy density",
        ));
    }
    let floor = raised_tolerance::<R>(OCCUPATION_FLOOR, TOLERANCE_UNITS);
    let kept: Vec<usize> = (0..m).filter(|&i| values[i] > floor).collect();
    let mut real = integrals.context.allocate::<R>(kept.len() * m)?;
    let mut imaginary = integrals.context.allocate::<R>(kept.len() * m)?;
    for (row, &i) in kept.iter().enumerate() {
        for a in 0..m {
            let mut sum = Complex::<R>::default();
            for p in 0..m {
                sum += vectors[(p, i)] * integrals.lowdin[(a, p)];
            }
            real.as_mut_slice()[row * m + a] = sum.re;
            imaginary.as_mut_slice()[row * m + a] = sum.im;
        }
    }
    Ok(Channel {
        multiplicity,
        weights: kept.iter().map(|&i| values[i]).collect(),
        real,
        imaginary,
    })
}

/// The channels of a collinear state: one density per spin, or one for a restricted state.
fn channels<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
) -> Result<Vec<Channel<R>>> {
    if reference.method == SpinRep::Spinor {
        return Err(Error::Unsupported(
            "the kinetic energy density and the ELF of a two-component (ghf or spinor) reference are \
             not built; use a collinear method=\"dft\" state"
                .into(),
        ));
    }
    let multiplicity = spin_multiplicity(reference);
    if reference.densities.is_empty() || reference.densities.len() > 2 {
        return Err(invalid("the reference holds no collinear spin densities"));
    }
    reference
        .densities
        .iter()
        .map(|d| channel(integrals, d, multiplicity))
        .collect()
}

impl<R: MolecularReal> Local<R> {
    const EMPTY: Self = Self {
        density: R::ZERO,
        gradient: [R::ZERO; 3],
        tau: R::ZERO,
    };
}

fn dot<R: MolecularReal>(a: &[R], b: &[R]) -> R {
    a.iter().zip(b).map(|(x, y)| *x * *y).sum()
}

impl<R: MolecularReal> Channel<R> {
    /// The channel at a point from the basis values `chi` and the three gradient rows `dchi`
    /// (`[axis * m + a]`).
    fn at(&self, m: usize, chi: &[R], dchi: &[R]) -> Local<R> {
        let (two, half) = (R::constant(2.), R::constant(0.5));
        let mut local = Local::EMPTY;
        for (i, &w) in self.weights.iter().enumerate() {
            let re = &self.real.as_slice()[i * m..(i + 1) * m];
            let im = &self.imaginary.as_slice()[i * m..(i + 1) * m];
            let (psi_re, psi_im) = (dot(re, chi), dot(im, chi));
            local.density += w * (psi_re * psi_re + psi_im * psi_im);
            for axis in 0..3 {
                let d = &dchi[axis * m..(axis + 1) * m];
                let (g_re, g_im) = (dot(re, d), dot(im, d));
                local.gradient[axis] += two * w * (psi_re * g_re + psi_im * g_im);
                local.tau += half * w * (g_re * g_re + g_im * g_im);
            }
        }
        local
    }
}

/// The ELF of the channels at one point.
fn elf<R: MolecularReal>(locals: &[(R, Local<R>)]) -> R {
    let total: R = locals.iter().map(|(mult, l)| *mult * l.density).sum();
    if total < R::constant(DENSITY_CUTOFF) {
        return R::ZERO;
    }
    // The constant of the uniform gas is a float64 table value, rounded once.
    let uniform = R::constant(0.3 * (6. * std::f64::consts::PI.powi(2)).powf(2. / 3.));
    let (eight, five_thirds) = (R::constant(8.), R::constant(5. / 3.));
    let (mut d, mut d_uniform) = (R::ZERO, R::ZERO);
    for (mult, l) in locals {
        if l.density < R::constant(CHANNEL_CUTOFF) {
            continue;
        }
        let weizsaecker = l.gradient.iter().map(|g| *g * *g).sum::<R>() / (eight * l.density);
        d += *mult * R::larger(l.tau - weizsaecker, R::ZERO);
        d_uniform += *mult * uniform * ComplexField::powf(l.density, five_thirds);
    }
    if d_uniform > R::ZERO {
        let ratio = d / d_uniform;
        R::ONE / (R::ONE + ratio * ratio)
    } else {
        R::ZERO
    }
}

/// `Tr D T` over the spin channels, in Hartree: the kinetic energy of the smooth orbitals from the
/// matrix the Hamiltonian was built with, which the integral of `tau` approaches as the grid it is
/// sampled on is refined.
pub fn kinetic_energy<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
) -> Result<f64> {
    if reference.method == SpinRep::Spinor {
        return Err(Error::Unsupported(
            "the kinetic energy of a two-component (ghf or spinor) reference is not built".into(),
        ));
    }
    let m = integrals.m();
    let raw = DMatrix::from_row_slice(m, m, integrals.kinetic.as_slice());
    let ortho = integrals.lowdin.transpose() * raw * &integrals.lowdin;
    let multiplicity = spin_multiplicity(reference);
    Ok(reference
        .densities
        .iter()
        .map(|d| {
            multiplicity
                * (0..m)
                    .map(|p| (0..m).map(|q| d[(p, q)].re * ortho[(q, p)]).sum::<R>())
                    .sum::<R>()
        })
        .sum::<R>()
        .report())
}

/// Sample `quantity` ([`QUANTITIES`]) of a collinear mean-field state on the isolated `grid`. The
/// basis functions and their gradients at a point are float64 values rounded once into the scalar
/// `R` of the state; the contractions run at `R` and the field is its report.
pub fn sample<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    grid: &SpatialGrid,
    quantity: &str,
) -> Result<Field> {
    if !is_kinetic(quantity) {
        return Err(invalid("unknown kinetic quantity"));
    }
    if grid.periodic {
        return Err(invalid("molecular fields need an isolated grid"));
    }
    let channels = channels(integrals, reference)?;
    let ctx = &integrals.context;
    let m = integrals.m();
    let g = grid.index.points();
    let want_elf = quantity == "elf";
    let mut values = ctx.allocate::<f64>(g)?;
    // The basis rows in `R`, and the chunk of the reported field in `f64`.
    let per_lane = product(&[4 * m, std::mem::size_of::<R>()])?
        .checked_add(product(&[CHUNK, 8])?)
        .ok_or(Error::Overflow)?;
    let tasks = g.div_ceil(CHUNK);
    for wave in (0..tasks).step_by(WAVE) {
        let count = WAVE.min(tasks - wave);
        let chunks = ctx.map_independent_within(count, per_lane, |t| {
            let start = (wave + t) * CHUNK;
            let end = (start + CHUNK).min(g);
            let mut out: Buffer<f64> = ctx.allocate(end - start)?;
            let mut scratch = ctx.allocate::<R>(4 * m)?;
            let (chi, dchi) = scratch.as_mut_slice().split_at_mut(m);
            let mut memo = RadialMemo::default();
            for (slot, k) in out.as_mut_slice().iter_mut().zip(start..end) {
                let point = grid.point(k);
                for (a, orbital) in integrals.basis.orbitals.iter().enumerate() {
                    chi[a] = R::constant(orbital.evaluate_with(point, &mut memo));
                    let gradient = orbital.gradient_with(point, &mut memo);
                    for (axis, value) in gradient.iter().enumerate() {
                        dchi[axis * m + a] = R::constant(*value);
                    }
                }
                let mut locals = [(R::ZERO, Local::<R>::EMPTY); 2];
                for (slot, c) in locals.iter_mut().zip(&channels) {
                    *slot = (c.multiplicity, c.at(m, chi, dchi));
                }
                let locals = &locals[..channels.len()];
                let value = if want_elf {
                    elf(locals)
                } else {
                    locals.iter().map(|(mult, l)| *mult * l.tau).sum::<R>()
                }
                .report();
                if !value.is_finite() {
                    return Err(invalid("nonfinite kinetic field"));
                }
                *slot = value;
            }
            Ok(out)
        })?;
        for (t, chunk) in chunks.iter().enumerate() {
            let start = (wave + t) * CHUNK;
            values.as_mut_slice()[start..start + chunk.as_slice().len()]
                .copy_from_slice(chunk.as_slice());
        }
    }
    // The integral of `tau` is a kinetic energy; the ELF is a dimensionless ratio whose integral is
    // not a physical quantity, so its `integral` is NaN (undefined) rather than a number to quote.
    let integral = if want_elf {
        f64::NAN
    } else {
        values.as_slice().iter().sum::<f64>() * grid.index.dv()
    };
    let norm = values.as_slice().iter().map(|v| v * v).sum::<f64>() * grid.index.dv();
    mandacaru_math::finite(&[norm], "field integrals")?;
    if !want_elf {
        mandacaru_math::finite(&[integral], "field integrals")?;
    }
    let electrons = (reference
        .densities
        .iter()
        .map(|d| (0..integrals.m()).map(|p| d[(p, p)].re).sum::<R>())
        .sum::<R>()
        * spin_multiplicity(reference))
    .report();
    Ok(Field {
        values,
        integral,
        norm,
        component: "real".to_owned(),
        augmentation_charge: 0.,
        electrons,
    })
}
