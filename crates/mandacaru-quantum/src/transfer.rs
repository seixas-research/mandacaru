//! Orbital-aware molecular ansatz handover between independent geometries.
use super::{response, QuantumProblem, Scalar};
use mandacaru_basis::{Basis, Radial};
use mandacaru_math::{
    product, raised_tolerance, storage::SampleBlocks, Error, Real, Reservation, Result,
};
use mandacaru_molecular::{real::MolecularReal, transform::Model, MeanField, MolecularIntegrals};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::collections::BTreeMap;
pub struct Frame<'a, T: Scalar = f64, R: MolecularReal = f64> {
    pub integrals: &'a MolecularIntegrals<R>,
    pub reference: &'a MeanField<R>,
    pub model: &'a Model<R>,
    pub problem: &'a QuantumProblem<T>,
}
/// Immutable handover data without an integral cache, Hamiltonian or solver workspace. The angles,
/// the Hessian and the orbital coefficients (the mean-field orbitals of the molecular engine,
/// rounded once into `T` where they enter) are numbers of the run's type `T`.
pub struct Handover<T: Scalar = f64> {
    basis: Basis,
    coefficients: DMatrix<Complex<T>>,
    numbers: Vec<u8>,
    particles: [usize; 2],
    spinor: bool,
    mapping: String,
    labels: Vec<String>,
    parameters: Vec<T>,
    /// The previous run's Hessian approximation of `parameters` (row-major), when it kept one.
    hessian: Option<Vec<T>>,
    _memory: Reservation,
}
impl<T: Scalar> Handover<T> {
    /// The previous run's Hessian approximation of the captured parameters (row-major), which
    /// [`carry`] hands on under the operator renaming.
    pub fn with_hessian(mut self, hessian: Vec<T>) -> Result<Self> {
        let n = self.parameters.len();
        if hessian.len() != n * n || hessian.iter().any(|v| !v.is_finite_value()) {
            return Err(Error::Invalid(
                "ansatz handover needs a finite Hessian with one row per parameter".into(),
            ));
        }
        self.hessian = Some(hessian);
        Ok(self)
    }
}
/// `value` as a `T`: itself when the two types are one (no other width is passed through, so a
/// float32 run stays in float32), else rounded once from its own type.
fn converted<T: Real, S: Real>(value: S) -> T {
    match (&value as &dyn std::any::Any).downcast_ref::<T>() {
        Some(same) => *same,
        None => T::constant(value.report()),
    }
}
/// The orbitals of the molecular engine, in its own type, in the Lowdin-orthonormal frame: both
/// factors converted into `T` and multiplied in it.
fn lowdin_coefficients<T: Real, R: MolecularReal>(
    lowdin: &DMatrix<R>,
    orbitals: &DMatrix<Complex<R>>,
    spinor: bool,
) -> DMatrix<Complex<T>> {
    let lowdin_c = lowdin.map(|v| Complex::new(converted::<T, R>(v), T::ZERO));
    let orbitals = orbitals.map(|z| Complex::new(converted(z.re), converted(z.im)));
    if !spinor {
        return lowdin_c * orbitals;
    }
    let m = lowdin.nrows();
    let cols = orbitals.ncols();
    let top = &lowdin_c * orbitals.rows(0, m);
    let bottom = &lowdin_c * orbitals.rows(m, m);
    DMatrix::from_fn(2 * m, cols, |r, c| {
        if r < m {
            top[(r, c)]
        } else {
            bottom[(r - m, c)]
        }
    })
}

pub fn capture<T: Scalar, R: MolecularReal>(
    previous: Frame<'_, T, R>,
    indices: &[usize],
    parameters: &[T],
) -> Result<Handover<T>> {
    if indices.len() != parameters.len()
        || indices.iter().any(|i| *i >= previous.problem.pool.len())
        || parameters.iter().any(|p| !p.is_finite_value())
    {
        return Err(Error::Invalid(
            "ansatz handover needs a valid previous operator sequence".into(),
        ));
    }
    let ctx = &previous.integrals.context;
    ctx.run(|| {
        let orb = response::orbitals(previous.reference, previous.model)?;
        let labels_memory = indices
            .iter()
            .map(|&i| previous.problem.pool[i].label.len() + std::mem::size_of::<String>() + 8)
            .sum::<usize>();
        let radial_memory = previous
            .integrals
            .basis
            .orbitals
            .iter()
            .map(|o| match &o.radial {
                Radial::Gaussian {
                    exponents,
                    weighted,
                } => 8 * (exponents.len() + weighted.len()),
                _ => 0,
            })
            .sum::<usize>();
        let element = size_of::<Complex<T>>();
        let memory = ctx.reserve(
            product(&[orb.nrows(), orb.ncols(), element])?
                .checked_add(labels_memory)
                .and_then(|v| v.checked_add(radial_memory))
                .and_then(|v| {
                    v.checked_add(
                        previous.integrals.geometry.numbers().len()
                            + previous.problem.encoding.mapping.len(),
                    )
                })
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let _work = ctx.reserve(product(&[orb.nrows(), orb.nrows(), element, 8])?)?;
        let coefficients =
            lowdin_coefficients::<T, R>(&previous.integrals.lowdin, &orb, previous.model.spinor);
        let basis = Basis::from_orbitals(ctx, previous.integrals.basis.orbitals.clone())?;
        Ok(Handover {
            basis,
            coefficients,
            numbers: previous.integrals.geometry.numbers().to_vec(),
            particles: previous.model.particles,
            spinor: previous.model.spinor,
            mapping: previous.problem.encoding.mapping.clone(),
            labels: indices
                .iter()
                .map(|&i| previous.problem.pool[i].label.clone())
                .collect(),
            parameters: parameters.to_vec(),
            hessian: None,
            _memory: memory,
        })
    })
}
/// The rounding of the overlaps a phase comes from, in [`Real::TOLERANCE_UNIT`]s: the least a
/// phase tolerance (1e-9 for a real part to be real, 1e-12 for a phase to be one) is raised to.
const PHASE_UNITS: u32 = 16;

pub struct Seed<T: Scalar = f64> {
    pub indices: Vec<usize>,
    pub parameters: Vec<T>,
    /// The smallest matched orbital overlap (a figure of the matching, reported as `f64`).
    pub confidence: f64,
    pub accepted: bool,
    pub reason: String,
    /// The previous Hessian approximation under the same operator renaming (`S H S` for the
    /// sign `S` of each carried angle), when the previous run kept one.
    pub hessian: Option<Vec<T>>,
    /// The handover was refused because the two systems cannot exchange an ansatz at all (another
    /// atomic composition, active register, occupations or mapping), as opposed to a refusal
    /// of this geometry's overlaps, phases or operators.
    pub incompatible: bool,
}
fn refused<T: Scalar>(reason: impl Into<String>, confidence: f64) -> Seed<T> {
    Seed {
        indices: vec![],
        parameters: vec![],
        confidence,
        accepted: false,
        reason: reason.into(),
        hessian: None,
        incompatible: false,
    }
}
/// The overlaps of the orbitals of `previous` with those of `current`, each pair normalized by
/// the sampled norms, formed in the precision `T` of the frame: the grid contractions run over
/// point blocks (the previous basis functions evaluated per point and rounded once, the current
/// stored rows read per block), and the small orbital transforms keep their complex phases.
fn normalized_overlap<P: Scalar, T: Scalar, R: MolecularReal>(
    previous: &Handover<P>,
    current: &Frame<'_, T, R>,
) -> Result<DMatrix<Complex<T>>> {
    let ctx = &current.integrals.context;
    // An all-electron frame is sampled on its atom-centered points, any other on its grid.
    let integrals = current.integrals;
    let atomic = integrals.atomic.is_some();
    let points = integrals.quadrature_points();
    let a = previous.basis.orbitals.len();
    let b = current.integrals.m();
    let element = size_of::<T>();
    let _memory = ctx.reserve(product(&[a.max(b), a.max(b), 2 * element, 12])?)?;
    // Raw samples are real. All large grid contractions remain real and run
    // over point blocks (the previous orbitals evaluated per point, the
    // current stored rows read per block): no sample stack of either basis
    // exists. The small orbital transforms retain complex phases without
    // clipping.
    let mut blocks = match atomic {
        true => None,
        false => Some(SampleBlocks::<T>::new_in(
            ctx,
            &integrals.samples,
            b,
            points,
        )?),
    };
    let stride = blocks
        .as_ref()
        .map_or(points.min(SampleBlocks::<f64>::BLOCK), SampleBlocks::stride);
    let _old_block = ctx.reserve(product(&[stride, a + b, element])?)?;
    let mut old = DMatrix::<T>::zeros(stride, a);
    // The basis functions are evaluated from their tabulated radial forms (`f64` setup data of
    // the basis); each value is rounded once into `T` as it enters the contraction.
    let mut raw = vec![0.; a];
    let mut cross = DMatrix::<T>::zeros(a, b);
    let mut old_metric = DMatrix::<T>::zeros(a, a);
    let mut new_metric = DMatrix::<T>::zeros(b, b);
    for start in (0..points).step_by(stride) {
        let count = match blocks.as_mut() {
            Some(blocks) => blocks.load(start)?,
            None => stride.min(points - start),
        };
        for i in 0..count {
            previous
                .basis
                .evaluate_at(0, integrals.quadrature_point(start + i), &mut raw);
            for (j, value) in raw.iter().enumerate() {
                old[(i, j)] = T::constant(*value);
            }
        }
        let old_block = old.rows(0, count);
        match blocks.as_ref() {
            Some(blocks) => {
                let new_block = nalgebra::DMatrixView::from_slice_with_strides_generic(
                    blocks.values(),
                    nalgebra::Dyn(count),
                    nalgebra::Dyn(b),
                    nalgebra::Const::<1>,
                    nalgebra::Dyn(stride),
                );
                cross += old_block.transpose() * new_block;
                old_metric += old_block.transpose() * old_block;
                new_metric += new_block.transpose() * new_block;
            }
            None => {
                let new_block = integrals
                    .atomic_values(start, count)
                    .ok_or_else(|| {
                        mandacaru_math::Error::Invalid(
                            "an all-electron frame has atom-centered values".into(),
                        )
                    })?
                    .map(converted::<T, R>);
                let weight: Vec<T> = (start..start + count)
                    .map(|g| converted(integrals.quadrature_weight(g)))
                    .collect();
                let old_weighted = DMatrix::from_fn(count, a, |i, j| old_block[(i, j)] * weight[i]);
                let new_weighted = DMatrix::from_fn(count, b, |i, j| new_block[(i, j)] * weight[i]);
                cross += old_weighted.transpose() * &new_block;
                old_metric += old_weighted.transpose() * old_block;
                new_metric += new_weighted.transpose() * &new_block;
            }
        }
    }
    let dv = match atomic {
        true => T::ONE,
        false => T::constant(integrals.grid.index.dv()),
    };
    let cross = cross * dv;
    let old_metric = old_metric * dv;
    let new_metric = new_metric * dv;
    // The coefficients of the handover (of its own precision) enter the frame's precision.
    let old_coeff = previous
        .coefficients
        .map(|z| Complex::new(converted(z.re), converted(z.im)));
    let new_orb = response::orbitals(current.reference, current.model)?;
    let new_coeff =
        lowdin_coefficients::<T, R>(&current.integrals.lowdin, &new_orb, current.model.spinor);
    let cross_c = cross.map(|v| Complex::new(v, T::ZERO));
    let old_m_c = old_metric.map(|v| Complex::new(v, T::ZERO));
    let new_m_c = new_metric.map(|v| Complex::new(v, T::ZERO));
    let (mut overlap, old_norm, new_norm) = if previous.spinor {
        let oa = old_coeff.rows(0, a);
        let ob = old_coeff.rows(a, a);
        let na = new_coeff.rows(0, b);
        let nb = new_coeff.rows(b, b);
        (
            oa.adjoint() * &cross_c * na + ob.adjoint() * &cross_c * nb,
            oa.adjoint() * &old_m_c * oa + ob.adjoint() * &old_m_c * ob,
            na.adjoint() * &new_m_c * na + nb.adjoint() * &new_m_c * nb,
        )
    } else {
        (
            old_coeff.adjoint() * &cross_c * &new_coeff,
            old_coeff.adjoint() * &old_m_c * old_coeff,
            new_coeff.adjoint() * &new_m_c * &new_coeff,
        )
    };
    for i in 0..overlap.nrows() {
        for j in 0..overlap.ncols() {
            let norm = (old_norm[(i, i)].re * new_norm[(j, j)].re).root();
            if !norm.is_finite_value() || norm <= T::ZERO {
                return Err(Error::Invalid(
                    "orbital handover has a zero or nonfinite sampled norm".into(),
                ));
            }
            overlap[(i, j)] /= norm;
        }
    }
    Ok(overlap)
}
/// A coupled exchange operator (`CEO[o..]{...}`) in the new frame. Only orbital signs are
/// followed: a sign flip of a mode is a `Z` on its qubit, and every member of a CEO operator uses
/// each mode of its bracket exactly once, so the operator keeps its label and gains the product of
/// those modes' signs. A reordering of fermionic modes adds parity phases that a relabeled qubit
/// excitation does not have, so it is refused.
fn rename_ceo(label: &str, permutation: &[usize], signs: &[f64]) -> Option<(String, f64)> {
    let m = permutation.len();
    if permutation.iter().enumerate().any(|(i, &j)| i != j) {
        return None;
    }
    let modes = label.strip_prefix("CEO[")?.split_once(']')?.0;
    let mut sign = 1.;
    for mode in modes.split(',') {
        let i: usize = mode.strip_prefix('o')?.parse().ok()?;
        if i >= 2 * m {
            return None;
        }
        sign *= signs[i % m];
    }
    Some((label.to_string(), sign))
}

fn rename(label: &str, permutation: &[usize], signs: &[f64]) -> Option<(String, f64)> {
    if label.starts_with("CEO[") {
        return rename_ceo(label, permutation, signs);
    }
    let (prefix, body) = label.split_once('(')?;
    if !["S", "D", "QS", "QD"].contains(&prefix) {
        return None;
    }
    let (occupied, virtuals) = body.strip_suffix(')')?.split_once("->")?;
    let mut sign = 1.;
    let m = permutation.len();
    let mut map = |part: &str| -> Option<Vec<usize>> {
        part.split(',')
            .map(|v| {
                let i = v.parse::<usize>().ok()?;
                if i >= 2 * m {
                    return None;
                }
                sign *= signs[i % m];
                Some(permutation[i % m] + (i / m) * m)
            })
            .collect()
    };
    let mut occupied = map(occupied)?;
    let mut virtuals = map(virtuals)?;
    if occupied.len() != virtuals.len()
        || occupied.len() != if prefix.ends_with('S') { 1 } else { 2 }
    {
        return None;
    }
    for indices in [&mut occupied, &mut virtuals] {
        if indices.len() == 2 && indices[0] > indices[1] {
            indices.swap(0, 1);
            if !prefix.starts_with('Q') {
                sign = -sign;
            }
        }
    }
    let list = |indices: &[usize]| {
        indices
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    Some((
        format!("{prefix}({}->{})", list(&occupied), list(&virtuals)),
        sign,
    ))
}
/// Phase-aware renaming of a spin-orbit excitation (`S`, `iS`, `D`, `iD`).
/// Under `|old_k> = p_k |new_{perm[k]}>`, `E_old = a†_a a_i = (p_a p_i*) E_new = omega E_new`,
/// so `S = E - E†` maps to `Re(omega) S' + Im(omega) iS'` and `iS = i(E + E†)` maps to
/// `-Im(omega) S' + Re(omega) iS'` (and similarly for doubles `D` and `iD`).
fn rename_spinor<T: Real>(
    label: &str,
    permutation: &[usize],
    phases: &[Complex<T>],
) -> Option<Vec<(String, T)>> {
    let (prefix, body) = label.split_once('(')?;
    let (is_imag, base_prefix, arity) = match prefix {
        "S" => (false, "S", 1),
        "iS" => (true, "S", 1),
        "D" => (false, "D", 2),
        "iD" => (true, "D", 2),
        _ => return None,
    };
    let (occupied, virtuals) = body.strip_suffix(')')?.split_once("->")?;
    let n = permutation.len();
    let mut omega = Complex::new(T::ONE, T::ZERO);
    let map = |part: &str, is_virt: bool, omega: &mut Complex<T>| -> Option<Vec<usize>> {
        part.split(',')
            .map(|v| {
                let i = v.parse::<usize>().ok()?;
                if i >= n {
                    return None;
                }
                *omega *= if is_virt { phases[i] } else { phases[i].conj() };
                Some(permutation[i])
            })
            .collect()
    };
    let mut occupied = map(occupied, false, &mut omega)?;
    let mut virtuals = map(virtuals, true, &mut omega)?;
    if occupied.len() != arity || virtuals.len() != arity {
        return None;
    }
    for indices in [&mut occupied, &mut virtuals] {
        if indices.len() == 2 && indices[0] > indices[1] {
            indices.swap(0, 1);
            omega = -omega;
        }
    }
    let list = |indices: &[usize]| {
        indices
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",")
    };
    let occ_str = list(&occupied);
    let virt_str = list(&virtuals);
    let real_label = format!("{base_prefix}({occ_str}->{virt_str})");
    let imag_label = format!("i{base_prefix}({occ_str}->{virt_str})");
    let (c_real, c_imag) = if is_imag {
        (-omega.im, omega.re)
    } else {
        (omega.re, omega.im)
    };
    // A weight below 1e-12 is dropped; at `f32` the floor is the rounding of the phase product.
    let floor = raised_tolerance::<T>(1e-12, PHASE_UNITS);
    let mut out = Vec::with_capacity(2);
    if c_real.mag() > floor || c_imag.mag() <= floor {
        out.push((real_label, c_real));
    }
    if c_imag.mag() > floor {
        out.push((imag_label, c_imag));
    }
    Some(out)
}

/// Match the orbitals of `previous` to those of `current` and rename its operators and angles
/// onto them, refusing (`accepted` false, with the reason) where the smallest matched overlap is
/// below `threshold`, where the matched orbital phases of a collinear model are complex, or where
/// an operator cannot follow the matching. Only a different atomic composition, spinor kind,
/// active register, occupation or mapping is `incompatible`. The handover is of the precision `P`
/// it was captured at and the seed of the precision `T` of the frame it is carried to: each angle
/// and Hessian entry is rounded once into `T` (the identity when the two are one).
pub fn carry<T: Scalar, P: Scalar, R: MolecularReal>(
    previous: &Handover<P>,
    current: Frame<'_, T, R>,
    threshold: f64,
) -> Result<Seed<T>> {
    if !threshold.is_finite() || !(0. ..=1.).contains(&threshold) {
        return Err(Error::Invalid(
            "ansatz handover needs a valid previous sequence and an overlap threshold in [0,1]"
                .into(),
        ));
    }
    if previous.numbers != current.integrals.geometry.numbers()
        || previous.spinor != current.model.spinor
        || previous.coefficients.ncols() != current.model.orbital_indices.len()
        || previous.particles != current.model.particles
        || previous.mapping != current.problem.encoding.mapping
    {
        return Ok(Seed {
            incompatible: true,
            ..refused(
                "geometry changes the atomic composition, spinor representation, active register, occupations or mapping",
                0.,
            )
        });
    }
    if previous.labels.is_empty() {
        return Ok(refused("the previous ansatz is empty", 1.));
    }
    let overlap = normalized_overlap(previous, &current)?;
    let identity = DMatrix::<Complex<T>>::identity(overlap.nrows(), overlap.ncols());
    let (permutation, phases) = if current.model.spinor {
        response::match_spinor_orbitals(
            &current.integrals.context,
            &identity,
            &overlap,
            current.model.particles,
            T::ZERO,
        )?
    } else {
        response::match_orbitals(
            &current.integrals.context,
            &identity,
            &overlap,
            current.model.particles,
            T::ZERO,
        )?
    };
    // The matched overlaps and the phases are numbers of `T`: the threshold enters `T` once, and
    // the figures the run log reports leave it as `f64`.
    let smallest = permutation
        .iter()
        .enumerate()
        .map(|(i, &j)| overlap[(i, j)].re.hyp(overlap[(i, j)].im))
        .fold(T::ONE, |least, v| if v < least { v } else { least });
    let confidence = smallest.report();
    if smallest < T::constant(threshold) {
        return Ok(refused(
            format!("smallest matched orbital overlap {confidence:.3} is below {threshold:.3}"),
            confidence,
        ));
    }
    // Phases of a real frame are real, and a spinor phase of one is one, to the rounding of the
    // overlaps they come from (a tolerance below that is raised to it at `f32`).
    let imaginary = raised_tolerance::<T>(1e-9, PHASE_UNITS);
    if !current.model.spinor && phases.iter().any(|p| p.im.mag() > imaginary) {
        return Ok(refused(
            "complex orbital phases require a complex excitation-frame handover",
            confidence,
        ));
    }
    let signs: Vec<f64> = phases
        .iter()
        .map(|p| if p.re < T::ZERO { -1. } else { 1. })
        .collect();
    let unchanged = if current.model.spinor {
        let same = raised_tolerance::<T>(1e-12, PHASE_UNITS);
        permutation.iter().enumerate().all(|(i, &j)| i == j)
            && phases
                .iter()
                .all(|p| (p.re - T::ONE).mag() <= same && p.im.mag() <= same)
    } else {
        permutation.iter().enumerate().all(|(i, &j)| i == j) && signs.iter().all(|s| *s == 1.)
    };
    let available: BTreeMap<_, _> = current
        .problem
        .pool
        .iter()
        .enumerate()
        .map(|(i, g)| (g.label.as_str(), i))
        .collect();
    let mut moved = Vec::with_capacity(previous.labels.len());
    let mut angles = Vec::with_capacity(previous.labels.len());
    let mut jacobian: Vec<(usize, T)> = Vec::with_capacity(previous.labels.len());
    for (old_idx, (label, &angle)) in previous.labels.iter().zip(&previous.parameters).enumerate() {
        let renamed: Option<Vec<(String, T)>> = if unchanged {
            Some(vec![(label.clone(), T::ONE)])
        } else if current.model.spinor {
            rename_spinor(label, &permutation, &phases)
        } else {
            rename(label, &permutation, &signs)
                .map(|(label, sign)| vec![(label, T::constant(sign))])
        };
        let Some(terms) = renamed else {
            return Ok(refused(
                format!("operator {label} cannot follow this orbital matching"),
                confidence,
            ));
        };
        for (new_label, weight) in terms {
            let Some(&index) = available.get(new_label.as_str()) else {
                return Ok(refused(
                    format!("renamed operator {new_label} is absent from the current pool"),
                    confidence,
                ));
            };
            moved.push(index);
            angles.push(converted::<T, P>(angle) * weight);
            jacobian.push((old_idx, weight));
        }
    }
    let n_old = previous.labels.len();
    let n_new = jacobian.len();
    let hessian = previous.hessian.as_ref().map(|h| {
        (0..n_new * n_new)
            .map(|k| {
                let (oi, wi) = jacobian[k / n_new];
                let (oj, wj) = jacobian[k % n_new];
                converted::<T, P>(h[oi * n_old + oj]) * wi * wj
            })
            .collect::<Vec<_>>()
    });
    Ok(Seed {indices:moved,parameters:angles,hessian,confidence,accepted:true,incompatible:false,
        reason:format!("previous geometry's ansatz matched in occupied and virtual domains; minimum normalized pseudo-orbital overlap {confidence:.3}")})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn excitation_renaming_preserves_fermionic_parity_and_qubit_commutation() {
        let permutation = [1, 0, 2, 3];
        let signs = [-1., 1., 1., 1.];
        assert_eq!(
            rename("D(0,1->2,3)", &permutation, &signs),
            Some(("D(0,1->2,3)".into(), 1.))
        );
        assert_eq!(
            rename("QD(0,1->2,3)", &permutation, &signs),
            Some(("QD(0,1->2,3)".into(), -1.))
        );
        assert_eq!(
            rename("S(0->2)", &permutation, &signs),
            Some(("S(1->2)".into(), -1.))
        );
        assert_eq!(rename("iP[XYZI]", &permutation, &signs), None);
    }
}
