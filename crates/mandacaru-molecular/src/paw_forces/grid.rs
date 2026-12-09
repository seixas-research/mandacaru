//! Basis-function motion on the grid: contraction of an action on the occupied
//! orbitals with the derivative of the basis functions.
//!
//! For an energy `E[psi_i]` of the occupied orbitals, `dE / d psi_i = 2 f_i A_i`
//! with `A_i` the action of the part of the Fock operator that acts on the
//! grid. Moving atom `X` moves its basis functions rigidly, `d chi_a / d R_X =
//! -grad chi_a`, so the force from that part is `sum_i 2 f_i sum_{a in X}
//! c_ia <-grad chi_a | A_i>`. One function at a time is differentiated, so the
//! derivative stack of the whole basis never exists.
use crate::paw::gradient::Occupied;
use crate::real::MolecularReal;
use crate::MolecularIntegrals;
use mandacaru_basis::Radial;
use mandacaru_math::{product, Buffer, Result};
use mandacaru_models::grid_xc::RunningSum;
use nalgebra::{Matrix3, Vector3};

/// The grid points as `[x, y, z]` triples: the coordinates of the geometry, which the basis tables
/// the derivative of a function is read from take as they are (the stored samples of the basis
/// are the same tables rounded to the scalar of the calculation).
pub(crate) fn points<R: MolecularReal>(integrals: &MolecularIntegrals<R>) -> Result<Buffer<f64>> {
    let n = integrals.grid.index.points();
    let mut out = integrals.context.allocate::<f64>(product(&[3, n])?)?;
    let workers = integrals.context.width().max(1).min(n.max(1));
    let chunk = n.div_ceil(workers).max(1);
    let out_slice = out.as_mut_slice();
    integrals.context.run(|| {
        mandacaru_kernels::runtime::region(|scope| {
            for (w, part) in out_slice.chunks_mut(3 * chunk).enumerate() {
                let start = w * chunk;
                let grid = &integrals.grid;
                scope.spawn(move || {
                    let count = part.len() / 3;
                    for i in 0..count {
                        part[3 * i..3 * i + 3].copy_from_slice(&grid.point(start + i));
                    }
                });
            }
        });
    });
    Ok(out)
}

fn orbital_bounding_box(
    grid: &mandacaru_math::grid::SpatialGrid,
    inv_step: &Matrix3<f64>,
    row_norms: &[f64; 3],
    center: [f64; 3],
    r_cut: f64,
) -> Option<[std::ops::RangeInclusive<usize>; 3]> {
    let shape = grid.index.shape();
    if !r_cut.is_finite() {
        return Some([0..=shape[0] - 1, 0..=shape[1] - 1, 0..=shape[2] - 1]);
    }
    let c_center = inv_step * (Vector3::from(center) - Vector3::from(grid.origin));
    let mut ranges = [0..=0, 0..=0, 0..=0];
    for d in 0..3 {
        let delta = r_cut * row_norms[d];
        let min_idx = ((c_center[d] - delta).floor() as isize).max(0) as usize;
        let max_idx = (c_center[d] + delta).ceil() as isize;
        if max_idx < 0 {
            return None;
        }
        let max_idx = (max_idx as usize).min(shape[d] - 1);
        if min_idx > max_idx {
            return None;
        }
        ranges[d] = min_idx..=max_idx;
    }
    Some(ranges)
}

/// The grid fields the combined contraction takes: the state's (the orbitals, the potentials, the
/// actions) in the scalar of the calculation, the ionic external potential as the setup tabulates
/// it (float64, rounded once where it meets the orbitals).
#[derive(Clone, Copy)]
pub(super) struct CombinedInputs<'a, R> {
    pub psi: &'a [R],
    pub external: &'a [f64],
    pub hartree: &'a [R],
    pub xc: Option<&'a [R]>,
    pub coulomb: &'a [R],
    pub kinetic: Option<&'a [R]>,
    pub xc_gradient: Option<&'a [R]>,
    pub xc_tau: Option<&'a [R]>,
}

pub(super) struct CombinedOutputs<R> {
    pub external: Vec<R>,
    pub hartree: Vec<R>,
    pub xc: Vec<R>,
    pub coulomb: Vec<R>,
    pub pulay: Vec<R>,
    pub kinetic: Option<Vec<R>>,
    pub xc_gradient: Option<Vec<R>>,
    pub xc_tau: Option<Vec<R>>,
}

impl<R: MolecularReal> CombinedOutputs<R> {
    fn new(atoms: usize, inputs: &CombinedInputs<'_, R>) -> Self {
        Self {
            external: vec![R::ZERO; 3 * atoms],
            hartree: vec![R::ZERO; 3 * atoms],
            xc: vec![R::ZERO; 3 * atoms],
            coulomb: vec![R::ZERO; 3 * atoms],
            pulay: vec![R::ZERO; 3 * atoms],
            kinetic: inputs.kinetic.map(|_| vec![R::ZERO; 3 * atoms]),
            xc_gradient: inputs.xc_gradient.map(|_| vec![R::ZERO; 3 * atoms]),
            xc_tau: inputs.xc_tau.map(|_| vec![R::ZERO; 3 * atoms]),
        }
    }
}

pub(super) fn contract_combined<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    points: &[f64],
    inputs: CombinedInputs<'_, R>,
) -> CombinedOutputs<R> {
    let n = integrals.grid.index.points();
    let dv = R::constant(integrals.grid.index.dv());
    let atoms = integrals.geometry.numbers().len();
    let num_orbitals = integrals.basis.orbitals.len();
    if num_orbitals == 0 {
        return CombinedOutputs::new(atoms, &inputs);
    }

    let inv_step = integrals
        .grid
        .step
        .try_inverse()
        .unwrap_or(Matrix3::identity());
    let row_norms = [
        (inv_step[(0, 0)].powi(2) + inv_step[(0, 1)].powi(2) + inv_step[(0, 2)].powi(2)).sqrt(),
        (inv_step[(1, 0)].powi(2) + inv_step[(1, 1)].powi(2) + inv_step[(1, 2)].powi(2)).sqrt(),
        (inv_step[(2, 0)].powi(2) + inv_step[(2, 1)].powi(2) + inv_step[(2, 2)].powi(2)).sqrt(),
    ];
    let shape = integrals.grid.index.shape();
    let [_, ny, nz] = shape;

    // Each orbital's sums are recorded with its atom and applied afterwards in orbital order: the
    // forces are the same on any number of threads (a partial per worker rounded differently).
    let worker_fn = |start: usize, end: usize| -> Vec<(usize, [[R; 3]; 8])> {
        let mut records = Vec::new();
        let mut weight = vec![R::ZERO; occupied.len()];
        // The same orbital's weight in W = sum w_weight a a^T, for the grid Pulay term.
        let mut pulay_weight = vec![R::ZERO; occupied.len()];
        for a in start..end {
            let orbital = &integrals.basis.orbitals[a];
            for ((w, pw), o) in weight.iter_mut().zip(pulay_weight.iter_mut()).zip(occupied) {
                *w = R::constant(2.) * o.weight * o.ao[a];
                *pw = R::constant(2.) * o.w_weight * o.ao[a];
            }
            if weight.iter().chain(&pulay_weight).all(|&w| w == R::ZERO) {
                continue;
            }
            let r_cut = match &orbital.radial {
                Radial::Tabulated(table) => table
                    .knots
                    .as_slice()
                    .last()
                    .copied()
                    .unwrap_or(f64::INFINITY),
                _ => f64::INFINITY,
            };
            let support2 = if r_cut.is_finite() {
                r_cut * r_cut
            } else {
                f64::INFINITY
            };
            let ranges = match orbital_bounding_box(
                &integrals.grid,
                &inv_step,
                &row_norms,
                orbital.center,
                r_cut,
            ) {
                Some(r) => r,
                None => continue,
            };

            // external, Hartree, xc, compensation, Pulay, kinetic, density-gradient, tau
            let mut sums: [[RunningSum<R>; 3]; 8] =
                std::array::from_fn(|_| std::array::from_fn(|_| RunningSum::new()));

            for ix in ranges[0].clone() {
                for iy in ranges[1].clone() {
                    let base = (ix * ny + iy) * nz;
                    for iz in ranges[2].clone() {
                        let k = base + iz;
                        let point = [points[3 * k], points[3 * k + 1], points[3 * k + 2]];
                        let r2 = (point[0] - orbital.center[0]).powi(2)
                            + (point[1] - orbital.center[1]).powi(2)
                            + (point[2] - orbital.center[2]).powi(2);
                        if r2 > support2 {
                            continue;
                        }

                        let mut s_wv = R::ZERO;
                        let mut t_pulay = R::ZERO;
                        let mut t_xc = R::ZERO;
                        let mut t_kin = R::ZERO;
                        let mut t_grad = R::ZERO;
                        let mut t_tau = R::ZERO;

                        for (i, o) in occupied.iter().enumerate() {
                            let (w, pw) = (weight[i], pulay_weight[i]);
                            if w == R::ZERO && pw == R::ZERO {
                                continue;
                            }
                            let v = inputs.psi[i * n + k];
                            let wv = w * v;
                            s_wv += wv;
                            t_pulay -= pw * v;
                            if let Some(xc) = inputs.xc {
                                t_xc += wv * xc[o.spin * n + k];
                            }
                            if let Some(kin) = inputs.kinetic {
                                t_kin += w * kin[i * n + k];
                            }
                            if let Some(grad) = inputs.xc_gradient {
                                t_grad += w * grad[i * n + k];
                            }
                            if let Some(tau) = inputs.xc_tau {
                                t_tau += w * tau[i * n + k];
                            }
                        }

                        let t_ext = R::constant(inputs.external[k]) * s_wv;
                        let t_har = inputs.hartree[k] * s_wv;
                        let t_coul = inputs.coulomb[k] * s_wv;

                        if s_wv == R::ZERO
                            && t_pulay == R::ZERO
                            && t_xc == R::ZERO
                            && t_kin == R::ZERO
                            && t_grad == R::ZERO
                            && t_tau == R::ZERO
                        {
                            continue;
                        }

                        let gradient = orbital.gradient(point);
                        for axis in 0..3 {
                            let g = R::constant(gradient[axis]);
                            sums[0][axis].add(g * t_ext);
                            sums[1][axis].add(g * t_har);
                            sums[2][axis].add(g * t_xc);
                            sums[3][axis].add(g * t_coul);
                            sums[4][axis].add(g * t_pulay);
                            if inputs.kinetic.is_some() {
                                sums[5][axis].add(g * t_kin);
                            }
                            if inputs.xc_gradient.is_some() {
                                sums[6][axis].add(g * t_grad);
                            }
                            if inputs.xc_tau.is_some() {
                                sums[7][axis].add(g * t_tau);
                            }
                        }
                    }
                }
            }

            records.push((orbital.atom, sums.map(|part| part.map(|axis| axis.value()))));
        }
        records
    };
    let apply = |out: &mut CombinedOutputs<R>, records: &[(usize, [[R; 3]; 8])]| {
        for (atom, sums) in records {
            let [ext, har, xc, coul, pulay, kin, grad, tau] = sums;
            let atom_base = 3 * atom;
            for axis in 0..3 {
                out.external[atom_base + axis] -= dv * ext[axis];
                out.hartree[atom_base + axis] -= dv * har[axis];
                out.xc[atom_base + axis] -= dv * xc[axis];
                out.coulomb[atom_base + axis] -= dv * coul[axis];
                out.pulay[atom_base + axis] -= dv * pulay[axis];
                if let Some(ref mut k_out) = out.kinetic {
                    k_out[atom_base + axis] -= dv * kin[axis];
                }
                if let Some(ref mut g_out) = out.xc_gradient {
                    g_out[atom_base + axis] -= dv * grad[axis];
                }
                if let Some(ref mut t_out) = out.xc_tau {
                    t_out[atom_base + axis] -= dv * tau[axis];
                }
            }
        }
    };

    let mut total_out = CombinedOutputs::new(atoms, &inputs);
    let workers = integrals.context.width().max(1).min(num_orbitals.max(1));
    let chunk = num_orbitals.div_ceil(workers).max(1);
    let outputs = integrals.context.run(|| {
        mandacaru_kernels::runtime::run_tasks((0..workers).filter_map(|w| {
            let start = w * chunk;
            let end = (start + chunk).min(num_orbitals);
            (start < end).then_some(move || worker_fn(start, end))
        }))
    });
    for output in &outputs {
        apply(&mut total_out, output);
    }
    total_out
}

/// The force on every atom from one action (`nocc * n` values), in the scalar of the calculation:
/// the action, the weights and the sums over the grid are `R` (the sums join in runs of
/// [`mandacaru_models::grid_xc::GridReal::SUM_CHUNK`] points), and the gradient of a basis function
/// is read from its table at the point and rounded once.
pub(crate) fn contract<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    points: &[f64],
    action: &[R],
) -> Vec<R> {
    let n = integrals.grid.index.points();
    let dv = R::constant(integrals.grid.index.dv());
    let atoms = integrals.geometry.numbers().len();
    let num_orbitals = integrals.basis.orbitals.len();
    if num_orbitals == 0 {
        return vec![R::ZERO; 3 * atoms];
    }

    let inv_step = integrals
        .grid
        .step
        .try_inverse()
        .unwrap_or(Matrix3::identity());
    let row_norms = [
        (inv_step[(0, 0)].powi(2) + inv_step[(0, 1)].powi(2) + inv_step[(0, 2)].powi(2)).sqrt(),
        (inv_step[(1, 0)].powi(2) + inv_step[(1, 1)].powi(2) + inv_step[(1, 2)].powi(2)).sqrt(),
        (inv_step[(2, 0)].powi(2) + inv_step[(2, 1)].powi(2) + inv_step[(2, 2)].powi(2)).sqrt(),
    ];
    let shape = integrals.grid.index.shape();
    let [_, ny, nz] = shape;

    // Each orbital's sum is recorded with its atom and applied in orbital order (see
    // `contract_combined`): the same forces on any number of threads.
    let worker_fn = |start: usize, end: usize| -> Vec<(usize, [R; 3])> {
        let mut records = Vec::new();
        let mut weight = vec![R::ZERO; occupied.len()];
        for a in start..end {
            let orbital = &integrals.basis.orbitals[a];
            for (w, o) in weight.iter_mut().zip(occupied) {
                *w = R::constant(2.) * o.weight * o.ao[a];
            }
            if weight.iter().all(|&w| w == R::ZERO) {
                continue;
            }
            let r_cut = match &orbital.radial {
                Radial::Tabulated(table) => table
                    .knots
                    .as_slice()
                    .last()
                    .copied()
                    .unwrap_or(f64::INFINITY),
                _ => f64::INFINITY,
            };
            let support2 = if r_cut.is_finite() {
                r_cut * r_cut
            } else {
                f64::INFINITY
            };
            let ranges = match orbital_bounding_box(
                &integrals.grid,
                &inv_step,
                &row_norms,
                orbital.center,
                r_cut,
            ) {
                Some(r) => r,
                None => continue,
            };
            let mut sum: [RunningSum<R>; 3] = std::array::from_fn(|_| RunningSum::new());
            for ix in ranges[0].clone() {
                for iy in ranges[1].clone() {
                    let base = (ix * ny + iy) * nz;
                    for iz in ranges[2].clone() {
                        let k = base + iz;
                        let point = [points[3 * k], points[3 * k + 1], points[3 * k + 2]];
                        let r2 = (point[0] - orbital.center[0]).powi(2)
                            + (point[1] - orbital.center[1]).powi(2)
                            + (point[2] - orbital.center[2]).powi(2);
                        if r2 > support2 {
                            continue;
                        }
                        let mut t = R::ZERO;
                        for (i, &w) in weight.iter().enumerate() {
                            if w != R::ZERO {
                                t += w * action[i * n + k];
                            }
                        }
                        if t == R::ZERO {
                            continue;
                        }
                        let gradient = orbital.gradient(point);
                        for axis in 0..3 {
                            sum[axis].add(R::constant(gradient[axis]) * t);
                        }
                    }
                }
            }
            records.push((orbital.atom, sum.map(|axis| axis.value())));
        }
        records
    };
    let apply = |out: &mut [R], records: &[(usize, [R; 3])]| {
        for (atom, sum) in records {
            for axis in 0..3 {
                out[3 * atom + axis] -= dv * sum[axis];
            }
        }
    };

    let mut total_out = vec![R::ZERO; 3 * atoms];
    let workers = integrals.context.width().max(1).min(num_orbitals.max(1));
    let chunk = num_orbitals.div_ceil(workers).max(1);
    let outputs = integrals.context.run(|| {
        mandacaru_kernels::runtime::run_tasks((0..workers).filter_map(|w| {
            let start = w * chunk;
            let end = (start + chunk).min(num_orbitals);
            (start < end).then_some(move || worker_fn(start, end))
        }))
    });
    for output in &outputs {
        apply(&mut total_out, output);
    }
    total_out
}
