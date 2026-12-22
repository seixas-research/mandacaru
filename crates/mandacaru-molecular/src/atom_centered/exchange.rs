//! The nuclear gradient of the exact exchange on the atom-centered grid. The exchange energy
//! `-f/2 sum_s sum_ij (ij|ji)` is a sum of Hartree energies of the pair densities `chi_i chi_j` of
//! the occupied orbitals, `-f sum_s sum_ij E_H[chi_i chi_j]`, so each pair density's potential
//! (the mean of the multipole map and its adjoint, the derivative of the discrete energy) gives the
//! orbital-motion terms, and its field gives the grid terms exactly as the Hartree energy does in
//! [`super::gradient`]. With a range-separation parameter the kernel is the short-range
//! `erfc(w r) / r` of [`super::screened`].
use super::engine::Engine;
use super::hartree;
use super::partition::{pair_distances, weight_derivatives};
use mandacaru_basis::Basis;
use mandacaru_math::{gemm::real_product, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;

/// The exchange terms of the gradient, `3 * atoms` values each: the orbital motion (the Pulay part)
/// and the grid. `orbitals` holds, per spin channel, the occupied orbitals in the atomic basis
/// scaled by the square root of their occupation (`m x occupied`); `spin_weight` is 2 for a closed
/// shell, whose single channel stands for both spins; `omega` is zero for the Coulomb kernel.
pub fn exchange_gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    orbitals: &[DMatrix<R>],
    spin_weight: R,
    fraction: f64,
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    let n = engine.grid.len();
    let atoms = engine.grid.centers.len();
    let kernel = (omega > 0.).then(|| engine.kernel(omega));
    let kernel = kernel.as_deref();
    let weights = &engine.grid.weight;
    let distances = pair_distances(&engine.grid.centers);
    let mut owner = vec![0usize; n];
    for (index, atom) in engine.grid.atoms.iter().enumerate() {
        for slot in owner
            .iter_mut()
            .skip(atom.first)
            .take(atom.radial.len() * atom.angular)
        {
            *slot = index;
        }
    }
    // The derivative of each point's cell weight with respect to every center does not depend on
    // the density.
    let w0: Vec<R> = (0..n)
        .map(|p| {
            if engine.grid.cell[p] > R::ZERO {
                weights[p] / engine.grid.cell[p]
            } else {
                R::ZERO
            }
        })
        .collect();
    let slopes: Vec<Vec<[f64; 3]>> = (0..n)
        .map(|p| {
            if engine.grid.cell[p] > R::ZERO {
                weight_derivatives(
                    &engine.grid.centers,
                    &distances,
                    engine.grid.points[p],
                    owner[p],
                    Some(owner[p]),
                )
            } else {
                vec![]
            }
        })
        .collect();
    let c0 = -R::constant(fraction) * spin_weight;
    let half = R::constant(0.5);
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    let mut value = vec![R::ZERO; n];
    let mut moved = vec![[R::ZERO; 3]; n];
    for x in orbitals {
        let k = x.ncols();
        if k == 0 {
            continue;
        }
        let xt = x.transpose();
        let chi = real_product(&xt, &engine.phi);
        let dchi: Vec<DMatrix<R>> = (0..3).map(|a| real_product(&xt, &engine.dphi[a])).collect();
        let mut t = DMatrix::<R>::zeros(k, n);
        let mut rho = vec![R::ZERO; n];
        for i in 0..k {
            for j in 0..=i {
                for g in 0..n {
                    rho[g] = chi[(i, g)] * chi[(j, g)];
                }
                let (_, mean) = engine.hartree_symmetric_with(&rho, kernel)?;
                let fields = hartree::atom_gradients_with(&engine.grid, engine.lmax, &rho, kernel)?;
                let pair = if i == j { R::ONE } else { R::constant(2.) };
                let cc = c0 * pair;
                for g in 0..n {
                    t[(i, g)] += mean[g] * chi[(j, g)];
                    if i != j {
                        t[(j, g)] += mean[g] * chi[(i, g)];
                    }
                    let w = weights[g];
                    value[g] += cc * rho[g] * mean[g];
                    for a in 0..3 {
                        let slope = dchi[a][(i, g)] * chi[(j, g)] + chi[(i, g)] * dchi[a][(j, g)];
                        let mut field = R::ZERO;
                        for atom_field in &fields {
                            field += atom_field[g][a];
                        }
                        moved[g][a] += cc * (mean[g] * slope + half * rho[g] * field);
                        for (b, atom_field) in fields.iter().enumerate() {
                            grid_term[3 * b + a] -= cc * half * w * rho[g] * atom_field[g][a];
                        }
                    }
                }
            }
        }
        // The orbitals move with their atoms: dE = 2 c0 sum_i int w T_i dchi_i, dchi_i = -sum_a X_ai
        // grad phi_a . dR.
        let mut weighted = t;
        for (g, mut column) in weighted.column_iter_mut().enumerate() {
            column *= weights[g];
        }
        let wt = weighted.transpose();
        for a in 0..3 {
            let product = real_product(&engine.dphi[a], &wt);
            for (index, orbital) in basis.orbitals.iter().enumerate() {
                let mut sum = R::ZERO;
                for i in 0..k {
                    sum += x[(index, i)] * product[(index, i)];
                }
                pulay[3 * orbital.atom + a] -= R::constant(2.) * c0 * sum;
            }
        }
    }
    for g in 0..n {
        for a in 0..3 {
            grid_term[3 * owner[g] + a] += weights[g] * moved[g][a];
        }
        for (b, d) in slopes[g].iter().enumerate() {
            for a in 0..3 {
                grid_term[3 * b + a] += w0[g] * R::constant(d[a]) * value[g];
            }
        }
    }
    Ok((pulay, grid_term))
}
