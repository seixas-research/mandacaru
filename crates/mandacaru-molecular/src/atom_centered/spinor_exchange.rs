//! The nuclear gradient of the exact exchange of a spinor state on the atom-centered grid.
//!
//! The exchange energy of the occupied spinors `psi_i = (u_i, v_i)` is `-f/2 sum_ij (rho_ij|rho_ji)`
//! with the complex pair density `rho_ij = u_i^* u_j + v_i^* v_j`. With `u = x_u + i y_u` and
//! `v = x_d + i y_d` (four real functions per spinor, the components `0..4` in this order), `(rho_ij|
//! rho_ji) = (R_ij|R_ij) + (I_ij|I_ij)` with the real pair densities
//! `R_ij = sum_c chi^c_i chi^c_j` and `I_ij = chi^0_i chi^2_j - chi^2_i chi^0_j + chi^1_i chi^3_j -
//! chi^3_i chi^1_j`, so the energy is a sum of Hartree energies `-f sum_ij E_H[R_ij] + E_H[I_ij]` and
//! the terms are those of [`super::exchange`] with the pair densities of the real components: the
//! potential of each pair density (the mean of the multipole map and its adjoint) gives the
//! orbital-motion terms and its field the grid terms.
use super::engine::Engine;
use super::exchange_sweep::Sweep;
use super::groups::Wedge;
use mandacaru_basis::Basis;
use mandacaru_math::{gemm::real_product, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;

/// The orbital-motion (Pulay) and grid terms of the spinor exchange gradient, `3 * atoms` values
/// each. `components` are, in the atomic basis (`m x occupied`) and scaled by the square root of
/// the occupation, the real part of the up block, of the down block, and the imaginary parts of
/// the up and down blocks of the occupied spinors; `omega` is zero for the Coulomb kernel. With
/// the `wedge` of a state invariant under the group (its four channel densities and their
/// imaginary parts), the points swept are one of each orbit and the per-atom sums are completed
/// by the group average. With `split > 0` only the pairs of one spinor from the first `split`
/// and one from the rest are summed: the cross term `2 Q(A, B)` of the two sets joined as columns.
pub fn spinor_exchange_gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    components: &[DMatrix<R>; 4],
    fraction: f64,
    omega: f64,
    wedge: Option<&Wedge<R>>,
    split: usize,
) -> Result<(Vec<R>, Vec<R>)> {
    let n = engine.grid.len();
    let atoms = engine.grid.centers.len();
    let k = components[0].ncols();
    let kernel = (omega > 0.).then(|| engine.kernel(omega));
    let kernel = kernel.as_deref();
    let sweep = Sweep::new(engine, wedge);
    let np = sweep.points.len();
    let whole = wedge.is_none();
    let (owner, w0, slopes) = sweep.partition(engine);
    // As in the collinear exchange sweep: float32 drops the owner atom's own terms.
    let cancel_own = std::mem::size_of::<R>() == 4;
    let c0 = -R::constant(fraction);
    let half = R::constant(0.5);
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    if k == 0 {
        return Ok((pulay, grid_term));
    }
    let transposed: Vec<DMatrix<R>> = components.iter().map(|x| x.transpose()).collect();
    // chi[c][(i, g)] and its gradient dchi[c][a][(i, g)] at the swept points.
    let chi: Vec<DMatrix<R>> = transposed
        .iter()
        .map(|xt| real_product(xt, sweep.phi))
        .collect();
    // The orbitals on the whole grid (the pair densities' moments need every point).
    let chi_whole: Option<Vec<DMatrix<R>>> = (!whole).then(|| {
        transposed
            .iter()
            .map(|xt| real_product(xt, engine.phi()))
            .collect()
    });
    let full = chi_whole.as_ref().unwrap_or(&chi);
    let dchi: Vec<Vec<DMatrix<R>>> = transposed
        .iter()
        .map(|xt| (0..3).map(|a| real_product(xt, &sweep.dphi[a])).collect())
        .collect();
    let mut t: Vec<DMatrix<R>> = (0..4).map(|_| DMatrix::<R>::zeros(k, np)).collect();
    let mut value = vec![R::ZERO; np];
    let mut moved = vec![[R::ZERO; 3]; np];
    // The pair density of the form: (a, b) component pairs with their sign.
    let real_form: [(usize, usize, f64); 4] = [(0, 0, 1.), (1, 1, 1.), (2, 2, 1.), (3, 3, 1.)];
    let imaginary_form: [(usize, usize, f64); 4] =
        [(0, 2, 1.), (2, 0, -1.), (1, 3, 1.), (3, 1, -1.)];
    let mut rho = vec![R::ZERO; n];
    for i in 0..k {
        for j in 0..=i {
            if split > 0 && !(i >= split && j < split) {
                continue;
            }
            for (imaginary, form) in [(false, &real_form), (true, &imaginary_form)] {
                if imaginary && i == j {
                    continue;
                }
                for (g, slot) in rho.iter_mut().enumerate() {
                    let mut sum = R::ZERO;
                    for &(a, b, s) in form {
                        sum += R::constant(s) * full[a][(i, g)] * full[b][(j, g)];
                    }
                    *slot = sum;
                }
                let (mean, fields) = sweep.mean_and_fields(engine, &rho, kernel)?;
                let pair = if i == j { R::ONE } else { R::constant(2.) };
                let cc = c0 * pair;
                for g in 0..np {
                    // The ordered pair (i, j) gives T^a_i += s mean_ij chi^b_j, the transposed pair
                    // (j, i) T^a_j += s mean_ji chi^b_i with rho_ji = +-rho_ij.
                    for &(a, b, s) in form {
                        let s = R::constant(s);
                        t[a][(i, g)] += s * mean[g] * chi[b][(j, g)];
                        if i != j {
                            let sign = if imaginary { -R::ONE } else { R::ONE };
                            t[a][(j, g)] += sign * s * mean[g] * chi[b][(i, g)];
                        }
                    }
                    let w = sweep.weight[g];
                    let r = rho[sweep.points[g]];
                    value[g] += cc * r * mean[g];
                    for a in 0..3 {
                        let mut slope = R::ZERO;
                        for &(p, q, s) in form {
                            slope += R::constant(s)
                                * (dchi[p][a][(i, g)] * chi[q][(j, g)]
                                    + chi[p][(i, g)] * dchi[q][a][(j, g)]);
                        }
                        let mut field = R::ZERO;
                        for (b, atom_field) in fields.iter().enumerate() {
                            if !(cancel_own && b == owner[g]) {
                                field += atom_field[g][a];
                            }
                        }
                        moved[g][a] += if cancel_own {
                            cc * half * r * field
                        } else {
                            cc * (mean[g] * slope + half * r * field)
                        };
                        for (b, atom_field) in fields.iter().enumerate() {
                            if !(cancel_own && b == owner[g]) {
                                grid_term[3 * b + a] -= cc * half * w * r * atom_field[g][a];
                            }
                        }
                    }
                }
            }
        }
    }
    // The orbitals move with their atoms: dE = 2 c0 sum_c sum_i int w T^c_i dchi^c_i, dchi^c_i =
    // -sum_a X^c_ai grad phi_a . dR.
    for c in 0..4 {
        if cancel_own {
            super::exchange::own_free_motion(
                basis,
                &sweep,
                &owner,
                &real_product(&components[c], &t[c]),
                R::constant(2.) * c0,
                &mut moved,
                &mut pulay,
            );
            continue;
        }
        let mut weighted = std::mem::replace(&mut t[c], DMatrix::<R>::zeros(0, 0));
        for (g, mut column) in weighted.column_iter_mut().enumerate() {
            column *= sweep.weight[g];
        }
        let wt = weighted.transpose();
        for a in 0..3 {
            let product = real_product(&sweep.dphi[a], &wt);
            for (index, orbital) in basis.orbitals.iter().enumerate() {
                let mut sum = R::ZERO;
                for i in 0..k {
                    sum += components[c][(index, i)] * product[(index, i)];
                }
                pulay[3 * orbital.atom + a] -= R::constant(2.) * c0 * sum;
            }
        }
    }
    for g in 0..np {
        for a in 0..3 {
            grid_term[3 * owner[g] + a] += sweep.weight[g] * moved[g][a];
        }
        for (b, d) in slopes[g].iter().enumerate() {
            for a in 0..3 {
                grid_term[3 * b + a] += w0[g] * R::constant(d[a]) * value[g];
            }
        }
    }
    sweep.complete(engine, &mut pulay);
    sweep.complete(engine, &mut grid_term);
    Ok((pulay, grid_term))
}
