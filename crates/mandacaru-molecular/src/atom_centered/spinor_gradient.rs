//! The nuclear gradient of a converged spinor (noncollinear) Kohn-Sham state on the atom-centered
//! grid of an all-electron molecule.
//!
//! The collinear gradient of [`super::gradient`] differentiates the energy at fixed AO spin
//! densities; here the four Pauli channels `P_c = L Re(D_c) L^T` (charge and magnetization) take
//! the place of the two spins. The charge channel carries the kinetic energy (scalar-relativistic
//! kernel included), the nuclear attraction and the Hartree energy; all four carry the
//! exchange-correlation potentials and fluxes of the noncollinear reduction
//! ([`super::spinor::xc_point_fields`]), whose product-rule terms are those of the collinear
//! branch. The overlap term uses the spin-traced `W = 1/2 (D F + F D)` of the full Fock.
//!
//! The spin-orbit energy `sum_c sum_ab A_c,ab Im(P_c)_ba`, `A_c,ab = int phi_a (grad K x grad
//! phi_b)_c`, is differentiated through the orbitals (first and second derivatives), through the
//! motion of the quadrature points and weights, and through `grad K` itself, which follows each
//! atom's free-atom potential (its Hessian, [`Engine::zora_hessians`]) and the kernel.
use super::engine::Engine;
use super::partition::pair_distances;
use super::spinor::{evaluate, one_body, xc_point_fields, XcFields};
use crate::{invalid, real::MolecularReal, scf::MeanField, MolecularIntegrals};
use mandacaru_basis::{zora_kernel_slope, Basis, TWO_C2};
use mandacaru_math::{gemm::real_product, Result};
use mandacaru_models::{noncollinear, spin::SpinRep};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;

/// Points whose orbital second derivatives are held at once.
const CHUNK: usize = 2048;

/// The slot of the symmetric second derivative `(i, j)` among six.
fn slot(i: usize, j: usize) -> usize {
    let (i, j) = if i <= j { (i, j) } else { (j, i) };
    [[0, 1, 2], [1, 3, 4], [2, 4, 5]][i][j]
}

/// The Levi-Civita triples `(c, i, j, sign)` of `(K x v)_c = eps_cij K_i v_j`.
const CROSS: [(usize, usize, usize, f64); 6] = [
    (0, 1, 2, 1.),
    (1, 2, 0, 1.),
    (2, 0, 1, 1.),
    (0, 2, 1, -1.),
    (1, 0, 2, -1.),
    (2, 1, 0, -1.),
];

/// What a spinor gradient differentiates: the four AO Pauli densities, the three antisymmetric
/// imaginary parts of the magnetization densities (for the spin-orbit term of a relativistic
/// basis) and the spin-traced energy-weighted density.
pub(crate) struct SpinorDensities<R> {
    pub pauli: Vec<DMatrix<R>>,
    pub imaginary: Vec<DMatrix<R>>,
    pub weighted: DMatrix<R>,
}

/// `(Hellmann-Feynman, Pulay, grid)` terms of the gradient (Hartree per Bohr, three per atom).
pub(crate) fn spinor_terms<R: MolecularReal>(
    engine: &Engine<R>,
    basis: &Basis,
    functional: &str,
    densities: &SpinorDensities<R>,
    given: Option<&XcFields<R>>,
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    spinor_terms_with(engine, basis, functional, densities, given, true)
}

/// [`spinor_terms`], without the grid's Coulomb (Hartree) terms when `coulomb` is false (a
/// Hartree-Fock state of fitted integrals takes the fit's).
fn spinor_terms_with<R: MolecularReal>(
    engine: &Engine<R>,
    basis: &Basis,
    functional: &str,
    densities: &SpinorDensities<R>,
    given: Option<&XcFields<R>>,
    coulomb: bool,
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    let definition = mandacaru_models::functional(functional)?.semilocal;
    let gradient = definition.gradient();
    let n = engine.grid.len();
    let m = engine.m();
    let atoms = engine.grid.centers.len();
    let ao = &densities.pauli;
    let weights = &engine.grid.weight;
    let relativistic = !engine.kernel.is_empty();
    let two = R::constant(2.);
    let half = R::constant(0.5);
    // The charge and the Hartree and nuclear potentials.
    let rho_total = engine.density(&ao[0]);
    // The density the grid's Hartree potential and fields are taken of.
    let hartree_density = if coulomb {
        rho_total.clone()
    } else {
        vec![R::ZERO; n]
    };
    let hartree = engine.hartree_symmetric(&hartree_density)?.1;
    let external = engine.nuclear_potential();
    // The four channel densities and their gradients, and the exchange-correlation fields.
    // A state invariant under the point group of the grid sweeps the orbit representatives with
    // their orbit weights; the forces are then averaged over the group (below).
    // Fields given by the caller (a point of a curve of the density, for an excited state) are
    // swept on the whole grid.
    let wedge = if given.is_some() {
        None
    } else {
        engine.symmetric_wedge_gradient(ao, &densities.imaginary, &densities.weighted)
    };
    let meta = definition.meta();
    let (rho, slope, tau) = if wedge.is_some() {
        (vec![], vec![], vec![])
    } else {
        let (r, s, t, _) = engine.eval_density_fields(None, ao, gradient, meta, &[]);
        (r, s, t)
    };
    let computed = if given.is_some() {
        None
    } else {
        Some(match wedge {
            None => xc_point_fields(engine, functional, gradient, &rho, &slope, &tau)?,
            Some(wedge) => {
                // The fields at the representatives, placed at their grid indices (the other points
                // are never read).
                let on = engine.spinor_xc_fields_in(wedge, functional, ao)?;
                let place = |values: &[R]| -> Vec<R> {
                    let mut full = vec![R::ZERO; n];
                    for (q, &p) in wedge.rep.iter().enumerate() {
                        full[p] = values[q];
                    }
                    full
                };
                XcFields {
                    energy: on.energy,
                    density: place(&on.density),
                    potential: on.potential.iter().map(|v| place(v)).collect(),
                    flux: on
                        .flux
                        .iter()
                        .map(|f| {
                            std::array::from_fn(|i| if gradient { place(&f[i]) } else { vec![] })
                        })
                        .collect(),
                    tau: on.tau.iter().map(|v| place(v)).collect(),
                }
            }
        })
    };
    let xc = given
        .or(computed.as_ref())
        .ok_or_else(|| invalid("the exchange-correlation fields are missing"))?;
    let (pts, wt): (Vec<usize>, Vec<R>) = match wedge {
        None => ((0..n).collect(), engine.grid.weight.clone()),
        Some(wedge) => {
            let mut wt = vec![R::ZERO; n];
            for (q, &p) in wedge.rep.iter().enumerate() {
                wt[p] = wedge.orbit_weight[q];
            }
            (wedge.rep.clone(), wt)
        }
    };
    let (scalar, vector, eps) = (&xc.potential, &xc.flux, &xc.density);
    // As in the collinear sweep: a point moves with its owner atom, so the terms of the owner's own
    // nucleus, functions, kernel, spin-orbit potential and field cancel exactly between the two
    // derivative accumulators. float32 drops them; float64 keeps both sums.
    let cancel_own = std::mem::size_of::<R>() == 4;
    let mut owners = vec![0usize; n];
    for (ia, atom) in engine.grid.atoms.iter().enumerate() {
        let end = (atom.first + atom.count).min(n);
        owners[atom.first..end].fill(ia);
    }
    let owner_of = |g: usize| -> usize { owners[g] };
    // Hellmann-Feynman: the charge against the derivative of -Z/|r - R| with respect to R.
    let hellmann_feynman: Vec<R> = (0..atoms)
        .into_par_iter()
        .flat_map_iter(|b| {
            let center = engine.grid.centers[b];
            let z = engine.charges[b];
            let mut acc = [R::ZERO; 3];
            for k in 0..3 {
                acc[k] = mandacaru_models::grid_xc::chunked_sum((0..n).map(|g| {
                    if cancel_own && owners[g] == b {
                        return R::ZERO;
                    }
                    let p = engine.grid.points[g];
                    let d = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                    let r3 = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).powf(1.5);
                    -R::constant(z * d[k] / r3) * rho_total[g] * weights[g]
                }));
            }
            acc
        })
        .collect();
    // Stream per-atom multipole fields block-by-block instead of materializing an O(N_a * N_g) array.
    let fields =
        super::hartree::AtomFields::new(&engine.grid, engine.lmax, &hartree_density, None)?;
    let mut moving = vec![[R::ZERO; 3]; m];
    let mut overlap = vec![[R::ZERO; 3]; m];
    let mut so_moving = vec![[R::ZERO; 3]; m];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    let distances = pair_distances(&engine.grid.centers);
    let mut w_scratch = super::partition::WeightScratch::with_kind(
        &distances,
        &engine.grid.numbers,
        engine.grid.partition,
    );
    // G_c[a, b] = Im(P_c)_ba: the spin-orbit energy is `sum_c tr(G_c^T A_c)` of the antisymmetric
    // matrices `A_c` of the operator.
    let g_mats: Vec<DMatrix<R>> = densities.imaginary.iter().map(|i| i.transpose()).collect();
    let spin_orbit = relativistic && g_mats.len() == 3;
    let scale = 0.5 / TWO_C2;
    let mut first = 0;
    let total = pts.len();
    while first < total {
        let count = CHUNK.min(total - first);
        let chunk = &pts[first..first + count];
        let (phi, dphi_opt) = engine.eval_dense_chunk(chunk, true);
        let dphi = dphi_opt.expect("gradients requested");
        let c_total = real_product(&ao[0], &phi);
        let hessian_rows: Vec<Vec<[R; 6]>> = chunk
            .par_iter()
            .map(|&g| {
                let point = engine.grid.points[g].map(R::constant);
                basis
                    .orbitals
                    .iter()
                    .map(|orbital| {
                        let (_, h) = orbital.derivatives_in(point).ok_or_else(|| {
                            invalid(
                                "the second derivatives of this basis function are not available",
                            )
                        })?;
                        Ok([h[0][0], h[0][1], h[0][2], h[1][1], h[1][2], h[2][2]])
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut hessian: Vec<DMatrix<R>> = (0..6).map(|_| DMatrix::<R>::zeros(m, count)).collect();
        for (g, row) in hessian_rows.iter().enumerate() {
            for (a, h) in row.iter().enumerate() {
                for s in 0..6 {
                    hessian[s][(a, g)] = h[s];
                }
            }
        }
        let w_phi = real_product(&densities.weighted, &phi);
        let mut f_value = vec![R::ZERO; count];
        let mut f_grad = vec![[R::ZERO; 3]; count];
        let atom_slopes: Vec<Vec<[f64; 3]>> = if relativistic {
            (0..count)
                .map(|g| engine.zora_gradients(chunk[g]))
                .collect()
        } else {
            vec![]
        };
        let mut kinetic_sum = vec![R::ZERO; count];
        for c in 0..4 {
            let cm = real_product(&ao[c], &phi);
            let cd: Vec<DMatrix<R>> = (0..3).map(|i| real_product(&ao[c], &dphi[i])).collect();
            let charge = c == 0;
            for g in 0..count {
                let point = chunk[g];
                let owner = owner_of(point);
                let own = |atom: usize| cancel_own && atom == owner;
                let u = if charge {
                    external[point] + hartree[point] + scalar[c][point]
                } else {
                    scalar[c][point]
                };
                let w = wt[point];
                let v: [R; 3] = if vector[c][0].is_empty() {
                    [R::ZERO; 3]
                } else {
                    [
                        vector[c][0][point],
                        vector[c][1][point],
                        vector[c][2][point],
                    ]
                };
                // The kinetic-density potential of a meta-GGA joins the kinetic kernel.
                let vt = if meta { xc.tau[c][point] } else { R::ZERO };
                let kg = if !charge {
                    R::ZERO
                } else if relativistic {
                    engine.kernel[point]
                } else {
                    R::ONE
                };
                let (mut rho_s, mut tau_s) = (R::ZERO, R::ZERO);
                let mut gtau = [R::ZERO; 3];
                let mut grho = [R::ZERO; 3];
                let mut hrho = [[R::ZERO; 3]; 3];
                for a in 0..m {
                    let ca = cm[(a, g)];
                    rho_s += phi[(a, g)] * ca;
                    for k in 0..3 {
                        let dk = dphi[k][(a, g)];
                        let cdk = cd[k][(a, g)];
                        tau_s += half * dk * cdk;
                        grho[k] += two * dk * ca;
                        for i in 0..3 {
                            let h = hessian[slot(k, i)][(a, g)];
                            gtau[k] += h * cd[i][(a, g)];
                            hrho[k][i] += two * (h * ca + dphi[i][(a, g)] * cdk);
                        }
                    }
                }
                if charge {
                    let vn = external[point];
                    let point_xyz = engine.grid.points[point];
                    let mut gvn = [0.; 3];
                    for (b, (center, &z)) in
                        engine.grid.centers.iter().zip(&engine.charges).enumerate()
                    {
                        if own(b) {
                            continue;
                        }
                        let dv: [f64; 3] = std::array::from_fn(|k| point_xyz[k] - center[k]);
                        let r3 = dv.iter().map(|x| x * x).sum::<f64>().powf(1.5);
                        for k in 0..3 {
                            gvn[k] += z * dv[k] / r3;
                        }
                    }
                    f_value[g] += kg * tau_s + vn * rho_s;
                    kinetic_sum[g] += tau_s;
                    for k in 0..3 {
                        // float32 takes the orbitals' part from the other atoms' functions, in
                        // the loop below.
                        let mut t = if cancel_own {
                            rho_s * R::constant(gvn[k])
                        } else {
                            gtau[k] * (kg + vt)
                                + (vn + scalar[c][point]) * grho[k]
                                + rho_s * R::constant(gvn[k])
                        };
                        if !cancel_own {
                            for i in 0..3 {
                                t += v[i] * hrho[k][i];
                            }
                        }
                        if relativistic {
                            let slope_k = zora_kernel_slope(kg.report());
                            let sum: f64 = atom_slopes[g]
                                .iter()
                                .enumerate()
                                .filter(|(b, _)| !own(*b))
                                .map(|(_, d)| d[k])
                                .sum();
                            t += tau_s * R::constant(slope_k * sum);
                        }
                        f_grad[g][k] += t;
                    }
                } else if !cancel_own {
                    for k in 0..3 {
                        let mut t = scalar[c][point] * grho[k] + gtau[k] * vt;
                        for i in 0..3 {
                            t += v[i] * hrho[k][i];
                        }
                        f_grad[g][k] += t;
                    }
                }
                for a in 0..m {
                    if own(basis.orbitals[a].atom) {
                        continue;
                    }
                    let ca = cm[(a, g)];
                    let cda = [cd[0][(a, g)], cd[1][(a, g)], cd[2][(a, g)]];
                    let first_part = u * ca + v[0] * cda[0] + v[1] * cda[1] + v[2] * cda[2];
                    for k in 0..3 {
                        let mut sum = dphi[k][(a, g)] * first_part;
                        for i in 0..3 {
                            sum += hessian[slot(k, i)][(a, g)]
                                * (v[i] * ca + half * (kg + vt) * cda[i]);
                        }
                        moving[a][k] += w * sum;
                        if cancel_own {
                            f_grad[g][k] += two * sum;
                        }
                    }
                }
            }
        }
        // The spin-orbit energy and its derivatives.
        if spin_orbit {
            // X[c][j] = G_c dphi_j and Z[c] = G_c phi (m x count).
            let x: Vec<Vec<DMatrix<R>>> = g_mats
                .iter()
                .map(|gm| (0..3).map(|j| real_product(gm, &dphi[j])).collect())
                .collect();
            let z: Vec<DMatrix<R>> = g_mats.iter().map(|gm| real_product(gm, &phi)).collect();
            let kernel_of = |g: usize| engine.kernel[chunk[g]].report();
            let per_point: Vec<(Vec<[[f64; 3]; 3]>, [f64; 3], [[f64; 3]; 3])> = (0..count)
                .into_par_iter()
                .map(|g| {
                    let k = kernel_of(g);
                    let gradients = engine.zora_gradients(chunk[g]);
                    let hessians = engine.zora_hessians(chunk[g]);
                    let mut gv = [0.; 3];
                    let mut hv = [[0.; 3]; 3];
                    for (d, h) in gradients.iter().zip(&hessians) {
                        for i in 0..3 {
                            gv[i] += d[i];
                            for j in 0..3 {
                                hv[i][j] += h[i][j];
                            }
                        }
                    }
                    let k2 = k * k;
                    let k3 = k2 * k;
                    // K_i = s k^2 grad_i V; d_j K_i = s (2 k^3 / 2c^2 gV_i gV_j + k^2 H_ij).
                    let big_k: [f64; 3] = std::array::from_fn(|i| scale * k2 * gv[i]);
                    let dk: [[f64; 3]; 3] = std::array::from_fn(|i| {
                        std::array::from_fn(|j| {
                            scale * (2. * k3 / TWO_C2 * gv[i] * gv[j] + k2 * hv[i][j])
                        })
                    });
                    // dK_i / dR_b,j = -s (2 k^3 / 2c^2 gV_i g_b,j + k^2 H_b,ij), per atom.
                    let per_atom: Vec<[[f64; 3]; 3]> = gradients
                        .iter()
                        .zip(&hessians)
                        .map(|(d, h)| {
                            std::array::from_fn(|i| {
                                std::array::from_fn(|j| {
                                    -scale * (2. * k3 / TWO_C2 * gv[i] * d[j] + k2 * h[i][j])
                                })
                            })
                        })
                        .collect();
                    (per_atom, big_k, dk)
                })
                .collect();
            for g in 0..count {
                let (per_atom, big_k, dk) = &per_point[g];
                let w = wt[chunk[g]];
                let big_k = big_k.map(R::constant);
                let owner = owner_of(chunk[g]);
                let own = |atom: usize| cancel_own && atom == owner;
                // q[c][j] = phi . X[c][j].
                let mut q = [[R::ZERO; 3]; 3];
                for c in 0..3 {
                    for j in 0..3 {
                        q[c][j] = phi.column(g).dot(&x[c][j].column(g));
                    }
                }
                let mut f_so = R::ZERO;
                for &(c, i, j, sign) in &CROSS {
                    f_so += R::constant(sign) * big_k[i] * q[c][j];
                }
                f_value[g] += f_so;
                for k in 0..3 {
                    let mut t = R::ZERO;
                    for &(c, i, j, sign) in &CROSS {
                        // The potential's own gradient at the point: in float32 the other atoms'
                        // part of it (the whole is minus the sum of the per-atom derivatives).
                        let slope = if cancel_own {
                            -per_atom
                                .iter()
                                .enumerate()
                                .filter(|(b, _)| !own(*b))
                                .map(|(_, d)| d[i][k])
                                .sum::<f64>()
                        } else {
                            dk[i][k]
                        };
                        let mut inner = R::constant(slope) * q[c][j];
                        for a in 0..m {
                            if own(basis.orbitals[a].atom) {
                                continue;
                            }
                            inner += big_k[i]
                                * (dphi[k][(a, g)] * x[c][j][(a, g)]
                                    - z[c][(a, g)] * hessian[slot(k, j)][(a, g)]);
                        }
                        t += R::constant(sign) * inner;
                    }
                    f_grad[g][k] += t;
                }
                // The orbitals' motion with their atoms (first and second derivatives).
                for a in 0..m {
                    if own(basis.orbitals[a].atom) {
                        continue;
                    }
                    for k in 0..3 {
                        let mut t = R::ZERO;
                        for &(c, i, j, sign) in &CROSS {
                            t += R::constant(sign)
                                * big_k[i]
                                * (z[c][(a, g)] * hessian[slot(k, j)][(a, g)]
                                    - dphi[k][(a, g)] * x[c][j][(a, g)]);
                        }
                        so_moving[a][k] += w * t;
                    }
                }
                // The potential follows each atom.
                for (b, d) in per_atom.iter().enumerate().filter(|(b, _)| !own(*b)) {
                    for k in 0..3 {
                        let mut t = R::ZERO;
                        for &(c, i, j, sign) in &CROSS {
                            t += R::constant(sign * d[i][k]) * q[c][j];
                        }
                        grid_term[3 * b + k] += w * t;
                    }
                }
            }
        }
        let mut block_fields = vec![[R::ZERO; 3]; count * atoms];
        block_fields
            .par_chunks_mut(atoms)
            .enumerate()
            .for_each_init(
                || fields.scratch(),
                |scratch, (g, row)| {
                    for (b, field) in row.iter_mut().enumerate() {
                        *field = fields.gradient(&engine.grid, b, chunk[g], scratch);
                    }
                },
            );
        for g in 0..count {
            let w = wt[chunk[g]];
            let (mut rho_w, mut grad_w) = (R::ZERO, [R::ZERO; 3]);
            let owner = owner_of(chunk[g]);
            let own = |atom: usize| cancel_own && atom == owner;
            for a in 0..m {
                rho_w += phi[(a, g)] * w_phi[(a, g)];
                if own(basis.orbitals[a].atom) {
                    continue;
                }
                for k in 0..3 {
                    overlap[a][k] += w * dphi[k][(a, g)] * w_phi[(a, g)];
                    grad_w[k] += two * dphi[k][(a, g)] * w_phi[(a, g)];
                }
            }
            let p = chunk[g];
            let cell = engine.grid.cell[p];
            f_value[g] += eps[p] - rho_w + rho_total[p] * hartree[p];
            let mut grad_rho = [R::ZERO; 3];
            for a in 0..m {
                for k in 0..3 {
                    grad_rho[k] += two * dphi[k][(a, g)] * c_total[(a, g)];
                }
            }
            let at_point = &block_fields[g * atoms..(g + 1) * atoms];
            for k in 0..3 {
                let mut field = R::ZERO;
                for (b, atom_field) in at_point.iter().enumerate() {
                    if !own(b) {
                        field += atom_field[k];
                    }
                }
                // (The Hartree potential's part of the orbitals is in the float32 loop above.)
                f_grad[g][k] += if cancel_own {
                    half * rho_total[p] * field
                } else {
                    hartree[p] * grad_rho[k] + half * rho_total[p] * field
                };
                for (b, atom_field) in at_point.iter().enumerate() {
                    if !own(b) {
                        grid_term[3 * b + k] -= half * w * rho_total[p] * atom_field[k];
                    }
                }
            }
            for k in 0..3 {
                f_grad[g][k] -= grad_w[k];
            }
            if relativistic {
                let slope_k = zora_kernel_slope(engine.kernel[p].report());
                for (b, d) in atom_slopes[g].iter().enumerate().filter(|(b, _)| !own(*b)) {
                    for k in 0..3 {
                        grid_term[3 * b + k] -= w * kinetic_sum[g] * R::constant(slope_k * d[k]);
                    }
                }
            }
            if cell >= R::TINY
                && super::partition::weight_derivatives_into(
                    &engine.grid.centers,
                    &distances,
                    engine.grid.points[p],
                    owner,
                    Some(owner),
                    &mut w_scratch,
                )
            {
                let w0 = if wedge.is_some() {
                    w / cell
                } else {
                    engine.grid.weight_over_cell(p)
                };
                for (b, d) in w_scratch.values().iter().enumerate() {
                    for k in 0..3 {
                        grid_term[3 * b + k] += w0 * R::constant(d[k]) * f_value[g];
                    }
                }
            }
            for k in 0..3 {
                grid_term[3 * owner + k] += w * f_grad[g][k];
            }
        }
        first += count;
    }
    let mut pulay = vec![R::ZERO; 3 * atoms];
    for (a, orbital) in basis.orbitals.iter().enumerate() {
        for k in 0..3 {
            pulay[3 * orbital.atom + k] += two * (overlap[a][k] - moving[a][k]) + so_moving[a][k];
        }
    }
    if let Some(wedge) = wedge {
        engine.average_over_group(wedge, &mut pulay);
        engine.average_over_group(wedge, &mut grid_term);
    }
    Ok((hellmann_feynman, pulay, grid_term))
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The analytic gradient (Hartree per Bohr) of a converged spinor Kohn-Sham state of an
    /// all-electron molecule on the atom-centered grid, with the spin-orbit term of a
    /// scalar-relativistic basis.
    pub(crate) fn atomic_spinor_gradient(
        &self,
        state: &MeanField<R>,
    ) -> Result<crate::forces::Gradient<R>> {
        if state.method != SpinRep::Spinor {
            return Err(invalid("a spinor gradient needs a spinor state"));
        }
        // A generalized Hartree-Fock state is the functional `hf`: no semilocal part, all the
        // exchange.
        let name = state.functional.as_deref().unwrap_or("hf");
        let engine = self
            .atomic
            .as_ref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let d = state
            .densities
            .first()
            .ok_or_else(|| invalid("a spinor state holds one density"))?;
        let (m, l) = (self.m(), &self.lowdin);
        if d.shape() != (2 * m, 2 * m) {
            return Err(invalid("a spinor state holds one 2m x 2m density"));
        }
        let h = one_body(self)?;
        let mut evaluation = evaluate(self, &h, d, name)?;
        // A density-fitted Hartree-Fock state holds the fit's Coulomb term, not the grid's (a
        // Kohn-Sham state's is the grid's): the evaluation takes it, in the energy and the Fock
        // matrix.
        let fitted_coulomb = state.functional.is_none() && self.fitted();
        if fitted_coulomb {
            let part = noncollinear::component(d, m, 0).map(|v| v.re);
            let charge = (&part + part.transpose()) * R::constant(0.5);
            let (grid_energy, grid_matrix) = engine.coulomb(&(l * &charge * l.transpose()))?;
            let eri = self.grid_eri()?;
            let rank = eri
                .factor_count()
                .ok_or_else(|| invalid("the fit holds no factors"))?;
            let mut fit_matrix = DMatrix::<R>::zeros(m, m);
            for column in 0..rank {
                let factor = eri.factor(column);
                let weight = factor.dot(&charge);
                fit_matrix += factor * weight;
            }
            let on_grid = l.transpose() * grid_matrix * l;
            let delta = &fit_matrix - (&on_grid + on_grid.transpose()) * R::constant(0.5);
            for s in 0..2 {
                for a in 0..m {
                    for b in 0..m {
                        evaluation.fock[(s * m + a, s * m + b)] +=
                            Complex::new(delta[(a, b)], R::ZERO);
                    }
                }
            }
            evaluation.energy += R::constant(0.5) * fit_matrix.dot(&charge) - grid_energy;
        }
        // A Hartree-Fock state's Coulomb energy comes from the Cholesky factors of the pair matrix,
        // that of the evaluation from the multipole solver: they agree to the factorization.
        let floor = if state.functional.is_some() {
            1e-7
        } else {
            1e-5
        };
        let agreement = R::constant(floor)
            .larger(self.state_energy_resolution() * state.electronic_energy.mag().larger(R::ONE));
        if (evaluation.energy - state.electronic_energy).mag() > agreement {
            return Err(invalid(
                "the spinor state does not reproduce its energy on these integrals",
            ));
        }
        let half = R::constant(0.5);
        let symmetric = |x: &DMatrix<R>| (x + x.transpose()) * half;
        let pauli: Vec<DMatrix<R>> = (0..4)
            .map(|c| {
                let real = noncollinear::component(d, m, c).map(|v| v.re);
                l * symmetric(&real) * l.transpose()
            })
            .collect();
        let imaginary: Vec<DMatrix<R>> = (1..4)
            .map(|c| {
                let part = noncollinear::component(d, m, c).map(|v| v.im);
                l * ((&part - part.transpose()) * half) * l.transpose()
            })
            .collect();
        let f = &evaluation.fock;
        let df = (d * f + f * d) * Complex::new(half, R::ZERO);
        let w = noncollinear::component(&df, m, 0).map(|v| v.re);
        let mut weighted = l * symmetric(&w) * l.transpose();
        // The shell occupations of +U move with the overlap at fixed AO density.
        if let Some(response) = self.atomic_hubbard_spinor_overlap_response(d)? {
            weighted -= response;
        }
        let densities = SpinorDensities {
            pauli,
            imaginary,
            weighted,
        };
        let (mut hf, mut pulay, mut grid_term) =
            spinor_terms_with(engine, &self.basis, name, &densities, None, !fitted_coulomb)?;
        if fitted_coulomb {
            let (coulomb_pulay, coulomb_grid) =
                crate::atom_centered::ri_gradient::fitted_coulomb_gradient(
                    &self.context,
                    engine,
                    &self.basis,
                    &[(R::ONE, densities.pauli[0].clone())],
                )?;
            for i in 0..pulay.len() {
                pulay[i] += coulomb_pulay[i];
                grid_term[i] += coulomb_grid[i];
            }
        }
        let (omega, fraction) = mandacaru_models::functional(name)?
            .screened_exchange
            .unwrap_or((0., 0.));
        if fraction != 0. {
            // The occupied spinors from the density: D = X X^dagger with the square roots of its
            // eigenvalues (any decomposition gives the same exchange).
            let (values, vectors) =
                mandacaru_math::linalg::eigen((d + d.adjoint()) * Complex::new(half, R::ZERO))?;
            let occupied: Vec<usize> = (0..values.len())
                .filter(|&i| values[i] > R::constant(1e-12))
                .collect();
            let block = |s: usize, part: fn(Complex<R>) -> R| {
                let x = DMatrix::<R>::from_fn(m, occupied.len(), |a, k| {
                    part(vectors[(s * m + a, occupied[k])]) * values[occupied[k]].sqrt()
                });
                l * x
            };
            let exchange_wedge = engine.symmetric_wedge_gradient(
                &densities.pauli,
                &densities.imaginary,
                &densities.weighted,
            );
            let components = [
                block(0, |c| c.re),
                block(1, |c| c.re),
                block(0, |c| c.im),
                block(1, |c| c.im),
            ];
            // Fitted integrals: the exchange of the energy is the fit's, so is its derivative.
            let (exchange_pulay, exchange_grid) = if self.fitted() {
                crate::atom_centered::ri_gradient::fitted_spinor_exchange_gradient(
                    &self.context,
                    engine,
                    &self.basis,
                    &components,
                    fraction,
                    omega,
                )?
            } else {
                super::spinor_exchange::spinor_exchange_gradient(
                    engine,
                    &self.basis,
                    &components,
                    fraction,
                    omega,
                    exchange_wedge,
                    0,
                )?
            };
            for i in 0..pulay.len() {
                pulay[i] += exchange_pulay[i];
                grid_term[i] += exchange_grid[i];
            }
        }
        // The rVV10 nonlocal correlation of the charge density, on its coarse rule.
        if let Some(b) = mandacaru_models::functional(name)?.nonlocal_b {
            let half_charge = &densities.pauli[0] * half;
            let (nonlocal_pulay, nonlocal_grid) = super::gradient::nonlocal_gradient(
                &*super::kohn_sham::nonlocal_engine(self)?,
                &self.basis,
                b,
                std::slice::from_ref(&half_charge),
            )?;
            for i in 0..pulay.len() {
                pulay[i] += nonlocal_pulay[i];
                grid_term[i] += nonlocal_grid[i];
            }
        }
        // The implicit solvent couples to the charge density alone.
        // A solvated Hartree-Fock state on its own integrals carries the solvent in its reaction
        // field.
        let solvent = self
            .solvent
            .as_ref()
            .or_else(|| self.reaction.as_ref().map(|r| &r.solvent));
        if let Some(solvent) = solvent {
            let half_charge = &densities.pauli[0] * half;
            if let Some([solvent_hf, solvent_pulay, solvent_grid]) = self.atomic_solvent_gradient(
                solvent,
                engine,
                std::slice::from_ref(&half_charge),
                &densities.pauli[0],
            )? {
                for i in 0..pulay.len() {
                    hf[i] += solvent_hf[i];
                    pulay[i] += solvent_pulay[i];
                    grid_term[i] += solvent_grid[i];
                }
            }
        }
        let atoms = self.geometry.numbers().len();
        let mut hellmann_feynman = self.context.allocate::<R>(3 * atoms)?;
        let mut pulay_buffer = self.context.allocate::<R>(3 * atoms)?;
        let mut total = self.context.allocate::<R>(3 * atoms)?;
        let mut grid_buffer = self.context.allocate::<R>(3 * atoms)?;
        grid_buffer
            .as_mut_slice()
            .copy_from_slice(&grid_term[..3 * atoms]);
        hellmann_feynman
            .as_mut_slice()
            .copy_from_slice(&hf[..3 * atoms]);
        pulay_buffer
            .as_mut_slice()
            .copy_from_slice(&pulay[..3 * atoms]);
        self.add_nuclear_repulsion_gradient(hellmann_feynman.as_mut_slice());
        for i in 0..3 * atoms {
            total.as_mut_slice()[i] = hellmann_feynman.as_slice()[i]
                + pulay_buffer.as_slice()[i]
                + grid_buffer.as_slice()[i];
        }
        if total.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite stationary gradient"));
        }
        Ok(crate::forces::Gradient {
            hellmann_feynman: Some(hellmann_feynman),
            pulay: Some(pulay_buffer),
            total,
            scheme: "Analytic-Hellmann-Feynman-Pulay",
            stationarity: None,
            terms: vec![("grid", grid_buffer)],
        })
    }
}

/// Atom-centered grid forces `(external/center, grid/pulay, grid/motion_and_partition)` for a
/// spinor `PAW-NAO` molecule (float64 only). Mirrors [`super::gradient::paw_grid_gradient`] for
/// the four real Pauli density matrices `ao` (`n`, `m_x`, `m_y`, `m_z`), smooth core fields in the
/// charge channel, external+compensation potential `u_ext`, multipole Hartree, noncollinear XC,
/// spin-traced energy-weighted overlap `weighted`, and partition-weight derivatives.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn paw_spinor_grid_gradient<R: MolecularReal>(
    engine: &Engine<R>,
    basis: &Basis,
    functional: &str,
    ao: &[DMatrix<R>],
    weighted: &DMatrix<R>,
    u_ext: &[R],
    g_ext_atom: &(impl Fn(usize, [f64; 3]) -> [f64; 3] + Sync),
    core_atom: &(impl Fn(usize, [f64; 3]) -> ([f64; 3], [[f64; 3]; 3], [f64; 3]) + Sync),
) -> Result<(Vec<R>, Vec<R>, Vec<R>)> {
    let n = engine.grid.len();
    let m = basis.orbitals.len();
    let atoms = engine.grid.centers.len();
    let two = R::constant(2.0);
    let half = R::constant(0.5);
    let weights = &engine.grid.weight;
    let rho_total = engine.density(&ao[0]);

    // Symmetrized multipole Hartree potential `v_H = 0.5 * (H rho + H^T rho)`.
    let mut v_map = vec![R::ZERO; n];
    super::hartree::potentials(&engine.grid, engine.lmax, &rho_total, 1, &mut v_map)?;
    let v_adj = super::hartree::adjoint_potential(&engine.grid, engine.lmax, &rho_total)?;
    let hartree: Vec<R> = v_map
        .iter()
        .zip(&v_adj)
        .map(|(&a, &b)| half * (a + b))
        .collect();

    // Noncollinear XC fields with smooth PAW core added to the total charge channel (`c = 0`).
    let kind = mandacaru_models::functional(functional)?.semilocal;
    let gradient = kind.gradient();
    let meta = kind.meta();
    let (mut rho, mut slope, mut tau, _) =
        engine.eval_density_fields(None, ao, gradient, meta, &[]);
    let mut rel_xc = false;
    if let Some(core) = &engine.paw_core {
        rel_xc = core.relativistic_exchange;
        for (dst, &src) in rho[0].iter_mut().zip(&core.rho) {
            *dst += src;
        }
        if gradient {
            for a in 0..3 {
                for (dst, &src) in slope[0][a].iter_mut().zip(&core.grho[a]) {
                    *dst += src;
                }
            }
        }
        if meta {
            for (dst, &src) in tau[0].iter_mut().zip(&core.tau) {
                *dst += src;
            }
        }
    }
    let xc = super::spinor::xc_point_fields_with(
        engine, functional, gradient, &rho, &slope, &tau, rel_xc,
    )?;
    let (scalar, vector, eps) = (&xc.potential, &xc.flux, &xc.density);

    let mut owners = vec![0usize; n];
    for (ia, atom) in engine.grid.atoms.iter().enumerate() {
        let end = (atom.first + atom.count).min(n);
        owners[atom.first..end].fill(ia);
    }

    let hellmann_feynman: Vec<R> = (0..atoms)
        .into_par_iter()
        .flat_map_iter(|b| {
            let mut acc = [R::ZERO; 3];
            for g in 0..n {
                let ge = g_ext_atom(b, engine.grid.points[g]);
                let fac = -rho_total[g] * weights[g];
                acc[0] += fac * R::constant(ge[0]);
                acc[1] += fac * R::constant(ge[1]);
                acc[2] += fac * R::constant(ge[2]);
            }
            acc
        })
        .collect();

    let fields = super::hartree::AtomFields::new(&engine.grid, engine.lmax, &rho_total, None)?;
    let mut moving = vec![[R::ZERO; 3]; m];
    let mut overlap = vec![[R::ZERO; 3]; m];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    let distances = pair_distances(&engine.grid.centers);
    let mut w_scratch = super::partition::WeightScratch::with_kind(
        &distances,
        &engine.grid.numbers,
        engine.grid.partition,
    );

    let mut first = 0;
    while first < n {
        let count = CHUNK.min(n - first);
        let pts: Vec<usize> = (first..first + count).collect();
        let (phi, dphi_opt) = engine.eval_dense_chunk(&pts, true);
        let dphi = dphi_opt.expect("gradients requested");
        let c_total = real_product(&ao[0], &phi);
        let hessian_rows: Vec<Vec<[R; 6]>> = (first..first + count)
            .into_par_iter()
            .map(|g| {
                let point = engine.grid.points[g].map(R::constant);
                basis
                    .orbitals
                    .iter()
                    .map(|orbital| {
                        let (_, h) = orbital.derivatives_in(point).ok_or_else(|| {
                            invalid(
                                "the second derivatives of this PAW-NAO basis function are not available",
                            )
                        })?;
                        Ok([h[0][0], h[0][1], h[0][2], h[1][1], h[1][2], h[2][2]])
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut hessian: Vec<DMatrix<R>> = (0..6).map(|_| DMatrix::<R>::zeros(m, count)).collect();
        for (g, row) in hessian_rows.iter().enumerate() {
            for (a, h) in row.iter().enumerate() {
                for s in 0..6 {
                    hessian[s][(a, g)] = h[s];
                }
            }
        }
        let w_phi = real_product(weighted, &phi);
        let mut f_value = vec![R::ZERO; count];
        let mut f_grad = vec![[R::ZERO; 3]; count];
        let g_ext_total: Vec<[R; 3]> = (0..count)
            .into_par_iter()
            .map(|g| {
                let pt = engine.grid.points[first + g];
                let mut sum = [0.0_f64; 3];
                for b in 0..atoms {
                    let ge = g_ext_atom(b, pt);
                    sum[0] += ge[0];
                    sum[1] += ge[1];
                    sum[2] += ge[2];
                }
                sum.map(R::constant)
            })
            .collect();

        for c in 0..4 {
            let cm = real_product(&ao[c], &phi);
            let cd: Vec<DMatrix<R>> = (0..3).map(|i| real_product(&ao[c], &dphi[i])).collect();
            let charge = c == 0;
            for g in 0..count {
                let point = first + g;
                let w = weights[point];
                let u = if charge {
                    u_ext[point] + hartree[point] + scalar[c][point]
                } else {
                    scalar[c][point]
                };
                let v = if vector[c][0].is_empty() {
                    [R::ZERO; 3]
                } else {
                    [
                        vector[c][0][point],
                        vector[c][1][point],
                        vector[c][2][point],
                    ]
                };
                let vt = if meta { xc.tau[c][point] } else { R::ZERO };
                let kg = if charge { R::ONE } else { R::ZERO };
                let (mut rho_c, mut tau_c) = (R::ZERO, R::ZERO);
                let mut gtau = [R::ZERO; 3];
                let mut grho = [R::ZERO; 3];
                let mut hrho = [[R::ZERO; 3]; 3];
                for a in 0..m {
                    let ca = cm[(a, g)];
                    rho_c += phi[(a, g)] * ca;
                    for k in 0..3 {
                        let dk = dphi[k][(a, g)];
                        let cdk = cd[k][(a, g)];
                        tau_c += half * dk * cdk;
                        grho[k] += two * dk * ca;
                        for i in 0..3 {
                            let h = hessian[slot(k, i)][(a, g)];
                            gtau[k] += h * cd[i][(a, g)];
                            hrho[k][i] += two * (h * ca + dphi[i][(a, g)] * cdk);
                        }
                    }
                }
                if charge {
                    let vn = u_ext[point];
                    let gvn = g_ext_total[g];
                    f_value[g] += tau_c + vn * rho_c;
                    for k in 0..3 {
                        f_grad[g][k] += vn * grho[k] + rho_c * gvn[k];
                    }
                }
                for k in 0..3 {
                    let mut t = gtau[k] * (kg + vt) + scalar[c][point] * grho[k];
                    for i in 0..3 {
                        t += v[i] * hrho[k][i];
                    }
                    f_grad[g][k] += t;
                }
                for a in 0..m {
                    let ca = cm[(a, g)];
                    let cda = [cd[0][(a, g)], cd[1][(a, g)], cd[2][(a, g)]];
                    let first_part = u * ca + v[0] * cda[0] + v[1] * cda[1] + v[2] * cda[2];
                    for k in 0..3 {
                        let mut sum = dphi[k][(a, g)] * first_part;
                        for i in 0..3 {
                            sum += hessian[slot(k, i)][(a, g)]
                                * (v[i] * ca + half * (kg + vt) * cda[i]);
                        }
                        moving[a][k] += w * sum;
                    }
                }
            }
        }

        let mut block_fields = vec![[R::ZERO; 3]; count * atoms];
        block_fields
            .par_chunks_mut(atoms)
            .enumerate()
            .for_each_init(
                || fields.scratch(),
                |scratch, (g, row)| {
                    for (b, field) in row.iter_mut().enumerate() {
                        *field = fields.gradient(&engine.grid, b, first + g, scratch);
                    }
                },
            );

        let core_forces: Vec<Vec<[R; 3]>> = (0..count)
            .into_par_iter()
            .map(|g| {
                let p = first + g;
                let pt = engine.grid.points[p];
                let v0 = scalar[0][p];
                let v1 = if gradient {
                    [vector[0][0][p], vector[0][1][p], vector[0][2][p]]
                } else {
                    [R::ZERO; 3]
                };
                let vt = if meta { xc.tau[0][p] } else { R::ZERO };
                (0..atoms)
                    .map(|b| {
                        let (gc, hc, gt) = core_atom(b, pt);
                        let mut dc = [R::ZERO; 3];
                        for k in 0..3 {
                            dc[k] = v0 * R::constant(gc[k]) + vt * R::constant(gt[k]);
                            if gradient {
                                dc[k] += v1[0] * R::constant(hc[0][k])
                                    + v1[1] * R::constant(hc[1][k])
                                    + v1[2] * R::constant(hc[2][k]);
                            }
                        }
                        dc
                    })
                    .collect()
            })
            .collect();

        for g in 0..count {
            let p = first + g;
            let w = weights[p];
            let owner = owners[p];
            let (mut rho_w, mut grad_w) = (R::ZERO, [R::ZERO; 3]);
            for a in 0..m {
                rho_w += phi[(a, g)] * w_phi[(a, g)];
                for k in 0..3 {
                    overlap[a][k] += w * dphi[k][(a, g)] * w_phi[(a, g)];
                    grad_w[k] += two * dphi[k][(a, g)] * w_phi[(a, g)];
                }
            }
            let cell = engine.grid.cell[p];
            f_value[g] += eps[p] - rho_w + rho_total[p] * hartree[p];
            let mut grad_rho = [R::ZERO; 3];
            for a in 0..m {
                for k in 0..3 {
                    grad_rho[k] += two * dphi[k][(a, g)] * c_total[(a, g)];
                }
            }
            let at_point = &block_fields[g * atoms..(g + 1) * atoms];
            for k in 0..3 {
                let mut field = R::ZERO;
                for af in at_point {
                    field += af[k];
                }
                f_grad[g][k] += hartree[p] * grad_rho[k] + half * rho_total[p] * field - grad_w[k];
                for (b, atom_field) in at_point.iter().enumerate() {
                    grid_term[3 * b + k] -= half * w * rho_total[p] * atom_field[k];
                }
            }
            for (b, dc) in core_forces[g].iter().enumerate() {
                for k in 0..3 {
                    grid_term[3 * b + k] -= w * dc[k];
                    f_grad[g][k] += dc[k];
                }
            }
            if cell >= R::TINY
                && super::partition::weight_derivatives_into(
                    &engine.grid.centers,
                    &distances,
                    engine.grid.points[p],
                    owner,
                    Some(owner),
                    &mut w_scratch,
                )
            {
                let w0 = engine.grid.weight_over_cell(p);
                for (b, d) in w_scratch.values().iter().enumerate() {
                    for k in 0..3 {
                        grid_term[3 * b + k] += w0 * R::constant(d[k]) * f_value[g];
                    }
                }
            }
            for k in 0..3 {
                grid_term[3 * owner + k] += w * f_grad[g][k];
            }
        }
        first += count;
    }

    let mut pulay = vec![R::ZERO; 3 * atoms];
    for (a, orbital) in basis.orbitals.iter().enumerate() {
        for k in 0..3 {
            pulay[3 * orbital.atom + k] += two * (overlap[a][k] - moving[a][k]);
        }
    }
    Ok((hellmann_feynman, pulay, grid_term))
}
