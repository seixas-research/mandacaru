//! Exact analytic forces (`-dE/dR`) and stress (`(1/V) dE/d eps`) for periodic `PAW-NAO`
//! (3D bulk, 2D layers, and 1D chains; RKS and UKS; LDA, GGA, and meta-GGA with smooth core).

use super::{
    spheres::{projector_derivatives, v_sr_derivatives},
    PawCrystal, PawCrystalState,
};
use crate::atom_centered::periodic::{
    bloch::Bloch,
    ewald::NearScratch,
    gradient::{sorted_images_by_atom, weight_derivatives_into, WeightScratch},
};
use mandacaru_basis::Radial;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex64;
use rayon::prelude::*;
use std::f64::consts::PI;

/// Analytic forces (`-dE/dR`, Hartree/Bohr) and optional stress (`(1/V) dE/d eps`, Hartree/Bohr^3,
/// tensile positive) of the converged `PawCrystalState`.
pub fn derivatives(
    crystal: &PawCrystal,
    state: &PawCrystalState,
    stress: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    let grid = &crystal.grid;
    let basis = &crystal.basis;
    let atoms = grid.rules.len();
    let m = basis.orbitals.len();
    let nk = crystal.kpoints.len();
    let n = grid.len();
    let channels = state.channels;
    let blocks = channels * nk;
    let centers: Vec<[f64; 3]> = grid.rules.iter().map(|r| r.center).collect();

    let def = mandacaru_models::functional(&crystal.functional)?;
    let kind = def.semilocal;
    let gradient = kind.gradient();
    let meta = kind.meta();

    // 1. Precompute density matrices M_{s,k}, energy-weighted density matrices W_{s,k},
    //    total weighted density `density_k[k] = w_k * sum_s M_{s,k}`, and projector contraction
    //    `k_mats[k][a] = w_k * sum_s (M_{s,k} P_a(k) O^a_s - W_{s,k} P_a(k) q^a)`.
    let mut density_k: Vec<DMatrix<Complex64>> = (0..nk).map(|_| DMatrix::zeros(m, m)).collect();
    let mut k_mats: Vec<Vec<DMatrix<Complex64>>> = (0..nk)
        .map(|_| {
            (0..atoms)
                .map(|a| {
                    let np = crystal.terms[crystal.atoms_species[a]].projectors.len();
                    DMatrix::zeros(m, np)
                })
                .collect()
        })
        .collect();
    for ch in 0..channels {
        for k in 0..nk {
            let b = ch * nk + k;
            let wk = crystal.kpoints[k].weight;
            let mut m_k = DMatrix::<Complex64>::zeros(m, m);
            let mut w_k = DMatrix::<Complex64>::zeros(m, m);
            for i in 0..m {
                let f = state.occupations[b][i];
                if f.abs() > 1e-14 {
                    let col = state.coefficients[b].column(i);
                    let outer = col * col.adjoint();
                    m_k += &outer * Complex64::new(f, 0.0);
                    w_k += outer * Complex64::new(f * state.eigenvalues[b][i], 0.0);
                }
            }
            density_k[k] += &m_k * Complex64::new(wk, 0.0);
            for (a, &s) in crystal.atoms_species.iter().enumerate() {
                let p_mat = &crystal.projections[k][a];
                if p_mat.ncols() == 0 {
                    continue;
                }
                let op_c = state.projector_operators[a][ch].map(|x| Complex64::new(x, 0.0));
                let q_c = crystal.terms[s].overlap.map(|x| Complex64::new(x, 0.0));
                let term = (&m_k * p_mat * op_c - &w_k * p_mat * q_c) * Complex64::new(wk, 0.0);
                k_mats[k][a] += term;
            }
        }
    }

    // 2. Sphere terms: projector forces/strain + short-range local potential V_sr forces/strain.
    let (d_proj, v_proj) = projector_derivatives(
        &crystal.ctx,
        basis,
        &grid.cell,
        &centers,
        &crystal.kpoints,
        &crystal.species,
        &crystal.atoms_species,
        &crystal.terms,
        &k_mats,
        stress,
    )?;
    let (d_sr, v_sr) = v_sr_derivatives(
        &crystal.ctx,
        basis,
        &grid.cell,
        &centers,
        &crystal.kpoints,
        &crystal.elec.potentials,
        &density_k,
        stress,
    )?;

    // 3. Dense reciprocal electrostatics (`U, U_ion, E_ion`) + `ion_constant` + `Q^T linear`.
    let (d_elec, v_elec) =
        crystal
            .elec
            .electrostatic_derivatives(&crystal.ctx, grid, &state.q_moments, stress)?;

    // 4. Grid-field explicit derivatives for `V_lr^per + V_H^per[n^]` (reciprocal + local remainder).
    let (d_field, v_field) = crystal.elec.grid_field_derivatives(
        grid,
        &crystal.es,
        &state.rho,
        &state.q_moments,
        stress,
    );

    // 5. Smooth Hartree force sources (`charges = None`, `rho = Some(&state.rho)`).
    let hartree_sources = crystal.es.force_sources(grid, None, Some(&state.rho), None);
    let hartree_virial = if stress {
        crystal
            .es
            .virial_at(grid, &state.rho, &vec![0.0; atoms], None)
    } else {
        [[0.0; 3]; 3]
    };

    // 6. Grid sweep: smooth kinetic, smooth overlap (-W), smooth XC + smooth core derivatives,
    //    smooth Hartree near-fields, and Stratmann-Scuseria-Frisch partition weight derivatives.
    let orb_radius: Vec<f64> = basis
        .orbitals
        .iter()
        .map(|o| match &o.radial {
            Radial::Numerical(t) => t.radius(),
            Radial::Tabulated(t) => t.knots.as_slice().last().copied().unwrap_or(0.0),
            _ => f64::INFINITY,
        })
        .collect();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (o, orb) in basis.orbitals.iter().enumerate() {
        by_atom[orb.atom].push(o);
    }
    let largest: Vec<f64> = by_atom
        .iter()
        .map(|orbs| orbs.iter().map(|&o| orb_radius[o]).fold(0.0, f64::max))
        .collect();

    // Smooth core reaches per atom for exact NLCC + core tau forces & virial.
    let core_reach: Vec<f64> = crystal
        .atoms_species
        .iter()
        .map(|&s| {
            if crystal.datasets[s].nlcc.applied {
                let r1 = crystal.species[s]
                    .xc_core
                    .knots
                    .as_slice()
                    .last()
                    .copied()
                    .unwrap_or(0.0);
                let r2 = if crystal.core.has_tau {
                    crystal.species[s]
                        .xc_core_tau
                        .knots
                        .as_slice()
                        .last()
                        .copied()
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                r1.max(r2)
            } else {
                0.0
            }
        })
        .collect();

    // Precompute per-atom lattice translations covering both basis orbitals and smooth core.
    let atom_search_r: Vec<f64> = (0..atoms)
        .map(|at| largest[at].max(core_reach[at]))
        .collect();
    let atom_ts: Vec<Vec<crate::atom_centered::periodic::lattice::Translation>> = (0..atoms)
        .map(|at| {
            if atom_search_r[at] <= largest[at] && !crystal.bloch.atom_translations[at].is_empty() {
                crystal.bloch.atom_translations[at].clone()
            } else {
                let c = grid.rules[at].center;
                let mut r_cell = 0.0_f64;
                for p in &grid.points {
                    let d = ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2))
                        .sqrt();
                    r_cell = r_cell.max(d);
                }
                grid.cell
                    .translations_around([0.0; 3], atom_search_r[at] + r_cell)
            }
        })
        .collect();
    let atom_phases: Vec<Vec<Vec<Complex64>>> = atom_ts
        .iter()
        .map(|ts| {
            ts.iter()
                .map(|t| {
                    crystal
                        .kpoints
                        .iter()
                        .map(|kp| {
                            let angle = 2.0
                                * PI
                                * (kp.fraction[0] * t.n[0] as f64
                                    + kp.fraction[1] * t.n[1] as f64
                                    + kp.fraction[2] * t.n[2] as f64);
                            Complex64::new(angle.cos(), angle.sin())
                        })
                        .collect()
                })
                .collect()
        })
        .collect();

    let used: Vec<Vec<usize>> = (0..blocks)
        .map(|b| {
            (0..m)
                .filter(|&i| state.occupations[b][i].abs() > 1e-14)
                .collect()
        })
        .collect();
    let wf: Vec<Vec<f64>> = (0..blocks)
        .map(|b| {
            let k = b % nk;
            used[b]
                .iter()
                .map(|&i| crystal.kpoints[k].weight * state.occupations[b][i])
                .collect()
        })
        .collect();
    let cmat: Vec<DMatrix<Complex64>> = (0..blocks)
        .map(|b| {
            DMatrix::from_fn(m, used[b].len(), |a, i| {
                state.coefficients[b][(a, used[b][i])]
            })
        })
        .collect();
    let sorted_images = sorted_images_by_atom(grid);

    let all_ks: Vec<usize> = (0..nk).collect();
    let chunk = 256usize;
    let parts: Vec<Result<(Vec<[f64; 3]>, [[f64; 3]; 3], Vec<f64>)>> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map_init(
            || {
                (
                    WeightScratch::for_grid(grid),
                    NearScratch::<f64>::new(crystal.es.lmax, atoms),
                    Vec::<Bloch<f64>>::new(),
                    Vec::<(usize, [f64; 4])>::with_capacity(m),
                )
            },
            |(weight_scratch, near_scratch, k_chunk, orb_scratch), bi| {
                crystal.ctx.check_cancelled()?;
                let first = bi * chunk;
                let count = chunk.min(n - first);
                let mut dedr = vec![[0.0_f64; 3]; atoms];
                let mut dedr_other = vec![[0.0_f64; 3]; atoms];
                let mut vir = [[0.0_f64; 3]; 3];
                let mut weighted = Vec::with_capacity(count);

                let chunk_pts: Vec<usize> = (first..first + count).collect();
                crystal
                    .bloch
                    .eval_k_subset(grid, &chunk_pts, &all_ks, true, k_chunk, orb_scratch);

                let mut psi = Vec::with_capacity(blocks);
                let mut dpsi = Vec::with_capacity(blocks);
                for b in 0..blocks {
                    let bl = &k_chunk[b % nk];
                    psi.push(bl.value.bands(&cmat[b]));
                    dpsi.push(std::array::from_fn::<_, 3, _>(|i| {
                        bl.gradient[i].bands(&cmat[b])
                    }));
                }

                let h_totals = hartree_sources
                    .as_ref()
                    .map(|s| s.total_fields(first, count));

                for g in 0..count {
                    let point = first + g;
                    let owner = grid.owner[point] as usize;
                    let p = grid.points[point];
                    let w = grid.weight[point];

                    let v_ext_g = crystal.elec.v_lr_grid[point] + state.comp_potential[point];
                    let mut xs: Vec<Vec<Complex64>> = vec![vec![Complex64::new(0.0, 0.0); m]; blocks];
                    let mut ys: Vec<[Vec<Complex64>; 3]> = (0..blocks)
                        .map(|_| std::array::from_fn(|_| vec![Complex64::new(0.0, 0.0); m]))
                        .collect();

                    let mut rho_g = 0.0;
                    let mut kin = 0.0;
                    let mut ovl = 0.0;

                    for b in 0..blocks {
                        let ch = b / nk;
                        let s_pot = state.scalar[ch][point] + state.hartree[point] + v_ext_g;
                        let u_vec: [f64; 3] = if state.vector.get(ch).is_none_or(|v| v[0].is_empty()) {
                            [0.0; 3]
                        } else {
                            [
                                state.vector[ch][0][point],
                                state.vector[ch][1][point],
                                state.vector[ch][2][point],
                            ]
                        };
                        let tau_s = if state.tau_slope.is_empty() {
                            0.0
                        } else {
                            state.tau_slope[ch][point]
                        };
                        let mut a0 = vec![Complex64::new(0.0, 0.0); m];
                        let mut a1: [Vec<Complex64>; 3] =
                            std::array::from_fn(|_| vec![Complex64::new(0.0, 0.0); m]);
                        let mut b0 = vec![Complex64::new(0.0, 0.0); m];

                        for (i, &band) in used[b].iter().enumerate() {
                            let f = wf[b][i];
                            let fe = f * state.eigenvalues[b][band];
                            let v = Complex64::new(psi[b].0[(g, i)], psi[b].1[(g, i)]);
                            rho_g += f * v.norm_sqr();
                            ovl += fe * v.norm_sqr();
                            let dv: [Complex64; 3] = std::array::from_fn(|c| {
                                Complex64::new(dpsi[b][c].0[(g, i)], dpsi[b][c].1[(g, i)])
                            });
                            for c in 0..3 {
                                kin += 0.5 * f * dv[c].norm_sqr();
                            }
                            for mu in 0..m {
                                let coeff = cmat[b][(mu, i)];
                                a0[mu] += coeff * v.conj() * f;
                                b0[mu] += coeff * v.conj() * fe;
                                for c in 0..3 {
                                    a1[c][mu] += coeff * dv[c].conj() * f;
                                }
                            }
                        }
                        for mu in 0..m {
                            let mut t = a0[mu] * s_pot - b0[mu];
                            for c in 0..3 {
                                t += a1[c][mu] * u_vec[c];
                                ys[b][c][mu] +=
                                    a0[mu] * (2.0 * u_vec[c]) + a1[c][mu] * (1.0 + tau_s);
                            }
                            xs[b][mu] += t;
                        }
                    }

                    // Average XC potentials acting on the spin-unpolarized smooth core.
                    let (v0_core, v1_core, vt_core) = if crystal.core.has_density || crystal.core.has_tau {
                        let v0 = if channels == 1 {
                            state.scalar[0][point]
                        } else {
                            0.5 * (state.scalar[0][point] + state.scalar[1][point])
                        };
                        let v1 = if !gradient {
                            [0.0; 3]
                        } else if channels == 1 {
                            [
                                state.vector[0][0][point],
                                state.vector[0][1][point],
                                state.vector[0][2][point],
                            ]
                        } else {
                            [
                                0.5 * (state.vector[0][0][point] + state.vector[1][0][point]),
                                0.5 * (state.vector[0][1][point] + state.vector[1][1][point]),
                                0.5 * (state.vector[0][2][point] + state.vector[1][2][point]),
                            ]
                        };
                        let vt = if !meta {
                            0.0
                        } else if channels == 1 {
                            state.tau_slope[0][point]
                        } else {
                            0.5 * (state.tau_slope[0][point] + state.tau_slope[1][point])
                        };
                        (v0, v1, vt)
                    } else {
                        (0.0, [0.0; 3], 0.0)
                    };

                    // Basis-orbital & smooth-core image loop.
                    for at in 0..atoms {
                        let c = &grid.rules[at].center;
                        let sp_idx = crystal.atoms_species[at];
                        let search_r2 = atom_search_r[at] * atom_search_r[at];
                        let largest_r2 = largest[at] * largest[at];
                        let c_reach = core_reach[at];
                        let c_reach2 = c_reach * c_reach;

                        for (ti, t) in atom_ts[at].iter().enumerate() {
                            let q: [f64; 3] = std::array::from_fn(|k| p[k] - t.vector[k]);
                            let dist2_atom: f64 = (0..3).map(|k| (q[k] - c[k]).powi(2)).sum();
                            if dist2_atom > search_r2 {
                                continue;
                            }
                            let sep_vec = [
                                c[0] + t.vector[0] - grid.rules[owner].center[0],
                                c[1] + t.vector[1] - grid.rules[owner].center[1],
                                c[2] + t.vector[2] - grid.rules[owner].center[2],
                            ];

                            // Smooth core contribution (`d(rho_c, grad rho_c, tau_c)/dR_at` and `d/dR_owner`).
                            if c_reach > 0.0 && dist2_atom <= c_reach2 {
                                let y = [q[0] - c[0], q[1] - c[1], q[2] - c[2]];
                                let d = dist2_atom.sqrt();
                                let mut grad_e_core = [0.0_f64; 3]; // dE_xc / d(y) = +dE/dR_owner = -dE/dR_at
                                if crystal.core.has_density {
                                    let spline = &crystal.species[sp_idx].xc_core;
                                    let (val, dv) = spline.value_slope_regular(d, 0);
                                    let knots = spline.knots.as_slice();
                                    let curv = spline.curvature();
                                    let d2v = if d <= knots[0] {
                                        if knots[0] > 0.0 {
                                            spline.value_slope(knots[0]).1 / knots[0]
                                        } else {
                                            curv[0]
                                        }
                                    } else {
                                        let i = mandacaru_math::spline::interval(knots, d);
                                        let h = knots[i + 1] - knots[i];
                                        if h > 0.0 {
                                            (curv[i] * (knots[i + 1] - d)
                                                + curv[i + 1] * (d - knots[i]))
                                                / h
                                        } else {
                                            curv[i]
                                        }
                                    };
                                    if val > 0.0 {
                                        if d > 1e-14 {
                                            let inv_d = 1.0 / d;
                                            let u = [y[0] * inv_d, y[1] * inv_d, y[2] * inv_d];
                                            let dv_over_d = dv * inv_d;
                                            for j in 0..3 {
                                                grad_e_core[j] += v0_core * dv * u[j];
                                                if gradient {
                                                    for i in 0..3 {
                                                        let delta_ij = if i == j { 1.0 } else { 0.0 };
                                                        let hij = dv_over_d * (delta_ij - u[i] * u[j])
                                                            + d2v * u[i] * u[j];
                                                        grad_e_core[j] += v1_core[i] * hij;
                                                    }
                                                }
                                            }
                                        } else if gradient {
                                            // At d = 0, Hessian of a+b*r^2 is d2v * I.
                                            for j in 0..3 {
                                                grad_e_core[j] += v1_core[j] * d2v;
                                            }
                                        }
                                    }
                                }
                                if crystal.core.has_tau && meta {
                                    let (tv, dtv) =
                                        crystal.species[sp_idx].xc_core_tau.value_slope_regular(d, 0);
                                    if tv > 0.0 && d > 1e-14 {
                                        let scale = vt_core * dtv / d;
                                        for j in 0..3 {
                                            grad_e_core[j] += scale * y[j];
                                        }
                                    }
                                }
                                for j in 0..3 {
                                    let term = -w * grad_e_core[j]; // dE / dR_at
                                    dedr[at][j] += term;
                                    dedr_other[owner][j] -= term;
                                    if stress {
                                        // Under strain, y = (R_owner + o) - (R_at + T) changes by
                                        // dy_j / d eps_{jl} = -(R_at + T - R_owner)_l = -sep_vec[l].
                                        // So dE / d eps_{jl} = grad_e_core[j] * (-sep_vec[l]) = term * sep_vec[l]!
                                        for l in 0..3 {
                                            vir[j][l] += term * sep_vec[l];
                                        }
                                    }
                                }
                            }

                            if dist2_atom > largest_r2 {
                                continue;
                            }
                            let phases = &atom_phases[at][ti];
                            for &o in &by_atom[at] {
                                let orbital = &basis.orbitals[o];
                                let d2: f64 =
                                    (0..3).map(|k| (q[k] - orbital.center[k]).powi(2)).sum();
                                if d2 > orb_radius[o] * orb_radius[o] {
                                    continue;
                                }
                                let Some((gr, hs)) = orbital.derivatives_in(q) else {
                                    return Err(crate::invalid(
                                        "the second derivatives of this PAW-NAO basis function are not available",
                                    ));
                                };
                                for b in 0..blocks {
                                    let e = phases[b % nk];
                                    let xe = xs[b][o] * e;
                                    let ye: [Complex64; 3] =
                                        std::array::from_fn(|i| ys[b][i][o] * e);
                                    for j in 0..3 {
                                        let mut term = -2.0 * (xe.re * gr[j]);
                                        for i in 0..3 {
                                            term -= ye[i].re * hs[i][j];
                                        }
                                        dedr[orbital.atom][j] += w * term;
                                        dedr_other[owner][j] -= w * term;
                                        if stress {
                                            for l in 0..3 {
                                                vir[j][l] += w * term * sep_vec[l];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Smooth Hartree fields (point motion + local remainder source motion).
                    let wr = w * rho_g;
                    if let (Some(source), Some(total)) = (&hartree_sources, &h_totals) {
                        crystal
                            .es
                            .near_fields(grid, source, (point, point), false, near_scratch);
                        weighted.push(wr);
                        let mut field = total[g];
                        for &(a, fa) in near_scratch.entries() {
                            for j in 0..3 {
                                field[j] += fa[j];
                                dedr[a][j] -= wr * fa[j];
                            }
                        }
                        for j in 0..3 {
                            dedr_other[owner][j] += wr * field[j];
                        }
                    }

                    // Partition weight derivative: integrand `f_g` against `d W_g / d R_image`.
                    let f_g = state.energy_density[point]
                        + kin
                        + (v_ext_g + state.hartree[point]) * rho_g
                        - ovl;
                    let factor = grid.weight_over_share(point, 1.0) * f_g;
                    for &(j, d) in weight_derivatives_into(
                        &grid.images,
                        &sorted_images[owner],
                        p,
                        owner,
                        weight_scratch,
                    ) {
                        let a = grid.image_of[j] as usize;
                        for k in 0..3 {
                            dedr[a][k] += factor * d[k];
                            if stress {
                                for l in 0..3 {
                                    let sep = grid.images[j][l] - grid.rules[owner].center[l];
                                    vir[k][l] += factor * d[k] * sep;
                                }
                            }
                        }
                    }
                }
                for a in 0..atoms {
                    for k in 0..3 {
                        dedr[a][k] += dedr_other[a][k];
                    }
                }
                Ok((dedr, vir, weighted))
            },
        )
        .collect();

    let mut total_dedr = vec![[0.0_f64; 3]; atoms];
    let mut total_vir = [[0.0_f64; 3]; 3];
    let mut all_weighted = Vec::with_capacity(n);
    for part in parts {
        let (d, v, wt) = part?;
        all_weighted.extend(wt);
        for a in 0..atoms {
            for k in 0..3 {
                total_dedr[a][k] += d[a][k];
            }
        }
        if stress {
            for i in 0..3 {
                for j in 0..3 {
                    total_vir[i][j] += v[i][j];
                }
            }
        }
    }

    // Reciprocal smooth Hartree contracted fields.
    if let Some(source) = &hartree_sources {
        let contracted = crystal
            .es
            .contracted_fields(grid, source, None, &all_weighted);
        for (t, f) in total_dedr.iter_mut().zip(contracted) {
            for k in 0..3 {
                t[k] -= f[k];
            }
        }
    }

    // Combine all `dE / dR` contributions and negate to get forces `-dE / dR`.
    let forces: Vec<[f64; 3]> = (0..atoms)
        .map(|a| {
            std::array::from_fn(|k| {
                -(total_dedr[a][k] + d_proj[a][k] + d_sr[a][k] + d_elec[a][k] + d_field[a][k])
            })
        })
        .collect();

    if !stress {
        return Ok((forces, None));
    }

    let raw_vir: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            total_vir[i][j]
                + hartree_virial[i][j]
                + v_proj[i][j]
                + v_sr[i][j]
                + v_elec[i][j]
                + v_field[i][j]
        })
    });
    let periodic_vir = grid.cell.periodic_strain(raw_vir);
    let volume = grid.cell.given_volume();
    let sigma = std::array::from_fn(|i| {
        std::array::from_fn(|j| 0.5 * (periodic_vir[i][j] + periodic_vir[j][i]) / volume)
    });
    Ok((forces, Some(sigma)))
}
