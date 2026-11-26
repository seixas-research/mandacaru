//! The relaxed densities of a variational state on a closed-shell Hartree-Fock reference, from the
//! Coulomb factors of the energy calculation alone: the state's `gamma`, `Gamma` (active,
//! spin-summed) in the model orbitals, the response of the natural-orbital rotation of an MP2
//! active space (eigenvector adjoint, zero inside an exactly degenerate cluster: the
//! parallel-transport gauge of the displaced frames), the MP2 amplitudes' Lagrangian, the
//! canonical occupied-occupied and virtual-virtual rotations and one CPHF solve for the
//! occupied-virtual ones.
//!
//! Nothing here is larger than `m x m`, `m t^3` (`t` the frozen and active orbitals), `(o v)^2`
//! (the MP2 amplitudes and the CPHF Hessian below its size limit) or one Coulomb factor at a
//! time: the two-body density is a list of structured Coulomb forms ([`super::forms`]) and the
//! integrals are contracted through the factors ([`super::kernels`]).
use super::cphf;
use super::extended::{extended_densities, model_block_doubles};
use super::forms::{cross_forms, exchange_forms, model_forms, pair_forms, Form, FormSet};
use super::kernels::{fock_response, Factors};
use super::{eigenframe_residual, require_resolved_cut};
use crate::{
    cholesky_force::truncation_response, cholesky_force::Truncation,
    double_factorized::DoubleFactorized, frame::DEGENERACY_TOLERANCE, integrals::Eri, invalid,
    local_correlation::Selection as LocalSelection,
};
use mandacaru_math::{Context, Result};
use nalgebra::{DMatrix, DVector};

fn sym(x: &DMatrix<f64>) -> DMatrix<f64> {
    (x + x.transpose()) * 0.5
}

/// `4 sum_{r, k < o} Y_rk M_rk` as a matrix of the coefficients of `Y`: the response of a Fock
/// contraction to the change of the Hartree-Fock density, `M = (J - K/2)(L)`.
pub(super) fn add_density_response(
    g: &mut DMatrix<f64>,
    o: usize,
    m_fock: &DMatrix<f64>,
    scale: f64,
) {
    for r in 0..g.nrows() {
        for k in 0..o {
            g[(r, k)] += 4. * scale * m_fock[(r, k)];
        }
    }
}

/// The rotation of an MP2 active space: the full rotation of the canonical orbitals to the model
/// orbitals, the natural occupations and the correlation energy of the selector.
pub struct Rotation<'a> {
    pub matrix: &'a DMatrix<f64>,
    pub occupations: &'a [f64],
    pub correlation: f64,
}

/// What the closed-shell relaxation reads, all in the orthonormal basis.
pub struct ClosedShell<'a> {
    pub eri: &'a Eri,
    /// The one-body operator `h`.
    pub one: &'a DMatrix<f64>,
    pub nuclear: f64,
    /// The canonical orbitals (`m x m`, columns) and their energies; the lowest `occupied` are
    /// doubly occupied.
    pub orbitals: &'a DMatrix<f64>,
    pub energies: &'a [f64],
    pub occupied: usize,
    pub frozen: &'a [usize],
    pub active: &'a [usize],
    pub rotation: Option<Rotation<'a>>,
    /// The active spin-summed `gamma` (`na x na`) and `Gamma` (`na^4`).
    pub active_one: &'a [f64],
    pub active_two: &'a [f64],
    /// The occupied-virtual pair count above which the CPHF Hessian is not stored.
    pub matrix_free_above: usize,
}

/// The relaxed densities in the canonical frame.
pub struct ClosedShellDensities {
    /// `gamma^A` with the orbital response, not symmetrized.
    pub gamma: DMatrix<f64>,
    /// The coefficients of `S^(x)` in the canonical frame.
    pub sigma: DMatrix<f64>,
    /// `G_pq - G_qp` on the pairs of exactly degenerate clusters (zero elsewhere).
    pub cluster: DMatrix<f64>,
    /// The two-body density as Coulomb forms over the canonical orbitals.
    pub forms: Vec<Form>,
    pub energy: f64,
    pub stationarity: f64,
    pub cphf_residual: f64,
    /// What the truncated double factorization adds to the derivative of the dense Cholesky
    /// model (`relax_truncated`); `None` for the dense two-body tensor.
    pub truncation: Option<Truncation>,
}

pub fn relax(ctx: &Context, input: &ClosedShell<'_>) -> Result<ClosedShellDensities> {
    relax_truncated(ctx, input, None, None)
}

/// [`relax`] for a state of a truncated double-factorized model `truncated`: the generalized Fock
/// block of the active orbitals and the energy are those of the truncated leaves
/// ([`truncation_response`]), and the pivot-side pieces of the truncated derivative are returned
/// in [`ClosedShellDensities::truncation`] for the contraction with the grid. A `selection` made
/// by the local correlation is refused unless its settings are force-grade
/// ([`super::require_force_grade_domains`], [`super::require_force_grade_truncation`]), before
/// the generic checks of the natural-orbital frame and energy.
pub fn relax_truncated(
    ctx: &Context,
    input: &ClosedShell<'_>,
    truncated: Option<&DoubleFactorized>,
    selection: Option<&LocalSelection>,
) -> Result<ClosedShellDensities> {
    if let Some(selection) = selection {
        super::require_force_grade_domains(selection)?;
    }
    let eri = input.eri;
    let m = eri.m();
    let o = input.occupied;
    let v = m - o;
    let c = input.orbitals;
    let eps = input.energies;
    if c.shape() != (m, m) || eps.len() != m || o > m {
        return Err(invalid(
            "the closed-shell relaxation needs m orbitals and energies",
        ));
    }
    let identity;
    let r_full = match &input.rotation {
        Some(rotation) => rotation.matrix,
        None => {
            identity = DMatrix::<f64>::identity(m, m);
            &identity
        }
    };
    let t_indices: Vec<usize> = input.frozen.iter().chain(input.active).copied().collect();
    let t = t_indices.len();
    let (one_t, two_t) =
        extended_densities(input.frozen.len(), input.active_one, input.active_two)?;
    // The held objects: the model block (`extended::model_block_doubles`: the arrays of its
    // eigenproblem on the `t (t + 1)/2` symmetric pairs, then the block and the forms, `m t^3`),
    // a few `m x m` matrices, the amplitude-sized arrays and their pair matrices of an MP2
    // selection (`(o v)^2` each) and the CPHF Hessian below its size limit (stored, its
    // symmetrized copy and the LU factors).
    let amplitudes = if input.rotation.is_some() {
        12 * (o * v).pow(2)
    } else {
        0
    };
    let hessian = if o * v <= input.matrix_free_above {
        3 * (o * v).pow(2)
    } else {
        0
    };
    let _memory = ctx.reserve(mandacaru_math::product(&[
        8,
        model_block_doubles(input.frozen.len(), m, t, 16 * m * m, amplitudes + hessian),
    ])?)?;
    let factors = Factors::new(eri)?;
    // The state's densities in the canonical frame A: gamma^A = R_T gamma R_T^T.
    let rt = DMatrix::from_fn(m, t, |i, j| r_full[(i, t_indices[j])]);
    let gamma_t = DMatrix::from_row_slice(t, t, &one_t);
    let mut gamma_a = &rt * gamma_t * rt.transpose();
    let h = c.tr_mul(input.one) * c;
    // The generalized Fock F_rp = sum h_rq gamma_qp + sum <rq|st> Gamma_pqst and the energy, with
    // Gamma the raw (unsymmetrized) model density: only the `(r c | b d)` integrals of the model
    // orbitals `c rt` against the canonical ones are needed (`m t^3`).
    let ct = c * &rt;
    let block = factors.model_block(c, &ct);
    let mut f_t = DMatrix::<f64>::zeros(m, t);
    for a in 0..t {
        for b in 0..t {
            for k in 0..t {
                for d in 0..t {
                    let density = two_t[((a * t + b) * t + k) * t + d];
                    if density == 0. {
                        continue;
                    }
                    for r in 0..m {
                        f_t[(r, a)] += density * block[((r * t + k) * t + b) * t + d];
                    }
                }
            }
        }
    }
    drop(block);
    // The truncated leaves change the active-active-active-active part of the generalized Fock
    // matrix (and so the energy `1/2 rt . f_t`): the frozen and cross blocks keep the exact
    // factors.
    let truncation = match truncated {
        Some(factorized) => {
            let frozen = input.frozen.len();
            let active = ct.columns(frozen, input.active.len()).into_owned();
            let response = truncation_response(ctx, eri, factorized, &active, input.active_two)?;
            let delta = c.tr_mul(&response.fock);
            for a in 0..input.active.len() {
                for r in 0..m {
                    f_t[(r, frozen + a)] += delta[(r, a)];
                }
            }
            Some(response)
        }
        None => None,
    };
    let fock = &h * &gamma_a + &f_t * rt.transpose();
    let energy =
        input.nuclear + h.component_mul(&gamma_a).sum() + 0.5 * rt.component_mul(&f_t).sum();
    let mut set = FormSet::new();
    model_forms(&mut set, &two_t, t, &rt)?;
    drop(two_t);
    // The Hartree-Fock Fock matrix of the reference: h + sum_k 2 (pq|kk) - (pk|kq).
    let co = c.columns(0, o).into_owned();
    let cv = c.columns(o, v).into_owned();
    let occupied_density = &co * co.transpose();
    let (jk_j, jk_k) = crate::scf::real_jk(eri, m, &occupied_density);
    let fock_hf = &h + c.tr_mul(&(jk_j * 2. - jk_k)) * c;
    let stationarity = (0..o)
        .flat_map(|i| (o..m).map(move |a| (i, a)))
        .fold(0f64, |w, (i, a)| w.max(fock_hf[(a, i)].abs()));
    if stationarity > 1e-6 {
        return Err(invalid(format!(
            "the reference is not stationary: its occupied-virtual Fock elements reach {stationarity:.2e}, above the \
             1e-6 the CPHF response assumes"
        )));
    }
    let mut g = &fock * 2.;
    // Lambda: the coefficients of the fixed-orbital Fock matrix f^(x); sigma: of S^(x) in frame A.
    let mut lambda = DMatrix::<f64>::zeros(m, m);
    let mut sigma = DMatrix::<f64>::zeros(m, m);
    if let Some(rotation) = &input.rotation {
        let n = rotation.occupations;
        let r_full = rotation.matrix;
        require_resolved_cut(n, &[0..o, o..m], input.frozen, input.active)?;
        // The natural-orbital adjoint: dE = <D-bar, dD> per block (canonical coordinates).
        let q_phi = r_full.transpose() * (&fock - fock.transpose()) * r_full;
        let keep: Vec<usize> = (0..o).filter(|i| !input.frozen.contains(i)).collect();
        let virtuals: Vec<usize> = (o..m).collect();
        let adjoint = |block: &[usize]| {
            let k = block.len();
            let rb = DMatrix::from_fn(k, k, |i, j| r_full[(block[i], block[j])]);
            let y = DMatrix::from_fn(k, k, |a, b| {
                let (na, nb) = (n[block[a]], n[block[b]]);
                if a == b || (nb - na).abs() < DEGENERACY_TOLERANCE {
                    0.
                } else {
                    q_phi[(block[a], block[b])] / (nb - na)
                }
            });
            &rb * y * rb.transpose()
        };
        let bar_vv = adjoint(&virtuals);
        let bar_k = adjoint(&keep);
        let mut bar_oo = DMatrix::<f64>::zeros(o, o);
        for (i, &a) in keep.iter().enumerate() {
            for (j, &b) in keep.iter().enumerate() {
                bar_oo[(a, b)] = bar_k[(i, j)];
            }
        }
        // MP2 amplitudes t_ijab = (ia|jb) / D_ijab and the adjoint of D(t).
        let iajb = factors.ov_matrix(&co, &cv);
        let chem = |i: usize, a: usize, j: usize, b: usize| iajb[(i * v + a, j * v + b)];
        let idx = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
        let delta =
            |i: usize, j: usize, a: usize, b: usize| eps[i] + eps[j] - eps[o + a] - eps[o + b];
        let mut amp = vec![0.; o * o * v * v];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        amp[idx(i, j, a, b)] = chem(i, a, j, b) / delta(i, j, a, b);
                    }
                }
            }
        }
        let tilde = |x: &[f64], i, j, a, b| 2. * x[idx(i, j, a, b)] - x[idx(i, j, b, a)];
        // The selector's own correlation energy: canonical MP2 only (a DLPNO selection has other
        // amplitudes, whose response is not implemented).
        let mut correlation = 0.;
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        correlation += tilde(&amp, i, j, a, b) * chem(i, a, j, b);
                    }
                }
            }
        }
        // The eigenvector adjoint needs the natural orbitals to diagonalize the MP2 densities.
        let mut dvv = DMatrix::<f64>::zeros(v, v);
        let mut doo = DMatrix::<f64>::zeros(o, o);
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let x = tilde(&amp, i, j, a, b);
                        for c in 0..v {
                            dvv[(a, c)] += x * amp[idx(i, j, c, b)]
                                + tilde(&amp, i, j, c, b) * amp[idx(i, j, a, b)];
                        }
                        for k in 0..o {
                            doo[(i, k)] -= x * amp[idx(k, j, a, b)]
                                + tilde(&amp, k, j, a, b) * amp[idx(i, j, a, b)];
                        }
                    }
                }
            }
        }
        let in_selector_frame = |density: &DMatrix<f64>, block: &[usize], offset: usize| {
            let k = block.len();
            let rb = DMatrix::from_fn(k, k, |i, j| r_full[(block[i], block[j])]);
            let local =
                DMatrix::from_fn(k, k, |i, j| density[(block[i] - offset, block[j] - offset)]);
            rb.transpose() * local * rb
        };
        let off_diagonal = |density: &DMatrix<f64>, block: &[usize], offset: usize| {
            let labels: Vec<f64> = block.iter().map(|&p| n[p]).collect();
            eigenframe_residual(&in_selector_frame(density, block, offset), &labels)
        };
        let residual = off_diagonal(&dvv, &virtuals, o).max(off_diagonal(&doo, &keep, 0));
        if let Some(selection) = selection {
            // Between an active and a deleted natural orbital: what the cut of the selection puts
            // out of the eigenframe of the canonical densities.
            let cut = |density: &DMatrix<f64>, block: &[usize], offset: usize| {
                let rotated = in_selector_frame(density, block, offset);
                let mut sum = 0.;
                for (p, &a) in block.iter().enumerate() {
                    for (q, &b) in block.iter().enumerate() {
                        if input.active.contains(&a) != input.active.contains(&b) {
                            sum += rotated[(p, q)].powi(2);
                        }
                    }
                }
                sum
            };
            let norm = (cut(&dvv, &virtuals, o) + cut(&doo, &keep, 0)).sqrt();
            super::require_force_grade_truncation(
                selection,
                rotation.correlation - correlation,
                norm,
            )?;
        }
        if residual > 1e-11 {
            return Err(invalid(format!(
                "the natural orbitals of the active space do not diagonalize its MP2 densities (off-diagonal \
                 {residual:.2e}): the eigenvector response needs exact eigenvectors"
            )));
        }
        if (correlation - rotation.correlation).abs() > 1e-9 * rotation.correlation.abs().max(1e-3)
        {
            return Err(mandacaru_math::Error::Unsupported(
                "the analytic variational force does not support the natural-orbital response of this \
                 selection yet: it is implemented for canonical MP2, and these natural orbitals do not come \
                 from it (a dlpno-mp2 selection)"
                    .into(),
            ));
        }
        // L = <bar_oo, D_oo> + <bar_vv, D_vv> = B(t, t); dL/dt = d1 B + d2 B.
        let mut vt = vec![0.; amp.len()];
        let mut wt = vec![0.; amp.len()];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let (mut x, mut y) = (0., 0.);
                        for k in 0..o {
                            x -= 2. * bar_oo[(i, k)] * amp[idx(k, j, a, b)];
                            y -= 2. * bar_oo[(i, k)] * tilde(&amp, k, j, a, b);
                        }
                        for e in 0..v {
                            x += 2. * bar_vv[(a, e)] * amp[idx(i, j, e, b)];
                            y += 2. * bar_vv[(a, e)] * tilde(&amp, i, j, e, b);
                        }
                        vt[idx(i, j, a, b)] = x;
                        wt[idx(i, j, a, b)] = y;
                    }
                }
            }
        }
        let mut bar = vec![0.; amp.len()];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let dl =
                            2. * vt[idx(i, j, a, b)] - vt[idx(i, j, b, a)] + wt[idx(i, j, a, b)];
                        bar[idx(i, j, a, b)] = dl / delta(i, j, a, b);
                    }
                }
            }
        }
        drop((vt, wt));
        let bar: Vec<f64> = (0..amp.len())
            .map(|f| {
                let b = f % v;
                let a = (f / v) % v;
                let j = (f / (v * v)) % o;
                let i = f / (v * v * o);
                0.5 * (bar[idx(i, j, a, b)] + bar[idx(j, i, b, a)])
            })
            .collect();
        // sum bar (ia|jb)^(x): Gamma_{i j a b} += 2 bar; its orbital response; the energies.
        let mut coefficient = vec![0.; m];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let value = bar[idx(i, j, a, b)];
                        coefficient[i] -= 2. * value * amp[idx(i, j, a, b)];
                        coefficient[o + a] += 2. * value * amp[idx(i, j, a, b)];
                    }
                }
            }
        }
        // g_ri += 2 sum_jab bar_ijab (r a|j b) and g_{r a} += 2 sum_jb bar_ijab (i r|j b), per
        // factor: Y_ia = sum_jb bar_ijab B_jb, then two products with the factor's slabs.
        factors.blocks(&[(c, &cv), (&co, c), (&co, &cv)], |weight, blocks| {
            let (r_a, i_r, i_a) = (&blocks[0], &blocks[1], &blocks[2]);
            let mut y = DMatrix::<f64>::zeros(o, v);
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            y[(i, a)] += bar[idx(i, j, a, b)] * i_a[(j, b)];
                        }
                    }
                }
            }
            let mut occupied_columns = g.columns_mut(0, o);
            occupied_columns += r_a * y.transpose() * (2. * weight);
            let mut virtual_columns = g.columns_mut(o, v);
            virtual_columns += i_r.tr_mul(&y) * (2. * weight);
        });
        // The pair matrix of Gamma_{i j a b} += 2 bar, as the forms of an occupied-virtual block.
        let mut pair = DMatrix::<f64>::zeros(o * v, o * v);
        for i in 0..o {
            for a in 0..v {
                for j in 0..o {
                    for b in 0..v {
                        pair[(i * v + a, j * v + b)] = bar[idx(i, j, a, b)];
                    }
                }
            }
        }
        drop(bar);
        let eo = DMatrix::<f64>::identity(m, o);
        let ev = DMatrix::from_fn(m, v, |p, a| if p == o + a { 1. } else { 0. });
        pair_forms(&mut set, &[(&eo, &ev)], &pair, 0.5)?;
        for p in 0..m {
            g[(p, p)] += 2. * eps[p] * coefficient[p];
        }
        let diagonal = DMatrix::from_diagonal(&DVector::from_column_slice(&coefficient));
        add_density_response(&mut g, o, &fock_response(eri, c, &diagonal), 1.);
        lambda += diagonal;
    }
    // The canonical occupied-occupied and virtual-virtual rotations; inside an exactly degenerate
    // cluster, the parallel-transport gauge of the displaced frames (`cluster`, through
    // `lowdin_gauge`).
    let antisymmetric = &g - g.transpose();
    let mut omega = DMatrix::<f64>::zeros(m, m);
    let mut cluster = DMatrix::<f64>::zeros(m, m);
    for p in 0..m {
        for q in 0..m {
            if p == q || (p < o) != (q < o) {
                continue;
            }
            if (eps[p] - eps[q]).abs() < DEGENERACY_TOLERANCE {
                cluster[(p, q)] = antisymmetric[(p, q)];
            } else {
                omega[(p, q)] = if p > q {
                    antisymmetric[(p, q)] / (eps[p] - eps[q])
                } else {
                    antisymmetric[(q, p)] / (eps[q] - eps[p])
                };
            }
        }
    }
    let omega_fock = fock_response(eri, c, &omega);
    add_density_response(&mut g, o, &omega_fock, -0.5);
    lambda -= &omega * 0.5;
    sigma += DMatrix::from_fn(m, m, |p, q| 0.25 * omega[(p, q)] * (eps[p] + eps[q]));
    // CPHF: (eps_a - eps_i + A) z = G_ai - G_ia.
    let rhs = DVector::from_fn(o * v, |ai, _| {
        let (a, i) = (ai / o, ai % o);
        g[(o + a, i)] - g[(i, o + a)]
    });
    let hessian = cphf::Closed {
        eri,
        c,
        o,
        energies: eps,
    };
    let (z, cphf_residual) = cphf::solve(&hessian, &rhs, input.matrix_free_above)?;
    let mut zs = DMatrix::<f64>::zeros(m, m);
    for a in 0..v {
        for i in 0..o {
            zs[(o + a, i)] = z[a * o + i];
            zs[(i, o + a)] = z[a * o + i];
        }
    }
    lambda -= &zs * 0.5;
    sigma += DMatrix::from_fn(m, m, |p, q| 0.25 * zs[(p, q)] * (eps[p] + eps[q]));
    let z_fock = fock_response(eri, c, &zs);
    for r in 0..m {
        for k in 0..o {
            sigma[(r, k)] += z_fock[(r, k)];
        }
    }
    sigma -= &g * 0.5;
    // The explicit densities: the Fock-type response sum_pq L_pq [2 (pq|kk) - (pk|kq)] is a
    // Coulomb cross density with the doubly occupied density and one exchange form per
    // eigenpair of L and occupied orbital.
    gamma_a += &lambda;
    let l = sym(&lambda);
    let doubly_occupied = DMatrix::from_fn(m, m, |p, q| if p == q && p < o { 2. } else { 0. });
    cross_forms(&mut set, &l, &doubly_occupied, 1.);
    exchange_forms(&mut set, &l, &DMatrix::identity(m, o), -1.)?;
    Ok(ClosedShellDensities {
        gamma: gamma_a,
        sigma,
        cluster,
        forms: set.finish()?,
        energy,
        stationarity,
        cphf_residual,
        truncation,
    })
}
