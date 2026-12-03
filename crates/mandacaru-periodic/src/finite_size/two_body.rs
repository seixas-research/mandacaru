//! The two-body tensor of a periodic cell from its pair densities and their potentials.
//!
//! `raw[i, j] = sum_g rho_i(g) phi_j(g)` over the grid, every pair `i = (a, b)` of the `M` orbitals,
//! then the chemists' tensor in physicists' order scaled by the volume element, optionally rotated
//! by `X` (the Loewdin orthonormalization) and `V` (molecular orbitals): `out[p,q,r,s] = sum X[a,p]
//! X[b,q] X[c,r] X[d,s] eri[a,b,c,d]`, then the same with `V`.
use crate::invalid;
use mandacaru_math::{product, Context, Result};

/// The `(M, M, M, M)` tensor of `m` orbitals from `rho` and `phi`, each `(M^2, points)` row-major.
pub fn pair_two_body(
    ctx: &Context,
    (rho, phi): (&[f64], &[f64]),
    (points, dv, m): (usize, f64, usize),
    (x, v): (Option<&[f64]>, Option<&[f64]>),
) -> Result<Vec<f64>> {
    let m2 = product(&[m, m])?;
    if rho.len() != product(&[m2, points])? || phi.len() != rho.len() || !dv.is_finite() {
        return Err(invalid(
            "the pair densities and potentials must both be (M^2, points)",
        ));
    }
    // The raw product, the tensor and the four rotation scratches.
    let _memory = ctx.reserve(product(&[m2, m2, 6, std::mem::size_of::<f64>()])?)?;
    let mut raw = vec![0.0_f64; m2 * m2];
    for i in 0..m2 {
        let row = &rho[i * points..(i + 1) * points];
        for j in 0..m2 {
            let col = &phi[j * points..(j + 1) * points];
            raw[i * m2 + j] = row.iter().zip(col).map(|(a, b)| a * b).sum();
        }
    }
    let raw_slice = raw.as_slice();
    let mut eri = vec![0.0_f64; m * m * m * m];
    for a in 0..m {
        for b in 0..m {
            for c in 0..m {
                for d in 0..m {
                    // chemists: row = a*M + c, col = b*M + d
                    // physicists: eri[a, b, c, d] = chem[a, c, b, d] = raw[(a*m + b)*m2 + c*m + d]
                    eri[((a * m + b) * m + c) * m + d] =
                        raw_slice[(a * m + b) * m2 + c * m + d] * dv;
                }
            }
        }
    }

    // Transform with X if provided
    let mut cur = eri;
    if let Some(x_mat) = x {
        if x_mat.len() != m * m {
            return Err(invalid("X must be (M, M)"));
        }
        let x_slice = x_mat;
        // cur[p, q, r, s] = sum_{a,b,c,d} X[a, p] X[b, q] X[c, r] X[d, s] cur[a, b, c, d]
        // 4 successive contractions
        let mut t1 = vec![0.0_f64; m * m * m * m];
        for a in 0..m {
            for p in 0..m {
                let x_ap = x_slice[a * m + p];
                if x_ap == 0.0 {
                    continue;
                }
                for b in 0..m {
                    for c in 0..m {
                        for d in 0..m {
                            t1[((p * m + b) * m + c) * m + d] +=
                                x_ap * cur[((a * m + b) * m + c) * m + d];
                        }
                    }
                }
            }
        }
        let mut t2 = vec![0.0_f64; m * m * m * m];
        for b in 0..m {
            for q in 0..m {
                let x_bq = x_slice[b * m + q];
                if x_bq == 0.0 {
                    continue;
                }
                for p in 0..m {
                    for c in 0..m {
                        for d in 0..m {
                            t2[((p * m + q) * m + c) * m + d] +=
                                x_bq * t1[((p * m + b) * m + c) * m + d];
                        }
                    }
                }
            }
        }
        let mut t3 = vec![0.0_f64; m * m * m * m];
        for c in 0..m {
            for r in 0..m {
                let x_cr = x_slice[c * m + r];
                if x_cr == 0.0 {
                    continue;
                }
                for p in 0..m {
                    for q in 0..m {
                        for d in 0..m {
                            t3[((p * m + q) * m + r) * m + d] +=
                                x_cr * t2[((p * m + q) * m + c) * m + d];
                        }
                    }
                }
            }
        }
        let mut t4 = vec![0.0_f64; m * m * m * m];
        for d in 0..m {
            for s in 0..m {
                let x_ds = x_slice[d * m + s];
                if x_ds == 0.0 {
                    continue;
                }
                for p in 0..m {
                    for q in 0..m {
                        for r in 0..m {
                            t4[((p * m + q) * m + r) * m + s] +=
                                x_ds * t3[((p * m + q) * m + r) * m + d];
                        }
                    }
                }
            }
        }
        cur = t4;
    }

    // Transform with V if provided
    if let Some(v_mat) = v {
        if v_mat.len() != m * m {
            return Err(invalid("V must be (M, M)"));
        }
        let v_slice = v_mat;
        let mut t1 = vec![0.0_f64; m * m * m * m];
        for a in 0..m {
            for p in 0..m {
                let v_ap = v_slice[a * m + p];
                if v_ap == 0.0 {
                    continue;
                }
                for b in 0..m {
                    for c in 0..m {
                        for d in 0..m {
                            t1[((p * m + b) * m + c) * m + d] +=
                                v_ap * cur[((a * m + b) * m + c) * m + d];
                        }
                    }
                }
            }
        }
        let mut t2 = vec![0.0_f64; m * m * m * m];
        for b in 0..m {
            for q in 0..m {
                let v_bq = v_slice[b * m + q];
                if v_bq == 0.0 {
                    continue;
                }
                for p in 0..m {
                    for c in 0..m {
                        for d in 0..m {
                            t2[((p * m + q) * m + c) * m + d] +=
                                v_bq * t1[((p * m + b) * m + c) * m + d];
                        }
                    }
                }
            }
        }
        let mut t3 = vec![0.0_f64; m * m * m * m];
        for c in 0..m {
            for r in 0..m {
                let v_cr = v_slice[c * m + r];
                if v_cr == 0.0 {
                    continue;
                }
                for p in 0..m {
                    for q in 0..m {
                        for d in 0..m {
                            t3[((p * m + q) * m + r) * m + d] +=
                                v_cr * t2[((p * m + q) * m + c) * m + d];
                        }
                    }
                }
            }
        }
        let mut t4 = vec![0.0_f64; m * m * m * m];
        for d in 0..m {
            for s in 0..m {
                let v_ds = v_slice[d * m + s];
                if v_ds == 0.0 {
                    continue;
                }
                for p in 0..m {
                    for q in 0..m {
                        for r in 0..m {
                            t4[((p * m + q) * m + r) * m + s] +=
                                v_ds * t3[((p * m + q) * m + r) * m + d];
                        }
                    }
                }
            }
        }
        cur = t4;
    }

    Ok(cur)
}

/// `A = X V` as a complex `(M, M)` row-major matrix: `X` the real Loewdin orthonormalization and
/// `V` the molecular orbitals, either absent for the identity.
pub fn orbital_rotation(
    m: usize,
    x: Option<&[f64]>,
    v: Option<&[num_complex::Complex64]>,
) -> Result<Vec<num_complex::Complex64>> {
    use num_complex::Complex64 as C64;
    let mm = product(&[m, m])?;
    if x.is_some_and(|x| x.len() != mm) || v.is_some_and(|v| v.len() != mm) {
        return Err(invalid("the orbital rotations must be (M, M)"));
    }
    let mut a: Vec<C64> = match x {
        Some(x) => x.iter().map(|&value| C64::new(value, 0.)).collect(),
        None => (0..mm)
            .map(|k| C64::new(if k / m == k % m { 1. } else { 0. }, 0.))
            .collect(),
    };
    if let Some(v) = v {
        let mut out = vec![C64::new(0., 0.); mm];
        for i in 0..m {
            for k in 0..m {
                let left = a[i * m + k];
                for j in 0..m {
                    out[i * m + j] += left * v[k * m + j];
                }
            }
        }
        a = out;
    }
    Ok(a)
}

/// `rho(g) = Re sum_pq D_pq conj(phi_p(g)) phi_q(g)` with `phi = A^T psi`: the density of the state
/// whose one-body density matrix is `D` in the orbitals `A` of the real functions `psi`
/// (`(M, points)` row-major).
pub fn rotated_density(
    ctx: &Context,
    psi: &[f64],
    points: usize,
    a: &[num_complex::Complex64],
    d: &[f64],
    m: usize,
) -> Result<Vec<f64>> {
    use num_complex::Complex64 as C64;
    let mm = product(&[m, m])?;
    if psi.len() != product(&[m, points])? || a.len() != mm || d.len() != mm {
        return Err(invalid("psi is (M, points), A and D are (M, M)"));
    }
    let _memory = ctx.reserve(
        product(&[m, points, std::mem::size_of::<C64>()])?
            .checked_add(product(&[points, std::mem::size_of::<f64>()])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let mut phi = vec![C64::new(0., 0.); m * points];
    for p in 0..m {
        for mu in 0..m {
            let coefficient = a[mu * m + p];
            if coefficient == C64::new(0., 0.) {
                continue;
            }
            for (out, &value) in phi[p * points..(p + 1) * points]
                .iter_mut()
                .zip(&psi[mu * points..(mu + 1) * points])
            {
                *out += coefficient * value;
            }
        }
    }
    let mut density = vec![0.; points];
    for p in 0..m {
        for q in 0..m {
            let weight = d[p * m + q];
            if weight == 0. {
                continue;
            }
            for g in 0..points {
                density[g] += weight * (phi[p * points + g].conj() * phi[q * points + g]).re;
            }
        }
    }
    Ok(density)
}

/// The spin-summed spatial density matrices of spin-orbital ones (`2M`, alpha modes first): `D_pq =
/// g_pq + g_{p+M,q+M}` and, given the `(2M)^4` two-body one, `Gamma = aaaa + abab + baba + bbbb`.
pub fn spatial_rdms(
    gamma: &[f64],
    gamma2: Option<&[f64]>,
    m: usize,
) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    let dim = 2 * m;
    if gamma.len() != dim * dim || gamma2.is_some_and(|g| g.len() != dim.pow(4)) {
        return Err(invalid(
            "the spin-orbital density matrices must be (2M, 2M) and (2M)^4",
        ));
    }
    let mut d = vec![0.0_f64; m * m];
    for p in 0..m {
        for q in 0..m {
            d[p * m + q] = gamma[p * dim + q] + gamma[(p + m) * dim + (q + m)];
        }
    }
    let g = gamma2.map(|g2| {
        let mut g = vec![0.0_f64; m * m * m * m];
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        g[((p * m + q) * m + r) * m + s] = g2[((p * dim + q) * dim + r) * dim + s]
                            + g2[((p * dim + (q + m)) * dim + r) * dim + (s + m)]
                            + g2[(((p + m) * dim + q) * dim + (r + m)) * dim + s]
                            + g2[(((p + m) * dim + (q + m)) * dim + (r + m)) * dim + (s + m)];
                    }
                }
            }
        }
        g
    });
    Ok((d, g))
}

/// Transform spinor-MO density matrices (`(2M, 2M)` and optional `(2M)^4`) into the
/// spin-summed Loewdin-orthonormalized spatial basis (`(M, M)` and optional `M^4`) using
/// the spinor MO coefficients `v` (`(2M, 2M)` row-major, alpha rows first then beta rows).
pub fn spinor_spatial_rdms(
    gamma: &[num_complex::Complex64],
    gamma2: Option<&[num_complex::Complex64]>,
    v: &[num_complex::Complex64],
    m: usize,
) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
    use num_complex::Complex64 as C64;
    let dim = 2 * m;
    if gamma.len() != dim * dim
        || v.len() != dim * dim
        || gamma2.is_some_and(|g| g.len() != dim.pow(4))
    {
        return Err(invalid(
            "spinor density matrices and coefficients must have dimension 2M",
        ));
    }
    // D_{mu, nu} = Re sum_{p,q} gamma_{p,q} (V_{alpha, mu, p}^* V_{alpha, nu, q} + V_{beta, mu, p}^* V_{beta, nu, q})
    //            = Re sum_s (V_s * gamma * V_s^dagger)_{mu, nu}
    let mut d = vec![0.0_f64; m * m];
    for spin in 0..2 {
        let off = spin * m;
        // tmp_{mu, q} = sum_p V_{s, mu, p} * gamma_{p, q}
        let mut tmp = vec![C64::new(0., 0.); m * dim];
        for mu in 0..m {
            for p in 0..dim {
                let v_mp = v[(off + mu) * dim + p];
                if v_mp == C64::new(0., 0.) {
                    continue;
                }
                for q in 0..dim {
                    tmp[mu * dim + q] += v_mp * gamma[p * dim + q];
                }
            }
        }
        // D_{mu, nu} += Re sum_q tmp_{mu, q} * V_{s, nu, q}^*
        for mu in 0..m {
            for nu in 0..m {
                let mut sum = C64::new(0., 0.);
                for q in 0..dim {
                    sum += tmp[mu * dim + q] * v[(off + nu) * dim + q].conj();
                }
                d[mu * m + nu] += sum.re;
            }
        }
    }
    let g = gamma2.map(|g2| {
        // `gamma2[p, q, r, s]` is in physicist's notation: electron 1 is `(p, r)`, electron 2 is `(q, s)`.
        // Pair-transformation matrix T[(mu, lambda), (p, r)] = V_{a,mu,p}^* V_{a,lambda,r} + V_{b,mu,p}^* V_{b,lambda,r}.
        let mm = m * m;
        let dd = dim * dim;
        let mut t = vec![C64::new(0., 0.); mm * dd];
        for mu in 0..m {
            for lambda in 0..m {
                let ml = mu * m + lambda;
                for p in 0..dim {
                    let va_mp = v[mu * dim + p].conj();
                    let vb_mp = v[(m + mu) * dim + p].conj();
                    for r in 0..dim {
                        t[ml * dd + p * dim + r] =
                            va_mp * v[lambda * dim + r] + vb_mp * v[(m + lambda) * dim + r];
                    }
                }
            }
        }
        // First contraction over electron 1 `(p, r) -> (mu, lambda)`:
        // half[ml, q, s] = sum_{p, r} T[ml, p, r] * g2[p, q, r, s]
        let mut half = vec![C64::new(0., 0.); mm * dd];
        for ml in 0..mm {
            for p in 0..dim {
                for r in 0..dim {
                    let w = t[ml * dd + p * dim + r];
                    if w == C64::new(0., 0.) {
                        continue;
                    }
                    for q in 0..dim {
                        for s in 0..dim {
                            half[ml * dd + q * dim + s] +=
                                w * g2[((p * dim + q) * dim + r) * dim + s];
                        }
                    }
                }
            }
        }
        // Second contraction over electron 2 `(q, s) -> (nu, sigma)`:
        // out[mu, nu, lambda, sigma] = Re sum_{q, s} half[ml, q, s] * T[ns, q, s]
        let mut out = vec![0.0_f64; mm * mm];
        for mu in 0..m {
            for lambda in 0..m {
                let ml = mu * m + lambda;
                for nu in 0..m {
                    for sigma in 0..m {
                        let ns = nu * m + sigma;
                        let mut sum = C64::new(0., 0.);
                        for qs in 0..dd {
                            sum += half[ml * dd + qs] * t[ns * dd + qs];
                        }
                        out[((mu * m + nu) * m + lambda) * m + sigma] = sum.re;
                    }
                }
            }
        }
        out
    });
    Ok((d, g))
}

/// The pair densities `psi_b psi_d` of `m` orbitals on `points` grid points (rows `b * m + d`).
pub fn pair_densities(psi: &[f64], m: usize, points: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; m * m * points];
    for b in 0..m {
        let psi_b = &psi[b * points..(b + 1) * points];
        for d in 0..m {
            let psi_d = &psi[d * points..(d + 1) * points];
            let row = &mut out[(b * m + d) * points..(b * m + d + 1) * points];
            for g in 0..points {
                row[g] = psi_b[g] * psi_d[g];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64 as C64;

    #[test]
    fn spinor_spatial_rdms_with_block_diagonal_v_matches_collinear_spatial_rdms() {
        let m = 2;
        let dim = 2 * m;
        let mut g1 = vec![0.0_f64; dim * dim];
        g1[0] = 0.8;
        g1[1] = 0.2;
        g1[dim] = 0.2;
        g1[dim + 1] = 0.2;
        g1[2 * dim + 2] = 0.7;
        g1[2 * dim + 3] = -0.1;
        g1[3 * dim + 2] = -0.1;
        g1[3 * dim + 3] = 0.3;
        let mut g2 = vec![0.0_f64; dim.pow(4)];
        for p in 0..dim {
            for q in 0..dim {
                for r in 0..dim {
                    for s in 0..dim {
                        g2[((p * dim + q) * dim + r) * dim + s] = g1[p * dim + q] * g1[r * dim + s]
                            - 0.5 * g1[p * dim + s] * g1[r * dim + q];
                    }
                }
            }
        }
        let (d_col, g_col) = spatial_rdms(&g1, Some(&g2), m).unwrap();
        let g_col = g_col.unwrap();

        let mut v = vec![C64::new(0., 0.); dim * dim];
        for i in 0..dim {
            v[i * dim + i] = C64::new(1., 0.);
        }
        let g1_c: Vec<C64> = g1.iter().map(|&x| C64::new(x, 0.)).collect();
        let g2_c: Vec<C64> = g2.iter().map(|&x| C64::new(x, 0.)).collect();
        let (d_sp, g_sp) = spinor_spatial_rdms(&g1_c, Some(&g2_c), &v, m).unwrap();
        let g_sp = g_sp.unwrap();
        for (a, b) in d_col.iter().zip(&d_sp) {
            assert!((a - b).abs() < 1e-13);
        }
        for (a, b) in g_col.iter().zip(&g_sp) {
            assert!((a - b).abs() < 1e-13);
        }
    }
}
