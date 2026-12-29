//! The two-body tensor of a periodic cell from its pair densities and their potentials, and the
//! spatial density matrices the finite-size schemes read.
//!
//! `raw[i, j] = sum_g rho_i(g) phi_j(g)` over the grid, every pair `i = (a, b)` of the `M` orbitals,
//! then the chemists' tensor in physicists' order scaled by the volume element, optionally rotated
//! by `X` (the Loewdin orthonormalization) and `V` (molecular orbitals): `out[p,q,r,s] = sum X[a,p]
//! X[b,q] X[c,r] X[d,s] eri[a,b,c,d]`, then the same with `V`.
use super::{lit, FiniteReal};
use crate::invalid;
use mandacaru_math::{product, Context, Result};
use num_complex::Complex;

/// The `(M, M, M, M)` tensor of `m` orbitals from `rho` and `phi`, each `(M^2, points)` row-major.
pub fn pair_two_body<R: FiniteReal>(
    ctx: &Context,
    (rho, phi): (&[R], &[R]),
    (points, dv, m): (usize, R, usize),
    (x, v): (Option<&[R]>, Option<&[R]>),
) -> Result<Vec<R>> {
    let m2 = product(&[m, m])?;
    if rho.len() != product(&[m2, points])? || phi.len() != rho.len() || !dv.is_finite_value() {
        return Err(invalid(
            "the pair densities and potentials must both be (M^2, points)",
        ));
    }
    // The raw product, the tensor and the four rotation scratches.
    let _memory = ctx.reserve(product(&[m2, m2, 6, std::mem::size_of::<R>()])?)?;
    let mut raw = vec![R::ZERO; m2 * m2];
    for i in 0..m2 {
        let row = &rho[i * points..(i + 1) * points];
        for j in 0..m2 {
            let col = &phi[j * points..(j + 1) * points];
            raw[i * m2 + j] = row.iter().zip(col).map(|(a, b)| *a * *b).sum();
        }
    }
    let raw_slice = raw.as_slice();
    let mut eri = vec![R::ZERO; m * m * m * m];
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

    let mut cur = eri;
    for matrix in [x, v].into_iter().flatten() {
        if matrix.len() != m * m {
            return Err(invalid("X and V must be (M, M)"));
        }
        cur = transform_four(&cur, matrix, m);
    }
    Ok(cur)
}

/// `out[p,q,r,s] = sum X[a,p] X[b,q] X[c,r] X[d,s] t[a,b,c,d]`, four successive contractions.
fn transform_four<R: FiniteReal>(cur: &[R], x: &[R], m: usize) -> Vec<R> {
    let mut t1 = vec![R::ZERO; m * m * m * m];
    for a in 0..m {
        for p in 0..m {
            let x_ap = x[a * m + p];
            if x_ap == R::ZERO {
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
    let mut t2 = vec![R::ZERO; m * m * m * m];
    for b in 0..m {
        for q in 0..m {
            let x_bq = x[b * m + q];
            if x_bq == R::ZERO {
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
    let mut t3 = vec![R::ZERO; m * m * m * m];
    for c in 0..m {
        for r in 0..m {
            let x_cr = x[c * m + r];
            if x_cr == R::ZERO {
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
    let mut t4 = vec![R::ZERO; m * m * m * m];
    for d in 0..m {
        for s in 0..m {
            let x_ds = x[d * m + s];
            if x_ds == R::ZERO {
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
    t4
}

/// `A = X V` as a complex `(M, M)` row-major matrix: `X` the real Loewdin orthonormalization and
/// `V` the molecular orbitals, either absent for the identity.
pub fn orbital_rotation<R: FiniteReal>(
    m: usize,
    x: Option<&[R]>,
    v: Option<&[Complex<R>]>,
) -> Result<Vec<Complex<R>>> {
    let mm = product(&[m, m])?;
    if x.is_some_and(|x| x.len() != mm) || v.is_some_and(|v| v.len() != mm) {
        return Err(invalid("the orbital rotations must be (M, M)"));
    }
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut a: Vec<Complex<R>> = match x {
        Some(x) => x
            .iter()
            .map(|&value| Complex::new(value, R::ZERO))
            .collect(),
        None => (0..mm)
            .map(|k| Complex::new(if k / m == k % m { R::ONE } else { R::ZERO }, R::ZERO))
            .collect(),
    };
    if let Some(v) = v {
        let mut out = vec![zero; mm];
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
pub fn rotated_density<R: FiniteReal>(
    ctx: &Context,
    psi: &[R],
    points: usize,
    a: &[Complex<R>],
    d: &[R],
    m: usize,
) -> Result<Vec<R>> {
    let mm = product(&[m, m])?;
    if psi.len() != product(&[m, points])? || a.len() != mm || d.len() != mm {
        return Err(invalid("psi is (M, points), A and D are (M, M)"));
    }
    let _memory = ctx.reserve(
        product(&[m, points, std::mem::size_of::<Complex<R>>()])?
            .checked_add(product(&[points, std::mem::size_of::<R>()])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut phi = vec![zero; m * points];
    for p in 0..m {
        for mu in 0..m {
            let coefficient = a[mu * m + p];
            if coefficient == zero {
                continue;
            }
            for (out, &value) in phi[p * points..(p + 1) * points]
                .iter_mut()
                .zip(&psi[mu * points..(mu + 1) * points])
            {
                *out += coefficient.scale(value);
            }
        }
    }
    Ok(orbital_density(&phi, points, d, m))
}

/// `rho(g) = Re sum_pq D_pq conj(phi_p(g)) phi_q(g)` of the orbitals `phi` (`(M, points)`).
pub fn orbital_density<R: FiniteReal>(
    phi: &[Complex<R>],
    points: usize,
    d: &[R],
    m: usize,
) -> Vec<R> {
    let mut density = vec![R::ZERO; points];
    for p in 0..m {
        for q in 0..m {
            let weight = d[p * m + q];
            if weight == R::ZERO {
                continue;
            }
            for g in 0..points {
                density[g] += weight * (phi[p * points + g].conj() * phi[q * points + g]).re;
            }
        }
    }
    density
}

/// The spin-summed spatial density matrices of spin-orbital ones (`2M`, alpha modes first): `D_pq =
/// g_pq + g_{p+M,q+M}` and, given the `(2M)^4` two-body one, `Gamma = aaaa + abab + baba + bbbb`.
pub fn spatial_rdms<R: FiniteReal>(
    gamma: &[R],
    gamma2: Option<&[R]>,
    m: usize,
) -> Result<(Vec<R>, Option<Vec<R>>)> {
    let dim = 2 * m;
    if gamma.len() != dim * dim || gamma2.is_some_and(|g| g.len() != dim.pow(4)) {
        return Err(invalid(
            "the spin-orbital density matrices must be (2M, 2M) and (2M)^4",
        ));
    }
    let mut d = vec![R::ZERO; m * m];
    for p in 0..m {
        for q in 0..m {
            d[p * m + q] = gamma[p * dim + q] + gamma[(p + m) * dim + (q + m)];
        }
    }
    let g = gamma2.map(|g2| {
        let mut g = vec![R::ZERO; m * m * m * m];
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
pub fn spinor_spatial_rdms<R: FiniteReal>(
    gamma: &[Complex<R>],
    gamma2: Option<&[Complex<R>]>,
    v: &[Complex<R>],
    m: usize,
) -> Result<(Vec<R>, Option<Vec<R>>)> {
    let dim = 2 * m;
    if gamma.len() != dim * dim
        || v.len() != dim * dim
        || gamma2.is_some_and(|g| g.len() != dim.pow(4))
    {
        return Err(invalid(
            "spinor density matrices and coefficients must have dimension 2M",
        ));
    }
    let zero = Complex::new(R::ZERO, R::ZERO);
    // D_{mu, nu} = Re sum_{p,q} gamma_{p,q} (V_{alpha, mu, p}^* V_{alpha, nu, q} + V_{beta, mu, p}^* V_{beta, nu, q}),
    // `gamma_{p,q} = <a_p^+ a_q>`: the orbital of the created index is conjugated, as in the pair
    // matrix of `gamma2` below.
    let mut d = vec![R::ZERO; m * m];
    for spin in 0..2 {
        let off = spin * m;
        // tmp_{mu, q} = sum_p V_{s, mu, p}^* * gamma_{p, q}
        let mut tmp = vec![zero; m * dim];
        for mu in 0..m {
            for p in 0..dim {
                let v_mp = v[(off + mu) * dim + p].conj();
                if v_mp == zero {
                    continue;
                }
                for q in 0..dim {
                    tmp[mu * dim + q] += v_mp * gamma[p * dim + q];
                }
            }
        }
        // D_{mu, nu} += Re sum_q tmp_{mu, q} * V_{s, nu, q}
        for mu in 0..m {
            for nu in 0..m {
                let mut sum = zero;
                for q in 0..dim {
                    sum += tmp[mu * dim + q] * v[(off + nu) * dim + q];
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
        let mut t = vec![zero; mm * dd];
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
        let mut half = vec![zero; mm * dd];
        for ml in 0..mm {
            for p in 0..dim {
                for r in 0..dim {
                    let w = t[ml * dd + p * dim + r];
                    if w == zero {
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
        let mut out = vec![R::ZERO; mm * mm];
        for mu in 0..m {
            for lambda in 0..m {
                let ml = mu * m + lambda;
                for nu in 0..m {
                    for sigma in 0..m {
                        let ns = nu * m + sigma;
                        let mut sum = zero;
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

/// The density matrices of an active-space state in the whole orbital set of `m` orbitals: the
/// frozen orbitals `core` doubly occupied, the active block at `active`, and, with `rotation`
/// (`(m, m)` row-major, columns the rotated orbitals `core`/`active` index), turned back into the
/// unrotated orbitals. The frozen electrons are uncorrelated, so every element of `Gamma` with a
/// frozen index is `D_pr D_qs - D_ps D_qr / 2`.
pub fn expand_active_rdms<R: FiniteReal>(
    m: usize,
    (core, active): (&[usize], &[usize]),
    (d_active, gamma_active): (&[R], &[R]),
    rotation: Option<&[R]>,
) -> Result<(Vec<R>, Vec<R>)> {
    let n = active.len();
    if d_active.len() != n * n
        || gamma_active.len() != n.pow(4)
        || core.iter().chain(active).any(|&p| p >= m)
        || rotation.is_some_and(|u| u.len() != m * m)
    {
        return Err(invalid(
            "the active density matrices do not match the orbital partition",
        ));
    }
    let mut d = vec![R::ZERO; m * m];
    for &p in core {
        d[p * m + p] = lit(2.0);
    }
    for (i, &p) in active.iter().enumerate() {
        for (j, &q) in active.iter().enumerate() {
            d[p * m + q] = d_active[i * n + j];
        }
    }
    let half: R = lit(0.5);
    let mut slot = vec![None; m];
    for (i, &p) in active.iter().enumerate() {
        slot[p] = Some(i);
    }
    let mut g = vec![R::ZERO; m.pow(4)];
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    g[((p * m + q) * m + r) * m + s] = match (slot[p], slot[q], slot[r], slot[s]) {
                        (Some(a), Some(b), Some(c), Some(e)) => {
                            gamma_active[((a * n + b) * n + c) * n + e]
                        }
                        _ => d[p * m + r] * d[q * m + s] - half * d[p * m + s] * d[q * m + r],
                    };
                }
            }
        }
    }
    if let Some(u) = rotation {
        // D' = U D U^T and Gamma'_abcd = U_ap U_bq U_cr U_ds Gamma_pqrs: `transform_four` sums
        // the first index of its matrix, so it takes the transpose.
        let mut transposed = vec![R::ZERO; m * m];
        for a in 0..m {
            for p in 0..m {
                transposed[p * m + a] = u[a * m + p];
            }
        }
        let mut half_d = vec![R::ZERO; m * m];
        for a in 0..m {
            for q in 0..m {
                half_d[a * m + q] = (0..m).map(|p| u[a * m + p] * d[p * m + q]).sum();
            }
        }
        for a in 0..m {
            for b in 0..m {
                d[a * m + b] = (0..m).map(|q| half_d[a * m + q] * u[b * m + q]).sum();
            }
        }
        g = transform_four(&g, &transposed, m);
    }
    Ok((d, g))
}

/// The pair densities `psi_b psi_d` of `m` orbitals on `points` grid points (rows `b * m + d`).
pub fn pair_densities<R: FiniteReal>(psi: &[R], m: usize, points: usize) -> Vec<R> {
    let mut out = vec![R::ZERO; m * m * points];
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

    #[test]
    fn spinor_spatial_rdms_conjugate_the_orbital_of_the_created_index() {
        // One electron in (p0 + i p1)/sqrt(2) with spinors p0 = chi0, p1 = i chi1 (spin up):
        // the wave function is (chi0 - chi1)/sqrt(2), so the bond density is negative.
        let (m, dim) = (2, 4);
        let c = [C64::new(0.5_f64.sqrt(), 0.), C64::new(0., 0.5_f64.sqrt())];
        let mut gamma = vec![C64::new(0., 0.); dim * dim];
        for p in 0..2 {
            for q in 0..2 {
                gamma[p * dim + q] = c[p].conj() * c[q];
            }
        }
        let mut v = vec![C64::new(0., 0.); dim * dim];
        v[0] = C64::new(1., 0.);
        v[dim + 1] = C64::new(0., 1.);
        let (d, _) = spinor_spatial_rdms(&gamma, None, &v, m).unwrap();
        for (value, expected) in d.iter().zip([0.5, -0.5, -0.5, 0.5]) {
            assert!((value - expected).abs() < 1e-13, "{d:?}");
        }
    }
}
