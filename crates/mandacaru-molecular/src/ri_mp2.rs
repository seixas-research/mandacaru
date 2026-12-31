//! Canonical RI-MP2 Natural Orbitals (`RI-MP2-NO` for closed-shell RHF/RKS and spin-averaged
//! `RI-MP2-UNO` for open-shell UHF/UKS) using 3-index `RI-V` / `RI-LVL` occupied-virtual factors
//! `B[(i, a), Q]` — never forming the full `O(o^2 v^2)` 4-index ERI tensor.
use crate::{
    correlation::{denominator_levels, Mp2Result},
    integrals::{Eri, MolecularIntegrals},
    invalid,
    real::MolecularReal,
    scf::MeanField,
};
use mandacaru_math::{gemm::real_product, linalg::real_eigen, Error, Result};
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;
use rayon::prelude::*;

/// Extract the occupied-virtual 3-index tensor `B[(i * n_virt + a), Q]` (`(n_occ * n_virt) x rank`)
/// in the `float64` path: uses `RI-V` / `RI-LVL` directly for `NAO` molecules, or extracts directly
/// from `Eri::Cholesky` factors for Gaussian/PAW molecules.
pub(crate) fn ov_three_center<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    c_occ_ortho: &DMatrix<R>,
    c_virt_ortho: &DMatrix<R>,
) -> Result<DMatrix<R>> {
    if std::mem::size_of::<R>() == 4 {
        return Err(Error::Unsupported(
            "RI-MP2 natural-orbital active-space selection is built at float64 only".into(),
        ));
    }
    let ctx = &integrals.context;
    if let Some(engine) = integrals.atomic.as_ref() {
        let c_occ_ao = real_product(&integrals.lowdin, c_occ_ortho);
        let c_virt_ao = real_product(&integrals.lowdin, c_virt_ortho);
        return crate::atom_centered::ri::ov_three_center(
            ctx,
            engine,
            &integrals.basis,
            &c_occ_ao,
            &c_virt_ao,
        );
    }
    // Non-NAO fallback (Gaussian / PAW): extract directly from Cholesky factors without forming
    // a 4-index tensor.
    let eri = R::whole_eri(integrals)?;
    let n_occ = c_occ_ortho.ncols();
    let n_virt = c_virt_ortho.ncols();
    let nov = n_occ * n_virt;
    match &*eri {
        Eri::Cholesky { m, rank, .. } => {
            let m = *m;
            let rank = *rank;
            let mut b = DMatrix::<R>::zeros(nov, rank);
            let cols: Vec<Vec<R>> = (0..rank)
                .into_par_iter()
                .map(|q| {
                    let f = eri.factor(q);
                    let f_mat = DMatrix::from_fn(m, m, |p, r| f[p * m + r]);
                    let ov = real_product(
                        &real_product(&c_occ_ortho.transpose(), &f_mat),
                        c_virt_ortho,
                    );
                    let mut out = Vec::with_capacity(nov);
                    for i in 0..n_occ {
                        for a in 0..n_virt {
                            out.push(ov[(i, a)]);
                        }
                    }
                    out
                })
                .collect();
            for (q, col) in cols.into_iter().enumerate() {
                for row in 0..nov {
                    b[(row, q)] = col[row];
                }
            }
            Ok(b)
        }
        _ => Err(Error::Unsupported(
            "RI-MP2 requires NAO (RI-V / RI-LVL) or Cholesky two-electron factors".into(),
        )),
    }
}

/// Slice `B_i` (`n_virt x rank`) for correlated occupied orbital `i`.
#[inline]
fn slice_occ<R: MolecularReal>(b: &DMatrix<R>, i: usize, n_virt: usize) -> DMatrix<R> {
    let rank = b.ncols();
    let row0 = i * n_virt;
    DMatrix::from_fn(n_virt, rank, |a, q| b[(row0 + a, q)])
}

/// Compute closed-shell 3-index RI-MP2 `(E_corr, D_oo^{(2)}, D_vv^{(2)})` for an arbitrary
/// orthonormal occupied/virtual subspace `(c_occ, c_virt)` with orbital energies `(eps_o, eps_v)`.
/// Used both by canonical `RI-MP2-NO` and by PBET embedded active-space compression.
pub(crate) fn closed_shell_blocks<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    c_occ: &DMatrix<R>,
    c_virt: &DMatrix<R>,
    eps_o: &[R],
    eps_v: &[R],
) -> Result<(R, DMatrix<R>, DMatrix<R>)> {
    let n_o = c_occ.ncols();
    let n_virt = c_virt.ncols();
    if n_o == 0 || n_virt == 0 {
        return Err(invalid(
            "RI-MP2 requires at least one correlated occupied and one virtual orbital",
        ));
    }
    let b = ov_three_center(integrals, c_occ, c_virt)?;
    let b_slices: Vec<DMatrix<R>> = (0..n_o).map(|i| slice_occ(&b, i, n_virt)).collect();
    let two = R::constant(2.);
    let floor = R::constant(1e-12);
    // Stream over index `k`: each `k` computes all `i in 0..n_o` amplitudes `T^{ik}` (size `n_o x n_v^2`)
    // and accumulates `E_MP2`, `D_vv`, and `D_oo` via BLAS3 GEMMs with exact `Tr(D_oo) + Tr(D_vv) = 0`.
    let per_k: Vec<(R, DMatrix<R>, DMatrix<R>)> = (0..n_o)
        .into_par_iter()
        .map(|k| {
            let bk_t = b_slices[k].transpose();
            let ek = eps_o[k];
            let mut e_k = R::ZERO;
            let mut dvv_k = DMatrix::<R>::zeros(n_virt, n_virt);
            let mut t_mat = DMatrix::<R>::zeros(n_o, n_virt * n_virt);
            let mut tt_mat = DMatrix::<R>::zeros(n_o, n_virt * n_virt);
            for i in 0..n_o {
                let k_ik = real_product(&b_slices[i], &bk_t);
                let eik = eps_o[i] + ek;
                let mut t_ik = DMatrix::<R>::zeros(n_virt, n_virt);
                for a in 0..n_virt {
                    for b_idx in 0..n_virt {
                        let denom = eik - eps_v[a] - eps_v[b_idx];
                        let denom = if denom.mag() < floor {
                            if denom < R::ZERO {
                                -floor
                            } else {
                                floor
                            }
                        } else {
                            denom
                        };
                        t_ik[(a, b_idx)] = k_ik[(a, b_idx)] / denom;
                    }
                }
                let mut tt_ik = DMatrix::<R>::zeros(n_virt, n_virt);
                for a in 0..n_virt {
                    for b_idx in 0..n_virt {
                        let val = two * t_ik[(a, b_idx)] - t_ik[(b_idx, a)];
                        tt_ik[(a, b_idx)] = val;
                        e_k += k_ik[(a, b_idx)] * val;
                        let col = a * n_virt + b_idx;
                        t_mat[(i, col)] = t_ik[(a, b_idx)];
                        tt_mat[(i, col)] = val;
                    }
                }
                // D_vv += 2 * T^{ik}^T * \tilde{T}^{ik}
                dvv_k += real_product(&t_ik.transpose(), &tt_ik) * two;
            }
            // D_oo -= 2 * sum_{a,b} T^{ik}_{ab} * \tilde{T}^{jk}_{ab}
            let doo_k = real_product(&t_mat, &tt_mat.transpose()) * (-two);
            (e_k, doo_k, dvv_k)
        })
        .collect();
    let mut e_mp2 = R::ZERO;
    let mut doo_corr = DMatrix::<R>::zeros(n_o, n_o);
    let mut dvv = DMatrix::<R>::zeros(n_virt, n_virt);
    for (ek, dook, dvvk) in per_k {
        e_mp2 += ek;
        doo_corr += dook;
        dvv += dvvk;
    }
    let half = R::constant(0.5);
    doo_corr = (&doo_corr + doo_corr.transpose()) * half;
    dvv = (&dvv + dvv.transpose()) * half;
    Ok((e_mp2, doo_corr, dvv))
}

/// Compute open-shell 3-index RI-MP2 `(E_corr, [D_oo^a, D_oo^b], [D_vv^a, D_vv^b])` for arbitrary
/// spin-separated orthonormal subspaces (used by PBET unrestricted active-space compression).
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn open_shell_blocks<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    c_occ_a: &DMatrix<R>,
    c_virt_a: &DMatrix<R>,
    c_occ_b: &DMatrix<R>,
    c_virt_b: &DMatrix<R>,
    eps_oa: &[R],
    eps_va: &[R],
    eps_ob: &[R],
    eps_vb: &[R],
) -> Result<(R, [DMatrix<R>; 2], [DMatrix<R>; 2])> {
    let (n_oa, n_va) = (c_occ_a.ncols(), c_virt_a.ncols());
    let (n_ob, n_vb) = (c_occ_b.ncols(), c_virt_b.ncols());
    if (n_oa == 0 || n_va == 0) && (n_ob == 0 || n_vb == 0) {
        return Err(invalid(
            "open-shell RI-MP2 requires correlated occupied and virtual orbitals",
        ));
    }
    let ba_slices: Vec<DMatrix<R>> = if n_oa > 0 && n_va > 0 {
        let b_a = ov_three_center(integrals, c_occ_a, c_virt_a)?;
        (0..n_oa).map(|i| slice_occ(&b_a, i, n_va)).collect()
    } else {
        Vec::new()
    };
    let bb_slices: Vec<DMatrix<R>> = if n_ob > 0 && n_vb > 0 {
        let b_b = ov_three_center(integrals, c_occ_b, c_virt_b)?;
        (0..n_ob).map(|i| slice_occ(&b_b, i, n_vb)).collect()
    } else {
        Vec::new()
    };
    let (e_aa, dooa_ss, dvva_ss) = same_spin_block(&ba_slices, eps_oa, eps_va);
    let (e_bb, doob_ss, dvvb_ss) = same_spin_block(&bb_slices, eps_ob, eps_vb);
    let (e_ab, dooa_os, dvva_os, doob_os, dvvb_os) =
        opposite_spin_block(&ba_slices, &bb_slices, eps_oa, eps_va, eps_ob, eps_vb);
    let half = R::constant(0.5);
    let mut dooa = dooa_ss + dooa_os;
    dooa = (&dooa + dooa.transpose()) * half;
    let mut doob = doob_ss + doob_os;
    doob = (&doob + doob.transpose()) * half;
    let mut dvva = dvva_ss + dvva_os;
    dvva = (&dvva + dvva.transpose()) * half;
    let mut dvvb = dvvb_ss + dvvb_os;
    dvvb = (&dvvb + dvvb.transpose()) * half;
    Ok((e_aa + e_bb + e_ab, [dooa, doob], [dvva, dvvb]))
}

/// Closed-shell DLPNO-MP2 inside an embedded active subspace `(c_occ, c_virt)` orthogonal to the
/// environment: localizes `c_occ` (Pipek-Mezey), forms 3-index RI pair exchange matrices, applies
/// `pair_cutoff` (`T_CutPairs`) and `pno_cutoff` (`T_CutPNO`), solves coupled `F_ij` (or
/// semi-canonical when `semicanonical` is true), and returns `(E_corr, D_oo^{(2)}, D_vv^{(2)})`
/// in the input `(c_occ, c_virt)` frame with exact `Tr(D_oo) + Tr(D_vv) = 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn embedded_dlpno_closed_shell_blocks<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    c_occ: &DMatrix<R>,
    c_virt: &DMatrix<R>,
    eps_o: &[R],
    eps_v: &[R],
    pno_cutoff: f64,
    pair_cutoff: f64,
    semicanonical: bool,
) -> Result<(R, DMatrix<R>, DMatrix<R>)> {
    let m = c_occ.nrows();
    let n = c_occ.ncols();
    let n_v = c_virt.ncols();
    if n == 0 || n_v == 0 {
        return Err(invalid(
            "embedded DLPNO-MP2 requires correlated occupied and virtual orbitals",
        ));
    }
    // Pipek-Mezey localization of subsystem A's valence occupied orbitals (Löwdin populations).
    let rotation = if n == 1 {
        DMatrix::identity(1, 1)
    } else {
        let atoms = integrals.geometry.numbers().len();
        let mut q_atoms: Vec<DMatrix<R>> = Vec::with_capacity(atoms);
        for atom in 0..atoms {
            let mut q = DMatrix::<R>::zeros(n, n);
            for mu in 0..m {
                if integrals.basis.orbitals[mu].atom != atom {
                    continue;
                }
                for i in 0..n {
                    let ci = c_occ[(mu, i)];
                    for j in i..n {
                        let prod = ci * c_occ[(mu, j)];
                        q[(i, j)] += prod;
                        if i != j {
                            q[(j, i)] += prod;
                        }
                    }
                }
            }
            q_atoms.push(q);
        }
        let pm =
            mandacaru_math::localization::pipek_mezey(&mut q_atoms, 2, 200, R::constant(1e-10))?;
        if pm.converged {
            pm.rotation
        } else {
            DMatrix::identity(n, n)
        }
    };
    let c_lmo = real_product(c_occ, &rotation);
    let f_occ_diag = DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(eps_o));
    let f_occ = real_product(&real_product(&rotation.transpose(), &f_occ_diag), &rotation);
    let f_virt = DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(eps_v));
    let b = ov_three_center(integrals, &c_lmo, c_virt)?;
    let b_slices: Vec<DMatrix<R>> = (0..n).map(|i| slice_occ(&b, i, n_v)).collect();

    struct EmbPair<R: MolecularReal> {
        i: usize,
        j: usize,
        u: DMatrix<R>,
        eps: Vec<R>,
        k: DMatrix<R>,
        t: DMatrix<R>,
    }

    let two = R::constant(2.);
    let half = R::constant(0.5);
    let floor = R::constant(1e-12);
    let pno_cut = R::constant(pno_cutoff);
    let pair_cut = R::constant(pair_cutoff);
    let pair_indices: Vec<(usize, usize)> =
        (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
    let built: Result<Vec<Option<EmbPair<R>>>> = pair_indices
        .into_par_iter()
        .map(|(i, j)| {
            let k = real_product(&b_slices[i], &b_slices[j].transpose());
            let fii_fjj = f_occ[(i, i)] + f_occ[(j, j)];
            let t0 = DMatrix::from_fn(n_v, n_v, |a, b_idx| {
                let d = eps_v[a] + eps_v[b_idx] - fii_fjj;
                let d = if d.mag() < floor {
                    if d < R::ZERO {
                        -floor
                    } else {
                        floor
                    }
                } else {
                    d
                };
                -k[(a, b_idx)] / d
            });
            let tt = &t0 * two - t0.transpose();
            if pair_cutoff > 0.0 && i != j {
                let e_pair = (two * k.component_mul(&tt).sum()).mag();
                if e_pair < pair_cut {
                    return Ok(None);
                }
            }
            let d_pair = (tt.transpose() * &t0 + &tt * t0.transpose())
                * (two / if i == j { two } else { R::ONE });
            let (occs, vecs) = real_eigen((&d_pair + d_pair.transpose()) * half)?;
            let mut keep: Vec<usize> = occs
                .iter()
                .enumerate()
                .filter(|(_, &v)| pno_cutoff == 0.0 || v >= pno_cut)
                .map(|(idx, _)| idx)
                .collect();
            if keep.is_empty() {
                keep.push(n_v - 1);
            }
            let v_keep = DMatrix::from_fn(n_v, keep.len(), |r, c_idx| vecs[(r, keep[c_idx])]);
            let f_pno = real_product(&real_product(&v_keep.transpose(), &f_virt), &v_keep);
            let (ep, w) = real_eigen((&f_pno + f_pno.transpose()) * half)?;
            let u = real_product(&v_keep, &w);
            let k_pno = real_product(&real_product(&u.transpose(), &k), &u);
            let np = ep.len();
            let t = DMatrix::from_fn(np, np, |a, b_idx| {
                let d = ep[a] + ep[b_idx] - fii_fjj;
                let d = if d.mag() < floor {
                    if d < R::ZERO {
                        -floor
                    } else {
                        floor
                    }
                } else {
                    d
                };
                -k_pno[(a, b_idx)] / d
            });
            Ok(Some(EmbPair {
                i,
                j,
                u,
                eps: ep,
                k: k_pno,
                t,
            }))
        })
        .collect();
    let mut pairs: Vec<EmbPair<R>> = Vec::new();
    let mut lookup = vec![usize::MAX; n * n];
    for p in built?.into_iter().flatten() {
        let idx = pairs.len();
        lookup[p.i * n + p.j] = idx;
        lookup[p.j * n + p.i] = idx;
        pairs.push(p);
    }
    let get_t = |pair: &EmbPair<R>, i: usize, j: usize| -> DMatrix<R> {
        if i <= j {
            pair.t.clone()
        } else {
            pair.t.transpose()
        }
    };
    if !semicanonical && !pairs.is_empty() {
        let coupling = R::constant(1e-6);
        let tol = R::constant(1e-8);
        let mut diis = crate::scf::Diis::new();
        for iter in 0..200usize {
            let mut next = Vec::with_capacity(pairs.len());
            let mut largest = R::ZERO;
            for pair in &pairs {
                let np = pair.eps.len();
                let mut res = &pair.k
                    + DMatrix::from_fn(np, np, |a, b_idx| {
                        (pair.eps[a] + pair.eps[b_idx]) * pair.t[(a, b_idx)]
                    });
                for k in 0..n {
                    let ik = lookup[k * n + pair.j];
                    if ik != usize::MAX && f_occ[(pair.i, k)].mag() > coupling {
                        let other = &pairs[ik];
                        let s = real_product(&pair.u.transpose(), &other.u);
                        res -= real_product(
                            &real_product(&s, &get_t(other, k, pair.j)),
                            &s.transpose(),
                        ) * f_occ[(pair.i, k)];
                    }
                    let kj = lookup[pair.i * n + k];
                    if kj != usize::MAX && f_occ[(k, pair.j)].mag() > coupling {
                        let other = &pairs[kj];
                        let s = real_product(&pair.u.transpose(), &other.u);
                        res -= real_product(
                            &real_product(&s, &get_t(other, pair.i, k)),
                            &s.transpose(),
                        ) * f_occ[(k, pair.j)];
                    }
                }
                let max_r = res.iter().fold(R::ZERO, |acc, v| acc.larger(v.mag()));
                largest = largest.larger(max_r);
                let fii_fjj = f_occ[(pair.i, pair.i)] + f_occ[(pair.j, pair.j)];
                next.push(
                    &pair.t
                        - DMatrix::from_fn(np, np, |a, b_idx| {
                            let d = pair.eps[a] + pair.eps[b_idx] - fii_fjj;
                            let d = if d.mag() < floor {
                                if d < R::ZERO {
                                    -floor
                                } else {
                                    floor
                                }
                            } else {
                                d
                            };
                            res[(a, b_idx)] / d
                        }),
                );
            }
            if iter >= 20 {
                let old: Vec<&DMatrix<R>> = pairs.iter().map(|p| &p.t).collect();
                crate::local_correlation::extrapolate_amplitudes(
                    &mut diis,
                    &old,
                    next.iter_mut().collect(),
                );
            }
            for (pair, t_new) in pairs.iter_mut().zip(next) {
                pair.t = t_new;
            }
            if largest < tol {
                break;
            }
        }
    }
    let mut e_mp2 = R::ZERO;
    let mut dvv = DMatrix::<R>::zeros(n_v, n_v);
    for pair in &pairs {
        e_mp2 += (if pair.i == pair.j { R::ONE } else { two })
            * pair
                .k
                .component_mul(&(&pair.t * two - pair.t.transpose()))
                .sum();
        for t in [
            Some(pair.t.clone()),
            (pair.i != pair.j).then(|| pair.t.transpose()),
        ]
        .into_iter()
        .flatten()
        {
            let core = real_product(&(&t * two - t.transpose()), &t.transpose());
            dvv += real_product(&real_product(&pair.u, &core), &pair.u.transpose()) * two;
        }
    }
    let local_doo = DMatrix::from_fn(n, n, |i, j| {
        let mut val = R::ZERO;
        for k in 0..n {
            let ik = lookup[i * n + k];
            let jk = lookup[j * n + k];
            if ik == usize::MAX || jk == usize::MAX {
                continue;
            }
            let pik = &pairs[ik];
            let pjk = &pairs[jk];
            let a = get_t(pik, i, k);
            let b = get_t(pjk, j, k);
            let s = real_product(&pik.u.transpose(), &pjk.u);
            let sb = real_product(&real_product(&s, &b), &s.transpose());
            val -= two * (&a * two - a.transpose()).component_mul(&sb).sum();
        }
        val
    });
    let doo_sym = (&local_doo + local_doo.transpose()) * half;
    let doo_canon = real_product(&real_product(&rotation, &doo_sym), &rotation.transpose());
    let dvv_sym = (&dvv + dvv.transpose()) * half;
    Ok((e_mp2, doo_canon, dvv_sym))
}

/// Closed-shell RI-MP2 energy and unrelaxed 1-RDM natural orbitals (`RHF` / `RKS`), excluding
/// `frozen` core orbitals from the MP2 correlation sum and 1-RDM.
pub fn closed_shell<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    frozen: &[usize],
) -> Result<Mp2Result<R>> {
    if reference.method != SpinRep::Restricted {
        return Err(invalid(
            "closed_shell RI-MP2 requires a restricted reference",
        ));
    }
    let ctx = &integrals.context;
    let m = integrals.m();
    let occupied = reference.particles[0];
    let n_virt = m - occupied;
    let corr_occ: Vec<usize> = (0..occupied).filter(|i| !frozen.contains(i)).collect();
    let n_o = corr_occ.len();
    if n_o == 0 || n_virt == 0 {
        return Err(invalid(
            "RI-MP2 requires at least one correlated occupied and one virtual orbital",
        ));
    }
    let c = &reference.model_orbitals;
    let c_occ = DMatrix::from_fn(m, n_o, |mu, idx| c[(mu, corr_occ[idx])].re);
    let c_virt = DMatrix::from_fn(m, n_virt, |mu, a| c[(mu, occupied + a)].re);
    let levels = denominator_levels(
        &reference.energies[0],
        occupied,
        R::constant(integrals.exchange_madelung()?),
    );
    let eps_o: Vec<R> = corr_occ.iter().map(|&i| levels[i]).collect();
    let eps_v: Vec<R> = (0..n_virt).map(|a| levels[occupied + a]).collect();
    let (e_mp2, doo_corr, dvv) = closed_shell_blocks(integrals, &c_occ, &c_virt, &eps_o, &eps_v)?;
    let two = R::constant(2.);
    // Diagonalize correlated occupied block `2 I + D_oo^{(2)}` (descending NOONs) and virtual
    // block `D_vv^{(2)}` (descending NOONs), keeping frozen core orbitals fixed at `n = 2.0`.
    let d_oo_corr_full = DMatrix::<R>::identity(n_o, n_o) * two + &doo_corr;
    let (o_vals, o_vecs) = real_eigen(d_oo_corr_full)?;
    let (v_vals, v_vecs) = real_eigen(dvv)?;
    let mut rotation = ctx.allocate::<R>(m * m)?;
    let rot_s = rotation.as_mut_slice();
    let mut occupied_occ = ctx.allocate::<R>(occupied)?;
    for &fi in frozen {
        if fi < occupied {
            rot_s[fi * m + fi] = R::ONE;
            occupied_occ.as_mut_slice()[fi] = two;
        }
    }
    for (idx, &target) in corr_occ.iter().enumerate() {
        let rev = n_o - 1 - idx;
        occupied_occ.as_mut_slice()[target] = o_vals[rev];
        for (src_idx, &source) in corr_occ.iter().enumerate() {
            rot_s[source * m + target] = o_vecs[(src_idx, rev)];
        }
    }
    let mut virtual_occ = ctx.allocate::<R>(n_virt)?;
    for idx in 0..n_virt {
        let rev = n_virt - 1 - idx;
        virtual_occ.as_mut_slice()[idx] = v_vals[rev];
        for a in 0..n_virt {
            rot_s[(occupied + a) * m + (occupied + idx)] = v_vecs[(a, rev)];
        }
    }
    // Occupied density in the already-natural occupied frame is diagonal with the exact NOONs.
    let mut occupied_density = ctx.allocate::<R>(occupied * occupied)?;
    for i in 0..occupied {
        occupied_density.as_mut_slice()[i * occupied + i] = occupied_occ.as_slice()[i];
    }
    Ok(Mp2Result {
        correlation_energy: e_mp2,
        occupied_occupations: occupied_occ,
        virtual_occupations: virtual_occ,
        rotation,
        occupied_density,
    })
}

/// Same-spin antisymmetrized MP2 contribution `(E_ss, D_oo^{(2)}, D_vv^{(2)})` for one spin channel.
fn same_spin_block<R: MolecularReal>(
    b_slices: &[DMatrix<R>],
    eps_o: &[R],
    eps_v: &[R],
) -> (R, DMatrix<R>, DMatrix<R>) {
    let n_o = b_slices.len();
    let n_v = eps_v.len();
    if n_o < 2 || n_v < 2 {
        return (R::ZERO, DMatrix::zeros(n_o, n_o), DMatrix::zeros(n_v, n_v));
    }
    let floor = R::constant(1e-12);
    let half = R::constant(0.5);
    let quarter = R::constant(0.25);
    let per_k: Vec<(R, DMatrix<R>, DMatrix<R>)> = (0..n_o)
        .into_par_iter()
        .map(|k| {
            let bk_t = b_slices[k].transpose();
            let ek = eps_o[k];
            let mut e_k = R::ZERO;
            let mut dvv_k = DMatrix::<R>::zeros(n_v, n_v);
            let mut t_mat = DMatrix::<R>::zeros(n_o, n_v * n_v);
            for i in 0..n_o {
                let k_ik = real_product(&b_slices[i], &bk_t);
                let eik = eps_o[i] + ek;
                let mut t_ik = DMatrix::<R>::zeros(n_v, n_v);
                for a in 0..n_v {
                    for b_idx in 0..n_v {
                        let anti = k_ik[(a, b_idx)] - k_ik[(b_idx, a)];
                        let denom = eik - eps_v[a] - eps_v[b_idx];
                        let denom = if denom.mag() < floor {
                            if denom < R::ZERO {
                                -floor
                            } else {
                                floor
                            }
                        } else {
                            denom
                        };
                        let t_val = anti / denom;
                        t_ik[(a, b_idx)] = t_val;
                        e_k += quarter * anti * t_val;
                        t_mat[(i, a * n_v + b_idx)] = t_val;
                    }
                }
                dvv_k += real_product(&t_ik.transpose(), &t_ik) * half;
            }
            let doo_k = real_product(&t_mat, &t_mat.transpose()) * (-half);
            (e_k, doo_k, dvv_k)
        })
        .collect();
    let mut e_ss = R::ZERO;
    let mut doo = DMatrix::<R>::zeros(n_o, n_o);
    let mut dvv = DMatrix::<R>::zeros(n_v, n_v);
    for (ek, dook, dvvk) in per_k {
        e_ss += ek;
        doo += dook;
        dvv += dvvk;
    }
    (e_ss, doo, dvv)
}

/// Opposite-spin MP2 contribution `(E_os, D_oo^a, D_vv^a, D_oo^b, D_vv^b)`.
#[allow(clippy::type_complexity)]
fn opposite_spin_block<R: MolecularReal>(
    ba: &[DMatrix<R>],
    bb: &[DMatrix<R>],
    eps_oa: &[R],
    eps_va: &[R],
    eps_ob: &[R],
    eps_vb: &[R],
) -> (R, DMatrix<R>, DMatrix<R>, DMatrix<R>, DMatrix<R>) {
    let n_oa = ba.len();
    let n_ob = bb.len();
    let n_va = eps_va.len();
    let n_vb = eps_vb.len();
    if n_oa == 0 || n_ob == 0 || n_va == 0 || n_vb == 0 {
        return (
            R::ZERO,
            DMatrix::zeros(n_oa, n_oa),
            DMatrix::zeros(n_va, n_va),
            DMatrix::zeros(n_ob, n_ob),
            DMatrix::zeros(n_vb, n_vb),
        );
    }
    let floor = R::constant(1e-12);
    // Stream over `k_b`: accumulate E_os, D_oo^a, D_vv^a, D_vv^b.
    let per_kb: Vec<(R, DMatrix<R>, DMatrix<R>, DMatrix<R>)> = (0..n_ob)
        .into_par_iter()
        .map(|kb| {
            let bb_t = bb[kb].transpose();
            let ek = eps_ob[kb];
            let mut e_k = R::ZERO;
            let mut dvva_k = DMatrix::<R>::zeros(n_va, n_va);
            let mut dvvb_k = DMatrix::<R>::zeros(n_vb, n_vb);
            let mut t_a = DMatrix::<R>::zeros(n_oa, n_va * n_vb);
            for ia in 0..n_oa {
                let k_mat = real_product(&ba[ia], &bb_t);
                let eik = eps_oa[ia] + ek;
                let mut t_mat = DMatrix::<R>::zeros(n_va, n_vb);
                for a in 0..n_va {
                    for b in 0..n_vb {
                        let denom = eik - eps_va[a] - eps_vb[b];
                        let denom = if denom.mag() < floor {
                            if denom < R::ZERO {
                                -floor
                            } else {
                                floor
                            }
                        } else {
                            denom
                        };
                        let t_val = k_mat[(a, b)] / denom;
                        t_mat[(a, b)] = t_val;
                        e_k += k_mat[(a, b)] * t_val;
                        t_a[(ia, a * n_vb + b)] = t_val;
                    }
                }
                // D_vv^a += T * T^T,  D_vv^b += T^T * T
                dvva_k += real_product(&t_mat, &t_mat.transpose());
                dvvb_k += real_product(&t_mat.transpose(), &t_mat);
            }
            let dooa_k = real_product(&t_a, &t_a.transpose()) * (-R::ONE);
            (e_k, dooa_k, dvva_k, dvvb_k)
        })
        .collect();
    let mut e_os = R::ZERO;
    let mut dooa = DMatrix::<R>::zeros(n_oa, n_oa);
    let mut dvva = DMatrix::<R>::zeros(n_va, n_va);
    let mut dvvb = DMatrix::<R>::zeros(n_vb, n_vb);
    for (ek, da, dva, dvb) in per_kb {
        e_os += ek;
        dooa += da;
        dvva += dva;
        dvvb += dvb;
    }
    // Stream over `i_a` to accumulate `D_oo^b` cleanly without storing the 4-index tensor.
    let per_ia: Vec<DMatrix<R>> = (0..n_oa)
        .into_par_iter()
        .map(|ia| {
            let eia = eps_oa[ia];
            let mut t_b = DMatrix::<R>::zeros(n_ob, n_va * n_vb);
            for jb in 0..n_ob {
                let k_mat = real_product(&ba[ia], &bb[jb].transpose());
                let eij = eia + eps_ob[jb];
                for a in 0..n_va {
                    for b in 0..n_vb {
                        let denom = eij - eps_va[a] - eps_vb[b];
                        let denom = if denom.mag() < floor {
                            if denom < R::ZERO {
                                -floor
                            } else {
                                floor
                            }
                        } else {
                            denom
                        };
                        t_b[(jb, a * n_vb + b)] = k_mat[(a, b)] / denom;
                    }
                }
            }
            real_product(&t_b, &t_b.transpose()) * (-R::ONE)
        })
        .collect();
    let mut doob = DMatrix::<R>::zeros(n_ob, n_ob);
    for db in per_ia {
        doob += db;
    }
    (e_os, dooa, dvva, doob, dvvb)
}

/// Open-shell `RI-MP2-UNO`: computes spin-unrestricted RI-MP2 1-RDMs `gamma^a` and `gamma^b`
/// (excluding `frozen` core orbitals), forms the spin-averaged spatial 1-RDM
/// `gamma_tot = gamma^a + gamma^b` (`Tr = N_a + N_b`, eigenvalues in `[0, 2]`), and diagonalizes
/// the non-frozen space to produce spin-pure MP2 Unrestricted Natural Orbitals (UNOs).
pub fn open_shell_uno<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    frozen: &[usize],
) -> Result<Mp2Result<R>> {
    if reference.method != SpinRep::Unrestricted {
        return Err(invalid("open_shell_uno requires an unrestricted reference"));
    }
    let ctx = &integrals.context;
    let m = integrals.m();
    let n_a = reference.particles[0];
    let n_b = reference.particles[1];
    let n_fc = frozen.len();
    let occupied = n_a.max(n_b);
    if n_fc >= n_a.min(n_b) && n_a.min(n_b) > 0 {
        return Err(invalid(
            "frozen core cannot exceed doubly occupied orbitals",
        ));
    }
    let n_va = m - n_a;
    let n_vb = m - n_b;
    let n_oa = n_a - n_fc;
    let n_ob = n_b - n_fc;
    if (n_oa == 0 || n_va == 0) && (n_ob == 0 || n_vb == 0) {
        return Err(invalid(
            "RI-MP2-UNO requires correlated occupied and virtual orbitals",
        ));
    }
    let ca_full = DMatrix::from_fn(m, m, |mu, p| reference.coefficients[0][(mu, p)].re);
    let cb_full = DMatrix::from_fn(m, m, |mu, p| reference.coefficients[1][(mu, p)].re);
    let ca_occ = ca_full.columns(n_fc, n_oa).into_owned();
    let ca_virt = ca_full.columns(n_a, n_va).into_owned();
    let cb_occ = cb_full.columns(n_fc, n_ob).into_owned();
    let cb_virt = cb_full.columns(n_b, n_vb).into_owned();
    let b_a = if n_oa > 0 && n_va > 0 {
        ov_three_center(integrals, &ca_occ, &ca_virt)?
    } else {
        DMatrix::zeros(0, 0)
    };
    let b_b = if n_ob > 0 && n_vb > 0 {
        ov_three_center(integrals, &cb_occ, &cb_virt)?
    } else {
        DMatrix::zeros(0, 0)
    };
    let shift = R::constant(integrals.exchange_madelung()?);
    let la = denominator_levels(&reference.energies[0], n_a, shift);
    let lb = denominator_levels(&reference.energies[1], n_b, shift);
    let eps_oa: Vec<R> = la[n_fc..n_a].to_vec();
    let eps_va: Vec<R> = la[n_a..m].to_vec();
    let eps_ob: Vec<R> = lb[n_fc..n_b].to_vec();
    let eps_vb: Vec<R> = lb[n_b..m].to_vec();
    let ba_slices: Vec<DMatrix<R>> = (0..n_oa).map(|i| slice_occ(&b_a, i, n_va)).collect();
    let bb_slices: Vec<DMatrix<R>> = (0..n_ob).map(|i| slice_occ(&b_b, i, n_vb)).collect();
    let (e_aa, dooa_ss, dvva_ss) = same_spin_block(&ba_slices, &eps_oa, &eps_va);
    let (e_bb, doob_ss, dvvb_ss) = same_spin_block(&bb_slices, &eps_ob, &eps_vb);
    let (e_ab, dooa_os, dvva_os, doob_os, dvvb_os) =
        opposite_spin_block(&ba_slices, &bb_slices, &eps_oa, &eps_va, &eps_ob, &eps_vb);
    let e_mp2 = e_aa + e_bb + e_ab;
    // Assemble full unrelaxed spin 1-RDMs in each spin's canonical MO basis (`Tr = N_s`).
    let mut ga = DMatrix::<R>::zeros(m, m);
    for i in 0..n_a {
        ga[(i, i)] = R::ONE;
    }
    for i in 0..n_oa {
        for j in 0..n_oa {
            ga[(n_fc + i, n_fc + j)] += dooa_ss[(i, j)] + dooa_os[(i, j)];
        }
    }
    for a in 0..n_va {
        for b in 0..n_va {
            ga[(n_a + a, n_a + b)] += dvva_ss[(a, b)] + dvva_os[(a, b)];
        }
    }
    let mut gb = DMatrix::<R>::zeros(m, m);
    for i in 0..n_b {
        gb[(i, i)] = R::ONE;
    }
    for i in 0..n_ob {
        for j in 0..n_ob {
            gb[(n_fc + i, n_fc + j)] += doob_ss[(i, j)] + doob_os[(i, j)];
        }
    }
    for a in 0..n_vb {
        for b in 0..n_vb {
            gb[(n_b + a, n_b + b)] += dvvb_ss[(a, b)] + dvvb_os[(a, b)];
        }
    }
    // Transform both spin 1-RDMs into the shared `reference.model_orbitals` orthonormal frame
    // and sum to obtain the spin-averaged spatial 1-RDM `gamma_tot = gamma^a + gamma^b` (`[0, 2]`).
    let c_mod = DMatrix::from_fn(m, m, |mu, p| reference.model_orbitals[(mu, p)].re);
    let wa = real_product(&c_mod.transpose(), &ca_full);
    let wb = real_product(&c_mod.transpose(), &cb_full);
    let gamma_a = real_product(&real_product(&wa, &ga), &wa.transpose());
    let gamma_b = real_product(&real_product(&wb, &gb), &wb.transpose());
    let half = R::constant(0.5);
    let gamma_raw = gamma_a + gamma_b;
    let gamma_tot = (&gamma_raw + gamma_raw.transpose()) * half;
    // Keep frozen core fixed at identity (`n = 2.0`), diagonalize the non-frozen complement
    // descending so MP2-UNOs are ordered `frozen -> doubly occ -> singly occ -> virtual`.
    let free: Vec<usize> = (0..m).filter(|i| !frozen.contains(i)).collect();
    let nf = free.len();
    let sub = DMatrix::from_fn(nf, nf, |i, j| gamma_tot[(free[i], free[j])]);
    let (vals, vecs) = real_eigen(sub)?;
    let mut rot_mat = DMatrix::<R>::zeros(m, m);
    let mut occ_all = vec![R::ZERO; m];
    // Place frozen core in slots `0..n_fc`, then sorted free MP2-UNOs in slots `n_fc..m`.
    // Use `gamma_tot[(idx, idx)]` for pinned frozen orbitals so `sum_p n_p == Tr(gamma_tot) == N_a + N_b`
    // holds to machine precision even when core orbitals exhibit slight spin polarization.
    for (slot, &idx) in frozen.iter().enumerate() {
        rot_mat[(idx, slot)] = R::ONE;
        occ_all[slot] = gamma_tot[(idx, idx)];
    }
    for k in 0..nf {
        let rev = nf - 1 - k;
        let slot = n_fc + k;
        occ_all[slot] = vals[rev];
        for r in 0..nf {
            rot_mat[(free[r], slot)] = vecs[(r, rev)];
        }
    }
    let mut rotation = ctx.allocate::<R>(m * m)?;
    for r in 0..m {
        for c_idx in 0..m {
            rotation.as_mut_slice()[r * m + c_idx] = rot_mat[(r, c_idx)];
        }
    }
    let mut occupied_occ = ctx.allocate::<R>(occupied)?;
    occupied_occ
        .as_mut_slice()
        .copy_from_slice(&occ_all[..occupied]);
    let mut virtual_occ = ctx.allocate::<R>(m - occupied)?;
    virtual_occ
        .as_mut_slice()
        .copy_from_slice(&occ_all[occupied..m]);
    // Diagonal occupied density in the UNO frame (already natural orbitals!).
    let mut occupied_density = ctx.allocate::<R>(occupied * occupied)?;
    for i in 0..occupied {
        occupied_density.as_mut_slice()[i * occupied + i] = occ_all[i];
    }
    Ok(Mp2Result {
        correlation_energy: e_mp2,
        occupied_occupations: occupied_occ,
        virtual_occupations: virtual_occ,
        rotation,
        occupied_density,
    })
}
