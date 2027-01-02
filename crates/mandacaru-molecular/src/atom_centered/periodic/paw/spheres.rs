//! Rigid atom-centered sphere quadratures for periodic PAW-NAO:
//! - Real-harmonic projector overlaps `P_a(k) = <chi_k | p_a>` and their exact position/strain
//!   derivatives (`dP/dR`, `dP/d eps`).
//! - Short-range local potential matrices `V_sr(k) = sum_a <chi_k | v_sr^a | chi_k>` and their
//!   exact position/strain derivatives (`dE_sr/dR`, `dE_sr/d eps`).
//!
//! Uses a fixed Cartesian Lebedev angular rule (degree 29, 302 points, exact for spherical
//! harmonics up to L=29) crossed with panel-split Gauss-Legendre radial rules at every potential
//! corner. Because the angular frame is fixed in Cartesian space and translates rigidly with each
//! atom, analytic position and strain derivatives match finite differences to machine precision
//! even under arbitrary shear strains. Points are grouped into radial-band x octant blocks with
//! tight AABBs so distant lattice images are culled in O(1) per block.

use super::electrostatics::PAW_SIGMA;
use crate::atom_centered::periodic::lattice::{Cell, KPoint, Translation};
use mandacaru_basis::{
    shell::{group_by_atom, AtomShells},
    Basis, RadialMemo,
};
use mandacaru_math::{gemm::complex_product, Context, Result};
use mandacaru_paw::{
    atom_terms::AtomTerms,
    data::Species,
    lebedev::sphere_rule,
    local_split::{long_range_potential_in, radial_rule_panels},
    pair_tables::harmonic,
};
use mandacaru_periodic::setup::ions::LocalPotential;
use nalgebra::DMatrix;
use num_complex::Complex64;
use rayon::prelude::*;
use std::f64::consts::PI;

const PROJ_RADIAL_POINTS: usize = 40;
const SR_RADIAL_POINTS: usize = 36;
const SPHERE_LEBEDEV_DEGREE: usize = 29;
const SHELLS_PER_BAND: usize = 4;

struct SphereBlock {
    pts: Vec<[f64; 3]>,
    weights: Vec<f64>,
    radii: Vec<f64>,
    bmin: [f64; 3],
    bmax: [f64; 3],
}

struct LebedevSphere {
    radius: f64,
    blocks: Vec<SphereBlock>,
}

impl LebedevSphere {
    fn build(center: [f64; 3], radius: f64, edges: &[f64], n_rad: usize) -> Result<Self> {
        let (radii, r_weights) = radial_rule_panels(radius, edges, n_rad)?;
        let (dirs, a_weights) = sphere_rule(SPHERE_LEBEDEV_DEGREE)
            .ok_or_else(|| crate::invalid("PAW-NAO sphere Lebedev rule degree 29 unavailable"))?;
        // Partition angular directions into 8 octants for tight spatial bounding boxes.
        let mut octants: [Vec<usize>; 8] = Default::default();
        for (j, d) in dirs.iter().enumerate() {
            let oct = usize::from(d[0] >= 0.0)
                | (usize::from(d[1] >= 0.0) << 1)
                | (usize::from(d[2] >= 0.0) << 2);
            octants[oct].push(j);
        }
        let n_shells = radii.len();
        let mut blocks = Vec::with_capacity(n_shells.div_ceil(SHELLS_PER_BAND) * 8);
        for band_start in (0..n_shells).step_by(SHELLS_PER_BAND) {
            let band_end = (band_start + SHELLS_PER_BAND).min(n_shells);
            for oct in &octants {
                if oct.is_empty() {
                    continue;
                }
                let cap = (band_end - band_start) * oct.len();
                let mut pts = Vec::with_capacity(cap);
                let mut weights = Vec::with_capacity(cap);
                let mut rads = Vec::with_capacity(cap);
                let mut bmin = [f64::INFINITY; 3];
                let mut bmax = [f64::NEG_INFINITY; 3];
                for ir in band_start..band_end {
                    let r = radii[ir];
                    // `radial_rule_panels` already includes the spherical Jacobian `r^2`.
                    let rw = r_weights[ir];
                    for &ia in oct {
                        let d = dirs[ia];
                        let p = [
                            center[0] + r * d[0],
                            center[1] + r * d[1],
                            center[2] + r * d[2],
                        ];
                        for k in 0..3 {
                            if p[k] < bmin[k] {
                                bmin[k] = p[k];
                            }
                            if p[k] > bmax[k] {
                                bmax[k] = p[k];
                            }
                        }
                        pts.push(p);
                        weights.push(rw * a_weights[ia]);
                        rads.push(r);
                    }
                }
                blocks.push(SphereBlock {
                    pts,
                    weights,
                    radii: rads,
                    bmin,
                    bmax,
                });
            }
        }
        Ok(Self { radius, blocks })
    }
}

#[inline]
fn aabb_dist2(center: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let v = if center[k] < bmin[k] {
            bmin[k] - center[k]
        } else if center[k] > bmax[k] {
            center[k] - bmax[k]
        } else {
            0.0
        };
        d2 += v * v;
    }
    d2
}

/// Compute `P_a(k) = <chi_k | p_a>` (`m x p_a` complex matrix) for all k-points and all atoms.
/// Returns `projections[k][atom]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_projections(
    _ctx: &Context,
    basis: &Basis,
    cell: &Cell,
    centers: &[[f64; 3]],
    kpoints: &[KPoint],
    species: &[Species],
    atoms_species: &[usize],
    terms: &[AtomTerms<f64>],
) -> Result<Vec<Vec<DMatrix<Complex64>>>> {
    let atoms = centers.len();
    let m = basis.orbitals.len();
    let nk = kpoints.len();
    let shells: Vec<AtomShells> = group_by_atom(&basis.orbitals, atoms, centers);

    let mut atom_orbs: Vec<Vec<usize>> = vec![vec![]; atoms];
    let mut orb_slot = vec![usize::MAX; m];
    for (o, orb) in basis.orbitals.iter().enumerate() {
        orb_slot[o] = atom_orbs[orb.atom].len();
        atom_orbs[orb.atom].push(o);
    }

    let mut per_atom: Vec<Vec<DMatrix<Complex64>>> = Vec::with_capacity(atoms);
    for (atom, &sp_idx) in atoms_species.iter().enumerate() {
        let sp = &species[sp_idx];
        let at_terms = &terms[sp_idx];
        let np = at_terms.projectors.len();
        let mut mats: Vec<DMatrix<Complex64>> = (0..nk)
            .map(|_| DMatrix::<Complex64>::zeros(m, np))
            .collect();
        if np == 0 {
            per_atom.push(mats);
            continue;
        }
        let center = centers[atom];
        let r_max = sp
            .channels
            .iter()
            .map(|ch| ch.radius.max(sp.local_radius))
            .fold(0.0_f64, f64::max);
        let sphere = LebedevSphere::build(center, r_max, &[], PROJ_RADIAL_POINTS)?;

        // Precompute weighted real-harmonic projector values per block.
        let p_blocks: Vec<Vec<f64>> = sphere
            .blocks
            .par_iter()
            .map(|blk| {
                let mut vals = vec![0.0_f64; blk.pts.len() * np];
                for (q, &p) in blk.pts.iter().enumerate() {
                    let off = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                    let r = blk.radii[q];
                    let w = blk.weights[q];
                    let row = &mut vals[q * np..(q + 1) * np];
                    for ip in 0..np {
                        let pr = &at_terms.projectors[ip];
                        let ch = &sp.channels[pr.channel];
                        let rad = &ch.projectors[pr.radial];
                        row[ip] = rad.value_slope_in(r).0 * harmonic(pr.l, pr.m, off) * w;
                    }
                }
                vals
            })
            .collect();

        let mut images: Vec<(usize, Translation)> = Vec::new();
        for (b, sh) in shells.iter().enumerate() {
            if atom_orbs[b].is_empty() {
                continue;
            }
            let max_d = sh.max_radius + r_max;
            let d0 = std::array::from_fn(|k| center[k] - sh.center[k]);
            for t in cell.translations_around(d0, max_d) {
                images.push((b, t));
            }
        }

        let parts: Vec<(usize, [i32; 3], Vec<f64>)> = images
            .par_iter()
            .map(|&(b, t)| {
                let sh = &shells[b];
                let max_r2 = sh.max_radius * sh.max_radius;
                let img_center = [
                    sh.center[0] + t.vector[0],
                    sh.center[1] + t.vector[1],
                    sh.center[2] + t.vector[2],
                ];
                let nb = atom_orbs[b].len();
                let mut acc = vec![0.0_f64; nb * np];
                let mut memo = RadialMemo::<f64>::default();
                for (blk, p_val) in sphere.blocks.iter().zip(&p_blocks) {
                    if aabb_dist2(img_center, blk.bmin, blk.bmax) > max_r2 {
                        continue;
                    }
                    for (q, &pt) in blk.pts.iter().enumerate() {
                        let y = [
                            pt[0] - t.vector[0],
                            pt[1] - t.vector[1],
                            pt[2] - t.vector[2],
                        ];
                        let d2 = (y[0] - sh.center[0]).powi(2)
                            + (y[1] - sh.center[1]).powi(2)
                            + (y[2] - sh.center[2]).powi(2);
                        if d2 > max_r2 {
                            continue;
                        }
                        let prow = &p_val[q * np..(q + 1) * np];
                        sh.evaluate_into(&basis.orbitals, y, d2, false, &mut memo, |o, val| {
                            let slot = orb_slot[o];
                            let dst = &mut acc[slot * np..(slot + 1) * np];
                            let v = val[0];
                            for ip in 0..np {
                                dst[ip] += v * prow[ip];
                            }
                        });
                    }
                }
                (b, t.n, acc)
            })
            .collect();

        for (b, tn, acc) in parts {
            for (k, kp) in kpoints.iter().enumerate() {
                let angle = -2.0
                    * PI
                    * (kp.fraction[0] * tn[0] as f64
                        + kp.fraction[1] * tn[1] as f64
                        + kp.fraction[2] * tn[2] as f64);
                let ph = Complex64::new(angle.cos(), angle.sin());
                for (slot, &mu) in atom_orbs[b].iter().enumerate() {
                    let row = &acc[slot * np..(slot + 1) * np];
                    for ip in 0..np {
                        mats[k][(mu, ip)] += ph * row[ip];
                    }
                }
            }
        }
        per_atom.push(mats);
    }

    Ok((0..nk)
        .map(|k| (0..atoms).map(|a| per_atom[a][k].clone()).collect())
        .collect())
}

/// Compute `V_sr(k) = sum_a <chi_k | v_sr^a | chi_k>` (`m x m` Hermitian matrix per k-point).
pub(crate) fn build_v_sr(
    _ctx: &Context,
    basis: &Basis,
    cell: &Cell,
    centers: &[[f64; 3]],
    kpoints: &[KPoint],
    potentials: &[LocalPotential],
) -> Result<Vec<DMatrix<Complex64>>> {
    let atoms = centers.len();
    let m = basis.orbitals.len();
    let nk = kpoints.len();
    let shells: Vec<AtomShells> = group_by_atom(&basis.orbitals, atoms, centers);
    let sigma = PAW_SIGMA;

    let mut v_sr: Vec<DMatrix<Complex64>> =
        (0..nk).map(|_| DMatrix::<Complex64>::zeros(m, m)).collect();

    for (atom, pot) in potentials.iter().enumerate() {
        let center = centers[atom];
        let reach = pot.reach(sigma)?;
        let edges = pot.panel_edges();
        let sphere = LebedevSphere::build(center, reach, &edges, SR_RADIAL_POINTS)?;

        let r_max = sphere.radius;
        let mut active_atoms: Vec<(usize, Vec<([f64; 3], Translation, Vec<Complex64>)>)> =
            Vec::new();
        let mut active_orbs: Vec<usize> = Vec::new();
        let mut orb_slot: Vec<usize> = vec![usize::MAX; m];
        for (b, sh) in shells.iter().enumerate() {
            let max_d = sh.max_radius + r_max;
            let d0 = std::array::from_fn(|k| center[k] - sh.center[k]);
            let ts = cell.translations_around(d0, max_d);
            if ts.is_empty() {
                continue;
            }
            let mut has_orb = false;
            for (o, orb) in basis.orbitals.iter().enumerate() {
                if orb.atom == b {
                    orb_slot[o] = active_orbs.len();
                    active_orbs.push(o);
                    has_orb = true;
                }
            }
            if !has_orb {
                continue;
            }
            let phased: Vec<([f64; 3], Translation, Vec<Complex64>)> = ts
                .into_iter()
                .map(|t| {
                    let img_c = [
                        sh.center[0] + t.vector[0],
                        sh.center[1] + t.vector[1],
                        sh.center[2] + t.vector[2],
                    ];
                    let phases = kpoints
                        .iter()
                        .map(|kp| {
                            let angle = 2.0
                                * PI
                                * (kp.fraction[0] * t.n[0] as f64
                                    + kp.fraction[1] * t.n[1] as f64
                                    + kp.fraction[2] * t.n[2] as f64);
                            Complex64::new(angle.cos(), angle.sin())
                        })
                        .collect();
                    (img_c, t, phases)
                })
                .collect();
            active_atoms.push((b, phased));
        }
        let na = active_orbs.len();
        if na == 0 {
            continue;
        }

        let parts: Vec<Result<Vec<DMatrix<Complex64>>>> = sphere
            .blocks
            .par_iter()
            .map(|blk| {
                let count = blk.pts.len();
                let long = long_range_potential_in::<f64>(pot.charge, sigma, &blk.radii);
                let wv: Vec<f64> = (0..count)
                    .map(|q| blk.weights[q] * (pot.value(blk.radii[q]) - long[q]))
                    .collect();
                let mut memo = RadialMemo::<f64>::default();
                let mut chi: Vec<DMatrix<Complex64>> = (0..nk)
                    .map(|_| DMatrix::<Complex64>::zeros(count, na))
                    .collect();
                for &(b, ref ts) in &active_atoms {
                    let sh = &shells[b];
                    let max_r2 = sh.max_radius * sh.max_radius;
                    for &(img_c, t, ref phases) in ts {
                        if aabb_dist2(img_c, blk.bmin, blk.bmax) > max_r2 {
                            continue;
                        }
                        for (q, &pt) in blk.pts.iter().enumerate() {
                            let y = [
                                pt[0] - t.vector[0],
                                pt[1] - t.vector[1],
                                pt[2] - t.vector[2],
                            ];
                            let d2 = (y[0] - sh.center[0]).powi(2)
                                + (y[1] - sh.center[1]).powi(2)
                                + (y[2] - sh.center[2]).powi(2);
                            if d2 > max_r2 {
                                continue;
                            }
                            sh.evaluate_into(&basis.orbitals, y, d2, false, &mut memo, |o, val| {
                                let ia = orb_slot[o];
                                let v = val[0];
                                for k in 0..nk {
                                    chi[k][(q, ia)] += phases[k] * v;
                                }
                            });
                        }
                    }
                }
                (0..nk)
                    .map(|k| {
                        let mut weighted = chi[k].clone();
                        for ia in 0..na {
                            for q in 0..count {
                                weighted[(q, ia)] *= wv[q];
                            }
                        }
                        complex_product(chi[k].as_view(), true, weighted.as_view())
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect();

        for part in parts {
            let mats = part?;
            for k in 0..nk {
                let block = &mats[k];
                for ia in 0..na {
                    let mu = active_orbs[ia];
                    for ib in 0..na {
                        let nu = active_orbs[ib];
                        v_sr[k][(mu, nu)] += block[(ia, ib)];
                    }
                }
            }
        }
    }

    for mat in &mut v_sr {
        for i in 0..m {
            mat[(i, i)] = Complex64::new(mat[(i, i)].re, 0.0);
            for j in (i + 1)..m {
                let avg = (mat[(i, j)] + mat[(j, i)].conj()) * 0.5;
                mat[(i, j)] = avg;
                mat[(j, i)] = avg.conj();
            }
        }
    }
    Ok(v_sr)
}

/// Exact analytic forces (`dE/dR`) and strain derivative (`dE/d eps`) of the projector terms
/// `sum_{s, k} w_k [Tr(M_{s,k} P_a(k) O^a_s P_a(k)^H) - Tr(W_{s,k} P_a(k) q^a P_a(k)^H)]`,
/// contracted via `k_mats[k][atom] = w_k * sum_s (M_{s,k} P_a(k) O^a_s - W_{s,k} P_a(k) q^a)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn projector_derivatives(
    _ctx: &Context,
    basis: &Basis,
    cell: &Cell,
    centers: &[[f64; 3]],
    kpoints: &[KPoint],
    species: &[Species],
    atoms_species: &[usize],
    terms: &[AtomTerms<f64>],
    k_mats: &[Vec<DMatrix<Complex64>>],
    stress: bool,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3])> {
    let atoms = centers.len();
    let m = basis.orbitals.len();
    let nk = kpoints.len();
    let shells: Vec<AtomShells> = group_by_atom(&basis.orbitals, atoms, centers);

    let mut atom_orbs: Vec<Vec<usize>> = vec![vec![]; atoms];
    let mut orb_slot = vec![usize::MAX; m];
    for (o, orb) in basis.orbitals.iter().enumerate() {
        orb_slot[o] = atom_orbs[orb.atom].len();
        atom_orbs[orb.atom].push(o);
    }

    let mut dedr = vec![[0.0_f64; 3]; atoms];
    let mut vir = [[0.0_f64; 3]; 3];

    for (atom, &sp_idx) in atoms_species.iter().enumerate() {
        let sp = &species[sp_idx];
        let at_terms = &terms[sp_idx];
        let np = at_terms.projectors.len();
        if np == 0 {
            continue;
        }
        let center = centers[atom];
        let r_max = sp
            .channels
            .iter()
            .map(|ch| ch.radius.max(sp.local_radius))
            .fold(0.0_f64, f64::max);
        let sphere = LebedevSphere::build(center, r_max, &[], PROJ_RADIAL_POINTS)?;

        let p_blocks: Vec<Vec<f64>> = sphere
            .blocks
            .par_iter()
            .map(|blk| {
                let mut vals = vec![0.0_f64; blk.pts.len() * np];
                for (q, &p) in blk.pts.iter().enumerate() {
                    let off = [p[0] - center[0], p[1] - center[1], p[2] - center[2]];
                    let r = blk.radii[q];
                    let w = blk.weights[q];
                    let row = &mut vals[q * np..(q + 1) * np];
                    for ip in 0..np {
                        let pr = &at_terms.projectors[ip];
                        let ch = &sp.channels[pr.channel];
                        let rad = &ch.projectors[pr.radial];
                        row[ip] = rad.value_slope_in(r).0 * harmonic(pr.l, pr.m, off) * w;
                    }
                }
                vals
            })
            .collect();

        let mut images: Vec<(usize, Translation)> = Vec::new();
        for (b, sh) in shells.iter().enumerate() {
            if atom_orbs[b].is_empty() {
                continue;
            }
            let max_d = sh.max_radius + r_max;
            let d0 = std::array::from_fn(|k| center[k] - sh.center[k]);
            for t in cell.translations_around(d0, max_d) {
                images.push((b, t));
            }
        }

        let parts: Vec<(Vec<[f64; 3]>, [[f64; 3]; 3])> = images
            .par_iter()
            .map(|&(b, t)| {
                let sh = &shells[b];
                let max_r2 = sh.max_radius * sh.max_radius;
                let img_center = [
                    sh.center[0] + t.vector[0],
                    sh.center[1] + t.vector[1],
                    sh.center[2] + t.vector[2],
                ];
                let mut memo = RadialMemo::<f64>::default();
                let mut d_loc = vec![[0.0_f64; 3]; atoms];
                let mut v_loc = [[0.0_f64; 3]; 3];
                let delta = [
                    centers[b][0] + t.vector[0] - center[0],
                    centers[b][1] + t.vector[1] - center[1],
                    centers[b][2] + t.vector[2] - center[2],
                ];
                let phases: Vec<Complex64> = kpoints
                    .iter()
                    .map(|kp| {
                        let angle = 2.0
                            * PI
                            * (kp.fraction[0] * t.n[0] as f64
                                + kp.fraction[1] * t.n[1] as f64
                                + kp.fraction[2] * t.n[2] as f64);
                        Complex64::new(angle.cos(), angle.sin())
                    })
                    .collect();

                let nb = atom_orbs[b].len();
                let mut coeff = vec![0.0_f64; nb * np];
                for (slot, &o) in atom_orbs[b].iter().enumerate() {
                    for ip in 0..np {
                        let mut c_sum = 0.0;
                        for k in 0..nk {
                            c_sum += (phases[k] * k_mats[k][atom][(o, ip)]).re;
                        }
                        coeff[slot * np + ip] = 2.0 * c_sum;
                    }
                }

                let mut g_sum = [0.0_f64; 3];
                for (blk, p_val) in sphere.blocks.iter().zip(&p_blocks) {
                    if aabb_dist2(img_center, blk.bmin, blk.bmax) > max_r2 {
                        continue;
                    }
                    for (q, &pt) in blk.pts.iter().enumerate() {
                        let y = [
                            pt[0] - t.vector[0],
                            pt[1] - t.vector[1],
                            pt[2] - t.vector[2],
                        ];
                        let d2 = (y[0] - sh.center[0]).powi(2)
                            + (y[1] - sh.center[1]).powi(2)
                            + (y[2] - sh.center[2]).powi(2);
                        if d2 > max_r2 {
                            continue;
                        }
                        let prow = &p_val[q * np..(q + 1) * np];
                        sh.evaluate_into(&basis.orbitals, y, d2, true, &mut memo, |o, val| {
                            let slot = orb_slot[o];
                            let crow = &coeff[slot * np..(slot + 1) * np];
                            let mut pq = 0.0;
                            for ip in 0..np {
                                pq += crow[ip] * prow[ip];
                            }
                            g_sum[0] += val[1] * pq;
                            g_sum[1] += val[2] * pq;
                            g_sum[2] += val[3] * pq;
                        });
                    }
                }
                for i in 0..3 {
                    d_loc[b][i] -= g_sum[i];
                    d_loc[atom][i] += g_sum[i];
                    if stress {
                        for j in 0..3 {
                            v_loc[i][j] -= g_sum[i] * delta[j];
                        }
                    }
                }
                (d_loc, v_loc)
            })
            .collect();

        for (d_loc, v_loc) in parts {
            for a in 0..atoms {
                for i in 0..3 {
                    dedr[a][i] += d_loc[a][i];
                }
            }
            if stress {
                for i in 0..3 {
                    for j in 0..3 {
                        vir[i][j] += v_loc[i][j];
                    }
                }
            }
        }
    }
    Ok((dedr, vir))
}

/// Exact analytic forces (`dE_sr/dR`) and strain derivative (`dE_sr/d eps`) of the short-range
/// local potential `sum_k w_k Tr(M_k V_sr(k))` (where `density_k[k] = w_k * sum_s M_{s,k}`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn v_sr_derivatives(
    _ctx: &Context,
    basis: &Basis,
    cell: &Cell,
    centers: &[[f64; 3]],
    kpoints: &[KPoint],
    potentials: &[LocalPotential],
    density_k: &[DMatrix<Complex64>],
    stress: bool,
) -> Result<(Vec<[f64; 3]>, [[f64; 3]; 3])> {
    let atoms = centers.len();
    let m = basis.orbitals.len();
    let nk = kpoints.len();
    let shells: Vec<AtomShells> = group_by_atom(&basis.orbitals, atoms, centers);
    let sigma = PAW_SIGMA;

    let mut dedr = vec![[0.0_f64; 3]; atoms];
    let mut vir = [[0.0_f64; 3]; 3];

    for (atom, pot) in potentials.iter().enumerate() {
        let center = centers[atom];
        let reach = pot.reach(sigma)?;
        let edges = pot.panel_edges();
        let sphere = LebedevSphere::build(center, reach, &edges, SR_RADIAL_POINTS)?;

        let r_max = sphere.radius;
        let mut active_atoms: Vec<(usize, Vec<([f64; 3], Translation, Vec<Complex64>)>)> =
            Vec::new();
        let mut active_orbs: Vec<usize> = Vec::new();
        let mut orb_slot: Vec<usize> = vec![usize::MAX; m];
        for (b, sh) in shells.iter().enumerate() {
            let max_d = sh.max_radius + r_max;
            let d0 = std::array::from_fn(|k| center[k] - sh.center[k]);
            let ts = cell.translations_around(d0, max_d);
            if ts.is_empty() {
                continue;
            }
            let mut has_orb = false;
            for (o, orb) in basis.orbitals.iter().enumerate() {
                if orb.atom == b {
                    orb_slot[o] = active_orbs.len();
                    active_orbs.push(o);
                    has_orb = true;
                }
            }
            if !has_orb {
                continue;
            }
            let phased: Vec<([f64; 3], Translation, Vec<Complex64>)> = ts
                .into_iter()
                .map(|t| {
                    let img_c = [
                        sh.center[0] + t.vector[0],
                        sh.center[1] + t.vector[1],
                        sh.center[2] + t.vector[2],
                    ];
                    let phases = kpoints
                        .iter()
                        .map(|kp| {
                            let angle = 2.0
                                * PI
                                * (kp.fraction[0] * t.n[0] as f64
                                    + kp.fraction[1] * t.n[1] as f64
                                    + kp.fraction[2] * t.n[2] as f64);
                            Complex64::new(angle.cos(), angle.sin())
                        })
                        .collect();
                    (img_c, t, phases)
                })
                .collect();
            active_atoms.push((b, phased));
        }
        let na = active_orbs.len();
        if na == 0 {
            continue;
        }
        let d_sub: Vec<DMatrix<Complex64>> = (0..nk)
            .map(|k| {
                DMatrix::from_fn(na, na, |ia, ib| {
                    density_k[k][(active_orbs[ia], active_orbs[ib])]
                })
            })
            .collect();

        let parts: Vec<Result<(Vec<[f64; 3]>, [[f64; 3]; 3])>> = sphere
            .blocks
            .par_iter()
            .map(|blk| {
                let count = blk.pts.len();
                let long = long_range_potential_in::<f64>(pot.charge, sigma, &blk.radii);
                let wv: Vec<f64> = (0..count)
                    .map(|q| blk.weights[q] * (pot.value(blk.radii[q]) - long[q]))
                    .collect();
                let mut memo = RadialMemo::<f64>::default();
                let mut d_loc = vec![[0.0_f64; 3]; atoms];
                let mut v_loc = [[0.0_f64; 3]; 3];

                let mut chi: Vec<DMatrix<Complex64>> = (0..nk)
                    .map(|_| DMatrix::<Complex64>::zeros(count, na))
                    .collect();
                for &(b, ref ts) in &active_atoms {
                    let sh = &shells[b];
                    let max_r2 = sh.max_radius * sh.max_radius;
                    for &(img_c, t, ref phases) in ts {
                        if aabb_dist2(img_c, blk.bmin, blk.bmax) > max_r2 {
                            continue;
                        }
                        for (q, &pt) in blk.pts.iter().enumerate() {
                            let y = [
                                pt[0] - t.vector[0],
                                pt[1] - t.vector[1],
                                pt[2] - t.vector[2],
                            ];
                            let d2 = (y[0] - sh.center[0]).powi(2)
                                + (y[1] - sh.center[1]).powi(2)
                                + (y[2] - sh.center[2]).powi(2);
                            if d2 > max_r2 {
                                continue;
                            }
                            sh.evaluate_into(&basis.orbitals, y, d2, false, &mut memo, |o, val| {
                                let ia = orb_slot[o];
                                let v = val[0];
                                for k in 0..nk {
                                    chi[k][(q, ia)] += phases[k] * v;
                                }
                            });
                        }
                    }
                }
                let m_chi: Vec<DMatrix<Complex64>> = (0..nk)
                    .map(|k| {
                        let mut prod =
                            complex_product(chi[k].as_view(), false, d_sub[k].as_view())?;
                        for ia in 0..na {
                            for q in 0..count {
                                prod[(q, ia)] *= 2.0 * wv[q];
                            }
                        }
                        Ok(prod)
                    })
                    .collect::<Result<Vec<_>>>()?;

                for &(b, ref ts) in &active_atoms {
                    let sh = &shells[b];
                    let max_r2 = sh.max_radius * sh.max_radius;
                    for &(img_c, t, ref phases) in ts {
                        if aabb_dist2(img_c, blk.bmin, blk.bmax) > max_r2 {
                            continue;
                        }
                        let delta = [
                            centers[b][0] + t.vector[0] - center[0],
                            centers[b][1] + t.vector[1] - center[1],
                            centers[b][2] + t.vector[2] - center[2],
                        ];
                        let mut g_sum = [0.0_f64; 3];
                        for (q, &pt) in blk.pts.iter().enumerate() {
                            let y = [
                                pt[0] - t.vector[0],
                                pt[1] - t.vector[1],
                                pt[2] - t.vector[2],
                            ];
                            let d2 = (y[0] - sh.center[0]).powi(2)
                                + (y[1] - sh.center[1]).powi(2)
                                + (y[2] - sh.center[2]).powi(2);
                            if d2 > max_r2 {
                                continue;
                            }
                            sh.evaluate_into(&basis.orbitals, y, d2, true, &mut memo, |o, val| {
                                let ia = orb_slot[o];
                                let mut w_re = 0.0;
                                for k in 0..nk {
                                    w_re += (phases[k].conj() * m_chi[k][(q, ia)]).re;
                                }
                                g_sum[0] += val[1] * w_re;
                                g_sum[1] += val[2] * w_re;
                                g_sum[2] += val[3] * w_re;
                            });
                        }
                        for i in 0..3 {
                            d_loc[b][i] -= g_sum[i];
                            d_loc[atom][i] += g_sum[i];
                            if stress {
                                for j in 0..3 {
                                    v_loc[i][j] -= g_sum[i] * delta[j];
                                }
                            }
                        }
                    }
                }
                Ok((d_loc, v_loc))
            })
            .collect();

        for part in parts {
            let (d_loc, v_loc) = part?;
            for a in 0..atoms {
                for i in 0..3 {
                    dedr[a][i] += d_loc[a][i];
                }
            }
            if stress {
                for i in 0..3 {
                    for j in 0..3 {
                        vir[i][j] += v_loc[i][j];
                    }
                }
            }
        }
    }
    Ok((dedr, vir))
}
