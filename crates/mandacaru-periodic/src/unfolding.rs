//! Band unfolding (Effective Band Structure), unfolded spectral function $A(\mathbf{k}, E)$,
//! and coarse-grid spectral interpolation for diagonal and non-diagonal supercells
//! (Popescu & Zunger, *Phys. Rev. B* **85**, 085201 (2012)).

use crate::bloch_mesh::Sampler;
use crate::invalid;
use crate::real::{read_samples, PeriodicReal};
use crate::screening::transitions::components_of;
use mandacaru_math::{fft::Fft3, Real, Result};
use nalgebra::Matrix3;
use num_complex::Complex;
use std::f64::consts::TAU;

/// Broadening lineshape for the spectral function $A(\mathbf{k}, E)$.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BroadeningKind {
    Gaussian,
    Lorentzian,
}

impl BroadeningKind {
    pub fn parse(name: &str) -> Result<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "gaussian" | "gauss" => Ok(Self::Gaussian),
            "lorentzian" | "lorentz" => Ok(Self::Lorentzian),
            _ => Err(invalid(format!(
                "unknown broadening kind {name:?}; expected 'gaussian' or 'lorentzian'"
            ))),
        }
    }
}

/// Mapping from a primitive-cell $\mathbf{k}$-path onto deduplicated supercell $\mathbf{K}$-points.
#[derive(Clone, Debug)]
pub struct FoldedPath {
    /// Integer supercell transformation matrix $\mathbf{M}$ ($\mathbf{A}_{\text{SC}} = \mathbf{M}\mathbf{A}_{\text{PC}}$).
    pub matrix: [[i64; 3]; 3],
    /// Volume / cell multiplicity $|\det(\mathbf{M})|$.
    pub multiplicity: i64,
    /// Unique folded supercell fractional $\mathbf{K}$-points.
    pub unique_k_sc: Vec<[f64; 3]>,
    /// For each primitive path index `i`: `(unique_k_index, G0)` where
    /// $\mathbf{M}\mathbf{k}_{\text{PC},i} = \mathbf{K}_{\text{unique}} + \mathbf{G}_0$.
    pub path_map: Vec<(usize, [i64; 3])>,
}

/// Result of supercell band unfolding onto a primitive-cell $\mathbf{k}$-path.
#[derive(Clone, Debug)]
pub struct UnfoldedBands {
    /// Supercell transformation matrix $\mathbf{M}$.
    pub matrix: [[i64; 3]; 3],
    /// Number of primitive cells in the supercell ($|\det(\mathbf{M})|$).
    pub multiplicity: i64,
    /// Number of spin channels (`1` for unpolarized or spinor, `2` for collinear spin-polarized).
    pub spins: usize,
    /// Number of primitive $\mathbf{k}$-points along the path.
    pub n_k_pc: usize,
    /// Number of unique folded supercell $\mathbf{K}$-points evaluated.
    pub n_unique_k_sc: usize,
    /// Number of supercell bands per $\mathbf{K}$-point and spin channel.
    pub n_bands: usize,
    /// Unique supercell $\mathbf{K}$-points evaluated (`len = n_unique_k_sc`).
    pub unique_k_sc: Vec<[f64; 3]>,
    /// Mapping from primitive path index `0..n_k_pc` to `(unique_k_idx, G0)`.
    pub path_map: Vec<(usize, [i64; 3])>,
    /// Supercell eigenvalues (Hartree), shape `(spins, n_k_pc, n_bands)` flattened row-major.
    pub eigenvalues: Vec<f64>,
    /// Unfolding spectral weights $P_{\mathbf{K}m}(\mathbf{k}) \in [0, 1]$,
    /// shape `(spins, n_k_pc, n_bands)` flattened row-major.
    pub weights: Vec<f64>,
}

/// Unfolded spectral function $A(\mathbf{k}, E)$ on a primitive-cell $\mathbf{k}$-path and energy grid.
#[derive(Clone, Debug)]
pub struct UnfoldedSpectralFunction {
    /// Energy grid $E$ (Hartree).
    pub energies: Vec<f64>,
    /// Spectral function values $A_{s}(\mathbf{k}_i, E_j)$ ($\text{Ha}^{-1}$),
    /// shape `(spins, n_k, n_energies)` flattened row-major.
    pub values: Vec<f64>,
    /// Integrated spectral weight $\int A_s(\mathbf{k}_i, E)\,dE$ at each `(s, k_i)`.
    pub sum_rule: Vec<f64>,
}

/// Infers the integer supercell transformation matrix $\mathbf{M}$ satisfying
/// $\mathbf{a}_{\text{SC},\alpha} = \sum_\beta M_{\alpha\beta}\mathbf{a}_{\text{PC},\beta}$
/// from column-wise lattice matrices `prim_lattice` and `super_lattice` (Bohr or Å).
pub fn infer_supercell_matrix(
    prim_lattice: &Matrix3<f64>,
    super_lattice: &Matrix3<f64>,
    tol: f64,
) -> Result<[[i64; 3]; 3]> {
    let inv_prim = prim_lattice
        .try_inverse()
        .ok_or_else(|| invalid("primitive lattice matrix is singular"))?;
    let m_float = (inv_prim * super_lattice).transpose();
    let mut m = [[0i64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let val = m_float[(i, j)];
            let rounded = val.round();
            if (val - rounded).abs() > tol {
                return Err(invalid(format!(
                    "supercell lattice is not an integer transformation of the primitive lattice \
                     (entry ({i},{j}) = {val:.6}, diff = {:.3e} > tol {tol:.1e})",
                    (val - rounded).abs()
                )));
            }
            m[i][j] = rounded as i64;
        }
    }
    let det = det_i64(&m).abs();
    if det == 0 {
        return Err(invalid("inferred supercell matrix M is singular (det = 0)"));
    }
    Ok(m)
}

/// Folds primitive-cell fractional $\mathbf{k}$-points onto deduplicated supercell $\mathbf{K}$-points
/// using $\mathbf{M}\mathbf{k}_{\text{PC}} = \mathbf{K} + \mathbf{G}_0$.
pub fn fold_kpoints(kpoints_pc_frac: &[[f64; 3]], m_mat: &[[i64; 3]; 3]) -> Result<FoldedPath> {
    if kpoints_pc_frac.is_empty() {
        return Err(invalid("kpoints_pc_frac cannot be empty"));
    }
    let det = det_i64(m_mat).abs();
    if det == 0 {
        return Err(invalid("supercell matrix M must be non-singular"));
    }

    let mut unique_k_sc: Vec<[f64; 3]> = Vec::new();
    let mut path_map = Vec::with_capacity(kpoints_pc_frac.len());

    for &kp in kpoints_pc_frac {
        let k_raw: [f64; 3] = std::array::from_fn(|a| {
            m_mat[a][0] as f64 * kp[0] + m_mat[a][1] as f64 * kp[1] + m_mat[a][2] as f64 * kp[2]
        });
        let mut g0: [i64; 3] = std::array::from_fn(|a| k_raw[a].round() as i64);
        let mut k_sc: [f64; 3] = std::array::from_fn(|a| k_raw[a] - g0[a] as f64);

        let mut matched = None;
        for (idx, &ku) in unique_k_sc.iter().enumerate() {
            let diff: [f64; 3] = std::array::from_fn(|a| k_sc[a] - ku[a]);
            let dg: [i64; 3] = std::array::from_fn(|a| diff[a].round() as i64);
            let max_err = (0..3)
                .map(|a| (diff[a] - dg[a] as f64).abs())
                .fold(0.0f64, f64::max);
            if max_err < 1e-7 {
                // Keep K_unique exact by shifting G0 by dg.
                for a in 0..3 {
                    g0[a] += dg[a];
                }
                matched = Some(idx);
                break;
            }
        }
        let u_idx = match matched {
            Some(idx) => idx,
            None => {
                // Canonicalize -0.5 -> 0.5 for cleaner coordinates.
                for a in 0..3 {
                    if (k_sc[a] + 0.5).abs() < 1e-8 {
                        k_sc[a] += 1.0;
                        g0[a] -= 1;
                    }
                }
                unique_k_sc.push(k_sc);
                unique_k_sc.len() - 1
            }
        };
        path_map.push((u_idx, g0));
    }

    Ok(FoldedPath {
        matrix: *m_mat,
        multiplicity: det,
        unique_k_sc,
        path_map,
    })
}

/// Computes unfolded supercell band energies and spectral weights $P_{\mathbf{K}m}(\mathbf{k})$
/// along `kpoints_pc_frac` for any diagonal or non-diagonal supercell matrix `m_mat`.
///
/// The transforms and the powers are formed in the scalar `R` of the calculation; the bands and
/// weights are reported to the float64 [`UnfoldedBands`] (the outside interface of the spectra).
pub fn unfold_bands<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    kpoints_pc_frac: &[[f64; 3]],
    m_mat: &[[i64; 3]; 3],
) -> Result<UnfoldedBands>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let folded = fold_kpoints(kpoints_pc_frac, m_mat)?;
    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let n_spin = sampler.channels();
    let n_bands = crystal.bands();
    let all_bands: Vec<usize> = (0..n_bands).collect();
    let shape = crystal.grid.index.shape();
    let n_pts = crystal.grid.index.points();
    let mut fft = Fft3::<R>::new(ctx, shape)?;

    let adj = adjugate_i64(m_mat);
    let det = folded.multiplicity;

    // Precompute reciprocal G-vectors in FFT order.
    let g_sc = build_fft_g_vectors(shape);

    // Group path indices by unique K-point so each unique K is Fourier-transformed once.
    let mut queries_at_unique = vec![Vec::new(); folded.unique_k_sc.len()];
    for (path_idx, &(u_idx, g0)) in folded.path_map.iter().enumerate() {
        queries_at_unique[u_idx].push((path_idx, g0));
    }

    let n_unique = folded.unique_k_sc.len();
    let n_k_pc = kpoints_pc_frac.len();
    let mut eigenvalues = vec![0.0f64; n_spin * n_k_pc * n_bands];
    let mut weights = vec![0.0f64; n_spin * n_k_pc * n_bands];

    // Map unique K coordinates to unique index (Sampler::visit_listed visits in listed order).
    let mut k_counter = vec![0usize; n_spin];
    let mut work = vec![Complex::new(R::ZERO, R::ZERO); n_pts];

    sampler.visit_listed(&folded.unique_k_sc, &vec![all_bands; n_spin], |s, frame| {
        let u_idx = k_counter[s];
        k_counter[s] += 1;
        let k_sc = folded.unique_k_sc[u_idx];
        let components = frame.components;
        let e_slice = frame.energies.as_slice();
        let raw = read_samples::<R>(ctx, &frame.samples, 0, components * n_bands * n_pts)?;

        // Build integer membership masks for each distinct G0 queried at this unique K.
        let queries = &queries_at_unique[u_idx];
        let masks: Vec<Vec<usize>> = queries
            .iter()
            .map(|&(_, g0)| {
                g_sc.iter()
                    .enumerate()
                    .filter_map(|(gi, gv)| {
                        let d = [gv[0] - g0[0], gv[1] - g0[1], gv[2] - g0[2]];
                        let mapped_0 = adj[0][0] * d[0] + adj[0][1] * d[1] + adj[0][2] * d[2];
                        let mapped_1 = adj[1][0] * d[0] + adj[1][1] * d[1] + adj[1][2] * d[2];
                        let mapped_2 = adj[2][0] * d[0] + adj[2][1] * d[1] + adj[2][2] * d[2];
                        (mapped_0.rem_euclid(det) == 0
                            && mapped_1.rem_euclid(det) == 0
                            && mapped_2.rem_euclid(det) == 0)
                            .then_some(gi)
                    })
                    .collect()
            })
            .collect();

        for band in 0..n_bands {
            let mut g_power = vec![R::ZERO; n_pts];
            let mut total_power = R::ZERO;
            for c in 0..components {
                let psi = components_of(&raw, n_bands, n_pts, components, band)[c];
                // Strip e^{i K . r} to obtain periodic u_{Km}(r) before 3D FFT.
                strip_bloch_phase(shape, k_sc, psi, &mut work);
                fft.transform(&mut work, false)?;
                for (gi, val) in work.iter().enumerate() {
                    let p = val.norm_sqr();
                    g_power[gi] += p;
                    total_power += p;
                }
            }
            let inv_tot = if total_power > R::constant(1e-30) {
                R::ONE / total_power
            } else {
                R::ZERO
            };
            for (q_i, &(path_idx, _)) in queries.iter().enumerate() {
                let sub_power: R = masks[q_i].iter().map(|&gi| g_power[gi]).sum();
                let offset = (s * n_k_pc + path_idx) * n_bands + band;
                eigenvalues[offset] = e_slice[band].report();
                weights[offset] = (sub_power * inv_tot).report();
            }
        }
        Ok(())
    })?;

    Ok(UnfoldedBands {
        matrix: *m_mat,
        multiplicity: det,
        spins: n_spin,
        n_k_pc,
        n_unique_k_sc: n_unique,
        n_bands,
        unique_k_sc: folded.unique_k_sc,
        path_map: folded.path_map,
        eigenvalues,
        weights,
    })
}

/// Evaluates the unfolded spectral function $A(\mathbf{k}, E)$ on `energies_ha` (Hartree)
/// with broadening `eta_ha > 0` and optional per-state `projection_weights` (e.g., fat-unfolding).
pub fn spectral_function(
    unfolded: &UnfoldedBands,
    energies_ha: &[f64],
    eta_ha: f64,
    broadening: BroadeningKind,
    projection_weights: Option<&[f64]>,
) -> Result<UnfoldedSpectralFunction> {
    if energies_ha.is_empty() || !energies_ha.iter().all(|e| e.is_finite()) {
        return Err(invalid(
            "spectral function energy grid must be non-empty and finite",
        ));
    }
    if !eta_ha.is_finite() || eta_ha <= 0.0 {
        return Err(invalid(
            "spectral function broadening eta must be finite and positive",
        ));
    }
    if let Some(proj) = projection_weights {
        if proj.len() != unfolded.weights.len() {
            return Err(invalid(
                "projection_weights length must match unfolded.weights",
            ));
        }
    }

    let n_spin = unfolded.spins;
    let n_k = unfolded.n_k_pc;
    let n_b = unfolded.n_bands;
    let n_e = energies_ha.len();
    let mut values = vec![0.0f64; n_spin * n_k * n_e];
    let mut sum_rule = vec![0.0f64; n_spin * n_k];

    for s in 0..n_spin {
        for k in 0..n_k {
            let mut sum_w = 0.0;
            for b in 0..n_b {
                let idx = (s * n_k + k) * n_b + b;
                let e_m = unfolded.eigenvalues[idx];
                let w = unfolded.weights[idx] * projection_weights.map_or(1.0, |p| p[idx]);
                sum_w += w;
                if w.abs() < 1e-14 {
                    continue;
                }
                let out_base = (s * n_k + k) * n_e;
                for (ei, &e) in energies_ha.iter().enumerate() {
                    let kernel = match broadening {
                        BroadeningKind::Gaussian => {
                            let x = (e - e_m) / eta_ha;
                            (-0.5 * x * x).exp() / (eta_ha * TAU.sqrt())
                        }
                        BroadeningKind::Lorentzian => {
                            let d = e - e_m;
                            (eta_ha / std::f64::consts::PI) / (d * d + eta_ha * eta_ha)
                        }
                    };
                    values[out_base + ei] += w * kernel;
                }
            }
            sum_rule[s * n_k + k] = sum_w;
        }
    }

    Ok(UnfoldedSpectralFunction {
        energies: energies_ha.to_vec(),
        values,
        sum_rule,
    })
}

/// Interpolates the spectral function $A(\mathbf{k}, E)$ from a coarse set of primitive-cell
/// unfolded samples `(coarse_k_pc, coarse_spectral)` onto an arbitrary dense `target_k_pc` path
/// via periodic minimum-image Gaussian kernel smoothing in primitive reciprocal coordinates.
pub fn interpolate_spectral_function(
    coarse_k_pc: &[[f64; 3]],
    coarse_spectral: &UnfoldedSpectralFunction,
    spins: usize,
    target_k_pc: &[[f64; 3]],
    sigma_k: f64,
) -> Result<UnfoldedSpectralFunction> {
    if coarse_k_pc.is_empty() || target_k_pc.is_empty() {
        return Err(invalid("coarse and target k-point lists must be non-empty"));
    }
    if !sigma_k.is_finite() || sigma_k <= 0.0 {
        return Err(invalid(
            "interpolation k-space width sigma_k must be finite and positive",
        ));
    }
    let n_coarse = coarse_k_pc.len();
    let n_e = coarse_spectral.energies.len();
    if coarse_spectral.values.len() != spins * n_coarse * n_e {
        return Err(invalid(
            "coarse_spectral shape does not match spins * n_coarse * n_energies",
        ));
    }

    let n_target = target_k_pc.len();
    let mut values = vec![0.0f64; spins * n_target * n_e];
    let mut sum_rule = vec![0.0f64; spins * n_target];
    let inv_2s2 = 0.5 / (sigma_k * sigma_k);

    for (ti, &kt) in target_k_pc.iter().enumerate() {
        let mut weights = vec![0.0f64; n_coarse];
        let mut w_sum = 0.0f64;
        for (ci, &kc) in coarse_k_pc.iter().enumerate() {
            let mut d2 = 0.0f64;
            for a in 0..3 {
                let mut d = kt[a] - kc[a];
                d -= d.round();
                d2 += d * d;
            }
            let w = (-d2 * inv_2s2).exp();
            weights[ci] = w;
            w_sum += w;
        }
        if w_sum <= 1e-30 {
            return Err(invalid(
                "all interpolation kernel weights vanished; increase sigma_k",
            ));
        }
        let inv_w = 1.0 / w_sum;
        for s in 0..spins {
            let out_base = (s * n_target + ti) * n_e;
            let mut sr = 0.0;
            for (ci, &w) in weights.iter().enumerate() {
                let wn = w * inv_w;
                let in_base = (s * n_coarse + ci) * n_e;
                for ei in 0..n_e {
                    values[out_base + ei] += wn * coarse_spectral.values[in_base + ei];
                }
                sr += wn * coarse_spectral.sum_rule[s * n_coarse + ci];
            }
            sum_rule[s * n_target + ti] = sr;
        }
    }

    Ok(UnfoldedSpectralFunction {
        energies: coarse_spectral.energies.clone(),
        values,
        sum_rule,
    })
}

fn det_i64(m: &[[i64; 3]; 3]) -> i64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn adjugate_i64(m: &[[i64; 3]; 3]) -> [[i64; 3]; 3] {
    [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]),
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            -(m[1][0] * m[2][2] - m[1][2] * m[2][0]),
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]),
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]),
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ]
}

fn build_fft_g_vectors(shape: [usize; 3]) -> Vec<[i64; 3]> {
    let [n0, n1, n2] = shape;
    let wrap = |i: usize, n: usize| -> i64 {
        if i <= n / 2 {
            i as i64
        } else {
            i as i64 - n as i64
        }
    };
    let mut out = Vec::with_capacity(n0 * n1 * n2);
    for i0 in 0..n0 {
        let g0 = wrap(i0, n0);
        for i1 in 0..n1 {
            let g1 = wrap(i1, n1);
            for i2 in 0..n2 {
                let g2 = wrap(i2, n2);
                out.push([g0, g1, g2]);
            }
        }
    }
    out
}

fn strip_bloch_phase<R: Real>(
    shape: [usize; 3],
    k_sc: [f64; 3],
    psi: &[Complex<R>],
    out: &mut [Complex<R>],
) {
    let [n0, n1, n2] = shape;
    let inv0 = 1.0 / n0 as f64;
    let inv1 = 1.0 / n1 as f64;
    let inv2 = 1.0 / n2 as f64;
    let mut idx = 0usize;
    for i0 in 0..n0 {
        let f0 = i0 as f64 * inv0 * k_sc[0];
        for i1 in 0..n1 {
            let f01 = f0 + i1 as f64 * inv1 * k_sc[1];
            for i2 in 0..n2 {
                let phase = -TAU * (f01 + i2 as f64 * inv2 * k_sc[2]);
                let angle = R::constant(phase);
                let rot = Complex::new(angle.cos(), angle.sin());
                out[idx] = psi[idx] * rot;
                idx += 1;
            }
        }
    }
}
