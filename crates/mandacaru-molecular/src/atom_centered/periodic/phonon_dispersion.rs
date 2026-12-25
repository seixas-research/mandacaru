//! Finite-$\mathbf{q}$ supercell phonon dispersion and real-space atomic-orbital
//! electron–phonon coupling (AO-EPC) for all-electron `NAO-AE` crystals.
//!
//! Performs a **single pass** of central-difference atomic displacements ($\pm h$) on an
//! $N_1 \times N_2 \times N_3$ supercell (displacing only origin-cell atoms $\kappa \in 0..N_{\text{prim}}$,
//! warm-started from the equilibrium supercell Fock matrix) to simultaneously obtain:
//! 1. Real-space interatomic force constants $\Phi_{\kappa'\beta,\kappa\alpha}(\mathbf{R})$
//!    with Acoustic Sum Rule (ASR) and reciprocal symmetry, Fourier-interpolated onto arbitrary
//!    $\mathbf{q}$ using Wigner–Seitz (WS) minimum-image weights (preserving exact $D_{6h}$ symmetry
//!    at $K$ and $M$ in graphene!).
//! 2. Real-space AO Fock derivatives $\delta F^{\kappa\alpha}_{(\mathbf{R}_1\mu),(\mathbf{R}_2\nu)}
//!    = [F^{\text{SC}}(+h) - F^{\text{SC}}(-h)] / (2h)$ from the **same** displaced SCFs (zero extra
//!    SCF cost!).
use super::driver::{solve_filed, supercell_with, Held, Problem};
use super::solid::StateBlocks;
use crate::real::MolecularReal;
use crate::spectroscopy::atomic_mass_amu;

/// Hartree to cm^-1 conversion factor.
pub const HA_TO_CM1: f64 = 219_474.631_363_20;
use crate::invalid;
use mandacaru_math::{linalg::eigen, Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use std::f64::consts::PI;

/// Atomic mass unit to electron mass (`m_e = 1`).
pub const AMU_TO_ME: f64 = 1_822.888_486_209;

/// Request options for supercell finite-$\mathbf{q}$ phonon dispersion and AO-EPC extraction.
#[derive(Clone, Debug)]
pub struct PhononDispersionRequest {
    /// Supercell replication `[N1, N2, N3]` (e.g., `[3, 3, 1]` for graphene).
    pub supercell: [usize; 3],
    /// Cartesian atomic displacement step (Bohr, default `0.02`).
    pub displacement: f64,
    /// Supercell SCF k-mesh (default `[1, 1, 1]` Gamma; can be denser for metallic/Dirac systems).
    pub supercell_kmesh: [usize; 3],
    /// Enforce acoustic sum rule and reciprocal symmetry on real-space IFCs.
    pub impose_asr: bool,
    /// Optional custom atomic masses (amu) for primitive-cell atoms.
    pub masses_amu: Option<Vec<f64>>,
    /// Also extract real-space AO Fock derivatives for electron–phonon coupling (zero extra SCFs!).
    pub extract_epc: bool,
}

impl Default for PhononDispersionRequest {
    fn default() -> Self {
        Self {
            supercell: [3, 3, 1],
            displacement: 0.02,
            supercell_kmesh: [1, 1, 1],
            impose_asr: true,
            masses_amu: None,
            extract_epc: true,
        }
    }
}

/// Real-space interatomic force constants $\Phi_{\kappa'\beta,\kappa\alpha}(\mathbf{R})$ and
/// Wigner–Seitz Fourier dynamical-matrix interpolator.
#[derive(Clone, Debug)]
pub struct ForceConstantModel {
    pub supercell: [usize; 3],
    /// Primitive cell lattice vectors (rows = a0, a1, a2, Bohr).
    pub cell: [[f64; 3]; 3],
    pub numbers: Vec<u8>,
    pub positions: Vec<[f64; 3]>,
    pub masses_amu: Vec<f64>,
    /// Supercell lattice integer vectors `R = [i0, i1, i2]` in copy order.
    pub cell_vectors: Vec<[i32; 3]>,
    /// `ifc[r_idx]` is a `(3*n_prim) x (3*n_prim)` matrix with entry
    /// `(3*kp + beta, 3*k + alpha) = Phi_{kp beta, k alpha}(R) = -dF_{R, kp, beta} / du_{0, k, alpha}`
    /// in Hartree / Bohr^2.
    pub ifc: Vec<DMatrix<f64>>,
    /// Precomputed Wigner–Seitz minimum-image shifts per `(r_idx, kp, k)`:
    /// list of `R_eff = R + T_sc` with equal weight `1 / len`.
    ws_shifts: Vec<Vec<Vec<Vec<[i32; 3]>>>>,
}

impl ForceConstantModel {
    pub fn new(
        supercell: [usize; 3],
        cell: [[f64; 3]; 3],
        numbers: Vec<u8>,
        positions: Vec<[f64; 3]>,
        masses_amu: Vec<f64>,
        mut ifc: Vec<DMatrix<f64>>,
        impose_asr: bool,
    ) -> Result<Self> {
        let [n0, n1, n2] = supercell;
        let n_cells = n0 * n1 * n2;
        let n_prim = numbers.len();
        if ifc.len() != n_cells {
            return Err(invalid("IFC cell count does not match supercell size"));
        }
        let mut cell_vectors = Vec::with_capacity(n_cells);
        for i in 0..n0 {
            for j in 0..n1 {
                for k in 0..n2 {
                    cell_vectors.push([i as i32, j as i32, k as i32]);
                }
            }
        }
        let neg_cell = |idx: usize| -> usize {
            let [i, j, k] = cell_vectors[idx];
            let ni = (-i).rem_euclid(n0 as i32) as usize;
            let nj = (-j).rem_euclid(n1 as i32) as usize;
            let nk = (-k).rem_euclid(n2 as i32) as usize;
            (ni * n1 + nj) * n2 + nk
        };

        // Symmetrize Phi_{kp b, k a}(R) = Phi_{k a, kp b}(-R) and enforce translational ASR
        // sum_{R, kp} Phi_{kp b, k a}(R) = 0 iteratively.
        let dim = 3 * n_prim;
        let passes = if impose_asr { 6 } else { 1 };
        for _ in 0..passes {
            let prev = ifc.clone();
            for r in 0..n_cells {
                let rm = neg_cell(r);
                for row in 0..dim {
                    for col in 0..dim {
                        ifc[r][(row, col)] = 0.5 * (prev[r][(row, col)] + prev[rm][(col, row)]);
                    }
                }
            }
            if impose_asr {
                let total_sites = (n_cells * n_prim) as f64;
                for k in 0..n_prim {
                    for alpha in 0..3 {
                        for beta in 0..3 {
                            let mut sum = 0.0;
                            for r in 0..n_cells {
                                for kp in 0..n_prim {
                                    sum += ifc[r][(3 * kp + beta, 3 * k + alpha)];
                                }
                            }
                            let corr = sum / total_sites;
                            for r in 0..n_cells {
                                for kp in 0..n_prim {
                                    ifc[r][(3 * kp + beta, 3 * k + alpha)] -= corr;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Precompute Wigner–Seitz minimum-image shifts for every (R, kp, k)
        let cart = |iv: [i32; 3]| -> [f64; 3] {
            std::array::from_fn(|x| {
                iv[0] as f64 * cell[0][x] + iv[1] as f64 * cell[1][x] + iv[2] as f64 * cell[2][x]
            })
        };
        let mut ws_shifts = vec![vec![vec![Vec::new(); n_prim]; n_prim]; n_cells];
        for (r_idx, &rv) in cell_vectors.iter().enumerate() {
            for kp in 0..n_prim {
                for k in 0..n_prim {
                    let mut best_d2 = f64::INFINITY;
                    let mut best = Vec::new();
                    for s0 in -2i32..=2 {
                        for s1 in -2i32..=2 {
                            for s2 in -2i32..=2 {
                                let eff = [
                                    rv[0] + s0 * n0 as i32,
                                    rv[1] + s1 * n1 as i32,
                                    rv[2] + s2 * n2 as i32,
                                ];
                                let r_cart = cart(eff);
                                let d2: f64 = (0..3)
                                    .map(|x| {
                                        let dx = r_cart[x] + positions[kp][x] - positions[k][x];
                                        dx * dx
                                    })
                                    .sum();
                                if d2 < best_d2 - 1e-8 {
                                    best_d2 = d2;
                                    best.clear();
                                    best.push(eff);
                                } else if (d2 - best_d2).abs() <= 1e-8 {
                                    best.push(eff);
                                }
                            }
                        }
                    }
                    ws_shifts[r_idx][kp][k] = best;
                }
            }
        }

        Ok(Self {
            supercell,
            cell,
            numbers,
            positions,
            masses_amu,
            cell_vectors,
            ifc,
            ws_shifts,
        })
    }

    /// Evaluate the Hermitian dynamical matrix $D(\mathbf{q})$ (Ha^2) at fractional wavevector
    /// `q_frac` and diagonalize it, returning `(frequencies_ha, eigenvectors)` where negative
    /// frequencies indicate imaginary modes ($\text{sgn}(\omega^2)\sqrt{|\omega^2|}$).
    pub fn dynamical_matrix(&self, q_frac: [f64; 3]) -> Result<(Vec<f64>, DMatrix<Complex<f64>>)> {
        let n_prim = self.numbers.len();
        let dim = 3 * n_prim;
        let inv_sqrt_m: Vec<f64> = self
            .masses_amu
            .iter()
            .map(|&m| 1.0 / (m * AMU_TO_ME).sqrt())
            .collect();
        let mut dyn_mat = DMatrix::<Complex<f64>>::zeros(dim, dim);

        for (r_idx, phi) in self.ifc.iter().enumerate() {
            for kp in 0..n_prim {
                for k in 0..n_prim {
                    let shifts = &self.ws_shifts[r_idx][kp][k];
                    let w = 1.0 / shifts.len() as f64;
                    let mut phase = Complex::default();
                    for &eff in shifts {
                        let angle = -2.0
                            * PI
                            * (q_frac[0] * eff[0] as f64
                                + q_frac[1] * eff[1] as f64
                                + q_frac[2] * eff[2] as f64);
                        phase += Complex::new(angle.cos(), angle.sin()) * w;
                    }
                    let mass_factor = inv_sqrt_m[kp] * inv_sqrt_m[k];
                    for beta in 0..3 {
                        for alpha in 0..3 {
                            let val = phi[(3 * kp + beta, 3 * k + alpha)] * mass_factor;
                            dyn_mat[(3 * kp + beta, 3 * k + alpha)] += phase * val;
                        }
                    }
                }
            }
        }
        let dyn_h = (&dyn_mat + dyn_mat.adjoint()) * Complex::new(0.5, 0.0);
        let (evals, evecs) = eigen(dyn_h)?;
        let freqs_ha: Vec<f64> = evals
            .into_iter()
            .map(|w2| if w2 >= 0.0 { w2.sqrt() } else { -(-w2).sqrt() })
            .collect();
        Ok((freqs_ha, evecs))
    }

    /// Evaluate phonon dispersion along a list of fractional q-points, returning frequencies in cm^-1.
    pub fn dispersion_cm1(&self, q_points: &[[f64; 3]]) -> Result<Vec<Vec<f64>>> {
        let mut out = Vec::with_capacity(q_points.len());
        for &q in q_points {
            let (ha, _) = self.dynamical_matrix(q)?;
            out.push(ha.into_iter().map(|w| w * HA_TO_CM1).collect());
        }
        Ok(out)
    }
}

/// Real-space atomic-orbital Fock matrix derivatives $\delta F^{\kappa\alpha}_{(\mathbf{R}_1\mu),(\mathbf{R}_2\nu)}$
/// extracted directly from the same displaced supercell SCFs that build [`ForceConstantModel`].
#[derive(Clone, Debug)]
pub struct RealSpaceEpc {
    pub supercell: [usize; 3],
    pub n_prim: usize,
    /// Number of AOs per primitive cell.
    pub m_prim: usize,
    /// Atom index (in primitive cell) for each AO `0..m_prim`.
    pub function_atom: Vec<usize>,
    /// Primitive cell lattice vectors (rows, Bohr).
    pub cell: [[f64; 3]; 3],
    /// Supercell cell integer vectors in copy order (`len = N0 * N1 * N2`).
    pub cell_vectors: Vec<[i32; 3]>,
    /// Minimum-image integer vectors `R_min` (closest to origin atom) for each supercell copy.
    pub min_image_vectors: Vec<[i32; 3]>,
    /// `dfock[3 * kappa + alpha]` is the `(N_sc * m_prim) x (N_sc * m_prim)` real symmetric
    /// supercell Fock derivative matrix (Hartree / Bohr) for displacing origin-cell atom `kappa`
    /// along Cartesian axis `alpha`.
    pub dfock: Vec<DMatrix<f64>>,
}

impl RealSpaceEpc {
    /// Fourier-transform $\delta F^{\kappa\alpha}$ from supercell real space to primitive Bloch
    /// $(\mathbf{k}, \mathbf{q})$:
    /// $\delta F^{\kappa\alpha}_{\mu\nu}(\mathbf{k}, \mathbf{q}) =
    /// \sum_{\mathbf{R}_1, \mathbf{R}_2} e^{-i(\mathbf{k}+\mathbf{q})\cdot\mathbf{R}_1}
    /// e^{+i\mathbf{k}\cdot\mathbf{R}_2} \delta F^{\kappa\alpha}_{(\mathbf{R}_1\mu),(\mathbf{R}_2\nu)}$.
    pub fn bloch_dfock(
        &self,
        kappa: usize,
        alpha: usize,
        k_frac: [f64; 3],
        q_frac: [f64; 3],
    ) -> DMatrix<Complex<f64>> {
        let n_cells = self.min_image_vectors.len();
        let m = self.m_prim;
        let kq = [
            k_frac[0] + q_frac[0],
            k_frac[1] + q_frac[1],
            k_frac[2] + q_frac[2],
        ];
        let phase_l: Vec<Complex<f64>> = self
            .min_image_vectors
            .iter()
            .map(|r| {
                let a = -2.0 * PI * (kq[0] * r[0] as f64 + kq[1] * r[1] as f64 + kq[2] * r[2] as f64);
                Complex::new(a.cos(), a.sin())
            })
            .collect();
        let phase_r: Vec<Complex<f64>> = self
            .min_image_vectors
            .iter()
            .map(|r| {
                let a = 2.0 * PI * (k_frac[0] * r[0] as f64 + k_frac[1] * r[1] as f64 + k_frac[2] * r[2] as f64);
                Complex::new(a.cos(), a.sin())
            })
            .collect();
        let df = &self.dfock[3 * kappa + alpha];
        let mut out = DMatrix::<Complex<f64>>::zeros(m, m);
        for r1 in 0..n_cells {
            let pl = phase_l[r1];
            let o1 = r1 * m;
            for r2 in 0..n_cells {
                let ph = pl * phase_r[r2];
                let o2 = r2 * m;
                for mu in 0..m {
                    for nu in 0..m {
                        let v = df[(o1 + mu, o2 + nu)];
                        if v.abs() > 1e-16 {
                            out[(mu, nu)] += ph * v;
                        }
                    }
                }
            }
        }
        out
    }

    /// Enforce exact acoustic sum rule on `dfock` (`sum_kappa dfock[3*kappa + alpha] = 0`)
    /// so uniform crystal translation produces zero AO Fock matrix derivative.
    pub fn impose_asr(&mut self) {
        let inv_n = 1.0 / self.n_prim as f64;
        for alpha in 0..3 {
            let mut mean = DMatrix::<f64>::zeros(self.dfock[0].nrows(), self.dfock[0].ncols());
            for kappa in 0..self.n_prim {
                mean += &self.dfock[3 * kappa + alpha];
            }
            mean *= inv_n;
            for kappa in 0..self.n_prim {
                self.dfock[3 * kappa + alpha] -= &mean;
            }
        }
    }
}

/// Extract real symmetric Gamma-point Fock matrix (channel 0) from `StateBlocks`.
fn extract_gamma_fock_f64(blocks: &StateBlocks, m_sc: usize) -> Result<DMatrix<f64>> {
    match blocks {
        StateBlocks::F64(list) if !list.is_empty() => {
            let raw = &list[0];
            if raw.len() != 2 * m_sc * m_sc {
                return Err(invalid("supercell Fock block size mismatch"));
            }
            let mut mat = DMatrix::<f64>::zeros(m_sc, m_sc);
            for col in 0..m_sc {
                for row in 0..m_sc {
                    let idx = 2 * (col * m_sc + row);
                    mat[(row, col)] = raw[idx];
                }
            }
            Ok((&mat + mat.transpose()) * 0.5)
        }
        StateBlocks::F32(list) if !list.is_empty() => {
            let raw = &list[0];
            if raw.len() != 2 * m_sc * m_sc {
                return Err(invalid("supercell Fock block size mismatch"));
            }
            let mut mat = DMatrix::<f64>::zeros(m_sc, m_sc);
            for col in 0..m_sc {
                for row in 0..m_sc {
                    let idx = 2 * (col * m_sc + row);
                    mat[(row, col)] = f64::from(raw[idx]);
                }
            }
            Ok((&mat + mat.transpose()) * 0.5)
        }
        _ => Err(invalid("missing converged supercell Fock block")),
    }
}

/// Run the single-pass supercell finite-displacement workflow to compute both the
/// [`ForceConstantModel`] (for arbitrary-$\mathbf{q}$ phonon dispersion) and the optional
/// [`RealSpaceEpc`] (real-space AO Fock derivatives for electron–phonon coupling).
pub fn phonon_dispersion_and_epc<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &PhononDispersionRequest,
) -> Result<(ForceConstantModel, Option<RealSpaceEpc>)> {
    let [n0, n1, n2] = request.supercell;
    if n0 == 0 || n1 == 0 || n2 == 0 {
        return Err(invalid("supercell dimensions must be positive"));
    }
    let h = request.displacement;
    if !(h.is_finite() && h > 0.0) {
        return Err(invalid("phonon displacement step must be positive and finite"));
    }
    let n_prim = problem.numbers.len();
    let n_cells = n0 * n1 * n2;
    let masses_amu = match &request.masses_amu {
        Some(m) => {
            if m.len() != n_prim {
                return Err(invalid("masses_amu length must match primitive cell atom count"));
            }
            m.clone()
        }
        None => problem
            .numbers
            .iter()
            .map(|&z| atomic_mass_amu(z))
            .collect::<Result<Vec<f64>>>()?,
    };

    // Build supercell problem (disable space-group symmetry since single-atom displacements break it)
    let mut sc_base = supercell_with(problem, request.supercell);
    sc_base.options.mesh = request.supercell_kmesh;
    sc_base.options.symmetry = false;
    sc_base.options.save_state = None;
    sc_base.options.load_state = None;

    // 1. Equilibrium supercell SCF (provides warm-start Fock guess for all displaced SCFs + m_sc)
    let (eq_out, eq_held) = solve_filed::<R>(ctx, &sc_base, true)?;
    if !eq_out.converged {
        return Err(invalid("equilibrium supercell SCF for phonon dispersion did not converge"));
    }
    let eq_fock_guess = eq_out.fock.clone();
    let (m_sc, function_atom_prim) = match &eq_held {
        Held::Collinear { solid, .. } => {
            let m_sc = solid.m();
            let m_prim = m_sc / n_cells;
            let fa = solid.function_atom[..m_prim].to_vec();
            (m_sc, fa)
        }
        _ => {
            return Err(mandacaru_math::Error::Unsupported(
                "supercell phonon dispersion + EPC requires collinear NAO-AE DFT".into(),
            ))
        }
    };
    let m_prim = m_sc / n_cells;
    drop(eq_held);

    let dim = 3 * n_prim;
    let mut ifc: Vec<DMatrix<f64>> = (0..n_cells).map(|_| DMatrix::zeros(dim, dim)).collect();
    let mut dfock: Vec<DMatrix<f64>> = if request.extract_epc {
        (0..dim).map(|_| DMatrix::zeros(m_sc, m_sc)).collect()
    } else {
        Vec::new()
    };

    // 2. Central-difference displacements +-h for every origin-cell atom kappa and Cartesian axis alpha
    for kappa in 0..n_prim {
        for alpha in 0..3 {
            ctx.check_cancelled()?;
            let mut prob_p = sc_base.clone();
            prob_p.positions[kappa][alpha] += h;
            prob_p.options.guess = eq_fock_guess.clone();
            let (out_p, held_p) = solve_filed::<R>(ctx, &prob_p, true)?;
            if !out_p.converged {
                return Err(invalid(format!(
                    "displaced supercell SCF (+h) failed for atom {kappa}, axis {alpha}"
                )));
            }
            let forces_p = held_p.derivatives(false)?.forces;
            drop(held_p);

            let mut prob_m = sc_base.clone();
            prob_m.positions[kappa][alpha] -= h;
            prob_m.options.guess = eq_fock_guess.clone();
            let (out_m, held_m) = solve_filed::<R>(ctx, &prob_m, true)?;
            if !out_m.converged {
                return Err(invalid(format!(
                    "displaced supercell SCF (-h) failed for atom {kappa}, axis {alpha}"
                )));
            }
            let forces_m = held_m.derivatives(false)?.forces;
            drop(held_m);

            // Phi_{kp beta, kappa alpha}(R) = -(F_p[R, kp, beta] - F_m[R, kp, beta]) / (2h)
            let inv_2h = 0.5 / h;
            for r in 0..n_cells {
                for kp in 0..n_prim {
                    let atom_sc = r * n_prim + kp;
                    for beta in 0..3 {
                        let df = (forces_p[atom_sc][beta] - forces_m[atom_sc][beta]) * inv_2h;
                        ifc[r][(3 * kp + beta, 3 * kappa + alpha)] = -df;
                    }
                }
            }

            if request.extract_epc {
                let fp = extract_gamma_fock_f64(&out_p.fock, m_sc)?;
                let fm = extract_gamma_fock_f64(&out_m.fock, m_sc)?;
                dfock[3 * kappa + alpha] = (fp - fm) * inv_2h;
            }
        }
    }

    let model = ForceConstantModel::new(
        request.supercell,
        problem.cell,
        problem.numbers.clone(),
        problem.positions.clone(),
        masses_amu,
        ifc,
        request.impose_asr,
    )?;

    let epc = if request.extract_epc {
        // Compute minimum-image integer vectors for each supercell copy (centered around origin)
        let mut min_image_vectors = Vec::with_capacity(n_cells);
        for &rv in &model.cell_vectors {
            let mut best = rv;
            let mut best_d2 = f64::INFINITY;
            for s0 in -1i32..=1 {
                for s1 in -1i32..=1 {
                    for s2 in -1i32..=1 {
                        let cand = [
                            rv[0] + s0 * n0 as i32,
                            rv[1] + s1 * n1 as i32,
                            rv[2] + s2 * n2 as i32,
                        ];
                        let d2: f64 = (0..3)
                            .map(|x| {
                                let v = cand[0] as f64 * problem.cell[0][x]
                                    + cand[1] as f64 * problem.cell[1][x]
                                    + cand[2] as f64 * problem.cell[2][x];
                                v * v
                            })
                            .sum();
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best = cand;
                        }
                    }
                }
            }
            min_image_vectors.push(best);
        }
        let mut epc_model = RealSpaceEpc {
            supercell: request.supercell,
            n_prim,
            m_prim,
            function_atom: function_atom_prim,
            cell: problem.cell,
            cell_vectors: model.cell_vectors.clone(),
            min_image_vectors,
            dfock,
        };
        if request.impose_asr {
            epc_model.impose_asr();
        }
        Some(epc_model)
    } else {
        None
    };

    Ok((model, epc))
}
