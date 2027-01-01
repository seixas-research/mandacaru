//! High-efficiency one-shot $G_0W_0$ quasiparticle energies, band structure, and DOS for periodic
//! all-electron `NAO` crystals using Coulomb-orthogonalized RI-V auxiliary-basis RPA screening
//! and dielectric-eigenmode Godby–Needs plasmon-pole modeling (PPM).
//!
//! # Algorithm & Efficiency
//! - Builds (or reuses) a whole-cell RI-V auxiliary basis $\{\chi_P^{\mathbf{q}}\}$ of dimension
//!   $N_{\text{aux}}$ (typically 30–300) for every unique wave vector $\mathbf{q} = \mathbf{k}' - \mathbf{k}$
//!   on the uniform $\mathbf{k}$-mesh.
//! - Pre-multiplies $L(\mathbf{q}) = R^\dagger(\mathbf{q})\,\Phi_w^\dagger(\mathbf{q})$ (`rank x n_pts`)
//!   once per $\mathbf{q}$ so every block of pair densities $\rho_{nm}(\mathbf{k}, \mathbf{q})$ projects
//!   into Coulomb-orthogonalized 3-center integrals $B^P_{nm}(\mathbf{k}, \mathbf{q})$ via a single GEMM.
//! - In this basis the bare $G \ne 0$ Coulomb matrix is the identity $I_{\text{rank}}$; the static and
//!   dynamic RPA polarizabilities $\tilde\chi^0(\mathbf{q}, 0)$ and $\tilde\chi^0(\mathbf{q}, i\omega_p)$
//!   are single Hermitian rank-$k$ GEMMs parallelized over $\mathbf{q}$.
//! - Diagonalizing $\tilde\varepsilon(\mathbf{q}, 0) = I - \tilde\chi^0(\mathbf{q}, 0) = U \operatorname{diag}(d_I) U^\dagger$
//!   simultaneously provides:
//!   1. The exact static screened interaction $\tilde\varepsilon^{-1}(\mathbf{q}, 0)$ reused directly by
//!      periodic `NAO` BSE (`super::bse`).
//!   2. Strictly positive-definite, rotationally invariant dielectric-eigenmode Godby–Needs plasmon poles
//!      $(\Omega_I, R_I)$ that reproduce $\tilde W_c(\mathbf{q}, 0)$ exactly and reduce the $\Sigma_c(\omega)$
//!      contraction from $O(N_{\text{aux}}^2)$ to $O(N_{\text{aux}})$.
//! - The $\mathbf{q} \to \mathbf{0}$ macroscopic head combines the supercell Madelung constant
//!   (`Solid::mesh_madelung`) with the anisotropic mini-zone average of $4\pi / (\mathbf{q}\cdot\varepsilon_M(i\omega)\cdot\mathbf{q})$
//!   from `Solid::momentum_matrices`.

use super::{
    bloch::{self, Bloch, Cx, CHUNK},
    driver::Held,
    ewald::GCUT,
    exchange::madelung,
    lattice::{self, Cell, KPoint},
    ri::{Fit, FIT_FLOOR},
    ri_k::reduced,
    solid::{Solid, SpinorState, State},
};
use crate::atom_centered::{engine::column_scaled, ri::inverse_root_above};
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{gemm::real_product, linalg::eigen, Error, Result};
use mandacaru_periodic::{
    bloch_mesh::MeshIndex,
    gw::{
        bands::{GwBandStructure, GwDos},
        GwRequest, GwResult, QpState,
    },
    screening::interaction::head_average,
};
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Instant;

type Matrix<R> = DMatrix<Complex<R>>;
type Planes<R> = (DMatrix<R>, DMatrix<R>);

const HEAD_ORDER: usize = 8;

/// Borrowed or freshly expanded [`Solid`] so exact full-mesh states never rebuild the grid or Ewald tables.
pub(crate) enum SolidRef<'a, R: MolecularReal> {
    Borrowed(&'a Solid<R>),
    Owned(Box<Solid<R>>),
}

impl<R: MolecularReal> std::ops::Deref for SolidRef<'_, R> {
    type Target = Solid<R>;
    fn deref(&self) -> &Self::Target {
        match self {
            SolidRef::Borrowed(s) => s,
            SolidRef::Owned(s) => s,
        }
    }
}

/// Unreduced full-mesh Bloch states of a converged periodic `NAO` crystal, shared by
/// periodic $G_0W_0$, BSE, and SHG.
pub(crate) struct FullMeshData<'a, R: MolecularReal> {
    pub solid: SolidRef<'a, R>,
    pub mesh: [usize; 3],
    pub kpoints_frac: Vec<[f64; 3]>,
    pub spinor: bool,
    pub channels: usize,
    pub degeneracy: f64,
    pub n_bands: usize,
    /// `[ch][k][band]` in Hartree.
    pub eigenvalues: Vec<Vec<Vec<f64>>>,
    /// `[ch][k]` AO Bloch eigenvectors (`m x n_bands` collinear, `2m x n_bands` spinor).
    pub coefficients: Vec<Vec<Matrix<R>>>,
    /// Number of occupied bands per spin channel (constant across the mesh for insulators).
    pub occ_count: Vec<usize>,
    /// Number of irreducible k-points in the original SCF solve.
    pub ibz_kpoints: usize,
    /// Diagonal $V_{xc}^{\text{semilocal}}$ `[ch][k][band]` in Hartree (without hybrid exact exchange).
    pub vxc_semilocal: Vec<Vec<Vec<f64>>>,
    pub exchange_fraction: f64,
    pub exchange_omega: f64,
}

impl<R: MolecularReal> FullMeshData<'_, R> {
    pub fn nk(&self) -> usize {
        self.kpoints_frac.len()
    }

    /// Look up the integer mesh index `(k + q) mod mesh` for full-mesh indices `k` and `q`.
    #[inline]
    pub fn k_plus_q(&self, k: usize, q: usize) -> usize {
        let [n0, n1, n2] = self.mesh;
        let (k0, k1, k2) = (k / (n1 * n2), (k / n2) % n1, k % n2);
        let (q0, q1, q2) = (q / (n1 * n2), (q / n2) % n1, q % n2);
        let i0 = (k0 + q0) % n0;
        let i1 = (k1 + q1) % n1;
        let i2 = (k2 + q2) % n2;
        (i0 * n1 + i1) * n2 + i2
    }

    /// Index of the wave vector `k_b - k_a` (mod 1) on the Gamma-centered uniform mesh `0..nk`.
    #[inline]
    pub fn k_minus_k(&self, k_b: usize, k_a: usize) -> usize {
        let [n0, n1, n2] = self.mesh;
        let (b0, b1, b2) = (k_b / (n1 * n2), (k_b / n2) % n1, k_b % n2);
        let (a0, a1, a2) = (k_a / (n1 * n2), (k_a / n2) % n1, k_a % n2);
        let i0 = (b0 + n0 - a0) % n0;
        let i1 = (b1 + n1 - a1) % n1;
        let i2 = (b2 + n2 - a2) % n2;
        (i0 * n1 + i1) * n2 + i2
    }

    /// Fractional coordinates of the `q`-th Gamma-anchored mesh difference vector.
    #[inline]
    pub fn q_frac(&self, q: usize) -> [f64; 3] {
        let [n0, n1, n2] = self.mesh;
        let (q0, q1, q2) = (q / (n1 * n2), (q / n2) % n1, q % n2);
        [
            q0 as f64 / n0 as f64,
            q1 as f64 / n1 as f64,
            q2 as f64 / n2 as f64,
        ]
    }

    /// Real-space orbitals `psi_{n k}(g)` at grid points for channel `ch`, k-point `k`,
    /// returning one `(re, im)` plane for collinear states or two planes for spinor states.
    pub fn band_planes(&self, ch: usize, k: usize) -> Vec<Planes<R>> {
        let bloch = self.solid.bloch_k(k);
        let c = &self.coefficients[ch][k];
        if !self.spinor {
            vec![bloch.value.bands(c)]
        } else {
            let m = self.solid.m();
            let nb = c.ncols();
            let up = DMatrix::from_fn(m, nb, |a, n| c[(a, n)]);
            let dn = DMatrix::from_fn(m, nb, |a, n| c[(m + a, n)]);
            vec![bloch.value.bands(&up), bloch.value.bands(&dn)]
        }
    }

    /// Band-basis momentum matrices `<n k | -i grad_a | m k>` (`[3]` matrices of size `n_bands x n_bands`).
    pub fn band_momenta(&self, ch: usize, k: usize) -> [Matrix<R>; 3] {
        let p_ao = self.solid.momentum_matrices(k);
        let c = &self.coefficients[ch][k];
        if !self.spinor {
            std::array::from_fn(|a| c.adjoint() * &p_ao[a] * c)
        } else {
            let m = self.solid.m();
            let nb = c.ncols();
            let up = DMatrix::from_fn(m, nb, |i, n| c[(i, n)]);
            let dn = DMatrix::from_fn(m, nb, |i, n| c[(m + i, n)]);
            std::array::from_fn(|a| up.adjoint() * &p_ao[a] * &up + dn.adjoint() * &p_ao[a] * &dn)
        }
    }
}

/// Recover the uniform mesh dimensions `[n0, n1, n2]` and half-axis shifts from a crystal's
/// k-point list (including when time reversal merged `k` and `-k`).
fn infer_mesh(kpoints: &[KPoint]) -> ([usize; 3], [bool; 3]) {
    let mut mesh = [1usize; 3];
    let mut shifted = [false; 3];
    for axis in 0..3 {
        let mut vals: Vec<i64> = Vec::new();
        for kp in kpoints {
            let f = kp.fraction[axis];
            for s in [f, -f] {
                let r = s - s.floor();
                let r = if (r - 1.0).abs() < 1e-8 || r.abs() < 1e-8 {
                    0.0
                } else {
                    r
                };
                vals.push((r * 1e6).round() as i64);
            }
        }
        vals.sort_unstable();
        vals.dedup();
        let n = vals.len().max(1);
        mesh[axis] = n;
        shifted[axis] = !vals.contains(&0);
    }
    (mesh, shifted)
}

fn same_k(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|i| {
        let mut d = (a[i] - b[i]).rem_euclid(1.0);
        if d > 0.5 {
            d = 1.0 - d;
        }
        d < 1e-6
    })
}

/// Compute diagonal semilocal $V_{xc}$ matrix elements `<psi_{nk} | V_xc | psi_{nk}>` for a
/// collinear `State` on `solid` (with `coefficients[ch][k]`).
fn collinear_vxc_diagonal<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    coefficients: &[Vec<Matrix<R>>],
) -> Vec<Vec<Vec<f64>>> {
    let n = solid.grid.len();
    let nk = solid.kpoints.len();
    let half = R::constant(0.5);
    let need_grad =
        state.vector.first().is_some_and(|v| v[0].len() == n) || !state.tau_slope.is_empty();
    let mut out = Vec::with_capacity(state.channels);
    for ch in 0..state.channels {
        let v_xc: Vec<R> = (0..n)
            .map(|g| state.scalar[ch][g] * solid.weight[g])
            .collect();
        let field: Option<[Vec<R>; 3]> =
            state.vector.get(ch).filter(|v| v[0].len() == n).map(|v| {
                std::array::from_fn(|a| (0..n).map(|g| v[a][g] * solid.weight[g]).collect())
            });
        let tau_w: Vec<R> = if state.tau_slope.is_empty() {
            vec![]
        } else {
            (0..n)
                .map(|g| half * state.tau_slope[ch][g] * solid.weight[g])
                .collect()
        };
        let m = solid.m();
        let mats: Vec<Matrix<R>> = if let Some(rs) =
            solid.realspace.as_ref().filter(|rs| rs.is_plain())
        {
            rs.fock_matrices_from_wedge(
                &v_xc,
                field.as_ref(),
                (!tau_w.is_empty()).then_some(tau_w.as_slice()),
            )
        } else if solid.bloch.fast_cache() {
            let ones = vec![R::ONE; n];
            (0..nk)
                .map(|k| {
                    let bch = solid.bloch_k(k);
                    let mut f = Cx::cross_in(&solid.ctx, &bch.value, &bch.value, &v_xc);
                    if let Some(u) = &field {
                        let grad = Cx::combine(&bch.gradient, u);
                        let cross = Cx::cross_in(&solid.ctx, &bch.value, &grad, &ones);
                        f += &cross + cross.adjoint();
                    }
                    if !tau_w.is_empty() {
                        for ax in 0..3 {
                            f += Cx::cross_in(
                                &solid.ctx,
                                &bch.gradient[ax],
                                &bch.gradient[ax],
                                &tau_w,
                            );
                        }
                    }
                    f
                })
                .collect()
        } else {
            let n_chunks = n.div_ceil(CHUNK);
            let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
            let mut mats: Vec<Matrix<R>> = (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect();
            for base in (0..n_chunks).step_by(batch) {
                let stop = (base + batch).min(n_chunks);
                let partials: Vec<Vec<Matrix<R>>> = (base..stop)
                    .into_par_iter()
                    .map(|ci| {
                        let first = ci * CHUNK;
                        let end = (first + CHUNK).min(n);
                        let count = end - first;
                        let pts: Vec<usize> = (first..end).collect();
                        let real = solid.bloch.eval_real(&solid.grid, &pts, need_grad);
                        let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                        let ones = vec![R::ONE; count];
                        (0..nk)
                            .map(|k| {
                                solid.bloch.project_k(&real, k, &mut buf);
                                let mut f = Cx::cross(&buf.value, &buf.value, &v_xc[first..end]);
                                if let Some(u) = &field {
                                    let grad = Cx::combine_slices(
                                        &buf.gradient,
                                        [&u[0][first..end], &u[1][first..end], &u[2][first..end]],
                                    );
                                    let cross = Cx::cross(&buf.value, &grad, &ones);
                                    f += &cross + cross.adjoint();
                                }
                                if !tau_w.is_empty() {
                                    let w = &tau_w[first..end];
                                    for ax in 0..3 {
                                        f += Cx::cross(&buf.gradient[ax], &buf.gradient[ax], w);
                                    }
                                }
                                f
                            })
                            .collect()
                    })
                    .collect();
                for part in partials {
                    for (dst, src) in mats.iter_mut().zip(part) {
                        *dst += src;
                    }
                }
            }
            mats
        };
        let mut per_k = Vec::with_capacity(nk);
        for k in 0..nk {
            let c = &coefficients[ch][k];
            let nb = c.ncols();
            let vc = &mats[k] * c;
            let mut diag = Vec::with_capacity(nb);
            for b in 0..nb {
                let mut sum = R::ZERO;
                for a in 0..m {
                    sum += (c[(a, b)].conj() * vc[(a, b)]).re;
                }
                diag.push(sum.report());
            }
            per_k.push(diag);
        }
        out.push(per_k);
    }
    out
}

/// Compute diagonal semilocal $V_{xc}$ matrix elements for a spinor `SpinorState` on `solid`.
fn spinor_vxc_diagonal<R: MolecularReal>(
    solid: &Solid<R>,
    state: &SpinorState<R>,
    coefficients: &[Matrix<R>],
) -> Vec<Vec<f64>> {
    let n = solid.grid.len();
    let nk = solid.kpoints.len();
    let m = solid.m();
    let half = R::constant(0.5);
    let nc = state.potential.len(); // 1 or 4
    let need_grad = !state.flux.is_empty() || !state.tau.is_empty();
    let mut v_mats: Vec<Vec<Matrix<R>>> = (0..nc)
        .map(|_| (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect())
        .collect();
    let n_chunks = n.div_ceil(CHUNK);
    let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
    for c_idx in 0..nc {
        let v_w: Vec<R> = (0..n)
            .map(|g| state.potential[c_idx][g] * solid.weight[g])
            .collect();
        let flux_w: Option<[Vec<R>; 3]> =
            state.flux.get(c_idx).filter(|f| f[0].len() == n).map(|f| {
                std::array::from_fn(|a| (0..n).map(|g| f[a][g] * solid.weight[g]).collect())
            });
        let tau_w: Vec<R> = state
            .tau
            .get(c_idx)
            .filter(|t| t.len() == n)
            .map(|t| (0..n).map(|g| half * t[g] * solid.weight[g]).collect())
            .unwrap_or_default();
        for base in (0..n_chunks).step_by(batch) {
            let stop = (base + batch).min(n_chunks);
            let partials: Vec<Vec<Matrix<R>>> = (base..stop)
                .into_par_iter()
                .map(|ci| {
                    let first = ci * CHUNK;
                    let end = (first + CHUNK).min(n);
                    let count = end - first;
                    let pts: Vec<usize> = (first..end).collect();
                    let real = solid.bloch.eval_real(&solid.grid, &pts, need_grad);
                    let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                    let ones = vec![R::ONE; count];
                    (0..nk)
                        .map(|k| {
                            solid.bloch.project_k(&real, k, &mut buf);
                            let mut f = Cx::cross(&buf.value, &buf.value, &v_w[first..end]);
                            if let Some(u) = &flux_w {
                                let grad = Cx::combine_slices(
                                    &buf.gradient,
                                    [&u[0][first..end], &u[1][first..end], &u[2][first..end]],
                                );
                                let cross = Cx::cross(&buf.value, &grad, &ones);
                                f += &cross + cross.adjoint();
                            }
                            if !tau_w.is_empty() {
                                let w = &tau_w[first..end];
                                for ax in 0..3 {
                                    f += Cx::cross(&buf.gradient[ax], &buf.gradient[ax], w);
                                }
                            }
                            f
                        })
                        .collect()
                })
                .collect();
            for part in partials {
                for (dst, src) in v_mats[c_idx].iter_mut().zip(part) {
                    *dst += src;
                }
            }
        }
    }
    let mut per_k = Vec::with_capacity(nk);
    for k in 0..nk {
        let c = &coefficients[k];
        let nb = c.ncols();
        let up = DMatrix::from_fn(m, nb, |a, b| c[(a, b)]);
        let dn = DMatrix::from_fn(m, nb, |a, b| c[(m + a, b)]);
        let v0_up = &v_mats[0][k] * &up;
        let v0_dn = &v_mats[0][k] * &dn;
        let extra = if nc == 4 {
            let vx_up = &v_mats[1][k] * &up;
            let vx_dn = &v_mats[1][k] * &dn;
            let vy_up = &v_mats[2][k] * &up;
            let vy_dn = &v_mats[2][k] * &dn;
            let vz_up = &v_mats[3][k] * &up;
            let vz_dn = &v_mats[3][k] * &dn;
            Some((vx_up, vx_dn, vy_up, vy_dn, vz_up, vz_dn))
        } else {
            None
        };
        let mut diag = Vec::with_capacity(nb);
        for b in 0..nb {
            let mut val = R::ZERO;
            for a in 0..m {
                val += (up[(a, b)].conj() * v0_up[(a, b)] + dn[(a, b)].conj() * v0_dn[(a, b)]).re;
                if let Some((vx_u, vx_d, vy_u, vy_d, vz_u, vz_d)) = &extra {
                    let i_unit = Complex::new(R::ZERO, R::ONE);
                    let t_up = vz_u[(a, b)] + vx_d[(a, b)] - i_unit * vy_d[(a, b)];
                    let t_dn = -vz_d[(a, b)] + vx_u[(a, b)] + i_unit * vy_u[(a, b)];
                    val += (up[(a, b)].conj() * t_up + dn[(a, b)].conj() * t_dn).re;
                }
            }
            diag.push(val.report());
        }
        per_k.push(diag);
    }
    per_k
}

fn clone_solid_on_kpoints<R: MolecularReal>(
    solid: &Solid<R>,
    basis: &Basis,
    kpoints: Vec<KPoint>,
) -> Result<Solid<R>> {
    let positions: Vec<[f64; 3]> = solid.grid.rules.iter().map(|r| r.center).collect();
    let levels: Vec<_> = solid.grid.rules.iter().map(|r| r.level).collect();
    Solid::<R>::with_kpoints(
        &solid.ctx,
        basis,
        &solid.grid.cell,
        (&solid.numbers, &solid.charges),
        &positions,
        &levels,
        kpoints,
    )
}

/// Extract or expand full-mesh Bloch states from a converged [`Held`] state and pass
/// `(basis, FullMeshData)` to `f` (zero copying of `Basis` and zero grid/Ewald rebuild when
/// `solid` already holds the unreduced uniform k-mesh).
pub(crate) fn with_full_mesh<R: MolecularReal, T>(
    held: &Held<R>,
    f: impl FnOnce(&Basis, &FullMeshData<'_, R>) -> Result<T>,
) -> Result<T> {
    match held {
        Held::Folded { held, .. } => with_full_mesh(held, f),
        Held::Refold { ctx, problem, .. } => {
            let (_, solved) = super::driver::solve_filed::<R>(ctx, problem, true)?;
            with_full_mesh(&solved, f)
        }
        Held::Collinear { solid, .. } if solid.grid.cell.is_isolated() => Err(invalid(
            "G0W0, the Bethe-Salpeter equation and second-harmonic generation of a NAO crystal are built for three periodic directions, not for a chain or a layer",
        )),
        Held::Spinor { solid, .. } if solid.grid.cell.is_isolated() => Err(invalid(
            "G0W0, the Bethe-Salpeter equation and second-harmonic generation of a NAO crystal are built for three periodic directions, not for a chain or a layer",
        )),
        Held::Collinear {
            basis,
            solid,
            state,
        } => {
            let data = build_full_mesh_collinear(basis, solid, state)?;
            f(basis, &data)
        }
        Held::Spinor {
            basis,
            solid,
            state,
        } => {
            let data = build_full_mesh_spinor(basis, solid, state)?;
            f(basis, &data)
        }
    }
}

fn build_full_mesh_collinear<'a, R: MolecularReal>(
    basis: &Basis,
    solid: &'a Solid<R>,
    state: &State<R>,
) -> Result<FullMeshData<'a, R>> {
    let (mesh, shifted) = infer_mesh(&solid.full_kpoints);
    let full_kpts = lattice::mesh_unreduced(mesh, shifted)?;
    let nk = full_kpts.len();
    let ibz_kpoints = solid.kpoints.len();
    let m = solid.m();
    let channels = state.channels;
    let degeneracy = state.degeneracy;

    // Map or expand Bloch states to every point of `full_kpts`.
    let exact_match = solid.kpoints.len() == nk
        && solid
            .kpoints
            .iter()
            .zip(&full_kpts)
            .all(|(a, b)| same_k(a.fraction, b.fraction));

    let full_solid = if exact_match {
        SolidRef::Borrowed(solid)
    } else {
        SolidRef::Owned(Box::new(clone_solid_on_kpoints(
            solid,
            basis,
            full_kpts.clone(),
        )?))
    };

    let (eigenvalues, coefficients) = if exact_match {
        let evals: Vec<Vec<Vec<f64>>> = (0..channels)
            .map(|ch| {
                (0..nk)
                    .map(|k| {
                        state.eigenvalues[ch * nk + k]
                            .iter()
                            .map(|e| e.report())
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let coeffs: Vec<Vec<Matrix<R>>> = (0..channels)
            .map(|ch| {
                (0..nk)
                    .map(|k| state.coefficients[ch * nk + k].clone())
                    .collect()
            })
            .collect();
        (evals, coeffs)
    } else if state.exchange_fraction == 0.0 {
        // One fast NSCF pass using the exact converged point fields.
        let bloch = full_solid.bloch_states(state)?;
        let evals: Vec<Vec<Vec<f64>>> = bloch
            .iter()
            .map(|ch| ch.iter().map(|(e, _)| e.clone()).collect())
            .collect();
        let coeffs: Vec<Vec<Matrix<R>>> = bloch
            .into_iter()
            .map(|ch| ch.into_iter().map(|(_, c)| c).collect())
            .collect();
        (evals, coeffs)
    } else {
        // Hybrid state: expand time-reversal partners k -> -k via complex conjugation.
        let mut evals = vec![vec![Vec::new(); nk]; channels];
        let mut coeffs = vec![vec![Matrix::<R>::zeros(m, m); nk]; channels];
        for (ki, kp) in full_kpts.iter().enumerate() {
            let neg = [-kp.fraction[0], -kp.fraction[1], -kp.fraction[2]];
            if let Some(src) = solid
                .kpoints
                .iter()
                .position(|p| same_k(p.fraction, kp.fraction))
            {
                for ch in 0..channels {
                    let b = ch * ibz_kpoints + src;
                    evals[ch][ki] = state.eigenvalues[b].iter().map(|e| e.report()).collect();
                    coeffs[ch][ki] = state.coefficients[b].clone();
                }
            } else if let Some(src) = solid.kpoints.iter().position(|p| same_k(p.fraction, neg)) {
                for ch in 0..channels {
                    let b = ch * ibz_kpoints + src;
                    evals[ch][ki] = state.eigenvalues[b].iter().map(|e| e.report()).collect();
                    coeffs[ch][ki] = state.coefficients[b].map(|z| z.conj());
                }
            } else {
                return Err(Error::Unsupported(
                    "hybrid NAO GW/BSE with IBZ point-group reduction requires symmetry=False"
                        .into(),
                ));
            }
        }
        (evals, coeffs)
    };

    // Determine occupied band counts per channel from original SCF occupations.
    let mut occ_count = Vec::with_capacity(channels);
    for ch in 0..channels {
        let mut count_ref: Option<usize> = None;
        for k_orig in 0..ibz_kpoints {
            let occs = &state.occupations[ch * ibz_kpoints + k_orig];
            let n_occ = occs
                .iter()
                .filter(|f| f.report() > 0.5 * degeneracy)
                .count();
            let fractional = occs.iter().any(|f| {
                let v = f.report();
                v > 1e-3 * degeneracy && (degeneracy - v) > 1e-3 * degeneracy
            });
            if fractional {
                return Err(Error::Unsupported(
                            "NAO periodic GW/BSE/SHG requires an insulating crystal (no partial metallic occupations)"
                                .into(),
                        ));
            }
            if let Some(prev) = count_ref {
                if prev != n_occ {
                    return Err(Error::Unsupported(
                                "NAO periodic GW/BSE/SHG requires a constant number of occupied bands across the k-mesh"
                                    .into(),
                            ));
                }
            }
            count_ref = Some(n_occ);
        }
        let n_occ = count_ref.unwrap_or(0);
        if n_occ == 0 || n_occ >= m {
            return Err(invalid(
                "NAO periodic GW/BSE/SHG requires at least one occupied and one unoccupied band",
            ));
        }
        occ_count.push(n_occ);
    }

    let vxc_semilocal = collinear_vxc_diagonal(&full_solid, state, &coefficients);

    Ok(FullMeshData {
        solid: full_solid,
        mesh,
        kpoints_frac: full_kpts.iter().map(|k| k.fraction).collect(),
        spinor: false,
        channels,
        degeneracy,
        n_bands: m,
        eigenvalues,
        coefficients,
        occ_count,
        ibz_kpoints,
        vxc_semilocal,
        exchange_fraction: state.exchange_fraction,
        exchange_omega: state.exchange_omega,
    })
}

fn build_full_mesh_spinor<'a, R: MolecularReal>(
    _basis: &Basis,
    solid: &'a Solid<R>,
    state: &SpinorState<R>,
) -> Result<FullMeshData<'a, R>> {
    let (mesh, shifted) = infer_mesh(&solid.full_kpoints);
    let full_kpts = lattice::mesh_unreduced(mesh, shifted)?;
    let nk = full_kpts.len();
    let ibz_kpoints = solid.kpoints.len();
    let nb = 2 * solid.m();

    let exact_match = solid.kpoints.len() == nk
        && solid
            .kpoints
            .iter()
            .zip(&full_kpts)
            .all(|(a, b)| same_k(a.fraction, b.fraction));
    if !exact_match {
        return Err(Error::Unsupported(
            "spinor NAO GW/BSE/SHG currently requires symmetry=False on a full k-mesh".into(),
        ));
    }
    let full_solid = SolidRef::Borrowed(solid);
    let evals: Vec<Vec<f64>> = (0..nk)
        .map(|k| state.eigenvalues[k].iter().map(|e| e.report()).collect())
        .collect();
    let coeffs: Vec<Matrix<R>> = (0..nk).map(|k| state.coefficients[k].clone()).collect();
    let mut count_ref: Option<usize> = None;
    for k in 0..nk {
        let n_occ = state.occupations[k]
            .iter()
            .filter(|f| f.report() > 0.5)
            .count();
        if let Some(prev) = count_ref {
            if prev != n_occ {
                return Err(Error::Unsupported(
                    "spinor NAO GW/BSE/SHG requires an insulating crystal".into(),
                ));
            }
        }
        count_ref = Some(n_occ);
    }
    let n_occ = count_ref.unwrap_or(0);
    if n_occ == 0 || n_occ >= nb {
        return Err(invalid(
            "spinor NAO GW/BSE/SHG requires both occupied and unoccupied bands",
        ));
    }
    let vxc = spinor_vxc_diagonal(&full_solid, state, &coeffs);
    Ok(FullMeshData {
        solid: full_solid,
        mesh,
        kpoints_frac: full_kpts.iter().map(|k| k.fraction).collect(),
        spinor: true,
        channels: 1,
        degeneracy: 1.0,
        n_bands: nb,
        eigenvalues: vec![evals],
        coefficients: vec![coeffs],
        occ_count: vec![n_occ],
        ibz_kpoints,
        vxc_semilocal: vec![vxc],
        exchange_fraction: state.exchange_fraction,
        exchange_omega: state.exchange_omega,
    })
}

/// Pre-multiplied Coulomb-orthogonalized RI-V projection operator `L(q) = R^dagger(q) Phi_w^dagger(q)`
/// (`rank x n_pts`, real & imaginary parts) for one wave vector `q`.
pub(crate) struct RiProjector<R: MolecularReal> {
    pub rank: usize,
    pub is_gamma: bool,
    pub l_re: DMatrix<R>,
    pub l_im: DMatrix<R>,
}

impl<R: MolecularReal> RiProjector<R> {
    /// Project a block of complex pair densities `(rho_re, rho_im)` (`n_pts x n_pairs`) into
    /// Coulomb-orthogonalized RI-V 3-center factors `(b_re, b_im)` (`rank x n_pairs`) in one GEMM.
    pub fn project(&self, rho_re: &DMatrix<R>, rho_im: &DMatrix<R>) -> (DMatrix<R>, DMatrix<R>) {
        if self.is_gamma {
            (
                real_product(&self.l_re, rho_re),
                real_product(&self.l_re, rho_im),
            )
        } else {
            // L = R^dagger Phi_w^dagger = l_re + i l_im
            // B = L * rho = (l_re * rho_re - l_im * rho_im) + i (l_re * rho_im + l_im * rho_re)
            let b_re = real_product(&self.l_re, rho_re) - real_product(&self.l_im, rho_im);
            let b_im = real_product(&self.l_re, rho_im) + real_product(&self.l_im, rho_re);
            (b_re, b_im)
        }
    }
}

/// Build `L(q) = R^dagger(q) Phi_w^dagger(q)` for wave vector `q_frac` and range parameter `omega`.
fn build_ri_projector<R: MolecularReal>(
    solid: &Solid<R>,
    fit: &Fit<R>,
    omega: f64,
    q_frac: [f64; 3],
) -> Result<RiProjector<R>> {
    let (q, is_gamma) = reduced(q_frac);
    let es = solid.exchange_es(omega);
    let n = solid.grid.len();
    let naux = fit.orbitals.len();
    if is_gamma {
        let gamma = [KPoint {
            fraction: [0.0; 3],
            weight: 1.0,
        }];
        let sums = bloch::build_orbitals::<R>(&solid.ctx, &fit.orbitals, &solid.grid, &gamma)?;
        let chi = sums[0].value.re.clone();
        drop(sums);
        let phi = solid.mean_many(es, &chi, None)?;
        let phi_w = column_scaled(&phi, &solid.weight);
        let raw_metric = real_product(&chi, &phi_w.transpose());
        let half = R::constant(0.5);
        let metric = (&raw_metric + raw_metric.transpose()) * half;
        let root = inverse_root_above(metric, R::constant(FIT_FLOOR))?;
        let rank = root.ncols();
        let l_re = real_product(&root.transpose(), &phi_w);
        Ok(RiProjector {
            rank,
            is_gamma: true,
            l_re,
            l_im: DMatrix::zeros(0, 0),
        })
    } else {
        let wave = es.wave(&solid.grid, q);
        let pt = [KPoint {
            fraction: q,
            weight: 1.0,
        }];
        let sums = bloch::build_orbitals::<R>(&solid.ctx, &fit.orbitals, &solid.grid, &pt)?;
        let chi_re = sums[0].value.re.clone();
        let chi_im = sums[0]
            .value
            .im
            .clone()
            .unwrap_or_else(|| DMatrix::zeros(naux, n));
        drop(sums);
        let phi = es.hartree_wave(&solid.grid, &wave, (&chi_re, &chi_im))?;
        let phi_w_re = column_scaled(&phi.0, &solid.weight);
        let phi_w_im = column_scaled(&phi.1, &solid.weight);
        // V_PQ = sum_g w_g conj(chi_P) Phi_Q, made Hermitian.
        let v_re = real_product(&chi_re, &phi_w_re.transpose())
            + real_product(&chi_im, &phi_w_im.transpose());
        let v_im = real_product(&chi_re, &phi_w_im.transpose())
            - real_product(&chi_im, &phi_w_re.transpose());
        let half = R::constant(0.5);
        let a = (&v_re + v_re.transpose()) * half;
        let b = (&v_im - v_im.transpose()) * half;
        // Diagonalize Hermitian `V = A + i B` (`naux x naux`) directly — half the rank and
        // 8x faster than the real `2*naux x 2*naux` embedding, with no duplicated eigenmodes!
        let v_herm = DMatrix::from_fn(naux, naux, |i, j| Complex::new(a[(i, j)], b[(i, j)]));
        let (vals, vecs) = eigen(v_herm)?;
        let top = vals
            .iter()
            .copied()
            .fold(R::ZERO, |m, v| if v > m { v } else { m });
        let cutoff = top * R::constant(FIT_FLOOR);
        let kept: Vec<usize> = vals
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| (v > cutoff).then_some(j))
            .collect();
        let rank = kept.len();
        let r_re = DMatrix::from_fn(naux, rank, |i, k| {
            let j = kept[k];
            vecs[(i, j)].re / vals[j].root()
        });
        let r_im = DMatrix::from_fn(naux, rank, |i, k| {
            let j = kept[k];
            vecs[(i, j)].im / vals[j].root()
        });
        // Phi_w^dagger = (phi_w_re, -phi_w_im), R^dagger = (r_re^T, -r_im^T)
        // L = R^dagger * Phi_w^dagger:
        //   l_re = r_re^T * phi_w_re - r_im^T * phi_w_im
        //   l_im = -(r_re^T * phi_w_im + r_im^T * phi_w_re)
        let rrt = r_re.transpose();
        let rit = r_im.transpose();
        let l_re = real_product(&rrt, &phi_w_re) - real_product(&rit, &phi_w_im);
        let l_im = -(real_product(&rrt, &phi_w_im) + real_product(&rit, &phi_w_re));
        Ok(RiProjector {
            rank,
            is_gamma: false,
            l_re,
            l_im,
        })
    }
}

/// Build the pair density matrix `rho(g, p) = sum_s conj(psi_{bra[p], s}(g)) * psi_{ket[p], s}(g)`.
pub(crate) fn pair_densities_block<R: MolecularReal>(
    bra: &[Planes<R>],
    ket: &[Planes<R>],
    pairs: &[(usize, usize)],
) -> (DMatrix<R>, DMatrix<R>) {
    let n = bra[0].0.nrows();
    let np = pairs.len();
    let mut re = DMatrix::<R>::zeros(n, np);
    let mut im = DMatrix::<R>::zeros(n, np);
    for (p, &(i, j)) in pairs.iter().enumerate() {
        for ((br, bi), (kr, ki)) in bra.iter().zip(ket) {
            for g in 0..n {
                let (xr, xi) = (br[(g, i)], bi[(g, i)]);
                let (yr, yi) = (kr[(g, j)], ki[(g, j)]);
                re[(g, p)] += xr * yr + xi * yi;
                im[(g, p)] += xr * yi - xi * yr;
            }
        }
    }
    (re, im)
}

/// Screened interaction and Godby–Needs plasmon-pole data for one wave vector `q`.
pub(crate) struct QScreening<R: MolecularReal> {
    pub projector: RiProjector<R>,
    /// Static inverse dielectric matrix `eps^{-1}(q, 0)` (`rank x rank`), Hermitian.
    pub eps_inv_0: Matrix<R>,
    /// Dielectric eigenbasis `U` of `eps(q, 0)` (`rank x rank`).
    pub eigenvecs: Matrix<R>,
    /// Plasmon pole frequencies `Omega_I` (Hartree) per dielectric eigenmode `I`.
    pub ppm_omega: Vec<f64>,
    /// Plasmon pole residues `R_I = -lambda_I * Omega_I / 2` (>= 0) per dielectric eigenmode `I`.
    pub ppm_residue: Vec<f64>,
}

/// Full RI-V screening model across the k-mesh, shared and cacheable between `G0W0` and `BSE`.
pub struct RiScreening<R: MolecularReal> {
    pub(crate) q_blocks: Vec<QScreening<R>>,
    /// Supercell bare Madelung head `v_head = -v_M > 0` (Hartree).
    pub(crate) v_head: f64,
    /// Static screened head `W_head(0)` (Hartree).
    pub(crate) w_head_0: f64,
    /// Head plasmon pole `(Omega_head, R_head)` for `W_{c,head}(omega)`.
    pub(crate) head_ppm: Option<(f64, f64)>,
    /// Plasmon frequency `omega_p` this screening's dynamic PPM was built for (`None` if static only).
    pub(crate) dynamic_omega_p: Option<f64>,
}

/// Compute the macroscopic RPA dielectric tensors `(eps_M(0), eps_M(i * omega_p))` in a single
/// pass over momentum matrix elements.
fn macroscopic_dielectric_pair<R: MolecularReal>(
    data: &FullMeshData<'_, R>,
    omega_p: f64,
    with_dynamic: bool,
) -> (Matrix3<f64>, Matrix3<f64>) {
    let nk = data.nk();
    let vol = data.solid.grid.cell.volume;
    let prefactor = 4.0 * PI * data.degeneracy / (nk as f64 * vol);
    let mut eps0 = Matrix3::<f64>::identity();
    let mut epsp = Matrix3::<f64>::identity();
    let iw2 = omega_p * omega_p;
    for ch in 0..data.channels {
        let nv = data.occ_count[ch];
        let nb = data.n_bands;
        for k in 0..nk {
            let p_mats = data.band_momenta(ch, k);
            let evals = &data.eigenvalues[ch][k];
            for v in 0..nv {
                for c in nv..nb {
                    let de = evals[c] - evals[v];
                    if de < 1e-6 {
                        continue;
                    }
                    let w0 = prefactor * 2.0 / (de * de * de);
                    let wp = if with_dynamic {
                        prefactor * (2.0 * de) / ((de * de + iw2) * de * de)
                    } else {
                        0.0
                    };
                    for a in 0..3 {
                        let pa = p_mats[a][(v, c)];
                        for b in 0..3 {
                            let pb = p_mats[b][(v, c)];
                            let pp = (pa * pb.conj()).re.report();
                            eps0[(a, b)] += w0 * pp;
                            if with_dynamic {
                                epsp[(a, b)] += wp * pp;
                            }
                        }
                    }
                }
            }
        }
    }
    (
        (eps0 + eps0.transpose()) * 0.5,
        (epsp + epsp.transpose()) * 0.5,
    )
}

/// Supercell Madelung constant `-v_M > 0` for the uniform mesh `mesh`.
fn supercell_madelung_head(cell: &Cell, mesh: [usize; 3]) -> Result<f64> {
    let big: [[f64; 3]; 3] = std::array::from_fn(|i| cell.a[i].map(|v| v * mesh[i] as f64));
    let sc = Cell::new(big)?;
    let gvectors = sc.half_space(GCUT);
    let (vm, _) = madelung(&sc, &gvectors);
    Ok(-vm)
}

/// Build the RI-V RPA screening model (`W(q, 0)` and, when `with_dynamic`, Godby–Needs PPM
/// from `W(q, i * omega_p)`) across all `q` vectors of the uniform mesh, exploiting
/// $\mathbf{q} \leftrightarrow -\mathbf{q}$ time-reversal symmetry and cached Ewald images.
pub(crate) fn compute_screening<R: MolecularReal>(
    basis: &Basis,
    data: &FullMeshData<'_, R>,
    omega_p: f64,
    with_dynamic: bool,
) -> Result<RiScreening<R>> {
    let nk = data.nk();
    let ctx = &data.solid.ctx;
    data.solid.es.cache_images();
    let owned_fit;
    let fit: &Fit<R> = match data.solid.fit.as_ref().filter(|f| !f.local) {
        Some(existing) => existing,
        None => {
            owned_fit = Fit::<R>::build_default(ctx, basis, &data.solid.numbers)?;
            &owned_fit
        }
    };

    // Precompute real-space orbitals for every (ch, k) once.
    let all_planes: Vec<Vec<Vec<Planes<R>>>> = (0..data.channels)
        .map(|ch| (0..nk).map(|k| data.band_planes(ch, k)).collect())
        .collect();

    // Macroscopic head at iw = 0 and iw = omega_p (single momentum pass!).
    let (eps_macro_0, eps_macro_p) = macroscopic_dielectric_pair(data, omega_p, with_dynamic);
    let v_head = supercell_madelung_head(&data.solid.grid.cell, data.mesh)?;
    let recip = Matrix3::from_fn(|r, c| data.solid.grid.cell.b[c][r]);
    let mesh_idx = MeshIndex::new(data.mesh, [0.0; 3])?;
    let bare_avg: f64 = head_average(&recip, &mesh_idx, &Matrix3::identity(), HEAD_ORDER)?;
    let scr0_avg: f64 = head_average(&recip, &mesh_idx, &eps_macro_0, HEAD_ORDER)?;
    let w_head_0 = if bare_avg > 1e-15 {
        v_head * (scr0_avg / bare_avg)
    } else {
        v_head
    };
    let head_ppm = if with_dynamic {
        let scrp_avg: f64 = head_average(&recip, &mesh_idx, &eps_macro_p, HEAD_ORDER)?;
        let w_head_p = if bare_avg > 1e-15 {
            v_head * (scrp_avg / bare_avg)
        } else {
            v_head
        };
        let dw0 = w_head_0 - v_head;
        let dwp = w_head_p - v_head;
        fit_scalar_ppm(dw0, dwp, omega_p)
    } else {
        None
    };

    let wp2 = omega_p * omega_p;
    let pref = data.degeneracy / nk as f64;

    // Identify unique {q, -q} representatives: -q inherits conjugated projector & screening!
    let neg_q = |q: usize| -> usize { data.k_minus_k(0, q) };
    let mut reps: Vec<usize> = Vec::new();
    for q in 0..nk {
        let mq = neg_q(q);
        if q <= mq {
            reps.push(q);
        }
    }

    // Build RI projectors for unique representatives (each `mean_wave` already uses Rayon internally,
    // so run sequentially over `reps` to avoid nested thread-pool contention!).
    let mut rep_blocks: Vec<(usize, QScreening<R>)> = Vec::with_capacity(reps.len());
    for &q in &reps {
        ctx.check_cancelled()?;
        let qf = data.q_frac(q);
        let projector = build_ri_projector(&data.solid, fit, 0.0, qf)?;
        let rank = projector.rank;
        if rank == 0 {
            rep_blocks.push((
                q,
                QScreening {
                    projector,
                    eps_inv_0: Matrix::<R>::zeros(0, 0),
                    eigenvecs: Matrix::<R>::zeros(0, 0),
                    ppm_omega: vec![],
                    ppm_residue: vec![],
                },
            ));
            continue;
        }

        let mut chi0_re = DMatrix::<R>::zeros(rank, rank);
        let mut chi0_im = DMatrix::<R>::zeros(rank, rank);
        let mut chip_re = if with_dynamic {
            DMatrix::<R>::zeros(rank, rank)
        } else {
            DMatrix::<R>::zeros(0, 0)
        };
        let mut chip_im = if with_dynamic {
            DMatrix::<R>::zeros(rank, rank)
        } else {
            DMatrix::<R>::zeros(0, 0)
        };

        for ch in 0..data.channels {
            let nv = data.occ_count[ch];
            let nc = data.n_bands - nv;
            let mut pairs = Vec::with_capacity(nv * nc);
            for v in 0..nv {
                for c in nv..data.n_bands {
                    pairs.push((v, c));
                }
            }
            let per_k: Vec<_> = (0..nk)
                .into_par_iter()
                .map(|k| {
                    let kq = data.k_plus_q(k, q);
                    let (rho_re, rho_im) =
                        pair_densities_block(&all_planes[ch][k], &all_planes[ch][kq], &pairs);
                    let (b_re, b_im) = projector.project(&rho_re, &rho_im);
                    let ev_k = &data.eigenvalues[ch][k];
                    let ev_kq = &data.eigenvalues[ch][kq];

                    let mut w0_sqrt = vec![R::ZERO; pairs.len()];
                    let mut wp_sqrt = vec![R::ZERO; if with_dynamic { pairs.len() } else { 0 }];
                    for (p, &(v, c)) in pairs.iter().enumerate() {
                        let de = ev_kq[c] - ev_k[v];
                        if de > 1e-6 {
                            let f0 = pref * (2.0 / de);
                            w0_sqrt[p] = R::constant(f0.sqrt());
                            if with_dynamic {
                                let fp = pref * (2.0 * de) / (de * de + wp2);
                                wp_sqrt[p] = R::constant(fp.sqrt());
                            }
                        }
                    }
                    let bw0_re = column_scaled(&b_re, &w0_sqrt);
                    let bw0_im = column_scaled(&b_im, &w0_sqrt);
                    let c0_re = real_product(&bw0_re, &bw0_re.transpose())
                        + real_product(&bw0_im, &bw0_im.transpose());
                    let c0_im = real_product(&bw0_im, &bw0_re.transpose())
                        - real_product(&bw0_re, &bw0_im.transpose());
                    let cp = if with_dynamic {
                        let bwp_re = column_scaled(&b_re, &wp_sqrt);
                        let bwp_im = column_scaled(&b_im, &wp_sqrt);
                        let p_re = real_product(&bwp_re, &bwp_re.transpose())
                            + real_product(&bwp_im, &bwp_im.transpose());
                        let p_im = real_product(&bwp_im, &bwp_re.transpose())
                            - real_product(&bwp_re, &bwp_im.transpose());
                        Some((p_re, p_im))
                    } else {
                        None
                    };
                    (c0_re, c0_im, cp)
                })
                .collect();
            for (c0_re, c0_im, cp) in per_k {
                chi0_re -= c0_re;
                chi0_im -= c0_im;
                if let Some((p_re, p_im)) = cp {
                    chip_re -= p_re;
                    chip_im -= p_im;
                }
            }
        }

        let half = R::constant(0.5);
        let eps0 = DMatrix::from_fn(rank, rank, |i, j| {
            let re = (if i == j { R::ONE } else { R::ZERO })
                - (chi0_re[(i, j)] + chi0_re[(j, i)]) * half;
            let im = -(chi0_im[(i, j)] - chi0_im[(j, i)]) * half;
            Complex::new(re, im)
        });
        let (d0, u0) = eigen(eps0)?;
        let inv_d0: Vec<R> = d0
            .iter()
            .map(|&d| {
                let v = if d > R::constant(1e-8) {
                    d
                } else {
                    R::constant(1e-8)
                };
                R::ONE / v
            })
            .collect();
        let u0_scaled = DMatrix::from_fn(rank, rank, |i, j| u0[(i, j)] * inv_d0[j]);
        let eps_inv_0 = &u0_scaled * u0.adjoint();

        let (ppm_omega, ppm_residue) = if with_dynamic {
            let epsp = DMatrix::from_fn(rank, rank, |i, j| {
                let re = (if i == j { R::ONE } else { R::ZERO })
                    - (chip_re[(i, j)] + chip_re[(j, i)]) * half;
                let im = -(chip_im[(i, j)] - chip_im[(j, i)]) * half;
                Complex::new(re, im)
            });
            let (dp, up) = eigen(epsp)?;
            let inv_dp: Vec<R> = dp
                .iter()
                .map(|&d| {
                    let v = if d > R::constant(1e-8) {
                        d
                    } else {
                        R::constant(1e-8)
                    };
                    R::ONE / v
                })
                .collect();
            let up_scaled = DMatrix::from_fn(rank, rank, |i, j| up[(i, j)] * inv_dp[j]);
            let eps_inv_p = &up_scaled * up.adjoint();
            let mut wc_p = eps_inv_p;
            for i in 0..rank {
                wc_p[(i, i)] -= Complex::new(R::ONE, R::ZERO);
            }
            let projected = u0.adjoint() * &wc_p * &u0;
            let mut omegas = vec![0.0f64; rank];
            let mut residues = vec![0.0f64; rank];
            for mode in 0..rank {
                let lam = inv_d0[mode].report() - 1.0;
                let mu = projected[(mode, mode)].re.report();
                if let Some((om, res)) = fit_scalar_ppm(lam, mu, omega_p) {
                    omegas[mode] = om;
                    residues[mode] = res;
                }
            }
            (omegas, residues)
        } else {
            (vec![], vec![])
        };

        rep_blocks.push((
            q,
            QScreening {
                projector,
                eps_inv_0,
                eigenvecs: u0,
                ppm_omega,
                ppm_residue,
            },
        ));
    }

    // Assemble full `0..nk` vector by conjugating `-q` partners from their representative `q`.
    let mut slots: Vec<Option<QScreening<R>>> = (0..nk).map(|_| None).collect();
    for (q, blk) in rep_blocks {
        let mq = neg_q(q);
        if mq != q {
            let conj_blk = QScreening {
                projector: RiProjector {
                    rank: blk.projector.rank,
                    is_gamma: blk.projector.is_gamma,
                    l_re: blk.projector.l_re.clone(),
                    l_im: -&blk.projector.l_im,
                },
                eps_inv_0: blk.eps_inv_0.map(|z| z.conj()),
                eigenvecs: blk.eigenvecs.map(|z| z.conj()),
                ppm_omega: blk.ppm_omega.clone(),
                ppm_residue: blk.ppm_residue.clone(),
            };
            slots[mq] = Some(conj_blk);
        }
        slots[q] = Some(blk);
    }
    let q_blocks: Vec<QScreening<R>> = slots.into_iter().map(|s| s.unwrap()).collect();

    Ok(RiScreening {
        q_blocks,
        v_head,
        w_head_0,
        head_ppm,
        dynamic_omega_p: with_dynamic.then_some(omega_p),
    })
}

/// Fit scalar Godby–Needs plasmon pole `(Omega, R = -dw0 * Omega / 2)` from `dw0 = W_c(0)` and
/// `dwp = W_c(i * omega_p)`.
fn fit_scalar_ppm(dw0: f64, dwp: f64, omega_p: f64) -> Option<(f64, f64)> {
    if dw0 >= -1e-12 {
        return None;
    }
    let denom = dw0 - dwp;
    let om = if denom < -1e-12 && dwp < -1e-12 {
        let ratio = dwp / denom;
        if ratio > 1e-8 {
            omega_p * ratio.sqrt()
        } else {
            omega_p
        }
    } else {
        omega_p
    };
    let residue = -0.5 * dw0 * om;
    Some((om, residue))
}

/// Evaluate real part of the PPM self-energy term and its frequency derivative for one mode
/// `(omega_pole, residue)` and intermediate state `(eps_m, occ_frac in {0, 1})`.
#[inline]
fn ppm_term(w: f64, eps_m: f64, occ: bool, om: f64, res: f64, eta: f64) -> (f64, f64) {
    let denom = if occ {
        Complex::new(w - eps_m + om, -eta)
    } else {
        Complex::new(w - eps_m - om, eta)
    };
    let inv = Complex::new(1.0, 0.0) / denom;
    let inv2 = inv * inv;
    (res * inv.re, -res * inv2.re)
}

/// Compute one-shot $G_0W_0$ quasiparticle energies for a converged periodic `NAO` crystal.
pub fn g0w0<R: MolecularReal>(held: &Held<R>, request: &GwRequest) -> Result<GwResult> {
    Ok(g0w0_cached(held, request, None)?.0)
}

/// One-shot $G_0W_0$ returning both the [`GwResult`] and the reusable [`RiScreening`] (which
/// subsequent BSE calls on the same crystal state can pass straight in with zero recomputation).
pub fn g0w0_cached<R: MolecularReal>(
    held: &Held<R>,
    request: &GwRequest,
    cached: Option<&Arc<RiScreening<R>>>,
) -> Result<(GwResult, Arc<RiScreening<R>>)> {
    let started = Instant::now();
    if !(request.omega_p.is_finite() && request.omega_p > 0.0) {
        return Err(invalid("GW omega_p must be positive and finite"));
    }
    if !(request.damping.is_finite() && request.damping > 0.0) {
        return Err(invalid("GW damping must be positive and finite"));
    }

    with_full_mesh(held, |basis, data| {
        let nk = data.nk();
        let screening: Arc<RiScreening<R>> = match cached {
            Some(s)
                if s.dynamic_omega_p
                    .is_some_and(|w| (w - request.omega_p).abs() < 1e-12) =>
            {
                s.clone()
            }
            _ => Arc::new(compute_screening(basis, data, request.omega_p, true)?),
        };

        // Precompute real-space orbitals for every (ch, k).
        let all_planes: Vec<Vec<Vec<Planes<R>>>> = (0..data.channels)
            .map(|ch| (0..nk).map(|k| data.band_planes(ch, k)).collect())
            .collect();

        // Optional short-range RI projectors for range-separated hybrid V_xc (e.g. HSE06).
        let sr_projectors: Option<Vec<RiProjector<R>>> = if data.exchange_fraction > 0.0
            && data.exchange_omega > 0.0
        {
            let fit = Fit::<R>::build_default(&data.solid.ctx, basis, &data.solid.numbers)?;
            let projs = (0..nk)
                .into_par_iter()
                .map(|q| build_ri_projector(&data.solid, &fit, data.exchange_omega, data.q_frac(q)))
                .collect::<Result<Vec<_>>>()?;
            Some(projs)
        } else {
            None
        };

        // Determine target band window per spin channel.
        let mut windows: Vec<(usize, usize)> = Vec::with_capacity(data.channels);
        for ch in 0..data.channels {
            let nv = data.occ_count[ch];
            let nc = data.n_bands - nv;
            let (lo, hi) = match request.bands {
                Some((v_win, c_win)) => {
                    let v_take = v_win.min(nv).max(1);
                    let c_take = c_win.min(nc).max(1);
                    (nv - v_take, nv + c_take)
                }
                None => (0, data.n_bands),
            };
            windows.push((lo, hi));
        }

        let inv_nk = 1.0 / nk as f64;
        let eta = request.damping;
        let mut qp_states: Vec<QpState> = Vec::new();
        let mut qp_eigenvalues: Vec<Vec<f64>> = vec![Vec::new(); data.channels * nk];

        for ch in 0..data.channels {
            let nv = data.occ_count[ch];
            let nb = data.n_bands;
            let (lo, hi) = windows[ch];
            let target_bands: Vec<usize> = (lo..hi).collect();
            let n_target = target_bands.len();

            // Compute QP energies for all (k, n in lo..hi) in parallel over k.
            let per_k_results: Vec<(Vec<QpState>, Vec<f64>)> = (0..nk)
                .into_par_iter()
                .map(|k| -> Result<(Vec<QpState>, Vec<f64>)> {
                    data.solid.ctx.check_cancelled()?;
                    // Accumulate Sigma_x, optional Sigma_x^sr, and mode weights |B~^I_{nm}(k, q)|^2.
                    let mut sigma_x = vec![0.0f64; n_target];
                    let mut sigma_x_sr = vec![0.0f64; n_target];
                    // For correlation we store, for each target band ti, contributions from (q, m).
                    // Direct on-the-fly accumulation of Sigma_c(w) at any trial w:
                    // To support both linearized and self_consistent_omega without storing all B,
                    // keep the compact spectral pole list `(eps_m, occ, om, weight)` per target band?
                    // Wait: storing `n_target x (nk * nb)` would be small, OR compute `(sigma_c, dsigma_c)`
                    // directly for linearized and keep a tiny cache only when `self_consistent_omega`!
                    let mut sigma_c_lin = vec![0.0f64; n_target];
                    let mut dsigma_c_lin = vec![0.0f64; n_target];
                    let mut sc_terms: Vec<Vec<(f64, bool, f64, f64)>> =
                        if request.self_consistent_omega {
                            vec![Vec::new(); n_target]
                        } else {
                            vec![]
                        };

                    // q = 0 head contributions (m = n diagonal).
                    for (ti, &n_band) in target_bands.iter().enumerate() {
                        let is_occ = n_band < nv;
                        if is_occ {
                            sigma_x[ti] -= screening.v_head;
                        }
                        if let Some((om_h, res_h)) = screening.head_ppm {
                            let e_n = data.eigenvalues[ch][k][n_band];
                            let (sc, dsc) = ppm_term(e_n, e_n, is_occ, om_h, res_h, eta);
                            sigma_c_lin[ti] += sc;
                            dsigma_c_lin[ti] += dsc;
                            if request.self_consistent_omega {
                                sc_terms[ti].push((e_n, is_occ, om_h, res_h));
                            }
                        }
                    }

                    // Loop over all q in 0..nk.
                    let mut pairs = Vec::with_capacity(n_target * nb);
                    for &n_band in &target_bands {
                        for m_band in 0..nb {
                            pairs.push((n_band, m_band));
                        }
                    }
                    for q in 0..nk {
                        let kq = data.k_plus_q(k, q);
                        let qblk = &screening.q_blocks[q];
                        let rank = qblk.projector.rank;
                        if rank == 0 {
                            continue;
                        }
                        let (rho_re, rho_im) =
                            pair_densities_block(&all_planes[ch][k], &all_planes[ch][kq], &pairs);
                        let (b_re, b_im) = qblk.projector.project(&rho_re, &rho_im);

                        // Optional short-range exchange for range-separated hybrids.
                        if let Some(sr_projs) = &sr_projectors {
                            let srp = &sr_projs[q];
                            let (sr_re, sr_im) = srp.project(&rho_re, &rho_im);
                            for ti in 0..n_target {
                                for m_band in 0..nv {
                                    let p = ti * nb + m_band;
                                    let mut s = 0.0f64;
                                    for r in 0..srp.rank {
                                        let re = sr_re[(r, p)].report();
                                        let im = sr_im[(r, p)].report();
                                        s += re * re + im * im;
                                    }
                                    sigma_x_sr[ti] -= inv_nk * s;
                                }
                            }
                        }

                        // Rotate B into dielectric eigenbasis: B_rot = U^dagger * B (`rank x n_pairs`).
                        let u_re = DMatrix::from_fn(rank, rank, |i, j| qblk.eigenvecs[(i, j)].re);
                        let u_im = DMatrix::from_fn(rank, rank, |i, j| qblk.eigenvecs[(i, j)].im);
                        let u_re_t = u_re.transpose();
                        let u_im_t = u_im.transpose();
                        let br_re = real_product(&u_re_t, &b_re) + real_product(&u_im_t, &b_im);
                        let br_im = real_product(&u_re_t, &b_im) - real_product(&u_im_t, &b_re);

                        let ev_kq = &data.eigenvalues[ch][kq];
                        for (ti, &n_band) in target_bands.iter().enumerate() {
                            let e_n = data.eigenvalues[ch][k][n_band];
                            for m_band in 0..nb {
                                let p = ti * nb + m_band;
                                let is_occ = m_band < nv;
                                let e_m = ev_kq[m_band];
                                // Bare exchange (U is unitary, so sum_I |B_rot|^2 == sum_P |B|^2!).
                                let mut norm2 = 0.0f64;
                                for mode in 0..rank {
                                    let re = br_re[(mode, p)].report();
                                    let im = br_im[(mode, p)].report();
                                    let w2 = re * re + im * im;
                                    norm2 += w2;
                                    let res = qblk.ppm_residue[mode];
                                    if res > 0.0 && w2 > 1e-18 {
                                        let om = qblk.ppm_omega[mode];
                                        let eff_res = inv_nk * w2 * res;
                                        let (sc, dsc) =
                                            ppm_term(e_n, e_m, is_occ, om, eff_res, eta);
                                        sigma_c_lin[ti] += sc;
                                        dsigma_c_lin[ti] += dsc;
                                        if request.self_consistent_omega {
                                            sc_terms[ti].push((e_m, is_occ, om, eff_res));
                                        }
                                    }
                                }
                                if is_occ {
                                    sigma_x[ti] -= inv_nk * norm2;
                                }
                            }
                        }
                    }

                    // Assemble QP states and full band vector for this (ch, k).
                    let mut states_k = Vec::with_capacity(n_target);
                    let mut qp_row = data.eigenvalues[ch][k].clone();
                    let mut shift_v = 0.0f64;
                    let mut shift_c = 0.0f64;
                    let mut has_v = false;
                    let mut has_c = false;

                    for (ti, &n_band) in target_bands.iter().enumerate() {
                        let e_ks = data.eigenvalues[ch][k][n_band];
                        let sx = sigma_x[ti];
                        let vxc_hyb = if data.exchange_fraction > 0.0 {
                            if data.exchange_omega > 0.0 {
                                data.exchange_fraction * sigma_x_sr[ti]
                            } else {
                                data.exchange_fraction * sx
                            }
                        } else {
                            0.0
                        };
                        let vxc = data.vxc_semilocal[ch][k][n_band] + vxc_hyb;
                        let z = (1.0 / (1.0 - dsigma_c_lin[ti])).clamp(0.1, 1.0);
                        let mut sc_final = sigma_c_lin[ti];
                        let mut e_qp = e_ks + z * (sx + sc_final - vxc);

                        if request.self_consistent_omega {
                            let mut w = e_qp;
                            for _ in 0..16 {
                                let mut sc_w = 0.0;
                                let mut dsc_w = 0.0;
                                for &(e_m, is_occ, om, eff_res) in &sc_terms[ti] {
                                    let (a, da) = ppm_term(w, e_m, is_occ, om, eff_res, eta);
                                    sc_w += a;
                                    dsc_w += da;
                                }
                                let residual = e_ks + sx + sc_w - vxc - w;
                                let denom = (1.0 - dsc_w).max(0.2);
                                let step = residual / denom;
                                w += step;
                                sc_final = sc_w;
                                if step.abs() < 1e-7 {
                                    break;
                                }
                            }
                            e_qp = w;
                        }

                        qp_row[n_band] = e_qp;
                        if n_band == nv - 1 {
                            shift_v = e_qp - e_ks;
                            has_v = true;
                        }
                        if n_band == nv {
                            shift_c = e_qp - e_ks;
                            has_c = true;
                        }
                        states_k.push(QpState {
                            spin: ch,
                            k_index: k,
                            band: n_band,
                            k_frac: data.kpoints_frac[k],
                            e_ks,
                            sigma_x: sx,
                            sigma_c: sc_final,
                            v_xc: vxc,
                            z,
                            e_qp,
                        });
                    }

                    // Scissor-shift bands outside the requested window so BSE gets a smooth full spectrum.
                    if has_v {
                        for b in 0..lo {
                            qp_row[b] = data.eigenvalues[ch][k][b] + shift_v;
                        }
                    }
                    if has_c {
                        for b in hi..nb {
                            qp_row[b] = data.eigenvalues[ch][k][b] + shift_c;
                        }
                    }

                    Ok((states_k, qp_row))
                })
                .collect::<Result<Vec<_>>>()?;

            for (k, (sts, row)) in per_k_results.into_iter().enumerate() {
                qp_states.extend(sts);
                qp_eigenvalues[ch * nk + k] = row;
            }
        }

        // Compute KS and QP direct & indirect gaps.
        let (ks_direct, ks_indirect) = compute_gaps(&data.eigenvalues, &data.occ_count);
        let qp_nested: Vec<Vec<Vec<f64>>> = (0..data.channels)
            .map(|ch| {
                (0..nk)
                    .map(|k| qp_eigenvalues[ch * nk + k].clone())
                    .collect()
            })
            .collect();
        let (qp_direct, qp_indirect) = compute_gaps(&qp_nested, &data.occ_count);

        Ok((
            GwResult {
                states: qp_states,
                qp_eigenvalues,
                ks_direct_gap: ks_direct,
                ks_indirect_gap: ks_indirect,
                qp_direct_gap: qp_direct,
                qp_indirect_gap: qp_indirect,
                cutoff: request.cutoff,
                exchange_cutoff: request.exchange_cutoff.unwrap_or(request.cutoff),
                omega_p: request.omega_p,
                damping: request.damping,
                symmetry: request.symmetry,
                ibz_kpoints: data.ibz_kpoints,
                ibz_qpoints: nk,
                full_kpoints: nk,
                wall_time_s: started.elapsed().as_secs_f64(),
                precision: <R as mandacaru_math::Real>::PRECISION,
            },
            screening,
        ))
    })
}

fn compute_gaps(eigenvalues: &[Vec<Vec<f64>>], occ_count: &[usize]) -> (f64, f64) {
    let mut vbm = f64::NEG_INFINITY;
    let mut cbm = f64::INFINITY;
    let mut direct = f64::INFINITY;
    for (ch, per_k) in eigenvalues.iter().enumerate() {
        let nv = occ_count[ch];
        for row in per_k {
            if nv > 0 && nv < row.len() {
                let ev = row[nv - 1];
                let ec = row[nv];
                vbm = vbm.max(ev);
                cbm = cbm.min(ec);
                direct = direct.min(ec - ev);
            }
        }
    }
    let indirect = if cbm.is_finite() && vbm.is_finite() {
        cbm - vbm
    } else {
        0.0
    };
    let direct = if direct.is_finite() { direct } else { 0.0 };
    (direct, indirect)
}

/// Fourier-interpolate the $G_0W_0$ quasiparticle band structure onto arbitrary fractional
/// `k_points_frac` using Wigner–Seitz lattice vectors of the uniform mesh.
pub fn gw_band_structure<R: MolecularReal>(
    held: &Held<R>,
    gw: &GwResult,
    k_points_frac: &[[f64; 3]],
) -> Result<GwBandStructure> {
    if k_points_frac.is_empty() {
        return Err(invalid("GW band structure requires at least one k-point"));
    }
    with_full_mesh(held, |_basis, data| {
        let nk_mesh = data.nk();
        let nk_path = k_points_frac.len();
        let spins = data.channels;
        let nb = data.n_bands;

        // Evaluate KS eigenvalues along the path.
        let ks_path: Vec<Vec<Vec<f64>>> = match held {
            Held::Collinear {
                basis,
                solid,
                state,
            } => {
                let pts: Vec<KPoint> = k_points_frac
                    .iter()
                    .map(|&fraction| KPoint {
                        fraction,
                        weight: 1.0 / nk_path as f64,
                    })
                    .collect();
                let along = clone_solid_on_kpoints(solid, basis, pts)?;
                along.bands(state)?
            }
            Held::Folded { held, .. } => return gw_band_structure(held, gw, k_points_frac),
            _ => {
                return Err(Error::Unsupported(
                    "NAO GW band interpolation is built for semilocal/meta-GGA collinear crystals"
                        .into(),
                ));
            }
        };

        // Build Wigner–Seitz R vectors of the uniform mesh.
        let [n0, n1, n2] = data.mesh;
        let mut r_vecs: Vec<[f64; 3]> = Vec::with_capacity(nk_mesh);
        for i0 in 0..n0 {
            let r0 = if i0 <= n0 / 2 {
                i0 as f64
            } else {
                i0 as f64 - n0 as f64
            };
            for i1 in 0..n1 {
                let r1 = if i1 <= n1 / 2 {
                    i1 as f64
                } else {
                    i1 as f64 - n1 as f64
                };
                for i2 in 0..n2 {
                    let r2 = if i2 <= n2 / 2 {
                        i2 as f64
                    } else {
                        i2 as f64 - n2 as f64
                    };
                    r_vecs.push([r0, r1, r2]);
                }
            }
        }

        let inv_nk = 1.0 / nk_mesh as f64;
        let mut qp_path = vec![vec![vec![0.0f64; nb]; nk_path]; spins];
        for ch in 0..spins {
            for b in 0..nb {
                let delta_k: Vec<f64> = (0..nk_mesh)
                    .map(|k| gw.qp_eigenvalues[ch * nk_mesh + k][b] - data.eigenvalues[ch][k][b])
                    .collect();
                let delta_r: Vec<Complex<f64>> = r_vecs
                    .iter()
                    .map(|r| {
                        let mut sum = Complex::new(0.0, 0.0);
                        for k in 0..nk_mesh {
                            let kf = data.kpoints_frac[k];
                            let phase = -2.0 * PI * (kf[0] * r[0] + kf[1] * r[1] + kf[2] * r[2]);
                            sum += Complex::from_polar(delta_k[k] * inv_nk, phase);
                        }
                        sum
                    })
                    .collect();
                for (ki, kf) in k_points_frac.iter().enumerate() {
                    let mut corr = 0.0f64;
                    for (r, &dr) in r_vecs.iter().zip(&delta_r) {
                        let phase = 2.0 * PI * (kf[0] * r[0] + kf[1] * r[1] + kf[2] * r[2]);
                        corr += (dr * Complex::from_polar(1.0, phase)).re;
                    }
                    qp_path[ch][ki][b] = ks_path[ch][ki][b] + corr;
                }
            }
        }

        let (direct_gap_ha, indirect_gap_ha) = compute_gaps(&qp_path, &data.occ_count);
        let mut vbm_ha = f64::NEG_INFINITY;
        let mut cbm_ha = f64::INFINITY;
        for ch in 0..spins {
            let nv = data.occ_count[ch];
            for row in &qp_path[ch] {
                vbm_ha = vbm_ha.max(row[nv - 1]);
                cbm_ha = cbm_ha.min(row[nv]);
            }
        }

        Ok(GwBandStructure {
            k_points_frac: k_points_frac.to_vec(),
            spins,
            bands: nb,
            ks_eigenvalues: ks_path,
            qp_eigenvalues: qp_path,
            vbm_ha,
            cbm_ha,
            direct_gap_ha,
            indirect_gap_ha,
        })
    })
}

/// Compute Gaussian-smeared GW Total DOS and orbital-projected Mulliken PDOS on `energies_ha`.
pub fn gw_dos<R: MolecularReal>(
    held: &Held<R>,
    gw: &GwResult,
    energies_ha: &[f64],
    width_ha: f64,
) -> Result<GwDos> {
    if energies_ha.is_empty() || !(width_ha.is_finite() && width_ha > 0.0) {
        return Err(invalid(
            "GW DOS needs a nonempty energy grid and positive width",
        ));
    }
    with_full_mesh(held, |_basis, data| {
        let nk = data.nk();
        let spins = data.channels;
        let nb = data.n_bands;
        let ne = energies_ha.len();
        let norm = 1.0 / (width_ha * (2.0 * PI).sqrt());
        let inv_2w2 = 0.5 / (width_ha * width_ha);
        let wk = data.degeneracy / nk as f64;

        let mut total_dos = vec![0.0f64; spins * ne];
        let mut vbm_ha = f64::NEG_INFINITY;
        for ch in 0..spins {
            let nv = data.occ_count[ch];
            for k in 0..nk {
                let row = &gw.qp_eigenvalues[ch * nk + k];
                if nv > 0 && nv <= row.len() {
                    vbm_ha = vbm_ha.max(row[nv - 1]);
                }
                for &e_qp in row.iter().take(nb) {
                    for (ei, &e_grid) in energies_ha.iter().enumerate() {
                        let dx = e_grid - e_qp;
                        let g = norm * (-dx * dx * inv_2w2).exp();
                        total_dos[ch * ne + ei] += wk * g;
                    }
                }
            }
        }
        if !vbm_ha.is_finite() {
            vbm_ha = 0.0;
        }

        // Per-atom Mulliken-projected PDOS (`[spin * n_atoms * ne]`).
        let n_atoms = data.solid.numbers.len();
        let mut pdos = vec![0.0f64; spins * n_atoms * ne];
        for ch in 0..spins {
            for k in 0..nk {
                let s_mat = data.solid.overlap_k(k);
                let c = &data.coefficients[ch][k];
                let m = data.solid.m();
                let row = &gw.qp_eigenvalues[ch * nk + k];
                let sc = if !data.spinor {
                    vec![s_mat * c]
                } else {
                    let up = DMatrix::from_fn(m, nb, |a, b| c[(a, b)]);
                    let dn = DMatrix::from_fn(m, nb, |a, b| c[(m + a, b)]);
                    vec![s_mat * up, s_mat * dn]
                };
                for b in 0..nb {
                    let mut atom_w = vec![0.0f64; n_atoms];
                    if !data.spinor {
                        for a in 0..m {
                            let w = (c[(a, b)].conj() * sc[0][(a, b)]).re.report();
                            atom_w[data.solid.function_atom[a]] += w;
                        }
                    } else {
                        for a in 0..m {
                            let w_up = (c[(a, b)].conj() * sc[0][(a, b)]).re.report();
                            let w_dn = (c[(m + a, b)].conj() * sc[1][(a, b)]).re.report();
                            atom_w[data.solid.function_atom[a]] += w_up + w_dn;
                        }
                    }
                    let e_qp = row[b];
                    for (ei, &e_grid) in energies_ha.iter().enumerate() {
                        let dx = e_grid - e_qp;
                        let g = wk * norm * (-dx * dx * inv_2w2).exp();
                        for at in 0..n_atoms {
                            pdos[(ch * n_atoms + at) * ne + ei] += g * atom_w[at];
                        }
                    }
                }
            }
        }

        Ok(GwDos {
            energies_ha: energies_ha.to_vec(),
            vbm_ha,
            total_dos,
            pdos,
            spins,
        })
    })
}
