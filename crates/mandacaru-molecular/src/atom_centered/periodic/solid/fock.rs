//! One Fock build of the crystal at fixed orbitals and occupations: the density and its gradient
//! at the points, the Hartree and exchange-correlation fields, the exact-exchange operators of a
//! hybrid, the energies of the density and the new Fock matrix of every block. The
//! self-consistent loop in [`super::Solid::solve_state`] calls it once per iteration; the
//! embedding calls it for fixed densities.
use super::super::{
    bloch::{Bloch, Cx, CHUNK},
    grid::Symmetric,
    nonlocal,
};
use super::{hermitian, Flip, Matrix, Options, Solid};
use crate::atom_centered::gradient::xc_fields;
use crate::atom_centered::quadrature::{parallel_range_reduce, parallel_range_try_reduce};
use crate::real::MolecularReal;
use mandacaru_math::{projection::long_sum, Result};
use mandacaru_models::scf_policy::PreconditionerSpec;
use nalgebra::DMatrix;
use rayon::prelude::*;

/// Optional SCF charge-channel preconditioner fused into the Fock chunk sweep so basis functions
/// are loaded/evaluated ONCE per iteration instead of twice.
pub(super) struct PrecondRequest<'a, R: MolecularReal> {
    pub kind: PreconditionerSpec,
    pub old_rho: &'a [R],
    pub kerker_q0: Option<f64>,
    pub eigenvalues: &'a [Vec<R>],
    pub mus: &'a [R],
    pub is_pexsi: bool,
}

/// The result of one Fock build.
pub(crate) struct Pass<R: MolecularReal> {
    pub next: Vec<Matrix<R>>,
    pub kerker_shift: Option<Vec<Matrix<R>>>,
    /// Grid-weighted RMS (Ha) of any preconditioner potential folded directly into `next`
    /// (`0.0` when unpreconditioned or when `kerker_shift` is returned separately).
    pub precond_dv_rms: f64,
    pub rho: Vec<R>,
    pub v_h: Vec<R>,
    pub scalar: Vec<Vec<R>>,
    pub vector: Vec<[Vec<R>; 3]>,
    pub tau_slope: Vec<Vec<R>>,
    pub eps: Vec<R>,
    pub total_gradient: Vec<Vec<R>>,
    pub e_h: R,
    pub e_xc: R,
    pub e_exact: R,
    pub e_kin: R,
    pub e_en: R,
    /// The `+U` energy and the shell occupations (`[channel][shell]`; empty without a request).
    pub e_hubbard: R,
    pub hubbard_n: Vec<Vec<DMatrix<R>>>,
    pub grid_electrons: f64,
    pub e_solvation: R,
    pub solvation_eval: Option<super::super::solvation::CrystalSolvationEval>,
}

impl<R: MolecularReal> Solid<R> {
    /// The Fock matrices (one per block, channel-major) of the density of `coefficients` filled
    /// as `occupations` say, with the energies of that density (including full solvation forces).
    pub(super) fn fock_pass(
        &self,
        options: &Options,
        (exact, omega): (f64, f64),
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (channels, degeneracy): (usize, f64),
        flip: Option<&Flip<R>>,
    ) -> Result<Pass<R>> {
        self.fock_pass_with_solv(
            options,
            (exact, omega),
            coefficients,
            occupations,
            (channels, degeneracy),
            flip,
            true,
            None,
        )
    }

    /// Like [`Self::fock_pass`], skipping solvation box-force and 18-point virial evaluation
    /// during SCF iterations (forces/virial are evaluated once lazily if forces/stress are asked).
    pub(super) fn fock_pass_scf(
        &self,
        options: &Options,
        (exact, omega): (f64, f64),
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (channels, degeneracy): (usize, f64),
        flip: Option<&Flip<R>>,
    ) -> Result<Pass<R>> {
        self.fock_pass_with_solv(
            options,
            (exact, omega),
            coefficients,
            occupations,
            (channels, degeneracy),
            flip,
            false,
            None,
        )
    }

    /// Like [`Self::fock_pass_scf`], fusing optional charge-channel preconditioner projection into
    /// the SAME grid chunk sweep as the Fock assembly.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn fock_pass_scf_precond(
        &self,
        options: &Options,
        (exact, omega): (f64, f64),
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (channels, degeneracy): (usize, f64),
        flip: Option<&Flip<R>>,
        precond: Option<&PrecondRequest<'_, R>>,
    ) -> Result<Pass<R>> {
        self.fock_pass_with_solv(
            options,
            (exact, omega),
            coefficients,
            occupations,
            (channels, degeneracy),
            flip,
            false,
            precond,
        )
    }

    fn compute_precond_potential(
        &self,
        pre: &PrecondRequest<'_, R>,
        options: &Options,
        rho: &[R],
        coefficients: &[Matrix<R>],
        (channels, degeneracy): (usize, f64),
        flip: Option<&Flip<R>>,
    ) -> Option<Vec<R>> {
        let damp_sym = self.sym.as_ref().filter(|_| flip.is_none());
        let ldos = if matches!(pre.kind, PreconditionerSpec::HerbstLevitt { .. }) && !pre.is_pexsi {
            Some(self.ldos_grid(
                coefficients,
                pre.eigenvalues,
                pre.mus,
                options.scheme,
                options.smearing,
                degeneracy,
                channels,
            ))
        } else {
            None
        };
        self.es.damping_potential(
            &self.grid,
            pre.kind,
            rho,
            pre.old_rho,
            ldos.as_deref(),
            damp_sym,
            pre.kerker_q0.unwrap_or(1.5),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn fock_pass_with_solv(
        &self,
        options: &Options,
        (exact, omega): (f64, f64),
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        (channels, degeneracy): (usize, f64),
        flip: Option<&Flip<R>>,
        solvation_forces: bool,
        precond: Option<&PrecondRequest<'_, R>>,
    ) -> Result<Pass<R>> {
        self.ctx.check_cancelled()?;
        let definition = mandacaru_models::functional(&options.functional)?;
        let nonlocal_b = definition.nonlocal_b;
        let kind = definition.semilocal;
        let gradient = kind.gradient();
        let meta = kind.meta();
        let m = self.m();
        let n = self.grid.len();
        let nk = self.kpoints.len();
        let blocks = channels * nk;
        let nk_of = |b: usize| b % nk;
        let half = R::constant(0.5);
        let mut exchange_operators: Vec<Matrix<R>> = vec![];
        let mut e_exact = R::ZERO;
        // Whether the exchange was built on the pair classes of the space group: every block's
        // occupied space is then invariant under it, and so are the density and its fields.
        let mut grouped = false;
        if exact > 0. {
            (exchange_operators, e_exact) = match self.exchange_matrices_group(
                coefficients,
                occupations,
                (exact, omega),
                degeneracy,
            )? {
                Some(done) => {
                    grouped = true;
                    done
                }
                None => {
                    // The pair loop on a k mesh is covariant under the group: the semilocal
                    // sweeps may take the little groups (they check the state themselves).
                    grouped = self.exact_on_mesh();
                    self.exchange_matrices(coefficients, occupations, (exact, omega), degeneracy)?
                }
            };
        }
        // When a unitary space-group real-space wedge cache is available, both density and Fock
        // assembly run directly on `sym.irr` in real space (`O(1)` in `nk`) and complete via
        // space-group symmetrization + Fourier transform to all k-points.
        let sym_active = if exact > 0. {
            self.sym.as_ref().filter(|_| grouped)
        } else {
            self.active_symmetry(exact)
        };
        let rs_wedge: Option<(
            Option<&Symmetric>,
            &super::super::realspace::RealSpaceWedge<R>,
        )> = if flip.is_none() && !self.fit_coulomb {
            match (sym_active, self.realspace.as_ref()) {
                (Some(s), Some(rs))
                    if !rs.is_plain()
                        && nonlocal_b.is_none()
                        && !self.has_hubbard()
                        && options.solvent.is_none()
                        && (exact == 0. || grouped) =>
                {
                    Some((Some(s), rs))
                }
                (None, Some(rs))
                    if rs.is_plain()
                        && nonlocal_b.is_none()
                        && !self.has_hubbard()
                        && options.solvent.is_none()
                        && (exact == 0. || grouped) =>
                {
                    Some((None, rs))
                }
                _ => None,
            }
        } else {
            None
        };
        // The semilocal sweeps (bands, density, exchange-correlation fields and their matrix
        // elements) run on the irreducible points of the space group when the state keeps it, and
        // the matrices are completed over the group; a state that does not keep it, a flip, a
        // `+U` shell or a nonlocal functional takes the whole grid.
        let wedge: Option<(&Symmetric, Vec<Matrix<R>>)> = if rs_wedge.is_none()
            && flip.is_none()
            && nonlocal_b.is_none()
            && !self.has_hubbard()
            && options.solvent.is_none()
            && (exact == 0. || grouped)
        {
            self.wedge_lifts(coefficients, occupations)
        } else {
            None
        };
        let wedge_sym: Option<&Symmetric> = rs_wedge
            .and_then(|(s, _)| s)
            .or_else(|| wedge.as_ref().map(|(s, _)| *s));
        // Without the one-block wedge or real-space wedge, the k-points whose little group the
        // state keeps sweep the points irreducible under it (the density is carried to the orbits,
        // the matrices are completed over the little group); the others sweep the whole grid.
        // When streaming (`!fast_cache()`), separate per-k little-group passes repeat orbital
        // evaluation across k-points: only keep them when their combined point count is strictly
        // smaller than a single shared grid pass (`< n`).
        let kgroups: Vec<Option<&super::kgroups::KGroup<R>>> = if wedge_sym.is_none()
            && flip.is_none()
            && nonlocal_b.is_none()
            && !self.has_hubbard()
            && options.solvent.is_none()
            && (exact == 0. || grouped)
        {
            let active = self.active_k_groups_collinear(coefficients, occupations, channels);
            let kg_points: usize = active.iter().flatten().map(|kg| kg.points.len()).sum();
            if !self.bloch.fast_cache() && kg_points >= n {
                vec![None; nk]
            } else {
                active
            }
        } else {
            vec![None; nk]
        };
        let pts: Vec<usize> = match wedge_sym {
            Some(s) => s.irr.iter().map(|&p| p as usize).collect(),
            None => (0..n).collect(),
        };
        let np = pts.len();
        // The weight each sweep point carries into a matrix element: its own weight on the whole
        // grid, `w mult / |G|` on a representative (the group sum restores the orbit).
        let share: Vec<R> = match wedge_sym {
            Some(s) => (0..np)
                .map(|i| self.weight[pts[i]] * R::constant(s.mult[i] / s.len() as f64))
                .collect(),
            None => self.weight.clone(),
        };
        // The density and its gradient at the sweep points, streamed in chunks so multi-k runs
        // never materialize dense `nk x 8 x m x n` Bloch matrices or `pick_points` copies.
        let mut rho_c: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; np]).collect();
        let mut grho_c: Vec<[Vec<R>; 3]> = (0..channels)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; np]))
            .collect();
        let mut tau_c: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; np]).collect();
        // With a spin-flip operation the down density is the up density turned, below.
        let summed = if flip.is_some() { nk } else { blocks };
        let need_grad = gradient || meta;
        let sweep = (gradient, meta);
        let mut plain_blocks: Vec<(
            usize,
            usize,
            DMatrix<num_complex::Complex<R>>,
            Vec<usize>,
            usize,
        )> = vec![];
        let _density_stage = self.ctx.stage("crystal scf: density");
        if let Some((_, rs)) = rs_wedge {
            for ch in 0..channels {
                let d_sym = rs.density_from_k(
                    &coefficients[ch * nk..(ch + 1) * nk],
                    &occupations[ch * nk..(ch + 1) * nk],
                    &self.kpoints,
                );
                let (r, g, t) = rs.eval_density_wedge(&d_sym, gradient, meta);
                rho_c[ch] = r;
                if gradient {
                    grho_c[ch] = g;
                }
                if meta {
                    tau_c[ch] = t;
                }
            }
        } else {
            for b in 0..summed {
                let (k, ch) = (nk_of(b), b / nk);
                let used: Vec<usize> = (0..m)
                    .filter(|&i| occupations[b][i].mag() > R::constant(1e-14))
                    .collect();
                if used.is_empty() {
                    continue;
                }
                let c = DMatrix::from_fn(m, used.len(), |a, i| coefficients[b][(a, used[i])]);
                let wk = R::constant(self.kpoints[k].weight);
                match kgroups[k] {
                    Some(kg) => {
                        let np_k = kg.points.len();
                        let parts: Vec<(Vec<R>, [Vec<R>; 3], Vec<R>)> = (0..np_k.div_ceil(CHUNK))
                            .into_par_iter()
                            .map(|ci| {
                                let first = ci * CHUNK;
                                let end = (first + CHUNK).min(np_k);
                                let slice = &kg.points[first..end];
                                let bch = self.bloch.chunk(&self.grid, k, slice, need_grad);
                                let mut rk = vec![R::ZERO; slice.len()];
                                let mut gk: [Vec<R>; 3] = if gradient {
                                    std::array::from_fn(|_| vec![R::ZERO; slice.len()])
                                } else {
                                    std::array::from_fn(|_| vec![])
                                };
                                let mut tk = if meta {
                                    vec![R::ZERO; slice.len()]
                                } else {
                                    vec![]
                                };
                                add_density(
                                    (&bch.value, &bch.gradient),
                                    (&c, &used, &occupations[b], wk),
                                    sweep,
                                    (&mut rk, &mut gk, &mut tk),
                                );
                                (rk, gk, tk)
                            })
                            .collect();
                        let mut rho_k = vec![R::ZERO; np_k];
                        let mut grho_k: [Vec<R>; 3] = if gradient {
                            std::array::from_fn(|_| vec![R::ZERO; np_k])
                        } else {
                            std::array::from_fn(|_| vec![])
                        };
                        let mut tau_k = if meta { vec![R::ZERO; np_k] } else { vec![] };
                        for (ci, (rk, gk, tk)) in parts.into_iter().enumerate() {
                            let first = ci * CHUNK;
                            let count = rk.len();
                            rho_k[first..first + count].copy_from_slice(&rk);
                            if gradient {
                                for a in 0..3 {
                                    grho_k[a][first..first + count].copy_from_slice(&gk[a]);
                                }
                            }
                            if meta {
                                tau_k[first..first + count].copy_from_slice(&tk);
                            }
                        }
                        let sub = &kg.sub;
                        let r = expand_scalar(sub, &rho_k);
                        rho_c[ch].iter_mut().zip(&r).for_each(|(t, v)| *t += *v);
                        if gradient {
                            let gr = expand_vector(sub, &grho_k);
                            for a in 0..3 {
                                grho_c[ch][a]
                                    .iter_mut()
                                    .zip(&gr[a])
                                    .for_each(|(t, v)| *t += *v);
                            }
                        }
                        if meta {
                            let t = expand_scalar(sub, &tau_k);
                            tau_c[ch].iter_mut().zip(&t).for_each(|(a, v)| *a += *v);
                        }
                    }
                    None => plain_blocks.push((k, ch, c, used, b)),
                }
            }
        }
        if !plain_blocks.is_empty() {
            if self.bloch.fast_cache() && wedge.is_none() {
                for (k, ch, c, used, b) in &plain_blocks {
                    let bl = self.bloch_k(*k);
                    let wk = R::constant(self.kpoints[*k].weight);
                    add_density(
                        (&bl.value, &bl.gradient),
                        (c, used, &occupations[*b], wk),
                        sweep,
                        (&mut rho_c[*ch], &mut grho_c[*ch], &mut tau_c[*ch]),
                    );
                }
            } else {
                let mut plain_ks: Vec<usize> = plain_blocks.iter().map(|(k, ..)| *k).collect();
                plain_ks.sort_unstable();
                plain_ks.dedup();
                let k_slot: Vec<usize> = plain_blocks
                    .iter()
                    .map(|(k, ..)| plain_ks.binary_search(k).unwrap())
                    .collect();
                type DensChunk<T> = (Vec<Vec<T>>, Vec<[Vec<T>; 3]>, Vec<Vec<T>>);
                let chunks: Result<Vec<DensChunk<R>>> = (0..np.div_ceil(CHUNK))
                    .into_par_iter()
                    .map_init(
                        || {
                            (
                                Vec::<Bloch<R>>::new(),
                                Vec::<(usize, [R; 4])>::with_capacity(m),
                            )
                        },
                        |(bufs, scratch), ci| -> Result<DensChunk<R>> {
                            self.ctx.check_cancelled()?;
                            let first = ci * CHUNK;
                            let end = (first + CHUNK).min(np);
                            let slice = &pts[first..end];
                            let count = slice.len();
                            self.bloch.eval_k_subset(
                                &self.grid, slice, &plain_ks, need_grad, bufs, scratch,
                            );
                            let mut rc: Vec<Vec<R>> =
                                (0..channels).map(|_| vec![R::ZERO; count]).collect();
                            let mut gc: Vec<[Vec<R>; 3]> = (0..channels)
                                .map(|_| {
                                    if gradient {
                                        std::array::from_fn(|_| vec![R::ZERO; count])
                                    } else {
                                        std::array::from_fn(|_| vec![])
                                    }
                                })
                                .collect();
                            let mut tc: Vec<Vec<R>> = (0..channels)
                                .map(|_| if meta { vec![R::ZERO; count] } else { vec![] })
                                .collect();
                            for (bi, (k, ch, c, used, b)) in plain_blocks.iter().enumerate() {
                                let buf = &bufs[k_slot[bi]];
                                let wk = R::constant(self.kpoints[*k].weight);
                                add_density(
                                    (&buf.value, &buf.gradient),
                                    (c, used, &occupations[*b], wk),
                                    sweep,
                                    (&mut rc[*ch], &mut gc[*ch], &mut tc[*ch]),
                                );
                            }
                            Ok((rc, gc, tc))
                        },
                    )
                    .collect();
                for (ci, (rc, gc, tc)) in chunks?.into_iter().enumerate() {
                    let first = ci * CHUNK;
                    let count = rc[0].len();
                    for ch in 0..channels {
                        for i in 0..count {
                            rho_c[ch][first + i] += rc[ch][i];
                        }
                        if gradient {
                            for a in 0..3 {
                                for i in 0..count {
                                    grho_c[ch][a][first + i] += gc[ch][a][i];
                                }
                            }
                        }
                        if meta {
                            for i in 0..count {
                                tau_c[ch][first + i] += tc[ch][i];
                            }
                        }
                    }
                }
            }
        }
        // The density of a state of the space group is the average over its operations (the
        // k-points of the mesh need not all be summed to get a symmetric one).
        let sym = sym_active;
        if let (Some(sym), None) = (sym, wedge_sym) {
            for c in 0..channels {
                average_scalar(sym, &mut rho_c[c]);
                if gradient {
                    average_vector(sym, &mut grho_c[c]);
                }
                if meta {
                    average_scalar(sym, &mut tau_c[c]);
                }
            }
        }
        // `rho_dn(g p) = rho_up(p)`, `grad rho_dn(g p) = S grad rho_up(p)`.
        if let Some(f) = flip {
            let s = f.rotation;
            for (p, &q) in f.perm.iter().enumerate() {
                let q = q as usize;
                rho_c[1][q] = rho_c[0][p];
                if meta {
                    tau_c[1][q] = tau_c[0][p];
                }
                if gradient {
                    for a in 0..3 {
                        grho_c[1][a][q] =
                            (0..3).map(|b| R::constant(s[a][b]) * grho_c[0][b][p]).sum();
                    }
                }
            }
        }
        let rho_sweep: Vec<R> = (0..np)
            .map(|g| rho_c.iter().map(|r| r[g]).fold(R::ZERO, |a, b| a + b))
            .collect();
        let rho: Vec<R> = match wedge_sym {
            Some(s) => expand_scalar(s, &rho_sweep),
            None => rho_sweep.clone(),
        };
        drop(_density_stage);
        // The potentials.
        let (v_map, v_adjoint) = match sym {
            Some(sym) => {
                let v_map = {
                    let _s = self.ctx.stage("crystal scf: hartree");
                    self.es.hartree_sym(&self.grid, sym, &rho)?
                };
                let v_adj = {
                    let _s = self.ctx.stage("crystal scf: hartree adjoint");
                    self.es.hartree_adjoint_sym(&self.grid, sym, &rho)?
                };
                (v_map, v_adj)
            }
            None => {
                let v_map = {
                    let _s = self.ctx.stage("crystal scf: hartree");
                    self.es.hartree(&self.grid, &rho)?
                };
                let v_adj = {
                    let _s = self.ctx.stage("crystal scf: hartree adjoint");
                    self.es.hartree_adjoint(&self.grid, &rho)?
                };
                (v_map, v_adj)
            }
        };
        let mut v_h: Vec<R> = v_map
            .iter()
            .zip(&v_adjoint)
            .map(|(a, b)| (*a + *b) * half)
            .collect();
        let grid_electrons = (0..n).map(|g| self.weight[g] * rho[g]).sum::<R>().report();
        let mut e_h: R = long_sum((0..n).map(|g| self.weight[g] * rho[g] * v_h[g])) * half;
        // A quantum method's fitted integrals: the Coulomb term is the fit's too.
        if self.fit_coulomb {
            let fitted = self.fitted_coulomb(&rho, coefficients, occupations)?;
            v_h = fitted.potential;
            e_h = fitted.energy;
            if let Some(matrix) = fitted.matrix {
                // A functional with no exact exchange has no operator yet to carry it.
                if exchange_operators.is_empty() {
                    let m = self.m();
                    exchange_operators = vec![Matrix::<R>::zeros(m, m); coefficients.len()];
                }
                for operator in &mut exchange_operators {
                    *operator += &matrix;
                }
            }
        }
        let (rho_s, grho_s): (Vec<Vec<R>>, Vec<[Vec<R>; 3]>) = if channels == 1 {
            (
                vec![rho_sweep.iter().map(|r| *r * half).collect()],
                if gradient {
                    vec![std::array::from_fn(|a| {
                        grho_c[0][a].iter().map(|v| *v * half).collect()
                    })]
                } else {
                    vec![]
                },
            )
        } else {
            (
                rho_c.clone(),
                if gradient { grho_c.clone() } else { vec![] },
            )
        };
        let tau_s: Vec<Vec<R>> = if !meta {
            vec![]
        } else if channels == 1 {
            vec![tau_c[0].iter().map(|t| *t * half).collect()]
        } else {
            tau_c.clone()
        };
        // The energy of a representative counts its whole orbit.
        let xc_weight: Vec<R> = match wedge_sym {
            Some(s) => (0..np)
                .map(|i| self.weight[pts[i]] * R::constant(s.mult[i]))
                .collect(),
            None => self.weight.clone(),
        };
        // On the k-mesh route (no wedge) the density was averaged over the group, so
        // its exchange-correlation fields are invariant too: they are evaluated at the
        // irreducible points and carried to the orbits (a spin-flip pair or a nonlocal
        // functional keeps the whole grid).
        let xc_group =
            sym.filter(|_| wedge_sym.is_none() && flip.is_none() && nonlocal_b.is_none());
        let (mut e_xc, mut scalar, mut vector, mut tau_slope, mut eps) = {
            let _s = self.ctx.stage("crystal scf: xc");
            match xc_group {
                Some(s) => {
                    let pick =
                        |f: &[R]| -> Vec<R> { s.irr.iter().map(|&p| f[p as usize]).collect() };
                    let weights: Vec<R> = s
                        .irr
                        .iter()
                        .zip(&s.mult)
                        .map(|(&p, &mult)| self.weight[p as usize] * R::constant(mult))
                        .collect();
                    let rho_w: Vec<Vec<R>> = rho_s.iter().map(|f| pick(f)).collect();
                    let grho_w: Vec<[Vec<R>; 3]> = grho_s
                        .iter()
                        .map(|g| std::array::from_fn(|a| pick(&g[a])))
                        .collect();
                    let tau_w: Vec<Vec<R>> = tau_s.iter().map(|f| pick(f)).collect();
                    let (e, scalar, vector, tau_slope, eps) =
                        xc_fields(&options.functional, &weights, &rho_w, &grho_w, &tau_w)?;
                    (
                        e,
                        scalar.iter().map(|f| expand_scalar(s, f)).collect(),
                        vector.iter().map(|f| expand_vector(s, f)).collect(),
                        tau_slope.iter().map(|f| expand_scalar(s, f)).collect(),
                        expand_scalar(s, &eps),
                    )
                }
                None => xc_fields(&options.functional, &xc_weight, &rho_s, &grho_s, &tau_s)?,
            }
        };
        // The rVV10 pair sum over the lattice images: its energy, its fields and its share of
        // the energy per unit weight.
        let mut total_gradient: Vec<Vec<R>> = vec![];
        if let Some(b) = nonlocal_b {
            let total: Vec<Vec<R>> = (0..3)
                .map(|a| {
                    (0..n)
                        .map(|g| grho_c.iter().map(|c| c[a][g]).sum::<R>())
                        .collect()
                })
                .collect();
            let sigma: Vec<R> = (0..n)
                .map(|g| (0..3).map(|a| total[a][g] * total[a][g]).sum())
                .collect();
            let geo = self.nonlocal_geo(options.nonlocal_reach);
            let nl = nonlocal::evaluate_cached(
                &geo,
                &self.weight,
                (&rho, &sigma),
                (b, R::WEIGHT_CUTOFF),
            );
            e_xc += nl.energy;
            for c in 0..channels {
                for g in 0..n {
                    scalar[c][g] += nl.density[g];
                    for (a, t) in total.iter().enumerate() {
                        vector[c][a][g] += R::constant(2.) * nl.sigma[g] * t[g];
                    }
                }
            }
            for g in 0..n {
                eps[g] += nl.weight_derivative[g];
            }
            total_gradient = total;
        }
        let mut e_solvation = R::ZERO;
        let mut solvation_eval = None;
        if let Some(model) = &options.solvent {
            let ws = if let Some(existing) = self.solvation.get() {
                existing
            } else {
                let created =
                    super::super::solvation::CrystalSolvation::new(&self.grid.cell, model.clone())?;
                let _ = self.solvation.set(created);
                self.solvation.get().unwrap()
            };
            // Build per-k spin-summed AO density matrices D(k) = sum_s f_s C_s(k) C_s(k)^+
            let mut density_k: Vec<Matrix<R>> = (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect();
            for b in 0..blocks {
                let k = nk_of(b);
                let c = &coefficients[b];
                for (i, &f) in occupations[b].iter().enumerate() {
                    if f.mag() > R::constant(1e-14) {
                        let col = c.column(i);
                        density_k[k] +=
                            (col * col.adjoint()) * num_complex::Complex::new(f, R::ZERO);
                    }
                }
            }
            let eval = ws.evaluate_with_forces(
                &self.ctx,
                self,
                &rho,
                &density_k,
                mandacaru_periodic::solvation::REACTION_TOLERANCE,
                solvation_forces,
            )?;
            e_solvation = R::constant(eval.state.e_total);
            for c in 0..channels {
                for g in 0..np {
                    scalar[c][g] += R::constant(eval.v_solv_atom[pts[g]]);
                }
            }
            solvation_eval = Some(eval);
        }
        let v_eff: Vec<Vec<R>> = (0..channels)
            .map(|c| {
                (0..np)
                    .map(|g| (v_h[pts[g]] + scalar[c][g]) * share[g])
                    .collect()
            })
            .collect();
        let field: Vec<Option<[Vec<R>; 3]>> = (0..channels)
            .map(|c| {
                gradient.then(|| {
                    std::array::from_fn(|a| (0..np).map(|g| vector[c][a][g] * share[g]).collect())
                })
            })
            .collect();
        // The energy of the density just diagonalized: Tr[D * T] and Tr[D * V_nuc] via BLAS
        // `cx_density_matrix` (`O(m^2)` trace instead of `O(n_occ * m^2)` scalar matvecs).
        let (mut e_kin, mut e_en) = (R::ZERO, R::ZERO);
        for b in 0..summed {
            let k = nk_of(b);
            let wk = R::constant(self.kpoints[k].weight);
            let d_mat = crate::scf::linalg::cx_density_matrix(&coefficients[b], &occupations[b]);
            let t_mat = &self.kinetic[k];
            let v_mat = &self.nuclear[k];
            let mut tr_t = R::ZERO;
            let mut tr_v = R::ZERO;
            for ((d_el, t_el), v_el) in d_mat.iter().zip(t_mat.iter()).zip(v_mat.iter()) {
                // Both `D` and `T`/`V` are Hermitian, so Re(Tr(D * H)) = sum_{i,j} Re(D_ij^* H_ij).
                tr_t += d_el.re * t_el.re + d_el.im * t_el.im;
                tr_v += d_el.re * v_el.re + d_el.im * v_el.im;
            }
            e_kin += wk * tr_t;
            e_en += wk * tr_v;
        }
        // The kinetic and nuclear energies of the two channels are equal in a flip-symmetric state.
        if flip.is_some() {
            e_kin *= R::constant(2.);
            e_en *= R::constant(2.);
        }
        // The `+U` shells: the occupations of the Loewdin shells, the energy and the potential
        // each block receives.
        let (mut e_hubbard, mut hubbard_n, mut hubbard_v) = (R::ZERO, vec![], vec![]);
        if self.has_hubbard() {
            hubbard_n = self.hubbard_occupations(coefficients, occupations, channels, exact);
            let shifts = self.hubbard_shifts(&options.hubbard_shift);
            (e_hubbard, hubbard_v) = self.hubbard_potentials(&hubbard_n, &shifts)?;
        }
        let tau_w: Vec<Vec<R>> = if meta {
            (0..channels)
                .map(|c| (0..np).map(|g| half * tau_slope[c][g] * share[g]).collect())
                .collect()
        } else {
            vec![]
        };
        let dv_damp_grid: Option<Vec<R>> = precond.and_then(|pre| {
            let _s = self.ctx.stage("crystal scf: preconditioner potential");
            self.compute_precond_potential(
                pre,
                options,
                &rho,
                coefficients,
                (channels, degeneracy),
                flip,
            )
        });
        let mut kerker_shift: Option<Vec<Matrix<R>>> = None;
        let mut precond_dv_rms = 0.0_f64;
        let mut precond_folded = false;

        let plain_fock_blks: Vec<(usize, usize, usize)> = (0..summed)
            .filter(|&blk| kgroups[nk_of(blk)].is_none())
            .map(|blk| (blk, nk_of(blk), blk / nk))
            .collect();
        let mut plain_acc: Vec<Matrix<R>> = (0..plain_fock_blks.len())
            .map(|_| Matrix::<R>::zeros(m, m))
            .collect();
        let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
        if !plain_fock_blks.is_empty() {
            let _s = self.ctx.stage("crystal scf: fock");
            if let Some((_, rs)) = rs_wedge {
                // Fold `-dv_damp` directly into `v_eff` so preconditioned SCF executes ONE Fock
                // DGEMM per spin channel instead of TWO (eliminates the entire `shift_irr` pass).
                // `dv_damp -> 0` linearly as `rho -> rho_in`, so the fixed point is identical;
                // `precond_dv_rms` lets `solve_state_inner` verify/polish with an unshifted pass.
                let v_eff_folded: Option<Vec<Vec<R>>> = dv_damp_grid.as_ref().map(|dv| {
                    let mut sum_w = 0.0_f64;
                    let mut sum_w_dv2 = 0.0_f64;
                    for g in 0..np {
                        let wg = share[g].report();
                        let dvg = dv[pts[g]].report();
                        sum_w += wg;
                        sum_w_dv2 += wg * dvg * dvg;
                    }
                    if sum_w > 0.0 {
                        precond_dv_rms = (sum_w_dv2 / sum_w).sqrt();
                    }
                    precond_folded = true;
                    (0..channels)
                        .map(|ch| {
                            (0..np)
                                .map(|g| v_eff[ch][g] - dv[pts[g]] * share[g])
                                .collect()
                        })
                        .collect()
                });
                let v_src: &[Vec<R>] = v_eff_folded.as_deref().unwrap_or(&v_eff);
                let mut by_channel: Vec<Vec<Matrix<R>>> = Vec::with_capacity(channels);
                for ch in 0..channels {
                    let tw = meta.then(|| tau_w[ch].as_slice());
                    by_channel.push(rs.fock_matrices_from_wedge(
                        &v_src[ch],
                        field[ch].as_ref(),
                        tw,
                    ));
                }
                for (pos, &(_, k, ch)) in plain_fock_blks.iter().enumerate() {
                    plain_acc[pos] = by_channel[ch][k].clone();
                }
            } else if self.bloch.fast_cache() && wedge.is_none() {
                let ones = vec![R::ONE; np];
                for (pos, &(_, k, ch)) in plain_fock_blks.iter().enumerate() {
                    let bl = self.bloch_k(k);
                    let mut f = Cx::cross_in(&self.ctx, &bl.value, &bl.value, &v_eff[ch]);
                    if let Some(u) = &field[ch] {
                        let grad = Cx::combine(&bl.gradient, u);
                        let cross = Cx::cross_in(&self.ctx, &bl.value, &grad, &ones);
                        f += &cross + cross.adjoint();
                    }
                    if meta {
                        for ax in 0..3 {
                            f += Cx::cross_in(
                                &self.ctx,
                                &bl.gradient[ax],
                                &bl.gradient[ax],
                                &tau_w[ch],
                            );
                        }
                    }
                    plain_acc[pos] = f;
                }
            } else {
                let mut fock_ks: Vec<usize> = plain_fock_blks.iter().map(|&(_, k, _)| k).collect();
                fock_ks.sort_unstable();
                fock_ks.dedup();
                let k_slot: Vec<usize> = plain_fock_blks
                    .iter()
                    .map(|&(_, k, _)| fock_ks.binary_search(&k).unwrap())
                    .collect();
                let n_chunks = np.div_ceil(CHUNK);
                let n_blks = plain_fock_blks.len();
                let ones = [R::ONE; CHUNK];
                let acc_bytes = n_blks * m * m * std::mem::size_of::<num_complex::Complex<R>>();
                let reduced = parallel_range_try_reduce(
                    n_chunks,
                    acc_bytes,
                    self.ctx.memory_limit(),
                    || {
                        (
                            (0..n_blks)
                                .map(|_| Matrix::<R>::zeros(m, m))
                                .collect::<Vec<_>>(),
                            (
                                Vec::<Bloch<R>>::new(),
                                Vec::<(usize, [R; 4])>::with_capacity(m),
                            ),
                        )
                    },
                    |acc, (bufs, scratch), ci| {
                        self.ctx.check_cancelled()?;
                        let first = ci * CHUNK;
                        let end = (first + CHUNK).min(np);
                        let slice = &pts[first..end];
                        let count = slice.len();
                        self.bloch
                            .eval_k_subset(&self.grid, slice, &fock_ks, need_grad, bufs, scratch);
                        let ones_slice = &ones[..count];
                        for (pos, &(_, _, ch)) in plain_fock_blks.iter().enumerate() {
                            let buf = &bufs[k_slot[pos]];
                            let mut f = Cx::cross(&buf.value, &buf.value, &v_eff[ch][first..end]);
                            if let Some(u) = &field[ch] {
                                let grad = Cx::combine_slices(
                                    &buf.gradient,
                                    [&u[0][first..end], &u[1][first..end], &u[2][first..end]],
                                );
                                let cross = Cx::cross(&buf.value, &grad, ones_slice);
                                f += &cross + cross.adjoint();
                            }
                            if meta {
                                let w = &tau_w[ch][first..end];
                                for ax in 0..3 {
                                    f += Cx::cross(&buf.gradient[ax], &buf.gradient[ax], w);
                                }
                            }
                            acc[pos] += f;
                        }
                        Ok(())
                    },
                    |a, b| {
                        for (dst, src) in a.iter_mut().zip(b) {
                            *dst += src;
                        }
                    },
                )?;
                plain_acc = reduced;
            }
        }
        if !precond_folded && kerker_shift.is_none() {
            if let Some(ref dv) = dv_damp_grid {
                let _s = self.ctx.stage("crystal scf: preconditioner");
                kerker_shift = Some(self.potential_matrices(dv));
            }
        }
        // The part of the solvation potential that acts on the box-sampled density.
        let box_fock: Vec<Matrix<R>> = match (&solvation_eval, self.solvation.get()) {
            (Some(eval), Some(ws)) => (0..nk)
                .map(|k| ws.box_fock(k, &eval.box_potential))
                .collect::<Result<_>>()?,
            _ => vec![],
        };
        let mut plain_pos = 0usize;
        let mut next = Vec::with_capacity(summed);
        for blk in 0..summed {
            let (k, ch) = (nk_of(blk), blk / nk);
            self.collinear_sweep_points.fetch_add(
                kgroups[k].map_or(np, |kg| kg.points.len()),
                std::sync::atomic::Ordering::Relaxed,
            );
            if let Some(kg) = kgroups[k] {
                // The block on the points irreducible under the little group of its k-point.
                let pk = &kg.points;
                let npk = pk.len();
                let n_chunks = npk.div_ceil(CHUNK);
                let mut f = Matrix::<R>::zeros(m, m);
                for base in (0..n_chunks).step_by(batch) {
                    self.ctx.check_cancelled()?;
                    let stop = (base + batch).min(n_chunks);
                    let partials: Vec<Matrix<R>> = (base..stop)
                        .into_par_iter()
                        .map(|ci| {
                            let first = ci * CHUNK;
                            let end = (first + CHUNK).min(npk);
                            let slice = &pk[first..end];
                            let count = slice.len();
                            let bch = self.bloch.chunk(&self.grid, k, slice, need_grad);
                            let v: Vec<R> = (0..count)
                                .map(|i| {
                                    let p = slice[i];
                                    (v_h[p] + scalar[ch][p]) * kg.share[first + i]
                                })
                                .collect();
                            let mut f = Cx::cross(&bch.value, &bch.value, &v);
                            if gradient {
                                let ones = vec![R::ONE; count];
                                let u: [Vec<R>; 3] = std::array::from_fn(|a| {
                                    (0..count)
                                        .map(|i| vector[ch][a][slice[i]] * kg.share[first + i])
                                        .collect()
                                });
                                let grad = Cx::combine(&bch.gradient, &u);
                                let cross = Cx::cross(&bch.value, &grad, &ones);
                                f += &cross + cross.adjoint();
                            }
                            if meta {
                                let w: Vec<R> = (0..count)
                                    .map(|i| half * tau_slope[ch][slice[i]] * kg.share[first + i])
                                    .collect();
                                for ax in 0..3 {
                                    f += Cx::cross(&bch.gradient[ax], &bch.gradient[ax], &w);
                                }
                            }
                            f
                        })
                        .collect();
                    for part in partials {
                        f += part;
                    }
                }
                let mut done = Matrix::<R>::zeros(m, m);
                for u in &kg.orbital {
                    done += u * &f * u.adjoint();
                }
                let mut f = &self.kinetic[k] + &self.nuclear[k] + done;
                if !exchange_operators.is_empty() {
                    f += &exchange_operators[blk];
                }
                if !hubbard_v.is_empty() {
                    f += self.hubbard_fock(k, &hubbard_v[ch]);
                }
                if let Some(v) = box_fock.get(k) {
                    f += v;
                }
                next.push(hermitian(&f));
                continue;
            }
            let mut f = std::mem::replace(&mut plain_acc[plain_pos], Matrix::<R>::zeros(0, 0));
            plain_pos += 1;
            if let Some((_, lifts)) = &wedge {
                let mut done = Matrix::<R>::zeros(m, m);
                for u in lifts {
                    done += u * &f * u.adjoint();
                }
                f = &self.kinetic[k] + &self.nuclear[k] + done;
            } else {
                f += &self.kinetic[k] + &self.nuclear[k];
            }
            if !exchange_operators.is_empty() {
                f += &exchange_operators[blk];
            }
            if !hubbard_v.is_empty() {
                f += self.hubbard_fock(k, &hubbard_v[ch]);
            }
            if let Some(v) = box_fock.get(k) {
                f += v;
            }
            next.push(hermitian(&f));
        }
        if let Some(f) = flip {
            let down = f.matrices(&next);
            next.extend(down.iter().map(hermitian));
        }

        // The fields of the representatives go to every point of their orbits.
        if let Some(s) = wedge_sym {
            scalar = scalar.iter().map(|f| expand_scalar(s, f)).collect();
            tau_slope = tau_slope.iter().map(|f| expand_scalar(s, f)).collect();
            eps = expand_scalar(s, &eps);
            vector = vector.iter().map(|f| expand_vector(s, f)).collect();
        }

        Ok(Pass {
            next,
            kerker_shift,
            precond_dv_rms,
            rho,
            v_h,
            scalar,
            vector,
            tau_slope,
            eps,
            total_gradient,
            e_h,
            e_xc,
            e_exact,
            e_kin,
            e_en,
            e_hubbard,
            hubbard_n,
            grid_electrons,
            e_solvation,
            solvation_eval,
        })
    }
}

/// The density, its gradient and the kinetic density of the used bands of one block at the
/// points of the tables, added to the accumulators.
pub(super) fn add_density<R: MolecularReal>(
    (value, derivative): (&Cx<R>, &[Cx<R>; 3]),
    (c, used, occupation, wk): (&DMatrix<num_complex::Complex<R>>, &[usize], &[R], R),
    (gradient, meta): (bool, bool),
    (rho, grho, tau): (&mut [R], &mut [Vec<R>; 3], &mut [R]),
) {
    let np = rho.len();
    let (pr, pi) = value.bands(c);
    for (i, &band) in used.iter().enumerate() {
        let f = wk * occupation[band];
        for g in 0..np {
            rho[g] += f * (pr[(g, i)] * pr[(g, i)] + pi[(g, i)] * pi[(g, i)]);
        }
    }
    if gradient {
        for ax in 0..3 {
            let (dr, di) = derivative[ax].bands(c);
            for (i, &band) in used.iter().enumerate() {
                let f = wk * occupation[band] * R::constant(2.);
                for g in 0..np {
                    grho[ax][g] += f * (pr[(g, i)] * dr[(g, i)] + pi[(g, i)] * di[(g, i)]);
                    if meta {
                        tau[g] += f
                            * R::constant(0.25)
                            * (dr[(g, i)] * dr[(g, i)] + di[(g, i)] * di[(g, i)]);
                    }
                }
            }
        }
    }
}

/// A scalar field of the group invariant state from its values at the irreducible points to
/// every point of the grid: `f(g p) = f(p)`.
pub(super) fn expand_scalar<R: MolecularReal>(sym: &Symmetric, f: &[R]) -> Vec<R> {
    let mut out = vec![R::ZERO; sym.perm[0].len()];
    for perm in &sym.perm {
        for (i, &p) in sym.irr.iter().enumerate() {
            out[perm[p as usize] as usize] = f[i];
        }
    }
    out
}

/// A gradient-like field from the irreducible points to the grid: `f(g p) = S_g f(p)`.
pub(super) fn expand_vector<R: MolecularReal>(sym: &Symmetric, f: &[Vec<R>; 3]) -> [Vec<R>; 3] {
    let n = sym.perm[0].len();
    let mut out: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
    for (perm, s) in sym.perm.iter().zip(&sym.rotations) {
        for (i, &p) in sym.irr.iter().enumerate() {
            let q = perm[p as usize] as usize;
            for a in 0..3 {
                out[a][q] = (0..3).map(|b| R::constant(s[a][b]) * f[b][i]).sum();
            }
        }
    }
    out
}

impl<R: MolecularReal> Solid<R> {
    /// The group and the lifts of its operations on the Bloch sums when the sweeps of a state may
    /// run on the irreducible points: one k-point at Gamma, no antiunitary operation, and every
    /// block's density matrix invariant under the lifts (a partly filled degenerate shell that
    /// breaks the group fails it, and the whole grid is swept).
    fn wedge_lifts(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
    ) -> Option<(&Symmetric, Vec<Matrix<R>>)> {
        let (sym, shells) = (self.sym.as_ref()?, self.lift_shells.as_ref()?);
        if sym.len() < 2
            || self.kpoints.len() != 1
            || sym.reversal.iter().any(|&r| r)
            || self.kpoints[0].fraction.iter().any(|f| f.abs() > 1e-12)
        {
            return None;
        }
        let m = self.m();
        let lifts: Vec<Matrix<R>> = (0..sym.len())
            .map(|g| self.orbital_lift(shells, 0, g))
            .collect();
        for (c, occ) in coefficients.iter().zip(occupations) {
            let mut p = Matrix::<R>::zeros(m, m);
            for i in self.used_bands(occ) {
                p += c.column(i)
                    * c.column(i).adjoint()
                    * num_complex::Complex::new(occ[i], R::ZERO);
            }
            let biggest = |a: &Matrix<R>| {
                a.iter()
                    .map(|z| z.re.hyp(z.im))
                    .fold(R::ZERO, |x, y| if y > x { y } else { x })
            };
            let limit = R::constant(1e-9).larger(R::constant(1e3) * R::EPS) * biggest(&p);
            for u in &lifts {
                if biggest(&(u * &p * u.adjoint() - &p)) > limit {
                    return None;
                }
            }
        }
        Some((sym, lifts))
    }

    /// Projects a real scalar grid potential `v_grid` (length `self.grid.len()`) onto the AO Bloch
    /// basis `<phi_k | v_grid | phi_k>` for every irreducible k-point `0..self.kpoints.len()`.
    pub(super) fn potential_matrices(&self, v_grid: &[R]) -> Vec<Matrix<R>> {
        let m = self.m();
        let n = self.grid.len();
        let nk = self.kpoints.len();
        if let Some(rs) = &self.realspace {
            if rs.is_plain() {
                return rs.potential_matrices(v_grid, None);
            } else if let Some(sym) = &self.sym {
                let step = (n / 16).max(1);
                let max_v = v_grid
                    .iter()
                    .step_by(step)
                    .map(|v| v.mag())
                    .fold(R::ONE, |a, b| if b > a { b } else { a });
                let tol = R::constant(1e-8) * max_v;
                let invariant = (0..n).step_by(step).all(|p| {
                    let vp = v_grid[p];
                    sym.perm
                        .iter()
                        .all(|perm| (v_grid[perm[p] as usize] - vp).mag() <= tol)
                });
                if invariant {
                    return rs.potential_matrices(v_grid, Some(sym));
                }
            }
        }
        let weighted: Vec<R> = (0..n).map(|g| v_grid[g] * self.weight[g]).collect();
        if self.bloch.fast_cache() {
            return (0..nk)
                .map(|k| {
                    let bl = self.bloch_k(k);
                    hermitian(&Cx::cross_in(&self.ctx, &bl.value, &bl.value, &weighted))
                })
                .collect();
        }
        let n_chunks = n.div_ceil(CHUNK);
        let pts: Vec<usize> = (0..n).collect();
        let all_ks: Vec<usize> = (0..nk).collect();
        let acc_bytes = nk * m * m * std::mem::size_of::<num_complex::Complex<R>>();
        let mut out: Vec<Matrix<R>> = parallel_range_reduce(
            n_chunks,
            acc_bytes,
            self.ctx.memory_limit(),
            || {
                (
                    (0..nk)
                        .map(|_| Matrix::<R>::zeros(m, m))
                        .collect::<Vec<_>>(),
                    (
                        Vec::<Bloch<R>>::new(),
                        Vec::<(usize, [R; 4])>::with_capacity(m),
                    ),
                )
            },
            |acc, (bufs, scratch), ci| {
                let first = ci * CHUNK;
                let end = (first + CHUNK).min(n);
                let slice = &pts[first..end];
                self.bloch
                    .eval_k_subset(&self.grid, slice, &all_ks, false, bufs, scratch);
                let w_slice = &weighted[first..end];
                for (k, buf) in bufs.iter().enumerate() {
                    acc[k] += Cx::cross(&buf.value, &buf.value, w_slice);
                }
            },
            |a, b| {
                for (dst, src) in a.iter_mut().zip(b) {
                    *dst += src;
                }
            },
        );
        for mat in &mut out {
            *mat = hermitian(mat);
        }
        out
    }

    /// Evaluates the Fermi-level local density of states on the periodic grid:
    /// `LDOS(r) = sum_{s,k,n} w_k g_s * max(-f'((e_{s,k,n} - mu_s) / sigma) / sigma, 0) * |psi(r)|^2`.
    /// Sweeps only frontier bands with non-negligible Fermi derivative (`> 1e-10`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ldos_grid(
        &self,
        coefficients: &[Matrix<R>],
        eigenvalues: &[Vec<R>],
        mus: &[R],
        scheme: mandacaru_math::smearing::Smearing,
        smearing: f64,
        degeneracy: f64,
        channels: usize,
    ) -> Vec<R> {
        let n = self.grid.len();
        if smearing <= 0.0 || coefficients.is_empty() {
            return vec![R::ZERO; n];
        }
        let m = self.m();
        let nk = self.kpoints.len();
        let blocks = channels * nk;
        let inv_sigma = 1.0 / smearing;
        // Fast O(1)-in-nk real-space cache path (on `sym.irr` when symmetric, or full grid for P1).
        if let Some(rs) = &self.realspace {
            if self.flip.is_none()
                && (rs.is_plain() || self.sym.is_some())
                && coefficients.len() >= blocks
            {
                let mut ldos_occ: Vec<Vec<R>> = Vec::with_capacity(blocks);
                let mut any = false;
                for b in 0..blocks {
                    let ch = b / nk;
                    let mu_c = mus[ch].report();
                    let row: Vec<R> = eigenvalues[b]
                        .iter()
                        .map(|ev| {
                            let x = (ev.report() - mu_c) * inv_sigma;
                            if x.abs() > 30.0 {
                                R::ZERO
                            } else {
                                let df = (-scheme.slope(x) * inv_sigma).max(0.0);
                                let w = degeneracy * df;
                                if w > 1e-10 {
                                    any = true;
                                    R::constant(w)
                                } else {
                                    R::ZERO
                                }
                            }
                        })
                        .collect();
                    ldos_occ.push(row);
                }
                if !any {
                    return vec![R::ZERO; n];
                }
                let out_len = if rs.is_plain() {
                    n
                } else {
                    self.sym.as_ref().unwrap().irr.len()
                };
                let mut ldos_vals = vec![R::ZERO; out_len];
                for ch in 0..channels {
                    let d_sym = rs.density_from_k(
                        &coefficients[ch * nk..(ch + 1) * nk],
                        &ldos_occ[ch * nk..(ch + 1) * nk],
                        &self.kpoints,
                    );
                    let (vals, _, _) = rs.eval_density_wedge(&d_sym, false, false);
                    for (dst, v) in ldos_vals.iter_mut().zip(vals) {
                        *dst += v;
                    }
                }
                return if rs.is_plain() {
                    ldos_vals
                } else {
                    expand_scalar(self.sym.as_ref().unwrap(), &ldos_vals)
                };
            }
        }
        let mut active: Vec<(usize, DMatrix<R>, DMatrix<R>, Vec<R>)> = vec![];
        for b in 0..blocks.min(coefficients.len()) {
            let k = b % nk;
            let ch = b / nk;
            let mu_c = mus[ch].report();
            let wk = self.kpoints[k].weight;
            let mut cols: Vec<usize> = vec![];
            let mut wts: Vec<R> = vec![];
            for (i, ev) in eigenvalues[b].iter().enumerate() {
                let x = (ev.report() - mu_c) * inv_sigma;
                if x.abs() > 30.0 {
                    continue;
                }
                let df = (-scheme.slope(x) * inv_sigma).max(0.0);
                let weight = wk * degeneracy * df;
                if weight > 1e-10 {
                    cols.push(i);
                    wts.push(R::constant(weight));
                }
            }
            if !cols.is_empty() {
                let cr_t = DMatrix::from_fn(cols.len(), m, |j, a| coefficients[b][(a, cols[j])].re);
                let ci_t = DMatrix::from_fn(cols.len(), m, |j, a| coefficients[b][(a, cols[j])].im);
                active.push((k, cr_t, ci_t, wts));
            }
        }
        if active.is_empty() {
            return vec![R::ZERO; n];
        }
        let mut out = vec![R::ZERO; n];
        let n_chunks = n.div_ceil(CHUNK);
        let pts: Vec<usize> = (0..n).collect();
        let chunk_vals: Vec<Vec<R>> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let first = ci * CHUNK;
                let end = (first + CHUNK).min(n);
                let slice = &pts[first..end];
                let real = self.bloch.eval_real(&self.grid, slice, false);
                let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                let mut acc = vec![R::ZERO; slice.len()];
                for (k, cr_t, ci_t, wts) in &active {
                    self.bloch.project_k(&real, *k, &mut buf);
                    let (psi_re, psi_im) = match &buf.value.im {
                        Some(v_im) => (
                            mandacaru_math::gemm::real_product(cr_t, &buf.value.re)
                                - mandacaru_math::gemm::real_product(ci_t, v_im),
                            mandacaru_math::gemm::real_product(cr_t, v_im)
                                + mandacaru_math::gemm::real_product(ci_t, &buf.value.re),
                        ),
                        None => (
                            mandacaru_math::gemm::real_product(cr_t, &buf.value.re),
                            mandacaru_math::gemm::real_product(ci_t, &buf.value.re),
                        ),
                    };
                    for (j, &wt) in wts.iter().enumerate() {
                        for g in 0..slice.len() {
                            let re = psi_re[(j, g)];
                            let im = psi_im[(j, g)];
                            acc[g] += wt * (re * re + im * im);
                        }
                    }
                }
                acc
            })
            .collect();
        for (ci, chunk) in chunk_vals.into_iter().enumerate() {
            let first = ci * CHUNK;
            out[first..first + chunk.len()].copy_from_slice(&chunk);
        }
        out
    }

    /// Density-matrix-driven Gamma-point Fock build for PEXSI: evaluates `rho`, `grad rho`, `tau`,
    /// Hartree, XC, kinetic/nuclear energies, and the next AO Fock matrices directly from real
    /// symmetric AO density matrices `ao_densities` (`[channel]`), requiring zero eigenvectors `C`
    /// and zero dense Loewdin orthogonalization.
    pub(super) fn fock_pass_from_density(
        &self,
        options: &Options,
        ao_densities: &[DMatrix<R>],
        channels: usize,
        precond: Option<&PrecondRequest<'_, R>>,
    ) -> Result<Pass<R>> {
        self.ctx.check_cancelled()?;
        let definition = mandacaru_models::functional(&options.functional)?;
        let nonlocal_b = definition.nonlocal_b;
        let kind = definition.semilocal;
        let gradient = kind.gradient();
        let meta = kind.meta();
        let need_grad = gradient || meta;
        let m = self.m();
        let n = self.grid.len();
        let half = R::constant(0.5);
        let two = R::constant(2.0);

        let rs_active = self.realspace.as_ref().filter(|_| nonlocal_b.is_none());
        let wedge_sym =
            rs_active.and_then(|rs| (!rs.is_plain()).then_some(self.sym.as_ref()).flatten());
        let pts: Vec<usize> = match wedge_sym {
            Some(s) => s.irr.iter().map(|&p| p as usize).collect(),
            None => (0..n).collect(),
        };
        let np = pts.len();
        let share: Vec<R> = match wedge_sym {
            Some(s) => (0..np)
                .map(|i| self.weight[pts[i]] * R::constant(s.mult[i] / s.len() as f64))
                .collect(),
            None => self.weight.clone(),
        };

        let (rho_c, grho_c, tau_c) = {
            let _density_stage = self.ctx.stage("crystal scf: density");
            if let Some(rs) = rs_active {
                let mut rc_all = Vec::with_capacity(channels);
                let mut gc_all = Vec::with_capacity(channels);
                let mut tc_all = Vec::with_capacity(channels);
                for ch in 0..channels {
                    let d_sym = rs.density_from_real_gamma(&ao_densities[ch]);
                    let (r, g, t) = rs.eval_density_wedge(&d_sym, gradient, meta);
                    rc_all.push(r);
                    gc_all.push(g);
                    tc_all.push(t);
                }
                (rc_all, gc_all, tc_all)
            } else {
                let n_chunks = np.div_ceil(CHUNK);
                let chunk_results: Vec<(Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>)> = (0
                    ..n_chunks)
                    .into_par_iter()
                    .map(|ci| {
                        let first = ci * CHUNK;
                        let end = (first + CHUNK).min(np);
                        let slice = &pts[first..end];
                        let count = slice.len();
                        let bch = self.bloch.chunk(&self.grid, 0, slice, need_grad);
                        let phi = &bch.value.re;
                        let mut rc: Vec<Vec<R>> =
                            (0..channels).map(|_| vec![R::ZERO; count]).collect();
                        let mut gc: Vec<[Vec<R>; 3]> = (0..channels)
                            .map(|_| {
                                std::array::from_fn(|_| {
                                    vec![R::ZERO; if gradient { count } else { 0 }]
                                })
                            })
                            .collect();
                        let mut tc: Vec<Vec<R>> = (0..channels)
                            .map(|_| vec![R::ZERO; if meta { count } else { 0 }])
                            .collect();
                        for ch in 0..channels {
                            let p = &ao_densities[ch];
                            let p_phi = mandacaru_math::gemm::real_product(p, phi);
                            for g in 0..count {
                                let mut val = R::ZERO;
                                for mu in 0..m {
                                    val += phi[(mu, g)] * p_phi[(mu, g)];
                                }
                                rc[ch][g] = val;
                            }
                            if gradient {
                                for ax in 0..3 {
                                    let dphi = &bch.gradient[ax].re;
                                    for g in 0..count {
                                        let mut val = R::ZERO;
                                        for mu in 0..m {
                                            val += dphi[(mu, g)] * p_phi[(mu, g)];
                                        }
                                        gc[ch][ax][g] = two * val;
                                    }
                                }
                            }
                            if meta {
                                for ax in 0..3 {
                                    let dphi = &bch.gradient[ax].re;
                                    let p_dphi = mandacaru_math::gemm::real_product(p, dphi);
                                    for g in 0..count {
                                        let mut val = R::ZERO;
                                        for mu in 0..m {
                                            val += dphi[(mu, g)] * p_dphi[(mu, g)];
                                        }
                                        tc[ch][g] += half * val;
                                    }
                                }
                            }
                        }
                        (rc, gc, tc)
                    })
                    .collect();

                let mut rho_c: Vec<Vec<R>> =
                    (0..channels).map(|_| Vec::with_capacity(np)).collect();
                let mut grho_c: Vec<[Vec<R>; 3]> = (0..channels)
                    .map(|_| {
                        std::array::from_fn(|_| Vec::with_capacity(if gradient { np } else { 0 }))
                    })
                    .collect();
                let mut tau_c: Vec<Vec<R>> = (0..channels)
                    .map(|_| Vec::with_capacity(if meta { np } else { 0 }))
                    .collect();
                for (rc, gc, tc) in chunk_results {
                    for ch in 0..channels {
                        rho_c[ch].extend_from_slice(&rc[ch]);
                        if gradient {
                            for ax in 0..3 {
                                grho_c[ch][ax].extend_from_slice(&gc[ch][ax]);
                            }
                        }
                        if meta {
                            tau_c[ch].extend_from_slice(&tc[ch]);
                        }
                    }
                }
                (rho_c, grho_c, tau_c)
            }
        };

        let rho_sweep: Vec<R> = if channels == 1 {
            rho_c[0].clone()
        } else {
            (0..np).map(|g| rho_c[0][g] + rho_c[1][g]).collect()
        };
        let rho: Vec<R> = match wedge_sym {
            Some(s) => expand_scalar(s, &rho_sweep),
            None => rho_sweep.clone(),
        };
        let grid_electrons = long_sum((0..n).map(|g| self.weight[g] * rho[g])).report();

        let (v_map, v_adjoint) = match wedge_sym {
            Some(sym) => {
                let vm = {
                    let _s = self.ctx.stage("crystal scf: hartree");
                    self.es.hartree_sym(&self.grid, sym, &rho)?
                };
                let va = {
                    let _s = self.ctx.stage("crystal scf: hartree adjoint");
                    self.es.hartree_adjoint_sym(&self.grid, sym, &rho)?
                };
                (vm, va)
            }
            None => {
                let vm = {
                    let _s = self.ctx.stage("crystal scf: hartree");
                    self.es.hartree(&self.grid, &rho)?
                };
                let va = {
                    let _s = self.ctx.stage("crystal scf: hartree adjoint");
                    self.es.hartree_adjoint(&self.grid, &rho)?
                };
                (vm, va)
            }
        };
        let v_h: Vec<R> = v_map
            .iter()
            .zip(&v_adjoint)
            .map(|(a, b)| (*a + *b) * half)
            .collect();
        let e_h = half * long_sum((0..n).map(|g| self.weight[g] * rho[g] * v_h[g]));
        let (rho_s, grho_s): (Vec<Vec<R>>, Vec<[Vec<R>; 3]>) = if channels == 1 {
            (
                vec![rho_c[0].iter().map(|r| *r * half).collect()],
                if gradient {
                    vec![std::array::from_fn(|a| {
                        grho_c[0][a].iter().map(|v| *v * half).collect()
                    })]
                } else {
                    vec![]
                },
            )
        } else {
            (
                rho_c.clone(),
                if gradient { grho_c.clone() } else { vec![] },
            )
        };
        let tau_s: Vec<Vec<R>> = if !meta {
            vec![]
        } else if channels == 1 {
            vec![tau_c[0].iter().map(|t| *t * half).collect()]
        } else {
            tau_c.clone()
        };
        let xc_weight: Vec<R> = match wedge_sym {
            Some(s) => (0..np)
                .map(|i| self.weight[pts[i]] * R::constant(s.mult[i]))
                .collect(),
            None => self.weight.clone(),
        };
        let (mut e_xc, mut scalar, mut vector, mut tau_slope, mut eps) = {
            let _s = self.ctx.stage("crystal scf: xc");
            xc_fields(&options.functional, &xc_weight, &rho_s, &grho_s, &tau_s)?
        };

        let mut total_gradient: Vec<Vec<R>> = vec![];
        if let Some(b) = nonlocal_b {
            let total: Vec<Vec<R>> = (0..3)
                .map(|a| {
                    (0..n)
                        .map(|g| grho_c.iter().map(|c| c[a][g]).sum::<R>())
                        .collect()
                })
                .collect();
            let sigma: Vec<R> = (0..n)
                .map(|g| (0..3).map(|a| total[a][g] * total[a][g]).sum())
                .collect();
            let geo = self.nonlocal_geo(options.nonlocal_reach);
            let nl = nonlocal::evaluate_cached(
                &geo,
                &self.weight,
                (&rho, &sigma),
                (b, R::WEIGHT_CUTOFF),
            );
            e_xc += nl.energy;
            for c in 0..channels {
                for g in 0..n {
                    scalar[c][g] += nl.density[g];
                    for (a, t) in total.iter().enumerate() {
                        vector[c][a][g] += two * nl.sigma[g] * t[g];
                    }
                }
            }
            for g in 0..n {
                eps[g] += nl.weight_derivative[g];
            }
            total_gradient = total;
        }

        // Exact one-body energies from AO density traces: Tr[P T(0)], Tr[P V_nuc(0)].
        let (mut e_kin, mut e_en) = (R::ZERO, R::ZERO);
        for ch in 0..channels {
            let p = &ao_densities[ch];
            for j in 0..m {
                for i in 0..m {
                    let pij = p[(i, j)];
                    e_kin += pij * self.kinetic[0][(i, j)].re;
                    e_en += pij * self.nuclear[0][(i, j)].re;
                }
            }
        }

        let v_eff: Vec<Vec<R>> = (0..channels)
            .map(|c| {
                (0..np)
                    .map(|g| (v_h[pts[g]] + scalar[c][g]) * share[g])
                    .collect()
            })
            .collect();
        let field: Vec<Option<[Vec<R>; 3]>> = (0..channels)
            .map(|c| {
                gradient.then(|| {
                    std::array::from_fn(|a| (0..np).map(|g| vector[c][a][g] * share[g]).collect())
                })
            })
            .collect();
        let tau_w: Vec<Vec<R>> = if meta {
            (0..channels)
                .map(|c| (0..np).map(|g| half * tau_slope[c][g] * share[g]).collect())
                .collect()
        } else {
            vec![]
        };

        let dv_damp_grid: Option<Vec<R>> = precond.and_then(|pre| {
            let _s = self.ctx.stage("crystal scf: preconditioner potential");
            self.compute_precond_potential(pre, options, &rho, &[], (channels, 1.0), None)
        });
        let mut kerker_shift: Option<Vec<Matrix<R>>> = None;
        let mut precond_dv_rms = 0.0_f64;
        let mut precond_folded = false;

        let mut next: Vec<Matrix<R>> = {
            let _s = self.ctx.stage("crystal scf: fock");
            if let Some(rs) = rs_active {
                let v_eff_folded: Option<Vec<Vec<R>>> = dv_damp_grid.as_ref().map(|dv| {
                    let mut sum_w = 0.0_f64;
                    let mut sum_w_dv2 = 0.0_f64;
                    for g in 0..np {
                        let wg = share[g].report();
                        let dvg = dv[pts[g]].report();
                        sum_w += wg;
                        sum_w_dv2 += wg * dvg * dvg;
                    }
                    if sum_w > 0.0 {
                        precond_dv_rms = (sum_w_dv2 / sum_w).sqrt();
                    }
                    precond_folded = true;
                    (0..channels)
                        .map(|ch| {
                            (0..np)
                                .map(|g| v_eff[ch][g] - dv[pts[g]] * share[g])
                                .collect()
                        })
                        .collect()
                });
                let v_src: &[Vec<R>] = v_eff_folded.as_deref().unwrap_or(&v_eff);
                let mut out_ch = Vec::with_capacity(channels);
                for ch in 0..channels {
                    let tw = meta.then(|| tau_w[ch].as_slice());
                    let mut fk = rs.fock_matrices_from_wedge(&v_src[ch], field[ch].as_ref(), tw);
                    out_ch.push(fk.remove(0));
                }
                out_ch
            } else {
                let n_chunks = np.div_ceil(CHUNK);
                let ones = [R::ONE; CHUNK];
                let acc_bytes = channels * m * m * std::mem::size_of::<num_complex::Complex<R>>();
                parallel_range_try_reduce(
                    n_chunks,
                    acc_bytes,
                    self.ctx.memory_limit(),
                    || {
                        (
                            (0..channels)
                                .map(|_| Matrix::<R>::zeros(m, m))
                                .collect::<Vec<_>>(),
                            (),
                        )
                    },
                    |acc, _, ci| {
                        self.ctx.check_cancelled()?;
                        let first = ci * CHUNK;
                        let end = (first + CHUNK).min(np);
                        let slice = &pts[first..end];
                        let count = slice.len();
                        let bch = self.bloch.chunk(&self.grid, 0, slice, need_grad);
                        let ones_slice = &ones[..count];
                        for ch in 0..channels {
                            let mut f = Cx::cross(&bch.value, &bch.value, &v_eff[ch][first..end]);
                            if let Some(u) = &field[ch] {
                                let grad = Cx::combine_slices(
                                    &bch.gradient,
                                    [&u[0][first..end], &u[1][first..end], &u[2][first..end]],
                                );
                                let cross = Cx::cross(&bch.value, &grad, ones_slice);
                                f += &cross + cross.adjoint();
                            }
                            if meta {
                                for ax in 0..3 {
                                    f += Cx::cross(
                                        &bch.gradient[ax],
                                        &bch.gradient[ax],
                                        &tau_w[ch][first..end],
                                    );
                                }
                            }
                            acc[ch] += f;
                        }
                        Ok(())
                    },
                    |a, b| {
                        for (dst, src) in a.iter_mut().zip(b) {
                            *dst += src;
                        }
                    },
                )?
            }
        };
        if !precond_folded && kerker_shift.is_none() {
            if let Some(ref dv) = dv_damp_grid {
                let _s = self.ctx.stage("crystal scf: preconditioner");
                kerker_shift = Some(self.potential_matrices(dv));
            }
        }
        for f in &mut next {
            *f = hermitian(&(&self.kinetic[0] + &self.nuclear[0] + &*f));
        }

        if let Some(s) = wedge_sym {
            scalar = scalar.iter().map(|f| expand_scalar(s, f)).collect();
            tau_slope = tau_slope.iter().map(|f| expand_scalar(s, f)).collect();
            eps = expand_scalar(s, &eps);
            vector = vector.iter().map(|f| expand_vector(s, f)).collect();
        }

        Ok(Pass {
            next,
            kerker_shift,
            precond_dv_rms,
            rho,
            v_h,
            scalar,
            vector,
            tau_slope,
            eps,
            total_gradient,
            e_h,
            e_xc,
            e_exact: R::ZERO,
            e_kin,
            e_en,
            e_hubbard: R::ZERO,
            hubbard_n: vec![],
            grid_electrons,
            e_solvation: R::ZERO,
            solvation_eval: None,
        })
    }
}

/// `f(r) -> (1/|G|) sum_g f(g r)` for a scalar field at the points.
pub(super) fn average_scalar<R: MolecularReal>(sym: &super::super::grid::Symmetric, f: &mut [R]) {
    let inverse = R::constant(1. / sym.len() as f64);
    let source = f.to_vec();
    f.iter_mut().enumerate().for_each(|(p, v)| {
        let mut total = R::ZERO;
        for perm in &sym.perm {
            total += source[perm[p] as usize];
        }
        *v = total * inverse;
    });
}

/// The same for a gradient field: `(grad f)_sym(r) = (1/|G|) sum_g S_g^T (grad f)(g r)`.
pub(super) fn average_vector<R: MolecularReal>(
    sym: &super::super::grid::Symmetric,
    f: &mut [Vec<R>; 3],
) {
    let inverse = R::constant(1. / sym.len() as f64);
    let source = f.clone();
    for a in 0..3 {
        for p in 0..f[a].len() {
            let mut total = R::ZERO;
            for (perm, s) in sym.perm.iter().zip(&sym.rotations) {
                let q = perm[p] as usize;
                for b in 0..3 {
                    total += R::constant(s[b][a]) * source[b][q];
                }
            }
            f[a][p] = total * inverse;
        }
    }
}
