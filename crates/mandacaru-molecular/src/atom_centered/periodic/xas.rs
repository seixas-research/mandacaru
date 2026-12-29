//! All-electron periodic `NAO-AE` X-ray Absorption Spectroscopy (XAS / XANES).
//!
//! Computes core-to-conduction absorption cross-sections in the ZORA-consistent velocity gauge
//! $\mathbf{v}_{\text{ZORA}} = \frac{1}{2}(k \mathbf{p} + \mathbf{p} k)$ with:
//! - Exact core-shell AO identification and Löwdin core-subspace localization on `absorbing_atom`
//!   (handling symmetric/equivalent atoms in periodic crystals cleanly).
//! - Optional MOM-constrained core-hole SCF (`hch*`, `fch*`, `xch*`) on the symmetry-free crystal,
//!   plus ground-state (`gs`, `gs1s`, `gs2p`, ...) XAS directly on the converged state.
//! - Optional denser NSCF `kpts` mesh using the converged core-hole point fields.
//! - Scaled-ZORA core and final-state energies and spinor SOC ($L_{2,3}$-edge splitting).
use super::bloch::{Bloch, Cx, CHUNK};
use super::driver::{Held, Problem};
use super::lattice::{self, Cell};
use super::solid::{hermitian, Matrix, Options, Solid, State};
use crate::atom_centered::grid::Level;
use crate::invalid;
use crate::real::{ordered_sum, MolecularReal};
use crate::xas::{
    core_shell_ao_indices, element_symbol, localize_core_orbitals, normalize_polarization,
};
use mandacaru_basis::Basis;
use mandacaru_math::{linalg::eigen, Context, Error, Geometry, LengthUnit, Result};
use mandacaru_periodic::optics::xas::{assemble_xas_result, XasRequest, XasResult, XasTransition};
use num_complex::Complex;
use rayon::prelude::*;

/// Build the 3 Hermitian ZORA-consistent velocity matrices
/// $V_{\alpha,\mu\nu}(k) = -\frac{i}{2} \int w_g k_g [\chi_{\mu k}^* \partial_\alpha \chi_{\nu k} - (\partial_\alpha \chi_{\mu k})^* \chi_{\nu k}]$
/// for every k-point of `solid` (exact nonrelativistic momentum when `solid.kernel` is empty).
fn zora_velocity_matrices<R: MolecularReal>(solid: &Solid<R>) -> Result<Vec<[Matrix<R>; 3]>> {
    let nk = solid.kpoints.len();
    let m = solid.m();
    let n = solid.grid.len();
    let wk_g: Vec<R> = if solid.kernel.is_empty() {
        solid.weight.clone()
    } else {
        (0..n).map(|g| solid.weight[g] * solid.kernel[g]).collect()
    };
    let n_chunks = n.div_ceil(CHUNK);
    let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
    let mut raw: Vec<[Matrix<R>; 3]> = (0..nk)
        .map(|_| std::array::from_fn(|_| Matrix::<R>::zeros(m, m)))
        .collect();

    for base in (0..n_chunks).step_by(batch) {
        solid.ctx.check_cancelled()?;
        let stop = (base + batch).min(n_chunks);
        let partials: Vec<Vec<[Matrix<R>; 3]>> = (base..stop)
            .into_par_iter()
            .map(|ci| {
                let first = ci * CHUNK;
                let end = (first + CHUNK).min(n);
                let pts: Vec<usize> = (first..end).collect();
                let real = solid.bloch.eval_real(&solid.grid, &pts, true);
                let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                let w_slice = &wk_g[first..end];
                (0..nk)
                    .map(|k| {
                        solid.bloch.project_k(&real, k, &mut buf);
                        std::array::from_fn(|ax| Cx::cross(&buf.value, &buf.gradient[ax], w_slice))
                    })
                    .collect()
            })
            .collect();
        for part in partials {
            for k in 0..nk {
                for ax in 0..3 {
                    raw[k][ax] += &part[k][ax];
                }
            }
        }
    }

    // V_alpha = -i/2 * (A - A^dagger) where A_{mu,nu} = int w_g k_g chi_mu^* d_alpha chi_nu
    let minus_i_half = Complex::new(R::ZERO, R::constant(-0.5));
    for k in 0..nk {
        for ax in 0..3 {
            let a = &raw[k][ax];
            let v = (a - a.adjoint()).map(|z| z * minus_i_half);
            raw[k][ax] = hermitian(&v);
        }
    }
    Ok(raw)
}

/// Scaled-ZORA gradient metric matrices $G_{\text{ZORA}}(k)$ (`m x m`) per k-point, or `None` when
/// nonrelativistic.
fn zora_metric_matrices<R: MolecularReal>(solid: &Solid<R>) -> Result<Option<Vec<Matrix<R>>>> {
    if solid.kernel.is_empty() {
        return Ok(None);
    }
    let nk = solid.kpoints.len();
    let m = solid.m();
    let n = solid.grid.len();
    let w_g: Vec<R> = (0..n)
        .map(|g| {
            let k = solid.kernel[g];
            solid.weight[g] * k * k * R::constant(0.5 / mandacaru_basis::TWO_C2)
        })
        .collect();
    let n_chunks = n.div_ceil(CHUNK);
    let batch = (rayon::current_num_threads() * 2).clamp(4, 32);
    let mut out: Vec<Matrix<R>> = (0..nk).map(|_| Matrix::<R>::zeros(m, m)).collect();
    for base in (0..n_chunks).step_by(batch) {
        solid.ctx.check_cancelled()?;
        let stop = (base + batch).min(n_chunks);
        let partials: Vec<Vec<Matrix<R>>> = (base..stop)
            .into_par_iter()
            .map(|ci| {
                let first = ci * CHUNK;
                let end = (first + CHUNK).min(n);
                let pts: Vec<usize> = (first..end).collect();
                let real = solid.bloch.eval_real(&solid.grid, &pts, true);
                let mut buf = Bloch::zeros([0.; 3], 0, 0, false, false);
                let w_slice = &w_g[first..end];
                (0..nk)
                    .map(|k| {
                        solid.bloch.project_k(&real, k, &mut buf);
                        let mut acc = Matrix::<R>::zeros(m, m);
                        for ax in 0..3 {
                            acc += Cx::cross(&buf.gradient[ax], &buf.gradient[ax], w_slice);
                        }
                        acc
                    })
                    .collect()
            })
            .collect();
        for part in partials {
            for k in 0..nk {
                out[k] += &part[k];
            }
        }
    }
    Ok(Some(out))
}

/// Build a symmetry-free `Solid<R>` for `problem` on `mesh`.
fn build_plain_solid<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    mesh: [usize; 3],
) -> Result<(Basis, Solid<R>)> {
    let cell = Cell::new(problem.cell)?;
    let geometry = Geometry::new(
        problem.numbers.clone(),
        problem.positions.clone(),
        problem.cell,
        [false; 3],
        LengthUnit::Bohr,
    )?;
    let geometry = if problem.ghosts.is_empty() {
        geometry
    } else {
        geometry.with_ghosts(problem.ghosts.clone())?
    };
    let basis = Basis::build(ctx, &geometry, &problem.spec)?;
    let level = basis
        .atomic_grid
        .ok_or_else(|| invalid("periodic NAO-AE XAS requires a NAO-AE basis"))?;
    let levels = problem
        .numbers
        .iter()
        .map(|&z| Level::preset(level, z))
        .collect::<Result<Vec<_>>>()?;
    let kpoints = lattice::mesh_with(mesh, problem.options.shifted)?;
    let solid = Solid::<R>::with_kpoints(
        ctx,
        &basis,
        &cell,
        (&problem.numbers, &geometry.charges()),
        &problem.positions,
        &levels,
        kpoints,
    )?;
    Ok((basis, solid))
}

/// Run a MOM-constrained collinear core-hole SCF on a symmetry-free `Solid<R>`.
fn solve_periodic_core_hole_scf<R: MolecularReal>(
    solid: &Solid<R>,
    options: &Options,
    core_ao: &[usize],
    hole: f64,
    xch: bool,
) -> Result<State<R>> {
    let m = solid.m();
    let nk = solid.kpoints.len();
    let channels = if options.moment.is_some() || options.free_moment {
        2
    } else {
        1
    };
    let degeneracy = if channels == 1 { 2.0 } else { 1.0 };
    let blocks = channels * nk;
    let d_core = core_ao.len();
    let definition = mandacaru_models::functional(&options.functional)?;
    let (exact, omega) = definition
        .screened_exchange
        .map_or((0.0, 0.0), |(w, f)| (f, w));

    // Solve ground-state reference first to get clean starting orbitals & total electron count
    let mut gs_opts = options.clone();
    gs_opts.symmetry = false;
    let (_, gs_state) = solid.solve_state(&gs_opts)?;
    let mut coefficients = gs_state.coefficients.clone();
    let mut eigenvalues = gs_state.eigenvalues.clone();
    let mut occupations = gs_state.occupations.clone();

    let x_mats: Vec<Matrix<R>> = (0..nk)
        .map(|k| solid.orthogonalizer(k))
        .collect::<Result<_>>()?;
    let s_half: Vec<Matrix<R>> = (0..nk)
        .map(|k| solid.overlap_matrix(k) * &x_mats[k])
        .collect();

    let total_e: R =
        ordered_sum(solid.charges.iter().map(|&q| R::constant(q))) - R::constant(options.charge);
    let hole_ch: Vec<R> = if channels == 1 {
        vec![R::constant(hole)]
    } else {
        vec![R::constant(hole), R::ZERO]
    };
    let target_e_ch: Vec<R> = (0..channels)
        .map(|c| {
            let gs_e: R = ordered_sum((0..nk).map(|k| {
                R::constant(solid.kpoints[k].weight)
                    * ordered_sum(gs_state.occupations[c * nk + k].iter().copied())
            }));
            if gs_e > R::ZERO {
                gs_e
            } else {
                total_e / R::constant(channels as f64)
            }
        })
        .collect();
    let full = R::constant(degeneracy);
    let rounding = R::constant(1e-12);
    let smaller = |a: R, b: R| if a < b { a } else { b };

    let mut captured = gs_state;
    let mut prev_fock: Option<Vec<Matrix<R>>> = None;
    let mut prev_e = R::constant(f64::MAX);
    let max_iter = options.max_iterations.clamp(40, 100);
    let tol = R::constant(options.tolerance.max(1e-6));

    for iter in 0..max_iter {
        solid.ctx.check_cancelled()?;
        // Assign MOM occupations at every block (channel, k)
        for ch in 0..channels {
            let h_c = hole_ch[ch];
            let core_occ = (full - h_c / R::constant(d_core as f64)).larger(R::ZERO);
            for k in 0..nk {
                let b = ch * nk + k;
                let u_k = &s_half[k] * &coefficients[b];
                let e_k = &eigenvalues[b];
                let mut occ_b = vec![R::ZERO; m];
                if h_c <= R::ZERO {
                    let mut rem = target_e_ch[ch];
                    for i in 0..m {
                        let take = smaller(rem, full);
                        occ_b[i] = take;
                        rem -= take;
                        if rem <= rounding {
                            break;
                        }
                    }
                } else {
                    let (excluded, _, _, _) = localize_core_orbitals(&u_k, e_k, core_ao, m, false)?;
                    // Identify top d_core orbitals with highest weight on absorbing_atom
                    let mut ranked: Vec<(usize, R)> = excluded
                        .iter()
                        .map(|&i| {
                            let w = ordered_sum(core_ao.iter().map(|&mu| u_k[(mu, i)].norm_sqr()));
                            (i, w)
                        })
                        .collect();
                    ranked
                        .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    let pinned: Vec<usize> = ranked.iter().take(d_core).map(|&(i, _)| i).collect();
                    let mut rem = if xch {
                        target_e_ch[ch]
                    } else {
                        target_e_ch[ch] - h_c
                    };
                    for &p in &pinned {
                        occ_b[p] = core_occ;
                        rem -= core_occ;
                    }
                    for i in 0..m {
                        if pinned.contains(&i) {
                            continue;
                        }
                        if rem <= rounding {
                            break;
                        }
                        let take = smaller(rem, full);
                        occ_b[i] = take;
                        rem -= take;
                    }
                }
                occupations[b] = occ_b;
            }
        }

        let pass = solid.fock_pass_pub(
            &gs_opts,
            (exact, omega),
            &coefficients,
            &occupations,
            (channels, degeneracy),
        )?;
        let e_tot = (pass.e_kin + pass.e_en + pass.e_h + pass.e_xc + pass.e_exact + pass.e_hubbard)
            + R::constant(solid.es.nuclear_repulsion);

        captured = State {
            coefficients: coefficients.clone(),
            occupations: occupations.clone(),
            eigenvalues: eigenvalues.clone(),
            hartree: pass.v_h,
            scalar: pass.scalar,
            vector: pass.vector,
            tau_slope: pass.tau_slope,
            energy_density: pass.eps,
            channels,
            adjoint_density: pass.rho,
            total_gradient: pass.total_gradient,
            nonlocal_b: definition.nonlocal_b,
            nonlocal_reach: options.nonlocal_reach,
            exchange_fraction: exact,
            exchange_omega: omega,
            degeneracy,
            solvation: pass.solvation_eval,
        };

        // Simple linear mixing of Fock matrices for robust core-hole convergence
        let mix = R::constant(if iter < 3 { 0.3 } else { 0.4 });
        let one_m = R::ONE - mix;
        let next_fock: Vec<Matrix<R>> = match &prev_fock {
            Some(pf) => (0..blocks)
                .map(|b| {
                    hermitian(
                        &(&pass.next[b] * Complex::new(mix, R::ZERO)
                            + &pf[b] * Complex::new(one_m, R::ZERO)),
                    )
                })
                .collect(),
            None => pass.next.clone(),
        };
        let mut max_diff = R::ZERO;
        let mut scale = R::ZERO;
        if let Some(pf) = &prev_fock {
            for b in 0..blocks {
                for (a, c) in pass.next[b].iter().zip(pf[b].iter()) {
                    max_diff = max_diff.larger((a.re - c.re).hyp(a.im - c.im));
                    scale = scale.larger(a.re.hyp(a.im));
                }
            }
        }
        prev_fock = Some(next_fock.clone());

        // Neither threshold is asked below the rounding of the scalar (zero in float64).
        let energy_floor = R::constant(8.0) * R::TOLERANCE_UNIT * e_tot.abs();
        let fock_floor = R::constant(64.0) * R::TOLERANCE_UNIT * scale;
        if iter > 3
            && (e_tot - prev_e).abs() < tol.larger(energy_floor)
            && max_diff < (tol * R::constant(100.0)).larger(fock_floor)
        {
            break;
        }
        prev_e = e_tot;

        for b in 0..blocks {
            let k = b % nk;
            let tr = hermitian(&(x_mats[k].adjoint() * &next_fock[b] * &x_mats[k]));
            let (vals, vecs) = eigen(tr)?;
            coefficients[b] = &x_mats[k] * vecs;
            eigenvalues[b] = vals;
        }
    }
    Ok(captured)
}

/// Compute all-electron periodic `NAO-AE` XAS / XANES spectrum from a converged [`Held`] state.
pub fn periodic_xas<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    held: &Held<R>,
    request: &XasRequest,
    kpts: Option<[usize; 3]>,
) -> Result<XasResult> {
    problem.require_periodic("core-level spectroscopy")?;
    let pol = normalize_polarization(request.polarization)?;
    let element = element_symbol(
        *problem
            .numbers
            .get(request.absorbing_atom)
            .ok_or_else(|| invalid("absorbing_atom out of range"))?,
    )
    .to_string();

    // Spinor ground-state XAS path (gives exact SOC L_{2,3}-edge splitting!)
    if let Held::Spinor {
        basis,
        solid,
        state,
    } = held
    {
        if request.core_hole.hole > 0.0 {
            return Err(Error::Unsupported(
                "periodic NAO-AE spinor XAS currently supports ground-state ('gs'/'gs2p') SOC spectra; use collinear DFT for core-hole MOM SCF".into(),
            ));
        }
        let core_ao = core_shell_ao_indices(
            basis,
            &problem.numbers,
            request.absorbing_atom,
            request.core_hole.subshell,
        )?;
        let vel = zora_velocity_matrices(solid)?;
        let zora_m = zora_metric_matrices(solid)?;
        let m = solid.m();
        let nk = solid.kpoints.len();
        let mut transitions = Vec::new();
        let mut core_sum = R::ZERO;
        let mut core_cnt = 0usize;
        let mut lumo_ha = R::constant(f64::INFINITY);

        for k in 0..nk {
            let wk = R::constant(solid.kpoints[k].weight);
            let x = solid.orthogonalizer(k)?;
            let sh_sp = solid.overlap_matrix(k) * &x;
            let c_k = &state.coefficients[k];
            let n_states = c_k.ncols();
            let mut u_k = Matrix::<R>::zeros(2 * m, n_states);
            u_k.view_mut((0, 0), (m, n_states))
                .copy_from(&(&sh_sp * c_k.view((0, 0), (m, n_states))));
            u_k.view_mut((m, 0), (m, n_states))
                .copy_from(&(&sh_sp * c_k.view((m, 0), (m, n_states))));
            let e_k = &state.eigenvalues[k];
            let (excluded, u_core, core_e_raw, _) =
                localize_core_orbitals(&u_k, e_k, &core_ao, m, true)?;
            let d_core = u_core.ncols();
            // Transform localized core back to AO frame: C_core = X * U_core
            let mut c_core = Matrix::<R>::zeros(2 * m, d_core);
            c_core
                .view_mut((0, 0), (m, d_core))
                .copy_from(&(&x * u_core.view((0, 0), (m, d_core))));
            c_core
                .view_mut((m, 0), (m, d_core))
                .copy_from(&(&x * u_core.view((m, 0), (m, d_core))));

            let zora_scale = |mat: &Matrix<R>| -> Vec<R> {
                let Some(gm) = zora_m.as_ref() else {
                    return vec![R::ONE; mat.ncols()];
                };
                let g_k = &gm[k];
                (0..mat.ncols())
                    .map(|col| {
                        let a = mat.view((0, col), (m, 1));
                        let b = mat.view((m, col), (m, 1));
                        let s =
                            (a.adjoint() * g_k * a)[(0, 0)].re + (b.adjoint() * g_k * b)[(0, 0)].re;
                        R::ONE / (R::ONE + s.larger(R::ZERO))
                    })
                    .collect()
            };
            let zc = zora_scale(&c_core);
            let zf = zora_scale(c_k);
            let core_e: Vec<R> = core_e_raw.iter().zip(&zc).map(|(&e, &s)| e * s).collect();
            for &ce in &core_e {
                core_sum += wk * ce;
                core_cnt += 1;
            }
            let mut v_fc: [Matrix<R>; 3] =
                std::array::from_fn(|_| Matrix::<R>::zeros(n_states, d_core));
            for ax in 0..3 {
                let vk = &vel[k][ax];
                v_fc[ax] += c_k.view((0, 0), (m, n_states)).adjoint()
                    * vk
                    * c_core.view((0, 0), (m, d_core));
                v_fc[ax] += c_k.view((m, 0), (m, n_states)).adjoint()
                    * vk
                    * c_core.view((m, 0), (m, d_core));
            }
            for f in 0..n_states {
                if excluded.contains(&f) {
                    continue;
                }
                let unocc = (R::ONE - state.occupations[k][f]).larger(R::ZERO);
                if unocc < R::constant(1e-6) {
                    continue;
                }
                let ef = e_k[f] * zf[f];
                if ef < lumo_ha {
                    lumo_ha = ef;
                }
                let mut groups: Vec<Vec<usize>> = Vec::new();
                for c in 0..d_core {
                    if let Some(g) = groups
                        .iter_mut()
                        .find(|g| (core_e[g[0]] - core_e[c]).abs() < R::constant(1e-3))
                    {
                        g.push(c);
                    } else {
                        groups.push(vec![c]);
                    }
                }
                for grp in groups {
                    let ec =
                        ordered_sum(grp.iter().map(|&c| core_e[c])) / R::constant(grp.len() as f64);
                    let de = ef - ec;
                    if de <= R::constant(1e-6) {
                        continue;
                    }
                    let inv_de = R::ONE / de;
                    let mut osc = [R::ZERO; 3];
                    let mut osc_pol = R::ZERO;
                    for &c in &grp {
                        // <f|r|c> = -i / de * <f|v|c>
                        let amp = [
                            v_fc[0][(f, c)] * Complex::new(R::ZERO, -inv_de),
                            v_fc[1][(f, c)] * Complex::new(R::ZERO, -inv_de),
                            v_fc[2][(f, c)] * Complex::new(R::ZERO, -inv_de),
                        ];
                        for a in 0..3 {
                            osc[a] += amp[a].norm_sqr();
                        }
                        if let Some(ev) = pol {
                            let ev = ev.map(R::constant);
                            let proj =
                                amp[0].scale(ev[0]) + amp[1].scale(ev[1]) + amp[2].scale(ev[2]);
                            osc_pol += proj.norm_sqr();
                        }
                    }
                    let pref = wk * unocc;
                    let ox = pref * osc[0];
                    let oy = pref * osc[1];
                    let oz = pref * osc[2];
                    // The transition list is a float64 record; `assemble_xas_result`
                    // broadens it at the run's precision.
                    transitions.push(XasTransition {
                        spin: 0,
                        k_index: k,
                        band: f,
                        energy_ha: de.report(),
                        unoccupied_weight: unocc.report(),
                        osc_x: ox.report(),
                        osc_y: oy.report(),
                        osc_z: oz.report(),
                        osc_iso: ((ox + oy + oz) / R::constant(3.0)).report(),
                        osc_pol: (pref * osc_pol).report(),
                    });
                }
            }
        }
        let core_energy_ha = if core_cnt > 0 {
            core_sum / (R::constant(core_cnt as f64) / R::constant(nk as f64)).larger(R::ONE)
        } else {
            R::ZERO
        };
        return Ok(assemble_xas_result(
            request,
            element,
            core_energy_ha.report(),
            lumo_ha.report(),
            transitions,
            Vec::new(),
            <R as mandacaru_math::Real>::PRECISION,
        ));
    }

    // Collinear path: either reuse converged state (for `gs` with same mesh) or run symmetry-free
    // MOM core-hole SCF + optional denser NSCF kpts evaluation.
    let (owned_basis, owned_solid, owned_state);
    let (basis_ref, solid_ref, state_ref): (&Basis, &Solid<R>, &State<R>) =
        if request.core_hole.hole > 0.0 {
            let (b, s) = build_plain_solid::<R>(ctx, problem, problem.options.mesh)?;
            let core_ao = core_shell_ao_indices(
                &b,
                &problem.numbers,
                request.absorbing_atom,
                request.core_hole.subshell,
            )?;
            let st = solve_periodic_core_hole_scf(
                &s,
                &problem.options,
                &core_ao,
                request.core_hole.hole,
                request.core_hole.xch,
            )?;
            owned_basis = b;
            owned_solid = s;
            owned_state = st;
            (&owned_basis, &owned_solid, &owned_state)
        } else {
            match held {
                Held::Collinear {
                    basis,
                    solid,
                    state,
                } => (basis, solid, state),
                _ => {
                    let (b, s) = build_plain_solid::<R>(ctx, problem, problem.options.mesh)?;
                    let mut opts = problem.options.clone();
                    opts.symmetry = false;
                    let (_, st) = s.solve_state(&opts)?;
                    owned_basis = b;
                    owned_solid = s;
                    owned_state = st;
                    (&owned_basis, &owned_solid, &owned_state)
                }
            }
        };

    let core_ao = core_shell_ao_indices(
        basis_ref,
        &problem.numbers,
        request.absorbing_atom,
        request.core_hole.subshell,
    )?;

    // Optional denser NSCF kpts mesh using converged core-hole point fields
    let eval_solid_owned;
    let (eval_solid, eval_eigs, eval_coeffs, eval_occs): (
        &Solid<R>,
        Vec<Vec<Vec<R>>>,
        Vec<Vec<Matrix<R>>>,
        Vec<Vec<Vec<R>>>,
    ) = if let Some(dense_mesh) = kpts.filter(|&km| km != problem.options.mesh) {
        let (_, ds) = build_plain_solid::<R>(ctx, problem, dense_mesh)?;
        let bloch = ds.bloch_levels(state_ref)?;
        let mut eigs = Vec::with_capacity(state_ref.channels);
        let mut cfs = Vec::with_capacity(state_ref.channels);
        let mut occs = Vec::with_capacity(state_ref.channels);
        // Determine Fermi level from the SCF state occupations
        let mut fermi_ch = Vec::with_capacity(state_ref.channels);
        for ch in 0..state_ref.channels {
            let nk_scf = solid_ref.kpoints.len();
            let mut max_occ_e = R::constant(f64::NEG_INFINITY);
            let mut min_unocc_e = R::constant(f64::INFINITY);
            for k in 0..nk_scf {
                let b = ch * nk_scf + k;
                for (i, &o) in state_ref.occupations[b].iter().enumerate() {
                    let e = state_ref.eigenvalues[b][i];
                    if o > R::constant(0.5 * state_ref.degeneracy) {
                        max_occ_e = max_occ_e.larger(e);
                    } else if e < min_unocc_e {
                        min_unocc_e = e;
                    }
                }
            }
            let ef = if min_unocc_e.is_finite_value() && max_occ_e.is_finite_value() {
                R::constant(0.5) * (max_occ_e + min_unocc_e)
            } else {
                max_occ_e
            };
            fermi_ch.push(ef);
        }
        for (ch, ch_states) in bloch.into_iter().enumerate() {
            let mut e_ch = Vec::new();
            let mut c_ch = Vec::new();
            let mut o_ch = Vec::new();
            for (vals, vecs) in ch_states {
                let o_k: Vec<R> = vals
                    .iter()
                    .map(|&e| {
                        if e <= fermi_ch[ch] {
                            R::constant(state_ref.degeneracy)
                        } else {
                            R::ZERO
                        }
                    })
                    .collect();
                e_ch.push(vals);
                c_ch.push(vecs);
                o_ch.push(o_k);
            }
            eigs.push(e_ch);
            cfs.push(c_ch);
            occs.push(o_ch);
        }
        eval_solid_owned = ds;
        (&eval_solid_owned, eigs, cfs, occs)
    } else {
        let nk = solid_ref.kpoints.len();
        let mut eigs = Vec::with_capacity(state_ref.channels);
        let mut cfs = Vec::with_capacity(state_ref.channels);
        let mut occs = Vec::with_capacity(state_ref.channels);
        for ch in 0..state_ref.channels {
            let mut e_ch = Vec::with_capacity(nk);
            let mut c_ch = Vec::with_capacity(nk);
            let mut o_ch = Vec::with_capacity(nk);
            for k in 0..nk {
                let b = ch * nk + k;
                e_ch.push(state_ref.eigenvalues[b].clone());
                c_ch.push(state_ref.coefficients[b].clone());
                o_ch.push(state_ref.occupations[b].clone());
            }
            eigs.push(e_ch);
            cfs.push(c_ch);
            occs.push(o_ch);
        }
        (solid_ref, eigs, cfs, occs)
    };

    let vel = zora_velocity_matrices(eval_solid)?;
    let zora_m = zora_metric_matrices(eval_solid)?;
    let m = eval_solid.m();
    let nk = eval_solid.kpoints.len();
    let deg = R::constant(state_ref.degeneracy);

    let mut transitions = Vec::new();
    let mut core_sum = R::ZERO;
    let mut core_weight = R::ZERO;
    let mut lumo_ha = R::constant(f64::INFINITY);

    for s in 0..state_ref.channels {
        for k in 0..nk {
            let wk = R::constant(eval_solid.kpoints[k].weight);
            let x = eval_solid.orthogonalizer(k)?;
            let c_k = &eval_coeffs[s][k];
            let u_k = (eval_solid.overlap_matrix(k) * &x) * c_k;
            let e_k = &eval_eigs[s][k];
            let (excluded, u_core, core_e_raw, _) =
                localize_core_orbitals(&u_k, e_k, &core_ao, m, false)?;
            let c_core = &x * &u_core;
            let d_core = c_core.ncols();
            let n_states = c_k.ncols();

            let zora_scale = |mat: &Matrix<R>| -> Vec<R> {
                let Some(gm) = zora_m.as_ref() else {
                    return vec![R::ONE; mat.ncols()];
                };
                let g_k = &gm[k];
                (0..mat.ncols())
                    .map(|col| {
                        let a = mat.column(col);
                        let s_val = (a.adjoint() * g_k * a)[(0, 0)].re;
                        R::ONE / (R::ONE + s_val.larger(R::ZERO))
                    })
                    .collect()
            };
            let zc = zora_scale(&c_core);
            let zf = zora_scale(c_k);
            let core_e: Vec<R> = core_e_raw.iter().zip(&zc).map(|(&e, &sc)| e * sc).collect();
            let ec_mean = ordered_sum(core_e.iter().copied()) / R::constant(d_core as f64);
            core_sum += wk * ec_mean;
            core_weight += wk;

            let mut v_fc: [Matrix<R>; 3] =
                std::array::from_fn(|_| Matrix::<R>::zeros(n_states, d_core));
            for ax in 0..3 {
                v_fc[ax] = c_k.adjoint() * &vel[k][ax] * &c_core;
            }

            for f in 0..n_states {
                if excluded.contains(&f) {
                    continue;
                }
                let unocc = (R::ONE - eval_occs[s][k][f] / deg).larger(R::ZERO);
                if unocc < R::constant(1e-6) {
                    continue;
                }
                let ef = e_k[f] * zf[f];
                if ef < lumo_ha {
                    lumo_ha = ef;
                }
                let de = ef - ec_mean;
                if de <= R::constant(1e-6) {
                    continue;
                }
                let inv_de = R::ONE / de;
                let mut osc = [R::ZERO; 3];
                let mut osc_pol = R::ZERO;
                for c in 0..d_core {
                    let amp = [
                        v_fc[0][(f, c)] * Complex::new(R::ZERO, -inv_de),
                        v_fc[1][(f, c)] * Complex::new(R::ZERO, -inv_de),
                        v_fc[2][(f, c)] * Complex::new(R::ZERO, -inv_de),
                    ];
                    for a in 0..3 {
                        osc[a] += amp[a].norm_sqr();
                    }
                    if let Some(ev) = pol {
                        let ev = ev.map(R::constant);
                        let proj = amp[0].scale(ev[0]) + amp[1].scale(ev[1]) + amp[2].scale(ev[2]);
                        osc_pol += proj.norm_sqr();
                    }
                }
                let pref = deg * wk * unocc;
                let ox = pref * osc[0];
                let oy = pref * osc[1];
                let oz = pref * osc[2];
                transitions.push(XasTransition {
                    spin: s,
                    k_index: k,
                    band: f,
                    energy_ha: de.report(),
                    unoccupied_weight: unocc.report(),
                    osc_x: ox.report(),
                    osc_y: oy.report(),
                    osc_z: oz.report(),
                    osc_iso: ((ox + oy + oz) / R::constant(3.0)).report(),
                    osc_pol: (pref * osc_pol).report(),
                });
            }
        }
    }

    let core_energy_ha = if core_weight > R::ZERO {
        core_sum / core_weight
    } else {
        R::ZERO
    };
    Ok(assemble_xas_result(
        request,
        element,
        core_energy_ha.report(),
        lumo_ha.report(),
        transitions,
        Vec::new(),
        <R as mandacaru_math::Real>::PRECISION,
    ))
}
