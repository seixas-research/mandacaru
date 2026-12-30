//! The analytic derivatives of the reaction field and of its adjoint along a change of what the
//! solve takes (electron density, vacuum potential and gradient, net charge): the linearized
//! generalized Poisson equation and the linearized adjoint equation, each one solve of the same
//! symmetric operator as the reaction field itself. No step enters them.

use super::*;

/// A change of the arguments of [`solve_solvation_reaction_field`].
pub struct ReactionFieldChange<'a> {
    pub density: &'a [f64],
    pub phi_vac: &'a [f64],
    pub grad_phi_vac: &'a [Vec<f64>; 3],
    pub net_charge: f64,
}

/// The first derivatives of [`ReactionFieldResult`]'s fields along a [`ReactionFieldChange`].
pub struct ReactionFieldTangent {
    pub v_cav: Vec<f64>,
    pub v_solv: Vec<f64>,
    pub phi_pol: Vec<f64>,
    pub grad_phi_pol: [Vec<f64>; 3],
}

/// The second derivative of the cavity shape, continuous (zero at both ends of the switch).
fn sccs_curvature(rho: f64, rho_min: f64, rho_max: f64) -> f64 {
    if rho <= rho_min || rho >= rho_max {
        return 0.0;
    }
    let span = rho_max.ln() - rho_min.ln();
    let angle = 2.0 * PI * (rho_max.ln() - rho.ln()) / span;
    -(2.0 * PI * angle.sin() / span + 1.0 - angle.cos()) / (rho * rho * span)
}

/// The cavity at the box points, its first two derivatives in the density and those of the
/// dielectric function, with the Jacobian of the ion term at the solved potential.
struct Cavity {
    s: Vec<f64>,
    ds: Vec<f64>,
    d2s: Vec<f64>,
    ds_ion: Vec<f64>,
    d2s_ion: Vec<f64>,
    s_ion: Vec<f64>,
    eps: Vec<f64>,
    deps: Vec<f64>,
    d2eps: Vec<f64>,
    jacobian: Vec<f64>,
}

impl Cavity {
    fn new(model: &SolventModel, rho: &[f64], phi_total: impl Fn(usize) -> f64) -> Self {
        let (kappa2, c_au, valence, kbt, pb_mode, ion_scale) = model.effective_electrolyte();
        let n = rho.len();
        let ln_eps = model.eps_static.ln();
        let zero = vec![0.0; n];
        let mut out = Self {
            s: zero.clone(),
            ds: zero.clone(),
            d2s: zero.clone(),
            ds_ion: zero.clone(),
            d2s_ion: zero.clone(),
            s_ion: zero.clone(),
            eps: zero.clone(),
            deps: zero.clone(),
            d2eps: zero.clone(),
            jacobian: zero,
        };
        for i in 0..n {
            (out.s[i], out.ds[i]) = sccs_switch(rho[i], model.rho_min, model.rho_max);
            out.d2s[i] = sccs_curvature(rho[i], model.rho_min, model.rho_max);
            (out.s_ion[i], out.ds_ion[i], out.d2s_ion[i]) = if kappa2 > 0.0 {
                let (lo, hi) = (model.rho_min * ion_scale, model.rho_max * ion_scale);
                let (s, ds) = sccs_switch(rho[i], lo, hi);
                (s, ds, sccs_curvature(rho[i], lo, hi))
            } else {
                (out.s[i], out.ds[i], out.d2s[i])
            };
            out.eps[i] = (ln_eps * (1.0 - out.s[i])).exp();
            out.deps[i] = -out.eps[i] * ln_eps * out.ds[i];
            out.d2eps[i] = -ln_eps * (out.deps[i] * out.ds[i] + out.eps[i] * out.d2s[i]);
            let exclude = 1.0 - out.s_ion[i];
            if kappa2 > 0.0 && exclude > 0.0 {
                out.jacobian[i] = match pb_mode {
                    PbMode::Linear => model.eps_static * kappa2 * exclude,
                    PbMode::Nonlinear => {
                        let (_, ch, _) = nlpb_sinh_cosh_osm(valence * phi_total(i) / kbt);
                        8.0 * PI * valence * valence * c_au / kbt * exclude * ch
                    }
                };
            }
        }
        out
    }
}

/// `x` of `(A + d) x = b` for the operator of the reaction field, to the relative residual
/// `tolerance`.
#[allow(clippy::too_many_arguments)]
fn linear_solve(
    fft: &mut Fft3,
    g_vecs: &[[f64; 3]],
    g2: &[f64],
    keep: &[bool],
    eps: &[f64],
    shift: f64,
    d: &[f64],
    b: &mut [f64],
    tolerance: f64,
) -> Result<Vec<f64>> {
    let n = b.len();
    let mut work = vec![C64::default(); n];
    let mut accum = vec![C64::default(); n];
    let scale: Vec<f64> = eps.iter().map(|&e| 1.0 / e.sqrt()).collect();
    let mut spectral = Conservative {
        fft,
        g_vecs,
        g2,
        keep,
        eps,
        scale: &scale,
        shift,
        work: &mut work,
        accum: &mut accum,
        hat: vec![C64::default(); n],
    };
    spectral.project(b)?;
    let mut x = vec![0.0; n];
    let size = norm(b);
    if size > 0.0 {
        let (iterations, residual) = spectral.solve(d, b, &mut x, tolerance, GPE_MAX_ITERATIONS)?;
        if !(residual <= tolerance * size) {
            return Err(invalid(format!(
                "a linearized reaction-field equation did not converge: relative residual {:.2e} \
                 after {iterations} iterations",
                residual / size
            )));
        }
    }
    Ok(x)
}

/// The derivative of the result of [`solve_solvation_reaction_field`] (`solved`, of `rho_elec`,
/// `phi_vac` and `grad_phi_vac`) along `change`.
#[allow(clippy::too_many_arguments)]
pub fn reaction_field_tangent(
    grid: &SpatialGrid,
    fft: &mut Fft3,
    model: &SolventModel,
    rho_elec: &[f64],
    phi_vac: &[f64],
    grad_phi_vac: &[Vec<f64>; 3],
    solved: &ReactionFieldResult,
    change: &ReactionFieldChange<'_>,
    tolerance: f64,
) -> Result<ReactionFieldTangent> {
    let n = grid.index.points();
    let volume = grid.index.dv() * n as f64;
    let vector = || [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let (kappa2, c_au, valence, kbt, pb_mode, _) = model.effective_electrolyte();
    if (model.eps_static - 1.0).abs() < 1e-12 && model.surface_tension == 0.0 && kappa2 == 0.0 {
        return Ok(ReactionFieldTangent {
            v_cav: vec![0.0; n],
            v_solv: vec![0.0; n],
            phi_pol: vec![0.0; n],
            grad_phi_pol: vector(),
        });
    }
    let has_electrolyte = kappa2 > 0.0;
    let nonlinear = has_electrolyte && pb_mode == PbMode::Nonlinear;
    let kappa2_eps0 = model.eps_static * kappa2;
    let cavity = Cavity::new(model, rho_elec, |i| phi_vac[i] + solved.phi_pol[i]);
    let (g_vecs, g2, is_nyquist) = g_vectors(grid);
    let mut work = vec![C64::default(); n];
    let mut accum = vec![C64::default(); n];
    let (drho, dvac) = (change.density, change.phi_vac);

    // (A + d) dphi = div(deps grad phi_solv + (eps - 1) d grad phi_vac) + the source's change.
    let mut flux = vector();
    for i in 0..n {
        let deps = cavity.deps[i] * drho[i];
        for a in 0..3 {
            flux[a][i] = deps * (grad_phi_vac[a][i] + solved.grad_phi_pol[a][i])
                + (cavity.eps[i] - 1.0) * change.grad_phi_vac[a][i];
        }
    }
    let mut b = spectral_divergence(fft, &g_vecs, &is_nyquist, &flux, &mut work, &mut accum)?;
    if has_electrolyte {
        let mean = 4.0 * PI * change.net_charge / volume;
        for i in 0..n {
            b[i] += mean;
            let exclude = 1.0 - cavity.s_ion[i];
            if exclude <= 0.0 {
                continue;
            }
            let ds_ion = cavity.ds_ion[i] * drho[i];
            let phi = phi_vac[i] + solved.phi_pol[i];
            if nonlinear {
                let (sh, _, _) = nlpb_sinh_cosh_osm(valence * phi / kbt);
                b[i] += 8.0 * PI * valence * c_au * sh * ds_ion - cavity.jacobian[i] * dvac[i];
            } else {
                b[i] += kappa2_eps0 * (ds_ion * phi - exclude * dvac[i]);
            }
        }
    }
    let keep: Vec<bool> = is_nyquist
        .iter()
        .zip(&g2)
        .map(|(&nyquist, &g)| !nyquist && (has_electrolyte || g > 1e-14))
        .collect();
    let mut dphi = linear_solve(
        fft,
        &g_vecs,
        &g2,
        &keep,
        &cavity.eps,
        kappa2,
        &cavity.jacobian,
        &mut b,
        tolerance,
    )?;
    // The plateau alignment of a pure dielectric moves with the potential and with the cavity.
    if kappa2_eps0 == 0.0 {
        let weight: f64 = cavity.s.iter().map(|s| 1.0 - s).sum();
        if weight > 0.0 {
            let shift: f64 = (0..n)
                .map(|i| {
                    (1.0 - cavity.s[i]) * (dvac[i] + dphi[i])
                        - cavity.ds[i] * drho[i] * (phi_vac[i] + solved.phi_pol[i])
                })
                .sum::<f64>()
                / weight;
            dphi.iter_mut().for_each(|p| *p -= shift);
        }
    }
    let grad_dphi = spectral_gradient(fft, &g_vecs, &is_nyquist, &dphi, &mut work)?;

    let mut v_cav = vec![0.0; n];
    if model.surface_tension > 0.0 {
        let grad_s = spectral_gradient(fft, &g_vecs, &is_nyquist, &cavity.s, &mut work)?;
        let ds: Vec<f64> = (0..n).map(|i| cavity.ds[i] * drho[i]).collect();
        let grad_ds = spectral_gradient(fft, &g_vecs, &is_nyquist, &ds, &mut work)?;
        let (mut unit, mut dunit) = (vector(), vector());
        for i in 0..n {
            let norm2: f64 = (0..3).map(|a| grad_s[a][i].powi(2)).sum();
            let reg = (norm2 + 1e-4).sqrt();
            let along: f64 = (0..3).map(|a| grad_s[a][i] * grad_ds[a][i]).sum();
            for a in 0..3 {
                unit[a][i] = grad_s[a][i] / reg;
                dunit[a][i] = grad_ds[a][i] / reg - grad_s[a][i] * along / (reg * reg * reg);
            }
        }
        let div = spectral_divergence(fft, &g_vecs, &is_nyquist, &unit, &mut work, &mut accum)?;
        let ddiv = spectral_divergence(fft, &g_vecs, &is_nyquist, &dunit, &mut work, &mut accum)?;
        for i in 0..n {
            v_cav[i] = -model.surface_tension
                * (ddiv[i] * cavity.ds[i] + div[i] * cavity.d2s[i] * drho[i]);
        }
    }

    let mut v_solv = vec![0.0; n];
    for i in 0..n {
        let total: [f64; 3] =
            std::array::from_fn(|a| grad_phi_vac[a][i] + solved.grad_phi_pol[a][i]);
        let squared: f64 = total.iter().map(|g| g * g).sum();
        let along: f64 = (0..3)
            .map(|a| total[a] * (change.grad_phi_vac[a][i] + grad_dphi[a][i]))
            .sum();
        let v_eps =
            -(2.0 * along * cavity.deps[i] + squared * cavity.d2eps[i] * drho[i]) / (8.0 * PI);
        let mut v_ion = 0.0;
        if has_electrolyte && 1.0 - cavity.s_ion[i] > 0.0 {
            let phi = phi_vac[i] + solved.phi_pol[i];
            let dphi_total = dvac[i] + dphi[i];
            let (osm, dosm) = if nonlinear {
                let (sh, _, osm) = nlpb_sinh_cosh_osm(valence * phi / kbt);
                (
                    2.0 * c_au * kbt * osm,
                    2.0 * c_au * valence * sh * dphi_total,
                )
            } else {
                let k = kappa2_eps0 / (4.0 * PI);
                (0.5 * k * phi * phi, k * phi * dphi_total)
            };
            v_ion = dosm * cavity.ds_ion[i] + osm * cavity.d2s_ion[i] * drho[i];
        }
        v_solv[i] = dphi[i] + v_eps + v_cav[i] + v_ion;
    }
    Ok(ReactionFieldTangent {
        v_cav,
        v_solv,
        phi_pol: dphi,
        grad_phi_pol: grad_dphi,
    })
}

/// The derivative of [`reaction_field_adjoint`] of `solved` and `dphi` along `change`, with
/// `tangent` the forward derivative along it and `ddphi` the change of `dphi`.
#[allow(clippy::too_many_arguments)]
pub fn reaction_field_adjoint_tangent(
    grid: &SpatialGrid,
    fft: &mut Fft3,
    model: &SolventModel,
    rho_elec: &[f64],
    phi_vac: &[f64],
    grad_phi_vac: &[Vec<f64>; 3],
    solved: &ReactionFieldResult,
    net_charge: f64,
    dphi: &[f64],
    change: &ReactionFieldChange<'_>,
    tangent: &ReactionFieldTangent,
    ddphi: &[f64],
    tolerance: f64,
) -> Result<ReactionFieldAdjoint> {
    let n = grid.index.points();
    let dv = grid.index.dv();
    let volume = dv * n as f64;
    let mut out = ReactionFieldAdjoint {
        density: vec![0.0; n],
        phi_vac: vec![0.0; n],
        grad_phi_vac: [vec![0.0; n], vec![0.0; n], vec![0.0; n]],
        net_charge: 0.0,
        virial: [[0.0; 3]; 3],
    };
    let (kappa2, c_au, valence, kbt, pb_mode, _) = model.effective_electrolyte();
    if (model.eps_static - 1.0).abs() < 1e-12 && model.surface_tension == 0.0 && kappa2 == 0.0 {
        return Ok(out);
    }
    let has_electrolyte = kappa2 > 0.0;
    let nonlinear = has_electrolyte && pb_mode == PbMode::Nonlinear;
    let kappa2_eps0 = model.eps_static * kappa2;
    let cavity = Cavity::new(model, rho_elec, |i| phi_vac[i] + solved.phi_pol[i]);
    let (g_vecs, g2, is_nyquist) = g_vectors(grid);
    let mut work = vec![C64::default(); n];
    let mut accum = vec![C64::default(); n];
    let (drho, dvac) = (change.density, change.phi_vac);
    // The change of the total potential at the points, and of the Jacobian of the ion term.
    let dtotal: Vec<f64> = (0..n).map(|i| dvac[i] + tangent.phi_pol[i]).collect();
    let mut djacobian = vec![0.0; n];
    for i in 0..n {
        out.density[i] = tangent.v_cav[i] * dv;
        if !has_electrolyte || 1.0 - cavity.s_ion[i] <= 0.0 {
            continue;
        }
        let dexclude = -cavity.ds_ion[i] * drho[i];
        djacobian[i] = if nonlinear {
            let x = valence * (phi_vac[i] + solved.phi_pol[i]) / kbt;
            let (sh, ch, _) = nlpb_sinh_cosh_osm(x);
            // The continuation of the sinh past its cap is linear.
            let dch = if x.abs() <= 5.0 { sh } else { 0.0 };
            8.0 * PI * valence * valence * c_au / kbt
                * (dexclude * ch + (1.0 - cavity.s_ion[i]) * dch * valence * dtotal[i] / kbt)
        } else {
            kappa2_eps0 * dexclude
        };
    }

    // The adjoint itself, then its derivative.
    let mut a = dphi.to_vec();
    let mut da = ddphi.to_vec();
    if nonlinear {
        for i in 0..n {
            let ex = 1.0 - cavity.s_ion[i];
            if ex <= 0.0 {
                continue;
            }
            let phi = phi_vac[i] + solved.phi_pol[i];
            let x = valence * phi / kbt;
            let (sh, ch, osm) = nlpb_sinh_cosh_osm(x);
            let dch = if x.abs() <= 5.0 { sh } else { 0.0 };
            let (dx, dex) = (valence * dtotal[i] / kbt, -cavity.ds_ion[i] * drho[i]);
            let slope = ex * c_au * valence * (x * ch - sh) * dv;
            let dslope = c_au * valence * (dex * (x * ch - sh) + ex * x * dch * dx) * dv;
            a[i] += slope;
            da[i] += dslope;
            out.phi_vac[i] += dslope;
            let term = valence * sh * phi - 2.0 * kbt * osm;
            let dterm = valence * (ch * dx * phi + sh * dtotal[i]) - 2.0 * kbt * sh * dx;
            out.density[i] -=
                c_au * (cavity.d2s_ion[i] * drho[i] * term + cavity.ds_ion[i] * dterm) * dv;
            let energy = c_au * (dex * term + ex * dterm) * dv;
            for k in 0..3 {
                out.virial[k][k] += energy;
            }
        }
    }
    if kappa2_eps0 == 0.0 {
        let weight: f64 = cavity.s.iter().map(|s| 1.0 - s).sum();
        if weight > 0.0 {
            let share = a.iter().sum::<f64>() / weight;
            let dweight: f64 = -(0..n).map(|i| cavity.ds[i] * drho[i]).sum::<f64>();
            let dshare = (da.iter().sum::<f64>() - share * dweight) / weight;
            for i in 0..n {
                let w = 1.0 - cavity.s[i];
                let dw = -cavity.ds[i] * drho[i];
                let total = phi_vac[i] + solved.phi_pol[i];
                a[i] -= w * share;
                let moved = dw * share + w * dshare;
                da[i] -= moved;
                out.phi_vac[i] -= moved;
                out.density[i] += dshare * cavity.ds[i] * total
                    + share * (cavity.d2s[i] * drho[i] * total + cavity.ds[i] * dtotal[i]);
            }
        }
    }
    let keep: Vec<bool> = is_nyquist
        .iter()
        .zip(&g2)
        .map(|(&nyquist, &g)| !nyquist && (has_electrolyte || g > 1e-14))
        .collect();
    let lambda = linear_solve(
        fft,
        &g_vecs,
        &g2,
        &keep,
        &cavity.eps,
        kappa2,
        &cavity.jacobian,
        &mut a,
        tolerance,
    )?;
    let grad = spectral_gradient(fft, &g_vecs, &is_nyquist, &lambda, &mut work)?;
    // (A + d) dlambda = da + div(deps grad lambda) - dd lambda.
    let mut flux = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for i in 0..n {
        for k in 0..3 {
            flux[k][i] = cavity.deps[i] * drho[i] * grad[k][i];
        }
    }
    let div = spectral_divergence(fft, &g_vecs, &is_nyquist, &flux, &mut work, &mut accum)?;
    for i in 0..n {
        da[i] += div[i] - djacobian[i] * lambda[i];
    }
    let dlambda = linear_solve(
        fft,
        &g_vecs,
        &g2,
        &keep,
        &cavity.eps,
        kappa2,
        &cavity.jacobian,
        &mut da,
        tolerance,
    )?;
    let dgrad = spectral_gradient(fft, &g_vecs, &is_nyquist, &dlambda, &mut work)?;
    for i in 0..n {
        let deps = cavity.deps[i] * drho[i];
        let (mut dot, mut ddot) = (0.0, 0.0);
        for k in 0..3 {
            let total = grad_phi_vac[k][i] + solved.grad_phi_pol[k][i];
            let dgrad_total = change.grad_phi_vac[k][i] + tangent.grad_phi_pol[k][i];
            dot += grad[k][i] * total;
            ddot += dgrad[k][i] * total + grad[k][i] * dgrad_total;
            out.grad_phi_vac[k][i] = -deps * grad[k][i] - (cavity.eps[i] - 1.0) * dgrad[k][i];
        }
        out.density[i] -= cavity.d2eps[i] * drho[i] * dot + cavity.deps[i] * ddot;
    }
    if has_electrolyte {
        for i in 0..n {
            let exclude = 1.0 - cavity.s_ion[i];
            let phi = phi_vac[i] + solved.phi_pol[i];
            if nonlinear {
                if exclude > 0.0 {
                    let x = valence * phi / kbt;
                    let (sh, ch, _) = nlpb_sinh_cosh_osm(x);
                    out.phi_vac[i] -= dlambda[i] * cavity.jacobian[i] + lambda[i] * djacobian[i];
                    out.density[i] += 8.0
                        * PI
                        * valence
                        * c_au
                        * (dlambda[i] * cavity.ds_ion[i] * sh
                            + lambda[i] * cavity.d2s_ion[i] * drho[i] * sh
                            + lambda[i] * cavity.ds_ion[i] * ch * valence * dtotal[i] / kbt);
                }
            } else {
                out.phi_vac[i] -= kappa2_eps0
                    * (exclude.max(0.0) * dlambda[i] - cavity.ds_ion[i] * drho[i] * lambda[i]);
                out.density[i] += kappa2_eps0
                    * (cavity.d2s_ion[i] * drho[i] * phi * lambda[i]
                        + cavity.ds_ion[i] * (dtotal[i] * lambda[i] + phi * dlambda[i]));
            }
        }
        out.net_charge = 4.0 * PI * dlambda.iter().sum::<f64>() / volume;
        let held = 4.0 * PI * lambda.iter().sum::<f64>() / volume;
        for k in 0..3 {
            out.virial[k][k] -= out.net_charge * net_charge + held * change.net_charge;
        }
    }
    for i in 0..n {
        let deps = cavity.deps[i] * drho[i];
        for a in 0..3 {
            for b in 0..3 {
                let pol = &solved.grad_phi_pol;
                let dpol = &tangent.grad_phi_pol;
                out.virial[a][b] += deps * grad[a][i] * grad_phi_vac[b][i]
                    + (cavity.eps[i] - 1.0)
                        * (dgrad[a][i] * grad_phi_vac[b][i]
                            + grad[a][i] * change.grad_phi_vac[b][i])
                    + deps * (grad[a][i] * pol[b][i] + pol[a][i] * grad[b][i])
                    + cavity.eps[i]
                        * (dgrad[a][i] * pol[b][i]
                            + grad[a][i] * dpol[b][i]
                            + dpol[a][i] * grad[b][i]
                            + pol[a][i] * dgrad[b][i]);
            }
        }
    }
    if model.surface_tension > 0.0 {
        let grad_s = spectral_gradient(fft, &g_vecs, &is_nyquist, &cavity.s, &mut work)?;
        let ds: Vec<f64> = (0..n).map(|i| cavity.ds[i] * drho[i]).collect();
        let grad_ds = spectral_gradient(fft, &g_vecs, &is_nyquist, &ds, &mut work)?;
        for i in 0..n {
            let norm2: f64 = (0..3).map(|k| grad_s[k][i].powi(2)).sum();
            let reg = (norm2 + 1e-4).sqrt();
            let along: f64 = (0..3).map(|k| grad_s[k][i] * grad_ds[k][i]).sum();
            let iso = model.surface_tension * along / reg * dv;
            for a in 0..3 {
                out.virial[a][a] += iso;
                for b in 0..3 {
                    out.virial[a][b] -= model.surface_tension
                        * ((grad_ds[a][i] * grad_s[b][i] + grad_s[a][i] * grad_ds[b][i]) / reg
                            - grad_s[a][i] * grad_s[b][i] * along / (reg * reg * reg))
                        * dv;
                }
            }
        }
    }
    Ok(out)
}
