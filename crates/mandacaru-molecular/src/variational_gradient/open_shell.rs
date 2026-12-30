//! The relaxed densities of a variational state on an unrestricted Hartree-Fock reference. The
//! model orbitals are the natural orbitals of the total density `P = P_a + P_b`, which depend on
//! the spin orbitals through their occupied spaces only: the response is their eigenvector
//! response (`dN = 0` off the diagonal of `N = Phi^T S P S Phi`), the Lowdin gauge inside exactly
//! degenerate clusters, and one CPHF solve of both spins' occupied-virtual rotations. Every
//! two-body quantity is a structured Coulomb form list built from the Coulomb factors; nothing
//! is `m^4`.
use super::cphf;
use super::extended::{extended_densities, model_block_doubles};
use super::forms::{cross_forms, exchange_forms, model_forms, pair_forms, FormSet};
use super::kernels::{coulomb_exchange, Factors};
use super::{
    eigenframe_residual, lowdin_gauge, require_resolved_cut, sym, FixedDensities,
    VariationalDensities,
};
use crate::real::MolecularReal;
use crate::{
    cholesky_force::truncation_response_with,
    double_factorized::DoubleFactorized,
    frame::degeneracy_tolerance,
    invalid,
    local_correlation::{
        extrapolate_amplitudes, same_spin_amplitude, AbPair, OpenShellLocalState, PLAIN_SWEEPS,
    },
};
use mandacaru_math::Result;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// The relaxed densities of a variational state on an unrestricted Hartree-Fock reference. For a
/// state of a truncated double-factorized model `truncated`, the generalized Fock block of the
/// active orbitals and the energy are those of the truncated leaves
/// ([`truncation_response`], the closed-shell route's own step), and the pivot-side pieces of the
/// truncated derivative are returned in [`VariationalDensities::factorized`]. The natural-orbital
/// selector's response (an MP2 active space) differentiates the dense integrals, as it does for a
/// closed-shell reference: the truncation is in the model block alone.
pub(super) fn relax<R: MolecularReal>(
    integrals: &crate::MolecularIntegrals<R>,
    reference: &crate::MeanField<R>,
    model: &crate::transform::Model<R>,
    active_one: &[R],
    active_two: &[R],
    truncated: Option<&DoubleFactorized<R>>,
    own_frame: bool,
) -> Result<VariationalDensities<R>> {
    reference.require_determinant("the analytic variational force")?;
    if !reference.converged
        || model.spinor
        || reference.coefficients.len() != 2
        || reference.energies.len() != 2
    {
        return Err(invalid(
            "the analytic variational force needs a converged collinear unrestricted reference",
        ));
    }
    let ctx = &integrals.context;
    let m = integrals.m();
    let real = |x: &DMatrix<Complex<R>>| -> Result<DMatrix<R>> {
        if x.iter().any(|v| v.im.mag() > R::constant(1e-10)) || x.shape() != (m, m) {
            return Err(invalid(
                "the analytic variational force needs real reference orbitals",
            ));
        }
        Ok(x.map(|v| v.re))
    };
    let c = [
        real(&reference.coefficients[0])?,
        real(&reference.coefficients[1])?,
    ];
    let eps = [&reference.energies[0], &reference.energies[1]];
    let nocc = reference.particles;
    let v = real(&reference.model_orbitals)?;
    let n = &reference.natural_occupations;
    if n.len() != m {
        return Err(invalid(
            "the unrestricted reference has no natural occupations",
        ));
    }
    let t_indices: Vec<usize> = model
        .frozen_indices
        .iter()
        .chain(&model.orbital_indices)
        .copied()
        .collect();
    let t = t_indices.len();
    let (one_t, two_t) = extended_densities(model.frozen_indices.len(), active_one, active_two)?;
    let eri = R::whole_eri(integrals)?;
    let factors = Factors::new(&eri)?;
    let high = nocc[0].max(nocc[1]);
    // The held objects: the model block (`extended::model_block_doubles`: the arrays of its
    // eigenproblem on the `t (t + 1)/2` symmetric pairs, then the block and the forms, `m t^3`),
    // the amplitude-sized arrays of the open-shell MP2 (six `(o v)^2` each) and a few `m x m`
    // matrices.
    let (va, vb) = (m - nocc[0], m - nocc[1]);
    let amplitudes = if model.orbital_rotation.is_some() {
        nocc[0] * nocc[0] * va * va + nocc[1] * nocc[1] * vb * vb + nocc[0] * nocc[1] * va * vb
    } else {
        0
    };
    let pairs = nocc[0] * va + nocc[1] * vb;
    let hessian = if pairs <= cphf::MATRIX_FREE_ABOVE {
        3 * pairs * pairs
    } else {
        0
    };
    let _memory = ctx.reserve(mandacaru_math::product(&[
        8,
        model_block_doubles(
            model.frozen_indices.len(),
            m,
            t,
            32 * m * m,
            12 * amplitudes + hessian,
        ),
    ])?)?;
    // The state's densities in the natural-orbital frame V: the model orbitals are `V R`, `R` the
    // rotation of an MP2 active space (the identity for an energy selection).
    let rotation = model.orbital_rotation.as_ref();
    let r_full = rotation.map_or_else(|| DMatrix::identity(m, m), |r| r.matrix.map(|x| x.re));
    if t_indices.iter().any(|&i| i >= m) {
        return Err(invalid("every model orbital must be in the basis"));
    }
    let rt = DMatrix::from_fn(m, t, |i, j| r_full[(i, t_indices[j])]);
    let gamma = &rt * DMatrix::from_row_slice(t, t, &one_t) * rt.transpose();
    let one_ortho = DMatrix::from_row_slice(m, m, integrals.one.as_slice());
    let h = v.tr_mul(&one_ortho) * &v;
    // The generalized Fock F_rp = sum h_rq gamma_qp + sum <rq|su> Gamma_pqsu and the energy; the
    // model block is the raw density against the `(r c | b d)` integrals of `m t^3`.
    let ct = &v * &rt;
    let block = factors.model_block(&v, &ct);
    let mut f_t = DMatrix::<R>::zeros(m, t);
    for a in 0..t {
        for b in 0..t {
            for k in 0..t {
                for d in 0..t {
                    let density = two_t[((a * t + b) * t + k) * t + d];
                    if density == R::constant(0.) {
                        continue;
                    }
                    for r in 0..m {
                        f_t[(r, a)] += density * block[((r * t + k) * t + b) * t + d];
                    }
                }
            }
        }
    }
    drop(block);
    // The truncated leaves change the active-active-active-active part of the generalized Fock
    // matrix (and so the energy `1/2 rt . f_t`): the frozen and cross blocks keep the exact
    // factors.
    let truncation = match truncated {
        Some(factorized) => {
            let frozen = model.frozen_indices.len();
            let active = ct.columns(frozen, model.orbital_indices.len()).into_owned();
            let response = truncation_response_with(
                ctx,
                &eri,
                integrals.paw_supercell.as_ref().map(|s| s.columns.as_ref()),
                factorized,
                &active,
                active_two,
                integrals.fitted(),
            )?;
            let delta = v.tr_mul(&response.fock);
            for a in 0..model.orbital_indices.len() {
                for r in 0..m {
                    f_t[(r, frozen + a)] += delta[(r, a)];
                }
            }
            Some(response)
        }
        None => None,
    };
    let model_fock = &f_t * rt.transpose();
    let energy = integrals.nuclear_for(reference.particles[0] + reference.particles[1])
        + h.component_mul(&gamma).sum()
        + R::constant(0.5) * rt.component_mul(&f_t).sum();
    let mut set = FormSet::new();
    model_forms(&mut set, &two_t, t, &rt)?;
    drop(two_t);
    // An MP2 active space: R is a function of the V-frame integrals alone (the open-shell MP2 of
    // `correlation::open_shell_natural_orbitals` on the determinant of the lowest n_a, n_b V
    // orbitals), so its response is a pair of effective densities in V added to the state's,
    // after which V's own response below is unchanged.
    let mut boys_g_mo: Option<DMatrix<R>> = None;
    let mut boys_gradient: Option<Vec<R>> = None;
    let (gamma, fock) = match rotation {
        None => {
            let fock = &h * &gamma + &model_fock;
            (gamma, fock)
        }
        Some(rotation) => {
            let occupations = &rotation.occupations;
            if occupations.len() != m || high >= m {
                return Err(invalid(
                    "the MP2 rotation does not match the unrestricted reference",
                ));
            }
            require_resolved_cut(
                occupations,
                &[0..nocc[0].min(nocc[1]), high..m],
                &model.frozen_indices,
                &model.orbital_indices,
            )?;
            let fock = &h * &gamma + &model_fock;
            // The adjoint of the virtual natural orbitals (eigenvectors of the MP2 density's
            // block from `high` up), zero inside an exactly degenerate cluster.
            let q_phi = r_full.transpose() * (&fock - fock.transpose()) * &r_full;
            let k = m - high;
            let rb = DMatrix::from_fn(k, k, |i, j| r_full[(high + i, high + j)]);
            let y = DMatrix::from_fn(k, k, |a, b| {
                let (na, nb) = (occupations[high + a], occupations[high + b]);
                if a == b || (nb - na).mag() < degeneracy_tolerance::<R>() {
                    R::constant(0.)
                } else {
                    q_phi[(high + a, high + b)] / (nb - na)
                }
            });
            let block = &rb * y * rb.transpose();
            let mut d_bar = DMatrix::<R>::zeros(m, m);
            d_bar.view_mut((high, high), (k, k)).copy_from(&block);
            // The selector also rotates the active doubly occupied orbitals (below min(n_a, n_b),
            // frozen ones excepted) by the eigenvectors of the MP2 density's occupied block: the
            // same adjoint there.
            let keep: Vec<usize> = (0..nocc[0].min(nocc[1]))
                .filter(|i| !model.frozen_indices.contains(i))
                .collect();
            let kk = keep.len();
            let rk = DMatrix::from_fn(kk, kk, |i, j| r_full[(keep[i], keep[j])]);
            let yk = DMatrix::from_fn(kk, kk, |a, b| {
                let (na, nb) = (occupations[keep[a]], occupations[keep[b]]);
                if a == b || (nb - na).mag() < degeneracy_tolerance::<R>() {
                    R::constant(0.)
                } else {
                    q_phi[(keep[a], keep[b])] / (nb - na)
                }
            });
            let occupied_block = &rk * yk * rk.transpose();
            for (i, &p) in keep.iter().enumerate() {
                for (j, &q) in keep.iter().enumerate() {
                    d_bar[(p, q)] = occupied_block[(i, j)];
                }
            }
            let mut bar = FormSet::new();
            let (p_bar, boys) = open_shell_mp2_lagrangian(
                &factors,
                &eri,
                (&v, &h),
                Mp2State {
                    nocc,
                    d_bar: &d_bar,
                    rotation: &r_full,
                    occupations,
                    keep: &keep,
                    correlation_energy: rotation.correlation_energy,
                    local: rotation.local.as_ref().map(|l| (integrals, l)),
                },
                &mut bar,
            )?;
            // The generalized Fock of the symmetrized density: F_rp = sum_k lambda_k (J(x_k) x_k)_rp.
            let mut bar_fock = DMatrix::<R>::zeros(m, m);
            for form in bar.entries() {
                let x = form.dense();
                let j = v.tr_mul(&factors.coulomb(&(&v * &x * v.transpose()))) * &v;
                bar_fock += (j * &x) * form.lambda;
            }
            set.extend(bar);
            let gamma = gamma + p_bar;
            let fock = &h * &gamma + &model_fock + bar_fock;
            if let Some(boys) = boys {
                boys_g_mo = Some(boys.g_mo);
                boys_gradient = Some(boys.ao_gradient);
            }
            (gamma, fock)
        }
    };
    // Everything in the natural-orbital frame: T_s = V^T C_s maps spin-frame matrices into it.
    let tmap = [v.tr_mul(&c[0]), v.tr_mul(&c[1])];
    // Reference Fock matrix and KS response (when `reference.functional.is_some()`).
    let ks = if reference.functional.is_some() {
        let model_kind = crate::excitations::gradient::check(
            integrals,
            reference,
            &crate::excitations::Request::new(1),
        )?;
        let ground = crate::excitations::gradient::Ground::new(
            integrals,
            reference,
            vec![
                (nocc[0], eps[0].to_vec(), c[0].clone()),
                (nocc[1], eps[1].to_vec(), c[1].clone()),
            ],
            model_kind,
        )?;
        Some(ground)
    } else {
        None
    };
    let spin_fock: Vec<DMatrix<R>> = match &ks {
        Some(ground) => {
            let focks = ground.focks()?;
            (0..2).map(|s| c[s].tr_mul(&focks[s]) * &c[s]).collect()
        }
        None => {
            let occupied_density = |s: usize| {
                let occupied = c[s].columns(0, nocc[s]).into_owned();
                &occupied * occupied.transpose()
            };
            let p_ortho = [occupied_density(0), occupied_density(1)];
            let (j0, k0) = crate::scf::real_jk(&eri, m, &p_ortho[0]);
            let (j1, k1) = crate::scf::real_jk(&eri, m, &p_ortho[1]);
            let j_total = &j0 + &j1;
            let k_spin = [k0, k1];
            (0..2)
                .map(|s| c[s].tr_mul(&(&one_ortho + &j_total - &k_spin[s])) * &c[s])
                .collect()
        }
    };
    let stationarity = (0..2)
        .flat_map(|s| (0..nocc[s]).flat_map(move |i| (nocc[s]..m).map(move |a| (s, i, a))))
        .fold(R::ZERO, |w, (s, i, a)| w.larger(spin_fock[s][(a, i)].mag()));
    if stationarity > super::floor::<R>(1e-6) {
        return Err(invalid(format!(
            "the reference is not stationary: its occupied-virtual Fock elements reach {stationarity:.2e}, above the \
             1e-6 the CPHF response assumes"
        )));
    }
    let g_phi = &fock * R::constant(2.);
    let mut antisymmetric = &g_phi - g_phi.transpose();
    if let Some(g_mo) = &boys_g_mo {
        antisymmetric += g_mo - g_mo.transpose();
    }
    // The deterministic frame of a cut cluster: its orbitals follow the lab-frame operators, which
    // couple them to the off-cluster rotations (added to A here) and move with the geometry.
    let cluster_frame = if own_frame {
        crate::frame::frame_response(integrals, reference, &v, &antisymmetric)?
    } else {
        None
    };
    let antisymmetric = match &cluster_frame {
        Some(response) => &antisymmetric + &response.antisymmetric,
        None => antisymmetric,
    };
    // Off a degenerate cluster: K_pq = -(S_pq (n_p + n_q) / 2 + dP_pq) / (n_p - n_q).
    let mut omega = DMatrix::<R>::zeros(m, m);
    let mut cluster = DMatrix::<R>::zeros(m, m);
    for p in 0..m {
        for q in 0..p {
            if (n[p] - n[q]).mag() >= degeneracy_tolerance::<R>() {
                let w = antisymmetric[(p, q)] / (n[p] - n[q]);
                omega[(p, q)] = w;
                omega[(q, p)] = w;
            } else {
                cluster[(p, q)] = antisymmetric[(p, q)];
                cluster[(q, p)] = -antisymmetric[(p, q)];
            }
        }
    }
    // Sigma: coefficients of S^(x) in the natural-orbital frame (phi) and each spin frame.
    let mut sigma_phi = -&g_phi * R::constant(0.5)
        - DMatrix::from_fn(m, m, |p, q| {
            R::constant(0.25) * omega[(p, q)] * (n[p] + n[q])
        });
    if let Some(g_mo) = &boys_g_mo {
        sigma_phi -= g_mo * R::constant(0.5);
    }
    // A solvated Hartree-Fock reference: its frozen reaction field moves with the density `D`,
    // and the energy changes by `tr[(gamma - D) dV]`.
    let ortho_reaction = |x: &DMatrix<R>| integrals.reaction_response(x);
    let reaction: Option<cphf::Reaction<'_, R>> = match &integrals.reaction {
        Some(_) => Some(&ortho_reaction),
        None => None,
    };
    let state_reaction = match reaction {
        Some(reaction) => {
            let mut change = &v * sym(&gamma) * v.transpose();
            for s in 0..2 {
                let occupied = c[s].columns(0, nocc[s]).into_owned();
                change -= &occupied * occupied.transpose();
            }
            Some(reaction(&change)?)
        }
        None => None,
    };
    // dP_phi = T_s Delta_s T_s^T: G_s[r, k] += -(T_s^T omega T_s)[r, k] for the occupied k.
    let mut g_spin: Vec<DMatrix<R>> = (0..2)
        .map(|s| {
            let mapped = tmap[s].transpose() * &omega * &tmap[s];
            DMatrix::from_fn(m, m, |r, k| {
                if k < nocc[s] {
                    -mapped[(r, k)]
                } else {
                    R::constant(0.)
                }
            })
        })
        .collect();
    if let Some(response) = &state_reaction {
        for s in 0..2 {
            let mapped = c[s].tr_mul(response) * &c[s];
            for k in 0..nocc[s] {
                for r in 0..m {
                    g_spin[s][(r, k)] += R::constant(2.) * mapped[(r, k)];
                }
            }
        }
    }
    let mut sigma_spin: Vec<DMatrix<R>> = g_spin.iter().map(|g| -g * R::constant(0.5)).collect();
    let mut lambda_spin = [DMatrix::<R>::zeros(m, m), DMatrix::<R>::zeros(m, m)];
    // CPHF / CPKS over both spins' occupied-virtual rotations.
    let mut z_spin = [DMatrix::<R>::zeros(m, m), DMatrix::<R>::zeros(m, m)];
    let cphf_residual = if pairs == 0 {
        R::constant(0.)
    } else if ks.is_some() {
        let unrestricted = crate::excitations::Unrestricted::new(
            integrals,
            reference,
            mandacaru_models::realtime::Kernel::Adiabatic,
        )?;
        let maps = [0, 1].map(|s| unrestricted.orbitals(s).tr_mul(&c[s]));
        let mut rhs_sia = Vec::with_capacity(pairs);
        for s in 0..2 {
            let (o, v_s) = (nocc[s], m - nocc[s]);
            let map_o = maps[s].view((0, 0), (o, o));
            let map_v = maps[s].view((o, o), (v_s, v_s));
            let rhs_c =
                DMatrix::from_fn(v_s, o, |a, i| g_spin[s][(o + a, i)] - g_spin[s][(i, o + a)]);
            let rhs_u = map_v * rhs_c * map_o.transpose();
            for i in 0..o {
                for a in 0..v_s {
                    rhs_sia.push(rhs_u[(a, i)]);
                }
            }
        }
        let (z_sia, residual) = cphf::solve(
            &unrestricted,
            &DVector::from_vec(rhs_sia),
            cphf::MATRIX_FREE_ABOVE,
        )?;
        let mut offset = 0;
        for s in 0..2 {
            let (o, v_s) = (nocc[s], m - nocc[s]);
            let map_o = maps[s].view((0, 0), (o, o));
            let map_v = maps[s].view((o, o), (v_s, v_s));
            let z_u = DMatrix::from_fn(v_s, o, |a, i| z_sia[offset + i * v_s + a]);
            offset += o * v_s;
            let z_c = map_v.transpose() * z_u * map_o;
            for a in 0..v_s {
                for i in 0..o {
                    z_spin[s][(o + a, i)] = z_c[(a, i)];
                    z_spin[s][(i, o + a)] = z_c[(a, i)];
                }
            }
        }
        residual
    } else {
        let hessian = cphf::Open {
            eri: &eri,
            c: [&c[0], &c[1]],
            nocc,
            energies: [eps[0].as_slice(), eps[1].as_slice()],
            reaction,
        };
        let open_pairs = hessian.pairs();
        let rhs = DVector::from_fn(open_pairs.len(), |row, _| {
            let (s, a, i) = open_pairs[row];
            g_spin[s][(a, i)] - g_spin[s][(i, a)]
        });
        let (z, residual) = if reaction.is_some() {
            cphf::resolved_conjugate_gradients(&hessian, &rhs)?
        } else {
            cphf::solve(&hessian, &rhs, cphf::MATRIX_FREE_ABOVE)?
        };
        for (row, &(s, a, i)) in open_pairs.iter().enumerate() {
            z_spin[s][(a, i)] = z[row];
            z_spin[s][(i, a)] = z[row];
        }
        residual
    };
    // -z . R: the explicit Fock derivative, the overlap terms and the Fock response's overlap part.
    let f1_spin = match &ks {
        Some(ground) => ground.fock1([&z_spin[0], &z_spin[1]])?.0,
        None => {
            let z_ortho = [
                &c[0] * &z_spin[0] * c[0].transpose(),
                &c[1] * &z_spin[1] * c[1].transpose(),
            ];
            let (jz0, kz0) = crate::scf::real_jk(&eri, m, &z_ortho[0]);
            let (jz1, kz1) = crate::scf::real_jk(&eri, m, &z_ortho[1]);
            let mut jz = &jz0 + &jz1;
            if let Some(reaction) = reaction {
                jz += reaction(&(&z_ortho[0] + &z_ortho[1]))?;
            }
            let kz = [kz0, kz1];
            [0, 1].map(|s| c[s].tr_mul(&(&jz - &kz[s])) * &c[s])
        }
    };
    for s in 0..2 {
        lambda_spin[s] -= &z_spin[s] * R::constant(0.5);
        sigma_spin[s] += DMatrix::from_fn(m, m, |p, q| {
            R::constant(0.25) * z_spin[s][(p, q)] * (eps[s][p] + eps[s][q])
        });
        for r in 0..m {
            for k in 0..nocc[s] {
                sigma_spin[s][(r, k)] += R::constant(0.5) * f1_spin[s][(r, k)];
            }
        }
    }
    // The explicit densities in the natural-orbital frame: for HF, fold `lambda_spin` into
    // `gamma_phi` and Coulomb/exchange forms; for KS, contract `lambda_spin` with `F_KS^(x)`.
    let mut gamma_phi = gamma;
    let kohn_sham_gradient = match &ks {
        Some(ground) => {
            Some(ground.ks_orbital_gradient([&sym(&lambda_spin[0]), &sym(&lambda_spin[1])])?)
        }
        None => {
            let mut coulomb = DMatrix::<R>::zeros(m, m);
            let mut exchange = Vec::with_capacity(2);
            for s in 0..2 {
                let mapped = &tmap[s] * &lambda_spin[s] * tmap[s].transpose();
                gamma_phi += &mapped;
                coulomb += &mapped;
                exchange.push((mapped, tmap[s].columns(0, nocc[s]).into_owned()));
            }
            let p_total = &tmap[0]
                * DMatrix::from_fn(m, m, |p, q| {
                    if p == q && p < nocc[0] {
                        R::constant(1.)
                    } else {
                        R::constant(0.)
                    }
                })
                * tmap[0].transpose()
                + &tmap[1]
                    * DMatrix::from_fn(m, m, |p, q| {
                        if p == q && p < nocc[1] {
                            R::constant(1.)
                        } else {
                            R::constant(0.)
                        }
                    })
                    * tmap[1].transpose();
            cross_forms(&mut set, &coulomb, &p_total, R::constant(1.));
            for (mapped, occupied) in &exchange {
                exchange_forms(&mut set, mapped, occupied, -R::constant(1.))?;
            }
            None
        }
    };
    let phi = &integrals.lowdin * &v;
    let mut sigma_ao = &phi * sym(&sigma_phi) * phi.transpose();
    for s in 0..2 {
        let a = &integrals.lowdin * &c[s];
        sigma_ao += &a * sym(&sigma_spin[s]) * a.transpose();
    }
    sigma_ao += lowdin_gauge(integrals, &v, &cluster)?;
    if let Some(response) = &cluster_frame {
        // The added off-cluster rotations are orthonormal-frame ones: their Lowdin part.
        sigma_ao -= lowdin_gauge(integrals, &v, &response.antisymmetric)?;
        sigma_ao += &response.overlap;
    }
    let factorized = truncation.map(|truncation| {
        let frame = &integrals.lowdin * &truncation.orbitals;
        truncation.into_action(frame)
    });
    let weighted = -sigma_ao;
    let densities = FixedDensities {
        one: &phi * sym(&gamma_phi) * phi.transpose(),
        weighted,
        frame: phi,
        two: set.finish()?,
        cluster_frame: cluster_frame.map(|response| response.explicit),
    };
    Ok(VariationalDensities {
        densities,
        energy,
        stationarity,
        cphf_residual,
        factorized,
        spin_orbit: None,
        orbital_response: None,
        boys_gradient,
        kohn_sham_gradient,
    })
}

/// One spin channel of the open-shell MP2 reference in the V frame: semicanonical occupied and
/// virtual orbitals (columns over V), their energies and the singles.
struct OpenShellSpin<R> {
    co: DMatrix<R>,
    cv: DMatrix<R>,
    eo: Vec<R>,
    ev: Vec<R>,
    t1: DMatrix<R>,
}

/// The open-shell MP2 of [`open_shell_mp2_lagrangian`] in the V frame: semicanonical spins, the
/// same-spin and opposite-spin amplitudes with their denominators, the correlation energy and the
/// spin-summed second-order density (as `correlation::open_shell_natural_orbitals` builds it).
struct OpenShellMp2<R> {
    spins: Vec<OpenShellSpin<R>>,
    same: Vec<(Vec<R>, Vec<R>)>,
    t_ab: Vec<R>,
    d_ab: Vec<R>,
    correlation: R,
    density: DMatrix<R>,
}

fn open_shell_mp2<R: MolecularReal>(
    factors: &Factors<'_, R>,
    eri: &crate::integrals::Eri<R>,
    v_frame: &DMatrix<R>,
    h: &DMatrix<R>,
    nocc: [usize; 2],
) -> Result<OpenShellMp2<R>> {
    let m = factors.m();
    let spin_density = |s: usize| {
        DMatrix::from_fn(m, m, |p, q| {
            if p == q && p < nocc[s] {
                R::constant(1.)
            } else {
                R::constant(0.)
            }
        })
    };
    let fock: Vec<DMatrix<R>> = {
        let channels = [
            coulomb_exchange(eri, v_frame, &spin_density(0)),
            coulomb_exchange(eri, v_frame, &spin_density(1)),
        ];
        let coulomb = &channels[0].0 + &channels[1].0;
        (0..2)
            .map(|s| sym(&(h + &coulomb - &channels[s].1)))
            .collect()
    };
    let gap = |value: R| -> Result<R> {
        if value.mag() < R::constant(1e-10) {
            Err(invalid(
                "open-shell MP2 met a vanishing orbital-energy denominator (a degenerate frontier)",
            ))
        } else {
            Ok(value)
        }
    };
    let mut spins = Vec::with_capacity(2);
    for (s, f) in fock.iter().enumerate() {
        let (o, v) = (nocc[s], m - nocc[s]);
        let mut co = DMatrix::<R>::zeros(m, o);
        let mut cv = DMatrix::<R>::zeros(m, v);
        let (mut eo, mut ev) = (vec![], vec![]);
        if o > 0 {
            let (e, w) = mandacaru_math::linalg::real_eigen(f.view((0, 0), (o, o)).into_owned())?;
            co.view_mut((0, 0), (o, o)).copy_from(&w);
            eo = e;
        }
        if v > 0 {
            let (e, w) = mandacaru_math::linalg::real_eigen(f.view((o, o), (v, v)).into_owned())?;
            cv.view_mut((o, 0), (v, v)).copy_from(&w);
            ev = e;
        }
        let f_ov = co.transpose() * f * &cv;
        let mut t1 = DMatrix::<R>::zeros(o, v);
        for i in 0..o {
            for a in 0..v {
                t1[(i, a)] = f_ov[(i, a)] / gap(eo[i] - ev[a])?;
            }
        }
        spins.push(OpenShellSpin { co, cv, eo, ev, t1 });
    }
    let mut correlation = R::constant(0.);
    for (s, spin) in spins.iter().enumerate() {
        let f_ov = spin.co.transpose() * &fock[s] * &spin.cv;
        correlation += f_ov.component_mul(&spin.t1).sum();
    }
    // Same-spin pairs: t_ijab = <ij||ab> / D_ijab, the full antisymmetric array.
    let mut same = Vec::with_capacity(2);
    for spin in &spins {
        let (o, v) = (spin.eo.len(), spin.ev.len());
        // <ij|ab> = (ia|jb) of the semicanonical orbitals, laid out [i][j][a][b].
        let g = if o > 0 && v > 0 {
            // The orbitals are coefficients over the V frame; the factors are in the orthonormal basis.
            let pairs = factors.ov_matrix(&(v_frame * &spin.co), &(v_frame * &spin.cv));
            let mut g = vec![R::constant(0.); o * o * v * v];
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            g[((i * o + j) * v + a) * v + b] = pairs[(i * v + a, j * v + b)];
                        }
                    }
                }
            }
            g
        } else {
            vec![]
        };
        let at = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
        let mut t = vec![R::constant(0.); g.len()];
        let mut denominator = vec![R::constant(0.); g.len()];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let anti = g[at(i, j, a, b)] - g[at(i, j, b, a)];
                        let d = spin.eo[i] + spin.eo[j] - spin.ev[a] - spin.ev[b];
                        let value = if anti == R::constant(0.) {
                            R::constant(0.)
                        } else {
                            anti / gap(d)?
                        };
                        t[at(i, j, a, b)] = value;
                        denominator[at(i, j, a, b)] = d;
                        correlation += R::constant(0.25) * anti * value;
                    }
                }
            }
        }
        same.push((t, denominator));
    }
    let (alpha, beta) = (&spins[0], &spins[1]);
    let (oa, va, ob, vb) = (alpha.eo.len(), alpha.ev.len(), beta.eo.len(), beta.ev.len());
    let g_ab = if oa > 0 && ob > 0 && va > 0 && vb > 0 {
        let (co_a, cv_a) = (v_frame * &alpha.co, v_frame * &alpha.cv);
        let (co_b, cv_b) = (v_frame * &beta.co, v_frame * &beta.cv);
        let pairs = factors.cross_matrix((&co_a, &cv_a), (&co_b, &cv_b));
        let mut g = vec![R::constant(0.); oa * ob * va * vb];
        for i in 0..oa {
            for j in 0..ob {
                for a in 0..va {
                    for b in 0..vb {
                        g[((i * ob + j) * va + a) * vb + b] = pairs[(i * va + a, j * vb + b)];
                    }
                }
            }
        }
        g
    } else {
        vec![]
    };
    let ab = |i: usize, j: usize, a: usize, b: usize| ((i * ob + j) * va + a) * vb + b;
    let mut t_ab = vec![R::constant(0.); g_ab.len()];
    let mut d_ab = vec![R::constant(0.); g_ab.len()];
    if !g_ab.is_empty() {
        for i in 0..oa {
            for j in 0..ob {
                for a in 0..va {
                    for b in 0..vb {
                        let d = alpha.eo[i] + beta.eo[j] - alpha.ev[a] - beta.ev[b];
                        let value = g_ab[ab(i, j, a, b)] / gap(d)?;
                        t_ab[ab(i, j, a, b)] = value;
                        d_ab[ab(i, j, a, b)] = d;
                        correlation += g_ab[ab(i, j, a, b)] * value;
                    }
                }
            }
        }
    }
    // The spin-summed second-order density in V (as the selector builds it), and its check.
    let mut density = DMatrix::<R>::zeros(m, m);
    for (s, spin) in spins.iter().enumerate() {
        let (o, v) = (spin.eo.len(), spin.ev.len());
        let t = &same[s].0;
        let at = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
        let mut vir = spin.t1.transpose() * &spin.t1;
        let mut occ = -(&spin.t1 * spin.t1.transpose());
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let x = t[at(i, j, a, b)];
                        if x == R::constant(0.) {
                            continue;
                        }
                        for c in 0..v {
                            vir[(a, c)] += R::constant(0.5) * x * t[at(i, j, c, b)];
                        }
                        for k in 0..o {
                            occ[(i, k)] -= R::constant(0.5) * x * t[at(k, j, a, b)];
                        }
                    }
                }
            }
        }
        if !t_ab.is_empty() {
            for i in 0..oa {
                for j in 0..ob {
                    for a in 0..va {
                        for b in 0..vb {
                            let x = t_ab[ab(i, j, a, b)];
                            if s == 0 {
                                for c in 0..va {
                                    vir[(a, c)] += x * t_ab[ab(i, j, c, b)];
                                }
                                for k in 0..oa {
                                    occ[(i, k)] -= x * t_ab[ab(k, j, a, b)];
                                }
                            } else {
                                for c in 0..vb {
                                    vir[(b, c)] += x * t_ab[ab(i, j, a, c)];
                                }
                                for k in 0..ob {
                                    occ[(j, k)] -= x * t_ab[ab(i, k, a, b)];
                                }
                            }
                        }
                    }
                }
            }
        }
        density += &spin.co * occ * spin.co.transpose() + &spin.cv * vir * spin.cv.transpose();
    }
    let density = sym(&density);
    Ok(OpenShellMp2 {
        spins,
        same,
        t_ab,
        d_ab,
        correlation,
        density,
    })
}

/// The response of an open-shell MP2 active space (`correlation::open_shell_natural_orbitals`) to
/// the V-frame integrals: given `d_bar`, the adjoint of the spin-summed MP2 density on its
/// virtual block and on the active doubly occupied orbitals `keep` (the selector diagonalizes both;
/// `dE = <d_bar, d gamma_MP2>`), the effective one-body density `P` (returned) and the two-body
/// density `Gamma` (V frame, energy `1/2 sum Gamma <pq|rs>`, symmetrized over the eight
/// permutations of a real `<pq|rs>`) as Coulomb forms added to `forms`, with
/// `<d_bar, d gamma_MP2> = <P, dh> + 1/2 <Gamma, d<pq|rs>>`.
///
/// The density is an orbital-invariant function of each spin's Fock blocks `f^s = h + J[D_a +
/// D_b] - K[D_s]` (`D_s` the lowest `n_s` V orbitals) and of the integrals: the amplitude
/// equations `sum_b t_ib f_ba - sum_j f_ij t_ja + f_ia = 0` (singles), and the same with two
/// virtual and two occupied indices for the same-spin (antisymmetrized) and opposite-spin pairs,
/// are solved in the semicanonical blocks, where they are diagonal; the multipliers
/// `tbar = (dL/dt) / D` then give the Fock-block and integral coefficients, carried back to V.
/// The selector's density and correlation energy are rebuilt here and must match (the natural
/// orbitals diagonalize the virtual block to 1e-11, the energy to 1e-9 relative), or it refuses.
struct Mp2State<'a, R: MolecularReal> {
    nocc: [usize; 2],
    d_bar: &'a DMatrix<R>,
    rotation: &'a DMatrix<R>,
    occupations: &'a [R],
    keep: &'a [usize],
    correlation_energy: R,
    local: Option<(
        &'a crate::MolecularIntegrals<R>,
        &'a crate::local_correlation::Selection,
    )>,
}

fn open_shell_mp2_lagrangian<R: MolecularReal>(
    factors: &Factors<'_, R>,
    eri: &crate::integrals::Eri<R>,
    (v_frame, h): (&DMatrix<R>, &DMatrix<R>),
    state: Mp2State<'_, R>,
    forms: &mut FormSet<R>,
) -> Result<(DMatrix<R>, Option<super::BoysResponse<R>>)> {
    let Mp2State {
        nocc,
        d_bar,
        rotation,
        occupations,
        keep,
        correlation_energy,
        local,
    } = state;
    if let Some((integrals, local_sel)) = local {
        return open_shell_dlpno_mp2_lagrangian(
            factors,
            integrals,
            v_frame,
            nocc,
            d_bar,
            rotation,
            occupations,
            correlation_energy,
            local_sel,
            forms,
        );
    }
    let m = factors.m();
    let high = nocc[0].max(nocc[1]);
    let OpenShellMp2 {
        spins,
        same,
        t_ab,
        d_ab,
        correlation,
        density,
    } = open_shell_mp2(factors, eri, v_frame, h, nocc)?;
    if (correlation - correlation_energy).mag()
        > super::floor::<R>(1e-9) * correlation_energy.mag().larger(R::constant(1e-3))
    {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "the natural-orbital response of this unrestricted selection: the rebuilt open-shell MP2 correlation \
             energy {correlation:.12e} is not the selector's {correlation_energy:.12e}"
        )));
    }
    let (alpha, beta) = (&spins[0], &spins[1]);
    let (oa, va, ob, vb) = (alpha.eo.len(), alpha.ev.len(), beta.eo.len(), beta.ev.len());
    let ab = |i: usize, j: usize, a: usize, b: usize| ((i * ob + j) * va + a) * vb + b;
    let k = m - high;
    let rb = DMatrix::from_fn(k, k, |i, j| rotation[(high + i, high + j)]);
    let rotated = rb.transpose() * density.view((high, high), (k, k)) * &rb;
    let residual = eigenframe_residual(&rotated, &occupations[high..]);
    let kk = keep.len();
    let rk = DMatrix::from_fn(kk, kk, |i, j| rotation[(keep[i], keep[j])]);
    let occupied_rotated =
        rk.transpose() * DMatrix::from_fn(kk, kk, |i, j| density[(keep[i], keep[j])]) * &rk;
    let kept_occupations: Vec<R> = keep.iter().map(|&i| occupations[i]).collect();
    let residual = residual.max(eigenframe_residual(&occupied_rotated, &kept_occupations));
    if residual > super::floor::<R>(1e-11) {
        return Err(invalid(format!(
            "the natural orbitals of the unrestricted active space do not diagonalize its open-shell MP2 density \
             (off-diagonal {residual:.2e}): the eigenvector response needs exact eigenvectors"
        )));
    }
    // The multipliers: tbar = (dL_D / dt) / D in the semicanonical blocks.
    let bar_v: Vec<DMatrix<R>> = spins
        .iter()
        .map(|s| s.cv.transpose() * d_bar * &s.cv)
        .collect();
    let bar_o: Vec<DMatrix<R>> = spins
        .iter()
        .map(|s| s.co.transpose() * d_bar * &s.co)
        .collect();
    let mut p_bar = DMatrix::<R>::zeros(m, m);
    let mut f_bar: Vec<(DMatrix<R>, DMatrix<R>, DMatrix<R>)> = spins
        .iter()
        .map(|s| {
            let (o, v) = (s.eo.len(), s.ev.len());
            (
                DMatrix::zeros(o, o),
                DMatrix::zeros(v, v),
                DMatrix::zeros(o, v),
            )
        })
        .collect();
    for (s, spin) in spins.iter().enumerate() {
        let (o, v) = (spin.eo.len(), spin.ev.len());
        let bar = &bar_v[s];
        let bar_occ = &bar_o[s];
        // Singles: dL_D/dt1 = 2 t1 bar_v - 2 bar_o t1 (the occupied density is -t1 t1^T).
        let x1 = &spin.t1 * bar * R::constant(2.) - bar_occ * &spin.t1 * R::constant(2.);
        let tbar1 = DMatrix::from_fn(o, v, |i, a| x1[(i, a)] / (spin.eo[i] - spin.ev[a]));
        let (oo, vv, ov) = &mut f_bar[s];
        *ov += &tbar1;
        *vv += spin.t1.transpose() * &tbar1;
        *oo -= &tbar1 * spin.t1.transpose();
        // Same-spin pairs: dL_D/dt_ijab = sum_e bar_ae t_ijeb.
        let (t, denominator) = &same[s];
        if t.is_empty() {
            continue;
        }
        let at = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
        let mut tbar = vec![R::constant(0.); t.len()];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        // Virtual: sum_e bar_ae t_ijeb; occupied (-1/2 sum t_ikab t_jkab): -sum_l bar_il t_ljab.
                        let x: R = (0..v).map(|e| bar[(a, e)] * t[at(i, j, e, b)]).sum::<R>()
                            - (0..o)
                                .map(|l| bar_occ[(i, l)] * t[at(l, j, a, b)])
                                .sum::<R>();
                        tbar[at(i, j, a, b)] = if x == R::constant(0.) {
                            R::constant(0.)
                        } else {
                            x / denominator[at(i, j, a, b)]
                        };
                    }
                }
            }
        }
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let y = tbar[at(i, j, a, b)];
                        if y == R::constant(0.) {
                            continue;
                        }
                        // R_ijab: sum_c f_ac t_ijcb + f_bc t_ijac - sum_k f_ki t_kjab + f_kj t_ikab.
                        for c in 0..v {
                            vv[(a, c)] += y * t[at(i, j, c, b)];
                            vv[(b, c)] += y * t[at(i, j, a, c)];
                        }
                        for k in 0..o {
                            oo[(k, i)] -= y * t[at(k, j, a, b)];
                            oo[(k, j)] -= y * t[at(i, k, a, b)];
                        }
                    }
                }
            }
        }
        // Gamma += 2 c over the sets (co, co, cv, cv), c = tbar_ijab - tbar_ijba: the pair matrix
        // over the occupied-virtual pairs of the spin.
        let mut pair = DMatrix::<R>::zeros(o * v, o * v);
        for i in 0..o {
            for a in 0..v {
                for j in 0..o {
                    for b in 0..v {
                        pair[(i * v + a, j * v + b)] = tbar[at(i, j, a, b)] - tbar[at(i, j, b, a)];
                    }
                }
            }
        }
        pair_forms(forms, &[(&spin.co, &spin.cv)], &pair, R::constant(0.5))?;
    }
    if !t_ab.is_empty() {
        let (bar_a, bar_b) = (&bar_v[0], &bar_v[1]);
        let (occ_a, occ_b) = (&bar_o[0], &bar_o[1]);
        let mut tbar = vec![R::constant(0.); t_ab.len()];
        for i in 0..oa {
            for j in 0..ob {
                for a in 0..va {
                    for c in 0..vb {
                        let x: R = R::constant(2.)
                            * (0..va)
                                .map(|b| bar_a[(a, b)] * t_ab[ab(i, j, b, c)])
                                .sum::<R>()
                            + R::constant(2.)
                                * (0..vb)
                                    .map(|d| bar_b[(c, d)] * t_ab[ab(i, j, a, d)])
                                    .sum::<R>()
                            - R::constant(2.)
                                * (0..oa)
                                    .map(|k| occ_a[(i, k)] * t_ab[ab(k, j, a, c)])
                                    .sum::<R>()
                            - R::constant(2.)
                                * (0..ob)
                                    .map(|k| occ_b[(j, k)] * t_ab[ab(i, k, a, c)])
                                    .sum::<R>();
                        tbar[ab(i, j, a, c)] = x / d_ab[ab(i, j, a, c)];
                    }
                }
            }
        }
        for i in 0..oa {
            for j in 0..ob {
                for a in 0..va {
                    for b in 0..vb {
                        let y = tbar[ab(i, j, a, b)];
                        if y == R::constant(0.) {
                            continue;
                        }
                        // R_ijab: sum_c f^a_ac t_ijcb + f^b_bc t_ijac - sum_k f^a_ki t_kjab + f^b_kj t_ikab.
                        for c in 0..va {
                            f_bar[0].1[(a, c)] += y * t_ab[ab(i, j, c, b)];
                        }
                        for c in 0..vb {
                            f_bar[1].1[(b, c)] += y * t_ab[ab(i, j, a, c)];
                        }
                        for k in 0..oa {
                            f_bar[0].0[(k, i)] -= y * t_ab[ab(k, j, a, b)];
                        }
                        for k in 0..ob {
                            f_bar[1].0[(k, j)] -= y * t_ab[ab(i, k, a, b)];
                        }
                    }
                }
            }
        }
        // Gamma += 2 tbar over the sets (co_a, co_b, cv_a, cv_b): the pair matrix coupling the
        // alpha and the beta occupied-virtual pairs.
        let na = oa * va;
        let nb = ob * vb;
        let mut pair = DMatrix::<R>::zeros(na + nb, na + nb);
        for i in 0..oa {
            for a in 0..va {
                for j in 0..ob {
                    for b in 0..vb {
                        let value = tbar[ab(i, j, a, b)];
                        pair[(i * va + a, na + j * vb + b)] = value;
                        pair[(na + j * vb + b, i * va + a)] = value;
                    }
                }
            }
        }
        pair_forms(
            forms,
            &[(&alpha.co, &alpha.cv), (&beta.co, &beta.cv)],
            &pair,
            R::constant(0.25),
        )?;
    }
    // The Fock-block coefficients in V, then f^s = h + J[D_a + D_b] - K[D_s] into P and Gamma: a
    // Coulomb cross density with the total density of the lowest `high` orbitals and one
    // exchange form per eigenpair and occupied orbital of the spin.
    let mut coulomb = DMatrix::<R>::zeros(m, m);
    for (s, spin) in spins.iter().enumerate() {
        let (oo, vv, ov) = &f_bar[s];
        let l = sym(&(&spin.co * oo * spin.co.transpose()
            + &spin.cv * vv * spin.cv.transpose()
            + &spin.co * ov * spin.cv.transpose()));
        p_bar += &l;
        coulomb += &l;
        exchange_forms(forms, &l, &DMatrix::identity(m, nocc[s]), -R::constant(1.))?;
    }
    let total = DMatrix::from_fn(m, m, |p, q| {
        if p == q {
            R::constant(((p < nocc[0]) as usize + (p < nocc[1]) as usize) as f64)
        } else {
            R::constant(0.)
        }
    });
    cross_forms(forms, &coulomb, &total, R::constant(1.));
    Ok((p_bar, None))
}

/// The adjoint of the occupied density of the local pairs on each spin's localized correlated
/// orbitals, and that density's same-spin and opposite-spin pair part.
struct OccupiedAdjoint<R: MolecularReal> {
    bar: [DMatrix<R>; 2],
    density: [DMatrix<R>; 2],
}

fn occupied_adjoint<R: MolecularReal>(
    state: &OpenShellLocalState<R>,
    d_bar: &DMatrix<R>,
) -> OccupiedAdjoint<R> {
    let (n0, n1) = (state.correlated[0].len(), state.correlated[1].len());
    let bar = std::array::from_fn(|s| {
        let correlated = &state.correlated[s];
        let n = correlated.len();
        let canonical = DMatrix::from_fn(n, n, |i, j| d_bar[(correlated[i], correlated[j])]);
        let u = &state.boys_rotations[s];
        u.transpose() * canonical * u
    });
    let density = std::array::from_fn(|s| {
        let n = state.correlated[s].len();
        let value = DMatrix::from_fn(n, n, |i, j| {
            let mut value = R::ZERO;
            for k in (0..n).filter(|&k| k != i && k != j) {
                let ik = &state.same_pairs[s][state.same_lookup[s][i * n + k]];
                let jk = &state.same_pairs[s][state.same_lookup[s][j * n + k]];
                let a = same_spin_amplitude(ik, i, k);
                let b = same_spin_amplitude(jk, j, k);
                let overlap = ik.c.transpose() * &jk.c;
                value -=
                    R::constant(0.5) * a.component_mul(&(&overlap * b * overlap.transpose())).sum();
            }
            for k in 0..if s == 0 { n1 } else { n0 } {
                let at = |i: usize| if s == 0 { i * n1 + k } else { k * n1 + i };
                let ik = &state.ab_pairs[state.ab_lookup[at(i)]];
                let jk = &state.ab_pairs[state.ab_lookup[at(j)]];
                let sa = ik.ca.transpose() * &jk.ca;
                let sb = ik.cb.transpose() * &jk.cb;
                value -= ik.t.component_mul(&(sa * &jk.t * sb.transpose())).sum();
            }
            value
        });
        (&value + value.transpose()) * R::constant(0.5)
    });
    OccupiedAdjoint { bar, density }
}

/// The gradient of `<bar, D>` on the same-spin amplitudes of the ordered pair `(i, k)` of spin `s`.
fn same_spin_adjoint<R: MolecularReal>(
    state: &OpenShellLocalState<R>,
    bar: &DMatrix<R>,
    s: usize,
    i: usize,
    k: usize,
) -> DMatrix<R> {
    let n = state.correlated[s].len();
    let pair = &state.same_pairs[s][state.same_lookup[s][i * n + k]];
    let mut out = DMatrix::zeros(pair.eps.len(), pair.eps.len());
    for j in (0..n).filter(|&j| j != k) {
        let other = &state.same_pairs[s][state.same_lookup[s][j * n + k]];
        let overlap = pair.c.transpose() * &other.c;
        let b = same_spin_amplitude(other, j, k);
        out -= (&overlap * b * overlap.transpose()) * bar[(i, j)];
    }
    out
}

/// The same gradient on the amplitudes of the opposite-spin pair `(i, j)`.
fn opposite_spin_adjoint<R: MolecularReal>(
    state: &OpenShellLocalState<R>,
    bar: &[DMatrix<R>; 2],
    pair: &AbPair<R>,
) -> DMatrix<R> {
    let (n0, n1) = (state.correlated[0].len(), state.correlated[1].len());
    let mut out = DMatrix::zeros(pair.eps_a.len(), pair.eps_b.len());
    let neighbors = (0..n0)
        .map(|k| (k * n1 + pair.j, bar[0][(pair.i, k)]))
        .chain((0..n1).map(|k| (pair.i * n1 + k, bar[1][(pair.j, k)])));
    for (at, weight) in neighbors {
        let other = &state.ab_pairs[state.ab_lookup[at]];
        let sa = pair.ca.transpose() * &other.ca;
        let sb = pair.cb.transpose() * &other.cb;
        out -= (sa * &other.t * sb.transpose()) * (R::constant(2.) * weight);
    }
    out
}

fn pno_density_adjoint<R: MolecularReal>(
    spin: &crate::local_correlation::SpinPno<R>,
    g_c: &DMatrix<R>,
) -> DMatrix<R> {
    let drop_c = &spin.q * &spin.v_drop;
    let g_sub = drop_c.transpose() * g_c * spin.w.transpose();
    let (nd, nk) = (spin.occ_drop.len(), spin.occ_keep.len());
    let y = DMatrix::from_fn(nd, nk, |d, k| {
        g_sub[(d, k)] / (spin.occ_keep[k] - spin.occ_drop[d])
    });
    let bar_d = &spin.v_drop * y * spin.v_keep.transpose();
    (&bar_d + bar_d.transpose()) * R::constant(0.5)
}

#[allow(clippy::too_many_arguments)]
fn open_shell_dlpno_mp2_lagrangian<R: MolecularReal>(
    factors: &Factors<'_, R>,
    integrals: &crate::MolecularIntegrals<R>,
    v_frame: &DMatrix<R>,
    nocc: [usize; 2],
    d_bar: &DMatrix<R>,
    rotation: &DMatrix<R>,
    occupations: &[R],
    correlation_energy: R,
    local_sel: &crate::local_correlation::Selection,
    forms: &mut FormSet<R>,
) -> Result<(DMatrix<R>, Option<super::BoysResponse<R>>)> {
    use crate::local_correlation::open_shell_state;
    let m = integrals.m();
    let high = nocc[0].max(nocc[1]);
    let state = open_shell_state(
        integrals,
        v_frame,
        nocc,
        &local_sel.frozen,
        &local_sel.options,
    )?
    .0;
    super::require_resolved_pno(state.pno_gap)?;
    if (state.correlation_energy - correlation_energy).mag()
        > super::floor::<R>(1e-9) * correlation_energy.mag().larger(R::constant(1e-3))
    {
        return Err(invalid(format!(
            "the rebuilt open-shell DLPNO-MP2 correlation energy {:.12e} is not the selector's \
             {correlation_energy:.12e}",
            state.correlation_energy
        )));
    }
    let k = m - high;
    let rb = DMatrix::from_fn(k, k, |i, j| rotation[(high + i, high + j)]);
    let rotated = rb.transpose() * state.virtual_density.view((high, high), (k, k)) * &rb;
    let residual = eigenframe_residual(&rotated, &occupations[high..]);
    if residual > super::floor::<R>(1e-11) {
        return Err(invalid(format!(
            "the natural orbitals of the unrestricted active space do not diagonalize its \
             DLPNO-MP2 density (off-diagonal {residual:.2e}): the eigenvector response needs \
             exact eigenvectors"
        )));
    }

    let mut l_fock = [DMatrix::<R>::zeros(m, m), DMatrix::<R>::zeros(m, m)];
    for s in 0..2 {
        if let Some(sb) = &state.singles[s] {
            let bar_v = sb.vir_s.transpose() * d_bar * &sb.vir_s;
            let bar_o = sb.occ_s.transpose() * d_bar * &sb.occ_s;
            let x1 = &sb.t1 * &bar_v * R::constant(2.) - &bar_o * &sb.t1 * R::constant(2.);
            let (no, nv) = (sb.e_occ.len(), sb.e_vir.len());
            let tbar1 = DMatrix::from_fn(no, nv, |i, a| x1[(i, a)] / (sb.e_occ[i] - sb.e_vir[a]));
            l_fock[s] += &sb.occ_s * &tbar1 * sb.vir_s.transpose()
                + &sb.vir_s * (sb.t1.transpose() * &tbar1) * sb.vir_s.transpose()
                - &sb.occ_s * (&tbar1 * sb.t1.transpose()) * sb.occ_s.transpose();
        }
    }

    let (n0, n1) = (state.correlated[0].len(), state.correlated[1].len());
    let mut f_occ_total = [DMatrix::<R>::zeros(n0, n0), DMatrix::<R>::zeros(n1, n1)];
    let mut g_pair_occ = [
        DMatrix::<R>::zeros(nocc[0], nocc[0]),
        DMatrix::<R>::zeros(nocc[1], nocc[1]),
    ];
    let occupied = occupied_adjoint(&state, d_bar);
    let mut same_rhs: [Vec<DMatrix<R>>; 2] = [Vec::new(), Vec::new()];
    let mut same_tilde: [Vec<DMatrix<R>>; 2] = [Vec::new(), Vec::new()];
    for s in 0..2 {
        let occ_f = &state.occupied_focks[s];
        for pair in &state.same_pairs[s] {
            let bar_b = pair.c.transpose() * d_bar * &pair.c;
            // The reversed orientation carries the amplitude with the opposite sign.
            let h = same_spin_adjoint(&state, &occupied.bar[s], s, pair.i, pair.j)
                - same_spin_adjoint(&state, &occupied.bar[s], s, pair.j, pair.i);
            let r = &bar_b * &pair.t + &pair.t * &bar_b + (&h - h.transpose()) * R::constant(0.5);
            let size = pair.eps.len();
            let init = DMatrix::from_fn(size, size, |a, b| {
                r[(a, b)]
                    / (pair.eps[a] + pair.eps[b]
                        - occ_f[(pair.i, pair.i)]
                        - occ_f[(pair.j, pair.j)])
            });
            same_rhs[s].push(r);
            same_tilde[s].push(init);
        }
    }
    let mut ab_rhs = Vec::with_capacity(state.ab_pairs.len());
    let mut ab_tilde = Vec::with_capacity(state.ab_pairs.len());
    for pair in &state.ab_pairs {
        let bar_a = pair.ca.transpose() * d_bar * &pair.ca;
        let bar_b = pair.cb.transpose() * d_bar * &pair.cb;
        let r = (&bar_a * &pair.t + &pair.t * &bar_b) * R::constant(2.)
            + opposite_spin_adjoint(&state, &occupied.bar, pair);
        let (sa, sb) = (pair.eps_a.len(), pair.eps_b.len());
        let init = DMatrix::from_fn(sa, sb, |a, b| {
            r[(a, b)]
                / (pair.eps_a[a] + pair.eps_b[b]
                    - state.occupied_focks[0][(pair.i, pair.i)]
                    - state.occupied_focks[1][(pair.j, pair.j)])
        });
        ab_rhs.push(r);
        ab_tilde.push(init);
    }

    let mut converged = state.same_pairs[0].is_empty()
        && state.same_pairs[1].is_empty()
        && state.ab_pairs.is_empty();
    // The adjoint of the amplitude equations: the same sweep, accelerated the same way.
    let guess = (same_tilde.clone(), ab_tilde.clone());
    let mut diis = crate::scf::Diis::new();
    for iteration in 0..2 * PLAIN_SWEEPS {
        if iteration == PLAIN_SWEEPS {
            same_tilde.clone_from(&guess.0);
            ab_tilde.clone_from(&guess.1);
        }
        let mut largest = R::ZERO;
        let mut next_same: [Vec<DMatrix<R>>; 2] = [Vec::new(), Vec::new()];
        for s in 0..2 {
            let n_s = state.correlated[s].len();
            let occ_f = &state.occupied_focks[s];
            for (idx_p, pair) in state.same_pairs[s].iter().enumerate() {
                let size = pair.eps.len();
                let mut residual = -&same_rhs[s][idx_p]
                    + DMatrix::from_fn(size, size, |a, b| {
                        (pair.eps[a] + pair.eps[b]) * same_tilde[s][idx_p][(a, b)]
                    });
                for k in 0..n_s {
                    if k != pair.j && occ_f[(pair.i, k)].mag() > R::constant(1e-6) {
                        let other_idx = state.same_lookup[s][k * n_s + pair.j];
                        let other = &state.same_pairs[s][other_idx];
                        let s_ov = pair.c.transpose() * &other.c;
                        let tkj = if k < pair.j {
                            same_tilde[s][other_idx].clone()
                        } else {
                            -same_tilde[s][other_idx].clone()
                        };
                        residual -= (&s_ov * tkj * s_ov.transpose()) * occ_f[(pair.i, k)];
                    }
                    if k != pair.i && occ_f[(k, pair.j)].mag() > R::constant(1e-6) {
                        let other_idx = state.same_lookup[s][pair.i * n_s + k];
                        let other = &state.same_pairs[s][other_idx];
                        let s_ov = pair.c.transpose() * &other.c;
                        let tik = if pair.i < k {
                            same_tilde[s][other_idx].clone()
                        } else {
                            -same_tilde[s][other_idx].clone()
                        };
                        residual -= (&s_ov * tik * s_ov.transpose()) * occ_f[(k, pair.j)];
                    }
                }
                largest = largest.larger(residual.amax());
                next_same[s].push(
                    &same_tilde[s][idx_p]
                        - DMatrix::from_fn(size, size, |a, b| {
                            residual[(a, b)]
                                / (pair.eps[a] + pair.eps[b]
                                    - occ_f[(pair.i, pair.i)]
                                    - occ_f[(pair.j, pair.j)])
                        }),
                );
            }
        }
        let mut next_ab = Vec::with_capacity(state.ab_pairs.len());
        for (idx_p, pair) in state.ab_pairs.iter().enumerate() {
            let (sa, sb) = (pair.eps_a.len(), pair.eps_b.len());
            let mut residual = -&ab_rhs[idx_p]
                + DMatrix::from_fn(sa, sb, |a, b| {
                    (pair.eps_a[a] + pair.eps_b[b]) * ab_tilde[idx_p][(a, b)]
                });
            for k in 0..n0 {
                if state.occupied_focks[0][(pair.i, k)].mag() > R::constant(1e-6) {
                    let other_idx = state.ab_lookup[k * n1 + pair.j];
                    let other = &state.ab_pairs[other_idx];
                    let s_a = pair.ca.transpose() * &other.ca;
                    let s_b = pair.cb.transpose() * &other.cb;
                    residual -= (&s_a * &ab_tilde[other_idx] * s_b.transpose())
                        * state.occupied_focks[0][(pair.i, k)];
                }
            }
            for k in 0..n1 {
                if state.occupied_focks[1][(k, pair.j)].mag() > R::constant(1e-6) {
                    let other_idx = state.ab_lookup[pair.i * n1 + k];
                    let other = &state.ab_pairs[other_idx];
                    let s_a = pair.ca.transpose() * &other.ca;
                    let s_b = pair.cb.transpose() * &other.cb;
                    residual -= (&s_a * &ab_tilde[other_idx] * s_b.transpose())
                        * state.occupied_focks[1][(k, pair.j)];
                }
            }
            largest = largest.larger(residual.amax());
            next_ab.push(
                &ab_tilde[idx_p]
                    - DMatrix::from_fn(sa, sb, |a, b| {
                        residual[(a, b)]
                            / (pair.eps_a[a] + pair.eps_b[b]
                                - state.occupied_focks[0][(pair.i, pair.i)]
                                - state.occupied_focks[1][(pair.j, pair.j)])
                    }),
            );
        }
        if iteration >= PLAIN_SWEEPS {
            let old: Vec<_> = (same_tilde.iter().flatten())
                .chain(ab_tilde.iter())
                .collect();
            let next = (next_same.iter_mut().flatten()).chain(next_ab.iter_mut());
            extrapolate_amplitudes(&mut diis, &old, next.collect());
        }
        for s in 0..2 {
            for (dst, src) in same_tilde[s].iter_mut().zip(next_same[s].drain(..)) {
                *dst = (&src - src.transpose()) * R::constant(0.5);
            }
        }
        ab_tilde = next_ab;
        if largest < super::floor::<R>(1e-12) {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(invalid(
            "coupled open-shell DLPNO-MP2 Lagrangian did not converge",
        ));
    }

    let co = [
        DMatrix::<R>::identity(m, nocc[0]),
        DMatrix::<R>::identity(m, nocc[1]),
    ];
    let cv = [
        DMatrix::from_fn(m, m - nocc[0], |p, a| {
            if p == nocc[0] + a {
                R::ONE
            } else {
                R::ZERO
            }
        }),
        DMatrix::from_fn(m, m - nocc[1], |p, a| {
            if p == nocc[1] + a {
                R::ONE
            } else {
                R::ZERO
            }
        }),
    ];
    for s in 0..2 {
        if state.same_pairs[s].is_empty() {
            continue;
        }
        let o_s = nocc[s];
        let v_s = m - o_s;
        let mut pair_mat = DMatrix::<R>::zeros(o_s * v_s, o_s * v_s);
        for (idx_p, pair) in state.same_pairs[s].iter().enumerate() {
            let tt = &same_tilde[s][idx_p];
            l_fock[s] -=
                &pair.c * (tt * pair.t.transpose() + &pair.t * tt.transpose()) * pair.c.transpose();
            let t_canon = &pair.c * (-tt) * pair.c.transpose();
            for ip in 0..o_s {
                let wi = state.lmos[s][(ip, pair.i)];
                if wi == R::constant(0.) {
                    continue;
                }
                for jp in 0..o_s {
                    let wj = state.lmos[s][(jp, pair.j)];
                    if wj == R::constant(0.) {
                        continue;
                    }
                    let wij = wi * wj;
                    for a in 0..v_s {
                        for b in 0..v_s {
                            pair_mat[(ip * v_s + a, jp * v_s + b)] +=
                                wij * (t_canon[(o_s + a, o_s + b)] - t_canon[(o_s + b, o_s + a)]);
                        }
                    }
                }
            }
        }
        let n_s = state.correlated[s].len();
        let occ_f = &state.occupied_focks[s];
        for (idx_p, pair) in state.same_pairs[s].iter().enumerate() {
            let Some(resp) = &pair.pno_resp else {
                continue;
            };
            let tt = &same_tilde[s][idx_p];
            let mut g_c = d_bar * &pair.c * (&pair.t * pair.t.transpose()) * R::constant(2.)
                + &resp.spin.q
                    * (&resp.k_q * (&resp.spin.v_keep * &resp.spin.w) * tt)
                    * R::constant(2.)
                - &state.focks[s]
                    * &pair.c
                    * (tt * pair.t.transpose() + &pair.t * tt.transpose())
                    * R::constant(2.);
            // The pair's overlaps with its neighbors in the occupied density.
            for (i, k) in [(pair.i, pair.j), (pair.j, pair.i)] {
                let a = same_spin_amplitude(pair, i, k);
                for j in (0..n_s).filter(|&j| j != k) {
                    let other = &state.same_pairs[s][state.same_lookup[s][j * n_s + k]];
                    let overlap = pair.c.transpose() * &other.c;
                    let b = same_spin_amplitude(other, j, k);
                    let gradient = &a * &overlap * b.transpose() + a.transpose() * &overlap * &b;
                    g_c -= &other.c * gradient.transpose() * occupied.bar[s][(i, j)];
                }
            }
            for k in 0..n_s {
                if k != pair.i && k != pair.j && occ_f[(pair.i, k)].mag() > R::constant(1e-6) {
                    let other_idx = state.same_lookup[s][k * n_s + pair.j];
                    let other = &state.same_pairs[s][other_idx];
                    let tkj = same_spin_amplitude(other, k, pair.j);
                    g_c -= &other.c
                        * (tkj * (other.c.transpose() * &pair.c) * tt)
                        * (R::constant(2.) * occ_f[(pair.i, k)]);
                }
                if k != pair.i && k != pair.j && occ_f[(k, pair.j)].mag() > R::constant(1e-6) {
                    let other_idx = state.same_lookup[s][pair.i * n_s + k];
                    let other = &state.same_pairs[s][other_idx];
                    let tik = same_spin_amplitude(other, pair.i, k);
                    g_c -= &other.c
                        * (tik * (other.c.transpose() * &pair.c) * tt)
                        * (R::constant(2.) * occ_f[(k, pair.j)]);
                }
                if k != pair.i && k != pair.j && occ_f[(k, pair.i)].mag() > R::constant(1e-6) {
                    let other_idx = state.same_lookup[s][k * n_s + pair.j];
                    let other = &state.same_pairs[s][other_idx];
                    let tt_kj = if k < pair.j {
                        same_tilde[s][other_idx].clone()
                    } else {
                        -same_tilde[s][other_idx].clone()
                    };
                    let t_ij = same_spin_amplitude(pair, pair.i, pair.j);
                    g_c -= &other.c
                        * (tt_kj * (other.c.transpose() * &pair.c) * t_ij)
                        * (R::constant(2.) * occ_f[(k, pair.i)]);
                }
                if k != pair.i && k != pair.j && occ_f[(pair.j, k)].mag() > R::constant(1e-6) {
                    let other_idx = state.same_lookup[s][pair.i * n_s + k];
                    let other = &state.same_pairs[s][other_idx];
                    let tt_ik = if pair.i < k {
                        same_tilde[s][other_idx].clone()
                    } else {
                        -same_tilde[s][other_idx].clone()
                    };
                    let t_ij = same_spin_amplitude(pair, pair.i, pair.j);
                    g_c -= &other.c
                        * (tt_ik * (other.c.transpose() * &pair.c) * t_ij)
                        * (R::constant(2.) * occ_f[(pair.j, k)]);
                }
            }
            let bar_d = pno_density_adjoint(&resp.spin, &g_c);
            let r0 = &bar_d * &resp.t0_q + &resp.t0_q * &bar_d;
            let sq = resp.spin.eps_q.len();
            let t0_tilde = DMatrix::from_fn(sq, sq, |a, b| {
                r0[(a, b)]
                    / (resp.spin.eps_q[a] + resp.spin.eps_q[b]
                        - occ_f[(pair.i, pair.i)]
                        - occ_f[(pair.j, pair.j)])
            });
            let t0_tilde = (&t0_tilde - t0_tilde.transpose()) * R::constant(0.5);
            l_fock[s] -= &resp.spin.q
                * (&t0_tilde * resp.t0_q.transpose() + &resp.t0_q * t0_tilde.transpose())
                * resp.spin.q.transpose();
            let e_occ = t0_tilde.component_mul(&resp.t0_q).sum();
            f_occ_total[s][(pair.i, pair.i)] += e_occ;
            f_occ_total[s][(pair.j, pair.j)] += e_occ;
            l_fock[s] += (state.lmos[s].column(pair.i) * state.lmos[s].column(pair.i).transpose()
                + state.lmos[s].column(pair.j) * state.lmos[s].column(pair.j).transpose())
                * e_occ;
            let t_canon = &resp.spin.q * (-&t0_tilde) * resp.spin.q.transpose();
            for ip in 0..o_s {
                let wi = state.lmos[s][(ip, pair.i)];
                if wi == R::constant(0.) {
                    continue;
                }
                for jp in 0..o_s {
                    let wj = state.lmos[s][(jp, pair.j)];
                    if wj == R::constant(0.) {
                        continue;
                    }
                    let wij = wi * wj;
                    for a in 0..v_s {
                        for b in 0..v_s {
                            pair_mat[(ip * v_s + a, jp * v_s + b)] +=
                                wij * (t_canon[(o_s + a, o_s + b)] - t_canon[(o_s + b, o_s + a)]);
                        }
                    }
                }
            }
        }
        pair_forms(forms, &[(&co[s], &cv[s])], &pair_mat, R::constant(0.5))?;
        let pair_sym = (&pair_mat + pair_mat.transpose()) * R::constant(0.5);
        let co_v = v_frame * &co[s];
        let cv_v = v_frame * &cv[s];
        factors.blocks(&[(&co_v, &cv_v)], |weight, blocks| {
            let ia = &blocks[0];
            let mut y = DMatrix::<R>::zeros(o_s, v_s);
            for ip in 0..o_s {
                for a in 0..v_s {
                    let mut sum = R::constant(0.);
                    for jp in 0..o_s {
                        for b in 0..v_s {
                            sum += pair_sym[(ip * v_s + a, jp * v_s + b)] * ia[(jp, b)];
                        }
                    }
                    y[(ip, a)] = sum;
                }
            }
            g_pair_occ[s] += ia * y.transpose() * (R::constant(2.) * weight);
        });
        let mut f_occ_lmo = DMatrix::<R>::zeros(n_s, n_s);
        for i in 0..n_s {
            for k in 0..n_s {
                let mut val = R::constant(0.);
                for j in 0..n_s {
                    if j != i && j != k {
                        let ij_idx = state.same_lookup[s][i * n_s + j];
                        let kj_idx = state.same_lookup[s][k * n_s + j];
                        let pij = &state.same_pairs[s][ij_idx];
                        let pkj = &state.same_pairs[s][kj_idx];
                        let s_ov = pij.c.transpose() * &pkj.c;
                        let tt_ij = if i < j {
                            same_tilde[s][ij_idx].clone()
                        } else {
                            -same_tilde[s][ij_idx].clone()
                        };
                        let t_kj = same_spin_amplitude(pkj, k, j);
                        val += tt_ij
                            .component_mul(&(&s_ov * t_kj * s_ov.transpose()))
                            .sum();
                    }
                }
                f_occ_lmo[(i, k)] = val;
            }
        }
        f_occ_total[s] += &f_occ_lmo;
        l_fock[s] += &state.lmos[s] * f_occ_lmo * state.lmos[s].transpose();
    }

    if !state.ab_pairs.is_empty() {
        let (oa, ob) = (nocc[0], nocc[1]);
        let (va, vb) = (m - oa, m - ob);
        let na = oa * va;
        let nb = ob * vb;
        let mut pair_mat = DMatrix::<R>::zeros(na + nb, na + nb);
        for (idx_p, pair) in state.ab_pairs.iter().enumerate() {
            let tt = &ab_tilde[idx_p];
            l_fock[0] -= &pair.ca * (tt * pair.t.transpose()) * pair.ca.transpose();
            l_fock[1] -= &pair.cb * (tt.transpose() * &pair.t) * pair.cb.transpose();
            let t_canon = &pair.ca * (-tt) * pair.cb.transpose();
            for ip in 0..oa {
                let wi = state.lmos[0][(ip, pair.i)];
                if wi == R::constant(0.) {
                    continue;
                }
                for jp in 0..ob {
                    let wj = state.lmos[1][(jp, pair.j)];
                    if wj == R::constant(0.) {
                        continue;
                    }
                    let wij = wi * wj;
                    for a in 0..va {
                        for b in 0..vb {
                            let val = wij * t_canon[(oa + a, ob + b)];
                            pair_mat[(ip * va + a, na + jp * vb + b)] += val;
                            pair_mat[(na + jp * vb + b, ip * va + a)] += val;
                        }
                    }
                }
            }
        }
        for (idx_p, pair) in state.ab_pairs.iter().enumerate() {
            let Some(resp) = &pair.pno_resp else {
                continue;
            };
            let tt = &ab_tilde[idx_p];
            let (sa_q, sb_q) = (resp.eps_a.len(), resp.eps_b.len());
            let mut bar_da = DMatrix::<R>::zeros(sa_q, sa_q);
            let mut bar_db = DMatrix::<R>::zeros(sb_q, sb_q);
            if let Some(spin_a) = &resp.a {
                let mut g_ca = d_bar * &pair.ca * (&pair.t * pair.t.transpose()) * R::constant(2.)
                    - &resp.qa * (&resp.k_q * (resp.qb.transpose() * &pair.cb) * tt.transpose())
                    - &state.focks[0]
                        * &pair.ca
                        * (tt * pair.t.transpose() + &pair.t * tt.transpose());
                for (at, weight) in (0..n0)
                    .map(|k| (k * n1 + pair.j, occupied.bar[0][(pair.i, k)]))
                    .chain((0..n1).map(|k| (pair.i * n1 + k, occupied.bar[1][(pair.j, k)])))
                {
                    let other = &state.ab_pairs[state.ab_lookup[at]];
                    let sb = pair.cb.transpose() * &other.cb;
                    g_ca -= &other.ca
                        * (&pair.t * sb * other.t.transpose()).transpose()
                        * (R::constant(2.) * weight);
                }
                for k in 0..n0 {
                    if state.occupied_focks[0][(pair.i, k)].mag() > R::constant(1e-6) {
                        let other_idx = state.ab_lookup[k * n1 + pair.j];
                        let other = &state.ab_pairs[other_idx];
                        g_ca += &other.ca
                            * (&other.t * (other.cb.transpose() * &pair.cb) * tt.transpose())
                            * state.occupied_focks[0][(pair.i, k)];
                    }
                    if state.occupied_focks[0][(k, pair.i)].mag() > R::constant(1e-6) {
                        let other_idx = state.ab_lookup[k * n1 + pair.j];
                        let other = &state.ab_pairs[other_idx];
                        g_ca += &other.ca
                            * (&ab_tilde[other_idx]
                                * (other.cb.transpose() * &pair.cb)
                                * pair.t.transpose())
                            * state.occupied_focks[0][(k, pair.i)];
                    }
                }
                for k in 0..n1 {
                    if state.occupied_focks[1][(k, pair.j)].mag() > R::constant(1e-6) {
                        let other_idx = state.ab_lookup[pair.i * n1 + k];
                        let other = &state.ab_pairs[other_idx];
                        g_ca += &other.ca
                            * (&other.t * (other.cb.transpose() * &pair.cb) * tt.transpose())
                            * state.occupied_focks[1][(k, pair.j)];
                    }
                    if state.occupied_focks[1][(pair.j, k)].mag() > R::constant(1e-6) {
                        let other_idx = state.ab_lookup[pair.i * n1 + k];
                        let other = &state.ab_pairs[other_idx];
                        g_ca += &other.ca
                            * (&ab_tilde[other_idx]
                                * (other.cb.transpose() * &pair.cb)
                                * pair.t.transpose())
                            * state.occupied_focks[1][(pair.j, k)];
                    }
                }
                bar_da = pno_density_adjoint(spin_a, &g_ca);
            }
            if let Some(spin_b) = &resp.b {
                let mut g_cb = d_bar * &pair.cb * (pair.t.transpose() * &pair.t) * R::constant(2.)
                    - &resp.qb * (resp.k_q.transpose() * (resp.qa.transpose() * &pair.ca) * tt)
                    - &state.focks[1]
                        * &pair.cb
                        * (tt.transpose() * &pair.t + pair.t.transpose() * tt);
                for (at, weight) in (0..n0)
                    .map(|k| (k * n1 + pair.j, occupied.bar[0][(pair.i, k)]))
                    .chain((0..n1).map(|k| (pair.i * n1 + k, occupied.bar[1][(pair.j, k)])))
                {
                    let other = &state.ab_pairs[state.ab_lookup[at]];
                    let sa = pair.ca.transpose() * &other.ca;
                    g_cb -= &other.cb
                        * (pair.t.transpose() * sa * &other.t).transpose()
                        * (R::constant(2.) * weight);
                }
                for k in 0..n0 {
                    if state.occupied_focks[0][(pair.i, k)].mag() > R::constant(1e-6) {
                        let other_idx = state.ab_lookup[k * n1 + pair.j];
                        let other = &state.ab_pairs[other_idx];
                        g_cb += &other.cb
                            * (other.t.transpose() * (other.ca.transpose() * &pair.ca) * tt)
                            * state.occupied_focks[0][(pair.i, k)];
                    }
                    if state.occupied_focks[0][(k, pair.i)].mag() > R::constant(1e-6) {
                        let other_idx = state.ab_lookup[k * n1 + pair.j];
                        let other = &state.ab_pairs[other_idx];
                        g_cb += &other.cb
                            * (ab_tilde[other_idx].transpose()
                                * (other.ca.transpose() * &pair.ca)
                                * &pair.t)
                            * state.occupied_focks[0][(k, pair.i)];
                    }
                }
                for k in 0..n1 {
                    if state.occupied_focks[1][(k, pair.j)].mag() > R::constant(1e-6) {
                        let other_idx = state.ab_lookup[pair.i * n1 + k];
                        let other = &state.ab_pairs[other_idx];
                        g_cb += &other.cb
                            * (other.t.transpose() * (other.ca.transpose() * &pair.ca) * tt)
                            * state.occupied_focks[1][(k, pair.j)];
                    }
                    if state.occupied_focks[1][(pair.j, k)].mag() > R::constant(1e-6) {
                        let other_idx = state.ab_lookup[pair.i * n1 + k];
                        let other = &state.ab_pairs[other_idx];
                        g_cb += &other.cb
                            * (ab_tilde[other_idx].transpose()
                                * (other.ca.transpose() * &pair.ca)
                                * &pair.t)
                            * state.occupied_focks[1][(pair.j, k)];
                    }
                }
                bar_db = pno_density_adjoint(spin_b, &g_cb);
            }
            let r0 = (&bar_da * &resp.t0_q + &resp.t0_q * &bar_db) * R::constant(2.);
            let t0_tilde = DMatrix::from_fn(sa_q, sb_q, |a, b| {
                r0[(a, b)]
                    / (resp.eps_a[a] + resp.eps_b[b]
                        - state.occupied_focks[0][(pair.i, pair.i)]
                        - state.occupied_focks[1][(pair.j, pair.j)])
            });
            l_fock[0] -= &resp.qa * (&t0_tilde * resp.t0_q.transpose()) * resp.qa.transpose();
            l_fock[1] -= &resp.qb * (t0_tilde.transpose() * &resp.t0_q) * resp.qb.transpose();
            let e_occ = t0_tilde.component_mul(&resp.t0_q).sum();
            f_occ_total[0][(pair.i, pair.i)] += e_occ;
            f_occ_total[1][(pair.j, pair.j)] += e_occ;
            l_fock[0] +=
                (state.lmos[0].column(pair.i) * state.lmos[0].column(pair.i).transpose()) * e_occ;
            l_fock[1] +=
                (state.lmos[1].column(pair.j) * state.lmos[1].column(pair.j).transpose()) * e_occ;
            let t_canon = &resp.qa * (-&t0_tilde) * resp.qb.transpose();
            for ip in 0..oa {
                let wi = state.lmos[0][(ip, pair.i)];
                if wi == R::constant(0.) {
                    continue;
                }
                for jp in 0..ob {
                    let wj = state.lmos[1][(jp, pair.j)];
                    if wj == R::constant(0.) {
                        continue;
                    }
                    let wij = wi * wj;
                    for a in 0..va {
                        for b in 0..vb {
                            let val = wij * t_canon[(oa + a, ob + b)];
                            pair_mat[(ip * va + a, na + jp * vb + b)] += val;
                            pair_mat[(na + jp * vb + b, ip * va + a)] += val;
                        }
                    }
                }
            }
        }
        pair_forms(
            forms,
            &[(&co[0], &cv[0]), (&co[1], &cv[1])],
            &pair_mat,
            R::constant(0.25),
        )?;
        let co0_v = v_frame * &co[0];
        let cv0_v = v_frame * &cv[0];
        let co1_v = v_frame * &co[1];
        let cv1_v = v_frame * &cv[1];
        factors.blocks(&[(&co0_v, &cv0_v), (&co1_v, &cv1_v)], |weight, blocks| {
            let (ia, jb) = (&blocks[0], &blocks[1]);
            let mut y0 = DMatrix::<R>::zeros(oa, va);
            let mut y1 = DMatrix::<R>::zeros(ob, vb);
            for ip in 0..oa {
                for a in 0..va {
                    let mut sum = R::constant(0.);
                    for jp in 0..ob {
                        for b in 0..vb {
                            let val = pair_mat[(ip * va + a, na + jp * vb + b)];
                            sum += val * jb[(jp, b)];
                            y1[(jp, b)] += val * ia[(ip, a)];
                        }
                    }
                    y0[(ip, a)] = sum;
                }
            }
            g_pair_occ[0] += ia * y0.transpose() * weight;
            g_pair_occ[1] += jb * y1.transpose() * weight;
        });

        let mut f_occ_0 = DMatrix::<R>::zeros(n0, n0);
        for i in 0..n0 {
            for k in 0..n0 {
                let mut val = R::constant(0.);
                for j in 0..n1 {
                    let ij_idx = state.ab_lookup[i * n1 + j];
                    let kj_idx = state.ab_lookup[k * n1 + j];
                    let pij = &state.ab_pairs[ij_idx];
                    let pkj = &state.ab_pairs[kj_idx];
                    let sa = pij.ca.transpose() * &pkj.ca;
                    let sb = pij.cb.transpose() * &pkj.cb;
                    val += ab_tilde[ij_idx]
                        .component_mul(&(&sa * &pkj.t * sb.transpose()))
                        .sum();
                }
                f_occ_0[(i, k)] = val;
            }
        }
        f_occ_total[0] += &f_occ_0;
        l_fock[0] += &state.lmos[0] * f_occ_0 * state.lmos[0].transpose();

        let mut f_occ_1 = DMatrix::<R>::zeros(n1, n1);
        for i in 0..n1 {
            for k in 0..n1 {
                let mut val = R::constant(0.);
                for j in 0..n0 {
                    let ji_idx = state.ab_lookup[j * n1 + i];
                    let jk_idx = state.ab_lookup[j * n1 + k];
                    let pji = &state.ab_pairs[ji_idx];
                    let pjk = &state.ab_pairs[jk_idx];
                    let sa = pji.ca.transpose() * &pjk.ca;
                    let sb = pji.cb.transpose() * &pjk.cb;
                    val += ab_tilde[ji_idx]
                        .component_mul(&(&sa * &pjk.t * sb.transpose()))
                        .sum();
                }
                f_occ_1[(i, k)] = val;
            }
        }
        f_occ_total[1] += &f_occ_1;
        l_fock[1] += &state.lmos[1] * f_occ_1 * state.lmos[1].transpose();
    }

    let atoms = integrals.geometry.numbers().len();
    let mut g_boys = DMatrix::<R>::zeros(m, m);
    let mut boys_ao = vec![R::constant(0.); 3 * atoms];
    for s in 0..2 {
        let m_occ = &state.occupied_focks[s] * (&f_occ_total[s] + f_occ_total[s].transpose());
        let lmo_occ = state.lmos[s].rows(0, nocc[s]);
        let m_pair = lmo_occ.transpose() * &g_pair_occ[s] * lmo_occ;
        let m_density = &occupied.bar[s] * &occupied.density[s] * R::constant(2.);
        let g_kappa = &m_occ - m_occ.transpose() + &m_pair - m_pair.transpose() + &m_density
            - m_density.transpose();
        let boys = super::boys_response(
            integrals,
            v_frame,
            &state.boys_centers[s],
            &state.boys_rotations[s],
            &state.position,
            &state.correlated[s],
            &g_kappa,
        )?;
        g_boys += boys.g_mo;
        for (dst, src) in boys_ao.iter_mut().zip(&boys.ao_gradient) {
            *dst += *src;
        }
    }

    let mut p_bar = DMatrix::<R>::zeros(m, m);
    let mut coulomb = DMatrix::<R>::zeros(m, m);
    for s in 0..2 {
        let l = sym(&l_fock[s]);
        p_bar += &l;
        coulomb += &l;
        exchange_forms(forms, &l, &DMatrix::identity(m, nocc[s]), -R::constant(1.))?;
    }
    let total = DMatrix::from_fn(m, m, |p, q| {
        if p == q {
            R::constant(((p < nocc[0]) as usize + (p < nocc[1]) as usize) as f64)
        } else {
            R::constant(0.)
        }
    });
    cross_forms(forms, &coulomb, &total, R::constant(1.));
    Ok((
        p_bar,
        Some(super::BoysResponse {
            g_mo: g_boys,
            ao_gradient: boys_ao,
        }),
    ))
}

#[cfg(test)]
mod tests {
    use crate::{MolecularIntegrals, ScfOptions};
    use mandacaru_math::{Context, Geometry, LengthUnit, SpatialGrid};

    #[test]
    fn uhf_dlpno_pno_response_matches_h_perturbation() {
        let ctx = Context::new(Some(1), 64 << 20).unwrap();
        // H3 [2, 1]: the alpha virtual space is odd-sized, so the antisymmetric alpha-alpha pair
        // drops a PNO at any cutoff and its response enters the derivative.
        let h3 = Geometry::new(
            vec![1; 3],
            vec![[3.0, 3.0, 1.9], [3.0, 3.0, 2.6], [3.0, 3.0, 3.4]],
            [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]],
            [false; 3],
            LengthUnit::Angstrom,
        )
        .unwrap();
        let make_int = || {
            let grid = SpatialGrid::from_geometry(&h3, [0.9; 3], false, false).unwrap();
            MolecularIntegrals::new(
                &ctx,
                h3.clone(),
                grid,
                r#"{"name":"gaussian","recipe":{"core":[3],"valence":[2,1],"tight":[],"polarization":[],"polarization_h":[],"diffuse":[],"diffuse_h":[]}}"#,
                "spectral",
                Some(1e-10),
            )
            .unwrap()
        };
        let integrals = make_int();
        let scf = ScfOptions {
            tolerance: 1e-11,
            ..Default::default()
        };
        let uhf = integrals.mean_field("uhf", [2, 1], &scf).unwrap();
        for pno_cut in [0.0, 1e-4] {
            let spec_str = format!(
                r#"{{"orbitals": 5, "method": "dlpno-mp2", "full_domains": true, "pno_cutoff": {pno_cut}, "amplitude_tolerance": 1e-12}}"#
            );
            let spec = spec_str.as_str();
            let model = uhf.active_model(&integrals, spec).unwrap();
            let m = integrals.m();
            let n_act = model.orbital_indices.len();
            let mut active_one = vec![0.0; n_act * n_act];
            for i in 0..n_act {
                active_one[i * n_act + i] = if i < 2 { 1.0 } else { 0.1 };
            }
            let active_two = vec![0.0; n_act * n_act * n_act * n_act];
            let relaxed =
                super::super::relaxed_densities(&integrals, &uhf, &model, &active_one, &active_two)
                    .unwrap();
            let mut integrals_p = make_int();
            let mut integrals_m = make_int();
            let eps = 3e-4;
            let mut dh = vec![0.0; m * m];
            for i in 0..m {
                for j in 0..m {
                    dh[i * m + j] = ((i + 1) * (j + 2)) as f64 * 0.01;
                    dh[j * m + i] = dh[i * m + j];
                }
            }
            for (idx, v) in integrals_p.one.as_mut_slice().iter_mut().enumerate() {
                *v += eps * dh[idx];
            }
            for (idx, v) in integrals_m.one.as_mut_slice().iter_mut().enumerate() {
                *v -= eps * dh[idx];
            }
            let uhf_p = integrals_p.mean_field("uhf", [2, 1], &scf).unwrap();
            let uhf_m = integrals_m.mean_field("uhf", [2, 1], &scf).unwrap();
            let mod_p = uhf_p.active_model(&integrals_p, spec).unwrap();
            let mod_m = uhf_m.active_model(&integrals_m, spec).unwrap();
            let e_of = |mo: &crate::transform::Model| -> f64 {
                let mut e = 0.0;
                for i in 0..n_act {
                    for j in 0..n_act {
                        e += active_one[i * n_act + j] * mo.one.as_slice()[i * n_act + j].re;
                    }
                }
                e
            };
            let fd = (e_of(&mod_p) - e_of(&mod_m)) / (2.0 * eps);
            let a_one = &relaxed.densities.one;
            let s = nalgebra::DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
            let (vals, vecs) = mandacaru_math::linalg::real_eigen(s).unwrap();
            let s_half = &vecs
                * nalgebra::DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                    m,
                    vals.iter().map(|v| v.sqrt()),
                ))
                * vecs.transpose();
            let p_ortho = &s_half * a_one * &s_half;
            let mut analytic = 0.0;
            for i in 0..m {
                for j in 0..m {
                    analytic += p_ortho[(i, j)] * dh[i * m + j];
                }
            }
            let diff = (analytic - fd).abs();
            assert!(
                diff < 2e-7,
                "UHF DLPNO-MP2 pno_cut={pno_cut} diff={diff:.3e} >= 2e-7"
            );
        }
    }
}
