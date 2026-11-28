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
use crate::{
    cholesky_force::truncation_response, double_factorized::DoubleFactorized,
    frame::DEGENERACY_TOLERANCE, invalid,
};
use mandacaru_math::Result;
use mandacaru_math::C64;
use nalgebra::{DMatrix, DVector};

/// The relaxed densities of a variational state on an unrestricted Hartree-Fock reference. For a
/// state of a truncated double-factorized model `truncated`, the generalized Fock block of the
/// active orbitals and the energy are those of the truncated leaves
/// ([`truncation_response`], the closed-shell route's own step), and the pivot-side pieces of the
/// truncated derivative are returned in [`VariationalDensities::factorized`]. The natural-orbital
/// selector's response (an MP2 active space) differentiates the dense integrals, as it does for a
/// closed-shell reference: the truncation is in the model block alone.
pub(super) fn relax(
    integrals: &crate::MolecularIntegrals,
    reference: &crate::MeanField,
    model: &crate::transform::Model,
    active_one: &[f64],
    active_two: &[f64],
    truncated: Option<&DoubleFactorized>,
) -> Result<VariationalDensities> {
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
    let real = |x: &DMatrix<C64>| -> Result<DMatrix<f64>> {
        if x.iter().any(|v| v.im.abs() > 1e-10) || x.shape() != (m, m) {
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
    let eri = integrals.eri()?;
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
    let mut f_t = DMatrix::<f64>::zeros(m, t);
    for a in 0..t {
        for b in 0..t {
            for k in 0..t {
                for d in 0..t {
                    let density = two_t[((a * t + b) * t + k) * t + d];
                    if density == 0. {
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
            let response = truncation_response(ctx, &eri, factorized, &active, active_two)?;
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
    let energy =
        integrals.nuclear + h.component_mul(&gamma).sum() + 0.5 * rt.component_mul(&f_t).sum();
    let mut set = FormSet::new();
    model_forms(&mut set, &two_t, t, &rt)?;
    drop(two_t);
    // An MP2 active space: R is a function of the V-frame integrals alone (the open-shell MP2 of
    // `correlation::open_shell_natural_orbitals` on the determinant of the lowest n_a, n_b V
    // orbitals), so its response is a pair of effective densities in V added to the state's,
    // after which V's own response below is unchanged.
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
                if a == b || (nb - na).abs() < DEGENERACY_TOLERANCE {
                    0.
                } else {
                    q_phi[(high + a, high + b)] / (nb - na)
                }
            });
            let block = &rb * y * rb.transpose();
            let mut d_bar = DMatrix::<f64>::zeros(m, m);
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
                if a == b || (nb - na).abs() < DEGENERACY_TOLERANCE {
                    0.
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
            let p_bar = open_shell_mp2_lagrangian(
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
                },
                &mut bar,
            )?;
            // The generalized Fock of the symmetrized density: F_rp = sum_k lambda_k (J(x_k) x_k)_rp.
            let mut bar_fock = DMatrix::<f64>::zeros(m, m);
            for form in bar.entries() {
                let x = form.dense();
                let j = v.tr_mul(&factors.coulomb(&(&v * &x * v.transpose()))) * &v;
                bar_fock += (j * &x) * form.lambda;
            }
            set.extend(bar);
            let gamma = gamma + p_bar;
            let fock = &h * &gamma + &model_fock + bar_fock;
            (gamma, fock)
        }
    };
    // Everything in the natural-orbital frame: T_s = V^T C_s maps spin-frame matrices into it.
    let tmap = [v.tr_mul(&c[0]), v.tr_mul(&c[1])];
    let occupied_density = |s: usize| {
        let occupied = c[s].columns(0, nocc[s]).into_owned();
        &occupied * occupied.transpose()
    };
    let p_ortho = [occupied_density(0), occupied_density(1)];
    let (j0, k0) = crate::scf::real_jk(&eri, m, &p_ortho[0]);
    let (j1, k1) = crate::scf::real_jk(&eri, m, &p_ortho[1]);
    let j_total = &j0 + &j1;
    let k_spin = [k0, k1];
    let spin_fock: Vec<DMatrix<f64>> = (0..2)
        .map(|s| c[s].tr_mul(&(&one_ortho + &j_total - &k_spin[s])) * &c[s])
        .collect();
    let stationarity = (0..2)
        .flat_map(|s| (0..nocc[s]).flat_map(move |i| (nocc[s]..m).map(move |a| (s, i, a))))
        .fold(0f64, |w, (s, i, a)| w.max(spin_fock[s][(a, i)].abs()));
    if stationarity > 1e-6 {
        return Err(invalid(format!(
            "the reference is not stationary: its occupied-virtual Fock elements reach {stationarity:.2e}, above the \
             1e-6 the CPHF response assumes"
        )));
    }
    let g_phi = &fock * 2.;
    let antisymmetric = &g_phi - g_phi.transpose();
    // The deterministic frame of a cut cluster: its orbitals follow the lab-frame operators, which
    // couple them to the off-cluster rotations (added to A here) and move with the geometry.
    let cluster_frame = crate::frame::frame_response(integrals, reference, &v, &antisymmetric)?;
    let antisymmetric = match &cluster_frame {
        Some(response) => &antisymmetric + &response.antisymmetric,
        None => antisymmetric,
    };
    // Off a degenerate cluster: K_pq = -(S_pq (n_p + n_q) / 2 + dP_pq) / (n_p - n_q).
    let mut omega = DMatrix::<f64>::zeros(m, m);
    let mut cluster = DMatrix::<f64>::zeros(m, m);
    for p in 0..m {
        for q in 0..p {
            if (n[p] - n[q]).abs() >= DEGENERACY_TOLERANCE {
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
    let sigma_phi =
        -&g_phi * 0.5 - DMatrix::from_fn(m, m, |p, q| 0.25 * omega[(p, q)] * (n[p] + n[q]));
    // dP_phi = T_s Delta_s T_s^T: G_s[r, k] += -(T_s^T omega T_s)[r, k] for the occupied k.
    let g_spin: Vec<DMatrix<f64>> = (0..2)
        .map(|s| {
            let mapped = tmap[s].transpose() * &omega * &tmap[s];
            DMatrix::from_fn(m, m, |r, k| if k < nocc[s] { -mapped[(r, k)] } else { 0. })
        })
        .collect();
    let mut sigma_spin: Vec<DMatrix<f64>> = g_spin.iter().map(|g| -g * 0.5).collect();
    let mut lambda_spin = [DMatrix::<f64>::zeros(m, m), DMatrix::<f64>::zeros(m, m)];
    // CPHF over both spins' occupied-virtual rotations.
    let hessian = cphf::Open {
        eri: &eri,
        c: [&c[0], &c[1]],
        nocc,
        energies: [eps[0].as_slice(), eps[1].as_slice()],
    };
    let pairs = hessian.pairs();
    let rhs = DVector::from_fn(pairs.len(), |row, _| {
        let (s, a, i) = pairs[row];
        g_spin[s][(a, i)] - g_spin[s][(i, a)]
    });
    let (z, cphf_residual) = cphf::solve(&hessian, &rhs, cphf::MATRIX_FREE_ABOVE)?;
    let mut z_spin = [DMatrix::<f64>::zeros(m, m), DMatrix::<f64>::zeros(m, m)];
    for (row, &(s, a, i)) in pairs.iter().enumerate() {
        z_spin[s][(a, i)] = z[row];
        z_spin[s][(i, a)] = z[row];
    }
    // -z . R: the explicit Fock derivative, the overlap terms and the Fock response's overlap part.
    let z_ortho = [
        &c[0] * &z_spin[0] * c[0].transpose(),
        &c[1] * &z_spin[1] * c[1].transpose(),
    ];
    let (jz0, kz0) = crate::scf::real_jk(&eri, m, &z_ortho[0]);
    let (jz1, kz1) = crate::scf::real_jk(&eri, m, &z_ortho[1]);
    let jz = &jz0 + &jz1;
    let kz = [kz0, kz1];
    for s in 0..2 {
        lambda_spin[s] -= &z_spin[s] * 0.5;
        sigma_spin[s] += DMatrix::from_fn(m, m, |p, q| {
            0.25 * z_spin[s][(p, q)] * (eps[s][p] + eps[s][q])
        });
        let response = c[s].tr_mul(&(&jz - &kz[s])) * &c[s];
        for r in 0..m {
            for k in 0..nocc[s] {
                sigma_spin[s][(r, k)] += 0.5 * response[(r, k)];
            }
        }
    }
    // The explicit densities in the natural-orbital frame: the Fock-type response of each spin,
    // sum L f_s^(x) with f_s = h + J(P) - K(P_s), is a Coulomb cross density with the total
    // density and one exchange form per eigenpair of L and occupied orbital of that spin.
    let mut gamma_phi = gamma;
    let mut coulomb = DMatrix::<f64>::zeros(m, m);
    let mut exchange = Vec::with_capacity(2);
    for s in 0..2 {
        let mapped = &tmap[s] * &lambda_spin[s] * tmap[s].transpose();
        gamma_phi += &mapped;
        coulomb += &mapped;
        exchange.push((mapped, tmap[s].columns(0, nocc[s]).into_owned()));
    }
    let p_total = &tmap[0]
        * DMatrix::from_fn(m, m, |p, q| if p == q && p < nocc[0] { 1. } else { 0. })
        * tmap[0].transpose()
        + &tmap[1]
            * DMatrix::from_fn(m, m, |p, q| if p == q && p < nocc[1] { 1. } else { 0. })
            * tmap[1].transpose();
    cross_forms(&mut set, &coulomb, &p_total, 1.);
    for (mapped, occupied) in &exchange {
        exchange_forms(&mut set, mapped, occupied, -1.)?;
    }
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
    let densities = FixedDensities {
        one: &phi * sym(&gamma_phi) * phi.transpose(),
        weighted: -sigma_ao,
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
    })
}

/// One spin channel of the open-shell MP2 reference in the V frame: semicanonical occupied and
/// virtual orbitals (columns over V), their energies and the singles.
struct OpenShellSpin {
    co: DMatrix<f64>,
    cv: DMatrix<f64>,
    eo: Vec<f64>,
    ev: Vec<f64>,
    t1: DMatrix<f64>,
}

/// The open-shell MP2 of [`open_shell_mp2_lagrangian`] in the V frame: semicanonical spins, the
/// same-spin and opposite-spin amplitudes with their denominators, the correlation energy and the
/// spin-summed second-order density (as `correlation::open_shell_natural_orbitals` builds it).
struct OpenShellMp2 {
    spins: Vec<OpenShellSpin>,
    same: Vec<(Vec<f64>, Vec<f64>)>,
    t_ab: Vec<f64>,
    d_ab: Vec<f64>,
    correlation: f64,
    density: DMatrix<f64>,
}

fn open_shell_mp2(
    factors: &Factors<'_>,
    eri: &crate::integrals::Eri,
    v_frame: &DMatrix<f64>,
    h: &DMatrix<f64>,
    nocc: [usize; 2],
) -> Result<OpenShellMp2> {
    let m = factors.m();
    let spin_density =
        |s: usize| DMatrix::from_fn(m, m, |p, q| if p == q && p < nocc[s] { 1. } else { 0. });
    let fock: Vec<DMatrix<f64>> = {
        let channels = [
            coulomb_exchange(eri, v_frame, &spin_density(0)),
            coulomb_exchange(eri, v_frame, &spin_density(1)),
        ];
        let coulomb = &channels[0].0 + &channels[1].0;
        (0..2)
            .map(|s| sym(&(h + &coulomb - &channels[s].1)))
            .collect()
    };
    let gap = |value: f64| -> Result<f64> {
        if value.abs() < 1e-10 {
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
        let mut co = DMatrix::<f64>::zeros(m, o);
        let mut cv = DMatrix::<f64>::zeros(m, v);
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
        let mut t1 = DMatrix::<f64>::zeros(o, v);
        for i in 0..o {
            for a in 0..v {
                t1[(i, a)] = f_ov[(i, a)] / gap(eo[i] - ev[a])?;
            }
        }
        spins.push(OpenShellSpin { co, cv, eo, ev, t1 });
    }
    let mut correlation = 0.;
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
            let mut g = vec![0.; o * o * v * v];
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
        let mut t = vec![0.; g.len()];
        let mut denominator = vec![0.; g.len()];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        let anti = g[at(i, j, a, b)] - g[at(i, j, b, a)];
                        let d = spin.eo[i] + spin.eo[j] - spin.ev[a] - spin.ev[b];
                        let value = if anti == 0. { 0. } else { anti / gap(d)? };
                        t[at(i, j, a, b)] = value;
                        denominator[at(i, j, a, b)] = d;
                        correlation += 0.25 * anti * value;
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
        let mut g = vec![0.; oa * ob * va * vb];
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
    let mut t_ab = vec![0.; g_ab.len()];
    let mut d_ab = vec![0.; g_ab.len()];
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
    let mut density = DMatrix::<f64>::zeros(m, m);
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
                        if x == 0. {
                            continue;
                        }
                        for c in 0..v {
                            vir[(a, c)] += 0.5 * x * t[at(i, j, c, b)];
                        }
                        for k in 0..o {
                            occ[(i, k)] -= 0.5 * x * t[at(k, j, a, b)];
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
struct Mp2State<'a> {
    nocc: [usize; 2],
    d_bar: &'a DMatrix<f64>,
    rotation: &'a DMatrix<f64>,
    occupations: &'a [f64],
    keep: &'a [usize],
    correlation_energy: f64,
}

fn open_shell_mp2_lagrangian(
    factors: &Factors<'_>,
    eri: &crate::integrals::Eri,
    (v_frame, h): (&DMatrix<f64>, &DMatrix<f64>),
    state: Mp2State<'_>,
    forms: &mut FormSet,
) -> Result<DMatrix<f64>> {
    let Mp2State {
        nocc,
        d_bar,
        rotation,
        occupations,
        keep,
        correlation_energy,
    } = state;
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
    if (correlation - correlation_energy).abs() > 1e-9 * correlation_energy.abs().max(1e-3) {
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
    let kept_occupations: Vec<f64> = keep.iter().map(|&i| occupations[i]).collect();
    let residual = residual.max(eigenframe_residual(&occupied_rotated, &kept_occupations));
    if residual > 1e-11 {
        return Err(invalid(format!(
            "the natural orbitals of the unrestricted active space do not diagonalize its open-shell MP2 density \
             (off-diagonal {residual:.2e}): the eigenvector response needs exact eigenvectors"
        )));
    }
    // The multipliers: tbar = (dL_D / dt) / D in the semicanonical blocks.
    let bar_v: Vec<DMatrix<f64>> = spins
        .iter()
        .map(|s| s.cv.transpose() * d_bar * &s.cv)
        .collect();
    let bar_o: Vec<DMatrix<f64>> = spins
        .iter()
        .map(|s| s.co.transpose() * d_bar * &s.co)
        .collect();
    let mut p_bar = DMatrix::<f64>::zeros(m, m);
    let mut f_bar: Vec<(DMatrix<f64>, DMatrix<f64>, DMatrix<f64>)> = spins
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
        let x1 = &spin.t1 * bar * 2. - bar_occ * &spin.t1 * 2.;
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
        let mut tbar = vec![0.; t.len()];
        for i in 0..o {
            for j in 0..o {
                for a in 0..v {
                    for b in 0..v {
                        // Virtual: sum_e bar_ae t_ijeb; occupied (-1/2 sum t_ikab t_jkab): -sum_l bar_il t_ljab.
                        let x: f64 = (0..v).map(|e| bar[(a, e)] * t[at(i, j, e, b)]).sum::<f64>()
                            - (0..o)
                                .map(|l| bar_occ[(i, l)] * t[at(l, j, a, b)])
                                .sum::<f64>();
                        tbar[at(i, j, a, b)] = if x == 0. {
                            0.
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
                        if y == 0. {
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
        let mut pair = DMatrix::<f64>::zeros(o * v, o * v);
        for i in 0..o {
            for a in 0..v {
                for j in 0..o {
                    for b in 0..v {
                        pair[(i * v + a, j * v + b)] = tbar[at(i, j, a, b)] - tbar[at(i, j, b, a)];
                    }
                }
            }
        }
        pair_forms(forms, &[(&spin.co, &spin.cv)], &pair, 0.5)?;
    }
    if !t_ab.is_empty() {
        let (bar_a, bar_b) = (&bar_v[0], &bar_v[1]);
        let (occ_a, occ_b) = (&bar_o[0], &bar_o[1]);
        let mut tbar = vec![0.; t_ab.len()];
        for i in 0..oa {
            for j in 0..ob {
                for a in 0..va {
                    for c in 0..vb {
                        let x: f64 = 2.
                            * (0..va)
                                .map(|b| bar_a[(a, b)] * t_ab[ab(i, j, b, c)])
                                .sum::<f64>()
                            + 2. * (0..vb)
                                .map(|d| bar_b[(c, d)] * t_ab[ab(i, j, a, d)])
                                .sum::<f64>()
                            - 2. * (0..oa)
                                .map(|k| occ_a[(i, k)] * t_ab[ab(k, j, a, c)])
                                .sum::<f64>()
                            - 2. * (0..ob)
                                .map(|k| occ_b[(j, k)] * t_ab[ab(i, k, a, c)])
                                .sum::<f64>();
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
                        if y == 0. {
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
        let mut pair = DMatrix::<f64>::zeros(na + nb, na + nb);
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
            0.25,
        )?;
    }
    // The Fock-block coefficients in V, then f^s = h + J[D_a + D_b] - K[D_s] into P and Gamma: a
    // Coulomb cross density with the total density of the lowest `high` orbitals and one
    // exchange form per eigenpair and occupied orbital of the spin.
    let mut coulomb = DMatrix::<f64>::zeros(m, m);
    for (s, spin) in spins.iter().enumerate() {
        let (oo, vv, ov) = &f_bar[s];
        let l = sym(&(&spin.co * oo * spin.co.transpose()
            + &spin.cv * vv * spin.cv.transpose()
            + &spin.co * ov * spin.cv.transpose()));
        p_bar += &l;
        coulomb += &l;
        exchange_forms(forms, &l, &DMatrix::identity(m, nocc[s]), -1.)?;
    }
    let total = DMatrix::from_fn(m, m, |p, q| {
        if p == q {
            (p < nocc[0]) as usize as f64 + (p < nocc[1]) as usize as f64
        } else {
            0.
        }
    });
    cross_forms(forms, &coulomb, &total, 1.);
    Ok(p_bar)
}
