//! The relaxed densities of a variational state on a closed-shell Hartree-Fock reference, from the
//! Coulomb factors of the energy calculation alone: the state's `gamma`, `Gamma` (active,
//! spin-summed) in the model orbitals, the response of the natural-orbital rotation of an MP2
//! active space (eigenvector adjoint, zero inside an exactly degenerate cluster: the
//! parallel-transport gauge of the displaced frames), the MP2 amplitudes' Lagrangian, the
//! canonical occupied-occupied and virtual-virtual rotations and one CPHF solve for the
//! occupied-virtual ones.
//!
//! Nothing here is larger than `m x m`, `m t^3` (`t` the frozen and active orbitals), `(o v)^2`
//! (the MP2 amplitudes and the CPHF Hessian below its size limit) or one Coulomb factor at a
//! time: the two-body density is a list of structured Coulomb forms ([`super::forms`]) and the
//! integrals are contracted through the factors ([`super::kernels`]).
use super::cphf;
use super::extended::{extended_densities, model_block_doubles};
use super::forms::{cross_forms, exchange_forms, model_forms, pair_forms, Form, FormSet};
use super::kernels::{fock_response, Factors};
use super::{eigenframe_residual, require_resolved_cut};
use crate::real::MolecularReal;
use crate::{
    cholesky_force::truncation_response_with,
    cholesky_force::Truncation,
    double_factorized::DoubleFactorized,
    frame::degeneracy_tolerance,
    integrals::Eri,
    invalid,
    local_correlation::{
        amplitude, extrapolate_amplitudes, ClosedShellLocalState, Selection as LocalSelection,
        PLAIN_SWEEPS,
    },
};
use mandacaru_math::{Context, Result};
use nalgebra::{DMatrix, DVector};

/// The gradient of `<bar, D>` on the amplitudes of the ordered pair `(i, k)`, `D` the occupied
/// density of the local pairs, `D_ij = -2 sum_k <2 t_ik - t_ik^T, S t_jk S^T>` with `S` the
/// overlap of the two pair bases.
fn occupied_pair_adjoint<R: MolecularReal>(
    state: &ClosedShellLocalState<R>,
    bar: &DMatrix<R>,
    i: usize,
    k: usize,
) -> DMatrix<R> {
    let n = state.lmo.ncols();
    let pair = &state.pairs[state.lookup[i * n + k]];
    let mut out = DMatrix::zeros(pair.eps.len(), pair.eps.len());
    for j in 0..n {
        let other = &state.pairs[state.lookup[j * n + k]];
        let s = pair.c.transpose() * &other.c;
        let x = &s * amplitude(other, j, k) * s.transpose();
        out += (&x * R::constant(2.) - x.transpose()) * (R::constant(-4.) * bar[(i, j)]);
    }
    out
}

fn sym<R: MolecularReal>(x: &DMatrix<R>) -> DMatrix<R> {
    (x + x.transpose()) * R::constant(0.5)
}

/// `4 sum_{r, k < o} Y_rk M_rk` as a matrix of the coefficients of `Y`: the response of a Fock
/// contraction to the change of the Hartree-Fock density, `M = (J - K/2)(L)`.
pub(super) fn add_density_response<R: MolecularReal>(
    g: &mut DMatrix<R>,
    o: usize,
    m_fock: &DMatrix<R>,
    scale: R,
) {
    for r in 0..g.nrows() {
        for k in 0..o {
            g[(r, k)] += R::constant(4.) * scale * m_fock[(r, k)];
        }
    }
}

/// The rotation of an MP2 active space: the full rotation of the canonical orbitals to the model
/// orbitals, the natural occupations and the correlation energy of the selector.
pub struct Rotation<'a, R: MolecularReal = f64> {
    pub matrix: &'a DMatrix<R>,
    pub occupations: &'a [R],
    pub correlation: R,
}

/// What the closed-shell relaxation reads, all in the orthonormal basis.
pub struct ClosedShell<'a, R: MolecularReal = f64> {
    pub eri: &'a Eri<R>,
    /// The one-body operator `h`.
    pub one: &'a DMatrix<R>,
    pub nuclear: R,
    /// The canonical orbitals (`m x m`, columns) and their energies; the lowest `occupied` are
    /// doubly occupied.
    pub orbitals: &'a DMatrix<R>,
    pub energies: &'a [R],
    pub occupied: usize,
    pub frozen: &'a [usize],
    pub active: &'a [usize],
    pub rotation: Option<Rotation<'a, R>>,
    /// The active spin-summed `gamma` (`na x na`) and `Gamma` (`na^4`).
    pub active_one: &'a [R],
    pub active_two: &'a [R],
    /// The occupied-virtual pair count above which the CPHF Hessian is not stored.
    pub matrix_free_above: usize,
    /// The response of a solvent's frozen reaction field, in the canonical orbitals: `one` then
    /// holds the potential of the reference density.
    pub reaction: Option<cphf::Reaction<'a, R>>,
}

/// The relaxed densities in the canonical frame.
pub struct ClosedShellDensities<R: MolecularReal = f64> {
    /// `gamma^A` with the orbital response, not symmetrized.
    pub gamma: DMatrix<R>,
    /// The coefficients of `S^(x)` in the canonical frame.
    pub sigma: DMatrix<R>,
    /// `G_pq - G_qp` on the pairs of exactly degenerate clusters (zero elsewhere).
    pub cluster: DMatrix<R>,
    /// The response of the deterministic frame of a supercell's degenerate clusters, whose
    /// off-cluster rotations are already in the orbital response.
    pub frame: Option<crate::frame::FrameResponse<R>>,
    /// The two-body density as Coulomb forms over the canonical orbitals.
    pub forms: Vec<Form<R>>,
    pub energy: R,
    pub stationarity: R,
    pub cphf_residual: R,
    /// What the truncated double factorization adds to the derivative of the dense Cholesky
    /// model (`relax_truncated`); `None` for the dense two-body tensor.
    pub truncation: Option<Truncation<R>>,
    pub(super) boys_gradient: Option<Vec<R>>,
    pub(super) kohn_sham_gradient: Option<Vec<R>>,
}

pub fn relax<R: MolecularReal>(
    ctx: &Context,
    input: &ClosedShell<'_, R>,
) -> Result<ClosedShellDensities<R>> {
    relax_truncated(ctx, input, None, None)
}

/// [`relax`] for a state of a truncated double-factorized model `truncated`: the generalized Fock
/// block of the active orbitals and the energy are those of the truncated leaves
/// ([`truncation_response`]), and the pivot-side pieces of the truncated derivative are returned
/// in [`ClosedShellDensities::truncation`] for the contraction with the grid. A `selection` made
/// by the local correlation uses the coupled DLPNO-MP2 amplitude Lagrangian.
pub fn relax_truncated<R: MolecularReal>(
    ctx: &Context,
    input: &ClosedShell<'_, R>,
    truncated: Option<&DoubleFactorized<R>>,
    selection: Option<(&crate::MolecularIntegrals<R>, &LocalSelection)>,
) -> Result<ClosedShellDensities<R>> {
    relax_inner(
        ctx, input, truncated, selection, None, None, None, false, None,
    )
}

pub(super) fn relax_with_ks_and_columns<R: MolecularReal>(
    ctx: &Context,
    input: &ClosedShell<'_, R>,
    truncated: Option<&DoubleFactorized<R>>,
    selection: Option<(&crate::MolecularIntegrals<R>, &LocalSelection)>,
    ks: Option<(&crate::MolecularIntegrals<R>, &crate::MeanField<R>)>,
    columns: Option<&dyn mandacaru_paw::pair_leaves::PairColumns<R>>,
    precomputed: Option<(Truncation<R>, DMatrix<R>)>,
    fitted: bool,
    deterministic: Option<(&crate::MolecularIntegrals<R>, &crate::MeanField<R>)>,
) -> Result<ClosedShellDensities<R>> {
    relax_inner(
        ctx,
        input,
        truncated,
        selection,
        ks,
        columns,
        precomputed,
        fitted,
        deterministic,
    )
}

enum Reference<'a, R: MolecularReal> {
    HartreeFock {
        eri: &'a Eri<R>,
        c: &'a DMatrix<R>,
        o: usize,
        energies: &'a [R],
        reaction: Option<cphf::Reaction<'a, R>>,
    },
    KohnSham {
        c: &'a DMatrix<R>,
        o: usize,
        v: usize,
        ground: Box<crate::excitations::gradient::Ground<'a, R>>,
        singlet: Box<crate::excitations::Response<'a, R>>,
        map: DMatrix<R>,
    },
}

impl<R: MolecularReal> Reference<'_, R> {
    fn fock_matrix(&self, h: &DMatrix<R>) -> Result<DMatrix<R>> {
        match self {
            Self::HartreeFock { eri, c, o, .. } => {
                let m = c.ncols();
                let co = c.columns(0, *o).into_owned();
                let occupied_density = &co * co.transpose();
                let (jk_j, jk_k) = crate::scf::real_jk(eri, m, &occupied_density);
                Ok(h + c.tr_mul(&(jk_j * R::constant(2.) - jk_k)) * *c)
            }
            Self::KohnSham { c, ground, .. } => Ok(c.tr_mul(&ground.focks()?[0]) * *c),
        }
    }

    fn fock_response(&self, x: &DMatrix<R>) -> Result<DMatrix<R>> {
        match self {
            Self::HartreeFock {
                eri, c, reaction, ..
            } => {
                let mut out = fock_response(eri, c, x);
                if let Some(reaction) = reaction {
                    out += reaction(x)?;
                }
                Ok(out)
            }
            Self::KohnSham { ground, .. } => Ok(&ground.fock1([x, x])?.0[0] * R::constant(0.5)),
        }
    }

    fn solve_cphf(&self, rhs: &DVector<R>, matrix_free_above: usize) -> Result<(DVector<R>, R)> {
        match self {
            Self::HartreeFock {
                eri,
                c,
                o,
                energies,
                reaction,
            } => {
                let hessian = cphf::Closed {
                    eri,
                    c,
                    o: *o,
                    energies,
                    reaction: *reaction,
                };
                if reaction.is_some() {
                    cphf::resolved_conjugate_gradients(&hessian, rhs)
                } else {
                    cphf::solve(&hessian, rhs, matrix_free_above)
                }
            }
            Self::KohnSham {
                o, v, singlet, map, ..
            } => {
                let (o, v) = (*o, *v);
                let map_o = map.view((0, 0), (o, o));
                let map_v = map.view((o, o), (v, v));
                let rhs_c = DMatrix::from_fn(v, o, |a, i| rhs[a * o + i]);
                let rhs_s = map_v * rhs_c * map_o.transpose();
                let rhs_ia = DVector::from_fn(o * v, |ia, _| {
                    let (i, a) = (ia / v, ia % v);
                    rhs_s[(a, i)]
                });
                let (z_ia, residual) = cphf::solve(singlet.as_ref(), &rhs_ia, matrix_free_above)?;
                let z_s = DMatrix::from_fn(v, o, |a, i| z_ia[i * v + a]);
                let z_c = map_v.transpose() * z_s * map_o;
                let z_ai = DVector::from_fn(o * v, |ai, _| {
                    let (a, i) = (ai / o, ai % o);
                    z_c[(a, i)]
                });
                Ok((z_ai, residual))
            }
        }
    }

    fn finish_explicit(
        &self,
        gamma_a: &mut DMatrix<R>,
        lambda: &DMatrix<R>,
        set: &mut FormSet<R>,
    ) -> Result<Option<Vec<R>>> {
        let l = sym(lambda);
        match self {
            Self::HartreeFock { c, o, .. } => {
                let m = c.ncols();
                *gamma_a += lambda;
                let doubly_occupied = DMatrix::from_fn(m, m, |p, q| {
                    if p == q && p < *o {
                        R::constant(2.)
                    } else {
                        R::constant(0.)
                    }
                });
                cross_forms(set, &l, &doubly_occupied, R::constant(1.));
                exchange_forms(set, &l, &DMatrix::identity(m, *o), -R::constant(1.))?;
                Ok(None)
            }
            Self::KohnSham { ground, .. } => {
                let half = &l * R::constant(0.5);
                Ok(Some(ground.ks_orbital_gradient([&half, &half])?))
            }
        }
    }
}

fn relax_inner<R: MolecularReal>(
    ctx: &Context,
    input: &ClosedShell<'_, R>,
    truncated: Option<&DoubleFactorized<R>>,
    selection: Option<(&crate::MolecularIntegrals<R>, &LocalSelection)>,
    ks: Option<(&crate::MolecularIntegrals<R>, &crate::MeanField<R>)>,
    columns: Option<&dyn mandacaru_paw::pair_leaves::PairColumns<R>>,
    precomputed: Option<(Truncation<R>, DMatrix<R>)>,
    fitted: bool,
    deterministic: Option<(&crate::MolecularIntegrals<R>, &crate::MeanField<R>)>,
) -> Result<ClosedShellDensities<R>> {
    let eri = input.eri;
    let m = eri.m();
    let o = input.occupied;
    let v = m - o;
    let c = input.orbitals;
    let eps = input.energies;
    if c.shape() != (m, m) || eps.len() != m || o > m {
        return Err(invalid(
            "the closed-shell relaxation needs m orbitals and energies",
        ));
    }
    let identity;
    let r_full = match &input.rotation {
        Some(rotation) => rotation.matrix,
        None => {
            identity = DMatrix::<R>::identity(m, m);
            &identity
        }
    };
    let t_indices: Vec<usize> = input.frozen.iter().chain(input.active).copied().collect();
    let t = t_indices.len();
    let (one_t, two_t) =
        extended_densities(input.frozen.len(), input.active_one, input.active_two)?;
    // The held objects: the model block (`extended::model_block_doubles`: the arrays of its
    // eigenproblem on the `t (t + 1)/2` symmetric pairs, then the block and the forms, `m t^3`),
    // a few `m x m` matrices, the amplitude-sized arrays and their pair matrices of an MP2
    // selection (`(o v)^2` each) and the CPHF Hessian below its size limit (stored, its
    // symmetrized copy and the LU factors).
    let amplitudes = if input.rotation.is_some() {
        12 * (o * v).pow(2)
    } else {
        0
    };
    let hessian = if o * v <= input.matrix_free_above {
        3 * (o * v).pow(2)
    } else {
        0
    };
    let _memory = ctx.reserve(mandacaru_math::product(&[
        8,
        model_block_doubles(input.frozen.len(), m, t, 16 * m * m, amplitudes + hessian),
    ])?)?;
    let factors = Factors::new(eri)?;
    // The state's densities in the canonical frame A: gamma^A = R_T gamma R_T^T.
    let rt = DMatrix::from_fn(m, t, |i, j| r_full[(i, t_indices[j])]);
    let gamma_t = DMatrix::from_row_slice(t, t, &one_t);
    let mut gamma_a = &rt * gamma_t * rt.transpose();
    let h = c.tr_mul(input.one) * c;
    // The generalized Fock F_rp = sum h_rq gamma_qp + sum <rq|st> Gamma_pqst and the energy, with
    // Gamma the raw (unsymmetrized) model density: only the `(r c | b d)` integrals of the model
    // orbitals `c rt` against the canonical ones are needed (`m t^3`).
    let ct = c * &rt;
    let block = factors.model_block(c, &ct);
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
    let (truncation, extra_fock, extra_energy) = match (precomputed, truncated) {
        (Some((response, u_act)), _) => {
            let delta = c.tr_mul(&response.fock) * u_act.transpose();
            let e = response.energy;
            (Some(response), Some(delta), e)
        }
        (None, Some(factorized)) => {
            let frozen = input.frozen.len();
            let active = ct.columns(frozen, input.active.len()).into_owned();
            let response = truncation_response_with(
                ctx,
                eri,
                columns,
                factorized,
                &active,
                input.active_two,
                fitted,
            )?;
            let delta = c.tr_mul(&response.fock);
            for a in 0..input.active.len() {
                for r in 0..m {
                    f_t[(r, frozen + a)] += delta[(r, a)];
                }
            }
            (Some(response), None, R::constant(0.))
        }
        (None, None) => (None, None, R::constant(0.)),
    };
    let mut fock = &h * &gamma_a + &f_t * rt.transpose();
    if let Some(extra) = extra_fock {
        fock += extra;
    }
    let energy = input.nuclear
        + h.component_mul(&gamma_a).sum()
        + R::constant(0.5) * rt.component_mul(&f_t).sum()
        + extra_energy;
    let mut set = FormSet::<R>::new();
    model_forms(&mut set, &two_t, t, &rt)?;
    drop(two_t);
    // The reference Fock matrix of the reference: h + 2J - K (HF) or F_KS (KS).
    let co = c.columns(0, o).into_owned();
    let cv = c.columns(o, v).into_owned();
    let ref_ops = match ks {
        None => Reference::HartreeFock {
            eri,
            c,
            o,
            energies: eps,
            reaction: input.reaction,
        },
        Some((integrals, reference)) => {
            let model_kind = crate::excitations::gradient::check(
                integrals,
                reference,
                &crate::excitations::Request::new(1),
            )?;
            let singlet = crate::excitations::Response::new(
                integrals,
                reference,
                crate::excitations::Spin::Singlet,
                mandacaru_models::realtime::Kernel::Adiabatic,
            )?;
            let ground = crate::excitations::gradient::Ground::new(
                integrals,
                reference,
                vec![(o, eps.to_vec(), c.clone())],
                model_kind,
            )?;
            let map = singlet.orbitals().tr_mul(c);
            Reference::KohnSham {
                c,
                o,
                v,
                ground: Box::new(ground),
                singlet: Box::new(singlet),
                map,
            }
        }
    };
    let fock_hf = ref_ops.fock_matrix(&h)?;
    let stationarity = (0..o)
        .flat_map(|i| (o..m).map(move |a| (i, a)))
        .fold(R::ZERO, |w, (i, a)| w.larger(fock_hf[(a, i)].mag()));
    if stationarity > super::floor::<R>(1e-6) {
        return Err(invalid(format!(
            "the reference is not stationary: its occupied-virtual Fock elements reach {stationarity:.2e}, above the \
             1e-6 the CPHF response assumes"
        )));
    }
    let mut g = &fock * R::constant(2.);
    // The frozen reaction field moves with the Hartree-Fock density `D`: the energy changes by
    // `tr[(gamma - D) dV]`.
    if let Some(reaction) = input.reaction {
        let mut change = sym(&gamma_a);
        for i in 0..o {
            change[(i, i)] -= R::constant(2.);
        }
        add_density_response(&mut g, o, &reaction(&change)?, R::constant(1.));
    }
    // Lambda: the coefficients of the fixed-orbital Fock matrix f^(x); sigma: of S^(x) in frame A.
    let mut lambda = DMatrix::<R>::zeros(m, m);
    let mut boys_gradient = None;
    let mut sigma = DMatrix::<R>::zeros(m, m);
    if let Some(rotation) = &input.rotation {
        let n = rotation.occupations;
        let r_full = rotation.matrix;
        require_resolved_cut(n, &[0..o, o..m], input.frozen, input.active)?;
        // The natural-orbital adjoint: dE = <D-bar, dD> per block (canonical coordinates).
        let q_phi = r_full.transpose() * (&fock - fock.transpose()) * r_full;
        let keep: Vec<usize> = (0..o).filter(|i| !input.frozen.contains(i)).collect();
        let virtuals: Vec<usize> = (o..m).collect();
        let adjoint = |block: &[usize]| {
            let k = block.len();
            let rb = DMatrix::from_fn(k, k, |i, j| r_full[(block[i], block[j])]);
            let y = DMatrix::from_fn(k, k, |a, b| {
                let (na, nb) = (n[block[a]], n[block[b]]);
                if a == b || (nb - na).mag() < degeneracy_tolerance::<R>() {
                    R::constant(0.)
                } else {
                    q_phi[(block[a], block[b])] / (nb - na)
                }
            });
            &rb * y * rb.transpose()
        };
        let bar_vv = adjoint(&virtuals);
        let in_selector_frame = |density: &DMatrix<R>, block: &[usize], offset: usize| {
            let k = block.len();
            let rb = DMatrix::from_fn(k, k, |i, j| r_full[(block[i], block[j])]);
            let local =
                DMatrix::from_fn(k, k, |i, j| density[(block[i] - offset, block[j] - offset)]);
            rb.transpose() * local * rb
        };
        let off_diagonal = |density: &DMatrix<R>, block: &[usize], offset: usize| {
            let labels: Vec<R> = block.iter().map(|&p| n[p]).collect();
            eigenframe_residual(&in_selector_frame(density, block, offset), &labels)
        };
        if let Some((integrals, local_sel)) = selection {
            let (state, occupied_density, ..) = crate::local_correlation::closed_shell_state(
                integrals,
                c,
                eps,
                o,
                &local_sel.frozen,
                &local_sel.options,
            )?;
            super::require_resolved_pno(state.pno_gap)?;
            let residual = off_diagonal(&state.virtual_density, &virtuals, o);
            if residual > super::floor::<R>(1e-11) {
                return Err(invalid(format!(
                    "the natural orbitals of the active space do not diagonalize its DLPNO-MP2 \
                     density (off-diagonal {residual:.2e}): the eigenvector response needs exact \
                     eigenvectors"
                )));
            }
            if (state.correlation_energy - rotation.correlation).mag()
                > super::floor::<R>(1e-9) * rotation.correlation.mag().larger(R::constant(1e-3))
            {
                return Err(invalid(format!(
                    "the rebuilt DLPNO-MP2 correlation energy {:.12e} does not match the \
                     selector's {:.12e}",
                    state.correlation_energy, rotation.correlation
                )));
            }
            let mut bar_v_full = DMatrix::<R>::zeros(m, m);
            bar_v_full.view_mut((o, o), (v, v)).copy_from(&bar_vv);
            let n_corr = state.lmo.ncols();
            // The active occupied orbitals are eigenvectors of the occupied density too: its
            // adjoint and the density's correlation part, both in the localized orbitals.
            let correlated: Vec<usize> = (0..o).filter(|i| !local_sel.frozen.contains(i)).collect();
            let (bar_occupied, occupied_change) = {
                let bar_k = adjoint(&keep);
                let mut bar_oo = DMatrix::<R>::zeros(n_corr, n_corr);
                for (i, &p) in keep.iter().enumerate() {
                    for (j, &q) in keep.iter().enumerate() {
                        let at = |p| correlated.iter().position(|&x| x == p);
                        if let (Some(a), Some(b)) = (at(p), at(q)) {
                            bar_oo[(a, b)] = bar_k[(i, j)];
                        }
                    }
                }
                let change = DMatrix::from_fn(n_corr, n_corr, |i, j| {
                    let two = if i == j { R::constant(2.) } else { R::ZERO };
                    occupied_density[(correlated[i], correlated[j])] - two
                });
                let u = &state.boys_rotation;
                (u.transpose() * bar_oo * u, u.transpose() * change * u)
            };
            let mut rhs = Vec::with_capacity(state.pairs.len());
            let mut t_tilde = Vec::with_capacity(state.pairs.len());
            for pair in &state.pairs {
                let bar_b = pair.c.transpose() * &bar_v_full * &pair.c;
                let r = (&bar_b * &pair.t + &pair.t * &bar_b
                    - &bar_b * pair.t.transpose() * R::constant(0.5)
                    - pair.t.transpose() * &bar_b * R::constant(0.5))
                    * R::constant(4.);
                let r = r
                    + (occupied_pair_adjoint(&state, &bar_occupied, pair.i, pair.j)
                        + occupied_pair_adjoint(&state, &bar_occupied, pair.j, pair.i).transpose())
                        * R::constant(0.5);
                let size = pair.eps.len();
                let init = DMatrix::from_fn(size, size, |a, b| {
                    r[(a, b)]
                        / (pair.eps[a] + pair.eps[b]
                            - state.occupied_fock[(pair.i, pair.i)]
                            - state.occupied_fock[(pair.j, pair.j)])
                });
                rhs.push(r);
                t_tilde.push(init);
            }
            let mut converged = state.pairs.is_empty();
            // The adjoint of the amplitude equations: the same sweep, accelerated the same way.
            let guess = t_tilde.clone();
            let mut diis = crate::scf::Diis::new();
            for iteration in 0..2 * PLAIN_SWEEPS {
                if iteration == PLAIN_SWEEPS {
                    t_tilde.clone_from(&guess);
                }
                let mut next = Vec::with_capacity(state.pairs.len());
                let mut largest = R::ZERO;
                for (idx_p, pair) in state.pairs.iter().enumerate() {
                    let size = pair.eps.len();
                    let mut residual = -&rhs[idx_p]
                        + DMatrix::from_fn(size, size, |a, b| {
                            (pair.eps[a] + pair.eps[b]) * t_tilde[idx_p][(a, b)]
                        });
                    for k in 0..n_corr {
                        if state.occupied_fock[(pair.i, k)].mag() > R::constant(1e-6) {
                            let other_idx = state.lookup[k * n_corr + pair.j];
                            let other = &state.pairs[other_idx];
                            let s = pair.c.transpose() * &other.c;
                            let tkj = if k <= pair.j {
                                t_tilde[other_idx].clone()
                            } else {
                                t_tilde[other_idx].transpose()
                            };
                            residual -=
                                (&s * tkj * s.transpose()) * state.occupied_fock[(pair.i, k)];
                        }
                        if state.occupied_fock[(k, pair.j)].mag() > R::constant(1e-6) {
                            let other_idx = state.lookup[pair.i * n_corr + k];
                            let other = &state.pairs[other_idx];
                            let s = pair.c.transpose() * &other.c;
                            let tik = if pair.i <= k {
                                t_tilde[other_idx].clone()
                            } else {
                                t_tilde[other_idx].transpose()
                            };
                            residual -=
                                (&s * tik * s.transpose()) * state.occupied_fock[(k, pair.j)];
                        }
                    }
                    largest = largest.larger(residual.amax());
                    next.push(
                        &t_tilde[idx_p]
                            - DMatrix::from_fn(size, size, |a, b| {
                                residual[(a, b)]
                                    / (pair.eps[a] + pair.eps[b]
                                        - state.occupied_fock[(pair.i, pair.i)]
                                        - state.occupied_fock[(pair.j, pair.j)])
                            }),
                    );
                }
                if iteration >= PLAIN_SWEEPS {
                    let old: Vec<_> = t_tilde.iter().collect();
                    extrapolate_amplitudes(&mut diis, &old, next.iter_mut().collect());
                }
                t_tilde = next;
                if largest < super::floor::<R>(1e-12) {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Err(invalid("coupled DLPNO-MP2 Lagrangian did not converge"));
            }
            let mut pair_mat = DMatrix::<R>::zeros(o * v, o * v);
            let mut f_vir = DMatrix::<R>::zeros(m, m);
            for (idx_p, pair) in state.pairs.iter().enumerate() {
                let tt = &t_tilde[idx_p];
                let t_canon = &pair.c * (-tt) * pair.c.transpose();
                let weight = if pair.i == pair.j {
                    R::constant(1.)
                } else {
                    R::constant(2.)
                };
                f_vir -= &pair.c
                    * (tt * pair.t.transpose() + tt.transpose() * &pair.t)
                    * pair.c.transpose()
                    * weight;
                for ip in 0..o {
                    let wi = state.lmo[(ip, pair.i)];
                    if wi == R::constant(0.) {
                        continue;
                    }
                    for jp in 0..o {
                        let wj = state.lmo[(jp, pair.j)];
                        if wj == R::constant(0.) {
                            continue;
                        }
                        let wij = wi * wj;
                        for a in 0..v {
                            for b in 0..v {
                                pair_mat[(ip * v + a, jp * v + b)] += wij * t_canon[(o + a, o + b)];
                            }
                        }
                    }
                }
                if pair.i != pair.j {
                    for ip in 0..o {
                        let wj = state.lmo[(ip, pair.j)];
                        if wj == R::constant(0.) {
                            continue;
                        }
                        for jp in 0..o {
                            let wi = state.lmo[(jp, pair.i)];
                            if wi == R::constant(0.) {
                                continue;
                            }
                            let wji = wj * wi;
                            for a in 0..v {
                                for b in 0..v {
                                    pair_mat[(ip * v + a, jp * v + b)] +=
                                        wji * t_canon[(o + b, o + a)];
                                }
                            }
                        }
                    }
                }
            }
            let mut f_occ_lmo = DMatrix::<R>::zeros(n_corr, n_corr);
            for (idx_p, pair) in state.pairs.iter().enumerate() {
                let Some(resp) = &pair.pno_resp else {
                    continue;
                };
                let tt = &t_tilde[idx_p];
                let weight = if pair.i == pair.j {
                    R::constant(1.)
                } else {
                    R::constant(2.)
                };
                let d_vir_pair = if pair.i == pair.j {
                    (&pair.t * R::constant(2.) - pair.t.transpose()) * pair.t.transpose()
                } else {
                    (&pair.t * R::constant(2.) - pair.t.transpose()) * pair.t.transpose()
                        + (pair.t.transpose() * R::constant(2.) - &pair.t) * &pair.t
                };
                let mut g_c = &bar_v_full
                    * &pair.c
                    * (&d_vir_pair + d_vir_pair.transpose())
                    * R::constant(2.)
                    - &resp.spin.q
                        * (&resp.k_q * (&resp.spin.v_keep * &resp.spin.w) * tt.transpose()
                            + resp.k_q.transpose() * (&resp.spin.v_keep * &resp.spin.w) * tt)
                        * weight
                    - &fock_hf
                        * &pair.c
                        * (tt * pair.t.transpose()
                            + &pair.t * tt.transpose()
                            + tt.transpose() * &pair.t
                            + pair.t.transpose() * tt)
                        * weight;
                for k in 0..n_corr {
                    if state.occupied_fock[(pair.i, k)].mag() > R::constant(1e-6) {
                        let other_idx = state.lookup[k * n_corr + pair.j];
                        let other = &state.pairs[other_idx];
                        let tkj = if k <= pair.j {
                            other.t.clone()
                        } else {
                            other.t.transpose()
                        };
                        g_c += &other.c
                            * (&tkj * (other.c.transpose() * &pair.c) * tt.transpose()
                                + tkj.transpose() * (other.c.transpose() * &pair.c) * tt)
                            * (weight * state.occupied_fock[(pair.i, k)]);
                    }
                    if state.occupied_fock[(k, pair.j)].mag() > R::constant(1e-6) {
                        let other_idx = state.lookup[pair.i * n_corr + k];
                        let other = &state.pairs[other_idx];
                        let tik = if pair.i <= k {
                            other.t.clone()
                        } else {
                            other.t.transpose()
                        };
                        g_c += &other.c
                            * (&tik * (other.c.transpose() * &pair.c) * tt.transpose()
                                + tik.transpose() * (other.c.transpose() * &pair.c) * tt)
                            * (weight * state.occupied_fock[(k, pair.j)]);
                    }
                    if state.occupied_fock[(k, pair.i)].mag() > R::constant(1e-6) {
                        let other_idx = state.lookup[k * n_corr + pair.j];
                        let other = &state.pairs[other_idx];
                        let tt_kj = if k <= pair.j {
                            t_tilde[other_idx].clone()
                        } else {
                            t_tilde[other_idx].transpose()
                        };
                        let t_ij = if pair.i <= pair.j {
                            pair.t.clone()
                        } else {
                            pair.t.transpose()
                        };
                        g_c += &other.c
                            * (&tt_kj * (other.c.transpose() * &pair.c) * t_ij.transpose()
                                + tt_kj.transpose() * (other.c.transpose() * &pair.c) * t_ij)
                            * (R::constant(2.) * state.occupied_fock[(k, pair.i)]);
                    }
                    // The second orientation; a diagonal pair has only one.
                    if pair.i != pair.j
                        && state.occupied_fock[(pair.j, k)].mag() > R::constant(1e-6)
                    {
                        let other_idx = state.lookup[pair.i * n_corr + k];
                        let other = &state.pairs[other_idx];
                        let tt_ik = if pair.i <= k {
                            t_tilde[other_idx].clone()
                        } else {
                            t_tilde[other_idx].transpose()
                        };
                        let t_ij = if pair.i <= pair.j {
                            pair.t.clone()
                        } else {
                            pair.t.transpose()
                        };
                        g_c += &other.c
                            * (&tt_ik * (other.c.transpose() * &pair.c) * t_ij.transpose()
                                + tt_ik.transpose() * (other.c.transpose() * &pair.c) * t_ij)
                            * (R::constant(2.) * state.occupied_fock[(pair.j, k)]);
                    }
                }
                // The pair's overlaps with its neighbors in the occupied density.
                let orientations = if pair.i == pair.j {
                    vec![(pair.i, pair.j)]
                } else {
                    vec![(pair.i, pair.j), (pair.j, pair.i)]
                };
                for (i, k) in orientations {
                    let a = amplitude(pair, i, k);
                    let y = &a * R::constant(2.) - a.transpose();
                    for j in 0..n_corr {
                        let other = &state.pairs[state.lookup[j * n_corr + k]];
                        let s = pair.c.transpose() * &other.c;
                        let b = amplitude(other, j, k);
                        let gradient = &y * &s * b.transpose() + y.transpose() * &s * &b;
                        g_c += &other.c
                            * gradient.transpose()
                            * (R::constant(-4.) * bar_occupied[(i, j)]);
                    }
                }
                let drop_c = &resp.spin.q * &resp.spin.v_drop;
                let g_sub = drop_c.transpose() * &g_c * resp.spin.w.transpose();
                let (nd, nk) = (resp.spin.occ_drop.len(), resp.spin.occ_keep.len());
                let y = DMatrix::from_fn(nd, nk, |d, k| {
                    g_sub[(d, k)] / (resp.spin.occ_keep[k] - resp.spin.occ_drop[d])
                });
                let bar_d = &resp.spin.v_drop * y * resp.spin.v_keep.transpose();
                let bar_d = (&bar_d + bar_d.transpose()) * R::constant(0.5);
                // The density that selects the pair natural orbitals carries the pair's weight.
                let r0 = (&bar_d * &resp.t0_q + &resp.t0_q * &bar_d
                    - &bar_d * resp.t0_q.transpose() * R::constant(0.5)
                    - resp.t0_q.transpose() * &bar_d * R::constant(0.5))
                    * (R::constant(4.) * weight);
                let sq = resp.spin.eps_q.len();
                let t0_tilde = DMatrix::from_fn(sq, sq, |a, b| {
                    r0[(a, b)]
                        / (resp.spin.eps_q[a] + resp.spin.eps_q[b]
                            - state.occupied_fock[(pair.i, pair.i)]
                            - state.occupied_fock[(pair.j, pair.j)])
                });
                f_vir -= &resp.spin.q
                    * (&t0_tilde * resp.t0_q.transpose() + t0_tilde.transpose() * &resp.t0_q)
                    * resp.spin.q.transpose();
                let e_occ = t0_tilde.component_mul(&resp.t0_q).sum();
                f_occ_lmo[(pair.i, pair.i)] += e_occ;
                f_occ_lmo[(pair.j, pair.j)] += e_occ;
                let t_canon = &resp.spin.q * (-&t0_tilde) * resp.spin.q.transpose();
                let half = if pair.i == pair.j {
                    R::constant(1.)
                } else {
                    R::constant(0.5)
                };
                for ip in 0..o {
                    let wi = state.lmo[(ip, pair.i)];
                    if wi == R::constant(0.) {
                        continue;
                    }
                    for jp in 0..o {
                        let wj = state.lmo[(jp, pair.j)];
                        if wj == R::constant(0.) {
                            continue;
                        }
                        let wij = wi * wj * half;
                        for a in 0..v {
                            for b in 0..v {
                                pair_mat[(ip * v + a, jp * v + b)] += wij * t_canon[(o + a, o + b)];
                            }
                        }
                    }
                }
                if pair.i != pair.j {
                    for ip in 0..o {
                        let wj = state.lmo[(ip, pair.j)];
                        if wj == R::constant(0.) {
                            continue;
                        }
                        for jp in 0..o {
                            let wi = state.lmo[(jp, pair.i)];
                            if wi == R::constant(0.) {
                                continue;
                            }
                            let wji = wj * wi * half;
                            for a in 0..v {
                                for b in 0..v {
                                    pair_mat[(ip * v + a, jp * v + b)] +=
                                        wji * t_canon[(o + b, o + a)];
                                }
                            }
                        }
                    }
                }
            }
            for i in 0..n_corr {
                for k in 0..n_corr {
                    let mut val = R::constant(0.);
                    for j in 0..n_corr {
                        let ij_idx = state.lookup[i * n_corr + j];
                        let kj_idx = state.lookup[k * n_corr + j];
                        let pij = &state.pairs[ij_idx];
                        let pkj = &state.pairs[kj_idx];
                        let s = pij.c.transpose() * &pkj.c;
                        let tt_ij = if i <= j {
                            t_tilde[ij_idx].clone()
                        } else {
                            t_tilde[ij_idx].transpose()
                        };
                        let t_kj = if k <= j {
                            pkj.t.clone()
                        } else {
                            pkj.t.transpose()
                        };
                        val += R::constant(2.)
                            * tt_ij.component_mul(&(&s * t_kj * s.transpose())).sum();
                    }
                    f_occ_lmo[(i, k)] += val;
                }
            }
            let f_bar = sym(&(&state.lmo * &f_occ_lmo * state.lmo.transpose() + f_vir));
            let mut g_pair_occ = DMatrix::<R>::zeros(m, o);
            factors.blocks(&[(c, &cv), (&co, c), (&co, &cv)], |weight, blocks| {
                let (r_a, i_r, i_a) = (&blocks[0], &blocks[1], &blocks[2]);
                let mut y = DMatrix::<R>::zeros(o, v);
                for i in 0..o {
                    for a in 0..v {
                        let mut sum = R::constant(0.);
                        for j in 0..o {
                            for b in 0..v {
                                sum += pair_mat[(i * v + a, j * v + b)] * i_a[(j, b)];
                            }
                        }
                        y[(i, a)] = sum;
                    }
                }
                let contrib = r_a * y.transpose() * (R::constant(2.) * weight);
                g_pair_occ += &contrib;
                let mut occupied_columns = g.columns_mut(0, o);
                occupied_columns += contrib;
                let mut virtual_columns = g.columns_mut(o, v);
                virtual_columns += i_r.tr_mul(&y) * (R::constant(2.) * weight);
            });
            let m_occ = &state.occupied_fock * (&f_occ_lmo + f_occ_lmo.transpose());
            let lmo_occ = state.lmo.rows(0, o);
            let m_pair = lmo_occ.transpose() * g_pair_occ.rows(0, o) * lmo_occ;
            // The occupied density's adjoint is fixed in the canonical frame, so it turns with the
            // localized orbitals.
            let m_density = &bar_occupied * &occupied_change * R::constant(2.);
            let g_kappa = &m_occ - m_occ.transpose() + &m_pair - m_pair.transpose() + &m_density
                - m_density.transpose();
            let boys = super::boys_response(
                integrals,
                c,
                &state.boys_centers,
                &state.boys_rotation,
                &state.position,
                &correlated,
                &g_kappa,
            )?;
            g += &boys.g_mo;
            boys_gradient = Some(boys.ao_gradient);
            let eo = DMatrix::<R>::identity(m, o);
            let ev = DMatrix::from_fn(m, v, |p, a| {
                if p == o + a {
                    R::constant(1.)
                } else {
                    R::constant(0.)
                }
            });
            pair_forms(&mut set, &[(&eo, &ev)], &pair_mat, R::constant(0.5))?;
            g += &fock_hf * &f_bar * R::constant(2.);
            add_density_response(&mut g, o, &ref_ops.fock_response(&f_bar)?, R::constant(1.));
            lambda += f_bar;
        } else {
            let bar_k = adjoint(&keep);
            let mut bar_oo = DMatrix::<R>::zeros(o, o);
            for (i, &a) in keep.iter().enumerate() {
                for (j, &b) in keep.iter().enumerate() {
                    bar_oo[(a, b)] = bar_k[(i, j)];
                }
            }
            // MP2 amplitudes t_ijab = (ia|jb) / D_ijab and the adjoint of D(t).
            let iajb = factors.ov_matrix(&co, &cv);
            let chem = |i: usize, a: usize, j: usize, b: usize| iajb[(i * v + a, j * v + b)];
            let idx = |i: usize, j: usize, a: usize, b: usize| ((i * o + j) * v + a) * v + b;
            let delta =
                |i: usize, j: usize, a: usize, b: usize| eps[i] + eps[j] - eps[o + a] - eps[o + b];
            let mut amp = vec![R::constant(0.); o * o * v * v];
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            amp[idx(i, j, a, b)] = chem(i, a, j, b) / delta(i, j, a, b);
                        }
                    }
                }
            }
            let tilde =
                |x: &[R], i, j, a, b| R::constant(2.) * x[idx(i, j, a, b)] - x[idx(i, j, b, a)];
            // The selector's own correlation energy: canonical MP2.
            let mut correlation = R::constant(0.);
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            correlation += tilde(&amp, i, j, a, b) * chem(i, a, j, b);
                        }
                    }
                }
            }
            // The eigenvector adjoint needs the natural orbitals to diagonalize the MP2 densities.
            let mut dvv = DMatrix::<R>::zeros(v, v);
            let mut doo = DMatrix::<R>::zeros(o, o);
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            let x = tilde(&amp, i, j, a, b);
                            for c in 0..v {
                                dvv[(a, c)] += x * amp[idx(i, j, c, b)]
                                    + tilde(&amp, i, j, c, b) * amp[idx(i, j, a, b)];
                            }
                            for k in 0..o {
                                doo[(i, k)] -= x * amp[idx(k, j, a, b)]
                                    + tilde(&amp, k, j, a, b) * amp[idx(i, j, a, b)];
                            }
                        }
                    }
                }
            }
            let residual = off_diagonal(&dvv, &virtuals, o).larger(off_diagonal(&doo, &keep, 0));
            if residual > super::floor::<R>(1e-11) {
                return Err(invalid(format!(
                "the natural orbitals of the active space do not diagonalize its MP2 densities (off-diagonal \
                 {residual:.2e}): the eigenvector response needs exact eigenvectors"
            )));
            }
            if (correlation - rotation.correlation).mag()
                > super::floor::<R>(1e-9) * rotation.correlation.mag().larger(R::constant(1e-3))
            {
                return Err(mandacaru_math::Error::Unsupported(
                "the analytic variational force does not support the natural-orbital response of this \
                 selection yet: it is implemented for canonical MP2, and these natural orbitals do not come \
                 from it"
                    .into(),
            ));
            }
            // L = <bar_oo, D_oo> + <bar_vv, D_vv> = B(t, t); dL/dt = d1 B + d2 B.
            let mut vt = vec![R::constant(0.); amp.len()];
            let mut wt = vec![R::constant(0.); amp.len()];
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            let (mut x, mut y) = (R::constant(0.), R::constant(0.));
                            for k in 0..o {
                                x -= R::constant(2.) * bar_oo[(i, k)] * amp[idx(k, j, a, b)];
                                y -= R::constant(2.) * bar_oo[(i, k)] * tilde(&amp, k, j, a, b);
                            }
                            for e in 0..v {
                                x += R::constant(2.) * bar_vv[(a, e)] * amp[idx(i, j, e, b)];
                                y += R::constant(2.) * bar_vv[(a, e)] * tilde(&amp, i, j, e, b);
                            }
                            vt[idx(i, j, a, b)] = x;
                            wt[idx(i, j, a, b)] = y;
                        }
                    }
                }
            }
            let mut bar = vec![R::constant(0.); amp.len()];
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            let dl = R::constant(2.) * vt[idx(i, j, a, b)] - vt[idx(i, j, b, a)]
                                + wt[idx(i, j, a, b)];
                            bar[idx(i, j, a, b)] = dl / delta(i, j, a, b);
                        }
                    }
                }
            }
            drop((vt, wt));
            let bar: Vec<R> = (0..amp.len())
                .map(|f| {
                    let b = f % v;
                    let a = (f / v) % v;
                    let j = (f / (v * v)) % o;
                    let i = f / (v * v * o);
                    R::constant(0.5) * (bar[idx(i, j, a, b)] + bar[idx(j, i, b, a)])
                })
                .collect();
            // sum bar (ia|jb)^(x): Gamma_{i j a b} += 2 bar; its orbital response; the energies.
            let mut coefficient = vec![R::constant(0.); m];
            for i in 0..o {
                for j in 0..o {
                    for a in 0..v {
                        for b in 0..v {
                            let value = bar[idx(i, j, a, b)];
                            coefficient[i] -= R::constant(2.) * value * amp[idx(i, j, a, b)];
                            coefficient[o + a] += R::constant(2.) * value * amp[idx(i, j, a, b)];
                        }
                    }
                }
            }
            // g_ri += 2 sum_jab bar_ijab (r a|j b) and g_{r a} += 2 sum_jb bar_ijab (i r|j b), per
            // factor: Y_ia = sum_jb bar_ijab B_jb, then two products with the factor's slabs.
            factors.blocks(&[(c, &cv), (&co, c), (&co, &cv)], |weight, blocks| {
                let (r_a, i_r, i_a) = (&blocks[0], &blocks[1], &blocks[2]);
                let mut y = DMatrix::<R>::zeros(o, v);
                for i in 0..o {
                    for j in 0..o {
                        for a in 0..v {
                            for b in 0..v {
                                y[(i, a)] += bar[idx(i, j, a, b)] * i_a[(j, b)];
                            }
                        }
                    }
                }
                let mut occupied_columns = g.columns_mut(0, o);
                occupied_columns += r_a * y.transpose() * (R::constant(2.) * weight);
                let mut virtual_columns = g.columns_mut(o, v);
                virtual_columns += i_r.tr_mul(&y) * (R::constant(2.) * weight);
            });
            // The pair matrix of Gamma_{i j a b} += 2 bar, as the forms of an occupied-virtual block.
            let mut pair = DMatrix::<R>::zeros(o * v, o * v);
            for i in 0..o {
                for a in 0..v {
                    for j in 0..o {
                        for b in 0..v {
                            pair[(i * v + a, j * v + b)] = bar[idx(i, j, a, b)];
                        }
                    }
                }
            }
            drop(bar);
            let eo = DMatrix::<R>::identity(m, o);
            let ev = DMatrix::from_fn(m, v, |p, a| {
                if p == o + a {
                    R::constant(1.)
                } else {
                    R::constant(0.)
                }
            });
            pair_forms(&mut set, &[(&eo, &ev)], &pair, R::constant(0.5))?;
            for p in 0..m {
                g[(p, p)] += R::constant(2.) * eps[p] * coefficient[p];
            }
            let diagonal = DMatrix::from_diagonal(&DVector::from_column_slice(&coefficient));
            add_density_response(
                &mut g,
                o,
                &ref_ops.fock_response(&diagonal)?,
                R::constant(1.),
            );
            lambda += diagonal;
        }
    }
    // The canonical occupied-occupied and virtual-virtual rotations; inside an exactly degenerate
    // cluster, the parallel-transport gauge of the displaced frames (`cluster`, through
    // `lowdin_gauge`), and where the caller's clusters follow the operators of a deterministic
    // frame, their motion, which also couples them to the off-cluster rotations (added to g here).
    let frame = match deterministic {
        Some((integrals, reference)) => {
            let antisymmetric = &g - g.transpose();
            crate::frame::frame_response(integrals, reference, input.orbitals, &antisymmetric)?
        }
        None => None,
    };
    if let Some(response) = &frame {
        g += &response.antisymmetric * R::constant(0.5);
    }
    let antisymmetric = &g - g.transpose();
    let mut omega = DMatrix::<R>::zeros(m, m);
    let mut cluster = DMatrix::<R>::zeros(m, m);
    for p in 0..m {
        for q in 0..m {
            if p == q || (p < o) != (q < o) {
                continue;
            }
            if (eps[p] - eps[q]).mag() < degeneracy_tolerance::<R>() {
                cluster[(p, q)] = antisymmetric[(p, q)];
            } else {
                omega[(p, q)] = if p > q {
                    antisymmetric[(p, q)] / (eps[p] - eps[q])
                } else {
                    antisymmetric[(q, p)] / (eps[q] - eps[p])
                };
            }
        }
    }
    let omega_fock = ref_ops.fock_response(&omega)?;
    add_density_response(&mut g, o, &omega_fock, -R::constant(0.5));
    lambda -= &omega * R::constant(0.5);
    sigma += DMatrix::from_fn(m, m, |p, q| {
        R::constant(0.25) * omega[(p, q)] * (eps[p] + eps[q])
    });
    // CPHF / CPKS: (eps_a - eps_i + A) z = G_ai - G_ia.
    let rhs = DVector::from_fn(o * v, |ai, _| {
        let (a, i) = (ai / o, ai % o);
        g[(o + a, i)] - g[(i, o + a)]
    });
    let (z, cphf_residual) = ref_ops.solve_cphf(&rhs, input.matrix_free_above)?;
    let mut zs = DMatrix::<R>::zeros(m, m);
    for a in 0..v {
        for i in 0..o {
            zs[(o + a, i)] = z[a * o + i];
            zs[(i, o + a)] = z[a * o + i];
        }
    }
    lambda -= &zs * R::constant(0.5);
    sigma += DMatrix::from_fn(m, m, |p, q| {
        R::constant(0.25) * zs[(p, q)] * (eps[p] + eps[q])
    });
    let z_fock = ref_ops.fock_response(&zs)?;
    for r in 0..m {
        for k in 0..o {
            sigma[(r, k)] += z_fock[(r, k)];
        }
    }
    sigma -= &g * R::constant(0.5);
    let kohn_sham_gradient = ref_ops.finish_explicit(&mut gamma_a, &lambda, &mut set)?;
    Ok(ClosedShellDensities {
        gamma: gamma_a,
        sigma,
        cluster,
        frame,
        forms: set.finish()?,
        energy,
        stationarity,
        cphf_residual,
        truncation,
        boys_gradient,
        kohn_sham_gradient,
    })
}
