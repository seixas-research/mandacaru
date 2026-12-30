//! The relaxed densities of a variational state on a spinor (generalized Hartree-Fock) reference.
//!
//! The model orbitals are the `2m` canonical spinors of the reference (complex, in the Lowdin
//! frame), the state's densities `gamma_pq = <a+_p a_q>` and `Gamma_pqrs = <a+_p a+_q a_s a_r>`
//! (Hermitian, over the `N = 2m` spinors) enter the energy `E = sum gamma h + 1/2 sum Gamma g +
//! E_nn` with `g_pqrs = (pr|qs)` the Coulomb integral of the spin-traced pair densities
//! `phi*_p phi_r`. The orbitals move with the geometry through the reference's own equations: the
//! occupied-virtual rotations solve one coupled-perturbed Hartree-Fock problem (written for the
//! real and imaginary parts of the complex rotation, so the real [`cphf::Hessian`] and its solver
//! are shared), the occupied-occupied and virtual-virtual rotations are the canonical ones, and
//! the overlap term collects into one energy-weighted density.
//!
//! Everything is carried into raw-AO matrices of the charge channel (the real symmetric part of the
//! spin-traced densities, through the existing fixed-density gradient) and the complex spin-orbit
//! density (through the projection derivative of the spin-orbit term): no complex form exists. The
//! two-body density is moved into the Lowdin frame as one real `m^4` array and handed to
//! [`forms::model_forms`].
//!
//! Inside a group of exactly degenerate spinors the canonical frame is the eigensolver's choice.
//! A Kramers pair (a cluster of two) is put into the deterministic frame of
//! [`crate::kramers_frame`] and its rotation with the geometry is a source of the
//! rotation gradient ([`pair_frame_source`]); a cluster of more than two, and a pair the spin axis
//! does not resolve, keep the refusal: the generalized-Fock element between two such spinors must
//! vanish, and the solve refuses otherwise by name. An active space with a frozen core is the
//! state "frozen determinant times active state" embedded in the whole spinor space.
use super::forms::{model_forms, FormSet};
use super::{cphf, FixedDensities, VariationalDensities};
use crate::real::MolecularReal;
use crate::{
    frame::{degeneracy_tolerance, SpinorClusters, SpinorResponse},
    invalid,
    transform::Model,
    MeanField, MolecularIntegrals,
};
use mandacaru_math::Result;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

fn cabs<R: MolecularReal>(c: Complex<R>) -> R {
    c.re.hyp(c.im)
}

/// The generalized-Fock element between two degenerate spinors of a group the frame does not fix
/// (more than two spinors, or a pair the spin axis does not resolve) above which the state is not
/// invariant under their rotation (Hartree). The rotation between the two is not followed (no
/// deterministic frame exists), so the force would omit `G_pq` times the rate at which the group
/// turns with the geometry (of order one per Bohr, an estimate, not measured): at the tolerance,
/// at most about 1e-5 Ha/Bohr (5e-4 eV/A). A Kramers pair is not subject to it.
const CLUSTER_TOLERANCE: f64 = 1e-5;

/// The largest off-diagonal element of the reference's Fock matrix in the model frame (inside its
/// occupied or virtual block, away from the occupied-virtual stationarity) that the canonical
/// response tolerates (Hartree).
const CANONICAL_TOLERANCE: f64 = 1e-7;

/// The model's tensors in the orthonormal Lowdin spinor frame, as the solve reads them.
pub(crate) struct Tensors<'a, R: MolecularReal> {
    pub(crate) n: usize,
    pub(crate) h: Matrix<R>,
    pub(crate) g: &'a [Complex<R>],
}

impl<R: MolecularReal> Tensors<'_, R> {
    fn at(&self, p: usize, q: usize, r: usize, s: usize) -> Complex<R> {
        self.g[((p * self.n + q) * self.n + r) * self.n + s]
    }

    /// The Hartree-Fock response `J[X] - K[X]` (Hermitian for a Hermitian `X`) of a density-operator
    /// matrix `X` (`D = sum X_rs |r><s|`): `sum_rs X_rs (g_psqr - g_psrq)`.
    fn response(&self, x: &Matrix<R>) -> Matrix<R> {
        let n = self.n;
        let mut out = Matrix::<R>::zeros(n, n);
        for r in 0..n {
            for s in 0..n {
                let value = x[(r, s)];
                if value == Complex::<R>::default() {
                    continue;
                }
                for p in 0..n {
                    for q in 0..n {
                        out[(p, q)] += value * (self.at(p, s, q, r) - self.at(p, s, r, q));
                    }
                }
            }
        }
        out
    }
}

/// The orbital Hessian of the spinor reference over the real and imaginary parts of the complex
/// occupied-virtual rotations `kappa_ai = x + i y` (the vector is `[x, y]`).
struct Spinor<'a, R: MolecularReal> {
    tensors: &'a Tensors<'a, R>,
    eps: &'a [R],
    pairs: &'a [(usize, usize)],
}

impl<R: MolecularReal> Spinor<'_, R> {
    fn product(&self, z: &DVector<R>) -> DVector<R> {
        let d = self.pairs.len();
        let mut x = Matrix::<R>::zeros(self.tensors.n, self.tensors.n);
        for (row, &(a, i)) in self.pairs.iter().enumerate() {
            let kappa = Complex::<R>::new(z[row], z[d + row]);
            x[(a, i)] = kappa;
            x[(i, a)] = kappa.conj();
        }
        let response = self.tensors.response(&x);
        let mut out = DVector::zeros(2 * d);
        for (row, &(a, i)) in self.pairs.iter().enumerate() {
            let value = response[(a, i)]
                + Complex::<R>::new(z[row], z[d + row]) * (self.eps[a] - self.eps[i]);
            out[row] = value.re;
            out[d + row] = value.im;
        }
        out
    }
}

impl<R: MolecularReal> cphf::Hessian<R> for Spinor<'_, R> {
    fn dimension(&self) -> usize {
        2 * self.pairs.len()
    }

    fn apply(&self, z: &DVector<R>) -> Result<DVector<R>> {
        Ok(self.product(z))
    }

    fn energy_gaps(&self) -> DVector<R> {
        let d = self.pairs.len();
        DVector::from_fn(2 * d, |row, _| {
            let (a, i) = self.pairs[row % d];
            self.eps[a] - self.eps[i]
        })
    }

    fn dense(&self) -> Result<DMatrix<R>> {
        let size = 2 * self.pairs.len();
        let mut h = DMatrix::<R>::zeros(size, size);
        for column in 0..size {
            let mut unit = DVector::zeros(size);
            unit[column] = R::constant(1.);
            h.set_column(column, &self.product(&unit));
        }
        // The Hessian of a real energy is symmetric in these real coordinates: a failure here is a
        // defect of the response, not of the reference.
        let asymmetry = (&h - h.transpose()).amax();
        if asymmetry > super::floor::<R>(1e-8) * (R::constant(1.) + h.amax()) {
            return Err(invalid(format!(
                "the spinor orbital Hessian is not symmetric (by {asymmetry:.2e})"
            )));
        }
        Ok(h)
    }
}

/// The sum of `term(k)` over `lo..hi` by halving, so that the rounding grows with the depth of
/// the recursion instead of the number of terms.
fn pairwise<R: MolecularReal>(lo: usize, hi: usize, term: &dyn Fn(usize) -> R) -> R {
    if hi - lo <= 16 {
        return (lo..hi).fold(R::ZERO, |sum, k| sum + term(k));
    }
    let middle = lo + (hi - lo) / 2;
    pairwise(lo, middle, term) + pairwise(middle, hi, term)
}

/// The rotation gradient the frame of the Kramers pairs adds to `g`, the antisymmetric part of
/// the generalized Fock matrix (`dE = -tr(U G)` for a rotation `U` of the spinors).
///
/// The model frame puts every pair of exactly degenerate spinors (a cluster of two inside one
/// occupation domain) in the deterministic frame of [`crate::kramers_frame`]: the
/// projection `O = V^+ (sigma . n) V` of the spin on a fixed axis is diagonal inside the pair,
/// `(o_p - o_q) kappa_pq + R_pq = 0` for the pair's own rotation `kappa`, with `R_pq = sum_r
/// (-U_pr O_rq + O_pr U_rq)` over the spinors outside the pair (the spin commutes with the overlap,
/// so no overlap term enters). The state's energy turns with `kappa` through `-sum kappa_pq G_qp`, so
/// the frame is a source linear in the rotations to the spinors outside the pair:
/// `G'_{pair,out} = (W O)`, `G'_{out,pair} = -(O W)` with `W_ab = G_ab / (o_a - o_b)` inside the
/// pair. The sum `G + G'` enters the occupied-virtual solve and the canonical rotations as `G`
/// did, and nothing else changes.
///
/// A pair the axis does not resolve (or one that is not in the deterministic frame), and every
/// cluster of more than two degenerate spinors, keep the refusal: a state whose generalized-Fock
/// element between two such spinors exceeds `CLUSTER_TOLERANCE` has no force.
pub(crate) fn pair_frame_source<R: MolecularReal>(
    orbitals: &Matrix<R>,
    eps: &[R],
    is_occupied: &dyn Fn(usize) -> bool,
    resolved: &[Vec<usize>],
    g: &mut Matrix<R>,
) -> Result<()> {
    let n = eps.len();
    let m = n / 2;
    let [nx, ny, nz] = crate::kramers_frame::spin_axis().map(R::constant);
    let flip = Complex::<R>::new(nx, -ny);
    let mut turned = Matrix::<R>::zeros(n, n);
    for a in 0..m {
        for p in 0..n {
            let (up, down) = (orbitals[(a, p)], orbitals[(m + a, p)]);
            turned[(a, p)] = up * nz + flip * down;
            turned[(m + a, p)] = flip.conj() * up - down * nz;
        }
    }
    let spin = orbitals.adjoint() * turned;
    let partners: Vec<Vec<usize>> = (0..n)
        .map(|p| {
            // A spinor of a supercell cluster the operators split is paired with its own pair
            // alone; the rotations between pairs are the operators' (`spinor_frame_response`).
            if let Some(pair) = resolved.iter().find(|pair| pair.contains(&p)) {
                return pair.iter().copied().filter(|&q| q != p).collect();
            }
            (0..n)
                .filter(|&q| {
                    q != p
                        && is_occupied(p) == is_occupied(q)
                        && (eps[p] - eps[q]).mag() < degeneracy_tolerance::<R>()
                })
                .collect()
        })
        .collect();
    let refuse = |p: usize, q: usize, element: R, why: &str| {
        mandacaru_math::Error::Unsupported(format!(
            "the analytic variational force of a spinor model is refused: the state is not invariant under \
             rotations between the degenerate spinors {p} and {q} (generalized-Fock element {element:.2e} Ha, \
             level {:.9}) and {why}; a state converged to the exact eigenstate of the model has none",
            eps[p]
        ))
    };
    let original = g.clone();
    for p in 0..n {
        let element = |q: usize| cabs(original[(p, q)]);
        match partners[p][..] {
            [] => {}
            [q] if partners[q] == [p] => {
                if q < p {
                    continue;
                }
                let split = R::constant(0.5) * (spin[(p, p)].re - spin[(q, q)].re);
                if split.mag() < R::constant(crate::kramers_frame::PAIR_RESOLUTION)
                    || cabs(spin[(p, q)]) > R::constant(1e-6)
                {
                    if element(q) > super::floor::<R>(CLUSTER_TOLERANCE) {
                        return Err(refuse(
                            p,
                            q,
                            element(q),
                            "the spin projection on the frame axis does not put the pair into the deterministic frame",
                        ));
                    }
                    continue;
                }
                let levels = [spin[(p, p)].re, spin[(q, q)].re];
                let pair = [p, q];
                let weight = |a: usize, b: usize| {
                    if a == b {
                        Complex::<R>::default()
                    } else {
                        original[(pair[a], pair[b])] / (levels[a] - levels[b])
                    }
                };
                for r in (0..n).filter(|&r| r != p && r != q) {
                    for x in 0..2 {
                        for s in 0..2 {
                            g[(pair[x], r)] += weight(x, s) * spin[(pair[s], r)];
                            g[(r, pair[x])] -= spin[(r, pair[s])] * weight(s, x);
                        }
                    }
                }
            }
            ref cluster => {
                for &q in cluster.iter().filter(|&&q| q > p) {
                    if element(q) > super::floor::<R>(CLUSTER_TOLERANCE) {
                        return Err(refuse(
                            p,
                            q,
                            element(q),
                            "no deterministic spinor frame fixes the eigensolver's choice inside a cluster of more than two",
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// The densities of the state "frozen determinant times active state" over the whole spinor space
/// (`n` spinors): the active densities at the active slots, the core spinors filled, and the core
/// mean field as the two-body densities `Gamma_{ipiq} = Gamma_{piqi} = gamma_pq` and
/// `Gamma_{ipqi} = Gamma_{piiq} = -gamma_pq` (`i` a core spinor, `p`, `q` active), so that
/// `sum gamma h + 1/2 sum Gamma g` over the whole model is the energy of the active model.
pub(crate) fn embed_active_state<R: MolecularReal>(
    model: &Model<R>,
    n: usize,
    one: &[Complex<R>],
    two: &[Complex<R>],
) -> Result<(Vec<Complex<R>>, Vec<Complex<R>>)> {
    let (active, core) = (&model.orbital_indices, &model.frozen_indices);
    let size = active.len();
    if active.iter().chain(core).any(|&i| i >= n) {
        return Err(invalid(
            "the model's spinors reach past the reference frame",
        ));
    }
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    let mut full_one = vec![Complex::<R>::default(); n * n];
    let mut full_two = vec![Complex::<R>::default(); n.pow(4)];
    for (j, &p) in active.iter().enumerate() {
        for (k, &q) in active.iter().enumerate() {
            full_one[p * n + q] = one[j * size + k];
            for (l, &r) in active.iter().enumerate() {
                for (c, &s) in active.iter().enumerate() {
                    full_two[at(p, q, r, s)] = two[((j * size + k) * size + l) * size + c];
                }
            }
        }
    }
    let unit = Complex::<R>::new(R::constant(1.), R::constant(0.));
    for &i in core {
        full_one[i * n + i] = unit;
        for &j in core.iter().filter(|&&j| j != i) {
            full_two[at(i, j, i, j)] += unit;
            full_two[at(i, j, j, i)] -= unit;
        }
        for (j, &p) in active.iter().enumerate() {
            for (k, &q) in active.iter().enumerate() {
                let gamma = one[j * size + k];
                full_two[at(i, p, i, q)] += gamma;
                full_two[at(p, i, q, i)] += gamma;
                full_two[at(i, p, q, i)] -= gamma;
                full_two[at(p, i, i, q)] -= gamma;
            }
        }
    }
    Ok((full_one, full_two))
}

/// The relaxed densities of a variational state on a spinor Hartree-Fock reference: `one` and
/// `two` are the state's Hermitian `gamma` and `Gamma` over the model's spinors (`N^2` and `N^4`
/// amplitudes, row-major) over the model's active spinors. The model is the whole spinor space of
/// the reference or an active space with a frozen core of Kramers pairs (no rotation, a dense
/// two-body tensor).
pub fn relaxed_spinor_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    one: &[Complex<R>],
    two: &[Complex<R>],
) -> Result<VariationalDensities<R>> {
    relaxed_spinor_densities_with_bloch_truncation(integrals, reference, model, one, two, None)
}

/// [`relaxed_spinor_densities`] with an optional precomputed double-factorized spinor truncation
/// response over Bloch orbitals `(truncation, u_full, u_act)` where
/// `u_full = C_ref^+ C_bloch` and `u_act = u_full[:, active]`.
pub fn relaxed_spinor_densities_with_bloch_truncation<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    one: &[Complex<R>],
    two: &[Complex<R>],
    bloch_truncation: Option<(
        super::super::cholesky_force::SpinorTruncation<R>,
        Matrix<R>,
        Matrix<R>,
    )>,
) -> Result<VariationalDensities<R>> {
    reference.require_determinant("the analytic variational force")?;
    if reference.method != mandacaru_models::spin::SpinRep::Spinor {
        return Err(mandacaru_math::Error::Unsupported(
            "the analytic variational force of a spinor model needs a spinor reference".into(),
        ));
    }
    if let Some(name) = reference.functional.as_deref() {
        if integrals.paw_setup.is_none()
            || integrals.kind() == crate::periodic::paw::HamiltonianKind::PawSupercell
        {
            return Err(mandacaru_math::Error::Unsupported(
                "the analytic variational force of a spinor Kohn-Sham reference needs a molecular \
                 PAW-LCAO basis"
                    .into(),
            ));
        }
        integrals
            .require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::Excitation)?;
        let definition = mandacaru_models::functional(name)?;
        use mandacaru_models::Semilocal as Kind;
        match definition.semilocal {
            Kind::Lda | Kind::Pbe | Kind::RegPbe | Kind::R2scan | Kind::Hse06 => {}
            _ => {
                return Err(mandacaru_math::Error::Unsupported(
                    "the analytic variational force of a spinor Kohn-Sham reference is \
                     implemented for xc='lda', xc='pbe', xc='reg-pbe', xc='pbe+rvv10', \
                     xc='r2scan', xc='r2scan+rvv10', xc='hse06', and xc='hse06+rvv10'"
                        .into(),
                ));
            }
        }
    } else {
        integrals.require_hartree_fock_core()?;
    }
    let m = integrals.m();
    let n = 2 * m;
    if !reference.converged || !model.spinor || reference.model_orbitals.shape() != (n, n) {
        return Err(invalid(
            "the analytic variational force needs a converged spinor reference and its spinor model",
        ));
    }
    if model.factorized.is_some() || model.orbital_rotation.is_some() {
        return Err(mandacaru_math::Error::Unsupported(
            "the analytic variational force of a spinor model needs its spinors' own frame: a \
             spin-free factorization or an orbital rotation has no spinor derivative"
                .into(),
        ));
    }
    model.require_reference_spinors("the analytic variational force of a spinor model")?;
    // An untruncated double factorization (only roundoff pairs dropped) is the dense Hamiltonian:
    // its state takes the dense route on the reference's own model. A truncated one adds the
    // Frechet derivative of its kept vs dropped leaf pairs (`spinor_truncation_response`).
    let factorized = model.spinor_factorized.as_deref();
    let active = model.orbital_indices.len();
    if one.len() != active * active || two.len() != active.pow(4) {
        return Err(invalid(
            "the spinor densities must be N^2 and N^4 over the model's spinors",
        ));
    }
    let ctx = &integrals.context;
    let (truncation, bloch_maps) =
        match (bloch_truncation, factorized.filter(|f| f.truncation > 0.)) {
            (Some((response, u_full, u_act)), _) => (Some(response), Some((u_full, u_act))),
            (None, Some(df)) if two.iter().any(|v| *v != Complex::<R>::default()) => {
                let eri = R::whole_eri(integrals)?;
                (
                    Some(
                        super::super::cholesky_force::spinor_truncation_response_with(
                            ctx,
                            &eri,
                            integrals.paw_supercell.as_ref().map(|s| s.columns.as_ref()),
                            df,
                            &reference.model_orbitals,
                            &model.orbital_indices,
                            two,
                            integrals.fitted(),
                        )?,
                    ),
                    None,
                )
            }
            _ => (None, None),
        };
    let active_indices = model.orbital_indices.clone();
    // An active space with a frozen core: the state is the product of the frozen determinant and
    // the active state, embedded in the whole spinor space, whose tensors the response uses.
    // A factorized model holds no dense tensor, so its state is always embedded in the reference's
    // dense model.
    let whole = factorized.is_none()
        && model.frozen_indices.is_empty()
        && model.orbital_indices.iter().copied().eq(0..n);
    // The densities with the relaxation added (16 bytes per amplitude), the pair matrices of the
    // spinors and their contraction with the density (a quarter of `N^4` amplitudes each), and
    // the embedded densities of an active space.
    let _memory = ctx.reserve(mandacaru_math::product(&[
        n,
        n,
        n,
        n,
        16 + 2 * 4 * 16 + if whole { 0 } else { 16 },
    ])?)?;
    let full_model;
    let embedded;
    let (model, one, two): (&Model<R>, &[Complex<R>], &[Complex<R>]) = if whole {
        (model, one, two)
    } else {
        full_model = reference.model(integrals)?;
        embedded = embed_active_state(model, n, one, two)?;
        (&full_model, &embedded.0, &embedded.1)
    };
    let electrons = reference.particles[0] + reference.particles[1];
    // The model slot `j` holds the reference spinor `2j` (j < m) or `2(j - m) + 1`.
    let source = |j: usize| if j < m { 2 * j } else { 2 * (j - m) + 1 };
    let occupied: Vec<usize> = (0..n).filter(|&j| source(j) < electrons).collect();
    let is_occupied = |j: usize| source(j) < electrons;
    let eps: Vec<R> = (0..n).map(|j| reference.energies[0][source(j)]).collect();
    let g = model.dense_two(&integrals.context, "the analytic spinor variational force")?;
    let tensors = Tensors {
        n,
        h: Matrix::from_row_slice(n, n, model.one.as_slice()),
        g: &g,
    };
    // The reference's Fock matrix in the model frame: stationary and canonical.
    let v_ref = &reference.model_orbitals;
    let ks_op = if let Some(name) = reference.functional.as_deref() {
        let op = crate::excitations::spinor::Spinor::new(integrals, reference)?;
        let definition = mandacaru_models::functional(name)?;
        if definition.semilocal.gradient() && !definition.semilocal.smooth_polarization() {
            let occ_cols = Matrix::from_columns(
                &occupied
                    .iter()
                    .map(|&i| v_ref.column(i))
                    .collect::<Vec<_>>(),
            );
            if crate::excitations::spinor::gradient::fully_polarized(&occ_cols, m) {
                return Err(mandacaru_math::Error::Unsupported(
                    "the analytic variational force of a fully polarized spinor reference (no \
                     minority spin) with a gradient functional is not implemented: PBE's \
                     phi(zeta) is not differentiable at full polarization; use xc='lda', or xc='reg-pbe', the functional with its spin scaling smoothed at |zeta| = 1"
                        .into(),
                ));
            }
        }
        let mut d0 = Matrix::<R>::zeros(n, n);
        for &i in &occupied {
            let col = v_ref.column(i);
            d0 += col * col.adjoint();
        }
        let spin_orbit = super::super::spinor_dft::spin_orbit_term(integrals)?;
        let shared = super::super::spinor_dft::Shared::new(integrals, name)?;
        let (evaluation, _, _) = super::super::spinor_dft::spinor_parts(
            integrals,
            &d0,
            name,
            spin_orbit.as_ref(),
            &shared,
        )?;
        Some((op, d0, evaluation.fock))
    } else {
        None
    };
    let mask: Vec<bool> = (0..n).map(&is_occupied).collect();
    // The clusters of more than two spinors of a PAW-LCAO supercell whose frame the operators of
    // the supercell fix: their rotations between pairs are eliminated after the pairs' own.
    let clusters = reference.supercell_spinor_clusters(integrals)?;
    let solved = orbital_response(Response {
        tensors: &tensors,
        eps: &eps,
        mask: &mask,
        orbitals: v_ref,
        densities: (one, two),
        constant: model.constant,
        truncation: truncation.as_ref(),
        bloch_maps: bloch_maps.as_ref(),
        active_indices: &active_indices,
        kohn_sham: ks_op.as_ref().zip(reference.functional.as_deref()),
        clusters: clusters.as_ref().map(|found| (integrals, found)),
    })?;
    ao_densities(integrals, reference, truncation, solved)
}

/// What [`orbital_response`] reads: the model tensors over the whole spinor space, the orbital
/// energies and occupations in the model order, the spinors in an orthonormal frame, the state's
/// densities and, on a Kohn-Sham reference, its operator `(response, density, Fock matrix)` with
/// the functional's name.
pub(crate) struct Response<'a, R: MolecularReal> {
    pub(crate) tensors: &'a Tensors<'a, R>,
    pub(crate) eps: &'a [R],
    pub(crate) mask: &'a [bool],
    pub(crate) orbitals: &'a Matrix<R>,
    pub(crate) densities: (&'a [Complex<R>], &'a [Complex<R>]),
    pub(crate) constant: R,
    pub(crate) truncation: Option<&'a super::super::cholesky_force::SpinorTruncation<R>>,
    pub(crate) bloch_maps: Option<&'a (Matrix<R>, Matrix<R>)>,
    pub(crate) active_indices: &'a [usize],
    pub(crate) kohn_sham: Option<(&'a KohnSham<'a, R>, &'a str)>,
    /// The degenerate clusters of a PAW-LCAO supercell whose frame its operators fix.
    pub(crate) clusters: Option<(&'a MolecularIntegrals<R>, &'a SpinorClusters<R>)>,
}

pub(crate) type KohnSham<'a, R> = (
    crate::excitations::spinor::Spinor<'a, R>,
    Matrix<R>,
    Matrix<R>,
);

/// The relaxed densities over the spinors of the model frame.
pub(crate) struct Solved<R: MolecularReal> {
    pub(crate) energy: R,
    pub(crate) stationarity: R,
    pub(crate) cphf_residual: R,
    pub(crate) response_size: R,
    pub(crate) weighted: Matrix<R>,
    pub(crate) one_total: Matrix<R>,
    pub(crate) two_total: Vec<Complex<R>>,
    pub(crate) kohn_sham_gradient: Option<Vec<R>>,
    pub(crate) cluster_frame: Option<SpinorResponse<R>>,
}

/// The orbital response of a variational state: the generalized Fock matrix of its densities, the
/// canonical and occupied-virtual rotations of the reference (one coupled-perturbed solve), the
/// energy-weighted operator and the effective densities.
pub(crate) fn orbital_response<R: MolecularReal>(input: Response<'_, R>) -> Result<Solved<R>> {
    let Response {
        tensors,
        eps,
        mask,
        orbitals: v_ref,
        densities: (one, two),
        constant,
        truncation,
        bloch_maps,
        active_indices,
        kohn_sham,
        clusters,
    } = input;
    let ks_op = kohn_sham.map(|(op, _)| op);
    let functional = kohn_sham.map(|(_, name)| name);
    let n = tensors.n;
    let is_occupied = |j: usize| mask[j];
    let occupied: Vec<usize> = (0..n).filter(|&j| mask[j]).collect();
    let virtuals: Vec<usize> = (0..n).filter(|&j| !mask[j]).collect();
    let fock = match &ks_op {
        Some((_, _, fock_ortho)) => v_ref.adjoint() * fock_ortho * v_ref,
        None => {
            let mut fock = tensors.h.clone();
            for &i in &occupied {
                for p in 0..n {
                    for q in 0..n {
                        fock[(p, q)] += tensors.at(p, i, q, i) - tensors.at(p, i, i, q);
                    }
                }
            }
            fock
        }
    };
    let mut stationarity = R::ZERO;
    let mut canonical = R::ZERO;
    for p in 0..n {
        canonical = canonical.larger((fock[(p, p)].re - eps[p]).mag());
        for q in 0..n {
            if p == q {
                continue;
            }
            if is_occupied(p) != is_occupied(q) {
                stationarity = stationarity.larger(cabs(fock[(p, q)]));
            } else {
                canonical = canonical.larger(cabs(fock[(p, q)]));
            }
        }
    }
    if stationarity > super::floor::<R>(1e-6) {
        return Err(invalid(format!(
            "the reference is not stationary: its occupied-virtual Fock elements reach {stationarity:.2e}, above the \
             1e-6 the CPHF response assumes"
        )));
    }
    // In float32 the Fock matrix rebuilt here misses the SCF's orbital energies by the rounding of
    // core-sized elements (3.8e-4 Ha measured for HF, SZ), ten times the general floor.
    if canonical
        > super::floor::<R>(CANONICAL_TOLERANCE).larger(R::constant(100.) * R::SCF_RESIDUAL_FLOOR)
    {
        return Err(invalid(format!(
            "the spinor model frame is not the canonical one of the reference (Fock diagonal off by {canonical:.2e})"
        )));
    }
    let gamma = Matrix::from_row_slice(n, n, one);
    let sym_error = (&gamma - gamma.adjoint()).norm();
    if sym_error > super::floor::<R>(1e-8) * (R::constant(1.) + gamma.norm()) {
        return Err(invalid(
            "the one-body density of the state is not Hermitian",
        ));
    }
    // Generalized Fock F_rp = sum_q h_rq gamma_pq + sum_qsu g_rqsu Gamma_pqsu and the energy.
    let n3 = n * n * n;
    let mut general = &tensors.h * gamma.transpose();
    for r in 0..n {
        let g_row = &tensors.g[r * n3..(r + 1) * n3];
        for p in 0..n {
            let d_row = &two[p * n3..(p + 1) * n3];
            general[(r, p)] += g_row
                .iter()
                .zip(d_row)
                .map(|(g, d)| g * d)
                .sum::<Complex<R>>();
        }
    }
    // In float32 a running sum over the n^4 terms that starts at the core-sized energy rounds
    // every term to the spacing there: the terms are summed pairwise and the constant added last.
    let mut energy = if std::mem::size_of::<R>() == 4 {
        let one_body = pairwise(0, n * n, &|k| {
            (tensors.h[(k / n, k % n)] * gamma[(k / n, k % n)]).re
        });
        let two_body = pairwise(0, n3 * n, &|k| (tensors.g[k] * two[k]).re);
        constant + (one_body + R::constant(0.5) * two_body)
    } else {
        let mut energy = constant;
        for p in 0..n {
            for q in 0..n {
                energy += (tensors.h[(p, q)] * gamma[(p, q)]).re;
            }
        }
        for (g, d) in tensors.g.iter().zip(two) {
            energy += R::constant(0.5) * (g * d).re;
        }
        energy
    };
    if let Some(response) = truncation {
        if let Some((u_full, u_act)) = bloch_maps {
            general += (u_full * &response.fock) * u_act.adjoint();
        } else {
            for (a, &p) in active_indices.iter().enumerate() {
                for r in 0..n {
                    general[(r, p)] += response.fock[(r, a)];
                }
            }
        }
        energy += response.energy;
    }
    let mut g_antisymmetric = &general - general.adjoint();
    let resolved: Vec<Vec<usize>> = clusters
        .iter()
        .flat_map(|(_, c)| c.clusters.iter().flatten().cloned())
        .collect();
    let original = g_antisymmetric.clone();
    pair_frame_source(v_ref, eps, &is_occupied, &resolved, &mut g_antisymmetric)?;
    let cluster_frame = match clusters {
        Some((integrals, found)) => Some(crate::frame::spinor_frame_response(
            integrals,
            v_ref,
            found,
            &original,
            &mut g_antisymmetric,
        )?),
        None => None,
    };
    // The canonical occupied-occupied and virtual-virtual rotations (Z2), the complex
    // occupied-virtual solve (Z), and the density-operator matrix `Z_all = 2 Z + Z2`.
    let mut z2 = Matrix::<R>::zeros(n, n);
    for p in 0..n {
        for q in 0..n {
            if p != q
                && is_occupied(p) == is_occupied(q)
                && (eps[p] - eps[q]).mag() >= degeneracy_tolerance::<R>()
            {
                z2[(p, q)] = g_antisymmetric[(p, q)] / (eps[q] - eps[p]);
            }
        }
    }
    let response_op = |x: &Matrix<R>| -> Result<Matrix<R>> {
        match &ks_op {
            Some((op, _, _)) => {
                let x_ortho = v_ref * x * v_ref.adjoint();
                let (f1_ortho, _) = op.first_order_fock(&x_ortho)?;
                Ok(v_ref.adjoint() * f1_ortho * v_ref)
            }
            None => Ok(tensors.response(x)),
        }
    };
    let xi2 = response_op(&z2)?;
    let pairs: Vec<(usize, usize)> = virtuals
        .iter()
        .flat_map(|&a| occupied.iter().map(move |&i| (a, i)))
        .collect();
    let d = pairs.len();
    if pairs
        .iter()
        .any(|&(a, i)| eps[a] - eps[i] <= R::constant(1e-6))
    {
        return Err(invalid(
            "an occupied spinor lies at or above a virtual one: the orbital response is singular",
        ));
    }
    let mut relaxation = z2;
    let cphf_residual = if d == 0 {
        R::constant(0.)
    } else if let Some((op, _, _)) = &ks_op {
        let o_len = occupied.len();
        let v_len = virtuals.len();
        let map = op.orbitals().adjoint() * v_ref;
        let map_o = Matrix::from_fn(o_len, o_len, |k, idx| map[(k, occupied[idx])]);
        let map_v = Matrix::from_fn(v_len, v_len, |b, idx| map[(o_len + b, virtuals[idx])]);
        let rhs_c = Matrix::from_fn(v_len, o_len, |a_idx, i_idx| {
            let (a, i) = (virtuals[a_idx], occupied[i_idx]);
            -g_antisymmetric[(a, i)] - xi2[(a, i)]
        });
        let rhs_op = &map_v * rhs_c * map_o.adjoint();
        let mut rhs_ia = DVector::zeros(2 * d);
        for i in 0..o_len {
            for a in 0..v_len {
                let value = rhs_op[(a, i)];
                rhs_ia[i * v_len + a] = value.re;
                rhs_ia[d + i * v_len + a] = value.im;
            }
        }
        let (z_ia, residual) = cphf::solve(op, &rhs_ia, cphf::MATRIX_FREE_ABOVE)?;
        let z_op = Matrix::from_fn(v_len, o_len, |a, i| {
            Complex::<R>::new(z_ia[i * v_len + a], z_ia[d + i * v_len + a])
        });
        let z_c = map_v.adjoint() * z_op * map_o;
        for (a_idx, &a) in virtuals.iter().enumerate() {
            for (i_idx, &i) in occupied.iter().enumerate() {
                let value = z_c[(a_idx, i_idx)];
                relaxation[(a, i)] = value;
                relaxation[(i, a)] = value.conj();
            }
        }
        residual
    } else {
        let rhs = DVector::from_fn(2 * d, |row, _| {
            let (a, i) = pairs[row % d];
            // g_ai - (Xi2)_ai, g_ai = conj(F_ia) - F_ai = -G_ai (plus the pair-frame source).
            let value = -g_antisymmetric[(a, i)] - xi2[(a, i)];
            if row < d {
                value.re
            } else {
                value.im
            }
        });
        let hessian = Spinor {
            tensors,
            eps,
            pairs: &pairs,
        };
        let (z, residual) = cphf::solve(&hessian, &rhs, cphf::MATRIX_FREE_ABOVE)?;
        for (row, &(a, i)) in pairs.iter().enumerate() {
            let value = Complex::<R>::new(z[row], z[d + row]);
            relaxation[(a, i)] = value;
            relaxation[(i, a)] = value.conj();
        }
        residual
    };
    let response_size = relaxation.iter().fold(R::ZERO, |w, v| w.larger(cabs(*v)));
    let xi = response_op(&relaxation)?;
    // The energy-weighted operator: (F + F^+)/2 + (eps_p + eps_q) Z_pq / 2 + (P_O Xi + Xi P_O)/2.
    let mut weighted =
        (&general + general.adjoint()) * Complex::<R>::new(R::constant(0.5), R::constant(0.));
    for p in 0..n {
        for q in 0..n {
            weighted[(p, q)] += relaxation[(p, q)] * (R::constant(0.5) * (eps[p] + eps[q]));
            let mut occupied_part = Complex::<R>::default();
            if is_occupied(p) {
                occupied_part += xi[(p, q)];
            }
            if is_occupied(q) {
                occupied_part += xi[(p, q)];
            }
            weighted[(p, q)] += occupied_part * R::constant(0.5);
        }
    }
    // The effective densities: for HF, gamma + Z^T and Gamma plus tr[F^x Z_all]; for KS, gamma and
    // Gamma alone, with `relaxation` contracted against `F_KS^(x)` in `kohn_sham_gradient`.
    let mut one_total = gamma.clone();
    let mut two_total = two.to_vec();
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    let kohn_sham_gradient = match &ks_op {
        Some((op, d0_ortho, _)) => {
            let name = functional
                .ok_or_else(|| invalid("a spinor Kohn-Sham gradient needs a functional"))?;
            let relaxation_ortho = v_ref * &relaxation * v_ref.adjoint();
            Some(crate::excitations::spinor::gradient::ks_orbital_gradient(
                op,
                name,
                d0_ortho,
                &relaxation_ortho,
            )?)
        }
        None => {
            one_total += relaxation.transpose();
            for &i in &occupied {
                for p in 0..n {
                    for q in 0..n {
                        let value = relaxation[(q, p)];
                        if value == Complex::<R>::default() {
                            continue;
                        }
                        two_total[at(p, i, q, i)] += value;
                        two_total[at(i, p, i, q)] += value;
                        two_total[at(p, i, i, q)] -= value;
                        two_total[at(i, p, q, i)] -= value;
                    }
                }
            }
            None
        }
    };
    one_total =
        (&one_total + one_total.adjoint()) * Complex::<R>::new(R::constant(0.5), R::constant(0.));
    Ok(Solved {
        energy,
        stationarity,
        cphf_residual,
        response_size,
        weighted,
        one_total,
        two_total,
        kohn_sham_gradient,
        cluster_frame,
    })
}

/// The Coulomb forms of the two-body density `two_total` (`n^4`, over the spinors whose
/// coefficients on `m` real functions per spin are the columns of the spin-blocked `v`, `2m x n`):
/// the forms of the spin-traced pair densities of those functions. `extra` (`m^4`, `G_{ab,cd}` at
/// `((a m + c) m + b) m + d`) is added to the pair density of the functions before its forms.
pub(crate) fn pair_density_forms<R: MolecularReal>(
    v: &Matrix<R>,
    two_total: Vec<Complex<R>>,
    extra: Option<&[R]>,
) -> Result<Vec<super::forms::Form<R>>> {
    let (m, n) = (v.nrows() / 2, v.ncols());
    let at = |p: usize, q: usize, r: usize, s: usize| ((p * n + q) * n + r) * n + s;
    // The two-body density of the pair densities of the frame functions: Q^{pr}_{ab} = sum_sigma
    // conj(V_{a sigma, p}) V_{b sigma, r}, G_{abcd} = sum Gamma_pqrs Q^{pr}_{ab} Q^{qs}_{cd}.
    let mut q_pairs = Matrix::<R>::zeros(n * n, m * m);
    for p in 0..n {
        for r in 0..n {
            for x in 0..m {
                for y in 0..m {
                    q_pairs[(p * n + r, x * m + y)] =
                        v[(x, p)].conj() * v[(y, r)] + v[(m + x, p)].conj() * v[(m + y, r)];
                }
            }
        }
    }
    let q_transposed = q_pairs.transpose();
    let mut t = Matrix::<R>::zeros(n * n, m * m);
    let mut gathered = DVector::<Complex<R>>::zeros(n * n);
    for p in 0..n {
        for r in 0..n {
            for q in 0..n {
                for s in 0..n {
                    gathered[q * n + s] = two_total[at(p, q, r, s)];
                }
            }
            let row = &q_transposed * &gathered;
            for (c, value) in row.iter().enumerate() {
                t[(p * n + r, c)] = *value;
            }
        }
    }
    let pair_density = &q_transposed * &t;
    drop((t, q_pairs, q_transposed, two_total));
    // The model-block layout: `two[((a*m + c)*m + b)*m + d] = G_{ab,cd}` (pairs `(a, b)`, `(c, d)`).
    let mut real_two = vec![R::ZERO; m.pow(4)];
    for a_ in 0..m {
        for b_ in 0..m {
            for c_ in 0..m {
                for d_ in 0..m {
                    real_two[((a_ * m + c_) * m + b_) * m + d_] =
                        pair_density[(a_ * m + b_, c_ * m + d_)].re;
                }
            }
        }
    }
    for (value, add) in real_two.iter_mut().zip(extra.unwrap_or(&[])) {
        *value += *add;
    }
    // The forms are written over the functions whose coefficients `v` holds.
    let mut set = FormSet::<R>::new();
    model_forms(&mut set, &real_two, m, &DMatrix::identity(m, m))?;
    set.finish()
}

/// The relaxed densities of [`orbital_response`] carried to the raw atomic orbitals of a molecule.
fn ao_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    truncation: Option<super::super::cholesky_force::SpinorTruncation<R>>,
    solved: Solved<R>,
) -> Result<VariationalDensities<R>> {
    let Solved {
        energy,
        stationarity,
        cphf_residual,
        response_size,
        weighted,
        one_total,
        two_total,
        kohn_sham_gradient,
        cluster_frame,
    } = solved;
    let m = integrals.m();
    let n = 2 * m;
    // The raw-AO coefficients of the spinors (spin-blocked rows) and the matrices of the charge channel.
    let v = &reference.model_orbitals;
    let lowdin = integrals
        .lowdin
        .map(|x| Complex::<R>::new(x, R::constant(0.)));
    let mut a = Matrix::<R>::zeros(n, n);
    a.view_mut((0, 0), (m, n))
        .copy_from(&(&lowdin * v.rows(0, m)));
    a.view_mut((m, 0), (m, n))
        .copy_from(&(&lowdin * v.rows(m, m)));
    let to_ao = |operator: &Matrix<R>| &a * operator * a.adjoint();
    let charge = |x: &Matrix<R>| -> DMatrix<R> {
        let block = DMatrix::from_fn(m, m, |p, q| x[(p, q)].re + x[(m + p, m + q)].re);
        (&block + block.transpose()) * R::constant(0.5)
    };
    let one_ao = to_ao(&one_total.transpose());
    let weighted_ao = to_ao(&weighted);
    let two = pair_density_forms(v, two_total, None)?;
    let mut weighted = charge(&weighted_ao);
    let cluster_frame = cluster_frame.map(|response| {
        weighted -= &response.overlap;
        crate::frame::ClusterFrame::Supercell(response.explicit)
    });
    let densities = FixedDensities {
        one: charge(&one_ao),
        weighted,
        frame: integrals.lowdin.clone(),
        two,
        cluster_frame,
    };
    let spin_orbit = super::super::spinor_dft::spin_orbit_term(integrals)?.map(|_| one_ao);
    Ok(VariationalDensities {
        densities,
        energy,
        stationarity,
        cphf_residual,
        factorized: truncation.map(|t| t.into_action(integrals.lowdin.clone())),
        spin_orbit,
        orbital_response: Some(response_size),
        boys_gradient: None,
        kohn_sham_gradient,
    })
}
