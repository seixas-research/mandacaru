//! The analytic nuclear gradient of a variational state (MG-ZA): the state's density matrices,
//! with the Lagrangian (Z-vector) correction of its residual parameter gradient folded in, are
//! relaxed for the response of the orbitals the Hamiltonian was built in (canonical
//! Hartree-Fock, MP2 natural orbitals, frozen orbitals; `molecular::variational_gradient`) and
//! contracted once with the derivative integrals of the PAW-LCAO model. No displaced SCF and no
//! finite difference: the route it replaced is a test oracle (`tests/variational_forces_support`).
use crate::{
    lagrangian, lagrangian::Ansatz, lagrangian::Residual, lagrangian::SubspaceResidual,
    lagrangian::Verdict, properties, QuantumProblem,
};
use mandacaru_math::{assignment, product, rigid, Buffer, Result, C64};
use mandacaru_molecular::{
    cholesky_force::PreparedPairAction, invalid, paw_forces::PreparedFixedDensity,
    transform::Model, variational_gradient, MeanField, MolecularIntegrals,
};
use nalgebra::DMatrix;
type Matrix = DMatrix<C64>;

/// What the response knows about the parameter stationarity of the state it differentiated.
pub enum Stationarity {
    /// No ansatz was given: the state is taken as the exact optimum (an eigenvector, say), and
    /// the gradient is the Hellmann-Feynman one with the state's RDMs held fixed.
    Assumed,
    /// The parameter gradient `|g|` is under the floor; no correction was applied.
    Stationary { gradient_norm: f64 },
    /// `gradient` is the geometry derivative of `E - z . g`, with `H z = g` held fixed.
    Lagrangian {
        gradient_norm: f64,
        z_norm: f64,
        solve: lagrangian::Solve,
    },
}
pub struct Gradient {
    /// The derivative of the optimized surface, the Lagrangian correction included.
    pub gradient: Buffer<f64>,
    pub stationarity: Stationarity,
    pub energy: f64,
    /// The directions the gradient is given in: `3 N` Cartesian ones, or the internal ones.
    pub directions: usize,
    pub scheme: &'static str,
    /// The largest occupied-virtual Fock element of the reference (its own stationarity) and the
    /// residual of the CPHF solve.
    pub reference_stationarity: f64,
    pub cphf_residual: f64,
    /// The Coulomb forms of the relaxed two-body density.
    pub forms: usize,
    /// The force-grade polish the force was taken after (`None`: the state was used as given, see
    /// `polish_skipped`). Then `energy` is the polished state's (a subspace root: the polished
    /// root's), and `Polish::energy_change` its difference from the state that was given.
    pub polish: Option<lagrangian::Polish>,
    /// Why the polish left the state as it was (`None`: it ran, or no ansatz was given).
    pub polish_skipped: Option<lagrangian::Skip>,
}
#[derive(Default)]
pub struct Options<'a> {
    /// The optimized ansatz of the state; `None` takes the state as exactly stationary.
    pub ansatz: Option<Ansatz<'a>>,
    pub lagrangian: lagrangian::Options,
    /// Project onto the internal (non-rigid) molecular directions.
    pub internal: bool,
}
pub fn orbitals(reference: &MeanField, model: &Model) -> Result<Matrix> {
    let source = &reference.model_orbitals;
    let rotated = if let Some(rotation) = &model.orbital_rotation {
        source * &rotation.matrix
    } else {
        source.clone()
    };
    if model.spinor {
        return Err(mandacaru_math::Error::Unsupported(
            "an ansatz handover to another geometry (transfer=True) is not available on a spinor \
             model: the handover follows the signs of real orbitals, and a complex spinor changes \
             by a phase that the operator renaming does not carry (the spinor force itself has no \
             such need)"
                .into(),
        ));
    }
    if model.orbital_indices.iter().any(|i| *i >= rotated.ncols()) {
        return Err(invalid(
            "spatial geometry response requires collinear molecular orbitals",
        ));
    }
    Ok(Matrix::from_fn(rotated.nrows(), model.m, |r, c| {
        rotated[(r, model.orbital_indices[c])]
    }))
}
/// Match the same occupied/singly-occupied/virtual orbital domains and phases.
/// This removes eigenvector gauge changes, while retaining continuous SCF and
/// selector rotation response in the displaced Hamiltonian.
pub fn match_orbitals(
    context: &mandacaru_math::Context,
    old: &Matrix,
    new: &Matrix,
    particles: [usize; 2],
    threshold: f64,
) -> Result<(Vec<usize>, Vec<C64>)> {
    if old.shape() != new.shape() || !threshold.is_finite() || !(0. ..=1.).contains(&threshold) {
        return Err(invalid(
            "orbital matching needs equally sized orbital frames and an overlap threshold in [0,1]",
        ));
    }
    let n = old.ncols();
    if particles.iter().any(|p| *p > n) {
        return Err(invalid("orbital occupations exceed their frame"));
    }
    let _memory = context.reserve(product(&[n, n, 32])?)?;
    let overlap = old.adjoint() * new;
    let domain = |i| {
        if i < particles[0].min(particles[1]) {
            0
        } else if i < particles[0].max(particles[1]) {
            1
        } else {
            2
        }
    };
    let cost = DMatrix::from_fn(n, n, |i, j| {
        if domain(i) == domain(j) {
            -overlap[(i, j)].norm_sqr()
        } else {
            1e6
        }
    });
    let assignment = assignment::minimum(context, &cost)?;
    let mut phases = Vec::with_capacity(n);
    for (i, &j) in assignment.iter().enumerate() {
        let value = overlap[(i, j)];
        if domain(i) != domain(j) || value.norm() < threshold || value.norm() == 0. {
            return Err(invalid("a geometry displacement cannot follow an orbital through its occupation domain; reduce the step or resolve the crossing"));
        }
        phases.push(value.conj() / value.norm());
    }
    Ok((assignment, phases))
}

fn real(values: &[C64], what: &str) -> Result<Vec<f64>> {
    let scale = values.iter().fold(1f64, |a, v| a.max(v.norm()));
    if values.iter().any(|v| v.im.abs() > 1e-10 * scale) {
        return Err(invalid(format!(
            "the analytic variational force needs real {what}"
        )));
    }
    Ok(values.iter().map(|v| v.re).collect())
}

/// The Hamiltonians with an analytic variational force, by [`MolecularIntegrals::kind`]: a PAW-LCAO
/// molecule and a PAW-LCAO supercell (with or without spin-orbit coupling); the all-electron bases
/// have none.
fn require_analytic_forces(integrals: &MolecularIntegrals) -> Result<()> {
    use mandacaru_molecular::periodic::paw::HamiltonianKind;
    match integrals.kind() {
        HamiltonianKind::PawMolecule if integrals.corrections.is_some() => Ok(()),
        // Bloch-VQE stage 6a: the explicit derivative through the crystal's engines at the mesh
        // (`molecular::periodic::paw::fixed_density_gradient`; a spin-orbit supercell's through
        // `spinor_fixed_density_gradient`, SOC-7b).
        HamiltonianKind::PawSupercell => Ok(()),
        _ => Err(mandacaru_math::Error::Unsupported(
            "variational forces are analytic and PAW-LCAO only; the all-electron (HAO) basis has none: \
             use basis=\"PAW-LCAO\""
                .into(),
        )),
    }
}

/// Options for [`subspace_gradient`] computing the analytic force of any Rayleigh–Ritz eigenstate
/// of a weighted subspace optimization (`Subspace-VQE`, `Subspace-ADAPT`, `Subspace-VASQA`,
/// `Subspace-VALSQA`).
pub struct SubspaceOptions<'a> {
    pub weights: &'a [f64],
    pub ansatz: Option<Ansatz<'a>>,
    pub lagrangian: lagrangian::Options,
    pub internal: bool,
}

/// The checks every variational force makes, on the problem's own register (the whole register, a
/// sector, or either of them tapered: the densities are read through
/// [`QuantumProblem::transition_rdms`], which lifts a tapered state). Returns whether the model
/// is a supercell and the energy of `state`.
fn validate_response_setup(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    model: &Model,
    problem: &QuantumProblem,
    state: &[C64],
    internal: bool,
) -> Result<(bool, f64)> {
    require_analytic_forces(integrals)?;
    let supercell =
        integrals.kind() == mandacaru_molecular::periodic::paw::HamiltonianKind::PawSupercell;
    model.require_factorized_force(supercell)?;
    if supercell {
        mandacaru_molecular::periodic::paw::require_gap(reference)?;
    }
    if supercell && internal {
        return Err(mandacaru_math::Error::Unsupported(
            "rigid rotations are not a symmetry of a crystal: the force of a PAW-LCAO supercell \
             is Cartesian (internal=False)"
                .into(),
        ));
    }
    // An exactly degenerate orbital group the active space splits, where no deterministic frame
    // fixes it, makes the force depend on the eigensolver's choice (`frame::split_groups`).
    reference.require_unsplit(integrals, model, "an analytic variational force")?;
    reference.require_lab_frame(model, "an analytic variational force")?;
    if model.m * 2 != problem.encoding.modes || model.particles != problem.encoding.particles {
        return Err(invalid(
            "the variational state, its model and its reference disagree",
        ));
    }
    let basis = problem.register("variational geometry response")?;
    let norm = state.iter().map(|v| v.norm_sqr()).sum::<f64>();
    if (norm - 1.).abs() > 1e-9 {
        return Err(invalid("variational forces require a normalized state"));
    }
    let action = problem
        .hamiltonian
        .apply(&integrals.context, basis, state)?;
    let energy = crate::evolution::inner(state, action.as_slice()).re;
    Ok((supercell, energy))
}

/// The rows of the Bloch orbitals in the canonical frame (the canonical orbitals they have
/// weight on) below this fraction of the largest row norm are zero: a Bloch orbital is a
/// combination of the canonical orbitals of one degenerate level (the eigenvectors of the
/// Fock matrix inside a crystal-momentum block), so the rest of its column is eigensolver noise
/// (measured 1.4e-14 at most, against rows of norm 1), and dropping it moves the lifted density
/// by less than the noise it removes.
const LIFT_SUPPORT: f64 = 1e-12;

/// The slab `Gamma_T[., ., r, u]` (`t x t`) of the spin-summed density over `T = frozen + active`
/// (the frozen orbitals first: `gamma_ii = 2`, `Gamma_ijkl = 4 d_ik d_jl - 2 d_il d_jk`, the
/// Coulomb (`2 gamma`) and exchange (`-gamma`) blocks between a frozen orbital and the active
/// density `one`, and the active density's Hermitian part `(Gamma_pqru + conj Gamma_rupq)/2` of
/// `two`) for the last two indices `r`, `u`, written one slab at a time so the `t^4` array is
/// never held.
struct Slabs<'a> {
    frozen: usize,
    active: usize,
    one: &'a [C64],
    two: &'a [C64],
}

impl Slabs<'_> {
    fn fill(&self, r: usize, u: usize, slab: &mut Matrix) {
        let (f, m) = (self.frozen, self.active);
        let double = C64::new(2., 0.);
        slab.fill(C64::default());
        if r < f && u < f {
            slab[(r, u)] += C64::new(4., 0.);
            slab[(u, r)] -= double;
        }
        for p in 0..m {
            if r < f && u >= f {
                let v = self.one[p * m + (u - f)];
                slab[(r, f + p)] += v * double;
                slab[(f + p, r)] -= v;
            }
            if r >= f && u < f {
                let v = self.one[p * m + (r - f)];
                slab[(f + p, u)] += v * double;
                slab[(u, f + p)] -= v;
            }
        }
        if r >= f && u >= f {
            let (r, u) = (r - f, u - f);
            for p in 0..m {
                for q in 0..m {
                    slab[(f + p, f + q)] = 0.5
                        * (self.two[((p * m + q) * m + r) * m + u]
                            + self.two[((r * m + u) * m + p) * m + q].conj());
                }
            }
        }
    }
}

/// The state's densities of a Bloch model in the real canonical orbitals of the reference, over
/// the canonical orbitals the model's Bloch orbitals have weight on (`s` of the `m_full`:
/// [`LIFT_SUPPORT`]), and the view of the reference that relaxes them: `gamma_ref`, `Gamma_ref`
/// (`s x s`, `s^4`, row-major) and a canonical model whose active orbitals are those `s`. The
/// density over the frozen and active Bloch orbitals (`t = frozen + active` of them) is rotated
/// by the `s x t` block of the Bloch orbitals in the canonical frame in two sweeps of `t x t`
/// slabs, the bra pair (`s^2 t^2` complex numbers) and then the ket pair, which is written as the
/// real density after its imaginary part is checked: the `t^4` density is never held, and no
/// `m_full^4` array exists unless the model spans the whole orbital space.
fn lift_bloch_rdms(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    model: &Model,
    c_bloch: &Matrix,
    m: usize,
    t1: &[C64],
    t2: &[C64],
) -> Result<(Vec<f64>, Buffer<f64>, Model)> {
    let ctx = &integrals.context;
    let m_full = integrals.m();
    let f = model.frozen_indices.len();
    let t = f + m;
    let t_indices: Vec<usize> = model
        .frozen_indices
        .iter()
        .chain(&model.orbital_indices)
        .copied()
        .collect();
    if t_indices.len() != t || t_indices.iter().any(|&i| i >= c_bloch.ncols()) {
        return Err(invalid("Bloch orbital indices out of range for gradient"));
    }
    let c_sel = Matrix::from_fn(m_full, t, |r, c| c_bloch[(r, t_indices[c])]);
    let lifted = reference.model_orbitals.adjoint() * c_sel;
    let norms: Vec<f64> = (0..m_full).map(|r| lifted.row(r).norm()).collect();
    let largest = norms.iter().fold(0f64, |a, &v| a.max(v));
    let support: Vec<usize> = (0..m_full)
        .filter(|&r| norms[r] > LIFT_SUPPORT * largest)
        .collect();
    let s = support.len();
    let rt = Matrix::from_fn(s, t, |a, p| lifted[(support[a], p)]);
    let mut one_t = vec![C64::default(); t * t];
    for i in 0..f {
        one_t[i * t + i] = C64::new(2., 0.);
    }
    for p in 0..m {
        for q in 0..m {
            one_t[(f + p) * t + (f + q)] = t1[p * m + q];
        }
    }
    let gamma_ref = rt.conjugate() * Matrix::from_row_slice(t, t, &one_t) * rt.transpose();
    let slabs = Slabs {
        frozen: f,
        active: m,
        one: t1,
        two: t2,
    };
    let bra = rt.conjugate();
    let bra_transposed = bra.transpose();
    let ket_transposed = rt.transpose();
    // `Y[(a, b), (r, u)] = sum_pq conj rt[a, p] conj rt[b, q] Gamma_T[p, q, r, u]`.
    let mut y = ctx.allocate::<C64>(product(&[s, s, t, t])?)?;
    let mut slab = Matrix::zeros(t, t);
    for r in 0..t {
        for u in 0..t {
            slabs.fill(r, u, &mut slab);
            let rotated = &bra * &slab * &bra_transposed;
            for a in 0..s {
                for b in 0..s {
                    y.as_mut_slice()[(a * s + b) * t * t + r * t + u] = rotated[(a, b)];
                }
            }
        }
    }
    // `Gamma_ref[a, b, c, d] = sum_ru rt[c, r] rt[d, u] Y[(a, b), (r, u)]`, real.
    let mut two = ctx.allocate::<f64>(product(&[s, s, s, s])?)?;
    let (mut scale, mut imaginary) = (1f64, 0f64);
    for ab in 0..s * s {
        let block = Matrix::from_row_slice(t, t, &y.as_slice()[ab * t * t..(ab + 1) * t * t]);
        let rotated = &rt * block * &ket_transposed;
        for c in 0..s {
            for d in 0..s {
                let value = rotated[(c, d)];
                scale = scale.max(value.norm());
                imaginary = imaginary.max(value.im.abs());
                two.as_mut_slice()[(ab * s + c) * s + d] = value.re;
            }
        }
    }
    if imaginary > 1e-10 * scale {
        return Err(invalid(
            "the analytic variational force needs real two-body Bloch densities",
        ));
    }
    let one = real(gamma_ref.transpose().as_slice(), "one-body Bloch densities")?;
    let mut canonical = Model::canonical_view(ctx, m_full, reference.particles)?;
    canonical.orbital_indices = support;
    Ok((one, two, canonical))
}

/// What a route that contracts several densities of one model at one geometry keeps between them:
/// the pair-side contraction of a truncated double-factorized model ([`PreparedPairAction`]) and
/// the grid and PAW part of the fixed-density gradient ([`PreparedFixedDensity`]).
#[derive(Default)]
struct PreparedForce {
    pair: Option<PreparedPairAction>,
    grid: Option<PreparedFixedDensity>,
}

/// The explicit derivative (three per atom, Hartree per Bohr) of relaxed densities at fixed
/// raw-atomic-orbital coefficients: the fixed-density gradient of `relaxed.densities` and, for a
/// truncated double-factorized model, the pivot-side derivative of its truncated leaves
/// ([`VariationalDensities::factorized`], taken out of `relaxed`) with the Lowdin-frame term of
/// the pivot functions joined to the energy-weighted density first. The one contraction of the
/// state-vector, subspace and device routes.
///
/// `prepared` is what the contraction takes from the model and the geometry alone ([`PreparedForce`]):
/// a route that contracts several densities of one model (the device force) keeps it across calls
/// and the first call that needs a part builds it; the routes that contract one density pass an
/// empty one.
fn explicit_gradient(
    integrals: &MolecularIntegrals,
    relaxed: &mut variational_gradient::VariationalDensities,
    prepared: &mut PreparedForce,
) -> Result<mandacaru_molecular::forces::Gradient> {
    let truncated = match relaxed.factorized.take() {
        Some(action) => {
            if prepared.pair.is_none() {
                prepared.pair = Some(integrals.prepare_pair_action(&action)?);
            }
            prepared
                .pair
                .as_ref()
                .map(|held| integrals.pair_action_gradient_prepared(held, &action))
                .transpose()?
        }
        None => None,
    };
    if let Some((_, frame)) = &truncated {
        relaxed.densities.weighted -= (frame + frame.transpose()) * 0.5;
    }
    let grid = match prepared.grid.take() {
        Some(held) => held,
        None => integrals.prepare_fixed_density()?,
    };
    let supercell =
        integrals.kind() == mandacaru_molecular::periodic::paw::HamiltonianKind::PawSupercell;
    let mut analytic = match (&relaxed.spin_orbit, supercell) {
        // A spin-orbit supercell's one-body part (the folded term included) runs on the spinor
        // density through the crystal's spinor engine at the mesh.
        (Some(density), true) => mandacaru_molecular::periodic::paw::spinor_fixed_density_gradient(
            integrals,
            &relaxed.densities,
            density,
        )?,
        _ => integrals.fixed_density_gradient_prepared(&grid, &relaxed.densities)?,
    };
    prepared.grid = Some(grid);
    if let Some(density) = relaxed.spin_orbit.as_ref().filter(|_| !supercell) {
        let setup = integrals
            .paw_setup
            .as_ref()
            .ok_or_else(|| invalid("the analytic variational force needs a PAW-LCAO setup"))?;
        let values: Vec<f64> = setup
            .spin_orbit_gradient(&integrals.context, integrals.geometry.positions(), density)?
            .into_iter()
            .flatten()
            .collect();
        let mut buffer = integrals.context.allocate::<f64>(values.len())?;
        for ((total, kept), value) in analytic
            .total
            .as_mut_slice()
            .iter_mut()
            .zip(buffer.as_mut_slice())
            .zip(&values)
        {
            *total += value;
            *kept = *value;
        }
        analytic.terms.push(("spin_orbit/projections", buffer));
    }
    if let Some((explicit, _)) = &truncated {
        for (total, extra) in analytic.total.as_mut_slice().iter_mut().zip(explicit) {
            *total += extra;
        }
    }
    Ok(analytic)
}

/// The explicit derivative (three per atom, Hartree per Bohr) of relaxed densities of one density
/// at one geometry: [`explicit_gradient`] with nothing prepared before.
pub fn relaxed_gradient(
    integrals: &MolecularIntegrals,
    relaxed: &mut variational_gradient::VariationalDensities,
) -> Result<Vec<f64>> {
    let analytic = explicit_gradient(integrals, relaxed, &mut PreparedForce::default())?;
    Ok(analytic.total.as_slice().to_vec())
}

/// The one- and two-body densities of a k-space spinor model (over its Bloch spinors `bloch`,
/// `n x n` in the Lowdin frame, the full space) in the reference's spinors: with
/// `R = C_ref^+ C_bloch`, `gamma_ref = conj(R) gamma R^T` and each creation index of the two-body
/// density turned by `conj(R)`, each annihilation index by `R` (the convention of
/// `lift_bloch_rdms`).
fn spinor_rdms_in_reference(
    reference: &MeanField,
    bloch: &Matrix,
    one: &[C64],
    two: &[C64],
) -> Result<(Vec<C64>, Vec<C64>)> {
    let n = bloch.ncols();
    if reference.model_orbitals.shape() != (n, n)
        || bloch.nrows() != n
        || one.len() != n * n
        || two.len() != n.pow(4)
    {
        return Err(invalid(
            "the k-space spinor model does not span the reference's spinors",
        ));
    }
    let rt = reference.model_orbitals.adjoint() * bloch;
    let bra = rt.conjugate();
    let gamma = &bra * Matrix::from_row_slice(n, n, one) * rt.transpose();
    let mut y = vec![C64::default(); n.pow(4)];
    let mut slab = Matrix::zeros(n, n);
    for r in 0..n {
        for u in 0..n {
            for p in 0..n {
                for q in 0..n {
                    slab[(p, q)] = two[((p * n + q) * n + r) * n + u];
                }
            }
            let turned = &bra * &slab * bra.transpose();
            for a in 0..n {
                for b in 0..n {
                    y[((a * n + b) * n + r) * n + u] = turned[(a, b)];
                }
            }
        }
    }
    let mut out = vec![C64::default(); n.pow(4)];
    for ab in 0..n * n {
        let block = Matrix::from_row_slice(n, n, &y[ab * n * n..(ab + 1) * n * n]);
        let turned = &rt * block * rt.transpose();
        for c in 0..n {
            for d in 0..n {
                out[(ab * n + c) * n + d] = turned[(c, d)];
            }
        }
    }
    // Row-major, as `one` came in.
    let gamma = (0..n * n).map(|k| gamma[(k / n, k % n)]).collect();
    Ok((gamma, out))
}

struct AnalyticDensity<'a> {
    supercell: bool,
    internal: bool,
    energy: f64,
    expected: f64,
    m: usize,
    t1: &'a [C64],
    t2: &'a [C64],
    stationarity: Stationarity,
}

fn finish_analytic_gradient(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    model: &Model,
    density: AnalyticDensity<'_>,
) -> Result<Gradient> {
    let AnalyticDensity {
        supercell,
        internal,
        energy,
        expected,
        m,
        t1,
        t2,
        stationarity,
    } = density;
    let ctx = &integrals.context;
    let h1: Vec<C64> = (0..m * m)
        .map(|k| 0.5 * (t1[k] + t1[(k % m) * m + k / m].conj()))
        .collect();
    // The Hermitian part of the two-body density, `(Gamma_pqrs + conj Gamma_rspq)/2`.
    let hermitian_two = || -> Vec<C64> {
        (0..m.pow(4))
            .map(|k| {
                let (p, q, r, s) = (k / (m * m * m), (k / (m * m)) % m, (k / m) % m, k % m);
                0.5 * (t2[k] + t2[((r * m + s) * m + p) * m + q].conj())
            })
            .collect()
    };
    let mut relaxed = if model.spinor {
        match &model.bloch_orbitals {
            // A k-space spinor model: its densities over the Bloch spinors, rotated back to the
            // reference's spinors (the full space, a unitary turn), on the reference's own model.
            Some(bloch) => {
                // The canonical model below is the reference's own, so the model's labels
                // (a turned frame) would not reach the check of the spinor force.
                model.require_reference_spinors(
                    "the analytic variational force of a spinor crystal",
                )?;
                let (one, two) = spinor_rdms_in_reference(reference, bloch, &h1, &hermitian_two())?;
                let canonical = reference.model(integrals)?;
                variational_gradient::relaxed_spinor_densities(
                    integrals, reference, &canonical, &one, &two,
                )?
            }
            None => variational_gradient::relaxed_spinor_densities(
                integrals,
                reference,
                model,
                &h1,
                &hermitian_two(),
            )?,
        }
    } else if let Some(c_bloch) = &model.bloch_orbitals {
        let (one, two, canonical) =
            lift_bloch_rdms(integrals, reference, model, c_bloch, m, &h1, t2)?;
        variational_gradient::relaxed_densities(
            integrals,
            reference,
            &canonical,
            &one,
            two.as_slice(),
        )?
    } else {
        let one = real(&h1, "one-body density matrices")?;
        let two = real(&hermitian_two(), "two-body density matrices")?;
        variational_gradient::relaxed_densities(integrals, reference, model, &one, &two)?
    };
    if (relaxed.energy - expected).abs() > 1e-7 {
        return Err(invalid(
            "the force RDMs and molecular orbitals do not reconstruct the variational Hamiltonian energy",
        ));
    }
    let analytic = explicit_gradient(integrals, &mut relaxed, &mut PreparedForce::default())?;
    let size = 3 * integrals.geometry.numbers().len();
    let _workspace = ctx.reserve(product(&[size, size + 8, 16])?)?;
    let projector = if internal {
        let q = rigid::internal(ctx, integrals.geometry.positions())?.matrix;
        Some((&q * q.transpose(), q.ncols()))
    } else {
        None
    };
    let total = if supercell {
        mandacaru_molecular::periodic::paw::per_cell(integrals, analytic.total.as_slice())?
    } else {
        let mut out = ctx.allocate::<f64>(size)?;
        match &projector {
            Some((p, _)) => {
                let projected = p * nalgebra::DVector::from_column_slice(analytic.total.as_slice());
                out.as_mut_slice().copy_from_slice(projected.as_slice());
            }
            None => out
                .as_mut_slice()
                .copy_from_slice(analytic.total.as_slice()),
        }
        out
    };
    let rows = total.as_slice().len();
    Ok(Gradient {
        gradient: total,
        stationarity,
        energy,
        directions: projector.as_ref().map_or(rows, |(_, k)| *k),
        scheme: "analytic",
        reference_stationarity: relaxed.stationarity,
        cphf_residual: relaxed.cphf_residual,
        forms: relaxed.densities.two.len(),
        polish: None,
        polish_skipped: None,
    })
}

/// The analytic gradient (Hartree per Bohr) of the state `state` of `problem`, built on
/// `model` of `reference`. PAW-LCAO only: the all-electron basis raises by name.
pub fn gradient(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    model: &Model,
    problem: &QuantumProblem,
    state: &[C64],
    options: &Options<'_>,
) -> Result<Gradient> {
    integrals.context.run(|| {
        let ctx = &integrals.context;
        let (supercell, energy) = validate_response_setup(
            integrals,
            reference,
            model,
            problem,
            state,
            options.internal,
        )?;
        // A loose stop is continued to a force-grade gradient first, and the force belongs to the
        // polished state and its energy (`lagrangian::Polishing`).
        let polished = match options.ansatz {
            Some(ansatz) => Some(problem.polish_verdict(&ansatz, state, &options.lagrangian)?),
            None => None,
        };
        let (polished, skipped) = match polished {
            Some(Verdict::Polished(polished)) => (Some(polished), None),
            Some(Verdict::Skipped(skip)) => (None, Some(skip)),
            None => (None, None),
        };
        let (state, energy, ansatz) = match (&polished, options.ansatz) {
            (Some(p), Some(ansatz)) => (
                p.state.complex128()?,
                p.energy,
                Some(Ansatz {
                    parameters: &p.parameters,
                    ..ansatz
                }),
            ),
            (_, ansatz) => (state, energy, ansatz),
        };
        let residual = ansatz
            .map(|ansatz| problem.lagrangian(&ansatz, state, &options.lagrangian))
            .transpose()?;
        // E - z . g in one pass: with psi' the exact tangent along z (psi± = psi ± s psi'), the
        // densities of E - z . g are the symmetrized transition densities <psi| . |psi - 2 psi'>.
        let (chi, expected) = match &residual {
            Some(Residual::Corrected { z, .. }) => {
                let (plus, minus) = (z.plus.complex128()?, z.minus.complex128()?);
                let mut chi = ctx.allocate::<C64>(state.len())?;
                for (((c, s), p), m) in chi
                    .as_mut_slice()
                    .iter_mut()
                    .zip(state)
                    .zip(plus)
                    .zip(minus)
                {
                    *c = s - (p - m) / z.scale;
                }
                (Some(chi), energy - z.z_dot_g)
            }
            _ => (None, energy),
        };
        let ket = chi.as_ref().map_or(state, |c| c.as_slice());
        // A spinor model's modes are not spin-blocked: the densities are over its `2m` spinors.
        // A tapered problem is collinear (a spinor model's pool refuses the taper), so only the
        // spin-summed densities lift a tapered state.
        let (rdm_modes, rdm_one, rdm_two) = if model.spinor {
            let rdm = properties::spin_orbital_transition_rdms(
                ctx,
                &problem.encoding,
                problem.register("variational geometry response")?,
                state,
                ket,
            )?;
            let two = rdm
                .two
                .ok_or_else(|| invalid("the spinor transition densities have no two-body part"))?;
            (problem.encoding.modes, rdm.one, two)
        } else {
            let rdm = problem.transition_rdms(state, ket)?;
            (rdm.m, rdm.one, rdm.two)
        };
        drop(chi);
        let stationarity = match &residual {
            None => Stationarity::Assumed,
            Some(Residual::Stationary { gradient_norm }) => Stationarity::Stationary {
                gradient_norm: *gradient_norm,
            },
            Some(Residual::Corrected { gradient_norm, z }) => Stationarity::Lagrangian {
                gradient_norm: *gradient_norm,
                z_norm: z.z_norm,
                solve: z.solve.clone(),
            },
        };
        let mut out = finish_analytic_gradient(
            integrals,
            reference,
            model,
            AnalyticDensity {
                supercell,
                internal: options.internal,
                energy,
                expected,
                m: rdm_modes,
                t1: rdm_one.as_slice(),
                t2: rdm_two.as_slice(),
                stationarity,
            },
        )?;
        out.polish = polished.map(|p| p.report);
        out.polish_skipped = skipped;
        Ok(out)
    })
}

/// The refusal of the routes that read spin-summed spatial densities, for a spinor model.
fn require_collinear_model(model: &Model, route: &str) -> Result<()> {
    if model.spinor {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "{route} is not available on a spinor model: its densities are over spinors, not \
             spin-summed spatial orbitals (only the single-state variational force runs on a \
             spinor reference)"
        )));
    }
    Ok(())
}

/// The analytic nuclear gradient (Hartree per Bohr) of any Rayleigh–Ritz eigenstate
/// `eigenstate` obtained from a subspace variational calculation (`Subspace-VQE`,
/// `Subspace-ADAPT-VQE`, `Subspace-VASQA`, `Subspace-VALSQA`).
pub fn subspace_gradient(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    model: &Model,
    problem: &QuantumProblem,
    eigenstate: &[C64],
    options: &SubspaceOptions<'_>,
) -> Result<Gradient> {
    require_collinear_model(model, "the subspace variational force")?;
    integrals.context.run(|| {
        let ctx = &integrals.context;
        let (supercell, energy) = validate_response_setup(
            integrals,
            reference,
            model,
            problem,
            eigenstate,
            options.internal,
        )?;
        // A loose stop of the ensemble is continued to a force-grade ensemble gradient first, and
        // the force belongs to the polished root and its energy (`lagrangian::Polishing`).
        let polished = match options.ansatz {
            Some(ansatz) => Some(problem.subspace_polish_verdict(
                &ansatz,
                options.weights,
                eigenstate,
                &options.lagrangian,
            )?),
            None => None,
        };
        let (polished, skipped) = match polished {
            Some(Verdict::Polished(polished)) => (Some(polished), None),
            Some(Verdict::Skipped(skip)) => (None, Some(skip)),
            None => (None, None),
        };
        let (eigenstate, energy, ansatz) = match (&polished, options.ansatz) {
            (Some(p), Some(ansatz)) => (
                p.state.complex128()?,
                p.energy,
                Some(Ansatz {
                    parameters: &p.parameters,
                    ..ansatz
                }),
            ),
            (_, ansatz) => (eigenstate, energy, ansatz),
        };
        let rdm = problem.transition_rdms(eigenstate, eigenstate)?;
        let m = rdm.m;
        let mut t1 = rdm.one.as_slice().to_vec();
        let mut t2 = rdm.two.as_slice().to_vec();
        drop(rdm);
        let residual = ansatz
            .map(|ansatz| {
                problem.subspace_lagrangian(
                    &ansatz,
                    options.weights,
                    eigenstate,
                    &options.lagrangian,
                )
            })
            .transpose()?;
        let (expected, stationarity) = match &residual {
            None => (energy, Stationarity::Assumed),
            Some(SubspaceResidual::Stationary { gradient_norm }) => (
                energy,
                Stationarity::Stationary {
                    gradient_norm: *gradient_norm,
                },
            ),
            Some(SubspaceResidual::Corrected {
                gradient_norm,
                z_norm,
                z_dot_g_ens,
                solve,
                terms,
                ..
            }) => {
                let mut ket = ctx.allocate::<C64>(eigenstate.len())?;
                for term in terms {
                    if term.scale == 0. {
                        continue;
                    }
                    let (plus, minus) = (term.plus.complex128()?, term.minus.complex128()?);
                    let factor = -term.weight / term.scale;
                    for ((o, &p), &m_val) in ket.as_mut_slice().iter_mut().zip(plus).zip(minus) {
                        *o = (p - m_val) * factor;
                    }
                    let corr = problem.transition_rdms(term.state.complex128()?, ket.as_slice())?;
                    for (acc, &val) in t1.iter_mut().zip(corr.one.as_slice()) {
                        *acc += val;
                    }
                    for (acc, &val) in t2.iter_mut().zip(corr.two.as_slice()) {
                        *acc += val;
                    }
                }
                (
                    energy - z_dot_g_ens,
                    Stationarity::Lagrangian {
                        gradient_norm: *gradient_norm,
                        z_norm: *z_norm,
                        solve: solve.clone(),
                    },
                )
            }
        };
        let mut out = finish_analytic_gradient(
            integrals,
            reference,
            model,
            AnalyticDensity {
                supercell,
                internal: options.internal,
                energy,
                expected,
                m,
                t1: &t1,
                t2: &t2,
                stationarity,
            },
        )?;
        out.polish = polished.map(|p| p.report);
        out.polish_skipped = skipped;
        Ok(out)
    })
}

/// Spin-summed spatial density matrices measured on a device, with the standard error of every
/// element (`None` when the device reports none: an exact circuit device).
pub struct MeasuredDensities<'a> {
    pub one: &'a [f64],
    pub two: &'a [f64],
    pub one_error: Option<&'a [f64]>,
    pub two_error: Option<&'a [f64]>,
}

/// The Z-vector correction of a device force: `z` (solved from the measured gradient and
/// Hessian), its covariance from the measured energies' errors (row-major `n x n`; `None` on an
/// exact device), and the shifted circuits' densities, each with its parameter `k` and
/// coefficient `c` (its weight is `z_k c`; `quantum::execution::shifted_circuits`).
pub struct DeviceCorrection<'a> {
    pub z: &'a [f64],
    pub z_covariance: Option<&'a [f64]>,
    pub shifted: Vec<(usize, f64, MeasuredDensities<'a>)>,
}

/// The analytic force of measured density matrices and its statistical error.
pub struct DeviceGradient {
    pub gradient: Buffer<f64>,
    /// The standard error of every component: the RDM part `diag(J Sigma J^T)` and the Z-vector
    /// part `diag(G Cov(z) G^T)` added (independent jobs).
    pub error: Buffer<f64>,
    /// The Z-vector part of the error alone (zero without a covariance).
    pub z_vector_error: Buffer<f64>,
    /// The unique measured elements whose errors were propagated.
    pub elements: usize,
    pub directions: usize,
    pub reference_stationarity: f64,
    pub cphf_residual: f64,
}

/// The largest number of unique measured elements whose errors [`device_gradient`] propagates.
pub const DEVICE_ERROR_ELEMENTS: usize = 256;

/// The force of a device state from its measured density matrices: `base` the state's and the
/// `correction`'s shifted circuits, whose energies give `z . g` (`None` when no correction is
/// applied), so that the densities of `E - z . g` are `base - sum_a z_k c_a shifted_a`.
/// The force is affine in the densities, so its error is exact: one force per unique element
/// (an orbit of the real-RDM symmetries) gives the Jacobian `J`, and
/// `Var F = J Sigma J^T` with `Sigma` the elements' variances (`base` plus `weight^2` times each
/// shifted circuit's, the circuits being independent jobs of independent shots). Elements of one
/// circuit are taken as uncorrelated with each other; each element's own error carries the
/// in-basis covariances of its strings. More than [`DEVICE_ERROR_ELEMENTS`] elements with an
/// error raise by name. The error of `z` (from the Hessian job, independent of the RDM job) adds
/// `G Cov(z) G^T`, with `G_k = dF/dz_k = -J sum_{a in k} c_a shifted_a`, one force per parameter.
/// Both parts are first order: the product of the two noises is left out.
pub fn device_gradient(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    model: &Model,
    base: &MeasuredDensities<'_>,
    correction: Option<&DeviceCorrection<'_>>,
    internal: bool,
) -> Result<DeviceGradient> {
    require_collinear_model(model, "the device force")?;
    require_analytic_forces(integrals)?;
    let supercell =
        integrals.kind() == mandacaru_molecular::periodic::paw::HamiltonianKind::PawSupercell;
    model.require_factorized_force(supercell)?;
    if supercell {
        mandacaru_molecular::periodic::paw::require_gap(reference)?;
        if internal {
            return Err(mandacaru_math::Error::Unsupported(
                "rigid rotations are not a symmetry of a crystal: the force of a PAW-LCAO \
                 supercell is Cartesian (internal=False)"
                    .into(),
            ));
        }
        if model.bloch_orbitals.is_some() {
            return Err(mandacaru_math::Error::Unsupported(
                "measured device forces use real supercell orbitals rather than complex Bloch orbitals"
                    .into(),
            ));
        }
    }
    reference.require_unsplit(integrals, model, "an analytic variational force")?;
    reference.require_lab_frame(model, "an analytic variational force")?;
    let m = model.m;
    let (m2, m4) = (m * m, m.pow(4));
    let sized = |d: &MeasuredDensities<'_>| {
        d.one.len() == m2
            && d.two.len() == m4
            && d.one_error.is_none_or(|e| e.len() == m2)
            && d.two_error.is_none_or(|e| e.len() == m4)
            && d.one.iter().chain(d.two).all(|v| v.is_finite())
    };
    let no_shift = Vec::new();
    let (z, shifted_circuits) = match correction {
        Some(c) => (c.z, &c.shifted),
        None => (&[][..], &no_shift),
    };
    let parameters = z.len();
    if !sized(base)
        || shifted_circuits
            .iter()
            .any(|(_, c, d)| !c.is_finite() || !sized(d))
    {
        return Err(invalid("measured density matrices must be finite, m^2 and m^4, over the model's active orbitals"));
    }
    if z.iter().any(|v| !v.is_finite())
        || shifted_circuits.iter().any(|(k, _, _)| *k >= parameters)
        || correction.and_then(|c| c.z_covariance).is_some_and(|cov| {
            cov.len() != parameters * parameters || cov.iter().any(|v| !v.is_finite())
        })
    {
        return Err(invalid(
            "the Z vector, its covariance (n x n) and the shifted circuits' parameters must be finite and agree",
        ));
    }
    let shifted: Vec<(f64, &MeasuredDensities<'_>)> = shifted_circuits
        .iter()
        .map(|(k, c, d)| (z[*k] * c, d))
        .collect();
    integrals.context.run(|| {
        let ctx = &integrals.context;
        let mut one = base.one.to_vec();
        let mut two = base.two.to_vec();
        let square = |e: Option<&[f64]>, k: usize| e.map_or(0., |e| e[k] * e[k]);
        let mut var_one: Vec<f64> = (0..m2).map(|k| square(base.one_error, k)).collect();
        let mut var_two: Vec<f64> = (0..m4).map(|k| square(base.two_error, k)).collect();
        for &(weight, d) in &shifted {
            for k in 0..m2 {
                one[k] -= weight * d.one[k];
                var_one[k] += weight * weight * square(d.one_error, k);
            }
            for k in 0..m4 {
                two[k] -= weight * d.two[k];
                var_two[k] += weight * weight * square(d.two_error, k);
            }
        }
        let projector = if internal {
            let q = rigid::internal(ctx, integrals.geometry.positions())?.matrix;
            Some((&q * q.transpose(), q.ncols()))
        } else {
            None
        };
        let project = |values: &[f64]| -> Vec<f64> {
            match &projector {
                Some((p, _)) => (p * nalgebra::DVector::from_column_slice(values)).iter().copied().collect(),
                None => values.to_vec(),
            }
        };
        // One model, one geometry, dozens of densities: the pair-side contraction is prepared once.
        let mut prepared = PreparedForce::default();
        let mut force = |one: &[f64], two: &[f64]| -> Result<(Vec<f64>, variational_gradient::VariationalDensities)> {
            let mut relaxed = variational_gradient::relaxed_densities(integrals, reference, model, one, two)?;
            let g = explicit_gradient(integrals, &mut relaxed, &mut prepared)?;
            let projected = if supercell {
                mandacaru_molecular::periodic::paw::per_cell(integrals, g.total.as_slice())?
                    .as_slice()
                    .to_vec()
            } else {
                project(g.total.as_slice())
            };
            Ok((projected, relaxed))
        };
        let (total, relaxed) = force(&one, &two)?;
        let rows = total.len();
        // The orbits of the real-RDM symmetries with a nonzero variance.
        let mut orbits: Vec<(bool, Vec<usize>, f64)> = Vec::new();
        for p in 0..m {
            for q in p..m {
                let variance = var_one[p * m + q];
                if variance > 0. {
                    let mut members = vec![p * m + q, q * m + p];
                    members.dedup();
                    orbits.push((false, members, variance));
                }
            }
        }
        let at = |p: usize, q: usize, r: usize, s: usize| ((p * m + q) * m + r) * m + s;
        let mut seen = vec![false; m4];
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        let k = at(p, q, r, s);
                        if seen[k] {
                            continue;
                        }
                        let mut members = vec![k, at(q, p, s, r), at(r, s, p, q), at(s, r, q, p)];
                        members.sort_unstable();
                        members.dedup();
                        for &member in &members {
                            seen[member] = true;
                        }
                        let variance = members.iter().map(|&i| var_two[i]).fold(0f64, f64::max);
                        if variance > 0. {
                            orbits.push((true, members, variance));
                        }
                    }
                }
            }
        }
        let z_covariance = correction.and_then(|c| c.z_covariance).filter(|cov| cov.iter().any(|v| *v != 0.));
        if orbits.len() > DEVICE_ERROR_ELEMENTS {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "the statistical error of a device force is propagated exactly up to {DEVICE_ERROR_ELEMENTS} unique \
                 measured RDM elements; this state has {} with an error",
                orbits.len()
            )));
        }
        let mut variance = vec![0.; total.len()];
        let zero = if !orbits.is_empty() || z_covariance.is_some() {
            Some(force(&vec![0.; m2], &vec![0.; m4])?.0)
        } else {
            None
        };
        if let Some(zero) = &zero {
            for (is_two, members, orbit_variance) in &orbits {
                let (mut unit_one, mut unit_two) = (vec![0.; m2], vec![0.; m4]);
                for &k in members {
                    if *is_two { unit_two[k] = 1. } else { unit_one[k] = 1. }
                }
                let (column, _) = force(&unit_one, &unit_two)?;
                for c in 0..total.len() {
                    let j = column[c] - zero[c];
                    variance[c] += j * j * orbit_variance;
                }
            }
        }
        let mut z_variance = vec![0.; total.len()];
        if let (Some(cov), Some(zero)) = (z_covariance, &zero) {
            // G_k = dF/dz_k = -(F(sum_{a in k} c_a D_a) - F(0)).
            let mut sensitivity = vec![vec![0.; total.len()]; parameters];
            for (k, row) in sensitivity.iter_mut().enumerate() {
                if (0..parameters).all(|l| cov[k * parameters + l] == 0.) {
                    continue;
                }
                let (mut d_one, mut d_two) = (vec![0.; m2], vec![0.; m4]);
                for (_, c, d) in shifted_circuits.iter().filter(|(j, _, _)| *j == k) {
                    d_one.iter_mut().zip(d.one).for_each(|(x, v)| *x += c * v);
                    d_two.iter_mut().zip(d.two).for_each(|(x, v)| *x += c * v);
                }
                let (column, _) = force(&d_one, &d_two)?;
                for (g, (f, f0)) in row.iter_mut().zip(column.iter().zip(zero)) {
                    *g = -(f - f0);
                }
            }
            for (c, v) in z_variance.iter_mut().enumerate() {
                let mut sum = 0.;
                for k in 0..parameters {
                    for l in 0..parameters {
                        sum += sensitivity[k][c] * cov[k * parameters + l] * sensitivity[l][c];
                    }
                }
                *v = sum.max(0.);
            }
        }
        let mut gradient = ctx.allocate::<f64>(rows)?;
        gradient.as_mut_slice().copy_from_slice(&total);
        let mut error = ctx.allocate::<f64>(rows)?;
        for (e, (v, vz)) in error.as_mut_slice().iter_mut().zip(variance.iter().zip(&z_variance)) {
            *e = (v + vz).sqrt();
        }
        let mut z_vector_error = ctx.allocate::<f64>(rows)?;
        for (e, v) in z_vector_error.as_mut_slice().iter_mut().zip(&z_variance) {
            *e = v.sqrt();
        }
        Ok(DeviceGradient {
            gradient,
            error,
            z_vector_error,
            elements: orbits.len(),
            directions: projector.as_ref().map_or(rows, |(_, k)| *k),
            reference_stationarity: relaxed.stationarity,
            cphf_residual: relaxed.cphf_residual,
        })
    })
}
