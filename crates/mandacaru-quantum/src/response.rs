//! The analytic nuclear gradient of a variational state: the state's density matrices,
//! with the Lagrangian (Z-vector) correction of its residual parameter gradient folded in, are
//! relaxed for the response of the orbitals the Hamiltonian was built in (canonical
//! Hartree-Fock, MP2 natural orbitals, frozen orbitals; `molecular::variational_gradient`) and
//! contracted once with the derivative integrals of the PAW-LCAO model. No displaced SCF and no
//! finite difference: the route it replaced is a test oracle (`tests/variational_forces_support`).
use crate::{
    lagrangian, lagrangian::Ansatz, lagrangian::Residual, lagrangian::SubspaceResidual,
    lagrangian::Verdict, properties, QuantumProblem,
};
use mandacaru_math::{assignment, product, rigid, running_sum, Buffer, Real, Result};
use mandacaru_molecular::{
    cholesky_force::PreparedPairAction, invalid, paw_forces::PreparedFixedDensity,
    real::MolecularReal, transform::Model, variational_gradient, MeanField, MolecularIntegrals,
};
use nalgebra::DMatrix;
use num_complex::Complex;
type Matrix<R = f64> = DMatrix<Complex<R>>;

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
pub struct Gradient<R: MolecularReal = f64> {
    /// The derivative of the optimized surface, the Lagrangian correction included.
    pub gradient: Buffer<R>,
    pub stationarity: Stationarity,
    /// The scalars of a result are reported as the `f64` the run log and Python hold.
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

/// Analytic crystal stress of a variational state on a PAW-LCAO supercell.
pub struct Stress<R: MolecularReal = f64> {
    /// Voigt 6-vector `[xx, yy, zz, yz, xz, xy]` in Hartree / Bohr^3.
    pub sigma: [R; 6],
    /// Unsymmetrized `dE_cell / d eps_ab` in Hartree.
    pub gradient: [[R; 3]; 3],
    /// Primitive cell volume in Bohr^3.
    pub volume: R,
    pub stationarity: Stationarity,
    pub energy: f64,
    pub scheme: &'static str,
    pub reference_stationarity: f64,
    pub cphf_residual: f64,
    pub forms: usize,
    pub polish: Option<lagrangian::Polish>,
    pub polish_skipped: Option<lagrangian::Skip>,
}
#[derive(Default)]
pub struct Options<'a, R: MolecularReal = f64> {
    /// The optimized ansatz of the state; `None` takes the state as exactly stationary.
    pub ansatz: Option<Ansatz<'a, R>>,
    pub lagrangian: lagrangian::Options,
    /// Project onto the internal (non-rigid) molecular directions.
    pub internal: bool,
}
pub fn orbitals<R: MolecularReal>(reference: &MeanField<R>, model: &Model<R>) -> Result<Matrix<R>> {
    let source = &reference.model_orbitals;
    let rotated = if let Some(rotation) = &model.orbital_rotation {
        source * &rotation.matrix
    } else {
        source.clone()
    };
    if model.orbital_indices.iter().any(|i| *i >= rotated.ncols()) {
        return Err(invalid(
            "geometry response orbital indices exceed the reference orbitals",
        ));
    }
    Ok(Matrix::<R>::from_fn(
        rotated.nrows(),
        model.orbital_indices.len(),
        |r, c| rotated[(r, model.orbital_indices[c])],
    ))
}
/// Match the same occupied/singly-occupied/virtual orbital domains and phases.
/// This removes eigenvector gauge changes, while retaining continuous SCF and
/// selector rotation response in the displaced Hamiltonian.
///
/// The overlaps, the assignment and the phases are formed in the precision `R` of the frames.
pub fn match_orbitals<R: Real>(
    context: &mandacaru_math::Context,
    old: &DMatrix<Complex<R>>,
    new: &DMatrix<Complex<R>>,
    particles: [usize; 2],
    threshold: R,
) -> Result<(Vec<usize>, Vec<Complex<R>>)> {
    if old.shape() != new.shape()
        || !threshold.is_finite_value()
        || !(R::ZERO..=R::ONE).contains(&threshold)
    {
        return Err(invalid(
            "orbital matching needs equally sized orbital frames and an overlap threshold in [0,1]",
        ));
    }
    let n = old.ncols();
    if particles.iter().any(|p| *p > n) {
        return Err(invalid("orbital occupations exceed their frame"));
    }
    let _memory = context.reserve(product(&[n, n, 2 * size_of::<Complex<R>>()])?)?;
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
            R::constant(1e6)
        }
    });
    let assignment = assignment::minimum(context, &cost)?;
    let mut phases = Vec::with_capacity(n);
    for (i, &j) in assignment.iter().enumerate() {
        let value = overlap[(i, j)];
        let norm = value.re.hyp(value.im);
        if domain(i) != domain(j) || norm < threshold || norm == R::ZERO {
            return Err(invalid("a geometry displacement cannot follow an orbital through its occupation domain; reduce the step or resolve the crossing"));
        }
        phases.push(value.conj() / norm);
    }
    Ok((assignment, phases))
}

/// Match occupied and virtual spinor orbitals (`0..particles[0]` and `m..m+particles[1]` occupied,
/// `m = n / 2`) between two spinor frames, returning the permutation and unit complex phases (in
/// the precision `R` of the frames).
pub fn match_spinor_orbitals<R: Real>(
    context: &mandacaru_math::Context,
    old: &DMatrix<Complex<R>>,
    new: &DMatrix<Complex<R>>,
    particles: [usize; 2],
    threshold: R,
) -> Result<(Vec<usize>, Vec<Complex<R>>)> {
    if old.shape() != new.shape()
        || !threshold.is_finite_value()
        || !(R::ZERO..=R::ONE).contains(&threshold)
    {
        return Err(invalid(
            "spinor orbital matching needs equally sized orbital frames and an overlap threshold in [0,1]",
        ));
    }
    let n = old.ncols();
    let m = n / 2;
    if n % 2 != 0 || particles[0] > m || particles[1] > m {
        return Err(invalid("spinor orbital occupations exceed their frame"));
    }
    let _memory = context.reserve(product(&[n, n, 2 * size_of::<Complex<R>>()])?)?;
    let overlap = old.adjoint() * new;
    let is_occupied = |i: usize| i < particles[0] || (i >= m && i < m + particles[1]);
    let cost = DMatrix::from_fn(n, n, |i, j| {
        if is_occupied(i) == is_occupied(j) {
            -overlap[(i, j)].norm_sqr()
        } else {
            R::constant(1e6)
        }
    });
    let assignment = assignment::minimum(context, &cost)?;
    let mut phases = Vec::with_capacity(n);
    for (i, &j) in assignment.iter().enumerate() {
        let value = overlap[(i, j)];
        let norm = value.re.hyp(value.im);
        if is_occupied(i) != is_occupied(j) || norm < threshold || norm == R::ZERO {
            return Err(invalid(
                "a geometry displacement cannot follow a spinor orbital through its occupation domain; reduce the step or resolve the crossing",
            ));
        }
        phases.push(value.conj() / norm);
    }
    Ok((assignment, phases))
}

/// A tolerance entered in float64, met at the resolution of the scalar where its rounding
/// allows (the entered value at float64).
fn floor<R: MolecularReal>(tolerance: f64) -> R {
    R::constant(tolerance).larger(R::constant(10.) * R::SCF_RESIDUAL_FLOOR)
}

fn cabs<R: MolecularReal>(c: Complex<R>) -> R {
    c.re.hyp(c.im)
}

fn real<R: MolecularReal>(values: &[Complex<R>], what: &str) -> Result<Vec<R>> {
    let scale = values.iter().fold(R::ONE, |a, v| a.larger(v.re.hyp(v.im)));
    if values
        .iter()
        .any(|v| v.im.mag() > floor::<R>(1e-10) * scale)
    {
        return Err(invalid(format!(
            "the analytic variational force needs real {what}"
        )));
    }
    Ok(values.iter().map(|v| v.re).collect())
}

/// The Hamiltonians with an analytic variational force, by [`MolecularIntegrals::kind`]: a PAW-LCAO
/// molecule and a PAW-LCAO supercell (with or without spin-orbit coupling), and an NAO molecule;
/// a Gaussian recipe has none.
fn require_analytic_forces<R: MolecularReal>(integrals: &MolecularIntegrals<R>) -> Result<()> {
    use mandacaru_molecular::periodic::paw::HamiltonianKind;
    match integrals.kind() {
        HamiltonianKind::PawMolecule if integrals.corrections.is_some() => Ok(()),
        // The all-electron numerical-orbital molecule: the atom-centered engine's fixed-density
        // gradient (`MolecularIntegrals::atomic_fixed_density_gradient`).
        HamiltonianKind::AllElectronMolecule if integrals.atomic.is_some() => Ok(()),
        // The explicit derivative through the crystal's engines at the mesh
        // (`molecular::periodic::paw::fixed_density_gradient`; a spin-orbit supercell's through
        // `spinor_fixed_density_gradient`).
        HamiltonianKind::PawSupercell => Ok(()),
        _ => Err(mandacaru_math::Error::Unsupported(
            "variational forces are analytic on PAW-LCAO and NAO only; the Gaussian bases have \
             none: use basis=\"PAW-LCAO\" or basis=\"NAO\""
                .into(),
        )),
    }
}

/// Options for [`subspace_gradient`] computing the analytic force of any Rayleigh–Ritz eigenstate
/// of a weighted subspace optimization (`Subspace-VQE`, `Subspace-ADAPT`, `Subspace-VASQA`,
/// `Subspace-VALSQA`).
pub struct SubspaceOptions<'a, R: MolecularReal = f64> {
    pub weights: &'a [f64],
    pub ansatz: Option<Ansatz<'a, R>>,
    pub lagrangian: lagrangian::Options,
    pub internal: bool,
}

/// The checks every variational force makes, on the problem's own register (the whole register, a
/// sector, or either of them tapered: the densities are read through
/// [`QuantumProblem::transition_rdms`], which lifts a tapered state). Returns whether the model
/// is a supercell and the energy of `state`.
fn validate_response_setup<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    state: &[Complex<R>],
    internal: bool,
) -> Result<(bool, R)> {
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
    // An embedded model's orbitals are not the reference's: its own canonical conditions refuse a
    // split degenerate group.
    if model.embedded.is_none() {
        reference.require_unsplit(integrals, model, "an analytic variational force")?;
    }
    reference.require_lab_frame(model, "an analytic variational force")?;
    if model.m * 2 != problem.encoding.modes || model.particles != problem.encoding.particles {
        return Err(invalid(
            "the variational state, its model and its reference disagree",
        ));
    }
    let basis = problem.register("variational geometry response")?;
    let norm = running_sum(state.iter().map(|v| v.norm_sqr()));
    if (norm - R::ONE).mag() > R::NORMALIZATION_TOLERANCE {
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

/// The slab `Gamma_T[., ., r, u]` (`t x t`) of the spin-summed density over `R = frozen + active`
/// (the frozen orbitals first: `gamma_ii = 2`, `Gamma_ijkl = 4 d_ik d_jl - 2 d_il d_jk`, the
/// Coulomb (`2 gamma`) and exchange (`-gamma`) blocks between a frozen orbital and the active
/// density `one`, and the active density's Hermitian part `(Gamma_pqru + conj Gamma_rupq)/2` of
/// `two`) for the last two indices `r`, `u`, written one slab at a time so the `t^4` array is
/// never held.
struct Slabs<'a, R> {
    frozen: usize,
    active: usize,
    one: &'a [Complex<R>],
    two: &'a [Complex<R>],
}

impl<R: MolecularReal> Slabs<'_, R> {
    fn fill(&self, r: usize, u: usize, slab: &mut Matrix<R>) {
        let (f, m) = (self.frozen, self.active);
        let double = Complex::<R>::new(R::constant(2.), R::constant(0.));
        slab.fill(Complex::<R>::default());
        if r < f && u < f {
            slab[(r, u)] += Complex::<R>::new(R::constant(4.), R::constant(0.));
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
                    slab[(f + p, f + q)] = (self.two[((p * m + q) * m + r) * m + u]
                        + self.two[((r * m + u) * m + p) * m + q].conj())
                        * R::constant(0.5);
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
fn lift_bloch_rdms<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    c_bloch: &Matrix<R>,
    m: usize,
    t1: &[Complex<R>],
    t2: &[Complex<R>],
) -> Result<(Vec<R>, Buffer<R>, Model<R>)> {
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
    let c_sel = Matrix::<R>::from_fn(m_full, t, |r, c| c_bloch[(r, t_indices[c])]);
    let lifted = reference.model_orbitals.adjoint() * c_sel;
    let norms: Vec<R> = (0..m_full).map(|r| lifted.row(r).norm()).collect();
    let largest = norms.iter().fold(R::ZERO, |a, &v| a.larger(v));
    let support: Vec<usize> = (0..m_full)
        .filter(|&r| norms[r] > R::constant(LIFT_SUPPORT) * largest)
        .collect();
    let s = support.len();
    let rt = Matrix::<R>::from_fn(s, t, |a, p| lifted[(support[a], p)]);
    let mut one_t = vec![Complex::<R>::default(); t * t];
    for i in 0..f {
        one_t[i * t + i] = Complex::<R>::new(R::constant(2.), R::constant(0.));
    }
    for p in 0..m {
        for q in 0..m {
            one_t[(f + p) * t + (f + q)] = t1[p * m + q];
        }
    }
    let gamma_ref = rt.conjugate() * Matrix::<R>::from_row_slice(t, t, &one_t) * rt.transpose();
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
    let mut y = ctx.allocate::<Complex<R>>(product(&[s, s, t, t])?)?;
    let mut slab = Matrix::<R>::zeros(t, t);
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
    let mut two = ctx.allocate::<R>(product(&[s, s, s, s])?)?;
    let (mut scale, mut imaginary) = (R::ONE, R::ZERO);
    for ab in 0..s * s {
        let block = Matrix::<R>::from_row_slice(t, t, &y.as_slice()[ab * t * t..(ab + 1) * t * t]);
        let rotated = &rt * block * &ket_transposed;
        for c in 0..s {
            for d in 0..s {
                let value = rotated[(c, d)];
                scale = scale.larger(cabs(value));
                imaginary = imaginary.larger(value.im.mag());
                two.as_mut_slice()[(ab * s + c) * s + d] = value.re;
            }
        }
    }
    if imaginary > floor::<R>(1e-10) * scale {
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
struct PreparedForce<R: MolecularReal> {
    pair: Option<PreparedPairAction<R>>,
    grid: Option<PreparedFixedDensity<R>>,
}

impl<R: MolecularReal> Default for PreparedForce<R> {
    fn default() -> Self {
        Self {
            pair: None,
            grid: None,
        }
    }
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
fn explicit_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    relaxed: &mut variational_gradient::VariationalDensities<R>,
    prepared: &mut PreparedForce<R>,
) -> Result<mandacaru_molecular::forces::Gradient<R>> {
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
        relaxed.densities.weighted -= (frame + frame.transpose()) * R::constant(0.5);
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
        (Some(density), true) => {
            R::supercell_spinor_gradient(integrals, &relaxed.densities, density)?
        }
        _ => integrals.fixed_density_gradient_prepared(&grid, &relaxed.densities)?,
    };
    prepared.grid = Some(grid);
    if let Some(boys) = &relaxed.boys_gradient {
        for (total, value) in analytic.total.as_mut_slice().iter_mut().zip(boys) {
            *total += *value;
        }
    }
    if let Some(ks) = &relaxed.kohn_sham_gradient {
        for (total, value) in analytic.total.as_mut_slice().iter_mut().zip(ks) {
            *total += *value;
        }
    }
    if let Some(density) = relaxed.spin_orbit.as_ref().filter(|_| !supercell) {
        let values: Vec<R> = if integrals.atomic.is_some() && integrals.corrections.is_none() {
            integrals.atomic_spin_orbit_gradient(density)?
        } else {
            let setup = integrals
                .paw_setup
                .as_ref()
                .ok_or_else(|| invalid("the analytic variational force needs a PAW-LCAO setup"))?;
            setup
                .spin_orbit_gradient(&integrals.context, integrals.geometry.positions(), density)?
                .into_iter()
                .flatten()
                .collect()
        };
        let mut buffer = integrals.context.allocate::<R>(values.len())?;
        for ((total, kept), value) in analytic
            .total
            .as_mut_slice()
            .iter_mut()
            .zip(buffer.as_mut_slice())
            .zip(&values)
        {
            *total += *value;
            *kept = *value;
        }
        analytic.terms.push(("spin_orbit/projections", buffer));
    }
    if let Some((explicit, _)) = &truncated {
        for (total, extra) in analytic.total.as_mut_slice().iter_mut().zip(explicit) {
            *total += *extra;
        }
    }
    Ok(analytic)
}

fn explicit_stress<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    relaxed: &mut variational_gradient::VariationalDensities<R>,
    prepared: &mut PreparedForce<R>,
) -> Result<mandacaru_molecular::periodic::paw::SupercellStress<R>> {
    if integrals.kind() != mandacaru_molecular::periodic::paw::HamiltonianKind::PawSupercell {
        return Err(mandacaru_math::Error::Unsupported(
            "analytic crystal stress is only implemented for a PAW-LCAO supercell".into(),
        ));
    }
    let truncated = match relaxed.factorized.take() {
        Some(action) => {
            if prepared.pair.is_none() {
                prepared.pair = Some(integrals.prepare_pair_action(&action)?);
            }
            prepared
                .pair
                .as_ref()
                .map(|held| integrals.pair_action_stress_prepared(held, &action))
                .transpose()?
        }
        None => None,
    };
    if let Some((_, frame)) = &truncated {
        relaxed.densities.weighted -= (frame + frame.transpose()) * R::constant(0.5);
    }
    if relaxed.kohn_sham_gradient.is_some() {
        return Err(mandacaru_math::Error::Unsupported(
            "analytic crystal stress of a variational state on a Kohn-Sham reference is not implemented"
                .into(),
        ));
    }
    let grid = match prepared.grid.take() {
        Some(held) => held,
        None => integrals.prepare_fixed_density()?,
    };
    let mut stress = match &relaxed.spin_orbit {
        Some(density) => R::supercell_spinor_stress(integrals, &relaxed.densities, density)?,
        None => integrals.fixed_density_stress_prepared(&grid, &relaxed.densities)?,
    };
    if let Some((explicit, _)) = truncated {
        for a in 0..3 {
            for b in 0..3 {
                stress.gradient[a][b] += explicit[a][b];
            }
        }
        stress.sigma = std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                R::constant(0.5) * (stress.gradient[a][b] + stress.gradient[b][a]) / stress.volume
            })
        });
    }
    prepared.grid = Some(grid);
    Ok(stress)
}

/// The explicit derivative (three per atom, Hartree per Bohr) of relaxed densities of one density
/// at one geometry: [`explicit_gradient`] with nothing prepared before.
pub fn relaxed_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    relaxed: &mut variational_gradient::VariationalDensities<R>,
) -> Result<Vec<R>> {
    let analytic = explicit_gradient(integrals, relaxed, &mut PreparedForce::default())?;
    Ok(analytic.total.as_slice().to_vec())
}

/// The one- and two-body densities of a k-space spinor model (over its Bloch spinors `bloch`,
/// `n x n` in the Lowdin frame, the full space) in the reference's spinors: with
/// `R = C_ref^+ C_bloch`, `gamma_ref = conj(R) gamma R^R` and each creation index of the two-body
/// density turned by `conj(R)`, each annihilation index by `R` (the convention of
/// `lift_bloch_rdms`).
fn spinor_rdms_in_reference<R: MolecularReal>(
    reference: &MeanField<R>,
    bloch: &Matrix<R>,
    one: &[Complex<R>],
    two: &[Complex<R>],
) -> Result<(Vec<Complex<R>>, Vec<Complex<R>>)> {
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
    let gamma = &bra * Matrix::<R>::from_row_slice(n, n, one) * rt.transpose();
    let mut y = vec![Complex::<R>::default(); n.pow(4)];
    let mut slab = Matrix::<R>::zeros(n, n);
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
    let mut out = vec![Complex::<R>::default(); n.pow(4)];
    for ab in 0..n * n {
        let block = Matrix::<R>::from_row_slice(n, n, &y[ab * n * n..(ab + 1) * n * n]);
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

struct AnalyticDensity<'a, R> {
    supercell: bool,
    internal: bool,
    energy: R,
    expected: R,
    m: usize,
    t1: &'a [Complex<R>],
    t2: &'a [Complex<R>],
    stationarity: Stationarity,
}

fn relax_analytic_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    density: &AnalyticDensity<'_, R>,
) -> Result<variational_gradient::VariationalDensities<R>> {
    let AnalyticDensity {
        expected,
        m,
        t1,
        t2,
        ..
    } = *density;
    let h1: Vec<Complex<R>> = (0..m * m)
        .map(|k| (t1[k] + t1[(k % m) * m + k / m].conj()) * R::constant(0.5))
        .collect();
    // The Hermitian part of the two-body density, `(Gamma_pqrs + conj Gamma_rspq)/2`.
    let hermitian_two = || -> Vec<Complex<R>> {
        (0..m.pow(4))
            .map(|k| {
                let (p, q, r, s) = (k / (m * m * m), (k / (m * m)) % m, (k / m) % m, k % m);
                (t2[k] + t2[((r * m + s) * m + p) * m + q].conj()) * R::constant(0.5)
            })
            .collect()
    };
    // A spin-blocked (unrestricted) embedded model is flagged spinor too: the record tells.
    let spinor_embedding = model
        .embedded
        .as_deref()
        .is_some_and(|data| data.spinor.is_some());
    let relaxed = if spinor_embedding {
        mandacaru_molecular::embedding::relaxed_embedded_spinor_densities(
            integrals,
            reference,
            model,
            &h1,
            &hermitian_two(),
        )?
    } else if model.embedded.is_some() {
        let one = real(&h1, "one-body density matrices")?;
        let two = real(&hermitian_two(), "two-body density matrices")?;
        mandacaru_molecular::embedding::relaxed_embedded_densities(
            integrals, reference, model, &one, &two,
        )?
    } else if model.spinor {
        match &model.bloch_orbitals {
            // A k-space spinor model: its densities over the Bloch spinors, rotated back to the
            // reference's spinors (the full space, a unitary turn), on the reference's own model.
            Some(bloch) => {
                // The canonical model below is the reference's own, so the model's labels
                // (a turned frame) would not reach the check of the spinor force.
                model.require_reference_spinors(
                    "the analytic variational force of a spinor crystal",
                )?;
                let h2 = hermitian_two();
                let (one, two) = spinor_rdms_in_reference(reference, bloch, &h1, &h2)?;
                let bloch_truncation = match model
                    .spinor_factorized
                    .as_deref()
                    .filter(|f| f.truncation > 0.)
                {
                    Some(df) if h2.iter().any(|v| *v != Complex::<R>::default()) => {
                        let masked_h2: Vec<Complex<R>> = match df.blocks() {
                            Some(blocks) => (0..m.pow(4))
                                .map(|k| {
                                    let (p, q, r, s) =
                                        (k / (m * m * m), (k / (m * m)) % m, (k / m) % m, k % m);
                                    if blocks.allows(p, q, r, s) {
                                        h2[k]
                                    } else {
                                        Complex::<R>::default()
                                    }
                                })
                                .collect(),
                            None => h2,
                        };
                        let eri = R::whole_eri(integrals)?;
                        let columns = integrals.paw_supercell.as_ref().map(|s| s.columns.as_ref());
                        let resp =
                            mandacaru_molecular::cholesky_force::spinor_truncation_response_with(
                                &integrals.context,
                                &eri,
                                columns,
                                df,
                                bloch,
                                &model.orbital_indices,
                                &masked_h2,
                                false,
                            )?;
                        let u_full = reference.model_orbitals.adjoint() * bloch;
                        let u_act = Matrix::<R>::from_fn(u_full.nrows(), m, |r, c| {
                            u_full[(r, model.orbital_indices[c])]
                        });
                        Some((resp, u_full, u_act))
                    }
                    _ => None,
                };
                let canonical = reference.model(integrals)?;
                variational_gradient::relaxed_spinor_densities_with_bloch_truncation(
                    integrals,
                    reference,
                    &canonical,
                    &one,
                    &two,
                    bloch_truncation,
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
        let bloch_truncation = match model
            .factorized
            .as_deref()
            .filter(|f| f.truncation != 0. || f.cut)
        {
            Some(df) if t2.iter().any(|v| *v != Complex::<R>::default()) => {
                let m_full = integrals.m();
                let c_act = nalgebra::DMatrix::from_fn(m_full, m, |r, c| {
                    c_bloch[(r, model.orbital_indices[c])].re
                });
                let mut active_two = real(&hermitian_two(), "two-body Bloch densities")?;
                if let Some(blocks) = df.blocks() {
                    for p in 0..m {
                        for q in 0..m {
                            for r in 0..m {
                                for s in 0..m {
                                    if !blocks.allows(p, q, r, s) {
                                        active_two[((p * m + q) * m + r) * m + s] = R::constant(0.);
                                    }
                                }
                            }
                        }
                    }
                }
                let eri = R::whole_eri(integrals)?;
                let columns = integrals.paw_supercell.as_ref().map(|s| s.columns.as_ref());
                let resp = mandacaru_molecular::cholesky_force::truncation_response_with(
                    &integrals.context,
                    &eri,
                    columns,
                    df,
                    &c_act,
                    &active_two,
                    false,
                )?;
                let u_act = reference.model_orbitals.map(|v| v.re).tr_mul(&c_act);
                Some((resp, u_act))
            }
            _ => None,
        };
        variational_gradient::relaxed_densities_with_bloch_truncation(
            integrals,
            reference,
            &canonical,
            &one,
            two.as_slice(),
            bloch_truncation,
        )?
    } else {
        let one = real(&h1, "one-body density matrices")?;
        let two = real(&hermitian_two(), "two-body density matrices")?;
        variational_gradient::relaxed_densities(integrals, reference, model, &one, &two)?
    };
    // The identity holds to the arithmetic of the integrals: 1e-7 Ha in float64, and in float32
    // sixteen float32 epsilons per unit of the energy (the resolution of its SCF).
    let tolerance = match integrals.precision() {
        mandacaru_math::storage::Precision::Float64 => R::constant(1e-7),
        mandacaru_math::storage::Precision::Float32 => {
            R::constant(1e-7).larger(R::constant(16. * f32::EPSILON as f64) * expected.mag())
        }
    };
    if (relaxed.energy - expected).mag() > tolerance {
        return Err(invalid(format!(
            "the force RDMs and molecular orbitals do not reconstruct the variational Hamiltonian \
             energy (relaxed {:.10e} vs expected {:.10e})",
            relaxed.energy, expected
        )));
    }
    Ok(relaxed)
}

fn finish_analytic_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    density: AnalyticDensity<'_, R>,
) -> Result<Gradient<R>> {
    let ctx = &integrals.context;
    let mut relaxed = relax_analytic_densities(integrals, reference, model, &density)?;
    let AnalyticDensity {
        supercell,
        internal,
        energy,
        stationarity,
        ..
    } = density;
    let analytic = explicit_gradient(integrals, &mut relaxed, &mut PreparedForce::default())?;
    let size = 3 * integrals.geometry.numbers().len();
    let _workspace = ctx.reserve(product(&[size, size + 8, 16])?)?;
    let projector = if internal {
        let q = rigid::internal(ctx, integrals.geometry.positions())?.matrix;
        Some(((&q * q.transpose()).map(R::constant), q.ncols()))
    } else {
        None
    };
    let total = if supercell {
        mandacaru_molecular::periodic::paw::per_cell(integrals, analytic.total.as_slice())?
    } else {
        let mut out = ctx.allocate::<R>(size)?;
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
        energy: energy.report(),
        directions: projector.as_ref().map_or(rows, |(_, k)| *k),
        scheme: "analytic",
        reference_stationarity: relaxed.stationarity.report(),
        cphf_residual: relaxed.cphf_residual.report(),
        forms: relaxed.densities.two.len(),
        polish: None,
        polish_skipped: None,
    })
}

fn finish_analytic_stress<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    density: AnalyticDensity<'_, R>,
) -> Result<Stress<R>> {
    let mut relaxed = relax_analytic_densities(integrals, reference, model, &density)?;
    let stress = explicit_stress(integrals, &mut relaxed, &mut PreparedForce::default())?;
    Ok(Stress {
        sigma: stress.voigt(),
        gradient: stress.gradient,
        volume: stress.volume,
        stationarity: density.stationarity,
        energy: density.energy.report(),
        scheme: "analytic",
        reference_stationarity: relaxed.stationarity.report(),
        cphf_residual: relaxed.cphf_residual.report(),
        forms: relaxed.densities.two.len(),
        polish: None,
        polish_skipped: None,
    })
}

struct PreparedVariational<R> {
    supercell: bool,
    energy: R,
    expected: R,
    m: usize,
    t1: Vec<Complex<R>>,
    t2: Vec<Complex<R>>,
    stationarity: Stationarity,
    polish: Option<lagrangian::Polish>,
    polish_skipped: Option<lagrangian::Skip>,
}

fn prepare_variational<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    state: &[Complex<R>],
    options: &Options<'_, R>,
) -> Result<PreparedVariational<R>> {
    let (supercell, energy) = validate_response_setup(
        integrals,
        reference,
        model,
        problem,
        state,
        options.internal,
    )?;
    prepare_variational_core(
        &integrals.context,
        model,
        problem,
        state,
        options,
        (supercell, energy),
    )
}

/// [`prepare_variational`] after the setup checks: the force-grade polish, the Lagrangian
/// correction and the transition densities of `state`, given whether the model is a supercell and
/// the energy of the state.
fn prepare_variational_core<R: MolecularReal>(
    ctx: &mandacaru_math::Context,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    state: &[Complex<R>],
    options: &Options<'_, R>,
    (supercell, energy): (bool, R),
) -> Result<PreparedVariational<R>> {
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
            p.state.copy(ctx)?,
            p.energy,
            Some(Ansatz {
                parameters: &p.parameters,
                ..ansatz
            }),
        ),
        (_, ansatz) => {
            let mut buf = ctx.allocate::<Complex<R>>(state.len())?;
            buf.as_mut_slice().copy_from_slice(state);
            (buf, energy, ansatz)
        }
    };
    let state = state.as_slice();
    let residual = ansatz
        .map(|ansatz| problem.lagrangian(&ansatz, state, &options.lagrangian))
        .transpose()?;
    let (chi, expected) = match &residual {
        Some(Residual::Corrected { z, .. }) => {
            let (plus, minus) = (z.plus.copy(ctx)?, z.minus.copy(ctx)?);
            let mut chi = ctx.allocate::<Complex<R>>(state.len())?;
            for (((c, s), p), m) in chi
                .as_mut_slice()
                .iter_mut()
                .zip(state)
                .zip(plus.as_slice())
                .zip(minus.as_slice())
            {
                *c = s - (p - m) / z.scale;
            }
            (Some(chi), energy - z.z_dot_g)
        }
        _ => (None, energy),
    };
    let ket = chi.as_ref().map_or(state, |c| c.as_slice());
    let (rdm_modes, rdm_one, rdm_two) = transition_rdms(
        ctx,
        problem,
        model,
        state,
        ket,
        "variational geometry response",
    )?;
    let (t1, t2) = (rdm_one, rdm_two);
    drop(chi);
    let stationarity = match &residual {
        None => Stationarity::Assumed,
        Some(Residual::Stationary { gradient_norm }) => Stationarity::Stationary {
            gradient_norm: gradient_norm.report(),
        },
        Some(Residual::Corrected { gradient_norm, z }) => Stationarity::Lagrangian {
            gradient_norm: gradient_norm.report(),
            z_norm: z.z_norm.report(),
            solve: z.solve.clone(),
        },
    };
    Ok(PreparedVariational {
        supercell,
        energy,
        expected,
        m: rdm_modes,
        t1,
        t2,
        stationarity,
        polish: polished.map(|p| p.report),
        polish_skipped: skipped,
    })
}

/// The analytic gradient (Hartree per Bohr) of the state `state` of `problem`, built on
/// `model` of `reference`. PAW-LCAO and NAO; a Gaussian basis raises by name.
pub fn gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    state: &[Complex<R>],
    options: &Options<'_, R>,
) -> Result<Gradient<R>> {
    integrals.context.run(|| {
        let prep = prepare_variational(integrals, reference, model, problem, state, options)?;
        let mut out = finish_analytic_gradient(
            integrals,
            reference,
            model,
            AnalyticDensity {
                supercell: prep.supercell,
                internal: options.internal,
                energy: prep.energy,
                expected: prep.expected,
                m: prep.m,
                t1: &prep.t1,
                t2: &prep.t2,
                stationarity: prep.stationarity,
            },
        )?;
        out.polish = prep.polish;
        out.polish_skipped = prep.polish_skipped;
        Ok(out)
    })
}

/// The analytic force of a variational state of a `NAO` crystal at Gamma.
pub struct CrystalGradient {
    /// The force (Hartree per Bohr) on each atom of the cell, minus the gradient of the energy.
    pub forces: Vec<[f64; 3]>,
    /// The stress `(1/V) dE/d eps` (Hartree/Bohr^3, tensile positive) when asked.
    pub stress: Option<[[f64; 3]; 3]>,
    pub stationarity: Stationarity,
    /// The energy of the state.
    pub energy: f64,
    /// The largest occupied-virtual Fock element of the Hartree-Fock reference.
    pub reference_stationarity: f64,
}

/// The analytic force of the state `state` of `problem`, built on the active-space `model` of the
/// Hartree-Fock `crystal` at Gamma: the densities of the state relaxed for the response of the
/// reference orbitals and differentiated on the atom-centered grid
/// (`Solid::relaxed_variational_forces`).
pub fn crystal_gradient<R: MolecularReal>(
    ctx: &mandacaru_math::Context,
    crystal: &mandacaru_molecular::atom_centered::periodic::driver::Problem,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    state: &[Complex<R>],
    options: &Options<'_, R>,
    stress: bool,
    embedding: Option<&mandacaru_molecular::embedding::EmbeddingSpec>,
) -> Result<CrystalGradient> {
    if model.orbital_rotation.is_some()
        || (model.spinor && model.factorized.is_some())
        || model.bloch_orbitals.is_some()
        || model.frame_adapted
    {
        return Err(mandacaru_math::Error::Unsupported(
            "the variational force of a NAO crystal needs the plain Hartree-Fock orbitals of its Gamma supercell"
                .into(),
        ));
    }
    if model.m * 2 != problem.encoding.modes || model.particles != problem.encoding.particles {
        return Err(invalid(
            "the variational state, its model and its reference disagree",
        ));
    }
    let basis = problem.register("variational geometry response")?;
    let norm = running_sum(state.iter().map(|v| v.norm_sqr()));
    if (norm - R::ONE).mag() > R::NORMALIZATION_TOLERANCE {
        return Err(invalid("variational forces require a normalized state"));
    }
    let action = problem.hamiltonian.apply(ctx, basis, state)?;
    let energy = crate::evolution::inner(state, action.as_slice()).re;
    ctx.run(|| {
        let prep = prepare_variational_core(ctx, model, problem, state, options, (false, energy))?;
        let m = prep.m;
        if model.spinor {
            // The Hermitian parts of the spinor densities.
            let one: Vec<Complex<R>> = (0..m * m)
                .map(|k| (prep.t1[k] + prep.t1[(k % m) * m + k / m].conj()) * R::constant(0.5))
                .collect();
            let two: Vec<Complex<R>> = (0..m.pow(4))
                .map(|k| {
                    let (p, q, r, s) = (k / (m * m * m), (k / (m * m)) % m, (k / m) % m, k % m);
                    (prep.t2[k] + prep.t2[((r * m + s) * m + p) * m + q].conj()) * R::constant(0.5)
                })
                .collect();
            let (forces, sigma, relaxed, reference) =
                mandacaru_molecular::atom_centered::periodic::driver::quantum_spinor_forces::<R>(
                    ctx,
                    crystal,
                    (&model.frozen_indices, &model.orbital_indices),
                    (&one, &two),
                    model.spinor_factorized.as_deref(),
                    stress,
                    embedding,
                )?;
            return finish_crystal(forces, sigma, relaxed, reference, prep);
        }
        let one = real(
            &(0..m * m)
                .map(|k| (prep.t1[k] + prep.t1[(k % m) * m + k / m].conj()) * R::constant(0.5))
                .collect::<Vec<_>>(),
            "one-body density matrices",
        )?;
        let two = real(
            &(0..m.pow(4))
                .map(|k| {
                    let (p, q, r, s) = (k / (m * m * m), (k / (m * m)) % m, (k / m) % m, k % m);
                    (prep.t2[k] + prep.t2[((r * m + s) * m + p) * m + q].conj()) * R::constant(0.5)
                })
                .collect::<Vec<_>>(),
            "two-body density matrices",
        )?;
        let (forces, sigma, relaxed, reference) =
            mandacaru_molecular::atom_centered::periodic::driver::quantum_forces::<R>(
                ctx,
                crystal,
                (&model.frozen_indices, &model.orbital_indices),
                (&one, &two),
                model.factorized.as_deref(),
                stress,
                embedding,
            )?;
        finish_crystal(forces, sigma, relaxed, reference, prep)
    })
}

/// The crystal gradient of the relaxed densities once their energy is that of the state.
fn finish_crystal<R: MolecularReal>(
    forces: Vec<[f64; 3]>,
    sigma: Option<[[f64; 3]; 3]>,
    relaxed: R,
    reference: R,
    prep: PreparedVariational<R>,
) -> Result<CrystalGradient> {
    let tolerance = match R::precision() {
        mandacaru_math::storage::Precision::Float64 => R::constant(1e-7),
        mandacaru_math::storage::Precision::Float32 => {
            R::constant(1e-7).larger(R::constant(16. * f32::EPSILON as f64) * prep.expected.mag())
        }
    };
    if (relaxed - prep.expected).mag() > tolerance {
        return Err(invalid(format!(
            "the force RDMs and molecular orbitals do not reconstruct the variational Hamiltonian \
             energy (relaxed {relaxed:.10e} vs expected {:.10e})",
            prep.expected
        )));
    }
    Ok(CrystalGradient {
        forces,
        stress: sigma,
        stationarity: prep.stationarity,
        energy: prep.energy.report(),
        reference_stationarity: reference.report(),
    })
}

/// The analytic crystal stress of the state `state` of `problem` on a PAW-LCAO supercell.
pub fn stress<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    state: &[Complex<R>],
    options: &Options<'_, R>,
) -> Result<Stress<R>> {
    if options.internal {
        return Err(mandacaru_math::Error::Unsupported(
            "crystal stress has no internal-coordinate projection (internal=False)".into(),
        ));
    }
    integrals.context.run(|| {
        let prep = prepare_variational(integrals, reference, model, problem, state, options)?;
        let mut out = finish_analytic_stress(
            integrals,
            reference,
            model,
            AnalyticDensity {
                supercell: prep.supercell,
                internal: false,
                energy: prep.energy,
                expected: prep.expected,
                m: prep.m,
                t1: &prep.t1,
                t2: &prep.t2,
                stationarity: prep.stationarity,
            },
        )?;
        out.polish = prep.polish;
        out.polish_skipped = prep.polish_skipped;
        Ok(out)
    })
}

/// The densities of a transition between two states of the problem's precision, widened exactly
/// to the `f64` of the molecular integrals they are contracted with (the interface where the
/// calculation's precision meets them).
fn transition_rdms<R: MolecularReal>(
    ctx: &mandacaru_math::Context,
    problem: &QuantumProblem<R>,
    model: &Model<R>,
    bra: &[Complex<R>],
    ket: &[Complex<R>],
    what: &str,
) -> Result<(usize, Vec<Complex<R>>, Vec<Complex<R>>)> {
    let widen = |values: &[Complex<R>]| -> Vec<Complex<R>> { values.to_vec() };
    if model.spinor {
        let rdm = properties::spin_orbital_transition_rdms(
            ctx,
            &problem.encoding,
            problem.register(what)?,
            bra,
            ket,
        )?;
        let two = rdm
            .two
            .ok_or_else(|| invalid("the spinor transition densities have no two-body part"))?;
        Ok((
            problem.encoding.modes,
            widen(rdm.one.as_slice()),
            widen(two.as_slice()),
        ))
    } else {
        let rdm = problem.transition_rdms(bra, ket)?;
        Ok((rdm.m, widen(rdm.one.as_slice()), widen(rdm.two.as_slice())))
    }
}

fn prepare_subspace<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    eigenstate: &[Complex<R>],
    options: &SubspaceOptions<'_, R>,
) -> Result<PreparedVariational<R>> {
    let ctx = &integrals.context;
    let (supercell, energy) = validate_response_setup(
        integrals,
        reference,
        model,
        problem,
        eigenstate,
        options.internal,
    )?;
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
            p.state.copy(ctx)?,
            p.energy,
            Some(Ansatz {
                parameters: &p.parameters,
                ..ansatz
            }),
        ),
        (_, ansatz) => {
            let mut buf = ctx.allocate::<Complex<R>>(eigenstate.len())?;
            buf.as_mut_slice().copy_from_slice(eigenstate);
            (buf, energy, ansatz)
        }
    };
    let eigenstate = eigenstate.as_slice();
    let (m, rdm_one, rdm_two) = transition_rdms(
        ctx,
        problem,
        model,
        eigenstate,
        eigenstate,
        "subspace variational geometry response",
    )?;
    let (mut t1, mut t2) = (rdm_one, rdm_two);
    let residual = ansatz
        .map(|ansatz| {
            problem.subspace_lagrangian(&ansatz, options.weights, eigenstate, &options.lagrangian)
        })
        .transpose()?;
    let (expected, stationarity) = match &residual {
        None => (energy, Stationarity::Assumed),
        Some(SubspaceResidual::Stationary { gradient_norm }) => (
            energy,
            Stationarity::Stationary {
                gradient_norm: gradient_norm.report(),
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
            let mut ket = ctx.allocate::<Complex<R>>(eigenstate.len())?;
            for term in terms {
                if term.scale == R::ZERO {
                    continue;
                }
                let (plus, minus) = (term.plus.copy(ctx)?, term.minus.copy(ctx)?);
                let factor = -term.weight / term.scale;
                for ((o, &p), &m_val) in ket
                    .as_mut_slice()
                    .iter_mut()
                    .zip(plus.as_slice())
                    .zip(minus.as_slice())
                {
                    *o = (p - m_val) * factor;
                }
                let bra = term.state.copy(ctx)?;
                let (_, corr_one, corr_two) = transition_rdms(
                    ctx,
                    problem,
                    model,
                    bra.as_slice(),
                    ket.as_slice(),
                    "subspace variational geometry response",
                )?;
                for (acc, &val) in t1.iter_mut().zip(&corr_one) {
                    *acc += val;
                }
                for (acc, &val) in t2.iter_mut().zip(&corr_two) {
                    *acc += val;
                }
            }
            (
                energy - *z_dot_g_ens,
                Stationarity::Lagrangian {
                    gradient_norm: gradient_norm.report(),
                    z_norm: z_norm.report(),
                    solve: solve.clone(),
                },
            )
        }
    };
    Ok(PreparedVariational {
        supercell,
        energy,
        expected,
        m,
        t1,
        t2,
        stationarity,
        polish: polished.map(|p| p.report),
        polish_skipped: skipped,
    })
}

/// The analytic nuclear gradient (Hartree per Bohr) of any Rayleigh–Ritz eigenstate
/// `eigenstate` obtained from a subspace variational calculation (`Subspace-VQE`,
/// `Subspace-ADAPT-VQE`, `Subspace-VASQA`, `Subspace-VALSQA`).
pub fn subspace_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    eigenstate: &[Complex<R>],
    options: &SubspaceOptions<'_, R>,
) -> Result<Gradient<R>> {
    integrals.context.run(|| {
        let prep = prepare_subspace(integrals, reference, model, problem, eigenstate, options)?;
        let mut out = finish_analytic_gradient(
            integrals,
            reference,
            model,
            AnalyticDensity {
                supercell: prep.supercell,
                internal: options.internal,
                energy: prep.energy,
                expected: prep.expected,
                m: prep.m,
                t1: &prep.t1,
                t2: &prep.t2,
                stationarity: prep.stationarity,
            },
        )?;
        out.polish = prep.polish;
        out.polish_skipped = prep.polish_skipped;
        Ok(out)
    })
}

/// The analytic crystal stress of a subspace variational eigenstate on a PAW-LCAO supercell.
pub fn subspace_stress<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    problem: &QuantumProblem<R>,
    eigenstate: &[Complex<R>],
    options: &SubspaceOptions<'_, R>,
) -> Result<Stress<R>> {
    if options.internal {
        return Err(mandacaru_math::Error::Unsupported(
            "crystal stress has no internal-coordinate projection (internal=False)".into(),
        ));
    }
    integrals.context.run(|| {
        let prep = prepare_subspace(integrals, reference, model, problem, eigenstate, options)?;
        let mut out = finish_analytic_stress(
            integrals,
            reference,
            model,
            AnalyticDensity {
                supercell: prep.supercell,
                internal: false,
                energy: prep.energy,
                expected: prep.expected,
                m: prep.m,
                t1: &prep.t1,
                t2: &prep.t2,
                stationarity: prep.stationarity,
            },
        )?;
        out.polish = prep.polish;
        out.polish_skipped = prep.polish_skipped;
        Ok(out)
    })
}

/// Spin-summed spatial density matrices measured on a device, with the standard error of every
/// element (`None` when the device reports none: an exact circuit device).
pub struct MeasuredDensities<'a, R = f64> {
    pub one: &'a [R],
    pub two: &'a [R],
    pub one_error: Option<&'a [R]>,
    pub two_error: Option<&'a [R]>,
}

/// The Z-vector correction of a device force: `z` (solved from the measured gradient and
/// Hessian), its covariance from the measured energies' errors (row-major `n x n`; `None` on an
/// exact device), and the shifted circuits' densities, each with its parameter `k` and
/// coefficient `c` (its weight is `z_k c`; `quantum::execution::shifted_circuits`).
pub struct DeviceCorrection<'a, R = f64> {
    pub z: &'a [R],
    pub z_covariance: Option<&'a [R]>,
    pub shifted: Vec<(usize, R, MeasuredDensities<'a, R>)>,
}

/// The analytic force of measured density matrices and its statistical error.
pub struct DeviceGradient<R: MolecularReal = f64> {
    pub gradient: Buffer<R>,
    /// The standard error of every component: the RDM part `diag(J Sigma J^R)` and the Z-vector
    /// part `diag(G Cov(z) G^R)` added (independent jobs).
    pub error: Buffer<R>,
    /// The Z-vector part of the error alone (zero without a covariance).
    pub z_vector_error: Buffer<R>,
    /// The unique measured elements whose errors were propagated.
    pub elements: usize,
    pub directions: usize,
    pub reference_stationarity: f64,
    pub cphf_residual: f64,
}

/// The analytic crystal stress of measured density matrices and its statistical error.
pub struct DeviceStress<R: MolecularReal = f64> {
    pub sigma: [R; 6],
    pub error: [R; 6],
    pub z_vector_error: [R; 6],
    pub gradient: [[R; 3]; 3],
    pub volume: R,
    pub elements: usize,
    pub reference_stationarity: f64,
    pub cphf_residual: f64,
}

/// The largest number of unique measured elements whose errors [`device_gradient`] propagates
/// exactly; above this threshold, deterministic seeded Rademacher Monte Carlo error propagation
/// is used with [`DEVICE_ERROR_SAMPLES`] probes in `O(m^4)` memory.
pub const DEVICE_ERROR_ELEMENTS: usize = 256;

/// Number of deterministic Rademacher probes used when `orbits.len() > DEVICE_ERROR_ELEMENTS`.
pub const DEVICE_ERROR_SAMPLES: usize = 32;

/// Spinor density matrices measured on a device, with the standard error of every element (`None`
/// when the device reports none: an exact circuit device).
pub struct MeasuredSpinorDensities<'a, R = f64> {
    pub one: &'a [Complex<R>],
    pub two: &'a [Complex<R>],
    pub one_error: Option<&'a [R]>,
    pub two_error: Option<&'a [R]>,
}

/// The Z-vector correction of a spinor device force.
pub struct SpinorDeviceCorrection<'a, R = f64> {
    pub z: &'a [R],
    pub z_covariance: Option<&'a [R]>,
    pub shifted: Vec<(usize, R, MeasuredSpinorDensities<'a, R>)>,
}

struct PreparedDevice<'a, R> {
    supercell: bool,
    m: usize,
    one: Vec<Complex<R>>,
    two: Vec<Complex<R>>,
    orbits: Vec<(bool, Vec<(usize, Complex<R>)>, R)>,
    z_covariance: Option<&'a [R]>,
    parameters: usize,
    shifted_by_param: Vec<(usize, Vec<Complex<R>>, Vec<Complex<R>>)>,
}

struct DeviceInputs<'a, R> {
    one_len: usize,
    two_len: usize,
    one_re_im: Box<dyn Fn(usize) -> Complex<R> + 'a>,
    two_re_im: Box<dyn Fn(usize) -> Complex<R> + 'a>,
    one_error: Option<&'a [R]>,
    two_error: Option<&'a [R]>,
    is_finite: bool,
}

fn check_device_setup<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    internal: bool,
    what: &str,
) -> Result<(bool, usize)> {
    require_analytic_forces(integrals)?;
    let supercell =
        integrals.kind() == mandacaru_molecular::periodic::paw::HamiltonianKind::PawSupercell;
    model.require_factorized_force(supercell)?;
    if supercell {
        mandacaru_molecular::periodic::paw::require_gap(reference)?;
        if internal {
            return Err(mandacaru_math::Error::Unsupported(
                "rigid rotations are not a symmetry of a crystal: the derivative of a PAW-LCAO \
                 supercell is Cartesian (internal=False)"
                    .into(),
            ));
        }
    }
    reference.require_unsplit(integrals, model, what)?;
    reference.require_lab_frame(model, what)?;
    let m = if model.spinor {
        model.orbital_indices.len()
    } else {
        model.m
    };
    Ok((supercell, m))
}

fn prepare_device_common<'a, R: MolecularReal>(
    supercell: bool,
    m: usize,
    base: &DeviceInputs<'a, R>,
    z: &'a [R],
    z_covariance: Option<&'a [R]>,
    shifted_circuits: &[(usize, R, DeviceInputs<'a, R>)],
) -> Result<PreparedDevice<'a, R>> {
    let (m2, m4) = (m * m, m.pow(4));
    let sized = |d: &DeviceInputs<'_, R>| {
        d.one_len == m2
            && d.two_len == m4
            && d.one_error.is_none_or(|e| e.len() == m2)
            && d.two_error.is_none_or(|e| e.len() == m4)
            && d.is_finite
    };
    let parameters = z.len();
    if !sized(base)
        || shifted_circuits
            .iter()
            .any(|(_, c, d)| !c.is_finite() || !sized(d))
    {
        return Err(invalid(
            "measured density matrices must be finite, m^2 and m^4, over the model's active orbitals",
        ));
    }
    if z.iter().any(|v| !v.is_finite())
        || shifted_circuits.iter().any(|(k, _, _)| *k >= parameters)
        || z_covariance.is_some_and(|cov| {
            cov.len() != parameters * parameters || cov.iter().any(|v| !v.is_finite())
        })
    {
        return Err(invalid(
            "the Z vector, its covariance (n x n) and the shifted circuits' parameters must be finite and agree",
        ));
    }
    let mut one: Vec<Complex<R>> = (0..m2).map(|k| (base.one_re_im)(k)).collect();
    let mut two: Vec<Complex<R>> = (0..m4).map(|k| (base.two_re_im)(k)).collect();
    let square = |e: Option<&[R]>, k: usize| e.map_or(R::constant(0.), |e| e[k] * e[k]);
    let mut var_one: Vec<R> = (0..m2).map(|k| square(base.one_error, k)).collect();
    let mut var_two: Vec<R> = (0..m4).map(|k| square(base.two_error, k)).collect();
    for (k_param, c, d) in shifted_circuits {
        let weight = z[*k_param] * *c;
        for k in 0..m2 {
            one[k] -= (d.one_re_im)(k) * weight;
            var_one[k] += weight * weight * square(d.one_error, k);
        }
        for k in 0..m4 {
            two[k] -= (d.two_re_im)(k) * weight;
            var_two[k] += weight * weight * square(d.two_error, k);
        }
    }
    let mut orbits: Vec<(bool, Vec<(usize, Complex<R>)>, R)> = Vec::new();
    for p in 0..m {
        for q in p..m {
            let variance = var_one[p * m + q];
            if variance > R::constant(0.) {
                let mut members = vec![p * m + q, q * m + p];
                members.dedup();
                let weights = members
                    .into_iter()
                    .map(|i| (i, Complex::<R>::new(R::constant(1.), R::constant(0.))))
                    .collect();
                orbits.push((false, weights, variance));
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
                    let variance = members
                        .iter()
                        .map(|&i| var_two[i])
                        .fold(R::ZERO, |a, b| a.larger(b));
                    if variance > R::constant(0.) {
                        let weights = members
                            .into_iter()
                            .map(|i| (i, Complex::<R>::new(R::constant(1.), R::constant(0.))))
                            .collect();
                        orbits.push((true, weights, variance));
                    }
                }
            }
        }
    }
    let z_covariance = z_covariance.filter(|cov| cov.iter().any(|v| *v != R::constant(0.)));
    let mut shifted_by_param = Vec::new();
    if let Some(cov) = z_covariance {
        for k in 0..parameters {
            if (0..parameters).all(|l| cov[k * parameters + l] == R::constant(0.)) {
                continue;
            }
            let mut d_one = vec![Complex::<R>::default(); m2];
            let mut d_two = vec![Complex::<R>::default(); m4];
            for (_, c, d) in shifted_circuits.iter().filter(|(j, _, _)| *j == k) {
                for idx in 0..m2 {
                    d_one[idx] += (d.one_re_im)(idx) * *c;
                }
                for idx in 0..m4 {
                    d_two[idx] += (d.two_re_im)(idx) * *c;
                }
            }
            shifted_by_param.push((k, d_one, d_two));
        }
    }
    Ok(PreparedDevice {
        supercell,
        m,
        one,
        two,
        orbits,
        z_covariance,
        parameters,
        shifted_by_param,
    })
}

fn prepare_device<'a, R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    base: &'a MeasuredDensities<'a, R>,
    correction: Option<&'a DeviceCorrection<'a, R>>,
    internal: bool,
    what: &str,
) -> Result<PreparedDevice<'a, R>> {
    let (supercell, m) = check_device_setup(integrals, reference, model, internal, what)?;
    let to_inputs = |d: &'a MeasuredDensities<'a, R>| DeviceInputs {
        one_len: d.one.len(),
        two_len: d.two.len(),
        one_re_im: Box::new(move |k| Complex::<R>::new(d.one[k], R::constant(0.))),
        two_re_im: Box::new(move |k| Complex::<R>::new(d.two[k], R::constant(0.))),
        one_error: d.one_error,
        two_error: d.two_error,
        is_finite: d.one.iter().chain(d.two).all(|v| v.is_finite()),
    };
    let no_shift: &[(usize, R, MeasuredDensities<'_, R>)] = &[];
    let (z, z_cov, shifted_slice) = match correction {
        Some(c) => (c.z, c.z_covariance, c.shifted.as_slice()),
        None => (&[][..], None, no_shift),
    };
    let shifted_inputs: Vec<_> = shifted_slice
        .iter()
        .map(|(k, c, d)| (*k, *c, to_inputs(d)))
        .collect();
    prepare_device_common(supercell, m, &to_inputs(base), z, z_cov, &shifted_inputs)
}

fn prepare_spinor_device<'a, R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    base: &'a MeasuredSpinorDensities<'a, R>,
    correction: Option<&'a SpinorDeviceCorrection<'a, R>>,
    internal: bool,
    what: &str,
) -> Result<PreparedDevice<'a, R>> {
    if !model.spinor {
        return Err(invalid(format!("{what} requires a spinor model")));
    }
    let (supercell, m) = check_device_setup(integrals, reference, model, internal, what)?;
    let to_inputs = |d: &'a MeasuredSpinorDensities<'a, R>| DeviceInputs {
        one_len: d.one.len(),
        two_len: d.two.len(),
        one_re_im: Box::new(move |k| d.one[k]),
        two_re_im: Box::new(move |k| d.two[k]),
        one_error: d.one_error,
        two_error: d.two_error,
        is_finite: d
            .one
            .iter()
            .chain(d.two)
            .all(|v| v.re.is_finite() && v.im.is_finite()),
    };
    let no_shift: &[(usize, R, MeasuredSpinorDensities<'_, R>)] = &[];
    let (z, z_cov, shifted_slice) = match correction {
        Some(c) => (c.z, c.z_covariance, c.shifted.as_slice()),
        None => (&[][..], None, no_shift),
    };
    let shifted_inputs: Vec<_> = shifted_slice
        .iter()
        .map(|(k, c, d)| (*k, *c, to_inputs(d)))
        .collect();
    prepare_device_common(supercell, m, &to_inputs(base), z, z_cov, &shifted_inputs)
}

fn next_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn propagate_device_error<R: MolecularReal>(
    m: usize,
    prep: &PreparedDevice<'_, R>,
    rows: usize,
    eval: &mut dyn FnMut(&[Complex<R>], &[Complex<R>]) -> Result<Vec<R>>,
) -> Result<(Vec<R>, Vec<R>)> {
    let (m2, m4) = (m * m, m.pow(4));
    let mut variance = vec![R::constant(0.); rows];
    let mut z_variance = vec![R::constant(0.); rows];
    let zero = if !prep.orbits.is_empty() || prep.z_covariance.is_some() {
        Some(eval(
            &vec![Complex::<R>::default(); m2],
            &vec![Complex::<R>::default(); m4],
        )?)
    } else {
        None
    };
    if let Some(zero) = &zero {
        if prep.orbits.len() <= DEVICE_ERROR_ELEMENTS {
            for (is_two, members, orbit_variance) in &prep.orbits {
                let (mut unit_one, mut unit_two) = (
                    vec![Complex::<R>::default(); m2],
                    vec![Complex::<R>::default(); m4],
                );
                for &(k, w) in members {
                    if *is_two {
                        unit_two[k] = w;
                    } else {
                        unit_one[k] = w;
                    }
                }
                let column = eval(&unit_one, &unit_two)?;
                for c in 0..rows {
                    let j = column[c] - zero[c];
                    variance[c] += j * j * *orbit_variance;
                }
            }
        } else if !prep.orbits.is_empty() {
            let mut rng = 0x517C_C1B7_2722_0A95u64;
            let (mut delta_one, mut delta_two) = (
                vec![Complex::<R>::default(); m2],
                vec![Complex::<R>::default(); m4],
            );
            for _ in 0..DEVICE_ERROR_SAMPLES {
                delta_one.fill(Complex::<R>::default());
                delta_two.fill(Complex::<R>::default());
                for (is_two, members, orbit_variance) in &prep.orbits {
                    let sign = if next_splitmix64(&mut rng) & 1 == 0 {
                        R::constant(1.)
                    } else {
                        -R::constant(1.)
                    };
                    let scale = sign * orbit_variance.root();
                    for &(k, w) in members {
                        if *is_two {
                            delta_two[k] += w * scale;
                        } else {
                            delta_one[k] += w * scale;
                        }
                    }
                }
                let sample = eval(&delta_one, &delta_two)?;
                for c in 0..rows {
                    let d = sample[c] - zero[c];
                    variance[c] += d * d;
                }
            }
            let inv = R::constant(1.) / R::constant(DEVICE_ERROR_SAMPLES as f64);
            for v in &mut variance {
                *v *= inv;
            }
        }
    }
    if let (Some(cov), Some(zero)) = (prep.z_covariance, &zero) {
        let mut sensitivity = vec![vec![R::constant(0.); rows]; prep.parameters];
        for (k, d_one, d_two) in &prep.shifted_by_param {
            let column = eval(d_one, d_two)?;
            for (g, (f, f0)) in sensitivity[*k].iter_mut().zip(column.iter().zip(zero)) {
                *g = -(*f - *f0);
            }
        }
        for (c, v) in z_variance.iter_mut().enumerate() {
            let mut sum = R::constant(0.);
            for k in 0..prep.parameters {
                for l in 0..prep.parameters {
                    sum += sensitivity[k][c] * cov[k * prep.parameters + l] * sensitivity[l][c];
                }
            }
            *v = sum.max(R::constant(0.));
        }
    }
    Ok((variance, z_variance))
}

fn relax_device_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    one: &[Complex<R>],
    two: &[Complex<R>],
) -> Result<variational_gradient::VariationalDensities<R>> {
    if model.spinor {
        match &model.bloch_orbitals {
            Some(bloch) => {
                model.require_reference_spinors(
                    "the analytic variational force of a spinor crystal",
                )?;
                let (one, two) = spinor_rdms_in_reference(reference, bloch, one, two)?;
                let canonical = reference.model(integrals)?;
                variational_gradient::relaxed_spinor_densities(
                    integrals, reference, &canonical, &one, &two,
                )
            }
            None => variational_gradient::relaxed_spinor_densities(
                integrals, reference, model, one, two,
            ),
        }
    } else if let Some(c_bloch) = &model.bloch_orbitals {
        let (one_lifted, two_lifted, canonical) =
            lift_bloch_rdms(integrals, reference, model, c_bloch, model.m, one, two)?;
        variational_gradient::relaxed_densities_lifted(
            integrals,
            reference,
            &canonical,
            &one_lifted,
            two_lifted.as_slice(),
        )
    } else {
        let one_re: Vec<R> = one.iter().map(|v| v.re).collect();
        let two_re: Vec<R> = two.iter().map(|v| v.re).collect();
        variational_gradient::relaxed_densities(integrals, reference, model, &one_re, &two_re)
    }
}

fn finish_device_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    prep: PreparedDevice<'_, R>,
    internal: bool,
) -> Result<DeviceGradient<R>> {
    let m = prep.m;
    integrals.context.run(|| {
        let ctx = &integrals.context;
        let projector = if internal {
            let q = rigid::internal(ctx, integrals.geometry.positions())?.matrix;
            Some(((&q * q.transpose()).map(R::constant), q.ncols()))
        } else {
            None
        };
        let project = |values: &[R]| -> Vec<R> {
            match &projector {
                Some((p, _)) => (p * nalgebra::DVector::from_column_slice(values))
                    .iter()
                    .copied()
                    .collect(),
                None => values.to_vec(),
            }
        };
        let mut prepared = PreparedForce::default();
        let mut force =
            |one: &[Complex<R>],
             two: &[Complex<R>]|
             -> Result<(Vec<R>, variational_gradient::VariationalDensities<R>)> {
                let mut relaxed = relax_device_densities(integrals, reference, model, one, two)?;
                let g = explicit_gradient(integrals, &mut relaxed, &mut prepared)?;
                let projected = if prep.supercell {
                    mandacaru_molecular::periodic::paw::per_cell(integrals, g.total.as_slice())?
                        .as_slice()
                        .to_vec()
                } else {
                    project(g.total.as_slice())
                };
                Ok((projected, relaxed))
            };
        let (total, relaxed) = force(&prep.one, &prep.two)?;
        let rows = total.len();
        let (variance, z_variance) =
            propagate_device_error(m, &prep, rows, &mut |one, two| Ok(force(one, two)?.0))?;
        let mut gradient = ctx.allocate::<R>(rows)?;
        gradient.as_mut_slice().copy_from_slice(&total);
        let mut error = ctx.allocate::<R>(rows)?;
        for (e, (v, vz)) in error
            .as_mut_slice()
            .iter_mut()
            .zip(variance.iter().zip(&z_variance))
        {
            *e = (*v + *vz).root();
        }
        let mut z_vector_error = ctx.allocate::<R>(rows)?;
        for (e, v) in z_vector_error.as_mut_slice().iter_mut().zip(&z_variance) {
            *e = v.root();
        }
        Ok(DeviceGradient {
            gradient,
            error,
            z_vector_error,
            elements: prep.orbits.len(),
            directions: projector.as_ref().map_or(rows, |(_, k)| *k),
            reference_stationarity: relaxed.stationarity.report(),
            cphf_residual: relaxed.cphf_residual.report(),
        })
    })
}

fn finish_device_stress<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    prep: PreparedDevice<'_, R>,
) -> Result<DeviceStress<R>> {
    if !prep.supercell {
        return Err(mandacaru_math::Error::Unsupported(
            "analytic crystal stress is only implemented for a PAW-LCAO supercell".into(),
        ));
    }
    let m = prep.m;
    integrals.context.run(|| {
        let mut prepared = PreparedForce::default();
        let mut eval_stress = |one: &[Complex<R>],
                               two: &[Complex<R>]|
         -> Result<(
            mandacaru_molecular::periodic::paw::SupercellStress<R>,
            variational_gradient::VariationalDensities<R>,
        )> {
            let mut relaxed = relax_device_densities(integrals, reference, model, one, two)?;
            let s = explicit_stress(integrals, &mut relaxed, &mut prepared)?;
            Ok((s, relaxed))
        };
        let (stress, relaxed) = eval_stress(&prep.one, &prep.two)?;
        let (variance, z_variance) = propagate_device_error(m, &prep, 6, &mut |one, two| {
            Ok(eval_stress(one, two)?.0.voigt().to_vec())
        })?;
        let error: [R; 6] = std::array::from_fn(|i| (variance[i] + z_variance[i]).root());
        let z_vector_error: [R; 6] = std::array::from_fn(|i| z_variance[i].root());
        Ok(DeviceStress {
            sigma: stress.voigt(),
            error,
            z_vector_error,
            gradient: stress.gradient,
            volume: stress.volume,
            elements: prep.orbits.len(),
            reference_stationarity: relaxed.stationarity.report(),
            cphf_residual: relaxed.cphf_residual.report(),
        })
    })
}

pub fn device_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    base: &MeasuredDensities<'_, R>,
    correction: Option<&DeviceCorrection<'_, R>>,
    internal: bool,
) -> Result<DeviceGradient<R>> {
    let prep = prepare_device(
        integrals,
        reference,
        model,
        base,
        correction,
        internal,
        "the device force",
    )?;
    finish_device_gradient(integrals, reference, model, prep, internal)
}

/// The analytic force of measured complex spinor density matrices and its statistical error.
pub fn spinor_device_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    base: &MeasuredSpinorDensities<'_, R>,
    correction: Option<&SpinorDeviceCorrection<'_, R>>,
    internal: bool,
) -> Result<DeviceGradient<R>> {
    let prep = prepare_spinor_device(
        integrals,
        reference,
        model,
        base,
        correction,
        internal,
        "the spinor device force",
    )?;
    finish_device_gradient(integrals, reference, model, prep, internal)
}

/// The analytic crystal stress of measured density matrices on a PAW-LCAO supercell and its
/// statistical error.
pub fn device_stress<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    base: &MeasuredDensities<'_, R>,
    correction: Option<&DeviceCorrection<'_, R>>,
) -> Result<DeviceStress<R>> {
    let prep = prepare_device(
        integrals,
        reference,
        model,
        base,
        correction,
        false,
        "the device stress",
    )?;
    finish_device_stress(integrals, reference, model, prep)
}

/// The analytic crystal stress of measured complex spinor density matrices on a PAW-LCAO
/// supercell and its statistical error.
pub fn spinor_device_stress<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    base: &MeasuredSpinorDensities<'_, R>,
    correction: Option<&SpinorDeviceCorrection<'_, R>>,
) -> Result<DeviceStress<R>> {
    let prep = prepare_spinor_device(
        integrals,
        reference,
        model,
        base,
        correction,
        false,
        "the spinor device stress",
    )?;
    finish_device_stress(integrals, reference, model, prep)
}
