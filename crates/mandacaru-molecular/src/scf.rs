//! RHF, UHF and complex spinor GHF with bounded Pulay DIIS and level shifting.
use super::periodic::momentum::BlochBasis;
use super::{
    invalid,
    transform::{self, Model},
    MolecularIntegrals,
};
use mandacaru_math::linalg::eigen;
use mandacaru_math::C64;
use mandacaru_math::{product, Reservation, Result};
use mandacaru_models::spin::SpinRep;
use nalgebra::{DMatrix, DVector};
use std::sync::{Arc, Mutex};

type Matrix = DMatrix<C64>;
/// The refusal of a mean-field request: an unknown method name or invalid controls.
const INVALID_SCF: &str = "invalid SCF method, occupation, iteration budget or tolerance";
#[derive(Clone, Debug)]
pub struct ScfOptions {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub diis: bool,
    pub guesses: usize,
    /// Project the density onto the molecule's point group at every iteration (`symmetrize`; see
    /// [`symmetrize`]). Off by default, so that every number of an unprojected run is unchanged;
    /// a route that does not project (a spinor or generalized state, a hybrid functional, a
    /// supercell, a PAW molecule) refuses it by name rather than ignoring it. The projected Fock
    /// matrix is diagonalized irrep by irrep ([`symmetrize::FockBlocking`]).
    pub symmetrize: bool,
}
impl Default for ScfOptions {
    fn default() -> Self {
        Self {
            max_iterations: 300,
            tolerance: 1e-9,
            diis: true,
            guesses: 3,
            symmetrize: false,
        }
    }
}
impl ScfOptions {
    /// An error naming `route` when `symmetrize` is set: the routes that never project call it,
    /// so the option is refused where it cannot be honored.
    pub(super) fn refuse_symmetrize(&self, route: &str) -> Result<()> {
        if self.symmetrize {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "SCF symmetrization (scf_options symmetrize=True) is refused: {route} does not \
                 project its density onto the point group"
            )));
        }
        Ok(())
    }
}
#[derive(Clone, Debug)]
pub struct Iteration {
    pub iteration: usize,
    pub energy: f64,
    pub delta: Option<f64>,
    pub residual: f64,
}
pub struct MeanField {
    /// The spin representation; [`SpinRep::name`] is the method name (`"rhf"`, `"uhf"`,
    /// `"ghf"`) that Kohn-Sham states share with Hartree-Fock ones (`functional` tells them apart).
    pub method: SpinRep,
    pub electronic_energy: f64,
    pub reference_energy: f64,
    pub converged: bool,
    pub iterations: Vec<Iteration>,
    pub particles: [usize; 2],
    pub energies: Vec<Vec<f64>>,
    pub coefficients: Vec<Matrix>,
    pub densities: Vec<Matrix>,
    /// Occupations (0 to 1 per spin orbital) of each channel's orbitals, in the order of
    /// `energies`: aufbau for Hartree-Fock, Fermi-Dirac for Kohn-Sham
    /// ([`super::occupation::fermi_dirac`]), which is exactly 0 or 1 on a gapped molecule.
    pub occupations: Vec<Vec<f64>>,
    /// Kohn-Sham: `-width S` of the occupations, in Hartree (0 when they are integer). The
    /// Mermin free energy, whose derivative the analytic forces are, is
    /// `electronic_energy + entropy_energy`.
    pub entropy_energy: f64,
    /// Kohn-Sham: the Fermi-Dirac width of the occupations, in Hartree.
    pub smearing_width: Option<f64>,
    /// Hartree by which an occupied level lies above an empty one when the Kohn-Sham state
    /// is not aufbau (a near-degenerate frontier off a symmetry axis); `None` when it is.
    pub aufbau_inversion: Option<f64>,
    pub natural_occupations: Vec<f64>,
    pub model_orbitals: Matrix,
    /// Why the degenerate clusters of `model_orbitals` could not be put into a deterministic
    /// frame ([`super::frame`]); a model or active space built on them refuses.
    pub(super) frame_error: Option<String>,
    model: Mutex<Option<Arc<Model>>>,
    pub kramers_pairing: f64,
    pub functional: Option<String>,
    pub hartree_energy: f64,
    pub xc_energy: f64,
    pub hubbard_energy: Option<f64>,
    pub hubbard: Option<Vec<crate::hubbard::MolecularHubbardReport>>,
    /// The point group the density was projected onto (`ScfOptions::symmetrize`); `None` when the
    /// SCF did not project. The one record of the group, which the run log reports.
    pub projection: Option<ProjectionGroup>,
    pub(crate) periodic_reference: Option<Arc<super::periodic::paw::PeriodicReference>>,
    _memory: Reservation,
}
pub(super) fn density(c: &Matrix, n: usize) -> Matrix {
    let occupied = c.columns(0, n);
    occupied * occupied.adjoint()
}
pub(super) fn hermitian(m: Matrix) -> Matrix {
    (&m + m.adjoint()) * C64::new(0.5, 0.)
}
pub(super) fn energy(d: &[Matrix], f: &[Matrix], h: &Matrix, method: SpinRep) -> f64 {
    let multiplier = if method == SpinRep::Restricted {
        1.
    } else {
        0.5
    };
    d.iter()
        .zip(f)
        .map(|(d, f)| {
            d.iter()
                .enumerate()
                .map(|(k, d)| {
                    let i = k % h.nrows();
                    let j = k / h.nrows();
                    (d * (h[(j, i)] + f[(j, i)])).re
                })
                .sum::<f64>()
        })
        .sum::<f64>()
        * multiplier
}
pub(super) fn jk(eri: &super::integrals::Eri, m: usize, d: &Matrix) -> (Matrix, Matrix) {
    // Collinear real densities stay in real arithmetic. No imaginary part
    // is discarded: genuinely complex and spinor densities use the complex
    // path below. Pair factors are intrinsically real in this engine.
    if d.iter().all(|v| v.im == 0.) {
        let (j, k) = real_jk(eri, m, &d.map(|v| v.re));
        return (j.map(|v| C64::new(v, 0.)), k.map(|v| C64::new(v, 0.)));
    }
    if let super::integrals::Eri::Augmented {
        base, correction, ..
    } = eri
    {
        let (mut j, mut k) = jk(base, m, d);
        for (weight, factor) in correction.iter() {
            let charge = factor.trace_with(d);
            factor.add_scaled(&mut j, charge * weight);
            factor.add_conjugate(d, &mut k, C64::new(weight, 0.));
        }
        return (j, k);
    }
    let mut j = Matrix::zeros(m, m);
    let mut k = Matrix::zeros(m, m);
    if let Some(rank) = eri.factor_count() {
        for column in 0..rank {
            let b = eri.factor(column).map(|v| C64::new(v, 0.));
            let weight = (0..m)
                .flat_map(|p| (0..m).map(move |q| (p, q)))
                .map(|(p, q)| d[(p, q)] * b[(q, p)])
                .sum::<C64>();
            j += &b * weight;
            k += &b * d * &b;
        }
        return (j, k);
    }
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    j[(p, q)] += d[(s, r)] * eri.value(p, r, q, s);
                    k[(p, q)] += d[(s, r)] * eri.value(p, r, s, q);
                }
            }
        }
    }
    (j, k)
}
pub(super) fn real_jk(
    eri: &super::integrals::Eri,
    m: usize,
    d: &DMatrix<f64>,
) -> (DMatrix<f64>, DMatrix<f64>) {
    use super::integrals::Eri;
    if let Eri::Augmented {
        base, correction, ..
    } = eri
    {
        let (mut j, mut k) = real_jk(base, m, d);
        for (weight, factor) in correction.iter() {
            let charge = factor.trace_with(d);
            factor.add_scaled(&mut j, charge * weight);
            factor.add_conjugate(d, &mut k, weight);
        }
        return (j, k);
    }
    let mut j = DMatrix::zeros(m, m);
    let mut k = DMatrix::zeros(m, m);
    if let Some(rank) = eri.factor_count() {
        for column in 0..rank {
            let b = eri.factor(column);
            let charge = (0..m)
                .flat_map(|p| (0..m).map(move |q| (p, q)))
                .map(|(p, q)| d[(p, q)] * b[(q, p)])
                .sum::<f64>();
            j += &b * charge;
            k += &b * d * &b;
        }
        return (j, k);
    }
    for p in 0..m {
        for q in 0..m {
            for r in 0..m {
                for s in 0..m {
                    j[(p, q)] += d[(s, r)] * eri.value(p, r, q, s);
                    k[(p, q)] += d[(s, r)] * eri.value(p, r, s, q);
                }
            }
        }
    }
    (j, k)
}
pub(super) fn fock(
    eri: &super::integrals::Eri,
    h: &Matrix,
    d: &[Matrix],
    method: SpinRep,
) -> Vec<Matrix> {
    let m = eri.m();
    if method == SpinRep::Restricted {
        let (j, k) = jk(eri, m, &d[0]);
        return vec![hermitian(h + j * C64::new(2., 0.) - k)];
    }
    if method == SpinRep::Unrestricted {
        let (j, k_a) = jk(eri, m, &d[0]);
        let (j_b, k_b) = jk(eri, m, &d[1]);
        return vec![hermitian(h + &j + &j_b - k_a), hermitian(h + j + j_b - k_b)];
    }
    let d = &d[0];
    let total = d.view((0, 0), (m, m)).into_owned() + d.view((m, m), (m, m));
    let (j, _) = jk(eri, m, &total);
    let mut f = h.clone();
    for alpha in 0..2 {
        for beta in 0..2 {
            let (_, exchange) = jk(eri, m, &d.view((alpha * m, beta * m), (m, m)).into_owned());
            for p in 0..m {
                for q in 0..m {
                    f[(alpha * m + p, beta * m + q)] -= exchange[(p, q)];
                    if alpha == beta {
                        f[(alpha * m + p, beta * m + q)] += j[(p, q)];
                    }
                }
            }
        }
    }
    vec![hermitian(f)]
}
pub(super) struct Diis {
    focks: Vec<Vec<Matrix>>,
    errors: Vec<Vec<Matrix>>,
}
impl Diis {
    pub(super) fn new() -> Self {
        Self {
            focks: vec![],
            errors: vec![],
        }
    }
    pub(super) fn extrapolate(&mut self, f: &[Matrix], d: &[Matrix]) -> Vec<Matrix> {
        let errors: Vec<_> = f.iter().zip(d).map(|(f, d)| f * d - d * f).collect();
        self.errors.push(errors);
        self.focks.push(f.to_vec());
        if self.focks.len() > 8 {
            self.focks.remove(0);
            self.errors.remove(0);
        }
        let n = self.focks.len();
        if n < 2 {
            return f.to_vec();
        }
        let mut b = DMatrix::<f64>::zeros(n + 1, n + 1);
        for i in 0..n {
            for j in 0..n {
                b[(i, j)] = self.errors[i]
                    .iter()
                    .zip(&self.errors[j])
                    .map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a.conj() * b).re).sum::<f64>())
                    .sum();
            }
            b[(i, n)] = -1.;
            b[(n, i)] = -1.;
        }
        let mut rhs = DVector::zeros(n + 1);
        rhs[n] = -1.;
        let Some(weights) = b.lu().solve(&rhs) else {
            return f.to_vec();
        };
        if weights.iter().any(|w| !w.is_finite() || w.abs() > 1e12) {
            return f.to_vec();
        }
        (0..f.len())
            .map(|spin| {
                self.focks
                    .iter()
                    .zip(weights.iter())
                    .map(|(f, w)| &f[spin] * C64::new(*w, 0.))
                    .fold(Matrix::zeros(f[spin].nrows(), f[spin].ncols()), |a, b| {
                        a + b
                    })
            })
            .collect()
    }
}
pub(super) struct Candidate {
    pub(super) energy: f64,
    pub(super) converged: bool,
    pub(super) history: Vec<Iteration>,
    pub(super) coefficients: Vec<Matrix>,
    pub(super) densities: Vec<Matrix>,
    pub(super) energies: Vec<Vec<f64>>,
    /// For RHF, the (occupied, empty) columns of an occupation that is not aufbau: an occupied
    /// orbital whose unshifted Fock energy lies above an empty one's by more than
    /// [`AUFBAU_TOLERANCE`]. Such a stationary point is not a minimum (a level shift can hold
    /// one), so the candidate is not converged.
    pub(super) unstable_pair: Option<(usize, usize)>,
    /// Occupations of each channel's columns when they are not aufbau (a Kohn-Sham ensemble of
    /// a degenerate shell); `None` for the aufbau determinant.
    pub(super) occupations: Option<Vec<Vec<f64>>>,
    /// Kohn-Sham: Hartree by which an occupied level lies above an empty one, when the state
    /// is not aufbau (kept and labeled, see `kohn_sham`); `None` for an aufbau state.
    pub(super) aufbau_inversion: Option<f64>,
    /// Kohn-Sham: `-width S` of the Fermi-Dirac occupations (0 for integer ones); the Mermin
    /// free energy is `energy + entropy`.
    pub(super) entropy: f64,
}
/// The density change below which two unconverged candidates are equally stationary, whatever
/// the tolerance asked: the rounding of a last SCF step.
const RESIDUAL_FLOOR: f64 = 1e-12;
impl Candidate {
    /// The largest density change of the last iteration: how far the run was from a fixed point
    /// when it stopped (infinite for a run that made no iteration).
    pub(super) fn final_residual(&self) -> f64 {
        self.history.last().map_or(f64::INFINITY, |i| i.residual)
    }
    /// Whether this candidate beats `best` among candidates of the same standing (the callers
    /// rank the standing first, converged above unconverged): converged ones by the lower free
    /// energy, `energy + entropy`, with a 1e-12 margin; unconverged ones, whose energy is that
    /// of an iterate still moving (one that oscillates can sit below a nearly stationary one),
    /// by the smaller final residual, a residual below `tolerance` (and below
    /// [`RESIDUAL_FLOOR`], the rounding of a last step) counting as that floor: two stationary
    /// points are not told apart by it, and the lower energy decides between them.
    pub(super) fn beats_at_equal_standing(&self, best: &Candidate, tolerance: f64) -> bool {
        if self.converged {
            self.energy + self.entropy < best.energy + best.entropy - 1e-12
        } else {
            let floor = tolerance.max(RESIDUAL_FLOOR);
            let (own, other) = (
                self.final_residual().max(floor),
                best.final_residual().max(floor),
            );
            own < other
                || (own == other && self.energy + self.entropy < best.energy + best.entropy - 1e-12)
        }
    }
    /// Whether this candidate replaces `best`: a converged candidate beats an unconverged one,
    /// then [`Self::beats_at_equal_standing`].
    pub(super) fn beats(&self, best: &Candidate, tolerance: f64) -> bool {
        (self.converged && !best.converged)
            || (self.converged == best.converged && self.beats_at_equal_standing(best, tolerance))
    }
}
/// The largest entry of the commutators `[F, D]` of each spin channel (orthonormal basis): the
/// orbital gradient, zero exactly at a stationary point. A small step (energy change and density
/// change) does not bound it, and an analytic force is first order in it, so convergence also
/// asks it to fall below the tolerance (owner decision 2026-11-09, "Add a stationarity test").
pub(super) fn stationarity(f: &[Matrix], d: &[Matrix]) -> f64 {
    f.iter()
        .zip(d)
        .flat_map(|(f, d)| (f * d - d * f).iter().map(|v| v.norm()).collect::<Vec<_>>())
        .fold(0f64, f64::max)
}
/// [`stationarity`] within the subspace a `projector` keeps: the commutator of the density with the
/// totally symmetric part of the Fock matrix. The Fock matrix of a projected density still breaks
/// the group by about 2.5e-10 (measured, 0.35 Angstrom water; the two-body integrals are the
/// suspect), a floor the full commutator of a projected density cannot go below; the symmetric part is what a symmetrized SCF is stationary in. Without a projector it
/// is [`stationarity`].
pub(super) fn stationarity_in(
    projector: Option<&Arc<DensityProjector>>,
    f: &[Matrix],
    d: &[Matrix],
) -> f64 {
    match projector {
        Some(projector) => {
            let symmetric: Vec<Matrix> = f.iter().map(|f| projector.project(f)).collect();
            stationarity(&symmetric, d)
        }
        None => stationarity(f, d),
    }
}
/// Hartree by which an occupied RHF orbital may lie above an empty one (a degenerate shell at
/// the Fermi level passes).
pub const AUFBAU_TOLERANCE: f64 = 1e-6;
/// The highest occupied and the lowest empty column of `c` by the diagonal of `f`, when the
/// first lies above the second by more than [`AUFBAU_TOLERANCE`].
fn non_aufbau(f: &Matrix, c: &Matrix, occupied: usize) -> Option<(usize, usize)> {
    let level = |j: usize| (c.column(j).adjoint() * f * c.column(j))[(0, 0)].re;
    let n = c.ncols();
    if occupied == 0 || occupied >= n {
        return None;
    }
    let (i, high) = (0..occupied)
        .map(|j| (j, level(j)))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let (a, low) = (occupied..n)
        .map(|j| (j, level(j)))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;
    (high > low + AUFBAU_TOLERANCE).then_some((i, a))
}
/// The SCF from the orbitals `c`. The first `settle` iterations take the level-shifted Fock
/// without DIIS ([`SETTLE_SHIFT`]; a restart off a saddle); DIIS then starts from an empty history.
/// With a `projector` every density the Fock matrix is built from is first projected onto the
/// point group. The residual is the change of the projected density, the stationarity is taken on
/// the totally symmetric part of the Fock matrix ([`stationarity_in`]), and a state whose own
/// density is not symmetric to the gate's tolerance (a partly filled degenerate shell) does not
/// converge. With `None` nothing changes.
fn iterate(
    integrals: &MolecularIntegrals,
    method: SpinRep,
    h: &Matrix,
    particles: [usize; 2],
    mut c: Vec<Matrix>,
    options: &ScfOptions,
    projector: Option<&Arc<DensityProjector>>,
    settle: usize,
) -> Result<Candidate> {
    let occupations = if method == SpinRep::Spinor {
        vec![particles.iter().sum()]
    } else if method == SpinRep::Restricted {
        vec![particles[0]]
    } else {
        particles.to_vec()
    };
    let project = |d: Vec<Matrix>| DensityProjector::project_all(projector, d);
    let mut d = project(
        c.iter()
            .zip(&occupations)
            .map(|(c, &n)| density(c, n))
            .collect(),
    );
    let mut previous = None;
    let mut converged = false;
    let mut history = Vec::new();
    let mut mixer = Diis::new();
    let mut shift = 0.;
    for iteration in 1..=options.max_iterations {
        let eri = integrals.eri()?;
        let f = {
            let _stage = integrals.context.stage("Fock build");
            fock(eri.as_ref(), h, &d, method)
        };
        let current = energy(&d, &f, h, method);
        if !current.is_finite() {
            return Err(mandacaru_math::Error::Kernel("nonfinite SCF energy".into()));
        }
        let settling = iteration <= settle;
        if settling {
            shift = SETTLE_SHIFT;
        } else if iteration == settle + 1 {
            shift = 0.;
        }
        if previous.is_some_and(|e| current > e + 1e-10) && shift == 0. {
            shift = 0.5;
        }
        let gradient = stationarity_in(projector, &f, &d);
        let mut effective = if options.diis && !settling {
            mixer.extrapolate(&f, &d)
        } else {
            f
        };
        for (f, d) in effective.iter_mut().zip(&d) {
            if shift > 0. {
                *f += (Matrix::identity(h.nrows(), h.nrows()) - d) * C64::new(shift, 0.);
            }
        }
        c = effective
            .into_iter()
            .map(|f| DensityProjector::diagonalize(projector, hermitian(f)).map(|(_, c)| c))
            .collect::<Result<_>>()?;
        let raw: Vec<_> = c
            .iter()
            .zip(&occupations)
            .map(|(c, &n)| density(c, n))
            .collect();
        let next = project(raw.clone());
        let residual = d
            .iter()
            .zip(&next)
            .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).norm()))
            .fold(0f64, f64::max);
        // How far the orbitals' own density is from the group (zero without a projector): a state
        // whose occupied space is not symmetric (a partly filled degenerate shell) is an ensemble
        // after the projection and must not be called converged. The two-body integrals keep
        // their symmetry only to about 1e-10 (measured), so the test is the gate's tolerance.
        let asymmetry = DensityProjector::asymmetry(&raw, &next);
        let delta = previous.map(|energy| current - energy);
        history.push(Iteration {
            iteration,
            energy: current,
            delta,
            residual,
        });
        d = next;
        previous = Some(current);
        if delta.is_some_and(|de: f64| de.abs() < options.tolerance)
            && residual < options.tolerance
            && gradient < options.tolerance
            && asymmetry < options.tolerance.max(symmetrize::SYMMETRIZE_TOLERANCE)
        {
            converged = true;
            break;
        }
    }
    let final_f = fock(integrals.eri()?.as_ref(), h, &d, method);
    let final_energy = energy(&d, &final_f, h, method);
    let unstable_pair = if method == SpinRep::Restricted {
        non_aufbau(&final_f[0], &c[0], occupations[0])
    } else {
        None
    };
    converged &= unstable_pair.is_none();
    let mut energies = Vec::new();
    for (spin, f) in final_f.into_iter().enumerate() {
        let (eps, canonical) = DensityProjector::diagonalize(projector, f)?;
        energies.push(eps);
        if method != SpinRep::Restricted {
            c[spin] = canonical;
        }
    }
    Ok(Candidate {
        energy: final_energy,
        converged,
        history,
        coefficients: c,
        densities: d,
        energies,
        unstable_pair,
        occupations: None,
        aufbau_inversion: None,
        entropy: 0.,
    })
}
mod stability;
mod symmetrize;
use stability::{
    follow_instabilities, lowest_mode, second_order_descent, HESSIAN_TOLERANCE, SETTLE_ITERATIONS,
    SETTLE_SHIFT,
};
pub use stability::{OrbitalHessian, DENSE_HESSIAN_LIMIT, STABILITY_TOLERANCE};
pub(crate) use symmetrize::DensityProjector;
pub use symmetrize::{FockBlocking, ProjectionGroup, SYMMETRIZE_TOLERANCE};

impl MolecularIntegrals {
    /// The orbital Hessian ([`OrbitalHessian`]) of a Hartree-Fock `state` (RHF, UHF or GHF);
    /// `None` for a Kohn-Sham state or a determinant without rotations. The Hessian is never
    /// constrained: for a state whose density was projected onto the point group
    /// ([`MeanField::projection`]) it is the Hessian of the full space, whose lowest root can be
    /// negative (the symmetric state is then a saddle that a mirror-breaking rotation lowers).
    pub fn orbital_hessian(&self, state: &MeanField) -> Result<Option<OrbitalHessian>> {
        if state.functional.is_some() {
            return Ok(None);
        }
        OrbitalHessian::new(
            self.eri()?,
            &self.core_operator(state.method)?,
            state.method,
            &state.densities,
            state.particles,
        )
    }
    /// The lowest root (Hartree) of the orbital Hessian of a Hartree-Fock `state`: negative for a
    /// saddle; `None` for a Kohn-Sham state or no rotation. Raises when the root solve is not
    /// shown converged. As for [`Self::orbital_hessian`], a projected state reports the root of
    /// the full space, which can be negative where the symmetric state is a saddle.
    pub fn stability(&self, state: &MeanField) -> Result<Option<f64>> {
        let Some(hessian) = self.orbital_hessian(state)? else {
            return Ok(None);
        };
        let Some(root) = mandacaru_math::davidson::lowest_root(
            &hessian,
            DENSE_HESSIAN_LIMIT,
            HESSIAN_TOLERANCE,
        )?
        else {
            return Ok(None);
        };
        if !root.converged {
            return Err(mandacaru_math::Error::Kernel(
                "the lowest root of the orbital Hessian did not converge: the state's stability is not shown".into(),
            ));
        }
        Ok(Some(root.value))
    }
    /// The core operator of `method` in the orthonormal frame (two-component spin-orbit included
    /// for GHF on a spin-orbit PAW dataset).
    pub(super) fn core_operator(&self, method: SpinRep) -> Result<Matrix> {
        let m = self.m();
        let spatial = Matrix::from_fn(m, m, |i, j| C64::new(self.one.as_slice()[i * m + j], 0.));
        if method != SpinRep::Spinor {
            return Ok(spatial);
        }
        let mut h = Matrix::from_fn(2 * m, 2 * m, |i, j| {
            if i / m == j / m {
                spatial[(i % m, j % m)]
            } else {
                C64::default()
            }
        });
        if let Some(spin_orbit) = super::spinor_dft::spin_orbit_term(self)? {
            if spin_orbit.shape() != (2 * m, 2 * m) {
                return Err(invalid("spin-orbit matrix must be (2m, 2m)"));
            }
            h += spin_orbit;
        }
        Ok(h)
    }
}

/// `c` with columns `i` and `a` rotated into each other by `angle` (radians).
fn rotated(c: &Matrix, i: usize, a: usize, angle: f64) -> Matrix {
    let mut out = c.clone();
    let (cos, sin) = (angle.cos(), angle.sin());
    for k in 0..c.nrows() {
        out[(k, i)] = c[(k, i)] * cos + c[(k, a)] * sin;
        out[(k, a)] = -c[(k, i)] * sin + c[(k, a)] * cos;
    }
    out
}
fn collinear(ca: &Matrix, cb: &Matrix, particles: [usize; 2]) -> Matrix {
    let m = ca.nrows();
    let mut out = Matrix::zeros(2 * m, 2 * m);
    let mut column = 0;
    for occupied in [true, false] {
        for (spin, (c, &n)) in [ca, cb].into_iter().zip(&particles).enumerate() {
            let range = if occupied { 0..n } else { n..m };
            for j in range {
                for i in 0..m {
                    out[(spin * m + i, column)] = c[(i, j)];
                }
                column += 1;
            }
        }
    }
    out
}
impl MolecularIntegrals {
    /// Follow the same collinear stationary state under a small geometry
    /// displacement. The old orthonormal orbitals are a starting guess;
    /// Fock matrices and convergence tests use the new integrals throughout.
    pub fn continue_mean_field(
        &self,
        previous: &MeanField,
        options: &ScfOptions,
    ) -> Result<MeanField> {
        let m = self.m();
        let method = previous.method;
        let channels = if method == SpinRep::Restricted { 1 } else { 2 };
        if method == SpinRep::Spinor
            || previous.functional.is_some()
            || !previous.converged
            || previous.coefficients.len() != channels
            || previous.particles.iter().any(|p| *p > m)
            || options.max_iterations == 0
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
            || previous.coefficients.iter().any(|c| {
                c.shape() != (m, m)
                    || c.iter().any(|v| !v.re.is_finite() || !v.im.is_finite())
                    || (c.adjoint() * c - Matrix::identity(m, m))
                        .iter()
                        .any(|v| v.norm() > 1e-8)
            })
        {
            return Err(invalid("SCF continuation needs a converged collinear HF frame with matching orthonormal orbitals and valid controls"));
        }
        self.require_hartree_fock_core()?;
        self.require_no_supercell_hubbard()?;
        self.context.run(|| {
            // Factorization and SCF mixing do not run simultaneously. Release
            // the factorization's FFT/column scratch before reserving DIIS
            // workspace, rather than charging both peaks at the same time.
            self.eri()?;
            let workspace = self.context.reserve(
                product(&[2 * m, 2 * m, 16, 160])?
                    .checked_add(product(&[options.max_iterations, 128, 4])?)
                    .ok_or(mandacaru_math::Error::Overflow)?,
            )?;
            let h = Matrix::from_fn(m, m, |i, j| C64::new(self.one.as_slice()[i * m + j], 0.));
            let projector = self.density_projector(method, options)?;
            let mut candidate = iterate(
                self,
                method,
                &h,
                previous.particles,
                previous.coefficients.clone(),
                options,
                projector.as_ref(),
                0,
            )?;
            // The same state is followed, never left for another: a continuation that lands on a
            // saddle, or whose stability is not shown, is reported not converged.
            if candidate.converged {
                let shown = lowest_mode(
                    self.eri()?,
                    &h,
                    method,
                    &candidate.densities,
                    previous.particles,
                    projector.as_ref(),
                )?
                .is_none_or(|(_, root)| root.converged && root.value >= -STABILITY_TOLERANCE);
                candidate.converged = shown;
            }
            self.finish(
                method,
                previous.particles,
                options,
                candidate,
                workspace,
                None,
                None,
                projector.as_ref(),
            )
        })
    }
    pub fn mean_field(
        &self,
        method: &str,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<MeanField> {
        self.context.run(|| {
            let method = SpinRep::parse(method).ok_or_else(|| invalid(INVALID_SCF))?;
            self.mean_field_inner(method, particles, options)
        })
    }
    /// Generalized Hartree-Fock (`method="ghf"`) from a noncollinear start: one moment vector per
    /// atom (Bohr magneton). Collinear UHF runs first with the moments' lengths (using the scalar
    /// core operator), each Loewdin function's share of the spin density is rotated onto its atom's
    /// direction to form a `2m x 2m` spinor density, and GHF starts from the orbitals of its Fock
    /// matrix. Collinear methods (`rhf`, `uhf`) are rejected as invalid input.
    pub fn mean_field_noncollinear(
        &self,
        method: &str,
        charge: i32,
        moments: &[[f64; 3]],
        electrons: Option<usize>,
        options: &ScfOptions,
    ) -> Result<MeanField> {
        self.context.run(|| {
            let rep = SpinRep::parse(method).ok_or_else(|| invalid(INVALID_SCF))?;
            if rep != SpinRep::Spinor {
                return Err(invalid(format!(
                    "noncollinear initial moments (one vector per atom) require method='ghf', \
                     not '{}'",
                    method
                )));
            }
            options.refuse_symmetrize("generalized Hartree-Fock")?;
            self.require_hartree_fock_core()?;
            self.require_no_supercell_hubbard()?;
            let lengths = self.validate_moment_vectors(moments)?;
            let particles = self.particles_from_moments(charge, &lengths, electrons)?;
            let uhf =
                self.mean_field_inner_with(SpinRep::Unrestricted, particles, options, true, None)?;
            let start_density = self.rotate_collinear_density_to_spinor(
                &uhf.densities[0],
                &uhf.densities[1],
                moments,
                &lengths,
            );
            let h = self.core_operator(SpinRep::Spinor)?;
            let f = fock(self.eri()?.as_ref(), &h, &[start_density], SpinRep::Spinor).remove(0);
            let (_, c) = eigen(hermitian(f))?;
            self.mean_field_inner_with(
                SpinRep::Spinor,
                particles,
                options,
                false,
                Some(vec![vec![c]]),
            )
        })
    }
    fn mean_field_inner(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<MeanField> {
        self.mean_field_inner_with(method, particles, options, false, None)
    }
    fn mean_field_inner_with(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        allow_scalar_so_guess: bool,
        custom_starts: Option<Vec<Vec<Matrix>>>,
    ) -> Result<MeanField> {
        let m = self.m();
        let ctx = &self.context;
        if particles.iter().any(|n| *n > m)
            || (method == SpinRep::Restricted && particles[0] != particles[1])
            || options.max_iterations == 0
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
        {
            return Err(invalid(INVALID_SCF));
        }
        self.require_hartree_fock_core()?;
        self.require_no_supercell_hubbard()?;
        let has_spin_orbit = self.has_spin_orbit();
        if !allow_scalar_so_guess && method != SpinRep::Spinor && has_spin_orbit {
            return Err(mandacaru_math::Error::Unsupported(
                "spin-collinear Hartree-Fock of a molecule with spin-orbit datasets is not \
                 available: use generalized Hartree-Fock (ghf), a variational solver, or \
                 spinor Kohn-Sham (spinor_kohn_sham)"
                    .into(),
            ));
        }
        // Refused (or built) before the integrals: a request the projection cannot serve costs
        // nothing.
        let projector = self.density_projector(method, options)?;
        let projector = projector.as_ref();
        self.eri()?;
        let workspace = ctx.reserve(
            product(&[2 * m, 2 * m, 16, 160])?
                .checked_add(product(&[options.max_iterations, 128, 4])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let h = self.core_operator(method)?;
        let starts = if let Some(custom) = custom_starts {
            custom
        } else {
            let (_, core) = eigen(h.clone())?;
            let mut starts = vec![if method == SpinRep::Unrestricted {
                vec![core.clone(), core.clone()]
            } else {
                vec![core.clone()]
            }];
            if options.guesses >= 2 {
                if method == SpinRep::Unrestricted {
                    let da = density(&core, particles[0]);
                    let db = density(&core, particles[1]);
                    let f = fock(self.eri()?.as_ref(), &h, &[da, db], SpinRep::Unrestricted);
                    let mut spin_starts = Vec::with_capacity(2);
                    for f_s in f {
                        let (_, c) = eigen(hermitian((&h + f_s) * C64::new(0.5, 0.)))?;
                        spin_starts.push(c);
                    }
                    starts.push(spin_starts);
                } else {
                    let d = density(
                        &core,
                        if method == SpinRep::Restricted {
                            particles[0]
                        } else {
                            particles.iter().sum()
                        },
                    );
                    let f = fock(self.eri()?.as_ref(), &h, &[d], method).remove(0);
                    let (_, c) = eigen(hermitian((&h + f) * C64::new(0.5, 0.)))?;
                    starts.push(vec![c]);
                }
            }
            if method == SpinRep::Unrestricted
                && options.guesses >= 3
                && particles[0] == particles[1]
                && particles[0] > 0
                && particles[0] < m
            {
                let i = particles[0] - 1;
                let a = particles[0];
                let mut ca = core.clone();
                let mut cb = core.clone();
                for k in 0..m {
                    ca[(k, i)] = core[(k, i)] * 0.3f64.cos() + core[(k, a)] * 0.3f64.sin();
                    ca[(k, a)] = -core[(k, i)] * 0.3f64.sin() + core[(k, a)] * 0.3f64.cos();
                    cb[(k, i)] = core[(k, i)] * 0.3f64.cos() - core[(k, a)] * 0.3f64.sin();
                    cb[(k, a)] = core[(k, i)] * 0.3f64.sin() + core[(k, a)] * 0.3f64.cos();
                }
                starts.push(vec![ca, cb]);
            }
            if method == SpinRep::Spinor && options.guesses >= 3 && !has_spin_orbit {
                let uhf = self.mean_field_inner(SpinRep::Unrestricted, particles, options)?;
                starts.push(vec![collinear(
                    &uhf.coefficients[0],
                    &uhf.coefficients[1],
                    particles,
                )]);
            }
            starts
        };
        // A converged candidate beats an unconverged one; then the lower energy wins among the
        // converged and the smaller final residual among the unconverged (`Candidate::beats`).
        let better = |candidate: &Candidate, best: Option<&Candidate>| {
            best.is_none_or(|best| candidate.beats(best, options.tolerance))
        };
        let mut best: Option<Candidate> = None;
        let mut restarts = Vec::new();
        for start in &starts {
            let candidate = iterate(
                self,
                method,
                &h,
                particles,
                start.clone(),
                options,
                projector,
                0,
            )?;
            // A non-aufbau RHF stationary point (held by the level shift) is a saddle: restart
            // once from it with the offending pair mixed, the same 0.3 rad the UHF start uses,
            // and the shift off. The selector keeps whichever is lower and converged.
            if let Some((i, a)) = candidate.unstable_pair {
                restarts.push(vec![rotated(&candidate.coefficients[0], i, a, 0.3)]);
            }
            if better(&candidate, best.as_ref()) {
                best = Some(candidate);
            }
        }
        for start in restarts {
            let candidate = iterate(self, method, &h, particles, start, options, projector, 0)?;
            if better(&candidate, best.as_ref()) {
                best = Some(candidate);
            }
        }
        if !best.as_ref().is_some_and(|b| b.converged) {
            for start in starts.into_iter().rev() {
                let candidate = iterate(
                    self,
                    method,
                    &h,
                    particles,
                    start,
                    options,
                    projector,
                    SETTLE_ITERATIONS,
                )?;
                if better(&candidate, best.as_ref()) {
                    best = Some(candidate);
                }
            }
            let current = best
                .take()
                .ok_or_else(|| invalid("SCF requires at least one start"))?;
            if !current.converged {
                let second = second_order_descent(
                    self,
                    method,
                    &h,
                    particles,
                    options,
                    projector,
                    current.coefficients.clone(),
                )?;
                best = Some(if better(&second, Some(&current)) {
                    second
                } else {
                    current
                });
            } else {
                best = Some(current);
            }
        }
        let best = best.ok_or_else(|| invalid("SCF requires at least one start"))?;
        let best = follow_instabilities(self, method, &h, particles, options, projector, best)?;
        self.finish(
            method, particles, options, best, workspace, None, None, projector,
        )
    }
    /// The state of the converged `best`. A `projector` (the projected run's) diagonalizes the
    /// density of the natural orbitals as it did the Fock matrices, and its record of the run
    /// becomes the state's [`MeanField::projection`].
    pub(super) fn finish(
        &self,
        method: SpinRep,
        particles: [usize; 2],
        options: &ScfOptions,
        best: Candidate,
        mut workspace: Reservation,
        xc: Option<(&str, f64, f64)>,
        hubbard: Option<(f64, Vec<crate::hubbard::MolecularHubbardReport>)>,
        projector: Option<&Arc<DensityProjector>>,
    ) -> Result<MeanField> {
        let m = self.m();
        let h = self.core_operator(method)?;
        let mut natural_occupations = vec![];
        let model_orbitals = if method == SpinRep::Unrestricted {
            let (mut occupations, c) =
                DensityProjector::diagonalize(projector, &best.densities[0] + &best.densities[1])?;
            occupations.reverse();
            natural_occupations = occupations;
            Matrix::from_fn(m, m, |i, j| c[(i, m - 1 - j)])
        } else if method == SpinRep::Spinor {
            Matrix::from_fn(2 * m, 2 * m, |i, j| {
                best.coefficients[0][(i, if j < m { 2 * j } else { 2 * (j - m) + 1 })]
            })
        } else {
            best.coefficients[0].clone()
        };
        let reference_energy = if method == SpinRep::Unrestricted && xc.is_none() {
            let d = vec![
                density(&model_orbitals, particles[0]),
                density(&model_orbitals, particles[1]),
            ];
            energy(&d, &fock(self.eri()?.as_ref(), &h, &d, method), &h, method)
        } else {
            best.energy
        };
        let model_particles = if method == SpinRep::Spinor {
            let n: usize = particles.iter().sum();
            [n.div_ceil(2), n / 2]
        } else {
            particles
        };
        let kramers_pairing = if method == SpinRep::Spinor {
            (0..particles.iter().sum::<usize>() / 2)
                .map(|i| best.energies[0][2 * i + 1] - best.energies[0][2 * i])
                .fold(0f64, f64::max)
        } else {
            0.
        };
        let occupations = match &best.occupations {
            Some(occupations) => occupations.clone(),
            None => {
                let filled: Vec<usize> = match method {
                    SpinRep::Spinor => vec![particles.iter().sum()],
                    SpinRep::Restricted => vec![particles[0]],
                    SpinRep::Unrestricted => particles.to_vec(),
                };
                best.energies
                    .iter()
                    .zip(filled)
                    .map(|(levels, n)| super::occupation::aufbau(levels.len(), n))
                    .collect()
            }
        };
        workspace.shrink_to(
            product(&[2 * m, 2 * m, 16, 24])?
                .checked_add(product(&[options.max_iterations, 128])?)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let mut state = MeanField {
            method,
            electronic_energy: best.energy,
            reference_energy,
            converged: best.converged,
            iterations: best.history,
            particles: model_particles,
            energies: best.energies,
            coefficients: best.coefficients,
            densities: best.densities,
            occupations,
            aufbau_inversion: best.aufbau_inversion,
            entropy_energy: best.entropy,
            smearing_width: None,
            natural_occupations,
            model_orbitals,
            frame_error: None,
            model: Mutex::new(None),
            kramers_pairing,
            functional: xc.map(|v| v.0.to_string()),
            hartree_energy: xc.map_or(0., |v| v.1),
            xc_energy: xc.map_or(0., |v| v.2),
            hubbard_energy: hubbard.as_ref().map(|v| v.0),
            hubbard: hubbard.map(|v| v.1),
            projection: projector.map(|projector| projector.record()),
            periodic_reference: None,
            _memory: workspace,
        };
        state.fix_frame(self)?;
        Ok(state)
    }
}

impl MolecularIntegrals {
    pub(crate) fn require_no_supercell_hubbard(&self) -> Result<()> {
        if self
            .paw_supercell
            .as_ref()
            .is_some_and(|s| s.setup.hubbard.is_some())
        {
            return Err(mandacaru_math::Error::Unsupported(
                "DFT+U is a Kohn-Sham correction: Hartree-Fock on a PAW-LCAO supercell with \
                 hubbard_u is not defined"
                    .into(),
            ));
        }
        Ok(())
    }
    /// Electronic Hartree-Fock energy of orthonormal-frame spin densities,
    /// which need not be idempotent. Nuclear repulsion is not included.
    pub fn hartree_fock_energy(&self, method: SpinRep, d: &[Matrix]) -> Result<f64> {
        let (h, f) = self.hartree_fock_operators(method, d)?;
        Ok(energy(d, &f, &h, method))
    }
    /// The core operator and the Fock matrices (one per spin channel) of
    /// orthonormal-frame densities, for the collinear methods.
    pub(super) fn hartree_fock_operators(
        &self,
        method: SpinRep,
        d: &[Matrix],
    ) -> Result<(Matrix, Vec<Matrix>)> {
        let m = self.m();
        let channels = if method == SpinRep::Restricted { 1 } else { 2 };
        // A spinor (`ghf`) density is one `2m x 2m` matrix over the two-component basis.
        let spinor = method == SpinRep::Spinor;
        if spinor && (d.len() != 1 || d[0].shape() != (2 * m, 2 * m)) {
            return Err(invalid(
                "spinor Hartree-Fock needs one 2m x 2m density in the molecular basis",
            ));
        }
        if !spinor && (d.len() != channels || d.iter().any(|d| d.shape() != (m, m))) {
            return Err(invalid(
                "Hartree-Fock energy needs collinear spin densities in the molecular basis",
            ));
        }
        let h = self.core_operator(method)?;
        let f = fock(self.eri()?.as_ref(), &h, d, method);
        Ok((h, f))
    }
}
impl MeanField {
    /// How the state occupies its orbitals, as the run log writes it: `aufbau` (every
    /// occupation 0 or 1), `fractional (Fermi-Dirac, width W Ha, -TS X Ha)` (a Kohn-Sham state
    /// with a degenerate or nearly degenerate frontier), or `not aufbau (inversion X Ha)` when
    /// a level holds more than one below it, `X` Hartree lower (a state a level shift held).
    pub fn occupation_label(&self) -> String {
        match (self.is_ensemble(), self.aufbau_inversion) {
            (_, Some(inversion)) => format!("not aufbau (inversion {inversion:.3e} Ha)"),
            (true, None) => format!(
                "fractional (Fermi-Dirac, width {:.1e} Ha, -TS {:.3e} Ha)",
                self.smearing_width.unwrap_or(0.),
                self.entropy_energy
            ),
            (false, None) => "aufbau".into(),
        }
    }
    /// The electronic Mermin free energy `E - width S` (Hartree; `electronic_energy` when the
    /// occupations are integer).
    pub fn free_energy(&self) -> f64 {
        self.electronic_energy + self.entropy_energy
    }
    /// The total Mermin free energy, nuclear repulsion included (Hartree).
    pub fn total_free_energy(&self, integrals: &MolecularIntegrals) -> f64 {
        self.free_energy() + integrals.nuclear_for(self.particles[0] + self.particles[1])
    }
    /// Whether some occupation is fractional (Fermi-Dirac occupations of a degenerate or nearly
    /// degenerate frontier) rather than a determinant's 0 or 1.
    pub fn is_ensemble(&self) -> bool {
        !self
            .occupations
            .iter()
            .all(|o| super::occupation::is_integer(o))
    }
    /// An error for a consumer that needs a determinant (`what` names it) when the state is an
    /// ensemble; `Ok` otherwise.
    pub fn require_determinant(&self, what: &str) -> Result<()> {
        if self.is_ensemble() {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "{what} needs an integer-occupation reference, and this Kohn-Sham state has \
                 fractional occupations (a degenerate or nearly degenerate frontier shell, \
                 Fermi-Dirac with one Fermi level per spin); request the spin state explicitly \
                 instead: initial magnetic moments or unrestricted=True"
            )));
        }
        Ok(())
    }
    /// Electrons per orbital of each channel, in the order of `energies`: 0 to 2 for a
    /// spin-restricted channel, 0 to 1 otherwise (the ASE convention).
    pub fn occupation_numbers(&self) -> Vec<Vec<f64>> {
        let degeneracy = if self.method == SpinRep::Restricted {
            2.
        } else {
            1.
        };
        self.occupations
            .iter()
            .map(|o| o.iter().map(|f| degeneracy * f).collect())
            .collect()
    }
    pub fn has_model(&self) -> bool {
        self.model
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }
    /// The one- and two-body tensors of the model over `orbitals` (columns over the orthonormal
    /// frame; spin-blocked rows for a spinor reference). `bloch` describes Bloch `orbitals`: the
    /// two-body elements their crystal momenta forbid are not computed.
    pub(super) fn model_tensors(
        &self,
        integrals: &MolecularIntegrals,
        orbitals: &Matrix,
        bloch: Option<&BlochBasis>,
    ) -> Result<(mandacaru_math::Buffer<C64>, crate::two_body::TwoBody)> {
        let ctx = &integrals.context;
        let m = integrals.m();
        let n = orbitals.ncols();
        let eri = integrals.eri()?;
        let h = integrals.core_operator(self.method)?;
        let transformed = orbitals.adjoint() * h * orbitals;
        let mut one = ctx.allocate::<C64>(product(&[n, n])?)?;
        for i in 0..n {
            for j in 0..n {
                one.as_mut_slice()[i * n + j] = transformed[(i, j)];
            }
        }
        let two = if self.method == SpinRep::Spinor {
            let momentum = bloch.map(|b| b.blocks(orbitals)).transpose()?;
            let mut out = ctx.allocate::<C64>(product(&[n, n, n, n])?)?;
            for alpha in 0..2 {
                for beta in 0..2 {
                    let ca = orbitals.rows(alpha * m, m).into_owned();
                    let cb = orbitals.rows(beta * m, m).into_owned();
                    let coefficients = [&ca, &cb, &ca, &cb];
                    let block = match &momentum {
                        Some(blocks) => transform::four_in_blocks(ctx, &eri, coefficients, blocks)?,
                        None => transform::four(ctx, &eri, coefficients)?,
                    };
                    for (a, b) in out.as_mut_slice().iter_mut().zip(block.as_slice()) {
                        *a += b;
                    }
                }
            }
            crate::two_body::TwoBody::from_dense(n, out)?
        } else {
            match bloch {
                Some(bloch) => bloch.two_electron(ctx, &eri, orbitals)?,
                None => transform::two_electron(ctx, &eri, orbitals)?,
            }
        };
        Ok((one, two))
    }
    pub(super) fn build_model_from_orbitals(
        &self,
        integrals: &MolecularIntegrals,
        orbitals: &Matrix,
        bloch: Option<&BlochBasis>,
    ) -> Result<Model> {
        let ctx = &integrals.context;
        let n = orbitals.ncols();
        let (one, two) = self.model_tensors(integrals, orbitals, bloch)?;
        let n_spatial = if self.method == SpinRep::Spinor {
            n / 2
        } else {
            n
        };
        let mut model = Model::with_two(
            ctx,
            n_spatial,
            self.particles,
            one,
            two,
            integrals.nuclear_for(self.particles[0] + self.particles[1]),
            self.method == SpinRep::Spinor,
        )?;
        model.exchange_madelung = integrals.exchange_madelung()?;
        Ok(model)
    }

    pub fn model(&self, integrals: &MolecularIntegrals) -> Result<Arc<Model>> {
        integrals.require_hartree_fock_core()?;
        self.require_frame()?;
        let mut cache = self.model.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(model) = cache.as_ref() {
            return Ok(model.clone());
        }
        let model = self.build_model_from_orbitals(integrals, &self.model_orbitals, None)?;
        let model = Arc::new(model);
        *cache = Some(model.clone());
        Ok(model)
    }
}

impl MeanField {
    /// The state vector of this reference in its model frame under `mapping`: the reference
    /// determinant of a restricted state; for an unrestricted one, every determinant of the
    /// `2m` model spin orbitals weighted by the product of the two spins' overlap determinants
    /// with the occupied spin orbitals.
    pub fn reference_state(
        &self,
        integrals: &MolecularIntegrals,
        mapping: &str,
    ) -> Result<mandacaru_math::Buffer<C64>> {
        let m = integrals.m();
        let particles = self.particles;
        let encoding = mandacaru_algebra::Encoding::new(mapping, 2 * m, particles)?;
        let mut state = integrals.context.allocate::<C64>(
            1usize
                .checked_shl(encoding.n_qubits() as u32)
                .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        if self.method != SpinRep::Unrestricted {
            state.as_mut_slice()[encoding.reference() as usize] = C64::new(1., 0.);
            return Ok(state);
        }
        let occupation_encoding =
            mandacaru_algebra::Encoding::new("jordan_wigner", 2 * m, particles)?;
        let basis = mandacaru_algebra::Basis::new(&integrals.context, &occupation_encoding, true)?;
        let rotations: Vec<_> = self
            .coefficients
            .iter()
            .map(|c| self.model_orbitals.adjoint() * c)
            .collect();
        for &occupation in basis.indices.as_slice() {
            let mut amplitude = C64::new(1., 0.);
            for spin in 0..2 {
                let occupied: Vec<_> = (0..m)
                    .filter(|&i| occupation & (1u64 << (2 * m - 1 - spin * m - i)) != 0)
                    .collect();
                let determinant =
                    nalgebra::DMatrix::from_fn(particles[spin], particles[spin], |i, j| {
                        rotations[spin][(occupied[i], j)]
                    })
                    .determinant();
                amplitude *= determinant;
            }
            state.as_mut_slice()[encoding.encode(occupation) as usize] = amplitude;
        }
        Ok(state)
    }

    /// The one-body density of each spin in the model frame, `(2m, 2m)` row-major.
    pub fn model_rdm(&self, integrals: &MolecularIntegrals) -> Result<mandacaru_math::Buffer<C64>> {
        let m = integrals.m();
        let _work = integrals
            .context
            .reserve(mandacaru_math::product(&[m, m, 16, 8])?)?;
        let mut out = integrals
            .context
            .allocate::<C64>(mandacaru_math::product(&[2 * m, 2 * m])?)?;
        if self.densities.len() == 1 && self.densities[0].nrows() == 2 * m {
            let transformed =
                self.model_orbitals.adjoint() * &self.densities[0] * &self.model_orbitals;
            for p in 0..2 * m {
                for q in 0..2 * m {
                    out.as_mut_slice()[p * 2 * m + q] = transformed[(p, q)];
                }
            }
            return Ok(out);
        }
        for spin in 0..2 {
            let density = &self.densities[if self.densities.len() == 1 { 0 } else { spin }];
            let transformed = self.model_orbitals.adjoint() * density * &self.model_orbitals;
            for p in 0..m {
                for q in 0..m {
                    out.as_mut_slice()[(spin * m + p) * 2 * m + spin * m + q] = transformed[(p, q)];
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A candidate that stopped with `residual`, at `energy`, converged or not; no orbitals (the
    /// selection reads only these).
    fn candidate(energy: f64, residual: Option<f64>, converged: bool) -> Candidate {
        Candidate {
            energy,
            converged,
            history: residual
                .into_iter()
                .map(|residual| Iteration {
                    iteration: 1,
                    energy,
                    delta: None,
                    residual,
                })
                .collect(),
            coefficients: vec![],
            densities: vec![],
            energies: vec![],
            unstable_pair: None,
            occupations: None,
            aufbau_inversion: None,
            entropy: 0.,
        }
    }

    /// The selection that the Hartree-Fock, Kohn-Sham and spinor Kohn-Sham multi-start SCFs share
    /// (`Candidate::beats`): a converged candidate first, then the lower energy among converged
    /// ones (1e-12 margin) and the smaller final residual among unconverged ones, residuals
    /// below the tolerance counting as equal (then the lower energy).
    #[test]
    fn selection_prefers_converged_then_energy_then_residual() {
        let tolerance = 1e-9;
        let oscillating = candidate(-2.74, Some(5e-3), false);
        let stationary = candidate(-2.70, Some(1e-12), false);
        assert!(
            stationary.beats(&oscillating, tolerance) && !oscillating.beats(&stationary, tolerance)
        );
        let converged = candidate(-2.60, Some(1e-13), true);
        assert!(
            converged.beats(&oscillating, tolerance) && !oscillating.beats(&converged, tolerance)
        );
        let lower = candidate(-2.65, Some(1e-14), true);
        assert!(lower.beats(&converged, tolerance) && !converged.beats(&lower, tolerance));
        let tied = candidate(-2.60 - 1e-13, Some(1e-14), true);
        assert!(!tied.beats(&converged, tolerance) && !converged.beats(&tied, tolerance));
        let none = candidate(-3., None, false);
        assert!(oscillating.beats(&none, tolerance) && !none.beats(&oscillating, tolerance));
        // Two stationary points below the tolerance: the rounding of the last step does not
        // decide, the energy does (a symmetric saddle at 1e-16 against the minimum at 2e-15).
        let saddle = candidate(-1.0355, Some(1.7e-16), false);
        let minimum = candidate(-1.1136, Some(2.2e-15), false);
        assert!(minimum.beats(&saddle, tolerance) && !saddle.beats(&minimum, tolerance));
        // An unreachable tolerance does not make the rounding of the last step a criterion.
        assert!(minimum.beats(&saddle, 1e-30) && !saddle.beats(&minimum, 1e-30));
    }
}
