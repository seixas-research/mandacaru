//! Linear-response excitations of a molecule: TDDFT (adiabatic LDA, PBE, r2SCAN and HSE06, each
//! with or without +U) and, on a Hartree-Fock reference, TDHF and CIS; closed shells
//! spin-adapted (singlets and triplets), unrestricted (open-shell) references in the
//! spin-conserving spin-orbital form.
//!
//! The Tamm-Dancoff approximation solves `A X = omega X` ([`math::davidson::lowest`]); the full
//! (Casida) form solves `(A - B)(A + B)(X + Y) = omega^2 (X + Y)`
//! ([`math::davidson::lowest_paired`]). Both run on one operator, [`Response`], whose kernel is
//! the exact second derivative of the reference's energy (Casida, in *Recent Advances in Density
//! Functional Methods*, World Scientific (1995); Hirata and Head-Gordon, Chem. Phys. Lett. 314,
//! 291 (1999)). Singlets and triplets of a closed shell are separate spin-adapted solves; an
//! unrestricted reference runs [`Unrestricted`], whose vector holds both spins' transitions.
//!
//! Every root carries the irrep of its excitation in an Abelian subgroup of the molecule's point
//! group ([`ExcitationSymmetry`]). Unless the request turns it off ([`Blocking`]), the operator is
//! applied by irrep (`blocks`, `packed`, `restricted`): each trial vector is taken apart into its
//! irreps, the orbital-pair passes run over each irrep's own pairs, and one whole-grid Hartree and
//! exchange-correlation pass carries one slice of every irrep. The search is the same as over the
//! whole operator, so the roots, the multiplet rule and the vectors the forces read are the same;
//! the work is counted (`Excitations::work`, `Excitations::products`; the run log and the result
//! view report both). A molecule that cannot be applied by irrep is searched whole, with the
//! reason in the record.
//!
//! Atomic units throughout: energies in Hartree, dipoles in e Bohr.
//!
//! [`math::davidson::lowest`]: mandacaru_math::davidson::lowest
//! [`math::davidson::lowest_paired`]: mandacaru_math::davidson::lowest_paired
mod blocks;
mod ensemble;
pub mod gradient;
mod hubbard;
mod lane;
mod meta;
mod packed;
mod properties;
pub(crate) mod response;
mod restricted;
pub mod spinor;
mod two_body;
mod unrestricted;

pub use blocks::{ExcitationSymmetry, IRREP_PURITY, MIXED};
pub use gradient::{
    excited_state, followed_excited_state, pick, ExcitedState, Followed, Picked, Track,
};
pub use lane::GridWork;
pub use response::Response;
pub use unrestricted::Unrestricted;

use super::real::MolecularReal;
use super::{invalid, MeanField, MolecularIntegrals};
use mandacaru_math::{
    davidson, davidson::Options, davidson::Paired, davidson::Symmetric, raised_tolerance, Result,
};
use mandacaru_models::realtime::Kernel;
use mandacaru_models::spin::SpinRep;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// Roots closer than this (Hartree) belong to one multiplet: a request that would cut one is
/// extended to the whole multiplet, whose summed strengths do not depend on the frame the
/// solver returns inside it.
pub const DEGENERATE_ROOTS: f64 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Approximation {
    TammDancoff,
    Casida,
}
impl Approximation {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "tda" => Ok(Self::TammDancoff),
            "casida" => Ok(Self::Casida),
            _ => Err(invalid(format!(
                "unknown approximation {name:?}; expected 'tda' or 'casida'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::TammDancoff => "tda",
            Self::Casida => "casida",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spin {
    Singlet,
    Triplet,
    /// Both spins of an unrestricted reference, spin-conserving (not a user choice: what an
    /// unrestricted reference gives).
    Unrestricted,
    /// The two-component states of a spinor reference, which mix the spins (not a user choice).
    Spinor,
}
impl Spin {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "singlet" => Ok(Self::Singlet),
            "triplet" => Ok(Self::Triplet),
            _ => Err(invalid(format!(
                "unknown spin {name:?}; expected 'singlet' or 'triplet'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Singlet => "singlet",
            Self::Triplet => "triplet",
            Self::Unrestricted => "unrestricted",
            Self::Spinor => "spinor",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub num_states: usize,
    pub approximation: Approximation,
    /// `Singlet` or `Triplet` for a closed shell (`None` is `Singlet`); `None` for an
    /// unrestricted reference, which raises for a spin symmetry.
    pub spin: Option<Spin>,
    pub coupling: Kernel,
    /// The largest residual norm of a root.
    pub tolerance: f64,
    pub max_iterations: usize,
    /// Whether the operator is applied by irrep of an Abelian subgroup of the point group
    /// ([`Blocking`]; [`Blocking::Auto`] by default: the same search and roots, with fewer grid
    /// passes and orbital-pair products, counted in `Excitations::work` and `products`, and an
    /// operator that cannot be applied by irrep is applied whole, with the reason in the record).
    /// The labels are read in every case.
    pub irrep_blocks: Blocking,
}

/// How a request treats the irreps of the transitions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blocking {
    /// The operator is applied to whole trial vectors. No route of the calculator sets it: it is
    /// the whole-operator oracle the tests hold the operator applied by irrep to (the same
    /// molecule, request and reference, so the roots agree to the solver's tolerance).
    Off,
    /// Apply the operator by irrep when the molecule allows it (every canonical orbital has a
    /// signature, at least two irreps hold transitions, the operator has a pair-restricted form
    /// and its grid passes do not couple the irreps): each trial vector is taken apart into its
    /// irreps, the orbital-pair passes run over each irrep's own pairs, and one whole-grid pass
    /// carries one slice of every irrep. Otherwise apply it whole and say why in the record. The
    /// search and its roots are the same.
    Auto,
}
impl Request {
    pub fn new(num_states: usize) -> Self {
        Self {
            num_states,
            approximation: Approximation::TammDancoff,
            spin: None,
            coupling: Kernel::Adiabatic,
            tolerance: 1e-5,
            max_iterations: 200,
            irrep_blocks: Blocking::Auto,
        }
    }
}

/// One dominant orbital transition of a root: its spin channel (0 for a closed shell; 0 alpha and
/// 1 beta for an unrestricted reference), occupied and empty orbital indices (in the channel's
/// ascending order) and its weight (`X^2` for TDA, `X^2 - Y^2` for Casida).
#[derive(Clone, Debug)]
pub struct Transition<R = f64> {
    pub channel: usize,
    pub occupied: usize,
    pub virtual_orbital: usize,
    pub weight: R,
}

/// One spin channel of the reference: its occupied and empty orbital counts, orbital energies
/// (Hartree, ascending) and orbitals in the nonorthogonal atomic basis (columns).
pub struct Channel<R = f64> {
    pub occupied: usize,
    pub virtual_orbitals: usize,
    pub orbital_energies: Vec<R>,
    pub atomic_orbitals: DMatrix<R>,
}

/// The excitations of one request, in the precision `R` of the reference they were solved from.
pub struct Excitations<R: MolecularReal = f64> {
    pub approximation: Approximation,
    pub spin: Spin,
    pub coupling: Kernel,
    /// The functional of a Kohn-Sham reference; `None` for Hartree-Fock.
    pub functional: Option<String>,
    /// `omega_n`, Hartree, ascending.
    pub energies: Vec<R>,
    /// `f_n = 2/3 omega_n abs(mu_n)^2` (zero for triplets).
    pub oscillator_strengths: Vec<R>,
    /// `mu_n = <0| r |n>`, e Bohr (zero for triplets; the sign of each root is a convention).
    pub transition_dipoles: Vec<[R; 3]>,
    /// The velocity form `p_n = <0| grad |n>` (Bohr^-1; zero for triplets), from `X - Y`.
    pub transition_velocities: Vec<[R; 3]>,
    /// `f^V_n = 2/3 abs(p_n)^2 / omega_n`. It equals the length form for exact states of a local
    /// Hamiltonian; in a finite basis, or with exact exchange, the two differ.
    pub velocity_oscillator_strengths: Vec<R>,
    /// `X + Y` of each root and channel (occupied x virtual), `sum (X + Y) . (X - Y) = 1`
    /// (TDA: `X`, normalized).
    pub plus: Vec<Vec<DMatrix<R>>>,
    /// `X - Y` of each root and channel (TDA: `X`).
    pub minus: Vec<Vec<DMatrix<R>>>,
    pub transitions: Vec<Vec<Transition<R>>>,
    /// The natural transition orbital weights of each root (`sigma_k^2 / sum sigma^2`).
    pub nto_weights: Vec<Vec<R>>,
    /// The first-order shift of each root from the one-center Hartree kernel that the
    /// linearized PAW one-center energy omits (PAW-LCAO Kohn-Sham only), Hartree.
    pub one_center_hartree: Option<Vec<R>>,
    /// The first-order shift of each root from the one-center exchange-correlation kernel that
    /// the same linearization omits (PAW-LCAO Kohn-Sham with LDA or PBE only), Hartree: the
    /// second change of `E_xc[n^1] - E_xc[n~^1 + n~_c]` about the spherical reference atom along
    /// the root's spin changes (`molecular::paw::XcSpheres::second_change`). Singlets move the
    /// charge, triplets the magnetization, an unrestricted root both spins.
    pub one_center_xc: Option<Vec<R>>,
    /// The reference's spin channels: one for a closed shell, alpha and beta otherwise.
    pub channels: Vec<Channel<R>>,
    /// Unrestricted references: `<S^2>` of each root as the singles combination of the
    /// reference's determinants with the root's `X` amplitudes (normalized), and of the reference.
    pub spin_squared: Option<Vec<R>>,
    pub reference_spin_squared: Option<R>,
    /// Roots asked for, and how many more the multiplet rule added.
    pub requested: usize,
    pub added: usize,
    pub residuals: Vec<R>,
    pub iterations: usize,
    pub applications: usize,
    /// The multiply-adds of the orbital-pair contractions the solve made, counted analytically
    /// (`restricted` documents the unit): the work the orbital-pair passes of an operator applied
    /// by irrep reduce, the probes that measure the coupling included. The Hartree and
    /// exchange-correlation passes over the grid are in `work`, not here. Zero for a spinor
    /// reference, whose operator does not count.
    pub products: u64,
    /// The whole-grid work the solve did: the lanes built (each a Poisson solver), the grid
    /// passes, and the Hartree solves and exchange-correlation evaluations within them
    /// ([`GridWork`]), the probes that measure the coupling included. Zero for a spinor reference
    /// and for a Hartree-Fock one (no grid pass).
    pub work: GridWork,
    /// The irrep of each root in an Abelian subgroup of the point group, and whether the operator
    /// was applied by irrep ([`ExcitationSymmetry`]).
    pub symmetry: ExcitationSymmetry,
    /// A spinor reference (a spin-orbit dataset or noncollinear moments): the complex moments,
    /// amplitudes and spinors. Then `transition_dipoles`, `transition_velocities`, `plus` and
    /// `minus` are empty, the one channel holds the spinor counts and energies (its real
    /// `atomic_orbitals` empty) and the transitions are between spinors. `None` otherwise. The
    /// spinor lane is `f64` (its kernels belong to the noncollinear models), so this is `None`
    /// for every other precision.
    pub spinor: Option<spinor::Spinors>,
}
impl<R: MolecularReal> Excitations<R> {
    fn amplitude(&self, root: usize, channel: usize) -> Result<(&DMatrix<R>, &Channel<R>)> {
        if self.spinor.is_some() {
            return Err(mandacaru_math::Error::Unsupported(
                "the transition density and natural transition orbitals of a spinor reference \
                 are complex two-component matrices: read them through \
                 `spinor_transition_field`, `spinor_natural_transition_orbitals` and \
                 `Spinors::transition_density_matrix`"
                    .into(),
            ));
        }
        let plus = self
            .plus
            .get(root)
            .ok_or_else(|| invalid("excitation root out of range"))?;
        let c = self
            .channels
            .get(channel)
            .ok_or_else(|| invalid("spin channel out of range"))?;
        Ok((&plus[channel], c))
    }
    /// The transition density matrix of `root` in `channel` in the nonorthogonal atomic basis,
    /// `T = C_o (X + Y) C_v^T`, symmetrized (the spatial factor of that spin's change).
    pub fn transition_density(&self, root: usize, channel: usize) -> Result<DMatrix<R>> {
        let (plus, c) = self.amplitude(root, channel)?;
        let o = c.occupied;
        let a = &c.atomic_orbitals;
        let t = a.columns(0, o) * plus * a.columns(o, c.virtual_orbitals).transpose();
        Ok((&t + t.transpose()) * R::constant(0.5))
    }
    /// The transition density of `root` sampled on the isolated `grid`
    /// (`observables::sample_pairs`). With `channel` `None` it is the charge transition density,
    /// whose dipole (the field's moment plus the PAW one-center part) is `transition_dipoles[root]`:
    /// `sqrt(2) T` of a spin-adapted singlet, `T_alpha + T_beta` of an unrestricted reference (a
    /// closed shell's triplet has none and raises). With `Some(c)` it is the spatial factor `T_c`
    /// of [`Self::transition_density`].
    pub fn transition_field(
        &self,
        integrals: &MolecularIntegrals<R>,
        root: usize,
        channel: Option<usize>,
        grid: &mandacaru_math::SpatialGrid,
    ) -> Result<super::observables::PairField> {
        let t = match (channel, self.spin) {
            (Some(c), _) => self.transition_density(root, c)?,
            (None, Spin::Singlet) => {
                self.transition_density(root, 0)? * R::constant(std::f64::consts::SQRT_2)
            }
            (None, Spin::Unrestricted) => {
                self.transition_density(root, 0)? + self.transition_density(root, 1)?
            }
            (None, Spin::Triplet) => {
                return Err(invalid(
                    "a closed shell's triplet has no charge transition density (its two spins \
                     change oppositely); channel=0 gives the spatial factor of each spin's change",
                ))
            }
            (None, Spin::Spinor) => self.transition_density(root, 0)?,
        };
        super::observables::sample_pairs(integrals, grid, &t)
    }
    /// The natural transition orbitals of `root` in `channel`: weights (within the channel) and
    /// the occupied and empty orbital pairs (columns in the nonorthogonal atomic basis), in
    /// descending weight.
    pub fn natural_transition_orbitals(
        &self,
        root: usize,
        channel: usize,
    ) -> Result<(Vec<R>, DMatrix<R>, DMatrix<R>)> {
        let (plus, c) = self.amplitude(root, channel)?;
        properties::natural_transition_orbitals(plus, &c.atomic_orbitals, c.occupied)
    }
    /// Sample an occupied (hole) or empty (particle) natural transition orbital of `root` on
    /// `grid` as a volumetric field, returning `(weight, field)`.
    #[allow(clippy::too_many_arguments)]
    pub fn natural_transition_orbital_field(
        &self,
        integrals: &MolecularIntegrals<R>,
        root: usize,
        index: usize,
        kind: &str,
        channel: usize,
        grid: &mandacaru_math::SpatialGrid,
        component: &str,
        spin_component: Option<usize>,
    ) -> Result<(R, super::observables::Field)> {
        let is_occupied = match kind {
            "occupied" | "hole" => true,
            "empty" | "virtual" | "particle" => false,
            _ => return Err(invalid(
                "NTO kind must be \"occupied\" (\"hole\") or \"empty\" (\"virtual\", \"particle\")",
            )),
        };
        if let Some(spinors) = self.spinor.as_ref() {
            if channel != 0 {
                return Err(invalid("a spinor reference has one channel (channel=0)"));
            }
            let (weights, holes, particles) = spinors.natural_transition_orbitals(root)?;
            if index >= weights.len() {
                return Err(invalid("NTO pair index out of range"));
            }
            let m = integrals.m();
            let col = if is_occupied {
                holes.column(index)
            } else {
                particles.column(index)
            };
            let round =
                |z: &mandacaru_math::C64| Complex::new(R::constant(z.re), R::constant(z.im));
            let alpha: Vec<Complex<R>> = col.rows(0, m).iter().map(round).collect();
            let beta: Vec<Complex<R>> = col.rows(m, m).iter().map(round).collect();
            let field = super::observables::sample_atomic_orbital(
                integrals,
                grid,
                &alpha,
                Some(&beta),
                component,
                spin_component,
            )?;
            return Ok((R::constant(weights[index]), field));
        }
        let (weights, holes, particles) = self.natural_transition_orbitals(root, channel)?;
        if index >= weights.len() {
            return Err(invalid("NTO pair index out of range"));
        }
        let col = if is_occupied {
            holes.column(index)
        } else {
            particles.column(index)
        };
        let alpha: Vec<Complex<R>> = col.iter().map(|&v| Complex::new(v, R::ZERO)).collect();
        let field = super::observables::sample_atomic_orbital(
            integrals,
            grid,
            &alpha,
            None,
            component,
            spin_component,
        )?;
        Ok((weights[index], field))
    }
}

impl Excitations {
    /// The transition density of the spinor state `root` sampled on the isolated `grid`: the
    /// Pauli component `component` (0 the charge, 1 to 3 the magnetization along x, y, z) of the
    /// complex transition density `<0| psi+ sigma psi |n>`, as its real and imaginary parts
    /// (each with its integral, norm, moments and PAW one-center parts: the charge's
    /// `moment + augmentation_dipole` is [`Spinors::transition_dipoles`](spinor::Spinors) of the
    /// root, real part plus `i` times the imaginary part).
    pub fn spinor_transition_field(
        &self,
        integrals: &MolecularIntegrals,
        root: usize,
        component: usize,
        grid: &mandacaru_math::SpatialGrid,
    ) -> Result<[super::observables::PairField; 2]> {
        let spinors = self
            .spinor
            .as_ref()
            .ok_or_else(|| invalid("this is not a spinor reference's excitations"))?;
        if component > 3 {
            return Err(invalid(
                "a spinor transition density has four components: charge, x, y, z",
            ));
        }
        let m = integrals.m();
        let p = spinors.transition_density_matrix(root)?;
        let channel = mandacaru_models::noncollinear::component(&p, m, component);
        // The field `sum t_ab chi_a chi_b` sees the symmetric part of `t` only.
        let part = |f: fn(&mandacaru_math::C64) -> f64| {
            let t = channel.map(|z| f(&z));
            (&t + t.transpose()) * 0.5
        };
        Ok([
            super::observables::sample_pairs(integrals, grid, &part(|z| z.re))?,
            super::observables::sample_pairs(integrals, grid, &part(|z| z.im))?,
        ])
    }
    /// The natural transition orbitals of the spinor state `root`: weights and the hole and
    /// particle spinors over the nonorthogonal atomic basis ([`spinor::Spinors::natural_transition_orbitals`]).
    pub fn spinor_natural_transition_orbitals(
        &self,
        root: usize,
    ) -> Result<(
        Vec<f64>,
        DMatrix<mandacaru_math::C64>,
        DMatrix<mandacaru_math::C64>,
    )> {
        self.spinor
            .as_ref()
            .ok_or_else(|| invalid("this is not a spinor reference's excitations"))?
            .natural_transition_orbitals(root)
    }
}

/// The Fock matrices of the energy `reference` minimizes, at the density matrices `densities`
/// in the orthonormal frame: one per-spin matrix of a restricted state, or both spin matrices.
/// This is the builder the response kernel differentiates (the oracle of its finite-difference
/// test): the Kohn-Sham Fock of `dft::response` for a functional, `h + J[D_total] - K[D_spin]`
/// with the SCF's pair factors for Hartree-Fock. Complex densities keep their imaginary part in
/// the exchange term.
///
/// A `+U` shell enters through the SCF's real-density builder, under
/// [`Use::MolecularScf`](mandacaru_models::hubbard_request::Use::MolecularScf) (a screened hybrid
/// is taken there): the shell sees `Re D` only, so pass real densities when the integrals carry a
/// `hubbard_u` request. The excitation entry points check
/// [`Use::Excitation`](mandacaru_models::hubbard_request::Use::Excitation) themselves (`response.rs`,
/// `gradient.rs`) and refuse a hybrid + U before reaching this oracle; the oracle carries no guard
/// of that scope because the additivity gate of `tests/molecular_hubbard_hybrid.rs` evaluates it
/// on a hybrid + U state.
pub fn reference_fock<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    densities: &[DMatrix<Complex<R>>],
) -> Result<Vec<DMatrix<Complex<R>>>> {
    let m = integrals.m();
    if densities.is_empty() || densities.len() > 2 || densities.iter().any(|d| d.shape() != (m, m))
    {
        return Err(invalid(
            "reference_fock needs one or two m x m density matrices",
        ));
    }
    integrals
        .context
        .run(|| match reference.functional.as_deref() {
            Some(name) => Ok(super::dft::response(integrals, densities, name)?.0),
            None => {
                let eri = R::whole_eri(integrals)?;
                let h = DMatrix::from_fn(m, m, |a, b| {
                    Complex::new(integrals.one.as_slice()[a * m + b], R::ZERO)
                });
                let parts: Vec<_> = densities
                    .iter()
                    .map(|d| super::scf::jk(&eri, m, d))
                    .collect();
                if densities.len() == 1 {
                    let (j, k) = &parts[0];
                    return Ok(vec![&h + j * Complex::new(R::constant(2.), R::ZERO) - k]);
                }
                let total = &parts[0].0 + &parts[1].0;
                Ok(parts.iter().map(|(_, k)| &h + &total - k).collect())
            }
        })
}

/// A linear-response operator over its occupied-to-empty transitions: the restricted
/// [`Response`] or the [`Unrestricted`] one.
/// `diag(e_a - e_i) block + kernel`: the gaps of the transitions plus a kernel product, the form
/// of a collinear operator's `(A + B) block`, `(A - B) block` and `A block`.
pub(super) fn with_gaps<R: MolecularReal>(
    delta: &[R],
    block: &DMatrix<R>,
    kernel: DMatrix<R>,
) -> DMatrix<R> {
    DMatrix::from_fn(block.nrows(), block.ncols(), |r, c| {
        delta[r] * block[(r, c)]
    }) + kernel
}

pub(super) trait Operator<R: MolecularReal = f64> {
    fn dimension(&self) -> usize;
    /// `e_a - e_i` of every transition (the preconditioner).
    fn delta(&self) -> &[R];
    fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>>;
    fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>>;
    fn resonant(&self, block: &DMatrix<R>) -> Result<DMatrix<R>>;
    fn spin(&self) -> Spin;
    /// The real orbital frames the transitions run over, in order (empty for an operator with
    /// none, a spinor's): what the irreps of the transitions are read from.
    fn frames(&self) -> Vec<blocks::Frame<'_, R>> {
        Vec::new()
    }
    /// The multiply-adds of the orbital-pair contractions applied so far (`restricted`); zero for
    /// an operator that counts none.
    fn products(&self) -> u64 {
        0
    }
    /// The whole-grid work done so far (`lane`); zero for an operator with no grid pass.
    fn work(&self) -> GridWork {
        GridWork::default()
    }
    /// Clears from a correction vector the rounding noise outside the irrep it lies in, for an
    /// operator that is applied irrep by irrep ([`mandacaru_math::davidson::Symmetric::clean`]).
    fn clean(&self, _vector: &mut DVector<R>) {}
    /// Gives back what the operator keeps between applications (its grid lanes): the solve is
    /// over.
    fn release(&self) {}
}

struct Tda<'r, O>(&'r O);
impl<R: MolecularReal, O: Operator<R>> Symmetric<R> for Tda<'_, O> {
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn diagonal(&self) -> Vec<R> {
        self.0.delta().to_vec()
    }
    fn apply(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.0.resonant(block)
    }
    fn clean(&self, vector: &mut DVector<R>) {
        self.0.clean(vector);
    }
}
struct Full<'r, O>(&'r O);
impl<R: MolecularReal, O: Operator<R>> Paired<R> for Full<'_, O> {
    fn dimension(&self) -> usize {
        self.0.dimension()
    }
    fn diagonal(&self) -> Vec<R> {
        self.0.delta().to_vec()
    }
    fn sum(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.0.sum(block)
    }
    fn difference(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        self.0.difference(block)
    }
    fn clean(&self, vector: &mut DVector<R>) {
        self.0.clean(vector);
    }
}

/// The roots of one solve: energies, `X + Y`, `X - Y` (columns), residuals, counters.
struct Solved<R: MolecularReal = f64> {
    values: Vec<R>,
    plus: DMatrix<R>,
    minus: DMatrix<R>,
    residuals: Vec<R>,
    iterations: usize,
    applications: usize,
    /// The operator's orbital-pair products over the solve (set by `blocks::roots_by_irrep`).
    products: u64,
    /// The operator's whole-grid work over the solve (set by `blocks::roots_by_irrep`).
    work: GridWork,
}

fn solve<R: MolecularReal, O: Operator<R>>(
    response: &O,
    request: &Request,
    roots: usize,
) -> Result<Solved<R>> {
    let mut options = Options::<R>::new(roots);
    // The residual `A x - theta x` of a root cannot fall below the rounding of the float32
    // operator's own product, which grows with the size of the operator: its largest orbital-energy
    // difference `scale`. Measured on the four roots of the unrestricted H2 operator (dimension
    // 14, scale 2.648 Ha): the fourth stops at a true residual, from a fresh `A x`, of 2.6e-5 with
    // a basis of 12 and 2.3e-5 with 13 (73 to 82 times `eps scale`), while the basis stays
    // orthonormal (|V^T V - I| = 1.2e-7) and its last correction is rounding (8.6e-7); the other
    // roots and the restricted solves (scale 2.06 to 2.65) end under 3 times `eps scale`. The
    // tolerance is therefore never below `FLOOR_MULTIPLE eps scale` (2.7 times the measured
    // multiple; 6.3e-5 for that operator), nor below 128 units of the rounding. At float64 the
    // rounding unit is zero: the value as entered.
    const FLOOR_MULTIPLE: f64 = 200.;
    let scale = response
        .delta()
        .iter()
        .fold(R::ZERO, |a, d| if d.mag() > a { d.mag() } else { a });
    let floor = R::constant(FLOOR_MULTIPLE) * R::TOLERANCE_UNIT * scale;
    let asked = raised_tolerance::<R>(request.tolerance, 128);
    options.tolerance = if asked < floor { floor } else { asked };
    options.max_iterations = request.max_iterations;
    let unconverged = |iterations: usize, residual: R| {
        mandacaru_math::Error::Kernel(format!(
            "the excitation solver did not converge in {iterations} iterations (largest residual \
             {residual:.2e} above the tolerance {:.1e}); raise max_iterations or the tolerance",
            options.tolerance
        ))
    };
    match request.approximation {
        Approximation::TammDancoff => {
            let roots = davidson::lowest(&Tda(response), &options)?;
            if !roots.converged {
                return Err(unconverged(
                    roots.iterations,
                    largest_residual(&roots.residuals),
                ));
            }
            // A non-positive root of A is a lower state of this symmetry than the reference: the
            // restricted reference is unstable (a stretched bond's triplet, for example).
            if let Some((root, omega)) = roots
                .values
                .iter()
                .enumerate()
                .find(|(_, w)| **w <= R::ZERO)
            {
                return Err(invalid(format!(
                    "the {} Tamm-Dancoff problem has a non-positive root (root {root}, omega = \
                     {omega:.6e} Ha): the reference is unstable in this symmetry; {}",
                    response.spin().name(),
                    remedy(response.spin())
                )));
            }
            Ok(Solved {
                values: roots.values,
                plus: roots.vectors.clone(),
                minus: roots.vectors,
                residuals: roots.residuals,
                iterations: roots.iterations,
                applications: roots.applications,
                products: 0,
                work: GridWork::default(),
            })
        }
        Approximation::Casida => {
            let roots =
                davidson::lowest_paired(&Full(response), &options).map_err(|e| match e {
                    mandacaru_math::Error::Invalid(message) => invalid(format!(
                    "the {} Casida problem has no real root: {message}; the reference is unstable \
                     in this symmetry; {}",
                    response.spin().name(),
                    remedy(response.spin())
                )),
                    other => other,
                })?;
            if !roots.converged {
                return Err(unconverged(
                    roots.iterations,
                    largest_residual(&roots.residuals),
                ));
            }
            Ok(Solved {
                values: roots.values,
                plus: roots.plus,
                minus: roots.minus,
                residuals: roots.residuals,
                iterations: roots.iterations,
                applications: roots.applications,
                products: 0,
                work: GridWork::default(),
            })
        }
    }
}

/// The largest of `residuals` (`f64::max` over them, from zero: a NaN is skipped).
fn largest_residual<R: MolecularReal>(residuals: &[R]) -> R {
    residuals
        .iter()
        .copied()
        .fold(R::ZERO, |worst, r| if r > worst { r } else { worst })
}

/// What an unstable reference of `spin` should be replaced with.
fn remedy(spin: Spin) -> &'static str {
    match spin {
        Spin::Unrestricted => {
            "this unrestricted state is not the lowest of its symmetry: break its spin \
             symmetry (start the unrestricted SCF from spin-polarized initial magnetic moments) \
             to reach the lower state"
        }
        Spin::Spinor => {
            "this spinor state is not the lowest of its symmetry; converge the spinor SCF to its \
             lowest state"
        }
        _ => "use a spin-unrestricted reference",
    }
}

/// The request names no more roots than the operator has transitions.
fn check_count(n: usize, request: &Request) -> Result<()> {
    if request.num_states > n {
        return Err(invalid(format!(
            "num_states={} exceeds the {n} occupied-to-empty transitions of this basis",
            request.num_states
        )));
    }
    Ok(())
}

/// The lowest roots of `operator` for `request`, completed to whole multiplets: the solve and
/// the number of roots kept.
fn roots<R: MolecularReal, O: Operator<R>>(
    operator: &O,
    request: &Request,
) -> Result<(Solved<R>, usize)> {
    let n = operator.dimension();
    check_count(n, request)?;
    let mut extra = 3;
    loop {
        let roots = (request.num_states + extra).min(n);
        let solved = solve(operator, request, roots)?;
        let mut count = request.num_states;
        while count < roots
            && solved.values[count] - solved.values[count - 1] < R::constant(DEGENERATE_ROOTS)
        {
            count += 1;
        }
        if count < roots || roots == n {
            return Ok((solved, count));
        }
        extra += 4;
    }
}

/// What every route into the excitations checks first.
fn check_request<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<()> {
    if request.num_states == 0 {
        return Err(invalid("num_states must be at least 1"));
    }
    if !request.tolerance.is_finite() || request.tolerance <= 0. || request.max_iterations == 0 {
        return Err(invalid(
            "the excitation tolerance must be positive and finite and max_iterations at least 1",
        ));
    }
    if reference.functional.is_none() {
        integrals.require_hartree_fock_core()?;
    }
    Ok(())
}

/// The lowest `request.num_states` excitations of `reference` (completed to whole multiplets):
/// spin-adapted for a closed-shell (restricted) reference, spin-conserving for an unrestricted
/// one, two-component for a spinor Kohn-Sham reference ([`Excitations::spinor`]).
pub fn excitations(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    request: &Request,
) -> Result<Excitations> {
    if reference.method == SpinRep::Spinor {
        check_request(integrals, reference, request)?;
        return integrals.context.run(|| {
            if reference.is_ensemble() {
                ensemble::spinor_excitations(integrals, reference, request)
            } else {
                spinor::spinor_excitations(integrals, reference, request)
            }
        });
    }
    excitations_in(integrals, reference, request)
}

/// The excitations of a reference of any scalar: [`excitations_in`], except that a spinor
/// reference runs the float64 spinor lane ([`excitations`]; its kernels belong to the
/// noncollinear models) and a spinor reference of another precision is refused by name.
pub fn excitations_of<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<Excitations<R>> {
    if reference.method == SpinRep::Spinor {
        if let (Some(integrals), Some(reference)) = (
            (integrals as &dyn std::any::Any).downcast_ref::<MolecularIntegrals<f64>>(),
            (reference as &dyn std::any::Any).downcast_ref::<MeanField<f64>>(),
        ) {
            let found = excitations(integrals, reference, request)?;
            if let Ok(found) =
                (Box::new(found) as Box<dyn std::any::Any>).downcast::<Excitations<R>>()
            {
                return Ok(*found);
            }
        }
    }
    excitations_in(integrals, reference, request)
}

/// The excitations of a collinear `reference` (closed-shell, unrestricted, or a fractional-
/// occupation ensemble of either) in the precision `R` of its integrals. A spinor reference
/// raises: its noncollinear kernels are not yet generic in the precision, so it runs through
/// [`excitations`] alone.
pub fn excitations_in<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<Excitations<R>> {
    check_request(integrals, reference, request)?;
    if reference.method == SpinRep::Spinor {
        return Err(mandacaru_math::Error::Unsupported(
            "a spinor reference's excitations run through `excitations`, in float64: the \
             noncollinear kernels are not yet generic in the precision"
                .into(),
        ));
    }
    integrals.context.run(|| {
        if reference.is_ensemble() {
            return ensemble::excitations(integrals, reference, request);
        }
        if reference.method == SpinRep::Unrestricted {
            if request.spin.is_some() {
                return Err(invalid(
                    "an unrestricted reference has spin-conserving excitations of both spins; \
                     spin='singlet' or 'triplet' is the spin adaptation of a closed shell (leave \
                     spin unset)",
                ));
            }
            let operator = Unrestricted::new(integrals, reference, request.coupling)?;
            let (solved, count, symmetry) = blocks::roots_by_irrep(integrals, &operator, request)?;
            return properties::assemble_unrestricted(
                integrals, reference, &operator, request, solved, count, symmetry,
            );
        }
        let spin = request.spin.unwrap_or(Spin::Singlet);
        let response = Response::new(integrals, reference, spin, request.coupling)?;
        let (solved, count, symmetry) = blocks::roots_by_irrep(integrals, &response, request)?;
        properties::assemble(
            integrals, reference, &response, request, solved, count, symmetry,
        )
    })
}
