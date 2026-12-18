//! Native weighted-k SCF, generalized Hermitian solves and density/moment DIIS.
use super::{
    invalid,
    ranks::{refuse_on_group, Features},
    real::PeriodicReal,
    spectrum::{self, Smearing},
    Crystal, KPoint,
};
use mandacaru_communications::Ranks;
use mandacaru_math::checkpoint::Schedule;
use mandacaru_math::{
    fft::Fft3, linalg::davidson, linalg::eigen, linalg::rmm_diis, product, running_sum,
    storage::MatrixSource, storage::StoredMatrix, Buffer, Error, Level, Reservation, Result, C64,
};
use mandacaru_models::grid_xc::GradientOperator;
use mandacaru_models::term::{Energies, EnergySlot};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
type Matrix = DMatrix<C64>;
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScfAlgorithm {
    #[default]
    Diis,
    Linear,
    Damped,
}
impl ScfAlgorithm {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().as_str() {
            "diis" | "pulay" => Ok(Self::Diis),
            "linear" => Ok(Self::Linear),
            "damped" | "damping" => Ok(Self::Damped),
            _ => Err(invalid(format!(
                "unknown scf algorithm {name:?}; supported algorithms are 'diis', 'linear', 'damped'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Diis => "diis",
            Self::Linear => "linear",
            Self::Damped => "damped",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Eigensolver {
    Direct,
    #[default]
    Davidson,
    RmmDiis,
    Mixed,
}
impl Eigensolver {
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_lowercase().replace('_', "-").as_str() {
            "direct" | "dense" | "qr" => Ok(Self::Direct),
            "davidson" => Ok(Self::Davidson),
            "rmm-diis" | "rmm" | "rmmdiis" => Ok(Self::RmmDiis),
            "mixed" => Ok(Self::Mixed),
            _ => Err(invalid(format!(
                "unknown eigensolver {name:?}; supported eigensolvers are 'direct', 'davidson', 'rmm-diis', 'mixed'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Davidson => "davidson",
            Self::RmmDiis => "rmm-diis",
            Self::Mixed => "mixed",
        }
    }
}
#[derive(Clone, Debug)]
pub struct Options {
    pub max_iterations: usize,
    pub tolerance: f64,
    pub density_tolerance: f64,
    pub smearing: Smearing,
    pub width: f64,
    pub mixing: f64,
    pub history: usize,
    pub exxdiv_treatment: super::screened_exchange::ExxDivTreatment,
    pub algorithm: ScfAlgorithm,
    pub spin_mixing: Option<f64>,
    pub eigensolver: Eigensolver,
    pub switch_tolerance: f64,
    /// Optional fractional electron count override (used by grand-canonical DFT).
    pub electrons_override: Option<f64>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            max_iterations: 300,
            tolerance: 1e-7,
            density_tolerance: 1e-5,
            smearing: Smearing::FermiDirac,
            width: 0.1 / 27.211386245988,
            mixing: 0.25,
            history: 7,
            exxdiv_treatment: super::screened_exchange::ExxDivTreatment::None,
            algorithm: ScfAlgorithm::Diis,
            spin_mixing: None,
            eigensolver: Eigensolver::Davidson,
            switch_tolerance: 1e-2,
            electrons_override: None,
        }
    }
}
#[derive(Clone)]
pub struct Iteration {
    pub iteration: usize,
    pub free_energy: f64,
    pub delta: Option<f64>,
    pub residual: f64,
    pub moment_residual: f64,
    pub magnetization: f64,
    pub kinetic_residual: f64,
    /// Hybrids only: the largest change of the exact-exchange Hamiltonian between the operator the
    /// iteration diagonalized with and the one its output density builds, in Hartree
    /// ([`super::exchange_state::residual`]).
    pub exchange_residual: Option<f64>,
}
impl Iteration {
    /// The stopping rule: the energy, density, moment and kinetic-density residuals pass their
    /// tolerances, and for a hybrid the exchange operator has stopped moving. The exchange is a
    /// Hamiltonian, in Hartree like the energy: `tolerance` bounds it, so the bands of the SCF are
    /// within `tolerance` of those of the converged density.
    pub fn converged(&self, options: &Options) -> bool {
        self.delta.is_some_and(|d| d.abs() < options.tolerance)
            && self.residual < options.density_tolerance
            && self.kinetic_residual < options.density_tolerance
            && self.moment_residual < options.density_tolerance
            && self.exchange_residual.is_none_or(|r| r < options.tolerance)
    }
}
/// Whether a float32 iteration has reached the floor of its arithmetic: the residuals of its
/// last [`FLOOR_WINDOW`] iterations all stay within [`FLOOR_FACTOR`] times the (already raised)
/// tolerances, the energy changes within the energy tolerance, and the least residual of the
/// window is no lower than half that of the window before: the density the arithmetic gives out
/// no longer follows the density that goes in (the eigenvectors of a Hamiltonian of a wide
/// spectrum over a small gap carry a rounding error of about `epsilon * width / gap`, which no
/// mixing removes). The iteration is then as converged as float32 can make it; float64 has no
/// such rule and keeps the tolerances it was given.
fn at_arithmetic_floor(history: &[Iteration], stopping: &Options) -> bool {
    let n = history.len();
    if n < 3 * FLOOR_WINDOW {
        return false;
    }
    let (recent, before) = (
        &history[n - FLOOR_WINDOW..],
        &history[n - 2 * FLOOR_WINDOW..n - FLOOR_WINDOW],
    );
    let bound = FLOOR_FACTOR * stopping.density_tolerance;
    let most = |w: &[Iteration], f: fn(&Iteration) -> f64| w.iter().map(f).fold(0., f64::max);
    let least =
        |w: &[Iteration], f: fn(&Iteration) -> f64| w.iter().map(f).fold(f64::INFINITY, f64::min);
    most(recent, |i| i.residual) < bound
        && most(recent, |i| i.moment_residual) < bound
        && most(recent, |i| i.kinetic_residual) < bound
        && recent
            .iter()
            .all(|i| i.delta.is_some_and(|d| d.abs() < stopping.tolerance))
        && recent.iter().all(|i| {
            i.exchange_residual
                .is_none_or(|r| r < FLOOR_FACTOR * stopping.tolerance)
        })
        && least(recent, |i| i.residual) >= 0.5 * least(before, |i| i.residual)
}

/// Iterations over which [`at_arithmetic_floor`] looks for a residual that has stopped falling.
const FLOOR_WINDOW: usize = 12;
/// How far above the raised tolerance the residuals of the floor may sit.
const FLOOR_FACTOR: f64 = 200.;

/// The state an SCF ended in, in the scalar `R` it was solved in (the iteration record, the
/// options and the reports of the float64-only features are float64).
pub struct PeriodicResult<R: PeriodicReal = f64> {
    pub energy: R,
    pub free_energy: R,
    pub extrapolated_energy: R,
    pub fermi: R,
    pub converged: bool,
    pub history: Vec<Iteration>,
    pub eigenvalues: Vec<Vec<R>>,
    pub occupations: Vec<Vec<R>>,
    pub coefficients: Vec<StoredMatrix<R>>,
    pub matrices: Vec<StoredMatrix<R>>,
    pub density: Buffer<R>,
    pub moments: Buffer<Complex<R>>,
    pub potential: Buffer<R>,
    pub moment_potential: Buffer<Complex<R>>,
    pub kinetic_density: Option<Buffer<R>>,
    pub kinetic_potential: Option<Buffer<R>>,
    pub terms: [R; 5],
    pub magnetization: R,
    pub spin_orbit_energy: Option<R>,
    /// `E_U` (Hartree, already inside `energy`); `Some` only when the snapshot has a `hubbard` object.
    pub hubbard_energy: Option<R>,
    /// Shell occupations and operators of a DFT+U run.
    pub hubbard: Option<super::hubbard::Report<R>>,
    /// The projected matrices and the Hartree operator of the PAW spheres
    /// ([`super::sphere_hartree`]) a crystal with its setup block solved with.
    pub sphere: Option<super::sphere_hartree::Report<R>>,
    /// What of the sphere terms stays at the dataset's linearization at the reference atom, and
    /// why (`None` when the sphere Hartree and exchange-correlation are exact).
    pub sphere_linearization: Option<String>,
    /// The projector-space operator of each spin channel (one for a spinor) the converged
    /// Hamiltonian adds to the dataset's coupling: the DFT+U operator and the sphere Hartree
    /// operator, summed; empty when the run had neither ([`Self::projector_operator`]).
    pub projector_operators: Vec<DMatrix<Complex<R>>>,
    /// Implicit solvation energy and diagnostic state when `Crystal.solvent` is set.
    pub solvation: Option<super::solvation::SolvationState>,
    /// External electric field and dipole correction state when `Crystal.electric_field` is set.
    pub electric_field: Option<super::electric_field::ElectricFieldState>,
    pub options: Options,
    /// How each `k`-point of the crystal (in the order of `Crystal::points`) was diagonalized in
    /// the last iteration: by irrep blocks, or whole with the reason (`irreps::irrep_blocking`
    /// holds the reasons of the setup; a Hamiltonian that coupled the blocks adds its own).
    pub irrep_blocking: Vec<super::irreps::PointBlocking>,
    /// The bands this result has solved at lists of k-points off its mesh
    /// ([`super::analysis::bands_at`]), for the next call that asks for the same list.
    pub(crate) kept_bands: super::kept_bands::KeptBands,
    _memory: Reservation,
}

impl PeriodicResult {
    /// The electrons of each spin of the crystal `c` this result belongs to, from the occupations
    /// and the k-point weights (`derived::electron_counts`). A crystal whose operations exchange
    /// the two channels lists representatives of stars whose members hold the channels swapped,
    /// so a per-spin sum with the star weights is wrong; the state is its own exchange image, so
    /// each channel holds half the total (the rule that sets its cell moment to zero).
    pub fn electron_counts(&self, c: &Crystal) -> Result<[f64; 2]> {
        let occupations: Vec<f64> = self.occupations.iter().flatten().copied().collect();
        let weights: Vec<f64> = c.points.iter().map(|p| p.weight).collect();
        let [up, down] = mandacaru_math::derived::electron_counts(
            &occupations,
            c.spins,
            c.points.len(),
            c.bands(),
            &weights,
        )?;
        Ok(if c.flipped_operations() > 0 {
            [(up + down) / 2., (up + down) / 2.]
        } else {
            [up, down]
        })
    }
}
impl<R: PeriodicReal> PeriodicResult<R> {
    /// The result in the scalar `S`: every value widened exactly and rounded once. A float32 SCF
    /// is handed to the float64 readers (forces, stress, bands, ...) this way, and a float64
    /// start to a float32 SCF. The matrices keep how they are held (resident or on disk).
    pub fn converted<S: PeriodicReal>(
        &self,
        ctx: &mandacaru_math::Context,
    ) -> Result<PeriodicResult<S>>
    where
        Complex<R>: mandacaru_math::archive::Scalar,
        Complex<S>: mandacaru_math::archive::Scalar,
    {
        let one = |x: R| S::constant(x.report());
        let ones = |values: &[R]| -> Vec<S> { values.iter().map(|x| one(*x)).collect() };
        let real = |buffer: &Buffer<R>| -> Result<Buffer<S>> {
            let mut out = ctx.allocate::<S>(buffer.as_slice().len())?;
            for (to, from) in out.as_mut_slice().iter_mut().zip(buffer.as_slice()) {
                *to = one(*from);
            }
            Ok(out)
        };
        let complex = |buffer: &Buffer<Complex<R>>| -> Result<Buffer<Complex<S>>> {
            let mut out = ctx.allocate::<Complex<S>>(buffer.as_slice().len())?;
            for (to, from) in out.as_mut_slice().iter_mut().zip(buffer.as_slice()) {
                *to = Complex::new(one(from.re), one(from.im));
            }
            Ok(out)
        };
        let stored = |matrices: &[StoredMatrix<R>]| -> Result<Vec<StoredMatrix<S>>> {
            matrices
                .iter()
                .map(|stored| {
                    let archived = matches!(stored, StoredMatrix::Archived { .. });
                    let read = stored.matrix(ctx)?;
                    let value = read.map(|z| Complex::new(one(z.re), one(z.im)));
                    StoredMatrix::new(ctx, value, archived)
                })
                .collect()
        };
        Ok(PeriodicResult {
            energy: one(self.energy),
            free_energy: one(self.free_energy),
            extrapolated_energy: one(self.extrapolated_energy),
            fermi: one(self.fermi),
            converged: self.converged,
            history: self.history.clone(),
            eigenvalues: self.eigenvalues.iter().map(|row| ones(row)).collect(),
            occupations: self.occupations.iter().map(|row| ones(row)).collect(),
            coefficients: stored(&self.coefficients)?,
            matrices: stored(&self.matrices)?,
            density: real(&self.density)?,
            moments: complex(&self.moments)?,
            potential: real(&self.potential)?,
            moment_potential: complex(&self.moment_potential)?,
            kinetic_density: self.kinetic_density.as_ref().map(real).transpose()?,
            kinetic_potential: self.kinetic_potential.as_ref().map(real).transpose()?,
            terms: self.terms.map(one),
            magnetization: one(self.magnetization),
            spin_orbit_energy: self.spin_orbit_energy.map(one),
            hubbard_energy: self.hubbard_energy.map(one),
            hubbard: self.hubbard.as_ref().map(|report| report.converted()),
            sphere: self.sphere.as_ref().map(|report| report.converted()),
            sphere_linearization: self.sphere_linearization.clone(),
            projector_operators: self
                .projector_operators
                .iter()
                .map(|o| {
                    o.map(|z| Complex::new(S::constant(z.re.report()), S::constant(z.im.report())))
                })
                .collect(),
            solvation: self.solvation.clone(),
            electric_field: self.electric_field.clone(),
            options: self.options.clone(),
            irrep_blocking: self.irrep_blocking.clone(),
            kept_bands: Default::default(),
            _memory: ctx.reserve(self._memory.bytes())?,
        })
    }

    /// Format the `[IMPLICIT SOLVATION]` summary block for `.txt` reporting when active.
    pub fn solvation_txt(&self, crystal: &Crystal<R>) -> Option<String> {
        self.solvation
            .as_ref()
            .zip(crystal.solvent.as_ref())
            .map(|(state, model)| state.to_txt(model))
    }
}

pub(crate) mod checkpoint;
pub(crate) mod fields;
pub(crate) mod mixer;
pub(crate) mod scalar;
mod state;
use fields::electrostatic;
pub(super) use fields::{
    electrostatic_energy, exchange_correlation, exchange_correlation_in, local_potential,
    local_potential_in, magnetic_axial_rotations, reciprocal, reciprocal_in, spin_flips,
    star_average, sym_field, sym_pauli_fields, sym_spin_fields, sym_vector, GridFft, GridFftRef,
    LocalPotential, Spectral, SpectralIn,
};
use mixer::{pack, unpack, Mixer, MIXER_RESTART};
use scalar::Scf;

pub fn diagonalize<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    v: &[R],
    w: &[Complex<R>],
    kinetic_potential: Option<&[R]>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    // A DFT+U operator is not part of (v, w): this entry point would silently drop it.
    if c.hubbard.as_ref().is_some_and(|h| h.is_active()) {
        return Err(invalid(
            "diagonalize without the DFT+U operator of a DFT+U crystal; use diagonalize_with",
        ));
    }
    diagonalize_with(c, data, v, w, kinetic_potential, None)
}
/// [`diagonalize`] with the optional `p x p` DFT+U operator of this spin channel, added to the
/// moment operator before the `C O C^dagger` product.
pub fn diagonalize_with<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    v: &[R],
    w: &[Complex<R>],
    kinetic_potential: Option<&[R]>,
    hubbard: Option<&DMatrix<Complex<R>>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    // The exact exchange K(k) of a hybrid is not part of (v, w) either: this entry point would
    // silently diagonalize a different Hamiltonian.
    if c.screened_exchange()?.is_some() {
        return Err(invalid(
            "diagonalize_with without the exact exchange of a hybrid crystal; \
             use diagonalize_with_exchange",
        ));
    }
    diagonalize_with_exchange(c, data, v, w, kinetic_potential, hubbard, None)
}

/// [`diagonalize_with`] with an optional exact exchange matrix K(k), added as -fraction K(k).
pub fn diagonalize_with_exchange<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    v: &[R],
    w: &[Complex<R>],
    kinetic_potential: Option<&[R]>,
    hubbard: Option<&DMatrix<Complex<R>>>,
    exchange: Option<&DMatrix<Complex<R>>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    diagonalize_with_solver(
        c,
        data,
        v,
        w,
        kinetic_potential,
        hubbard,
        exchange,
        Eigensolver::Direct,
        1e-2,
        0.0,
        None,
    )
}

pub fn diagonalize_with_solver<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    v: &[R],
    w: &[Complex<R>],
    kinetic_potential: Option<&[R]>,
    hubbard: Option<&DMatrix<Complex<R>>>,
    exchange: Option<&DMatrix<Complex<R>>>,
    eigensolver: Eigensolver,
    switch_tolerance: f64,
    current_residual: f64,
    previous_y: Option<&DMatrix<Complex<R>>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    diagonalize_with_solver_ws(
        c,
        data,
        v,
        w,
        kinetic_potential,
        hubbard,
        exchange,
        eigensolver,
        switch_tolerance,
        current_residual,
        previous_y,
        None,
    )
}

pub fn diagonalize_with_solver_ws<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    v: &[R],
    w: &[Complex<R>],
    kinetic_potential: Option<&[R]>,
    hubbard: Option<&DMatrix<Complex<R>>>,
    exchange: Option<&DMatrix<Complex<R>>>,
    eigensolver: Eigensolver,
    switch_tolerance: f64,
    current_residual: f64,
    previous_y: Option<&DMatrix<Complex<R>>>,
    projector_ws: Option<&mut mandacaru_math::projection::ComplexProjectorWorkspace<R>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    diagonalize_with_sphere_ws(
        c,
        data,
        v,
        w,
        kinetic_potential,
        hubbard,
        None,
        exchange,
        eigensolver,
        switch_tolerance,
        current_residual,
        previous_y,
        projector_ws,
    )
}

/// [`diagonalize_with_exchange`] with the exact sphere operator of a float32 raw-basis result in
/// the dual projector layout (`sphere`, [`crate::solver::PeriodicResult::operator_parts`]): it is
/// applied through the dual projections of the point, beside the `hubbard` operator of the raw
/// layout.
pub(crate) fn diagonalize_with_exchange_sphere<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    v: &[R],
    w: &[Complex<R>],
    kinetic_potential: Option<&[R]>,
    hubbard: Option<&DMatrix<Complex<R>>>,
    sphere: Option<&DMatrix<Complex<R>>>,
    exchange: Option<&DMatrix<Complex<R>>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    diagonalize_with_sphere_ws(
        c,
        data,
        v,
        w,
        kinetic_potential,
        hubbard,
        sphere,
        exchange,
        Eigensolver::Direct,
        1e-2,
        0.0,
        None,
        None,
    )
}

fn diagonalize_with_sphere_ws<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    v: &[R],
    w: &[Complex<R>],
    kinetic_potential: Option<&[R]>,
    hubbard: Option<&DMatrix<Complex<R>>>,
    sphere: Option<&DMatrix<Complex<R>>>,
    exchange: Option<&DMatrix<Complex<R>>>,
    eigensolver: Eigensolver,
    switch_tolerance: f64,
    current_residual: f64,
    previous_y: Option<&DMatrix<Complex<R>>>,
    projector_ws: Option<&mut mandacaru_math::projection::ComplexProjectorWorkspace<R>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    let (eigenvalues, coefficients, ortho, _) = diagonalize_point(
        c,
        data,
        super::terms::Potentials {
            local: v,
            moments: w,
            kinetic: kinetic_potential,
            hubbard,
            sphere,
            exchange,
        },
        scalar::DiagOptions {
            eigensolver,
            switch_tolerance,
            current_residual,
            previous_y,
            irrep_projectors: None,
        },
        projector_ws,
    )?;
    Ok((eigenvalues, coefficients, ortho))
}

/// [`diagonalize`] in the scalar `R` the crystal is solved in: the eigenvalues, the AO and the
/// Lowdin eigenvectors of one `k`-point of a crystal whose Hamiltonian is the fixed part, the
/// compensation moments `w`, the local potential `v` and a meta-GGA's kinetic potential (a
/// spinor crystal's `v` and `w` are its Pauli channels). A DFT+U or a hybrid crystal is refused
/// by name: their operators are not among these arguments, and are never dropped.
pub fn diagonalize_in<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    v: &[R],
    w: &[Complex<R>],
    kinetic_potential: Option<&[R]>,
    eigensolver: Eigensolver,
    previous_y: Option<&DMatrix<Complex<R>>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    if c.hubbard.as_ref().is_some_and(|h| h.is_active()) {
        return Err(invalid(
            "the scalar-generic diagonalization has no DFT+U operator argument",
        ));
    }
    if c.screened_exchange()?.is_some() {
        return Err(invalid(
            "the scalar-generic diagonalization has no exact exchange argument",
        ));
    }
    let (eigenvalues, coefficients, ortho, _) = diagonalize_point(
        c,
        data,
        super::terms::Potentials {
            local: v,
            moments: w,
            kinetic: kinetic_potential,
            hubbard: None,
            sphere: None,
            exchange: None,
        },
        scalar::DiagOptions {
            eigensolver,
            switch_tolerance: 1e-2,
            current_residual: 0.0,
            previous_y,
            irrep_projectors: None,
        },
        None,
    )?;
    Ok((eigenvalues, coefficients, ortho))
}

/// The eigenvalues, the AO coefficients and the Lowdin eigenvectors of one `k`-point (a spinor's
/// `2m x 2m`, spin-major), in the scalar `R` of the crystal, and the part of its Hamiltonian
/// between the irrep blocks when the blocks were offered but the Hamiltonian coupled them (the
/// point was then solved whole).
pub(crate) fn diagonalize_point<R: PeriodicReal>(
    c: &Crystal<R>,
    data: &KPoint<R>,
    potential: super::terms::Potentials<'_, R>,
    diag: scalar::DiagOptions<'_, R>,
    projector_ws: Option<&mut mandacaru_math::projection::ComplexProjectorWorkspace<R>>,
) -> Result<scalar::Diagonalized<R>> {
    let h = if c.spinor {
        super::terms::spinor_hamiltonian(c, data, &potential)?
    } else {
        super::terms::hamiltonian(c, data, &potential, projector_ws)?
    };
    let mut coupled = None;
    if let Some(projectors) = diag.irrep_projectors {
        match projectors.solve_exact(&h)? {
            Ok((eigenvalues, coefficients, ortho)) => {
                return Ok((eigenvalues, coefficients, ortho, None));
            }
            Err(coupling) => coupled = Some(coupling),
        }
    }
    // A spinor's Lowdin matrix is the point's, block diagonal in spin; a collinear point's is
    // borrowed as it is.
    let spinor_lowdin;
    let lowdin = if c.spinor {
        spinor_lowdin = super::spinor::lowdin_block(data, c.m, true);
        &spinor_lowdin
    } else {
        &data.lowdin
    };
    let (eps, coefficients, y) = solve_in_basis(
        lowdin,
        h,
        diag.eigensolver,
        diag.switch_tolerance,
        diag.current_residual,
        diag.previous_y,
    )?;
    Ok((eps, coefficients, y, coupled))
}

/// The eigenvalues, the AO coefficients and the Lowdin eigenvectors of the Hamiltonian `h` of one
/// `k`-point (the non-orthogonal Bloch basis, `lowdin` its Lowdin matrix: a spinor's is block
/// diagonal), in the scalar `R` of the crystal. The iterative solvers stop at `1e-6` Hartree,
/// raised to thirty-two roundings where that is below what the arithmetic gives (float32; at
/// float64 as entered).
fn solve_in_basis<R: PeriodicReal>(
    lowdin: &DMatrix<Complex<R>>,
    h: DMatrix<Complex<R>>,
    eigensolver: Eigensolver,
    switch_tolerance: f64,
    current_residual: f64,
    previous_y: Option<&DMatrix<Complex<R>>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    let h_ortho = lowdin.adjoint() * h * lowdin;
    let h_ortho = (&h_ortho + h_ortho.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
    let tolerance = mandacaru_math::raised_tolerance::<R>(1e-6, 32);
    let (eps, y) = match eigensolver {
        Eigensolver::Direct => eigen(h_ortho)?,
        Eigensolver::Davidson => davidson(&h_ortho, previous_y, tolerance, 4)?,
        Eigensolver::RmmDiis => {
            if let Some(y_prev) = previous_y {
                rmm_diis(&h_ortho, y_prev, tolerance, 3)?
            } else {
                eigen(h_ortho)?
            }
        }
        Eigensolver::Mixed => {
            if current_residual < switch_tolerance {
                if let Some(y_prev) = previous_y {
                    rmm_diis(&h_ortho, y_prev, tolerance, 3)?
                } else {
                    davidson(&h_ortho, previous_y, tolerance, 4)?
                }
            } else {
                davidson(&h_ortho, previous_y, tolerance, 4)?
            }
        }
    };
    Ok((eps, lowdin * &y, y))
}
/// The fields of [`bare_hamiltonian`]: the electrostatic potential on the grid and the channel
/// potentials of zero electron density (the Gaussian ions' field, `conj(u_ion) + linear`).
pub(super) fn bare_fields(c: &Crystal) -> Result<(Buffer<f64>, Buffer<C64>)> {
    let n = c.grid.index.points();
    let mut fft = GridFft::for_crystal(c)?;
    let empty = c.context.allocate::<f64>(n)?;
    let field = electrostatic(
        c,
        &mut fft,
        empty.as_slice(),
        &vec![C64::default(); c.channels],
    )?;
    Ok((field.potential, field.moments))
}

/// The bare one-body operator `h(k)` of the crystal's PAW Hamiltonian at `point`: `fixed(k)` plus
/// the potential of the Gaussian ions on the grid and the couplings of the compensation charges
/// to the ions (the density-independent part of the electrostatics the SCF adds), with no Hartree
/// and no exchange-correlation term. The one-body part of the PAW-LCAO supercell Hamiltonian
/// (`molecular::periodic::paw`), whose two-body part carries the electron-electron Coulomb.
pub fn bare_hamiltonian(c: &Crystal, point: &KPoint) -> Result<Matrix> {
    let (potential, moments) = bare_fields(c)?;
    super::terms::hamiltonian(
        c,
        point,
        &super::terms::Potentials {
            local: potential.as_slice(),
            moments: moments.as_slice(),
            kinetic: None,
            hubbard: None,
            sphere: None,
            exchange: None,
        },
        None,
    )
}

/// The Hartree energy of the electrons of the density matrices `matrices` (one spin channel, the
/// solver's layout): the part of the crystal's electrostatic energy quadratic in the density,
/// `(E(rho, q) + E(-rho, -q)) / 2 - E(0, 0)`. The audit of the two-body integrals of the PAW-LCAO
/// supercell (`molecular::periodic::paw`) against the crystal's own electrostatics.
pub fn hartree_energy(
    c: &Crystal,
    matrices: &[mandacaru_math::storage::StoredMatrix],
) -> Result<f64> {
    if c.spins != 1 || c.spinor {
        return Err(invalid("the Hartree audit takes one scalar spin channel"));
    }
    let (rho, q) = density(c, matrices)?;
    let n = c.grid.index.points();
    let mut fft = GridFft::for_crystal(c)?;
    let mut minus = c.context.allocate::<f64>(n)?;
    for (to, from) in minus.as_mut_slice().iter_mut().zip(&rho.as_slice()[..n]) {
        *to = -from;
    }
    let negative: Vec<C64> = q.as_slice().iter().map(|v| -v).collect();
    let zero = c.context.allocate::<f64>(n)?;
    let plus = electrostatic_energy(c, &mut fft, &rho.as_slice()[..n], q.as_slice())?;
    let minus = electrostatic_energy(c, &mut fft, minus.as_slice(), &negative)?;
    let none = electrostatic_energy(
        c,
        &mut fft,
        zero.as_slice(),
        &vec![C64::default(); q.as_slice().len()],
    )?;
    Ok(0.5 * (plus + minus) - none)
}

/// The lanes of a crystal's spin channel and k-point tasks: the layout's `kpts`, refused when it
/// exceeds the `tasks` the crystal has (a layout never leaves lanes idle).
pub(super) fn kpoint_lanes<R: PeriodicReal>(c: &Crystal<R>, tasks: usize) -> Result<usize> {
    let kpts = c.context.layout().kpts;
    if kpts > tasks && !c.context.auto_layout() {
        return Err(invalid(format!(
            "parallelization kpts={kpts} exceeds the {tasks} k-point tasks of this crystal \
             ({} k-points x {} spin channels); the largest kpts is {tasks}",
            c.points.len(),
            c.spins
        )));
    }
    Ok(c.context.lanes(Level::Kpts, tasks))
}

/// Adds `w_t diag(phi_t^T D_t conj(phi_t))` of every term `t = 0..terms` (`term(t)` gives its
/// point, matrix, weight and field channel) into `out`, `channels` fields of the grid one after
/// the other. The grid is split into ranges of whole tiles, one per lane of the calling thread's
/// width, and every lane adds the terms in order on its range: each point receives the same
/// additions in the same order whatever the split, so the field does not depend on the processor
/// count or the layout. Each lane reads the matrices itself, one at a time.
pub(super) fn accumulate_densities<'a, R: PeriodicReal>(
    c: &'a Crystal<R>,
    terms: usize,
    term: impl Fn(usize) -> Result<(&'a KPoint<R>, DMatrix<Complex<R>>, R, usize)> + Sync,
    out: &mut [R],
) -> Result<()> {
    use mandacaru_math::projection::density_tile;
    let n = c.grid.index.points();
    let tile = density_tile(n);
    let tiles = n.div_ceil(tile);
    let lanes = c.context.lanes(Level::Threads, tiles);
    let bounds: Vec<usize> = (0..=lanes)
        .map(|l| (l * tiles / lanes * tile).min(n))
        .collect();
    // Lane `l` owns points `bounds[l]..bounds[l + 1]` of every channel.
    let mut ranges: Vec<(usize, Vec<&mut [R]>)> =
        (0..lanes).map(|l| (bounds[l], Vec::new())).collect();
    for mut field in out.chunks_mut(n) {
        for (l, range) in ranges.iter_mut().enumerate() {
            let (own, rest) = field.split_at_mut(bounds[l + 1] - bounds[l]);
            range.1.push(own);
            field = rest;
        }
    }
    c.context
        .run_lanes(Level::Threads, &mut ranges, |_, (first, fields)| {
            for t in 0..terms {
                let (point, matrix, weight, channel) = term(t)?;
                R::density_range(
                    &c.context,
                    &point.psi,
                    &matrix,
                    n,
                    weight,
                    *first,
                    fields[channel],
                )?;
            }
            Ok(())
        })
}

/// The density on the grid and the moments of the compensation charges of the density matrices
/// `matrices` of a crystal, in the scalar `R` the crystal is solved in.
pub fn density<R: PeriodicReal, M: MatrixSource<R> + Sync>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<(Buffer<R>, Buffer<Complex<R>>)> {
    density_on(c, Ranks::whole(), matrices)
}

/// [`density`] of a crystal whose k-points are split across `ranks`: `matrices` holds the density
/// matrices of the points this rank owns (placeholders elsewhere), and every rank ends with the
/// density of all of them, the sum over the points taken in the order of the points.
pub(super) fn density_on<R: PeriodicReal, M: MatrixSource<R> + Sync>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    matrices: &[M],
) -> Result<(Buffer<R>, Buffer<Complex<R>>)> {
    if c.spinor {
        c.require_whole("the spinor density")?;
        return super::spinor::density(c, matrices);
    }
    let visits: Vec<(usize, R)> = c
        .points
        .iter()
        .enumerate()
        .map(|(k, point)| (k, point.weight))
        .collect();
    density_over_on(c, ranks, matrices, &visits, None)
}

/// [`density`] summed over the listed `visits` (the index of a point of the crystal and the weight
/// it carries; `matrices` holds one density matrix per visit and spin channel, spin-major). With
/// `pairs`, the visits are the computed points of a [`Pairing`](super::pairing::Pairing) weighted
/// by their pairs: the density on the grid is the same at a point and at its partner, so the
/// weights carry the partner, and the matrix of the compensation moments is completed by the
/// conjugate partner's ([`Conjugation::completed`](super::pairing::Conjugation::completed)).
/// A scalar crystal only.
pub(super) fn density_over<R: PeriodicReal, M: MatrixSource<R> + Sync>(
    c: &Crystal<R>,
    matrices: &[M],
    visits: &[(usize, R)],
    pairs: Option<&super::pairing::Conjugation>,
) -> Result<(Buffer<R>, Buffer<Complex<R>>)> {
    density_over_on(c, Ranks::whole(), matrices, visits, pairs)
}

/// [`density_over`] on the ranks of a split crystal: each rank adds the visits of the points it
/// owns, and the running sums (the projected matrix and the density of the spin channel) pass
/// from rank to rank in rank order ([`Ranks::fold`]), so that every addition happens in the
/// order of the visits, as on one process.
pub(super) fn density_over_on<R: PeriodicReal, M: MatrixSource<R> + Sync>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    matrices: &[M],
    visits: &[(usize, R)],
    pairs: Option<&super::pairing::Conjugation>,
) -> Result<(Buffer<R>, Buffer<Complex<R>>)> {
    c.agree(ranks)?;
    if c.spinor {
        return Err(invalid(
            "a density over chosen points is formed for a scalar crystal only",
        ));
    }
    if !ranks.is_whole() && pairs.is_some() {
        return Err(Error::Unsupported(
            "a density over paired points is not formed on a group of ranks".into(),
        ));
    }
    let n = c.grid.index.points();
    let p = c.p;
    let nk = visits.len();
    if matrices.len() != c.spins * nk || visits.iter().any(|&(k, _)| k >= c.points.len()) {
        return Err(invalid(
            "a density needs one matrix per visited point and spin channel",
        ));
    }
    let mut rho = c.context.allocate::<R>(c.spins * n)?;
    let mut q = c.context.allocate::<Complex<R>>(c.channels)?;
    let mut projected = DMatrix::<Complex<R>>::zeros(p, p);
    // Both spin channels are summed over the k-points before either is averaged over the
    // operations: a spin flip averages the two with each other.
    let mut raw = c.context.allocate::<R>(c.spins * n)?;
    // The visits this rank owns, by index into `visits`.
    let own: Vec<usize> = (0..nk).filter(|&v| c.share.owns(visits[v].0)).collect();
    // The additions of the visits this rank owns to the projected matrix and the density of
    // channel `s`: the serial loop, restricted to the rank's points.
    let add = |s: usize, projected: &mut DMatrix<Complex<R>>, field: &mut [R]| -> Result<()> {
        for &visit in &own {
            let (k, weight) = visits[visit];
            let data = &c.points[k];
            let d = matrices[s * nk + visit].matrix(&c.context)?;
            *projected += data.projections.adjoint()
                * &*d
                * &data.projections
                * Complex::new(weight, R::ZERO);
        }
        accumulate_densities(
            c,
            own.len(),
            |t| {
                let (k, weight) = visits[own[t]];
                Ok((
                    &c.points[k],
                    (*matrices[s * nk + own[t]].matrix(&c.context)?).clone(),
                    weight,
                    0,
                ))
            },
            field,
        )
    };
    for s in 0..c.spins {
        if ranks.is_whole() {
            add(
                s,
                &mut projected,
                &mut raw.as_mut_slice()[s * n..(s + 1) * n],
            )?;
            continue;
        }
        // The projected matrix then the density of this channel, as one accumulator that passes
        // from rank to rank: each rank's additions follow the lower ranks'. The wire words are
        // float64 (an outside interface): each `R` is widened exactly and narrowed back, no
        // arithmetic happens on the wire.
        let split = 2 * p * p;
        let mut state = c.context.allocate::<f64>(split + n)?;
        for (j, z) in projected.iter().enumerate() {
            state.as_mut_slice()[2 * j] = z.re.report();
            state.as_mut_slice()[2 * j + 1] = z.im.report();
        }
        for (to, from) in state.as_mut_slice()[split..]
            .iter_mut()
            .zip(&raw.as_slice()[s * n..(s + 1) * n])
        {
            *to = from.report();
        }
        let mut field = c.context.allocate::<R>(n)?;
        ranks.fold(state.as_mut_slice(), &mut |state| {
            let (flat, wire) = state.split_at_mut(split);
            for (j, z) in projected.iter_mut().enumerate() {
                *z = Complex::new(R::constant(flat[2 * j]), R::constant(flat[2 * j + 1]));
            }
            for (to, from) in field.as_mut_slice().iter_mut().zip(wire.iter()) {
                *to = R::constant(*from);
            }
            add(s, &mut projected, field.as_mut_slice())?;
            for (j, z) in projected.iter().enumerate() {
                flat[2 * j] = z.re.report();
                flat[2 * j + 1] = z.im.report();
            }
            for (to, from) in wire.iter_mut().zip(field.as_slice()) {
                *to = from.report();
            }
            Ok(())
        })?;
        for (j, z) in projected.iter_mut().enumerate() {
            *z = Complex::new(
                R::constant(state.as_slice()[2 * j]),
                R::constant(state.as_slice()[2 * j + 1]),
            );
        }
        for (to, from) in raw.as_mut_slice()[s * n..(s + 1) * n]
            .iter_mut()
            .zip(&state.as_slice()[split..])
        {
            *to = R::constant(*from);
        }
    }
    if let Some(pairs) = pairs {
        projected = pairs.completed(&projected)?;
    }
    sym_spin_fields(c, raw.as_slice(), rho.as_mut_slice())?;
    let mut raw = c.context.allocate::<Complex<R>>(c.channels)?;
    for a in 0..c.channels {
        raw.as_mut_slice()[a] = (0..p)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| projected[(i, j)] * c.blocks.as_slice()[(a * p + j) * p + i])
            .sum();
    }
    for a in 0..c.channels {
        q.as_mut_slice()[a] = (0..c.channels)
            .map(|b| c.qsym.as_slice()[a * c.channels + b] * raw.as_slice()[b])
            .sum();
    }
    Ok((rho, q))
}
/// The energy terms of the density matrices `matrices` (with their density `rho`, moments `q`
/// and a meta-GGA's `tau`), by slot (`models::term`): the band energy of the fixed
/// one-body part, the electrostatics, the exchange-correlation and the constant. The caller adds
/// a hybrid's exact exchange to the exchange-correlation slot and the `+U` energy to its own.
pub(super) fn energy(
    c: &Crystal,
    fft: &mut GridFft,
    matrices: &[StoredMatrix],
    rho: &[f64],
    q: &[C64],
    tau: Option<&[f64]>,
) -> Result<Energies> {
    energy_on(c, Ranks::whole(), fft, matrices, rho, q, tau)
}

/// [`energy`] of a crystal split across `ranks`: each band-energy term belongs to one point, so
/// the ranks gather them, in the order of the points, and every rank adds them as one process does.
pub(super) fn energy_on(
    c: &Crystal,
    ranks: Ranks<'_>,
    fft: &mut GridFft,
    matrices: &[StoredMatrix],
    rho: &[f64],
    q: &[C64],
    tau: Option<&[f64]>,
) -> Result<Energies> {
    let fft = match fft {
        GridFft::Float64(fft) => return energy_in(c, ranks, fft, matrices, rho, q, tau),
        fft => fft,
    };
    c.agree(ranks)?;
    let total = total_density(c, rho)?;
    let band = band_energy(c, ranks, matrices)?;
    let mut electro_energy = electrostatic_energy(c, fft, total.as_slice(), q)?;
    if let Some(solv) = fields::crystal_solvation_state(c, total.as_slice(), q)? {
        electro_energy += solv.e_total;
    }
    if let Some(ef) = super::electric_field::crystal_electric_field_state(c, total.as_slice(), q)? {
        electro_energy += ef.e_dc;
    }
    let xc_energy = if c.spinor || !matches!(c.functional.as_str(), "lda" | "pbe") {
        exchange_correlation(c, fft, rho, tau)?.energy
    } else {
        super::fields::energy(c, fft.as_ref(), rho, c.spins)?
    };
    Ok(energy_slots(c.constant, band, electro_energy, xc_energy))
}

/// [`energy_on`] in the scalar `R` of the crystal: the band energy, the electrostatics, the
/// exchange-correlation and the constant are all of it.
pub fn energy_in<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    fft: &mut Fft3<R>,
    matrices: &[M],
    rho: &[R],
    q: &[Complex<R>],
    tau: Option<&[R]>,
) -> Result<Energies<R>> {
    c.agree(ranks)?;
    let total = total_density(c, rho)?;
    let band = band_energy(c, ranks, matrices)?;
    let mut electro_energy = fields::electrostatic_energy_in(c, fft, total.as_slice(), q)?;
    if let Some(solv) = fields::crystal_solvation_state(c, total.as_slice(), q)? {
        electro_energy += R::constant(solv.e_total);
    }
    if let Some(ef) = super::electric_field::crystal_electric_field_state(c, total.as_slice(), q)? {
        electro_energy += R::constant(ef.e_dc);
    }
    let xc_energy = if c.spinor || !matches!(c.functional.as_str(), "lda" | "pbe") {
        fields::exchange_correlation_in(c, fft, rho, tau)?.energy
    } else {
        super::fields::energy_in(c, fft, rho, c.spins)?
    };
    Ok(energy_slots(c.constant, band, electro_energy, xc_energy))
}

fn energy_slots<R: PeriodicReal>(constant: R, band: R, hartree: R, xc: R) -> Energies<R> {
    let mut energies = Energies::default();
    energies.add(EnergySlot::OneBody, band);
    energies.add(EnergySlot::Hartree, hartree);
    energies.add(EnergySlot::Xc, xc);
    energies.add(EnergySlot::Constant, constant);
    energies
}

/// The charge density `rho` of the spin layout of the crystal, summed over the spin channels.
fn total_density<R: PeriodicReal>(c: &Crystal<R>, rho: &[R]) -> Result<Buffer<R>> {
    let n = c.grid.index.points();
    let mut total = c.context.allocate::<R>(n)?;
    for k in 0..n {
        total.as_mut_slice()[k] = if c.spinor {
            rho[k]
        } else {
            running_sum((0..c.spins).map(|s| rho[s * n + k]))
        };
    }
    Ok(total)
}

/// The band energy of the fixed one-body part: the term of every point this rank owns, spin
/// channel by spin channel, gathered over the ranks in the order of the points.
fn band_energy<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    ranks: Ranks<'_>,
    matrices: &[M],
) -> Result<R> {
    let own = (0..c.spins)
        .flat_map(|s| {
            c.points
                .iter()
                .enumerate()
                .filter(|(k, _)| c.share.owns(*k))
                .map(move |(k, d)| (s, k, d))
        })
        .map(|(s, k, d)| {
            let matrix = matrices[s * c.points.len() + k].matrix(&c.context)?;
            if c.spinor {
                Ok(d.weight * super::spinor::fixed_energy(d, &matrix, c.m))
            } else if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
                Ok(d.weight * (&*matrix * &d.fixed).trace().re)
            } else {
                // `tr(D F)` is a sum over the matrix of terms of both signs (the fixed part holds
                // the kinetic energy): at float32 the accumulator keeps each rounding.
                let mut trace = mandacaru_math::Accumulator::new(R::ZERO);
                for j in 0..matrix.ncols() {
                    for i in 0..matrix.nrows() {
                        let (a, b) = (matrix[(i, j)], d.fixed[(j, i)]);
                        trace.add(a.re * b.re);
                        trace.add(-(a.im * b.im));
                    }
                }
                Ok(d.weight * trace.total())
            }
        })
        .collect::<Result<Vec<R>>>()?;
    if ranks.is_whole() {
        return Ok(running_sum(own.iter().copied()));
    }
    // The wire words are float64: widened exactly and narrowed back, no arithmetic on the wire.
    let wire: Vec<f64> = own.iter().map(|v| v.report()).collect();
    let gathered = ranks.gather_sets(c.share.total, c.spins, 1, &wire)?;
    Ok(running_sum(gathered.iter().map(|v| R::constant(*v))))
}
/// Whether `error` is the memory budget refusing a request, the one error a repeated SCF that
/// does not fit beside the first run's result may be dropped for.
fn is_memory_refusal(error: &Error) -> bool {
    matches!(
        error,
        Error::Budget { .. } | Error::Allocation | Error::LayoutBudget(_)
    )
}

/// What an SCF of `c` reserves on entry: `(retained, reserved)`. `retained` is what it keeps for
/// the iteration record (`max_iterations` records) and the DFT+U state (`hub_bytes`) once the loop
/// is done; `reserved` adds the mixed state (the fields, the moments and, for a hybrid, the exchange
/// operators of `exchange_len` numbers), which the loop gives back.
fn entry_figures<R: PeriodicReal>(
    c: &Crystal<R>,
    options: &Options,
    hub_bytes: usize,
    meta: bool,
    exchange_len: usize,
) -> Result<(usize, usize)> {
    let n = c.grid.index.points();
    let retained = product(&[options.max_iterations, 128])?
        .checked_add(hub_bytes)
        .ok_or(Error::Overflow)?;
    let reserved = retained
        .checked_add(product(&[
            c.field_channels() * n * (1 + usize::from(meta)) + c.channels + exchange_len,
            16,
            8,
        ])?)
        .ok_or(Error::Overflow)?;
    Ok((retained, reserved))
}

/// Compute Fermi level, per-point band occupations (each about `0..degeneracy`: the corrected
/// tetrahedron weights stray slightly outside), and electronic entropy (`-T S` in Hartree) for
/// either smearing or Bloechl-corrected tetrahedron integration. Every row holds the crystal's
/// `bands()` levels: levels of another count (the scalar orbitals of a spinor crystal's guess)
/// go through [`occupations_of_levels`] with their own degeneracy.
pub(crate) fn compute_occupations<R: PeriodicReal>(
    c: &Crystal<R>,
    eigenvalues: &[Vec<R>],
    options: &Options,
) -> Result<(R, Vec<Vec<R>>, R)> {
    if eigenvalues.iter().any(|row| row.len() != c.bands()) {
        return Err(invalid(
            "every k-point must hold the crystal's bands to be occupied at its degeneracy",
        ));
    }
    occupations_of_levels(c, eigenvalues, options, R::constant(c.degeneracy()))
}

/// [`compute_occupations`] of levels that each hold `degeneracy` electrons: the crystal's own
/// (`Crystal::degeneracy`) for its bands, two for the scalar orbitals of a spinor crystal's
/// starting guess (a scalar level is a spin pair even when the crystal's levels are spinors).
pub(crate) fn occupations_of_levels<R: PeriodicReal>(
    c: &Crystal<R>,
    eigenvalues: &[Vec<R>],
    options: &Options,
    degeneracy: R,
) -> Result<(R, Vec<Vec<R>>, R)> {
    if options.smearing == Smearing::Tetrahedron {
        return tetrahedron_occupations(c, eigenvalues, degeneracy);
    }
    smeared_occupations_in(c, eigenvalues, options, degeneracy)
}

/// [`occupations_of_levels`] of a smearing (not the tetrahedron, whose weights are
/// `tetrahedron_occupations`) in the scalar `R` of the crystal: the Fermi level, the occupations
/// and the entropy `-T S` are all of it, the width rounded once.
pub fn smeared_occupations_in<R: PeriodicReal>(
    c: &Crystal<R>,
    eigenvalues: &[Vec<R>],
    options: &Options,
    degeneracy: R,
) -> Result<(R, Vec<Vec<R>>, R)> {
    if options.smearing == Smearing::Tetrahedron {
        return Err(Error::Unsupported(
            "a smearing of the electrons does not give tetrahedron weights".into(),
        ));
    }
    let weights: Vec<R> = (0..c.spins)
        .flat_map(|_| c.points.iter().map(|p| p.weight))
        .collect();
    let width = R::constant(options.width);
    let target_electrons = options
        .electrons_override
        .map(R::constant)
        .unwrap_or(c.electrons);
    let mu = spectrum::fermi(
        eigenvalues,
        &weights,
        target_electrons,
        options.smearing,
        width,
        degeneracy,
    )?;
    let occupations: Vec<Vec<R>> = eigenvalues
        .iter()
        .map(|e| {
            e.iter()
                .map(|e| degeneracy * options.smearing.occupation((*e - mu) / width))
                .collect()
        })
        .collect();
    let entropy = -width
        * degeneracy
        * eigenvalues
            .iter()
            .zip(&weights)
            .map(|(eps, w)| {
                *w * eps
                    .iter()
                    .map(|e| options.smearing.entropy((*e - mu) / width))
                    .sum::<R>()
            })
            .sum::<R>();
    Ok((mu, occupations, entropy))
}

fn tetrahedron_occupations<R: PeriodicReal>(
    c: &Crystal<R>,
    eigenvalues: &[Vec<R>],
    degeneracy: R,
) -> Result<(R, Vec<Vec<R>>, R)> {
    let nk = c.points.len();
    // The levels the caller holds per point: the crystal's bands, or the scalar orbitals of a
    // spinor crystal's starting guess (half as many).
    let bands = eigenvalues.first().map_or(0, Vec::len);
    if nk == 0
        || bands == 0
        || eigenvalues.len() != c.spins * nk
        || eigenvalues.iter().any(|e| e.len() != bands)
    {
        return Err(invalid("eigenvalues must match crystal spins and k-points"));
    }
    let desc = c
        .description
        .as_ref()
        .and_then(|d| d.recipe.as_ref())
        .ok_or_else(|| {
            invalid("tetrahedron smearing requires a crystal with setup mesh metadata")
        })?;
    let (size, gamma) = desc
        .mesh
        .ok_or_else(|| invalid("tetrahedron smearing requires a regular k-point mesh"))?;
    if !gamma {
        return Err(invalid(
            "tetrahedron smearing requires a Gamma-centered k-point mesh",
        ));
    }
    let shape = c.grid.index.shape();
    let a = c.grid.step.column(0) * shape[0] as f64;
    let b = c.grid.step.column(1) * shape[1] as f64;
    let d = c.grid.step.column(2) * shape[2] as f64;
    let rows = [a[0], a[1], a[2], b[0], b[1], b[2], d[0], d[1], d[2]];
    let tet = super::tetrahedron::TetrahedronMesh::from_cell_rows(size, &rows)?;
    let n_full = tet.points();
    // Map each full-mesh point `i` (in `TetrahedronMesh` canonical order) to its irreducible
    // index `k` in `0..nk`.
    let full_to_irr: Vec<usize> = if nk == n_full {
        let kpts: Vec<[f64; 3]> = c.points.iter().map(|p| p.fractional).collect();
        let indices = tet.indices(&kpts)?;
        let mut map = vec![0usize; n_full];
        for (k, &idx) in indices.iter().enumerate() {
            map[idx] = k;
        }
        map
    } else {
        let sym_ops: Vec<([i32; 9], bool)> = c
            .description
            .as_ref()
            .and_then(|d| d.operations.as_ref())
            .map(|sym| {
                let flags = sym.anti_unitary.as_deref();
                sym.rotations
                    .iter()
                    .enumerate()
                    .map(|(i, &r)| (r, flags.is_some_and(|f| f[i])))
                    .collect()
            })
            .unwrap_or_default();
        let time_reversal = desc.time_reversal && sym_ops.iter().all(|&(_, au)| !au);
        let reduced = spectrum::mesh_signed(&c.context, size, true, &sym_ops, time_reversal)?;
        let full_indices = tet.indices(&reduced.full)?;
        let mut full_lookup = std::collections::HashMap::with_capacity(n_full);
        for (pos, &pt) in reduced.full.iter().enumerate() {
            full_lookup.insert(spectrum::key(pt), pos);
        }
        let mut star_to_irr = vec![None; reduced.points.len()];
        for (k, p) in c.points.iter().enumerate() {
            let pos = full_lookup
                .get(&spectrum::key(p.fractional))
                .copied()
                .ok_or_else(|| {
                    invalid("tetrahedron smearing could not match irreducible k-point to full mesh")
                })?;
            star_to_irr[reduced.mapping[pos]] = Some(k);
        }
        let mut map = vec![0usize; n_full];
        for (pos, &tet_idx) in full_indices.iter().enumerate() {
            let k = star_to_irr[reduced.mapping[pos]].ok_or_else(|| {
                invalid("tetrahedron smearing could not match star to irreducible k-point")
            })?;
            map[tet_idx] = k;
        }
        map
    };

    let mut full_eps = vec![R::ZERO; c.spins * n_full * bands];
    for s in 0..c.spins {
        for (tet_idx, &k) in full_to_irr.iter().enumerate() {
            let dst = (s * n_full + tet_idx) * bands;
            full_eps[dst..dst + bands].copy_from_slice(&eigenvalues[s * nk + k]);
        }
    }
    let mu = tet.fermi_level(&full_eps, c.spins, bands, c.electrons, degeneracy)?;
    let mut occupations = vec![vec![R::ZERO; bands]; c.spins * nk];
    for s in 0..c.spins {
        let slice = &full_eps[s * n_full * bands..(s + 1) * n_full * bands];
        let full_w = tet.occupation_weights(slice, bands, mu, true)?;
        for (tet_idx, &k) in full_to_irr.iter().enumerate() {
            let scale = degeneracy / (R::constant(n_full as f64) * c.points[k].weight);
            for b in 0..bands {
                occupations[s * nk + k][b] += scale * full_w[tet_idx * bands + b];
            }
        }
    }
    Ok((mu, occupations, R::ZERO))
}

impl Crystal {
    pub fn solve(&self, options: &Options) -> Result<PeriodicResult> {
        self.solve_with(options, None, None)
    }

    /// The SCF of a crystal of the float32 precision: the crystal is converted to `f32` (its
    /// samples shared, its tables rounded once), `run` solves it in float32 arithmetic, and the
    /// result is widened exactly for the float64 readers (forces, stress, bands, ...) that have
    /// not been ported to float32 yet. The conversion is TEMPORARY: it ends with the last of those
    /// readers.
    fn in_float32(
        &self,
        initial: Option<&PeriodicResult>,
        shifts: Option<&[Matrix]>,
        run: impl FnOnce(
            &Crystal<f32>,
            Option<&PeriodicResult<f32>>,
            Option<&[DMatrix<Complex<f32>>]>,
        ) -> Result<PeriodicResult<f32>>,
    ) -> Result<PeriodicResult> {
        let narrow = self.converted::<f32>()?;
        let initial = initial
            .map(|state| state.converted::<f32>(&self.context))
            .transpose()?;
        let shifts: Option<Vec<DMatrix<Complex<f32>>>> = shifts.map(|operators| {
            operators
                .iter()
                .map(|m| m.map(|z| Complex::new(z.re as f32, z.im as f32)))
                .collect()
        });
        run(&narrow, initial.as_ref(), shifts.as_deref())?.converted(&self.context)
    }

    /// [`Crystal::solve_ranked`] in the precision of the crystal.
    fn solve_in_precision(
        &self,
        ranks: Ranks<'_>,
        options: &Options,
        initial: Option<&PeriodicResult>,
        shifts: Option<&[Matrix]>,
        hubbard_override: Option<&super::hubbard::Spec>,
        checkpoint: Option<&Schedule>,
    ) -> Result<PeriodicResult> {
        let excess = options
            .electrons_override
            .map(|ne| ne - self.electrons)
            .unwrap_or(0.0);
        self.solvation_excess_electrons
            .store(excess.to_bits(), std::sync::atomic::Ordering::Relaxed);
        if self.precision == mandacaru_math::storage::Precision::Float32 {
            return self.in_float32(initial, shifts, |c, initial, shifts| {
                c.solve_ranked(
                    ranks,
                    options,
                    initial,
                    shifts,
                    hubbard_override,
                    checkpoint,
                )
            });
        }
        self.solve_ranked(
            ranks,
            options,
            initial,
            shifts,
            hubbard_override,
            checkpoint,
        )
    }

    /// The SCF with every `k`-point diagonalized whole, the reference the irrep blocks of
    /// [`Crystal::solve`] are held to (`irreps::irrep_blocking` lists which points it blocks).
    pub fn solve_unblocked(&self, options: &Options) -> Result<PeriodicResult> {
        if self.precision == mandacaru_math::storage::Precision::Float32 {
            return self.in_float32(None, None, |c, initial, shifts| {
                c.solve_from_mode(options, initial, shifts, None, None, false)
            });
        }
        self.solve_from_mode(options, None, None, None, None, false)
    }

    /// The SCF from `initial` (or the crystal's own start) with optional `shifts`.
    ///
    /// A run that ends at `max_iterations` unconverged is repeated, and a repeat that converges
    /// replaces it; every run that converges is the first one, untouched. Two repeats, in order:
    ///
    /// * DFT+U from the shell table's moment seed can fail to settle: a shell with a partly
    ///   filled d or f set (an isolated Ni atom) has a ring of nearly degenerate orbital
    ///   orderings of its holes, and the spherical start sits on a saddle between them. The SCF
    ///   is repeated from every integer diagonal start the table's electron counts allow
    ///   ([`Spec::integer_starts`]), and the converged run of lowest free energy replaces it.
    ///   A run given an `initial` state, one seeded with explicit occupations and one for
    ///   which no start converges are not repeated this way.
    /// * A magnetic crystal can start on a saddle of the mixed state (the Ni triangle with
    ///   flipped moments and U: the moment collapses to 0.01 Bohr magneton in a few iterations and
    ///   the extrapolation of the stored steps then wanders on a plateau 7.7 mHa above the state
    ///   it cannot leave). The SCF is repeated from the same start with a mixer that drops its
    ///   history when the residual grows ([`MIXER_RESTART`]).
    pub fn solve_with(
        &self,
        options: &Options,
        initial: Option<&PeriodicResult>,
        shifts: Option<&[Matrix]>,
    ) -> Result<PeriodicResult> {
        self.solve_with_hubbard(options, initial, shifts, None)
    }

    pub(crate) fn solve_with_hubbard(
        &self,
        options: &Options,
        initial: Option<&PeriodicResult>,
        shifts: Option<&[Matrix]>,
        hubbard_override: Option<&super::hubbard::Spec>,
    ) -> Result<PeriodicResult> {
        self.solve_in_precision(
            Ranks::whole(),
            options,
            initial,
            shifts,
            hubbard_override,
            None,
        )
    }

    /// [`Crystal::solve`] that writes a checkpoint every few iterations and, when the schedule
    /// names one, continues from a checkpoint ([`checkpoint`]): the continued run ends with the
    /// bits of the run that was never stopped.
    pub fn solve_checkpointed(
        &self,
        options: &Options,
        schedule: &Schedule,
    ) -> Result<PeriodicResult> {
        self.solve_in_precision(Ranks::whole(), options, None, None, None, Some(schedule))
    }

    /// [`Crystal::solve`] of the crystal this rank of `ranks` built (`Distributed::solve_on`):
    /// every rank diagonalizes the k-points it owns, and the density, the Fermi level and the
    /// energy are the sums over all the points, taken in the order of the points, so every rank
    /// returns the result of one process, bit for bit. The repeat of [`Crystal::solve_with`] is
    /// taken together: the ranks check that they agree on whether the first run converged, and
    /// each says whether it has room to start the repeat beside the result it holds; the repeat
    /// runs only if every rank has, and otherwise every rank keeps the first run, as one process
    /// does when the repeat does not fit. A memory error inside the repeat cannot be kept the
    /// same way (the ranks are inside the same collective operations, and a rank that stops
    /// answers them as another operation), so it raises, naming the error, on the rank that met
    /// it, and the group ends with that error.
    ///
    /// Each rank's [`PeriodicResult`] holds the coefficients and density matrices of its own points
    /// (empty matrices for the others') and the eigenvalues and occupations of all of them.
    /// Several ranks run scalar, semilocal crystals with no DFT+U, shifts or exchange; any other
    /// raises.
    pub(crate) fn solve_on(&self, ranks: Ranks<'_>, options: &Options) -> Result<PeriodicResult> {
        self.solve_in_precision(ranks, options, None, None, None, None)
    }

    /// [`Crystal::solve_on`] with a checkpoint schedule ([`Crystal::solve_checkpointed`]): rank 0
    /// writes the file, every rank reads the one it resumes from.
    pub(crate) fn solve_checkpointed_on(
        &self,
        ranks: Ranks<'_>,
        options: &Options,
        schedule: &Schedule,
    ) -> Result<PeriodicResult> {
        self.solve_in_precision(ranks, options, None, None, None, Some(schedule))
    }
}

/// The float32 crystal's SCF, in float32 throughout: scalar and spinor crystals, whole or reduced
/// mesh, smearing or tetrahedron, meta-GGA, DFT+U, hybrid exchange, level shifts, irrep blocks and
/// checkpoints. A group of ranks needs a crystal built on it ([`Crystal::agree`]), which only the
/// float64 setup builds.
impl Crystal<f32> {
    pub fn solve(&self, options: &Options) -> Result<PeriodicResult<f32>> {
        self.solve_ranked(Ranks::whole(), options, None, None, None, None)
    }

    /// [`Crystal::solve`] from `initial` (or the crystal's own start) with optional level
    /// `shifts` (one `p x p` operator per spin channel in the projector basis, the `+U` operator's
    /// frame).
    pub fn solve_with(
        &self,
        options: &Options,
        initial: Option<&PeriodicResult<f32>>,
        shifts: Option<&[DMatrix<Complex<f32>>]>,
    ) -> Result<PeriodicResult<f32>> {
        self.solve_ranked(Ranks::whole(), options, initial, shifts, None, None)
    }

    /// [`Crystal::solve`] that writes a checkpoint every few iterations and continues from one
    /// ([`checkpoint`]): the continued run ends with the bits of the run that was never stopped.
    pub fn solve_checkpointed(
        &self,
        options: &Options,
        schedule: &Schedule,
    ) -> Result<PeriodicResult<f32>> {
        self.solve_ranked(Ranks::whole(), options, None, None, None, Some(schedule))
    }
}

// The methods are private to the crate: the crate-private `Scf` bound names no item a caller can
// reach.
#[allow(private_bounds)]
impl<R: Scf> Crystal<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// Whether this rank has room to start another SCF beside the result it holds: what the
    /// SCF reserves on entry, before its first collective operation (the iteration record, the
    /// mixed fields and moments, the density and the moments themselves). Nothing is kept.
    fn has_room_for_another_run(
        &self,
        options: &Options,
        hubbard_override: Option<&super::hubbard::Spec>,
    ) -> Result<bool> {
        let hub = hubbard_override.or(self.hubbard.as_ref());
        let hub_bytes = match hub {
            Some(h) => h.bytes(self)?,
            None => 0,
        };
        let meta = mandacaru_models::functional(&self.functional)?.requires_tau;
        let exchange_len = if self.screened_exchange()?.is_some() {
            super::exchange_state::len(self)
        } else {
            0
        };
        let (_, reserved) = entry_figures(self, options, hub_bytes, meta, exchange_len)?;
        let arrays = product(&[self.field_channels(), self.grid.index.points(), 8])?
            .checked_add(product(&[self.channels, 16])?)
            .and_then(|bytes| bytes.checked_add(reserved))
            .ok_or(Error::Overflow)?;
        match self.context.reserve(arrays) {
            Ok(_) => Ok(true),
            Err(error) if is_memory_refusal(&error) => Ok(false),
            Err(error) => Err(error),
        }
    }

    fn solve_ranked(
        &self,
        ranks: Ranks<'_>,
        options: &Options,
        initial: Option<&PeriodicResult<R>>,
        shifts: Option<&[DMatrix<Complex<R>>]>,
        hubbard_override: Option<&super::hubbard::Spec>,
        checkpoint: Option<&Schedule>,
    ) -> Result<PeriodicResult<R>> {
        let first = self.solve_from_hubbard(
            options,
            initial,
            shifts,
            None,
            (None, true, ranks, checkpoint),
            hubbard_override,
        )?;
        if ranks.same(first.converged, "whether the SCF converged")? {
            return Ok(first);
        }
        // The retry holds the first run's arrays too: a budget it cannot fit keeps the first. On
        // a group the ranks cannot keep the first one by one (see `solve_on`): the error ends the
        // group.
        let retained = |error: &mandacaru_math::Error| ranks.is_whole() && is_memory_refusal(error);
        if let Some(spec) = hubbard_override.or(self.hubbard.as_ref()).filter(|h| {
            initial.is_none()
                && h.is_active()
                && h.shells
                    .iter()
                    .all(|s| matches!(s.seed, super::hubbard::Seed::Moment { .. }))
        }) {
            let mut best: Option<PeriodicResult<R>> = None;
            for start in spec.integer_starts(self)? {
                let run = match self.solve_from_hubbard(
                    options,
                    None,
                    shifts,
                    Some(&start),
                    (None, true, ranks, None),
                    hubbard_override,
                ) {
                    Ok(run) => run,
                    Err(error) if retained(&error) => break,
                    Err(error) => return Err(error),
                };
                if run.converged
                    && best
                        .as_ref()
                        .is_none_or(|b| run.free_energy < b.free_energy)
                {
                    best = Some(run);
                }
            }
            if let Some(best) = best {
                return Ok(best);
            }
        }
        if options.algorithm == ScfAlgorithm::Diis && options.history > 1 {
            if !ranks
                .repeat_together(|| self.has_room_for_another_run(options, hubbard_override))?
            {
                return Ok(first);
            }
            match self.solve_from_hubbard(
                options,
                initial,
                shifts,
                None,
                (Some(MIXER_RESTART), true, ranks, None),
                hubbard_override,
            ) {
                Ok(run) => {
                    if ranks.same(run.converged, "whether the repeated SCF converged")? {
                        return Ok(run);
                    }
                }
                Err(error) if retained(&error) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(first)
    }

    fn solve_from_mode(
        &self,
        options: &Options,
        initial: Option<&PeriodicResult<R>>,
        shifts: Option<&[DMatrix<Complex<R>>]>,
        start: Option<&[Vec<C64>]>,
        restart: Option<f64>,
        use_double_group_blocking: bool,
    ) -> Result<PeriodicResult<R>> {
        self.solve_from_hubbard(
            options,
            initial,
            shifts,
            start,
            (restart, use_double_group_blocking, Ranks::whole(), None),
            None,
        )
    }

    fn solve_from_hubbard(
        &self,
        options: &Options,
        initial: Option<&PeriodicResult<R>>,
        shifts: Option<&[DMatrix<Complex<R>>]>,
        start: Option<&[Vec<C64>]>,
        (restart, use_double_group_blocking, ranks, checkpoint): (
            Option<f64>,
            bool,
            Ranks<'_>,
            Option<&Schedule>,
        ),
        hubbard_override: Option<&super::hubbard::Spec>,
    ) -> Result<PeriodicResult<R>> {
        let c = self;
        let ctx = &c.context;
        let n = c.grid.index.points();
        let nk = c.points.len();
        let m = c.bands();
        let meta = mandacaru_models::functional(&c.functional)?.requires_tau;
        let hub = hubbard_override.or(c.hubbard.as_ref());
        let active = hub.is_some_and(|h| h.is_active());
        c.agree(ranks)?;
        if !ranks.is_whole() {
            refuse_on_group(Features {
                spinor: c.spinor,
                hubbard: active,
                hybrid: c.screened_exchange()?.is_some(),
                meta_gga: meta,
                shifts: shifts.is_some(),
            })?;
        }
        // The k-points this rank owns and the `(spin, k-point)` tasks they make (`spin * nk + k`,
        // in the order the results of the whole crystal are listed).
        let owned_tasks: Vec<usize> = (0..c.spins)
            .flat_map(|s| c.share.points.clone().map(move |k| s * nk + k))
            .collect();
        let hub_bytes = match hub {
            Some(h) => h.bytes(c)?,
            None => 0,
        };
        let hybrid = c.screened_exchange()?;
        // The spinor XC evaluates the collinear functional in the local spin frame
        // (`spinor::exchange_correlation`). rVV10 depends on the charge alone, n_up + n_dn, and
        // on its gradient, sigma_uu + 2 sigma_ud + sigma_dd = |grad n|^2, both exact in that
        // frame, so PBE+rVV10 is supported.
        // A meta-GGA (r2SCAN, r2SCAN+rVV10) uses the spinor kinetic density in the same frame
        // (`fields::kinetic_density`, `spinor::exchange_correlation`).
        let definition = mandacaru_models::functional(&c.functional)?;
        if c.spinor
            && hybrid.is_none()
            && !matches!(
                definition.semilocal,
                mandacaru_models::Semilocal::Lda
                    | mandacaru_models::Semilocal::Pbe
                    | mandacaru_models::Semilocal::RegPbe
                    | mandacaru_models::Semilocal::R2scan
            )
        {
            return Err(invalid(
                "periodic spinor XC currently requires LDA, PBE, r2SCAN, their rVV10 forms or HSE06",
            ));
        }
        if let Some(sh) = shifts {
            let valid = |m: &DMatrix<Complex<R>>| {
                m.nrows() == m.ncols() && (m.nrows() == c.p || (c.spinor && m.nrows() == 2 * c.p))
            };
            if sh.len() != c.spins || sh.iter().any(|m| !valid(m)) {
                return Err(invalid(
                    "shift operators must match spins and projector dimension",
                ));
            }
        }
        if options.max_iterations == 0
            || options.history == 0
            || options.history > 32
            || !options.tolerance.is_finite()
            || options.tolerance <= 0.
            || !options.density_tolerance.is_finite()
            || options.density_tolerance <= 0.
            || !options.width.is_finite()
            || (options.smearing != Smearing::Tetrahedron && options.width <= 0.)
            || options.width < 0.
            || !options.mixing.is_finite()
            || options.mixing <= 0.
            || options.mixing > 1.
            || options
                .spin_mixing
                .is_some_and(|s| !s.is_finite() || s <= 0. || s > 1.)
        {
            return Err(invalid(
                "invalid periodic SCF iteration, convergence, smearing or mixing options",
            ));
        }
        ctx.run(|| {
            let held = c.share.points.len();
            let archive_matrices = ctx.offloads(product(&[c.spins, held, m, m, 32])?);
            // The mixed state: the fields, the moments and, for a hybrid, the exchange operators.
            let exchange_len = if hybrid.is_some() {
                super::exchange_state::len(c)
            } else {
                0
            };
            let (retained, reserved) = entry_figures(c, options, hub_bytes, meta, exchange_len)?;
            let mut memory = ctx.reserve(reserved)?;
            // The spin channel and k-point tasks of every iteration run on `kpts` lanes of the
            // layout, each with its own projector workspace and its share of the transient
            // matrix work; a layout whose lanes do not fit in the budget is refused, not shrunk.
            let tasks = owned_tasks.len();
            let lanes = kpoint_lanes(c, tasks)?;
            let transient = product(&[c.p, c.p, 16, 12])?
                .checked_add(product(&[m, m, 16, 16])?)
                .ok_or(mandacaru_math::Error::Overflow)?;
            let lanes = ctx.fit_lanes(
                Level::Kpts,
                lanes,
                transient
                    .checked_add(
                        mandacaru_math::projection::ComplexProjectorWorkspace::<R>::bytes(m, n)?,
                    )
                    .ok_or(mandacaru_math::Error::Overflow)?,
            )?;
            let _projector_work = ctx.reserve(product(&[c.p, c.p, 16, 12, lanes])?)?;
            let _matrix_work = ctx.reserve(product(&[m, m, 16, 16, lanes])?)?;
            let mut fft = R::fft_for(c)?;
            let mut rho = ctx.allocate::<R>(c.field_channels() * n)?;
            let mut q = ctx.allocate::<Complex<R>>(c.channels)?;
            if let Some(init) = initial {
                if init.density.as_slice().len() != c.field_channels() * n
                    || init.moments.as_slice().len() != c.channels
                {
                    return Err(invalid("initial result does not match crystal dimensions"));
                }
                rho.as_mut_slice().copy_from_slice(init.density.as_slice());
                q.as_mut_slice().copy_from_slice(init.moments.as_slice());
            } else {
                for k in 0..n {
                    if c.spinor {
                        rho.as_mut_slice()[k] = c.initial.as_slice()[k];
                        if !c.time_reversal {
                            for a in 0..3 {
                                rho.as_mut_slice()[(a + 1) * n + k] =
                                    c.initial_m.as_slice()[a * n + k];
                            }
                        }
                    } else if c.spins == 1 {
                        rho.as_mut_slice()[k] = c.initial.as_slice()[k];
                    } else {
                        let half = R::constant(0.5);
                        rho.as_mut_slice()[k] =
                            half * (c.initial.as_slice()[k] + c.initial_m.as_slice()[k]);
                        rho.as_mut_slice()[n + k] =
                            half * (c.initial.as_slice()[k] - c.initial_m.as_slice()[k]);
                    }
                }
                q.as_mut_slice().copy_from_slice(c.initial_q.as_slice());
            }
            let mut tau = match (initial, meta) {
                (Some(init), true) => {
                    if let Some(k) = &init.kinetic_density {
                        let mut t = ctx.allocate::<R>(k.as_slice().len())?;
                        t.as_mut_slice().copy_from_slice(k.as_slice());
                        Some(t)
                    } else {
                        Some(super::fields::initial_kinetic_density(c, options)?)
                    }
                }
                (None, true) => Some(super::fields::initial_kinetic_density(c, options)?),
                _ => None,
            };
            let mut previous: Option<R> = None;
            let mut history = vec![];
            let mut mixer = Mixer::<R> {
                history: vec![],
                gram: vec![],
                spec: None,
                spec32: None,
                restart,
            };
            let mut projector_ws: Vec<_> = (0..lanes)
                .map(|_| mandacaru_math::projection::ComplexProjectorWorkspace::new(ctx, m, n).ok())
                .collect();
            // DFT+U: the shell occupations that define the operator are part of the mixed state.
            let mut hub_in = match (hub, initial) {
                (Some(h), Some(init)) if active => {
                    if let Some(rep) = &init.hubbard {
                        rep.occupations.clone()
                    } else {
                        h.start(c)?
                    }
                }
                (Some(h), _) if active => match start {
                    Some(start) => super::hubbard::round(start),
                    None => h.start(c)?,
                },
                _ => vec![],
            };
            // The sphere Hartree: the projected matrix of every atom that defines the operator is
            // part of the mixed state; it starts at the reference atom (no remainder), or at the
            // matrices of the result this run continues from.
            let sphere = c.sphere_hartree()?;
            let mut sphere_in: Vec<Vec<Complex<R>>> = match (&sphere, initial) {
                // A result keeps its blocks in the raw projector layout; the SCF of a float32
                // raw-basis crystal mixes them in the dual one ([`SphereHartree::working`]).
                (Some(spheres), Some(init)) => match &init.sphere {
                    Some(report) => spheres.to_working(&report.state),
                    None => spheres.working().reference_blocks(),
                },
                (Some(spheres), None) => spheres.working().reference_blocks(),
                _ => vec![],
            };
            // Exact exchange of a hybrid: K_in defines the diagonalization, is mixed with the density
            // and starts at zero, the first iteration being the semilocal one.
            let mut exchange_in = match hybrid {
                Some(_) => super::exchange_state::zeros(c),
                None => vec![],
            };
            // The k-points solved by irrep blocks (the little group of k, scalar or spinor), the
            // projectors held in the memory budget as they are built; a point whose projectors the
            // budget cannot hold solves whole.
            let blocking_stage = ctx.stage("irrep blocking");
            let (irrep_blocks, _blocks_memory) = {
                use super::irreps::{KBlocking, WholeReason};
                if use_double_group_blocking {
                    super::irreps::irrep_blocking_among(c, c.share.points.clone())?
                } else {
                    (vec![KBlocking::Whole(WholeReason::Off); nk], Vec::new())
                }
            };
            drop(blocking_stage);
            let mut exchange_energy = R::ZERO;
            let mut coupled: Vec<Option<f64>> = vec![None; nk];
            let mut previous_y: Vec<Option<DMatrix<Complex<R>>>> = vec![None; c.spins * nk];
            // The checkpoint of this run, and the iteration it continues from.
            let plan = match checkpoint {
                Some(schedule) => Some(checkpoint::Plan::new(
                    c,
                    options,
                    schedule,
                    Features {
                        spinor: c.spinor,
                        hubbard: active,
                        hybrid: hybrid.is_some(),
                        meta_gga: meta,
                        shifts: shifts.is_some(),
                    },
                    initial.is_some() || start.is_some(),
                    sphere_in.iter().map(Vec::len).sum(),
                    sphere.as_ref().is_some_and(|s| s.is_dual()),
                )?),
                None => None,
            };
            let mut first_iteration = 1;
            if let Some(resumed) = match &plan {
                Some(plan) => plan.resume(c, ranks, options, &owned_tasks)?,
                None => None,
            } {
                let (done, saved) = resumed.apply(
                    c,
                    options,
                    rho.as_mut_slice(),
                    q.as_mut_slice(),
                    &mut mixer,
                    &mut sphere_in,
                    sphere
                        .as_ref()
                        .map(|s| move |blocks: &[Vec<Complex<R>>]| s.to_working(blocks))
                        .as_ref()
                        .map(|f| f as &dyn Fn(&[Vec<Complex<R>>]) -> Vec<Vec<Complex<R>>>),
                    previous_y.as_mut_slice(),
                )?;
                first_iteration = done + 1;
                previous = saved.last().map(|it| R::constant(it.free_energy));
                history = saved;
            }
            // The exact sphere terms enter once the SCF has settled ([`super::sphere_hartree::SPHERE_START_RESIDUAL`]): a
            // state far from the reference atom gives the stiff one-center operators entries of
            // tens of Hartree, which drive the first iterations to a state of their own. A run
            // that continues from a state with sphere blocks has them from the start.
            let mut sphere_live = sphere
                .as_ref()
                .is_some_and(|spheres| sphere_in != spheres.working().reference_blocks());
            // Float32, raw projector basis: the sphere terms are formed in the dual layout from the
            // dual projections of the points.
            let sphere_dual = sphere.as_ref().is_some_and(|spheres| spheres.is_dual());
            for iteration in first_iteration..=options.max_iterations {
                let potential_stage = ctx.stage("SCF potential");
                let LocalPotential {
                    local: v,
                    moments: w,
                    kinetic: kinetic_potential,
                } = R::local_potential(
                    c,
                    &mut fft,
                    rho.as_slice(),
                    q.as_slice(),
                    tau.as_ref().map(|t| t.as_slice()),
                )?;
                drop(potential_stage);
                let hub_operators_per_k: Option<Vec<Vec<DMatrix<Complex<R>>>>> = match hub {
                    Some(h) if active => Some(h.operators_per_k(c, &hub_in)?),
                    _ => None,
                };
                let effective_operators: Option<Vec<Vec<DMatrix<Complex<R>>>>> =
                    match (hub_operators_per_k, shifts) {
                        (Some(mut ops), Some(sh)) => {
                            let per_k_shifts = sh.len() == c.spins * nk;
                            for (s_idx, spin_ops) in ops.iter_mut().enumerate() {
                                for (k_idx, op) in spin_ops.iter_mut().enumerate() {
                                    let s = if per_k_shifts {
                                        &sh[s_idx * nk + k_idx]
                                    } else {
                                        &sh[s_idx]
                                    };
                                    if op.nrows() == 2 * c.p && s.nrows() == c.p {
                                        for block in 0..2 {
                                            let mut dst =
                                                op.view_mut((block * c.p, block * c.p), (c.p, c.p));
                                            dst += s;
                                        }
                                    } else {
                                        *op += s;
                                    }
                                }
                            }
                            Some(ops)
                        }
                        (None, Some(sh)) => {
                            if sh.len() == c.spins * nk {
                                Some(
                                    (0..c.spins)
                                        .map(|s| sh[s * nk..(s + 1) * nk].to_vec())
                                        .collect(),
                                )
                            } else {
                                Some(sh.iter().map(|s| vec![s.clone(); nk]).collect())
                            }
                        }
                        (Some(ops), None) => Some(ops),
                        (None, None) => None,
                    };
                let sphere_evaluation = match &sphere {
                    Some(spheres) if sphere_live => {
                        Some(spheres.working().evaluate(ctx, c.p, &sphere_in)?)
                    }
                    _ => None,
                };
                let sphere_operators = sphere_evaluation
                    .as_ref()
                    .filter(|_| !sphere_dual)
                    .map(|e| e.operators.clone());
                let sphere_dual_operators = sphere_evaluation
                    .as_ref()
                    .filter(|_| sphere_dual)
                    .map(|e| e.operators.as_slice());
                let diagonalizing_operators: Option<Vec<Vec<DMatrix<Complex<R>>>>> =
                    match (&effective_operators, &sphere_operators) {
                        (ops, None) => ops.clone(),
                        (Some(ops), Some(extra)) => Some(
                            ops.iter()
                                .enumerate()
                                .map(|(s, spin_ops)| {
                                    let own = &extra[s.min(extra.len() - 1)];
                                    spin_ops
                                        .iter()
                                        .map(|o| {
                                            let mut sum = o.clone();
                                            super::sphere_hartree::add_to(&mut sum, own);
                                            sum
                                        })
                                        .collect()
                                })
                                .collect(),
                        ),
                        (None, Some(extra)) => Some(
                            (0..if c.spinor { 1 } else { c.spins })
                                .map(|s| vec![extra[s.min(extra.len() - 1)].clone(); nk])
                                .collect(),
                        ),
                    };
                let current_residual = history
                    .last()
                    .map_or(f64::INFINITY, |it: &Iteration| it.residual);
                // One task per spin channel and k-point this rank owns (index `s * nk + k`), each
                // today's serial eigensolve on its own lane; the results are taken in index
                // order, so they do not depend on the layout.
                let diagonalizing = ctx.stage("k-point eigensolves");
                let solved = ctx.map_tasks(Level::Kpts, &mut projector_ws, tasks, |ws, task| {
                    let idx = owned_tasks[task];
                    let (s, k_idx) = (idx / nk, idx % nk);
                    diagonalize_point(
                        c,
                        &c.points[k_idx],
                        super::terms::Potentials {
                            local: if c.spinor {
                                v.as_slice()
                            } else {
                                &v.as_slice()[s * n..(s + 1) * n]
                            },
                            moments: w.as_slice(),
                            // A spinor's v_tau, like its v, is one block per Pauli channel.
                            kinetic: kinetic_potential.as_ref().map(|v| {
                                if c.spinor {
                                    v.as_slice()
                                } else {
                                    &v.as_slice()[s * n..(s + 1) * n]
                                }
                            }),
                            hubbard: diagonalizing_operators.as_ref().map(|o| &o[s][k_idx]),
                            sphere: sphere_dual_operators.map(|o| &o[s.min(o.len() - 1)]),
                            exchange: hybrid.map(|_| &exchange_in[idx]),
                        },
                        scalar::DiagOptions {
                            eigensolver: options.eigensolver,
                            switch_tolerance: options.switch_tolerance,
                            current_residual,
                            previous_y: previous_y[idx].as_ref(),
                            irrep_projectors: irrep_blocks[k_idx].projectors(),
                        },
                        ws.as_mut(),
                    )
                })?;
                drop(diagonalizing);
                // The record of the last iteration: the largest part between the blocks of a
                // point whose Hamiltonian coupled them (over its spin channels).
                coupled.fill(None);
                // Every list below is the whole crystal's, in the order `s * nk + k`: the
                // points of other ranks hold an empty matrix, and their eigenvalues arrive
                // from their owners.
                let mut eigenvalues: Vec<Vec<R>> = vec![Vec::new(); c.spins * nk];
                let mut coefficients = (0..c.spins * nk)
                    .map(|_| StoredMatrix::new(ctx, DMatrix::<Complex<R>>::zeros(0, 0), false))
                    .collect::<Result<Vec<_>>>()?;
                for (&idx, (eps, coeff, y_ortho, coupling)) in owned_tasks.iter().zip(solved) {
                    if let Some(coupling) = coupling {
                        let slot = &mut coupled[idx % nk];
                        *slot = Some(slot.map_or(coupling, |seen: f64| seen.max(coupling)));
                    }
                    previous_y[idx] = Some(y_ortho);
                    eigenvalues[idx] = eps;
                    coefficients[idx] = StoredMatrix::new(ctx, coeff, archive_matrices)?;
                }
                if !ranks.is_whole() {
                    // The wire words of the ranks are 64 bits whatever the scalar.
                    let mut own = Vec::with_capacity(owned_tasks.len() * m);
                    for &idx in &owned_tasks {
                        if eigenvalues[idx].len() != m {
                            return Err(invalid("a k-point returned the wrong number of bands"));
                        }
                        own.extend(eigenvalues[idx].iter().map(|e| e.report()));
                    }
                    let all = ranks.gather_sets(c.share.total, c.spins, m, &own)?;
                    for (idx, eps) in eigenvalues.iter_mut().enumerate() {
                        if !c.share.owns(idx % nk) {
                            *eps = all[idx * m..(idx + 1) * m]
                                .iter()
                                .map(|e| R::constant(*e))
                                .collect();
                        }
                    }
                }
                let occupations_stage = ctx.stage("SCF occupations");
                let (mu, occupations, entropy) = compute_occupations(c, &eigenvalues, options)?;
                drop(occupations_stage);
                let matrices_stage = ctx.stage("SCF density matrices");
                let mut units = vec![(); lanes];
                let owned_matrices = ctx
                    .map_tasks(Level::Kpts, &mut units, tasks, |_, task| {
                        let idx = owned_tasks[task];
                        let c = coefficients[idx].matrix(ctx)?;
                        Ok(&*c
                            * DMatrix::from_diagonal(&DVector::from_iterator(
                                m,
                                occupations[idx].iter().map(|f| Complex::new(*f, R::ZERO)),
                            ))
                            * c.adjoint())
                    })?
                    .into_iter()
                    .map(|d| StoredMatrix::new(ctx, d, archive_matrices))
                    .collect::<Result<Vec<_>>>()?;
                // Every list is the whole crystal's; the points of other ranks are empty.
                let mut matrices = (0..c.spins * nk)
                    .map(|_| StoredMatrix::new(ctx, DMatrix::<Complex<R>>::zeros(0, 0), false))
                    .collect::<Result<Vec<_>>>()?;
                for (&idx, matrix) in owned_tasks.iter().zip(owned_matrices) {
                    matrices[idx] = matrix;
                }
                drop(matrices_stage);
                // A magnetic spinor: the output state at the spin-orbit-optimal rigid orientation.
                let (coefficients, matrices) = if c.spinor {
                    match super::spinor::optimal_rotation(c, &matrices)? {
                        Some(u) => {
                            let mut turned = Vec::with_capacity(coefficients.len());
                            for coefficient in &coefficients {
                                turned.push(StoredMatrix::<R>::new(
                                    ctx,
                                    super::spinor::rotate_rows(&*coefficient.matrix(ctx)?, c.m, &u),
                                    archive_matrices,
                                )?);
                            }
                            let mut rotated = Vec::with_capacity(matrices.len());
                            for matrix in &matrices {
                                rotated.push(StoredMatrix::<R>::new(
                                    ctx,
                                    super::spinor::rotate_density(&*matrix.matrix(ctx)?, c.m, &u),
                                    archive_matrices,
                                )?);
                            }
                            (turned, rotated)
                        }
                        None => (coefficients, matrices),
                    }
                } else {
                    (coefficients, matrices)
                };
                let density_stage = ctx.stage("SCF density");
                let (output, qout) = density_on(c, ranks, &matrices)?;
                drop(density_stage);
                let sphere_out = match &sphere {
                    Some(spheres) => {
                        let working = spheres.working();
                        let mut blocks =
                            working.blocks(&c.projected_on(ranks, &matrices, spheres.is_dual())?);
                        working.complete(c, &mut blocks)?;
                        Some(blocks)
                    }
                    None => None,
                };
                // The sphere energies of the output state, from the evaluation at the input state
                // that made the Hamiltonian (exact Hartree, first-order step of the xc).
                let (sphere_hartree, sphere_xc) = match (&sphere, &sphere_out, &sphere_evaluation) {
                    (Some(spheres), Some(blocks), Some(at)) => {
                        spheres.working().energies_toward(at, &sphere_in, blocks)?
                    }
                    _ => (R::ZERO, R::ZERO),
                };
                let hub_out = match hub {
                    Some(h) if active => Some(h.occupations(c, &matrices)?),
                    _ => None,
                };
                let hub_energy = match (hub, &hub_out) {
                    (Some(h), Some(n)) => h.energy(c, n)?,
                    _ => R::ZERO,
                };
                let tauout: Option<Buffer<R>> = if meta {
                    Some(super::fields::kinetic_density(c, &matrices)?)
                } else {
                    None
                };
                let exchange_out = match hybrid {
                    Some(_) => {
                        let exchange = c.hybrid_exchange(&matrices, options.exxdiv_treatment)?;
                        exchange_energy = exchange.energy;
                        exchange.operators
                    }
                    None => vec![],
                };
                let exchange_residual = match hybrid {
                    Some((_, fraction)) => Some(super::exchange_state::residual(
                        c,
                        fraction,
                        &exchange_in,
                        &exchange_out,
                    )),
                    None => None,
                };
                let energy_stage = ctx.stage("SCF energy");
                let mut terms = R::energy_on(
                    c,
                    ranks,
                    &mut fft,
                    &matrices,
                    output.as_slice(),
                    qout.as_slice(),
                    tauout.as_ref().map(|t| t.as_slice()),
                )?;
                drop(energy_stage);
                if hybrid.is_some() {
                    terms.add(EnergySlot::Xc, exchange_energy);
                }
                terms.add(EnergySlot::Hubbard, hub_energy);
                terms.add(EnergySlot::Hartree, sphere_hartree);
                terms.add(EnergySlot::Xc, sphere_xc);
                let energy = terms.total();
                let free = energy + entropy;
                let packing_stage = ctx.stage("SCF mixer");
                let mut x = pack(
                    c,
                    rho.as_slice(),
                    q.as_slice(),
                    tau.as_ref().map(|t| t.as_slice()),
                );
                let mut y = pack(
                    c,
                    output.as_slice(),
                    qout.as_slice(),
                    tauout.as_ref().map(|t| t.as_slice()),
                );
                // Past `unit_from` the mixer's metric is the plain sum: the DFT+U occupations
                // and, for a hybrid, the exchange operators after them. A hybrid with DFT+U mixes
                // both sections (`[fields | +U occupations | exchange operators]`), restored
                // below from `unit_from..exchange_from` and `exchange_from..`.
                let unit_from = if hub_out.is_some() || sphere_out.is_some() || hybrid.is_some() {
                    x.len()
                } else {
                    usize::MAX
                };
                if let Some(out) = &hub_out {
                    x.extend(super::hubbard::flatten(&hub_in));
                    y.extend(super::hubbard::flatten(out));
                }
                let sphere_from = x.len();
                if let Some(out) = &sphere_out {
                    x.extend(super::hubbard::flatten(&sphere_in));
                    // Before the terms are switched on the blocks have no residual.
                    y.extend(super::hubbard::flatten(if sphere_live {
                        out
                    } else {
                        &sphere_in
                    }));
                }
                let exchange_from = x.len();
                if hybrid.is_some() {
                    // The first iteration had no exchange to start from: it enters the mixer at its
                    // own output, so the second one diagonalizes with K of the first density.
                    let built = super::exchange_state::flatten(&exchange_out);
                    x.extend(if iteration == 1 {
                        built.clone()
                    } else {
                        super::exchange_state::flatten(&exchange_in)
                    });
                    y.extend(built);
                }
                let dv = R::constant(c.grid.index.dv());
                let kinetic_residual =
                    tau.as_ref().zip(tauout.as_ref()).map_or(R::ZERO, |(a, b)| {
                        running_sum(
                            a.as_slice()
                                .iter()
                                .zip(b.as_slice())
                                .map(|(a, b)| (*a - *b).mag()),
                        ) * dv
                    });
                let residual = running_sum(
                    x[..c.field_channels() * n]
                        .iter()
                        .zip(&y)
                        .map(|(a, b)| (a.re - b.re).mag()),
                ) * dv;
                let moment_residual = q
                    .as_slice()
                    .iter()
                    .zip(qout.as_slice())
                    .map(|(a, b)| nalgebra::ComplexField::modulus(a - b))
                    .fold(R::ZERO, |m, v| if v > m { v } else { m })
                    .report();
                let moment_residual =
                    sphere_out
                        .as_ref()
                        .filter(|_| sphere_live)
                        .map_or(moment_residual, |out| {
                            sphere_in
                                .iter()
                                .zip(out)
                                .flat_map(|(a, b)| a.iter().zip(b))
                                .map(|(a, b)| nalgebra::ComplexField::modulus(*a - *b).report())
                                .fold(moment_residual, f64::max)
                        });
                let moment_residual = hub_out.as_ref().map_or(moment_residual, |out| {
                    hub_in
                        .iter()
                        .zip(out)
                        .flat_map(|(a, b)| a.iter().zip(b))
                        .map(|(a, b)| nalgebra::ComplexField::modulus(*a - *b).report())
                        .fold(moment_residual, f64::max)
                });
                drop(packing_stage);
                let magnetization = if c.spinor {
                    super::spinor::magnetic_moment(c, &matrices)?
                } else if spin_flips(c)?.is_some() {
                    // The occupations are those of the representatives, and a spin flip carries
                    // the moment of one onto minus the moment of its image: the average over the
                    // operations is zero (the up and down channels are one state).
                    R::ZERO
                } else if c.spins == 2 {
                    running_sum((0..nk).map(|k| {
                        c.points[k].weight
                            * (running_sum(occupations[k].iter().copied())
                                - running_sum(occupations[nk + k].iter().copied()))
                    }))
                } else {
                    R::ZERO
                };
                let delta = previous.map(|p| (free - p).report());
                history.push(Iteration {
                    iteration,
                    free_energy: free.report(),
                    delta,
                    residual: residual.report(),
                    moment_residual,
                    magnetization: magnetization.report(),
                    kinetic_residual: kinetic_residual.report(),
                    exchange_residual,
                });
                ctx.report(|| {
                    let row = mandacaru_math::progress::Progress::new("crystal_scf")
                        .count("iteration", iteration)
                        .energy("energy", free.report())
                        .energy_if("delta", delta)
                        .number("residual", residual.report());
                    if c.spins == 2 {
                        row.number("moment", magnetization.report())
                    } else {
                        row
                    }
                });
                // The tolerances of a scalar that cannot resolve them are raised to what its
                // arithmetic gives (energies of a few Hartree at some roundings, the density
                // residual over the electrons); float64 resolves what is asked, as entered.
                let stopping = {
                    let energy_scale =
                        (free.report().abs().ceil().max(1.) as u32).saturating_mul(16);
                    let electron_scale =
                        (c.electrons.report().ceil().max(1.) as u32).saturating_mul(16);
                    Options {
                        tolerance: mandacaru_math::raised_tolerance::<R>(
                            options.tolerance,
                            energy_scale,
                        )
                        .report(),
                        density_tolerance: mandacaru_math::raised_tolerance::<R>(
                            options.density_tolerance,
                            electron_scale,
                        )
                        .report(),
                        ..options.clone()
                    }
                };
                let converged = (sphere.is_none() || sphere_live)
                    && (history
                        .last()
                        .is_some_and(|last: &Iteration| last.converged(&stopping))
                        || (R::PRECISION == mandacaru_math::storage::Precision::Float32
                            && at_arithmetic_floor(&history, &stopping)));
                if converged || iteration == options.max_iterations {
                    let mut eigenvalues = eigenvalues;
                    for e in eigenvalues.iter_mut().flatten() {
                        *e += c.reference;
                    }
                    memory.shrink_to(retained)?;
                    let spin_orbit_energy = if c.spinor {
                        Some(super::spinor::spin_orbit_energy(c, &matrices)?)
                    } else {
                        None
                    };
                    let hubbard = match hub {
                        Some(h) => {
                            let (n, operators) = match (hub_out, effective_operators) {
                                (Some(n), Some(o)) => {
                                    let ops = if h.projector
                                        == mandacaru_models::hubbard::Projector::Raw
                                    {
                                        o.into_iter().map(|mut v| v.remove(0)).collect()
                                    } else {
                                        h.operators(c, &n)?
                                    };
                                    (n, ops)
                                }
                                _ => {
                                    let n = h.occupations(c, &matrices)?;
                                    let o = h.operators(c, &n)?;
                                    (n, o)
                                }
                            };
                            Some(h.report(n, operators))
                        }
                        None => None,
                    };
                    let solvation = if c.solvent.is_some() {
                        let total_out = total_density(c, output.as_slice())?;
                        fields::crystal_solvation_state(c, total_out.as_slice(), qout.as_slice())?
                    } else {
                        None
                    };
                    let electric_field = if c.electric_field.as_ref().is_some_and(|s| s.is_active())
                    {
                        let total_out = total_density(c, output.as_slice())?;
                        super::electric_field::crystal_electric_field_state(
                            c,
                            total_out.as_slice(),
                            qout.as_slice(),
                        )?
                    } else {
                        None
                    };
                    // The report keeps the blocks the Hamiltonian of this iteration was made from (the
                    // input state): its operators are the ones the spectrum was diagonalized with, so
                    // a band read off-mesh, or from a saved state, replays the converged spectrum. The
                    // energies are those of the output state in the result's energy.
                    let sphere_report = match &sphere {
                        Some(spheres) if sphere_live => Some(spheres.report(
                            ctx,
                            c.p,
                            sphere_in.clone(),
                            (sphere_hartree, sphere_xc),
                        )?),
                        _ => None,
                    };
                    return Ok(PeriodicResult {
                        energy,
                        free_energy: free,
                        extrapolated_energy: if options.smearing == Smearing::MethfesselPaxton
                            || options.smearing == Smearing::Tetrahedron
                        {
                            free
                        } else {
                            R::constant(0.5) * (energy + free)
                        },
                        fermi: mu + c.reference,
                        converged,
                        history,
                        eigenvalues,
                        occupations,
                        coefficients,
                        matrices,
                        density: output,
                        moments: qout,
                        potential: v,
                        moment_potential: w,
                        kinetic_density: tauout,
                        kinetic_potential,
                        terms: {
                            let slot = |s| terms.get(s).unwrap_or(R::ZERO);
                            [
                                slot(EnergySlot::OneBody),
                                slot(EnergySlot::Hartree),
                                slot(EnergySlot::Xc),
                                slot(EnergySlot::Constant),
                                entropy,
                            ]
                        },
                        magnetization,
                        spin_orbit_energy,
                        hubbard_energy: hubbard.as_ref().map(|_| hub_energy),
                        projector_operators: super::sphere_hartree::combined_operators(
                            c.spinor,
                            hubbard.as_ref(),
                            sphere_report.as_ref(),
                        ),
                        hubbard,
                        sphere: sphere_report,
                        sphere_linearization: if sphere.is_some() && !sphere_live {
                            Some(
                                "the SCF stopped before the sphere terms were switched on"
                                    .to_string(),
                            )
                        } else {
                            c.sphere_linearization()
                        },
                        solvation,
                        electric_field,
                        options: options.clone(),
                        irrep_blocking: irrep_blocks
                            .iter()
                            .zip(&coupled)
                            .map(|(how, coupling)| how.outcome(*coupling))
                            .collect(),
                        kept_bands: Default::default(),
                        _memory: memory,
                    });
                }
                let mixing_stage = ctx.stage("SCF mixer");
                let next = mixer.next(
                    c,
                    &mut fft,
                    x,
                    y,
                    options,
                    c.spins == 2 && iteration <= 12,
                    unit_from,
                )?;
                unpack(
                    c,
                    &next,
                    rho.as_mut_slice(),
                    q.as_mut_slice(),
                    tau.as_mut().map(|t| t.as_mut_slice()),
                );
                drop(mixing_stage);
                if hub_out.is_some() {
                    super::hubbard::restore(&mut hub_in, &next[unit_from..sphere_from]);
                }
                if sphere_out.is_some() {
                    super::hubbard::restore(&mut sphere_in, &next[sphere_from..exchange_from]);
                }
                // The terms are switched on at the blocks of the state the SCF has reached, with a
                // new history: the mixer's earlier steps describe a Hamiltonian without them.
                if !sphere_live && residual.report() < super::sphere_hartree::SPHERE_START_RESIDUAL
                {
                    if let Some(blocks) = &sphere_out {
                        sphere_in = blocks.clone();
                        sphere_live = true;
                        mixer.history.clear();
                        mixer.gram.clear();
                    }
                }
                if hybrid.is_some() {
                    super::exchange_state::restore(&mut exchange_in, &next[exchange_from..]);
                }
                previous = Some(free);
                if let Some(plan) = &plan {
                    plan.step(
                        c,
                        ranks,
                        iteration,
                        (rho.as_slice(), q.as_slice(), &history, &mixer),
                        &super::hubbard::flatten(&sphere_in),
                        &owned_tasks,
                        previous_y.as_slice(),
                    )?;
                }
            }
            unreachable!()
        })
    }
}

impl Crystal {
    pub fn frozen_occupations(
        &self,
        ground_state: &PeriodicResult,
        shifts: Option<&[Matrix]>,
    ) -> Result<Vec<Vec<C64>>> {
        self.frozen_occupations_with(ground_state, shifts, None)
    }

    pub(crate) fn frozen_occupations_with(
        &self,
        ground_state: &PeriodicResult,
        shifts: Option<&[Matrix]>,
        hubbard_override: Option<&super::hubbard::Spec>,
    ) -> Result<Vec<Vec<C64>>> {
        let c = self;
        let hub = hubbard_override.or(c.hubbard.as_ref()).ok_or_else(|| {
            invalid("frozen_occupations needs a crystal with a hubbard specification")
        })?;
        let ctx = &c.context;
        let n = c.grid.index.points();
        let nk = c.points.len();
        let m = c.bands();
        let v = ground_state.potential.as_slice();
        let w = ground_state.moment_potential.as_slice();
        let kinetic_potential = ground_state
            .kinetic_potential
            .as_ref()
            .map(|k| k.as_slice());
        ctx.run(|| {
            let archive_matrices = ctx.offloads(product(&[c.spins, nk, m, m, 32])?);
            let _projector_work = ctx.reserve(product(&[c.p, c.p, 16, 12])?)?;
            let _matrix_work = ctx.reserve(product(&[m, m, 16, 16])?)?;

            let base_per_k: Option<Vec<Vec<Matrix>>> = if hub.is_active() {
                ground_state
                    .hubbard
                    .as_ref()
                    .map(|h| hub.operators_per_k(c, &h.occupations))
                    .transpose()?
            } else {
                None
            };
            let per_k_shifts = shifts.is_some_and(|sh| sh.len() == c.spins * nk);
            let mut eigenvalues = Vec::with_capacity(c.spins * nk);
            let mut coefficients = Vec::with_capacity(c.spins * nk);

            for s in 0..c.spins {
                for (k_idx, data) in c.points.iter().enumerate() {
                    let mut op = base_per_k
                        .as_ref()
                        .and_then(|ops| ops.get(s))
                        .and_then(|per_k| per_k.get(k_idx))
                        .cloned();
                    // The sphere Hartree operator of the ground state is part of its frozen
                    // Hamiltonian, as the potential is.
                    if let Some(sphere) = &ground_state.sphere {
                        let own = &sphere.operators[s.min(sphere.operators.len() - 1)];
                        match &mut op {
                            Some(existing) => super::sphere_hartree::add_to(existing, own),
                            None => op = Some(super::sphere_hartree::lifted(c.spinor, own)),
                        }
                    }
                    let shift = shifts.and_then(|s_ops| {
                        if per_k_shifts {
                            s_ops.get(s * nk + k_idx)
                        } else {
                            s_ops.get(s)
                        }
                    });
                    if let Some(sh) = shift {
                        if let Some(existing) = &mut op {
                            *existing += sh;
                        } else {
                            op = Some(sh.clone());
                        }
                    }
                    let (eps, coeff, _) = diagonalize_with_exchange(
                        c,
                        data,
                        if c.spinor { v } else { &v[s * n..(s + 1) * n] },
                        w,
                        kinetic_potential
                            .map(|v| if c.spinor { v } else { &v[s * n..(s + 1) * n] }),
                        op.as_ref(),
                        None,
                    )?;
                    eigenvalues.push(eps);
                    coefficients.push(StoredMatrix::new(ctx, coeff, archive_matrices)?);
                }
            }

            let weights: Vec<_> = (0..c.spins)
                .flat_map(|_| c.points.iter().map(|p| p.weight))
                .collect();
            let degeneracy = c.degeneracy();
            let target_electrons = ground_state
                .options
                .electrons_override
                .unwrap_or(c.electrons);
            let mu = spectrum::fermi(
                &eigenvalues,
                &weights,
                target_electrons,
                ground_state.options.smearing,
                ground_state.options.width,
                degeneracy,
            )?;
            let occupations: Vec<Vec<f64>> = eigenvalues
                .iter()
                .map(|e| {
                    e.iter()
                        .map(|e| {
                            degeneracy
                                * ground_state
                                    .options
                                    .smearing
                                    .occupation((e - mu) / ground_state.options.width)
                        })
                        .collect()
                })
                .collect();
            let matrices = coefficients
                .iter()
                .zip(&occupations)
                .map(|(c, f)| {
                    let c = c.matrix(ctx)?;
                    let d =
                        &*c * Matrix::from_diagonal(&nalgebra::DVector::from_iterator(
                            m,
                            f.iter().map(|f| C64::new(*f, 0.)),
                        )) * c.adjoint();
                    StoredMatrix::new(ctx, d, archive_matrices)
                })
                .collect::<Result<Vec<_>>>()?;

            hub.occupations(c, &matrices)
        })
    }
}
