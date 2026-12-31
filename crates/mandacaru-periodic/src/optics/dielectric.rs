//! The macroscopic dielectric function of an insulating crystal at `q -> 0` in the frequency
//! domain: independent particles and the random-phase approximation with local fields, the first
//! step of the Bethe-Salpeter route.
//!
//! On the whole Gamma-anchored mesh (closed under `-k`, uniform weights `w_k = 1 / N_k`) the
//! Kohn-Sham polarizability at the complex frequency `z = omega + i eta` is
//!
//! ```text
//! chi0_{GG'}(z) = (g / Omega) sum_{s,k} w_k sum_{v,c} [ rho_vc(G) rho_vc(G')^* / (z - D)
//!                                                     - rho_cv(G) rho_cv(G')^* / (z + D) ]
//! ```
//!
//! with `D = e_c - e_v + scissor`, `g` the band degeneracy and `rho_ab(G) = <a| e^{-iG.r} |b>`
//! the pair densities of the screening code (`screening::transitions`, the complete PAW
//! augmentation), at `q = 0`. The `G = 0` row is the long-wavelength limit along each Cartesian
//! axis `a`: `rho_vc(q e_a, 0) / q -> P^a_vc / (e_c - e_v)` and `rho_cv -> -P^a_cv / (e_c - e_v)`
//! (k . p), with `P` the static-basis momentum of [`super::momentum`], the matrix the
//! real-time velocity gauge reads. The dipole keeps the Kohn-Sham gap, so a scissor moves the
//! poles only (the length-form dipole is invariant under it).
//!
//! The macroscopic tensor is `eps^{ab}(z) = delta_ab - 4 pi chibar^{ab}_00(z)`, with `chibar` the
//! response to the total macroscopic field: `chibar = chi0 + chi0 vbar chibar`, `vbar` the
//! Coulomb interaction `4 pi / |G|^2` without its `G = 0` term (the local fields), on the vectors
//! `0 < |G| <= cutoff`. Independent particles keep the head alone. For a field along `e`,
//! `e . eps . e = 1 / eps^-1_00(q -> 0 along e)` (Adler, Wiser): the quantity the cRPA head and
//! the real-time run with `kernel="hartree"` compute.
//!
//! The first moment: for large `z`, `eps^{ab} -> delta_ab - 4 pi N^{ab} / (Omega z^2)` with
//! `N^{ab} = g sum w_k 2 Re[P^a_vc P^b_cv] D / (e_c - e_v)^2`, the diamagnetic band sum of
//! [`super::momentum`] when the scissor is zero, local fields or not (the wings carry no `1 / z`
//! term on a mesh closed under `-k`). It is reported as `sum_rule`.
//!
//! **The irreducible zone** (`Request::reduce`, [`super::zone`]): the sum visits one k-point per
//! star of the operations the setup kept, weights each by its star, and completes `chi0` (head,
//! wings and body, before the local-field equation, which is not linear in it) by the group
//! average over the kept operations and time reversal; the first moment is averaged the same way.
//! It equals the whole-mesh sum to round-off. A run the reduction cannot carry visits the whole
//! mesh and names the reason in [`Dielectric::whole_because`]: the Bethe-Salpeter kernel (its
//! direct term couples the points through states the star does not hand over), a spinor crystal,
//! DFT+U, a meta-GGA, a setup that kept no operations and local-field vectors that the cutoff
//! left open under the operations. The last is found by the reduced pass itself and answered by
//! the whole mesh ([`super::zone::declining`]); any other failure of the reduction raises.
//!
//! **The band window** `Request::window` holds whole degenerate multiplets (`super::band_window`):
//! a window whose edge falls inside a multiplet at any visited k-point, reduced or whole, is
//! refused by name with the nearest windows that keep whole multiplets, and the default window
//! ([`default_window`]) extends outward to whole multiplets. The states a window cut from a
//! multiplet keeps depend on the rounding of the diagonalization, so no sum over them is a
//! property of the crystal.
//!
//! **The matrices of the two passes.** A run that chooses its band window visits the points of its
//! zone twice, once for the window ([`default_window`]) and once for the transitions. The matrices
//! of a point are the expensive part of both, so [`dielectric_in_default_window`] has the first
//! pass keep the chunks of points it visits and the second read them
//! ([`crate::bloch_mesh::Kept`]): each point's matrices are formed once, as far as a quarter of
//! the free memory holds them, and the rest is formed again by the second pass. A chunk is kept
//! whole and under the list of its points, the setup cuts its sphere sums by the number of points
//! a call takes, so what is read is what would have been formed: the result is the bits of
//! `default_window` followed by [`dielectric`], whatever the budget kept.
//!
//! Every transition is computed alone and every frequency on its own lane, each a serial
//! computation, so the result depends neither on the thread count nor on the k-point lanes.
//!
//! A spinor crystal has `g = 1`, its pair densities are charge densities summed over the two
//! components and its `P` is `p`'s, diagonal in the spin, plus the velocity `i [h^SO, r]` of the
//! spin-orbit term when the crystal has it ([`super::momentum`]); without the term a
//! Kramers-unpolarized spinor crystal gives the collinear tensor.
//!
//! Refused: metals and fractional occupations (the intraband term), hybrids (the
//! velocity of a nonlocal exchange potential is not in `P`),
//! a mesh not closed under `-k`. Meta-GGAs (`r2scan`,
//! `r2scan+rvv10`, collinear and spinor) carry the exact velocity commutator
//! `i [V_tau, r] = 1/2 (v_tau p + p v_tau)` in `P`. DFT+U is not refused: `P` carries the
//! velocity `i [V_U, r]` of the +U operator and every kernel but `"independent"` the adiabatic
//! +U kernel, not yet gated by a dedicated test. `kernel="bse"` is the Bethe-Salpeter equation of
//! [`super::bse`], on the same columns, and `kernel="long-range"` the local fields with the model
//! kernel `-alpha / |q + G|^2` ([`macroscopic`]).
use super::{
    super::{
        berry::{Bands, Metal},
        bloch_mesh::{degenerate_sets, Kept, MeshIndex, Sampler},
        hubbard::OpticalKernel,
        invalid,
        real::PeriodicReal,
        response::setup::Setup,
        screening::{
            medium::within,
            transitions::{Augmentation, Engine, Remainders},
        },
        setup::pulay::Mesh,
    },
    band_window::Multiplets,
    momentum::{
        band_momenta_with, check_inversion_closed, one_center_momentum, velocity_operators,
    },
    zone::{declining, Completion, Zone},
};
use mandacaru_math::{
    archive::Scalar, gemm::complex_product, product, storage::ComplexSamples, storage::Precision,
    Error, Real, Result, C64,
};
use nalgebra::{DMatrix, DMatrixView};
use num_complex::Complex;
use std::f64::consts::PI;

/// Transitions one product of the frequency loop multiplies at a time.
const CHUNK: usize = 2048;
/// The largest local-field vector when none is given (Bohr^-1): the screening code's default.
pub const LOCAL_FIELD_CUTOFF: f64 = 3.;

/// The response the dielectric function includes. The names are those of the molecular
/// excitations and of the real-time run: `"hartree"` is the random-phase approximation with
/// local fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// Independent particles: the head of `chi0` alone.
    Independent,
    /// The Coulomb kernel with local fields (RPA).
    Hartree,
    /// The Coulomb kernel with local fields and the adiabatic exchange-correlation kernel
    /// (`v + f_xc`, ALDA / PBE).
    Adiabatic,
    /// The Bethe-Salpeter equation (Tamm-Dancoff, singlets): local fields and the statically
    /// screened electron-hole attraction ([`super::bse`]).
    Bse,
    /// The local fields and the long-range model kernel `f_xc(q + G) = -alpha / |q + G|^2`
    /// (diagonal in `G`), a comparison for the Bethe-Salpeter equation.
    LongRange,
}

impl Kernel {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "independent" => Ok(Self::Independent),
            "hartree" => Ok(Self::Hartree),
            "adiabatic" => Ok(Self::Adiabatic),
            "bse" => Ok(Self::Bse),
            "long-range" => Ok(Self::LongRange),
            other => Err(invalid(format!(
                "unknown kernel {other:?}; expected 'independent', 'hartree' (the RPA with \
                 local fields), 'adiabatic' (ALDA / PBE), 'bse' (the Bethe-Salpeter equation) or \
                 'long-range' (the long-range kernel)"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Hartree => "hartree",
            Self::Adiabatic => "adiabatic",
            Self::Bse => "bse",
            Self::LongRange => "long-range",
        }
    }
}

/// What to compute, in atomic units.
#[derive(Clone, Debug)]
pub struct Request {
    /// Real frequencies `omega` (Hartree).
    pub frequencies: Vec<f64>,
    /// `eta` (Hartree, at least zero): the function is evaluated at `omega + i eta`.
    pub damping: f64,
    pub kernel: Kernel,
    /// The largest `|G|` of the local fields (Bohr^-1).
    pub cutoff: f64,
    /// `(valence, conduction)` bands of each channel next to the gap; `None`: every band.
    pub window: Option<(usize, usize)>,
    /// Added to every transition energy (Hartree).
    pub scissor: f64,
    /// `alpha` of the long-range kernel; `None` fits it to the computed `eps_inf`:
    /// `alpha = 4.615 / eps_inf - 0.213` (Botti et al. 2004), `eps_inf` the isotropic average of
    /// the static tensor with local fields.
    pub alpha: Option<f64>,
    /// Visit one k-point per star of the operations the crystal's setup kept and complete the sum
    /// by the group average ([`super::zone`]); the whole mesh where the reduction is not carried
    /// (`Dielectric::whole_because` says why). `false` visits the whole mesh.
    pub reduce: bool,
    /// Optional override for implicit-solvent optical response (`gs_only`, `equilibrium`, `nonequilibrium`).
    pub solvent_optical_mode: Option<crate::solvation::SolventOpticalMode>,
    /// Optional Drude intraband damping $\gamma_D$ (Hartree) for metallic crystals; defaults to `damping`.
    pub drude_damping: Option<f64>,
}

impl Request {
    pub fn new(frequencies: Vec<f64>, damping: f64, kernel: Kernel) -> Self {
        Self {
            frequencies,
            damping,
            kernel,
            cutoff: LOCAL_FIELD_CUTOFF,
            window: None,
            scissor: 0.,
            alpha: None,
            reduce: true,
            solvent_optical_mode: None,
            drude_damping: None,
        }
    }
}

/// The macroscopic dielectric tensor of a crystal (module documentation).
#[derive(Clone, Debug)]
pub struct Dielectric {
    pub frequencies: Vec<f64>,
    pub damping: f64,
    pub kernel: Kernel,
    /// `eps^{ab}(omega + i eta)`, one row-major `3 x 3` tensor per frequency.
    pub tensor: Vec<[[C64; 3]; 3]>,
    /// `eps^{ab}(0)` without damping: the static (clamped-ion, electronic) dielectric tensor.
    pub static_tensor: [[f64; 3]; 3],
    /// The whole mesh.
    pub mesh: [usize; 3],
    /// The k-points diagonalized: one per star of the operations that reduced the mesh, else the
    /// whole mesh's.
    pub kpoints: usize,
    /// The distinct rotations that reduced the mesh (1 on the whole mesh).
    pub operations: usize,
    /// Why the whole mesh was visited, when it was ([`super::zone::whole_because`]).
    pub whole_because: Option<&'static str>,
    /// The bands each channel contributes: `(valence, conduction)`.
    pub window: Vec<(usize, usize)>,
    /// Valence-to-conduction transitions over the whole mesh and the channels (the transitions
    /// the sum stands for, not only those computed).
    pub transitions: usize,
    /// The local-field vectors (`G != 0`); zero for independent particles.
    pub vectors: usize,
    pub cutoff: f64,
    pub scissor: f64,
    /// The smallest transition energy `D` of the mesh (Hartree): the continuum's onset.
    pub onset: f64,
    /// `N^{ab}` of the first moment (module documentation).
    pub sum_rule: [[f64; 3]; 3],
    /// The valence electrons of the cell.
    pub electrons: f64,
    /// The cell volume (Bohr^3).
    pub volume: f64,
    /// The largest anti-Hermitian residual of `P` over the mesh.
    pub residual: f64,
    /// `alpha` of the long-range kernel (given or fitted); `None` for the other kernels.
    pub alpha: Option<f64>,
    /// Intraband Drude plasma-frequency tensor $\omega_{p,ab}^2$ (Hartree$^2$); zero for insulators.
    pub plasma_frequency: [[f64; 3]; 3],
    /// The scalar the pair space was computed in: float32 for a float32 crystal (its states, the
    /// pair densities, the polarizability and the local-field solve are float32; the tensors
    /// above are this type's values carried to `f64`, the one place they leave it), else float64.
    pub precision: Precision,
}

/// The frequencies of a request that names none: 0 to 20 eV in steps of 0.05 eV (Hartree).
pub fn default_frequencies() -> Vec<f64> {
    (0..=400)
        .map(|i| {
            mandacaru_math::units::from_user(
                0.05 * i as f64,
                mandacaru_math::units::Quantity::Energy,
                false,
            )
        })
        .collect()
}

impl Dielectric {
    /// `e . eps . e` at each frequency along `direction` (normalized); `None`: the isotropic
    /// average, the trace over three.
    pub fn along(&self, direction: Option<[f64; 3]>) -> Result<Vec<C64>> {
        let pick = |t: &[[C64; 3]; 3], e: [f64; 3]| -> C64 {
            (0..3)
                .flat_map(|a| (0..3).map(move |b| (a, b)))
                .map(|(a, b)| t[a][b] * (e[a] * e[b]))
                .sum()
        };
        match direction {
            Some(d) => {
                let norm = d.iter().map(|v| v * v).sum::<f64>().sqrt();
                if !norm.is_finite() || norm == 0. {
                    return Err(invalid("the direction must be a finite nonzero vector"));
                }
                let e = d.map(|v| v / norm);
                Ok(self.tensor.iter().map(|t| pick(t, e)).collect())
            }
            None => Ok(self
                .tensor
                .iter()
                .map(|t| (t[0][0] + t[1][1] + t[2][2]) / 3.)
                .collect()),
        }
    }
}

/// The loss function `-Im 1 / eps` of each value.
pub fn loss(values: &[C64]) -> Vec<f64> {
    values.iter().map(|e| -(C64::new(1., 0.) / e).im).collect()
}

/// The absorption coefficient `2 omega Im sqrt(eps) / c` (Bohr^-1; `omega` in Hartree, `c` the
/// speed of light in atomic units) at each frequency: the decay of the intensity of a plane wave
/// in the medium.
pub fn absorption(frequencies: &[f64], values: &[C64]) -> Vec<f64> {
    frequencies
        .iter()
        .zip(values)
        .map(|(w, e)| 2. * w * e.sqrt().im / mandacaru_models::relativity::SPEED_OF_LIGHT)
        .collect()
}

/// Reciprocal-space adiabatic XC kernel `f_xc(G, G')`.
pub(super) enum AdiabaticKernel<R: Real = f64> {
    /// Charge-summed `f_xc` (`spins=1`).
    Charge(DMatrix<Complex<R>>),
    /// Spin-resolved `f_xc^{s,s'}` (`spins=2`).
    Spin([[DMatrix<Complex<R>>; 2]; 2]),
}

/// The pair densities of every valence-to-conduction transition of the mesh, stored once for
/// all frequencies: column `2 t` is `rho_vc` and column `2 t + 1` is `rho_cv` of transition `t`,
/// each with the three long-wavelength head rows first (`P^a / (e_c - e_v)`, Bohr) and then the
/// local-field vectors. The exchange term of the Bethe-Salpeter equation reads the same columns.
pub struct Pairs<R: PeriodicReal = f64> {
    /// Head rows plus local-field vectors.
    pub rows: usize,
    values: Vec<Complex<R>>,
    /// `D` of each transition (Hartree, scissor included).
    pub energies: Vec<R>,
    /// The mesh points each transition stands for: 1 on the whole mesh, the size of the star of
    /// its k-point on a reduced one ([`super::zone`]).
    stars: Vec<R>,
    /// Spin channel index (`0` or `1`) of each transition.
    spins: Vec<u8>,
    /// The group average that completes the sum over a reduced zone; `None` on the whole mesh.
    completion: Option<Completion<R>>,
    /// The local-field vectors `G` (Cartesian, Bohr^-1), in the order of the rows after the head.
    pub vectors: Vec<[R; 3]>,
    /// `sqrt(4 pi) / |G|` of each local-field vector.
    coulomb: Vec<R>,
    /// Reciprocal-space adiabatic XC kernel `f_xc(G, G')` on the local-field vectors, when
    /// `kernel == Kernel::Adiabatic`.
    fxc: Option<AdiabaticKernel<R>>,
    /// Adiabatic DFT+U finite-rank kernel `dV / dn`, when the crystal carries active DFT+U. A
    /// table of the geometry and the converged shells (float64), rounded once where it is used.
    hubbard: Option<OpticalKernel>,
    /// Band degeneracy `g` (`2` restricted, `1` spin-polarized/spinor).
    degeneracy: R,
    /// `g w_k / Omega`.
    scale: R,
    pub mesh: [usize; 3],
    pub window: Vec<(usize, usize)>,
    pub onset: R,
    pub sum_rule: [[R; 3]; 3],
    pub electrons: f64,
    pub volume: f64,
    pub residual: R,
    pub plasma_frequency: [[R; 3]; 3],
    _stored: mandacaru_math::Reservation,
}

/// `length` orbital samples of `samples` from `start`, as `R`: borrowed when they are stored as
/// `R`, read (and rounded once, if stored wider) otherwise.
pub(crate) fn read_block<R: PeriodicReal>(
    samples: &ComplexSamples,
    start: usize,
    length: usize,
) -> Result<std::borrow::Cow<'_, [Complex<R>]>> {
    if let Some(values) = R::resident(samples) {
        return Ok(std::borrow::Cow::Borrowed(&values[start..start + length]));
    }
    let mut out = vec![Complex::new(R::ZERO, R::ZERO); length];
    R::rows(samples, start, &mut out)?;
    Ok(std::borrow::Cow::Owned(out))
}

/// A float64 table (the shells' response, the geometry) rounded once into the scalar `R`.
pub(super) fn rounded<R: Real>(table: &DMatrix<C64>) -> DMatrix<Complex<R>> {
    table.map(|z| Complex::new(R::constant(z.re), R::constant(z.im)))
}

/// Whether both parts of `z` are finite (an exact test: a float32 value is widened exactly).
fn finite<R: Real>(z: Complex<R>) -> bool {
    z.re.report().is_finite() && z.im.report().is_finite()
}

fn check_crystal<R: PeriodicReal>(_sampler: &Sampler<'_, R>) -> Result<()> {
    Ok(())
}

/// Whether the Bethe-Salpeter equation answers `request`: its kernel, or the adiabatic kernel of a
/// hybrid crystal.
fn bse_route<R: PeriodicReal>(sampler: &Sampler<'_, R>, request: &Request) -> Result<bool> {
    Ok(request.kernel == Kernel::Bse
        || (request.kernel == Kernel::Adiabatic && sampler.crystal.screened_exchange()?.is_some()))
}

/// The dielectric tensor of the insulator `sampler` holds on `mesh` (whole, closed under `-k`).
/// The pair space is formed in the scalar of the crystal's precision ([`Dielectric::precision`]).
pub fn dielectric<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<Dielectric>
where
    Complex<R>: Scalar,
{
    let bse = bse_route(sampler, request)?;
    {
        let read = sampler;
        if bse {
            super::bse::dielectric(read, mesh, request)
        } else {
            tensor_of(read, mesh, request, true, &mut Kept::none())
        }
    }
}

/// [`dielectric`] of a request whose band window is the default one when it names none
/// ([`default_window`] at the highest of its frequencies, `scissor` included, and
/// [`STATIC_TOLERANCE`]). The window pass and the transitions pass visit the same points of the
/// zone, so the first keeps the matrices of what it visits and the second reads them (each
/// point's matrices are formed once), as far as the memory budget holds them: a chunk of points
/// that is not kept is formed again, the same bits, and a pass the kept matrices left without
/// memory runs again without them. The result is `default_window` followed by [`dielectric`], to
/// the bit, whatever is kept.
pub fn dielectric_in_default_window<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<Dielectric>
where
    Complex<R>: Scalar,
{
    if request.window.is_some() {
        return dielectric(sampler, mesh, request);
    }
    let bse = bse_route(sampler, request)?;
    {
        let read = sampler;
        {
            let (request, mut kept) = windowed(read, mesh, request)?;
            if bse {
                super::bse::dielectric(read, mesh, &request)
            } else {
                tensor_of(read, mesh, &request, true, &mut kept)
            }
        }
    }
}

/// `request` with the default band window of [`default_window`] when the crystal has occupied and
/// empty bands (else as given), and the matrices the window pass kept for the pass that follows.
fn windowed<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<(Request, Kept<R>)>
where
    Complex<R>: Scalar,
{
    let ctx = &sampler.crystal.context;
    let highest = request
        .frequencies
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let zone = Zone::of(sampler, mesh, request.kernel, request.reduce)?;
    // The Bethe-Salpeter kernel reads its own frames, not these matrices.
    let mut kept = if request.kernel == Kernel::Bse {
        Kept::none()
    } else {
        Kept::within(ctx)
    };
    let mut request = request.clone();
    if sampler.manifold(Bands::Occupied, Metal::Undefined).is_ok() {
        let window = sharing(&mut kept, |kept| {
            default_window(
                sampler,
                &zone,
                highest,
                request.scissor,
                STATIC_TOLERANCE,
                kept,
            )
        })?;
        request.window = Some(window);
    }
    Ok((request, kept))
}

/// Runs `pass` with `kept`; a pass the budget refused while `kept` could hold memory (the matrices
/// of a chunk it reserved, or the chunks it holds) gives it back and runs again without keeping
/// anything, so keeping matrices never refuses a run that would have fit without it.
fn sharing<R: PeriodicReal, T>(
    kept: &mut Kept<R>,
    mut pass: impl FnMut(&mut Kept<R>) -> Result<T>,
) -> Result<T> {
    match pass(kept) {
        Err(Error::Budget { .. } | Error::LayoutBudget(_)) if kept.keeping() => {
            kept.release();
            pass(kept)
        }
        other => other,
    }
}

/// [`dielectric`] with the pair densities of the self-consistent field: the smooth part and the
/// compensation charges, without the on-site remainder of the complete PAW augmentation. This is
/// the pair density whose energy the crystal's SCF minimizes (the one-center terms are frozen at
/// the reference atoms), so with `kernel="hartree"` it is the linear response of the functional
/// the real-time run propagates. A test seam of the real-time against linear-response parity
/// (`periodic_realtime_hubbard.rs`), not an option: the production
/// route keeps the complete augmentation, and the Bethe-Salpeter kernel has no such variant.
#[doc(hidden)]
pub fn dielectric_without_remainders<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<Dielectric>
where
    Complex<R>: Scalar,
{
    if request.kernel == Kernel::Bse {
        return Err(Error::Unsupported(
            "the pair densities without the on-site remainder are a test seam of kernel='hartree';              the Bethe-Salpeter kernel has no such variant"
                .into(),
        ));
    }
    let bse = bse_route(sampler, request)?;
    {
        let read = sampler;
        if bse {
            super::bse::dielectric(read, mesh, request)
        } else {
            tensor_of(read, mesh, request, false, &mut Kept::none())
        }
    }
}

/// The response kernel of the spheres' exact Hartree and exchange-correlation remainders at the
/// converged state of `crystal` ([`SphereHartree::optical_kernel`]), formed in the scalar of the
/// crystal (float32 for a float32 crystal, no sum made in float64); the matrix it hands the pair
/// space is the one place it is carried to `Complex64`, and the pair space rounds it back once.
fn sphere_kernel<R: crate::real::PeriodicReal>(
    crystal: &crate::Crystal<R>,
    state: &crate::solver::PeriodicResult<R>,
) -> Result<Option<crate::hubbard::OpticalKernel>> {
    match (crystal.sphere_hartree()?, state.sphere.as_ref()) {
        (Some(spheres), Some(report)) => spheres.optical_kernel(
            &crystal.context,
            &report.state,
            crystal.spinor,
            crystal.spins,
        ),
        _ => Ok(None),
    }
}

/// `kept` holds the matrices of a window pass over the zone, which the pass over the transitions
/// reads ([`dielectric_in_default_window`]).
fn tensor_of<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &Request,
    on_site_remainder: bool,
    kept: &mut Kept<R>,
) -> Result<Dielectric>
where
    Complex<R>: Scalar,
{
    if request.kernel != Kernel::LongRange && request.alpha.is_some() {
        return Err(invalid(
            "alpha is the long-range kernel's: pass kernel='long-range'",
        ));
    }
    let mut zone = Zone::of(sampler, mesh, request.kernel, request.reduce)?;
    let pairs = match sharing(kept, |kept| {
        columns_with(sampler, mesh, &zone, request, None, on_site_remainder, kept)
    }) {
        // Local-field vectors a cutoff left open under the operations: the stars cannot complete
        // the sum, and the whole mesh answers, as it did before the reduction existed. Any other
        // error is not the request's. The matrices kept for the stars are not the whole mesh's.
        Err(error) if declining(&error).is_some() => {
            kept.release();
            zone = Zone::whole(mesh, declining(&error));
            columns_with(
                sampler,
                mesh,
                &zone,
                request,
                None,
                on_site_remainder,
                &mut Kept::none(),
            )?
        }
        other => other?,
    };
    let ctx = &sampler.crystal.context;
    let zero = Complex::new(R::ZERO, R::ZERO);
    let alpha: Option<R> = match request.kernel {
        Kernel::LongRange => Some(match request.alpha {
            Some(alpha) => R::constant(alpha),
            None => {
                let t = pairs.tensor(zero)?;
                R::constant(4.615) / ((t[0][0].re + t[1][1].re + t[2][2].re) / R::constant(3.))
                    - R::constant(0.213)
            }
        }),
        _ => None,
    };
    if let Some(alpha) = alpha {
        if !(alpha.report().is_finite() && alpha >= R::ZERO && alpha < R::constant(4. * PI)) {
            return Err(invalid(format!(
                "the long-range kernel needs 0 <= alpha < 4 pi (the body's v + f_xc stays \
                 repulsive); got {}",
                alpha.report()
            )));
        }
    }
    let damping = R::constant(request.damping);
    let tensor = ctx.map_independent(request.frequencies.len() + 1, |j| {
        let z = match request.frequencies.get(j) {
            Some(omega) => Complex::new(R::constant(*omega), damping),
            None => zero,
        };
        let mut t = pairs.macroscopic_at(z, alpha.unwrap_or(R::ZERO))?;
        if j < request.frequencies.len() {
            let gamma_d = R::constant(request.drude_damping.unwrap_or(request.damping).max(1e-4));
            let denom = Complex::new(z.re, gamma_d) * Complex::new(z.re, R::ZERO);
            if (denom.re * denom.re + denom.im * denom.im).root() > R::constant(1e-16) {
                for a in 0..3 {
                    for b in 0..3 {
                        let wp2 = pairs.plasma_frequency[a][b];
                        if wp2.mag() > R::ZERO {
                            t[a][b] -= Complex::new(wp2, R::ZERO) / denom;
                        }
                    }
                }
            }
        }
        Ok(t)
    })?;
    let (tensor, last) = tensor.split_at(request.frequencies.len());
    let mut tensor = tensor.to_vec();
    let mut static_tensor = last[0].map(|row| row.map(|v| v.re));
    if request.solvent_optical_mode.is_some() && sampler.crystal.solvent.is_none() {
        return Err(invalid(
            "solvent_optical_mode requires an active solvent=... calculation",
        ));
    }
    if let Some(model) = &sampler.crystal.solvent {
        let mode = request.solvent_optical_mode.unwrap_or(model.optical_mode);
        if mode != crate::solvation::SolventOpticalMode::GsOnly {
            let f_cav2 = R::constant(model.onsager_cavity_factor(mode).powi(2));
            for t in &mut tensor {
                for a in 0..3 {
                    for b in 0..3 {
                        let delta = if a == b {
                            Complex::new(R::ONE, R::ZERO)
                        } else {
                            Complex::default()
                        };
                        t[a][b] = delta + (t[a][b] - delta) * f_cav2;
                    }
                }
            }
            for a in 0..3 {
                for b in 0..3 {
                    let delta = if a == b { R::ONE } else { R::ZERO };
                    static_tensor[a][b] = delta + (static_tensor[a][b] - delta) * f_cav2;
                }
            }
        }
    }
    let carried = |z: Complex<R>| C64::new(z.re.report(), z.im.report());
    let real3 = |t: [[R; 3]; 3]| t.map(|row| row.map(Real::report));
    Ok(Dielectric {
        frequencies: request.frequencies.clone(),
        damping: request.damping,
        kernel: request.kernel,
        tensor: tensor
            .iter()
            .map(|t| t.map(|row| row.map(carried)))
            .collect(),
        static_tensor: real3(static_tensor),
        mesh: pairs.mesh,
        kpoints: zone.points.len(),
        operations: zone.operations,
        whole_because: zone.whole_because,
        window: pairs.window.clone(),
        transitions: pairs.stars.iter().copied().sum::<R>().report().round() as usize,
        vectors: pairs.vectors.len(),
        cutoff: request.cutoff,
        scissor: request.scissor,
        onset: pairs.onset.report(),
        sum_rule: real3(pairs.sum_rule),
        electrons: pairs.electrons,
        volume: pairs.volume,
        residual: pairs.residual.report(),
        alpha: alpha.map(Real::report),
        plasma_frequency: real3(pairs.plasma_frequency),
        precision: R::PRECISION,
    })
}

/// The share of the independent-particle `eps(0) - 1` (its trace) that the transitions the
/// default window ([`default_window`]) leaves out may carry.
pub const STATIC_TOLERANCE: f64 = 1e-5;

/// The default `(valence, conduction)` window (one for every channel, as `Request::window`): the
/// smallest window that holds every transition of `mesh` at or below `highest` (Hartree, the top of a
/// requested energy range: `e_c - e_v + scissor <= highest`) and whose omitted transitions carry
/// at most `tolerance` ([`STATIC_TOLERANCE`] by default) of the independent-particle
/// `eps(0) - 1`, the trace of
/// `sum_t |P_cv|^2 / D_t^3` over every channel and mesh point. A range ending below most
/// transitions would otherwise drop their share of `eps_1` (on the H2 chain DZP, `eps_xx(0)`
/// 1.000 against 1.0716 with every band). For the range, a valence band belongs to the window
/// when its transition to the lowest conduction band reaches `highest` at some mesh point, a
/// conduction band when the transition from the highest valence band does; for the static
/// limit, conduction bands are added (every valence band held) until the omitted share is
/// within the tolerance, then valence bands are dropped from the bottom while it stays there.
/// The window keeps at least one band of each kind, the larger count of the two criteria and of
/// the channels, within every channel's bands, and is extended outward until neither edge falls
/// inside a degenerate multiplet at a point of `zone` (`super::band_window`): a window that cut
/// one would be refused, and the tolerance of that rule is the `SEPARATION` of
/// `degenerate_sets`, which this function sums over.
///
/// `zone` is the points the sum visits, the stars of the kept operations or the whole mesh, and
/// the window does not depend on which: the share of a band inside a degenerate set depends on
/// the gauge of its diagonalization, so each pair of whole sets (valence set, conduction set)
/// deposits its total, which does not, evenly on its pairs of bands, and the stars' weights make
/// the sum the whole mesh's.
///
/// `kept` is handed the matrices of the points the pass visits, for the pass over the same zone
/// that follows ([`dielectric_in_default_window`]); [`Kept::none`] keeps nothing, and the window
/// is the same either way.
pub fn default_window<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    zone: &Zone,
    highest: f64,
    scissor: f64,
    tolerance: f64,
    kept: &mut Kept<R>,
) -> Result<(usize, usize)>
where
    Complex<R>: Scalar,
{
    if !(highest.is_finite() && scissor.is_finite()) {
        return Err(invalid("the energy range and the scissor must be finite"));
    }
    if !(tolerance.is_finite() && tolerance >= 0.) {
        return Err(invalid(
            "the static tolerance must be finite and at least zero",
        ));
    }
    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let manifold = sampler.manifold(Bands::Occupied, Metal::Undefined)?;
    let bands = crystal.bands();
    let mut window: Vec<(usize, usize)> = vec![(1, 1); sampler.channels()];
    for &(lo, hi) in &manifold.ranges {
        if lo != 0 || hi == 0 || hi == bands {
            return Err(invalid(
                "the dielectric function needs occupied and empty bands in every spin channel",
            ));
        }
    }
    let valence = manifold.ranges.iter().map(|r| r.1).min().unwrap_or(1);
    let conduction = manifold
        .ranges
        .iter()
        .map(|r| bands - r.1)
        .min()
        .unwrap_or(1);
    // `share[(v, c)]`: the transitions' `|P|^2 / D^3`, by valence band counted down from the
    // highest (`v = 0` is the top) and conduction band counted up from the lowest.
    let mut share = DMatrix::<R>::zeros(bands, bands);
    let (highest, scissor, tolerance) = (
        R::constant(highest),
        R::constant(scissor),
        R::constant(tolerance),
    );
    let one_center = one_center_momentum(ctx, sampler.setup)?;
    let grid_mesh = Mesh::new(ctx, &sampler.setup.grid)?;
    let all: Vec<Vec<usize>> = (0..sampler.channels())
        .map(|_| (0..bands).collect())
        .collect();
    let mut point = vec![0usize; sampler.channels()];
    let mut multiplets = Multiplets::new(manifold.ranges.iter().map(|r| r.1).collect(), bands);
    let window_stage = ctx.stage("dielectric window");
    sampler.visit_listed_keeping(&zone.points, &all, kept, |s, frame| {
        let hi = manifold.ranges[s].1;
        let levels = frame.energies.as_slice();
        multiplets.observe(s, frame.fractional, frame.levels.as_slice());
        let (top, bottom) = (levels[hi - 1], levels[hi]);
        let (v_range, c_range) = &mut window[s];
        while *v_range < hi && bottom - levels[hi - 1 - *v_range] + scissor <= highest {
            *v_range += 1;
        }
        while *c_range < bands - hi && levels[hi + *c_range] - top + scissor <= highest {
            *c_range += 1;
        }
        let fractional = zone.points[point[s]];
        let star = R::constant(zone.stars[point[s]]);
        point[s] += 1;
        let k: [f64; 3] = (sampler.reciprocal * nalgebra::Vector3::from(fractional)).into();
        let momenta = band_momenta_with(
            ctx,
            sampler.setup,
            &grid_mesh,
            &frame,
            k,
            &one_center,
            velocity_operators(crystal, sampler.state, s)?,
        )?;
        // The share of one band inside a degenerate set depends on the gauge of the
        // diagonalization, the total of a pair of whole sets does not: each pair of sets puts its
        // total evenly on its pairs of bands, so the window of the stars of a zone is the window
        // of the whole mesh (the same states in any gauge), and a gauge cannot move a threshold.
        let valence_sets = degenerate_sets(&levels[..hi]);
        let conduction_sets = degenerate_sets(&levels[hi..]);
        for valence in &valence_sets {
            for conduction in &conduction_sets {
                let mut total = R::ZERO;
                for v in valence.clone() {
                    for c in conduction.clone().map(|c| c + hi) {
                        let gap = levels[c] - levels[v] + scissor;
                        if gap <= R::ZERO {
                            return Err(invalid("an empty band lies below an occupied one"));
                        }
                        let weight: R = momenta.matrices.iter().map(|m| m[(c, v)].norm_sqr()).sum();
                        total += weight / gap.powi(3);
                    }
                }
                let each = star * total / R::constant((valence.len() * conduction.len()) as f64);
                for v in valence.clone() {
                    for c in conduction.clone() {
                        share[(hi - 1 - v, c)] += each;
                    }
                }
            }
        }
        Ok(())
    })?;
    drop(window_stage);
    let whole: R = share.iter().copied().sum();
    let held = |v: usize, c: usize| -> R { share.view((0, 0), (v, c)).iter().copied().sum() };
    let converged = |v: usize, c: usize| whole - held(v, c) <= tolerance * whole;
    let deepest = manifold.ranges.iter().map(|r| r.1).max().unwrap_or(1);
    let widest = manifold
        .ranges
        .iter()
        .map(|r| bands - r.1)
        .max()
        .unwrap_or(1);
    let mut c_static = 1;
    while c_static < widest && !converged(deepest, c_static) {
        c_static += 1;
    }
    let mut v_static = deepest;
    while v_static > 1 && converged(v_static - 1, c_static) {
        v_static -= 1;
    }
    let range = (
        window.iter().map(|w| w.0).max().unwrap_or(1),
        window.iter().map(|w| w.1).max().unwrap_or(1),
    );
    Ok(multiplets.extend((
        range.0.max(v_static).min(valence),
        range.1.max(c_static).min(conduction),
    )))
}

/// The window `(v, c)`, `v <= valence` and `c <= conduction`, of the most transitions per mesh
/// point for which `fits(v, c)` (the larger conduction count on a tie); `None` if not even
/// `(1, 1)` fits.
pub fn largest_window(
    valence: usize,
    conduction: usize,
    fits: impl Fn(usize, usize) -> bool,
) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for v in 1..=valence {
        // The fitting conduction counts of one `v` are a prefix: bisect for its end.
        let (mut lo, mut hi) = (0usize, conduction);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if fits(v, mid) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        if lo == 0 {
            break;
        }
        if best.is_none_or(|(bv, bc)| v * lo > bv * bc || (v * lo == bv * bc && lo > bc)) {
            best = Some((v, lo));
        }
    }
    best
}

/// [`Pairs`] of the insulator `sampler` holds on `mesh` for `request` (its kernel decides whether
/// the local-field rows are computed; its frequencies are not read).
pub fn pairs<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<Pairs<R>>
where
    Complex<R>: Scalar,
{
    columns(sampler, mesh, request, None)
}

/// [`pairs`] over `zone`, the whole mesh or one point per star of the kept operations
/// ([`Zone::of`]); `Pairs::polarizability` of a reduced zone is the whole mesh's.
pub fn pairs_in<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    zone: &Zone,
    request: &Request,
) -> Result<Pairs<R>>
where
    Complex<R>: Scalar,
{
    columns_with(sampler, mesh, zone, request, None, true, &mut Kept::none())
}

/// [`pairs`] from the states the mesh is sampled into, or from `held` (`held[s][k]`, every band
/// of channel `s` at mesh point `k`): the Bethe-Salpeter equation reads its exchange columns and
/// dipoles from the frames its direct term uses, so both see one gauge of every state.
pub(crate) fn columns<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &Request,
    held: Option<&[Vec<crate::wannier::sampling::Frame<R>>]>,
) -> Result<Pairs<R>>
where
    Complex<R>: Scalar,
{
    columns_with(
        sampler,
        mesh,
        &Zone::whole(mesh, None),
        request,
        held,
        true,
        &mut Kept::none(),
    )
}

/// [`columns`] over `zone` (the whole mesh, or one point per star: [`Zone`]), the on-site
/// remainders of the pair densities left out when `on_site_remainder` is false
/// ([`dielectric_without_remainders`]). The matrices of the points that `kept` holds are read,
/// not formed again.
fn columns_with<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    zone: &Zone,
    request: &Request,
    held: Option<&[Vec<crate::wannier::sampling::Frame<R>>]>,
    on_site_remainder: bool,
    kept: &mut Kept<R>,
) -> Result<Pairs<R>>
where
    Complex<R>: Scalar,
{
    check_crystal(sampler)?;
    check_inversion_closed(mesh)?;
    if mesh.origin.iter().any(|x| *x != 0.) {
        return Err(invalid(
            "the dielectric function needs a Gamma-anchored mesh",
        ));
    }
    if request.frequencies.is_empty() || request.frequencies.iter().any(|w| !w.is_finite()) {
        return Err(invalid("the dielectric function needs finite frequencies"));
    }
    if !(request.damping.is_finite() && request.damping >= 0.) {
        return Err(invalid("the damping must be finite and at least zero"));
    }
    if !request.scissor.is_finite() {
        return Err(invalid("the scissor must be finite"));
    }
    let rpa = request.kernel != Kernel::Independent;
    if rpa && !(request.cutoff.is_finite() && request.cutoff > 0.) {
        return Err(invalid(
            "the local-field cutoff must be finite and positive",
        ));
    }
    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let manifold_res = sampler.manifold(Bands::Occupied, Metal::Undefined);
    let is_metal = manifold_res.is_err();
    let bands = crystal.bands();
    let mut window = Vec::with_capacity(sampler.channels());
    let mut selections = Vec::with_capacity(sampler.channels());
    let mut hi_per_spin = Vec::with_capacity(sampler.channels());
    if let Ok(manifold) = &manifold_res {
        for &(lo, hi) in &manifold.ranges {
            if lo != 0 || hi == 0 || hi == bands {
                return Err(invalid(
                    "the dielectric function needs occupied and empty bands in every spin channel",
                ));
            }
            let (valence, conduction) = request.window.unwrap_or((hi, bands - hi));
            if valence == 0 || valence > hi || conduction == 0 || conduction > bands - hi {
                return Err(invalid(format!(
                    "bands=(valence, conduction) must hold 1 to {hi} valence and 1 to {} conduction \
                     bands; got ({valence}, {conduction})",
                    bands - hi
                )));
            }
            window.push((valence, conduction));
            selections.push((hi - valence..hi + conduction).collect::<Vec<usize>>());
            hi_per_spin.push(hi);
        }
    } else {
        for _ in 0..sampler.channels() {
            window.push((bands, bands));
            selections.push((0..bands).collect::<Vec<usize>>());
            hi_per_spin.push(bands);
        }
    }
    let mut multiplets = Multiplets::new(hi_per_spin, bands);
    if !is_metal {
        if let (Some(frames), Some(given)) = (held, request.window) {
            for (s, channel) in frames.iter().take(sampler.channels()).enumerate() {
                for frame in channel {
                    multiplets.observe(s, frame.fractional, frame.levels.as_slice());
                }
            }
            multiplets.check(given)?;
        }
    }
    // The local-field vectors: every `0 < |G| <= cutoff` (the set is closed under `G -> -G`).
    let body: Vec<[i64; 3]> = if rpa {
        within(
            &sampler.lattice_in(),
            [R::ZERO; 3],
            R::constant(request.cutoff),
        )
        .into_iter()
        .filter(|g| *g != [0, 0, 0])
        .collect()
    } else {
        vec![]
    };
    // The group average that completes the stars' sums (module documentation of `zone`), built
    // before any diagonalization: vectors the cutoff left open fail here, not after the pass.
    let completion = zone.completion::<R>(&body)?;
    // The response kernel of the one-center terms: the +U shells' and the spheres' exact Hartree and
    // exchange-correlation remainders (`SphereHartree::optical_kernel`).
    let hubbard_kernel = if rpa {
        let shells = crystal
            .hubbard
            .as_ref()
            .filter(|h| h.is_active())
            .map(|h| h.optical_kernel(crystal))
            .transpose()?;
        let spheres = sphere_kernel(crystal, sampler.state)?;
        match (shells, spheres) {
            (Some(shells), Some(spheres)) => Some(shells.joined(spheres)),
            (shells, spheres) => shells.or(spheres),
        }
    } else {
        None
    };
    let mu = hubbard_kernel.as_ref().map_or(0, |k| k.size);
    // The columns are reserved first, before any grid-sized work: a window above the budget is
    // refused at once, by name, with the largest that fits.
    let rows = 3 + body.len() + mu;
    let per_point: usize = if is_metal {
        sampler.channels() * (bands * bands / 2).max(1)
    } else {
        window.iter().map(|(v, c)| v * c).sum()
    };
    let total = product(&[per_point, zone.points.len()])?;
    // A refusal while matrices are kept for this pass gives them back and asks again: the kept
    // matrices only save work, they never take a run's memory from it.
    let element = std::mem::size_of::<Complex<R>>();
    let columns_bytes = product(&[total, 2, rows, element])?;
    let stored = match ctx.reserve(columns_bytes) {
        Err(_) if kept.holds() => {
            kept.release();
            ctx.reserve(columns_bytes)
        }
        reserved => reserved,
    }
    .map_err(|_| {
        let largest = largest_window(window[0].0, window[0].1, |v, c| {
            product(&[v, c, window.len(), zone.points.len(), 2, rows, element])
                .ok()
                .and_then(|bytes| ctx.reserve(bytes).ok())
                .is_some()
        });
        Error::Unsupported(format!(
            "the dielectric function of {total} transitions (bands={:?} x {} k-points, {rows} \
             head and local-field rows) does not fit the memory budget: {}; a smaller window \
             drops its higher transitions from the static limit",
            window[0],
            zone.points.len(),
            match largest {
                Some((v, c)) => format!("the largest window that fits is bands=({v}, {c})"),
                None => "not even bands=(1, 1) fits".into(),
            }
        ))
    })?;
    let paw = if rpa {
        let setup = Setup::new(crystal)?;
        let remainders = if on_site_remainder {
            Remainders::new(ctx, &setup)?
        } else {
            Remainders::absent()
        };
        Some((setup, remainders))
    } else {
        None
    };
    let engine = if rpa {
        Some(Engine::<R>::new(ctx, &crystal.grid, [R::ZERO; 3], &body)?)
    } else {
        None
    };
    let augmentation = match (&paw, &engine) {
        (Some((setup, remainders)), Some(engine)) => Some(Augmentation::new(
            crystal,
            setup,
            remainders,
            &engine.vectors,
        )?),
        _ => None,
    };
    // `-G` of each local-field vector, for `rho_cv(G) = conj(rho_vc(-G))` of the smooth part.
    let negative: Vec<usize> = body
        .iter()
        .map(|g| {
            body.iter()
                .position(|h| (0..3).all(|a| h[a] == -g[a]))
                .ok_or_else(|| invalid("the local-field vectors are not closed under G -> -G"))
        })
        .collect::<Result<_>>()?;
    let one_center = one_center_momentum(ctx, sampler.setup)?;
    let grid_mesh = Mesh::new(ctx, &sampler.setup.grid)?;
    let points = crystal.grid.index.points();
    let volume = sampler.lattice.determinant().abs();
    let degeneracy = R::constant(sampler.degeneracy());
    let scissor = R::constant(request.scissor);
    let mut values: Vec<Complex<R>> = Vec::with_capacity(total * 2 * rows);
    let mut transition_energies: Vec<R> = Vec::with_capacity(total);
    let mut transition_stars: Vec<R> = Vec::with_capacity(total);
    let mut transition_spins: Vec<u8> = Vec::with_capacity(total);
    let mut residual = R::ZERO;
    let mut onset = R::constant(f64::INFINITY);
    let mut sum_rule = [[R::ZERO; 3]; 3];
    let mut plasma_frequency = [[R::ZERO; 3]; 3];
    let weight = R::constant(1. / mesh.points() as f64);
    let volume_in = R::constant(volume);
    let fermi = sampler.state.fermi;
    let smearing = sampler.state.options.smearing;
    let width_smear = R::constant(sampler.state.options.width.max(1e-6));
    let mut point = vec![0usize; sampler.channels()];
    let mut scratch = engine.as_ref().map(|e| e.scratch(ctx)).transpose()?;
    let mut add = |s: usize,
                   frame: &crate::wannier::sampling::Frame<R>,
                   offset: usize|
     -> Result<()> {
        if let (None, Some(given)) = (held, request.window) {
            multiplets.observe(s, frame.fractional, frame.levels.as_slice());
            if multiplets.cuts(given) {
                // Refused when the pass ends; the points left are read for their levels alone.
                return Ok(());
            }
        }
        let fractional = zone.points[point[s]];
        let star = R::constant(zone.stars[point[s]]);
        point[s] += 1;
        let k: [f64; 3] = (sampler.reciprocal * nalgebra::Vector3::from(fractional)).into();
        let momenta = band_momenta_with(
            ctx,
            sampler.setup,
            &grid_mesh,
            frame,
            k,
            &one_center,
            velocity_operators(crystal, sampler.state, s)?,
        )?;
        if momenta.residual > residual {
            residual = momenta.residual;
        }
        let (valence, conduction) = window[s];
        let n_sel = if is_metal {
            bands
        } else {
            valence + conduction
        };
        let energies = frame.energies.as_slice();
        // A spinor frame's samples and projection rows are `(component, band)`: its bands are
        // read whole and each pair density sums the two components.
        let components = frame.components;
        let held_bands = energies.len();
        let (first, span) = if components == 1 {
            (offset, n_sel)
        } else {
            (0, components * held_bands)
        };
        let row = |c: usize, a: usize| {
            if components == 1 {
                a
            } else {
                c * held_bands + offset + a
            }
        };
        let samples = if rpa {
            Some(read_block::<R>(
                &frame.samples,
                first * points,
                product(&[span, points])?,
            )?)
        } else {
            None
        };
        let projections: Vec<Vec<Vec<Complex<R>>>> = if rpa {
            (0..n_sel)
                .map(|a| {
                    (0..components)
                        .map(|c| {
                            (0..crystal.p)
                                .map(|i| frame.projections[(c * held_bands + offset + a, i)])
                                .collect()
                        })
                        .collect()
                })
                .collect()
        } else {
            vec![]
        };
        let mut forward = vec![Complex::<R>::default(); body.len()];
        let at = |a: usize| offset + a;
        let band_amps: Vec<Vec<Vec<Complex<R>>>> = match &hubbard_kernel {
            Some(hk) => (0..n_sel)
                .map(|a| hk.band_amplitudes(&frame.projections, held_bands, at(a)))
                .collect(),
            None => vec![],
        };
        let mut u_fwd = vec![Complex::<R>::default(); mu];
        let mut u_bwd = vec![Complex::<R>::default(); mu];
        if is_metal {
            let mut occ = vec![R::ZERO; bands];
            for n in 0..bands {
                let x = (energies[at(n)] - fermi) / width_smear;
                occ[n] = degeneracy * smearing.occupation(x);
                let df_de = -smearing.slope(x) / width_smear;
                if df_de > R::constant(1e-12) {
                    let fn_idx = at(n);
                    let fac =
                        R::constant(4.0 * PI) * degeneracy * weight * star * df_de / volume_in;
                    for a in 0..3 {
                        for b in 0..3 {
                            plasma_frequency[a][b] += fac
                                * (momenta.matrices[a][(fn_idx, fn_idx)]
                                    * momenta.matrices[b][(fn_idx, fn_idx)].conj())
                                .re;
                        }
                    }
                }
            }
            for v in 0..bands {
                for c in (v + 1)..bands {
                    let gap = energies[at(c)] - energies[at(v)];
                    let occ_diff = (occ[v] - occ[c]) / degeneracy;
                    if gap <= R::constant(1e-5) || occ_diff <= R::constant(1e-6) {
                        continue;
                    }
                    let shifted = gap + scissor;
                    if shifted <= R::ZERO {
                        return Err(invalid(
                            "the scissor closes the gap: a transition energy is not positive",
                        ));
                    }
                    if shifted < onset {
                        onset = shifted;
                    }
                    let (fv, fc) = (at(v), at(c));
                    let head: [Complex<R>; 3] =
                        std::array::from_fn(|a| momenta.matrices[a][(fv, fc)] / gap);
                    let star_eff = star * occ_diff;
                    for (a, row) in sum_rule.iter_mut().enumerate() {
                        for (b, to) in row.iter_mut().enumerate() {
                            *to += degeneracy
                                * weight
                                * star_eff
                                * R::constant(2.)
                                * (momenta.matrices[a][(fv, fc)] * momenta.matrices[b][(fc, fv)])
                                    .re
                                * shifted
                                / (gap * gap);
                        }
                    }
                    values.extend_from_slice(&head);
                    if let Some(hk) = &hubbard_kernel {
                        hk.transition_rows(s, &band_amps[v], &band_amps[c], &mut u_fwd, &mut u_bwd);
                    }
                    if let (Some(engine), Some(scratch), Some(samples), Some(augmentation)) =
                        (&engine, scratch.as_mut(), &samples, &augmentation)
                    {
                        let (pv, pc) = (&projections[v], &projections[c]);
                        let grid = |a: usize| -> Vec<&[Complex<R>]> {
                            (0..components)
                                .map(|s| &samples[row(s, a) * points..(row(s, a) + 1) * points])
                                .collect()
                        };
                        engine.smooth_components(scratch, &grid(v), &grid(c), &mut forward)?;
                        let mut backward: Vec<Complex<R>> =
                            negative.iter().map(|&j| forward[j].conj()).collect();
                        for (a, b) in pv.iter().zip(pc) {
                            augmentation.add(a, b, &mut forward);
                        }
                        for (a, b) in pv.iter().zip(pc) {
                            augmentation.add(b, a, &mut backward);
                        }
                        values.extend_from_slice(&forward);
                        values.extend_from_slice(&u_fwd);
                        values.extend(head.iter().map(|h| -h.conj()));
                        values.extend_from_slice(&backward);
                        values.extend_from_slice(&u_bwd);
                    } else {
                        values.extend_from_slice(&u_fwd);
                        values.extend(head.iter().map(|h| -h.conj()));
                        values.extend_from_slice(&u_bwd);
                    }
                    transition_energies.push(shifted);
                    transition_stars.push(star_eff);
                    transition_spins.push(s as u8);
                }
            }
            return Ok(());
        }
        for v in 0..valence {
            for c in valence..valence + conduction {
                let gap = energies[at(c)] - energies[at(v)];
                if gap <= R::ZERO {
                    return Err(invalid("an empty band lies below an occupied one"));
                }
                let shifted = gap + scissor;
                if shifted <= R::ZERO {
                    return Err(invalid(
                        "the scissor closes the gap: a transition energy is not positive",
                    ));
                }
                if shifted < onset {
                    onset = shifted;
                }
                let (fv, fc) = (at(v), at(c));
                let head: [Complex<R>; 3] =
                    std::array::from_fn(|a| momenta.matrices[a][(fv, fc)] / gap);
                for (a, row) in sum_rule.iter_mut().enumerate() {
                    for (b, to) in row.iter_mut().enumerate() {
                        *to += degeneracy
                            * weight
                            * star
                            * R::constant(2.)
                            * (momenta.matrices[a][(fv, fc)] * momenta.matrices[b][(fc, fv)]).re
                            * shifted
                            / (gap * gap);
                    }
                }
                values.extend_from_slice(&head);
                if let Some(hk) = &hubbard_kernel {
                    hk.transition_rows(s, &band_amps[v], &band_amps[c], &mut u_fwd, &mut u_bwd);
                }
                if let (Some(engine), Some(scratch), Some(samples), Some(augmentation)) =
                    (&engine, scratch.as_mut(), &samples, &augmentation)
                {
                    let (pv, pc) = (&projections[v], &projections[c]);
                    let grid = |a: usize| -> Vec<&[Complex<R>]> {
                        (0..components)
                            .map(|s| &samples[row(s, a) * points..(row(s, a) + 1) * points])
                            .collect()
                    };
                    engine.smooth_components(scratch, &grid(v), &grid(c), &mut forward)?;
                    // The smooth part of `rho_cv(G)` is `conj(rho_vc(-G))` exactly (the transform
                    // of a conjugate); the augmentation is added for each order on its own.
                    let mut backward: Vec<Complex<R>> =
                        negative.iter().map(|&j| forward[j].conj()).collect();
                    for (a, b) in pv.iter().zip(pc) {
                        augmentation.add(a, b, &mut forward);
                    }
                    for (a, b) in pv.iter().zip(pc) {
                        augmentation.add(b, a, &mut backward);
                    }
                    values.extend_from_slice(&forward);
                    values.extend_from_slice(&u_fwd);
                    values.extend(head.iter().map(|h| -h.conj()));
                    values.extend_from_slice(&backward);
                    values.extend_from_slice(&u_bwd);
                } else {
                    values.extend_from_slice(&u_fwd);
                    values.extend(head.iter().map(|h| -h.conj()));
                    values.extend_from_slice(&u_bwd);
                }
                transition_energies.push(shifted);
                transition_stars.push(star);
                transition_spins.push(s as u8);
            }
        }
        Ok(())
    };
    let transitions_stage = ctx.stage("dielectric transitions");
    match held {
        None => sampler.visit_listed_kept(&zone.points, &selections, kept, |s, frame| {
            add(s, &frame, 0)
        })?,
        Some(frames) => {
            if zone.points.len() != mesh.points()
                || frames.len() != sampler.channels()
                || frames.iter().any(|f| f.len() != mesh.points())
            {
                return Err(invalid("the held frames do not cover the mesh"));
            }
            for k in 0..mesh.points() {
                for (s, channel) in frames.iter().enumerate() {
                    let frame = &channel[k];
                    let first = selections[s][0];
                    if frame.energies.as_slice().len() < selections[s].last().map_or(0, |b| b + 1) {
                        return Err(invalid("a held frame lacks the window's bands"));
                    }
                    add(s, frame, first)?;
                }
            }
        }
    }
    drop(transitions_stage);
    if let (None, Some(given)) = (held, request.window) {
        multiplets.check(given)?;
    }
    if !is_metal && transition_energies.len() != total {
        return Err(invalid("the mesh made the wrong number of transitions"));
    }
    let vectors = engine.map(|e| e.vectors).unwrap_or_default();
    let fxc = if request.kernel == Kernel::Adiabatic && !body.is_empty() {
        Some(adiabatic_kernel::<R>(
            crystal,
            sampler.state,
            &body,
            &vectors,
        )?)
    } else {
        None
    };
    let coulomb = vectors
        .iter()
        .map(|v| (R::constant(4. * PI) / (v[0] * v[0] + v[1] * v[1] + v[2] * v[2])).root())
        .collect();
    // The first moment is completed here, `chi0` in `Pairs::polarizability`.
    if let Some(completion) = &completion {
        sum_rule = completion.tensor(sum_rule);
        plasma_frequency = completion.tensor(plasma_frequency);
    }
    Ok(Pairs {
        rows,
        values,
        energies: transition_energies,
        stars: transition_stars,
        spins: transition_spins,
        completion,
        vectors,
        coulomb,
        fxc,
        hubbard: hubbard_kernel,
        degeneracy,
        scale: degeneracy * weight / volume_in,
        mesh: mesh.size,
        window,
        onset,
        sum_rule,
        electrons: crystal.electrons.report(),
        volume,
        residual,
        plasma_frequency,
        _stored: stored,
    })
}

impl<R: PeriodicReal> Pairs<R> {
    /// Column `2 t + 1` (`rho_cv`) of transition `t` with `backward`, else column `2 t`
    /// (`rho_vc`): the three head rows, then the local-field vectors, then the Hubbard rows.
    pub fn column(&self, t: usize, backward: bool) -> &[Complex<R>] {
        let first = (2 * t + usize::from(backward)) * self.rows;
        &self.values[first..first + self.rows]
    }
    /// `sqrt(4 pi) / |G|` of each local-field vector.
    pub fn coulomb(&self) -> &[R] {
        &self.coulomb
    }
    /// Adiabatic DFT+U optical kernel, if active.
    pub(super) fn hubbard(&self) -> Option<&OpticalKernel> {
        self.hubbard.as_ref()
    }
    /// Reciprocal-space adiabatic XC kernel, if active.
    pub(super) fn fxc(&self) -> Option<&AdiabaticKernel<R>> {
        self.fxc.as_ref()
    }
    /// Spin channel index (`0` or `1`) of each transition.
    pub(super) fn spins(&self) -> &[u8] {
        &self.spins
    }
    /// Band degeneracy `g`.
    pub fn degeneracy(&self) -> R {
        self.degeneracy
    }
    /// `g w_k / Omega`, the weight of one transition in `chi0`.
    pub fn scale(&self) -> R {
        self.scale
    }
    /// `chi0(z)` (rows and columns: the three head rows, then the local-field vectors, then the
    /// Hubbard rows; Bohr^-3 Hartree^-1 on head/local-field rows): `sum_t rho_t w_t(z) rho_t^dagger`.
    ///
    /// Over a reduced zone the star sum is completed by the group average ([`super::zone`]):
    /// the matrix is the whole mesh's.
    pub fn polarizability(&self, z: Complex<R>) -> Result<DMatrix<Complex<R>>> {
        let chi = polarizability(self, z, self.scale)?;
        Ok(match &self.completion {
            Some(completion) => completion.complete(&chi),
            None => chi,
        })
    }
    /// `eps^{ab}(z)` (module documentation): the head alone without local-field rows (includes
    /// the adiabatic Hubbard kernel when active).
    pub fn tensor(&self, z: Complex<R>) -> Result<[[Complex<R>; 3]; 3]> {
        self.macroscopic_at(z, R::ZERO)
    }

    fn macroscopic_at(&self, z: Complex<R>, alpha: R) -> Result<[[Complex<R>; 3]; 3]> {
        let hubbard_volume = R::constant(self.volume) / self.degeneracy;
        match &self.fxc {
            Some(AdiabaticKernel::Spin(fxc_ss)) => {
                let chi_up = polarizability_spin(self, z, self.scale, Some(0))?;
                let chi_dn = polarizability_spin(self, z, self.scale, Some(1))?;
                let complete = |chi: DMatrix<Complex<R>>| -> DMatrix<Complex<R>> {
                    match &self.completion {
                        Some(completion) => completion.complete(&chi),
                        None => chi,
                    }
                };
                macroscopic_spin(
                    &[complete(chi_up), complete(chi_dn)],
                    &self.coulomb,
                    fxc_ss,
                    alpha,
                    self.hubbard.as_ref(),
                    hubbard_volume,
                )
            }
            Some(AdiabaticKernel::Charge(fxc)) => macroscopic(
                &self.polarizability(z)?,
                &self.coulomb,
                Some(fxc),
                alpha,
                self.hubbard.as_ref(),
                hubbard_volume,
            ),
            None => macroscopic(
                &self.polarizability(z)?,
                &self.coulomb,
                None,
                alpha,
                self.hubbard.as_ref(),
                hubbard_volume,
            ),
        }
    }
}

/// `chi0(z)` on the stored rows: `sum_t rho_t w_t(z) rho_t^dagger`, in chunks of transitions in
/// a fixed order.
fn polarizability<R: PeriodicReal>(
    columns: &Pairs<R>,
    z: Complex<R>,
    scale: R,
) -> Result<DMatrix<Complex<R>>> {
    polarizability_spin(columns, z, scale, None)
}

fn polarizability_spin<R: PeriodicReal>(
    columns: &Pairs<R>,
    z: Complex<R>,
    scale: R,
    spin_filter: Option<u8>,
) -> Result<DMatrix<Complex<R>>> {
    let n = columns.rows;
    let count = columns.energies.len();
    let mut chi = DMatrix::<Complex<R>>::zeros(n, n);
    for first in (0..count).step_by(CHUNK) {
        let last = (first + CHUNK).min(count);
        let width = 2 * (last - first);
        let left = DMatrixView::from_slice(&columns.values[first * 2 * n..last * 2 * n], n, width);
        let right = DMatrix::from_fn(width, n, |i, g| {
            let t = first + i / 2;
            if let Some(s) = spin_filter {
                if columns.spins[t] != s {
                    return Complex::default();
                }
            }
            let energy = columns.energies[t];
            let scale = scale * columns.stars[t];
            let w = if i % 2 == 0 {
                Complex::new(scale, R::ZERO) / (z - energy)
            } else {
                Complex::new(-scale, R::ZERO) / (z + energy)
            };
            w * left[(g, i)].conj()
        });
        chi += complex_product(left, false, right.as_view())?;
    }
    if chi.iter().any(|v| !finite(*v)) {
        return Err(invalid(
            "the polarizability is not finite: a frequency sits on an undamped pole",
        ));
    }
    Ok(chi)
}

/// `eps^{ab} = delta_ab - 4 pi chibar^{ab}_00` from `chi0` (head rows first, then the
/// local-field vectors with `sqrt(4 pi) / |G|` in `coulomb`).
///
/// With the long-range kernel (`alpha > 0`) the body's interaction is `v + f_xc =
/// (4 pi - alpha) / |G|^2` and the head's is `f_xc` alone (`v` has no macroscopic term), `-alpha`
/// on the head rows (divided by `q`): `chi~ = (1 + alpha chibar)^-1 chibar`, isotropic in the head
/// rows, so exact along the principal axes of a cubic crystal.
fn macroscopic<R: Real>(
    chi: &DMatrix<Complex<R>>,
    coulomb: &[R],
    fxc: Option<&DMatrix<Complex<R>>>,
    alpha: R,
    hubbard: Option<&OpticalKernel>,
    hubbard_volume: R,
) -> Result<[[Complex<R>; 3]; 3]> {
    let nb = coulomb.len();
    let mu = hubbard.map_or(0, |h| h.size);
    let shrink = (R::ONE - alpha / R::constant(4. * PI)).root();
    let coulomb: Vec<R> = coulomb.iter().map(|c| *c * shrink).collect();
    let one = |on: bool| if on { R::ONE } else { R::ZERO };
    let mut bar = chi.view((0, 0), (3, 3)).into_owned();
    if mu == 0 && fxc.is_none() && nb > 0 {
        // (1 - v^1/2 chi_body v^1/2) X = v^1/2 chi_{G, b}; chibar = chi_00 + chi_{a, G} v^1/2 X.
        let system = DMatrix::from_fn(nb, nb, |g, h| {
            Complex::new(one(g == h), R::ZERO) - chi[(3 + g, 3 + h)] * coulomb[g] * coulomb[h]
        });
        let wings = DMatrix::from_fn(nb, 3, |g, b| chi[(3 + g, b)] * coulomb[g]);
        let solved = system
            .lu()
            .solve(&wings)
            .ok_or_else(|| invalid("the local-field dielectric matrix is singular"))?;
        for a in 0..3 {
            for b in 0..3 {
                bar[(a, b)] += (0..nb)
                    .map(|g| chi[(a, 3 + g)] * coulomb[g] * solved[(g, b)])
                    .sum::<Complex<R>>();
            }
        }
    } else if nb + mu > 0 {
        let rest = nb + mu;
        let chi_rest = chi.view((3, 3), (rest, rest));
        let chi_rb = chi.view((3, 0), (rest, 3));
        let mut kernel = DMatrix::<Complex<R>>::zeros(rest, rest);
        for g in 0..nb {
            kernel[(g, g)] = Complex::new(coulomb[g] * coulomb[g], R::ZERO);
        }
        if let Some(fxc) = fxc {
            let mut body = kernel.view_mut((0, 0), (nb, nb));
            body += fxc;
        }
        if let Some(hk) = hubbard.filter(|_| mu > 0) {
            kernel
                .view_mut((nb, nb), (mu, mu))
                .copy_from(&(rounded::<R>(&hk.singlet) * Complex::new(hubbard_volume, R::ZERO)));
        }
        let system = DMatrix::<Complex<R>>::identity(rest, rest) - &kernel * chi_rest;
        let wings = &kernel * chi_rb;
        let solved = system
            .lu()
            .solve(&wings)
            .ok_or_else(|| invalid("the local-field dielectric matrix is singular"))?;
        let head_corr = chi.view((0, 3), (3, rest)) * solved;
        bar += head_corr;
    }
    if alpha != R::ZERO {
        let system = nalgebra::Matrix3::<Complex<R>>::identity()
            + nalgebra::Matrix3::from_fn(|a, b| bar[(a, b)] * alpha);
        let solved = system
            .try_inverse()
            .ok_or_else(|| invalid("the long-range kernel's head is singular"))?
            * nalgebra::Matrix3::from_fn(|a, b| bar[(a, b)]);
        bar = DMatrix::from_fn(3, 3, |a, b| solved[(a, b)]);
    }
    let out: [[Complex<R>; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            Complex::new(one(a == b), R::ZERO) - bar[(a, b)] * R::constant(4. * PI)
        })
    });
    if out.iter().flatten().any(|v| !finite(*v)) {
        return Err(invalid("the dielectric tensor is not finite"));
    }
    Ok(out)
}

/// Spin-resolved macroscopic dielectric tensor `eps^{ab}(z)` for collinear `spins=2` with
/// `Kernel::Adiabatic` (solving the coupled `2*nb + mu` spin-channel Dyson equation).
fn macroscopic_spin<R: Real>(
    chi_spin: &[DMatrix<Complex<R>>; 2],
    coulomb: &[R],
    fxc_ss: &[[DMatrix<Complex<R>>; 2]; 2],
    alpha: R,
    hubbard: Option<&OpticalKernel>,
    hubbard_volume: R,
) -> Result<[[Complex<R>; 3]; 3]> {
    let nb = coulomb.len();
    let mu = hubbard.map_or(0, |h| h.size);
    let shrink = (R::ONE - alpha / R::constant(4. * PI)).root();
    let coulomb: Vec<R> = coulomb.iter().map(|c| *c * shrink).collect();
    let one = |on: bool| if on { R::ONE } else { R::ZERO };
    let mut bar =
        (chi_spin[0].view((0, 0), (3, 3)) + chi_spin[1].view((0, 0), (3, 3))).into_owned();
    let rest = 2 * nb + mu;
    if rest > 0 {
        let mut chi_rest = DMatrix::<Complex<R>>::zeros(rest, rest);
        let mut chi_rb = DMatrix::<Complex<R>>::zeros(rest, 3);
        let mut chi_hr = DMatrix::<Complex<R>>::zeros(3, rest);
        for s in 0..2 {
            let off = s * nb;
            chi_rest
                .view_mut((off, off), (nb, nb))
                .copy_from(&chi_spin[s].view((3, 3), (nb, nb)));
            chi_rb
                .view_mut((off, 0), (nb, 3))
                .copy_from(&chi_spin[s].view((3, 0), (nb, 3)));
            chi_hr
                .view_mut((0, off), (3, nb))
                .copy_from(&chi_spin[s].view((0, 3), (3, nb)));
        }
        if mu > 0 {
            let chi_tot = &chi_spin[0] + &chi_spin[1];
            chi_rest
                .view_mut((2 * nb, 2 * nb), (mu, mu))
                .copy_from(&chi_tot.view((3 + nb, 3 + nb), (mu, mu)));
            chi_rb
                .view_mut((2 * nb, 0), (mu, 3))
                .copy_from(&chi_tot.view((3 + nb, 0), (mu, 3)));
            chi_hr
                .view_mut((0, 2 * nb), (3, mu))
                .copy_from(&chi_tot.view((0, 3 + nb), (3, mu)));
            for s in 0..2 {
                let off = s * nb;
                chi_rest
                    .view_mut((off, 2 * nb), (nb, mu))
                    .copy_from(&chi_spin[s].view((3, 3 + nb), (nb, mu)));
                chi_rest
                    .view_mut((2 * nb, off), (mu, nb))
                    .copy_from(&chi_spin[s].view((3 + nb, 3), (mu, nb)));
            }
        }
        let mut kernel = DMatrix::<Complex<R>>::zeros(rest, rest);
        for s in 0..2 {
            for sp in 0..2 {
                let mut block = kernel.view_mut((s * nb, sp * nb), (nb, nb));
                block += &fxc_ss[s][sp];
                for g in 0..nb {
                    block[(g, g)] += Complex::new(coulomb[g] * coulomb[g], R::ZERO);
                }
            }
        }
        if let Some(hk) = hubbard.filter(|_| mu > 0) {
            kernel
                .view_mut((2 * nb, 2 * nb), (mu, mu))
                .copy_from(&(rounded::<R>(&hk.singlet) * Complex::new(hubbard_volume, R::ZERO)));
        }
        let system = DMatrix::<Complex<R>>::identity(rest, rest) - &kernel * chi_rest;
        let wings = &kernel * chi_rb;
        let solved = system.lu().solve(&wings).ok_or_else(|| {
            invalid("the spin-resolved local-field dielectric matrix is singular")
        })?;
        bar += chi_hr * solved;
    }
    if alpha != R::ZERO {
        let system = nalgebra::Matrix3::<Complex<R>>::identity()
            + nalgebra::Matrix3::from_fn(|a, b| bar[(a, b)] * alpha);
        let solved = system
            .try_inverse()
            .ok_or_else(|| invalid("the long-range kernel's head is singular"))?
            * nalgebra::Matrix3::from_fn(|a, b| bar[(a, b)]);
        bar = DMatrix::from_fn(3, 3, |a, b| solved[(a, b)]);
    }
    let out: [[Complex<R>; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            Complex::new(one(a == b), R::ZERO) - bar[(a, b)] * R::constant(4. * PI)
        })
    });
    if out.iter().flatten().any(|v| !finite(*v)) {
        return Err(invalid("the dielectric tensor is not finite"));
    }
    Ok(out)
}

/// Reciprocal-space adiabatic exchange-correlation kernel `f_xc(G, G')` on the local-field
/// vectors `body` (with Cartesian `vectors`), supporting `spins=1`, `spins=2`, and meta-GGAs.
pub(super) fn adiabatic_kernel<R: PeriodicReal>(
    crystal: &super::super::Crystal<R>,
    state: &super::super::PeriodicResult<R>,
    body: &[[i64; 3]],
    vectors: &[[R; 3]],
) -> Result<AdiabaticKernel<R>>
where
    Complex<R>: Scalar,
{
    use super::super::solver::{reciprocal_in, SpectralIn};
    use mandacaru_math::fft::Fft3;
    use mandacaru_models::grid_xc;

    let ctx = &crystal.context;
    let definition = mandacaru_models::functional(&crystal.functional)?;
    let gradient = definition.semilocal.gradient();
    let relativistic = crystal.relativistic && definition.semilocal.relativistic_exchange();
    let n = crystal.grid.index.points();
    let shape = crystal.grid.index.shape();
    let volume = n as f64 * crystal.grid.index.dv();
    let rho = state.density.as_slice();
    if rho.len() < crystal.spins * n {
        return Err(invalid(
            "the converged density does not match the crystal grid",
        ));
    }
    let (zero, half, two) = (R::ZERO, R::constant(0.5), R::constant(2.));
    // A density or kinetic density is never taken below zero.
    let floor = |x: R| if x > zero { x } else { zero };

    let mut densities = ctx.allocate::<R>(2 * n)?;
    let core = crystal.core.as_slice();
    if crystal.spins == 1 {
        for k in 0..n {
            let share = floor(half * rho[k] + half * core[k]);
            densities.as_mut_slice()[k] = share;
            densities.as_mut_slice()[n + k] = share;
        }
    } else {
        for k in 0..n {
            densities.as_mut_slice()[k] = floor(rho[k] + half * core[k]);
            densities.as_mut_slice()[n + k] = floor(rho[n + k] + half * core[k]);
        }
    }

    let tau_buf = state.kinetic_density.as_ref().map(|t| t.as_slice());
    let core_tau = crystal.core_tau.as_ref().map(|t| t.as_slice());

    let mut fft = Fft3::<R>::new(ctx, shape)?;
    let gradients = if gradient {
        let mut g = ctx.allocate::<R>(6 * n)?;
        grid_xc::field_gradients(
            &mut SpectralIn::new(crystal, &mut fft)?,
            densities.as_slice(),
            2,
            n,
            g.as_mut_slice(),
        )?;
        Some(g)
    } else {
        None
    };

    let mut f_rr_ss = [
        [vec![zero; n], vec![zero; n]],
        [vec![zero; n], vec![zero; n]],
    ];
    let axes3 = || [vec![zero; n], vec![zero; n], vec![zero; n]];
    let mut f_rg_ss = gradient.then(|| [[axes3(), axes3()], [axes3(), axes3()]]);
    let mut f_gg_ss = gradient.then(|| {
        let pair = || [axes3(), axes3(), axes3()];
        [[pair(), pair()], [pair(), pair()]]
    });

    let dens = densities.as_slice();
    for k in 0..n {
        let (up, dn) = (dens[k], dens[n + k]);
        if up + dn <= R::WEIGHT_CUTOFF {
            continue;
        }
        let s = match gradients.as_ref() {
            Some(g) => grid_xc::contractions(g.as_slice(), n, k),
            None => [zero; 3],
        };
        let (first, second): ([R; 5], [[R; 5]; 5]) = if definition.requires_tau {
            let ct = core_tau.map_or(zero, |c| c[k]);
            let (tau_up, tau_dn) = match tau_buf {
                Some(t) if crystal.spins == 1 => {
                    let share = floor(half * t[k] + half * ct);
                    (share, share)
                }
                Some(t) => (floor(t[k] + half * ct), floor(t[n + k] + half * ct)),
                None => (zero, zero),
            };
            let (_, f7, s7) =
                R::point_hessian_meta([up, dn, s[0], s[1], s[2], tau_up, tau_dn], relativistic)?;
            let f5 = std::array::from_fn(|i| f7[i]);
            let s5 = std::array::from_fn(|i| std::array::from_fn(|j| s7[i][j]));
            (f5, s5)
        } else {
            let (_, f5, s5) = R::point_hessian(
                definition.semilocal,
                [up, dn, s[0], s[1], s[2]],
                relativistic,
            )?;
            (f5, s5)
        };

        for a in 0..2 {
            for b in 0..2 {
                f_rr_ss[a][b][k] = second[a][b];
            }
        }
        if let (Some(g), Some(frg), Some(fgg)) =
            (gradients.as_ref(), f_rg_ss.as_mut(), f_gg_ss.as_mut())
        {
            let gs = g.as_slice();
            let grad_up = [gs[k], gs[n + k], gs[2 * n + k]];
            let grad_dn = [gs[3 * n + k], gs[4 * n + k], gs[5 * n + k]];
            // ds_m / d(grad_rho_spin):
            // spin 0 (up): m=2 -> 2 grad_up, m=3 -> grad_dn, m=4 -> 0
            // spin 1 (dn): m=2 -> 0,         m=3 -> grad_up, m=4 -> 2 grad_dn
            let ds_dgrad = |spin: usize, m: usize, axis: usize| -> R {
                match (spin, m) {
                    (0, 2) => two * grad_up[axis],
                    (0, 3) => grad_dn[axis],
                    (1, 3) => grad_up[axis],
                    (1, 4) => two * grad_dn[axis],
                    _ => zero,
                }
            };
            for sa in 0..2 {
                for sb in 0..2 {
                    for axis in 0..3 {
                        frg[sa][sb][axis][k] = (2..5)
                            .map(|m| second[sa][m] * ds_dgrad(sb, m, axis))
                            .sum::<R>();
                    }
                    let diag = match (sa, sb) {
                        (0, 0) => two * first[2],
                        (0, 1) | (1, 0) => first[3],
                        _ => two * first[4],
                    };
                    for a in 0..3 {
                        for b in a..3 {
                            let mut val = if a == b { diag } else { zero };
                            for m in 2..5 {
                                for l in 2..5 {
                                    val += second[m][l] * ds_dgrad(sa, m, a) * ds_dgrad(sb, l, b);
                                }
                            }
                            fgg[sa][sb][a][b][k] = val;
                            fgg[sa][sb][b][a][k] = val;
                        }
                    }
                }
            }
        }
    }

    let inv_vol = R::constant(1. / volume);
    let to_rec = |field: &[R], fft: &mut Fft3<R>| -> Result<Vec<Complex<R>>> {
        let buf = reciprocal_in(crystal, fft, field)?;
        Ok(buf.as_slice().iter().map(|v| *v * inv_vol).collect())
    };
    let nb = body.len();
    let assemble = |f_rr: &[R],
                    f_rg: Option<&[Vec<R>; 3]>,
                    f_gg: Option<&[[Vec<R>; 3]; 3]>,
                    fft: &mut Fft3<R>|
     -> Result<DMatrix<Complex<R>>> {
        let f_rr_g = to_rec(f_rr, fft)?;
        let f_rg_g = match f_rg {
            Some(frg) => Some([
                to_rec(&frg[0], fft)?,
                to_rec(&frg[1], fft)?,
                to_rec(&frg[2], fft)?,
            ]),
            None => None,
        };
        let f_gg_g = match f_gg {
            Some(fgg) => {
                let mut out = Vec::with_capacity(6);
                for a in 0..3 {
                    for b in a..3 {
                        out.push(to_rec(&fgg[a][b], fft)?);
                    }
                }
                Some(out)
            }
            None => None,
        };
        let sym_idx = |a: usize, b: usize| -> usize {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            match (lo, hi) {
                (0, 0) => 0,
                (0, 1) => 1,
                (0, 2) => 2,
                (1, 1) => 3,
                (1, 2) => 4,
                _ => 5,
            }
        };
        let mut fxc = DMatrix::<Complex<R>>::zeros(nb, nb);
        for g in 0..nb {
            for h in 0..nb {
                let i0 = (body[g][0] - body[h][0]).rem_euclid(shape[0] as i64) as usize;
                let i1 = (body[g][1] - body[h][1]).rem_euclid(shape[1] as i64) as usize;
                let i2 = (body[g][2] - body[h][2]).rem_euclid(shape[2] as i64) as usize;
                let idx = (i0 * shape[1] + i1) * shape[2] + i2;
                let mut val = f_rr_g[idx];
                if let (Some(frg), Some(fgg)) = (f_rg_g.as_ref(), f_gg_g.as_ref()) {
                    let gv = vectors[g];
                    let hv = vectors[h];
                    for a in 0..3 {
                        val += Complex::new(zero, hv[a] - gv[a]) * frg[a][idx];
                    }
                    for a in 0..3 {
                        for b in 0..3 {
                            val += Complex::new(gv[a] * hv[b], zero) * fgg[sym_idx(a, b)][idx];
                        }
                    }
                }
                fxc[(g, h)] = val;
            }
        }
        Ok(fxc)
    };

    if crystal.spins == 1 {
        let quarter = R::constant(0.25);
        let mut f_rr = vec![zero; n];
        for k in 0..n {
            f_rr[k] = quarter * (f_rr_ss[0][0][k] + two * f_rr_ss[0][1][k] + f_rr_ss[1][1][k]);
        }
        let f_rg = f_rg_ss.as_ref().map(|ss| {
            std::array::from_fn(|axis| {
                (0..n)
                    .map(|k| {
                        quarter
                            * (ss[0][0][axis][k]
                                + ss[0][1][axis][k]
                                + ss[1][0][axis][k]
                                + ss[1][1][axis][k])
                    })
                    .collect()
            })
        });
        let f_gg = f_gg_ss.as_ref().map(|ss| {
            std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    (0..n)
                        .map(|k| {
                            quarter
                                * (ss[0][0][a][b][k]
                                    + ss[0][1][a][b][k]
                                    + ss[1][0][a][b][k]
                                    + ss[1][1][a][b][k])
                        })
                        .collect()
                })
            })
        });
        let mat = assemble(&f_rr, f_rg.as_ref(), f_gg.as_ref(), &mut fft)?;
        Ok(AdiabaticKernel::Charge(mat))
    } else {
        let f_uu = assemble(
            &f_rr_ss[0][0],
            f_rg_ss.as_ref().map(|s| &s[0][0]),
            f_gg_ss.as_ref().map(|s| &s[0][0]),
            &mut fft,
        )?;
        let f_ud = assemble(
            &f_rr_ss[0][1],
            f_rg_ss.as_ref().map(|s| &s[0][1]),
            f_gg_ss.as_ref().map(|s| &s[0][1]),
            &mut fft,
        )?;
        let f_du = assemble(
            &f_rr_ss[1][0],
            f_rg_ss.as_ref().map(|s| &s[1][0]),
            f_gg_ss.as_ref().map(|s| &s[1][0]),
            &mut fft,
        )?;
        let f_dd = assemble(
            &f_rr_ss[1][1],
            f_rg_ss.as_ref().map(|s| &s[1][1]),
            f_gg_ss.as_ref().map(|s| &s[1][1]),
            &mut fft,
        )?;
        Ok(AdiabaticKernel::Spin([[f_uu, f_ud], [f_du, f_dd]]))
    }
}
