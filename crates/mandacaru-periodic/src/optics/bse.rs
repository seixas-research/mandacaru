//! The Bethe-Salpeter equation of an insulating crystal on its Kohn-Sham states, in the
//! Tamm-Dancoff approximation: bound excitons and the
//! excitonic `epsilon(omega)` at `q -> 0`.
//!
//! The transitions `t = (k, v, c)` of a window of valence and conduction bands on the whole
//! Gamma-anchored mesh (closed under `-k`, `N_k` points, cell volume `Omega`) span
//!
//! ```text
//! H_{t t'} = D_t delta_{t t'} + K^x_{t t'} - K^d_{t t'},     D_t = e_ck - e_vk + scissor,
//! K^x_{t t'} = (g / (N_k Omega)) sum_{0 < |G| <= cutoff} rho_t(G)^* v(G) rho_t'(G)   (singlets),
//! K^d_{t t'} = (1 / (N_k Omega)) sum_{G G'} M_vv'(p + G')^* W_{G'G}(p) M_cc'(p + G),
//! ```
//!
//! with `g = 2` the band degeneracy of a closed shell, `rho_t(G) = <vk| e^{-iG.r} |ck>` the
//! exchange columns of the dielectric function ([`super::dielectric::Pairs`]), `p = k' - k` the
//! mesh vector of the pair, `M_ab(Q) = <a k| e^{-iQ.r} |b k'>` the pair densities of the
//! screening code with the complete PAW augmentation, and `W(p)` the statically screened
//! interaction of the whole mesh in the full RPA ([`crate::screening::interaction`]).
//! Triplets drop `K^x`. With the direct term written this way `H` is Hermitian by the symmetry
//! of `W` alone; the assembled matrix's anti-Hermitian residual is reported.
//!
//! **Spinor crystals** (with or without spin-orbit coupling): the transitions are spinor
//! pairs, `g = 1`, every pair density is the charge density `psi_a^dagger psi_b`, summed over the
//! two components, and the dipoles carry the spin-orbit velocity ([`super::momentum`]). There is
//! no triplet apart: `spin='singlet'` is the whole operator, and on a Kramers-unpolarized crystal
//! without the term its roots are the collinear singlets once and the triplets three times.
//!
//! **The `q = 0` head.** The `G = G' = 0` element of `W(0)` is the mean of
//! `4 pi / (q . eps_M . q)` over the mesh's mini-zone ([`head_average`]), with `eps_M` the static
//! macroscopic tensor of the same states with local fields (the dielectric function of [`super::dielectric`], every band, the screening
//! cutoff); the wings of `W(0)` are dropped and its body is the inverse of the body alone. At
//! the other mesh vectors (and on every diagonal `G`) `W_GG(p) = eps^-1_GG(p) <4 pi / |q + G|^2>`,
//! the mean over the mini-zone cell around `p + G` ([`interaction::cell_average`]): the mesh sum
//! integrates the Coulomb singularity cell by cell. Under the slab truncation the head is the
//! in-plane mini-zone mean of the slab kernel screened by the sheet's linear `eps_2D(q)`
//! ([`interaction::slab_head_average`]); under the spherical truncation, whose kernel is finite
//! at `q = 0`, it is the Dyson solve's own.
//!
//! **The spectrum.** With `h^a_t = P^a_vc / (e_c - e_v)` the k . p dipoles of the dielectric function and
//! `o^a_l = sum_t h^a_t A^l_t` for each exciton `(E_l, A^l)`,
//!
//! ```text
//! eps^{ab}(z) = delta_ab - 4 pi s sum_l [ o^a_l o^b_l^* / (z - E_l) - o^a_l^* o^b_l / (z + E_l) ],
//! ```
//!
//! `s = g / (N_k Omega)`: with `K^d = 0` it is the local-field tensor of the dielectric function in the Tamm-Dancoff
//! approximation, and with `K^x = 0` too its independent-particle tensor.
//!
//! **The coupling form** (`Request::coupling`, `approximation="casida"`): the resonant
//! transitions `(v c)` couple to the antiresonant ones `(c v)` of the same mesh point through
//!
//! ```text
//! B_{vck, v'c'k'} = s sum_G rho_vc(G)^* v(G) rho_c'v'(G)
//!                 - (1 / (N_k Omega)) sum_{G G'} M_{vk, c'k'}(G')^* W_{G'G}(p) M_{ck, v'k'}(G),
//! A'_{tt'}        = D_t delta + s sum_G rho_cv(G)^* v(G) rho_c'v'(G) - conj(K^d_{tt'})
//! ```
//!
//! (the exchange from both orders of the columns of the dielectric function's pair densities, the direct term from the screening code's
//! pair densities across `k' = k + p`). `M = [[A, B], [B^dagger, A']]` is Hermitian and the
//! operator is `diag(1, -1) M`; with `M` positive definite (`M = L L^dagger`) its eigenvalues are
//! those of the Hermitian `L^dagger diag(1, -1) L`, `n` positive and `n` negative, with
//! eigenvectors `Z = diag(1, -1) L u / sqrt|E|` (`Z^dagger diag(1, -1) Z = sign E`). Every
//! eigenpair enters the tensor, `chi^{ab}(z) = s sum_l sign(E_l) o^a_l o^b_l^* / (z - E_l)` with
//! `o_l = sum_t (h_t Z_tl + h~_t Z_{n+t,l})` and `h~` the head rows of `rho_cv`. Dense only, up
//! to [`COUPLING_LIMIT`] transitions. With the exchange alone it is the Dyson equation of the dielectric function
//! (checked against [`coupled_tensor`], the Woodbury form of the same equation). Below [`DENSE_LIMIT`]
//! transitions `H` is diagonalized whole; above it the lowest excitons come from Davidson on the
//! real form `[[Re H, -Im H], [Im H, Re H]]` (each root twice, then a complex Rayleigh-Ritz step),
//! and the spectrum from the Lanczos recursion of [`mandacaru_math::lanczos`] from each dipole
//! vector (Haydock), the off-diagonal elements by polarization (the tensor of a crystal with time
//! reversal is symmetric).
//!
//! **Spin-polarized crystals**: the transitions are the spin-conserving ones of both channels
//! (`g = 1`), ordered mesh point, channel, valence, conduction. The exchange `K^x` couples every
//! pair of them (the Hartree kernel of the charge), the direct term keeps the channel, and `W`
//! screens with the transitions of both. There is no triplet apart (`spin='singlet'` is the whole
//! operator); on an unpolarized crystal solved spin-polarized its roots are the singlets and the
//! triplets, each once. Each channel takes its own default window (every band).
//!
//! Refused here besides the refusals of the dielectric function: `spin='triplet'` on a spinor or spin-polarized crystal, a
//! window wider than the memory budget for the explicit `H`.
use super::{
    super::{
        bloch_mesh::{MeshIndex, Sampler},
        invalid,
        real::PeriodicReal,
        response::setup::Setup,
        screening::{
            bloch::Bloch,
            interaction::{self, Block},
            medium::{Medium, Paw},
            transitions::{components_of, Augmentation, Engine, Remainders, Scratch},
        },
        spectrum::Smearing,
        wannier::sampling::Frame,
    },
    dielectric::{
        columns, largest_window, read_block, rounded, Dielectric, Kernel, Pairs, Request as Optical,
    },
};
use mandacaru_math::{
    archive::Scalar, davidson, davidson::Symmetric, gemm::complex_product, lanczos, linalg::eigen,
    product, raised_tolerance, Error, Real, Result, C64,
};
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex;
use std::f64::consts::PI;

/// `|z|` in the scalar of the operator (`hypot`).
fn modulus<R: Real>(z: Complex<R>) -> R {
    z.re.hyp(z.im)
}

/// The larger of two values of the scalar.
fn larger<R: Real>(a: R, b: R) -> R {
    if b > a {
        b
    } else {
        a
    }
}

/// `x / largest`, with a zero `largest` (a zero matrix) read as one.
fn relative<R: Real>(x: R, largest: R) -> R {
    x / if largest > R::ZERO { largest } else { R::ONE }
}

/// Why the operator is built on the whole mesh (never reduced to the stars of the space group).
/// The direct term couples every pair of mesh points through the pair densities of their own
/// states, so a row of an image point is a row of its representative only with the matrices that
/// rotate the degenerate bands of `k` into those of `R k` (and the phases of the moved states);
/// the only code that builds them is the exact exchange of a hybrid (`star.rs`), which is frozen,
/// and each point here is diagonalized in a gauge of its own.
pub const WHOLE_MESH: &str = "the Bethe-Salpeter direct term couples every pair of mesh points \
     through their own states, whose rotation between the points of a star is not built";
/// [`WHOLE_MESH`] for an operator without the direct term (`Hartree`, `Independent`): its
/// transitions span every mesh point, each in the gauge of its own diagonalization.
const WHOLE_MESH_EXCHANGE: &str =
    "the operator spans the transitions of every mesh point, each in \
     the gauge of its own diagonalization";

/// Why the operator of `kernel` is built on the whole mesh.
pub fn whole_mesh_reason(kernel: Kernel) -> &'static str {
    if kernel == Kernel::Bse {
        WHOLE_MESH
    } else {
        WHOLE_MESH_EXCHANGE
    }
}
/// The largest number of transitions whose `H` is diagonalized whole.
pub const DENSE_LIMIT: usize = 3000;
/// The largest number of transitions of the coupling form (dense, `2n x 2n`).
pub const COUPLING_LIMIT: usize = 1500;
/// Lanczos vectors of one Haydock spectrum when none are given.
pub const KRYLOV: usize = 300;
/// Gauss-Legendre points per direction of each triangle of the slab head's polar map.
const SLAB_HEAD_ORDER: usize = 24;
/// Gauss-Legendre points per direction of each cell of the head average.
const HEAD_ORDER: usize = 8;

/// The spin of a closed shell's excitons.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Spin {
    /// Exchange and direct terms.
    Singlet,
    /// The direct term alone.
    Triplet,
}

impl Spin {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "singlet" => Ok(Self::Singlet),
            "triplet" => Ok(Self::Triplet),
            other => Err(invalid(format!(
                "unknown spin {other:?}; expected 'singlet' or 'triplet'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Singlet => "singlet",
            Self::Triplet => "triplet",
        }
    }
}

/// What the Bethe-Salpeter operator is built from, in atomic units.
#[derive(Clone, Debug)]
pub struct Request {
    /// `Bse` (exchange and direct), `Hartree` (exchange only: the local fields of the dielectric function in the
    /// Tamm-Dancoff approximation) or `Independent` (neither).
    pub kernel: Kernel,
    pub spin: Spin,
    /// `(valence, conduction)` bands next to the gap; `None`: every band.
    pub window: Option<(usize, usize)>,
    /// Added to every transition energy (Hartree).
    pub scissor: f64,
    /// The largest `|q + G|` of the exchange and the screened interaction (Bohr^-1).
    pub cutoff: f64,
    /// `false`: the Tamm-Dancoff operator; `true`: the coupling form (module documentation).
    pub coupling: bool,
    /// Optional $G_0W_0$ quasiparticle eigenvalues `[s * nk + k][band]` (Hartree).
    pub qp_energies: Option<Vec<Vec<f64>>>,
    /// Coulomb kernel truncation geometry for the screened interaction `W`.
    pub truncation: interaction::CoulombTruncation,
    /// Use crystal point-group and time-reversal symmetry for `W(q)` and tensor symmetrization.
    pub symmetry: bool,
    /// Optional override for implicit-solvent optical response (`gs_only`, `equilibrium`, `nonequilibrium`).
    pub solvent_optical_mode: Option<crate::solvation::SolventOpticalMode>,
}

impl Request {
    pub fn new(kernel: Kernel, spin: Spin) -> Self {
        Self {
            kernel,
            spin,
            window: None,
            scissor: 0.,
            cutoff: super::dielectric::LOCAL_FIELD_CUTOFF,
            coupling: false,
            qp_energies: None,
            truncation: interaction::CoulombTruncation::None,
            symmetry: true,
            solvent_optical_mode: None,
        }
    }
}

/// One transition of the operator: mesh point, valence and conduction band (indices into the
/// crystal's bands).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    pub k: usize,
    /// The spin channel (0 unless the crystal is spin-polarized).
    pub channel: usize,
    pub valence: usize,
    pub conduction: usize,
}

/// The Bethe-Salpeter operator of a crystal (module documentation).
pub struct Operator<R: Real = f64> {
    /// `H` (Hartree), Hermitized.
    pub hamiltonian: DMatrix<Complex<R>>,
    /// `D_t` (Hartree, scissor included).
    pub energies: Vec<R>,
    pub transitions: Vec<Transition>,
    /// `h^a_t = P^a_vc / (e_c - e_v)` (Bohr).
    pub dipoles: Vec<[Complex<R>; 3]>,
    /// `s = g / (N_k Omega)`.
    pub scale: R,
    pub kernel: Kernel,
    pub spin: Spin,
    /// The `G = G' = 0` element of `W(0)` (Hartree Bohr^3); zero without the direct term.
    pub head: f64,
    /// `eps_M(0)` that screens the head; zero without the direct term.
    pub static_tensor: [[f64; 3]; 3],
    /// `max |H - H^dagger| / max |H|` before the Hermitization.
    pub hermiticity: f64,
    /// The exchange vectors (`G != 0`).
    pub vectors: usize,
    pub cutoff: f64,
    pub scissor: f64,
    pub mesh: [usize; 3],
    pub window: (usize, usize),
    /// The smallest `D_t`: the onset of the interband continuum on this mesh.
    pub onset: f64,
    pub electrons: f64,
    pub volume: f64,
    /// The largest anti-Hermitian residual of `P` over the mesh.
    pub residual: f64,
    /// The blocks of the coupling form, when requested.
    pub coupling: Option<Coupling<R>>,
    /// Whether crystal symmetry was used for `W(q)` and tensor symmetrization.
    pub symmetry: bool,
    /// Number of irreducible `q`-points evaluated for `W(q)`.
    pub ibz_qpoints: usize,
    /// Wall time (seconds) spent constructing the BSE operator.
    pub wall_time_s: f64,
    point_group: Vec<Matrix3<f64>>,
    /// The context the operator was built in: its solvers run on that context's workers.
    context: mandacaru_math::Context,
    _memory: mandacaru_math::Reservation,
}

/// The blocks of the coupling form beside `hamiltonian` (`A`; module documentation).
pub struct Coupling<R: Real = f64> {
    /// `B`, resonant rows by antiresonant columns.
    pub resonant: DMatrix<Complex<R>>,
    /// `A'`, Hermitized.
    pub antiresonant: DMatrix<Complex<R>>,
    /// `h~^a_t`, the head rows of `rho_cv` (Bohr).
    pub dipoles: Vec<[Complex<R>; 3]>,
    /// `max |B - B^T| / max |B|` (zero by time reversal and the symmetry of `W`).
    pub symmetry: f64,
}

/// Every eigenpair of the coupling form: `E` ascending (`n` negative, then `n` positive) and the
/// columns `Z` (`2n x 2n`, `Z^dagger diag(1, -1) Z = sign E`).
#[derive(Clone, Debug)]
pub struct Branches<R: Real = f64> {
    pub energies: Vec<R>,
    pub vectors: DMatrix<Complex<R>>,
}

/// The lowest excitons of an [`Operator`].
#[derive(Clone, Debug)]
pub struct Excitons<R: Real = f64> {
    /// `E_l` (Hartree), ascending.
    pub energies: Vec<R>,
    /// `A^l` as columns, each normalized.
    pub vectors: DMatrix<Complex<R>>,
    /// The residual norm of each root (zero for a dense solve).
    pub residuals: Vec<R>,
    pub converged: bool,
    /// `"dense"`, `"davidson"` or `"coupling"`.
    pub solver: &'static str,
    /// The antiresonant amplitudes `Y` of the coupling form (columns beside `vectors`, the `X`,
    /// with `X^dagger X - Y^dagger Y = 1`); `None` in the Tamm-Dancoff approximation.
    pub antiresonant: Option<DMatrix<Complex<R>>>,
    /// Every eigenpair of the coupling form, which its tensor sums.
    pub branches: Option<Branches<R>>,
}

/// Summary observables extracted from a converged [`Excitons`] solution.
pub struct ExcitonSummary {
    pub binding: Vec<f64>,
    pub areas: Vec<f64>,
    pub participation: Vec<f64>,
    pub kpoint_weights: Vec<f64>,
    pub dominant: Vec<(usize, usize, usize, f64)>,
    pub dominant_channels: Vec<usize>,
}

fn check<R: PeriodicReal>(sampler: &Sampler<'_, R>, request: &Request) -> Result<()>
where
    Complex<R>: Scalar,
{
    // A hybrid with a DFT+U table is refused by name: the exciton kernel has the constant +U
    // term and no exchange term of the hybrid, and no gate covers the pair
    // ([`Use::Excitation`](mandacaru_models::hubbard_request::Use::Excitation)).
    if sampler.crystal.hubbard.is_some() {
        mandacaru_models::hubbard_request::check_scope(
            &sampler.crystal.functional,
            sampler.crystal.precision.name(),
            mandacaru_models::hubbard_request::Use::Excitation,
        )?;
    }
    if sampler.channels() == 2 && request.spin == Spin::Triplet {
        return Err(invalid(
            "a spin-polarized crystal's excitons are the spin-conserving ones of both channels, \
             coupled by the exchange: none is a triplet apart, and its operator is spin='singlet'",
        ));
    }
    if sampler.crystal.spinor && request.spin == Spin::Triplet {
        return Err(invalid(
            "a spinor crystal's excitons mix the spins, so none is a triplet apart: its operator \
             (exchange and direct terms on every spinor transition) is spin='singlet'",
        ));
    }
    if request.kernel == Kernel::LongRange {
        return Err(invalid(
            "the long-range kernel is a model of the dielectric function, not an exciton kernel: \
             crystal excitons take kernel='bse', 'hartree' or 'independent'",
        ));
    }
    if !request.scissor.is_finite() {
        return Err(invalid("the scissor must be finite"));
    }
    if !(request.cutoff.is_finite() && request.cutoff > 0.) {
        return Err(invalid("the cutoff must be finite and positive"));
    }
    Ok(())
}

/// The Fermi level and width that make the static weights of an insulator's frames integral:
/// the middle of the gap over every channel (`frames[s]`, `occupied[s]` bands) and a 80th of it.
fn midgap<R: PeriodicReal>(frames: &[Vec<Frame<R>>], occupied: &[usize]) -> Result<(f64, f64)> {
    let edge = |s: usize, f: &Frame<R>, above: bool| {
        f.energies.as_slice()[occupied[s] - usize::from(!above)].report()
    };
    let top = (0..frames.len())
        .flat_map(|s| frames[s].iter().map(move |f| (s, f)))
        .map(|(s, f)| edge(s, f, false))
        .fold(f64::NEG_INFINITY, f64::max);
    let bottom = (0..frames.len())
        .flat_map(|s| frames[s].iter().map(move |f| (s, f)))
        .map(|(s, f)| edge(s, f, true))
        .fold(f64::INFINITY, f64::min);
    if !(bottom > top) {
        return Err(invalid(
            "the Bethe-Salpeter equation needs an insulator: the conduction bands overlap the \
             valence bands on this mesh",
        ));
    }
    Ok((0.5 * (top + bottom), (bottom - top) / 80.))
}

/// The Bethe-Salpeter operator of the insulator `sampler` holds on `mesh` for `request`.
pub fn operator<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<Operator<R>>
where
    Complex<R>: Scalar,
{
    let started = std::time::Instant::now();
    check(sampler, request)?;
    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let bands = crystal.bands();
    let all: Vec<usize> = (0..bands).collect();
    let frames = sampler.frames(mesh, &vec![all; sampler.channels()], |_, _| Ok(()))?;
    let mut optical = Optical::new(vec![0.], 0., request.kernel);
    if request.kernel == Kernel::Bse {
        optical.kernel = Kernel::Hartree;
    }
    optical.window = request.window;
    optical.scissor = request.scissor;
    optical.cutoff = request.cutoff;
    let pairs = columns(sampler, mesh, &optical, Some(&frames))?;
    let (valence, conduction) = pairs.window[0];
    let windows = pairs.window.clone();
    let n = pairs.energies.len();
    let nk = mesh.points();
    let bytes = |n: usize| -> Result<usize> {
        // `H` and two more copies; the dense solve holds about five more (the planes of the
        // tridiagonal reduction and of the eigenvectors, then the products of its check).
        let tda = product(&[n, n, 16, if n <= DENSE_LIMIT { 8 } else { 3 }])?;
        if request.coupling {
            if n <= COUPLING_LIMIT {
                tda.checked_add(product(&[2 * n, 2 * n, 16, 6])?)
                    .ok_or(Error::Overflow)
            } else {
                product(&[n, n, 16, 5])
            }
        } else {
            Ok(tda)
        }
    };
    let memory = ctx.reserve(bytes(n)?).map_err(|_| {
        let per_point: Vec<usize> = pairs.window.iter().map(|w| w.0 * w.1).collect();
        let largest = largest_window(valence, conduction, |v, c| {
            let count = per_point.iter().map(|_| v * c).sum::<usize>() * nk;
            bytes(count)
                .ok()
                .and_then(|b| ctx.reserve(b).ok())
                .is_some()
        });
        Error::Unsupported(format!(
            "the Bethe-Salpeter operator of {n} transitions ({valence} valence x {conduction} \
             conduction bands x {nk} k-points) does not fit the memory budget: {}",
            match largest {
                Some((v, c)) => format!("the largest window that fits is bands=({v}, {c})"),
                None => "not even bands=(1, 1) fits".into(),
            }
        ))
    })?;
    // Each channel's occupied bands: its window ends at the last of them. The transitions are in
    // the order of the columns: mesh point, channel, valence, conduction.
    let occupied = occupied_bands(sampler)?;
    let per_point: usize = windows.iter().map(|(v, c)| v * c).sum();
    let offset = |k: usize, s: usize| -> usize {
        k * per_point + windows[..s].iter().map(|(v, c)| v * c).sum::<usize>()
    };
    let mut transitions: Vec<Transition> = Vec::with_capacity(n);
    for k in 0..nk {
        for (s, &(nv, nc)) in windows.iter().enumerate() {
            for v in 0..nv {
                for c in 0..nc {
                    transitions.push(Transition {
                        k,
                        channel: s,
                        valence: occupied[s] - nv + v,
                        conduction: occupied[s] + c,
                    });
                }
            }
        }
    }
    let dipoles: Vec<[Complex<R>; 3]> = (0..n)
        .map(|t| {
            let column = pairs.column(t, false);
            [column[0], column[1], column[2]]
        })
        .collect();
    let energies: Vec<R> = match &request.qp_energies {
        Some(qp) => transitions
            .iter()
            .map(|t| {
                let row = qp
                    .get(t.channel * nk + t.k)
                    .ok_or_else(|| invalid("BSE qp_energies k/spin length mismatch"))?;
                let ec = row
                    .get(t.conduction)
                    .ok_or_else(|| invalid("BSE qp_energies band count too small"))?;
                let ev = row
                    .get(t.valence)
                    .ok_or_else(|| invalid("BSE qp_energies band count too small"))?;
                Ok(R::constant(*ec - *ev + request.scissor))
            })
            .collect::<Result<Vec<R>>>()?,
        None => pairs.energies.clone(),
    };
    let onset = energies
        .iter()
        .map(|e| e.report())
        .fold(f64::INFINITY, f64::min);
    let mut hamiltonian = DMatrix::<Complex<R>>::from_diagonal(&nalgebra::DVector::from_iterator(
        n,
        energies.iter().map(|e| Complex::new(*e, R::ZERO)),
    ));
    let exchanged = request.kernel != Kernel::Independent && request.spin == Spin::Singlet;
    // The coupling blocks before the direct term: `B` and `A'` of the exchange and +U.
    let mut coupled = if request.coupling {
        let zero = || DMatrix::<Complex<R>>::zeros(n, n);
        let (mut resonant, mut antiresonant) = if exchanged {
            (
                exchange(&pairs, false, true)?,
                exchange(&pairs, true, true)? - exchange(&pairs, false, false)?.map(|v| v.conj()),
            )
        } else {
            (zero(), zero())
        };
        if request.kernel != Kernel::Independent {
            if let Some(hu_rb) = hubbard_block(&pairs, false, true, request.spin)? {
                resonant += hu_rb;
            }
            if let (Some(hu_bb), Some(hu_ff)) = (
                hubbard_block(&pairs, true, true, request.spin)?,
                hubbard_block(&pairs, false, false, request.spin)?,
            ) {
                antiresonant += hu_bb - hu_ff.map(|v| v.conj());
            }
        }
        Some((resonant, antiresonant))
    } else {
        None
    };
    if exchanged {
        hamiltonian += exchange(&pairs, false, false)?;
    }
    if request.kernel == Kernel::Adiabatic {
        if let Some(fxc_mat) = adiabatic_xc(&pairs, false, false)? {
            hamiltonian += fxc_mat;
        }
        if let Some((resonant, antiresonant)) = coupled.as_mut() {
            if let Some(fxc_rb) = adiabatic_xc(&pairs, false, true)? {
                *resonant += fxc_rb;
            }
            if let (Some(fxc_bb), Some(fxc_ff)) = (
                adiabatic_xc(&pairs, true, true)?,
                adiabatic_xc(&pairs, false, false)?,
            ) {
                *antiresonant += fxc_bb - fxc_ff.map(|v| v.conj());
            }
        }
    }
    if request.kernel != Kernel::Independent {
        if let Some(hu) = hubbard_block(&pairs, false, false, request.spin)? {
            hamiltonian += hu;
        }
    }
    let mut head = 0.;
    let mut static_tensor = [[0.; 3]; 3];
    let mut ibz_qpoints = nk;
    let hybrid_sx = if request.kernel == Kernel::Adiabatic {
        crystal.screened_exchange()?
    } else {
        None
    };
    if request.kernel == Kernel::Bse || hybrid_sx.is_some() {
        let setup = Setup::new(crystal)?;
        let remainders = Remainders::new(ctx, &setup)?;
        let blocks;
        if request.kernel == Kernel::Bse {
            (blocks, head, static_tensor, ibz_qpoints) = screening(
                sampler,
                mesh,
                &frames,
                &occupied,
                &setup,
                &remainders,
                request.cutoff,
                request.truncation,
                request.symmetry,
                request.solvent_optical_mode,
            )?;
        } else {
            let (omega, fraction) = hybrid_sx.unwrap_or((0.0, 0.0));
            blocks = hybrid_exchange_blocks(
                sampler,
                mesh,
                request.cutoff,
                request.truncation,
                omega,
                fraction,
            )?;
        }
        let scale = R::constant(1. / (nk as f64 * pairs.volume));
        // The direct term keeps the spin: one block of each channel's transitions per pair.
        for (s, &(nv, nc)) in windows.iter().enumerate() {
            let window = Window {
                lowest: occupied[s] - nv,
                valence: nv,
                occupied: occupied[s],
                conduction: nc,
            };
            let direct = direct(
                sampler,
                &frames[s],
                mesh,
                &blocks,
                &window,
                &paw_parts(&setup, &remainders),
                request.coupling,
            )?;
            for (k, row_block) in direct.into_iter().enumerate() {
                for (kp, block, across) in row_block {
                    let (r0, c0) = (offset(k, s), offset(kp, s));
                    for i in 0..nv * nc {
                        for j in 0..nv * nc {
                            hamiltonian[(r0 + i, c0 + j)] -= block[(i, j)] * scale;
                        }
                    }
                    if let (Some((resonant, _)), Some(across)) = (coupled.as_mut(), across) {
                        for i in 0..nv * nc {
                            for j in 0..nv * nc {
                                resonant[(r0 + i, c0 + j)] -= across[(i, j)] * scale;
                            }
                        }
                    }
                }
            }
        }
    }
    let largest = hamiltonian
        .iter()
        .map(|v| modulus(*v))
        .fold(R::ZERO, larger);
    let hermiticity = relative(
        (&hamiltonian - hamiltonian.adjoint())
            .iter()
            .map(|v| modulus(*v))
            .fold(R::ZERO, larger),
        largest,
    )
    .report();
    // `A' = conj(A) + K^x_cv - conj(K^x_vc)`: the direct term's `conj(K^d)` with the exchange of
    // the antiresonant order (the unhermitized `A`, so `A'` reads the same direct blocks).
    let coupling = coupled
        .map(|(resonant, correction)| -> Result<Coupling<R>> {
            let antiresonant = hamiltonian.map(|v| v.conj()) + correction;
            let largest = resonant.iter().map(|v| modulus(*v)).fold(R::ZERO, larger);
            let symmetry = relative(
                (&resonant - resonant.transpose())
                    .iter()
                    .map(|v| modulus(*v))
                    .fold(R::ZERO, larger),
                largest,
            )
            .report();
            Ok(Coupling {
                antiresonant: (&antiresonant + antiresonant.adjoint())
                    * Complex::new(R::constant(0.5), R::ZERO),
                resonant,
                dipoles: (0..n)
                    .map(|t| {
                        let column = pairs.column(t, true);
                        [column[0], column[1], column[2]]
                    })
                    .collect(),
                symmetry,
            })
        })
        .transpose()?;
    let hamiltonian =
        (&hamiltonian + hamiltonian.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
    let finite = |m: &DMatrix<Complex<R>>| {
        m.iter()
            .all(|v| v.re.is_finite_value() && v.im.is_finite_value())
    };
    if !finite(&hamiltonian)
        || coupling
            .as_ref()
            .is_some_and(|c| !(finite(&c.resonant) && finite(&c.antiresonant)))
    {
        return Err(invalid("the Bethe-Salpeter operator is not finite"));
    }
    let point_group = if request.symmetry {
        crate::gw::cartesian_point_group(sampler)
    } else {
        vec![Matrix3::identity()]
    };
    Ok(Operator {
        hamiltonian,
        energies,
        transitions,
        dipoles,
        scale: pairs.scale(),
        kernel: request.kernel,
        spin: request.spin,
        head,
        static_tensor,
        hermiticity,
        vectors: pairs.vectors.len(),
        cutoff: request.cutoff,
        scissor: request.scissor,
        mesh: pairs.mesh,
        window: (valence, conduction),
        onset,
        electrons: pairs.electrons,
        volume: pairs.volume,
        residual: pairs.residual.report(),
        coupling,
        symmetry: request.symmetry,
        ibz_qpoints,
        wall_time_s: started.elapsed().as_secs_f64(),
        point_group,
        context: ctx.clone(),
        _memory: memory,
    })
}

/// The statically screened interaction of the direct term (module documentation): `W(p)` of
/// every mesh vector, the `q = 0` head (returned beside it) in place, and the static
/// macroscopic tensor with local fields of every band that screens the head.
#[allow(clippy::too_many_arguments)]
fn screening<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    frames: &[Vec<Frame<R>>],
    occupied: &[usize],
    setup: &Setup,
    remainders: &Remainders<R>,
    cutoff: f64,
    truncation: interaction::CoulombTruncation,
    symmetry: bool,
    solvent_optical_mode: Option<crate::solvation::SolventOpticalMode>,
) -> Result<(Vec<Block<R>>, f64, [[f64; 3]; 3], usize)>
where
    Complex<R>: Scalar,
{
    let crystal = sampler.crystal;
    let (lattice_r, reciprocal_r) = (sampler.lattice_in(), sampler.reciprocal_in());
    let ctx = &crystal.context;
    // eps_M(0) of every band with local fields: the screening of the head.
    let mut optical = Optical::new(vec![0.], 0., Kernel::Hartree);
    optical.cutoff = cutoff;
    optical.reduce = symmetry;
    let macroscopic = columns(sampler, mesh, &optical, Some(frames))?;
    let static_tensor = macroscopic
        .tensor(Complex::new(R::ZERO, R::ZERO))?
        .map(|row| row.map(|v| v.re.report()));
    let eps = Matrix3::from_fn(|a, b| static_tensor[a][b]);
    // The q = 0 head: the mini-zone mean of the screened kernel (3D or slab); the spherical
    // truncation's kernel is finite at q = 0 and keeps the Dyson solve's own head.
    let head = crate::gw::q0_head(sampler, mesh, truncation, &eps)?.map(|h| h.0);
    let (fermi, width) = midgap(frames, occupied)?;
    let medium = Medium {
        ctx,
        grid: &crystal.grid,
        volume: macroscopic.volume,
        fermi,
        width,
        degeneracy: sampler.degeneracy(),
        smearing: Smearing::FermiDirac,
        constrained: false,
        paw: Some(Paw {
            crystal,
            setup,
            remainders,
        }),
        workers: None,
    };
    let points = crystal.grid.index.points();
    let states: Vec<Vec<Bloch<'_, R>>> = frames
        .iter()
        .map(|channel| {
            channel
                .iter()
                .map(|frame| Bloch {
                    fractional: frame.fractional,
                    energies: frame.energies.as_slice(),
                    target: vec![R::ZERO; frame.energies.as_slice().len()],
                    samples: &frame.samples,
                    projections: Some(&frame.projections),
                    points,
                    components: frame.components,
                })
                .collect()
        })
        .collect();
    let nk = mesh.points();
    let (_, _, q_reps, q_maps) = crate::gw::detect_q_and_k_symmetry(sampler, mesh, symmetry);
    let ibz_qpoints = q_reps.len();
    let mut blocks = if symmetry && ibz_qpoints < nk {
        let mut w0_ibz = Vec::with_capacity(ibz_qpoints);
        for &t in &q_reps {
            let steps = interaction::folded(mesh, t);
            let q = interaction::vector(&reciprocal_r, mesh, steps);
            let g = crate::screening::medium::within(&lattice_r, q, R::constant(cutoff));
            let mut pairs: Vec<(&Bloch<'_, R>, &Bloch<'_, R>)> =
                Vec::with_capacity(states.len() * nk);
            for channel in &states {
                for k in 0..nk {
                    pairs.push((&channel[k], &channel[mesh.shift(k, steps)]));
                }
            }
            let held = medium.polarizability_held_at(q, g.clone(), &pairs, nk, 0.0)?;
            let root: Vec<R> = held
                .vectors
                .iter()
                .map(|&v| interaction::coulomb_root(v, truncation))
                .collect();
            let solved = crate::screening::dyson_with_kernel(ctx, &held.chi, &held.vectors, &root)?;
            let inverse = solved.inverse_dielectric;
            let screened =
                DMatrix::from_fn(g.len(), g.len(), |i, j| inverse[(i, j)] * root[i] * root[j]);
            w0_ibz.push(Block {
                steps,
                q,
                g: held.g,
                vectors: held.vectors,
                screened,
            });
        }
        let mut full = crate::gw::unfold_w_blocks(
            &w0_ibz,
            &q_maps,
            mesh,
            &sampler.lattice,
            &sampler.reciprocal,
            cutoff,
            truncation,
        )?;
        if truncation == interaction::CoulombTruncation::None {
            for b in &mut full {
                for (i, v) in b.g.iter().enumerate() {
                    let centre: [i32; 3] =
                        std::array::from_fn(|a| b.steps[a] + mesh.size[a] as i32 * v[a] as i32);
                    if centre == [0; 3] {
                        continue;
                    }
                    let avg = interaction::cell_average(
                        &reciprocal_r,
                        mesh,
                        centre,
                        &Matrix3::identity(),
                        HEAD_ORDER,
                    )?;
                    let v_pt = interaction::coulomb_kernel(b.vectors[i], truncation);
                    if v_pt > R::constant(1e-14) {
                        b.screened[(i, i)] *= avg / v_pt;
                    }
                }
            }
        }
        full
    } else {
        interaction::screened_with(
            &medium,
            &states,
            mesh,
            &sampler.lattice,
            &sampler.reciprocal,
            cutoff,
            0.0,
            truncation,
        )?
    };
    if solvent_optical_mode.is_some() && sampler.crystal.solvent.is_none() {
        return Err(invalid(
            "solvent_optical_mode requires an active solvent=... calculation",
        ));
    }
    if let Some(model) = &sampler.crystal.solvent {
        let mode = solvent_optical_mode.unwrap_or(model.optical_mode);
        if mode != crate::solvation::SolventOpticalMode::GsOnly {
            let inv_eps = 1.0 / model.optical_epsilon(mode).max(1.0);
            for b in &mut blocks {
                b.screened *= Complex::new(R::constant(inv_eps), R::ZERO);
            }
        }
    }
    let origin = blocks[0]
        .g
        .iter()
        .position(|g| *g == [0, 0, 0])
        .ok_or_else(|| invalid("the screened vectors of q = 0 lack G = 0"))?;
    if let Some(head) = head {
        blocks[0].screened[(origin, origin)] = Complex::new(head, R::ZERO);
    }
    let head = blocks[0].screened[(origin, origin)].re.report();
    Ok((blocks, head, static_tensor, ibz_qpoints))
}

/// Each channel's occupied bands.
fn occupied_bands<R: PeriodicReal>(sampler: &Sampler<'_, R>) -> Result<Vec<usize>>
where
    Complex<R>: Scalar,
{
    Ok(sampler
        .manifold(
            super::super::berry::Bands::Occupied,
            super::super::berry::Metal::Undefined,
        )?
        .ranges
        .iter()
        .map(|r| r.1)
        .collect())
}

/// The pieces of the direct term, for an oracle that reads none of the operator's bookkeeping:
/// `W(p)` of every mesh vector (the `q = 0` head in place) and the pair densities of every pair
/// of bands across `k' = k + p`.
pub struct DirectParts<R: PeriodicReal = f64> {
    /// The screened interaction, one block per mesh vector `p` (`Block::steps`).
    pub blocks: Vec<Block<R>>,
    /// `densities[s][t]`, channel `s` and block `t`: for each mesh point `k`, `(k, k', M)` with
    /// `M` the vectors of the block by `a * bands + b`, `M_{ak, bk'}(p + G)` with the complete
    /// augmentation (a spinor's summed over its components).
    pub densities: Vec<Vec<Vec<(usize, usize, DMatrix<Complex<R>>)>>>,
    /// The bands of every frame (every band of the crystal).
    pub bands: usize,
    /// Each channel's occupied bands.
    pub occupied: Vec<usize>,
}

/// The [`DirectParts`] of the insulator `sampler` on `mesh` with the screening `cutoff`, the
/// `W` and pair densities [`operator`] builds its direct term from. Every band pair of every
/// mesh pair is kept: a check for small cells, not a route to results.
pub fn direct_parts<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    cutoff: f64,
) -> Result<DirectParts<R>>
where
    Complex<R>: Scalar,
{
    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let bands = crystal.bands();
    let all: Vec<usize> = (0..bands).collect();
    let frames = sampler.frames(mesh, &vec![all; sampler.channels()], |_, _| Ok(()))?;
    let occupied = occupied_bands(sampler)?;
    let setup = Setup::new(crystal)?;
    let remainders = Remainders::new(ctx, &setup)?;
    let (blocks, _, _, _) = screening(
        sampler,
        mesh,
        &frames,
        &occupied,
        &setup,
        &remainders,
        cutoff,
        interaction::CoulombTruncation::None,
        true,
        None,
    )?;
    let mut densities = Vec::with_capacity(frames.len());
    for channel in &frames {
        let mut per_block = Vec::with_capacity(blocks.len());
        for block in &blocks {
            let engine = Engine::<R>::new(ctx, &crystal.grid, block.q, &block.g)?;
            let augmentation = Augmentation::new(crystal, &setup, &remainders, &engine.vectors)?;
            let mut scratch = engine.scratch(ctx)?;
            let mut row = vec![Complex::<R>::default(); block.g.len()];
            let mut per_k = Vec::with_capacity(mesh.points());
            for k in 0..mesh.points() {
                let kp = mesh.shift(k, block.steps);
                let (left, right) = (&channel[k], &channel[kp]);
                let (l, r) = (values(left)?, values(right)?);
                let mut m = DMatrix::<Complex<R>>::zeros(block.g.len(), bands * bands);
                for a in 0..bands {
                    for b in 0..bands {
                        let (left, right) = ((left, &l[..]), (right, &r[..]));
                        pair_density(
                            &engine,
                            &augmentation,
                            &mut scratch,
                            (left, right),
                            (a, b),
                            &mut row,
                        )?;
                        m.column_mut(a * bands + b).copy_from_slice(&row);
                    }
                }
                per_k.push((k, kp, m));
            }
            per_block.push(per_k);
        }
        densities.push(per_block);
    }
    Ok(DirectParts {
        blocks,
        densities,
        bands,
        occupied,
    })
}

/// `K^x` between the orders `backward` of the rows and of the columns of every transition of
/// `pairs`: `s (V R_rows)^dagger (V R_columns)`, `R` the local-field rows of each `rho_vc`
/// (`false`) or `rho_cv` (`true`) column, `V` the square root of `v(G)`.
fn adiabatic_xc<R: PeriodicReal>(
    pairs: &Pairs<R>,
    rows: bool,
    columns: bool,
) -> Result<Option<DMatrix<Complex<R>>>>
where
    Complex<R>: Scalar,
{
    use super::dielectric::AdiabaticKernel;
    let Some(fxc) = pairs.fxc() else {
        return Ok(None);
    };
    let nb = pairs.coulomb().len();
    let n = pairs.energies.len();
    if nb == 0 || n == 0 {
        return Ok(None);
    }
    let scale = Complex::new(pairs.scale(), R::ZERO);
    match fxc {
        AdiabaticKernel::Charge(mat) => {
            let left = DMatrix::from_fn(nb, n, |g, i| pairs.column(i, rows)[3 + g]);
            let right = DMatrix::from_fn(nb, n, |g, i| pairs.column(i, columns)[3 + g]);
            let mr = complex_product(mat.as_view(), false, right.as_view())?;
            let prod = complex_product(left.as_view(), true, mr.as_view())?;
            Ok(Some(prod * scale))
        }
        AdiabaticKernel::Spin(ss) => {
            let spins = pairs.spins();
            let mut out = DMatrix::<Complex<R>>::zeros(nb.min(n).max(n), n);
            for sa in 0..2u8 {
                let left = DMatrix::from_fn(nb, n, |g, i| {
                    if spins[i] == sa {
                        pairs.column(i, rows)[3 + g]
                    } else {
                        Complex::<R>::default()
                    }
                });
                for sb in 0..2u8 {
                    let right = DMatrix::from_fn(nb, n, |g, i| {
                        if spins[i] == sb {
                            pairs.column(i, columns)[3 + g]
                        } else {
                            Complex::<R>::default()
                        }
                    });
                    let mr = complex_product(
                        ss[sa as usize][sb as usize].as_view(),
                        false,
                        right.as_view(),
                    )?;
                    let prod = complex_product(left.as_view(), true, mr.as_view())?;
                    out += prod * scale;
                }
            }
            Ok(Some(out))
        }
    }
}

fn hybrid_exchange_blocks<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    cutoff: f64,
    truncation: interaction::CoulombTruncation,
    omega: f64,
    fraction: f64,
) -> Result<Vec<Block<R>>> {
    let nk = mesh.points();
    let (lattice_r, reciprocal_r) = (sampler.lattice_in(), sampler.reciprocal_in());
    // The bare q = 0 term under the slab truncation: the in-plane mini-zone mean of its kernel.
    let slab_head = match truncation {
        interaction::CoulombTruncation::Slab2D { axis, thickness } => Some(
            interaction::slab_head_average(
                &reciprocal_r,
                mesh,
                axis,
                R::constant(thickness),
                &Matrix3::identity(),
                SLAB_HEAD_ORDER,
            )?
            .1,
        ),
        _ => None,
    };
    let mut blocks = Vec::with_capacity(nk);
    for t in 0..nk {
        let steps = interaction::folded(mesh, t);
        let q = interaction::vector(&reciprocal_r, mesh, steps);
        let g = crate::screening::medium::within(&lattice_r, q, R::constant(cutoff));
        let ng = g.len();
        let mut vectors = Vec::with_capacity(ng);
        let mut screened = DMatrix::<Complex<R>>::zeros(ng, ng);
        for (i, gv) in g.iter().enumerate() {
            let cart: [R; 3] = (reciprocal_r
                * nalgebra::Vector3::new(
                    R::constant(gv[0] as f64),
                    R::constant(gv[1] as f64),
                    R::constant(gv[2] as f64),
                )
                + nalgebra::Vector3::from(q))
            .into();
            vectors.push(cart);
            let q2 = cart[0] * cart[0] + cart[1] * cart[1] + cart[2] * cart[2];
            let (small, scale) = (R::constant(1e-12), R::constant(omega));
            let v_hf: R = if omega > 0.0 {
                if q2 > small {
                    (R::constant(4.0) * R::constant(PI) / q2)
                        * (R::ONE - (-q2 / (R::constant(4.0) * scale * scale)).exp())
                } else {
                    R::constant(PI) / (scale * scale)
                }
            } else if q2 > small {
                interaction::coulomb_kernel(cart, truncation)
            } else if truncation == interaction::CoulombTruncation::None {
                let centre: [i32; 3] =
                    std::array::from_fn(|a| steps[a] + mesh.size[a] as i32 * gv[a] as i32);
                interaction::cell_average(
                    &reciprocal_r,
                    mesh,
                    centre,
                    &Matrix3::identity(),
                    HEAD_ORDER,
                )?
            } else if let Some(head) = slab_head {
                head
            } else {
                interaction::coulomb_kernel(cart, truncation)
            };
            screened[(i, i)] = Complex::new(R::constant(fraction) * v_hf, R::ZERO);
        }
        blocks.push(Block {
            steps,
            q,
            g,
            vectors,
            screened,
        });
    }
    Ok(blocks)
}

fn exchange<R: PeriodicReal>(
    pairs: &Pairs<R>,
    rows: bool,
    columns: bool,
) -> Result<DMatrix<Complex<R>>>
where
    Complex<R>: Scalar,
{
    let coulomb = pairs.coulomb();
    let nb = coulomb.len();
    let n = pairs.energies.len();
    let weighted = |backward: bool| {
        DMatrix::from_fn(nb, n, |g, i| pairs.column(i, backward)[3 + g] * coulomb[g])
    };
    let (left, right) = (weighted(rows), weighted(columns));
    let product = complex_product(left.as_view(), true, right.as_view())?;
    Ok(product * Complex::new(pairs.scale(), R::ZERO))
}

fn hubbard_block<R: PeriodicReal>(
    pairs: &Pairs<R>,
    rows: bool,
    columns: bool,
    spin: Spin,
) -> Result<Option<DMatrix<Complex<R>>>>
where
    Complex<R>: Scalar,
{
    let Some(hk) = pairs.hubbard() else {
        return Ok(None);
    };
    let kernel_mat = rounded::<R>(match spin {
        Spin::Triplet => hk.triplet.as_ref().ok_or_else(|| {
            invalid("Hubbard triplet optical kernel requires a restricted reference")
        })?,
        Spin::Singlet => &hk.singlet,
    });
    let nb = pairs.coulomb().len();
    let mu = hk.size;
    let n = pairs.energies.len();
    let extract =
        |backward: bool| DMatrix::from_fn(mu, n, |u, i| pairs.column(i, backward)[3 + nb + u]);
    let (left, right) = (extract(rows), extract(columns));
    let mid = complex_product(kernel_mat.as_view(), false, right.as_view())?;
    let prod = complex_product(left.as_view(), true, mid.as_view())?;
    let scale = pairs.scale() * R::constant(pairs.volume) / pairs.degeneracy();
    Ok(Some(prod * Complex::new(scale, R::ZERO)))
}

/// The band window of the direct term (indices into a frame's bands).
struct Window {
    lowest: usize,
    valence: usize,
    occupied: usize,
    conduction: usize,
}

/// What the augmentation of the direct term's pair densities reads.
struct PawParts<'a, R: Real = f64> {
    setup: &'a Setup,
    remainders: &'a Remainders<R>,
}

fn paw_parts<'a, R: Real>(setup: &'a Setup, remainders: &'a Remainders<R>) -> PawParts<'a, R> {
    PawParts { setup, remainders }
}

type DirectBlockEntry<R> = (usize, DMatrix<Complex<R>>, Option<DMatrix<Complex<R>>>);
type DirectPairContribution<R> = (
    usize,
    usize,
    DMatrix<Complex<R>>,
    Option<DMatrix<Complex<R>>>,
);

/// The unscaled direct blocks `sum M_v^* W M_c` (rows `(v, c)`, columns `(v', c')`), for every
/// pair `(k, k')` grouped by `k`: one task per mesh vector `p`, every `k` with `k' = k + p`.
/// With `coupling`, beside each its block of `B`: `sum M_{vc'}^* W M_{cv'}` on the same rows and
/// columns.
fn direct<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    frames: &[Frame<R>],
    mesh: &MeshIndex,
    blocks: &[Block<R>],
    window: &Window,
    paw: &PawParts<'_, R>,
    coupling: bool,
) -> Result<Vec<Vec<DirectBlockEntry<R>>>>
where
    Complex<R>: Scalar,
{
    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let nk = mesh.points();
    let (nv, nc) = (window.valence, window.conduction);
    let one = |t: usize| -> Result<Vec<DirectPairContribution<R>>> {
        let block = &blocks[t];
        let engine = Engine::<R>::new(ctx, &crystal.grid, block.q, &block.g)?;
        let augmentation = Augmentation::new(crystal, paw.setup, paw.remainders, &engine.vectors)?;
        let mut scratch = engine.scratch(ctx)?;
        let ng = block.g.len();
        let mut out = Vec::with_capacity(nk);
        for k in 0..nk {
            let kp = mesh.shift(k, block.steps);
            let (left, right) = (&frames[k], &frames[kp]);
            let (l, r) = (values(left)?, values(right)?);
            let density =
                |scratch: &mut _, a: usize, b: usize, out: &mut [Complex<R>]| -> Result<()> {
                    pair_density(
                        &engine,
                        &augmentation,
                        scratch,
                        ((left, &l[..]), (right, &r[..])),
                        (a, b),
                        out,
                    )
                };
            // Columns (c c') and (v v'), each the pair density over the vectors.
            let mut conduction = DMatrix::<Complex<R>>::zeros(ng, nc * nc);
            let mut valence = DMatrix::<Complex<R>>::zeros(ng, nv * nv);
            let mut row = vec![Complex::<R>::default(); ng];
            for c in 0..nc {
                for cp in 0..nc {
                    density(
                        &mut scratch,
                        window.occupied + c,
                        window.occupied + cp,
                        &mut row,
                    )?;
                    conduction.column_mut(c * nc + cp).copy_from_slice(&row);
                }
            }
            for v in 0..nv {
                for vp in 0..nv {
                    density(
                        &mut scratch,
                        window.lowest + v,
                        window.lowest + vp,
                        &mut row,
                    )?;
                    valence.column_mut(v * nv + vp).copy_from_slice(&row);
                }
            }
            // Columns (v c') and (c v') of the coupling block: valence at k with conduction at
            // k', and conduction at k with valence at k'.
            let across = if coupling {
                let mut forward = DMatrix::<Complex<R>>::zeros(ng, nv * nc);
                let mut backward = DMatrix::<Complex<R>>::zeros(ng, nc * nv);
                for v in 0..nv {
                    for c in 0..nc {
                        density(
                            &mut scratch,
                            window.lowest + v,
                            window.occupied + c,
                            &mut row,
                        )?;
                        forward.column_mut(v * nc + c).copy_from_slice(&row);
                        density(
                            &mut scratch,
                            window.occupied + c,
                            window.lowest + v,
                            &mut row,
                        )?;
                        backward.column_mut(c * nv + v).copy_from_slice(&row);
                    }
                }
                let pairs = forward.adjoint() * (&block.screened * &backward);
                Some(DMatrix::from_fn(nv * nc, nv * nc, |i, j| {
                    let (v, c) = (i / nc, i % nc);
                    let (vp, cp) = (j / nc, j % nc);
                    pairs[(v * nc + cp, c * nv + vp)]
                }))
            } else {
                None
            };
            out.push((
                k,
                kp,
                contract(&valence, &block.screened, &conduction, nv, nc)?,
                across,
            ));
        }
        Ok(out)
    };
    let solved = ctx.map_independent(blocks.len(), one)?;
    let mut grouped: Vec<Vec<DirectBlockEntry<R>>> = (0..nk).map(|_| vec![]).collect();
    for list in solved {
        for (k, kp, kernel, across) in list {
            grouped[k].push((kp, kernel, across));
        }
    }
    Ok(grouped)
}

/// Every grid value of `frame` (`[component][band][point]`).
pub(crate) fn values<R: PeriodicReal>(
    frame: &Frame<R>,
) -> Result<std::borrow::Cow<'_, [Complex<R>]>> {
    read_block::<R>(&frame.samples, 0, frame.samples.len())
}

/// The pair density `M_{ak, bk'}(q + G)` of band `a` of `left` and band `b` of `right` (their
/// grid values `l` and `r`, a frame's layout) on the engine's vectors, with the complete PAW
/// augmentation. A spinor frame's rows are `(component, band)`; its density sums the components.
pub(crate) fn pair_density<R: PeriodicReal>(
    engine: &Engine<R>,
    augmentation: &Augmentation<'_, R>,
    scratch: &mut Scratch<R>,
    ((left, l), (right, r)): ((&Frame<R>, &[Complex<R>]), (&Frame<R>, &[Complex<R>])),
    (a, b): (usize, usize),
    out: &mut [Complex<R>],
) -> Result<()> {
    let components = left.components;
    let (lb, rb) = (
        left.energies.as_slice().len(),
        right.energies.as_slice().len(),
    );
    let points = l.len() / (components * lb);
    engine.smooth_components(
        scratch,
        &components_of(l, lb, points, components, a),
        &components_of(r, rb, points, components, b),
        out,
    )?;
    let projection = |frame: &Frame<R>, band: usize, c: usize| -> Vec<Complex<R>> {
        let row = c * frame.energies.as_slice().len() + band;
        (0..frame.projections.ncols())
            .map(|i| frame.projections[(row, i)])
            .collect()
    };
    for c in 0..components {
        augmentation.add(&projection(left, a, c), &projection(right, b, c), out);
    }
    Ok(())
}

/// The unscaled direct block of one pair `(k, k')`: `sum_{G G'} M_vv'(G')^* W_{G'G} M_cc'(G)` with
/// rows `(v, c)` and columns `(v', c')`, from the pair densities `valence` (vectors x `(v, v')`)
/// and `conduction` (vectors x `(c, c')`) and `W` on the same vectors.
pub fn contract<R: Real>(
    valence: &DMatrix<Complex<R>>,
    screened: &DMatrix<Complex<R>>,
    conduction: &DMatrix<Complex<R>>,
    nv: usize,
    nc: usize,
) -> Result<DMatrix<Complex<R>>> {
    if valence.shape() != (screened.nrows(), nv * nv)
        || conduction.shape() != (screened.ncols(), nc * nc)
    {
        return Err(invalid("the direct term's pair densities do not match W"));
    }
    // Serial products (nalgebra's loops, not the platform multiply), so a block's bits depend
    // neither on the lane that computes it nor on the thread count.
    let screened = screened * conduction;
    let pairs = valence.adjoint() * screened;
    Ok(DMatrix::from_fn(nv * nc, nv * nc, |i, j| {
        let (v, c) = (i / nc, i % nc);
        let (vp, cp) = (j / nc, j % nc);
        pairs[(v * nv + vp, c * nc + cp)]
    }))
}

/// Every eigenpair of the Hermitian `h`, ascending.
pub fn solve_dense<R: Real>(h: &DMatrix<Complex<R>>) -> Result<Excitons<R>> {
    let (energies, vectors) = eigen(h.clone())?;
    Ok(Excitons {
        residuals: vec![R::ZERO; energies.len()],
        energies,
        vectors,
        converged: true,
        solver: "dense",
        antiresonant: None,
        branches: None,
    })
}

/// The `roots` lowest eigenpairs of the Hermitian `h` by Davidson on its real form (each root
/// twice), then a complex Rayleigh-Ritz step on the span of the real roots.
pub fn solve_davidson<R: Real>(
    h: &DMatrix<Complex<R>>,
    roots: usize,
    tolerance: f64,
    max_iterations: usize,
) -> Result<Excitons<R>> {
    let n = h.nrows();
    if roots == 0 || roots > n {
        return Err(invalid(format!(
            "num_states must be between 1 and the {n} transitions of the window"
        )));
    }
    let tolerance: R = raised_tolerance(tolerance, 100);
    let mut options = davidson::Options::<R>::new((2 * roots).min(2 * n));
    options.tolerance = tolerance;
    options.max_iterations = max_iterations;
    let real = davidson::lowest(&RealForm(h), &options)?;
    let mut basis: Vec<nalgebra::DVector<Complex<R>>> = vec![];
    for j in 0..real.vectors.ncols() {
        let mut v = nalgebra::DVector::from_fn(n, |i, _| {
            Complex::new(real.vectors[(i, j)], real.vectors[(n + i, j)])
        });
        for _ in 0..2 {
            for b in &basis {
                let overlap = b.dotc(&v);
                v -= b * overlap;
            }
        }
        let norm = v.norm();
        if norm > R::constant(1e-6) {
            basis.push(v / Complex::new(norm, R::ZERO));
        }
    }
    if basis.len() < roots {
        return Err(invalid(
            "the Davidson roots of the real form do not span the requested excitons",
        ));
    }
    let span = DMatrix::from_columns(&basis);
    let image = complex_product(h.as_view(), false, span.as_view())?;
    let projected = complex_product(span.as_view(), true, image.as_view())?;
    let (values, small) =
        eigen((&projected + projected.adjoint()) * Complex::new(R::constant(0.5), R::ZERO))?;
    let vectors = &span * small.columns(0, roots);
    let residuals = (0..roots)
        .map(|l| {
            let x = vectors.column(l);
            (h * x - x * Complex::new(values[l], R::ZERO)).norm()
        })
        .collect::<Vec<R>>();
    Ok(Excitons {
        energies: values[..roots].to_vec(),
        converged: real.converged && residuals.iter().all(|r| *r <= R::constant(10.) * tolerance),
        vectors,
        residuals,
        solver: "davidson",
        antiresonant: None,
        branches: None,
    })
}

/// The real form `[[Re H, -Im H], [Im H, Re H]]` of a Hermitian matrix.
struct RealForm<'a, R: Real>(&'a DMatrix<Complex<R>>);

impl<R: Real> Symmetric<R> for RealForm<'_, R> {
    fn dimension(&self) -> usize {
        2 * self.0.nrows()
    }
    fn diagonal(&self) -> Vec<R> {
        let d: Vec<R> = (0..self.0.nrows()).map(|i| self.0[(i, i)].re).collect();
        d.iter().chain(&d).copied().collect()
    }
    fn apply(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let n = self.0.nrows();
        let complex = DMatrix::from_fn(n, block.ncols(), |i, j| {
            Complex::new(block[(i, j)], block[(n + i, j)])
        });
        let image = complex_product(self.0.as_view(), false, complex.as_view())?;
        Ok(DMatrix::from_fn(2 * n, block.ncols(), |i, j| {
            if i < n {
                image[(i, j)].re
            } else {
                image[(i - n, j)].im
            }
        }))
    }
}

impl<R: Real> Operator<R> {
    /// Every exciton, by a dense diagonalization.
    pub fn dense(&self) -> Result<Excitons<R>> {
        self.context.run(|| solve_dense(&self.hamiltonian))
    }

    /// The `roots` lowest excitons: dense up to [`DENSE_LIMIT`] transitions, else
    /// [`solve_davidson`] with residuals below `tolerance` in at most `max_iterations` steps.
    pub fn lowest(
        &self,
        roots: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Excitons<R>> {
        self.context
            .run(|| self.lowest_roots(roots, tolerance, max_iterations))
    }

    fn lowest_roots(
        &self,
        roots: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Excitons<R>> {
        let n = self.energies.len();
        if roots == 0 || roots > n {
            return Err(invalid(format!(
                "num_states must be between 1 and the {n} transitions of the window"
            )));
        }
        if self.coupling.is_some() {
            if n > COUPLING_LIMIT {
                return self.coupled_davidson(roots, tolerance, max_iterations);
            }
            let mut all = self.coupled()?;
            all.energies.truncate(roots);
            all.vectors = all.vectors.columns(0, roots).into_owned();
            all.antiresonant = all.antiresonant.map(|y| y.columns(0, roots).into_owned());
            all.residuals.truncate(roots);
            return Ok(all);
        }
        if n > DENSE_LIMIT {
            return solve_davidson(&self.hamiltonian, roots, tolerance, max_iterations);
        }
        let all = self.dense()?;
        Ok(Excitons {
            energies: all.energies[..roots].to_vec(),
            vectors: all.vectors.columns(0, roots).into_owned(),
            residuals: vec![R::ZERO; roots],
            converged: true,
            solver: "dense",
            antiresonant: None,
            branches: None,
        })
    }

    /// Every exciton of the coupling form (module documentation): the `n` positive roots with
    /// their `X` and `Y`, and every eigenpair for the tensor. Refuses an operator built without
    /// the coupling blocks, and an `M` that is not positive definite (an unstable reference).
    pub fn coupled(&self) -> Result<Excitons<R>> {
        self.context.run(|| self.coupled_roots())
    }

    fn coupled_roots(&self) -> Result<Excitons<R>> {
        let Some(coupling) = &self.coupling else {
            return Err(invalid(
                "the operator was built in the Tamm-Dancoff approximation (Request::coupling)",
            ));
        };
        let n = self.energies.len();
        let (a, b, a2) = (
            &self.hamiltonian,
            &coupling.resonant,
            &coupling.antiresonant,
        );
        let m = DMatrix::from_fn(2 * n, 2 * n, |i, j| match (i < n, j < n) {
            (true, true) => a[(i, j)],
            (true, false) => b[(i, j - n)],
            (false, true) => b[(j, i - n)].conj(),
            (false, false) => a2[(i - n, j - n)],
        });
        // A complex Cholesky takes the square root of a negative pivot without failing, so the
        // pivots are checked: real and positive for a positive definite `M`.
        let unstable = || {
            Error::Unsupported(
                "the coupling form needs [[A, B], [B^dagger, A']] positive definite, and it is \
                 not: the reference is unstable against the coupling (approximation='tda' keeps \
                 the resonant block)"
                    .into(),
            )
        };
        let lower = m.cholesky().ok_or_else(unstable)?.l();
        let pivot_tolerance: R = raised_tolerance(1e-12, 8);
        if (0..2 * n).any(|i| {
            let pivot = lower[(i, i)];
            !(pivot.re > R::ZERO && pivot.im.mag() <= pivot_tolerance * pivot.re)
        }) {
            return Err(unstable());
        }
        let mut signed = lower.clone();
        for i in n..2 * n {
            signed.row_mut(i).neg_mut();
        }
        let w = lower.adjoint() * &signed;
        let (energies, u) = eigen((&w + w.adjoint()) * Complex::new(R::constant(0.5), R::ZERO))?;
        if energies[n - 1] >= R::ZERO || energies[n] <= R::ZERO {
            return Err(invalid(
                "the coupling form's roots do not split into n negative and n positive ones",
            ));
        }
        let mut vectors = &signed * u;
        for (l, e) in energies.iter().enumerate() {
            vectors.column_mut(l).unscale_mut(e.mag().root());
        }
        Ok(Excitons {
            energies: energies[n..].to_vec(),
            vectors: vectors.view((0, n), (n, n)).into_owned(),
            residuals: vec![R::ZERO; n],
            converged: true,
            solver: "coupling",
            antiresonant: Some(vectors.view((n, n), (n, n)).into_owned()),
            branches: Some(Branches { energies, vectors }),
        })
    }

    /// The `roots` lowest positive excitons of the coupling form via a structure-preserving
    /// pseudo-Hermitian Davidson iteration on `(V_X, V_Y)`.
    pub fn coupled_davidson(
        &self,
        roots: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Excitons<R>> {
        self.context
            .run(|| self.coupled_davidson_roots(roots, tolerance, max_iterations))
    }

    fn coupled_davidson_roots(
        &self,
        roots: usize,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Excitons<R>> {
        let Some(coupling) = &self.coupling else {
            return Err(invalid(
                "the operator was built in the Tamm-Dancoff approximation (Request::coupling)",
            ));
        };
        let n = self.energies.len();
        if roots == 0 || roots > n {
            return Err(invalid(format!(
                "num_states must be between 1 and the {n} transitions of the window"
            )));
        }
        if !tolerance.is_finite() || tolerance <= 0. || max_iterations == 0 {
            return Err(invalid(
                "coupled Davidson needs a positive finite tolerance and at least one iteration",
            ));
        }
        let (a, b, a2) = (
            &self.hamiltonian,
            &coupling.resonant,
            &coupling.antiresonant,
        );
        let tolerance: R = raised_tolerance(tolerance, 100);
        let diag_a: Vec<R> = (0..n).map(|i| a[(i, i)].re).collect();
        let diag_a2: Vec<R> = (0..n).map(|i| a2[(i, i)].re).collect();

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| diag_a[i].total_order(diag_a[j]).then(i.cmp(&j)));
        let initial = (roots + 4).min(n);
        let max_subspace = (8 * roots).max(32).min(n);

        let mut vx: Vec<nalgebra::DVector<Complex<R>>> = Vec::with_capacity(max_subspace);
        let mut vy: Vec<nalgebra::DVector<Complex<R>>> = Vec::with_capacity(max_subspace);
        for &idx in order.iter().take(initial) {
            let mut e = nalgebra::DVector::<Complex<R>>::zeros(n);
            e[idx] = Complex::new(R::ONE, R::ZERO);
            vx.push(e.clone());
            vy.push(e);
        }

        let tiny: R = raised_tolerance(1e-12, 8);
        let orthonormalize = |basis: &mut Vec<nalgebra::DVector<Complex<R>>>,
                              mut v: nalgebra::DVector<Complex<R>>|
         -> bool {
            for _ in 0..2 {
                for u in basis.iter() {
                    let overlap = u.dotc(&v);
                    v -= u * overlap;
                }
            }
            let norm = v.norm();
            if norm > tiny {
                basis.push(v / Complex::new(norm, R::ZERO));
                true
            } else {
                false
            }
        };

        let apply_block = |mat: &DMatrix<Complex<R>>,
                           cols: &[nalgebra::DVector<Complex<R>>]|
         -> Result<Vec<nalgebra::DVector<Complex<R>>>> {
            if cols.is_empty() {
                return Ok(Vec::new());
            }
            let block = DMatrix::from_columns(cols);
            let prod = complex_product(mat.as_view(), false, block.as_view())?;
            Ok((0..prod.ncols())
                .map(|j| prod.column(j).into_owned())
                .collect())
        };

        let mut av_x = apply_block(a, &vx)?;
        let mut bdv_x = apply_block(&b.adjoint(), &vx)?;
        let mut bv_y = apply_block(b, &vy)?;
        let mut a2v_y = apply_block(a2, &vy)?;

        let unstable = || {
            Error::Unsupported(
                "the coupling form needs [[A, B], [B^dagger, A']] positive definite, and it is \
                 not: the reference is unstable against the coupling (approximation='tda' keeps \
                 the resonant block)"
                    .into(),
            )
        };

        let mut last_energies = vec![R::ZERO; roots];
        let mut last_x = DMatrix::<Complex<R>>::zeros(n, roots);
        let mut last_y = DMatrix::<Complex<R>>::zeros(n, roots);
        let mut last_residuals = vec![R::constant(f64::INFINITY); roots];
        let mut converged = false;
        let floor = R::constant(1e-4);

        for _iter in 0..max_iterations {
            let mx = vx.len();
            let my = vy.len();
            let mut m_sub = DMatrix::<Complex<R>>::zeros(mx + my, mx + my);
            for i in 0..mx {
                for j in 0..mx {
                    m_sub[(i, j)] = vx[i].dotc(&av_x[j]);
                }
                for j in 0..my {
                    let val = vx[i].dotc(&bv_y[j]);
                    m_sub[(i, mx + j)] = val;
                    m_sub[(mx + j, i)] = val.conj();
                }
            }
            for i in 0..my {
                for j in 0..my {
                    m_sub[(mx + i, mx + j)] = vy[i].dotc(&a2v_y[j]);
                }
            }
            m_sub = (&m_sub + m_sub.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);

            let lower = m_sub.cholesky().ok_or_else(unstable)?.l();
            if (0..mx + my).any(|i| {
                let pivot = lower[(i, i)];
                !(pivot.re > R::ZERO && pivot.im.mag() <= tiny * pivot.re)
            }) {
                return Err(unstable());
            }
            let mut signed = lower.clone();
            for i in mx..mx + my {
                signed.row_mut(i).neg_mut();
            }
            let w = lower.adjoint() * &signed;
            let (evals, u) = eigen((&w + w.adjoint()) * Complex::new(R::constant(0.5), R::ZERO))?;
            if evals[my - 1] >= R::ZERO || evals[my] <= R::ZERO {
                return Err(invalid(
                    "the coupling form's roots do not split into negative and positive ones",
                ));
            }
            let keep = (2 * roots).min(mx).min(my);
            let mut z_sub = &signed * u.columns(my, keep);
            for l in 0..keep {
                z_sub.column_mut(l).unscale_mut(evals[my + l].mag().root());
            }

            let mut x_ritz = Vec::with_capacity(keep);
            let mut y_ritz = Vec::with_capacity(keep);
            let mut ax_by_all = Vec::with_capacity(roots);
            let mut bdx_a2y_all = Vec::with_capacity(roots);
            for l in 0..keep {
                let mut xl = nalgebra::DVector::<Complex<R>>::zeros(n);
                let mut yl = nalgebra::DVector::<Complex<R>>::zeros(n);
                for i in 0..mx {
                    xl += &vx[i] * z_sub[(i, l)];
                }
                for j in 0..my {
                    yl += &vy[j] * z_sub[(mx + j, l)];
                }
                x_ritz.push(xl);
                y_ritz.push(yl);
                if l < roots {
                    let mut ax_by = nalgebra::DVector::<Complex<R>>::zeros(n);
                    let mut bdx_a2y = nalgebra::DVector::<Complex<R>>::zeros(n);
                    for i in 0..mx {
                        ax_by += &av_x[i] * z_sub[(i, l)];
                        bdx_a2y += &bdv_x[i] * z_sub[(i, l)];
                    }
                    for j in 0..my {
                        ax_by += &bv_y[j] * z_sub[(mx + j, l)];
                        bdx_a2y += &a2v_y[j] * z_sub[(mx + j, l)];
                    }
                    ax_by_all.push(ax_by);
                    bdx_a2y_all.push(bdx_a2y);
                }
            }

            last_energies = evals[my..my + roots].to_vec();
            let mut new_x = Vec::new();
            let mut new_y = Vec::new();
            for l in 0..roots {
                let e = last_energies[l];
                last_x.column_mut(l).copy_from(&x_ritz[l]);
                last_y.column_mut(l).copy_from(&y_ritz[l]);
                let rx = &ax_by_all[l] - &x_ritz[l] * Complex::new(e, R::ZERO);
                let ry = -&bdx_a2y_all[l] - &y_ritz[l] * Complex::new(e, R::ZERO);
                let res = rx.norm().hyp(ry.norm());
                last_residuals[l] = res;
                if res > tolerance {
                    let dx = nalgebra::DVector::from_fn(n, |i, _| {
                        let d = diag_a[i] - e;
                        let denom = if d.mag() < floor {
                            if d < R::ZERO {
                                -floor
                            } else {
                                floor
                            }
                        } else {
                            d
                        };
                        rx[i] / denom
                    });
                    let dy = nalgebra::DVector::from_fn(n, |i, _| {
                        let d = -diag_a2[i] - e;
                        let denom = if d.mag() < floor {
                            if d < R::ZERO {
                                -floor
                            } else {
                                floor
                            }
                        } else {
                            d
                        };
                        ry[i] / denom
                    });
                    new_x.push(dx);
                    new_y.push(dy);
                }
            }

            if last_residuals.iter().all(|&r| r <= tolerance) {
                converged = true;
                break;
            }

            let need_restart =
                vx.len() + new_x.len() > max_subspace || vy.len() + new_y.len() > max_subspace;
            if need_restart {
                vx.clear();
                vy.clear();
                for xl in x_ritz {
                    orthonormalize(&mut vx, xl);
                }
                for yl in y_ritz {
                    orthonormalize(&mut vy, yl);
                }
                for dx in new_x {
                    if vx.len() < max_subspace {
                        orthonormalize(&mut vx, dx);
                    }
                }
                for dy in new_y {
                    if vy.len() < max_subspace {
                        orthonormalize(&mut vy, dy);
                    }
                }
                av_x = apply_block(a, &vx)?;
                bdv_x = apply_block(&b.adjoint(), &vx)?;
                bv_y = apply_block(b, &vy)?;
                a2v_y = apply_block(a2, &vy)?;
            } else {
                let old_mx = vx.len();
                let old_my = vy.len();
                for dx in new_x {
                    if vx.len() < max_subspace {
                        orthonormalize(&mut vx, dx);
                    }
                }
                for dy in new_y {
                    if vy.len() < max_subspace {
                        orthonormalize(&mut vy, dy);
                    }
                }
                if vx.len() == old_mx && vy.len() == old_my {
                    break;
                }
                av_x.extend(apply_block(a, &vx[old_mx..])?);
                bdv_x.extend(apply_block(&b.adjoint(), &vx[old_mx..])?);
                bv_y.extend(apply_block(b, &vy[old_my..])?);
                a2v_y.extend(apply_block(a2, &vy[old_my..])?);
            }
        }

        Ok(Excitons {
            energies: last_energies,
            vectors: last_x,
            residuals: last_residuals,
            converged,
            solver: "coupling-davidson",
            antiresonant: Some(last_y),
            branches: None,
        })
    }

    /// `o^a_l` of each exciton (Bohr): `sum_t h^a_t X^l_t`, plus `sum_t h~^a_t Y^l_t` in the
    /// coupling form.
    pub fn dipoles_of(&self, excitons: &Excitons<R>) -> Vec<[Complex<R>; 3]> {
        self.amplitude_dipoles(&excitons.vectors, excitons.antiresonant.as_ref())
    }

    /// Summary observables of `excitons` (binding energies, line areas in `Im eps`, inverse
    /// participation ratios, k-point weights, and dominant transitions).
    pub fn analyze(&self, excitons: &Excitons<R>) -> ExcitonSummary {
        let roots = excitons.energies.len();
        let nk = self.mesh.iter().product::<usize>();
        let binding = excitons
            .energies
            .iter()
            .map(|e| self.onset - e.report())
            .collect();
        let areas = self
            .dipoles_of(excitons)
            .iter()
            .flat_map(|o| {
                o.map(|v| {
                    (R::constant(4. * std::f64::consts::PI.powi(2)) * self.scale * v.norm_sqr())
                        .report()
                })
            })
            .collect();
        let mut participation = Vec::with_capacity(roots);
        let mut kpoint_weights = vec![R::ZERO; roots * nk];
        let mut dominant = Vec::with_capacity(roots);
        let mut dominant_channels = Vec::with_capacity(roots);
        for l in 0..roots {
            let a = excitons.vectors.column(l).normalize();
            let ipr: R = a
                .iter()
                .map(|x| {
                    let weight = x.norm_sqr();
                    weight * weight
                })
                .fold(R::ZERO, |sum, weight| sum + weight);
            participation.push((R::ONE / ipr).report());
            for (t, transition) in self.transitions.iter().enumerate() {
                kpoint_weights[l * nk + transition.k] += a[t].norm_sqr();
            }
            let (t, weight) = a.iter().enumerate().map(|(t, x)| (t, x.norm_sqr())).fold(
                (0, R::constant(-1.)),
                |best, x| {
                    if x.1 > best.1 {
                        x
                    } else {
                        best
                    }
                },
            );
            let transition = self.transitions[t];
            dominant.push((
                transition.k,
                transition.valence,
                transition.conduction,
                weight.report(),
            ));
            dominant_channels.push(transition.channel);
        }
        ExcitonSummary {
            binding,
            areas,
            participation,
            kpoint_weights: kpoint_weights.into_iter().map(|w| w.report()).collect(),
            dominant,
            dominant_channels,
        }
    }

    fn amplitude_dipoles(
        &self,
        x: &DMatrix<Complex<R>>,
        y: Option<&DMatrix<Complex<R>>>,
    ) -> Vec<[Complex<R>; 3]> {
        (0..x.ncols())
            .map(|l| {
                std::array::from_fn(|a| {
                    let resonant: Complex<R> = self
                        .dipoles
                        .iter()
                        .enumerate()
                        .map(|(t, h)| h[a] * x[(t, l)])
                        .sum();
                    let antiresonant: Complex<R> = match (y, &self.coupling) {
                        (Some(y), Some(c)) => c
                            .dipoles
                            .iter()
                            .enumerate()
                            .map(|(t, h)| h[a] * y[(t, l)])
                            .sum(),
                        _ => Complex::new(R::ZERO, R::ZERO),
                    };
                    resonant + antiresonant
                })
            })
            .collect()
    }

    /// `eps^{ab}(z)` from excitons (module documentation): exact with every exciton, and in the
    /// coupling form from every eigenpair of [`Operator::coupled`], symmetrized over the crystal's
    /// point group when `self.symmetry` is enabled.
    pub fn tensor(&self, excitons: &Excitons<R>, z: Complex<R>) -> [[Complex<R>; 3]; 3] {
        let raw = if let Some(branches) = &excitons.branches {
            let n = self.energies.len();
            let x = branches.vectors.rows(0, n).into_owned();
            let y = branches.vectors.rows(n, n).into_owned();
            let o = self.amplitude_dipoles(&x, Some(&y));
            std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    let chi: Complex<R> = branches
                        .energies
                        .iter()
                        .zip(&o)
                        .map(|(e, o)| o[a] * o[b].conj() * e.sgn() / (z - *e))
                        .sum::<Complex<R>>()
                        * self.scale;
                    Complex::new(if a == b { R::ONE } else { R::ZERO }, R::ZERO)
                        - chi * R::constant(4. * PI)
                })
            })
        } else {
            let o = self.dipoles_of(excitons);
            std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    let chi: Complex<R> = excitons
                        .energies
                        .iter()
                        .zip(&o)
                        .map(|(e, o)| o[a] * o[b].conj() / (z - *e) - o[a].conj() * o[b] / (z + *e))
                        .sum::<Complex<R>>()
                        * self.scale;
                    Complex::new(if a == b { R::ONE } else { R::ZERO }, R::ZERO)
                        - chi * R::constant(4. * PI)
                })
            })
        };
        if self.symmetry && self.point_group.len() > 1 {
            symmetrize_tensor(raw, &self.point_group)
        } else {
            raw
        }
    }

    /// Format `[BSE EXCITONS]` text summary (energies in eV, binding, oscillator strengths,
    /// bright/dark classification, and dominant `(k, spin, v, c)` transition weights).
    pub fn to_txt(&self, excitons: &Excitons<R>, summary: &ExcitonSummary) -> String {
        const HA_TO_EV: f64 = 27.211_386_245_988;
        let nk = self.mesh.iter().product::<usize>();
        let mut out = String::from("[BSE EXCITONS]\n");
        out.push_str(&format!(
            "kernel: {}\nspin: {}\nsymmetry: {} (ibz_q={}/{}, pg_ops={})\nwall_time_s: {:.3}\n",
            self.kernel.name(),
            self.spin.name(),
            self.symmetry,
            self.ibz_qpoints,
            nk,
            self.point_group.len(),
            self.wall_time_s
        ));
        out.push_str(&format!(
            "transitions: {}\nonset_ev: {:.4}\n",
            self.energies.len(),
            self.onset * HA_TO_EV
        ));
        out.push_str(
            "root   E_exc(eV)    E_b(eV)   osc_x      osc_y      osc_z    bright   dom(k,s,v->c,w)\n",
        );
        let bright = summary.is_bright(1e-3);
        for (l, &e) in excitons.energies.iter().enumerate() {
            let e = e.report();
            let eb = summary.binding[l] * HA_TO_EV;
            let (ox, oy, oz) = (
                summary.areas[3 * l],
                summary.areas[3 * l + 1],
                summary.areas[3 * l + 2],
            );
            let (k, v, c, w) = summary.dominant[l];
            let s = summary.dominant_channels[l];
            out.push_str(&format!(
                "{:>4} {:>11.4} {:>10.4} {:>9.4} {:>9.4} {:>9.4} {:>7}   ({k},{s},{v}->{c},{w:.3})\n",
                l + 1,
                e * HA_TO_EV,
                eb,
                ox,
                oy,
                oz,
                if bright[l] { "yes" } else { "no" },
            ));
        }
        out
    }

    /// The Haydock spectra of the operator: the Lanczos poles from `conj(e . h)` for the three
    /// axes and the three pairs of axes (`krylov` vectors each).
    pub fn haydock(&self, ctx: &mandacaru_math::Context, krylov: usize) -> Result<Haydock<R>> {
        let start = |e: [f64; 3]| -> Vec<Complex<R>> {
            let e = e.map(R::constant);
            self.dipoles
                .iter()
                .map(|h| (h[0] * e[0] + h[1] * e[1] + h[2] * e[2]).conj())
                .collect()
        };
        let lines = [
            [1., 0., 0.],
            [0., 1., 0.],
            [0., 0., 1.],
            [1., 1., 0.],
            [1., 0., 1.],
            [0., 1., 1.],
        ];
        let h = &self.hamiltonian;
        let poles = lines
            .iter()
            .map(|e| {
                lanczos::poles(ctx, &start(*e), krylov, |v, out| {
                    let x = nalgebra::DVectorView::from_slice(v, v.len());
                    let y = h * x;
                    out.copy_from_slice(y.as_slice());
                    Ok(())
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Haydock {
            poles,
            scale: self.scale,
        })
    }
}

/// The Lanczos poles of the six dipole lines of an [`Operator`] (axes, then the pairs `xy`, `xz`,
/// `yz`).
pub struct Haydock<R: Real = f64> {
    pub poles: Vec<lanczos::Ritz<R>>,
    scale: R,
}

impl<R: Real> Haydock<R> {
    /// `eps^{ab}(z)`: `chi^{ee} = s [R(z) + R(-z)]` per line and the off-diagonal elements by
    /// polarization.
    pub fn tensor(&self, z: Complex<R>) -> [[Complex<R>; 3]; 3] {
        let chi: Vec<Complex<R>> = self
            .poles
            .iter()
            .map(|p| (p.resolvent(z) + p.resolvent(-z)) * self.scale)
            .collect();
        let pair = |a: usize, b: usize| -> Complex<R> {
            let line = match (a.min(b), a.max(b)) {
                (0, 1) => 3,
                (0, 2) => 4,
                _ => 5,
            };
            (chi[line] - chi[a] - chi[b]) * R::constant(0.5)
        };
        std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                let value = if a == b { chi[a] } else { pair(a, b) };
                Complex::new(if a == b { R::ONE } else { R::ZERO }, R::ZERO)
                    - value * R::constant(4. * PI)
            })
        })
    }
}

/// The full (coupling) form of the exchange-only equation, dense: `eps^{ab}(z)` from
/// `R (Lambda0(z) - K)^-1 R^dagger s` over both orders of every transition of `pairs`, with
/// `Lambda0 = diag(z - D, -(z + D))` and `K = s R^dagger v R` on the local-field rows. By the
/// Woodbury identity this is the Dyson equation of `pairs.tensor`: the oracle of the
/// coupling form's exchange, one linear solve per frequency, not a route to results.
pub fn coupled_tensor<R: PeriodicReal>(
    pairs: &Pairs<R>,
    z: Complex<R>,
) -> Result<[[Complex<R>; 3]; 3]>
where
    Complex<R>: Scalar,
{
    let n = pairs.energies.len();
    let coulomb = pairs.coulomb();
    let nb = coulomb.len();
    let weighted = DMatrix::from_fn(nb, 2 * n, |g, i| {
        pairs.column(i / 2, i % 2 == 1)[3 + g] * coulomb[g]
    });
    let mut kernel = complex_product(weighted.as_view(), true, weighted.as_view())?
        * Complex::new(pairs.scale(), R::ZERO);
    if let Some(hk) = pairs.hubbard() {
        let u_cols = DMatrix::from_fn(hk.size, 2 * n, |u, i| {
            pairs.column(i / 2, i % 2 == 1)[3 + nb + u]
        });
        let mid = complex_product(rounded::<R>(&hk.singlet).as_view(), false, u_cols.as_view())?;
        let hu = complex_product(u_cols.as_view(), true, mid.as_view())?
            * Complex::new(
                pairs.scale() * R::constant(pairs.volume) / pairs.degeneracy(),
                R::ZERO,
            );
        kernel += hu;
    }
    let system = DMatrix::from_fn(2 * n, 2 * n, |i, j| {
        let diagonal = if i == j {
            let d = pairs.energies[i / 2];
            if i % 2 == 0 {
                z - d
            } else {
                -(z + d)
            }
        } else {
            Complex::new(R::ZERO, R::ZERO)
        };
        diagonal - kernel[(i, j)]
    });
    let heads = DMatrix::from_fn(2 * n, 3, |i, b| pairs.column(i / 2, i % 2 == 1)[b].conj());
    let solved = system
        .lu()
        .solve(&heads)
        .ok_or_else(|| invalid("the coupled exchange system is singular"))?;
    Ok(std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let chi: Complex<R> = (0..2 * n)
                .map(|i| pairs.column(i / 2, i % 2 == 1)[a] * solved[(i, b)])
                .sum::<Complex<R>>()
                * pairs.scale();
            Complex::new(if a == b { R::ONE } else { R::ZERO }, R::ZERO)
                - chi * R::constant(4. * PI)
        })
    }))
}

/// The dielectric tensor of [`Kernel::Bse`] on `optical`'s frequencies: the singlet operator of
/// the window, its excitons (dense) or its Haydock spectra.
pub fn dielectric<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
    optical: &Optical,
) -> Result<Dielectric>
where
    Complex<R>: Scalar,
{
    if optical.alpha.is_some() {
        return Err(invalid(
            "alpha is the long-range kernel's: pass kernel='long-range'",
        ));
    }
    let mut request = Request::new(optical.kernel, Spin::Singlet);
    request.window = optical.window;
    request.scissor = optical.scissor;
    request.cutoff = optical.cutoff;
    request.symmetry = optical.reduce;
    request.solvent_optical_mode = optical.solvent_optical_mode;
    let op = operator(sampler, mesh, &request)?;
    let ctx = &sampler.crystal.context;
    let n = op.energies.len();
    let evaluate: Box<dyn Fn(Complex<R>) -> [[Complex<R>; 3]; 3] + Sync> = if n <= DENSE_LIMIT {
        let all = op.dense()?;
        let op = &op;
        Box::new(move |z| op.tensor(&all, z))
    } else {
        let haydock = op.haydock(ctx, KRYLOV)?;
        let op = &op;
        Box::new(move |z| {
            let t = haydock.tensor(z);
            if op.symmetry && op.point_group.len() > 1 {
                symmetrize_tensor(t, &op.point_group)
            } else {
                t
            }
        })
    };
    let tensor = ctx.map_independent(optical.frequencies.len() + 1, |j| {
        Ok(match optical.frequencies.get(j) {
            Some(omega) => evaluate(Complex::new(
                R::constant(*omega),
                R::constant(optical.damping),
            )),
            None => evaluate(Complex::new(R::ZERO, R::ZERO)),
        })
    })?;
    if tensor
        .iter()
        .flatten()
        .flatten()
        .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
    {
        return Err(invalid("the dielectric tensor is not finite"));
    }
    let (tensor, last) = tensor.split_at(optical.frequencies.len());
    let mut tensor = tensor.to_vec();
    let mut static_tensor = last[0].map(|row| row.map(|v| v.re));
    if optical.solvent_optical_mode.is_some() && sampler.crystal.solvent.is_none() {
        return Err(invalid(
            "solvent_optical_mode requires an active solvent=... calculation",
        ));
    }
    if let Some(model) = &sampler.crystal.solvent {
        let mode = optical.solvent_optical_mode.unwrap_or(model.optical_mode);
        if mode != crate::solvation::SolventOpticalMode::GsOnly {
            let f_cav2 = R::constant(model.onsager_cavity_factor(mode).powi(2));
            for t in &mut tensor {
                for a in 0..3 {
                    for b in 0..3 {
                        let delta = if a == b {
                            Complex::new(R::ONE, R::ZERO)
                        } else {
                            Complex::<R>::default()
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
    let tensor = tensor
        .iter()
        .map(|t| t.map(|row| row.map(|v| C64::new(v.re.report(), v.im.report()))))
        .collect();
    let static_tensor = static_tensor.map(|row| row.map(|v| v.report()));
    Ok(Dielectric {
        frequencies: optical.frequencies.clone(),
        damping: optical.damping,
        kernel: optical.kernel,
        tensor,
        static_tensor,
        mesh: op.mesh,
        kpoints: mesh.points(),
        operations: 1,
        whole_because: Some(if optical.reduce {
            WHOLE_MESH
        } else {
            super::zone::SWITCHED_OFF
        }),
        window: vec![op.window],
        transitions: n,
        vectors: op.vectors,
        cutoff: op.cutoff,
        scissor: op.scissor,
        onset: op.onset,
        sum_rule: first_moment(&op),
        electrons: op.electrons,
        volume: op.volume,
        residual: op.residual,
        alpha: None,
        plasma_frequency: [[0.; 3]; 3],
        // The scalar the operator was built and solved in.
        precision: R::PRECISION,
    })
}

/// `N^{ab}` of the first moment of the excitonic spectrum: `eps -> delta - 4 pi N / (Omega z^2)`
/// with `N^{ab} = 2 Omega s Re[(h^b)^dagger H h^a]` (the commutator of `H` with the dipoles).
pub fn first_moment<R: Real>(op: &Operator<R>) -> [[f64; 3]; 3] {
    let n = op.energies.len();
    let column =
        |a: usize| nalgebra::DVector::from_iterator(n, op.dipoles.iter().map(|h| h[a].conj()));
    let images: Vec<_> = (0..3).map(|a| &op.hamiltonian * column(a)).collect();
    std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            (R::constant(2. * op.volume) * op.scale * column(b).dotc(&images[a]).re).report()
        })
    })
}

impl ExcitonSummary {
    /// Classify each exciton root as bright (`areas[l] >= threshold`) or dark.
    pub fn is_bright(&self, threshold: f64) -> Vec<bool> {
        self.areas.iter().map(|&a| a >= threshold).collect()
    }
}

fn symmetrize_tensor<R: Real>(
    tensor: [[Complex<R>; 3]; 3],
    rotations: &[Matrix3<f64>],
) -> [[Complex<R>; 3]; 3] {
    if rotations.is_empty() {
        return tensor;
    }
    let mut acc = [[Complex::<R>::default(); 3]; 3];
    for r in rotations {
        for a in 0..3 {
            for b in 0..3 {
                let mut sum = Complex::<R>::default();
                for i in 0..3 {
                    for j in 0..3 {
                        sum += tensor[i][j] * R::constant(r[(a, i)] * r[(b, j)]);
                    }
                }
                acc[a][b] += sum;
            }
        }
    }
    let inv = R::constant(1.0 / rotations.len() as f64);
    acc.map(|row| row.map(|v| v * inv))
}

/// Export IPA vs. GW+BSE dielectric spectra ($\varepsilon_1, \varepsilon_2$ isotropic and
/// diagonal components) as CSV.
pub fn export_dielectric_csv(ipa: &Dielectric, bse: &Dielectric) -> String {
    let mut out = String::from(
        "omega_ha,eps1_ipa,eps2_ipa,eps1_bse,eps2_bse,eps1_bse_xx,eps2_bse_xx,eps1_bse_yy,eps2_bse_yy,eps1_bse_zz,eps2_bse_zz\n",
    );
    let iso = |t: &[[C64; 3]; 3]| (t[0][0] + t[1][1] + t[2][2]) / 3.0;
    for (i, &w) in bse.frequencies.iter().enumerate() {
        let tb = &bse.tensor[i];
        let eb = iso(tb);
        let ei = ipa.tensor.get(i).map_or(C64::default(), iso);
        out.push_str(&format!(
            "{w:.8},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e},{:.8e}\n",
            ei.re,
            ei.im,
            eb.re,
            eb.im,
            tb[0][0].re,
            tb[0][0].im,
            tb[1][1].re,
            tb[1][1].im,
            tb[2][2].re,
            tb[2][2].im,
        ));
    }
    out
}

/// Export IPA vs. GW+BSE dielectric spectra ($\varepsilon_1, \varepsilon_2$ isotropic and
/// diagonal components) as JSON.
pub fn export_dielectric_json(ipa: &Dielectric, bse: &Dielectric) -> Result<String> {
    let iso = |t: &[[C64; 3]; 3]| (t[0][0] + t[1][1] + t[2][2]) / 3.0;
    let rows: Vec<serde_json::Value> = bse
        .frequencies
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let tb = &bse.tensor[i];
            let eb = iso(tb);
            let ei = ipa.tensor.get(i).map_or(C64::default(), iso);
            serde_json::json!({
                "omega_ha": w,
                "eps1_ipa": ei.re,
                "eps2_ipa": ei.im,
                "eps1_bse": eb.re,
                "eps2_bse": eb.im,
                "eps1_bse_xx": tb[0][0].re,
                "eps2_bse_xx": tb[0][0].im,
                "eps1_bse_yy": tb[1][1].re,
                "eps2_bse_yy": tb[1][1].im,
                "eps1_bse_zz": tb[2][2].re,
                "eps2_bse_zz": tb[2][2].im,
            })
        })
        .collect();
    serde_json::to_string_pretty(&serde_json::json!({ "spectra": rows }))
        .map_err(|e| invalid(format!("failed to serialize BSE JSON: {e}")))
}
