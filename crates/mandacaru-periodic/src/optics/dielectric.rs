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
use mandacaru_math::{gemm::complex_product, product, Error, Result, C64};
use nalgebra::{DMatrix, DMatrixView};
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

/// The pair densities of every valence-to-conduction transition of the mesh, stored once for
/// all frequencies: column `2 t` is `rho_vc` and column `2 t + 1` is `rho_cv` of transition `t`,
/// each with the three long-wavelength head rows first (`P^a / (e_c - e_v)`, Bohr) and then the
/// local-field vectors. The exchange term of the Bethe-Salpeter equation reads the same columns.
pub struct Pairs {
    /// Head rows plus local-field vectors.
    pub rows: usize,
    values: Vec<C64>,
    /// `D` of each transition (Hartree, scissor included).
    pub energies: Vec<f64>,
    /// The mesh points each transition stands for: 1 on the whole mesh, the size of the star of
    /// its k-point on a reduced one ([`super::zone`]).
    stars: Vec<f64>,
    /// The group average that completes the sum over a reduced zone; `None` on the whole mesh.
    completion: Option<Completion>,
    /// The local-field vectors `G` (Cartesian, Bohr^-1), in the order of the rows after the head.
    pub vectors: Vec<[f64; 3]>,
    /// `sqrt(4 pi) / |G|` of each local-field vector.
    coulomb: Vec<f64>,
    /// Reciprocal-space adiabatic XC kernel `f_xc(G, G')` on the local-field vectors, when
    /// `kernel == Kernel::Adiabatic`.
    fxc: Option<DMatrix<C64>>,
    /// Adiabatic DFT+U finite-rank kernel `dV / dn`, when the crystal carries active DFT+U.
    hubbard: Option<OpticalKernel>,
    /// Band degeneracy `g` (`2` restricted, `1` spin-polarized/spinor).
    degeneracy: f64,
    /// `g w_k / Omega`.
    scale: f64,
    pub mesh: [usize; 3],
    pub window: Vec<(usize, usize)>,
    pub onset: f64,
    pub sum_rule: [[f64; 3]; 3],
    pub electrons: f64,
    pub volume: f64,
    pub residual: f64,
    _stored: mandacaru_math::Reservation,
}

fn check_crystal(sampler: &Sampler<'_>) -> Result<()> {
    let crystal = sampler.crystal;
    if mandacaru_models::functional(&crystal.functional)?
        .screened_exchange
        .is_some()
    {
        return Err(Error::Unsupported(
            "the dielectric function of a hybrid crystal is not offered: the velocity of the \
             nonlocal exchange potential is not in the momentum matrix"
                .into(),
        ));
    }
    Ok(())
}

/// The dielectric tensor of the insulator `sampler` holds on `mesh` (whole, closed under `-k`).
pub fn dielectric(
    sampler: &Sampler<'_>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<Dielectric> {
    tensor_of(sampler, mesh, request, true, &mut Kept::none())
}

/// [`dielectric`] of a request whose band window is the default one when it names none
/// ([`default_window`] at the highest of its frequencies, `scissor` included, and
/// [`STATIC_TOLERANCE`]). The window pass and the transitions pass visit the same points of the
/// zone, so the first keeps the matrices of what it visits and the second reads them (each
/// point's matrices are formed once), as far as the memory budget holds them: a chunk of points
/// that is not kept is formed again, the same bits, and a pass the kept matrices left without
/// memory runs again without them. The result is `default_window` followed by [`dielectric`], to
/// the bit, whatever is kept.
pub fn dielectric_in_default_window(
    sampler: &Sampler<'_>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<Dielectric> {
    if request.window.is_some() {
        return dielectric(sampler, mesh, request);
    }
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
    let mut request = request.clone();
    request.window = Some(window);
    tensor_of(sampler, mesh, &request, true, &mut kept)
}

/// Runs `pass` with `kept`; a pass the budget refused while `kept` could hold memory (the matrices
/// of a chunk it reserved, or the chunks it holds) gives it back and runs again without keeping
/// anything, so keeping matrices never refuses a run that would have fit without it.
fn sharing<T>(kept: &mut Kept, mut pass: impl FnMut(&mut Kept) -> Result<T>) -> Result<T> {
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
pub fn dielectric_without_remainders(
    sampler: &Sampler<'_>,
    mesh: &MeshIndex,
    request: &Request,
) -> Result<Dielectric> {
    if request.kernel == Kernel::Bse {
        return Err(Error::Unsupported(
            "the pair densities without the on-site remainder are a test seam of kernel='hartree';              the Bethe-Salpeter kernel has no such variant"
                .into(),
        ));
    }
    tensor_of(sampler, mesh, request, false, &mut Kept::none())
}

/// `kept` holds the matrices of a window pass over the zone, which the pass over the transitions
/// reads ([`dielectric_in_default_window`]).
fn tensor_of(
    sampler: &Sampler<'_>,
    mesh: &MeshIndex,
    request: &Request,
    on_site_remainder: bool,
    kept: &mut Kept,
) -> Result<Dielectric> {
    if request.kernel == Kernel::Bse {
        return super::bse::dielectric(sampler, mesh, request);
    }
    if request.kernel == Kernel::Adiabatic {
        if mandacaru_models::functional(&sampler.crystal.functional)?.requires_tau {
            return Err(Error::Unsupported(
                "kernel='adiabatic' in the frequency-domain dielectric function is not built for \
                 meta-GGAs (whose kernel depends on the kinetic-energy density); use \
                 get_real_time with kernel='adiabatic'"
                    .into(),
            ));
        }
        if sampler.crystal.spins != 1 {
            return Err(Error::Unsupported(
                "kernel='adiabatic' in the frequency-domain dielectric function is not built for \
                 spin-polarized (spins=2) crystals; use get_real_time with kernel='adiabatic'"
                    .into(),
            ));
        }
    }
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
    let alpha = match request.kernel {
        Kernel::LongRange => Some(match request.alpha {
            Some(alpha) => alpha,
            None => {
                let t = pairs.tensor(C64::new(0., 0.))?;
                4.615 / ((t[0][0].re + t[1][1].re + t[2][2].re) / 3.) - 0.213
            }
        }),
        _ => None,
    };
    if let Some(alpha) = alpha {
        if !(alpha.is_finite() && (0. ..4. * PI).contains(&alpha)) {
            return Err(invalid(format!(
                "the long-range kernel needs 0 <= alpha < 4 pi (the body's v + f_xc stays \
                 repulsive); got {alpha}"
            )));
        }
    }
    let tensor = ctx.map_independent(request.frequencies.len() + 1, |j| {
        let z = match request.frequencies.get(j) {
            Some(omega) => C64::new(*omega, request.damping),
            None => C64::new(0., 0.),
        };
        macroscopic(
            &pairs.polarizability(z)?,
            &pairs.coulomb,
            pairs.fxc.as_ref(),
            alpha.unwrap_or(0.),
            pairs.hubbard.as_ref(),
            pairs.volume / pairs.degeneracy,
        )
    })?;
    let (tensor, last) = tensor.split_at(request.frequencies.len());
    let static_tensor = last[0].map(|row| row.map(|v| v.re));
    Ok(Dielectric {
        frequencies: request.frequencies.clone(),
        damping: request.damping,
        kernel: request.kernel,
        tensor: tensor.to_vec(),
        static_tensor,
        mesh: pairs.mesh,
        kpoints: zone.points.len(),
        operations: zone.operations,
        whole_because: zone.whole_because,
        window: pairs.window.clone(),
        transitions: pairs.stars.iter().sum::<f64>().round() as usize,
        vectors: pairs.vectors.len(),
        cutoff: request.cutoff,
        scissor: request.scissor,
        onset: pairs.onset,
        sum_rule: pairs.sum_rule,
        electrons: pairs.electrons,
        volume: pairs.volume,
        residual: pairs.residual,
        alpha,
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
pub fn default_window(
    sampler: &Sampler<'_>,
    zone: &Zone,
    highest: f64,
    scissor: f64,
    tolerance: f64,
    kept: &mut Kept,
) -> Result<(usize, usize)> {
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
    let mut share = DMatrix::<f64>::zeros(bands, bands);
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
        let star = zone.stars[point[s]];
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
                let mut total = 0.;
                for v in valence.clone() {
                    for c in conduction.clone().map(|c| c + hi) {
                        let gap = levels[c] - levels[v] + scissor;
                        if gap <= 0. {
                            return Err(invalid("an empty band lies below an occupied one"));
                        }
                        let weight: f64 =
                            momenta.matrices.iter().map(|m| m[(c, v)].norm_sqr()).sum();
                        total += weight / gap.powi(3);
                    }
                }
                let each = star * total / (valence.len() * conduction.len()) as f64;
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
    let whole: f64 = share.iter().sum();
    let held = |v: usize, c: usize| -> f64 { share.view((0, 0), (v, c)).iter().sum() };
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
pub fn pairs(sampler: &Sampler<'_>, mesh: &MeshIndex, request: &Request) -> Result<Pairs> {
    columns(sampler, mesh, request, None)
}

/// [`pairs`] over `zone`, the whole mesh or one point per star of the kept operations
/// ([`Zone::of`]); `Pairs::polarizability` of a reduced zone is the whole mesh's.
pub fn pairs_in(
    sampler: &Sampler<'_>,
    mesh: &MeshIndex,
    zone: &Zone,
    request: &Request,
) -> Result<Pairs> {
    columns_with(sampler, mesh, zone, request, None, true, &mut Kept::none())
}

/// [`pairs`] from the states the mesh is sampled into, or from `held` (`held[s][k]`, every band
/// of channel `s` at mesh point `k`): the Bethe-Salpeter equation reads its exchange columns and
/// dipoles from the frames its direct term uses, so both see one gauge of every state.
pub(super) fn columns(
    sampler: &Sampler<'_>,
    mesh: &MeshIndex,
    request: &Request,
    held: Option<&[Vec<crate::wannier::sampling::Frame>]>,
) -> Result<Pairs> {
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
fn columns_with(
    sampler: &Sampler<'_>,
    mesh: &MeshIndex,
    zone: &Zone,
    request: &Request,
    held: Option<&[Vec<crate::wannier::sampling::Frame>]>,
    on_site_remainder: bool,
    kept: &mut Kept,
) -> Result<Pairs> {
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
    let manifold = sampler.manifold(Bands::Occupied, Metal::Undefined)?;
    let bands = crystal.bands();
    let mut window = Vec::with_capacity(sampler.channels());
    let mut selections = Vec::with_capacity(sampler.channels());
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
    }
    // A window holds whole degenerate multiplets at every point visited, or it is refused
    // (`Multiplets::check`): a pass that holds its frames reads them all first, a pass that
    // forms them reads each as it comes and finishes without forming the columns once it finds
    // a cut, so the refusal names the windows that are whole at every point.
    let mut multiplets = Multiplets::new(manifold.ranges.iter().map(|r| r.1).collect(), bands);
    if let (Some(frames), Some(given)) = (held, request.window) {
        for (s, channel) in frames.iter().take(sampler.channels()).enumerate() {
            for frame in channel {
                multiplets.observe(s, frame.fractional, frame.levels.as_slice());
            }
        }
        multiplets.check(given)?;
    }
    // The local-field vectors: every `0 < |G| <= cutoff` (the set is closed under `G -> -G`).
    let body: Vec<[i64; 3]> = if rpa {
        within(&sampler.lattice, [0.; 3], request.cutoff)
            .into_iter()
            .filter(|g| *g != [0, 0, 0])
            .collect()
    } else {
        vec![]
    };
    // The group average that completes the stars' sums (module documentation of `zone`), built
    // before any diagonalization: vectors the cutoff left open fail here, not after the pass.
    let completion = zone.completion(&body)?;
    let hubbard_kernel = if rpa {
        crystal
            .hubbard
            .as_ref()
            .filter(|h| h.is_active())
            .map(|h| h.optical_kernel(crystal))
            .transpose()?
    } else {
        None
    };
    let mu = hubbard_kernel.as_ref().map_or(0, |k| k.size);
    // The columns are reserved first, before any grid-sized work: a window above the budget is
    // refused at once, by name, with the largest that fits.
    let rows = 3 + body.len() + mu;
    let per_point: usize = window.iter().map(|(v, c)| v * c).sum();
    let total = product(&[per_point, zone.points.len()])?;
    // A refusal while matrices are kept for this pass gives them back and asks again: the kept
    // matrices only save work, they never take a run's memory from it.
    let columns_bytes = product(&[total, 2, rows, 16])?;
    let stored = match ctx.reserve(columns_bytes) {
        Err(_) if kept.holds() => {
            kept.release();
            ctx.reserve(columns_bytes)
        }
        reserved => reserved,
    }
    .map_err(|_| {
        let valence = manifold.ranges.iter().map(|r| r.1).min().unwrap_or(1);
        let conduction = manifold
            .ranges
            .iter()
            .map(|r| bands - r.1)
            .min()
            .unwrap_or(1);
        let largest = largest_window(valence, conduction, |v, c| {
            product(&[v, c, window.len(), zone.points.len(), 2, rows, 16])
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
        Some(Engine::new(ctx, &crystal.grid, [0.; 3], &body)?)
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
    let degeneracy = sampler.degeneracy();
    let mut values: Vec<C64> = Vec::with_capacity(total * 2 * rows);
    let mut transition_energies: Vec<f64> = Vec::with_capacity(total);
    let mut transition_stars: Vec<f64> = Vec::with_capacity(total);
    let mut residual = 0f64;
    let mut onset = f64::INFINITY;
    let mut sum_rule = [[0f64; 3]; 3];
    let weight = 1. / mesh.points() as f64;
    let mut point = vec![0usize; sampler.channels()];
    let mut scratch = engine.as_ref().map(|e| e.scratch(ctx)).transpose()?;
    let mut add = |s: usize,
                   frame: &crate::wannier::sampling::Frame,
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
        let star = zone.stars[point[s]];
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
        residual = residual.max(momenta.residual);
        let (valence, conduction) = window[s];
        let energies = frame.energies.as_slice();
        // A spinor frame's samples and projection rows are `(component, band)`: its bands are
        // read whole and each pair density sums the two components.
        let components = frame.components;
        let held_bands = energies.len();
        let (first, span) = if components == 1 {
            (offset, valence + conduction)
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
            Some(
                frame
                    .samples
                    .read_range(ctx, first * points, product(&[span, points])?)?,
            )
        } else {
            None
        };
        let projections: Vec<Vec<Vec<C64>>> = if rpa {
            (0..valence + conduction)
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
        let mut forward = vec![C64::default(); body.len()];
        let at = |a: usize| offset + a;
        let band_amps: Vec<Vec<Vec<C64>>> = match &hubbard_kernel {
            Some(hk) => (0..valence + conduction)
                .map(|a| hk.band_amplitudes(&frame.projections, held_bands, at(a)))
                .collect(),
            None => vec![],
        };
        let mut u_fwd = vec![C64::default(); mu];
        let mut u_bwd = vec![C64::default(); mu];
        for v in 0..valence {
            for c in valence..valence + conduction {
                let gap = energies[at(c)] - energies[at(v)];
                if gap <= 0. {
                    return Err(invalid("an empty band lies below an occupied one"));
                }
                let shifted = gap + request.scissor;
                if shifted <= 0. {
                    return Err(invalid(
                        "the scissor closes the gap: a transition energy is not positive",
                    ));
                }
                onset = onset.min(shifted);
                let (fv, fc) = (at(v), at(c));
                let head: [C64; 3] = std::array::from_fn(|a| momenta.matrices[a][(fv, fc)] / gap);
                for (a, row) in sum_rule.iter_mut().enumerate() {
                    for (b, to) in row.iter_mut().enumerate() {
                        *to += degeneracy
                            * weight
                            * star
                            * 2.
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
                    let grid = |a: usize| -> Vec<&[C64]> {
                        (0..components)
                            .map(|s| &samples[row(s, a) * points..(row(s, a) + 1) * points])
                            .collect()
                    };
                    engine.smooth_components(scratch, &grid(v), &grid(c), &mut forward)?;
                    // The smooth part of `rho_cv(G)` is `conj(rho_vc(-G))` exactly (the transform
                    // of a conjugate); the augmentation is added for each order on its own.
                    let mut backward: Vec<C64> =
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
    if transition_energies.len() != total {
        return Err(invalid("the mesh made the wrong number of transitions"));
    }
    let vectors = engine.map(|e| e.vectors).unwrap_or_default();
    let fxc = if request.kernel == Kernel::Adiabatic && !body.is_empty() {
        Some(adiabatic_kernel(crystal, sampler.state, &body, &vectors)?)
    } else {
        None
    };
    let coulomb = vectors
        .iter()
        .map(|v| (4. * PI / v.iter().map(|x| x * x).sum::<f64>()).sqrt())
        .collect();
    // The first moment is completed here, `chi0` in `Pairs::polarizability`.
    if let Some(completion) = &completion {
        sum_rule = completion.tensor(sum_rule);
    }
    Ok(Pairs {
        rows,
        values,
        energies: transition_energies,
        stars: transition_stars,
        completion,
        vectors,
        coulomb,
        fxc,
        hubbard: hubbard_kernel,
        degeneracy,
        scale: degeneracy * weight / volume,
        mesh: mesh.size,
        window,
        onset,
        sum_rule,
        electrons: crystal.electrons,
        volume,
        residual,
        _stored: stored,
    })
}

impl Pairs {
    /// Column `2 t + 1` (`rho_cv`) of transition `t` with `backward`, else column `2 t`
    /// (`rho_vc`): the three head rows, then the local-field vectors, then the Hubbard rows.
    pub fn column(&self, t: usize, backward: bool) -> &[C64] {
        let first = (2 * t + usize::from(backward)) * self.rows;
        &self.values[first..first + self.rows]
    }
    /// `sqrt(4 pi) / |G|` of each local-field vector.
    pub fn coulomb(&self) -> &[f64] {
        &self.coulomb
    }
    /// Adiabatic DFT+U optical kernel, if active.
    pub(super) fn hubbard(&self) -> Option<&OpticalKernel> {
        self.hubbard.as_ref()
    }
    /// Band degeneracy `g`.
    pub fn degeneracy(&self) -> f64 {
        self.degeneracy
    }
    /// `g w_k / Omega`, the weight of one transition in `chi0`.
    pub fn scale(&self) -> f64 {
        self.scale
    }
    /// `chi0(z)` (rows and columns: the three head rows, then the local-field vectors, then the
    /// Hubbard rows; Bohr^-3 Hartree^-1 on head/local-field rows): `sum_t rho_t w_t(z) rho_t^dagger`.
    ///
    /// Over a reduced zone the star sum is completed by the group average ([`super::zone`]):
    /// the matrix is the whole mesh's.
    pub fn polarizability(&self, z: C64) -> Result<DMatrix<C64>> {
        let chi = polarizability(self, z, self.scale)?;
        Ok(match &self.completion {
            Some(completion) => completion.complete(&chi),
            None => chi,
        })
    }
    /// `eps^{ab}(z)` (module documentation): the head alone without local-field rows (includes
    /// the adiabatic Hubbard kernel when active).
    pub fn tensor(&self, z: C64) -> Result<[[C64; 3]; 3]> {
        macroscopic(
            &self.polarizability(z)?,
            &self.coulomb,
            self.fxc.as_ref(),
            0.,
            self.hubbard.as_ref(),
            self.volume / self.degeneracy,
        )
    }
}

/// `chi0(z)` on the stored rows: `sum_t rho_t w_t(z) rho_t^dagger`, in chunks of transitions in
/// a fixed order.
fn polarizability(columns: &Pairs, z: C64, scale: f64) -> Result<DMatrix<C64>> {
    let n = columns.rows;
    let count = columns.energies.len();
    let mut chi = DMatrix::<C64>::zeros(n, n);
    for first in (0..count).step_by(CHUNK) {
        let last = (first + CHUNK).min(count);
        let width = 2 * (last - first);
        let left = DMatrixView::from_slice(&columns.values[first * 2 * n..last * 2 * n], n, width);
        let right = DMatrix::from_fn(width, n, |i, g| {
            let t = first + i / 2;
            let energy = columns.energies[t];
            let scale = scale * columns.stars[t];
            let w = if i % 2 == 0 {
                C64::new(scale, 0.) / (z - energy)
            } else {
                C64::new(-scale, 0.) / (z + energy)
            };
            w * left[(g, i)].conj()
        });
        chi += complex_product(left, false, right.as_view())?;
    }
    if chi.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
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
fn macroscopic(
    chi: &DMatrix<C64>,
    coulomb: &[f64],
    fxc: Option<&DMatrix<C64>>,
    alpha: f64,
    hubbard: Option<&OpticalKernel>,
    hubbard_volume: f64,
) -> Result<[[C64; 3]; 3]> {
    let nb = coulomb.len();
    let mu = hubbard.map_or(0, |h| h.size);
    let shrink = (1. - alpha / (4. * PI)).sqrt();
    let coulomb: Vec<f64> = coulomb.iter().map(|c| c * shrink).collect();
    let mut bar = chi.view((0, 0), (3, 3)).into_owned();
    if mu == 0 && fxc.is_none() && nb > 0 {
        // (1 - v^1/2 chi_body v^1/2) X = v^1/2 chi_{G, b}; chibar = chi_00 + chi_{a, G} v^1/2 X.
        let system = DMatrix::from_fn(nb, nb, |g, h| {
            C64::new(f64::from(g == h), 0.) - coulomb[g] * chi[(3 + g, 3 + h)] * coulomb[h]
        });
        let wings = DMatrix::from_fn(nb, 3, |g, b| coulomb[g] * chi[(3 + g, b)]);
        let solved = system
            .lu()
            .solve(&wings)
            .ok_or_else(|| invalid("the local-field dielectric matrix is singular"))?;
        for a in 0..3 {
            for b in 0..3 {
                bar[(a, b)] += (0..nb)
                    .map(|g| chi[(a, 3 + g)] * coulomb[g] * solved[(g, b)])
                    .sum::<C64>();
            }
        }
    } else if nb + mu > 0 {
        let rest = nb + mu;
        let chi_rest = chi.view((3, 3), (rest, rest));
        let chi_rb = chi.view((3, 0), (rest, 3));
        let mut kernel = DMatrix::<C64>::zeros(rest, rest);
        for g in 0..nb {
            kernel[(g, g)] = C64::new(coulomb[g] * coulomb[g], 0.);
        }
        if let Some(fxc) = fxc {
            let mut body = kernel.view_mut((0, 0), (nb, nb));
            body += fxc;
        }
        if let Some(hk) = hubbard.filter(|_| mu > 0) {
            kernel
                .view_mut((nb, nb), (mu, mu))
                .copy_from(&(&hk.singlet * C64::new(hubbard_volume, 0.)));
        }
        let system = DMatrix::<C64>::identity(rest, rest) - &kernel * chi_rest;
        let wings = &kernel * chi_rb;
        let solved = system
            .lu()
            .solve(&wings)
            .ok_or_else(|| invalid("the local-field dielectric matrix is singular"))?;
        let head_corr = chi.view((0, 3), (3, rest)) * solved;
        bar += head_corr;
    }
    if alpha != 0. {
        let system = nalgebra::Matrix3::<C64>::identity()
            + nalgebra::Matrix3::from_fn(|a, b| bar[(a, b)] * alpha);
        let solved = system
            .try_inverse()
            .ok_or_else(|| invalid("the long-range kernel's head is singular"))?
            * nalgebra::Matrix3::from_fn(|a, b| bar[(a, b)]);
        bar = DMatrix::from_fn(3, 3, |a, b| solved[(a, b)]);
    }
    let out: [[C64; 3]; 3] = std::array::from_fn(|a| {
        std::array::from_fn(|b| C64::new(f64::from(a == b), 0.) - bar[(a, b)] * (4. * PI))
    });
    if out
        .iter()
        .flatten()
        .any(|v| !v.re.is_finite() || !v.im.is_finite())
    {
        return Err(invalid("the dielectric tensor is not finite"));
    }
    Ok(out)
}

/// Reciprocal-space adiabatic exchange-correlation kernel `f_xc(G, G')` on the local-field
/// vectors `body` (with Cartesian `vectors`), from the converged crystal density via
/// `mandacaru_models::xc::point_hessian` and FFT convolution.
fn adiabatic_kernel(
    crystal: &super::super::Crystal,
    state: &super::super::PeriodicResult,
    body: &[[i64; 3]],
    vectors: &[[f64; 3]],
) -> Result<DMatrix<C64>> {
    use super::super::solver::{reciprocal, GridFft, Spectral};
    use mandacaru_models::{grid_xc, xc};

    let ctx = &crystal.context;
    let definition = mandacaru_models::functional(&crystal.functional)?;
    let gradient = definition.semilocal.gradient();
    let relativistic = crystal.relativistic && definition.semilocal.relativistic_exchange();
    let n = crystal.grid.index.points();
    let shape = crystal.grid.index.shape();
    let volume = n as f64 * crystal.grid.index.dv();
    let rho = state.density.as_slice();
    if rho.len() < n {
        return Err(invalid(
            "the converged density does not match the crystal grid",
        ));
    }

    let mut densities = ctx.allocate::<f64>(2 * n)?;
    let core = crystal.core.as_slice();
    for k in 0..n {
        let half = (0.5 * rho[k] + 0.5 * core[k]).max(0.);
        densities.as_mut_slice()[k] = half;
        densities.as_mut_slice()[n + k] = half;
    }

    let mut fft = GridFft::for_crystal(crystal)?;
    let mut gradients = if gradient {
        let mut g = ctx.allocate::<f64>(6 * n)?;
        grid_xc::field_gradients(
            &mut Spectral::new(crystal, fft.as_ref())?,
            densities.as_slice(),
            2,
            n,
            g.as_mut_slice(),
        )?;
        Some(g)
    } else {
        None
    };

    let mut f_rr = vec![0.; n];
    let mut f_rg = gradient.then(|| [vec![0.; n], vec![0.; n], vec![0.; n]]);
    let mut f_gg = gradient.then(|| {
        [
            [vec![0.; n], vec![0.; n], vec![0.; n]],
            [vec![0.; n], vec![0.; n], vec![0.; n]],
            [vec![0.; n], vec![0.; n], vec![0.; n]],
        ]
    });

    let dens = densities.as_slice();
    for k in 0..n {
        let (up, dn) = (dens[k], dens[n + k]);
        if up + dn <= grid_xc::WEIGHT_CUTOFF {
            continue;
        }
        let s = match gradients.as_ref() {
            Some(g) => grid_xc::contractions(g.as_slice(), n, k),
            None => [0.; 3],
        };
        let (_, first, second) = xc::point_hessian(
            definition.semilocal,
            [up, dn, s[0], s[1], s[2]],
            relativistic,
        )?;
        f_rr[k] = 0.25 * (second[0][0] + 2. * second[0][1] + second[1][1]);
        if let (Some(g), Some(frg), Some(fgg)) = (gradients.as_mut(), f_rg.as_mut(), f_gg.as_mut())
        {
            let gs = g.as_slice();
            let grad_rho = [2. * gs[k], 2. * gs[n + k], 2. * gs[2 * n + k]];
            let f_rs = 0.25
                * (second[0][2]
                    + second[0][3]
                    + second[0][4]
                    + second[1][2]
                    + second[1][3]
                    + second[1][4]);
            for c in 0..3 {
                frg[c][k] = f_rs * grad_rho[c];
            }
            let diag = 0.5 * (first[2] + first[3] + first[4]);
            let cross = 0.25
                * (second[2][2]
                    + second[2][3]
                    + second[2][4]
                    + second[3][2]
                    + second[3][3]
                    + second[3][4]
                    + second[4][2]
                    + second[4][3]
                    + second[4][4]);
            for a in 0..3 {
                for b in a..3 {
                    fgg[a][b][k] =
                        if a == b { diag } else { 0. } + cross * grad_rho[a] * grad_rho[b];
                }
            }
        }
    }

    let inv_vol = 1. / volume;
    let to_rec = |field: &[f64], fft: &mut GridFft| -> Result<Vec<C64>> {
        let buf = reciprocal(crystal, fft, field)?;
        Ok(buf.as_slice().iter().map(|v| *v * inv_vol).collect())
    };

    let f_rr_g = to_rec(&f_rr, &mut fft)?;
    let f_rg_g = match f_rg.as_ref() {
        Some(frg) => Some([
            to_rec(&frg[0], &mut fft)?,
            to_rec(&frg[1], &mut fft)?,
            to_rec(&frg[2], &mut fft)?,
        ]),
        None => None,
    };
    let f_gg_g = match f_gg.as_ref() {
        Some(fgg) => {
            let mut out = Vec::with_capacity(6);
            for a in 0..3 {
                for b in a..3 {
                    out.push(to_rec(&fgg[a][b], &mut fft)?);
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

    let nb = body.len();
    let mut fxc = DMatrix::<C64>::zeros(nb, nb);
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
                    val += C64::new(0., hv[a] - gv[a]) * frg[a][idx];
                }
                for a in 0..3 {
                    for b in 0..3 {
                        val += C64::new(gv[a] * hv[b], 0.) * fgg[sym_idx(a, b)][idx];
                    }
                }
            }
            fxc[(g, h)] = val;
        }
    }
    Ok(fxc)
}
