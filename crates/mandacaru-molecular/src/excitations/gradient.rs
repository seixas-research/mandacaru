//! The energy and analytic nuclear gradient of one excited state of a Kohn-Sham or Hartree-Fock
//! PAW-LCAO molecule, restricted or unrestricted:
//! `E = E_0 + omega`, with `omega` a Tamm-Dancoff or Casida root of [`Response`] or
//! [`Unrestricted`] (adiabatic LDA, PBE, r2SCAN or HSE06, with or without +U; CIS or TDHF).
//!
//! The gradient is the explicit derivative of the Lagrangian (Furche and Ahlrichs, J. Chem. Phys.
//! 117, 7433 (2002), in the spin-orbital form of a closed shell)
//!
//! ```text
//! L = E[D] + omega[C, X] + sum_ia Z_ia F_ia[C] - sum_pq W_pq (C^T S C - 1)_pq,
//! omega = sum Q_vv F_vv - sum Q_oo F_oo + E''[T, T],
//! ```
//!
//! with `U = X + Y`, `V = X - Y` (`U^T V = 1`; Tamm-Dancoff `U = V = X`), `Q_vv = (U^T U + V^T V) / 2`,
//! `Q_oo = (U U^T + V V^T) / 2` and `T` the transition density of `U`: for a density-only kernel
//! `A - B` is the orbital-energy difference, so `omega = [U (A + B) U + V (A - B) V] / 2` is
//! stationary in `U` and `V` at a Casida root, as `X A X` is at a Tamm-Dancoff one.
//!
//! at the converged state, the root's amplitudes `X`, the Z-vector `(A + B) Z = -R` and the
//! energy-weighted density `W` that make it stationary in the orbitals. Its explicit part is the
//! fixed-density gradient `G(D)` of the energy (every term the ground-state force contracts, at
//! fixed raw-AO densities) along two directions: `d/ds G(D + s P)` with the relaxed difference
//! density `P = Delta + Z` and `d^2/dt^2 G(D + t T)` with the transition density `T`. Both are
//! taken exactly: the terms of `G` polynomial in `D` (one-body, Hartree, compensation pairs) are
//! at most quadratic, so `[G(D + P) - G(D - P)] / 2` and `G(D + T) + G(D - T) - 2 G(D)` are their
//! derivatives without truncation; the exchange-correlation terms are contracted with the exact
//! kernel `dv[P]` and the third-order change `d^2 v / dt^2` ([`xc_kernel::second_change`]) passed
//! as the potentials of the same evaluations, which makes the combination exact for them too.
//!
//! A kernel that sees the antisymmetric part of the transition density (exact exchange) has an
//! `A - B` that is not the orbital-energy difference. Its share of `omega` is the second
//! derivative of the energy along the imaginary Hermitian direction `D + t i T'`, with `T'`
//! antisymmetric (`V / 2` occupied-virtual, `-V^T / 2` virtual-occupied). So
//! `omega = sum Q F + d^2 E[T] + d^2 E[i T']`. `Im F1[i T']` adds `2 Im F1_oo V - 2 V Im F1_vv`
//! to `R`, and the matching blocks to `W`. Hartree-Fock (CIS and TDHF) takes its explicit part in
//! one contraction of an effective two-body density in Coulomb forms
//! (`Ground::hartree_fock_explicit`, forms of [`two_body`]: no `m^4` tensor).
//!
//! The spheres' exact one-center Hartree and exchange-correlation remainders
//! ([`crate::sphere_terms`], the molecule's twin of the crystal's) see the density only through
//! each atom's projected matrix, so they enter the same way: their first-order Fock
//! (`Ground::sphere_focks`) is in `F1`, the `t^2` coefficient of their operators along `T` in the
//! third-order term, and the explicit derivative is the bilinear force of a density and a set of
//! operators ([`crate::paw::gradient::sphere_operator_force`]): the density is `D +- P` or
//! `D +- T` and the operators are the reference's plus the first change along the direction (and,
//! along `T`, the second), which `Ground::sphere_direction` forms, so no point functional is ever
//! evaluated at the unphysical `D +- T`. The Hartree remainder is quadratic (its second change is
//! zero); a meta-GGA, a hybrid or a nonlocal correlation keeps the sphere's linear exchange-
//! correlation ([`crate::sphere_terms::MolecularSpheres::xc_linearization`]) and takes the
//! Hartree remainder alone. Imaginary (antisymmetric) directions have no real symmetric part for
//! the sphere to see.
//!
//! DFT+U (Dudarev and Liechtenstein) on a Kohn-Sham reference is quadratic in the shell
//! occupations, so its first-order Fock of a general change and its imaginary Fock are exact by
//! the shell map (`MolecularHubbard::shell_linear`), its third-order change is zero, the
//! symmetric contractions carry its explicit part along `P` and `T`, and its explicit part along
//! `i T'` is `molecular::paw::gradient::hubbard_imaginary_force`.
//!
//! HSE06 adds its short-range exact exchange, whose imaginary Fock is `-a K_sr[T']` on the
//! screened pair factors the response uses, and the spheres' frozen short-range semilocal exchange
//! with its spin polarization (`molecular::paw::SpinTerms`), whose first and second changes enter
//! the first-order Fock and the third-order term. The symmetric contractions carry its semilocal
//! grid part; its exchange along all three directions is one coupled exchange of the directions'
//! pseudo-orbitals (`molecular::paw::Setup::coupled_exchange`) and its spheres are
//! `molecular::paw::Setup::hybrid_sphere_derivative`.
//!
//! r2SCAN sees the orbitals' density gradient and kinetic density (`super::meta`), so its first-
//! and second-order changes carry three potential parts (local, kinetic and flux) and the
//! symmetric contractions take all three. Its kernel sees the antisymmetric transition density
//! through the gauge-invariant `tau~ = tau - |j|^2 / 2n`: the imaginary Fock is the current's
//! (exact), and `d^2 E[i T'] = -sum_s int (v_tau / n) |j_s|^2` is not quadratic, since its weight
//! depends on the ground density. So the third-order change runs along `D + t T + t i T'` at
//! once, the kinetic densities curving by `-|j|^2 / 2n` ([`xc_kernel::second_change_meta`]), and
//! the explicit derivative of the current at fixed weight is [`MolecularIntegrals::action_gradient`]
//! of the actions of `super::meta::current_actions`.
//!
//! Along a scan the root is picked by its index ([`Track::Index`], adiabatic) or by the largest
//! overlap of its transition density with the state of the previous geometry ([`Track::Overlap`],
//! [`followed_excited_state`]), which keeps the state's character where two roots cross.
//!
//! Atomic units: Hartree and Hartree per Bohr.
use super::{invalid, meta, response::mo_samples, two_body, Request, Response, Spin, Unrestricted};
use crate::paw::gradient::{sphere_operator_force, sphere_samples, Occupied, SphereOperators};
use crate::real::MolecularReal;
use crate::variational_gradient::cphf::Hessian;
use crate::{dft, forces::Gradient, paw_forces::Frozen, MeanField, MolecularIntegrals};
use mandacaru_math::{fft::Poisson, gemm::raised_tolerance, linalg::real_eigen};
use mandacaru_math::{Buffer, Result, C64};
use mandacaru_models::realtime;
use mandacaru_models::spin::SpinRep;
use mandacaru_models::Semilocal as Kind;
use mandacaru_models::{xc, xc_kernel, xc_kernel::Kernel};
use mandacaru_paw::pair_leaves::Leaf;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// Two roots closer than this (Hartree) form a multiplet without a single gradient.
const DEGENERATE: f64 = 1e-6;

/// How the root is picked at each new geometry of a scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Track {
    /// The requested index among the roots of the spin symmetry (adiabatic): where two roots
    /// cross, the state followed changes character.
    Index,
    /// The root whose transition density overlaps most with the state followed at the previous
    /// geometry ([`followed_excited_state`]): the state keeps its character through a crossing
    /// and its index may change.
    Overlap,
}
impl Track {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "index" => Ok(Self::Index),
            "overlap" => Ok(Self::Overlap),
            _ => Err(invalid(format!(
                "unknown track {name:?}; expected 'index' or 'overlap'"
            ))),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Index => "index",
            Self::Overlap => "overlap",
        }
    }
}

/// The state a scan follows into its next geometry: its root and its symmetrized transition
/// densities (`X + Y`, one per spin channel of the reference) in the nonorthogonal atomic basis,
/// whose functions move with their atoms, so the matrices of two neighboring geometries are
/// compared element by element.
#[derive(Clone, Debug)]
pub struct Followed<R = f64> {
    pub root: usize,
    pub transition: Vec<DMatrix<R>>,
}

/// `|<A, B>| / (|A| |B|)` with `<A, B> = sum_s tr(A_s S B_s S)` for symmetric `A_s`, `B_s` (the
/// spin channels) and the overlap `S`: the overlap of two transition densities in the metric of
/// the current geometry's basis.
fn transition_overlap<R: MolecularReal>(s: &DMatrix<R>, a: &[DMatrix<R>], b: &[DMatrix<R>]) -> R {
    let inner = |x: &[DMatrix<R>], y: &[DMatrix<R>]| {
        x.iter()
            .zip(y)
            .map(|(x, y)| (x * s).component_mul(&(s * y)).sum())
            .sum::<R>()
    };
    let norm = (inner(a, a) * inner(b, b)).sqrt();
    if norm > R::ZERO {
        inner(a, b).mag() / norm
    } else {
        R::ZERO
    }
}

/// One excited state: its energy, excitation energy and gradient, in the scalar `R` of the
/// calculation.
pub struct ExcitedState<R: MolecularReal = f64> {
    /// The root (0-based, ascending) and its spin symmetry.
    pub root: usize,
    pub spin: Spin,
    /// `omega`, Hartree.
    pub excitation: R,
    /// `E_0 + omega` with the ion-ion repulsion, Hartree (the excited state's total energy).
    pub energy: R,
    /// `dE / dR`, Hartree per Bohr, three per atom.
    pub gradient: Gradient<R>,
    /// Its parts (three per atom each): the ground-state gradient, the relaxed difference
    /// density's, the transition density's and the excitation's overlap term.
    pub parts: Vec<(&'static str, Vec<R>)>,
    /// The relaxed difference density `Delta + Z` of both spins in the orthonormal frame: the
    /// change of the one-particle density from the reference to the excited state.
    pub relaxed: DMatrix<R>,
    /// The transition density `T` of each spin and the excitation's energy-weighted density
    /// `W` (both spins), in the orthonormal frame: the directions of the explicit derivative.
    pub transition: [DMatrix<R>; 2],
    pub energy_weighted: DMatrix<R>,
    /// The distance to the nearest other root of the solve, Hartree.
    pub separation: R,
    /// The Z-vector's final residual norm (relative to its right-hand side) and iterations.
    pub z_residual: R,
    pub z_iterations: usize,
    /// The root's residual norm from the excitation solver.
    pub root_residual: R,
    /// The state as the next geometry of a scan follows it.
    pub followed: Followed<R>,
    /// The overlap with the previous geometry's state that picked this root
    /// ([`followed_excited_state`]), between 0 and 1; `None` for a root picked by index.
    pub overlap: Option<R>,
}

/// One spin's canonical orbitals of the reference: a closed shell has one for both spins.
struct Channel<R: MolecularReal> {
    o: usize,
    energies: Vec<R>,
    /// Canonical orbitals in the orthonormal frame and in the raw atomic basis (columns).
    frame: DMatrix<R>,
    raw: DMatrix<R>,
    /// The canonical orbitals on the grid, `[orbital][point]` (Kohn-Sham only).
    samples: Option<Buffer<R>>,
    /// Their grid gradients, `[axis][orbital][point]` (a meta-GGA only).
    gradients: Option<Buffer<R>>,
    /// The PAW compensation pair factors `C^T B C` (their weights are `Ground::weights`).
    pairs: Vec<DMatrix<R>>,
    /// Hartree-Fock: the Coulomb pair factors `C^T L^P C` of the response's integrals (their
    /// weights are `Ground::factor_weights`); a one-center leaf stays an atom's rotated frame
    /// and its core.
    factors: Vec<Leaf>,
}

/// The energy model whose excited state is differentiated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Model {
    /// Kohn-Sham with a semilocal kernel (`"lda"`, `"pbe"`, the semilocal part of `"hse06"`,
    /// whose screened exact exchange is [`Hybrid`], or the meta-GGA `"r2scan"`).
    Semilocal(Kind),
    /// Hartree-Fock (CIS and TDHF): exact exchange, the one part of its kernel that sees the
    /// imaginary (antisymmetric) transition density.
    HartreeFock,
    /// A spinor Kohn-Sham reference with LDA or PBE ([`super::spinor::gradient`]).
    Spinor,
}

/// A Kohn-Sham reference's semilocal kernel and ground-state XC potentials.
struct Semilocal<R: MolecularReal> {
    /// The densities the XC kernel sees (valence plus half the smooth core per spin).
    kernel_density: Buffer<R>,
    /// The density-only kernel (LDA, PBE, HSE06's semilocal part); `None` for a meta-GGA.
    kernel: Option<Kernel<R>>,
    /// A meta-GGA's ground fields, kernel and current-density weights.
    meta: Option<meta::MetaGround<R>>,
    /// The rVV10 nonlocal correlation reference, when the functional carries it.
    nonlocal: Option<mandacaru_models::nonlocal::Reference>,
    kind: Kind,
    relativistic: bool,
    /// The ground-state XC potentials of both spins: `[spin][point]`, or for a meta-GGA
    /// `[local 2n | tau 2n | flux 6n]` (the packing of every potential change here).
    potentials: Buffer<R>,
    /// The Kohn-Sham Fock matrices in the orthonormal frame (per spin).
    pub(crate) focks: Vec<DMatrix<R>>,
    /// The isolated Poisson solver reused across [`Ground::fock1`] calls.
    poisson: std::cell::RefCell<Poisson<R>>,
}

/// A screened hybrid's exact exchange and spheres, in the canonical orbitals of the reference.
struct Hybrid<R: MolecularReal> {
    omega: f64,
    fraction: R,
    /// The screened pair factors `C^T L^P C` of each channel (their weights are `weights`): the
    /// short-range exchange with its compensation and one-center pieces, as the response has it.
    factors: Vec<Vec<Leaf>>,
    weights: Vec<R>,
    /// The spheres' spin terms, their polarization kernels at the reference and its spin
    /// densities (orthonormal frame), in the scalar of the calculation.
    spheres: Option<(
        crate::paw::SpinTerms,
        crate::paw::SphereKernels<R>,
        [DMatrix<R>; 2],
    )>,
}

/// The reference the spheres' remainders ([`crate::sphere_terms`]) are differentiated at: the
/// functional and the two spins' densities (orthonormal frame; a closed shell's is held twice).
struct SphereGround<R: MolecularReal> {
    functional: String,
    densities: [DMatrix<Complex<R>>; 2],
}

/// The spheres' operators of every atom and spin at a density, or one of their changes along a
/// direction ([`Ground::sphere_value`], [`Ground::sphere_direction`]).
pub(crate) type SphereOps<R> = SphereOperators<R>;

/// `sum_i c_i ops_i`: the operators of a shifted density, from the reference's and the changes along
/// the direction.
pub(crate) fn combine_ops<R: MolecularReal>(terms: &[(R, &SphereOps<R>)]) -> SphereOps<R> {
    let (_, first) = terms[0];
    let mut out: SphereOps<R> = first
        .iter()
        .map(|atom| {
            atom.iter()
                .map(|m| DMatrix::zeros(m.nrows(), m.ncols()))
                .collect()
        })
        .collect();
    for (weight, ops) in terms {
        for (o, p) in out.iter_mut().zip(ops.iter()) {
            for (o, p) in o.iter_mut().zip(p) {
                *o += p * *weight;
            }
        }
    }
    out
}

/// The ground-state pieces the Lagrangian reuses, in the canonical orbitals of the reference.
pub(crate) struct Ground<'a, R: MolecularReal = f64> {
    integrals: &'a MolecularIntegrals<R>,
    m: usize,
    /// One channel (closed shell) or alpha and beta (unrestricted).
    channels: Vec<Channel<R>>,
    /// Kohn-Sham only.
    semilocal: Option<Semilocal<R>>,
    /// HSE06 only.
    hybrid: Option<Hybrid<R>>,
    /// The spheres' exact Hartree and exchange-correlation remainders at the reference
    /// (Kohn-Sham, molecules whose setup carries them).
    spheres: Option<SphereGround<R>>,
    /// The derivative samples of the projections, formed on the first sphere force.
    sphere_samples: std::cell::OnceCell<Vec<[DMatrix<R>; 3]>>,
    /// The spheres' exchange-correlation Hessians at the reference, formed on the first kernel
    /// application of a response solve.
    sphere_hessians: crate::sphere_terms::SphereHessians<R>,
    /// The weights of the PAW compensation pair factors (Kohn-Sham).
    weights: Vec<R>,
    /// The weights of the Coulomb pair factors (Hartree-Fock).
    factor_weights: Vec<f64>,
}

/// The XC potentials of `terms` packed as [`Semilocal::potentials`]: `[spin][point]`, or with
/// `meta` the local, kinetic and flux parts in turn.
fn packed<R: MolecularReal>(
    ctx: &mandacaru_math::Context,
    terms: &xc::Xc<R>,
    meta: bool,
) -> Result<Buffer<R>> {
    if !meta {
        return ctx.copy_slice(terms.potentials.as_slice());
    }
    let (Some(tau), Some(flux)) = (&terms.tau_potentials, &terms.gradient_potentials) else {
        return Err(invalid(
            "a meta-GGA evaluation returned no kinetic or flux potential",
        ));
    };
    let parts = [terms.potentials.as_slice(), tau.as_slice(), flux.as_slice()];
    ctx.copy_slice(&parts.concat())
}

/// Why `reference` has no excited-state gradient here, if it has none.
pub(crate) fn check<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
) -> Result<Model> {
    let unsupported = |what: &str| Err(mandacaru_math::Error::Unsupported(what.into()));
    if integrals.atomic.is_some() {
        if request.coupling != realtime::Kernel::Adiabatic {
            return Err(invalid(
                "excited-state forces follow the adiabatic kernel of the functional (kernel='adiabatic')",
            ));
        }
        if reference.method == SpinRep::Spinor {
            return super::spinor::atomic_gradient::check(integrals, reference)
                .map(|()| Model::Spinor);
        }
        return atomic::check_atomic(integrals, reference).map(Model::Semilocal);
    }
    if integrals.paw_setup.is_none() {
        return unsupported(
            "excited-state forces need a PAW-LCAO basis (the analytic force contraction of the ground state)",
        );
    }
    if request.coupling != realtime::Kernel::Adiabatic {
        return Err(invalid(
            "excited-state forces follow the adiabatic kernel of the functional (kernel='adiabatic')",
        ));
    }
    let Some(name) = reference.functional.as_deref() else {
        if integrals
            .corrections
            .as_ref()
            .is_some_and(|c| c.hubbard.is_some())
        {
            return unsupported(
                "Hartree-Fock excited-state forces with hubbard_u are not implemented (the ground-state Hartree-Fock gradient has no +U term)",
            );
        }
        if reference.method == SpinRep::Spinor {
            integrals.require_hartree_fock_core()?;
            return Ok(Model::Spinor);
        }
        return Ok(Model::HartreeFock);
    };
    integrals.require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::Excitation)?;
    let definition = mandacaru_models::functional(name)?;
    if reference.method == SpinRep::Spinor {
        return match definition.semilocal {
            Kind::Lda | Kind::Pbe | Kind::RegPbe | Kind::R2scan | Kind::Hse06 => Ok(Model::Spinor),
            _ => unsupported(
                "excited-state forces of a spinor reference are implemented for xc='lda', xc='pbe', xc='pbe+rvv10', xc='r2scan', and xc='r2scan+rvv10'",
            ),
        };
    }
    match definition.semilocal {
        Kind::Pbe | Kind::RegPbe | Kind::R2scan => Ok(Model::Semilocal(definition.semilocal)),
        Kind::Lda | Kind::Hse06 if definition.nonlocal_b.is_none() => {
            Ok(Model::Semilocal(definition.semilocal))
        }
        _ => unsupported(
            "excited-state forces are implemented for Hartree-Fock, xc='lda', xc='pbe', xc='pbe+rvv10', xc='hse06', xc='r2scan', and xc='r2scan+rvv10'",
        ),
    }
}

/// The occupied-orbital entries of symmetric matrices `(x, raw, spin, energy_weighted)`: the
/// eigenvectors of each (carried to the raw atomic basis by `raw`) with their eigenvalues as
/// signed weights, in the density role or, with `energy_weighted`, the overlap term's.
pub(super) fn signed_orbitals<R: MolecularReal>(
    matrices: &[(&DMatrix<R>, &DMatrix<R>, usize, bool)],
) -> Result<Vec<Occupied<R>>> {
    let mut orbitals = Vec::new();
    let half = R::constant(0.5);
    let cutoff = raised_tolerance::<R>(1e-14, 16);
    for &(matrix, raw, spin, energy_role) in matrices {
        let (values, vectors) = real_eigen((matrix + matrix.transpose()) * half)?;
        let largest = values.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
        for (j, &value) in values.iter().enumerate() {
            if value.mag() <= cutoff * largest {
                continue;
            }
            orbitals.push(Occupied {
                spin,
                weight: if energy_role { R::ZERO } else { value },
                energy: R::ZERO,
                w_weight: if energy_role { value } else { R::ZERO },
                ao: (raw * vectors.column(j)).iter().copied().collect(),
            });
        }
    }
    Ok(orbitals)
}

/// The ground-state force contraction at given spin densities: `valence` (`[spin][point]`, as
/// they are, unfloored) and the symmetric matrices `(x, raw, spin, energy_weighted)` (in the
/// basis whose functions are the columns of `raw` over the raw atomic basis; a density, or with
/// `energy_weighted` an energy-weighted density of the overlap term), with the XC potentials `v`
/// (`[spin][point]`, a meta-GGA's kinetic and flux parts after them) in the exchange-correlation
/// terms. Both spins are always given: the flag gives +U its two occupations (it reaches nothing
/// else without a hybrid's exchange). `hubbard` contracts the collinear +U projections of those
/// two occupations; a spinor caller turns it off and adds the spinor +U term of its full density.
pub(super) fn frozen_contraction<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    setup: &crate::paw::Setup,
    valence: Buffer<R>,
    matrices: &[(&DMatrix<R>, &DMatrix<R>, usize, bool)],
    v: Option<&[R]>,
    hubbard: bool,
) -> Result<Gradient<R>> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let mut poisson = Poisson::<R>::isolated(ctx, &integrals.grid)?;
    let mut source = ctx.allocate::<Complex<R>>(n)?;
    let mut solved = ctx.allocate::<Complex<R>>(n)?;
    for k in 0..n {
        source.as_mut_slice()[k] =
            Complex::new(valence.as_slice()[k] + valence.as_slice()[n + k], R::ZERO);
    }
    poisson.solve_into(source.as_slice(), solved.as_mut_slice())?;
    let mut hartree = ctx.allocate::<R>(n)?;
    for (to, from) in hartree.as_mut_slice().iter_mut().zip(solved.as_slice()) {
        *to = from.re;
    }
    // The contraction below holds the grid actions of every orbital: the solver and its work
    // arrays are not needed past the Hartree potential.
    drop((poisson, source, solved));
    let orbitals = signed_orbitals(matrices)?;
    let frozen = Frozen {
        functional: None,
        unrestricted: true,
        hf: v.is_none(),
        valence,
        hartree,
        xc: v
            .map(|v| -> Result<xc::Xc<R>> {
                Ok(xc::Xc {
                    energy: R::ZERO,
                    potentials: ctx.copy_slice(&v[..2 * n])?,
                    tau_potentials: (v.len() > 2 * n)
                        .then(|| ctx.copy_slice(&v[2 * n..4 * n]))
                        .transpose()?,
                    gradient_potentials: (v.len() > 2 * n)
                        .then(|| ctx.copy_slice(&v[4 * n..]))
                        .transpose()?,
                })
            })
            .transpose()?,
        orbitals,
        stationarity: 0.,
        exact_exchange: false,
        hubbard,
    };
    integrals.contract_frozen(frozen, setup)
}

impl<'a, R: MolecularReal> Ground<'a, R> {
    /// The pieces of a closed shell, in the canonical orbitals of its singlet response.
    pub(crate) fn closed(
        integrals: &'a MolecularIntegrals<R>,
        reference: &MeanField<R>,
        model: Model,
    ) -> Result<Self> {
        let singlet = Response::new(
            integrals,
            reference,
            Spin::Singlet,
            realtime::Kernel::Adiabatic,
        )?;
        let channel = (
            singlet.occupied(),
            singlet.orbital_energies().to_vec(),
            singlet.orbitals().clone(),
        );
        Self::new(integrals, reference, vec![channel], model)
    }
    /// `channels`: the occupied count, orbital energies and orthonormal-frame orbitals of one
    /// spin (closed shell) or of alpha and beta.
    pub(crate) fn new(
        integrals: &'a MolecularIntegrals<R>,
        reference: &MeanField<R>,
        channels: Vec<(usize, Vec<R>, DMatrix<R>)>,
        model: Model,
    ) -> Result<Self> {
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
        let mut screened = None;
        let mut sphere_functional = None;
        let semilocal = match model {
            Model::Semilocal(kind) => {
                let functional = reference.functional.as_deref().unwrap_or(kind.name());
                sphere_functional = Some(functional.to_string());
                let screening = integrals.screening(functional)?;
                // A meta-GGA's Fock matrix needs the orbital gradients, as in the SCF.
                let orbital_gradients = if mandacaru_models::functional(functional)?.requires_tau {
                    Some(dft::orbital_gradients(integrals)?)
                } else {
                    None
                };
                let (focks, fields, _, _) = dft::response_with_shared(
                    integrals,
                    &reference.densities,
                    functional,
                    orbital_gradients.as_ref(),
                    screening.as_ref(),
                )?;
                screened =
                    screening.zip(mandacaru_models::functional(functional)?.screened_exchange);
                let mut kernel_density = ctx.copy_slice(fields.valence.as_slice())?;
                if let Some(paw) = paw {
                    for s in 0..2 {
                        for k in 0..n {
                            kernel_density.as_mut_slice()[s * n + k] +=
                                R::constant(0.5 * paw.core.as_slice()[k]);
                        }
                    }
                }
                // The SCF's potential takes the relativistic exchange factor for LDA and PBE only.
                let relativistic =
                    paw.is_some_and(|p| p.relativistic_exchange) && kind.relativistic_exchange();
                let (kernel, meta) = if kind.meta() {
                    let ground = meta::MetaGround::new(
                        integrals,
                        functional,
                        &reference.densities,
                        fields.valence.as_slice(),
                    )?;
                    (None, Some(ground))
                } else {
                    let kernel = Kernel::new(
                        ctx,
                        &integrals.grid,
                        kernel_density.as_slice(),
                        kind,
                        relativistic,
                    )?;
                    (Some(kernel), None)
                };
                let nonlocal = mandacaru_models::functional(functional)?
                    .nonlocal_b
                    .map(|b| {
                        super::lane::nonlocal_reference(
                            integrals,
                            fields.valence.as_slice(),
                            paw.map(|p| p.core.as_slice()),
                            b,
                        )
                    })
                    .transpose()?;
                Some(Semilocal {
                    potentials: packed(ctx, &fields.terms, meta.is_some())?,
                    focks: focks.into_iter().map(|f| f.map(|z| z.re)).collect(),
                    kernel_density,
                    kernel,
                    meta,
                    nonlocal,
                    kind,
                    relativistic,
                    poisson: std::cell::RefCell::new(Poisson::isolated(ctx, &integrals.grid)?),
                })
            }
            Model::HartreeFock => None,
            Model::Spinor => {
                return Err(invalid("a spinor reference has no collinear ground pieces"));
            }
        };
        // Hartree-Fock: the pair factors of the integrals the response's Hessian uses.
        let hartree_fock_eri = if model == Model::HartreeFock {
            Some(R::whole_eri(integrals)?)
        } else {
            None
        };
        let factor_weights = match &hartree_fock_eri {
            Some(eri) => super::response::factor_weights(eri)?,
            None => vec![],
        };
        let channels = channels
            .into_iter()
            .map(|(o, energies, frame)| {
                let ks = semilocal.is_some();
                let meta = semilocal.as_ref().is_some_and(|s| s.meta.is_some());
                let pairs = match paw {
                    Some(paw) if ks => paw
                        .pairs
                        .dense()
                        .map(|(_, b)| frame.transpose() * b.map(R::constant) * &frame)
                        .collect(),
                    _ => vec![],
                };
                Ok(Channel {
                    o,
                    energies,
                    raw: &integrals.lowdin * &frame,
                    samples: if ks {
                        Some(mo_samples(integrals, &frame)?)
                    } else {
                        None
                    },
                    gradients: if meta {
                        Some(meta::gradient_samples(integrals, &frame)?)
                    } else {
                        None
                    },
                    factors: match &hartree_fock_eri {
                        Some(eri) => super::response::rotated_factors(eri, &frame)?,
                        None => vec![],
                    },
                    frame,
                    pairs,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let hybrid = match screened {
            Some((screening, (omega, _))) => {
                let weights = super::response::factor_weights(&screening.eri)?;
                let factors = channels
                    .iter()
                    .map(|c| super::response::rotated_factors(&screening.eri, &c.frame))
                    .collect::<Result<Vec<_>>>()?;
                let spheres = match screening.spin {
                    Some(terms) => {
                        let ground = [0, 1].map(|s| {
                            let c = &channels[s.min(channels.len() - 1)];
                            c.frame.columns(0, c.o) * c.frame.columns(0, c.o).transpose()
                        });
                        let kernels = terms.polarization_kernel(ctx, &ground[0], &ground[1])?;
                        Some((terms, kernels, ground))
                    }
                    None => None,
                };
                Some(Hybrid {
                    omega,
                    fraction: R::constant(screening.fraction),
                    factors,
                    weights: weights.into_iter().map(R::constant).collect(),
                    spheres,
                })
            }
            None => None,
        };
        let spheres = sphere_functional
            .filter(|_| {
                integrals
                    .corrections
                    .as_ref()
                    .is_some_and(|c| c.spheres.is_some())
            })
            .map(|functional| {
                let d = &reference.densities;
                SphereGround {
                    functional,
                    densities: [d[0].clone(), d.get(1).unwrap_or(&d[0]).clone()],
                }
            });
        Ok(Self {
            integrals,
            m: integrals.m(),
            hybrid,
            spheres,
            sphere_samples: std::cell::OnceCell::new(),
            sphere_hessians: crate::sphere_terms::SphereHessians::new(
                integrals
                    .corrections
                    .as_ref()
                    .and_then(|c| c.spheres.as_ref())
                    .map_or(0, |s| s.len()),
            ),
            channels,
            weights: match paw {
                Some(paw) if semilocal.is_some() => paw.pairs.weights().map(R::constant).collect(),
                _ => vec![],
            },
            semilocal,
            factor_weights,
        })
    }
    /// The orthonormal-frame spin matrices of the canonical-orbital matrices `x`: `C x C^T`.
    fn framed(&self, x: [&DMatrix<R>; 2]) -> [DMatrix<Complex<R>>; 2] {
        [0, 1].map(|s| {
            let c = &self.channel(s).frame;
            (c * x[s] * c.transpose()).map(|z| Complex::new(z, R::ZERO))
        })
    }
    /// The spheres of the molecule, when the reference carries their remainders.
    fn spheres(&self) -> Option<(&crate::sphere_terms::MolecularSpheres, &SphereGround<R>)> {
        let ground = self.spheres.as_ref()?;
        let spheres = self.integrals.corrections.as_ref()?.spheres.as_ref()?;
        Some((spheres, ground))
    }
    /// The spheres' operators at the reference density: `O_s = dE/dP_s` of every atom and spin
    /// (projector layout). `None` without the remainders.
    pub(crate) fn sphere_value(&self) -> Result<Option<SphereOps<R>>> {
        let Some((spheres, ground)) = self.spheres() else {
            return Ok(None);
        };
        self.sphere_operators_at(spheres, &ground.functional, &ground.densities)
            .map(Some)
    }
    /// The operators of the spin densities `d` (orthonormal frame).
    fn sphere_operators_at(
        &self,
        spheres: &crate::sphere_terms::MolecularSpheres,
        functional: &str,
        d: &[DMatrix<Complex<R>>; 2],
    ) -> Result<SphereOps<R>> {
        (0..spheres.len())
            .map(|atom| {
                let p = [0, 1].map(|s| spheres.project_real(atom, &d[s]));
                Ok(spheres
                    .atom(&self.integrals.context, functional, atom, &p)?
                    .operators)
            })
            .collect()
    }
    /// The first and second change (`t` and `t^2` coefficient) of the spheres' operators at the
    /// reference along the symmetric canonical-orbital directions `x`: per atom and spin, in the
    /// projector layout. The second is formed only with `second`. `None` without the remainders.
    pub(crate) fn sphere_direction(
        &self,
        x: [&DMatrix<R>; 2],
        second: bool,
    ) -> Result<Option<(SphereOps<R>, SphereOps<R>)>> {
        let Some((spheres, ground)) = self.spheres() else {
            return Ok(None);
        };
        let delta = self.framed(x);
        let (mut first, mut twice): (SphereOps<R>, SphereOps<R>) = (vec![], vec![]);
        for atom in 0..spheres.len() {
            let p = [0, 1].map(|s| spheres.project_real(atom, &ground.densities[s]));
            let dp = [0, 1].map(|s| spheres.project_real(atom, &delta[s]));
            let change = spheres.atom_change(
                &self.integrals.context,
                &ground.functional,
                true,
                second,
                atom,
                &p,
                &dp,
                None,
            )?;
            first.push(change.first);
            twice.push(change.second);
        }
        Ok(Some((first, twice)))
    }
    /// The spheres' Fock change `F1[x]` (canonical orbitals, per spin) of the symmetric
    /// canonical-orbital directions `x`, and with `second` half the second change of their
    /// operators along `x` (the `t^2` coefficient). `None` without the remainders.
    #[allow(clippy::type_complexity)]
    fn sphere_focks(
        &self,
        x: [&DMatrix<R>; 2],
        second: bool,
    ) -> Result<Option<([DMatrix<R>; 2], [DMatrix<R>; 2])>> {
        let Some((spheres, ground)) = self.spheres() else {
            return Ok(None);
        };
        let (first, twice) = spheres.changes_with(
            &self.integrals.context,
            &ground.functional,
            true,
            second,
            &ground.densities,
            &self.framed(x),
            Some(&self.sphere_hessians),
        )?;
        let back = |f: &[DMatrix<Complex<R>>; 2]| -> [DMatrix<R>; 2] {
            [0, 1].map(|s| {
                let c = &self.channel(s).frame;
                c.transpose() * f[s].map(|z| z.re) * c
            })
        };
        Ok(Some((back(&first), back(&twice))))
    }
    /// The channel of spin `s`.
    fn channel(&self, s: usize) -> &Channel<R> {
        &self.channels[s.min(self.channels.len() - 1)]
    }
    fn points(&self) -> usize {
        self.integrals.grid.index.points()
    }
    fn semilocal(&self) -> Result<&Semilocal<R>> {
        self.semilocal
            .as_ref()
            .ok_or_else(|| invalid("a Hartree-Fock reference has no semilocal kernel"))
    }
    /// `sum_P w_P [c_P L^P_s - L^P_s V_s L^P_s]` of the spin changes `v` (canonical-orbital
    /// matrices, general): Hartree-Fock's first-order Fock `J - K` (with `coulomb`) or its
    /// exchange `-K` alone. Exact: the Fock matrix is linear in the density.
    fn exchange_fock(&self, v: [&DMatrix<R>; 2], coulomb: bool) -> [DMatrix<R>; 2] {
        let m = self.m;
        let mut out = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
        for (p, &w) in self.factor_weights.iter().enumerate() {
            let w = R::constant(w);
            let l = [0, 1].map(|s| self.channel(s).factors[p].view());
            let charge = if coulomb {
                l[0].dot(v[0]) + l[1].dot(v[1])
            } else {
                R::ZERO
            };
            for s in 0..2 {
                l[s].add_scaled(&mut out[s], w * charge);
                l[s].add_conjugate(v[s], &mut out[s], -w);
            }
        }
        out
    }
    /// The +U first-order Fock of the spin changes `v` (canonical-orbital matrices, general):
    /// `q_s V'_s q_s^T` with `q_s = C_s^T Q` and `V'_s` the potential change of the occupation
    /// change `q_s^T v_s q_s`, real (`imaginary = false`) or the imaginary part along `i v`
    /// (`v` antisymmetric). Exact: the energy is quadratic in the occupations. `None` without
    /// +U.
    fn hubbard_fock(
        &self,
        v: [&DMatrix<R>; 2],
        imaginary: bool,
    ) -> Result<Option<[DMatrix<R>; 2]>> {
        let Some(hubbard) = self
            .integrals
            .corrections
            .as_ref()
            .and_then(|c| c.hubbard.as_ref())
        else {
            return Ok(None);
        };
        let m = self.m;
        let mut out = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
        for shell in &hubbard.shells {
            let shell_q = shell.q.map(R::constant);
            let q = [0, 1].map(|s| self.channel(s).frame.transpose() * &shell_q);
            let changes: Vec<DMatrix<Complex<R>>> = (0..2)
                .map(|s| {
                    let mut change = q[s].transpose() * v[s] * &q[s];
                    // `q^T v q` of an antisymmetric `v` is antisymmetric; in float32 its rounding
                    // (a diagonal of a few roundings of `|q|^2 |v|`) can pass the Hermitian
                    // test of the occupation change `i q^T v q`, so its antisymmetric part is
                    // taken, which drops only rounding. Float64 keeps the product as it is.
                    if imaginary && R::TOLERANCE_UNIT > R::ZERO {
                        change = (&change - change.transpose()) * R::constant(0.5);
                    }
                    change.map(|x| {
                        if imaginary {
                            Complex::new(R::ZERO, x)
                        } else {
                            Complex::new(x, R::ZERO)
                        }
                    })
                })
                .collect();
            let potentials = hubbard.shell_linear(&self.integrals.context, shell, &changes)?;
            for s in 0..2 {
                let part = potentials[s].map(|z| if imaginary { z.im } else { z.re });
                out[s] += &q[s] * part * q[s].transpose();
            }
        }
        Ok(Some(out))
    }
    /// `Im F1_s[i V]` of the antisymmetric spin changes `v` (canonical orbitals): the
    /// first-order Fock of the imaginary Hermitian direction `D + i V`, the antisymmetric
    /// (`A - B`) channel of the kernel: Hartree-Fock's exchange, or the +U map, a hybrid's
    /// screened exchange and a meta-GGA's current-density term of a Kohn-Sham reference. `None`
    /// for a density-only kernel, whose density, Hartree and XC potentials do not see an
    /// imaginary change.
    fn imaginary_fock(&self, v: [&DMatrix<R>; 2]) -> Result<Option<[DMatrix<R>; 2]>> {
        if self.semilocal.is_none() {
            return Ok(Some(self.exchange_fock(v, false)));
        }
        let parts = [
            self.hubbard_fock(v, true)?,
            self.screened_fock(v)?,
            self.current_fock(v)?,
        ];
        Ok(parts
            .into_iter()
            .flatten()
            .reduce(|a, b| [&a[0] + &b[0], &a[1] + &b[1]]))
    }
    /// A meta-GGA's paramagnetic current `j_s` (`[axis][point]`) of the antisymmetric spin change
    /// `v` (canonical orbitals) of spin `s`: `D + i v` carries it.
    fn current(&self, s: usize, v: &DMatrix<R>) -> Result<Buffer<R>> {
        let (n, m) = (self.points(), self.m);
        let mut out = self.integrals.context.allocate::<R>(3 * n)?;
        meta::current(
            self.samples(s)?,
            self.gradients(s)?,
            n,
            m,
            v,
            out.as_mut_slice(),
        )?;
        Ok(out)
    }
    /// `Im F1_s[i V]` of a meta-GGA's gauge-invariant kinetic density `tau~ = tau - |j|^2 / 2n`
    /// (`molecular::dft`'s complex path): `sum_r (v_tau / 2 n) j[V] . (phi_p grad phi_q - phi_q
    /// grad phi_p) dv`, exact (the current is linear in `Im D`, its weight the ground state's).
    /// `None` without a meta-GGA.
    fn current_fock(&self, v: [&DMatrix<R>; 2]) -> Result<Option<[DMatrix<R>; 2]>> {
        let Some(ground) = self.semilocal.as_ref().and_then(|s| s.meta.as_ref()) else {
            return Ok(None);
        };
        let (n, m) = (self.points(), self.m);
        let dv = R::constant(self.integrals.grid.index.dv());
        let half = R::constant(0.5);
        let mut out = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
        for (s, f) in out.iter_mut().enumerate() {
            let mut field = self.current(s, v[s])?;
            let w = &ground.weights.as_slice()[s * n..(s + 1) * n];
            for (k, value) in field.as_mut_slice().iter_mut().enumerate() {
                *value *= half * w[k % n];
            }
            *f = meta::current_fock(
                self.samples(s)?,
                self.gradients(s)?,
                n,
                m,
                field.as_slice(),
                dv,
            )?;
        }
        Ok(Some(out))
    }
    /// The explicit derivative of a meta-GGA's `d^2 E / dt^2 = -sum_s int (v_tau / n) |j_s|^2`
    /// along `D + t i V` (`v` antisymmetric, canonical orbitals) through its current at fixed
    /// `v_tau / n`: `int u . dj`, `u = -2 (v_tau / n) j`. The weight's own derivative is the
    /// curvature `tau2` of [`Self::second`], contracted with the symmetric directions. `None`
    /// without a meta-GGA.
    fn current_force(&self, v: [&DMatrix<R>; 2]) -> Result<Option<Vec<R>>> {
        let Some(ground) = self.semilocal.as_ref().and_then(|s| s.meta.as_ref()) else {
            return Ok(None);
        };
        let (n, m) = (self.points(), self.m);
        let mut total = vec![R::ZERO; 3 * self.integrals.geometry.numbers().len()];
        let minus_two = R::constant(-2.);
        for (s, v) in v.iter().enumerate() {
            let mut u = self.current(s, v)?;
            let w = &ground.weights.as_slice()[s * n..(s + 1) * n];
            for (k, value) in u.as_mut_slice().iter_mut().enumerate() {
                *value *= minus_two * w[k % n];
            }
            let actions = meta::current_actions(
                self.integrals,
                self.samples(s)?,
                self.gradients(s)?,
                m,
                v,
                u.as_slice(),
            )?;
            let raw = &self.channel(s).raw;
            let orbitals: Vec<Vec<R>> = (0..m)
                .map(|p| raw.column(p).iter().copied().collect())
                .collect();
            let force = self
                .integrals
                .action_gradient(&orbitals, actions.as_slice())?;
            for (t, f) in total.iter_mut().zip(force) {
                *t += f;
            }
        }
        Ok(Some(total))
    }
    /// A screened hybrid's exchange Fock `-a sum_P w_P L^P_s V_s L^P_s` of the spin changes `v`
    /// (canonical orbitals, general): its first-order Fock of a real change and the imaginary
    /// part of its Fock along `i v` (`v` antisymmetric) alike, the exchange being linear in the
    /// density. `None` without a hybrid.
    fn screened_fock(&self, v: [&DMatrix<R>; 2]) -> Result<Option<[DMatrix<R>; 2]>> {
        let Some(hybrid) = &self.hybrid else {
            return Ok(None);
        };
        let m = self.m;
        let mut out = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
        for (s, f) in out.iter_mut().enumerate() {
            let factors = &hybrid.factors[s.min(hybrid.factors.len() - 1)];
            for (l, &w) in factors.iter().zip(&hybrid.weights) {
                l.view().add_conjugate(v[s], f, -(w * hybrid.fraction));
            }
        }
        Ok(Some(out))
    }
    /// The second derivative of a screened hybrid's spheres' Fock matrices along the symmetric
    /// spin changes `t` (canonical orbitals): `-a` times twice the polarization's second change
    /// (its exchange is quadratic, its frozen one-body term linear). `None` without spheres.
    fn hybrid_second(&self, t: [&DMatrix<R>; 2]) -> Result<Option<[DMatrix<R>; 2]>> {
        let Some((hybrid, (terms, _, ground))) = self
            .hybrid
            .as_ref()
            .and_then(|h| h.spheres.as_ref().map(|s| (h, s)))
        else {
            return Ok(None);
        };
        let frame = [0, 1].map(|s| {
            let c = &self.channel(s).frame;
            c * t[s] * c.transpose()
        });
        let second =
            terms.polarization_second_change(&ground[0], &ground[1], &frame[0], &frame[1])?;
        Ok(Some([0, 1].map(|s| {
            let c = &self.channel(s).frame;
            c.transpose() * &second[s] * c * (R::constant(-2.) * hybrid.fraction)
        })))
    }
    /// `n(r) = sum_pq V_pq phi_p(r) phi_q(r)` of a symmetric orbital matrix of spin `s`.
    fn density(&self, s: usize, v: &DMatrix<R>, out: &mut [R]) -> Result<()> {
        let (n, m) = (self.points(), self.m);
        let phi = self.samples(s)?;
        for (k, value) in out.iter_mut().enumerate().take(n) {
            let mut sum = R::ZERO;
            for p in 0..m {
                let a = phi[p * n + k];
                if a == R::ZERO {
                    continue;
                }
                let mut row = R::ZERO;
                for q in 0..m {
                    row += v[(p, q)] * phi[q * n + k];
                }
                sum += a * row;
            }
            *value = sum;
        }
        Ok(())
    }
    /// The canonical orbitals of spin `s` on the grid (Kohn-Sham).
    fn samples(&self, s: usize) -> Result<&[R]> {
        Ok(self
            .channel(s)
            .samples
            .as_ref()
            .ok_or_else(|| invalid("a Hartree-Fock reference has no grid orbitals"))?
            .as_slice())
    }
    /// The grid gradients of the canonical orbitals of spin `s` (a meta-GGA).
    fn gradients(&self, s: usize) -> Result<&[R]> {
        Ok(self
            .channel(s)
            .gradients
            .as_ref()
            .ok_or_else(|| invalid("only a meta-GGA reference has grid orbital gradients"))?
            .as_slice())
    }
    /// The matrix of spin `s` of XC potential parts packed as [`Semilocal::potentials`]
    /// (`[spin][point]`, or a meta-GGA's `[local | tau | flux]`), with `extra` added to the
    /// local part.
    fn xc_elements(&self, s: usize, potentials: &[R], extra: Option<&[R]>) -> Result<DMatrix<R>> {
        let n = self.points();
        let mut local = potentials[s * n..(s + 1) * n].to_vec();
        if let Some(extra) = extra {
            for (l, e) in local.iter_mut().zip(extra) {
                *l += *e;
            }
        }
        if potentials.len() == 2 * n {
            return self.elements(s, &local);
        }
        meta::general_elements(
            meta::MetaBasis {
                samples: self.samples(s)?,
                gradients: self.gradients(s)?,
                n,
                m: self.m,
            },
            &local,
            &potentials[(2 + s) * n..(3 + s) * n],
            &potentials[(4 + 3 * s) * n..(7 + 3 * s) * n],
            R::constant(self.integrals.grid.index.dv()),
        )
    }
    /// A meta-GGA's changes `(dn, dg, dtau)` of the symmetric spin changes `v`
    /// (`[spin][point]`, `[spin][axis][point]`, `[spin][point]`).
    fn meta_changes(&self, v: [&DMatrix<R>; 2]) -> Result<[Buffer<R>; 3]> {
        let (ctx, n, m) = (&self.integrals.context, self.points(), self.m);
        let mut density = ctx.allocate::<R>(2 * n)?;
        let mut gradient = ctx.allocate::<R>(6 * n)?;
        let mut tau = ctx.allocate::<R>(2 * n)?;
        for (s, v) in v.iter().enumerate() {
            meta::general_changes(
                meta::MetaBasis {
                    samples: self.samples(s)?,
                    gradients: self.gradients(s)?,
                    n,
                    m,
                },
                v,
                &mut density.as_mut_slice()[s * n..(s + 1) * n],
                &mut gradient.as_mut_slice()[3 * s * n..3 * (s + 1) * n],
                &mut tau.as_mut_slice()[s * n..(s + 1) * n],
            )?;
        }
        Ok([density, gradient, tau])
    }
    /// `dv sum_r phi_p(r) w(r) phi_q(r)` of a local potential in the orbitals of spin `s`.
    fn elements(&self, s: usize, w: &[R]) -> Result<DMatrix<R>> {
        let (n, m) = (self.points(), self.m);
        let phi = self.samples(s)?;
        let dv = R::constant(self.integrals.grid.index.dv());
        Ok(DMatrix::from_fn(m, m, |p, q| {
            let (a, b) = (&phi[p * n..(p + 1) * n], &phi[q * n..(q + 1) * n]);
            dv * (0..n).map(|k| a[k] * w[k] * b[k]).sum::<R>()
        }))
    }
    /// The first-order Fock change `F1_s[V] = d/ds F_s[D + s V]` of the spin densities `V` (orbital
    /// matrices), in the canonical orbitals: Hartree of the total change, the compensation pairs and
    /// the XC kernel and the +U map. Also its XC potential change (`[spin][point]`).
    /// Hartree-Fock: `J - K` of its pair factors, and no potential change.
    pub(crate) fn fock1(
        &self,
        v: [&DMatrix<R>; 2],
    ) -> Result<([DMatrix<R>; 2], Option<Buffer<R>>)> {
        let Some(semilocal) = self.semilocal.as_ref() else {
            return Ok((self.exchange_fock(v, true), None));
        };
        let ctx = &self.integrals.context;
        let n = self.points();
        let mut spins = ctx.allocate::<R>(2 * n)?;
        self.density(0, v[0], &mut spins.as_mut_slice()[..n])?;
        self.density(1, v[1], &mut spins.as_mut_slice()[n..])?;
        let mut xc_change = match (&semilocal.kernel, &semilocal.meta) {
            (Some(kernel), _) => {
                let mut xc_change = ctx.allocate::<R>(2 * n)?;
                let mut scratch = kernel.scratch(ctx)?;
                kernel.apply(
                    &self.integrals.grid,
                    spins.as_slice(),
                    xc_change.as_mut_slice(),
                    &mut scratch,
                )?;
                xc_change
            }
            (None, Some(ground)) => {
                let [_, gradient, tau] = self.meta_changes(v)?;
                let mut xc_change = ctx.allocate::<R>(10 * n)?;
                let (local, rest) = xc_change.as_mut_slice().split_at_mut(2 * n);
                let (kinetic, flux) = rest.split_at_mut(2 * n);
                ground.kernel.apply(
                    spins.as_slice(),
                    gradient.as_slice(),
                    tau.as_slice(),
                    xc_kernel::MetaChange {
                        local,
                        tau: kinetic,
                        flux,
                    },
                )?;
                xc_change
            }
            (None, None) => return Err(invalid("a Kohn-Sham reference has no XC kernel")),
        };
        if let Some(nonlocal) = &semilocal.nonlocal {
            // The rVV10 correlation's own fields are float64 whatever the scalar.
            let mut total = ctx.allocate::<f64>(n)?;
            for k in 0..n {
                total.as_mut_slice()[k] = (spins.as_slice()[k] + spins.as_slice()[n + k]).report();
            }
            let change = nonlocal.potential_change(
                ctx,
                &self.integrals.grid,
                &mut mandacaru_models::grid_xc::Stencil(&self.integrals.grid),
                total.as_slice(),
            )?;
            for s in 0..2 {
                for (dst, &src) in xc_change.as_mut_slice()[s * n..(s + 1) * n]
                    .iter_mut()
                    .zip(change.as_slice())
                {
                    *dst += R::constant(src);
                }
            }
        }
        let mut poisson = semilocal
            .poisson
            .try_borrow_mut()
            .map_err(|_| invalid("gradient Poisson solver is already borrowed"))?;
        let mut source = ctx.allocate::<Complex<R>>(n)?;
        let mut hartree = ctx.allocate::<Complex<R>>(n)?;
        for k in 0..n {
            source.as_mut_slice()[k] =
                Complex::new(spins.as_slice()[k] + spins.as_slice()[n + k], R::ZERO);
        }
        poisson.solve_into(source.as_slice(), hartree.as_mut_slice())?;
        // The compensation pairs see the total density matrix: `w_k tr[B_k (D_up + D_dn)]`.
        let charges: Vec<R> = self
            .weights
            .iter()
            .enumerate()
            .map(|(k, &w)| {
                w * (self.channel(0).pairs[k].dot(v[0]) + self.channel(1).pairs[k].dot(v[1]))
            })
            .collect();
        let hartree: Vec<R> = hartree.as_slice().iter().map(|z| z.re).collect();
        let mut out = [DMatrix::zeros(0, 0), DMatrix::zeros(0, 0)];
        for (s, f) in out.iter_mut().enumerate() {
            *f = self.xc_elements(s, xc_change.as_slice(), Some(&hartree))?;
            for (b, c) in self.channel(s).pairs.iter().zip(&charges) {
                *f += b * *c;
            }
        }
        if let Some(hubbard) = self.hubbard_fock(v, false)? {
            for (f, u) in out.iter_mut().zip(hubbard) {
                *f += u;
            }
        }
        if let Some((first, _)) = self.sphere_focks(v, false)? {
            for (f, x) in out.iter_mut().zip(first) {
                *f += x;
            }
        }
        if let Some(screened) = self.screened_fock(v)? {
            for (f, x) in out.iter_mut().zip(screened) {
                *f += x;
            }
        }
        if let Some(hybrid) = &self.hybrid {
            if let Some((_, kernels, _)) = &hybrid.spheres {
                let frame = [0, 1].map(|s| {
                    let c = &self.channel(s).frame;
                    c * v[s] * c.transpose()
                });
                let focks = kernels.apply(&frame[0], &frame[1])?;
                for (s, f) in out.iter_mut().enumerate() {
                    let c = &self.channel(s).frame;
                    *f -= c.transpose() * &focks[s] * c * hybrid.fraction;
                }
            }
        }
        Ok((out, Some(xc_change)))
    }
    /// `d^2 v_s / dt^2` along the spin densities `t` (`[spin][point]`): twice
    /// [`xc_kernel::second_change`]. A meta-GGA's three parts (packed as
    /// [`Semilocal::potentials`]) along `D + t T + t i T'` with `imaginary` the antisymmetric
    /// `T'` of each spin: twice [`xc_kernel::second_change_meta`], whose kinetic densities curve
    /// by `tau2 = -|j[T']|^2 / 2n` (`tau~ = tau - |j|^2 / 2n`) and whose local part adds the
    /// `1/n` of `tau~`, `-v_tau tau2 / n`. The mixed terms of the two directions are of third
    /// order, so this is the second change along `T` plus that along `i T'`.
    fn second(&self, t: [&DMatrix<R>; 2], imaginary: [&DMatrix<R>; 2]) -> Result<Buffer<R>> {
        let semilocal = self.semilocal()?;
        let ctx = &self.integrals.context;
        let n = self.points();
        if let Some(ground) = &semilocal.meta {
            let [density, gradient, tau] = self.meta_changes(t)?;
            let (rho, weights) = (ground.rho.as_slice(), ground.weights.as_slice());
            let mut tau2 = ctx.allocate::<R>(2 * n)?;
            for (s, v) in imaginary.iter().enumerate() {
                let j = self.current(s, v)?;
                let j = j.as_slice();
                for k in 0..n {
                    let density = rho[s * n + k];
                    if density > R::ZERO {
                        let j2: R = (0..3).map(|a| j[a * n + k] * j[a * n + k]).sum();
                        tau2.as_mut_slice()[s * n + k] = R::constant(-0.5) * j2 / density;
                    }
                }
            }
            let mut out = xc_kernel::second_change_meta(
                ctx,
                (rho, ground.tau.as_slice(), ground.gradient.as_slice()),
                (
                    density.as_slice(),
                    gradient.as_slice(),
                    tau.as_slice(),
                    tau2.as_slice(),
                ),
            )?;
            for k in 0..2 * n {
                out.as_mut_slice()[k] -= weights[k] * tau2.as_slice()[k];
            }
            if let Some(nonlocal) = &semilocal.nonlocal {
                Self::add_nonlocal_second(
                    ctx,
                    &self.integrals.grid,
                    nonlocal,
                    density.as_slice(),
                    out.as_mut_slice(),
                )?;
            }
            for v in out.as_mut_slice() {
                *v *= R::constant(2.);
            }
            return Ok(out);
        }
        let mut spins = ctx.allocate::<R>(2 * n)?;
        self.density(0, t[0], &mut spins.as_mut_slice()[..n])?;
        self.density(1, t[1], &mut spins.as_mut_slice()[n..])?;
        let mut out = xc_kernel::second_change(
            ctx,
            &self.integrals.grid,
            semilocal.kernel_density.as_slice(),
            semilocal.kind,
            semilocal.relativistic,
            spins.as_slice(),
        )?;
        if let Some(nonlocal) = &semilocal.nonlocal {
            Self::add_nonlocal_second(
                ctx,
                &self.integrals.grid,
                nonlocal,
                spins.as_slice(),
                out.as_mut_slice(),
            )?;
        }
        for v in out.as_mut_slice() {
            *v *= R::constant(2.);
        }
        Ok(out)
    }
    /// Adds the rVV10 nonlocal half-second potential change `1/2 d^2 v / dt^2` of `dn` (`[spin][point]`)
    /// to both spin channels of `out`.
    fn add_nonlocal_second(
        ctx: &mandacaru_math::Context,
        grid: &mandacaru_math::SpatialGrid,
        nonlocal: &mandacaru_models::nonlocal::Reference,
        dn: &[R],
        out: &mut [R],
    ) -> Result<()> {
        let n = grid.index.points();
        // The rVV10 correlation's own fields are float64 whatever the scalar.
        let mut total = ctx.allocate::<f64>(n)?;
        for k in 0..n {
            total.as_mut_slice()[k] = (dn[k] + dn[n + k]).report();
        }
        let (_, dv2) = nonlocal.second_change(
            ctx,
            grid,
            &mut mandacaru_models::grid_xc::Stencil(grid),
            total.as_slice(),
            None,
        )?;
        for s in 0..2 {
            for (dst, &src) in out[s * n..(s + 1) * n].iter_mut().zip(dv2.as_slice()) {
                *dst += R::constant(src);
            }
        }
        Ok(())
    }
    /// The fixed-density gradient of the spin densities `d` (orbital matrices of each spin), with
    /// the energy-weighted densities `w` (orbital matrices of each spin) in the overlap term and
    /// the XC potentials `v` (`[spin][point]`) in the exchange-correlation terms: the ground-state
    /// force contraction at a given density, three per atom.
    fn fixed(&self, d: [&DMatrix<R>; 2], w: Option<[&DMatrix<R>; 2]>, v: &[R]) -> Result<Vec<R>> {
        Ok(self.fixed_gradient(d, w, v)?.total.as_slice().to_vec())
    }
    /// [`Self::fixed_gradient`] with the spheres' operators `sphere` (those of a shifted density,
    /// as `v` holds the potentials of one) in place of the operators of `d` itself.
    fn fixed_with_operators(
        &self,
        d: [&DMatrix<R>; 2],
        w: Option<[&DMatrix<R>; 2]>,
        v: &[R],
        sphere: Option<&SphereOps<R>>,
    ) -> Result<Vec<R>> {
        Ok(self
            .fixed_gradient_with(d, w, v, sphere)?
            .total
            .as_slice()
            .to_vec())
    }
    fn fixed_gradient(
        &self,
        d: [&DMatrix<R>; 2],
        w: Option<[&DMatrix<R>; 2]>,
        v: &[R],
    ) -> Result<Gradient<R>> {
        self.fixed_gradient_with(d, w, v, None)
    }
    /// The fixed-density gradient (module documentation) with the spheres' operators of `d`
    /// itself (`sphere = None`) or the ones given.
    fn fixed_gradient_with(
        &self,
        d: [&DMatrix<R>; 2],
        w: Option<[&DMatrix<R>; 2]>,
        v: &[R],
        sphere: Option<&SphereOps<R>>,
    ) -> Result<Gradient<R>> {
        let integrals = self.integrals;
        let ctx = &integrals.context;
        let n = self.points();
        let setup = integrals
            .paw_setup
            .as_ref()
            .ok_or_else(|| invalid("excited-state forces need a PAW setup"))?;
        // The densities of `d` as they are: `dft::grid_densities` floors a density at zero, and the
        // directions `D +- P`, `D +- T` reach negative values where the virtual orbitals dominate.
        let mut valence = ctx.allocate::<R>(2 * n)?;
        self.density(0, d[0], &mut valence.as_mut_slice()[..n])?;
        self.density(1, d[1], &mut valence.as_mut_slice()[n..])?;
        let mut matrices = vec![
            (d[0], &self.channel(0).raw, 0, false),
            (d[1], &self.channel(1).raw, 1, false),
        ];
        if let Some(w) = w {
            matrices.push((w[0], &self.channel(0).raw, 0, true));
            matrices.push((w[1], &self.channel(1).raw, 1, true));
        }
        let mut gradient = frozen_contraction(integrals, setup, valence, &matrices, Some(v), true)?;
        if let Some((spheres, ground)) = self.spheres() {
            // The spheres' remainders see the density through the projections alone: the force at
            // the fixed density `d` with the operators of `d` itself, or of the shifted density
            // the caller passes (`d` is then a direction of it, not a state).
            let own;
            let operators = match sphere {
                Some(operators) => operators,
                None => {
                    own = self.sphere_operators_at(spheres, &ground.functional, &self.framed(d))?;
                    &own
                }
            };
            let orbitals = signed_orbitals(&matrices[..2])?;
            if self.sphere_samples.get().is_none() {
                let _ = self.sphere_samples.set(sphere_samples(setup, integrals)?);
            }
            let samples = self
                .sphere_samples
                .get()
                .ok_or_else(|| invalid("no samples"))?;
            let force = sphere_operator_force(setup, integrals, &orbitals, operators, samples)?;
            for (t, f) in gradient.total.as_mut_slice().iter_mut().zip(&force) {
                *t += *f;
            }
            gradient
                .terms
                .push(("sphere_remainders/projection", ctx.copy_slice(&force)?));
        }
        Ok(gradient)
    }

    /// The Kohn-Sham Fock matrices in the orthonormal frame (per spin).
    pub(crate) fn focks(&self) -> Result<&[DMatrix<R>]> {
        Ok(&self.semilocal()?.focks)
    }

    /// The explicit nuclear gradient `tr(L F_KS^{(x)}[D_0])` of the symmetric orbital-response
    /// matrices `l` (in each spin's canonical orbitals) on the Kohn-Sham reference.
    pub(crate) fn ks_orbital_gradient(&self, l: [&DMatrix<R>; 2]) -> Result<Vec<R>> {
        let semilocal = self.semilocal()?;
        let (_, dv) = self.fock1(l)?;
        let dv = dv.ok_or_else(|| invalid("a Kohn-Sham reference has no XC potential change"))?;
        let v0 = semilocal.potentials.as_slice();
        let along = |sign: R| -> Vec<R> {
            (0..v0.len())
                .map(|k| v0[k] + sign * dv.as_slice()[k])
                .collect()
        };
        let d0 = [0, 1].map(|s| {
            let o = self.channel(s).o;
            DMatrix::from_fn(self.m, self.m, |p, q| {
                if p == q && p < o {
                    R::ONE
                } else {
                    R::ZERO
                }
            })
        });
        let plus_d = [&d0[0] + l[0], &d0[1] + l[1]];
        let minus_d = [&d0[0] - l[0], &d0[1] - l[1]];
        // The spheres' operators of the shifted densities: the reference's and its change along `l`.
        let ops = match (self.sphere_value()?, self.sphere_direction(l, false)?) {
            (Some(o0), Some((first, _))) => {
                Some([R::ONE, -R::ONE].map(|sign| combine_ops(&[(R::ONE, &o0), (sign, &first)])))
            }
            _ => None,
        };
        let plus = self.fixed_with_operators(
            [&plus_d[0], &plus_d[1]],
            None,
            &along(R::ONE),
            ops.as_ref().map(|o| &o[0]),
        )?;
        let minus = self.fixed_with_operators(
            [&minus_d[0], &minus_d[1]],
            None,
            &along(-R::ONE),
            ops.as_ref().map(|o| &o[1]),
        )?;
        let half = R::constant(0.5);
        let mut total: Vec<R> = plus
            .iter()
            .zip(&minus)
            .map(|(p, m)| half * (*p - *m))
            .collect();
        if let Some(hybrid) = &self.hybrid {
            let setup = self
                .integrals
                .paw_setup
                .as_ref()
                .ok_or_else(|| invalid("Kohn-Sham forces need a PAW setup"))?;
            let zero = DMatrix::zeros(self.m, self.m);
            let p = [l[0].clone(), l[1].clone()];
            let t = [zero.clone(), zero.clone()];
            let v = [
                DMatrix::zeros(self.channel(0).o, self.m - self.channel(0).o),
                DMatrix::zeros(self.channel(1).o, self.m - self.channel(1).o),
            ];
            let (orbitals, couplings) = self.coupled_directions(&p, &t, &v)?;
            let ao = |x: [&DMatrix<R>; 2]| {
                [0, 1].map(|s| {
                    let c = &self.channel(s).raw;
                    c * x[s] * c.transpose()
                })
            };
            let (d0_ao, p_ao, t_ao) = (ao([&d0[0], &d0[1]]), ao(l), ao([&zero, &zero]));
            let fraction = hybrid.fraction.report();
            let spheres = setup.hybrid_sphere_derivative(
                self.integrals,
                hybrid.omega,
                fraction,
                [&d0_ao[0], &d0_ao[1]],
                [&p_ao[0], &p_ao[1]],
                [&t_ao[0], &t_ao[1]],
            )?;
            let exchange = self.integrals.coupled_exchange_gradient(
                setup,
                &orbitals,
                &couplings,
                hybrid.omega,
                fraction,
            )?;
            for (dst, (&a, &b)) in total.iter_mut().zip(spheres.iter().zip(&exchange)) {
                *dst += a + b;
            }
        }
        Ok(total)
    }
    /// The orbitals (raw atomic basis) and couplings of a hybrid's exchange along the directions
    /// ([`MolecularIntegrals::coupled_exchange_gradient`]):
    /// `-(a/2) sum_s [2 K(D0_s, P_s) + 2 K(T_s, T_s) + 2 X(i T'_s)]`, the first derivative along
    /// the relaxed density `p`, the second along the transition density `t` and along the
    /// imaginary one `i T'` of the amplitudes `v` (`T'_ia = v_ia / 2`), with
    /// `K(x, y) = int x(r, r') y(r', r) v_sr` and `X(h) = K(h, h^+)`. Each density is
    /// `sum_k lambda_k phi_k phi_k^+`: the occupied orbitals, the eigenvectors of `p` and `t`,
    /// and `(a_k +- i b_k) / sqrt 2` (weights `-+ sigma_k`) of the singular pairs of `v / 2`. A
    /// closed shell's one channel stands for both spins.
    fn coupled_directions(
        &self,
        p: &[DMatrix<R>; 2],
        t: &[DMatrix<R>; 2],
        v: &[DMatrix<R>; 2],
    ) -> Result<(Vec<Vec<Complex<R>>>, DMatrix<R>)> {
        let m = self.m;
        let spins = if self.channels.len() == 1 {
            R::constant(2.)
        } else {
            R::ONE
        };
        let mut orbitals: Vec<Vec<Complex<R>>> = vec![];
        // (channel, density, weight); density 0 the occupied, 1 relaxed, 2 symmetric, 3 imaginary.
        let mut tags: Vec<(usize, usize, R)> = vec![];
        // The eigenvalues and singular values below the matrix's rounding are noise.
        let floor = R::constant(1e-14).larger(R::EPS);
        for (s, channel) in self.channels.iter().enumerate() {
            let (raw, o) = (&channel.raw, channel.o);
            let real =
                |x: nalgebra::DVector<R>| x.iter().map(|&z| Complex::new(z, R::ZERO)).collect();
            for i in 0..o {
                orbitals.push(real(raw.column(i).into_owned()));
                tags.push((s, 0, R::ONE));
            }
            for (density, x) in [(1, &p[s]), (2, &t[s])] {
                let (values, vectors) = real_eigen((x + x.transpose()) * R::constant(0.5))?;
                let largest = values.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
                for (j, &value) in values.iter().enumerate() {
                    if value.mag() > floor * largest {
                        orbitals.push(real(raw * vectors.column(j)));
                        tags.push((s, density, value));
                    }
                }
            }
            let svd = (&v[s] * R::constant(0.5)).svd(true, true);
            let (Some(left), Some(right)) = (svd.u.as_ref(), svd.v_t.as_ref()) else {
                return Err(invalid("the amplitudes have no singular vectors"));
            };
            let largest = svd
                .singular_values
                .iter()
                .fold(R::ZERO, |a, v| a.larger(*v));
            let half_root = R::constant(std::f64::consts::FRAC_1_SQRT_2);
            for (k, &sigma) in svd.singular_values.iter().enumerate() {
                if sigma <= floor * largest {
                    continue;
                }
                let a = raw.columns(0, o) * left.column(k);
                let b = raw.columns(o, m - o) * right.row(k).transpose();
                for sign in [R::ONE, -R::ONE] {
                    orbitals.push(
                        a.iter()
                            .zip(b.iter())
                            .map(|(&x, &y)| Complex::new(x, sign * y) * half_root)
                            .collect(),
                    );
                    tags.push((s, 3, -sign * sigma));
                }
            }
        }
        let couplings = DMatrix::from_fn(orbitals.len(), orbitals.len(), |k, l| {
            let ((sk, dk, wk), (sl, dl, wl)) = (tags[k], tags[l]);
            if sk != sl {
                return R::ZERO;
            }
            spins
                * match (dk, dl) {
                    (0, 1) => wl,
                    (1, 0) => wk,
                    (2, 2) | (3, 3) => R::constant(2.) * wk * wl,
                    _ => R::ZERO,
                }
        });
        Ok((orbitals, couplings))
    }
    /// Hartree-Fock's explicit derivative of the whole Lagrangian at fixed raw-AO matrices, ion-ion
    /// repulsion and ground state included, through the two-body route of
    /// [`MolecularIntegrals::fixed_density_gradient`]: the one-body density `D + P`, the
    /// energy-weighted density `W_0 + W` and the effective two-body density
    /// `C[D, D] + C[D, P] + C[P, D] + 2 C[T, T] + 2 C[iT', iT']` of the bilinear
    /// `C[x, y] = J(x, y) - sum_s K(x_s, y_s)` (`E_2 = C[D, D] / 2`, `K(x, y) = tr(x L y L)` per
    /// factor), with `T` the symmetric and `iT'` the imaginary transition density of each spin
    /// (canonical-orbital matrices). `d^2 E_2 / dt^2` along `D + t iT'` is the exchange of
    /// `A - B`: `C[iT', iT'] = -C[T', T']`, whose Coulomb part vanishes. The two-body density is
    /// carried as Coulomb forms built from eigenproblems of size `m` ([`two_body::forms`]): no
    /// `m^4` tensor exists.
    fn hartree_fock_explicit(
        mut self,
        d: &[DMatrix<R>; 2],
        p: &[DMatrix<R>; 2],
        t: &[DMatrix<R>; 2],
        imaginary: &[DMatrix<R>; 2],
        w: &[DMatrix<R>; 2],
    ) -> Result<Gradient<R>> {
        use crate::variational_gradient::FixedDensities;
        // The ground is consumed: the explicit derivative needs the orbitals and energies, not the
        // pair factors (`R m^2` numbers per channel), and holds its grid stage's arrays below.
        for channel in &mut self.channels {
            channel.factors = Vec::new();
        }
        let m = self.m;
        let two = two_body::forms(
            [0, 1].map(|s| two_body::SpinDensities {
                raw: &self.channel(s).raw,
                occupied: self.channel(s).o,
                relaxed: &p[s],
                transition: &t[s],
                imaginary: &imaginary[s],
            }),
            self.channels.len() == 1,
        )?;
        // The forms are the density's whole two-body storage: `2 m c` numbers each.
        let _memory = self.integrals.context.reserve(mandacaru_math::product(&[
            two.iter().map(|f| f.u.len() + f.v.len()).sum::<usize>(),
            8,
        ])?)?;
        let ao = |x: &[DMatrix<R>; 2]| {
            [0, 1].map(|s| {
                let c = &self.channel(s).raw;
                c * &x[s] * c.transpose()
            })
        };
        let (d, p) = (ao(d), ao(p));
        let ground_weighted = [0, 1].map(|s| {
            let channel = self.channel(s);
            DMatrix::from_fn(m, m, |a, b| {
                if a == b && a < channel.o {
                    channel.energies[a]
                } else {
                    R::ZERO
                }
            })
        });
        let (ground_weighted, w) = (ao(&ground_weighted), ao(w));
        let densities = FixedDensities {
            one: &d[0] + &d[1] + &p[0] + &p[1],
            weighted: &ground_weighted[0] + &ground_weighted[1] + &w[0] + &w[1],
            frame: DMatrix::identity(m, m),
            two,
            cluster_frame: None,
        };
        self.integrals.fixed_density_gradient(&densities)
    }
}

/// The orbital Hessian `A + B` the Z-vector solves with (the one [`Hessian`] of the molecule's
/// responses): the closed shell's singlet.
impl<R: MolecularReal> Hessian<R> for Response<'_, R> {
    fn dimension(&self) -> usize {
        self.delta().len()
    }
    fn apply(&self, z: &DVector<R>) -> Result<DVector<R>> {
        let block = DMatrix::from_column_slice(z.len(), 1, z.as_slice());
        Ok(self.sum(&block)?.column(0).into_owned())
    }
    fn energy_gaps(&self) -> DVector<R> {
        DVector::from_column_slice(self.delta())
    }
}
/// The unrestricted reference's spin-conserving `A + B`.
impl<R: MolecularReal> Hessian<R> for Unrestricted<'_, R> {
    fn dimension(&self) -> usize {
        self.delta().len()
    }
    fn apply(&self, z: &DVector<R>) -> Result<DVector<R>> {
        let block = DMatrix::from_column_slice(z.len(), 1, z.as_slice());
        Ok(self.sum(&block)?.column(0).into_owned())
    }
    fn energy_gaps(&self) -> DVector<R> {
        DVector::from_column_slice(self.delta())
    }
}

/// An orbital Hessian with the term of a solvated reference's reaction field.
pub(super) struct Reacting<'a, R: MolecularReal> {
    pub hessian: &'a dyn Hessian<R>,
    pub extra: &'a dyn Fn(&DVector<R>) -> Result<DVector<R>>,
}

impl<R: MolecularReal> Hessian<R> for Reacting<'_, R> {
    fn dimension(&self) -> usize {
        self.hessian.dimension()
    }
    fn apply(&self, z: &DVector<R>) -> Result<DVector<R>> {
        Ok(self.hessian.apply(z)? + (self.extra)(z)?)
    }
    fn energy_gaps(&self) -> DVector<R> {
        self.hessian.energy_gaps()
    }
}

/// The relative residual the Z-vector solve is asked to reach: `1e-11` where the arithmetic
/// resolves it (float64), 64 roundings otherwise.
pub(super) fn z_tolerance<R: MolecularReal>() -> R {
    raised_tolerance::<R>(1e-11, 64)
}

/// `A z = b` on the `A + B` of `response` by the molecule's one conjugate-gradient solve
/// ([`crate::variational_gradient::cphf::pcg`]): the solution, the final relative residual and
/// the iterations; a solve that does not reach `tolerance` raises.
pub(super) fn z_vector<R: MolecularReal>(
    response: &dyn Hessian<R>,
    b: &[R],
    tolerance: R,
    max_iterations: usize,
) -> Result<(Vec<R>, R, usize)> {
    let rhs = DVector::from_column_slice(b);
    let solve =
        match crate::variational_gradient::cphf::pcg(response, &rhs, tolerance, max_iterations) {
            Ok(s) if s.converged => s,
            _ => crate::variational_gradient::cphf::minres(
                response,
                &rhs,
                tolerance,
                max_iterations,
            )?,
        };
    if !solve.converged {
        return Err(mandacaru_math::Error::Kernel(format!(
            "the Z-vector did not converge in {max_iterations} iterations (relative residual {:.2e})",
            solve.residual
        )));
    }
    Ok((
        solve.solution.iter().copied().collect(),
        solve.residual,
        solve.iterations,
    ))
}

/// The energy and analytic gradient of the excited state `root` (0-based) of `request`'s spin
/// symmetry (Tamm-Dancoff or Casida, adiabatic LDA or PBE, a closed-shell PAW-LCAO molecule).
pub fn excited_state<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
    root: usize,
) -> Result<ExcitedState<R>> {
    pick(integrals, reference, request, root, None)?.gradient(integrals, reference)
}

/// [`excited_state`] for the next geometry of a scan ([`Track::Overlap`]): of the lowest
/// `previous.root + 3` roots, the one whose transition density overlaps most with
/// `previous.transition` (in the overlap metric of this geometry's basis).
pub fn followed_excited_state<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    request: &Request,
    previous: &Followed<R>,
) -> Result<ExcitedState<R>> {
    pick(integrals, reference, request, previous.root, Some(previous))?
        .gradient(integrals, reference)
}

mod atomic;
pub(crate) use atomic::KsResponse;
mod hubbard;
mod picked;
#[doc(hidden)]
pub use picked::seams;
pub use picked::{pick, Picked};
