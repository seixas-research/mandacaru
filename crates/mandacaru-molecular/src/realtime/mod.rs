//! Real-time propagation of a molecular mean-field state after a delta kick (`TDDFT_PLAN.md`,
//! sections 13.3 and 13.4).
//!
//! The occupied orbitals of a converged reference are propagated in the orthonormal (Loewdin)
//! frame, `i dC/dt = F[D(t)] C`, by `math::propagator`, with `F` the reference's own Fock builder
//! ([`fock`]). The basis is fixed, so the overlap is constant and no basis-derivative term exists.
//!
//! - **Density kick (length gauge):** `C -> exp(-i kappa X) C` at `t = 0+`, `X = e . r` in the
//!   orthonormal frame (`multipoles::position_integrals`: the grid part and the PAW one-center
//!   dipole blocks), the operator that gives T1 its transition dipoles. For `t > 0` there is no
//!   external term. The induced dipole `delta mu(t) = -tr[D X] + tr[D_0 X]` (electrons, charge
//!   -1) then obeys `delta mu / kappa -> sum_n 2 abs(mu_n . e)^2 sin(omega_n t)` over every Casida
//!   root (V9) as `kappa -> 0`.
//! - **Spin kick:** `exp(-i kappa X)` on the up spin and `exp(+i kappa X)` on the down spin; the
//!   observable is the spin dipole `-tr[(D_up - D_down) X]`. A closed shell is expanded to two
//!   equal channels, and the kick excites its `M_s = 0` triplets.
//! - **Velocity gauge:** no change of the orbitals; a constant vector potential `A = kappa`
//!   (`A_phys / c`) along `e` from `t = 0+` adds `A e.P + A^2 / 2`. The observable is still the
//!   dipole; its poles are the same, its weights the velocity strengths.
//!
//! +U enters through the complex occupations of its shells (`MolecularHubbard::evaluate_complex`),
//! which carry the current through the shell. A meta-GGA (r2SCAN) sees the gauge-invariant
//! kinetic density `tau~ = tau - |j|^2 / (2 n)` of the complex orbitals, with its current-density
//! Fock term (`dft::evaluate_with`, owner decision Q19a), the same functional whose second
//! derivative the amended linear-response kernel is. The rVV10 correlation propagates on the same
//! builder, which carries it. The run refuses what it cannot do: a periodic supercell, float32, an
//! unconverged reference, fractional occupations, a state that is not aufbau, and a step above the
//! scheme's `dt W` bound. A spinor (`ghf`) reference runs under the same checks, with the density
//! kick and an `lda` or `pbe` functional (with or without +U); a spin kick, a hybrid, a meta-GGA
//! and rVV10 are refused for it. In the velocity
//! gauge the spinor's momentum is the scalar `P` on both spin blocks, as for a scalar PAW
//! molecule; the spin-orbit term is not given its own `A` dependence.
mod fock;

use crate::{multipoles, MeanField, MolecularIntegrals};
use mandacaru_math::{
    propagator::evolve, propagator::Channel, propagator::Options, propagator::Propagator,
};
use mandacaru_math::{Error, Result, C64};
use mandacaru_models::{
    realtime::effective_corrector_tolerance, realtime::Gauge, realtime::Kick, realtime::Request,
    spin::SpinRep,
};
use nalgebra::DMatrix;

type Matrix = DMatrix<C64>;

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

/// The trajectory of a run and its record.
#[derive(Clone, Debug)]
pub struct RealTime {
    /// `n dt`, `n = 0 .. steps`.
    pub times: Vec<f64>,
    /// The induced dipole (the spin dipole for a spin kick), electrons only, atomic units; zero
    /// at `t = 0`.
    pub dipole: Vec<[f64; 3]>,
    /// The electrons' momentum `dE / dA` at fixed `D`, `sum_s g tr[D_s (P + A)] + dE_xc / dA`
    /// (`g` 2 for one restricted channel; the exchange-correlation current of a meta-GGA's `tau~`
    /// with a partial core, zero otherwise; the spin momentum for a spin kick), atomic units; zero
    /// in the ground state.
    pub momentum: Vec<[f64; 3]>,
    /// The induced dipole along the kick direction (the signal of the spectra).
    pub along: Vec<f64>,
    /// The energy at each time (the field terms included in the velocity gauge).
    pub energy: Vec<f64>,
    pub norm_error: Vec<f64>,
    /// The energy of the unkicked reference from the same builder, and the kick's energy above it.
    pub ground_energy: f64,
    pub kick_energy: f64,
    /// `max abs(E(t) - E(0+))` in units of the kick energy.
    pub energy_drift: f64,
    /// `W = e_max - e_min` of the reference Fock matrix (the largest over the channels), and the
    /// largest width exponentiated during the run.
    pub width: f64,
    pub largest_width: f64,
    /// `dt W`, checked against the scheme's bound.
    pub step_width: f64,
    /// The largest `abs(C^dagger C - 1)` of the run.
    pub worst_norm_error: f64,
    /// The corrector tolerance applied, scaled with the kick ([`effective_corrector_tolerance`]).
    pub corrector_tolerance: f64,
    /// The bare Kohn-Sham oscillator weight along the kick above the Nyquist frequency
    /// `pi / dt`, as a fraction of the bare total (a proxy: interacting roots can lie above).
    pub aliased_weight: f64,
    /// Fock builds, the initial ones included, and the largest corrector iteration count.
    pub builds: usize,
    pub corrector_iterations: usize,
}

/// What a reference needs to be for real-time propagation, or the reason it is refused.
fn check_reference(integrals: &MolecularIntegrals, reference: &MeanField) -> Result<()> {
    let unsupported = |what: String| Err(Error::Unsupported(what));
    if reference.method == SpinRep::Spinor {
        let Some(name) = reference.functional.as_deref() else {
            return Err(invalid(
                "real-time propagation needs an rhf, uhf or dft reference; method='ghf' without \
                 a functional is not supported",
            ));
        };
        let definition = mandacaru_models::functional(name)?;
        if !definition.requires_tau && !definition.semilocal.noncollinear() {
            return unsupported(format!(
                "spinor real-time propagation supports 'lda', 'pbe', 'pbe+rvv10', 'r2scan', \
                 'r2scan+rvv10' and 'hse06' (the semilocal and meta-GGA ones with or without \
                 hubbard_u), not xc='{name}'"
            ));
        }
    }
    if integrals.grid.periodic || integrals.supercell.is_some() {
        return Err(invalid(
            "molecular real-time propagation needs an isolated molecule, not a periodic supercell",
        ));
    }
    if integrals.precision() == mandacaru_math::storage::Precision::Float32 {
        return Err(invalid(
            "real-time propagation runs in float64 only; precision='float32' is not supported",
        ));
    }
    if !reference.converged {
        return Err(invalid(
            "real-time propagation needs a converged reference; the SCF did not converge",
        ));
    }
    reference.require_determinant("real-time propagation")?;
    if reference.aufbau_inversion.is_some() {
        return unsupported(
            "real-time propagation needs an aufbau reference; this state holds an occupied level \
             above an empty one"
                .into(),
        );
    }
    if let Some(name) = reference.functional.as_deref() {
        // rVV10 needs nothing of its own here: the propagation reads the ground state's Fock
        // builder, which carries it.
        integrals.require_hubbard_scope(name, mandacaru_models::hubbard_request::Use::RealTime)?;
    }
    Ok(())
}

fn unit(direction: [f64; 3]) -> Result<[f64; 3]> {
    let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm == 0. {
        return Err(invalid(
            "the kick direction must be a finite nonzero vector",
        ));
    }
    Ok(direction.map(|v| v / norm))
}

/// Propagates `reference` after the kick of `request`.
/// Refuses the crystal option a molecule does not take: the propagation mesh `kpts`.
pub fn check_molecular_options(kpts: Option<[usize; 3]>) -> Result<()> {
    if kpts.is_some() {
        return Err(invalid(
            "kpts is a crystal's propagation mesh; a molecule has none",
        ));
    }
    Ok(())
}

/// The matrices the propagation steps with and the energy, at the complex orthonormal-frame
/// `densities` (one per-spin matrix of a restricted reference, or both spins): the builder of the
/// reference read at complex densities (the meta-GGA's `tau~` with its current, +U on complex
/// occupations, the complex exchange), in the uniform vector potential `field` (Bohr^-1; the
/// velocity gauge's, which a meta-GGA's kinetic fields carry) without the field's one-body terms
/// `A e.P + A^2 / 2`. The oracle of the antisymmetric kernel checks (V1b, R16a).
pub fn fock_matrices(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    densities: &[Matrix],
    field: Option<[f64; 3]>,
) -> Result<(Vec<Matrix>, f64)> {
    check_reference(integrals, reference)?;
    let m = integrals.m();
    let spinor = reference.method == SpinRep::Spinor;
    let expected_dim = if spinor { 2 * m } else { m };
    let valid_len = if spinor {
        densities.len() == 1
    } else {
        matches!(densities.len(), 1 | 2)
    };
    if !valid_len
        || densities
            .iter()
            .any(|d| d.shape() != (expected_dim, expected_dim))
    {
        return Err(invalid(
            "fock_matrices density matrices do not match reference dimensions",
        ));
    }
    integrals.context.run(|| {
        let mut map = if spinor {
            let name = reference
                .functional
                .as_deref()
                .ok_or_else(|| invalid("spinor real-time requires a functional"))?;
            fock::MolecularMap::new_spinor(integrals, name)?
        } else {
            fock::MolecularMap::new(integrals, reference.functional.as_deref())?
        };
        map.set_potential(field);
        map.bare(densities)
    })
}

/// The momentum observable of a run ([`RealTime::momentum`]) at the complex orthonormal-frame
/// `densities` in the uniform vector potential `field` (`None`: the length gauge's `A = 0`):
/// `dE / dA` at fixed `D` of the energy [`fock_matrices`] gives with the field's one-body terms
/// `g (A . tr[D P] + A^2 / 2 tr D)`. The oracle of its exchange-correlation current.
pub fn momentum(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    densities: &[Matrix],
    field: Option<[f64; 3]>,
) -> Result<[f64; 3]> {
    check_reference(integrals, reference)?;
    let m = integrals.m();
    let spinor = reference.method == SpinRep::Spinor;
    let expected_dim = if spinor { 2 * m } else { m };
    let valid_len = if spinor {
        densities.len() == 1
    } else {
        matches!(densities.len(), 1 | 2)
    };
    if !valid_len
        || densities
            .iter()
            .any(|d| d.shape() != (expected_dim, expected_dim))
    {
        return Err(invalid(
            "momentum density matrices do not match reference dimensions",
        ));
    }
    integrals.context.run(|| {
        let raw_gradients = multipoles::gradient_integrals(integrals)?;
        let gradients: [DMatrix<f64>; 3] = if spinor {
            std::array::from_fn(|k| block2(m, &raw_gradients[k]))
        } else {
            raw_gradients
        };
        let mut map = if spinor {
            let name = reference
                .functional
                .as_deref()
                .ok_or_else(|| invalid("spinor real-time requires a functional"))?;
            fock::MolecularMap::new_spinor(integrals, name)?
        } else {
            fock::MolecularMap::new(integrals, reference.functional.as_deref())?
        };
        map.set_potential(field);
        map.bare(densities)?;
        Ok(kinetic_momentum(
            &gradients,
            densities,
            field.unwrap_or([0.; 3]),
            &map.xc_current,
            spinor,
            |_| 1.,
        ))
    })
}

/// `sum_s sign_s (g tr[D_s (P + A)] + dE_xc / dA_s)` with `P = -i <a|grad|b>` from the gradient
/// integrals (`Re tr[D P_k] = sum_ab Im D_ab G_k,ba`), `g` 2 for one restricted channel (1 for
/// spin-polarized or spinor), `A` the vector potential `field` and `xc` the per-spin `dE_xc / dA`.
fn kinetic_momentum(
    gradients: &[DMatrix<f64>; 3],
    states: &[Matrix],
    field: [f64; 3],
    xc: &[[f64; 3]; 2],
    spinor: bool,
    sign: impl Fn(usize) -> f64,
) -> [f64; 3] {
    let m = gradients[0].nrows();
    let degeneracy = if !spinor && states.len() == 1 { 2. } else { 1. };
    std::array::from_fn(|k| {
        let orbital: f64 = states
            .iter()
            .enumerate()
            .map(|(s, d)| {
                sign(s)
                    * ((0..m)
                        .flat_map(|a| (0..m).map(move |b| (a, b)))
                        .map(|(a, b)| d[(a, b)].im * gradients[k][(b, a)])
                        .sum::<f64>()
                        + field[k] * d.trace().re)
            })
            .sum();
        let exchange = if states.len() == 1 {
            xc[0][k] + xc[1][k]
        } else {
            (0..2).map(|s| sign(s) * xc[s][k]).sum()
        };
        degeneracy * orbital + exchange
    })
}

pub fn propagate(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    request: &Request,
) -> Result<RealTime> {
    check_reference(integrals, reference)?;
    let direction = unit(request.direction)?;
    if !(request.strength.is_finite() && request.strength != 0.) {
        return Err(invalid("the kick strength must be finite and nonzero"));
    }
    if !(request.time_step.is_finite() && request.time_step > 0.) || request.steps == 0 {
        return Err(invalid(
            "real-time propagation needs a positive time step and at least one step",
        ));
    }
    let m = integrals.m();
    let spinor = reference.method == SpinRep::Spinor;
    let unrestricted = reference.method == SpinRep::Unrestricted;
    if spinor && request.kick == Kick::Spin {
        return Err(invalid(
            "a spin kick splits collinear alpha/beta channels; a spinor reference takes kick='density'",
        ));
    }
    if !spinor && !unrestricted && reference.particles[0] != reference.particles[1] {
        return Err(invalid(
            "a restricted reference must be a closed shell; an open shell runs unrestricted",
        ));
    }
    let expected_dm_dim = if spinor { 2 * m } else { m };
    let expected_channels = if unrestricted { 2 } else { 1 };
    if reference.densities.len() != expected_channels
        || reference
            .densities
            .iter()
            .any(|d| d.shape() != (expected_dm_dim, expected_dm_dim))
    {
        return Err(invalid(
            "the reference density matrices do not match its method",
        ));
    }
    integrals.context.run(|| {
        run(
            integrals,
            reference,
            request,
            direction,
            unrestricted,
            spinor,
        )
    })
}

fn block2(m: usize, mat: &DMatrix<f64>) -> DMatrix<f64> {
    let mut out = DMatrix::<f64>::zeros(2 * m, 2 * m);
    out.view_mut((0, 0), (m, m)).copy_from(mat);
    out.view_mut((m, m), (m, m)).copy_from(mat);
    out
}

fn run(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    request: &Request,
    direction: [f64; 3],
    unrestricted: bool,
    spinor: bool,
) -> Result<RealTime> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let state_m = if spinor { 2 * m } else { m };
    let mut map = if spinor {
        let name = reference
            .functional
            .as_deref()
            .ok_or_else(|| invalid("spinor real-time requires a functional"))?;
        fock::MolecularMap::new_spinor(integrals, name)?
    } else {
        fock::MolecularMap::new(integrals, reference.functional.as_deref())?
    };
    // A spin kick of a closed shell propagates two equal channels.
    let expand = !spinor && !unrestricted && request.kick == Kick::Spin;
    let densities: Vec<Matrix> = if expand {
        vec![
            reference.densities[0].clone(),
            reference.densities[0].clone(),
        ]
    } else {
        reference.densities.clone()
    };
    let (focks, ground_energy) = map.bare(&densities)?;
    // The kernel masks the builder's terms at the reference (`models::realtime::Kernel`); the
    // ground energy is the masked builder's, which the kick energy and the drift are measured by.
    map.freeze(request.kernel, &densities, &focks)?;
    let ground_energy = match request.kernel {
        mandacaru_models::realtime::Kernel::Adiabatic => ground_energy,
        _ => map.bare(&densities)?.1,
    };
    // The orbitals and levels of the reference from the same builder; a reference that is not
    // its own fixed point would drift without a kick.
    let mut channels = Vec::with_capacity(densities.len());
    let mut levels = Vec::with_capacity(densities.len());
    let mut width = 0f64;
    for (s, (fock, density)) in focks.iter().zip(&densities).enumerate() {
        let o = if spinor {
            reference.particles[0] + reference.particles[1]
        } else {
            reference.particles[if unrestricted { s } else { 0 }]
        };
        if o > state_m {
            return Err(invalid("a spin channel holds more electrons than orbitals"));
        }
        let (energies, vectors) =
            mandacaru_math::linalg::eigen((fock + fock.adjoint()) * C64::new(0.5, 0.))?;
        let occupied = vectors.columns(0, o).into_owned();
        let stationarity = (&occupied * occupied.adjoint() - density)
            .iter()
            .map(|v| v.norm())
            .fold(0., f64::max);
        if stationarity > 1e-6 {
            return Err(invalid(format!(
                "the reference is not stationary: the occupied orbitals of channel {s} differ \
                 from the lowest eigenvectors of its Fock matrix by {stationarity:.2e} (above 1e-6)"
            )));
        }
        width = width.max(energies[state_m - 1] - energies[0]);
        channels.push(Channel {
            orbitals: occupied,
            occupations: vec![1.; o],
        });
        levels.push((energies, vectors, o));
    }
    let limit = request.scheme.step_width_bound();
    if request.time_step * width > limit {
        return Err(invalid(format!(
            "time_step = {} gives dt W = {:.3} with the basis width W = {width:.3} Hartree, above \
             the stability bound {limit} of propagator='{}'; lower time_step",
            request.time_step,
            request.time_step * width,
            request.scheme.name()
        )));
    }
    let raw_positions = multipoles::position_integrals(integrals, [0.; 3])?;
    let positions: [DMatrix<f64>; 3] = if spinor {
        std::array::from_fn(|k| block2(m, &raw_positions[k]))
    } else {
        raw_positions
    };
    let along = |matrices: &[DMatrix<f64>; 3]| -> Matrix {
        DMatrix::from_fn(state_m, state_m, |a, b| {
            C64::new(
                (0..3)
                    .map(|k| direction[k] * matrices[k][(a, b)])
                    .sum::<f64>(),
                0.,
            )
        })
    };
    let x = along(&positions);
    let aliased_weight = aliased(&levels, &x, request.time_step);
    let raw_gradients = multipoles::gradient_integrals(integrals)?;
    let gradients: [DMatrix<f64>; 3] = if spinor {
        std::array::from_fn(|k| block2(m, &raw_gradients[k]))
    } else {
        raw_gradients
    };
    match request.gauge {
        Gauge::Length => {
            for (s, channel) in channels.iter_mut().enumerate() {
                let sign = if request.kick == Kick::Spin && s == 1 {
                    -1.
                } else {
                    1.
                };
                channel.orbitals = evolve(&x, sign * request.strength, &channel.orbitals)?.0;
            }
        }
        Gauge::Velocity => {
            if request.kick == Kick::Spin {
                return Err(invalid(
                    "a spin kick is a length-gauge kick; gauge='velocity' takes kick='density'",
                ));
            }
            // P = -i <a|grad|b>, Hermitian for the antisymmetric gradient integrals.
            let g = along(&gradients);
            map.set_field(g * C64::new(0., -1.), request.strength, direction);
        }
    }
    let spin_sign = |s: usize| {
        if request.kick == Kick::Spin && s == 1 {
            -1.
        } else {
            1.
        }
    };
    let degeneracy = if !spinor && densities.len() == 1 {
        2.
    } else {
        1.
    };
    let dipole_of = |states: &[Matrix]| -> [f64; 3] {
        let mut out = [0.; 3];
        for (k, value) in out.iter_mut().enumerate() {
            *value = -degeneracy
                * states
                    .iter()
                    .enumerate()
                    .map(|(s, d)| {
                        spin_sign(s)
                            * (0..state_m)
                                .flat_map(|a| (0..state_m).map(move |b| (a, b)))
                                .map(|(a, b)| d[(a, b)].re * positions[k][(b, a)])
                                .sum::<f64>()
                    })
                    .sum::<f64>();
        }
        out
    };
    // The velocity observable dE/dA (the spin momentum for a spin kick), at the state of the
    // propagator's last build, whose exchange-correlation current the map holds.
    let field = match request.gauge {
        Gauge::Velocity => direction.map(|e| request.strength * e),
        Gauge::Length => [0.; 3],
    };
    let momentum_of = |propagator: &Propagator<fock::MolecularMap<'_>>| -> [f64; 3] {
        kinetic_momentum(
            &gradients,
            &propagator.densities(),
            field,
            &propagator.map().xc_current,
            spinor,
            spin_sign,
        )
    };
    let origin = dipole_of(&densities);
    let mut options = Options::new(request.scheme, request.time_step);
    options.corrector_tolerance = effective_corrector_tolerance(request);
    options.max_corrector_iterations = request.max_corrector_iterations;
    let mut propagator = Propagator::new(ctx, map, channels, 0., options)?;
    let trace = mandacaru_math::propagator::drive(
        &mut propagator,
        request.steps,
        ground_energy,
        true,
        request.max_energy_drift,
        |propagator, time| {
            // The induced dipole is zero at t = 0 by definition (the kick moves no charge).
            let dipole = if time == 0. {
                [0.; 3]
            } else {
                let now = dipole_of(&propagator.densities());
                [now[0] - origin[0], now[1] - origin[1], now[2] - origin[2]]
            };
            (dipole, momentum_of(propagator))
        },
    )?;
    let (dipole, momentum): (Vec<[f64; 3]>, Vec<[f64; 3]>) = trace.observed.into_iter().unzip();
    Ok(RealTime {
        times: trace.times,
        along: dipole
            .iter()
            .map(|d| (0..3).map(|k| d[k] * direction[k]).sum())
            .collect(),
        dipole,
        momentum,
        energy: trace.energy,
        norm_error: trace.norm_error,
        ground_energy,
        kick_energy: trace.kick_energy,
        energy_drift: trace.energy_drift,
        width,
        largest_width: trace.largest_width,
        step_width: request.time_step * width,
        worst_norm_error: trace.worst_norm_error,
        corrector_tolerance: effective_corrector_tolerance(request),
        aliased_weight,
        builds: propagator.builds() + 1,
        corrector_iterations: trace.corrector_iterations,
    })
}

/// The bare oscillator weight `sum 2 (e_a - e_i) abs(X_ia)^2` above `pi / dt`, as a fraction of
/// the whole bare weight (0 when it is all below).
fn aliased(levels: &[(Vec<f64>, Matrix, usize)], x: &Matrix, time_step: f64) -> f64 {
    let nyquist = std::f64::consts::PI / time_step;
    let (mut above, mut total) = (0f64, 0f64);
    for (energies, vectors, o) in levels {
        let transformed = vectors.adjoint() * x * vectors;
        for i in 0..*o {
            for a in *o..energies.len() {
                let gap = energies[a] - energies[i];
                let weight = 2. * gap * transformed[(a, i)].norm_sqr();
                total += weight;
                if gap > nyquist {
                    above += weight;
                }
            }
        }
    }
    if total > 0. {
        above / total
    } else {
        0.
    }
}
