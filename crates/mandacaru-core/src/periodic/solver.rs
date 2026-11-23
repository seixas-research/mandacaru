//! Native weighted-k SCF, generalized Hermitian solves and density/moment DIIS.
use super::{
    invalid,
    spectrum::{self, Smearing},
    Crystal, KPoint,
};
use crate::{
    math::{
        fft::Fft3,
        linalg::{davidson, eigen, rmm_diis},
        storage::{MatrixSource, StoredMatrix},
    },
    models::xc,
    product,
    quantum::C64,
    Buffer, Level, Reservation, Result,
};
use nalgebra::{DMatrix, DVector};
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
pub struct PeriodicResult {
    pub energy: f64,
    pub free_energy: f64,
    pub extrapolated_energy: f64,
    pub fermi: f64,
    pub converged: bool,
    pub history: Vec<Iteration>,
    pub eigenvalues: Vec<Vec<f64>>,
    pub occupations: Vec<Vec<f64>>,
    pub coefficients: Vec<StoredMatrix>,
    pub matrices: Vec<StoredMatrix>,
    pub density: Buffer<f64>,
    pub moments: Buffer<C64>,
    pub potential: Buffer<f64>,
    pub moment_potential: Buffer<C64>,
    pub kinetic_density: Option<Buffer<f64>>,
    pub kinetic_potential: Option<Buffer<f64>>,
    pub terms: [f64; 5],
    pub magnetization: f64,
    pub spin_orbit_energy: Option<f64>,
    /// `E_U` (Hartree, already inside `energy`); `Some` only when the snapshot has a `hubbard` object.
    pub hubbard_energy: Option<f64>,
    /// Shell occupations and operators of a DFT+U run.
    pub hubbard: Option<super::hubbard::Report>,
    pub options: Options,
    _memory: Reservation,
}
pub(super) fn sym_field(c: &Crystal, field: &[f64], out: &mut [f64]) {
    if c.permutations.is_empty() {
        out.copy_from_slice(field);
        return;
    }
    for k in 0..field.len() {
        out[k] =
            c.permutations.iter().map(|p| field[p[k]]).sum::<f64>() / c.permutations.len() as f64;
    }
}

/// Returns `sigma_TR * det(R) R` for every kept magnetic operation when `c.permutations` is
/// nonempty (each entry maps axial vectors `m`, `v_spin`, `tau_vec`, `d_k` from the crystal
/// frame to its star image).
pub(super) fn magnetic_axial_rotations(c: &Crystal) -> Result<Vec<nalgebra::Matrix3<f64>>> {
    let description = c.description.as_ref().ok_or_else(|| {
        invalid("symmetrizing magnetic spinor fields requires the setup description")
    })?;
    let group = description.point_group.as_ref().ok_or_else(|| {
        invalid("symmetrizing magnetic spinor fields requires the point group rotations")
    })?;
    let flags = description
        .operations
        .as_ref()
        .and_then(|o| o.anti_unitary.as_ref())
        .ok_or_else(|| {
            invalid("symmetrizing magnetic spinor fields requires anti_unitary operation flags")
        })?;
    if group.len() != c.permutations.len() || flags.len() != c.permutations.len() {
        return Err(invalid(
            "magnetic spinor symmetry operations do not match the crystal's permutations",
        ));
    }
    Ok(group
        .rotations()
        .iter()
        .zip(flags)
        .map(|(r, &anti)| r * (r.determinant() * if anti { -1. } else { 1. }))
        .collect())
}

/// Symmetrizes a 4-component spinor Pauli field `[n_or_v0, mx_or_vx, my_or_vy, mz_or_vz]` (`4 * n`)
/// under the magnetic little group: channel 0 as a scalar, channels 1..4 as an axial vector
/// transformed by `sigma_TR * det(R) R` (`sigma_TR = -1` for anti-unitary `T * g`, `+1` for unitary `g`).
pub(super) fn sym_pauli_fields(c: &Crystal, fields: &[f64], out: &mut [f64]) -> Result<()> {
    let n = c.grid.index.points();
    if fields.len() != 4 * n || out.len() != 4 * n {
        return Err(invalid("spinor Pauli fields must match 4 * grid points"));
    }
    if c.permutations.is_empty() {
        out.copy_from_slice(fields);
        return Ok(());
    }
    sym_field(c, &fields[..n], &mut out[..n]);
    let axial_t: Vec<nalgebra::Matrix3<f64>> = magnetic_axial_rotations(c)?
        .into_iter()
        .map(|m| m.transpose())
        .collect();
    let inv_n = 1. / c.permutations.len() as f64;
    for k in 0..n {
        let mut sum = nalgebra::Vector3::<f64>::zeros();
        for (perm, m_t) in c.permutations.iter().zip(&axial_t) {
            let p = perm[k];
            sum +=
                m_t * nalgebra::Vector3::new(fields[n + p], fields[2 * n + p], fields[3 * n + p]);
        }
        let avg = sum * inv_n;
        out[n + k] = avg[0];
        out[2 * n + k] = avg[1];
        out[3 * n + k] = avg[2];
    }
    Ok(())
}
pub(super) fn reciprocal(c: &Crystal, fft: &mut Fft3, input: &[f64]) -> Result<Buffer<C64>> {
    let mut out = c.context.allocate::<C64>(input.len())?;
    for (a, &b) in out.as_mut_slice().iter_mut().zip(input) {
        *a = C64::new(b, 0.);
    }
    fft.transform(out.as_mut_slice(), false)?;
    for (k, v) in out.as_mut_slice().iter_mut().enumerate() {
        *v *= c.phase.as_slice()[k] * c.grid.index.dv();
    }
    Ok(out)
}
fn inverse(c: &Crystal, fft: &mut Fft3, input: &[C64]) -> Result<Buffer<f64>> {
    let mut out = c.context.allocate::<C64>(input.len())?;
    for (k, value) in input.iter().enumerate() {
        out.as_mut_slice()[k] = value * c.phase.as_slice()[k].conj() / c.grid.index.dv();
    }
    fft.transform(out.as_mut_slice(), true)?;
    let mut real = c.context.allocate::<f64>(input.len())?;
    for (r, v) in real.as_mut_slice().iter_mut().zip(out.as_slice()) {
        *r = v.re;
    }
    Ok(real)
}
pub(super) fn derivative_into(
    c: &Crystal,
    fft: &mut Fft3,
    input: &[f64],
    axis: usize,
    work: &mut [C64],
    out: &mut [f64],
) -> Result<()> {
    let n = c.grid.index.points();
    if input.len() != n || work.len() != n || out.len() != n {
        return Err(invalid("derivative buffer lengths must match grid"));
    }
    for (k, value) in input.iter().enumerate() {
        work[k] = C64::new(*value, 0.);
    }
    fft.transform(work, false)?;
    for k in 0..n {
        work[k] *= C64::new(0., c.xc_wave.as_slice()[axis * n + k]);
    }
    fft.transform(work, true)?;
    for k in 0..n {
        out[k] = work[k].re;
    }
    Ok(())
}

pub(super) fn derivative(
    c: &Crystal,
    fft: &mut Fft3,
    input: &[f64],
    axis: usize,
) -> Result<Buffer<f64>> {
    let n = c.grid.index.points();
    let mut work = c.context.allocate::<C64>(n)?;
    let mut real = c.context.allocate::<f64>(n)?;
    derivative_into(
        c,
        fft,
        input,
        axis,
        work.as_mut_slice(),
        real.as_mut_slice(),
    )?;
    Ok(real)
}
struct Electro {
    potential: Buffer<f64>,
    moments: Buffer<C64>,
}
pub(super) fn electrostatic_energy(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    q: &[C64],
) -> Result<f64> {
    let n = c.grid.index.points();
    let h = c.channels;
    let volume = n as f64 * c.grid.index.dv();
    let rho = reciprocal(c, fft, rho)?;
    let mut hats = c.context.allocate::<C64>(n)?;
    let mut staged = c.context.allocate::<C64>(n)?;
    let mut energy = c.eion + c.ion_constant;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = c.hats.slice(a * n, staged.as_mut_slice())?;
        for k in 0..n {
            hats.as_mut_slice()[k] += charge * table[k];
        }
    }
    for k in 0..n {
        energy += c.kernel.as_slice()[k]
            * (0.5 * rho.as_slice()[k].norm_sqr()
                + (rho.as_slice()[k].conj() * (hats.as_slice()[k] + c.ion.as_slice()[k])).re)
            / volume;
    }
    for a in 0..h {
        let uq = (0..h)
            .map(|b| c.u.as_slice()[a * h + b] * q[b])
            .sum::<C64>();
        energy += (0.5 * q[a].conj() * uq
            + q[a].conj() * c.uion.as_slice()[a]
            + q[a] * c.linear.as_slice()[a])
            .re;
    }
    Ok(energy)
}
fn electrostatic(c: &Crystal, fft: &mut Fft3, rho: &[f64], q: &[C64]) -> Result<Electro> {
    let n = c.grid.index.points();
    let h = c.channels;
    let volume = n as f64 * c.grid.index.dv();
    let rho = reciprocal(c, fft, rho)?;
    let mut hats = c.context.allocate::<C64>(n)?;
    // One channel at a time: a stack on disk is read into this one reusable row.
    let mut staged = c.context.allocate::<C64>(n)?;
    let mut potential = c.context.allocate::<C64>(n)?;
    let mut moments = c.context.allocate::<C64>(h)?;
    for (a, &charge) in q.iter().enumerate().take(h) {
        let table = c.hats.slice(a * n, staged.as_mut_slice())?;
        for k in 0..n {
            hats.as_mut_slice()[k] += charge * table[k];
        }
        moments.as_mut_slice()[a] = (0..n)
            .map(|k| c.kernel.as_slice()[k] * rho.as_slice()[k].conj() * table[k])
            .sum::<C64>()
            / volume;
    }
    for k in 0..n {
        potential.as_mut_slice()[k] =
            c.kernel.as_slice()[k] * (rho.as_slice()[k] + hats.as_slice()[k] + c.ion.as_slice()[k]);
    }
    for a in 0..h {
        moments.as_mut_slice()[a] += (0..h)
            .map(|b| q[b].conj() * c.u.as_slice()[b * h + a])
            .sum::<C64>()
            + c.uion.as_slice()[a].conj()
            + c.linear.as_slice()[a];
    }
    Ok(Electro {
        potential: inverse(c, fft, potential.as_slice())?,
        moments,
    })
}
pub(super) fn exchange_correlation(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    tau: Option<&[f64]>,
) -> Result<super::fields::Terms> {
    if c.spinor {
        return super::spinor::exchange_correlation(c, fft, rho, tau);
    }
    collinear_xc(c, fft, rho, tau, c.spins)
}
pub(super) fn collinear_xc_energy(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    spins: usize,
) -> Result<f64> {
    if !matches!(c.functional.as_str(), "lda" | "pbe") {
        return Ok(super::fields::evaluate(c, fft, rho, None, spins)?.energy);
    }
    let n = c.grid.index.points();
    let ctx = &c.context;
    let mut densities = ctx.allocate::<f64>(2 * n)?;
    for spin in 0..2 {
        for k in 0..n {
            densities.as_mut_slice()[spin * n + k] = (if spins == 1 {
                0.5 * rho[k]
            } else {
                rho[spin * n + k]
            } + 0.5 * c.core.as_slice()[k])
                .max(0.);
        }
    }
    let mut gradients = ctx.allocate::<f64>(6 * n)?;
    if c.functional == "pbe" {
        let mut work = ctx.allocate::<C64>(n)?;
        for s in 0..2 {
            for a in 0..3 {
                derivative_into(
                    c,
                    fft,
                    &densities.as_slice()[s * n..(s + 1) * n],
                    a,
                    work.as_mut_slice(),
                    &mut gradients.as_mut_slice()[(3 * s + a) * n..(3 * s + a + 1) * n],
                )?;
            }
        }
    }
    let mut energy = 0.;
    for k in 0..n {
        let mut sigma = [0.; 3];
        let live = densities.as_slice()[k] + densities.as_slice()[n + k] > 1e-10;
        if live {
            for a in 0..3 {
                let u = gradients.as_slice()[a * n + k];
                let d = gradients.as_slice()[(a + 3) * n + k];
                sigma[0] += u * u;
                sigma[1] += u * d;
                sigma[2] += d * d;
            }
        }
        let (f, _df) = xc::partials_relativistic(
            &c.functional,
            [
                densities.as_slice()[k],
                densities.as_slice()[n + k],
                sigma[0],
                sigma[1],
                sigma[2],
            ],
            c.relativistic,
        )?;
        energy += f;
    }
    Ok(energy * c.grid.index.dv())
}
pub(super) fn collinear_xc(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    tau: Option<&[f64]>,
    spins: usize,
) -> Result<super::fields::Terms> {
    if !matches!(c.functional.as_str(), "lda" | "pbe") {
        return super::fields::evaluate(c, fft, rho, tau, spins);
    }
    let n = c.grid.index.points();
    let ctx = &c.context;
    let mut densities = ctx.allocate::<f64>(2 * n)?;
    for spin in 0..2 {
        for k in 0..n {
            densities.as_mut_slice()[spin * n + k] = (if spins == 1 {
                0.5 * rho[k]
            } else {
                rho[spin * n + k]
            } + 0.5 * c.core.as_slice()[k])
                .max(0.);
        }
    }
    let mut gradients = ctx.allocate::<f64>(6 * n)?;
    let mut flux = ctx.allocate::<f64>(6 * n)?;
    let mut potential = ctx.allocate::<f64>(2 * n)?;
    let mut work_complex = ctx.allocate::<C64>(n)?;
    if c.functional == "pbe" {
        for s in 0..2 {
            for a in 0..3 {
                derivative_into(
                    c,
                    fft,
                    &densities.as_slice()[s * n..(s + 1) * n],
                    a,
                    work_complex.as_mut_slice(),
                    &mut gradients.as_mut_slice()[(3 * s + a) * n..(3 * s + a + 1) * n],
                )?;
            }
        }
    }
    let mut energy = 0.;
    for k in 0..n {
        let mut sigma = [0.; 3];
        let live = densities.as_slice()[k] + densities.as_slice()[n + k] > 1e-10;
        if live {
            for a in 0..3 {
                let u = gradients.as_slice()[a * n + k];
                let d = gradients.as_slice()[(a + 3) * n + k];
                sigma[0] += u * u;
                sigma[1] += u * d;
                sigma[2] += d * d;
            }
        }
        let (f, df) = xc::partials_relativistic(
            &c.functional,
            [
                densities.as_slice()[k],
                densities.as_slice()[n + k],
                sigma[0],
                sigma[1],
                sigma[2],
            ],
            c.relativistic,
        )?;
        energy += f;
        potential.as_mut_slice()[k] = df[0];
        potential.as_mut_slice()[n + k] = df[1];
        if live && c.functional == "pbe" {
            for a in 0..3 {
                let u = gradients.as_slice()[a * n + k];
                let d = gradients.as_slice()[(a + 3) * n + k];
                flux.as_mut_slice()[a * n + k] = 2. * df[2] * u + df[3] * d;
                flux.as_mut_slice()[(a + 3) * n + k] = 2. * df[4] * d + df[3] * u;
            }
        }
    }
    if c.functional == "pbe" {
        let mut divergence_real = ctx.allocate::<f64>(n)?;
        for s in 0..2 {
            for a in 0..3 {
                derivative_into(
                    c,
                    fft,
                    &flux.as_slice()[(s * 3 + a) * n..(s * 3 + a + 1) * n],
                    a,
                    work_complex.as_mut_slice(),
                    divergence_real.as_mut_slice(),
                )?;
                for k in 0..n {
                    potential.as_mut_slice()[s * n + k] -= divergence_real.as_slice()[k];
                }
            }
        }
    }
    let mut result = ctx.allocate::<f64>(spins * n)?;
    for s in 0..spins {
        for k in 0..n {
            let raw = if spins == 1 {
                rho[k] + c.core.as_slice()[k]
            } else {
                rho[s * n + k] + 0.5 * c.core.as_slice()[k]
            };
            result.as_mut_slice()[s * n + k] = if raw < 0. {
                0.
            } else {
                potential.as_slice()[s * n + k]
            };
        }
    }
    Ok(super::fields::Terms {
        energy: energy * c.grid.index.dv(),
        potential: result,
        kinetic_potential: None,
        gradients: (c.functional == "pbe").then_some(gradients),
        flux: (c.functional == "pbe").then_some(flux),
        nonlocal_source: None,
        core: None,
    })
}
pub(super) struct LocalPotential {
    pub(super) local: Buffer<f64>,
    pub(super) moments: Buffer<C64>,
    pub(super) kinetic: Option<Buffer<f64>>,
}
pub(super) fn local_potential(
    c: &Crystal,
    fft: &mut Fft3,
    rho: &[f64],
    q: &[C64],
    tau: Option<&[f64]>,
) -> Result<LocalPotential> {
    let n = c.grid.index.points();
    let mut total = c.context.allocate::<f64>(n)?;
    for k in 0..n {
        total.as_mut_slice()[k] = if c.spinor {
            rho[k]
        } else {
            (0..c.spins).map(|s| rho[s * n + k]).sum()
        };
    }
    let electro = electrostatic(c, fft, total.as_slice(), q)?;
    let terms = exchange_correlation(c, fft, rho, tau)?;
    let mut xc = terms.potential;
    let mut kinetic = terms.kinetic_potential;
    if c.spinor && !c.time_reversal {
        let mut work = c.context.allocate::<f64>(4 * n)?;
        work.as_mut_slice().copy_from_slice(xc.as_slice());
        for k in 0..n {
            work.as_mut_slice()[k] += electro.potential.as_slice()[k];
        }
        sym_pauli_fields(c, work.as_slice(), xc.as_mut_slice())?;
        if let Some(v) = &mut kinetic {
            work.as_mut_slice().copy_from_slice(v.as_slice());
            sym_pauli_fields(c, work.as_slice(), v.as_mut_slice())?;
        }
    } else {
        let mut work = c.context.allocate::<f64>(n)?;
        for s in 0..c.field_channels() {
            for k in 0..n {
                work.as_mut_slice()[k] = xc.as_slice()[s * n + k]
                    + if !c.spinor || s == 0 {
                        electro.potential.as_slice()[k]
                    } else {
                        0.
                    };
            }
            sym_field(
                c,
                work.as_slice(),
                &mut xc.as_mut_slice()[s * n..(s + 1) * n],
            );
            if let Some(v) = &mut kinetic {
                work.as_mut_slice()
                    .copy_from_slice(&v.as_slice()[s * n..(s + 1) * n]);
                sym_field(
                    c,
                    work.as_slice(),
                    &mut v.as_mut_slice()[s * n..(s + 1) * n],
                );
            }
        }
    }
    Ok(LocalPotential {
        local: xc,
        moments: electro.moments,
        kinetic,
    })
}
pub fn diagonalize(
    c: &Crystal,
    data: &KPoint,
    v: &[f64],
    w: &[C64],
    kinetic_potential: Option<&[f64]>,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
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
pub fn diagonalize_with(
    c: &Crystal,
    data: &KPoint,
    v: &[f64],
    w: &[C64],
    kinetic_potential: Option<&[f64]>,
    hubbard: Option<&Matrix>,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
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
pub fn diagonalize_with_exchange(
    c: &Crystal,
    data: &KPoint,
    v: &[f64],
    w: &[C64],
    kinetic_potential: Option<&[f64]>,
    hubbard: Option<&Matrix>,
    exchange: Option<&Matrix>,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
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

pub fn diagonalize_with_solver(
    c: &Crystal,
    data: &KPoint,
    v: &[f64],
    w: &[C64],
    kinetic_potential: Option<&[f64]>,
    hubbard: Option<&Matrix>,
    exchange: Option<&Matrix>,
    eigensolver: Eigensolver,
    switch_tolerance: f64,
    current_residual: f64,
    previous_y: Option<&Matrix>,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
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

pub fn diagonalize_with_solver_ws(
    c: &Crystal,
    data: &KPoint,
    v: &[f64],
    w: &[C64],
    kinetic_potential: Option<&[f64]>,
    hubbard: Option<&Matrix>,
    exchange: Option<&Matrix>,
    eigensolver: Eigensolver,
    switch_tolerance: f64,
    current_residual: f64,
    previous_y: Option<&Matrix>,
    projector_ws: Option<&mut crate::math::projection::ComplexProjectorWorkspace>,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
    diagonalize_with_solver_ws_irreps(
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
        projector_ws,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn diagonalize_with_solver_ws_irreps(
    c: &Crystal,
    data: &KPoint,
    v: &[f64],
    w: &[C64],
    kinetic_potential: Option<&[f64]>,
    hubbard: Option<&Matrix>,
    exchange: Option<&Matrix>,
    eigensolver: Eigensolver,
    switch_tolerance: f64,
    current_residual: f64,
    previous_y: Option<&Matrix>,
    projector_ws: Option<&mut crate::math::projection::ComplexProjectorWorkspace>,
    irrep_projectors: Option<&super::irreps::IrrepProjectors>,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
    if c.spinor {
        return super::spinor::diagonalize_with_solver_and_irreps(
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
            irrep_projectors,
        );
    }
    let h = hamiltonian(
        c,
        data,
        v,
        w,
        kinetic_potential,
        hubbard,
        exchange,
        projector_ws,
    )?;
    let h_ortho = data.lowdin.adjoint() * h * &data.lowdin;
    let h_ortho = (&h_ortho + h_ortho.adjoint()) * C64::new(0.5, 0.);

    let (eps, y) = match eigensolver {
        Eigensolver::Direct => eigen(h_ortho)?,
        Eigensolver::Davidson => davidson(&h_ortho, previous_y, 1e-6, 4)?,
        Eigensolver::RmmDiis => {
            if let Some(y_prev) = previous_y {
                rmm_diis(&h_ortho, y_prev, 1e-6, 3)?
            } else {
                eigen(h_ortho)?
            }
        }
        Eigensolver::Mixed => {
            if current_residual < switch_tolerance {
                if let Some(y_prev) = previous_y {
                    rmm_diis(&h_ortho, y_prev, 1e-6, 3)?
                } else {
                    davidson(&h_ortho, previous_y, 1e-6, 4)?
                }
            } else {
                davidson(&h_ortho, previous_y, 1e-6, 4)?
            }
        }
    };
    Ok((eps, &data.lowdin * &y, y))
}
/// The collinear Kohn-Sham matrix `H(k)` of one spin channel in the non-orthogonal Bloch basis
/// (Hermitized), from the local potential `v`, the moment potentials `w`, the meta-GGA `v_tau`, the
/// DFT+U operator and the exact exchange: the matrix [`diagonalize_with_solver_ws`] diagonalizes
/// in the Loewdin frame, and the one the real-time step (`periodic::realtime`) propagates with.
#[allow(clippy::too_many_arguments)]
pub(super) fn hamiltonian(
    c: &Crystal,
    data: &KPoint,
    v: &[f64],
    w: &[C64],
    kinetic_potential: Option<&[f64]>,
    hubbard: Option<&Matrix>,
    exchange: Option<&Matrix>,
    projector_ws: Option<&mut crate::math::projection::ComplexProjectorWorkspace>,
) -> Result<Matrix> {
    let m = c.m;
    let p = c.p;
    let n = c.grid.index.points();
    let mut operator = Matrix::from_fn(p, p, |i, j| {
        (0..c.channels)
            .map(|a| w[a] * c.blocks.as_slice()[(a * p + i) * p + j])
            .sum()
    });
    if let Some(extra) = hubbard {
        operator += extra;
    }
    let mut field = c.context.allocate::<f64>(n)?;
    if v.len() != n {
        return Err(invalid("local periodic potential must match the grid"));
    }
    for (to, from) in field.as_mut_slice().iter_mut().zip(v) {
        *to = from * c.grid.index.dv();
    }
    // The orbital stack is streamed tile by tile: a stack on disk is never read back whole.
    let mut fallback_ws;
    let ws = match projector_ws {
        Some(ws) => ws,
        None => {
            fallback_ws =
                crate::math::projection::ComplexProjectorWorkspace::new(&c.context, m, n)?;
            &mut fallback_ws
        }
    };
    let local = ws.project(&data.psi, field.as_slice())?;
    let mut h = &data.fixed
        + &data.projections * operator * data.projections.adjoint()
        + Matrix::from_column_slice(m, m, local);
    drop(field);
    if let Some(v) = kinetic_potential {
        let operator = super::fields::kinetic_operator(c, data, v)?;
        for a in 0..m {
            for b in 0..m {
                h[(a, b)] += operator.as_slice()[a + b * m];
            }
        }
    }
    if let Some(k) = exchange {
        h -= k * C64::new(c.require_screened_exchange()?.1, 0.);
    }
    Ok((&h + h.adjoint()) * C64::new(0.5, 0.))
}

/// The fields of [`bare_hamiltonian`]: the electrostatic potential on the grid and the channel
/// potentials of zero electron density (the Gaussian ions' field, `conj(u_ion) + linear`).
pub(super) fn bare_fields(c: &Crystal) -> Result<(Buffer<f64>, Buffer<C64>)> {
    let n = c.grid.index.points();
    let mut fft = Fft3::new(&c.context, c.grid.index.shape())?;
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
    hamiltonian(
        c,
        point,
        potential.as_slice(),
        moments.as_slice(),
        None,
        None,
        None,
        None,
    )
}

/// The Hartree energy of the electrons of the density matrices `matrices` (one spin channel, the
/// solver's layout): the part of the crystal's electrostatic energy quadratic in the density,
/// `(E(rho, q) + E(-rho, -q)) / 2 - E(0, 0)`. The audit of the two-body integrals of the PAW-LCAO
/// supercell (`molecular::periodic::paw`) against the crystal's own electrostatics.
pub fn hartree_energy(c: &Crystal, matrices: &[crate::math::storage::StoredMatrix]) -> Result<f64> {
    if c.spins != 1 || c.spinor {
        return Err(invalid("the Hartree audit takes one scalar spin channel"));
    }
    let (rho, q) = density(c, matrices)?;
    let n = c.grid.index.points();
    let mut fft = Fft3::new(&c.context, c.grid.index.shape())?;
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
pub(super) fn kpoint_lanes(c: &Crystal, tasks: usize) -> Result<usize> {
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
pub(super) fn accumulate_densities<'a>(
    c: &'a Crystal,
    terms: usize,
    term: impl Fn(usize) -> Result<(&'a KPoint, Matrix, f64, usize)> + Sync,
    out: &mut [f64],
) -> Result<()> {
    use crate::math::projection::{density_tile, hermitian_density_tiles_accumulate_range};
    let n = c.grid.index.points();
    let tile = density_tile(n);
    let tiles = n.div_ceil(tile);
    let lanes = c.context.lanes(Level::Threads, tiles);
    let bounds: Vec<usize> = (0..=lanes)
        .map(|l| (l * tiles / lanes * tile).min(n))
        .collect();
    // Lane `l` owns points `bounds[l]..bounds[l + 1]` of every channel.
    let mut ranges: Vec<(usize, Vec<&mut [f64]>)> =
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
                hermitian_density_tiles_accumulate_range(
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

pub(super) fn density(
    c: &Crystal,
    matrices: &[StoredMatrix],
) -> Result<(Buffer<f64>, Buffer<C64>)> {
    if c.spinor {
        return super::spinor::density(c, matrices);
    }
    let n = c.grid.index.points();
    let p = c.p;
    let nk = c.points.len();
    let mut rho = c.context.allocate::<f64>(c.spins * n)?;
    let mut q = c.context.allocate::<C64>(c.channels)?;
    let mut projected = Matrix::zeros(p, p);
    for s in 0..c.spins {
        let mut raw = c.context.allocate::<f64>(n)?;
        for (k, data) in c.points.iter().enumerate() {
            let d = matrices[s * nk + k].matrix(&c.context)?;
            projected +=
                data.projections.adjoint() * &*d * &data.projections * C64::new(data.weight, 0.);
        }
        accumulate_densities(
            c,
            nk,
            |k| {
                let point = &c.points[k];
                Ok((
                    point,
                    (*matrices[s * nk + k].matrix(&c.context)?).clone(),
                    point.weight,
                    0,
                ))
            },
            raw.as_mut_slice(),
        )?;
        sym_field(
            c,
            raw.as_slice(),
            &mut rho.as_mut_slice()[s * n..(s + 1) * n],
        );
    }
    let mut raw = c.context.allocate::<C64>(c.channels)?;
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
pub(super) fn energy(
    c: &Crystal,
    fft: &mut Fft3,
    matrices: &[StoredMatrix],
    rho: &[f64],
    q: &[C64],
    tau: Option<&[f64]>,
) -> Result<[f64; 4]> {
    let n = c.grid.index.points();
    let mut total = c.context.allocate::<f64>(n)?;
    for k in 0..n {
        total.as_mut_slice()[k] = if c.spinor {
            rho[k]
        } else {
            (0..c.spins).map(|s| rho[s * n + k]).sum()
        };
    }
    let band = (0..c.spins)
        .flat_map(|s| c.points.iter().enumerate().map(move |(k, d)| (s, k, d)))
        .map(|(s, k, d)| {
            let matrix = matrices[s * c.points.len() + k].matrix(&c.context)?;
            if c.spinor {
                Ok(d.weight * super::spinor::fixed_energy(d, &matrix, c.m))
            } else {
                Ok(d.weight * (&*matrix * &d.fixed).trace().re)
            }
        })
        .sum::<Result<f64>>()?;
    let electro_energy = electrostatic_energy(c, fft, total.as_slice(), q)?;
    let xc_energy = if c.spinor || !matches!(c.functional.as_str(), "lda" | "pbe") {
        exchange_correlation(c, fft, rho, tau)?.energy
    } else {
        collinear_xc_energy(c, fft, rho, c.spins)?
    };
    Ok([band, electro_energy, xc_energy, c.constant])
}
fn pack(c: &Crystal, rho: &[f64], q: &[C64], tau: Option<&[f64]>) -> Vec<C64> {
    let n = c.grid.index.points();
    let fields = c.field_channels() * n;
    let end = fields + c.channels;
    let mut x = vec![C64::default(); end + tau.map_or(0, |t| t.len())];
    if c.spinor {
        for (to, &from) in x[..fields].iter_mut().zip(rho) {
            *to = C64::new(from, 0.);
        }
    } else {
        for k in 0..n {
            x[k] = C64::new(
                if c.spins == 1 {
                    rho[k]
                } else {
                    rho[k] + rho[n + k]
                },
                0.,
            );
            if c.spins == 2 {
                x[n + k] = C64::new(rho[k] - rho[n + k], 0.);
            }
        }
    }
    x[fields..end].copy_from_slice(q);
    if let Some(tau) = tau {
        for (to, &from) in x[end..].iter_mut().zip(tau) {
            *to = C64::new(from, 0.);
        }
    }
    x
}
fn unpack(c: &Crystal, x: &[C64], rho: &mut [f64], q: &mut [C64], tau: Option<&mut [f64]>) {
    let n = c.grid.index.points();
    let fields = c.field_channels() * n;
    if c.spinor {
        for (to, from) in rho.iter_mut().zip(&x[..fields]) {
            *to = from.re;
        }
    } else {
        for k in 0..n {
            if c.spins == 1 {
                rho[k] = x[k].re;
            } else {
                rho[k] = 0.5 * (x[k] + x[n + k]).re;
                rho[n + k] = 0.5 * (x[k] - x[n + k]).re;
            }
        }
    }
    let end = fields + c.channels;
    q.copy_from_slice(&x[fields..end]);
    if let Some(tau) = tau {
        for (to, from) in tau.iter_mut().zip(&x[end..]) {
            *to = from.re;
        }
    }
}
/// The growth of the squared residual, over the smallest one the history holds, at which a
/// restarting mixer drops its history ([`Crystal::solve_with`]): 4 is a doubling of the norm.
/// Measured on the flipped-moment Ni triangle with U (`periodic_magnetic_symmetry`): a doubling
/// converges the stalled run in 116 iterations, tripling it in 189, and 1.4 times not within 200.
const MIXER_RESTART: f64 = 4.;

struct Mixer {
    history: Vec<(StoredMatrix, StoredMatrix)>,
    gram: Vec<Vec<f64>>,
    spec: Option<Buffer<C64>>,
    /// `Some(factor)`: start the history again when the residual grows past `factor` times the
    /// smallest squared residual in it. `None` is the plain mixer.
    restart: Option<f64>,
}
impl Mixer {
    fn next(
        &mut self,
        c: &Crystal,
        fft: &mut Fft3,
        input: Vec<C64>,
        output: Vec<C64>,
        options: &Options,
        warmup: bool,
        unit_from: usize,
    ) -> Result<Vec<C64>> {
        let residual = output
            .iter()
            .zip(&input)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let use_diis = options.algorithm == ScfAlgorithm::Diis && options.history > 1 && !warmup;
        let (mut x, mut r) = if !use_diis {
            (input, residual)
        } else {
            if self.history.len() >= options.history {
                self.history.remove(0);
                self.gram.remove(0);
                for row in &mut self.gram {
                    row.remove(0);
                }
            }
            let archive = c
                .context
                .offloads(product(&[input.len(), 16, 2, options.history])?);
            let field_limit = c.grid.index.points() * c.field_channels();
            let channel_limit = field_limit + c.channels;
            let dv = c.grid.index.dv();
            let mut new_row = Vec::with_capacity(self.history.len() + 1);
            for (i, hist) in self.history.iter().enumerate() {
                let old_r = hist.1.matrix(&c.context)?;
                let dot: f64 = old_r
                    .iter()
                    .zip(residual.iter())
                    .enumerate()
                    .map(|(k, (a, b))| {
                        (a.conj() * b).re
                            * if (k < field_limit || k >= channel_limit) && k < unit_from {
                                dv
                            } else {
                                1.
                            }
                    })
                    .sum();
                self.gram[i].push(dot);
                new_row.push(dot);
            }
            let self_dot: f64 = residual
                .iter()
                .enumerate()
                .map(|(k, a)| {
                    a.norm_sqr()
                        * if (k < field_limit || k >= channel_limit) && k < unit_from {
                            dv
                        } else {
                            1.
                        }
                })
                .sum();
            new_row.push(self_dot);
            // A residual that has grown past the best one stored means the steps in the history
            // describe a region the iteration has left (an unstable direction of the mixed
            // state): the extrapolation from them is no longer a descent. Start the history again.
            if let Some(factor) = self.restart {
                let smallest = self
                    .gram
                    .iter()
                    .enumerate()
                    .map(|(i, row)| row[i])
                    .fold(f64::INFINITY, f64::min);
                if self_dot > factor * smallest {
                    self.history.clear();
                    self.gram.clear();
                    new_row = vec![self_dot];
                }
            }
            self.gram.push(new_row);

            self.history.push((
                StoredMatrix::new(&c.context, Matrix::from_vec(input.len(), 1, input), archive)?,
                StoredMatrix::new(
                    &c.context,
                    Matrix::from_vec(residual.len(), 1, residual),
                    archive,
                )?,
            ));
            let h = self.history.len();
            let mut b = DMatrix::<f64>::zeros(h + 1, h + 1);
            for i in 0..h {
                for j in 0..h {
                    b[(i, j)] = self.gram[i][j];
                }
                b[(i, h)] = -1.;
                b[(h, i)] = -1.;
            }
            let mut rhs = DVector::zeros(h + 1);
            rhs[h] = -1.;
            let alpha = b
                .lu()
                .solve(&rhs)
                .filter(|a| a.iter().all(|v| v.is_finite() && v.abs() < 1e12));
            let mut x = vec![C64::default(); output.len()];
            let mut r = x.clone();
            for i in 0..h {
                let a = alpha
                    .as_ref()
                    .map_or(if i == h - 1 { 1. } else { 0. }, |a| a[i]);
                let input = self.history[i].0.matrix(&c.context)?;
                let residual = self.history[i].1.matrix(&c.context)?;
                for k in 0..x.len() {
                    x[k] += a * input[k];
                    r[k] += a * residual[k];
                }
            }
            (x, r)
        };
        let n = c.grid.index.points();
        if self.spec.as_ref().map_or(true, |b| b.as_slice().len() != n) {
            self.spec = Some(c.context.allocate::<C64>(n)?);
        }
        let spec = self.spec.as_mut().unwrap();
        spec.as_mut_slice().copy_from_slice(&r[..n]);
        fft.transform(spec.as_mut_slice(), false)?;
        for k in 0..n {
            spec.as_mut_slice()[k] *= c.kerker.as_slice()[k];
        }
        fft.transform(spec.as_mut_slice(), true)?;
        for (k, r) in r.iter_mut().enumerate().take(n) {
            *r = C64::new(spec.as_slice()[k].re, 0.);
        }
        let spin_beta = options.spin_mixing.unwrap_or(options.mixing);
        if c.spins == 2 && (spin_beta - options.mixing).abs() > 1e-12 {
            for (x_val, r_val) in x[..n].iter_mut().zip(&r[..n]) {
                *x_val += options.mixing * r_val;
            }
            for (x_val, r_val) in x[n..2 * n].iter_mut().zip(&r[n..2 * n]) {
                *x_val += spin_beta * r_val;
            }
            for (x_val, r_val) in x[2 * n..].iter_mut().zip(&r[2 * n..]) {
                *x_val += options.mixing * r_val;
            }
        } else {
            for (x_val, r_val) in x.iter_mut().zip(&r) {
                *x_val += options.mixing * r_val;
            }
        }
        if x.iter().any(|v| !v.re.is_finite() || !v.im.is_finite()) {
            return Err(crate::Error::Kernel(
                "nonfinite periodic density mixing".into(),
            ));
        }
        Ok(x)
    }
}
impl Crystal {
    pub fn solve(&self, options: &Options) -> Result<PeriodicResult> {
        self.solve_with(options, None, None)
    }

    /// Solve SCF without precomputed double-group symmetry blocking (reference unblocked path).
    pub fn solve_unblocked(&self, options: &Options) -> Result<PeriodicResult> {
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
        let first =
            self.solve_from_hubbard(options, initial, shifts, None, None, true, hubbard_override)?;
        if first.converged {
            return Ok(first);
        }
        let retained = |error: &crate::Error| {
            // The retry holds the first run's arrays too: a budget it cannot fit keeps the first.
            matches!(
                error,
                crate::Error::Budget { .. }
                    | crate::Error::Allocation
                    | crate::Error::LayoutBudget(_)
            )
        };
        if let Some(spec) = hubbard_override.or(self.hubbard.as_ref()).filter(|h| {
            initial.is_none()
                && h.is_active()
                && h.shells
                    .iter()
                    .all(|s| matches!(s.seed, super::hubbard::Seed::Moment { .. }))
        }) {
            let mut best: Option<PeriodicResult> = None;
            for start in spec.integer_starts(self)? {
                let run = match self.solve_from_hubbard(
                    options,
                    None,
                    shifts,
                    Some(&start),
                    None,
                    true,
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
            match self.solve_from_hubbard(
                options,
                initial,
                shifts,
                None,
                Some(MIXER_RESTART),
                true,
                hubbard_override,
            ) {
                Ok(run) if run.converged => return Ok(run),
                Ok(_) => {}
                Err(error) if retained(&error) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(first)
    }

    fn solve_from_mode(
        &self,
        options: &Options,
        initial: Option<&PeriodicResult>,
        shifts: Option<&[Matrix]>,
        start: Option<&[Vec<C64>]>,
        restart: Option<f64>,
        use_double_group_blocking: bool,
    ) -> Result<PeriodicResult> {
        self.solve_from_hubbard(
            options,
            initial,
            shifts,
            start,
            restart,
            use_double_group_blocking,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_from_hubbard(
        &self,
        options: &Options,
        initial: Option<&PeriodicResult>,
        shifts: Option<&[Matrix]>,
        start: Option<&[Vec<C64>]>,
        restart: Option<f64>,
        use_double_group_blocking: bool,
        hubbard_override: Option<&super::hubbard::Spec>,
    ) -> Result<PeriodicResult> {
        let c = self;
        let ctx = &c.context;
        let n = c.grid.index.points();
        let nk = c.points.len();
        let m = c.bands();
        let meta = crate::models::functional(&c.functional)?.requires_tau;
        let hub = hubbard_override.or(c.hubbard.as_ref());
        let active = hub.is_some_and(|h| h.is_active());
        let hub_bytes = match hub {
            Some(h) => h.bytes(c)?,
            None => 0,
        };
        let hybrid = c.screened_exchange()?;
        // The spinor XC evaluates the collinear functional in the local spin frame
        // (`spinor::exchange_correlation`). rVV10 depends on the charge alone, n_up + n_dn, and
        // on its gradient, sigma_uu + 2 sigma_ud + sigma_dd = |grad n|^2, both exact in that
        // frame, so PBE+rVV10 is supported. A meta-GGA needs a spinor kinetic density, which the
        // spinor path does not build (F5c).
        // A meta-GGA (r2SCAN, r2SCAN+rVV10) uses the spinor kinetic density in the same frame
        // (`fields::kinetic_density`, `spinor::exchange_correlation`).
        let definition = crate::models::functional(&c.functional)?;
        if c.spinor && hybrid.is_none() && !matches!(definition.semilocal, "lda" | "pbe" | "r2scan")
        {
            return Err(invalid(
                "periodic spinor XC currently requires LDA, PBE, r2SCAN, their rVV10 forms or HSE06",
            ));
        }
        if let Some(sh) = shifts {
            let valid = |m: &Matrix| {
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
            || options.width <= 0.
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
            let retained = product(&[options.max_iterations, 128])?
                .checked_add(hub_bytes)
                .ok_or(crate::Error::Overflow)?;
            let archive_matrices = ctx.offloads(product(&[c.spins, nk, m, m, 32])?);
            // The mixed state: the fields, the moments and, for a hybrid, the exchange operators.
            let exchange_len = if hybrid.is_some() {
                super::exchange_state::len(c)
            } else {
                0
            };
            let mut memory = ctx.reserve(
                retained
                    .checked_add(product(&[
                        c.field_channels() * n * (1 + usize::from(meta))
                            + c.channels
                            + exchange_len,
                        16,
                        8,
                    ])?)
                    .ok_or(crate::Error::Overflow)?,
            )?;
            // The spin channel and k-point tasks of every iteration run on `kpts` lanes of the
            // layout, each with its own projector workspace and its share of the transient
            // matrix work; a layout whose lanes do not fit in the budget is refused, not shrunk.
            let tasks = product(&[c.spins, nk])?;
            let lanes = kpoint_lanes(c, tasks)?;
            let transient = product(&[c.p, c.p, 16, 12])?
                .checked_add(product(&[m, m, 16, 16])?)
                .ok_or(crate::Error::Overflow)?;
            let lanes = ctx.fit_lanes(
                Level::Kpts,
                lanes,
                transient
                    .checked_add(crate::math::projection::ComplexProjectorWorkspace::bytes(
                        m, n,
                    )?)
                    .ok_or(crate::Error::Overflow)?,
            )?;
            let _projector_work = ctx.reserve(product(&[c.p, c.p, 16, 12, lanes])?)?;
            let _matrix_work = ctx.reserve(product(&[m, m, 16, 16, lanes])?)?;
            let mut fft = Fft3::new(ctx, c.grid.index.shape())?;
            let mut rho = ctx.allocate::<f64>(c.field_channels() * n)?;
            let mut q = ctx.allocate::<C64>(c.channels)?;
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
                        rho.as_mut_slice()[k] =
                            0.5 * (c.initial.as_slice()[k] + c.initial_m.as_slice()[k]);
                        rho.as_mut_slice()[n + k] =
                            0.5 * (c.initial.as_slice()[k] - c.initial_m.as_slice()[k]);
                    }
                }
                q.as_mut_slice().copy_from_slice(c.initial_q.as_slice());
            }
            let mut tau = match (initial, meta) {
                (Some(init), true) => {
                    if let Some(k) = &init.kinetic_density {
                        let mut t = ctx.allocate::<f64>(k.as_slice().len())?;
                        t.as_mut_slice().copy_from_slice(k.as_slice());
                        Some(t)
                    } else {
                        Some(super::fields::initial_kinetic_density(c, options)?)
                    }
                }
                (None, true) => Some(super::fields::initial_kinetic_density(c, options)?),
                _ => None,
            };
            let mut previous = None;
            let mut history = vec![];
            let mut mixer = Mixer {
                history: vec![],
                gram: vec![],
                spec: None,
                restart,
            };
            let mut projector_ws: Vec<_> = (0..lanes)
                .map(|_| crate::math::projection::ComplexProjectorWorkspace::new(ctx, m, n).ok())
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
                    Some(start) => start.to_vec(),
                    None => h.start(c)?,
                },
                _ => vec![],
            };
            // Exact exchange of a hybrid: K_in defines the diagonalization, is mixed with the density
            // and starts at zero, the first iteration being the semilocal one.
            let mut exchange_in = match hybrid {
                Some(_) => super::exchange_state::zeros(c),
                None => vec![],
            };
            let irrep_blocks: Vec<Option<super::irreps::IrrepProjectors>> =
                if use_double_group_blocking && c.spinor {
                    ctx.map_independent(nk, |k_idx| {
                        super::irreps::IrrepProjectors::for_crystal_point(c, &c.points[k_idx])
                    })?
                } else {
                    vec![None; nk]
                };
            let mut exchange_energy = 0.0;
            let mut previous_y: Vec<Option<Matrix>> = vec![None; c.spins * nk];
            for iteration in 1..=options.max_iterations {
                let LocalPotential {
                    local: v,
                    moments: w,
                    kinetic: kinetic_potential,
                } = local_potential(
                    c,
                    &mut fft,
                    rho.as_slice(),
                    q.as_slice(),
                    tau.as_ref().map(|t| t.as_slice()),
                )?;
                let hub_operators = match hub {
                    Some(h) if active => Some(h.operators(c, &hub_in)?),
                    _ => None,
                };
                let effective_operators: Option<Vec<Matrix>> = match (hub_operators, shifts) {
                    (Some(mut ops), Some(sh)) => {
                        for (op, s) in ops.iter_mut().zip(sh) {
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
                        Some(ops)
                    }
                    (None, Some(sh)) => Some(sh.to_vec()),
                    (Some(ops), None) => Some(ops),
                    (None, None) => None,
                };
                let mut eigenvalues = vec![];
                let mut coefficients = vec![];
                let current_residual = history
                    .last()
                    .map_or(f64::INFINITY, |it: &Iteration| it.residual);
                // One task per spin channel and k-point (index `s * nk + k`), each today's serial
                // eigensolve on its own lane; the results are taken in index order, so they do
                // not depend on the layout.
                let solved = ctx.map_tasks(Level::Kpts, &mut projector_ws, tasks, |ws, idx| {
                    let (s, k_idx) = (idx / nk, idx % nk);
                    diagonalize_with_solver_ws_irreps(
                        c,
                        &c.points[k_idx],
                        if c.spinor {
                            v.as_slice()
                        } else {
                            &v.as_slice()[s * n..(s + 1) * n]
                        },
                        w.as_slice(),
                        // A spinor's v_tau, like its v, is one block per Pauli channel.
                        kinetic_potential.as_ref().map(|v| {
                            if c.spinor {
                                v.as_slice()
                            } else {
                                &v.as_slice()[s * n..(s + 1) * n]
                            }
                        }),
                        effective_operators.as_ref().map(|o| &o[s]),
                        hybrid.map(|_| &exchange_in[idx]),
                        options.eigensolver,
                        options.switch_tolerance,
                        current_residual,
                        previous_y[idx].as_ref(),
                        ws.as_mut(),
                        irrep_blocks[k_idx].as_ref(),
                    )
                })?;
                for (idx, (eps, coeff, y_ortho)) in solved.into_iter().enumerate() {
                    previous_y[idx] = Some(y_ortho);
                    eigenvalues.push(eps);
                    coefficients.push(StoredMatrix::new(ctx, coeff, archive_matrices)?);
                }
                let weights: Vec<_> = (0..c.spins)
                    .flat_map(|_| c.points.iter().map(|p| p.weight))
                    .collect();
                let degeneracy = c.degeneracy();
                let mu = spectrum::fermi(
                    &eigenvalues,
                    &weights,
                    c.electrons,
                    options.smearing,
                    options.width,
                    degeneracy,
                )?;
                let occupations: Vec<Vec<f64>> = eigenvalues
                    .iter()
                    .map(|e| {
                        e.iter()
                            .map(|e| {
                                degeneracy * options.smearing.occupation((e - mu) / options.width)
                            })
                            .collect()
                    })
                    .collect();
                let mut units = vec![(); lanes];
                let matrices = ctx
                    .map_tasks(Level::Kpts, &mut units, tasks, |_, idx| {
                        let c = coefficients[idx].matrix(ctx)?;
                        Ok(&*c
                            * Matrix::from_diagonal(&DVector::from_iterator(
                                m,
                                occupations[idx].iter().map(|f| C64::new(*f, 0.)),
                            ))
                            * c.adjoint())
                    })?
                    .into_iter()
                    .map(|d| StoredMatrix::new(ctx, d, archive_matrices))
                    .collect::<Result<Vec<_>>>()?;
                // A magnetic spinor: the output state at the spin-orbit-optimal rigid orientation.
                let (coefficients, matrices) = match super::spinor::optimal_rotation(c, &matrices)?
                {
                    Some(u) => {
                        let mut turned = Vec::with_capacity(coefficients.len());
                        for coefficient in &coefficients {
                            turned.push(StoredMatrix::new(
                                ctx,
                                super::spinor::rotate_rows(&*coefficient.matrix(ctx)?, c.m, &u),
                                archive_matrices,
                            )?);
                        }
                        let mut rotated = Vec::with_capacity(matrices.len());
                        for matrix in &matrices {
                            rotated.push(StoredMatrix::new(
                                ctx,
                                super::spinor::rotate_density(&*matrix.matrix(ctx)?, c.m, &u),
                                archive_matrices,
                            )?);
                        }
                        (turned, rotated)
                    }
                    None => (coefficients, matrices),
                };
                let (output, qout) = density(c, &matrices)?;
                let hub_out = match hub {
                    Some(h) if active => Some(h.occupations(c, &matrices)?),
                    _ => None,
                };
                let hub_energy = match (hub, &hub_out) {
                    (Some(h), Some(n)) => h.energy(c, n)?,
                    _ => 0.,
                };
                let tauout = if meta {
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
                let exchange_residual = hybrid.map(|(_, fraction)| {
                    super::exchange_state::residual(c, fraction, &exchange_in, &exchange_out)
                });
                let mut terms = energy(
                    c,
                    &mut fft,
                    &matrices,
                    output.as_slice(),
                    qout.as_slice(),
                    tauout.as_ref().map(|t| t.as_slice()),
                )?;
                if hybrid.is_some() {
                    terms[2] += exchange_energy;
                }
                let energy = terms.iter().sum::<f64>() + hub_energy;
                let entropy = -options.width
                    * degeneracy
                    * eigenvalues
                        .iter()
                        .zip(&weights)
                        .map(|(eps, w)| {
                            w * eps
                                .iter()
                                .map(|e| options.smearing.entropy((e - mu) / options.width))
                                .sum::<f64>()
                        })
                        .sum::<f64>();
                let free = energy + entropy;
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
                let unit_from = if hub_out.is_some() || hybrid.is_some() {
                    x.len()
                } else {
                    usize::MAX
                };
                if let Some(out) = &hub_out {
                    x.extend(super::hubbard::flatten(&hub_in));
                    y.extend(super::hubbard::flatten(out));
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
                let kinetic_residual = tau.as_ref().zip(tauout.as_ref()).map_or(0., |(a, b)| {
                    a.as_slice()
                        .iter()
                        .zip(b.as_slice())
                        .map(|(a, b)| (a - b).abs())
                        .sum::<f64>()
                        * c.grid.index.dv()
                });
                let residual = x[..c.field_channels() * n]
                    .iter()
                    .zip(&y)
                    .map(|(a, b)| (a.re - b.re).abs())
                    .sum::<f64>()
                    * c.grid.index.dv();
                let moment_residual = q
                    .as_slice()
                    .iter()
                    .zip(qout.as_slice())
                    .map(|(a, b)| (a - b).norm())
                    .fold(0f64, f64::max);
                let moment_residual = hub_out.as_ref().map_or(moment_residual, |out| {
                    hub_in
                        .iter()
                        .zip(out)
                        .flat_map(|(a, b)| a.iter().zip(b))
                        .map(|(a, b)| (a - b).norm())
                        .fold(moment_residual, f64::max)
                });
                let magnetization = if c.spinor {
                    super::spinor::magnetic_moment(c, &matrices)?
                } else if c.spins == 2 {
                    (0..nk)
                        .map(|k| {
                            c.points[k].weight
                                * (occupations[k].iter().sum::<f64>()
                                    - occupations[nk + k].iter().sum::<f64>())
                        })
                        .sum()
                } else {
                    0.
                };
                let delta = previous.map(|p| free - p);
                history.push(Iteration {
                    iteration,
                    free_energy: free,
                    delta,
                    residual,
                    moment_residual,
                    magnetization,
                    kinetic_residual,
                    exchange_residual,
                });
                let converged = history
                    .last()
                    .is_some_and(|last: &Iteration| last.converged(options));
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
                                (Some(n), Some(o)) => (n, o),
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
                    return Ok(PeriodicResult {
                        energy,
                        free_energy: free,
                        extrapolated_energy: if options.smearing == Smearing::MethfesselPaxton {
                            free
                        } else {
                            0.5 * (energy + free)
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
                        terms: [terms[0], terms[1], terms[2], terms[3], entropy],
                        magnetization,
                        spin_orbit_energy,
                        hubbard_energy: hubbard.as_ref().map(|_| hub_energy),
                        hubbard,
                        options: options.clone(),
                        _memory: memory,
                    });
                }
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
                if hub_out.is_some() {
                    super::hubbard::restore(&mut hub_in, &next[unit_from..exchange_from]);
                }
                if hybrid.is_some() {
                    super::exchange_state::restore(&mut exchange_in, &next[exchange_from..]);
                }
                previous = Some(free);
            }
            unreachable!()
        })
    }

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

            let base_operators = ground_state.hubbard.as_ref().map(|h| &h.operators);
            let mut eigenvalues = Vec::with_capacity(c.spins * nk);
            let mut coefficients = Vec::with_capacity(c.spins * nk);

            for s in 0..c.spins {
                let mut op = base_operators.and_then(|ops| ops.get(s)).cloned();
                if let Some(sh) = shifts.and_then(|s_ops| s_ops.get(s)) {
                    if let Some(existing) = &mut op {
                        *existing += sh;
                    } else {
                        op = Some(sh.clone());
                    }
                }
                for data in &c.points {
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
            let mu = spectrum::fermi(
                &eigenvalues,
                &weights,
                c.electrons,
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
