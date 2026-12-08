//! Restricted and collinear unrestricted Kohn–Sham with native XC and Poisson.
use super::integrals::GridPoisson;
use super::terms::HartreeSolver;
use super::{
    invalid, occupation,
    scf::{self, Candidate, Diis, Iteration},
    MeanField, MolecularIntegrals, ScfOptions,
};
use mandacaru_math::fft::Poisson;
use mandacaru_math::storage::{RealSamples, Rows, SampleBlocks};
use mandacaru_math::{gemm, gemm::MatrixMut, gemm::MatrixRef};
use mandacaru_math::{product, Buffer, Level, Result, C64};
use mandacaru_models::spin::SpinRep;
use mandacaru_models::xc;
use mandacaru_models::{hubbard_request::check_scope, hubbard_request::Use};
use nalgebra::DMatrix;
type Matrix = DMatrix<C64>;

/// One lane of [`sample_blocks`]: its own block reader and `work` numbers of scratch.
struct BlockLane<'a> {
    reader: SampleBlocks<'a>,
    work: Buffer<f64>,
}

/// `task(phi, stride, start, count, work)` on every block of the orthonormal orbital samples, the
/// blocks on the context's lanes (each with its own block reader and `work` numbers of scratch),
/// and `consume(block, result)` on the results in block order, on the calling thread. A block's
/// arithmetic is the same whichever lane runs it, so a caller that adds the results in that order
/// gets the numbers of the serial loop over the blocks, at any lane count. `held` is the bytes
/// of one result: the lanes are cut by the free memory, and the window of results in flight (four
/// per lane at most) is reserved before the first block is read.
pub(crate) fn sample_blocks<T: Send>(
    integrals: &MolecularIntegrals,
    work: usize,
    held: usize,
    task: impl Fn(&[f64], usize, usize, usize, &mut [f64]) -> Result<T> + Sync,
    mut consume: impl FnMut(usize, T) -> Result<()>,
) -> Result<()> {
    let (ctx, m, n) = (
        &integrals.context,
        integrals.m(),
        integrals.grid.index.points(),
    );
    let samples = &integrals.orthonormal_samples;
    let block = n.min(SampleBlocks::BLOCK);
    let blocks = n.div_ceil(block);
    let per_lane = product(&[m, block, 8])?
        .saturating_add(product(&[work, 8])?)
        .saturating_add(held);
    let lanes = ctx
        .lanes(Level::Threads, blocks)
        .min(ctx.free_budget_bytes() / 2 / per_lane.max(1))
        .max(1);
    let mut states = (0..lanes)
        .map(|_| {
            Ok(BlockLane {
                reader: SampleBlocks::new(ctx, samples, m, n)?,
                work: ctx.allocate::<f64>(work)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let window = (4 * lanes)
        .min(blocks)
        .min(ctx.free_budget_bytes() / 2 / held.max(1))
        .max(1);
    let _window = ctx.reserve(product(&[window, held])?)?;
    for first in (0..blocks).step_by(window) {
        let count = window.min(blocks - first);
        let parts = ctx.map_tasks(Level::Threads, &mut states, count, |lane, t| {
            let start = (first + t) * block;
            let count = lane.reader.load(start)?;
            task(
                lane.reader.values(),
                lane.reader.stride(),
                start,
                count,
                lane.work.as_mut_slice(),
            )
        })?;
        for (t, part) in parts.into_iter().enumerate() {
            consume(first + t, part)?;
        }
    }
    Ok(())
}

/// [`grid_densities`] of float32 orbital samples: the contraction of the density matrix with the
/// orbitals of every point tile and the sum over the orbitals run in float32 on the stored rows
/// themselves (no float64 block is widened); only the densities handed back are float64 numbers.
fn grid_densities_f32(
    integrals: &MolecularIntegrals,
    d: &[Matrix],
    samples: &[f32],
) -> Result<Buffer<f64>> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let mut rho = ctx.allocate::<f64>(2 * n)?;
    let block = n.min(SampleBlocks::BLOCK);
    let blocks = n.div_ceil(block);
    let tile = 256.min(block);
    let mut density = ctx.allocate::<f32>(product(&[m, m, d.len()])?)?;
    for (spin, matrix) in d.iter().enumerate() {
        for b in 0..m {
            for a in 0..m {
                density.as_mut_slice()[spin * m * m + a + b * m] = matrix[(a, b)].re as f32;
            }
        }
    }
    let spins = if d.len() == 1 { 1 } else { 2 };
    let held = product(&[spins, block, 4])?;
    let per_lane = product(&[tile, m, 4])?.saturating_add(held);
    let lanes = ctx
        .lanes(Level::Threads, blocks)
        .min(ctx.free_budget_bytes() / 2 / per_lane.max(1))
        .max(1);
    let mut states = (0..lanes)
        .map(|_| ctx.allocate::<f32>(product(&[tile, m])?))
        .collect::<Result<Vec<_>>>()?;
    let window = (4 * lanes)
        .min(blocks)
        .min(ctx.free_budget_bytes() / 2 / held.max(1))
        .max(1);
    let _window = ctx.reserve(product(&[window, held])?)?;
    for first in (0..blocks).step_by(window) {
        let count = window.min(blocks - first);
        let parts = ctx.map_tasks(Level::Threads, &mut states, count, |contracted, t| {
            let start = (first + t) * block;
            let count = block.min(n - start);
            let mut values = vec![0f32; spins * count];
            for s in 0..spins {
                let matrix = &density.as_slice()[s * m * m..(s + 1) * m * m];
                for offset in (0..count).step_by(tile) {
                    let width = tile.min(count - offset);
                    let at = start + offset;
                    gemm::multiply::<f32>(
                        MatrixRef {
                            values: &samples[at..],
                            rows: width,
                            columns: m,
                            leading: n,
                        },
                        MatrixRef {
                            values: matrix,
                            rows: m,
                            columns: m,
                            leading: m,
                        },
                        MatrixMut {
                            values: contracted.as_mut_slice(),
                            rows: width,
                            columns: m,
                            leading: tile,
                        },
                        1.,
                        0.,
                    )?;
                    for i in 0..width {
                        let value = (0..m)
                            .map(|a| samples[a * n + at + i] * contracted.as_slice()[a * tile + i])
                            .sum::<f32>();
                        // Roundoff in a positive semidefinite density may be slightly negative.
                        values[s * count + offset + i] = value.max(0.);
                    }
                }
            }
            Ok(values)
        })?;
        for (t, values) in parts.into_iter().enumerate() {
            let (start, count) = ((first + t) * block, values.len() / spins);
            for s in 0..spins {
                for (k, &value) in values[s * count..(s + 1) * count].iter().enumerate() {
                    rho.as_mut_slice()[s * n + start + k] = f64::from(value);
                }
            }
            if spins == 1 {
                rho.as_mut_slice()
                    .copy_within(start..start + count, n + start);
            }
        }
    }
    Ok(rho)
}

pub(super) fn grid_densities(integrals: &MolecularIntegrals, d: &[Matrix]) -> Result<Buffer<f64>> {
    if let Rows::Float32(samples) = integrals.orthonormal_samples.rows() {
        return grid_densities_f32(integrals, d, samples);
    }
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let mut rho = integrals.context.allocate::<f64>(2 * n)?;
    let block = n.min(SampleBlocks::BLOCK);
    // A small point tile bounds the extra workspace while allowing a BLAS
    // contraction of the density matrix with all orbitals in that tile.
    let tile = 256.min(block);
    let mut density = integrals
        .context
        .allocate::<f64>(product(&[m, m, d.len()])?)?;
    for (spin, matrix) in d.iter().enumerate() {
        for b in 0..m {
            for a in 0..m {
                density.as_mut_slice()[spin * m * m + a + b * m] = matrix[(a, b)].re;
            }
        }
    }
    // A restricted state stores one spin density; evaluating it twice
    // gives exactly the same values and doubles the matrix contraction.
    let spins = if d.len() == 1 { 1 } else { 2 };
    sample_blocks(
        integrals,
        product(&[tile, m])?,
        product(&[spins, block, 8])?,
        |phi, w, _, count, contracted| {
            let mut values = vec![0.; spins * count];
            for s in 0..spins {
                let matrix = &density.as_slice()[s * m * m..(s + 1) * m * m];
                for offset in (0..count).step_by(tile) {
                    let width = tile.min(count - offset);
                    gemm::multiply(
                        MatrixRef {
                            values: &phi[offset..],
                            rows: width,
                            columns: m,
                            leading: w,
                        },
                        MatrixRef {
                            values: matrix,
                            rows: m,
                            columns: m,
                            leading: m,
                        },
                        MatrixMut {
                            values: contracted,
                            rows: width,
                            columns: m,
                            leading: tile,
                        },
                        1.,
                        0.,
                    )?;
                    for i in 0..width {
                        let value = (0..m)
                            .map(|a| phi[a * w + offset + i] * contracted[a * tile + i])
                            .sum::<f64>();
                        // Roundoff in a positive semidefinite density may be slightly negative.
                        values[s * count + offset + i] = value.max(0.);
                    }
                }
            }
            Ok(values)
        },
        |t, values| {
            let (start, count) = (t * block, values.len() / spins);
            for s in 0..spins {
                rho.as_mut_slice()[s * n + start..s * n + start + count]
                    .copy_from_slice(&values[s * count..(s + 1) * count]);
            }
            if spins == 1 {
                rho.as_mut_slice()
                    .copy_within(start..start + count, n + start);
            }
            Ok(())
        },
    )?;
    Ok(rho)
}
/// What one start of [`MolecularIntegrals::iterate_start`] reached.
pub(crate) struct StartRun {
    pub coefficients: Vec<Matrix>,
    pub densities: Vec<Matrix>,
    pub history: Vec<Iteration>,
    pub converged: bool,
    /// Occupations (0 to 1) of each channel's columns at the last iteration.
    pub occupations: Vec<Vec<f64>>,
    /// `-width S` of the occupations that built `densities` (0 without a [`Filling`]): the
    /// Mermin free energy is the Kohn-Sham energy plus this.
    pub entropy: f64,
}
/// Fermi-Dirac filling of one start of [`MolecularIntegrals::iterate_start`]: the levels of the
/// start's orbitals per channel, the width (Hartree), and the electrons per orbital a channel
/// stands for in the entropy (2 for a spin-restricted channel, 1 otherwise).
pub(crate) struct Filling<'a> {
    pub levels: &'a [Vec<f64>],
    pub width: f64,
    pub degeneracy: f64,
    pub smearing: mandacaru_math::smearing::Smearing,
}
struct Evaluation {
    f: Vec<Matrix>,
    energy: f64,
    hartree: f64,
    xc: f64,
    fields: Option<Fields>,
    hubbard_energy: Option<f64>,
    hubbard_report: Option<Vec<crate::hubbard::MolecularHubbardReport>>,
    /// `dE_xc / dA` at fixed `D` per spin, `[spin][axis]`: a meta-GGA's `tau~` of complex
    /// densities with a partial core (zero otherwise).
    xc_current: [[f64; 3]; 2],
    /// The energy of each term, by slot.
    terms: mandacaru_models::term::Energies,
}
/// The grid fields behind one evaluation that a derivative of the energy needs:
/// the valence spin densities, the Hartree potential of their sum and the
/// exchange-correlation potentials (`terms`) of the densities with the core.
pub(super) struct Fields {
    pub(super) valence: Buffer<f64>,
    pub(super) hartree: Buffer<f64>,
    pub(super) terms: xc::Xc,
}
/// The Fock matrices and grid fields of orthonormal-frame spin densities.
pub(super) fn response(
    integrals: &MolecularIntegrals,
    d: &[Matrix],
    name: &str,
) -> Result<(Vec<Matrix>, Fields)> {
    let (fock, fields, _) = response_with_energy(integrals, d, name)?;
    Ok((fock, fields))
}
/// The same evaluation also provides the energy, without repeating the SCF work.
pub(super) fn response_with_energy(
    integrals: &MolecularIntegrals,
    d: &[Matrix],
    name: &str,
) -> Result<(Vec<Matrix>, Fields, f64)> {
    let (fock, fields, energy, _) = response_with_parts(integrals, d, name)?;
    Ok((fock, fields, energy))
}
/// [`response_with_energy`] and the Hartree energy of the same evaluation.
pub(super) fn response_with_parts(
    integrals: &MolecularIntegrals,
    d: &[Matrix],
    name: &str,
) -> Result<(Vec<Matrix>, Fields, f64, f64)> {
    let screened = integrals.screening(name)?;
    let gradients = if mandacaru_models::functional(name)?.requires_tau {
        Some(orbital_gradients(integrals)?)
    } else {
        None
    };
    response_with_shared(integrals, d, name, gradients.as_ref(), screened.as_ref())
}
/// [`response_with_parts`] with the orbital gradients of a meta-GGA and the screening of a
/// hybrid built by the caller, once for every evaluation that shares them.
pub(super) fn response_with_shared(
    integrals: &MolecularIntegrals,
    d: &[Matrix],
    name: &str,
    gradients: Option<&RealSamples>,
    screened: Option<&Screening>,
) -> Result<(Vec<Matrix>, Fields, f64, f64)> {
    let mut poisson = integrals.hartree_solver()?;
    let evaluation = evaluate_with(
        integrals,
        &integrals.kohn_sham_core(),
        d,
        name,
        &mut poisson,
        EvalExtras {
            orbital_gradients: gradients,
            screened,
            field: None,
            frozen_xc: None,
        },
        EvalMode {
            retain: true,
            scratch: None,
            complex_density: false,
        },
    )?;
    let fields = evaluation
        .fields
        .ok_or_else(|| invalid("the evaluation retained no grid fields"))?;
    Ok((evaluation.f, fields, evaluation.energy, evaluation.hartree))
}
mod fields;
pub(crate) use fields::{add_partial_core, add_vector_potential, subtract_current};
pub(super) use fields::{
    grid_currents, grid_density_gradients, grid_kinetic, kinetic_channels, orbital_gradients,
};
pub use fields::{kinetic_fields, KineticFields};

fn evaluate(
    integrals: &MolecularIntegrals,
    h: &Matrix,
    d: &[Matrix],
    name: &str,
    poisson: &mut dyn HartreeSolver,
    orbital_gradients: Option<&RealSamples>,
    screened: Option<&Screening>,
) -> Result<Evaluation> {
    evaluate_with(
        integrals,
        h,
        d,
        name,
        poisson,
        EvalExtras {
            orbital_gradients,
            screened,
            field: None,
            frozen_xc: None,
        },
        EvalMode {
            retain: false,
            scratch: None,
            complex_density: false,
        },
    )
}
fn evaluate_scratch(
    integrals: &MolecularIntegrals,
    h: &Matrix,
    d: &[Matrix],
    name: &str,
    poisson: &mut dyn HartreeSolver,
    orbital_gradients: Option<&RealSamples>,
    screened: Option<&Screening>,
    scratch: Option<(&mut [C64], &mut [C64])>,
) -> Result<Evaluation> {
    evaluate_with(
        integrals,
        h,
        d,
        name,
        poisson,
        EvalExtras {
            orbital_gradients,
            screened,
            field: None,
            frozen_xc: None,
        },
        EvalMode {
            retain: false,
            scratch,
            complex_density: false,
        },
    )
}
/// The Fock matrices and the energy of orthonormal-frame densities that may be complex, with the
/// Poisson solver, the orbital gradients, the screening and the two grid scratch vectors owned
/// by the caller and reused across evaluations (real-time propagation). The grid terms read
/// `Re D`, which is exact in the real basis; the exact exchange reads the whole `D`. A meta-GGA in
/// the velocity gauge's uniform vector potential `field` (Bohr^-1) sees the kinetic `tau` and
/// current ([`add_vector_potential`]); the field's own one-body terms are the caller's. Also
/// returns `dE_xc / dA` at fixed `D` per spin (`[spin][axis]`), which a meta-GGA's `tau~` has with a
/// partial core: `int v_tau,s (1 - n_v,s / n_s) j_s` with the kinetic `j_s` (zero otherwise).
/// Optional auxiliary inputs for Kohn-Sham Fock evaluation.
pub(super) struct EvalExtras<'a> {
    pub orbital_gradients: Option<&'a RealSamples>,
    pub screened: Option<&'a Screening>,
    pub field: Option<[f64; 3]>,
    pub frozen_xc: Option<&'a FrozenXc>,
}

struct EvalMode<'a> {
    retain: bool,
    scratch: Option<(&'a mut [C64], &'a mut [C64])>,
    complex_density: bool,
}

pub(super) fn fock_and_energy(
    integrals: &MolecularIntegrals,
    h: &Matrix,
    d: &[Matrix],
    name: &str,
    poisson: &mut dyn HartreeSolver,
    extras: EvalExtras<'_>,
    scratch: (&mut [C64], &mut [C64]),
) -> Result<(Vec<Matrix>, f64, [[f64; 3]; 2])> {
    let evaluation = evaluate_with(
        integrals,
        h,
        d,
        name,
        poisson,
        extras,
        EvalMode {
            retain: false,
            scratch: Some(scratch),
            complex_density: true,
        },
    )?;
    Ok((evaluation.f, evaluation.energy, evaluation.xc_current))
}
fn evaluate_with(
    integrals: &MolecularIntegrals,
    h: &Matrix,
    d: &[Matrix],
    name: &str,
    poisson: &mut dyn HartreeSolver,
    extras: EvalExtras<'_>,
    mode: EvalMode<'_>,
) -> Result<Evaluation> {
    let EvalExtras {
        orbital_gradients,
        screened,
        field,
        frozen_xc,
    } = extras;
    let EvalMode {
        retain,
        scratch,
        complex_density,
    } = mode;
    use crate::terms::{
        ConstantTerm, ExchangeTerm, FrozenXcTerm, HartreeTerm, HubbardTerm, LocalTerm,
        MolecularFields, Molecule, OneBodyTerm, XcTerm,
    };
    use mandacaru_models::term::{Energies, EnergySlot, EnergyTerm, Matrices};
    // The complex-density builder is the real-time path (a +U shell's complex occupations).
    let scope = if complex_density {
        Use::RealTime
    } else {
        Use::MolecularScf
    };
    integrals.require_hubbard_scope(name, scope)?;
    let _stage = integrals.context.stage("Fock build");
    let system = Molecule {
        integrals,
        h,
        name,
        poisson: std::cell::RefCell::new(poisson),
        orbital_gradients,
        screened,
        retain,
        complex_density,
        field,
        scratch: std::marker::PhantomData,
    };
    let hubbard = HubbardTerm {
        hubbard: integrals
            .corrections
            .as_ref()
            .and_then(|c| c.hubbard.as_ref()),
        report: std::cell::RefCell::new(None),
    };
    // Stage 1 runs in this order: the Hartree term reads the valence densities that the
    // exchange-correlation term then completes with the partial core.
    let frozen = frozen_xc.map(|frozen| FrozenXcTerm { frozen });
    let xc: &dyn EnergyTerm<Molecule> = match &frozen {
        Some(frozen) => frozen,
        None => &XcTerm,
    };
    let terms: [&dyn EnergyTerm<Molecule>; 7] = [
        &HartreeTerm,
        xc,
        &OneBodyTerm,
        &LocalTerm,
        &hubbard,
        &ExchangeTerm,
        &ConstantTerm,
    ];
    let mut fields = MolecularFields::new(integrals, d, scratch)?;
    for term in terms {
        term.fields(&system, d, &mut fields)?;
    }
    system.project(d, &mut fields)?;
    let mut energies = Energies::default();
    let mut matrices = Matrices::new::<Molecule>(d.len());
    for term in terms {
        term.matrices(&system, d, &fields, &mut energies, &mut matrices)?;
    }
    let f = (0..d.len())
        .map(|s| {
            matrices
                .sum(s)
                .map(scf::hermitian)
                .ok_or_else(|| invalid("a spin channel without a Fock matrix"))
        })
        .collect::<Result<Vec<_>>>()?;
    let energy = energies.total();
    let hartree_energy = energies.get(EnergySlot::Hartree).unwrap_or(0.);
    let xc_energy = energies.get(EnergySlot::Xc).unwrap_or(0.)
        + energies.get(EnergySlot::ExactExchange).unwrap_or(0.);
    let hubbard_energy = energies.get(EnergySlot::Hubbard);
    let n = integrals.grid.index.points();
    let xc_current = fields.xc_current;
    let terms = fields
        .xc
        .take()
        .ok_or_else(|| invalid("the evaluation has no exchange-correlation"))?;
    let fields = match fields.valence.take() {
        Some(valence) => {
            let mut potential = integrals.context.allocate::<f64>(n)?;
            for (to, from) in potential
                .as_mut_slice()
                .iter_mut()
                .zip(fields.hartree.as_slice().iter())
            {
                *to = from.re;
            }
            Some(Fields {
                valence,
                hartree: potential,
                terms,
            })
        }
        None => None,
    };
    Ok(Evaluation {
        f,
        energy,
        hartree: hartree_energy,
        xc: xc_energy,
        fields,
        hubbard_energy,
        hubbard_report: hubbard.report.into_inner(),
        xc_current,
        terms: energies,
    })
}
/// A screened hybrid's exact exchange: the short-range pair integrals, the
/// exact-exchange fraction and, on PAW-LCAO, the frozen short-range semilocal
/// exchange of the spheres (a one-body matrix and a constant).
/// The exchange-correlation term of a reference frozen to first order about it (the real-time
/// Hartree kernel): the reference's potentials `v_0,s` (`2 n`), its energy `E_0` and valence spin
/// densities `n_0,s`; at the densities `n_s` the term is `E_0 + int v_0,s (n_s - n_0,s)` with the
/// potentials `v_0,s`.
pub(crate) struct FrozenXc {
    pub(crate) potentials: Buffer<f64>,
    pub(crate) energy: f64,
    pub(crate) valence: Buffer<f64>,
}
impl FrozenXc {
    pub(crate) fn new(integrals: &MolecularIntegrals, d: &[Matrix], name: &str) -> Result<Self> {
        let (_, fields, _, _) = response_with_parts(integrals, d, name)?;
        Ok(Self {
            potentials: fields.terms.potentials,
            energy: fields.terms.energy,
            valence: fields.valence,
        })
    }
}
pub(super) struct Screening {
    pub(super) eri: std::sync::Arc<super::integrals::Eri>,
    pub(super) fraction: f64,
    pub(super) one_body: Option<DMatrix<f64>>,
    pub(super) constant: f64,
    /// The spin dependence of the spheres' semilocal exchange (PAW-LCAO only).
    pub(super) spin: Option<crate::paw::SpinTerms>,
}
impl MolecularIntegrals {
    /// Refuses the `hubbard_u` request of these integrals, if there is one, when the consumer
    /// `scope` does not take it with `functional` (`models::hubbard_request::check_scope`).
    pub(super) fn require_hubbard_scope(&self, functional: &str, scope: Use) -> Result<()> {
        if self
            .corrections
            .as_ref()
            .is_some_and(|c| c.hubbard.is_some())
        {
            let precision = match self.precision() {
                mandacaru_math::storage::Precision::Float64 => "float64",
                mandacaru_math::storage::Precision::Float32 => "float32",
            };
            check_scope(functional, precision, scope)?;
        }
        Ok(())
    }
    /// The screened exact exchange of `name`, or `None` for a semilocal functional.
    /// On PAW-LCAO the pair integrals carry the compensation charges and the
    /// one-center tensor under the screened kernel, never the bare one.
    /// The Poisson solver of the Hartree term of a functional: float32 under
    /// `precision="float32"`, a screened hybrid's included.
    pub(super) fn hartree_solver(&self) -> Result<GridPoisson> {
        GridPoisson::isolated(&self.context, &self.grid, self.precision())
    }
    pub(super) fn screening(&self, name: &str) -> Result<Option<Screening>> {
        let Some((omega, fraction)) = mandacaru_models::functional(name)?.screened_exchange else {
            return Ok(None);
        };
        if let Some(c) = self
            .corrections
            .as_ref()
            .filter(|c| !c.hybrid_core_supported)
        {
            let reason = c
                .core_refusal
                .as_deref()
                .unwrap_or("missing or open frozen-core states");
            return Err(invalid(format!(
                "{name} takes {fraction} of exact exchange, which requires closed frozen-core \
                 states ({reason}); a semilocal functional runs on every element"
            )));
        }
        let (ctx, m) = (&self.context, self.m());
        let base = std::sync::Arc::new(match self.orthonormal_samples.rows() {
            Rows::Float64(samples) => super::integrals::cholesky_from_grid(
                ctx,
                &self.grid,
                samples,
                m,
                1e-12,
                &mut Poisson::<f64>::screened(ctx, &self.grid, omega)?,
                None,
            )?,
            Rows::Float32(samples) => super::integrals::cholesky_from_grid(
                ctx,
                &self.grid,
                samples,
                m,
                1e-12,
                &mut Poisson::<f32>::screened(ctx, &self.grid, omega)?,
                None,
            )?
            .into_float64()?,
        });
        let Some(_) = self.corrections.as_ref() else {
            return Ok(Some(Screening {
                eri: base,
                fraction,
                one_body: None,
                constant: 0.,
                spin: None,
            }));
        };
        let setup = self.paw_setup.as_ref().ok_or_else(|| {
            invalid("a screened hybrid needs the PAW setup that rebuilds its geometry; custom molecular corrections have none")
        })?;
        let screened = setup.screened_exchange(self, omega)?;
        Ok(Some(Screening {
            eri: std::sync::Arc::new(super::integrals::Eri::Augmented {
                m,
                base,
                correction: screened.pairs,
            }),
            fraction,
            one_body: Some(screened.one_body),
            constant: screened.constant,
            spin: Some(screened.spin),
        }))
    }
}
impl MolecularIntegrals {
    /// One-electron matrix of the Kohn-Sham model: the shared core operator
    /// plus the frozen atomic one-center Kohn-Sham difference of a PAW setup.
    pub(crate) fn kohn_sham_core(&self) -> Matrix {
        let m = self.m();
        Matrix::from_fn(m, m, |a, b| {
            C64::new(
                self.one.as_slice()[a * m + b]
                    + self
                        .corrections
                        .as_ref()
                        .and_then(|c| c.dft.as_ref())
                        .map_or(0., |p| p.one[(a, b)]),
                0.,
            )
        })
    }
    /// Electronic Kohn-Sham energy of orthonormal-frame spin densities, which
    /// need not be idempotent. Nuclear repulsion is not included. A screened
    /// hybrid's exact exchange and its PAW spheres' terms are included.
    pub fn kohn_sham_energy(&self, functional: &str, d: &[Matrix]) -> Result<f64> {
        let definition = mandacaru_models::functional(functional)?;
        self.require_hubbard_scope(functional, Use::MolecularScf)?;
        let m = self.m();
        if d.is_empty() || d.len() > 2 || d.iter().any(|d| d.shape() != (m, m)) {
            return Err(invalid("Kohn-Sham energy needs one or two spin densities"));
        }
        let screened = self.screening(functional)?;
        let mut poisson = self.hartree_solver()?;
        let gradients = if definition.requires_tau {
            Some(orbital_gradients(self)?)
        } else {
            None
        };
        Ok(evaluate(
            self,
            &self.kohn_sham_core(),
            d,
            functional,
            &mut poisson,
            gradients.as_ref(),
            screened.as_ref(),
        )?
        .energy)
    }
    /// The energy of each term of the collinear Kohn-Sham evaluation of `d` (one per-spin matrix
    /// of a restricted state, or both spins), by slot (`models::term`): what the term tests
    /// compare across the restricted, unrestricted and spinor forms of one state.
    #[doc(hidden)]
    pub fn kohn_sham_terms(
        &self,
        functional: &str,
        d: &[Matrix],
    ) -> Result<mandacaru_models::term::Energies> {
        self.require_hubbard_scope(functional, Use::MolecularScf)?;
        let mut poisson = self.hartree_solver()?;
        let gradients = if mandacaru_models::functional(functional)?.requires_tau {
            Some(orbital_gradients(self)?)
        } else {
            None
        };
        let screened = self.screening(functional)?;
        Ok(evaluate(
            self,
            &self.kohn_sham_core(),
            d,
            functional,
            &mut poisson,
            gradients.as_ref(),
            screened.as_ref(),
        )?
        .terms)
    }
    /// One start of a Kohn-Sham SCF, for any state shape: `start` are the coefficient matrices (one
    /// per spin channel, or one 2m x 2m for a spinor) holding `electrons` per channel, and `step`
    /// evaluates a density list to its Fock list and energy. Plain DIIS first; a start that does
    /// not converge is retried with a level shift switched on by the first rise of the energy
    /// (a degenerate open shell can flip its occupied orbital between iterations).
    ///
    /// With a [`Filling`] every channel holds Fermi-Dirac occupations of the levels of the matrix
    /// just diagonalized; without one, every iteration fills by aufbau. Under a level shift
    /// those levels are the shifted ones, which keeps the occupied set from flipping (the
    /// purpose of the shift; filling from the unshifted levels instead was measured to undo
    /// it, all-electron OH at a 0.5 Angstrom grid oscillating for 300 iterations). The shift
    /// moves a fractional level by `s (1 - f)`, so a shifted state is checked against the
    /// unshifted Fock afterwards (the aufbau test of `kohn_sham_smeared`).
    ///
    /// With a `projector` every density `step` sees is first projected onto the point group, the
    /// stationarity is taken on the totally symmetric part of the Fock matrices, and a state whose
    /// own density is not symmetric to the gate's tolerance does not converge (the rules of the
    /// Hartree-Fock loop, [`scf`]). With `None` nothing changes.
    pub(crate) fn iterate_start(
        &self,
        start: &[Matrix],
        electrons: &[usize],
        filling: Option<Filling<'_>>,
        options: &ScfOptions,
        projector: Option<&std::sync::Arc<scf::DensityProjector>>,
        mut step: impl FnMut(&[Matrix]) -> Result<(Vec<Matrix>, f64)>,
    ) -> Result<StartRun> {
        let fill = |levels: Option<&[Vec<f64>]>, c: &[Matrix]| -> Result<(Vec<Vec<f64>>, f64)> {
            let mut occs = Vec::with_capacity(c.len());
            let mut entropy_sum = 0.;
            for (k, (c, &n)) in c.iter().zip(electrons).enumerate() {
                match (&filling, levels) {
                    (Some(filling), Some(levels)) => {
                        let (f, s) = occupation::occupations_and_entropy(
                            &levels[k],
                            n,
                            filling.smearing,
                            filling.width,
                        )?;
                        occs.push(f);
                        entropy_sum += s;
                    }
                    _ => occs.push(occupation::aufbau(c.ncols(), n)),
                }
            }
            let entropy = filling.as_ref().map_or(0., |filling| {
                -filling.width * filling.degeneracy * entropy_sum
            });
            Ok((occs, entropy))
        };
        let density = |c: &[Matrix], f: &[Vec<f64>]| -> Vec<Matrix> {
            c.iter()
                .zip(f)
                .map(|(c, f)| occupation::density(c, f))
                .collect()
        };
        let project = |d: Vec<Matrix>| scf::DensityProjector::project_all(projector, d);
        let start_levels = filling.as_ref().map(|f| f.levels);
        let mut c = start.to_vec();
        let (mut filled, mut entropy) = fill(start_levels, &c)?;
        let mut d = project(density(&c, &filled));
        let mut history = vec![];
        let mut converged = false;
        for retry in [false, true] {
            if retry {
                c = start.to_vec();
                (filled, entropy) = fill(start_levels, &c)?;
                d = project(density(&c, &filled));
                history = vec![];
            }
            let mut previous: Option<f64> = None;
            let mut previous_free: Option<f64> = None;
            let mut mixer = Diis::new();
            let mut shift = 0.;
            for iteration in 1..=options.max_iterations {
                let (f, energy) = step(&d)?;
                let free = energy + entropy;
                let gradient = scf::stationarity_in(projector, &f, &d);
                if retry && previous_free.is_some_and(|p| free > p + 1e-10) && shift == 0. {
                    shift = 0.5;
                }
                let mut effective = if options.diis {
                    mixer.extrapolate(&f, &d)
                } else {
                    f
                };
                if shift > 0. {
                    for (f, d) in effective.iter_mut().zip(&d) {
                        *f += (Matrix::identity(f.nrows(), f.nrows()) - d) * C64::new(shift, 0.);
                    }
                }
                let solved = effective
                    .into_iter()
                    .map(|f| scf::DensityProjector::diagonalize(projector, f))
                    .collect::<Result<Vec<_>>>()?;
                let levels: Vec<Vec<f64>> = solved.iter().map(|(e, _)| e.clone()).collect();
                c = solved.into_iter().map(|(_, c)| c).collect();
                let levels = filling.as_ref().map(|_| levels);
                (filled, entropy) = fill(levels.as_deref(), &c)?;
                let raw = density(&c, &filled);
                let next = project(raw.clone());
                // How far the orbitals' own density is from the group (zero without a projector).
                let asymmetry = scf::DensityProjector::asymmetry(&raw, &next);
                let residual = d
                    .iter()
                    .zip(&next)
                    .flat_map(|(a, b)| a.iter().zip(b).map(|(a, b)| (a - b).norm()))
                    .fold(0f64, f64::max);
                let delta = previous.map(|p| energy - p);
                let delta_free = previous_free.map(|p| free - p);
                history.push(Iteration {
                    iteration,
                    energy,
                    delta,
                    residual,
                });
                d = next;
                previous = Some(energy);
                previous_free = Some(free);
                if delta.is_some_and(|de: f64| de.abs() < options.tolerance)
                    && delta_free.is_some_and(|df: f64| df.abs() < options.tolerance)
                    && residual < options.tolerance
                    && gradient < options.tolerance
                    && asymmetry < options.tolerance.max(scf::SYMMETRIZE_TOLERANCE)
                {
                    converged = true;
                    break;
                }
            }
            if converged {
                break;
            }
        }
        Ok(StartRun {
            coefficients: c,
            densities: d,
            history,
            converged,
            occupations: filled,
            entropy,
        })
    }

    /// Restricted or collinear unrestricted Kohn-Sham with Fermi-Dirac occupations at
    /// [`occupation::DEFAULT_WIDTH`] ([`Self::kohn_sham_at_width`]).
    pub fn kohn_sham(
        &self,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &ScfOptions,
    ) -> Result<MeanField> {
        self.kohn_sham_smeared(
            functional,
            particles,
            unrestricted,
            options,
            "fermi-dirac",
            occupation::DEFAULT_WIDTH,
        )
    }
    /// Restricted or collinear unrestricted Kohn-Sham whose channels hold `smearing` occupations
    /// at `width` Hartree, one Fermi level per spin ([`occupation`]). A molecule takes
    /// Fermi-Dirac only: its zero-width limit is the ensemble of a degenerate shell, while the
    /// Gaussian and Methfessel-Paxton schemes are built for a continuous density of states.
    pub fn kohn_sham_smeared(
        &self,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &ScfOptions,
        smearing: &str,
        width: f64,
    ) -> Result<MeanField> {
        if self.has_spin_orbit() {
            return Err(mandacaru_math::Error::Unsupported(
                "a molecule with spin-orbit datasets needs spinor Kohn-Sham (spinor_kohn_sham); \
                 restricted and unrestricted Kohn-Sham cannot carry the spin-orbit term"
                    .into(),
            ));
        }
        self.collinear_kohn_sham(
            functional,
            particles,
            unrestricted,
            options,
            smearing,
            width,
        )
    }
    /// Collinear Kohn-Sham without the spin-orbit refusal: the scalar-relativistic part of a
    /// spin-orbit dataset, for the collinear stage of a noncollinear start.
    pub(crate) fn collinear_kohn_sham(
        &self,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &ScfOptions,
        smearing: &str,
        width: f64,
    ) -> Result<MeanField> {
        self.collinear_kohn_sham_solve(
            functional,
            particles,
            unrestricted,
            options,
            (smearing, width),
            (None, None),
        )
    }

    /// Evaluates the orthonormal-frame Kohn-Sham Fock matrices and total energy for densities `d`.
    pub(crate) fn kohn_sham_fock(
        &self,
        functional: &str,
        d: &[Matrix],
    ) -> Result<(Vec<Matrix>, f64)> {
        let m = self.m();
        if d.is_empty() || d.len() > 2 || d.iter().any(|d| d.shape() != (m, m)) {
            return Err(invalid("Kohn-Sham Fock needs one or two spin densities"));
        }
        let definition = mandacaru_models::functional(functional)?;
        let screened = self.screening(functional)?;
        let mut poisson = self.hartree_solver()?;
        let gradients = if definition.requires_tau {
            Some(orbital_gradients(self)?)
        } else {
            None
        };
        let value = evaluate(
            self,
            &self.kohn_sham_core(),
            d,
            functional,
            &mut poisson,
            gradients.as_ref(),
            screened.as_ref(),
        )?;
        Ok((value.f, value.energy))
    }

    /// Restarts a converged collinear Kohn-Sham calculation from `ground_state` with optional
    /// per-spin one-body potential shifts `shifts` (`alpha` additions in the orthonormal frame,
    /// Hartree), keeping the electron count and Fermi-Dirac width fixed.
    pub fn kohn_sham_from(
        &self,
        functional: &str,
        ground_state: &MeanField,
        shifts: Option<&[Matrix]>,
        width: Option<f64>,
        options: &ScfOptions,
    ) -> Result<MeanField> {
        if self.has_spin_orbit() {
            return Err(mandacaru_math::Error::Unsupported(
                "a molecule with spin-orbit datasets uses spinor_kohn_sham_shifted".into(),
            ));
        }
        if ground_state.method == SpinRep::Spinor {
            return Err(invalid(
                "kohn_sham_from expects a collinear reference (use spinor_kohn_sham_shifted for spinors)",
            ));
        }
        if !ground_state.converged {
            return Err(invalid("kohn_sham_from needs a converged starting state"));
        }
        let unrestricted = ground_state.method == SpinRep::Unrestricted;
        let channels = if unrestricted { 2 } else { 1 };
        let m = self.m();
        if let Some(s) = shifts {
            if s.len() != channels || s.iter().any(|mat| mat.shape() != (m, m)) {
                return Err(invalid(
                    "shift operators must match spin channels and AO size",
                ));
            }
        }
        let w = width
            .or(ground_state.smearing_width)
            .unwrap_or(occupation::DEFAULT_WIDTH);
        self.collinear_kohn_sham_solve(
            functional,
            ground_state.particles,
            unrestricted,
            options,
            ("fermi-dirac", w),
            (
                Some((
                    ground_state.coefficients.clone(),
                    ground_state.energies.clone(),
                )),
                shifts,
            ),
        )
    }

    fn collinear_kohn_sham_solve(
        &self,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &ScfOptions,
        (smearing, width): (&str, f64),
        (warm_start, shifts): (Option<(Vec<Matrix>, Vec<Vec<f64>>)>, Option<&[Matrix]>),
    ) -> Result<MeanField> {
        let definition = mandacaru_models::functional(functional)?;
        if options.symmetrize && definition.screened_exchange.is_some() {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "SCF symmetrization (scf_options symmetrize=True) is refused: {functional} takes \
                 exact exchange, and the point-group projection of a hybrid functional is not \
                 available"
            )));
        }
        if options.symmetrize && shifts.is_some() {
            return Err(mandacaru_math::Error::Unsupported(
                "SCF symmetrization (scf_options symmetrize=True) is refused: a restart with \
                 one-body shifts can break the point group on purpose, and the projection would \
                 erase the response"
                    .into(),
            ));
        }
        let scheme = mandacaru_math::smearing::Smearing::parse(smearing)?;
        if !width.is_finite() || width <= 0. {
            return Err(invalid("the smearing width must be positive and finite"));
        }
        if self.paw_supercell.is_some() {
            if warm_start.is_some() || shifts.is_some() {
                return Err(mandacaru_math::Error::Unsupported(
                    "warm-started or shifted Kohn-Sham SCF on a PAW-LCAO supercell is not implemented"
                        .into(),
                ));
            }
            return crate::periodic::paw::kohn_sham_supercell(
                self,
                functional,
                particles,
                unrestricted,
                options,
                smearing,
                width,
            );
        }
        self.require_hubbard_scope(functional, Use::MolecularScf)?;
        self.context.run(|| {
            let m = self.m();
            let ctx = &self.context;
            // Refused (or built) before the integrals: a request the projection cannot serve
            // costs nothing.
            let projector = self.density_projector(
                if unrestricted {
                    SpinRep::Unrestricted
                } else {
                    SpinRep::Restricted
                },
                options,
            )?;
            let projector = projector.as_ref();
            let screened = self.screening(functional)?;
            let orbital_gradients = if definition.requires_tau {
                Some(orbital_gradients(self)?)
            } else {
                None
            };
            if particles.iter().any(|&v| v > m)
                || (!unrestricted && particles[0] != particles[1])
                || options.max_iterations == 0
                || options.guesses == 0
                || !options.tolerance.is_finite()
                || options.tolerance <= 0.
            {
                return Err(invalid(
                    "invalid Kohn-Sham occupation, iteration budget or tolerance",
                ));
            }
            let workspace = ctx.reserve(
                product(&[2 * m, 2 * m, 16, 160])?
                    .checked_add(product(&[options.max_iterations, 128, 4])?)
                    .ok_or(mandacaru_math::Error::Overflow)?,
            )?;
            let h = self.kohn_sham_core();
            let channels = if unrestricted { 2 } else { 1 };
            let mut starts: Vec<(Vec<Matrix>, Vec<Vec<f64>>)> = match warm_start {
                Some(pair) => vec![pair],
                None => {
                    let (core_levels, core) = mandacaru_math::linalg::eigen(h.clone())?;
                    vec![(vec![core; channels], vec![core_levels; channels])]
                }
            };
            let occupations = if unrestricted {
                particles.to_vec()
            } else {
                vec![particles[0]]
            };
            let mut poisson = self.hartree_solver()?;
            if shifts.is_none() && starts.len() == 1 && options.guesses >= 2 {
                let d = starts[0]
                    .0
                    .iter()
                    .zip(&occupations)
                    .zip(&starts[0].1)
                    .map(|((c, &n), levels)| {
                        Ok(occupation::density(
                            c,
                            &occupation::occupations_and_entropy(levels, n, scheme, width)?.0,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let f = evaluate(
                    self,
                    &h,
                    &d,
                    functional,
                    &mut poisson,
                    orbital_gradients.as_ref(),
                    screened.as_ref(),
                )?
                .f;
                let solved = f
                    .into_iter()
                    .map(|f| mandacaru_math::linalg::eigen((&h + f) * C64::new(0.5, 0.)))
                    .collect::<Result<Vec<_>>>()?;
                let levels = solved.iter().map(|(e, _)| e.clone()).collect();
                starts.push((solved.into_iter().map(|(_, c)| c).collect(), levels));
            }
            if shifts.is_none()
                && unrestricted
                && options.guesses >= 3
                && particles[0] == particles[1]
                && particles[0] > 0
                && particles[0] < m
            {
                let (_, core) = mandacaru_math::linalg::eigen(h.clone())?;
                let i = particles[0] - 1;
                let a = particles[0];
                let mut pair = vec![core.clone(), core.clone()];
                for (spin, c) in pair.iter_mut().enumerate() {
                    let theta = if spin == 0 { 0.3f64 } else { -0.3f64 };
                    for k in 0..m {
                        c[(k, i)] = core[(k, i)] * theta.cos() + core[(k, a)] * theta.sin();
                        c[(k, a)] = -core[(k, i)] * theta.sin() + core[(k, a)] * theta.cos();
                    }
                }
                // The deliberately broken-symmetry start: its levels are those of the core
                // Hamiltonian in the rotated orbitals.
                let levels = pair
                    .iter()
                    .map(|c| {
                        (0..m)
                            .map(|j| (c.column(j).adjoint() * &h * c.column(j))[(0, 0)].re)
                            .collect()
                    })
                    .collect();
                starts.push((pair, levels));
            }
            type Best = (
                Candidate,
                f64,
                f64,
                Option<(f64, Vec<crate::hubbard::MolecularHubbardReport>)>,
                Vec<Vec<f64>>,
            );
            // Converged and aufbau, then converged, then the lower free energy (what the SCF
            // minimizes); among unconverged candidates the smaller final residual
            // (`Candidate::beats_at_equal_standing`).
            let healthy = |c: &Candidate| c.converged && c.aufbau_inversion.is_none();
            let better = |c: &Candidate, b: &Candidate| {
                let rank = |c: &Candidate| (c.converged, healthy(c));
                rank(c) > rank(b)
                    || (rank(c) == rank(b) && c.beats_at_equal_standing(b, options.tolerance))
            };
            // Every start at one width; the best candidate, with the levels of its columns.
            let solve = |starts: Vec<(Vec<Matrix>, Vec<Vec<f64>>)>,
                         width: f64,
                         poisson: &mut GridPoisson|
             -> Result<Best> {
                let mut best: Option<Best> = None;
                for (start, levels) in starts {
                    let n_pts = self.grid.index.points();
                    let mut total_scratch = ctx.allocate::<C64>(n_pts)?;
                    let mut hartree_scratch = ctx.allocate::<C64>(n_pts)?;
                    let run = self.iterate_start(
                        &start,
                        &occupations,
                        Some(Filling {
                            levels: &levels,
                            width,
                            degeneracy: if unrestricted { 1. } else { 2. },
                            smearing: scheme,
                        }),
                        options,
                        projector,
                        |d: &[Matrix]| {
                            let mut value = evaluate_scratch(
                                self,
                                &h,
                                d,
                                functional,
                                poisson,
                                orbital_gradients.as_ref(),
                                screened.as_ref(),
                                Some((
                                    total_scratch.as_mut_slice(),
                                    hartree_scratch.as_mut_slice(),
                                )),
                            )?;
                            if let Some(sh) = shifts {
                                let degen = if unrestricted { 1. } else { 2. };
                                for (s, (f_s, d_s)) in value.f.iter_mut().zip(d).enumerate() {
                                    *f_s += &sh[s];
                                    value.energy += degen * (d_s * &sh[s]).trace().re;
                                }
                            }
                            Ok((value.f, value.energy))
                        },
                    )?;
                    let mut value = evaluate(
                        self,
                        &h,
                        &run.densities,
                        functional,
                        poisson,
                        orbital_gradients.as_ref(),
                        screened.as_ref(),
                    )?;
                    if let Some(sh) = shifts {
                        let degen = if unrestricted { 1. } else { 2. };
                        for (s, (f_s, d_s)) in value.f.iter_mut().zip(&run.densities).enumerate() {
                            *f_s += &sh[s];
                            value.energy += degen * (d_s * &sh[s]).trace().re;
                        }
                    }
                    // The aufbau test: a level holding more than a lower one (unshifted Fock), which
                    // Fermi-Dirac occupations never do; a level shift can hold such a state. It is
                    // kept, labeled, and a candidate that passes is preferred.
                    let mut inversion: Option<f64> = None;
                    let mut column_levels = Vec::with_capacity(run.occupations.len());
                    // Occupations in the order of the levels, which is the order of `energies`.
                    let mut ordered = Vec::with_capacity(run.occupations.len());
                    for ((f, c), filled) in
                        value.f.iter().zip(&run.coefficients).zip(&run.occupations)
                    {
                        let levels: Vec<f64> = (0..c.ncols())
                            .map(|j| (c.column(j).adjoint() * f * c.column(j))[(0, 0)].re)
                            .collect();
                        if scheme != mandacaru_math::smearing::Smearing::MethfesselPaxton {
                            if let Some((i, a)) =
                                occupation::non_aufbau(&levels, filled, scf::AUFBAU_TOLERANCE)
                            {
                                inversion =
                                    Some(inversion.unwrap_or(0f64).max(levels[i] - levels[a]));
                            }
                        }
                        let mut order: Vec<usize> = (0..levels.len()).collect();
                        order.sort_by(|&a, &b| levels[a].total_cmp(&levels[b]));
                        ordered.push(order.into_iter().map(|j| filled[j]).collect::<Vec<f64>>());
                        column_levels.push(levels);
                    }
                    let fractional = !ordered.iter().all(|f| occupation::is_integer(f));
                    let energies = value
                        .f
                        .into_iter()
                        .map(|f| scf::DensityProjector::diagonalize(projector, f).map(|(e, _)| e))
                        .collect::<Result<_>>()?;
                    let candidate = Candidate {
                        energy: value.energy,
                        converged: run.converged,
                        history: run.history,
                        coefficients: run.coefficients,
                        densities: run.densities,
                        energies,
                        unstable_pair: None,
                        occupations: fractional.then_some(ordered),
                        aufbau_inversion: inversion,
                        entropy: run.entropy,
                    };
                    let hubbard_data = match (value.hubbard_energy, value.hubbard_report) {
                        (Some(e), Some(r)) => Some((e, r)),
                        _ => None,
                    };
                    let candidate = (
                        candidate,
                        value.hartree,
                        value.xc,
                        hubbard_data,
                        column_levels,
                    );
                    if best.as_ref().is_none_or(|b| better(&candidate.0, &b.0)) {
                        best = Some(candidate);
                    }
                    if best.as_ref().is_some_and(|b| healthy(&b.0)) && !unrestricted {
                        break;
                    }
                }
                best.ok_or_else(|| invalid("DFT solver requires at least one start"))
            };
            // The occupations at the target width, from every start. A stiff frontier (a
            // degenerate or nearly degenerate shell: the occupations respond to its splitting
            // as 1 / width) can defeat DIIS there and end unconverged or held by the level shift
            // on a state that is not aufbau. Then the occupations are annealed (Rabuck and
            // Scuseria, J. Chem. Phys. 110, 695 (1999)): converged at a wide, stable width, then
            // narrowed in steps of three, each step started from the last. The better of the two
            // states is kept.
            let mut best = solve(starts.clone(), width, &mut poisson)?;
            if !healthy(&best.0) && width < occupation::ANNEALING_START {
                let mut stage = occupation::ANNEALING_START;
                let mut current = solve(starts, stage, &mut poisson)?;
                while current.0.converged && stage > width {
                    stage = (stage / 3.).max(width);
                    let start = (current.0.coefficients.clone(), current.4.clone());
                    current = solve(vec![start], stage, &mut poisson)?;
                }
                if stage == width && better(&current.0, &best.0) {
                    best = current;
                }
            }
            let (candidate, eh, exc, hubbard_data, _) = best;
            let mut state = self.finish(
                if unrestricted {
                    SpinRep::Unrestricted
                } else {
                    SpinRep::Restricted
                },
                particles,
                options,
                candidate,
                workspace,
                Some((functional, eh, exc)),
                hubbard_data,
                projector,
                None,
            )?;
            state.smearing_width = Some(width);
            Ok(state)
        })
    }
}

#[cfg(test)]
mod tests;
