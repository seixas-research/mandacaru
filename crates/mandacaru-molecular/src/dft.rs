//! Restricted and collinear unrestricted Kohn–Sham with native XC and Poisson.
use super::real::MolecularReal;
use super::terms::{Hartree, HartreeSolver};
use super::{
    invalid, occupation,
    scf::{self, Candidate, Diis, Iteration},
    MeanField, MolecularIntegrals, ScfOptions,
};
use mandacaru_math::fft::Poisson;
use mandacaru_math::storage::{RealSamples, Rows, SampleBlocks};
use mandacaru_math::{gemm, gemm::MatrixMut, gemm::MatrixRef};
use mandacaru_math::{product, Buffer, Level, Result};
use mandacaru_models::spin::SpinRep;
use mandacaru_models::xc;
use mandacaru_models::{hubbard_request::check_scope, hubbard_request::Use};
use nalgebra::DMatrix;
use num_complex::Complex;
type Matrix<R = f64> = DMatrix<Complex<R>>;

/// One lane of [`sample_blocks`]: its own block reader and `work` numbers of scratch.
struct BlockLane<'a, R: MolecularReal> {
    reader: SampleBlocks<'a, R>,
    work: Buffer<R>,
}

/// `task(phi, stride, start, count, work)` on every block of the orthonormal orbital samples, the
/// blocks on the context's lanes (each with its own block reader and `work` numbers of scratch),
/// and `consume(block, result)` on the results in block order, on the calling thread. A block's
/// arithmetic is the same whichever lane runs it, so a caller that adds the results in that order
/// gets the numbers of the serial loop over the blocks, at any lane count. `held` is the bytes
/// of one result: the lanes are cut by the free memory, and the window of results in flight (four
/// per lane at most) is reserved before the first block is read.
pub(crate) fn sample_blocks<R: MolecularReal, T: Send>(
    integrals: &MolecularIntegrals<R>,
    work: usize,
    held: usize,
    task: impl Fn(&[R], usize, usize, usize, &mut [R]) -> Result<T> + Sync,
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
                reader: SampleBlocks::<R>::new_in(ctx, samples, m, n)?,
                work: ctx.allocate::<R>(work)?,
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
fn grid_densities_f32<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[DMatrix<Complex<R>>],
    samples: &[f32],
) -> Result<Buffer<R>> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let mut rho = ctx.allocate::<R>(2 * n)?;
    let block = n.min(SampleBlocks::BLOCK);
    let blocks = n.div_ceil(block);
    let tile = 256.min(block);
    let mut density = ctx.allocate::<f32>(product(&[m, m, d.len()])?)?;
    for (spin, matrix) in d.iter().enumerate() {
        for b in 0..m {
            for a in 0..m {
                density.as_mut_slice()[spin * m * m + a + b * m] = matrix[(a, b)].re.widen() as f32;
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
                    rho.as_mut_slice()[s * n + start + k] = R::constant(f64::from(value));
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

pub(super) fn grid_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[DMatrix<Complex<R>>],
) -> Result<Buffer<R>> {
    if let Rows::Float32(samples) = integrals.orthonormal_samples.rows() {
        return grid_densities_f32(integrals, d, samples);
    }
    let m = integrals.m();
    let n = integrals.grid.index.points();
    let mut rho = integrals.context.allocate::<R>(2 * n)?;
    let block = n.min(SampleBlocks::<f64>::BLOCK);
    // A small point tile bounds the extra workspace while allowing a BLAS
    // contraction of the density matrix with all orbitals in that tile.
    let tile = 256.min(block);
    let mut density = integrals
        .context
        .allocate::<R>(product(&[m, m, d.len()])?)?;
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
            let mut values = vec![R::ZERO; spins * count];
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
                        R::ONE,
                        R::ZERO,
                    )?;
                    for i in 0..width {
                        let value = (0..m)
                            .map(|a| phi[a * w + offset + i] * contracted[a * tile + i])
                            .sum::<R>();
                        // Roundoff in a positive semidefinite density may be slightly negative.
                        values[s * count + offset + i] =
                            if value > R::ZERO { value } else { R::ZERO };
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
pub(crate) struct StartRun<R: MolecularReal = f64> {
    pub coefficients: Vec<Matrix<R>>,
    pub densities: Vec<Matrix<R>>,
    pub history: Vec<Iteration<R>>,
    pub converged: bool,
    /// Occupations (0 to 1) of each channel's columns at the last iteration.
    pub occupations: Vec<Vec<R>>,
    /// `-width S` of the occupations that built `densities` (0 without a [`Filling`]): the
    /// Mermin free energy is the Kohn-Sham energy plus this.
    pub entropy: R,
}
/// Fermi-Dirac filling of one start of [`MolecularIntegrals::iterate_start`]: the levels of the
/// start's orbitals per channel, the width (Hartree), and the electrons per orbital a channel
/// stands for in the entropy (2 for a spin-restricted channel, 1 otherwise).
pub(crate) struct Filling<'a, R: MolecularReal = f64> {
    pub levels: &'a [Vec<R>],
    pub width: f64,
    pub degeneracy: f64,
    pub smearing: mandacaru_math::smearing::Smearing,
    /// `Some(beta)`: Pulay mixing of the density (error: output minus input, first step `beta`
    /// of it) in place of DIIS on the Fock matrix. The commutator error of DIIS does not see
    /// wrong fractional occupations, so a partly filled frontier of nearly degenerate shells can
    /// defeat it ([`DENSITY_MIXING`]).
    pub density_mixing: Option<f64>,
}
/// The first step of the density mixing of the last-resort SCF stage, a fraction of the change
/// of the density.
const DENSITY_MIXING: f64 = 0.3;
/// The first width (Hartree) of the last-resort stage and the factor by which it narrows, tried
/// in this order until one converges. The restricted Gd atom converges on the first; the
/// unrestricted one with equal spins at 0.005 only on the second (0.02 and then steps of 1.5).
const RESCUE_LADDERS: [(f64, f64); 2] = [(occupation::ANNEALING_START, 3.), (0.02, 1.5)];
/// The narrowing factor below which the last-resort stage gives up shrinking a lost step.
const MIN_RESCUE_STEP: f64 = 1.01;
/// The best candidate of the starts of one width, with its Hartree and exchange-correlation
/// energies, its `+U` energy and report, and the levels of its columns.
type Best<R> = (
    Candidate<R>,
    R,
    R,
    Option<(R, Vec<crate::hubbard::MolecularHubbardReport>)>,
    Vec<Vec<R>>,
);
struct Evaluation<R: MolecularReal = f64> {
    f: Vec<Matrix<R>>,
    energy: R,
    hartree: R,
    xc: R,
    fields: Option<Fields<R>>,
    hubbard_energy: Option<R>,
    hubbard_report: Option<Vec<crate::hubbard::MolecularHubbardReport>>,
    /// `dE_xc / dA` at fixed `D` per spin, `[spin][axis]`: a meta-GGA's `tau~` of complex
    /// densities with a partial core (zero otherwise).
    xc_current: [[R; 3]; 2],
    /// The energy of each term, by slot.
    terms: mandacaru_models::term::Energies<R>,
}
/// The grid fields behind one evaluation that a derivative of the energy needs:
/// the valence spin densities, the Hartree potential of their sum and the
/// exchange-correlation potentials (`terms`) of the densities with the core.
pub(super) struct Fields<R: MolecularReal = f64> {
    pub(super) valence: Buffer<R>,
    pub(super) hartree: Buffer<R>,
    pub(super) terms: xc::Xc<R>,
}
/// What [`response_with_energy`] evaluates for a force, in the scalar of the calculation.
pub struct KohnShamResponse<R: crate::real::MolecularReal> {
    pub(crate) fock: Vec<DMatrix<num_complex::Complex<R>>>,
    pub(crate) valence: Buffer<R>,
    pub(crate) hartree: Buffer<R>,
    pub(crate) terms: xc::Xc<R>,
    pub(crate) energy: R,
}
/// The Fock matrices and grid fields of orthonormal-frame spin densities.
pub(super) fn response<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[Matrix<R>],
    name: &str,
) -> Result<(Vec<Matrix<R>>, Fields<R>)> {
    let (fock, fields, _) = response_with_energy(integrals, d, name)?;
    Ok((fock, fields))
}
/// The same evaluation also provides the energy, without repeating the SCF work.
pub(super) fn response_with_energy<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[Matrix<R>],
    name: &str,
) -> Result<(Vec<Matrix<R>>, Fields<R>, R)> {
    let (fock, fields, energy, _) = response_with_parts(integrals, d, name)?;
    Ok((fock, fields, energy))
}
/// The Fock matrices, grid fields and energy of a Kohn-Sham state's densities, for a force.
pub(crate) fn kohn_sham_response<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[Matrix<R>],
    name: &str,
) -> Result<KohnShamResponse<R>> {
    let (fock, fields, energy) = response_with_energy(integrals, d, name)?;
    Ok(KohnShamResponse {
        fock,
        valence: fields.valence,
        hartree: fields.hartree,
        terms: fields.terms,
        energy,
    })
}
/// [`response_with_energy`] and the Hartree energy of the same evaluation.
pub(super) fn response_with_parts<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[Matrix<R>],
    name: &str,
) -> Result<(Vec<Matrix<R>>, Fields<R>, R, R)> {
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
pub(super) fn response_with_shared<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[Matrix<R>],
    name: &str,
    gradients: Option<&RealSamples>,
    screened: Option<&Screening<R>>,
) -> Result<(Vec<Matrix<R>>, Fields<R>, R, R)> {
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

fn evaluate<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    h: &Matrix<R>,
    d: &[Matrix<R>],
    name: &str,
    poisson: &mut dyn HartreeSolver<R>,
    orbital_gradients: Option<&RealSamples>,
    screened: Option<&Screening<R>>,
) -> Result<Evaluation<R>> {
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
fn evaluate_scratch<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    h: &Matrix<R>,
    d: &[Matrix<R>],
    name: &str,
    poisson: &mut dyn HartreeSolver<R>,
    orbital_gradients: Option<&RealSamples>,
    screened: Option<&Screening<R>>,
    scratch: Option<(&mut [Complex<R>], &mut [Complex<R>])>,
) -> Result<Evaluation<R>> {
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
pub(super) struct EvalExtras<'a, R: MolecularReal = f64> {
    pub orbital_gradients: Option<&'a RealSamples>,
    pub screened: Option<&'a Screening<R>>,
    pub field: Option<[f64; 3]>,
    pub frozen_xc: Option<&'a FrozenXc<R>>,
}

struct EvalMode<'a, R: MolecularReal> {
    retain: bool,
    scratch: Option<(&'a mut [Complex<R>], &'a mut [Complex<R>])>,
    complex_density: bool,
}

pub(super) fn fock_and_energy<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    h: &Matrix<R>,
    d: &[Matrix<R>],
    name: &str,
    poisson: &mut dyn HartreeSolver<R>,
    extras: EvalExtras<'_, R>,
    scratch: (&mut [Complex<R>], &mut [Complex<R>]),
) -> Result<(Vec<Matrix<R>>, R, [[R; 3]; 2])> {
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
/// The `+U` term of an all-electron basis added to the atom-centered Fock matrices and energies
/// (the shells of `MolecularIntegrals::with_atomic_hubbard`); the report of a real density.
fn atomic_hubbard<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    d: &[Matrix<R>],
    complex_density: bool,
    f: &mut [Matrix<R>],
    energies: &mut mandacaru_models::term::Energies<R>,
) -> Result<Option<Vec<crate::hubbard::MolecularHubbardReport>>> {
    let Some(hubbard) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.hubbard.as_ref())
        .or(integrals.atomic_hubbard.as_deref())
    else {
        return Ok(None);
    };
    let ctx = &integrals.context;
    let (energy, shifts, report) = if complex_density {
        let (energy, shifts) = hubbard.evaluate_complex(ctx, d)?;
        (energy, shifts, None)
    } else {
        let (energy, shifts, report) = hubbard.evaluate(ctx, d)?;
        let shifts = shifts
            .into_iter()
            .map(|s| s.map(|v| num_complex::Complex::new(v, R::ZERO)))
            .collect();
        (energy, shifts, Some(report))
    };
    for (fock, shift) in f.iter_mut().zip(shifts) {
        *fock += shift;
    }
    energies.add(mandacaru_models::term::EnergySlot::Hubbard, energy);
    Ok(report)
}
fn evaluate_with<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    h: &Matrix<R>,
    d: &[Matrix<R>],
    name: &str,
    poisson: &mut dyn HartreeSolver<R>,
    extras: EvalExtras<'_, R>,
    mode: EvalMode<'_, R>,
) -> Result<Evaluation<R>> {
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
    // An all-electron reference is evaluated on its atom-centered points alone. A consumer that
    // asks for the grid fields gets empty ones: its kernels are the engine's, and nothing reads
    // a field of an all-electron state on a uniform grid.
    if integrals.atomic.is_some() {
        // A complex density enters a density functional through its real part, and a meta-GGA
        // also through the current of its imaginary part (the gauge-invariant kinetic density);
        // a uniform vector potential only through the one-body terms the propagation adds (it
        // cancels from the gauge-invariant kinetic density of an all-electron system).
        let frozen = frozen_xc.and_then(|f| f.atomic.as_ref());
        let (mut f, mut energies) =
            crate::atom_centered::kohn_sham::evaluate(integrals, h, d, name, frozen)?;
        let atomic_report = atomic_hubbard(integrals, d, complex_density, &mut f, &mut energies)?;
        let fields = match retain {
            true => Some(Fields {
                valence: integrals.context.allocate::<R>(0)?,
                hartree: integrals.context.allocate::<R>(0)?,
                terms: xc::Xc {
                    energy: R::ZERO,
                    potentials: integrals.context.allocate::<R>(0)?,
                    tau_potentials: None,
                    gradient_potentials: None,
                },
            }),
            false => None,
        };
        return Ok(Evaluation {
            f,
            energy: energies.total(),
            hartree: energies
                .get(mandacaru_models::term::EnergySlot::Hartree)
                .unwrap_or(R::ZERO),
            xc: energies
                .get(mandacaru_models::term::EnergySlot::Xc)
                .unwrap_or(R::ZERO),
            fields,
            hubbard_energy: energies.get(EnergySlot::Hubbard),
            hubbard_report: atomic_report,
            xc_current: [[R::ZERO; 3]; 2],
            terms: energies,
        });
    }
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
    let xc: &dyn EnergyTerm<Molecule<'_, '_, R>> = match &frozen {
        Some(frozen) => frozen,
        None => &XcTerm,
    };
    let terms: [&dyn EnergyTerm<Molecule<'_, '_, R>>; 8] = [
        &HartreeTerm,
        xc,
        &OneBodyTerm,
        &LocalTerm,
        &hubbard,
        &crate::sphere_terms::SphereTerm {
            frozen: frozen_xc.and_then(|f| f.spheres.as_ref()),
        },
        &ExchangeTerm,
        &ConstantTerm,
    ];
    let mut fields = MolecularFields::new(integrals, d, scratch)?;
    for term in terms {
        term.fields(&system, d, &mut fields)?;
    }
    system.project(d, &mut fields)?;
    let mut energies = Energies::default();
    let mut matrices = Matrices::new::<Molecule<'_, '_, R>>(d.len());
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
    let hartree_energy = energies.get(EnergySlot::Hartree).unwrap_or(R::ZERO);
    let xc_energy = energies.get(EnergySlot::Xc).unwrap_or(R::ZERO)
        + energies.get(EnergySlot::ExactExchange).unwrap_or(R::ZERO);
    let hubbard_energy = energies.get(EnergySlot::Hubbard);
    let n = integrals.grid.index.points();
    let xc_current = fields.xc_current;
    let terms = fields
        .xc
        .take()
        .ok_or_else(|| invalid("the evaluation has no exchange-correlation"))?;
    let fields = match fields.valence.take() {
        Some(valence) => {
            let mut potential = integrals.context.allocate::<R>(n)?;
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
    let evaluation = Evaluation {
        f,
        energy,
        hartree: hartree_energy,
        xc: xc_energy,
        fields,
        hubbard_energy,
        hubbard_report: hubbard.report.into_inner(),
        xc_current,
        terms: energies,
    };
    Ok(evaluation)
}
/// A screened hybrid's exact exchange: the short-range pair integrals, the
/// exact-exchange fraction and, on PAW-LCAO, the frozen short-range semilocal
/// exchange of the spheres (a one-body matrix and a constant).
/// The exchange-correlation term of a reference frozen to first order about it (the real-time
/// Hartree kernel): the reference's potentials `v_0,s` (`2 n`), its energy `E_0` and valence spin
/// densities `n_0,s`; at the densities `n_s` the term is `E_0 + int v_0,s (n_s - n_0,s)` with the
/// potentials `v_0,s`.
pub(crate) struct FrozenXc<R: MolecularReal = f64> {
    pub(crate) potentials: Buffer<R>,
    pub(crate) energy: R,
    pub(crate) valence: Buffer<R>,
    /// The spheres' exchange-correlation frozen with it (their Hartree remainder stays dynamic).
    pub(crate) spheres: Option<crate::sphere_terms::FrozenSpheres<R>>,
    /// The all-electron atom-centered basis's reference (it forms no uniform-grid potentials).
    pub(crate) atomic: Option<crate::atom_centered::kohn_sham::AtomicFrozen<R>>,
}
impl<R: MolecularReal> FrozenXc<R> {
    pub(crate) fn new(
        integrals: &MolecularIntegrals<R>,
        d: &[Matrix<R>],
        name: &str,
    ) -> Result<Self> {
        if integrals.atomic.is_some() {
            return Ok(Self {
                potentials: integrals.context.allocate::<R>(1)?,
                energy: R::ZERO,
                valence: integrals.context.allocate::<R>(1)?,
                spheres: None,
                atomic: Some(crate::atom_centered::kohn_sham::AtomicFrozen::new(
                    integrals, d, name,
                )?),
            });
        }
        let (_, fields, _, _) = response_with_parts(integrals, d, name)?;
        let spheres = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())
            .map(|spheres| spheres.freeze_xc(&integrals.context, name, d))
            .transpose()?;
        Ok(Self {
            potentials: fields.terms.potentials,
            energy: fields.terms.energy,
            valence: fields.valence,
            spheres,
            atomic: None,
        })
    }
}
pub(super) struct Screening<R: MolecularReal = f64> {
    pub(super) eri: std::sync::Arc<super::integrals::Eri<R>>,
    pub(super) fraction: f64,
    pub(super) one_body: Option<DMatrix<f64>>,
    pub(super) constant: f64,
    /// The spin dependence of the spheres' semilocal exchange (PAW-LCAO only).
    pub(super) spin: Option<crate::paw::SpinTerms>,
}
impl<R: MolecularReal> MolecularIntegrals<R> {
    /// Refuses the `hubbard_u` request of these integrals, if there is one, when the consumer
    /// `scope` does not take it with `functional` (`models::hubbard_request::check_scope`).
    pub(super) fn require_hubbard_scope(&self, functional: &str, scope: Use) -> Result<()> {
        if self.atomic_hubbard.is_some()
            || self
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
}
impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The Poisson solver of the Hartree term of a functional, in the scalar of the calculation
    /// (a screened hybrid's included).
    pub(super) fn hartree_solver(&self) -> Result<Hartree<R>> {
        Hartree::for_grid(self)
    }
    /// The screened exact exchange of `name`, or `None` for a semilocal functional.
    /// On PAW-LCAO the pair integrals carry the compensation charges and the
    /// one-center tensor under the screened kernel, never the bare one.
    pub(super) fn screening(&self, name: &str) -> Result<Option<Screening<R>>> {
        let Some((omega, fraction)) = mandacaru_models::functional(name)?.screened_exchange else {
            return Ok(None);
        };
        if self.atomic.is_some() {
            // The atom-centered engine forms its own exact exchange: the Fock matrices of its
            // SCF are built from it, and the response reads the same pair integrals (augmented
            // with PAW one-center and compensation exchange pairs on PAW-NAO).
            let base = if omega == 0. {
                self.smooth_eri()?
            } else {
                crate::atom_centered::kohn_sham::short_range_eri(self, omega)?
            };
            if let Some(setup) = self.paw_setup.as_ref() {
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
                let screened = setup.screened_exchange(self, omega, fraction)?;
                return Ok(Some(Screening {
                    eri: std::sync::Arc::new(super::integrals::Eri::Augmented {
                        m: self.m(),
                        base,
                        correction: screened.pairs,
                    }),
                    fraction,
                    one_body: Some(screened.one_body),
                    constant: screened.constant,
                    spin: Some(screened.spin),
                }));
            }
            return Ok(Some(Screening {
                eri: base,
                fraction,
                one_body: None,
                constant: 0.,
                spin: None,
            }));
        }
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
        let samples = R::view(&self.orthonormal_samples).ok_or_else(|| {
            invalid("the orthonormal samples are not stored in the calculation's scalar")
        })?;
        let base = std::sync::Arc::new(super::integrals::cholesky_from_grid(
            ctx,
            &self.grid,
            samples,
            m,
            1e-12,
            &mut Poisson::<R>::screened(ctx, &self.grid, omega)?,
            None,
        )?);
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
        let screened = setup.screened_exchange(self, omega, fraction)?;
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
    /// One-electron matrix of the Kohn-Sham model: the shared core operator
    /// plus the frozen atomic one-center Kohn-Sham difference of a PAW setup (a float64 table,
    /// rounded once into the scalar of the calculation).
    pub(crate) fn kohn_sham_core(&self) -> Matrix<R> {
        let m = self.m();
        // The corrections of a float32 stack are symmetric to their rounding: its core takes the
        // Hermitian part (a float64 stack's is returned as it is).
        self.fock_hermitian(Matrix::<R>::from_fn(m, m, |a, b| {
            Complex::new(
                self.one.as_slice()[a * m + b]
                    + self
                        .corrections
                        .as_ref()
                        .and_then(|c| c.dft.as_ref())
                        .map_or(R::ZERO, |p| R::constant(p.one[(a, b)])),
                R::ZERO,
            )
        }))
    }
}
impl MolecularIntegrals {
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
}
impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The spheres' exact remainders deferred until the guard drops or the SCF that holds it
    /// releases them ([`Self::iterate_start`]): a cold start runs on the dataset's linearized
    /// one-center terms until its density settles. `None` without spheres.
    pub(crate) fn defer_sphere_terms(&self) -> Option<crate::sphere_terms::Deferral<'_>> {
        self.corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())
            .map(|s| s.defer())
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
    ///
    /// A caller that holds the spheres' deferral ([`Self::defer_sphere_terms`]) gets them switched
    /// on once the density residual falls below [`crate::sphere_terms::SPHERE_START_RESIDUAL`],
    /// with a new mixer history; no run converges before it.
    pub(crate) fn iterate_start(
        &self,
        start: &[Matrix<R>],
        electrons: &[usize],
        filling: Option<Filling<'_, R>>,
        options: &ScfOptions,
        projector: Option<&std::sync::Arc<scf::DensityProjector<R>>>,
        mut step: impl FnMut(&[Matrix<R>]) -> Result<(Vec<Matrix<R>>, R)>,
    ) -> Result<StartRun<R>> {
        // The density a blocked double-group run holds its occupations to (maximum overlap):
        // two irreps' frontier levels within the density's change hand the hole of an open shell
        // back and forth each iteration under the aufbau; the orbitals that overlap the last
        // density most are filled instead, so the hole stays in its irrep. None: the aufbau.
        let held: std::cell::RefCell<Option<Vec<Matrix<R>>>> = std::cell::RefCell::new(None);
        // The third value is the largest change a shared occupation of a degenerate shell made.
        let fill = |levels: Option<&[Vec<R>]>, c: &[Matrix<R>]| -> Result<(Vec<Vec<R>>, R, R)> {
            let mut shells = R::ZERO;
            let mut occs = Vec::with_capacity(c.len());
            let mut entropy_sum = R::ZERO;
            let held = held.borrow();
            for (k, (c, &n)) in c.iter().zip(electrons).enumerate() {
                match (&filling, levels) {
                    (Some(filling), Some(levels)) => {
                        let (f, s, spread) = occupation::occupations_entropy_shells(
                            &levels[k],
                            n,
                            filling.smearing,
                            R::constant(filling.width),
                        )?;
                        occs.push(f);
                        entropy_sum += s;
                        shells = shells.larger(spread);
                    }
                    _ => match held.as_ref() {
                        Some(previous) => occs.push(held_occupations(c, &previous[k], n)),
                        None => occs.push(occupation::aufbau(c.ncols(), n)),
                    },
                }
            }
            let entropy = filling.as_ref().map_or(R::ZERO, |filling| {
                -R::constant(filling.width) * R::constant(filling.degeneracy) * entropy_sum
            });
            Ok((occs, entropy, shells))
        };
        let density = |c: &[Matrix<R>], f: &[Vec<R>]| -> Vec<Matrix<R>> {
            c.iter()
                .zip(f)
                .map(|(c, f)| occupation::density(c, f))
                .collect()
        };
        let project = |d: Vec<Matrix<R>>| scf::DensityProjector::project_all(projector, d);
        // A caller that deferred the spheres' remainders (a cold start, `defer_sphere_terms`) has
        // them switched on here once the density has settled; a settled start has them from the
        // first iteration. Similarly, implicit continuum solvation is deferred until the bare
        // HCore initial guess has relaxed to a physical neutral density (`residual < 1e-2`).
        let spheres = self.corrections.as_ref().and_then(|c| c.spheres.as_ref());
        let deferred = spheres.is_some_and(|s| !s.is_live());
        let deferred_solv = self.solvent.is_some();
        let start_levels = filling.as_ref().map(|f| f.levels);
        let mixing = filling.as_ref().and_then(|f| f.density_mixing);
        let mut c = start.to_vec();
        let (mut filled, mut entropy, _) = fill(start_levels, &c)?;
        let mut d = project(density(&c, &filled));
        let mut history = vec![];
        let mut converged = false;
        for retry in [false, true] {
            // Density mixing has one pass: the second differs only in the level shift, which holds
            // occupations against the levels and so can end on a state that is not aufbau.
            if retry && mixing.is_some() {
                break;
            }
            if retry {
                *held.borrow_mut() = None;
                c = start.to_vec();
                (filled, entropy, _) = fill(start_levels, &c)?;
                d = project(density(&c, &filled));
                history = vec![];
            }
            let mut previous: Option<R> = None;
            let mut previous_free: Option<R> = None;
            let mut mixer = Diis::<R>::new();
            let mut shift = R::ZERO;
            let deferral = if deferred {
                spheres.map(|s| s.defer())
            } else {
                None
            };
            let solv_deferral = if deferred_solv {
                self.solvent.as_ref().map(|s| s.defer())
            } else {
                None
            };
            let mut live = !deferred;
            let mut solv_live = !deferred_solv;
            let mut just_switched = false;
            // The spinor Fock matrix solved in the blocks of a point group keeps every orbital in
            // its irrep, so the hole of an open shell cannot mix between them: where two irreps'
            // frontier levels are close the aufbau flips the hole between them each iteration and
            // the residual hovers. Such a run holds its occupations by maximum overlap (`held`).
            let blocked = projector.is_none()
                && start.first().is_some_and(|c| c.nrows() == 2 * self.m())
                && self
                    .atomic
                    .as_ref()
                    .is_some_and(|engine| engine.group_blocks_active());
            // The energy threshold the run asks, met at what the stored samples resolve when it
            // is below it (nothing for float64 samples).
            let (_, resolved_energy) = self.scf_resolution();
            for _ in 1..=options.max_iterations {
                self.context.check_cancelled()?;
                let (f, energy) = step(&d)?;
                let tolerance = self.kohn_sham_threshold(R::constant(options.tolerance), energy);
                let free = energy + entropy;
                let gradient = scf::stationarity_in(projector, &f, &d);
                // The energy the scalar cannot resolve at this size (zero in float64).
                let unresolved = resolved_energy * energy.mag();
                if retry
                    && previous_free
                        .is_some_and(|p| free > p + R::constant(1e-10).larger(unresolved))
                    && shift == R::ZERO
                {
                    shift = R::constant(0.5);
                }
                let mut effective = if options.diis && mixing.is_none() {
                    mixer.extrapolate(&f, &d)
                } else {
                    f
                };
                if shift > R::ZERO {
                    for (f, d) in effective.iter_mut().zip(&d) {
                        *f += (Matrix::<R>::identity(f.nrows(), f.nrows()) - d)
                            * Complex::new(shift, R::ZERO);
                    }
                }
                let solved = effective
                    .into_iter()
                    .map(|f| {
                        let f = self.fock_hermitian(f);
                        match self.atomic.as_ref() {
                            // A spinor Fock matrix of the atom-centered engine: the double group
                            // blocks and Kramers pairs of the grid's group (the plain solver when
                            // the group is off).
                            Some(engine) if projector.is_none() && f.nrows() == 2 * self.m() => {
                                scf::solve_fock(f, |f| engine.spinor_eigen(f, &self.lowdin))
                            }
                            _ => scf::DensityProjector::diagonalize(projector, f),
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let levels: Vec<Vec<R>> = solved.iter().map(|(e, _)| e.clone()).collect();
                c = solved.into_iter().map(|(_, c)| c).collect();
                let span = levels
                    .iter()
                    .flatten()
                    .fold(R::ZERO, |s, l| s.larger(l.mag()));
                let levels = filling.as_ref().map(|_| levels);
                let shells;
                (filled, entropy, shells) = fill(levels.as_deref(), &c)?;
                // The floor of the float32 density residual in the mixing stage: the change
                // the shared occupation of a degenerate shell makes, and the rounding unit of
                // the levels through the occupation slope f (1 - f) / width (float64 has none).
                let floor = match &filling {
                    Some(filling) if mixing.is_some() && std::mem::size_of::<R>() == 4 => {
                        let slope = filled
                            .iter()
                            .flatten()
                            .fold(R::ZERO, |m, &f| m.larger(f * (R::ONE - f)));
                        Some(shells + R::EPS * span * slope / R::constant(filling.width))
                    }
                    _ => None,
                };
                let raw = density(&c, &filled);
                let next = project(raw.clone());
                // How far the orbitals' own density is from the group (zero without a projector).
                let asymmetry = scf::DensityProjector::asymmetry(&raw, &next);
                let residual = scf::DensityProjector::asymmetry(&d, &next);
                // The first iteration with the remainders on moved the density far: the linearized
                // state was not near the exact one, so the start begins again with them on.
                if std::mem::take(&mut just_switched)
                    && residual.report() > crate::sphere_terms::SPHERE_RESTART_RESIDUAL
                {
                    c = start.to_vec();
                    (filled, entropy, _) = fill(start_levels, &c)?;
                    d = project(density(&c, &filled));
                    history = vec![];
                    mixer = Diis::<R>::new();
                    previous = None;
                    previous_free = None;
                    shift = R::ZERO;
                    continue;
                }
                let iteration = history.len() + 1;
                let delta = previous.map(|p| energy - p);
                let delta_free = previous_free.map(|p| free - p);
                history.push(Iteration {
                    iteration,
                    energy,
                    delta,
                    residual,
                });
                self.context.report(|| {
                    mandacaru_math::progress::Progress::new("scf")
                        .count("iteration", iteration)
                        .energy("energy", energy.report())
                        .energy_if("delta", delta.map(|d| d.report()))
                        .number("residual", residual.report())
                });
                let input = std::mem::replace(&mut d, next);
                previous = Some(energy);
                previous_free = Some(free);
                if blocked
                    && !retry
                    && filling.is_none()
                    && (held.borrow().is_some() || residual.report() < 1e-2)
                {
                    *held.borrow_mut() = Some(d.clone());
                }
                // The terms enter at the density the SCF has reached, with a new history: the
                // mixer's earlier steps and the energies describe a Hamiltonian without them.
                if !live && residual.report() < crate::sphere_terms::SPHERE_START_RESIDUAL {
                    if let Some(deferral) = &deferral {
                        deferral.release();
                    }
                    live = true;
                    just_switched = true;
                    mixer = Diis::<R>::new();
                    previous = None;
                    previous_free = None;
                    continue;
                }
                if !solv_live && residual.report() < 1e-2 {
                    if let Some(deferral) = &solv_deferral {
                        deferral.release();
                    }
                    solv_live = true;
                    mixer = Diis::<R>::new();
                    previous = None;
                    previous_free = None;
                    continue;
                }
                let energy_tolerance = R::constant(options.tolerance).larger(unresolved);
                let residual_tolerance = floor.map_or(tolerance, |floor| tolerance.larger(floor));
                // float32 mixing also stops where the residual no longer falls (less than 10 %
                // over three iterations) within ten floors.
                let stagnated = floor.is_some()
                    && history.len() > 3
                    && residual > history[history.len() - 4].residual * R::constant(0.9)
                    && residual < residual_tolerance * R::constant(10.);
                if live
                    && solv_live
                    && delta.is_some_and(|de: R| de.mag() < energy_tolerance)
                    && delta_free.is_some_and(|df: R| df.mag() < energy_tolerance)
                    && (residual < residual_tolerance || stagnated)
                    && gradient < tolerance
                    && asymmetry < tolerance.larger(R::constant(scf::SYMMETRIZE_TOLERANCE))
                    // A residual above the threshold can also be that of a state that is not
                    // self-consistent: the output density must then give the input's energy.
                    && (floor.is_none()
                        || residual < tolerance
                        || (step(&d)?.1 - energy).mag() < energy_tolerance)
                {
                    converged = true;
                    break;
                }
                // The next input density of the mixing stage; a converged run keeps the output.
                if let Some(beta) = mixing {
                    let beta = Complex::new(R::constant(beta), R::ZERO);
                    let errors: Vec<Matrix<R>> = d.iter().zip(&input).map(|(o, i)| o - i).collect();
                    let values: Vec<Matrix<R>> = input
                        .iter()
                        .zip(&errors)
                        .map(|(i, e)| i + e * beta)
                        .collect();
                    d = mixer.mix(&values, errors);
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
    ) -> Result<MeanField<R>> {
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
    ) -> Result<MeanField<R>> {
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
    ) -> Result<MeanField<R>> {
        self.collinear_kohn_sham_solve(
            functional,
            particles,
            unrestricted,
            options,
            (smearing, width),
            (None, None),
            crate::MultigridScf::Off,
        )
    }

    /// Kohn-Sham DFT with explicit multi-level `NAO` integration-grid strategy
    /// (`MultigridScf::Off`, `Cascadic`, or `VCycle`).
    #[allow(clippy::too_many_arguments)]
    pub fn kohn_sham_multigrid(
        &self,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &ScfOptions,
        smearing: &str,
        width: f64,
        multigrid_scf: crate::MultigridScf,
    ) -> Result<MeanField<R>> {
        self.kohn_sham_multigrid_framed(
            functional,
            particles,
            unrestricted,
            options,
            smearing,
            width,
            multigrid_scf,
            true,
        )
    }

    /// Like [`Self::kohn_sham_multigrid`], controlling whether [`MeanField::fix_frame`] runs
    /// eagerly on completion (pure DFT energy/force runs skip deterministic degenerate-cluster
    /// gauge fixing unless a quantum solver, active space, or Hamiltonian export needs it).
    #[allow(clippy::too_many_arguments)]
    pub fn kohn_sham_multigrid_framed(
        &self,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &ScfOptions,
        smearing: &str,
        width: f64,
        multigrid_scf: crate::MultigridScf,
        fix_frame: bool,
    ) -> Result<MeanField<R>> {
        if self.has_spin_orbit() {
            return Err(mandacaru_math::Error::Unsupported(
                "a molecule with spin-orbit datasets uses spinor_kohn_sham".into(),
            ));
        }
        self.collinear_kohn_sham_solve_framed(
            functional,
            particles,
            unrestricted,
            options,
            (smearing, width),
            (None, None),
            multigrid_scf,
            fix_frame,
        )
    }

    /// Evaluates the orthonormal-frame Kohn-Sham Fock matrices and total energy for densities `d`.
    pub fn kohn_sham_fock(&self, functional: &str, d: &[Matrix<R>]) -> Result<(Vec<Matrix<R>>, R)> {
        let m = self.m();
        if d.is_empty() || d.len() > 2 || d.iter().any(|d| d.shape() != (m, m)) {
            return Err(invalid("Kohn-Sham Fock needs one or two spin densities"));
        }
        if self.paw_supercell.is_some() {
            return R::supercell_fock(self, functional, d);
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
        ground_state: &MeanField<R>,
        shifts: Option<&[Matrix<R>]>,
        width: Option<f64>,
        options: &ScfOptions,
    ) -> Result<MeanField<R>> {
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
            .or(ground_state.smearing_width.map(|w| w.widen()))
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
            crate::MultigridScf::Off,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collinear_kohn_sham_solve(
        &self,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &ScfOptions,
        (smearing, width): (&str, f64),
        (warm_start, shifts): (Option<(Vec<Matrix<R>>, Vec<Vec<R>>)>, Option<&[Matrix<R>]>),
        multigrid_scf: crate::MultigridScf,
    ) -> Result<MeanField<R>> {
        self.collinear_kohn_sham_solve_framed(
            functional,
            particles,
            unrestricted,
            options,
            (smearing, width),
            (warm_start, shifts),
            multigrid_scf,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collinear_kohn_sham_solve_framed(
        &self,
        functional: &str,
        particles: [usize; 2],
        unrestricted: bool,
        options: &ScfOptions,
        (smearing, width): (&str, f64),
        (warm_start, shifts): (Option<(Vec<Matrix<R>>, Vec<Vec<R>>)>, Option<&[Matrix<R>]>),
        multigrid_scf: crate::MultigridScf,
        fix_frame: bool,
    ) -> Result<MeanField<R>> {
        let definition = mandacaru_models::functional(functional)?;
        // On the atom-centered engine `symmetrize` asks for the wedge of the grid's point group,
        // with no projection of the density: a restart with one-body shifts runs on the whole
        // grid instead of raising (the state need not be invariant).
        let wedge_only = self.atomic.is_some();
        // A hybrid functional's exact exchange comes from the pair matrix (itself built on the
        // wedge of the group, [`crate::atom_centered::Engine::pair_matrix`]); only its
        // semilocal part sweeps the wedge here.
        let wedge_on = options.symmetrize && wedge_only && shifts.is_none();
        let unprojected;
        let options = if wedge_only && options.symmetrize {
            unprojected = ScfOptions {
                symmetrize: false,
                ..options.clone()
            };
            &unprojected
        } else {
            options
        };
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
            let mut out = R::supercell_kohn_sham(
                self,
                functional,
                particles,
                unrestricted,
                options,
                (smearing, width),
            )?;
            out.raised.multigrid = multigrid_name(multigrid_scf).map(|mode| {
                crate::scf::MultigridNote::not_run(mode, crate::multigrid::NO_HIERARCHY)
            });
            return Ok(out);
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
            // The projected state is invariant under the point group, so an atom-centered
            // engine sweeps the wedge of its grid (a density that is not invariant is swept whole).
            if let Some(engine) = self.atomic.as_ref() {
                if wedge_on {
                    engine.enable_group(crate::atom_centered::groups::GROUP_TOLERANCE);
                } else {
                    engine.disable_group();
                }
            }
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
            let channels = if unrestricted { 2 } else { 1 };
            let workspace = ctx.reserve(
                product(&[m, m, 2 * std::mem::size_of::<R>(), 40 * channels])?
                    .checked_add(product(&[options.max_iterations, 128, 4])?)
                    .ok_or(mandacaru_math::Error::Overflow)?,
            )?;
            let h = self.kohn_sham_core();
            // A cold start (guesses included) runs on the linearized sphere terms until it
            // settles; a warm start has the exact ones from the first iteration.
            let cold = warm_start.is_none();
            let _guesses = if cold {
                self.defer_sphere_terms()
            } else {
                None
            };
            let mut starts: Vec<(Vec<Matrix<R>>, Vec<Vec<R>>)> = match warm_start {
                Some(pair) => vec![pair],
                None => {
                    let h_start = self
                        .atomic
                        .as_ref()
                        .filter(|e| e.sap_guess_enabled())
                        .and_then(|e| e.sap_fock())
                        .map(|f_ao| {
                            let f_orth = &self.lowdin.transpose() * f_ao * &self.lowdin;
                            self.fock_hermitian(Matrix::<R>::from_fn(m, m, |i, j| {
                                Complex::new(f_orth[(i, j)], R::ZERO)
                            }))
                        })
                        .unwrap_or_else(|| h.clone());
                    let (core_levels, core) = mandacaru_math::linalg::eigen(h_start)?;
                    vec![(vec![core; channels], vec![core_levels; channels])]
                }
            };
            let occupations = if unrestricted {
                particles.to_vec()
            } else {
                vec![particles[0]]
            };
            let mut poisson = self.hartree_solver()?;
            // Multigrid (Auto: V-cycle on level 2): its level-0 engine also builds the second
            // start, so no target-grid build is spent before the cycle.
            let target_grid_level = self.basis.atomic_grid.unwrap_or(0);
            let resolved_mg = multigrid_scf.resolve(target_grid_level);
            // An explicit mode runs on every route of the atom-centered engine (hybrid,
            // solvent, `+U`, restarts); `auto` keeps the plain cold start only.
            let requested = multigrid_name(multigrid_scf);
            let blocked = if self.atomic.is_none() {
                Some(crate::multigrid::NO_HIERARCHY)
            } else if target_grid_level == 0 {
                Some(crate::multigrid::NO_COARSER_GRID)
            } else {
                None
            };
            let plain = cold
                && shifts.is_none()
                && self.solvent.is_none()
                && definition.screened_exchange.is_none()
                && self.hubbard().is_none();
            let mg_eligible = resolved_mg != crate::MultigridScf::Off
                && blocked.is_none()
                && (requested.is_some() || plain);
            let mut note = requested
                .zip(blocked)
                .map(|(mode, why)| crate::scf::MultigridNote::not_run(mode, why));
            let coarse = if mg_eligible {
                Some(crate::atom_centered::kohn_sham::build_coarse_engine(
                    self, wedge_on,
                )?)
            } else {
                None
            };
            if shifts.is_none() && starts.len() == 1 && options.guesses >= 2 {
                let d = starts[0]
                    .0
                    .iter()
                    .zip(&occupations)
                    .zip(&starts[0].1)
                    .map(|((c, &n), levels)| {
                        Ok(occupation::density(
                            c,
                            &occupation::occupations_and_entropy(
                                levels,
                                n,
                                scheme,
                                R::constant(width),
                            )?
                            .0,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let f = match &coarse {
                    Some(coarse) => {
                        crate::atom_centered::kohn_sham::evaluate_on_engine(
                            self, coarse, &h, &d, functional, None,
                        )?
                        .0
                    }
                    None => {
                        evaluate(
                            self,
                            &h,
                            &d,
                            functional,
                            &mut poisson,
                            orbital_gradients.as_ref(),
                            screened.as_ref(),
                        )?
                        .f
                    }
                };
                let solved = f
                    .into_iter()
                    .map(|f| {
                        mandacaru_math::linalg::eigen(
                            self.fock_hermitian((&h + f) * Complex::new(R::constant(0.5), R::ZERO)),
                        )
                    })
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
                    let (cos, sin) = (R::constant(theta.cos()), R::constant(theta.sin()));
                    for k in 0..m {
                        c[(k, i)] = core[(k, i)] * cos + core[(k, a)] * sin;
                        c[(k, a)] = -core[(k, i)] * sin + core[(k, a)] * cos;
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
            // Converged and aufbau, then converged, then the lower free energy (what the SCF
            // minimizes); among unconverged candidates the smaller final residual
            // (`Candidate::beats_at_equal_standing`).
            let healthy = |c: &Candidate<R>| c.converged && c.aufbau_inversion.is_none();
            let better = |c: &Candidate<R>, b: &Candidate<R>| {
                let rank = |c: &Candidate<R>| (c.converged, healthy(c));
                rank(c) > rank(b)
                    || (rank(c) == rank(b) && c.beats_at_equal_standing(b, options.tolerance))
            };
            // Every start at one width; the best candidate, with the levels of its columns.
            let solve = |starts: Vec<(Vec<Matrix<R>>, Vec<Vec<R>>)>,
                         width: f64,
                         poisson: &mut Hartree<R>,
                         density_mixing: Option<f64>|
             -> Result<Best<R>> {
                let mut best: Option<Best<R>> = None;
                for (idx, (start, levels)) in starts.into_iter().enumerate() {
                    let n_pts = self.grid.index.points();
                    let mut total_scratch = ctx.allocate::<Complex<R>>(n_pts)?;
                    let mut hartree_scratch = ctx.allocate::<Complex<R>>(n_pts)?;
                    let _cold = if cold {
                        self.defer_sphere_terms()
                    } else {
                        None
                    };
                    let mut run_one = || {
                        self.iterate_start(
                            &start,
                            &occupations,
                            Some(Filling {
                                levels: &levels,
                                width,
                                degeneracy: if unrestricted { 1. } else { 2. },
                                smearing: scheme,
                                density_mixing,
                            }),
                            options,
                            projector,
                            |d: &[Matrix<R>]| {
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
                                    let degen = R::constant(if unrestricted { 1. } else { 2. });
                                    for (s, (f_s, d_s)) in value.f.iter_mut().zip(d).enumerate() {
                                        *f_s += &sh[s];
                                        value.energy += degen * (d_s * &sh[s]).trace().re;
                                    }
                                }
                                Ok((value.f, value.energy))
                            },
                        )
                    };
                    let run = if idx == 0 {
                        run_one()?
                    } else {
                        self.context.without_progress(run_one)?
                    };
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
                        let degen = R::constant(if unrestricted { 1. } else { 2. });
                        for (s, (f_s, d_s)) in value.f.iter_mut().zip(&run.densities).enumerate() {
                            *f_s += &sh[s];
                            value.energy += degen * (d_s * &sh[s]).trace().re;
                        }
                    }
                    // The aufbau test: a level holding more than a lower one (unshifted Fock), which
                    // Fermi-Dirac occupations never do; a level shift can hold such a state. It is
                    // kept, labeled, and a candidate that passes is preferred.
                    let mut inversion: Option<R> = None;
                    let mut column_levels = Vec::with_capacity(run.occupations.len());
                    // Occupations in the order of the levels, which is the order of `energies`.
                    let mut ordered = Vec::with_capacity(run.occupations.len());
                    for ((f, c), filled) in
                        value.f.iter().zip(&run.coefficients).zip(&run.occupations)
                    {
                        let levels: Vec<R> = (0..c.ncols())
                            .map(|j| (c.column(j).adjoint() * f * c.column(j))[(0, 0)].re)
                            .collect();
                        if scheme != mandacaru_math::smearing::Smearing::MethfesselPaxton {
                            // The levels of a float32 calculation are known to its rounding unit
                            // times the energy scale, so the margin is never below that.
                            let scale = levels.iter().fold(R::ZERO, |s, l| s.larger(l.mag()));
                            let margin = R::constant(scf::AUFBAU_TOLERANCE)
                                .larger(R::SCF_ENERGY_ULPS * R::EPS * scale);
                            if let Some((i, a)) = occupation::non_aufbau(&levels, filled, margin) {
                                inversion = Some(
                                    inversion.unwrap_or(R::ZERO).larger(levels[i] - levels[a]),
                                );
                            }
                        }
                        let mut order: Vec<usize> = (0..levels.len()).collect();
                        order.sort_by(|&a, &b| levels[a].total_order(levels[b]));
                        ordered.push(order.into_iter().map(|j| filled[j]).collect::<Vec<R>>());
                        column_levels.push(levels);
                    }
                    let fractional = !ordered.iter().all(|f| occupation::is_integer(f));
                    let energies = value
                        .f
                        .into_iter()
                        .map(|f| {
                            scf::DensityProjector::diagonalize(projector, self.fock_hermitian(f))
                                .map(|(e, _)| e)
                        })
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
            // Cascadic or V-cycle on the coarse engine (see `crate::multigrid`).
            if let Some(coarse) = coarse {
                // What the single-level build adds to the grid terms: the `+U` shells and the
                // one-body shifts of a restart, on either grid.
                let complete =
                    |d: &[Matrix<R>],
                     mut f: Vec<Matrix<R>>,
                     mut energies: mandacaru_models::term::Energies<R>| {
                        let report = atomic_hubbard(self, d, false, &mut f, &mut energies)?;
                        let mut energy = energies.total();
                        if let Some(sh) = shifts {
                            let degen = R::constant(if unrestricted { 1. } else { 2. });
                            for (s, (f_s, d_s)) in f.iter_mut().zip(d).enumerate() {
                                *f_s += &sh[s];
                                energy += degen * (d_s * &sh[s]).trace().re;
                            }
                        }
                        Ok::<_, mandacaru_math::Error>((f, energy, energies, report))
                    };
                let (mut target_builds, mut coarse_builds) = (0, 0);
                let outcome = self.multigrid(
                    resolved_mg,
                    &starts,
                    &crate::multigrid::Channels {
                        electrons: &occupations,
                        smearing: Some(scheme),
                        width,
                        degeneracy: if unrestricted { 1. } else { 2. },
                        every_start: unrestricted,
                    },
                    options,
                    projector,
                    |d: &[Matrix<R>]| {
                        coarse_builds += 1;
                        let (f, e) = crate::atom_centered::kohn_sham::evaluate_on_engine(
                            self, &coarse, &h, d, functional, None,
                        )?;
                        let (f, energy, _, _) = complete(d, f, e)?;
                        Ok((f, energy))
                    },
                    |d: &[Matrix<R>]| {
                        target_builds += 1;
                        let (f, e) = crate::atom_centered::kohn_sham::evaluate(
                            self, &h, d, functional, None,
                        )?;
                        let (f, energy, e, report) = complete(d, f, e)?;
                        let slot = |s| e.get(s).unwrap_or(R::ZERO);
                        let parts = (
                            slot(mandacaru_models::term::EnergySlot::Hartree),
                            slot(mandacaru_models::term::EnergySlot::Xc),
                            e.get(mandacaru_models::term::EnergySlot::Hubbard)
                                .zip(report),
                        );
                        Ok((f, energy, parts))
                    },
                    |f| scf::DensityProjector::diagonalize(projector, self.fock_hermitian(f)),
                )?;
                drop(coarse);
                let stalled = resolved_mg == crate::MultigridScf::VCycle
                    && matches!(outcome, crate::multigrid::Outcome::Warm(..));
                note = requested.map(|mode| crate::scf::MultigridNote {
                    mode,
                    target: target_builds,
                    coarse: coarse_builds,
                    reason: crate::multigrid::reason(
                        stalled,
                        definition.screened_exchange.is_some(),
                    ),
                });
                match outcome {
                    crate::multigrid::Outcome::Warm(c, levels) => starts = vec![(c, levels)],
                    crate::multigrid::Outcome::Converged(cycle) => {
                        let fractional =
                            !cycle.occupations.iter().all(|f| occupation::is_integer(f));
                        let (eh, exc, hubbard_data) = cycle.parts;
                        let candidate = Candidate {
                            energy: cycle.energy,
                            converged: true,
                            history: cycle.history,
                            coefficients: cycle.coefficients,
                            densities: cycle.densities,
                            energies: cycle.levels,
                            unstable_pair: None,
                            occupations: fractional.then_some(cycle.occupations),
                            aufbau_inversion: None,
                            entropy: cycle.entropy,
                        };
                        let mut state = self.finish_framed(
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
                            fix_frame,
                        )?;
                        state.smearing_width = Some(R::constant(width));
                        state.raised.multigrid = note;
                        if std::mem::size_of::<R>() == 4 {
                            // This route's own residual threshold.
                            let asked = R::constant(options.tolerance);
                            let used = R::constant(options.tolerance.sqrt() * 1e-2)
                                .larger(self.scf_resolution().0);
                            state.raised.residual = (used > asked).then_some((asked, used));
                        }
                        return Ok(state);
                    }
                }
            }

            // The occupations at the target width, from every start. A stiff frontier (a
            // degenerate or nearly degenerate shell: the occupations respond to its splitting
            // as 1 / width) can defeat DIIS there and end unconverged or held by the level shift
            // on a state that is not aufbau. Then the occupations are annealed (Rabuck and
            // Scuseria, J. Chem. Phys. 110, 695 (1999)): converged at a wide, stable width, then
            // narrowed in steps of three, each step started from the last. The better of the two
            // states is kept.
            let mut best = solve(starts.clone(), width, &mut poisson, None)?;
            // The lowest free energy aufbau state the last-resort stage passes through, converged
            // or not, at any width of its ladders: what is returned if the stage fails.
            let keep = |slot: &mut Option<Best<R>>, c: Best<R>| {
                let free = |c: &Best<R>| c.0.energy + c.0.entropy;
                if c.0.aufbau_inversion.is_none()
                    && slot.as_ref().is_none_or(|s| free(&c) < free(s))
                {
                    *slot = Some(c);
                }
            };
            let mut fallback: Option<Best<R>> = None;
            // Converge at `first`, then narrow by `factor` down to the target width.
            let mut annealed = |best: &mut Best<R>,
                                fallback: &mut Option<Best<R>>,
                                (first, factor): (f64, f64),
                                mixing: Option<f64>|
             -> Result<()> {
                let mut stage = width.max(first);
                let mut current = solve(starts.clone(), stage, &mut poisson, mixing)?;
                let mut step = factor;
                let mut beta = mixing;
                while current.0.converged && stage > width {
                    let next = (stage / step).max(width);
                    let start = (current.0.coefficients.clone(), current.4.clone());
                    let trial = solve(vec![start], next, &mut poisson, beta)?;
                    // The mixing stage retries a lost step from the last state: with a smaller
                    // step, and once the step cannot shrink, with a smaller mixing fraction.
                    if mixing.is_some() && !healthy(&trial.0) {
                        if stage / next > MIN_RESCUE_STEP {
                            step = (stage / next).sqrt();
                            keep(fallback, trial);
                            continue;
                        }
                        if beta.is_some_and(|b| b > DENSITY_MIXING / 8.) {
                            beta = beta.map(|b| b / 2.);
                            keep(fallback, trial);
                            continue;
                        }
                    }
                    stage = next;
                    let last = std::mem::replace(&mut current, trial);
                    if mixing.is_some() {
                        keep(fallback, last);
                    }
                    beta = mixing;
                }
                if stage == width && better(&current.0, &best.0) {
                    *best = current;
                } else if mixing.is_some() {
                    keep(fallback, current);
                }
                Ok(())
            };
            if !healthy(&best.0) && width < occupation::ANNEALING_START {
                annealed(
                    &mut best,
                    &mut fallback,
                    (occupation::ANNEALING_START, 3.),
                    None,
                )?;
            }
            // Last resort, reached only when no start and no annealing step converged: a ladder
            // of widths with the density mixed instead of DIIS on the Fock matrix, which
            // converges partly filled, nearly degenerate shells (Gd: 4f, 5d, 6s).
            if options.diis && !best.0.converged {
                for ladder in RESCUE_LADDERS {
                    if healthy(&best.0) {
                        break;
                    }
                    annealed(&mut best, &mut fallback, ladder, Some(DENSITY_MIXING))?;
                }
            }
            // A failed stage does not return a state that is not aufbau, or one above an aufbau
            // state it passed through; that state is labeled not converged.
            if let Some(mut other) = fallback {
                let free = |c: &Best<R>| c.0.energy + c.0.entropy;
                if !best.0.converged
                    && (best.0.aufbau_inversion.is_some() || free(&other) < free(&best))
                {
                    other.0.converged = false;
                    best = other;
                }
            }
            let (candidate, eh, exc, hubbard_data, _) = best;
            let mut state = self.finish_framed(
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
                fix_frame,
            )?;
            state.smearing_width = Some(R::constant(width));
            state.raised.multigrid = note;
            Ok(state)
        })
    }
}

/// The name of an explicitly requested multigrid mode (`None` for `auto` and `off`).
pub(crate) fn multigrid_name(mode: crate::MultigridScf) -> Option<&'static str> {
    match mode {
        crate::MultigridScf::Cascadic => Some("cascadic"),
        crate::MultigridScf::VCycle => Some("vcycle"),
        crate::MultigridScf::Auto | crate::MultigridScf::Off => None,
    }
}

/// The occupations of a blocked run held by maximum overlap: 1 for the `n` orbitals (columns of
/// `c`) that overlap the density `previous` most, 0 for the rest.
fn held_occupations<R: MolecularReal>(c: &Matrix<R>, previous: &Matrix<R>, n: usize) -> Vec<R> {
    let projected = previous * c;
    let weights: Vec<R> = (0..c.ncols())
        .map(|j| {
            (0..c.nrows())
                .map(|a| (c[(a, j)].conj() * projected[(a, j)]).re)
                .sum::<R>()
        })
        .collect();
    let mut order: Vec<usize> = (0..c.ncols()).collect();
    order.sort_by(|&a, &b| {
        weights[b]
            .partial_cmp(&weights[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut occupations = vec![R::ZERO; c.ncols()];
    for &j in order.iter().take(n) {
        occupations[j] = R::ONE;
    }
    occupations
}

#[cfg(test)]
mod tests;
