//! The grid pipeline every collinear response operator shares: from the
//! density changes of both spins (`densities`, and for a meta-GGA the gradient and kinetic-density
//! changes) to the potential changes of both spins: the XC kernel, the rVV10 kernel of the total
//! change, the Hartree potential of the total change. A closed shell is the unrestricted case on
//! `(d, +-d)`: its singlet's total `d + d` is its old `2 d` exactly, its triplet takes no Hartree
//! or rVV10 term, so the potentials are the same bit for bit.
use super::invalid;
use crate::real::MolecularReal;
use crate::MolecularIntegrals;
use mandacaru_math::{fft::Poisson, Buffer, Level, Result};
use mandacaru_models::{nonlocal, xc_kernel, xc_kernel::Kernel};
use num_complex::Complex;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex, PoisonError,
};

/// The whole-grid work of a response operator, counted where it is done: the lanes built (each a
/// Poisson solver, so one kernel construction and one transform), the grid passes (one per
/// `potential` call), and within them the Hartree solves and the exchange-correlation kernel
/// evaluations. The counts are deterministic; they are not timings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GridWork {
    pub lanes: u64,
    pub passes: u64,
    pub poisson: u64,
    pub xc: u64,
}

impl GridWork {
    /// The work done since `start`.
    pub fn since(self, start: GridWork) -> GridWork {
        GridWork {
            lanes: self.lanes - start.lanes,
            passes: self.passes - start.passes,
            poisson: self.poisson - start.poisson,
            xc: self.xc - start.xc,
        }
    }
}

/// The running count behind [`GridWork`], shared by the lanes of one operator (atomic: the lanes
/// run on the context's threads).
#[derive(Default)]
pub(super) struct Work {
    lanes: AtomicU64,
    passes: AtomicU64,
    poisson: AtomicU64,
    xc: AtomicU64,
}

impl Work {
    pub(super) fn get(&self) -> GridWork {
        GridWork {
            lanes: self.lanes.load(Ordering::Relaxed),
            passes: self.passes.load(Ordering::Relaxed),
            poisson: self.poisson.load(Ordering::Relaxed),
            xc: self.xc.load(Ordering::Relaxed),
        }
    }
}

/// The adiabatic semilocal XC kernel of a collinear ground state with valence densities `valence`
/// (`[spin][point]`): on the densities with the smooth core added half to each spin, the
/// relativistic exchange where the dataset and the functional both take it.
pub(super) fn semilocal_kernel<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    name: &str,
    valence: &[R],
) -> Result<Kernel<R>> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let semilocal = mandacaru_models::functional(name)?.semilocal;
    let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
    let mut rho = ctx.copy_slice(valence)?;
    if let Some(paw) = paw {
        for s in 0..2 {
            for k in 0..n {
                rho.as_mut_slice()[s * n + k] += R::constant(0.5 * paw.core.as_slice()[k]);
            }
        }
    }
    let relativistic =
        paw.is_some_and(|p| p.relativistic_exchange) && semilocal.relativistic_exchange();
    Kernel::new(
        ctx,
        &integrals.grid,
        rho.as_slice(),
        semilocal,
        relativistic,
    )
}

/// The rVV10 reference fields of a ground state with valence densities `valence` (`[spin][point]`)
/// and smooth core `core`: the total density with the core added half to each spin, as the ground
/// state's XC evaluates it (`models::xc`, for the semilocal and the meta-GGA pairing alike), and
/// the ground state's options (`b`, the default `C`). The correlation's own fields are float64
/// whatever the scalar of the calculation (its FFT convolution is the one the ground state's
/// potential takes, [`mandacaru_models::grid_xc::GridReal::nonlocal`]).
pub(super) fn nonlocal_reference<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    valence: &[R],
    core: Option<&[f64]>,
    b: f64,
) -> Result<nonlocal::Reference> {
    let ctx = &integrals.context;
    let grid = &integrals.grid;
    let n = grid.index.points();
    if valence.len() != 2 * n || core.is_some_and(|c| c.len() != n) {
        return Err(invalid(
            "the rVV10 reference needs both spins' densities on the grid",
        ));
    }
    let spin = |s: usize, k: usize| match core {
        Some(c) => valence[s * n + k].report() + 0.5 * c[k],
        None => valence[s * n + k].report(),
    };
    let mut total = ctx.allocate::<f64>(n)?;
    for (k, t) in total.as_mut_slice().iter_mut().enumerate() {
        *t = spin(0, k) + spin(1, k);
    }
    nonlocal::Reference::new(
        ctx,
        grid,
        &mut mandacaru_models::grid_xc::Stencil(grid),
        total.as_slice(),
        nonlocal::Options {
            b,
            ..Default::default()
        },
    )
}

/// The work arrays of one lane of a response operator.
pub(super) struct GridLane<R: MolecularReal = f64> {
    poisson: Option<Poisson<R>>,
    xc: Option<xc_kernel::Scratch<R>>,
    /// The density changes of both spins (`2 n`).
    pub(super) densities: Buffer<R>,
    /// The potential changes of both spins (`2 n`).
    pub(super) potentials: Buffer<R>,
    total: Buffer<Complex<R>>,
    hartree: Buffer<Complex<R>>,
    /// Meta-GGA work arrays: the changes of the gradient (`6 n`) and kinetic density (`2 n`) of
    /// both spins, and the kernel's changes of `v_tau` (`2 n`) and the flux (`6 n`).
    pub(super) meta: Option<[Buffer<R>; 4]>,
    work: Arc<Work>,
}

/// The kernel terms of an operator.
pub(super) struct Kernels<'k, R: MolecularReal = f64> {
    pub(super) xc: Option<&'k Kernel<R>>,
    pub(super) meta: Option<&'k xc_kernel::MetaKernel<R>>,
    pub(super) nonlocal: Option<&'k nonlocal::Reference>,
}

/// The lanes of one operator, built when an application first needs them and kept for the next:
/// a lane holds a Poisson solver whose kernel is built and transformed once, so building lanes
/// anew for every application would cost more than the Hartree solves they serve. They are given
/// back when the search ends (`Lanes::release`, called by `blocks::resolve` on both of its routes)
/// or, for an operator that is only applied (the gradient's Z-vector Hessian, dropped right after
/// its solve), when the operator is dropped with them.
pub(super) struct Lanes<R: MolecularReal = f64> {
    pool: Mutex<Vec<GridLane<R>>>,
    work: Arc<Work>,
}

impl<R: MolecularReal> Default for Lanes<R> {
    fn default() -> Self {
        Self {
            pool: Mutex::default(),
            work: Arc::default(),
        }
    }
}

impl<R: MolecularReal> Lanes<R> {
    /// The whole-grid work done so far.
    pub(super) fn work(&self) -> GridWork {
        self.work.get()
    }

    /// `kernel` of each of `count` tasks on the context's threads, one lane per thread
    /// (`poisson`: whether the operator has a Hartree kernel on the grid).
    pub(super) fn columns<T: Send>(
        &self,
        integrals: &MolecularIntegrals<R>,
        poisson: bool,
        kernels: &Kernels<R>,
        count: usize,
        kernel: impl Fn(&mut GridLane<R>, usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let ctx = &integrals.context;
        let wanted = ctx.lanes(Level::Threads, count);
        let mut states = {
            let mut pool = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
            let keep = pool.len().saturating_sub(wanted);
            pool.split_off(keep)
        };
        while states.len() < wanted {
            states.push(GridLane::new(integrals, poisson, kernels, &self.work)?);
        }
        let out = ctx.map_tasks(Level::Threads, &mut states, count, kernel);
        self.pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .extend(states);
        out
    }

    /// Gives the lanes' memory back: the next application builds them again.
    pub(super) fn release(&self) {
        self.pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

impl<R: MolecularReal> GridLane<R> {
    /// `poisson`: whether the operator has a Hartree kernel on the grid.
    pub(super) fn new(
        integrals: &MolecularIntegrals<R>,
        poisson: bool,
        kernels: &Kernels<R>,
        work: &Arc<Work>,
    ) -> Result<Self> {
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        work.lanes.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            work: Arc::clone(work),
            poisson: if poisson {
                Some(Poisson::isolated(ctx, &integrals.grid)?)
            } else {
                None
            },
            xc: kernels.xc.map(|k| k.scratch(ctx)).transpose()?,
            densities: ctx.allocate(2 * n)?,
            potentials: ctx.allocate(2 * n)?,
            total: ctx.allocate(if poisson { n } else { 0 })?,
            hartree: ctx.allocate(if poisson { n } else { 0 })?,
            meta: match kernels.meta {
                Some(_) => Some([
                    ctx.allocate(6 * n)?,
                    ctx.allocate(2 * n)?,
                    ctx.allocate(2 * n)?,
                    ctx.allocate(6 * n)?,
                ]),
                None => None,
            },
        })
    }

    /// The potential changes of both spins (`potentials`; for a meta-GGA also the `v_tau` and
    /// flux changes in `meta[2..]`) from the changes in `densities` (and `meta[..2]`).
    pub(super) fn potential(
        &mut self,
        integrals: &MolecularIntegrals<R>,
        kernels: &Kernels<R>,
    ) -> Result<()> {
        let grid = &integrals.grid;
        let n = grid.index.points();
        self.work.passes.fetch_add(1, Ordering::Relaxed);
        if kernels.xc.is_some() || kernels.meta.is_some() {
            self.work.xc.fetch_add(1, Ordering::Relaxed);
        }
        if self.poisson.is_some() {
            self.work.poisson.fetch_add(1, Ordering::Relaxed);
        }
        let potential = self.potentials.as_mut_slice();
        if let Some(kernel) = kernels.meta {
            let [d_gradient, d_tau, tau_out, flux] = self
                .meta
                .as_mut()
                .ok_or_else(|| invalid("a meta-GGA lane has no work arrays"))?;
            kernel.apply(
                self.densities.as_slice(),
                d_gradient.as_slice(),
                d_tau.as_slice(),
                xc_kernel::MetaChange {
                    local: potential,
                    tau: tau_out.as_mut_slice(),
                    flux: flux.as_mut_slice(),
                },
            )?;
        } else {
            potential.fill(R::ZERO);
            if let Some(kernel) = kernels.xc {
                let scratch = self
                    .xc
                    .as_mut()
                    .ok_or_else(|| invalid("an XC lane has no scratch"))?;
                kernel.apply(grid, self.densities.as_slice(), potential, scratch)?;
            }
        }
        let d = self.densities.as_slice();
        if let Some(nonlocal) = kernels.nonlocal {
            let ctx = &integrals.context;
            let mut total = ctx.allocate::<f64>(n)?;
            for (k, t) in total.as_mut_slice().iter_mut().enumerate() {
                *t = (d[k] + d[n + k]).report();
            }
            let change = nonlocal.potential_change(
                ctx,
                grid,
                &mut mandacaru_models::grid_xc::Stencil(grid),
                total.as_slice(),
            )?;
            for s in 0..2 {
                for (p, c) in potential[s * n..(s + 1) * n]
                    .iter_mut()
                    .zip(change.as_slice())
                {
                    *p += R::constant(*c);
                }
            }
        }
        if let Some(poisson) = self.poisson.as_mut() {
            let total = self.total.as_mut_slice();
            for k in 0..n {
                total[k] = Complex::new(d[k] + d[n + k], R::ZERO);
            }
            poisson.solve_into(self.total.as_slice(), self.hartree.as_mut_slice())?;
            for s in 0..2 {
                for (p, h) in potential[s * n..(s + 1) * n]
                    .iter_mut()
                    .zip(self.hartree.as_slice())
                {
                    *p += h.re;
                }
            }
        }
        Ok(())
    }
}
