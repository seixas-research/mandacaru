//! The grid pipeline every collinear response operator shares (REFACTOR P5 item 3): from the
//! density changes of both spins (`densities`, and for a meta-GGA the gradient and kinetic-density
//! changes) to the potential changes of both spins: the XC kernel, the rVV10 kernel of the total
//! change, the Hartree potential of the total change. A closed shell is the unrestricted case on
//! `(d, +-d)`: its singlet's total `d + d` is its old `2 d` exactly, its triplet takes no Hartree
//! or rVV10 term, so the potentials are the same bit for bit.
use super::invalid;
use crate::MolecularIntegrals;
use mandacaru_math::{fft::Poisson, Buffer, Level, Result, C64};
use mandacaru_models::{nonlocal, xc_kernel, xc_kernel::Kernel};

/// The adiabatic semilocal XC kernel of a collinear ground state with valence densities `valence`
/// (`[spin][point]`): on the densities with the smooth core added half to each spin, the
/// relativistic exchange where the dataset and the functional both take it.
pub(super) fn semilocal_kernel(
    integrals: &MolecularIntegrals,
    name: &str,
    valence: &[f64],
) -> Result<Kernel> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let semilocal = mandacaru_models::functional(name)?.semilocal;
    let paw = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref());
    let mut rho = ctx.copy_slice(valence)?;
    if let Some(paw) = paw {
        for s in 0..2 {
            for k in 0..n {
                rho.as_mut_slice()[s * n + k] += 0.5 * paw.core.as_slice()[k];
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
/// the ground state's options (`b`, the default `C`).
pub(super) fn nonlocal_reference(
    integrals: &MolecularIntegrals,
    valence: &[f64],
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
        Some(c) => valence[s * n + k] + 0.5 * c[k],
        None => valence[s * n + k],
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
pub(super) struct GridLane {
    poisson: Option<Poisson>,
    xc: Option<xc_kernel::Scratch>,
    /// The density changes of both spins (`2 n`).
    pub(super) densities: Buffer<f64>,
    /// The potential changes of both spins (`2 n`).
    pub(super) potentials: Buffer<f64>,
    total: Buffer<C64>,
    hartree: Buffer<C64>,
    /// Meta-GGA work arrays: the changes of the gradient (`6 n`) and kinetic density (`2 n`) of
    /// both spins, and the kernel's changes of `v_tau` (`2 n`) and the flux (`6 n`).
    pub(super) meta: Option<[Buffer<f64>; 4]>,
}

/// The kernel terms of an operator.
pub(super) struct Kernels<'k> {
    pub(super) xc: Option<&'k Kernel>,
    pub(super) meta: Option<&'k xc_kernel::MetaKernel>,
    pub(super) nonlocal: Option<&'k nonlocal::Reference>,
}

impl GridLane {
    /// `kernel` of each of `count` trial columns on the context's threads, one lane per thread
    /// (`poisson`: whether the operator has a Hartree kernel on the grid).
    pub(super) fn columns<T: Send>(
        integrals: &MolecularIntegrals,
        poisson: bool,
        kernels: &Kernels,
        count: usize,
        kernel: impl Fn(&mut GridLane, usize) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let ctx = &integrals.context;
        let lanes = ctx.lanes(Level::Threads, count);
        let mut states = (0..lanes)
            .map(|_| Self::new(integrals, poisson, kernels))
            .collect::<Result<Vec<_>>>()?;
        ctx.map_tasks(Level::Threads, &mut states, count, kernel)
    }

    /// `poisson`: whether the operator has a Hartree kernel on the grid.
    pub(super) fn new(
        integrals: &MolecularIntegrals,
        poisson: bool,
        kernels: &Kernels,
    ) -> Result<Self> {
        let ctx = &integrals.context;
        let n = integrals.grid.index.points();
        Ok(Self {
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
        integrals: &MolecularIntegrals,
        kernels: &Kernels,
    ) -> Result<()> {
        let grid = &integrals.grid;
        let n = grid.index.points();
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
            potential.fill(0.);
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
                *t = d[k] + d[n + k];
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
                    *p += c;
                }
            }
        }
        if let Some(poisson) = self.poisson.as_mut() {
            let total = self.total.as_mut_slice();
            for k in 0..n {
                total[k] = C64::new(d[k] + d[n + k], 0.);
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
