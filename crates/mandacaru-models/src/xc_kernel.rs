//! The adiabatic exchange-correlation kernel of LDA, PBE and the semilocal part of HSE06 on a
//! molecular grid, and r2SCAN's point kernel ([`MetaKernel`]).
//!
//! The kernel is the second derivative of the discretized energy
//! `E = dv sum_k f(n_up, n_dn, s_uu, s_ud, s_dd)` that
//! [`evaluate_fields_relativistic`](super::xc::evaluate_fields_relativistic) differentiates once:
//! the same point function ([`point_hessian`](super::xc::point_hessian) runs it forward over
//! forward), the same grid stencil for the density gradient (`s_st = grad n_s . grad n_t`) and
//! the same skew-adjoint divergence of the flux. So [`Kernel::apply`] is exactly the
//! derivative of that potential along a density perturbation: `dv_s = d(v_s) / d(n) . dn`.
//! The perturbation `dn` is the valence response; the smooth core in `densities` is frozen.
//!
//! Atomic units: densities in Bohr^-3, potentials in Hartree.
use super::grid_xc::{self, GridReal, Stencil};
use super::{invalid, Semilocal};
use mandacaru_math::{product, Buffer, Context, Result, SpatialGrid};

/// The packed upper triangle of a symmetric 5 x 5 matrix.
const PACKED: usize = 15;
fn packed(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 5 - a * (a + 1) / 2 + b
}

/// The point kernels of one ground-state density, formed and held in the real type `R`.
pub struct Kernel<R: GridReal = f64> {
    gradient: bool,
    points: usize,
    /// `[point][15]`: the second partials in `(n_up, n_dn, s_uu, s_ud, s_dd)`.
    second: Buffer<R>,
    /// `[point][3]`: `df/ds_uu`, `df/ds_ud`, `df/ds_dd` (gradient functionals only).
    first: Buffer<R>,
    /// `[spin][axis][point]`: the ground-state density gradients (gradient functionals only).
    slopes: Buffer<R>,
}

/// The work arrays of one [`Kernel::apply`]; one per lane.
pub struct Scratch<R: GridReal = f64> {
    slopes: Buffer<R>,
    flux: Buffer<R>,
    work: Buffer<R>,
}

impl<R: GridReal> Kernel<R> {
    /// The kernel of the semilocal functional `name` (`"lda"`, `"pbe"` or `"hse06"`, the
    /// semilocal part of the screened hybrid) at the two spin
    /// densities `densities` (`[spin][point]`, the smooth core included exactly as the
    /// potential sees it). `relativistic` is the relativistic exchange factor of the potential.
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        densities: &[R],
        kind: Semilocal,
        relativistic: bool,
    ) -> Result<Self> {
        if kind == Semilocal::R2scan {
            return Err(invalid("the XC kernel is defined for lda, pbe and hse06"));
        }
        let n = grid.index.points();
        if densities.len() != product(&[2, n])? || densities.iter().any(|v| !v.is_finite_value()) {
            return Err(invalid("the XC kernel needs two finite grid densities"));
        }
        let gradient = kind.gradient();
        let mut second = ctx.allocate::<R>(product(&[n, PACKED])?)?;
        let mut first = ctx.allocate::<R>(if gradient { product(&[n, 3])? } else { 0 })?;
        let mut slopes = ctx.allocate::<R>(if gradient { product(&[6, n])? } else { 0 })?;
        if gradient {
            grid_xc::field_gradients(&mut Stencil(grid), densities, 2, n, slopes.as_mut_slice())?;
        }
        for k in 0..n {
            // The potential gives a point below the weight threshold no gradient
            // contraction, so its kernel has no gradient part there either.
            let weighted = densities[k] + densities[n + k] > R::WEIGHT_CUTOFF;
            let sigma = if gradient && weighted {
                grid_xc::contractions(slopes.as_slice(), n, k)
            } else {
                [R::ZERO; 3]
            };
            let (_, partials, hessian) = R::point_hessian(
                kind,
                [densities[k], densities[n + k], sigma[0], sigma[1], sigma[2]],
                relativistic,
            )?;
            let row = &mut second.as_mut_slice()[k * PACKED..(k + 1) * PACKED];
            for i in 0..5 {
                for j in i..5 {
                    let keep = (i < 2 && j < 2) || (gradient && weighted);
                    row[packed(i, j)] = if keep { hessian[i][j] } else { R::ZERO };
                }
            }
            if gradient && weighted {
                first.as_mut_slice()[k * 3..k * 3 + 3].copy_from_slice(&partials[2..5]);
            }
        }
        Ok(Self {
            gradient,
            points: n,
            second,
            first,
            slopes,
        })
    }
    pub fn points(&self) -> usize {
        self.points
    }
    /// Work arrays for [`Self::apply`].
    pub fn scratch(&self, ctx: &Context) -> Result<Scratch<R>> {
        let n = self.points;
        let size = if self.gradient { product(&[6, n])? } else { 0 };
        Ok(Scratch {
            slopes: ctx.allocate(size)?,
            flux: ctx.allocate(size)?,
            work: ctx.allocate(if self.gradient { n } else { 0 })?,
        })
    }
    /// `out[spin][point] = sum_t f_st dn_t` with the gradient terms: the first-order change of
    /// the potential of each spin under the density change `delta` (`[spin][point]`).
    pub fn apply(
        &self,
        grid: &SpatialGrid,
        delta: &[R],
        out: &mut [R],
        scratch: &mut Scratch<R>,
    ) -> Result<()> {
        let n = self.points;
        let two = R::constant(2.);
        if grid.index.points() != n || delta.len() != 2 * n || out.len() != 2 * n {
            return Err(invalid(
                "the XC kernel and its density change disagree in size",
            ));
        }
        if self.gradient {
            grid_xc::field_gradients(
                &mut Stencil(grid),
                delta,
                2,
                n,
                scratch.slopes.as_mut_slice(),
            )?;
        }
        let g = self.slopes.as_slice();
        let dg = scratch.slopes.as_slice();
        let flux = scratch.flux.as_mut_slice();
        for k in 0..n {
            let h = &self.second.as_slice()[k * PACKED..(k + 1) * PACKED];
            let mut dx = [delta[k], delta[n + k], R::ZERO, R::ZERO, R::ZERO];
            if self.gradient {
                for a in 0..3 {
                    let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                    let (du, dd) = (dg[a * n + k], dg[(3 + a) * n + k]);
                    dx[2] += two * u * du;
                    dx[3] += u * dd + d * du;
                    dx[4] += two * d * dd;
                }
            }
            let response: [R; 5] =
                std::array::from_fn(|i| (0..5).map(|j| h[packed(i, j)] * dx[j]).sum());
            out[k] = response[0];
            out[n + k] = response[1];
            if self.gradient {
                let f = &self.first.as_slice()[k * 3..k * 3 + 3];
                for a in 0..3 {
                    let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                    let (du, dd) = (dg[a * n + k], dg[(3 + a) * n + k]);
                    flux[a * n + k] =
                        two * response[2] * u + two * f[0] * du + response[3] * d + f[1] * dd;
                    flux[(3 + a) * n + k] =
                        two * response[4] * d + two * f[2] * dd + response[3] * u + f[1] * du;
                }
            }
        }
        if self.gradient {
            let work = scratch.work.as_mut_slice();
            grid_xc::subtract_divergence(&mut Stencil(grid), flux, 2, n, out, work)?;
        }
        Ok(())
    }
}

/// The sum of two series to second order, `c0 + c1 t + c2 t^2`.
fn series_add<R: GridReal>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}
/// The product of two series to second order.
fn series_mul<R: GridReal>(a: [R; 3], b: [R; 3]) -> [R; 3] {
    [
        a[0] * b[0],
        a[0] * b[1] + a[1] * b[0],
        a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
    ]
}

/// Half the second change of the LDA, PBE or HSE06 semilocal potential of each spin along a density change:
/// `out[spin][point]` is the `t^2` coefficient of `v_s(n + t delta)`, the third derivative of
/// the energy contracted twice with `delta` over two (`d^2 v / dt^2 = 2 out`). It is the
/// derivative of [`Kernel::apply`] along `delta` (`densities` as in [`Kernel::new`], the smooth
/// core included), with the same stencil, threshold and divergence: the third-order term of the
/// excited-state gradient.
pub fn second_change<R: GridReal>(
    ctx: &Context,
    grid: &SpatialGrid,
    densities: &[R],
    kind: Semilocal,
    relativistic: bool,
    delta: &[R],
) -> Result<Buffer<R>> {
    if kind == Semilocal::R2scan {
        return Err(invalid(
            "the third-order XC kernel is defined for lda, pbe and hse06",
        ));
    }
    let gradient = kind.gradient();
    let n = grid.index.points();
    if densities.len() != product(&[2, n])?
        || delta.len() != 2 * n
        || densities.iter().chain(delta).any(|v| !v.is_finite_value())
    {
        return Err(invalid(
            "the third-order XC kernel needs two finite densities and changes",
        ));
    }
    let size = if gradient { product(&[6, n])? } else { 0 };
    let (mut g, mut dg, mut flux) = (
        ctx.allocate::<R>(size)?,
        ctx.allocate::<R>(size)?,
        ctx.allocate::<R>(size)?,
    );
    if gradient {
        grid_xc::field_gradients(&mut Stencil(grid), densities, 2, n, g.as_mut_slice())?;
        grid_xc::field_gradients(&mut Stencil(grid), delta, 2, n, dg.as_mut_slice())?;
    }
    let mut out = ctx.allocate::<R>(2 * n)?;
    let (g, dg) = (g.as_slice(), dg.as_slice());
    let two_of = R::constant(2.);
    for k in 0..n {
        let weighted = densities[k] + densities[n + k] > R::WEIGHT_CUTOFF;
        let mut sigma = [[R::ZERO; 3]; 3];
        if gradient && weighted {
            for a in 0..3 {
                let u = [g[a * n + k], dg[a * n + k], R::ZERO];
                let d = [g[(3 + a) * n + k], dg[(3 + a) * n + k], R::ZERO];
                sigma[0] = series_add(sigma[0], series_mul(u, u));
                sigma[1] = series_add(sigma[1], series_mul(u, d));
                sigma[2] = series_add(sigma[2], series_mul(d, d));
            }
        }
        let (_, p) = R::point_curve(
            kind,
            [
                [densities[k], delta[k], R::ZERO],
                [densities[n + k], delta[n + k], R::ZERO],
                sigma[0],
                sigma[1],
                sigma[2],
            ],
            relativistic,
        )?;
        out.as_mut_slice()[k] = p[0][2];
        out.as_mut_slice()[n + k] = p[1][2];
        if gradient && weighted {
            // flux_up = 2 f_uu grad n_up + f_ud grad n_dn (and its mirror), each factor along the
            // curve; the t^2 coefficient of the product.
            let two = |f: [R; 3], x: R, dx: R| f[2] * x + f[1] * dx;
            let flux = flux.as_mut_slice();
            for a in 0..3 {
                let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                let (du, dd) = (dg[a * n + k], dg[(3 + a) * n + k]);
                flux[a * n + k] = two_of * two(p[2], u, du) + two(p[3], d, dd);
                flux[(3 + a) * n + k] = two_of * two(p[4], d, dd) + two(p[3], u, du);
            }
        }
    }
    if gradient {
        let mut work = ctx.allocate::<R>(n)?;
        grid_xc::subtract_divergence(
            &mut Stencil(grid),
            flux.as_slice(),
            2,
            n,
            out.as_mut_slice(),
            work.as_mut_slice(),
        )?;
    }
    Ok(out)
}

/// The packed upper triangle of a symmetric 7 x 7 matrix.
const PACKED_META: usize = 28;
fn packed_meta(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 7 - a * (a + 1) / 2 + b
}

/// The point kernels of r2SCAN at one ground state, in the form the molecular meta-GGA potential
/// takes (`evaluate_fields_relativistic` with the orbitals' own density gradient): the density
/// gradient and the kinetic densities are inputs built from the orbitals, and the potential of the
/// gradient is the flux `df / d(grad n_s)`, contracted by the caller with the orbital products.
/// [`MetaKernel::apply`] is the exact derivative of `(dE/dn, dE/dtau, flux)` along a change of the
/// three inputs.
pub struct MetaKernel<R: GridReal = f64> {
    points: usize,
    /// `[point][28]`: second partials in `(n_up, n_dn, s_uu, s_ud, s_dd, tau_up, tau_dn)`.
    second: Buffer<R>,
    /// `[point][3]`: `df/ds_uu`, `df/ds_ud`, `df/ds_dd`.
    first: Buffer<R>,
    /// `[spin][axis][point]`: the ground-state density gradients the potential saw.
    gradients: Buffer<R>,
}

/// What [`MetaKernel::apply`] returns per spin: the changes of `dE/dn` (`local`), of `dE/dtau`
/// (`tau`) and of the flux (`flux`, `[spin][axis][point]`).
pub struct MetaChange<'a, R = f64> {
    pub local: &'a mut [R],
    pub tau: &'a mut [R],
    pub flux: &'a mut [R],
}

impl<R: GridReal> MetaKernel<R> {
    /// The r2SCAN kernel at the spin densities `densities` (`[spin][point]`), kinetic densities
    /// `kinetic` (`[spin][point]`) and density gradients `gradients` (`[spin][axis][point]`), each
    /// exactly as the potential sees them (the smooth core included).
    pub fn new(ctx: &Context, densities: &[R], kinetic: &[R], gradients: &[R]) -> Result<Self> {
        Self::new_relativistic(ctx, densities, kinetic, gradients, false)
    }

    pub fn new_relativistic(
        ctx: &Context,
        densities: &[R],
        kinetic: &[R],
        gradients: &[R],
        relativistic: bool,
    ) -> Result<Self> {
        let n = densities.len() / 2;
        if densities.len() != 2 * n
            || kinetic.len() != 2 * n
            || gradients.len() != product(&[6, n])?
            || densities
                .iter()
                .chain(kinetic)
                .chain(gradients)
                .any(|v| !v.is_finite_value())
        {
            return Err(invalid(
                "the meta-GGA kernel needs finite densities, kinetic densities and gradients",
            ));
        }
        let mut second = ctx.allocate::<R>(product(&[n, PACKED_META])?)?;
        let mut first = ctx.allocate::<R>(product(&[n, 3])?)?;
        for k in 0..n {
            // The potential gives a point below the weight threshold nothing at all.
            if densities[k] + densities[n + k] <= R::constant(1e-10) {
                continue;
            }
            let mut sigma = [R::ZERO; 3];
            for a in 0..3 {
                let u = gradients[a * n + k];
                let d = gradients[(3 + a) * n + k];
                sigma[0] += u * u;
                sigma[1] += u * d;
                sigma[2] += d * d;
            }
            let (_, partials, hessian) = R::point_hessian_meta(
                [
                    densities[k],
                    densities[n + k],
                    sigma[0],
                    sigma[1],
                    sigma[2],
                    kinetic[k],
                    kinetic[n + k],
                ],
                relativistic,
            )?;
            let row = &mut second.as_mut_slice()[k * PACKED_META..(k + 1) * PACKED_META];
            for i in 0..7 {
                for j in i..7 {
                    row[packed_meta(i, j)] = hessian[i][j];
                }
            }
            first.as_mut_slice()[k * 3..k * 3 + 3].copy_from_slice(&partials[2..5]);
        }
        Ok(Self {
            points: n,
            second,
            first,
            gradients: ctx.copy_slice(gradients)?,
        })
    }
    pub fn points(&self) -> usize {
        self.points
    }
    /// The first-order changes of the potential's three parts along the changes `density`
    /// (`[spin][point]`), `gradient` (`[spin][axis][point]`) and `tau` (`[spin][point]`).
    pub fn apply(
        &self,
        density: &[R],
        gradient: &[R],
        tau: &[R],
        out: MetaChange<'_, R>,
    ) -> Result<()> {
        let n = self.points;
        let two = R::constant(2.);
        if density.len() != 2 * n
            || tau.len() != 2 * n
            || gradient.len() != 6 * n
            || out.local.len() != 2 * n
            || out.tau.len() != 2 * n
            || out.flux.len() != 6 * n
        {
            return Err(invalid(
                "the meta-GGA kernel and its changes disagree in size",
            ));
        }
        let g = self.gradients.as_slice();
        for k in 0..n {
            let h = &self.second.as_slice()[k * PACKED_META..(k + 1) * PACKED_META];
            let mut dx = [
                density[k],
                density[n + k],
                R::ZERO,
                R::ZERO,
                R::ZERO,
                tau[k],
                tau[n + k],
            ];
            for a in 0..3 {
                let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                let (du, dd) = (gradient[a * n + k], gradient[(3 + a) * n + k]);
                dx[2] += two * u * du;
                dx[3] += u * dd + d * du;
                dx[4] += two * d * dd;
            }
            let response: [R; 7] =
                std::array::from_fn(|i| (0..7).map(|j| h[packed_meta(i, j)] * dx[j]).sum());
            out.local[k] = response[0];
            out.local[n + k] = response[1];
            out.tau[k] = response[5];
            out.tau[n + k] = response[6];
            let f = &self.first.as_slice()[k * 3..k * 3 + 3];
            for a in 0..3 {
                let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                let (du, dd) = (gradient[a * n + k], gradient[(3 + a) * n + k]);
                out.flux[a * n + k] =
                    two * response[2] * u + two * f[0] * du + response[3] * d + f[1] * dd;
                out.flux[(3 + a) * n + k] =
                    two * response[4] * d + two * f[2] * dd + response[3] * u + f[1] * du;
            }
        }
        Ok(())
    }
}

/// Half the second change of r2SCAN's three potential parts along a curve of its inputs: the
/// `t^2` coefficients of `dE/dn`, `dE/dtau` and the flux (`[local 2n | tau 2n | flux 6n]`,
/// spin-major, the flux `[spin][axis][point]`) at the densities `n + t dn`, the density gradients
/// `g + t dg` and the kinetic densities `tau + t dtau + t^2 tau2` (`tau2` the curvature of a
/// gauge-invariant kinetic density along an imaginary density change, or zero). The ground fields
/// are those of [`MetaKernel::new`]; the curve's `t` coefficients reproduce [`MetaKernel::apply`],
/// so this is the third-order term of the excited-state gradient.
pub fn second_change_meta<R: GridReal>(
    ctx: &Context,
    (densities, kinetic, gradients): (&[R], &[R], &[R]),
    (density, gradient, tau, tau2): (&[R], &[R], &[R], &[R]),
) -> Result<Buffer<R>> {
    second_change_meta_relativistic(
        ctx,
        (densities, kinetic, gradients),
        (density, gradient, tau, tau2),
        false,
    )
}

pub fn second_change_meta_relativistic<R: GridReal>(
    ctx: &Context,
    (densities, kinetic, gradients): (&[R], &[R], &[R]),
    (density, gradient, tau, tau2): (&[R], &[R], &[R], &[R]),
    relativistic: bool,
) -> Result<Buffer<R>> {
    let n = densities.len() / 2;
    if densities.len() != 2 * n
        || [kinetic, density, tau, tau2]
            .iter()
            .any(|v| v.len() != 2 * n)
        || [gradients, gradient].iter().any(|v| v.len() != 6 * n)
        || [densities, kinetic, gradients, density, gradient, tau, tau2]
            .iter()
            .any(|v| v.iter().any(|x| !x.is_finite_value()))
    {
        return Err(invalid(
            "the third-order meta-GGA kernel needs finite fields and changes of one grid",
        ));
    }
    let mut buffer = ctx.allocate::<R>(product(&[10, n])?)?;
    let (local, rest) = buffer.as_mut_slice().split_at_mut(2 * n);
    let (kinetic_out, flux) = rest.split_at_mut(2 * n);
    let two_of = R::constant(2.);
    for k in 0..n {
        // The potential gives a point below the weight threshold nothing at all.
        if densities[k] + densities[n + k] <= R::WEIGHT_CUTOFF {
            continue;
        }
        let mut sigma = [[R::ZERO; 3]; 3];
        for a in 0..3 {
            let u = [gradients[a * n + k], gradient[a * n + k], R::ZERO];
            let d = [
                gradients[(3 + a) * n + k],
                gradient[(3 + a) * n + k],
                R::ZERO,
            ];
            sigma[0] = series_add(sigma[0], series_mul(u, u));
            sigma[1] = series_add(sigma[1], series_mul(u, d));
            sigma[2] = series_add(sigma[2], series_mul(d, d));
        }
        let line =
            |base: &[R], change: &[R], s: usize| [base[s * n + k], change[s * n + k], R::ZERO];
        let p = R::point_curve_meta(
            [
                line(densities, density, 0),
                line(densities, density, 1),
                sigma[0],
                sigma[1],
                sigma[2],
                [kinetic[k], tau[k], tau2[k]],
                [kinetic[n + k], tau[n + k], tau2[n + k]],
            ],
            relativistic,
        )?;
        local[k] = p[0][2];
        local[n + k] = p[1][2];
        kinetic_out[k] = p[5][2];
        kinetic_out[n + k] = p[6][2];
        // flux_up = 2 f_uu g_up + f_ud g_dn (and its mirror), each factor along the curve; the
        // t^2 coefficient of the product.
        let two = |f: [R; 3], x: R, dx: R| f[2] * x + f[1] * dx;
        for a in 0..3 {
            let (u, d) = (gradients[a * n + k], gradients[(3 + a) * n + k]);
            let (du, dd) = (gradient[a * n + k], gradient[(3 + a) * n + k]);
            flux[a * n + k] = two_of * two(p[2], u, du) + two(p[3], d, dd);
            flux[(3 + a) * n + k] = two_of * two(p[4], d, dd) + two(p[3], u, du);
        }
    }
    Ok(buffer)
}

/// The adiabatic noncollinear kernel of a spinor reference on a molecular grid: the derivative of
/// the four Pauli-channel potentials `(v_0, v_x, v_y, v_z)` of the reference
/// ([`noncollinear_xc::evaluate`](super::noncollinear_xc::evaluate)) along a change of the four
/// channel densities `(dn, dm)`, and its second change.
///
/// LDA, PBE and the semilocal part of HSE06 take the (b2) reduction layer
/// ([`super::noncollinear_gga`]), the same function of the sixteen Pauli quantities for every
/// reference, magnetized or not: the kernel is the exact derivative of that potential, the second
/// change the exact derivative of the kernel, at a Kramers-unpolarized reference (`m = 0`) as at any
/// other (the energy is analytic in `m` there). The hybrid's exact exchange and the spheres'
/// polarization are not part of it.
pub struct NoncollinearKernel<T: GridReal = f64> {
    kernel: super::noncollinear_xc::Kernel<T>,
    points: usize,
    unpolarized: bool,
}

/// The largest `|m|`, relative to the largest charge, of a reference the noncollinear kernel
/// takes as unpolarized: a closed-shell spinor SCF leaves a magnetization of roundoff size.
pub const UNPOLARIZED: f64 = 1e-10;

/// [`UNPOLARIZED`] at float32: a Kramers-unpolarized float32 spinor SCF leaves its
/// magnetization at the float32 rounding of the spin blocks of its density, not at float64's.
pub const UNPOLARIZED_FLOAT32: f64 = 1e-5;

/// The bound of an unpolarized reference in the real type `T` ([`UNPOLARIZED`] at float64,
/// [`UNPOLARIZED_FLOAT32`] at float32).
pub fn unpolarized_bound<T: mandacaru_math::Real>() -> T {
    T::constant(if T::TOLERANCE_UNIT > T::ZERO {
        UNPOLARIZED_FLOAT32
    } else {
        UNPOLARIZED
    })
}

impl<T: GridReal> NoncollinearKernel<T> {
    /// The kernel of the semilocal functional `name` at the Pauli-channel densities `fields`
    /// (`[n | m_x | m_y | m_z]`, the smooth core in the charge as the potential sees it).
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        fields: &[T],
        name: &str,
        relativistic: bool,
    ) -> Result<Self> {
        let n = grid.index.points();
        if fields.len() != product(&[4, n])? {
            return Err(invalid(
                "the noncollinear kernel needs four Pauli-channel densities",
            ));
        }
        let largest = fields[..n]
            .iter()
            .fold(T::ZERO, |a, v| nalgebra::RealField::max(a, v.mag()));
        let norm = (0..n)
            .map(|k| {
                nalgebra::ComplexField::sqrt((1..4).map(|a| fields[a * n + k].powi(2)).sum::<T>())
            })
            .fold(T::ZERO, nalgebra::RealField::max);
        let unpolarized = norm <= unpolarized_bound::<T>() * largest;
        Ok(Self {
            kernel: super::noncollinear_xc::Kernel::new(ctx, grid, fields, name, relativistic)?,
            points: n,
            unpolarized,
        })
    }
    pub fn points(&self) -> usize {
        self.points
    }
    /// Whether the reference is Kramers-unpolarized (its magnetization is roundoff).
    pub fn unpolarized(&self) -> bool {
        self.unpolarized
    }
    /// Half the second change of the Pauli-channel potentials along `delta` (`4 x points`): the
    /// `t^2` coefficient of `(v_0, v_x, v_y, v_z)` along the change, the third-order term of the
    /// excited-state gradient (`d^2 v / dt^2 = 2 out`). It is the derivative of [`Self::apply`]
    /// along the charge of the reference.
    pub fn second_change(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        delta: &[T],
    ) -> Result<Buffer<T>> {
        self.kernel.second_change(ctx, grid, delta)
    }
    /// Work arrays for [`Self::apply`]: none (the reduction layer works per point), kept so that
    /// the callers' signature is that of the collinear [`Kernel`].
    pub fn scratch(&self, ctx: &Context) -> Result<Scratch<T>> {
        Ok(Scratch {
            slopes: ctx.allocate(0)?,
            flux: ctx.allocate(0)?,
            work: ctx.allocate(0)?,
        })
    }
    /// `out = d(v_0, v_x, v_y, v_z)` (`4 x points`) along the change `delta` of the four
    /// Pauli-channel densities.
    pub fn apply(
        &self,
        ctx: &Context,
        grid: &SpatialGrid,
        delta: &[T],
        out: &mut [T],
        _scratch: &mut Scratch<T>,
    ) -> Result<()> {
        self.kernel.apply(ctx, grid, delta, out)
    }
}
