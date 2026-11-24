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
use super::{invalid, xc};
use crate::{math::SpatialGrid, product, Buffer, Context, Result};

/// The packed upper triangle of a symmetric 5 x 5 matrix.
const PACKED: usize = 15;
fn packed(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 5 - a * (a + 1) / 2 + b
}

/// The point kernels of one ground-state density.
pub struct Kernel {
    gradient: bool,
    points: usize,
    /// `[point][15]`: the second partials in `(n_up, n_dn, s_uu, s_ud, s_dd)`.
    second: Buffer<f64>,
    /// `[point][3]`: `df/ds_uu`, `df/ds_ud`, `df/ds_dd` (gradient functionals only).
    first: Buffer<f64>,
    /// `[spin][axis][point]`: the ground-state density gradients (gradient functionals only).
    slopes: Buffer<f64>,
}

/// The work arrays of one [`Kernel::apply`]; one per lane.
pub struct Scratch {
    slopes: Buffer<f64>,
    flux: Buffer<f64>,
    work: Buffer<f64>,
}

impl Kernel {
    /// The kernel of the semilocal functional `name` (`"lda"`, `"pbe"` or `"hse06"`, the
    /// semilocal part of the screened hybrid) at the two spin
    /// densities `densities` (`[spin][point]`, the smooth core included exactly as the
    /// potential sees it). `relativistic` is the relativistic exchange factor of the potential.
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        densities: &[f64],
        name: &str,
        relativistic: bool,
    ) -> Result<Self> {
        let name = match name {
            "lda" => "lda",
            "pbe" => "pbe",
            "hse06" => "hse06",
            _ => return Err(invalid("the XC kernel is defined for lda, pbe and hse06")),
        };
        let n = grid.index.points();
        if densities.len() != product(&[2, n])? || densities.iter().any(|v| !v.is_finite()) {
            return Err(invalid("the XC kernel needs two finite grid densities"));
        }
        let gradient = name != "lda";
        let mut second = ctx.allocate::<f64>(product(&[n, PACKED])?)?;
        let mut first = ctx.allocate::<f64>(if gradient { product(&[n, 3])? } else { 0 })?;
        let mut slopes = ctx.allocate::<f64>(if gradient { product(&[6, n])? } else { 0 })?;
        if gradient {
            for s in 0..2 {
                for a in 0..3 {
                    xc::derivative(
                        grid,
                        &densities[s * n..(s + 1) * n],
                        a,
                        &mut slopes.as_mut_slice()[(s * 3 + a) * n..(s * 3 + a + 1) * n],
                    )?;
                }
            }
        }
        for k in 0..n {
            // The potential gives a point below the weight threshold no gradient
            // contraction, so its kernel has no gradient part there either.
            let weighted = densities[k] + densities[n + k] > 1e-10;
            let mut sigma = [0.; 3];
            if gradient && weighted {
                let g = slopes.as_slice();
                for a in 0..3 {
                    let u = g[a * n + k];
                    let d = g[(3 + a) * n + k];
                    sigma[0] += u * u;
                    sigma[1] += u * d;
                    sigma[2] += d * d;
                }
            }
            let (_, partials, hessian) = xc::point_hessian(
                name,
                [densities[k], densities[n + k], sigma[0], sigma[1], sigma[2]],
                relativistic,
            )?;
            let row = &mut second.as_mut_slice()[k * PACKED..(k + 1) * PACKED];
            for i in 0..5 {
                for j in i..5 {
                    let keep = (i < 2 && j < 2) || (gradient && weighted);
                    row[packed(i, j)] = if keep { hessian[i][j] } else { 0. };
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
    pub fn scratch(&self, ctx: &Context) -> Result<Scratch> {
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
        delta: &[f64],
        out: &mut [f64],
        scratch: &mut Scratch,
    ) -> Result<()> {
        let n = self.points;
        if grid.index.points() != n || delta.len() != 2 * n || out.len() != 2 * n {
            return Err(invalid(
                "the XC kernel and its density change disagree in size",
            ));
        }
        if self.gradient {
            for s in 0..2 {
                for a in 0..3 {
                    xc::derivative(
                        grid,
                        &delta[s * n..(s + 1) * n],
                        a,
                        &mut scratch.slopes.as_mut_slice()[(s * 3 + a) * n..(s * 3 + a + 1) * n],
                    )?;
                }
            }
        }
        let g = self.slopes.as_slice();
        let dg = scratch.slopes.as_slice();
        let flux = scratch.flux.as_mut_slice();
        for k in 0..n {
            let h = &self.second.as_slice()[k * PACKED..(k + 1) * PACKED];
            let mut dx = [delta[k], delta[n + k], 0., 0., 0.];
            if self.gradient {
                for a in 0..3 {
                    let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                    let (du, dd) = (dg[a * n + k], dg[(3 + a) * n + k]);
                    dx[2] += 2. * u * du;
                    dx[3] += u * dd + d * du;
                    dx[4] += 2. * d * dd;
                }
            }
            let response: [f64; 5] =
                std::array::from_fn(|i| (0..5).map(|j| h[packed(i, j)] * dx[j]).sum());
            out[k] = response[0];
            out[n + k] = response[1];
            if self.gradient {
                let f = &self.first.as_slice()[k * 3..k * 3 + 3];
                for a in 0..3 {
                    let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                    let (du, dd) = (dg[a * n + k], dg[(3 + a) * n + k]);
                    flux[a * n + k] =
                        2. * response[2] * u + 2. * f[0] * du + response[3] * d + f[1] * dd;
                    flux[(3 + a) * n + k] =
                        2. * response[4] * d + 2. * f[2] * dd + response[3] * u + f[1] * du;
                }
            }
        }
        if self.gradient {
            let work = scratch.work.as_mut_slice();
            for s in 0..2 {
                for a in 0..3 {
                    xc::derivative(grid, &flux[(s * 3 + a) * n..(s * 3 + a + 1) * n], a, work)?;
                    for k in 0..n {
                        out[s * n + k] -= work[k];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Half the second change of the LDA, PBE or HSE06 semilocal potential of each spin along a density change:
/// `out[spin][point]` is the `t^2` coefficient of `v_s(n + t delta)`, the third derivative of
/// the energy contracted twice with `delta` over two (`d^2 v / dt^2 = 2 out`). It is the
/// derivative of [`Kernel::apply`] along `delta` (`densities` as in [`Kernel::new`], the smooth
/// core included), with the same stencil, threshold and divergence: the third-order term of the
/// excited-state gradient (`dev_plan/TDDFT_PLAN.md`, T7).
pub fn second_change(
    ctx: &Context,
    grid: &SpatialGrid,
    densities: &[f64],
    name: &str,
    relativistic: bool,
    delta: &[f64],
) -> Result<Buffer<f64>> {
    use xc::Taylor2;
    let gradient = match name {
        "lda" => false,
        "pbe" | "hse06" => true,
        _ => {
            return Err(invalid(
                "the third-order XC kernel is defined for lda, pbe and hse06",
            ))
        }
    };
    let n = grid.index.points();
    if densities.len() != product(&[2, n])?
        || delta.len() != 2 * n
        || densities.iter().chain(delta).any(|v| !v.is_finite())
    {
        return Err(invalid(
            "the third-order XC kernel needs two finite densities and changes",
        ));
    }
    let size = if gradient { product(&[6, n])? } else { 0 };
    let (mut g, mut dg, mut flux) = (
        ctx.allocate::<f64>(size)?,
        ctx.allocate::<f64>(size)?,
        ctx.allocate::<f64>(size)?,
    );
    if gradient {
        for s in 0..2 {
            for a in 0..3 {
                let at = (s * 3 + a) * n..(s * 3 + a + 1) * n;
                xc::derivative(
                    grid,
                    &densities[s * n..(s + 1) * n],
                    a,
                    &mut g.as_mut_slice()[at.clone()],
                )?;
                xc::derivative(
                    grid,
                    &delta[s * n..(s + 1) * n],
                    a,
                    &mut dg.as_mut_slice()[at],
                )?;
            }
        }
    }
    let mut out = ctx.allocate::<f64>(2 * n)?;
    let (g, dg) = (g.as_slice(), dg.as_slice());
    for k in 0..n {
        let weighted = densities[k] + densities[n + k] > 1e-10;
        let mut sigma = [Taylor2::new([0.; 3]); 3];
        if gradient && weighted {
            for a in 0..3 {
                let u = Taylor2::new([g[a * n + k], dg[a * n + k], 0.]);
                let d = Taylor2::new([g[(3 + a) * n + k], dg[(3 + a) * n + k], 0.]);
                sigma[0] = sigma[0] + u * u;
                sigma[1] = sigma[1] + u * d;
                sigma[2] = sigma[2] + d * d;
            }
        }
        let p = xc::curve_partials(
            name,
            [
                Taylor2::new([densities[k], delta[k], 0.]),
                Taylor2::new([densities[n + k], delta[n + k], 0.]),
                sigma[0],
                sigma[1],
                sigma[2],
            ],
            relativistic,
        )?;
        out.as_mut_slice()[k] = p[0].c[2];
        out.as_mut_slice()[n + k] = p[1].c[2];
        if gradient && weighted {
            // flux_up = 2 f_uu grad n_up + f_ud grad n_dn (and its mirror), each factor along the
            // curve; the t^2 coefficient of the product.
            let two = |f: Taylor2, x: f64, dx: f64| f.c[2] * x + f.c[1] * dx;
            let flux = flux.as_mut_slice();
            for a in 0..3 {
                let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                let (du, dd) = (dg[a * n + k], dg[(3 + a) * n + k]);
                flux[a * n + k] = 2. * two(p[2], u, du) + two(p[3], d, dd);
                flux[(3 + a) * n + k] = 2. * two(p[4], d, dd) + two(p[3], u, du);
            }
        }
    }
    if gradient {
        let mut work = ctx.allocate::<f64>(n)?;
        for s in 0..2 {
            for a in 0..3 {
                xc::derivative(
                    grid,
                    &flux.as_slice()[(s * 3 + a) * n..(s * 3 + a + 1) * n],
                    a,
                    work.as_mut_slice(),
                )?;
                for k in 0..n {
                    out.as_mut_slice()[s * n + k] -= work.as_slice()[k];
                }
            }
        }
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
pub struct MetaKernel {
    points: usize,
    /// `[point][28]`: second partials in `(n_up, n_dn, s_uu, s_ud, s_dd, tau_up, tau_dn)`.
    second: Buffer<f64>,
    /// `[point][3]`: `df/ds_uu`, `df/ds_ud`, `df/ds_dd`.
    first: Buffer<f64>,
    /// `[spin][axis][point]`: the ground-state density gradients the potential saw.
    gradients: Buffer<f64>,
}

/// What [`MetaKernel::apply`] returns per spin: the changes of `dE/dn` (`local`), of `dE/dtau`
/// (`tau`) and of the flux (`flux`, `[spin][axis][point]`).
pub struct MetaChange<'a> {
    pub local: &'a mut [f64],
    pub tau: &'a mut [f64],
    pub flux: &'a mut [f64],
}

impl MetaKernel {
    /// The r2SCAN kernel at the spin densities `densities` (`[spin][point]`), kinetic densities
    /// `kinetic` (`[spin][point]`) and density gradients `gradients` (`[spin][axis][point]`), each
    /// exactly as the potential sees them (the smooth core included).
    pub fn new(
        ctx: &Context,
        densities: &[f64],
        kinetic: &[f64],
        gradients: &[f64],
    ) -> Result<Self> {
        let n = densities.len() / 2;
        if densities.len() != 2 * n
            || kinetic.len() != 2 * n
            || gradients.len() != product(&[6, n])?
            || densities
                .iter()
                .chain(kinetic)
                .chain(gradients)
                .any(|v| !v.is_finite())
        {
            return Err(invalid(
                "the meta-GGA kernel needs finite densities, kinetic densities and gradients",
            ));
        }
        let mut second = ctx.allocate::<f64>(product(&[n, PACKED_META])?)?;
        let mut first = ctx.allocate::<f64>(product(&[n, 3])?)?;
        for k in 0..n {
            // The potential gives a point below the weight threshold nothing at all.
            if densities[k] + densities[n + k] <= 1e-10 {
                continue;
            }
            let mut sigma = [0.; 3];
            for a in 0..3 {
                let u = gradients[a * n + k];
                let d = gradients[(3 + a) * n + k];
                sigma[0] += u * u;
                sigma[1] += u * d;
                sigma[2] += d * d;
            }
            let (_, partials, hessian) = xc::point_hessian_meta([
                densities[k],
                densities[n + k],
                sigma[0],
                sigma[1],
                sigma[2],
                kinetic[k],
                kinetic[n + k],
            ])?;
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
        density: &[f64],
        gradient: &[f64],
        tau: &[f64],
        out: MetaChange<'_>,
    ) -> Result<()> {
        let n = self.points;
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
            let mut dx = [density[k], density[n + k], 0., 0., 0., tau[k], tau[n + k]];
            for a in 0..3 {
                let (u, d) = (g[a * n + k], g[(3 + a) * n + k]);
                let (du, dd) = (gradient[a * n + k], gradient[(3 + a) * n + k]);
                dx[2] += 2. * u * du;
                dx[3] += u * dd + d * du;
                dx[4] += 2. * d * dd;
            }
            let response: [f64; 7] =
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
                    2. * response[2] * u + 2. * f[0] * du + response[3] * d + f[1] * dd;
                out.flux[(3 + a) * n + k] =
                    2. * response[4] * d + 2. * f[2] * dd + response[3] * u + f[1] * du;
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
/// so this is the third-order term of the excited-state gradient (`dev_plan/TDDFT_PLAN.md`, T7).
#[allow(clippy::too_many_arguments)]
pub fn second_change_meta(
    ctx: &Context,
    densities: &[f64],
    kinetic: &[f64],
    gradients: &[f64],
    density: &[f64],
    gradient: &[f64],
    tau: &[f64],
    tau2: &[f64],
) -> Result<Buffer<f64>> {
    use xc::Taylor2;
    let n = densities.len() / 2;
    if densities.len() != 2 * n
        || [kinetic, density, tau, tau2]
            .iter()
            .any(|v| v.len() != 2 * n)
        || [gradients, gradient].iter().any(|v| v.len() != 6 * n)
        || [densities, kinetic, gradients, density, gradient, tau, tau2]
            .iter()
            .any(|v| v.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid(
            "the third-order meta-GGA kernel needs finite fields and changes of one grid",
        ));
    }
    let mut buffer = ctx.allocate::<f64>(product(&[10, n])?)?;
    let (local, rest) = buffer.as_mut_slice().split_at_mut(2 * n);
    let (kinetic_out, flux) = rest.split_at_mut(2 * n);
    for k in 0..n {
        // The potential gives a point below the weight threshold nothing at all.
        if densities[k] + densities[n + k] <= 1e-10 {
            continue;
        }
        let mut sigma = [Taylor2::new([0.; 3]); 3];
        for a in 0..3 {
            let u = Taylor2::new([gradients[a * n + k], gradient[a * n + k], 0.]);
            let d = Taylor2::new([gradients[(3 + a) * n + k], gradient[(3 + a) * n + k], 0.]);
            sigma[0] = sigma[0] + u * u;
            sigma[1] = sigma[1] + u * d;
            sigma[2] = sigma[2] + d * d;
        }
        let line = |base: &[f64], change: &[f64], s: usize| {
            Taylor2::new([base[s * n + k], change[s * n + k], 0.])
        };
        let p = xc::curve_partials_meta([
            line(densities, density, 0),
            line(densities, density, 1),
            sigma[0],
            sigma[1],
            sigma[2],
            Taylor2::new([kinetic[k], tau[k], tau2[k]]),
            Taylor2::new([kinetic[n + k], tau[n + k], tau2[n + k]]),
        ])?;
        local[k] = p[0].c[2];
        local[n + k] = p[1].c[2];
        kinetic_out[k] = p[5].c[2];
        kinetic_out[n + k] = p[6].c[2];
        // flux_up = 2 f_uu g_up + f_ud g_dn (and its mirror), each factor along the curve; the
        // t^2 coefficient of the product.
        let two = |f: Taylor2, x: f64, dx: f64| f.c[2] * x + f.c[1] * dx;
        for a in 0..3 {
            let (u, d) = (gradients[a * n + k], gradients[(3 + a) * n + k]);
            let (du, dd) = (gradient[a * n + k], gradient[(3 + a) * n + k]);
            flux[a * n + k] = 2. * two(p[2], u, du) + two(p[3], d, dd);
            flux[(3 + a) * n + k] = 2. * two(p[4], d, dd) + two(p[3], u, du);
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
pub struct NoncollinearKernel {
    kernel: super::noncollinear_xc::Kernel,
    points: usize,
    unpolarized: bool,
}

/// The largest `|m|`, relative to the largest charge, of a reference the noncollinear kernel
/// takes as unpolarized: a closed-shell spinor SCF leaves a magnetization of roundoff size.
pub const UNPOLARIZED: f64 = 1e-10;

impl NoncollinearKernel {
    /// The kernel of the semilocal functional `name` at the Pauli-channel densities `fields`
    /// (`[n | m_x | m_y | m_z]`, the smooth core in the charge as the potential sees it).
    pub fn new(
        ctx: &Context,
        grid: &SpatialGrid,
        fields: &[f64],
        name: &str,
        relativistic: bool,
    ) -> Result<Self> {
        let n = grid.index.points();
        if fields.len() != product(&[4, n])? {
            return Err(invalid(
                "the noncollinear kernel needs four Pauli-channel densities",
            ));
        }
        let largest = fields[..n].iter().fold(0f64, |a, v| a.max(v.abs()));
        let norm = (0..n)
            .map(|k| {
                (1..4)
                    .map(|a| fields[a * n + k].powi(2))
                    .sum::<f64>()
                    .sqrt()
            })
            .fold(0f64, f64::max);
        let unpolarized = norm <= UNPOLARIZED * largest;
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
        delta: &[f64],
    ) -> Result<Buffer<f64>> {
        self.kernel.second_change(ctx, grid, delta)
    }
    /// Work arrays for [`Self::apply`]: none (the reduction layer works per point), kept so that
    /// the callers' signature is that of the collinear [`Kernel`].
    pub fn scratch(&self, ctx: &Context) -> Result<Scratch> {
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
        delta: &[f64],
        out: &mut [f64],
        _scratch: &mut Scratch,
    ) -> Result<()> {
        self.kernel.apply(ctx, grid, delta, out)
    }
}
