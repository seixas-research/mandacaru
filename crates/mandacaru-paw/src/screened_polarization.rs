//! The spin dependence of the spheres' semilocal short-range exchange.
//!
//! The frozen one-center term of a screened hybrid, `X0 + V . (D - D0)`
//! (see [`super::screened_atom`]), is first order in the TOTAL density about the
//! unpolarized reference atom: it hands both spins the same potential. The
//! exchange functional is not that simple. Its exact spin-scaling relation,
//! `E_x[n_up, n_dn] = (E_x[2 n_up] + E_x[2 n_dn]) / 2`, makes the polarized
//! functional differ from the unpolarized one at the total density by a
//! quantity that is even in the magnetization and second order in it:
//!
//! `P(D_up, D_dn) = (F[2 n_up] + F[2 n_dn]) / 2 - F[n_up + n_dn]`,
//!
//! where `F` is the short-range hole-model exchange of the all-electron partial
//! waves minus that of the smooth ones plus the smooth core of the nonlinear core
//! correction (the density the grid evaluates the functional on; the core is not
//! polarized, so each spin carries half of it), and `n_s` is the spherical average of
//! the sphere's spin density. Like the frozen potential, the term is integrated over the
//! sphere (the nodes up to its edge): beyond it the smooth waves are the all-electron ones and
//! only the tail of the smooth core, below 0.5 percent of its offset, would differ. `P`
//! vanishes for `D_up = D_dn`, and so does its derivative, so a closed shell keeps the frozen term unchanged; an open shell
//! gains the polarization of the spheres. It is evaluated exactly (not
//! expanded) on the current density matrices, with its own potential, so the
//! Fock matrices stay the derivative of the energy.
use super::{
    invalid,
    onecenter_radial::{gradient_first_edge, trapezoid},
    onecenter_terms::nodes_inside,
    pair_tables::{check, Projector, SpeciesView},
};
use mandacaru_math::{Context, Real, Result};
use mandacaru_models::{
    xc::exchange_hole_hessian_replaced_batch, xc::exchange_hole_replaced_batch,
    xc::exchange_hole_replaced_curve_in, xc::Scalar,
};
use nalgebra::DMatrix;
use std::f64::consts::PI;

pub mod vector;

/// A float64 table value or constant rounded once into the scalar `R`. (A function of its own:
/// the scalars that also carry the hole model's `Scalar` have two `constant`s.)
fn lit<R: Real>(value: f64) -> R {
    R::constant(value)
}

/// The product of two partial waves of one channel, all-electron and smooth,
/// with the radial derivative of each.
struct PairTable {
    ae: Vec<f64>,
    ps: Vec<f64>,
    d_ae: Vec<f64>,
    d_ps: Vec<f64>,
}

/// One entry `(a, b)` of the projector layout contributing to a pair table.
#[derive(Clone, Copy)]
struct Entry {
    a: usize,
    b: usize,
    table: usize,
}

/// The radial tables of one species' sphere, at one screening.
pub struct Polarization {
    omega: f64,
    /// `1 / fraction` of a screened hybrid: the weight of the grid's `hole(0) - PBE_x`
    /// replacement the sphere owes (see [`Polarization::replacing`]); zero for the short-range
    /// hole alone.
    replacement: f64,
    /// The radial nodes up to the end of the integration (one more than `inside`,
    /// for the slope at the last node).
    r: Vec<f64>,
    /// The nodes the energies and potentials are integrated over.
    inside: usize,
    tables: Vec<PairTable>,
    entries: Vec<Entry>,
    size: usize,
    /// The all-electron core density on `r`, added to the all-electron density (half to each spin).
    core_density: Vec<f64>,
    has_core: bool,
    /// The smooth core on `r`, added to the smooth density (half to each spin).
    smooth_core: Vec<f64>,
}

/// What the polarization of one sphere adds to a screened hybrid's semilocal
/// short-range term (before the `-fraction` of the hybrid).
pub struct PolarizationTerms<R: Real = f64> {
    /// `P(D_up, D_dn)`: zero for equal spin densities.
    pub energy: R,
    /// `F[n_up + n_dn]`, the unpolarized short-range exchange of the sphere's
    /// current total density (all-electron minus smooth), for comparison with the
    /// frozen linearization.
    pub unpolarized: R,
    /// `dP/dD_up` and `dP/dD_dn` in the projector layout.
    pub up: DMatrix<R>,
    pub down: DMatrix<R>,
}

/// A radial field and its short-range hole-model exchange: energy and the
/// two potential pieces (`d/dn` and `2 d/dsigma . n'`).
struct Exchange<R: Real = f64> {
    energy: R,
    local: Vec<R>,
    gradient: Vec<R>,
}

/// The hole-exchange second derivatives of one radial field and its slope.
#[derive(Clone)]
struct FieldKernel<R: Real = f64> {
    slope: Vec<R>,
    /// Per node `(e, e_n, e_s, e_nn, e_ns, e_ss)`.
    hessian: Vec<R>,
}
struct KernelPart<R: Real = f64> {
    /// The nodes floored at zero in each spin's ground density.
    floored: [Vec<bool>; 2],
    /// The fields `2 n_up`, `2 n_dn` and `n_up + n_dn`.
    fields: [FieldKernel<R>; 3],
}
/// What the second derivative of `P` takes from the ground state ([`Polarization::kernel`]),
/// all-electron and smooth, in the scalar `R` of the densities it was formed from.
pub struct Kernel<R: Real = f64> {
    parts: Vec<KernelPart<R>>,
}

impl Polarization {
    /// Makes the functional of the sphere's spin remainder the short-range hole less
    /// `replacement` times the grid's `hole(0) - PBE_x` (`replacement` is `1 / fraction` of a
    /// screened hybrid, which weights the remainder by `-fraction`). Exchange obeys the exact spin
    /// scaling, so the replacement's remainder is the same spin-scaled combination of the same
    /// functional, and every evaluation (energy, operators, kernels, gradients) follows.
    pub fn replacing(&mut self, replacement: f64) {
        self.replacement = replacement;
    }
    /// The tables of `species` for the projector `layout`.
    pub fn new(species: &SpeciesView<'_>, layout: &[Projector], omega: f64) -> Result<Self> {
        Self::new_in::<f64>(species, layout, omega)
    }
    /// [`Self::new`] with the pair products of the partial waves and their slopes formed in the
    /// scalar `R` (each wave rounded once from the record) and stored as their exact float64
    /// widenings: a calculation in `R` reads them back without rounding.
    pub fn new_in<R: Real>(
        species: &SpeciesView<'_>,
        layout: &[Projector],
        omega: f64,
    ) -> Result<Self> {
        check(species)?;
        let radius = species
            .channels
            .iter()
            .map(|c| c.radius)
            .fold(f64::NEG_INFINITY, f64::max);
        // The nodes of the sphere, and one more: the slope of the density at the
        // node on the sphere's edge sees the last smooth-wave node inside it, so
        // the all-electron and smooth densities agree only from the next node on,
        // where the integrand of their difference vanishes.
        let inside = (nodes_inside(species.knots, radius) + 1).min(species.knots.len() - 1);
        let upto = (inside + 1).min(species.knots.len());
        if inside < 3 || upto < 3 {
            return Err(invalid("a PAW sphere needs at least three radial nodes"));
        }
        let r = species.knots[..upto].to_vec();
        let mut tables = Vec::new();
        let mut slot = Vec::new();
        for (channel, view) in species.channels.iter().enumerate() {
            let waves = view.ae.len();
            for i in 0..waves {
                for j in 0..waves {
                    let ae: Vec<R> = (0..upto)
                        .map(|k| lit::<R>(view.ae[i][k]) * lit::<R>(view.ae[j][k]))
                        .collect();
                    let ps: Vec<R> = (0..upto)
                        .map(|k| lit::<R>(view.ps[i][k]) * lit::<R>(view.ps[j][k]))
                        .collect();
                    let widen = |v: Vec<R>| v.into_iter().map(|x| x.report()).collect::<Vec<f64>>();
                    tables.push(PairTable {
                        d_ae: widen(gradient_first_edge(&r, &ae)?),
                        d_ps: widen(gradient_first_edge(&r, &ps)?),
                        ae: widen(ae),
                        ps: widen(ps),
                    });
                    slot.push((channel, i, j));
                }
            }
        }
        let mut entries = Vec::new();
        for (a, pa) in layout.iter().enumerate() {
            for (b, pb) in layout.iter().enumerate() {
                if pa.channel == pb.channel && pa.m == pb.m {
                    let table = slot
                        .iter()
                        .position(|s| *s == (pa.channel, pa.radial, pb.radial))
                        .ok_or_else(|| invalid("a projector has no partial-wave pair table"))?;
                    entries.push(Entry { a, b, table });
                }
            }
        }
        Ok(Self {
            omega,
            replacement: 0.,
            r,
            inside,
            tables,
            entries,
            size: layout.len(),
            core_density: species
                .core_density
                .map_or_else(|| vec![0.; upto], |c| c[..upto].to_vec()),
            has_core: species.core_density.is_some(),
            smooth_core: species.smooth_core[..upto].to_vec(),
        })
    }

    /// The spherical-average spin density `sum_ij (sum_m D_ij) w_i w_j / 4 pi` of
    /// the sphere, all-electron or smooth (plus half the smooth core), from `d` in the
    /// projector layout.
    fn density<R: Real>(&self, d: &DMatrix<R>, smooth: bool) -> Vec<R> {
        let mut out = self.unclamped(d, smooth, true);
        for value in &mut out {
            *value = nalgebra::RealField::max(*value, R::ZERO);
        }
        out
    }

    /// [`Self::density`] before the floor at zero; `core` adds half the smooth core to a
    /// smooth density (a density change has none). The tables are geometry (float64), rounded
    /// once into the scalar `R` of the density.
    fn unclamped<R: Real>(&self, d: &DMatrix<R>, smooth: bool, core: bool) -> Vec<R> {
        let mut sums = vec![R::ZERO; self.tables.len()];
        for e in &self.entries {
            sums[e.table] += d[(e.a, e.b)];
        }
        let mut out = vec![R::ZERO; self.r.len()];
        for (sum, table) in sums.iter().zip(&self.tables) {
            let pair = if smooth { &table.ps } else { &table.ae };
            for (slot, value) in out.iter_mut().zip(pair) {
                *slot += *sum * lit::<R>(*value) / lit::<R>(4. * PI);
            }
        }
        if core {
            let added = if smooth {
                &self.smooth_core
            } else {
                &self.core_density
            };
            for (slot, core) in out.iter_mut().zip(added) {
                *slot += lit::<R>(0.5) * lit::<R>(*core);
            }
        }
        out
    }

    /// The second derivatives of the hole exchange of one radial field `density` (what
    /// [`Self::exchange`] differentiates once), for [`Kernel`].
    fn field_kernel<R: Real + Scalar>(
        &self,
        ctx: &Context,
        density: &[R],
    ) -> Result<FieldKernel<R>> {
        let slope = gradient_first_edge(&self.r, density)?;
        let values: Vec<R> = density
            .iter()
            .zip(&slope)
            .flat_map(|(n, s)| [*n, *s * *s])
            .collect();
        let hole =
            exchange_hole_hessian_replaced_batch(ctx, &values, self.omega, self.replacement)?;
        Ok(FieldKernel {
            slope,
            hessian: hole.as_slice().to_vec(),
        })
    }

    /// The kernel of `P` at the spin densities `up`, `down` (projector layout): everything of its
    /// second derivative that depends on the ground state, computed once, in the scalar `R` of
    /// the densities.
    pub fn kernel<R: Real + Scalar>(
        &self,
        ctx: &Context,
        up: &DMatrix<R>,
        down: &DMatrix<R>,
    ) -> Result<Kernel<R>> {
        let size = (self.size, self.size);
        if up.shape() != size || down.shape() != size {
            return Err(invalid(
                "a spin density does not match the projector layout",
            ));
        }
        let mut parts = Vec::with_capacity(2);
        for smooth in [false, true] {
            let ground = [
                self.unclamped(up, smooth, true),
                self.unclamped(down, smooth, true),
            ];
            let clamp = |n: &[R]| {
                n.iter()
                    .map(|v| nalgebra::RealField::max(*v, R::ZERO))
                    .collect::<Vec<_>>()
            };
            let (n_up, n_down) = (clamp(&ground[0]), clamp(&ground[1]));
            let doubled = |n: &[R]| n.iter().map(|v| lit::<R>(2.) * *v).collect::<Vec<_>>();
            let total: Vec<R> = n_up.iter().zip(&n_down).map(|(a, b)| *a + *b).collect();
            let (up_field, down_field) = (doubled(&n_up), doubled(&n_down));
            let up_kernel = self.field_kernel(ctx, &up_field)?;
            // A closed shell has one density in all three fields: one kernel serves them.
            let down_kernel = if down_field == up_field {
                up_kernel.clone()
            } else {
                self.field_kernel(ctx, &down_field)?
            };
            let total_kernel = if total == up_field {
                up_kernel.clone()
            } else {
                self.field_kernel(ctx, &total)?
            };
            parts.push(KernelPart {
                floored: [
                    ground[0].iter().map(|n| *n < R::ZERO).collect(),
                    ground[1].iter().map(|n| *n < R::ZERO).collect(),
                ],
                fields: [up_kernel, down_kernel, total_kernel],
            });
        }
        Ok(Kernel { parts })
    }

    /// The first-order change of `(local, gradient)` of [`Self::exchange`] along `change`, from a
    /// field's kernel: `d local = e_nn dn + e_ns ds`, `d gradient = 2 (e_sn dn + e_ss ds) n' + 2 e_s
    /// dn'`, `ds = 2 n' dn'`.
    fn exchange_change<R: Real>(
        &self,
        field: &FieldKernel<R>,
        change: &[R],
    ) -> Result<(Vec<R>, Vec<R>)> {
        let d_slope = gradient_first_edge(&self.r, change)?;
        let (h, slope) = (&field.hessian, &field.slope);
        let n = self.inside;
        let two = lit::<R>(2.);
        let mut local = Vec::with_capacity(n);
        let mut gradient = Vec::with_capacity(n);
        for k in 0..n {
            let (e_s, e_nn, e_ns, e_ss) = (h[6 * k + 2], h[6 * k + 3], h[6 * k + 4], h[6 * k + 5]);
            let d_sigma = two * slope[k] * d_slope[k];
            local.push(e_nn * change[k] + e_ns * d_sigma);
            gradient.push(
                two * (e_ns * change[k] + e_ss * d_sigma) * slope[k] + two * e_s * d_slope[k],
            );
        }
        Ok((local, gradient))
    }

    /// The `(local, gradient)` potential integrals of one sphere's pair tables from the three
    /// fields' differences: the part of [`Self::linear_response`] and [`Self::second_change`]
    /// that follows the field responses, for the spin `spin`.
    fn response_integrals<R: Real>(
        &self,
        smooth: bool,
        sign: R,
        scaled: &(Vec<R>, Vec<R>),
        whole: &(Vec<R>, Vec<R>),
        potentials: &mut [R],
    ) {
        for (value, table) in potentials.iter_mut().zip(&self.tables) {
            let (pair, slope) = if smooth {
                (&table.ps, &table.d_ps)
            } else {
                (&table.ae, &table.d_ae)
            };
            let integrand: Vec<R> = (0..self.inside)
                .map(|k| {
                    let r = lit::<R>(self.r[k]);
                    ((scaled.0[k] - whole.0[k]) * lit::<R>(pair[k])
                        + (scaled.1[k] - whole.1[k]) * lit::<R>(slope[k]))
                        * r
                        * r
                })
                .collect();
            *value += sign * trapezoid(&self.r[..self.inside], &integrand);
        }
    }

    /// The projector-layout matrix of the per-table `values`.
    fn layout_matrix<R: Real>(&self, values: &[R]) -> DMatrix<R> {
        let mut out = DMatrix::<R>::zeros(self.size, self.size);
        for e in &self.entries {
            out[(e.a, e.b)] = values[e.table];
        }
        out
    }

    /// The first-order change of the derivatives of `P` ([`Self::evaluate`]'s `up` and `down`) at
    /// the ground state of `kernel` along the changes `d_up`, `d_down`: the sphere part of the
    /// kernel of a spin-polarizing response. Exact for the discretized `P`, the floor at zero of
    /// the densities included (a floored node does not respond).
    pub fn linear_response<R: Real + Scalar>(
        &self,
        kernel: &Kernel<R>,
        d_up: &DMatrix<R>,
        d_down: &DMatrix<R>,
    ) -> Result<[DMatrix<R>; 2]> {
        let size = (self.size, self.size);
        if d_up.shape() != size || d_down.shape() != size || kernel.parts.len() != 2 {
            return Err(invalid(
                "a density change or kernel does not match the projector layout",
            ));
        }
        let mut potentials = [
            vec![R::ZERO; self.tables.len()],
            vec![R::ZERO; self.tables.len()],
        ];
        for ((smooth, sign), part) in [(false, R::ONE), (true, -R::ONE)]
            .into_iter()
            .zip(&kernel.parts)
        {
            let mut changes = [
                self.unclamped(d_up, smooth, false),
                self.unclamped(d_down, smooth, false),
            ];
            for (change, floored) in changes.iter_mut().zip(&part.floored) {
                for (c, f) in change.iter_mut().zip(floored) {
                    if *f {
                        *c = R::ZERO;
                    }
                }
            }
            let doubled = |n: &[R]| n.iter().map(|v| lit::<R>(2.) * *v).collect::<Vec<_>>();
            let d_total: Vec<R> = changes[0]
                .iter()
                .zip(&changes[1])
                .map(|(a, b)| *a + *b)
                .collect();
            let fields = [
                self.exchange_change(&part.fields[0], &doubled(&changes[0]))?,
                self.exchange_change(&part.fields[1], &doubled(&changes[1]))?,
                self.exchange_change(&part.fields[2], &d_total)?,
            ];
            for spin in 0..2 {
                self.response_integrals(
                    smooth,
                    sign,
                    &fields[spin],
                    &fields[2],
                    &mut potentials[spin],
                );
            }
        }
        Ok([
            self.layout_matrix(&potentials[0]),
            self.layout_matrix(&potentials[1]),
        ])
    }

    /// The `t^2` coefficients of `(local, gradient)` of [`Self::exchange`] along the field
    /// `density + t change`.
    fn exchange_second<R: Real + Scalar>(
        &self,
        density: &[R],
        change: &[R],
    ) -> Result<(Vec<R>, Vec<R>)> {
        let slope = gradient_first_edge(&self.r, density)?;
        let d_slope = gradient_first_edge(&self.r, change)?;
        let n = self.inside;
        let two = lit::<R>(2.);
        let (mut local, mut gradient) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for k in 0..n {
            let (s, ds) = (slope[k], d_slope[k]);
            let (e_n, e_s) = exchange_hole_replaced_curve_in(
                [density[k], change[k], R::ZERO],
                [s * s, two * s * ds, ds * ds],
                self.omega,
                self.replacement,
            )?;
            local.push(e_n[2]);
            gradient.push(two * (e_s[2] * s + e_s[1] * ds));
        }
        Ok((local, gradient))
    }

    /// The second change of the derivatives of `P` ([`Self::evaluate`]'s `up` and `down`) along
    /// the spin density changes `d_up`, `d_down` from the ground state `up`, `down` (projector
    /// layout): the `t^2` coefficient of the derivatives at `(up + t d_up, down + t d_down)`,
    /// half the third derivative of `P` contracted twice with the change. A node floored at zero
    /// in the ground density does not respond, as in [`Self::linear_response`].
    pub fn second_change<R: Real + Scalar>(
        &self,
        up: &DMatrix<R>,
        down: &DMatrix<R>,
        d_up: &DMatrix<R>,
        d_down: &DMatrix<R>,
    ) -> Result<[DMatrix<R>; 2]> {
        let size = (self.size, self.size);
        if [up, down, d_up, d_down].iter().any(|d| d.shape() != size) {
            return Err(invalid(
                "a spin density or its change does not match the projector layout",
            ));
        }
        let mut potentials = [
            vec![R::ZERO; self.tables.len()],
            vec![R::ZERO; self.tables.len()],
        ];
        for (smooth, sign) in [(false, R::ONE), (true, -R::ONE)] {
            let ground = [
                self.unclamped(up, smooth, true),
                self.unclamped(down, smooth, true),
            ];
            let mut changes = [
                self.unclamped(d_up, smooth, false),
                self.unclamped(d_down, smooth, false),
            ];
            for (change, ground) in changes.iter_mut().zip(&ground) {
                for (c, g) in change.iter_mut().zip(ground) {
                    if *g < R::ZERO {
                        *c = R::ZERO;
                    }
                }
            }
            let clamp = |n: &[R]| {
                n.iter()
                    .map(|v| nalgebra::RealField::max(*v, R::ZERO))
                    .collect::<Vec<_>>()
            };
            let (n_up, n_down) = (clamp(&ground[0]), clamp(&ground[1]));
            let doubled = |n: &[R]| n.iter().map(|v| lit::<R>(2.) * *v).collect::<Vec<_>>();
            let sum = |a: &[R], b: &[R]| a.iter().zip(b).map(|(a, b)| *a + *b).collect::<Vec<_>>();
            let fields = [
                self.exchange_second(&doubled(&n_up), &doubled(&changes[0]))?,
                self.exchange_second(&doubled(&n_down), &doubled(&changes[1]))?,
                self.exchange_second(&sum(&n_up, &n_down), &sum(&changes[0], &changes[1]))?,
            ];
            for spin in 0..2 {
                self.response_integrals(
                    smooth,
                    sign,
                    &fields[spin],
                    &fields[2],
                    &mut potentials[spin],
                );
            }
        }
        Ok([
            self.layout_matrix(&potentials[0]),
            self.layout_matrix(&potentials[1]),
        ])
    }

    fn exchange<R: Real + Scalar>(&self, ctx: &Context, density: &[R]) -> Result<Exchange<R>> {
        let slope = gradient_first_edge(&self.r, density)?;
        let values: Vec<R> = density
            .iter()
            .zip(&slope)
            .flat_map(|(n, s)| [*n, *s * *s])
            .collect();
        let hole = exchange_hole_replaced_batch(ctx, &values, self.omega, self.replacement)?;
        let hole = hole.as_slice();
        let n = self.inside;
        let integrand: Vec<R> = (0..n)
            .map(|k| {
                let r = lit::<R>(self.r[k]);
                hole[3 * k] * lit::<R>(4.) * lit::<R>(PI) * r * r
            })
            .collect();
        Ok(Exchange {
            energy: trapezoid(&self.r[..n], &integrand),
            local: (0..n).map(|k| hole[3 * k + 1]).collect(),
            gradient: (0..n)
                .map(|k| lit::<R>(2.) * hole[3 * k + 2] * slope[k])
                .collect(),
        })
    }

    /// `P`, `F[n_up + n_dn]` and the derivatives of `P` for the spin density
    /// matrices `up` and `down` in the projector layout (the electrons of each
    /// spin, summed over `m` and over the sphere's channels).
    ///
    /// The tables are geometry (float64) and enter the arithmetic of the scalar `R` of the
    /// densities rounded once.
    pub fn evaluate<R: Real + Scalar>(
        &self,
        ctx: &Context,
        up: &DMatrix<R>,
        down: &DMatrix<R>,
    ) -> Result<PolarizationTerms<R>> {
        if up.shape() != (self.size, self.size) || down.shape() != (self.size, self.size) {
            return Err(invalid(
                "a spin density does not match the projector layout",
            ));
        }
        let mut energy = R::ZERO;
        let mut unpolarized = R::ZERO;
        let mut potentials = [
            vec![R::ZERO; self.tables.len()],
            vec![R::ZERO; self.tables.len()],
        ];
        for (smooth, sign) in [(false, R::ONE), (true, -R::ONE)] {
            let (n_up, n_down) = (self.density(up, smooth), self.density(down, smooth));
            let doubled = |n: &[R]| n.iter().map(|v| lit::<R>(2.) * *v).collect::<Vec<_>>();
            let total: Vec<R> = n_up.iter().zip(&n_down).map(|(a, b)| *a + *b).collect();
            let fields = [
                self.exchange(ctx, &doubled(&n_up))?,
                self.exchange(ctx, &doubled(&n_down))?,
                self.exchange(ctx, &total)?,
            ];
            energy +=
                sign * (lit::<R>(0.5) * (fields[0].energy + fields[1].energy) - fields[2].energy);
            unpolarized += sign * fields[2].energy;
            for spin in 0..2 {
                let (scaled, whole) = (&fields[spin], &fields[2]);
                for (value, table) in potentials[spin].iter_mut().zip(&self.tables) {
                    let (pair, slope) = if smooth {
                        (&table.ps, &table.d_ps)
                    } else {
                        (&table.ae, &table.d_ae)
                    };
                    let integrand: Vec<R> = (0..self.inside)
                        .map(|k| {
                            let r = lit::<R>(self.r[k]);
                            ((scaled.local[k] - whole.local[k]) * lit::<R>(pair[k])
                                + (scaled.gradient[k] - whole.gradient[k]) * lit::<R>(slope[k]))
                                * r
                                * r
                        })
                        .collect();
                    *value += sign * trapezoid(&self.r[..self.inside], &integrand);
                }
            }
        }
        let matrix = |values: &[R]| {
            let mut out = DMatrix::<R>::zeros(self.size, self.size);
            for e in &self.entries {
                out[(e.a, e.b)] = values[e.table];
            }
            out
        };
        let core_energy = if self.has_core {
            let core: Vec<R> = self.core_density.iter().map(|v| lit::<R>(*v)).collect();
            self.exchange(ctx, &core)?.energy
        } else {
            R::ZERO
        };
        Ok(PolarizationTerms {
            energy,
            unpolarized: unpolarized - core_energy,
            up: matrix(&potentials[0]),
            down: matrix(&potentials[1]),
        })
    }
}
