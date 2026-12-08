//! The molecular mean-field energy as two-stage terms (`models::term`): the one-body
//! Hamiltonian, the Hartree energy (the grid and the PAW pairs), the semilocal or meta-GGA
//! exchange-correlation (with the partial core and the real-time current), the `+U` correction,
//! the screened exact exchange and the PAW constant. The Hartree and exchange-correlation
//! potentials, the kinetic potential and the flux are projected once, by [`Molecule::project`],
//! into the local matrix every spin shares.
use crate::dft::{
    add_partial_core, add_vector_potential, grid_currents, grid_densities, grid_density_gradients,
    grid_kinetic, sample_blocks, subtract_current, Screening,
};
use crate::hubbard::{MolecularHubbard, MolecularHubbardReport};
use crate::integrals::GridPoisson;
use crate::{scf, MolecularIntegrals};
use mandacaru_math::fft::Poisson;
use mandacaru_math::storage::{Precision, RealSamples, SampleBlocks};
use mandacaru_math::{product, Buffer, Context, Result, C64};
use mandacaru_models::term::{Energies, EnergySlot, EnergyTerm, Matrices, MatrixSlot, System};
use mandacaru_models::xc;
use nalgebra::DMatrix;
use std::cell::RefCell;
use std::marker::PhantomData;

type Matrix = DMatrix<C64>;

/// `values` as a float32 grid field.
fn narrowed(ctx: &Context, values: &[f64]) -> Result<Buffer<f32>> {
    let mut out = ctx.allocate::<f32>(values.len())?;
    for (target, source) in out.as_mut_slice().iter_mut().zip(values) {
        *target = *source as f32;
    }
    Ok(out)
}

/// `values` as a float64 grid field.
fn widened(ctx: &Context, values: &[f32]) -> Result<Buffer<f64>> {
    let mut out = ctx.allocate::<f64>(values.len())?;
    for (target, source) in out.as_mut_slice().iter_mut().zip(values) {
        *target = f64::from(*source);
    }
    Ok(out)
}

/// What the Hartree term needs of a Poisson solver: the potential of a density on the grid. The
/// float64 solver and the [`GridPoisson`] of either precision give it.
pub(crate) trait HartreeSolver {
    fn solve_into(&mut self, ctx: &Context, rho: &[C64], out: &mut [C64]) -> Result<()>;
}

impl HartreeSolver for Poisson {
    fn solve_into(&mut self, _ctx: &Context, rho: &[C64], out: &mut [C64]) -> Result<()> {
        Poisson::solve_into(self, rho, out)
    }
}

impl HartreeSolver for GridPoisson {
    fn solve_into(&mut self, ctx: &Context, rho: &[C64], out: &mut [C64]) -> Result<()> {
        GridPoisson::solve_into(self, ctx, rho, out)
    }
}

/// One molecular evaluation as the [`System`] of the terms: the integrals, the one-body
/// Hamiltonian and the options of the evaluation; `'s` is the lifetime of the grid scratch the
/// real-time path lends.
pub(crate) struct Molecule<'a, 's> {
    pub(crate) integrals: &'a MolecularIntegrals,
    pub(crate) h: &'a Matrix,
    pub(crate) name: &'a str,
    pub(crate) poisson: RefCell<&'a mut dyn HartreeSolver>,
    pub(crate) orbital_gradients: Option<&'a RealSamples>,
    pub(crate) screened: Option<&'a Screening>,
    pub(crate) retain: bool,
    /// The real-time path reads `Im D`: `+U` on the complex occupations and, for a meta-GGA, the
    /// paramagnetic current of the gauge-invariant kinetic density.
    pub(crate) complex_density: bool,
    /// The velocity gauge's uniform vector potential, which a meta-GGA's kinetic fields carry.
    pub(crate) field: Option<[f64; 3]>,
    pub(crate) scratch: PhantomData<&'s mut [C64]>,
}

impl<'s> System for Molecule<'_, 's> {
    type Real = f64;
    type State = [Matrix];
    type Fields = MolecularFields<'s>;
    type Matrix = Matrix;
}

/// A grid buffer the caller lends (the real-time path reuses it across evaluations) or the
/// evaluation owns.
pub(crate) enum Grid<'s> {
    Lent(&'s mut [C64]),
    Owned(Buffer<C64>),
}

impl Grid<'_> {
    pub(crate) fn as_slice(&self) -> &[C64] {
        match self {
            Grid::Lent(s) => s,
            Grid::Owned(b) => b.as_slice(),
        }
    }
    fn as_mut_slice(&mut self) -> &mut [C64] {
        match self {
            Grid::Lent(s) => s,
            Grid::Owned(b) => b.as_mut_slice(),
        }
    }
}

/// The grid fields of a molecular evaluation and their single projection.
pub(crate) struct MolecularFields<'s> {
    /// The valence spin densities, completed with the partial core by [`XcTerm`].
    rho: Buffer<f64>,
    /// The total valence charge and its Hartree potential.
    total: Grid<'s>,
    pub(crate) hartree: Grid<'s>,
    /// The valence densities, kept when the evaluation retains its fields.
    pub(crate) valence: Option<Buffer<f64>>,
    pub(crate) xc: Option<xc::Xc>,
    /// The Fock weights `(v_tau / 2 n) u` of a meta-GGA's paramagnetic current.
    weights: Option<Buffer<f64>>,
    /// `dE_xc / dA` at fixed `D` per spin (`[spin][axis]`).
    pub(crate) xc_current: [[f64; 3]; 2],
    /// `sum_s D_s` (a restricted `D` doubled).
    charge: Matrix,
    /// The local matrix elements of each spin and their antisymmetric current part.
    sums: Vec<DMatrix<f64>>,
    currents: Vec<DMatrix<f64>>,
}

impl<'s> MolecularFields<'s> {
    pub(crate) fn new(
        integrals: &MolecularIntegrals,
        d: &[Matrix],
        scratch: Option<(&'s mut [C64], &'s mut [C64])>,
    ) -> Result<Self> {
        let ctx = &integrals.context;
        let (m, n) = (integrals.m(), integrals.grid.index.points());
        let rho = grid_densities(integrals, d)?;
        let (total, hartree) = match scratch {
            Some((t, h)) => (Grid::Lent(t), Grid::Lent(h)),
            None => (
                Grid::Owned(ctx.allocate::<C64>(n)?),
                Grid::Owned(ctx.allocate::<C64>(n)?),
            ),
        };
        // The charge matrix `sum_s D_s` (a restricted `D` stands for two equal spins) is what the
        // one-body energy and every pair leaf contract. It is formed once and contracted once, so
        // a restricted evaluation of `(D_up + D_dn) / 2` and a two-spin evaluation of `(D_up,
        // D_dn)` sum the same numbers in the same order (a leaf's moment cancels to 1e-13 of its
        // terms, and the spinor functionals' restricted evaluation of the charge met the
        // unrestricted one at 50 ulp of the total through the two orders). Scaling by two is
        // exact, so a restricted state is bit for bit what it was.
        let mut charge = Matrix::zeros(m, m);
        for density in d {
            charge += density;
        }
        if d.len() == 1 {
            charge *= C64::new(2., 0.);
        }
        Ok(Self {
            rho,
            total,
            hartree,
            valence: None,
            xc: None,
            weights: None,
            xc_current: [[0.; 3]; 2],
            charge,
            sums: vec![],
            currents: vec![],
        })
    }
}

impl Molecule<'_, '_> {
    /// Projects the shared local fields once: the Hartree and exchange-correlation potentials,
    /// a meta-GGA's kinetic potential and flux, and its current weights. The matrix elements
    /// accumulate over point blocks widened to float64; each `(a, b)` sum runs over the points
    /// in ascending order.
    pub(crate) fn project(&self, d: &[Matrix], fields: &mut MolecularFields) -> Result<()> {
        let integrals = self.integrals;
        let ctx = &integrals.context;
        let (m, n) = (integrals.m(), integrals.grid.index.points());
        let terms = fields
            .xc
            .as_ref()
            .ok_or_else(|| crate::invalid("the local projection has no exchange-correlation"))?;
        let hartree_slice = fields.hartree.as_slice();
        let weights = fields.weights.as_ref();
        let mut sums = vec![DMatrix::<f64>::zeros(m, m); d.len()];
        let mut currents =
            vec![DMatrix::<f64>::zeros(m, m); if weights.is_some() { d.len() } else { 0 }];
        if self.orbital_gradients.is_none() {
            // Each block's dots start from zero and are added to the matrix in block order, so
            // the blocks may be formed on lanes: each `(a, b)` sum runs over the blocks in order.
            let (spins, pairs) = (d.len(), m * (m + 1) / 2);
            sample_blocks(
                integrals,
                n.min(SampleBlocks::BLOCK),
                product(&[spins, pairs, 8])?,
                |phi, w, start, count, w_buf| {
                    let mut dots = Vec::with_capacity(spins * pairs);
                    for s in 0..spins {
                        let pot = &terms.potentials.as_slice()[s * n..];
                        for b in 0..m {
                            let phi_b = &phi[b * w..b * w + count];
                            for i in 0..count {
                                let k = start + i;
                                w_buf[i] = phi_b[i] * (hartree_slice[k].re + pot[k]);
                            }
                            for a in 0..=b {
                                let phi_a = &phi[a * w..a * w + count];
                                let mut dot = 0.0;
                                for i in 0..count {
                                    dot += phi_a[i] * w_buf[i];
                                }
                                dots.push(dot);
                            }
                        }
                    }
                    Ok(dots)
                },
                |_, dots| {
                    let mut next = dots.into_iter();
                    for sum in sums.iter_mut() {
                        for b in 0..m {
                            for a in 0..=b {
                                let dot = next.next().unwrap_or_default();
                                sum[(a, b)] += dot;
                                if a != b {
                                    sum[(b, a)] += dot;
                                }
                            }
                        }
                    }
                    Ok(())
                },
            )?;
        } else {
            let mut orbitals = SampleBlocks::new(ctx, &integrals.orthonormal_samples, m, n)?;
            let mut slopes = self
                .orbital_gradients
                .map(|gradients| SampleBlocks::new(ctx, gradients, 3 * m, n))
                .transpose()?;
            for start in (0..n).step_by(orbitals.block()) {
                let count = orbitals.load(start)?;
                if let Some(slopes) = slopes.as_mut() {
                    slopes.load(start)?;
                }
                let (phi, w) = (orbitals.values(), orbitals.stride());
                let gradient = slopes.as_ref().map(|s| s.values());
                for (s, sum) in sums.iter_mut().enumerate() {
                    for a in 0..m {
                        for b in 0..m {
                            let mut value = sum[(a, b)];
                            for i in 0..count {
                                let k = start + i;
                                let local = phi[a * w + i]
                                    * phi[b * w + i]
                                    * (hartree_slice[k].re
                                        + terms.potentials.as_slice()[s * n + k]);
                                let meta = if let (Some(gradient), Some(tau)) =
                                    (gradient, terms.tau_potentials.as_ref())
                                {
                                    0.5 * tau.as_slice()[s * n + k]
                                        * (0..3)
                                            .map(|axis| {
                                                gradient[(axis * m + a) * w + i]
                                                    * gradient[(axis * m + b) * w + i]
                                            })
                                            .sum::<f64>()
                                } else {
                                    0.
                                };
                                // dE/dD_ab through the product-rule density gradient.
                                let flux = if let (Some(gradient), Some(flux)) =
                                    (gradient, terms.gradient_potentials.as_ref())
                                {
                                    (0..3)
                                        .map(|axis| {
                                            flux.as_slice()[(s * 3 + axis) * n + k]
                                                * (phi[a * w + i]
                                                    * gradient[(axis * m + b) * w + i]
                                                    + gradient[(axis * m + a) * w + i]
                                                        * phi[b * w + i])
                                        })
                                        .sum::<f64>()
                                } else {
                                    0.
                                };
                                value += local + meta + flux;
                            }
                            sum[(a, b)] = value;
                        }
                    }
                }
                if let (Some(gradient), Some(weights)) = (gradient, weights) {
                    for (s, sum) in currents.iter_mut().enumerate() {
                        for a in 0..m {
                            for b in 0..a {
                                let mut value = 0.;
                                for i in 0..count {
                                    let k = start + i;
                                    for axis in 0..3 {
                                        value += weights.as_slice()[(s * 3 + axis) * n + k]
                                            * (phi[a * w + i] * gradient[(axis * m + b) * w + i]
                                                - phi[b * w + i]
                                                    * gradient[(axis * m + a) * w + i]);
                                    }
                                }
                                sum[(a, b)] += value;
                                sum[(b, a)] -= value;
                            }
                        }
                    }
                }
            }
        }
        fields.sums = sums;
        fields.currents = currents;
        Ok(())
    }
}

/// `E_1 = tr(D h)` and the one-body Hamiltonian in every spin's Fock matrix.
pub(crate) struct OneBodyTerm;

impl<'a, 's> EnergyTerm<Molecule<'a, 's>> for OneBodyTerm {
    fn matrices(
        &self,
        system: &Molecule<'a, 's>,
        d: &[Matrix],
        fields: &MolecularFields<'s>,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        energies.add(EnergySlot::OneBody, (&fields.charge * system.h).trace().re);
        for s in 0..d.len() {
            matrices.add(s, MatrixSlot::OneBody, system.h.clone());
        }
        Ok(())
    }
}

/// The Hartree energy of the valence charge on the grid and the PAW compensation pairs; the
/// Hartree potential is projected with the local fields, the pairs' matrix is the augmentation.
pub(crate) struct HartreeTerm;

impl<'a, 's> EnergyTerm<Molecule<'a, 's>> for HartreeTerm {
    fn fields(
        &self,
        system: &Molecule<'a, 's>,
        _d: &[Matrix],
        fields: &mut MolecularFields<'s>,
    ) -> Result<()> {
        let n = system.integrals.grid.index.points();
        let rho = fields.rho.as_slice();
        let total = fields.total.as_mut_slice();
        for k in 0..n {
            total[k] = C64::new(rho[k] + rho[n + k], 0.);
        }
        system.poisson.borrow_mut().solve_into(
            &system.integrals.context,
            fields.total.as_slice(),
            fields.hartree.as_mut_slice(),
        )
    }
    fn matrices(
        &self,
        system: &Molecule<'a, 's>,
        d: &[Matrix],
        fields: &MolecularFields<'s>,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let (m, dv) = (integrals.m(), integrals.grid.index.dv());
        energies.add(
            EnergySlot::Hartree,
            0.5 * fields
                .total
                .as_slice()
                .iter()
                .zip(fields.hartree.as_slice().iter())
                .map(|(r, v)| (r * v).re)
                .sum::<f64>()
                * dv,
        );
        let mut augmentation = Matrix::zeros(m, m);
        if let Some(paw) = paw(integrals) {
            let real = fields.charge.map(|z| z.re);
            for (weight, factor) in paw.pairs.iter() {
                let moment = factor.trace_with(&real);
                energies.add(EnergySlot::Hartree, 0.5 * weight * moment * moment);
                factor.add_scaled(&mut augmentation, C64::new(weight * moment, 0.));
            }
        }
        // Added to every spin, zeros included (`x + 0` is `x`).
        for s in 0..d.len() {
            matrices.add(s, MatrixSlot::Augmentation, augmentation.clone());
        }
        Ok(())
    }
}

/// The semilocal or meta-GGA exchange-correlation of the spin densities with the partial core;
/// for complex densities the gauge-invariant kinetic density and its current.
pub(crate) struct XcTerm;

impl<'a, 's> EnergyTerm<Molecule<'a, 's>> for XcTerm {
    fn fields(
        &self,
        system: &Molecule<'a, 's>,
        d: &[Matrix],
        fields: &mut MolecularFields<'s>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let ctx = &integrals.context;
        let _stage = ctx.stage("exchange-correlation");
        let (name, field, orbital_gradients) =
            (system.name, system.field, system.orbital_gradients);
        let n = integrals.grid.index.points();
        let dv = integrals.grid.index.dv();
        let paw = paw(integrals);
        let rho = &mut fields.rho;
        let mut kinetic = orbital_gradients
            .map(|gradient| grid_kinetic(integrals, d, gradient))
            .transpose()?;
        // The valence densities, before the partial core.
        if system.retain {
            fields.valence = Some(ctx.copy_slice(rho.as_slice())?);
        }
        let field_valence = match (field, orbital_gradients) {
            (Some(_), Some(_)) => Some(ctx.copy_slice(rho.as_slice())?),
            _ => None,
        };
        if let Some(paw) = paw {
            add_partial_core(
                paw,
                rho.as_mut_slice(),
                kinetic.as_mut().map(|t| t.as_mut_slice()),
                n,
            );
        }
        // A meta-GGA sees the orbitals' own density gradient, valence by the
        // product rule and the partial core (half per spin) by the grid.
        let mut gradient = orbital_gradients
            .filter(|_| mandacaru_models::functional(name).is_ok_and(|f| f.requires_tau))
            .map(|orbital| grid_density_gradients(integrals, d, orbital))
            .transpose()?;
        if let (Some(gradient), Some(paw)) = (gradient.as_mut(), paw) {
            let mut core = ctx.allocate::<f64>(n)?;
            for axis in 0..3 {
                xc::derivative(
                    &integrals.grid,
                    paw.core.as_slice(),
                    axis,
                    core.as_mut_slice(),
                )?;
                for s in 0..2 {
                    for k in 0..n {
                        gradient.as_mut_slice()[(s * 3 + axis) * n + k] += 0.5 * core.as_slice()[k];
                    }
                }
            }
        }
        // The gauge-invariant kinetic density of complex orbitals: the
        // paramagnetic current j_s = sum_ab Im(D_ba) phi_a grad phi_b (the partial core carries
        // none) and tau~_s = tau_s - |j_s|^2 / (2 n_s), n_s with the core; clamped after, as tau is.
        let mut current = match (system.complex_density, gradient.as_ref(), orbital_gradients) {
            (true, Some(_), Some(orbital)) => Some(grid_currents(integrals, d, orbital)?),
            _ => None,
        };
        if let (Some(a), Some(valence), Some(current), Some(tau)) = (
            field,
            field_valence.as_ref(),
            current.as_mut(),
            kinetic.as_mut(),
        ) {
            add_vector_potential(
                valence.as_slice(),
                a,
                tau.as_mut_slice(),
                current.as_mut_slice(),
                n,
            );
        }
        if let (Some(current), Some(tau)) = (current.as_ref(), kinetic.as_mut()) {
            subtract_current(rho.as_slice(), current.as_slice(), tau.as_mut_slice(), n);
        }
        let relativistic = paw.is_some_and(|p| p.relativistic_exchange)
            && mandacaru_models::functional(name)?
                .semilocal
                .relativistic_exchange();
        let mut terms = match integrals.precision() {
            Precision::Float64 => xc::evaluate_fields_in::<f64>(
                ctx,
                &integrals.grid,
                rho.as_slice(),
                kinetic.as_ref().map(|v| v.as_slice()),
                gradient.as_ref().map(|v| v.as_slice()),
                name,
                relativistic,
            )?,
            // The molecular fields are still float64 buffers: the grid evaluation runs in
            // float32 on narrowed copies and its result is widened back (an island to remove
            // with those buffers).
            Precision::Float32 => {
                let rho32 = narrowed(ctx, rho.as_slice())?;
                let kinetic32 = kinetic
                    .as_ref()
                    .map(|v| narrowed(ctx, v.as_slice()))
                    .transpose()?;
                let gradient32 = gradient
                    .as_ref()
                    .map(|v| narrowed(ctx, v.as_slice()))
                    .transpose()?;
                let single = xc::evaluate_fields_in::<f32>(
                    ctx,
                    &integrals.grid,
                    rho32.as_slice(),
                    kinetic32.as_ref().map(|v| v.as_slice()),
                    gradient32.as_ref().map(|v| v.as_slice()),
                    name,
                    relativistic,
                )?;
                xc::Xc {
                    energy: f64::from(single.energy),
                    potentials: widened(ctx, single.potentials.as_slice())?,
                    tau_potentials: single
                        .tau_potentials
                        .as_ref()
                        .map(|v| widened(ctx, v.as_slice()))
                        .transpose()?,
                    gradient_potentials: single
                        .gradient_potentials
                        .as_ref()
                        .map(|v| widened(ctx, v.as_slice()))
                        .transpose()?,
                }
            }
        };
        // The current's share of the Fock matrix: at fixed tau and j,
        // d tau~ / d n_s = |j_s|^2 / (2 n_s^2) adds v_tau |j|^2 / (2 n^2) to the local potential,
        // and d tau~ / d D_ba through j gives the imaginary-antisymmetric
        // F^j_ab = (i / 2) int (v_tau / n) j . (phi_a grad phi_b - phi_b grad phi_a), assembled in
        // the projection from `weights = (v_tau / 2 n) j`. In a vector potential `A` the kinetic
        // fields move the paramagnetic ones by `A . dj + (A^2 / 2) dn` and `A dn`, so both terms
        // take `u = j - n_s A` (the kinetic current less the field's share of the total density)
        // in place of `j`; without a partial core `u` is the paramagnetic current.
        fields.weights = match (current.as_ref(), terms.tau_potentials.as_ref()) {
            (Some(current), Some(v_tau)) => {
                let mut weights = ctx.allocate::<f64>(product(&[6, n])?)?;
                for s in 0..2 {
                    for k in 0..n {
                        let density = rho.as_slice()[s * n + k];
                        if density <= 0. {
                            continue;
                        }
                        let v = v_tau.as_slice()[s * n + k];
                        let mut j2 = 0.;
                        for axis in 0..3 {
                            let a = field.map_or(0., |field| field[axis]);
                            let j = current.as_slice()[(s * 3 + axis) * n + k] - density * a;
                            j2 += j * j;
                            weights.as_mut_slice()[(s * 3 + axis) * n + k] = 0.5 * v / density * j;
                        }
                        terms.potentials.as_mut_slice()[s * n + k] +=
                            0.5 * v * j2 / (density * density);
                    }
                }
                Some(weights)
            }
            _ => None,
        };
        // The exchange-correlation current: with `A` in the kinetic fields, `tau~_s` moves by
        // `(1 - n_v,s / n_s) j_s . dA` (`j_s` kinetic), so `dE_xc / dA = int v_tau,s (1 - n_v,s /
        // n_s) j_s`; `n_s - n_v,s` is half the partial core, and without one the term is zero.
        if let (Some(current), Some(v_tau), Some(paw)) =
            (current.as_ref(), terms.tau_potentials.as_ref(), paw)
        {
            for (s, out) in fields.xc_current.iter_mut().enumerate() {
                for k in 0..n {
                    let density = rho.as_slice()[s * n + k];
                    let core = 0.5 * paw.core.as_slice()[k];
                    let factor = if density > 0. { core / density } else { 1. };
                    if factor == 0. {
                        continue;
                    }
                    let v = v_tau.as_slice()[s * n + k];
                    for (axis, to) in out.iter_mut().enumerate() {
                        *to += dv * v * factor * current.as_slice()[(s * 3 + axis) * n + k];
                    }
                }
            }
        }
        fields.xc = Some(terms);
        Ok(())
    }
    fn matrices(
        &self,
        _system: &Molecule<'a, 's>,
        _d: &[Matrix],
        fields: &MolecularFields<'s>,
        energies: &mut Energies,
        _matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let terms = fields
            .xc
            .as_ref()
            .ok_or_else(|| crate::invalid("the exchange-correlation fields are missing"))?;
        energies.add(EnergySlot::Xc, terms.energy);
        Ok(())
    }
}

/// The exchange-correlation term frozen about a reference (`crate::dft::FrozenXc`, the real-time
/// Hartree kernel): its potentials are the reference's, its energy the first-order expansion.
pub(crate) struct FrozenXcTerm<'f> {
    pub(crate) frozen: &'f crate::dft::FrozenXc,
}

impl<'a, 's> EnergyTerm<Molecule<'a, 's>> for FrozenXcTerm<'_> {
    fn fields(
        &self,
        system: &Molecule<'a, 's>,
        _d: &[Matrix],
        fields: &mut MolecularFields<'s>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let ctx = &integrals.context;
        let dv = integrals.grid.index.dv();
        if system.retain {
            fields.valence = Some(ctx.copy_slice(fields.rho.as_slice())?);
        }
        let frozen = self.frozen;
        let (v0, n0) = (frozen.potentials.as_slice(), frozen.valence.as_slice());
        let mut energy = 0.;
        for ((v, n), n0) in v0.iter().zip(fields.rho.as_slice()).zip(n0) {
            energy += v * (n - n0);
        }
        fields.xc = Some(xc::Xc {
            energy: frozen.energy + dv * energy,
            potentials: ctx.copy_slice(v0)?,
            tau_potentials: None,
            gradient_potentials: None,
        });
        Ok(())
    }
    fn matrices(
        &self,
        system: &Molecule<'a, 's>,
        d: &[Matrix],
        fields: &MolecularFields<'s>,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        XcTerm.matrices(system, d, fields, energies, matrices)
    }
}

/// The local matrix every spin shares: the projection of the Hartree and exchange-correlation
/// fields, with a meta-GGA's current as its imaginary part.
pub(crate) struct LocalTerm;

impl<'a, 's> EnergyTerm<Molecule<'a, 's>> for LocalTerm {
    fn matrices(
        &self,
        system: &Molecule<'a, 's>,
        d: &[Matrix],
        fields: &MolecularFields<'s>,
        _energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let (m, dv) = (system.integrals.m(), system.integrals.grid.index.dv());
        for s in 0..d.len() {
            let v = Matrix::from_fn(m, m, |a, b| {
                C64::new(
                    fields.sums[s][(a, b)] * dv,
                    fields.currents.get(s).map_or(0., |c| c[(a, b)] * dv),
                )
            });
            matrices.add(s, MatrixSlot::Local, v);
        }
        Ok(())
    }
}

/// The `+U` correction of the shells' occupations (complex on the real-time path), where the
/// integrals carry one.
pub(crate) struct HubbardTerm<'a> {
    pub(crate) hubbard: Option<&'a MolecularHubbard>,
    pub(crate) report: RefCell<Option<Vec<MolecularHubbardReport>>>,
}

impl<'a, 's> EnergyTerm<Molecule<'a, 's>> for HubbardTerm<'_> {
    fn matrices(
        &self,
        system: &Molecule<'a, 's>,
        d: &[Matrix],
        _fields: &MolecularFields<'s>,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let Some(hubbard) = self.hubbard else {
            return Ok(());
        };
        let (ctx, m) = (&system.integrals.context, system.integrals.m());
        if system.complex_density {
            let (energy, delta_focks) = hubbard.evaluate_complex(ctx, d)?;
            for (s, delta) in delta_focks.into_iter().enumerate() {
                matrices.add(s, MatrixSlot::Hubbard, delta);
            }
            energies.add(EnergySlot::Hubbard, energy);
        } else {
            let (energy, delta_focks, report) = hubbard.evaluate(ctx, d)?;
            for (s, delta) in delta_focks.iter().enumerate() {
                matrices.add(
                    s,
                    MatrixSlot::Hubbard,
                    Matrix::from_fn(m, m, |a, b| C64::new(delta[(a, b)], 0.)),
                );
            }
            energies.add(EnergySlot::Hubbard, energy);
            *self.report.borrow_mut() = Some(report);
        }
        Ok(())
    }
}

/// The screened exact exchange of a hybrid: the pair exchange, the frozen-core one-body part and,
/// for an open shell, the spheres' polarization of the semilocal exchange it replaces.
pub(crate) struct ExchangeTerm;

impl<'a, 's> EnergyTerm<Molecule<'a, 's>> for ExchangeTerm {
    fn matrices(
        &self,
        system: &Molecule<'a, 's>,
        d: &[Matrix],
        _fields: &MolecularFields<'s>,
        energies: &mut Energies,
        matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        let Some(screening) = system.screened else {
            return Ok(());
        };
        let (ctx, m) = (&system.integrals.context, system.integrals.m());
        // An open shell's spheres carry the polarization of the short-range semilocal
        // exchange that the hybrid replaces; a restricted density has none.
        let polarization = match screening {
            Screening {
                spin: Some(spin), ..
            } if d.len() == 2 => {
                let (up, down) = (d[0].map(|v| v.re), d[1].map(|v| v.re));
                Some(spin.polarization(ctx, &up, &down)?)
            }
            _ => None,
        };
        let fraction = C64::new(screening.fraction, 0.);
        let spins = if d.len() == 1 { 2. } else { 1. };
        for (s, density) in d.iter().enumerate() {
            let (_, exchange) = scf::jk(&screening.eri, m, density);
            energies.add(
                EnergySlot::ExactExchange,
                -(0.5 * screening.fraction * (density.clone() * &exchange).trace().re * spins),
            );
            matrices.add(s, MatrixSlot::Exchange, -(exchange * fraction));
            if let Some(frozen) = &screening.one_body {
                let frozen = frozen.map(|v| C64::new(v, 0.));
                energies.add(
                    EnergySlot::ExactExchange,
                    -(screening.fraction * (density.clone() * &frozen).trace().re * spins),
                );
                matrices.add(s, MatrixSlot::Exchange, -(frozen * fraction));
            }
            if let Some((_, spheres)) = &polarization {
                matrices.add(
                    s,
                    MatrixSlot::Exchange,
                    -(spheres[s].map(|v| C64::new(v, 0.)) * fraction),
                );
            }
        }
        energies.add(
            EnergySlot::ExactExchange,
            -(screening.fraction * screening.constant),
        );
        if let Some((energy, _)) = &polarization {
            energies.add(EnergySlot::ExactExchange, -(screening.fraction * energy));
        }
        Ok(())
    }
}

/// The PAW constant (the frozen atoms' own energy).
pub(crate) struct ConstantTerm;

impl<'a, 's> EnergyTerm<Molecule<'a, 's>> for ConstantTerm {
    fn matrices(
        &self,
        system: &Molecule<'a, 's>,
        _d: &[Matrix],
        _fields: &MolecularFields<'s>,
        energies: &mut Energies,
        _matrices: &mut Matrices<Matrix>,
    ) -> Result<()> {
        if let Some(paw) = paw(system.integrals) {
            energies.add(EnergySlot::Constant, paw.constant);
        }
        Ok(())
    }
}

fn paw(integrals: &MolecularIntegrals) -> Option<&crate::integrals::PawKohnSham> {
    integrals.corrections.as_ref().and_then(|c| c.dft.as_ref())
}
