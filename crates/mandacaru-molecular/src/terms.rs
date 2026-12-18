//! The molecular mean-field energy as two-stage terms (`models::term`): the one-body
//! Hamiltonian, the Hartree energy (the grid and the PAW pairs), the semilocal or meta-GGA
//! exchange-correlation (with the partial core and the real-time current), the `+U` correction,
//! the screened exact exchange and the PAW constant. The Hartree and exchange-correlation
//! potentials, the kinetic potential and the flux are projected once, by [`Molecule::project`],
//! into the local matrix every spin shares.
//!
//! The evaluation is in the scalar `R` of the integrals: the fields, the potentials, the
//! projections and the energies are `R`. The setup tables (the partial core, the PAW pair
//! leaves, the screened one-body part) are float64 and are rounded once where they meet state
//! data; the `+U` shell algebra and the spheres' polarization functional are float64 (their APIs
//! are) and take the densities widened exactly and give their matrices rounded once.
use crate::dft::{
    add_partial_core, add_vector_potential, grid_currents, grid_densities, grid_density_gradients,
    grid_kinetic, sample_blocks, subtract_current, Screening,
};
use crate::hubbard::{MolecularHubbard, MolecularHubbardReport};
use crate::real::MolecularReal;
use crate::{scf, MolecularIntegrals};
use mandacaru_math::fft::Poisson;
use mandacaru_math::storage::{Precision, RealSamples, SampleBlocks};
use mandacaru_math::{product, Buffer, Context, Result, C64};
use mandacaru_models::term::{Energies, EnergySlot, EnergyTerm, Matrices, MatrixSlot, System};
use mandacaru_models::xc;
use nalgebra::DMatrix;
use num_complex::Complex;
use std::cell::RefCell;
use std::marker::PhantomData;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// A float64 grid field as a float32 one.
fn narrowed(ctx: &Context, values: &[f64]) -> Result<Buffer<f32>> {
    let mut out = ctx.allocate::<f32>(values.len())?;
    for (target, source) in out.as_mut_slice().iter_mut().zip(values) {
        *target = *source as f32;
    }
    Ok(out)
}

/// A float32 grid field as the float64 one.
fn widened(ctx: &Context, values: &[f32]) -> Result<Buffer<f64>> {
    let mut out = ctx.allocate::<f64>(values.len())?;
    for (target, source) in out.as_mut_slice().iter_mut().zip(values) {
        *target = f64::from(*source);
    }
    Ok(out)
}

/// A float64 complex matrix rounded once into the scalar `R`.
fn round_matrix<R: MolecularReal>(matrix: &Matrix) -> Matrix<R> {
    matrix.map(|z| Complex::new(R::constant(z.re), R::constant(z.im)))
}

/// A grid field widened exactly to float64.
fn widen_all<R: MolecularReal>(ctx: &Context, values: &[R]) -> Result<Buffer<f64>> {
    let mut out = ctx.allocate::<f64>(values.len())?;
    for (target, source) in out.as_mut_slice().iter_mut().zip(values) {
        *target = source.widen();
    }
    Ok(out)
}

/// A float64 grid field rounded once into the scalar `R`.
fn round_all<R: MolecularReal>(ctx: &Context, values: &[f64]) -> Result<Buffer<R>> {
    let mut out = ctx.allocate::<R>(values.len())?;
    for (target, source) in out.as_mut_slice().iter_mut().zip(values) {
        *target = R::constant(*source);
    }
    Ok(out)
}

/// What the Hartree term needs of a Poisson solver: the potential of a density on the grid.
pub(crate) trait HartreeSolver<R: MolecularReal> {
    fn solve_into(
        &mut self,
        ctx: &Context,
        rho: &[Complex<R>],
        out: &mut [Complex<R>],
    ) -> Result<()>;
}

impl<R: MolecularReal> HartreeSolver<R> for Poisson<R> {
    fn solve_into(
        &mut self,
        _ctx: &Context,
        rho: &[Complex<R>],
        out: &mut [Complex<R>],
    ) -> Result<()> {
        Poisson::solve_into(self, rho, out)
    }
}

/// The Hartree solver of a calculation's integrals: the solver of the scalar `R`, or, for a
/// float32 molecule held in the float64 type (the bridge, deleted with it), the float32 solver
/// that narrows the density once and widens the potential once.
pub(crate) enum Hartree<R: MolecularReal> {
    Own(Poisson<R>),
    Narrowed(Poisson<f32>),
}

impl<R: MolecularReal> Hartree<R> {
    /// The solver of the integrals' grid: free-space for a molecule, the lattice sum with the
    /// `G = 0` term dropped for the periodic grid of a supercell (the Coulomb the supercell's
    /// two-body integrals are built from).
    pub(crate) fn for_grid(integrals: &MolecularIntegrals<R>) -> Result<Self> {
        let (ctx, grid) = (&integrals.context, &integrals.grid);
        Ok(
            if R::precision() == Precision::Float64 && integrals.precision() == Precision::Float32 {
                Self::Narrowed(if grid.periodic {
                    Poisson::<f32>::periodic(ctx, grid)?
                } else {
                    Poisson::<f32>::isolated(ctx, grid)?
                })
            } else {
                Self::Own(if grid.periodic {
                    Poisson::<R>::periodic(ctx, grid)?
                } else {
                    Poisson::<R>::isolated(ctx, grid)?
                })
            },
        )
    }
}

impl<R: MolecularReal> HartreeSolver<R> for Hartree<R> {
    fn solve_into(
        &mut self,
        ctx: &Context,
        rho: &[Complex<R>],
        out: &mut [Complex<R>],
    ) -> Result<()> {
        match self {
            Self::Own(solver) => solver.solve_into(rho, out),
            Self::Narrowed(solver) => {
                if out.len() != rho.len() {
                    return Err(crate::invalid("Poisson output must match its density"));
                }
                let mut density = ctx.allocate::<Complex<f32>>(rho.len())?;
                let mut potential = ctx.allocate::<Complex<f32>>(rho.len())?;
                for (narrow, wide) in density.as_mut_slice().iter_mut().zip(rho) {
                    *narrow = Complex::new(wide.re.widen() as f32, wide.im.widen() as f32);
                }
                solver.solve_into(density.as_slice(), potential.as_mut_slice())?;
                for (wide, narrow) in out.iter_mut().zip(potential.as_slice()) {
                    *wide = Complex::new(
                        R::constant(f64::from(narrow.re)),
                        R::constant(f64::from(narrow.im)),
                    );
                }
                Ok(())
            }
        }
    }
}

/// One molecular evaluation as the [`System`] of the terms: the integrals, the one-body
/// Hamiltonian and the options of the evaluation; `'s` is the lifetime of the grid scratch the
/// real-time path lends.
pub(crate) struct Molecule<'a, 's, R: MolecularReal = f64> {
    pub(crate) integrals: &'a MolecularIntegrals<R>,
    pub(crate) h: &'a Matrix<R>,
    pub(crate) name: &'a str,
    pub(crate) poisson: RefCell<&'a mut dyn HartreeSolver<R>>,
    pub(crate) orbital_gradients: Option<&'a RealSamples>,
    pub(crate) screened: Option<&'a Screening<R>>,
    pub(crate) retain: bool,
    /// The real-time path reads `Im D`: `+U` on the complex occupations and, for a meta-GGA, the
    /// paramagnetic current of the gauge-invariant kinetic density.
    pub(crate) complex_density: bool,
    /// The velocity gauge's uniform vector potential, which a meta-GGA's kinetic fields carry.
    pub(crate) field: Option<[f64; 3]>,
    pub(crate) scratch: PhantomData<&'s mut [Complex<R>]>,
}

impl<'s, R: MolecularReal> System for Molecule<'_, 's, R> {
    type Real = R;
    type State = [Matrix<R>];
    type Fields = MolecularFields<'s, R>;
    type Matrix = Matrix<R>;
}

/// A grid buffer the caller lends (the real-time path reuses it across evaluations) or the
/// evaluation owns.
pub(crate) enum Grid<'s, R: MolecularReal = f64> {
    Lent(&'s mut [Complex<R>]),
    Owned(Buffer<Complex<R>>),
}

impl<R: MolecularReal> Grid<'_, R> {
    pub(crate) fn as_slice(&self) -> &[Complex<R>] {
        match self {
            Grid::Lent(s) => s,
            Grid::Owned(b) => b.as_slice(),
        }
    }
    fn as_mut_slice(&mut self) -> &mut [Complex<R>] {
        match self {
            Grid::Lent(s) => s,
            Grid::Owned(b) => b.as_mut_slice(),
        }
    }
}

/// The grid fields of a molecular evaluation and their single projection.
pub(crate) struct MolecularFields<'s, R: MolecularReal = f64> {
    /// The valence spin densities, completed with the partial core by [`XcTerm`].
    rho: Buffer<R>,
    /// The total valence charge and its Hartree potential.
    total: Grid<'s, R>,
    pub(crate) hartree: Grid<'s, R>,
    /// The valence densities, kept when the evaluation retains its fields.
    pub(crate) valence: Option<Buffer<R>>,
    pub(crate) xc: Option<xc::Xc<R>>,
    /// The Fock weights `(v_tau / 2 n) u` of a meta-GGA's paramagnetic current.
    weights: Option<Buffer<R>>,
    /// `dE_xc / dA` at fixed `D` per spin (`[spin][axis]`).
    pub(crate) xc_current: [[R; 3]; 2],
    /// `sum_s D_s` (a restricted `D` doubled).
    charge: Matrix<R>,
    /// The local matrix elements of each spin and their antisymmetric current part.
    sums: Vec<DMatrix<R>>,
    currents: Vec<DMatrix<R>>,
}

impl<'s, R: MolecularReal> MolecularFields<'s, R> {
    pub(crate) fn new(
        integrals: &MolecularIntegrals<R>,
        d: &[Matrix<R>],
        scratch: Option<(&'s mut [Complex<R>], &'s mut [Complex<R>])>,
    ) -> Result<Self> {
        let ctx = &integrals.context;
        let (m, n) = (integrals.m(), integrals.grid.index.points());
        let rho = grid_densities(integrals, d)?;
        let (total, hartree) = match scratch {
            Some((t, h)) => (Grid::Lent(t), Grid::Lent(h)),
            None => (
                Grid::Owned(ctx.allocate::<Complex<R>>(n)?),
                Grid::Owned(ctx.allocate::<Complex<R>>(n)?),
            ),
        };
        // The charge matrix `sum_s D_s` (a restricted `D` stands for two equal spins) is what the
        // one-body energy and every pair leaf contract. It is formed once and contracted once, so
        // a restricted evaluation of `(D_up + D_dn) / 2` and a two-spin evaluation of `(D_up,
        // D_dn)` sum the same numbers in the same order (a leaf's moment cancels to 1e-13 of its
        // terms, and the spinor functionals' restricted evaluation of the charge met the
        // unrestricted one at 50 ulp of the total through the two orders). Scaling by two is
        // exact, so a restricted state is bit for bit what it was.
        let mut charge = Matrix::<R>::zeros(m, m);
        for density in d {
            charge += density;
        }
        if d.len() == 1 {
            charge *= Complex::new(R::constant(2.), R::ZERO);
        }
        Ok(Self {
            rho,
            total,
            hartree,
            valence: None,
            xc: None,
            weights: None,
            xc_current: [[R::ZERO; 3]; 2],
            charge,
            sums: vec![],
            currents: vec![],
        })
    }
}

impl<R: MolecularReal> Molecule<'_, '_, R> {
    /// Projects the shared local fields once: the Hartree and exchange-correlation potentials,
    /// a meta-GGA's kinetic potential and flux, and its current weights. The matrix elements
    /// accumulate over point blocks in the scalar of the calculation; each `(a, b)` sum runs over
    /// the points in ascending order.
    pub(crate) fn project(&self, d: &[Matrix<R>], fields: &mut MolecularFields<R>) -> Result<()> {
        let integrals = self.integrals;
        let ctx = &integrals.context;
        let (m, n) = (integrals.m(), integrals.grid.index.points());
        let terms = fields
            .xc
            .as_ref()
            .ok_or_else(|| crate::invalid("the local projection has no exchange-correlation"))?;
        let hartree_slice = fields.hartree.as_slice();
        let weights = fields.weights.as_ref();
        let mut sums = vec![DMatrix::<R>::zeros(m, m); d.len()];
        let mut currents =
            vec![DMatrix::<R>::zeros(m, m); if weights.is_some() { d.len() } else { 0 }];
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
                                let mut dot = R::ZERO;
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
                                let dot = next.next().unwrap_or(R::ZERO);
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
            let mut orbitals =
                SampleBlocks::<R>::new_in(ctx, &integrals.orthonormal_samples, m, n)?;
            let mut slopes = self
                .orbital_gradients
                .map(|gradients| SampleBlocks::<R>::new_in(ctx, gradients, 3 * m, n))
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
                                    R::constant(0.5)
                                        * tau.as_slice()[s * n + k]
                                        * (0..3)
                                            .map(|axis| {
                                                gradient[(axis * m + a) * w + i]
                                                    * gradient[(axis * m + b) * w + i]
                                            })
                                            .sum::<R>()
                                } else {
                                    R::ZERO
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
                                        .sum::<R>()
                                } else {
                                    R::ZERO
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
                                let mut value = R::ZERO;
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

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for OneBodyTerm {
    fn matrices(
        &self,
        system: &Molecule<'a, 's, R>,
        d: &[Matrix<R>],
        fields: &MolecularFields<'s, R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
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

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for HartreeTerm {
    fn fields(
        &self,
        system: &Molecule<'a, 's, R>,
        _d: &[Matrix<R>],
        fields: &mut MolecularFields<'s, R>,
    ) -> Result<()> {
        let n = system.integrals.grid.index.points();
        let rho = fields.rho.as_slice();
        let total = fields.total.as_mut_slice();
        for k in 0..n {
            total[k] = Complex::new(rho[k] + rho[n + k], R::ZERO);
        }
        system.poisson.borrow_mut().solve_into(
            &system.integrals.context,
            fields.total.as_slice(),
            fields.hartree.as_mut_slice(),
        )
    }
    fn matrices(
        &self,
        system: &Molecule<'a, 's, R>,
        d: &[Matrix<R>],
        fields: &MolecularFields<'s, R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let (m, dv) = (integrals.m(), R::constant(integrals.grid.index.dv()));
        energies.add(
            EnergySlot::Hartree,
            R::constant(0.5)
                * fields
                    .total
                    .as_slice()
                    .iter()
                    .zip(fields.hartree.as_slice().iter())
                    .map(|(r, v)| (r * v).re)
                    .sum::<R>()
                * dv,
        );
        let mut augmentation = Matrix::zeros(m, m);
        if let Some(paw) = paw(integrals) {
            let real = fields.charge.map(|z| z.re.widen());
            for (weight, factor) in paw.pairs.iter() {
                let moment = factor.trace_with(&real);
                energies.add(
                    EnergySlot::Hartree,
                    R::constant(0.5 * weight * moment * moment),
                );
                factor.add_scaled(&mut augmentation, C64::new(weight * moment, 0.));
            }
        }
        // Added to every spin, zeros included (`x + 0` is `x`).
        let augmentation = round_matrix::<R>(&augmentation);
        for s in 0..d.len() {
            matrices.add(s, MatrixSlot::Augmentation, augmentation.clone());
        }
        Ok(())
    }
}

/// The semilocal or meta-GGA exchange-correlation of the spin densities with the partial core;
/// for complex densities the gauge-invariant kinetic density and its current.
pub(crate) struct XcTerm;

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for XcTerm {
    fn fields(
        &self,
        system: &Molecule<'a, 's, R>,
        d: &[Matrix<R>],
        fields: &mut MolecularFields<'s, R>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let ctx = &integrals.context;
        let _stage = ctx.stage("exchange-correlation");
        let (name, field, orbital_gradients) =
            (system.name, system.field, system.orbital_gradients);
        let n = integrals.grid.index.points();
        let dv = R::constant(integrals.grid.index.dv());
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
                        gradient.as_mut_slice()[(s * 3 + axis) * n + k] +=
                            R::constant(0.5 * core.as_slice()[k]);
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
        let mut terms = if R::precision() == Precision::Float64
            && integrals.precision() == Precision::Float32
        {
            // A float32 molecule held in the float64 type (the bridge): the grid evaluation runs
            // in float32 on narrowed copies and its result is widened back (deleted with the
            // bridge).
            let narrow = |values: &[R]| -> Result<Buffer<f32>> {
                narrowed(ctx, widen_all(ctx, values)?.as_slice())
            };
            let rho32 = narrow(rho.as_slice())?;
            let kinetic32 = kinetic.as_ref().map(|v| narrow(v.as_slice())).transpose()?;
            let gradient32 = gradient
                .as_ref()
                .map(|v| narrow(v.as_slice()))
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
            let back = |values: &Buffer<f32>| -> Result<Buffer<R>> {
                round_all(ctx, widened(ctx, values.as_slice())?.as_slice())
            };
            xc::Xc {
                energy: R::constant(f64::from(single.energy)),
                potentials: back(&single.potentials)?,
                tau_potentials: single.tau_potentials.as_ref().map(&back).transpose()?,
                gradient_potentials: single.gradient_potentials.as_ref().map(&back).transpose()?,
            }
        } else {
            xc::evaluate_fields_in::<R>(
                ctx,
                &integrals.grid,
                rho.as_slice(),
                kinetic.as_ref().map(|v| v.as_slice()),
                gradient.as_ref().map(|v| v.as_slice()),
                name,
                relativistic,
            )?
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
                let mut weights = ctx.allocate::<R>(product(&[6, n])?)?;
                for s in 0..2 {
                    for k in 0..n {
                        let density = rho.as_slice()[s * n + k];
                        if !(density > R::ZERO) {
                            continue;
                        }
                        let v = v_tau.as_slice()[s * n + k];
                        let mut j2 = R::ZERO;
                        for axis in 0..3 {
                            let a = field.map_or(R::ZERO, |field| R::constant(field[axis]));
                            let j = current.as_slice()[(s * 3 + axis) * n + k] - density * a;
                            j2 += j * j;
                            weights.as_mut_slice()[(s * 3 + axis) * n + k] =
                                R::constant(0.5) * v / density * j;
                        }
                        terms.potentials.as_mut_slice()[s * n + k] +=
                            R::constant(0.5) * v * j2 / (density * density);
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
                    let core = R::constant(0.5 * paw.core.as_slice()[k]);
                    let factor = if density > R::ZERO {
                        core / density
                    } else {
                        R::ONE
                    };
                    if factor == R::ZERO {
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
        _system: &Molecule<'a, 's, R>,
        _d: &[Matrix<R>],
        fields: &MolecularFields<'s, R>,
        energies: &mut Energies<R>,
        _matrices: &mut Matrices<Matrix<R>>,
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
pub(crate) struct FrozenXcTerm<'f, R: MolecularReal = f64> {
    pub(crate) frozen: &'f crate::dft::FrozenXc<R>,
}

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for FrozenXcTerm<'_, R> {
    fn fields(
        &self,
        system: &Molecule<'a, 's, R>,
        _d: &[Matrix<R>],
        fields: &mut MolecularFields<'s, R>,
    ) -> Result<()> {
        let integrals = system.integrals;
        let ctx = &integrals.context;
        let dv = R::constant(integrals.grid.index.dv());
        if system.retain {
            fields.valence = Some(ctx.copy_slice(fields.rho.as_slice())?);
        }
        let frozen = self.frozen;
        let (v0, n0) = (frozen.potentials.as_slice(), frozen.valence.as_slice());
        let mut energy = R::ZERO;
        for ((v, n), n0) in v0.iter().zip(fields.rho.as_slice()).zip(n0) {
            energy += *v * (*n - *n0);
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
        system: &Molecule<'a, 's, R>,
        d: &[Matrix<R>],
        fields: &MolecularFields<'s, R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        XcTerm.matrices(system, d, fields, energies, matrices)
    }
}

/// The local matrix every spin shares: the projection of the Hartree and exchange-correlation
/// fields, with a meta-GGA's current as its imaginary part.
pub(crate) struct LocalTerm;

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for LocalTerm {
    fn matrices(
        &self,
        system: &Molecule<'a, 's, R>,
        d: &[Matrix<R>],
        fields: &MolecularFields<'s, R>,
        _energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        let m = system.integrals.m();
        let dv = R::constant(system.integrals.grid.index.dv());
        for s in 0..d.len() {
            let v = Matrix::<R>::from_fn(m, m, |a, b| {
                Complex::new(
                    fields.sums[s][(a, b)] * dv,
                    fields.currents.get(s).map_or(R::ZERO, |c| c[(a, b)] * dv),
                )
            });
            matrices.add(s, MatrixSlot::Local, v);
        }
        Ok(())
    }
}

/// The `+U` correction of the shells' occupations (complex on the real-time path), where the
/// integrals carry one. The shell algebra runs in the arithmetic `R` of the run, on the shells'
/// projectors rounded once.
pub(crate) struct HubbardTerm<'a> {
    pub(crate) hubbard: Option<&'a MolecularHubbard>,
    pub(crate) report: RefCell<Option<Vec<MolecularHubbardReport>>>,
}

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for HubbardTerm<'_> {
    fn matrices(
        &self,
        system: &Molecule<'a, 's, R>,
        d: &[Matrix<R>],
        _fields: &MolecularFields<'s, R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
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
                    Matrix::<R>::from_fn(m, m, |a, b| Complex::new(delta[(a, b)], R::ZERO)),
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

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for ExchangeTerm {
    fn matrices(
        &self,
        system: &Molecule<'a, 's, R>,
        d: &[Matrix<R>],
        _fields: &MolecularFields<'s, R>,
        energies: &mut Energies<R>,
        matrices: &mut Matrices<Matrix<R>>,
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
                let (up, down) = (d[0].map(|v| v.re.widen()), d[1].map(|v| v.re.widen()));
                Some(spin.polarization(ctx, &up, &down)?)
            }
            _ => None,
        };
        let fraction = Complex::new(R::constant(screening.fraction), R::ZERO);
        let spins = R::constant(if d.len() == 1 { 2. } else { 1. });
        let half_fraction = R::constant(0.5 * screening.fraction);
        let whole_fraction = R::constant(screening.fraction);
        for (s, density) in d.iter().enumerate() {
            let (_, exchange) = scf::jk(&screening.eri, m, density);
            energies.add(
                EnergySlot::ExactExchange,
                -(half_fraction * (density.clone() * &exchange).trace().re * spins),
            );
            matrices.add(s, MatrixSlot::Exchange, -(exchange * fraction));
            if let Some(frozen) = &screening.one_body {
                let frozen = frozen.map(|v| Complex::new(R::constant(v), R::ZERO));
                energies.add(
                    EnergySlot::ExactExchange,
                    -(whole_fraction * (density.clone() * &frozen).trace().re * spins),
                );
                matrices.add(s, MatrixSlot::Exchange, -(frozen * fraction));
            }
            if let Some((_, spheres)) = &polarization {
                matrices.add(
                    s,
                    MatrixSlot::Exchange,
                    -(spheres[s].map(|v| Complex::new(R::constant(v), R::ZERO)) * fraction),
                );
            }
        }
        energies.add(
            EnergySlot::ExactExchange,
            -R::constant(screening.fraction * screening.constant),
        );
        if let Some((energy, _)) = &polarization {
            energies.add(
                EnergySlot::ExactExchange,
                -R::constant(screening.fraction * energy),
            );
        }
        Ok(())
    }
}

/// The PAW constant (the frozen atoms' own energy).
pub(crate) struct ConstantTerm;

impl<'a, 's, R: MolecularReal> EnergyTerm<Molecule<'a, 's, R>> for ConstantTerm {
    fn matrices(
        &self,
        system: &Molecule<'a, 's, R>,
        _d: &[Matrix<R>],
        _fields: &MolecularFields<'s, R>,
        energies: &mut Energies<R>,
        _matrices: &mut Matrices<Matrix<R>>,
    ) -> Result<()> {
        if let Some(paw) = paw(system.integrals) {
            energies.add(EnergySlot::Constant, R::constant(paw.constant));
        }
        Ok(())
    }
}

fn paw<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Option<&crate::integrals::PawKohnSham> {
    integrals.corrections.as_ref().and_then(|c| c.dft.as_ref())
}
