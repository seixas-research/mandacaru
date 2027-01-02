//! The nuclear gradient of a general fixed density in the PAW-LCAO Hartree-Fock model
//! ([`FixedDensities`]): the grid parts (kinetic, external and overlap motion of the basis
//! functions, the Hartree and compensation potentials of every Coulomb form) here, the sphere and
//! projection parts in `molecular::paw::gradient::densities`.
//!
//! The molecule's contraction is carried out in the scalar of the calculation; the PAW-LCAO
//! supercell's, whose engine is float64, is reached through the float64 entry points only.
use super::{grid, nuclear_gradient};
use crate::forces::Gradient;
use crate::real::MolecularReal;
use crate::{
    integrals::laplacian_of, invalid, variational_gradient::FixedDensities, MolecularIntegrals,
};
use crate::{paw::gradient::Increment, paw::gradient::Occupied, paw::gradient::PreparedTerms};
use mandacaru_math::fft::Poisson;
use mandacaru_math::gemm::{multiply, MatrixMut, MatrixRef};
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::storage::SampleBlocks;
use mandacaru_math::{product, Buffer, Level, Result};
use nalgebra::DMatrix;

/// What one lane of the form loop holds: its block reader of the basis samples, the scratch of
/// a block's products, the density of the form on the grid and a solver of its own.
struct FormLane<'a, R: MolecularReal> {
    samples: SampleBlocks<'a, R>,
    scratch: Buffer<R>,
    rho: Buffer<R>,
    poisson: Poisson<R>,
}

/// What a form leaves for the ordered sums: its increment of the PAW terms, its potential on the
/// grid (`lambda` included) and the matrix `G` of its action on the frame.
struct FormResult<R: MolecularReal> {
    increment: Increment<R>,
    potential: Vec<R>,
    g: DMatrix<R>,
}

/// `rows[k] += weights[k] * action[k]`: one frame orbital's row of a form's action on a block of
/// points, added to the sum over the forms (the one expression of the serial and the lane route).
fn accumulate<R: MolecularReal>(rows: &mut [R], weights: &[R], action: &[R]) {
    for ((t, w), a) in rows.iter_mut().zip(weights).zip(action) {
        *t += *w * *a;
    }
}

/// `out[..width, ..] = chi[..width, ..] right` for a block of `width` grid points held in the
/// first rows of columns of stride `stride` (`chi` and `out` both), by the threaded product.
fn block_product<R: MolecularReal>(
    chi: &[R],
    stride: usize,
    width: usize,
    right: &DMatrix<R>,
    out: &mut [R],
) -> Result<()> {
    multiply(
        MatrixRef {
            values: chi,
            rows: width,
            columns: right.nrows(),
            leading: stride,
        },
        MatrixRef {
            values: right.as_slice(),
            rows: right.nrows(),
            columns: right.ncols(),
            leading: right.nrows(),
        },
        MatrixMut {
            values: out,
            rows: width,
            columns: right.ncols(),
            leading: stride,
        },
        R::ONE,
        R::ZERO,
    )
}

/// Eigen-decomposition of a symmetric matrix into pseudo-orbitals: `weight` (or `w_weight`) the
/// eigenvalue, those below `1e-14` of the largest dropped (forty-five rounding units where the
/// scalar's own unit is wider than that).
fn pseudo<R: MolecularReal>(matrix: &DMatrix<R>, energy_role: bool) -> Result<Vec<Occupied<R>>> {
    let (values, vectors) = real_eigen((matrix + matrix.transpose()) * R::constant(0.5))?;
    let largest = values.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
    let floor = R::constant(1e-14).larger(R::EPS * R::constant(45.));
    Ok(values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.mag() > floor * largest)
        .map(|(j, &v)| Occupied {
            spin: 0,
            weight: if energy_role { R::ZERO } else { v },
            energy: R::ZERO,
            w_weight: if energy_role { v } else { R::ZERO },
            ao: vectors.column(j).iter().copied().collect(),
        })
        .collect())
}

/// The pseudo-orbitals whose grid values are held at once.
const ORBITAL_BLOCK: usize = 8;

/// The part of [`MolecularIntegrals::fixed_density_gradient`] that depends on the model and the
/// geometry alone ([`MolecularIntegrals::prepare_fixed_density`]): the projections, the multipole
/// coupling and, built the first time a density asks for them, the derivative samples of the
/// projections, the pair integrals of the local-potential spheres and the electrostatic and ionic
/// quadrature sums, and the gradient of every compensation field against the basis pair density
/// (`O(atoms m^2 + multipoles m^2)` numbers, no array on the grid). A route that contracts many
/// densities of one model at one geometry (the device force) prepares once and applies per
/// density; applied to another model or geometry it is refused by name.
pub struct PreparedFixedDensity<R: MolecularReal = f64> {
    /// Molecular PAW-LCAO prepared terms (`None` for a PAW-LCAO supercell).
    terms: Option<PreparedTerms<R>>,
    /// PAW-LCAO supercell prepared crystal data (`None` for a molecule).
    supercell: Option<crate::periodic::paw::PreparedSupercell<R>>,
}

impl<R: MolecularReal> PreparedFixedDensity<R> {
    /// The bytes held now (the parts built by the densities applied so far).
    pub fn bytes(&self) -> usize {
        self.terms.as_ref().map_or(0, PreparedTerms::bytes)
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// `sum D_ab d<chi_a|v|chi_b>/dR` from the motion of the basis functions through the fixed
    /// grid function `v` (Hartree per Bohr, three per atom): the basis-motion derivative of a
    /// one-body grid operator, the same contraction as the external potential's. The function
    /// is tabulated in float64 and rounded where it meets the orbitals; the contraction is `R`.
    pub(crate) fn grid_operator_gradient(&self, d: &DMatrix<R>, v: &[f64]) -> Result<Vec<R>> {
        let n = self.grid.index.points();
        if d.shape() != (self.m(), self.m()) || v.len() != n {
            return Err(invalid(
                "a grid operator gradient needs a basis density and a grid function",
            ));
        }
        self.context.run(|| {
            let occupied = pseudo(d, false)?;
            let psi = self.on_grid(&occupied)?;
            let zeros = self.context.allocate::<R>(n)?;
            let points = grid::points(self)?;
            Ok(grid::contract_combined(
                self,
                &occupied,
                points.as_slice(),
                grid::CombinedInputs {
                    psi: psi.as_slice(),
                    external: v,
                    hartree: zeros.as_slice(),
                    xc: None,
                    coulomb: zeros.as_slice(),
                    kinetic: None,
                    xc_gradient: None,
                    xc_tau: None,
                },
            )
            .external)
        })
    }
}

impl<R: MolecularReal + mandacaru_periodic::solver::Solvable> MolecularIntegrals<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The derivative (three per atom, Hartree per Bohr) of the energy-weighted density's own
    /// term of [`Self::fixed_density_gradient`] on a PAW-LCAO supercell, whose engine names no
    /// terms: its zero-density gradient is the ion-ion part, which the difference of the gradient
    /// of `weighted` and the gradient of the zero densities removes.
    pub(crate) fn supercell_weighted_density_gradient(
        &self,
        weighted: &DMatrix<R>,
    ) -> Result<Vec<R>> {
        let m = self.m();
        let only = |weighted: DMatrix<R>| FixedDensities {
            one: DMatrix::zeros(m, m),
            weighted,
            frame: DMatrix::zeros(m, 0),
            two: Vec::new(),
            cluster_frame: None,
        };
        let (moved, rest) = if self.has_spin_orbit() {
            let zero_so = DMatrix::<num_complex::Complex<R>>::zeros(2 * m, 2 * m);
            (
                crate::periodic::paw::spinor_fixed_density_gradient(
                    self,
                    &only(weighted.clone()),
                    &zero_so,
                )?,
                crate::periodic::paw::spinor_fixed_density_gradient(
                    self,
                    &only(DMatrix::zeros(m, m)),
                    &zero_so,
                )?,
            )
        } else {
            (
                crate::periodic::paw::fixed_density_gradient(self, &only(weighted.clone()))?,
                crate::periodic::paw::fixed_density_gradient(self, &only(DMatrix::zeros(m, m)))?,
            )
        };
        Ok(moved
            .total
            .as_slice()
            .iter()
            .zip(rest.total.as_slice())
            .map(|(moved, rest)| *moved - *rest)
            .collect())
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// Analytic crystal stress per primitive cell at fixed raw-AO densities on a PAW-LCAO
    /// supercell.
    pub fn fixed_density_stress(
        &self,
        densities: &FixedDensities<R>,
    ) -> Result<crate::periodic::paw::SupercellStress<R>> {
        self.fixed_density_stress_prepared(&self.prepare_fixed_density()?, densities)
    }

    /// [`Self::fixed_density_stress`] with the model- and geometry-dependent part prepared once.
    pub fn fixed_density_stress_prepared(
        &self,
        prepared: &PreparedFixedDensity<R>,
        densities: &FixedDensities<R>,
    ) -> Result<crate::periodic::paw::SupercellStress<R>> {
        let Some(supercell) = prepared.supercell.as_ref() else {
            return Err(mandacaru_math::Error::Unsupported(
                "analytic crystal stress is only implemented for a PAW-LCAO supercell".into(),
            ));
        };
        if self.kind() != crate::periodic::paw::HamiltonianKind::PawSupercell {
            return Err(invalid(
                "a prepared fixed-density stress belongs to another model: prepare it again for this one",
            ));
        }
        R::supercell_fixed_density_stress(self, supercell, densities)
    }

    /// What [`Self::fixed_density_gradient_prepared`] takes from the model and the geometry.
    pub fn prepare_fixed_density(&self) -> Result<PreparedFixedDensity<R>> {
        if self.atomic.is_some() {
            return Ok(PreparedFixedDensity {
                terms: None,
                supercell: None,
            });
        }
        if self.kind() == crate::periodic::paw::HamiltonianKind::PawSupercell {
            return Ok(PreparedFixedDensity {
                terms: None,
                supercell: Some(R::prepare_supercell(self)?),
            });
        }
        Ok(PreparedFixedDensity {
            terms: Some(self.prepare_molecule_terms()?),
            supercell: None,
        })
    }

    /// `d/dR [sum P h + 1/2 sum_k lambda_k B(X_k, X_k) - (W . S)] + d E_nn / dR` at fixed raw-AO
    /// densities, Hartree per Bohr: the explicit derivative of the PAW-LCAO Hartree-Fock model's
    /// energy of these densities, the overlap term `-tr[W dS]` included, in the scalar of the
    /// calculation (the molecule's contraction is the scalar's own; the supercell's crosses
    /// [`MolecularReal::supercell_fixed_density_gradient`]).
    pub fn fixed_density_gradient(&self, densities: &FixedDensities<R>) -> Result<Gradient<R>> {
        self.fixed_density_gradient_prepared(&self.prepare_fixed_density()?, densities)
    }

    /// [`Self::fixed_density_gradient`] with the model- and geometry-dependent part prepared once
    /// ([`Self::prepare_fixed_density`]); `prepared` of another model or geometry is refused.
    pub fn fixed_density_gradient_prepared(
        &self,
        prepared: &PreparedFixedDensity<R>,
        densities: &FixedDensities<R>,
    ) -> Result<Gradient<R>> {
        if self.atomic.is_some() {
            if let Some(setup) = self
                .paw_setup
                .as_ref()
                .filter(|_| self.corrections.is_some())
            {
                return crate::paw::gradient::atomic_paw_fixed_density_gradient(
                    setup, self, densities,
                );
            }
            return self.atomic_fixed_density_gradient(densities);
        }
        if let Some(supercell) = prepared.supercell.as_ref() {
            if self.kind() != crate::periodic::paw::HamiltonianKind::PawSupercell {
                return Err(invalid(
                    "a prepared fixed-density gradient belongs to another model: prepare it again for this one",
                ));
            }
            return R::supercell_fixed_density_gradient(self, supercell, densities);
        }
        let Some(held) = prepared.terms.as_ref() else {
            return Err(invalid(
                "a prepared fixed-density gradient belongs to another model: prepare it again for this one",
            ));
        };
        if self.kind() == crate::periodic::paw::HamiltonianKind::PawSupercell {
            return Err(invalid(
                "a prepared fixed-density gradient belongs to another model: prepare it again for this one",
            ));
        }
        self.molecule_fixed_density_gradient(held, densities)
    }

    /// The model- and geometry-dependent part of the molecule's fixed-density gradient.
    pub(crate) fn prepare_molecule_terms(&self) -> Result<PreparedTerms<R>> {
        let setup = self.paw_setup.as_ref().ok_or_else(|| {
            invalid("the analytic variational force needs a PAW-LCAO setup; the all-electron basis has none")
        })?;
        self.context.run(|| setup.prepare_terms(self))
    }

    /// The derivative (three per atom, Hartree per Bohr) of the energy-weighted density's own
    /// term of [`MolecularIntegrals::fixed_density_gradient`], `-tr[W dS]` (the grid Pulay term
    /// and the projector overlap term of `weighted`): the gradient is affine in the densities, so
    /// this is the gradient of `weighted` alone less that of the zero densities (the nuclear
    /// repulsion), taken from the two named terms rather than as a difference of two gradients.
    /// The PAW-LCAO supercell's is the supercell engine's
    /// ([`MolecularReal::supercell_weighted_density_gradient`]).
    pub(crate) fn weighted_density_gradient(&self, weighted: &DMatrix<R>) -> Result<Vec<R>> {
        if self.kind() == crate::periodic::paw::HamiltonianKind::PawSupercell {
            return R::supercell_weighted_density_gradient(self, weighted);
        }
        if self.atomic.is_some() {
            if let Some(setup) = self
                .paw_setup
                .as_ref()
                .filter(|_| self.corrections.is_some())
            {
                return crate::paw::gradient::atomic_paw_weighted_density_gradient(
                    setup, self, weighted,
                );
            }
            return self.atomic_weighted_density_gradient(weighted);
        }
        let m = self.m();
        let held = self.prepare_molecule_terms()?;
        let moved = self.molecule_fixed_density_gradient(
            &held,
            &FixedDensities {
                one: DMatrix::zeros(m, m),
                weighted: weighted.clone(),
                frame: DMatrix::zeros(m, 0),
                two: Vec::new(),
                cluster_frame: None,
            },
        )?;
        let mut out = vec![R::ZERO; 3 * self.geometry.numbers().len()];
        for (name, values) in &moved.terms {
            if matches!(*name, "pulay_grid/basis" | "pulay_projector/projection") {
                for (o, v) in out.iter_mut().zip(values.as_slice()) {
                    *o += *v;
                }
            }
        }
        Ok(out)
    }

    /// The fixed-density gradient of the PAW-LCAO molecule, in the scalar of the calculation:
    /// the orbitals, the grid fields, the actions and the sums are `R`; the setup's tables are
    /// the float64 tables rounded once where they meet the densities.
    pub(crate) fn molecule_fixed_density_gradient(
        &self,
        held: &PreparedTerms<R>,
        densities: &FixedDensities<R>,
    ) -> Result<Gradient<R>> {
        let setup = self.paw_setup.as_ref().ok_or_else(|| {
            invalid("the analytic variational force needs a PAW-LCAO setup; the all-electron basis has none")
        })?;
        let corrections = self
            .corrections
            .as_ref()
            .ok_or_else(|| invalid("the analytic variational force needs the PAW corrections"))?;
        let m = self.m();
        let r = densities.frame.ncols();
        if densities.one.shape() != (m, m)
            || densities.weighted.shape() != (m, m)
            || densities.frame.nrows() != m
            || densities
                .two
                .iter()
                .any(|f| f.orbitals() != r || f.u.shape() != f.v.shape())
        {
            return Err(invalid("fixed densities must match the basis"));
        }
        let word = std::mem::size_of::<R>();
        self.context.run(|| {
            let ctx = &self.context;
            let n = self.grid.index.points();
            let atoms = self.geometry.numbers().len();
            let mut occupied = pseudo(&densities.one, false)?;
            let count = occupied.len();
            occupied.extend(pseudo(&densities.weighted, true)?);
            let nocc = occupied.len();
            let _memory = ctx.reserve(product(&[
                2 * ORBITAL_BLOCK.min(nocc.max(1)) + r + 8,
                n,
                word,
            ])?)?;
            let mut rho_one = ctx.allocate::<R>(n)?;
            let zeros = ctx.allocate::<R>(n)?;
            let blocks_stage = ctx.stage("fixed density orbital blocks");
            let points = grid::points(self)?;
            // The pseudo-orbitals in blocks: their kinetic, external and Pulay contractions are sums
            // over orbitals, so one block's grid values and kinetic rows are all that is held.
            let mut kinetic_total = vec![R::ZERO; 3 * atoms];
            let mut external_total = vec![R::ZERO; 3 * atoms];
            let mut pulay_total = vec![R::ZERO; 3 * atoms];
            for first in (0..nocc).step_by(ORBITAL_BLOCK) {
                let block = &occupied[first..(first + ORBITAL_BLOCK).min(nocc)];
                let psi = self.on_grid(block)?;
                let mut kinetic = ctx.allocate::<R>(product(&[block.len(), n])?)?;
                for (i, o) in block.iter().enumerate().take(count.saturating_sub(first)) {
                    let row = &psi.as_slice()[i * n..(i + 1) * n];
                    for (x, p) in rho_one.as_mut_slice().iter_mut().zip(row) {
                        *x += o.weight * *p * *p;
                    }
                    let lap = laplacian_of(ctx, &self.grid, &self.kinetic_method, row)?;
                    for (k, v) in lap.as_slice().iter().enumerate() {
                        kinetic.as_mut_slice()[i * n + k] = R::constant(-0.5) * *v;
                    }
                }
                let combined = grid::contract_combined(
                    self,
                    block,
                    points.as_slice(),
                    grid::CombinedInputs {
                        psi: psi.as_slice(),
                        external: corrections.external.as_slice(),
                        hartree: zeros.as_slice(),
                        xc: None,
                        coulomb: zeros.as_slice(),
                        kinetic: Some(kinetic.as_slice()),
                        xc_gradient: None,
                        xc_tau: None,
                    },
                );
                for (total, part) in [
                    (&mut kinetic_total, combined.kinetic.as_deref()),
                    (&mut external_total, Some(combined.external.as_slice())),
                    (&mut pulay_total, Some(combined.pulay.as_slice())),
                ] {
                    for (t, v) in total.iter_mut().zip(part.unwrap_or(&[])) {
                        *t += *v;
                    }
                }
            }
            drop(zeros);
            drop(blocks_stage);
            let mut terms: Vec<(&'static str, Vec<R>)> = vec![
                ("kinetic/basis", kinetic_total),
                ("external/basis", external_total),
                ("pulay_grid/basis", pulay_total),
            ];
            // The forms, one at a time (its density, its potential and its action on the frame), so
            // no `forms x grid` array exists, and from the stored basis samples one block of points
            // at a time, so neither the basis nor the frame orbitals ever exist on the whole grid.
            // A form is `S = sym(U V^T)` over the frame `F`: its density is
            // `rho(i) = sum_ab X_ab chi_a(i) chi_b(i)` with `X = F S F^T` (the form's atomic-orbital
            // matrix) and its action on frame orbital `p` is `U(i) sum_b chi_b(i) G_bp`, `G = F S`.
            let frame: Vec<Occupied<R>> = (0..r)
                .map(|p| Occupied {
                    spin: 0,
                    weight: R::ONE,
                    energy: R::ZERO,
                    w_weight: R::ZERO,
                    ao: densities.frame.column(p).iter().copied().collect(),
                })
                .collect();
            let stage = ctx.stage("fixed density PAW terms");
            let mut paw = setup.form_terms(
                self,
                held,
                &occupied[..count],
                rho_one.as_slice(),
                &densities.weighted,
                &densities.frame,
            )?;
            drop(stage);
            // tau_p = sum_k lambda_k U_k sum_q x_pq phi_q, U_k = V_H[rho_k] + the compensation potential.
            let mut tau = ctx.allocate::<R>(product(&[r.max(1), n])?)?;
            let stride = n.min(SampleBlocks::<f64>::BLOCK);
            let blocks = n.div_ceil(stride.max(1));
            let stage = ctx.stage("fixed density forms");
            let solver = Poisson::<R>::isolated(ctx, &self.grid)?;
            // A form's density, solve and potential are one serial computation that reads the
            // shared terms and changes none, so the forms of a window run side by side, one per
            // lane. Their sums are then formed in the order of the forms, as the serial loop
            // forms them, so the bits do not depend on the lane count. A lane holds a block
            // reader, its scratch, the density and a solver of its own, and while it forms a
            // result it holds that form's matrices (`task`: the atomic-orbital matrix and its
            // products, the frame action, the increment of the PAW terms); a window holds the
            // forms' results (potential, frame action and increment). The lanes are cut so that
            // the lanes, with their transients, fill at most half of what is free.
            let task = product(&[6 * m * m + 4 * m * r + 3 * r * r, word])?
                .saturating_add(paw.increment_bytes());
            let held_lane = [
                solver.fork_bytes(),
                product(&[m, stride, word])?,
                product(&[stride, m.max(r).max(1), word])?,
                product(&[n, word])?,
                task,
            ]
            .iter()
            .fold(0usize, |a, b| a.saturating_add(*b));
            let held_slot = [
                product(&[n, word])?,
                product(&[m, r, word])?,
                paw.increment_bytes(),
            ]
            .iter()
            .fold(0usize, |a, b| a.saturating_add(*b));
            let forms = densities.two.len();
            let lanes = ctx
                .lanes(Level::Threads, forms.max(1))
                .min(ctx.free_budget_bytes() / 2 / held_lane.max(1))
                .max(1);
            // One lane is the serial loop: a form at a time, and no more reserved than that loop
            // held (its potential), so a budget that served it serves this.
            let serial = lanes == 1;
            let window = if serial {
                1
            } else {
                (4 * lanes)
                    .min(forms.max(1))
                    .min(ctx.free_budget_bytes() / 4 / held_slot.max(1))
                    .max(1)
            };
            // One lane keeps the solver (its transform runs on the whole width); more lanes each
            // fork a one-worker solver, which gives the same bits.
            let solvers = if lanes == 1 {
                vec![solver]
            } else {
                let forks = (0..lanes)
                    .map(|_| solver.fork(ctx))
                    .collect::<Result<Vec<_>>>()?;
                drop(solver);
                forks
            };
            let mut states = solvers
                .into_iter()
                .map(|poisson| {
                    Ok(FormLane {
                        samples: SampleBlocks::<R>::new_in(ctx, &self.samples, m, n)?,
                        scratch: ctx.allocate::<R>(product(&[stride, m.max(r).max(1)])?)?,
                        rho: ctx.allocate::<R>(n)?,
                        poisson,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let held_part = product(&[r.max(1), stride, word])?;
            let batch = if serial {
                1
            } else {
                (4 * lanes)
                    .min(blocks)
                    .min(ctx.free_budget_bytes() / 4 / held_part.max(1))
                    .max(1)
            };
            let window_bytes = ctx.reserve(if serial {
                product(&[n, word])?
            } else {
                [
                    product(&[window, held_slot])?,
                    product(&[batch, held_part])?,
                    product(&[lanes, task])?,
                ]
                .iter()
                .try_fold(0usize, |a, b| a.checked_add(*b))
                .ok_or(mandacaru_math::Error::Overflow)?
            })?;
            // tau_p = sum_k lambda_k U_k sum_q x_pq phi_q, U_k = V_H[rho_k] + the compensation potential.
            for first in (0..forms).step_by(window) {
                let count = window.min(forms - first);
                let results = ctx.map_tasks(Level::Threads, &mut states, count, |lane, t| {
                    let form = &densities.two[first + t];
                    let prepared = paw.prepare(&form.u, &form.v);
                    let width_of = lane.samples.block();
                    for start in (0..n).step_by(width_of) {
                        let width = lane.samples.load(start)?;
                        block_product(
                            lane.samples.values(),
                            width_of,
                            width,
                            &prepared.ao,
                            lane.scratch.as_mut_slice(),
                        )?;
                        let block = &mut lane.rho.as_mut_slice()[start..start + width];
                        block.fill(R::ZERO);
                        for a in 0..m {
                            let y = &lane.scratch.as_slice()[a * width_of..a * width_of + width];
                            let chi = &lane.samples.values()[a * width_of..a * width_of + width];
                            for ((x, y), c) in block.iter_mut().zip(y).zip(chi) {
                                *x += *y * *c;
                            }
                        }
                    }
                    let increment = paw.increment(form.lambda, &prepared, lane.rho.as_slice());
                    lane.poisson.solve_real_in_place(lane.rho.as_mut_slice())?;
                    let mut potential = vec![R::ZERO; n];
                    paw.compensation_into(&prepared, &mut potential);
                    for (u, hartree) in potential.iter_mut().zip(lane.rho.as_slice()) {
                        *u = form.lambda * (*hartree + *u);
                    }
                    let s = &form.u * form.v.transpose();
                    let g = &densities.frame * ((&s + s.transpose()) * R::constant(0.5));
                    Ok(FormResult {
                        increment,
                        potential,
                        g,
                    })
                })?;
                // In the order of the forms: the PAW sums, and the action of each form on the
                // frame, added to `tau`. The blocks of points are independent (the sum at every
                // point runs over the forms in order, whichever lane forms the block), so they
                // run on the lanes: a block's rows of `tau` are copied in, every form of the
                // window is added to them in order and the rows are copied back.
                let mut potentials = Vec::with_capacity(count);
                let mut actions = Vec::with_capacity(count);
                for result in results {
                    paw.absorb(result.increment);
                    potentials.push(result.potential);
                    actions.push(result.g);
                }
                if serial {
                    // One lane: the action is added to `tau` in place, a form at a time.
                    let lane = &mut states[0];
                    for start in (0..n).step_by(stride) {
                        let width = lane.samples.load(start)?;
                        for (potential, g) in potentials.iter().zip(&actions) {
                            block_product(
                                lane.samples.values(),
                                stride,
                                width,
                                g,
                                lane.scratch.as_mut_slice(),
                            )?;
                            for p in 0..r {
                                accumulate(
                                    &mut tau.as_mut_slice()[p * n + start..p * n + start + width],
                                    &potential[start..start + width],
                                    &lane.scratch.as_slice()[p * stride..p * stride + width],
                                );
                            }
                        }
                    }
                }
                for first in (0..if serial { 0 } else { blocks }).step_by(batch) {
                    let count = batch.min(blocks - first);
                    let parts = ctx.map_tasks(Level::Threads, &mut states, count, |lane, t| {
                        let start = (first + t) * stride;
                        let width = lane.samples.load(start)?;
                        // `tau` is `n x r` column-major: orbital `p` is one row of the `r x n` action.
                        let mut part = vec![R::ZERO; r * width];
                        for p in 0..r {
                            part[p * width..(p + 1) * width].copy_from_slice(
                                &tau.as_slice()[p * n + start..p * n + start + width],
                            );
                        }
                        for (potential, g) in potentials.iter().zip(&actions) {
                            block_product(
                                lane.samples.values(),
                                stride,
                                width,
                                g,
                                lane.scratch.as_mut_slice(),
                            )?;
                            for p in 0..r {
                                accumulate(
                                    &mut part[p * width..(p + 1) * width],
                                    &potential[start..start + width],
                                    &lane.scratch.as_slice()[p * stride..p * stride + width],
                                );
                            }
                        }
                        Ok(part)
                    })?;
                    for (t, part) in parts.into_iter().enumerate() {
                        let start = (first + t) * stride;
                        let width = part.len() / r.max(1);
                        for p in 0..r {
                            tau.as_mut_slice()[p * n + start..p * n + start + width]
                                .copy_from_slice(&part[p * width..(p + 1) * width]);
                        }
                    }
                }
            }
            drop((states, window_bytes));
            drop(stage);
            // The frame's action is contracted before the PAW terms close, so the Poisson solver
            // and the action are gone when their derivative samples are built.
            let stage = ctx.stage("fixed density frame contraction");
            terms.push((
                "two_body/basis",
                grid::contract(self, &frame, points.as_slice(), tau.as_slice()),
            ));
            drop(tau);
            drop(stage);
            let stage = ctx.stage("fixed density PAW finish");
            let contributions = paw.finish()?;
            drop(stage);
            for part in contributions {
                terms.push((part.name, part.gradient));
            }
            terms.push(("nuclear/ion_ion", nuclear_gradient(self, corrections)));
            if let Some(values) = &densities.cluster_frame {
                terms.push(("frame/cluster", values.molecule()?.to_vec()));
            }
            let mut total = ctx.allocate::<R>(3 * atoms)?;
            let mut named = Vec::new();
            for (name, values) in terms {
                for (t, v) in total.as_mut_slice().iter_mut().zip(&values) {
                    *t += *v;
                }
                let mut buffer = ctx.allocate::<R>(3 * atoms)?;
                buffer.as_mut_slice().copy_from_slice(&values);
                named.push((name, buffer));
            }
            if total.as_slice().iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite fixed-density gradient"));
            }
            Ok(Gradient {
                hellmann_feynman: None,
                pulay: None,
                total,
                scheme: "analytic",
                stationarity: None,
                terms: named,
            })
        })
    }
}
