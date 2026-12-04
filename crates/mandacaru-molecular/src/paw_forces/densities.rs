//! The nuclear gradient of a general fixed density in the PAW-LCAO Hartree-Fock model
//! ([`FixedDensities`]): the grid parts (kinetic, external and overlap motion of the basis
//! functions, the Hartree and compensation potentials of every Coulomb form) here, the sphere and
//! projection parts in `molecular::paw::gradient::densities`.
use super::{grid, nuclear_gradient};
use crate::forces::Gradient;
use crate::{
    integrals::laplacian_of, invalid, variational_gradient::FixedDensities, MolecularIntegrals,
};
use crate::{paw::gradient::Occupied, paw::gradient::PreparedTerms};
use mandacaru_math::fft::Poisson;
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::storage::SampleBlocks;
use mandacaru_math::{product, Result};
use nalgebra::{DMatrix, DMatrixView, DMatrixViewMut};

/// Eigen-decomposition of a symmetric matrix into pseudo-orbitals: `weight` (or `w_weight`) the
/// eigenvalue, those below `1e-14` of the largest dropped.
fn pseudo(matrix: &DMatrix<f64>, energy_role: bool) -> Result<Vec<Occupied>> {
    let (values, vectors) = real_eigen((matrix + matrix.transpose()) * 0.5)?;
    let largest = values.iter().fold(0f64, |a, v| a.max(v.abs()));
    Ok(values
        .iter()
        .enumerate()
        .filter(|(_, v)| v.abs() > 1e-14 * largest)
        .map(|(j, &v)| Occupied {
            spin: 0,
            weight: if energy_role { 0. } else { v },
            energy: 0.,
            w_weight: if energy_role { v } else { 0. },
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
pub struct PreparedFixedDensity {
    /// Molecular PAW-LCAO prepared terms (`None` for a PAW-LCAO supercell).
    terms: Option<PreparedTerms>,
    /// PAW-LCAO supercell prepared crystal data (`None` for a molecule).
    supercell: Option<crate::periodic::paw::PreparedSupercell>,
}

impl PreparedFixedDensity {
    /// The bytes held now (the parts built by the densities applied so far).
    pub fn bytes(&self) -> usize {
        self.terms.as_ref().map_or(0, PreparedTerms::bytes)
    }
}

impl MolecularIntegrals {
    /// `sum D_ab d<chi_a|v|chi_b>/dR` from the motion of the basis functions through the fixed
    /// grid function `v` (Hartree per Bohr, three per atom): the basis-motion derivative of a
    /// one-body grid operator, the same contraction as the external potential's.
    pub(crate) fn grid_operator_gradient(&self, d: &DMatrix<f64>, v: &[f64]) -> Result<Vec<f64>> {
        let n = self.grid.index.points();
        if d.shape() != (self.m(), self.m()) || v.len() != n {
            return Err(invalid(
                "a grid operator gradient needs a basis density and a grid function",
            ));
        }
        self.context.run(|| {
            let occupied = pseudo(d, false)?;
            let psi = self.on_grid(&occupied)?;
            let zeros = self.context.allocate::<f64>(n)?;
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

    /// What [`Self::fixed_density_gradient_prepared`] takes from the model and the geometry.
    pub fn prepare_fixed_density(&self) -> Result<PreparedFixedDensity> {
        if self.kind() == crate::periodic::paw::HamiltonianKind::PawSupercell {
            return Ok(PreparedFixedDensity {
                terms: None,
                supercell: Some(crate::periodic::paw::PreparedSupercell::new(self)?),
            });
        }
        let setup = self.paw_setup.as_ref().ok_or_else(|| {
            invalid("the analytic variational force needs a PAW-LCAO setup; the all-electron basis has none")
        })?;
        Ok(PreparedFixedDensity {
            terms: Some(self.context.run(|| setup.prepare_terms(self))?),
            supercell: None,
        })
    }

    /// `d/dR [sum P h + 1/2 sum_k lambda_k B(X_k, X_k) - (W . S)] + d E_nn / dR` at fixed raw-AO
    /// densities, Hartree per Bohr: the explicit derivative of the PAW-LCAO Hartree-Fock model's
    /// energy of these densities, the overlap term `-tr[W dS]` included.
    pub fn fixed_density_gradient(&self, densities: &FixedDensities) -> Result<Gradient> {
        self.fixed_density_gradient_prepared(&self.prepare_fixed_density()?, densities)
    }

    /// Analytic crystal stress per primitive cell at fixed raw-AO densities on a PAW-LCAO
    /// supercell.
    pub fn fixed_density_stress(
        &self,
        densities: &FixedDensities,
    ) -> Result<crate::periodic::paw::SupercellStress> {
        self.fixed_density_stress_prepared(&self.prepare_fixed_density()?, densities)
    }

    /// [`Self::fixed_density_stress`] with the model- and geometry-dependent part prepared once.
    pub fn fixed_density_stress_prepared(
        &self,
        prepared: &PreparedFixedDensity,
        densities: &FixedDensities,
    ) -> Result<crate::periodic::paw::SupercellStress> {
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
        crate::periodic::paw::fixed_density_stress_prepared(self, supercell, densities)
    }

    /// The derivative (three per atom, Hartree per Bohr) of the energy-weighted density's own
    /// term of [`Self::fixed_density_gradient`], `-tr[W dS]` (the grid Pulay term and the
    /// projector overlap term of `weighted`): the gradient is affine in the densities, so this is
    /// the gradient of `weighted` alone less that of the zero densities (the nuclear repulsion),
    /// taken from the two named terms rather than as a difference of two gradients.
    pub(crate) fn weighted_density_gradient(&self, weighted: &DMatrix<f64>) -> Result<Vec<f64>> {
        let m = self.m();
        let only = |weighted: DMatrix<f64>| FixedDensities {
            one: DMatrix::zeros(m, m),
            weighted,
            frame: DMatrix::zeros(m, 0),
            two: Vec::new(),
            cluster_frame: None,
        };
        if self.kind() == crate::periodic::paw::HamiltonianKind::PawSupercell {
            // The supercell's engine names no terms; its zero-density gradient is the ion-ion part.
            let (moved, rest) = if self.has_spin_orbit() {
                let zero_so = DMatrix::<mandacaru_math::C64>::zeros(2 * m, 2 * m);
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
                    self.fixed_density_gradient(&only(weighted.clone()))?,
                    self.fixed_density_gradient(&only(DMatrix::zeros(m, m)))?,
                )
            };
            return Ok(moved
                .total
                .as_slice()
                .iter()
                .zip(rest.total.as_slice())
                .map(|(moved, rest)| moved - rest)
                .collect());
        }
        let moved = self.fixed_density_gradient(&only(weighted.clone()))?;
        let mut out = vec![0.; 3 * self.geometry.numbers().len()];
        for (name, values) in &moved.terms {
            if matches!(*name, "pulay_grid/basis" | "pulay_projector/projection") {
                for (o, v) in out.iter_mut().zip(values.as_slice()) {
                    *o += v;
                }
            }
        }
        Ok(out)
    }

    /// [`Self::fixed_density_gradient`] with the model- and geometry-dependent part prepared once
    /// ([`Self::prepare_fixed_density`]); `prepared` of another model or geometry is refused.
    pub fn fixed_density_gradient_prepared(
        &self,
        prepared: &PreparedFixedDensity,
        densities: &FixedDensities,
    ) -> Result<Gradient> {
        if let Some(supercell) = prepared.supercell.as_ref() {
            if self.kind() != crate::periodic::paw::HamiltonianKind::PawSupercell {
                return Err(invalid(
                    "a prepared fixed-density gradient belongs to another model: prepare it again for this one",
                ));
            }
            return crate::periodic::paw::fixed_density_gradient_prepared(
                self, supercell, densities,
            );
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
                8,
            ])?)?;
            let mut rho_one = ctx.allocate::<f64>(n)?;
            let zeros = ctx.allocate::<f64>(n)?;
            let points = grid::points(self)?;
            // The pseudo-orbitals in blocks: their kinetic, external and Pulay contractions are sums
            // over orbitals, so one block's grid values and kinetic rows are all that is held.
            let mut kinetic_total = vec![0.; 3 * atoms];
            let mut external_total = vec![0.; 3 * atoms];
            let mut pulay_total = vec![0.; 3 * atoms];
            for first in (0..nocc).step_by(ORBITAL_BLOCK) {
                let block = &occupied[first..(first + ORBITAL_BLOCK).min(nocc)];
                let psi = self.on_grid(block)?;
                let mut kinetic = ctx.allocate::<f64>(product(&[block.len(), n])?)?;
                for (i, o) in block.iter().enumerate().take(count.saturating_sub(first)) {
                    let row = &psi.as_slice()[i * n..(i + 1) * n];
                    for (x, p) in rho_one.as_mut_slice().iter_mut().zip(row) {
                        *x += o.weight * p * p;
                    }
                    let lap = laplacian_of(ctx, &self.grid, &self.kinetic_method, row)?;
                    for (k, v) in lap.as_slice().iter().enumerate() {
                        kinetic.as_mut_slice()[i * n + k] = -0.5 * v;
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
                        *t += v;
                    }
                }
            }
            drop(zeros);
            let mut terms: Vec<(&'static str, Vec<f64>)> = vec![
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
            let frame: Vec<Occupied> = (0..r)
                .map(|p| Occupied {
                    spin: 0,
                    weight: 1.,
                    energy: 0.,
                    w_weight: 0.,
                    ao: densities.frame.column(p).iter().copied().collect(),
                })
                .collect();
            let mut paw = setup.form_terms(
                self,
                held,
                &occupied[..count],
                rho_one.as_slice(),
                &densities.weighted,
                &densities.frame,
            )?;
            // tau_p = sum_k lambda_k U_k sum_q x_pq phi_q, U_k = V_H[rho_k] + the compensation potential.
            let mut poisson = Poisson::isolated(ctx, &self.grid)?;
            let mut samples = SampleBlocks::new(ctx, &self.samples, m, n)?;
            let stride = samples.block();
            let mut scratch = ctx.allocate::<f64>(product(&[stride, m.max(r).max(1)])?)?;
            let mut rho = ctx.allocate::<f64>(n)?;
            let mut potential = ctx.allocate::<f64>(n)?;
            let mut tau = ctx.allocate::<f64>(product(&[r.max(1), n])?)?;
            for form in &densities.two {
                let prepared = paw.prepare(&form.u, &form.v);
                for start in (0..n).step_by(stride) {
                    let width = samples.load(start)?;
                    let chi = DMatrixView::from_slice(samples.values(), stride, m);
                    let chi = chi.rows(0, width);
                    let mut y = DMatrixViewMut::from_slice(scratch.as_mut_slice(), stride, m);
                    let mut y = y.rows_mut(0, width);
                    y.gemm(1., &chi, &prepared.ao, 0.);
                    let block = &mut rho.as_mut_slice()[start..start + width];
                    block.fill(0.);
                    for a in 0..m {
                        for ((x, y), c) in block
                            .iter_mut()
                            .zip(y.column(a).iter())
                            .zip(chi.column(a).iter())
                        {
                            *x += y * c;
                        }
                    }
                }
                paw.add(form.lambda, &prepared, rho.as_slice());
                poisson.solve_real_in_place(rho.as_mut_slice())?;
                paw.compensation_into(&prepared, potential.as_mut_slice());
                for (u, hartree) in potential.as_mut_slice().iter_mut().zip(rho.as_slice()) {
                    *u = form.lambda * (hartree + *u);
                }
                let s = &form.u * form.v.transpose();
                let g = &densities.frame * ((&s + s.transpose()) * 0.5);
                for start in (0..n).step_by(stride) {
                    let width = samples.load(start)?;
                    let chi = DMatrixView::from_slice(samples.values(), stride, m);
                    let chi = chi.rows(0, width);
                    let mut action = DMatrixViewMut::from_slice(scratch.as_mut_slice(), stride, r);
                    let mut action = action.rows_mut(0, width);
                    action.gemm(1., &chi, &g, 0.);
                    for p in 0..r {
                        let weights = &potential.as_slice()[start..start + width];
                        // `tau` is `n x r` column-major: orbital `p` is one row of the `r x n` action.
                        let rows = &mut tau.as_mut_slice()[p * n + start..p * n + start + width];
                        for ((t, w), a) in rows.iter_mut().zip(weights).zip(action.column(p).iter())
                        {
                            *t += w * a;
                        }
                    }
                }
            }
            // The frame's action is contracted before the PAW terms close, so the Poisson solver
            // and the action are gone when their derivative samples are built.
            terms.push((
                "two_body/basis",
                grid::contract(self, &frame, points.as_slice(), tau.as_slice()),
            ));
            drop((rho, potential, scratch, samples, poisson, tau));
            let contributions = paw.finish()?;
            for part in contributions {
                terms.push((part.name, part.gradient));
            }
            terms.push(("nuclear/ion_ion", nuclear_gradient(self, corrections)));
            if let Some(values) = &densities.cluster_frame {
                terms.push(("frame/cluster", values.clone()));
            }
            let mut total = ctx.allocate::<f64>(3 * atoms)?;
            let mut named = Vec::new();
            for (name, values) in terms {
                for (t, v) in total.as_mut_slice().iter_mut().zip(&values) {
                    *t += v;
                }
                let mut buffer = ctx.allocate::<f64>(3 * atoms)?;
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
