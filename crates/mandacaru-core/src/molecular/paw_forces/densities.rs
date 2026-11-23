//! The nuclear gradient of a general fixed density in the PAW-LCAO Hartree-Fock model
//! ([`FixedDensities`]): the grid parts (kinetic, external and overlap motion of the basis
//! functions, the Hartree and compensation potentials of every Coulomb form) here, the sphere and
//! projection parts in `paw::molecular::gradient::densities`.
use super::{grid, nuclear_gradient};
use crate::math::fft::Poisson;
use crate::math::linalg::real_eigen;
use crate::molecular::forces::Gradient;
use crate::molecular::{
    integrals::laplacian_of, invalid, variational_gradient::FixedDensities, MolecularIntegrals,
};
use crate::paw::molecular::gradient::Occupied;
use crate::{product, quantum::C64, Result};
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

    /// `d/dR [sum P h + 1/2 sum_k lambda_k B(X_k, X_k) - (W . S)] + d E_nn / dR` at fixed raw-AO
    /// densities, Hartree per Bohr: the explicit derivative of the PAW-LCAO Hartree-Fock model's
    /// energy of these densities, the overlap term `-tr[W dS]` included.
    pub fn fixed_density_gradient(&self, densities: &FixedDensities) -> Result<Gradient> {
        if self.kind() == crate::molecular::periodic::paw::HamiltonianKind::PawSupercell {
            return crate::molecular::periodic::paw::fixed_density_gradient(self, densities);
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
                2 * ORBITAL_BLOCK.min(nocc.max(1)) + 2 * r + 8,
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
            let mut terms: Vec<(&'static str, Vec<f64>)> = vec![
                ("kinetic/basis", kinetic_total),
                ("external/basis", external_total),
                ("pulay_grid/basis", pulay_total),
            ];
            // The forms: the frame orbitals on the grid, then one form at a time (its density, its
            // potential and its action on the frame), so no `forms x grid` array exists.
            let frame: Vec<Occupied> = (0..r)
                .map(|p| Occupied {
                    spin: 0,
                    weight: 1.,
                    energy: 0.,
                    w_weight: 0.,
                    ao: densities.frame.column(p).iter().copied().collect(),
                })
                .collect();
            let phi = self.on_grid(&frame)?;
            // `phi` is `r x n` row-major, that is `phi^T` (`n x r`) column-major: a block of points
            // is a block of rows of it.
            let phi_t = DMatrixView::from_slice(phi.as_slice(), n, r);
            let stride = n.min(4096).max(1);
            let mut paw = setup.form_terms(
                self,
                &occupied[..count],
                rho_one.as_slice(),
                &densities.weighted,
                &densities.frame,
            )?;
            // tau_p = sum_k lambda_k U_k sum_q x_pq phi_q, U_k = V_H[rho_k] + the compensation potential.
            let mut poisson = Poisson::isolated(ctx, &self.grid)?;
            let mut source = ctx.allocate::<C64>(n)?;
            let mut solved = ctx.allocate::<C64>(n)?;
            let mut rho = ctx.allocate::<f64>(n)?;
            let mut potential = ctx.allocate::<f64>(n)?;
            let mut tau = ctx.allocate::<f64>(product(&[r.max(1), n])?)?;
            for form in &densities.two {
                // rho_k = sum_c (Phi u_c)(Phi v_c).
                for start in (0..n).step_by(stride) {
                    let count = stride.min(n - start);
                    let block = phi_t.rows(start, count);
                    let (pu, pv) = (block * &form.u, block * &form.v);
                    for i in 0..count {
                        rho.as_mut_slice()[start + i] = pu.row(i).dot(&pv.row(i));
                    }
                }
                let prepared = paw.prepare(&form.u, &form.v);
                paw.add(form.lambda, &prepared, rho.as_slice());
                for i in 0..n {
                    source.as_mut_slice()[i] = C64::new(rho.as_slice()[i], 0.);
                }
                poisson.solve_into(source.as_slice(), solved.as_mut_slice())?;
                paw.compensation_into(&prepared, potential.as_mut_slice());
                for i in 0..n {
                    potential.as_mut_slice()[i] =
                        form.lambda * (solved.as_slice()[i].re + potential.as_slice()[i]);
                }
                // The action on the frame: tau_p(i) += U_k(i) sym(x)_pq phi_q(i), by point blocks.
                for start in (0..n).step_by(stride) {
                    let count = stride.min(n - start);
                    let block = phi_t.rows(start, count);
                    let (mut pu, mut pv) = (block * &form.u, block * &form.v);
                    for i in 0..count {
                        let weight = potential.as_slice()[start + i];
                        pu.row_mut(i).scale_mut(weight);
                        pv.row_mut(i).scale_mut(weight);
                    }
                    let action = (pv * form.u.transpose() + pu * form.v.transpose()) * 0.5;
                    let mut target = DMatrixViewMut::from_slice(tau.as_mut_slice(), n, r);
                    let mut rows = target.rows_mut(start, count);
                    rows += action;
                }
            }
            drop((rho, potential, source, solved));
            let contributions = paw.finish()?;
            terms.push((
                "two_body/basis",
                grid::contract(self, &frame, points.as_slice(), tau.as_slice()),
            ));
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
