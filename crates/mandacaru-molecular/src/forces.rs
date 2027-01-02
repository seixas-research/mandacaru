//! Stationary molecular gradients. No displaced SCF or Python AD callback.
use super::{
    dft, integrals::laplacian_of, invalid, real::MolecularReal, MeanField, MolecularIntegrals,
};
use mandacaru_math::fft::Poisson;
use mandacaru_math::{product, Buffer, Result};
use mandacaru_math::{storage::RealSamples, with_rows};
use mandacaru_models::grid_xc::{chunked_sum, RunningSum};
use mandacaru_models::{spin::SpinRep, xc};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Nuclear gradient dE/dR in Hartree per Bohr, three components per atom.
/// The analytic all-electron path splits it into Hellmann-Feynman and Pulay
/// parts; the PAW path reports its terms (`name`, `3 * atoms` values each, the
/// name being `term/part`) and the stationarity of the state it differentiated:
/// the largest element of `(1 - D) F D` in the orthonormal frame, which is
/// zero for a converged state and bounds the error of the envelope theorem.
///
/// The numbers are of the scalar of the calculation (`R`, float64 unless a float32 state was
/// differentiated); the stationarity is a diagnostic, reported in float64.
pub struct Gradient<R: MolecularReal = f64> {
    pub hellmann_feynman: Option<Buffer<R>>,
    pub pulay: Option<Buffer<R>>,
    pub total: Buffer<R>,
    pub scheme: &'static str,
    pub stationarity: Option<f64>,
    pub terms: Vec<(&'static str, Buffer<R>)>,
}
impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The gradient of a converged state, in the scalar of the calculation: the PAW-LCAO
    /// collinear molecule and the all-electron basis. The spinor states and the PAW-LCAO
    /// supercell is the supercell engine's ([`MolecularReal::routed_gradient`]).
    pub fn gradient(&self, state: &MeanField<R>) -> Result<Gradient<R>> {
        if !state.converged {
            return Err(invalid("forces require a converged SCF state"));
        }
        if self.kind() == super::periodic::paw::HamiltonianKind::PawSupercell {
            return R::routed_gradient(self, state);
        }
        if state.method == SpinRep::Spinor {
            return self.spinor_state_gradient(state);
        }
        if self.corrections.is_some() && self.atomic.is_some() {
            let setup = self
                .paw_setup
                .as_ref()
                .ok_or_else(|| invalid("PAW-NAO forces need a PAW setup"))?;
            return crate::paw::gradient::atomic_paw_gradient(setup, self, state);
        }
        if self.corrections.is_some() {
            return self.paw_gradient(state);
        }
        if self.atomic.is_some() {
            return self.atomic_gradient(state);
        }
        self.all_electron_gradient(state)
    }

    /// The gradient of a spinor Kohn-Sham state (`spinor_kohn_sham`) or a spinor Hartree-Fock
    /// state, in the scalar of the calculation.
    fn spinor_state_gradient(&self, state: &MeanField<R>) -> Result<Gradient<R>> {
        if self.corrections.is_some() && self.atomic.is_some() {
            let setup = self
                .paw_setup
                .as_ref()
                .ok_or_else(|| invalid("PAW-NAO spinor forces need a PAW setup"))?;
            if state.functional.is_some() {
                return crate::paw::gradient::atomic_paw_spinor_gradient(setup, self, state);
            }
            return crate::paw::gradient::atomic_paw_ghf_gradient(setup, self, state);
        }
        if self.corrections.is_none() {
            if self.atomic.is_some() {
                return self.atomic_spinor_gradient(state);
            }
            return Err(mandacaru_math::Error::Unsupported(
                "spinor forces need a PAW-LCAO or NAO molecule: the generalized Hartree-Fock gradient of the other bases is not implemented"
                    .into(),
            ));
        }
        if state.functional.is_some() {
            self.spinor_gradient(state)
        } else {
            self.spinor_hartree_fock_gradient(state)
        }
    }

    /// The all-electron (Hellmann-Feynman plus Pulay) gradient of a collinear state. The grid
    /// fields, the orbitals, the actions and the sums are `R` (the sums over the grid join in runs
    /// of [`mandacaru_models::grid_xc::GridReal::SUM_CHUNK`] points); the geometry (the points,
    /// the nuclear charges and the bare nuclear potential) is float64, rounded once where it
    /// meets the state.
    fn all_electron_gradient(&self, state: &MeanField<R>) -> Result<Gradient<R>> {
        let m = self.m();
        let channels = if state.method == SpinRep::Restricted {
            1
        } else {
            2
        };
        if state.densities.len() != channels
            || state.coefficients.len() != channels
            || state.energies.len() != channels
            || state.occupations.len() != channels
            || state.particles.iter().any(|&n| n > m)
            || state
                .densities
                .iter()
                .chain(&state.coefficients)
                .any(|d| d.shape() != (m, m))
            || state.energies.iter().any(|e| e.len() != m)
            || state.occupations.iter().any(|o| o.len() != m)
        {
            return Err(invalid(
                "SCF state dimensions do not match molecular integrals",
            ));
        }
        self.context.run(|| {
            let ctx = &self.context;
            let m = self.m();
            let n = self.grid.index.points();
            let dv = self.grid.index.dv();
            let dv_r = R::constant(dv);
            let atoms = self.geometry.numbers().len();
            let _matrix_work = ctx.reserve(product(&[m, m, 8, 16])?)?;
            let mut hf = ctx.allocate::<R>(3 * atoms)?;
            let mut pulay = ctx.allocate::<R>(3 * atoms)?;
            let mut total_gradient = ctx.allocate::<R>(3 * atoms)?;
            let rho = dft::grid_densities(self, &state.densities)?;
            let mut source = ctx.allocate::<Complex<R>>(n)?;
            let mut potential = ctx.allocate::<Complex<R>>(n)?;
            for k in 0..n {
                source.as_mut_slice()[k] =
                    Complex::new(rho.as_slice()[k] + rho.as_slice()[n + k], R::ZERO);
            }
            let mut poisson = Poisson::<R>::isolated(ctx, &self.grid)?;
            // The registry entry is the only definition of (omega, fraction); a name outside it
            // (the Hartree-Fock label) has no screened exchange.
            let screening = state
                .functional
                .as_deref()
                .and_then(|name| mandacaru_models::functional(name).ok())
                .and_then(|definition| definition.screened_exchange);
            let mut screened = if let Some((omega, _)) = screening {
                Some(Poisson::<R>::screened(ctx, &self.grid, omega)?)
            } else {
                None
            };
            poisson.solve_into(source.as_slice(), potential.as_mut_slice())?;
            // A meta-GGA sees the orbitals' own gradients: tau, and the density
            // gradient by the product rule, as the SCF that produced the state.
            let (kinetic, density_gradient) =
                if matches!(state.functional.as_deref(), Some("r2scan" | "r2scan+rvv10")) {
                    let gradients = crate::dft::orbital_gradients(self)?;
                    (
                        Some(crate::dft::grid_kinetic(
                            self,
                            &state.densities,
                            &gradients,
                        )?),
                        Some(crate::dft::grid_density_gradients(
                            self,
                            &state.densities,
                            &gradients,
                        )?),
                    )
                } else {
                    (None, None)
                };
            let xc = state
                .functional
                .as_ref()
                .map(|name| {
                    xc::evaluate_fields_in::<R>(
                        ctx,
                        &self.grid,
                        rho.as_slice(),
                        kinetic.as_ref().map(|v| v.as_slice()),
                        density_gradient.as_ref().map(|v| v.as_slice()),
                        name,
                        false,
                    )
                })
                .transpose()?;
            let mut external = ctx.allocate::<f64>(n)?;
            let softening = 0.5
                * self
                    .grid
                    .spacings()
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
            for a in 0..atoms {
                let position = self.geometry.positions()[a];
                let z = self.geometry.numbers()[a] as f64;
                let mut grid_force: [RunningSum<R>; 3] = std::array::from_fn(|_| RunningSum::new());
                for k in 0..n {
                    let point = self.grid.point(k);
                    let delta = std::array::from_fn::<_, 3, _>(|i| point[i] - position[i]);
                    let r = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
                    external.as_mut_slice()[k] -= z / r.max(softening);
                    if r > softening {
                        for (axis, delta) in delta.iter().enumerate() {
                            grid_force[axis].add(
                                -(R::constant(z * delta / r.powi(3))
                                    * source.as_slice()[k].re
                                    * dv_r),
                            );
                        }
                    }
                }
                for (axis, sum) in grid_force.into_iter().enumerate() {
                    hf.as_mut_slice()[3 * a + axis] = sum.value();
                }
                for b in 0..a {
                    let delta = std::array::from_fn::<_, 3, _>(|i| {
                        position[i] - self.geometry.positions()[b][i]
                    });
                    let r = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let factor = z * self.geometry.numbers()[b] as f64 / r.powi(3);
                    for (axis, delta) in delta.iter().enumerate() {
                        hf.as_mut_slice()[3 * a + axis] -= R::constant(factor * delta);
                        hf.as_mut_slice()[3 * b + axis] += R::constant(factor * delta);
                    }
                }
            }
            // Orbital gradients are the largest stack here (3 m n values); they
            // are stored in the calculation's precision, rounded once per row.
            let mut dphi = RealSamples::zeros(ctx, self.precision(), product(&[m, 3, n])?)?;
            let mut row = ctx.allocate::<R>(n)?;
            {
                let mut components = ctx.allocate::<f64>(product(&[3, n])?)?;
                for a in 0..m {
                    for k in 0..n {
                        let gradient = self.basis.orbitals[a].gradient(self.grid.point(k));
                        for (axis, component) in gradient.iter().enumerate() {
                            components.as_mut_slice()[axis * n + k] = -component;
                        }
                    }
                    for axis in 0..3 {
                        dphi.fill_row(
                            a * 3 + axis,
                            n,
                            &components.as_slice()[axis * n..(axis + 1) * n],
                        )?;
                    }
                }
            }
            for spin in 0..2 {
                let index = if state.method == SpinRep::Restricted {
                    0
                } else {
                    spin
                };
                let occ = &state.occupations[index];
                let occ_indices: Vec<usize> =
                    (0..m).filter(|&i| occ[i] > R::constant(1e-13)).collect();
                let occupied = occ_indices.len();
                let coefficients = &state.coefficients[index];
                let ao_re = &self.lowdin
                    * DMatrix::from_fn(m, occupied, |a, i| coefficients[(a, occ_indices[i])].re);
                let ao_im = &self.lowdin
                    * DMatrix::from_fn(m, occupied, |a, i| coefficients[(a, occ_indices[i])].im);
                let ao = DMatrix::from_fn(m, occupied, |a, i| {
                    Complex::new(ao_re[(a, i)], ao_im[(a, i)])
                });
                let mut orbitals = ctx.allocate::<Complex<R>>(product(&[occupied, n])?)?;
                // Each stored row is read once as `R` and accumulated in it.
                for a in 0..m {
                    self.samples.read_range(a * n, row.as_mut_slice())?;
                    for i in 0..occupied {
                        let c = ao[(a, i)];
                        for k in 0..n {
                            orbitals.as_mut_slice()[i * n + k] += c * row.as_slice()[k];
                        }
                    }
                }
                let mut psi_re = ctx.allocate::<R>(n)?;
                let mut psi_im = ctx.allocate::<R>(n)?;
                let mut exchange = ctx.allocate::<Complex<R>>(n)?;
                let mut flux_buf = ctx.allocate::<R>(n)?;
                let mut deriv_buf = ctx.allocate::<R>(n)?;
                let half = R::constant(0.5);
                for i in 0..occupied {
                    let psi = &orbitals.as_slice()[i * n..(i + 1) * n];
                    for k in 0..n {
                        psi_re.as_mut_slice()[k] = psi[k].re;
                        psi_im.as_mut_slice()[k] = psi[k].im;
                    }
                    let lap_re =
                        laplacian_of(ctx, &self.grid, &self.kinetic_method, psi_re.as_slice())?;
                    let lap_im =
                        laplacian_of(ctx, &self.grid, &self.kinetic_method, psi_im.as_slice())?;
                    let mut action = ctx.allocate::<Complex<R>>(n)?;
                    for k in 0..n {
                        let v_loc = R::constant(external.as_slice()[k])
                            + potential.as_slice()[k].re
                            + xc.as_ref()
                                .map_or(R::ZERO, |v| v.potentials.as_slice()[spin * n + k]);
                        action.as_mut_slice()[k] = Complex::new(
                            -half * lap_re.as_slice()[k] + v_loc * psi[k].re,
                            -half * lap_im.as_slice()[k] + v_loc * psi[k].im,
                        );
                    }
                    if let Some(tau) = xc.as_ref().and_then(|v| v.tau_potentials.as_ref()) {
                        for axis in 0..3 {
                            for (part_im, comp) in
                                [(false, psi_re.as_slice()), (true, psi_im.as_slice())]
                            {
                                xc::derivative(&self.grid, comp, axis, flux_buf.as_mut_slice())?;
                                for k in 0..n {
                                    flux_buf.as_mut_slice()[k] *= tau.as_slice()[spin * n + k];
                                }
                                xc::derivative(
                                    &self.grid,
                                    flux_buf.as_slice(),
                                    axis,
                                    deriv_buf.as_mut_slice(),
                                )?;
                                for k in 0..n {
                                    if part_im {
                                        action.as_mut_slice()[k].im -=
                                            half * deriv_buf.as_slice()[k];
                                    } else {
                                        action.as_mut_slice()[k].re -=
                                            half * deriv_buf.as_slice()[k];
                                    }
                                }
                            }
                        }
                    }
                    if let Some(flux) = xc.as_ref().and_then(|v| v.gradient_potentials.as_ref()) {
                        // dE/dpsi of the product-rule density gradient
                        // 2 psi grad psi: W . grad psi - div(W psi), the grid
                        // derivative being antisymmetric.
                        let mut slope = ctx.allocate::<R>(n)?;
                        for axis in 0..3 {
                            let w =
                                &flux.as_slice()[(spin * 3 + axis) * n..(spin * 3 + axis + 1) * n];
                            for (part_im, comp) in
                                [(false, psi_re.as_slice()), (true, psi_im.as_slice())]
                            {
                                xc::derivative(&self.grid, comp, axis, slope.as_mut_slice())?;
                                for k in 0..n {
                                    flux_buf.as_mut_slice()[k] = w[k] * comp[k];
                                }
                                xc::derivative(
                                    &self.grid,
                                    flux_buf.as_slice(),
                                    axis,
                                    deriv_buf.as_mut_slice(),
                                )?;
                                for k in 0..n {
                                    let delta =
                                        w[k] * slope.as_slice()[k] - deriv_buf.as_slice()[k];
                                    if part_im {
                                        action.as_mut_slice()[k].im += delta;
                                    } else {
                                        action.as_mut_slice()[k].re += delta;
                                    }
                                }
                            }
                        }
                    }
                    if xc.is_none() || screened.is_some() {
                        let fraction =
                            screening.map_or(R::ONE, |(_, fraction)| R::constant(fraction));
                        let solver = screened.as_mut().unwrap_or(&mut poisson);
                        for j in 0..occupied {
                            let f_j = occ[occ_indices[j]];
                            let psi_j = &orbitals.as_slice()[j * n..(j + 1) * n];
                            for (k, &p) in psi.iter().enumerate() {
                                source.as_mut_slice()[k] = psi_j[k].conj() * p;
                            }
                            solver.solve_into(source.as_slice(), exchange.as_mut_slice())?;
                            for k in 0..n {
                                action.as_mut_slice()[k] -=
                                    psi_j[k] * (fraction * f_j) * exchange.as_slice()[k];
                            }
                        }
                    }
                    let f_i = occ[occ_indices[i]];
                    let eps = state.energies[index][occ_indices[i]];
                    for a in 0..m {
                        let coeff = ao[(a, i)].conj();
                        for axis in 0..3 {
                            let value =
                                with_rows!(dphi.rows(), |stored| chunked_sum((0..n).map(|k| {
                                    R::from_stored(stored[(a * 3 + axis) * n + k])
                                        * (coeff * (action.as_slice()[k] - psi[k] * eps)).re
                                }))) * R::constant(2.)
                                    * f_i
                                    * dv_r;
                            pulay.as_mut_slice()[3 * self.basis.orbitals[a].atom + axis] += value;
                        }
                    }
                }
            }
            for i in 0..3 * atoms {
                total_gradient.as_mut_slice()[i] = hf.as_slice()[i] + pulay.as_slice()[i];
            }
            if total_gradient.as_slice().iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite stationary gradient"));
            }
            Ok(Gradient {
                hellmann_feynman: Some(hf),
                pulay: Some(pulay),
                total: total_gradient,
                scheme: "Analytic-Hellmann-Feynman-Pulay",
                stationarity: None,
                terms: Vec::new(),
            })
        })
    }
}
impl<R: MolecularReal + mandacaru_periodic::solver::Solvable> MolecularIntegrals<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    /// Analytic crystal stress per primitive cell of a converged determinant on a PAW-LCAO
    /// supercell, formed in the scalar of the calculation.
    pub fn stress(&self, state: &MeanField<R>) -> Result<super::periodic::paw::SupercellStress<R>> {
        if !state.converged {
            return Err(invalid("crystal stress requires a converged SCF state"));
        }
        if self.kind() != super::periodic::paw::HamiltonianKind::PawSupercell {
            return Err(mandacaru_math::Error::Unsupported(
                "analytic crystal stress is only implemented for a PAW-LCAO supercell".into(),
            ));
        }
        super::periodic::paw::mean_field_stress(self, state)
    }
}
