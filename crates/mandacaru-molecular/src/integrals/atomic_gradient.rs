//! The nuclear gradient of a converged determinant of an all-electron numerical-orbital molecule
//! (`NAO-AE`), from the atom-centered engine.
use super::*;
use crate::atom_centered::gradient;
use crate::forces::Gradient;
use crate::scf::MeanField;
use mandacaru_math::Error;

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// Hellmann-Feynman plus Pulay gradient (Hartree per Bohr) of a converged collinear state on
    /// the atom-centered grid, in the scalar of the calculation.
    pub(crate) fn atomic_gradient(&self, state: &MeanField<R>) -> Result<Gradient<R>> {
        let engine = self
            .atomic
            .as_ref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let m = self.m();
        let restricted = state.method == mandacaru_models::spin::SpinRep::Restricted;
        let channels = if restricted { 1 } else { 2 };
        if state.method != mandacaru_models::spin::SpinRep::Restricted
            && state.method != mandacaru_models::spin::SpinRep::Unrestricted
        {
            return Err(Error::Unsupported(
                "the gradient of a noncollinear state on the atom-centered grid is not implemented"
                    .into(),
            ));
        }
        if state.densities.len() != channels
            || state.coefficients.len() != channels
            || state.energies.len() != channels
            || state.occupations.len() != channels
        {
            return Err(invalid(
                "SCF state dimensions do not match molecular integrals",
            ));
        }
        let l = &self.lowdin;
        let mut spins = vec![];
        let mut weighted = vec![];
        for s in 0..channels {
            let density = state.densities[s].map(|c| c.re);
            spins.push(l * density * l.transpose());
            let c = state.coefficients[s].map(|c| c.re);
            let scaled = DMatrix::from_fn(m, m, |a, i| {
                c[(a, i)] * state.occupations[s][i] * state.energies[s][i]
            });
            let w = &scaled * c.transpose();
            weighted.push(l * w * l.transpose());
        }
        // The shell occupations of +U move with the overlap at fixed density: the energy-weighted
        // density carries the opposite of that response (the pulay term is `-tr[W dS]`).
        if let Some(response) = self.atomic_hubbard_overlap_response(&state.densities)? {
            for (w, z) in weighted.iter_mut().zip(response) {
                *w -= z;
            }
        }
        // The exact-exchange fraction and its range: Hartree-Fock is the Coulomb kernel in full.
        let (fraction, omega) = match state.functional.as_deref() {
            None => (1., 0.),
            Some(name) => {
                let definition = mandacaru_models::functional(name)?;
                match definition.screened_exchange {
                    Some((omega, fraction)) => (fraction, omega),
                    None => (0., 0.),
                }
            }
        };
        let name = state.functional.as_deref();
        let basis = &self.basis;
        let (mut hf, mut pulay, mut grid_term) = gradient::gradient_with_field(
            engine,
            basis,
            name,
            &spins,
            &weighted,
            self.electric_field,
        )?;
        if let Some(solv) = &self.solvent {
            let mut total_ao = spins[0].clone();
            for s in &spins[1..] {
                total_ao += s;
            }
            if restricted {
                total_ao *= R::constant(2.);
            }
            solv.evaluate(&self.context, engine, &total_ao)?;
            if let Some(eval) = solv.last_eval() {
                let v_atom: Vec<R> = eval.v_solv_atom.iter().map(|&v| R::constant(v)).collect();
                let rho_total = engine.density(&total_ao);
                let eps_solv: Vec<R> = rho_total
                    .iter()
                    .zip(&v_atom)
                    .map(|(&r, &v)| r * v)
                    .collect();
                let empty_vec = [vec![], vec![], vec![]];
                let (solv_pulay, mut solv_grid) = gradient::field_gradient(
                    engine, basis, &spins, &v_atom, &empty_vec, &[], &eps_solv,
                )?;
                // Moving-grid derivative of the fixed-space solvation potential: when owner atom
                // shifts by dR, point r_g shifts through grad v_solv(r_g), contributing
                // +w_g * n(r_g) * grad v_solv(r_g) to owner's gradient (exact product-rule partner
                // of the v_solv * grad n term inside `solv_grid`).
                for (owner, atom) in engine.grid.atoms.iter().enumerate() {
                    let count = atom.radial.len() * atom.angular;
                    for g in atom.first..atom.first + count {
                        let wr = engine.grid.weight[g] * rho_total[g];
                        for k in 0..3 {
                            solv_grid[3 * owner + k] +=
                                wr * R::constant(eval.grad_v_solv_atom[g][k]);
                        }
                    }
                }
                for i in 0..pulay.len() {
                    pulay[i] += solv_pulay[i];
                    grid_term[i] += solv_grid[i];
                }
                for (a, g) in eval.nuclear_gradient.iter().enumerate() {
                    for k in 0..3 {
                        hf[3 * a + k] += R::constant(g[k]);
                    }
                }
            }
        }
        if let Some(b) = state
            .functional
            .as_deref()
            .map(mandacaru_models::functional)
            .transpose()?
            .and_then(|d| d.nonlocal_b)
        {
            // The pair sum runs on the coarse rule of the energy.
            let coarse = crate::atom_centered::kohn_sham::nonlocal_engine(self)?;
            let (extra_pulay, extra_grid) = gradient::nonlocal_gradient(&coarse, basis, b, &spins)?;
            for i in 0..pulay.len() {
                pulay[i] += extra_pulay[i];
                grid_term[i] += extra_grid[i];
            }
        }
        if fraction != 0. {
            let orbitals: Vec<DMatrix<R>> = (0..channels)
                .map(|s| {
                    let c = state.coefficients[s].map(|c| c.re);
                    let occupied: Vec<usize> = (0..m)
                        .filter(|&i| state.occupations[s][i] > R::ZERO)
                        .collect();
                    let scaled = DMatrix::from_fn(m, occupied.len(), |a, k| {
                        c[(a, occupied[k])] * state.occupations[s][occupied[k]].sqrt()
                    });
                    l * scaled
                })
                .collect();
            let spin_weight = R::constant(if restricted { 2. } else { 1. });
            let (exchange_pulay, exchange_grid) = if basis.fit.is_some() {
                crate::atom_centered::ri_gradient::fitted_exchange_gradient(
                    &self.context,
                    engine,
                    basis,
                    &orbitals,
                    spin_weight,
                    fraction,
                    omega,
                )?
            } else {
                crate::atom_centered::exchange::exchange_gradient(
                    engine,
                    basis,
                    &orbitals,
                    spin_weight,
                    fraction,
                    omega,
                )?
            };
            for i in 0..pulay.len() {
                pulay[i] += exchange_pulay[i];
                grid_term[i] += exchange_grid[i];
            }
        }
        let atoms = self.geometry.numbers().len();
        let mut hellmann_feynman = self.context.allocate::<R>(3 * atoms)?;
        let mut pulay_buffer = self.context.allocate::<R>(3 * atoms)?;
        let mut total = self.context.allocate::<R>(3 * atoms)?;
        let mut grid_buffer = self.context.allocate::<R>(3 * atoms)?;
        grid_buffer
            .as_mut_slice()
            .copy_from_slice(&grid_term[..3 * atoms]);
        hellmann_feynman
            .as_mut_slice()
            .copy_from_slice(&hf[..3 * atoms]);
        pulay_buffer
            .as_mut_slice()
            .copy_from_slice(&pulay[..3 * atoms]);
        self.add_nuclear_repulsion_gradient(hellmann_feynman.as_mut_slice());
        self.add_electric_field_nuclear_gradient(hellmann_feynman.as_mut_slice());
        for i in 0..3 * atoms {
            total.as_mut_slice()[i] = hellmann_feynman.as_slice()[i]
                + pulay_buffer.as_slice()[i]
                + grid_buffer.as_slice()[i];
        }
        if total.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite stationary gradient"));
        }
        Ok(Gradient {
            hellmann_feynman: Some(hellmann_feynman),
            pulay: Some(pulay_buffer),
            total,
            scheme: "Analytic-Hellmann-Feynman-Pulay",
            stationarity: None,
            terms: vec![("grid", grid_buffer)],
        })
    }

    /// Adds the derivative of the nuclear repulsion (three values per atom) to `out`.
    pub(crate) fn add_nuclear_repulsion_gradient(&self, out: &mut [R]) {
        let atoms = self.geometry.numbers().len();
        let positions = self.geometry.positions();
        let numbers = self.geometry.charges();
        for a in 0..atoms {
            for b in 0..atoms {
                if a == b {
                    continue;
                }
                let delta: [f64; 3] = std::array::from_fn(|i| positions[a][i] - positions[b][i]);
                let r3 = delta.iter().map(|x| x * x).sum::<f64>().powf(1.5);
                let factor = numbers[a] * numbers[b] / r3;
                for k in 0..3 {
                    out[3 * a + k] -= R::constant(factor * delta[k]);
                }
            }
        }
    }

    /// Adds the derivative of the nuclear external-electric-field energy
    /// `E_nuc_ext = -sum_a Z_a E . (R_a - origin)` (`dE/dR_{a,k} = -Z_a E_k`) to `out`.
    pub(crate) fn add_electric_field_nuclear_gradient(&self, out: &mut [R]) {
        let Some((ef, _)) = self.electric_field else {
            return;
        };
        let numbers = self.geometry.charges();
        for (a, &z) in numbers.iter().enumerate() {
            for k in 0..3 {
                out[3 * a + k] -= R::constant(z * ef[k]);
            }
        }
    }

    /// `d/dR [sum P h + 1/2 sum_k lambda_k (rho_k|rho_k) - tr(W S)] + d E_nn / dR` at fixed raw-AO
    /// densities on the atom-centered grid (Hartree per Bohr): the all-electron counterpart of the
    /// fixed-density gradient of a variational state (`variational_gradient::FixedDensities`).
    /// The one-body part is the kinetic and nuclear-attraction energy of `one` with the overlap
    /// term of `weighted`; each Coulomb form is the Hartree energy of its pair density
    /// `X = F sym(U V^T) F^T`.
    pub(crate) fn atomic_fixed_density_gradient(
        &self,
        densities: &crate::variational_gradient::FixedDensities<R>,
    ) -> Result<Gradient<R>> {
        let engine = self
            .atomic
            .as_ref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        if self.basis.fit.is_some() {
            return Err(mandacaru_math::Error::Unsupported(
                "analytic variational forces for NAO-AE with RI density fitting ('ri-v' / 'ri-lvl') \
                 are not built: omit two_body density fitting for exact analytic variational forces"
                    .into(),
            ));
        }
        let m = self.m();
        let atoms = self.geometry.numbers().len();
        let half = R::constant(0.5);
        let sym = |x: &DMatrix<R>| (x + x.transpose()) * half;
        // A closed-shell density stands for two equal spins: the spin-summed matrices halve.
        let one = sym(&densities.one) * half;
        // `weighted` is the energy-weighted density of the relaxed state (the weight of `-tr[W dS]`).
        let weighted = sym(&densities.weighted) * half;
        let (mut hf, mut pulay, mut grid) = gradient::one_body_gradient_with_field(
            engine,
            &self.basis,
            std::slice::from_ref(&one),
            std::slice::from_ref(&weighted),
            self.electric_field,
        )?;
        let frame = &densities.frame;
        if frame.nrows() != m {
            return Err(invalid("fixed densities must match the basis"));
        }
        for form in &densities.two {
            let x = &form.dense();
            let ao = sym(&(frame * x * frame.transpose())) * half;
            let (form_pulay, form_grid) = gradient::hartree_gradient(engine, &self.basis, &ao)?;
            for i in 0..3 * atoms {
                pulay[i] += form.lambda * form_pulay[i];
                grid[i] += form.lambda * form_grid[i];
            }
        }
        self.add_nuclear_repulsion_gradient(&mut hf);
        self.add_electric_field_nuclear_gradient(&mut hf);
        if let Some(cluster) = &densities.cluster_frame {
            for (g, c) in grid.iter_mut().zip(cluster) {
                *g += *c;
            }
        }
        let mut hellmann_feynman = self.context.allocate::<R>(3 * atoms)?;
        let mut pulay_buffer = self.context.allocate::<R>(3 * atoms)?;
        let mut grid_buffer = self.context.allocate::<R>(3 * atoms)?;
        let mut total = self.context.allocate::<R>(3 * atoms)?;
        hellmann_feynman
            .as_mut_slice()
            .copy_from_slice(&hf[..3 * atoms]);
        pulay_buffer
            .as_mut_slice()
            .copy_from_slice(&pulay[..3 * atoms]);
        grid_buffer
            .as_mut_slice()
            .copy_from_slice(&grid[..3 * atoms]);
        for i in 0..3 * atoms {
            total.as_mut_slice()[i] = hf[i] + pulay[i] + grid[i];
        }
        if total.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite variational gradient"));
        }
        Ok(Gradient {
            hellmann_feynman: Some(hellmann_feynman),
            pulay: Some(pulay_buffer),
            total,
            scheme: "Analytic-Hellmann-Feynman-Pulay",
            stationarity: None,
            terms: vec![("grid", grid_buffer)],
        })
    }
}
