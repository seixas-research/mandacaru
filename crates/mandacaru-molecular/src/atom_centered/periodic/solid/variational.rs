//! The analytic force of a variational density on the crystal: the energy of a generalized state
//! `E = tr[gamma h] + 1/2 sum_k lambda_k (rho_k|rho_k) + E_nn` differentiated at fixed orbital
//! coefficients with the energy-weighted overlap term. Each piece is the derivative of the
//! converged-state functional ([`super::super::gradient::derivatives_of`]) fed by a pseudo-state
//! whose bands are the eigenvectors of one symmetric matrix of the atomic-orbital basis.
use super::{Matrix, Solid, State};
use crate::atom_centered::periodic::solvation::CrystalSolvationEval;
use crate::cholesky_force::truncation_response;
use crate::double_factorized::{pair_eri, response_eri, DoubleFactorized};
use crate::integrals::unpack_pair;
use crate::variational_gradient::{closed_shell, cphf};
use crate::{atom_centered::periodic::gradient, invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{product, Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The frozen reaction field of a solvated Hartree-Fock reference at Gamma, in the atomic
/// orbitals.
pub(super) struct ReferenceReaction<R: MolecularReal> {
    /// The spin-summed density matrix of the reference.
    pub density: DMatrix<R>,
    /// The solvent's one-body potential of that density.
    pub field: DMatrix<R>,
    /// `G[D] - tr[D V]`: what the frozen potential leaves of the solvation free energy.
    pub shift: R,
    /// The continuum solution at that density.
    pub eval: CrystalSolvationEval,
}

impl<R: MolecularReal> Solid<R> {
    /// The reaction field of the solved `state` (Gamma, spin-restricted), `None` without a
    /// solvent.
    pub(super) fn reference_reaction(
        &self,
        state: &State<R>,
    ) -> Result<Option<ReferenceReaction<R>>> {
        let Some(eval) = &state.solvation else {
            return Ok(None);
        };
        if std::mem::size_of::<R>() == 4 {
            return Err(invalid(
                "solvent= on a quantum method of a NAO crystal runs in float64 only: \
                 use precision=\"float64\"",
            ));
        }
        let c = &state.coefficients[0];
        let mut weighted = c.clone();
        for (i, mut column) in weighted.column_iter_mut().enumerate() {
            column *= Complex::new(state.occupations[0][i], R::ZERO);
        }
        let density = (weighted * c.adjoint()).map(|z| z.re);
        let density = (&density + density.transpose()) * R::constant(0.5);
        let field = self.solvent_matrix(eval)?;
        let shift = R::constant(eval.state.e_total) - density.component_mul(&field).sum();
        Ok(Some(ReferenceReaction {
            density,
            field,
            shift,
            eval: eval.clone(),
        }))
    }

    /// The atomic-orbital matrix of the potential of a continuum solution (or of its change):
    /// the part on the atom-centered grid and the part through the box density.
    pub(super) fn solvent_matrix(&self, eval: &CrystalSolvationEval) -> Result<DMatrix<R>> {
        let Some(workspace) = self.solvation.get() else {
            return Err(invalid("the reaction field of the ground state is missing"));
        };
        let n = self.grid.len();
        let scalar: Vec<R> = eval.v_solv_atom.iter().map(|&v| R::constant(v)).collect();
        let zero = vec![R::ZERO; n];
        let vector = std::array::from_fn(|_| zero.clone());
        let mut out = self
            .potential_matrix(0, &scalar, &vector, &zero)
            .map(|z| z.re);
        out += workspace
            .box_fock::<R>(0, &eval.box_potential)?
            .map(|z| z.re);
        Ok((&out + out.transpose()) * R::constant(0.5))
    }

    /// The derivative of the continuum solution at the density matrix `ground` along the density
    /// matrix `x`, both real at Gamma: the potential, the gradient of the potential, the force on
    /// the nuclei and the strain derivative. Central differences of two solves of the continuum
    /// model, each to a residual far below the step, which moves the density by `relative` of its
    /// largest element. `None` for a vanishing `x`.
    pub(super) fn gamma_solvent_change(
        &self,
        ground: &DMatrix<R>,
        x: &DMatrix<R>,
        relative: R,
    ) -> Result<Option<CrystalSolvationEval>> {
        let Some(workspace) = self.solvation.get() else {
            return Err(invalid("the reaction field of the ground state is missing"));
        };
        let largest = |a: &DMatrix<R>| a.iter().fold(R::ZERO, |m, v| m.larger(v.mag()));
        let size = largest(x).report();
        if size == 0. {
            return Ok(None);
        }
        let step = R::constant(relative.report() * largest(ground).report() / size);
        let at = |d: DMatrix<R>| -> Result<CrystalSolvationEval> {
            let d = (&d + d.transpose()) * R::constant(0.5);
            let complex = d.map(|v| Complex::new(v, R::ZERO));
            let rho = self
                .channel_density(std::slice::from_ref(&complex), false)?
                .0;
            workspace.evaluate(&self.ctx, self, &rho, &[complex], 1e-12)
        };
        let mut plus = at(ground + x * step)?;
        let minus = at(ground - x * step)?;
        let scale = 0.5 / step.report();
        for (p, m) in plus
            .v_solv_atom
            .iter_mut()
            .zip(&minus.v_solv_atom)
            .chain(plus.box_potential.iter_mut().zip(&minus.box_potential))
        {
            *p = (*p - *m) * scale;
        }
        let rows = plus
            .grad_v_solv_atom
            .iter_mut()
            .zip(&minus.grad_v_solv_atom)
            .chain(plus.nuclear_forces.iter_mut().zip(&minus.nuclear_forces))
            .chain(
                plus.continuum_virial
                    .iter_mut()
                    .zip(&minus.continuum_virial),
            );
        for (p, m) in rows {
            for k in 0..3 {
                p[k] = (p[k] - m[k]) * scale;
            }
        }
        Ok(Some(plus))
    }

    /// The pseudo-state of the symmetric matrix `x` (real, atomic-orbital basis): its eigenvectors
    /// are the bands, its eigenvalues the occupations and every field of the state is zero.
    pub(super) fn pseudo_state(&self, x: &DMatrix<R>) -> Result<State<R>> {
        let (m, n) = (self.m(), self.grid.len());
        let (eigenvalues, eigenvectors) = mandacaru_math::linalg::checked_lower_symmetric(
            (x + x.transpose()) * R::constant(0.5),
        )?;
        let coefficients: Matrix<R> = eigenvectors.map(|v| Complex::new(v, R::ZERO));
        Ok(State {
            coefficients: vec![coefficients],
            occupations: vec![eigenvalues.iter().copied().collect()],
            eigenvalues: vec![vec![R::ZERO; m]],
            hartree: vec![R::ZERO; n],
            scalar: vec![vec![R::ZERO; n]],
            vector: vec![],
            tau_slope: vec![],
            energy_density: vec![R::ZERO; n],
            channels: 1,
            adjoint_density: vec![R::ZERO; n],
            total_gradient: vec![],
            nonlocal_b: None,
            nonlocal_reach: 0.,
            exchange_fraction: 0.,
            exchange_omega: 0.,
            degeneracy: 1.,
            solvation: None,
        })
    }

    /// The forces (Hartree/Bohr, minus the gradient) on the atoms of a variational state at
    /// Gamma: `one` is the spin-summed density matrix `gamma` of the atomic-orbital basis,
    /// `weighted` its energy-weighted density `W` (the weight of `-tr[W dS]`) and `forms` the
    /// Coulomb forms of the two-body density, `(lambda_k, X_k)` with the symmetric atomic-orbital
    /// matrix `X_k` of the density `rho_k = sum X_k phi phi` and the energy `lambda_k/2 (rho_k|rho_k)`.
    /// The Ewald repulsion of the nuclei is included. With `madelung_electrons` (the electron count
    /// of the exchange-corrected reference energy `E_nn + v_M N / 2`) the stress `(1/V) dE/d eps`
    /// (Hartree/Bohr^3) is returned too: the sweeps of the passes, the strain derivative of the
    /// Ewald structure terms of the Coulomb forms and of the nuclear attraction, the nuclear
    /// repulsion and the Madelung constant.
    pub fn variational_forces(
        &self,
        basis: &Basis,
        one: &DMatrix<R>,
        weighted: &DMatrix<R>,
        forms: &[(R, DMatrix<R>)],
        madelung_electrons: Option<f64>,
    ) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
        self.variational_forces_with(basis, one, weighted, forms, madelung_electrons, vec![])
    }

    /// [`Self::variational_forces`] with further passes of the sweep (a functional on a grid, the
    /// exact exchange of a density), after the forms.
    pub(super) fn variational_forces_with(
        &self,
        basis: &Basis,
        one: &DMatrix<R>,
        weighted: &DMatrix<R>,
        forms: &[(R, DMatrix<R>)],
        madelung_electrons: Option<f64>,
        extra: Vec<(State<R>, gradient::Part)>,
    ) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
        if self.kpoints.len() != 1 {
            return Err(invalid(
                "the variational force of a NAO crystal is built at Gamma (fold the mesh into a supercell)",
            ));
        }
        let atoms = self.grid.rules.len();
        let mut total = gradient::nuclear_repulsion_forces(self, &self.grid);
        let mut explicit = [[0.; 3]; 3];
        let stress = madelung_electrons.is_some();
        let density = |state: &State<R>| -> Vec<R> {
            let c = &state.coefficients[0];
            let (re, im) = self.bloch_k(0).value.bands(c);
            (0..self.grid.len())
                .map(|g| {
                    (0..self.m())
                        .map(|j| {
                            state.occupations[0][j]
                                * (re[(g, j)] * re[(g, j)] + im[(g, j)] * im[(g, j)])
                        })
                        .sum()
                })
                .collect()
        };
        let add = |explicit: &mut [[f64; 3]; 3], v: [[R; 3]; 3], scale: f64| {
            for i in 0..3 {
                for j in 0..3 {
                    explicit[i][j] += scale * v[i][j].report();
                }
            }
        };
        let no_charges = vec![0.; self.charges.len()];
        // One sweep of the grid for all the passes (see `derivatives_core`).
        let mut states: Vec<(State<R>, gradient::Part)> =
            vec![(self.pseudo_state(one)?, gradient::Part::OneBody)];
        if stress {
            // The nuclear attraction of the density of `gamma`: the Ewald structure terms that
            // couple the electrons to the nuclei (the whole-functional virial less its
            // electron-electron part).
            let rho = density(&states[0].0);
            let with = self.es.virial_at(&self.grid, &rho, &self.charges, None);
            let without = self.es.virial_at(&self.grid, &rho, &no_charges, None);
            add(&mut explicit, with, 1.);
            add(&mut explicit, without, -1.);
        }
        // The overlap pass: the bands of `W` with unit occupations and `W`'s eigenvalues.
        let mut overlap = self.pseudo_state(weighted)?;
        overlap.eigenvalues = vec![overlap.occupations[0].clone()];
        overlap.occupations = vec![vec![R::ONE; self.m()]];
        states.push((overlap, gradient::Part::Overlap));
        // With fitted integrals the forms are the fit's: their terms are built here and the
        // passes only carry their bands.
        let mut given = vec![];
        let grid_forms = if self.fit_coulomb {
            let pseudo = forms
                .iter()
                .map(|(_, x)| self.pseudo_state(x))
                .collect::<Result<Vec<_>>>()?;
            given = vec![None, None];
            given.extend(
                self.fitted_form_terms(forms, &pseudo, stress)?
                    .into_iter()
                    .map(Some),
            );
            states.extend(pseudo.into_iter().map(|s| (s, gradient::Part::Field)));
            &[]
        } else {
            forms
        };
        for (lambda, x) in grid_forms {
            let mut state = self.pseudo_state(x)?;
            let rho: Vec<R> = density(&state);
            if stress {
                // `lambda/2 (rho|rho)`: the electron-electron Ewald terms of the form.
                add(
                    &mut explicit,
                    self.es.virial_at(&self.grid, &rho, &no_charges, None),
                    lambda.report(),
                );
            }
            let half = R::constant(0.5);
            let v = self.es.hartree(&self.grid, &rho)?;
            let u = self.es.hartree_adjoint(&self.grid, &rho)?;
            state.hartree = v
                .iter()
                .zip(&u)
                .map(|(a, b)| (*a + *b) * half * *lambda)
                .collect();
            state.adjoint_density = rho.iter().map(|r| *r * *lambda).collect();
            states.push((state, gradient::Part::Hartree));
        }
        states.extend(extra);
        let passes: Vec<(&State<R>, gradient::Part)> =
            states.iter().map(|(s, p)| (s, *p)).collect();
        let explicit_virial = stress.then(|| {
            // The nuclear repulsion and the Madelung constant of the reference energy.
            let enn = gradient::nuclear_repulsion_virial(self, &self.grid);
            let (_, vm) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
            let n = madelung_electrons.unwrap_or(0.);
            std::array::from_fn(|i| {
                std::array::from_fn(|j| explicit[i][j] + enn[i][j] + n * vm[i][j])
            })
        });
        let (forces, sigma) = gradient::derivatives_sweep_given(
            self,
            &passes,
            basis,
            stress,
            explicit_virial,
            !self.fit_coulomb,
            given,
        )?;
        debug_assert_eq!(total.len(), atoms);
        for (t, f) in total.iter_mut().zip(forces) {
            for k in 0..3 {
                t[k] += f[k];
            }
        }
        Ok((total, sigma))
    }

    /// The force on the atoms of a variational state at Gamma from its density matrices
    /// `active_one` (`na x na`) and `active_two` (`na^4`) over the model's active orbitals (the
    /// spin-summed, Hermitian parts), the frozen and active orbital indices of its model, on the
    /// Hartree-Fock `state` of the crystal: the densities are relaxed for the response of the
    /// orbitals (one coupled-perturbed solve), turned into the density matrices of the atomic
    /// orbitals and differentiated by [`Self::variational_forces`]. Returns the forces, the
    /// energy of the relaxed densities (to compare with the state's), and the stationarity of the
    /// reference. A double-factorized model (`factorized`) adds the response of its truncated
    /// leaves to the two-body density.
    #[allow(clippy::too_many_arguments)]
    pub fn relaxed_variational_forces(
        &self,
        ctx: &Context,
        basis: &Basis,
        state: &State<R>,
        orbitals: (&[usize], &[usize]),
        densities: (&[R], &[R]),
        factorized: Option<&DoubleFactorized<R>>,
        stress: bool,
    ) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>, R, R)> {
        if self.kpoints.len() != 1 || state.channels != 1 {
            return Err(invalid(
                "the variational force of a NAO crystal is built at Gamma, spin-restricted",
            ));
        }
        let m = self.m();
        let electrons: R = state.occupations[0].iter().copied().sum();
        let count = electrons.report().round() as usize;
        if (electrons.report() - count as f64).abs() > 1e-6 || count % 2 != 0 {
            return Err(invalid(
                "the variational force of a NAO crystal needs a closed-shell solution with an even integer electron count (no smearing)",
            ));
        }
        // The orbitals of the model, whose densities these are.
        let c = self.model_orbitals(state)?;
        let imag_tol = if std::mem::size_of::<R>() == 4 {
            1e-5
        } else {
            1e-8
        };
        if c.iter().any(|z| z.im.mag() > R::constant(imag_tol)) {
            return Err(invalid("the variational force needs real Gamma orbitals"));
        }
        let c_complex = c.clone();
        let c: DMatrix<R> = c.map(|z| z.re);
        // A solvated reference's reaction field is part of the model: its potential in the
        // one-body operator, the rest of its free energy in the constant.
        let reaction = self.reference_reaction(state)?;
        let mut h_ao = (&self.kinetic[0] + &self.nuclear[0]).map(|z| z.re);
        if let Some(reaction) = &reaction {
            h_ao += &reaction.field;
        }
        let one = c.transpose() * h_ao * &c;
        let two = self.pair_tensor(ctx, &c_complex)?;
        // `(pr|qs) = <pq|rs>`.
        let integral = |p: usize, r: usize, q: usize, s: usize| {
            two.as_slice()[((p * m + q) * m + r) * m + s].re
        };
        let eri = response_eri(ctx, m, integral)?;
        // The two-body density the integrals are differentiated with, and what the model's energy
        // adds to the dense one at the solver's density.
        let (active_two, offset) = match factorized {
            None => (std::borrow::Cow::Borrowed(densities.1), R::ZERO),
            Some(factorized) => {
                let active = orbitals.1;
                let (density, offset) = factorized_density(
                    ctx,
                    factorized,
                    active.len(),
                    |p, r, q, s| integral(active[p], active[r], active[q], active[s]),
                    densities.1,
                )?;
                (std::borrow::Cow::Owned(density), offset)
            }
        };
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let nuclear = R::constant(self.es.nuclear_repulsion + vm * count as f64 / 2.)
            + reaction.as_ref().map_or(R::ZERO, |r| r.shift);
        // The step of the continuum's central differences.
        let relative = R::constant(1e-3);
        let sym = |x: &DMatrix<R>| (x + x.transpose()) * R::constant(0.5);
        // The response of the reaction field between the model's orbitals.
        let respond = |x: &DMatrix<R>| -> Result<DMatrix<R>> {
            let Some(reference) = &reaction else {
                return Ok(DMatrix::zeros(m, m));
            };
            let change = &c * sym(x) * c.transpose();
            Ok(
                match self.gamma_solvent_change(&reference.density, &change, relative)? {
                    Some(change) => c.transpose() * self.solvent_matrix(&change)? * &c,
                    None => DMatrix::zeros(m, m),
                },
            )
        };
        let response: Option<cphf::Reaction<'_, R>> = match &reaction {
            Some(_) => Some(&respond),
            None => None,
        };
        let identity = DMatrix::<R>::identity(m, m);
        // The orbital response is that of the model's Fock operator `h + 2J - K`: the crystal's
        // occupied levels also carry the isolated-hole constant `v_M` of its exchange, a constant
        // of the idempotent density that no orbital rotation sees, so it is removed from their
        // levels (as `spinor_model` does).
        let shift = R::constant(vm);
        let levels: Vec<R> = state.eigenvalues[0]
            .iter()
            .enumerate()
            .map(|(p, e)| if p < count / 2 { *e - shift } else { *e })
            .collect();
        let relaxed = closed_shell::relax(
            ctx,
            &closed_shell::ClosedShell {
                reaction: response,
                eri: &eri,
                one: &one,
                nuclear,
                orbitals: &identity,
                energies: &levels,
                occupied: count / 2,
                frozen: orbitals.0,
                active: orbitals.1,
                rotation: None,
                active_one: densities.0,
                active_two: &active_two,
                matrix_free_above: cphf::MATRIX_FREE_ABOVE,
            },
        )?;
        let cluster_tol = if std::mem::size_of::<R>() == 4 {
            1e-5
        } else {
            1e-10
        };
        if relaxed
            .cluster
            .iter()
            .any(|v| v.mag() > R::constant(cluster_tol))
        {
            return Err(invalid(
                "the variational force of a crystal state that mixes exactly degenerate orbitals is not built",
            ));
        }
        let one_ao = &c * sym(&relaxed.gamma) * c.transpose();
        let weighted = -(&c * sym(&relaxed.sigma) * c.transpose());
        let forms: Vec<(R, DMatrix<R>)> = relaxed
            .forms
            .iter()
            .map(|f| (f.lambda, &c * f.dense() * c.transpose()))
            .collect();
        // The reaction field moves with the atoms: the free energy of the reference density `D`
        // plus `tr[X V[D]]` of the relaxed density `P = D + X`, whose explicit derivative is that
        // of the free energy at `D` and its change along `X`.
        let mut extra: Vec<(State<R>, gradient::Part)> = vec![];
        let mut fields = vec![];
        if let Some(reference) = &reaction {
            let x = &one_ao - &reference.density;
            let change = self.gamma_solvent_change(&reference.density, &x, relative)?;
            // `D` moves in the potential of `D` and of the change, `X` in that of `D`.
            let mut of_density = reference.eval.clone();
            if let Some(change) = &change {
                for (v, d) in of_density.v_solv_atom.iter_mut().zip(&change.v_solv_atom) {
                    *v += *d;
                }
                for (g, d) in of_density
                    .grad_v_solv_atom
                    .iter_mut()
                    .zip(&change.grad_v_solv_atom)
                {
                    for k in 0..3 {
                        g[k] += d[k];
                    }
                }
            }
            for (density, eval) in [
                (&reference.density, of_density),
                (&x, reference.eval.clone()),
            ] {
                let mut pass = self.pseudo_state(density)?;
                pass.scalar = vec![eval.v_solv_atom.iter().map(|&v| R::constant(v)).collect()];
                pass.solvation = Some(eval);
                extra.push((pass, gradient::Part::Field));
            }
            fields.push(reference.eval.clone());
            fields.extend(change);
        }
        let (mut forces, mut sigma) = self.variational_forces_with(
            basis,
            &one_ao,
            &weighted,
            &forms,
            stress.then_some(count as f64),
            extra,
        )?;
        // The nuclei and the continuum at fixed density matrices, beside the grid's sweeps.
        let volume = self.grid.cell.given_volume();
        for field in &fields {
            for (force, f) in forces.iter_mut().zip(&field.nuclear_forces) {
                for k in 0..3 {
                    force[k] += f[k];
                }
            }
            if let Some(sigma) = &mut sigma {
                let v = &field.continuum_virial;
                for i in 0..3 {
                    for j in 0..3 {
                        sigma[i][j] += 0.5 * (v[i][j] + v[j][i]) / volume;
                    }
                }
            }
        }
        Ok((forces, sigma, relaxed.energy + offset, relaxed.stationarity))
    }
}

/// The two-body density `Gamma'` (`n^4`, `Gamma_{pqrs}` of `<pq|rs>`) whose contraction with a
/// change of the integrals is the change of the energy of the double-factorized model
/// `factorized` at the density `density` over its `n` active orbitals with integrals
/// `integral(p, r, q, s) = (pr|qs)`: the density plus the pivot adjoint of the Cholesky
/// factorization of the tensor at the truncated leaves ([`truncation_response`]; fixed pivots and
/// kept sets). Also returns `E_model - E_dense(Gamma')`, so that the relaxed energy of `Gamma'`
/// plus it is the energy of the model.
pub(crate) fn factorized_density<R: MolecularReal>(
    ctx: &Context,
    factorized: &DoubleFactorized<R>,
    n: usize,
    integral: impl Fn(usize, usize, usize, usize) -> R,
    density: &[R],
) -> Result<(Vec<R>, R)> {
    let eri = pair_eri(ctx, n, &integral)?;
    let identity = DMatrix::<R>::identity(n, n);
    let response = truncation_response(ctx, &eri, factorized, &identity, density)?;
    let n2 = n * n;
    let _memory = ctx.reserve(product(&[n2, n2, 2 * std::mem::size_of::<R>()])?)?;
    // `dE = <Z, dW[:, S]> - <C, dW[S, S]>`, `W` the pair matrix `(ak|bd)` and `S` the pivots.
    let pivots: Vec<usize> = response
        .plan
        .pivots
        .iter()
        .map(|&s| {
            let (p, r) = unpack_pair(s);
            p * n + r
        })
        .collect();
    let mut delta = DMatrix::<R>::zeros(n2, n2);
    for (s, &column) in pivots.iter().enumerate() {
        for x in 0..n2 {
            delta[(x, column)] += response.z[(x, s)];
        }
        for (t, &other) in pivots.iter().enumerate() {
            delta[(column, other)] -= response.c[(s, t)];
        }
    }
    // Averaged over the eight permutations under which the integrals are invariant.
    let eighth = R::constant(0.125);
    let mut out = density.to_vec();
    let mut added = R::ZERO;
    for a in 0..n {
        for k in 0..n {
            for b in 0..n {
                for d in 0..n {
                    let mut sum = R::ZERO;
                    for (x, y) in [
                        (a * n + k, b * n + d),
                        (k * n + a, b * n + d),
                        (a * n + k, d * n + b),
                        (k * n + a, d * n + b),
                    ] {
                        sum += delta[(x, y)] + delta[(y, x)];
                    }
                    let value = sum * eighth;
                    // `(ak|bd) = <ab|kd>`; the energy is `1/2 sum Gamma <..>`.
                    out[((a * n + b) * n + k) * n + d] += value + value;
                    added += value * integral(a, k, b, d);
                }
            }
        }
    }
    Ok((out, response.energy - added))
}
