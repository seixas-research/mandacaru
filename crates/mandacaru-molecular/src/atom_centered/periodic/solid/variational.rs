//! The analytic force of a variational density on the crystal: the energy of a generalized state
//! `E = tr[gamma h] + 1/2 sum_k lambda_k (rho_k|rho_k) + E_nn` differentiated at fixed orbital
//! coefficients with the energy-weighted overlap term. Each piece is the derivative of the
//! converged-state functional ([`super::super::gradient::derivatives_of`]) fed by a pseudo-state
//! whose bands are the eigenvectors of one symmetric matrix of the atomic-orbital basis.
use super::{Matrix, Solid, State};
use crate::integrals::{packed_len, pair, unpack_pair, Eri, DEFAULT_CHOLESKY_TOLERANCE_HA};
use crate::variational_gradient::{closed_shell, cphf};
use crate::{atom_centered::periodic::gradient, invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

impl<R: MolecularReal> Solid<R> {
    /// The pseudo-state of the symmetric matrix `x` (real, atomic-orbital basis): its eigenvectors
    /// are the bands, its eigenvalues the occupations and every field of the state is zero.
    pub(super) fn pseudo_state(&self, x: &DMatrix<R>) -> State<R> {
        let (m, n) = (self.m(), self.grid.len());
        let eigen = ((x + x.transpose()) * R::constant(0.5)).symmetric_eigen();
        let coefficients: Matrix<R> = eigen.eigenvectors.map(|v| Complex::new(v, R::ZERO));
        State {
            coefficients: vec![coefficients],
            occupations: vec![eigen.eigenvalues.iter().copied().collect()],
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
        }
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
        if self.kpoints.len() != 1 {
            return Err(invalid(
                "the variational force of a NAO-AE crystal is built at Gamma (fold the mesh into a supercell)",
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
            vec![(self.pseudo_state(one), gradient::Part::OneBody)];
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
        let mut overlap = self.pseudo_state(weighted);
        overlap.eigenvalues = vec![overlap.occupations[0].clone()];
        overlap.occupations = vec![vec![R::ONE; self.m()]];
        states.push((overlap, gradient::Part::Overlap));
        for (lambda, x) in forms {
            let mut state = self.pseudo_state(x);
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
        let passes: Vec<(&State<R>, gradient::Part)> =
            states.iter().map(|(s, p)| (s, *p)).collect();
        let (forces, sigma) = gradient::derivatives_core(
            self,
            &passes,
            basis,
            stress,
            stress.then(|| {
                // The nuclear repulsion and the Madelung constant of the reference energy.
                let enn = gradient::nuclear_repulsion_virial(self, &self.grid);
                let (_, vm) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
                let n = madelung_electrons.unwrap_or(0.);
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| explicit[i][j] + enn[i][j] + n * vm[i][j])
                })
            }),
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
    /// reference.
    pub fn relaxed_variational_forces(
        &self,
        ctx: &Context,
        basis: &Basis,
        state: &State<R>,
        orbitals: (&[usize], &[usize]),
        densities: (&[R], &[R]),
        stress: bool,
    ) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>, R, R)> {
        if self.kpoints.len() != 1 || state.channels != 1 {
            return Err(invalid(
                "the variational force of a NAO-AE crystal is built at Gamma, spin-restricted",
            ));
        }
        let m = self.m();
        let electrons: R = state.occupations[0].iter().copied().sum();
        let count = electrons.report().round() as usize;
        if (electrons.report() - count as f64).abs() > 1e-6 || count % 2 != 0 {
            return Err(invalid(
                "the variational force of a NAO-AE crystal needs a closed-shell solution with an even integer electron count (no smearing)",
            ));
        }
        let mut c = state.coefficients[0].clone();
        super::real_phase(&mut c);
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
        let h_ao = (&self.kinetic[0] + &self.nuclear[0]).map(|z| z.re);
        let one = c.transpose() * h_ao * &c;
        let two = self.pair_tensor(ctx, &c_complex)?;
        let size = packed_len(packed_len(m)?)?;
        let mut values = ctx.allocate::<R>(size)?;
        for a in 0..packed_len(m)? {
            let (p, r) = unpack_pair(a);
            for b in 0..=a {
                let (q, s) = unpack_pair(b);
                values.as_mut_slice()[pair(a, b)] =
                    two.as_slice()[((p * m + q) * m + r) * m + s].re;
            }
        }
        let eri = Eri::Packed { m, values }.cholesky(ctx, DEFAULT_CHOLESKY_TOLERANCE_HA / 10.)?;
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let nuclear = R::constant(self.es.nuclear_repulsion + vm * count as f64 / 2.);
        let identity = DMatrix::<R>::identity(m, m);
        let relaxed = closed_shell::relax(
            ctx,
            &closed_shell::ClosedShell {
                eri: &eri,
                one: &one,
                nuclear,
                orbitals: &identity,
                energies: &state.eigenvalues[0],
                occupied: count / 2,
                frozen: orbitals.0,
                active: orbitals.1,
                rotation: None,
                active_one: densities.0,
                active_two: densities.1,
                matrix_free_above: cphf::MATRIX_FREE_ABOVE,
            },
        )?;
        let cluster_tol = if std::mem::size_of::<R>() == 4 {
            1e-5
        } else {
            1e-10
        };
        if relaxed.cluster.iter().any(|v| v.mag() > R::constant(cluster_tol)) {
            return Err(invalid(
                "the variational force of a crystal state that mixes exactly degenerate orbitals is not built",
            ));
        }
        let sym = |x: &DMatrix<R>| (x + x.transpose()) * R::constant(0.5);
        let one_ao = &c * sym(&relaxed.gamma) * c.transpose();
        let weighted = -(&c * sym(&relaxed.sigma) * c.transpose());
        let forms: Vec<(R, DMatrix<R>)> = relaxed
            .forms
            .iter()
            .map(|f| (f.lambda, &c * f.dense() * c.transpose()))
            .collect();
        let (forces, sigma) = self.variational_forces(
            basis,
            &one_ao,
            &weighted,
            &forms,
            stress.then_some(count as f64),
        )?;
        Ok((forces, sigma, relaxed.energy, relaxed.stationarity))
    }
}
