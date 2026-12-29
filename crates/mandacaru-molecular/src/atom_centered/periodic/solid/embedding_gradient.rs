//! The analytic force and stress of a variational state of an embedded crystal model at Gamma.
//!
//! The model orbitals span the S-complement of the environment orbitals `cb`: the active
//! localized orbitals `ca` turned into the eigenvectors of the Kohn-Sham Fock operator `F` of
//! the whole system among themselves, and the virtual Kohn-Sham orbitals. With `D_t` the
//! Kohn-Sham density, `D_a` that of `ca` and `D` the variational one (all spin summed), the
//! energy is
//! `E = E_nn + v_M N_a/2 + E_KS[D_t] - E_KS[D_a] + tr[(D - D_a) (F[D_t] - F[D_a])]
//!      + tr[D (T + V)] + two-body(D2)`
//! (the projector vanishes in the complement). It is made stationary in the orbitals by
//! multipliers on the canonical conditions of the model orbitals, on the localization conditions
//! (Pipek-Mezey or SPADE) and on the Kohn-Sham conditions (a coupled-perturbed solve with the
//! functional's kernel), and then differentiated at fixed coefficients: the sweeps of the
//! Coulomb forms, of the functional on the grid and of its exact exchange, and the
//! energy-weighted overlap term.
use super::{fock::Pass, Matrix, Options, Solid, State};
use crate::atom_centered::periodic::gradient::Part;
use crate::atom_centered::periodic::nonlocal;
use crate::atom_centered::periodic::response::gradient::{
    series, Density, NonlocalGround, Potential,
};
use crate::atom_centered::periodic::solvation::CrystalSolvationEval;
use crate::double_factorized::DoubleFactorized;
use crate::embedding::EmbeddingSpec;
use crate::variational_gradient::{extended_rdms, two_body_forms};
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{linalg::eigen, raised_tolerance, Context, Result};
use mandacaru_models::Semilocal;
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;

/// The forces (Hartree/Bohr), the stress when asked, the energy of the model at the state's
/// densities and the largest residual of the stationarity of the Lagrangian.
pub(crate) type Embedded<R> = (Vec<[f64; 3]>, Option<[[f64; 3]; 3]>, R, R);

/// The densities of a variational state over the model's frozen and active orbitals.
pub(crate) struct Densities<'a, R: MolecularReal> {
    pub frozen: &'a [usize],
    pub active: &'a [usize],
    /// Spin-summed one- and two-body density matrices of the active orbitals.
    pub one: &'a [R],
    pub two: &'a [R],
    /// The truncated leaves of a double-factorized model.
    pub factorized: Option<&'a DoubleFactorized<R>>,
}

fn sym<R: MolecularReal>(x: &DMatrix<R>) -> DMatrix<R> {
    (x + x.transpose()) * R::constant(0.5)
}

fn complex<R: MolecularReal>(x: &DMatrix<R>) -> Matrix<R> {
    x.map(|v| Complex::new(v, R::ZERO))
}

fn largest<R: MolecularReal>(x: &DMatrix<R>) -> R {
    x.iter().fold(R::ZERO, |m, v| m.larger(v.mag()))
}

/// The ground density and functional a kernel and the grid passes read.
struct Ground<'a, R: MolecularReal> {
    state: &'a State<R>,
    kind: Semilocal,
    /// The converged point fields of the density.
    pass: Pass<R>,
    density: Density<R>,
    /// The rVV10 pair sum about this density.
    nonlocal: Option<NonlocalGround<'a, R>>,
    /// The density matrix of the ground state.
    matrix: DMatrix<R>,
}

impl<R: MolecularReal> Solid<R> {
    /// A symmetric density matrix of the atomic orbitals as one block of S-orthonormal orbitals
    /// and their (signed) occupations, as the exact exchange of a block needs them.
    fn decomposed(&self, x: &DMatrix<R>) -> Result<(Matrix<R>, Vec<R>)> {
        let inverse_root = self.orthogonalizer(0)?;
        let root = self.overlap_k(0) * &inverse_root;
        let (values, vectors) = eigen(super::hermitian(&(root.adjoint() * complex(x) * &root)))?;
        Ok((inverse_root * vectors, values.to_vec()))
    }

    /// Point density, gradient and kinetic density of a density matrix.
    fn point_fields(
        &self,
        x: &DMatrix<R>,
        gradient: bool,
    ) -> Result<(Vec<R>, [Vec<R>; 3], Vec<R>)> {
        self.channel_density(&[complex(&sym(x))], gradient)
    }

    fn spin_halves(&self, x: &DMatrix<R>, gradient: bool) -> Result<Density<R>> {
        let (rho, grad, tau) = self.point_fields(x, gradient)?;
        let half = R::constant(0.5);
        let scaled = |v: &[R]| -> Vec<R> { v.iter().map(|a| half * *a).collect() };
        Ok(Density {
            n: std::array::from_fn(|_| scaled(&rho)),
            grad: std::array::from_fn(|_| std::array::from_fn(|a| scaled(&grad[a]))),
            tau: std::array::from_fn(|_| scaled(&tau)),
        })
    }

    /// The derivative of the reaction field of the ground density along the density matrix `x`:
    /// its potential (with the constant that aligns it to the bulk solvent), the gradient of the
    /// potential, the force on the nuclei and the strain derivative, all on the atom-centered
    /// grid; `None` in the gas phase. Central differences of two solves of the continuum model,
    /// each to a residual far below the step.
    fn solvent_response(
        &self,
        ground: &Ground<'_, R>,
        x: &DMatrix<R>,
    ) -> Result<Option<CrystalSolvationEval>> {
        if ground.pass.solvation_eval.is_none() {
            return Ok(None);
        }
        let Some(workspace) = self.solvation.get() else {
            return Err(invalid("the reaction field of the ground state is missing"));
        };
        let size = largest(x).report();
        if size == 0. {
            return Ok(None);
        }
        // The densities move by a thousandth of the largest ground matrix element.
        let step = R::constant(1e-3 * largest(&ground.matrix).report() / size);
        let at = |d: DMatrix<R>| -> Result<CrystalSolvationEval> {
            let rho = self.point_fields(&d, false)?.0;
            workspace.evaluate(&self.ctx, self, &rho, &[complex(&sym(&d))], 1e-12)
        };
        let mut plus = at(&ground.matrix + x * step)?;
        let minus = at(&ground.matrix - x * step)?;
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

    /// The point potentials of the functional's second derivative along the density `x`, with
    /// the derivative of the reaction field along it (whose box part has no point potential).
    fn kernel_fields(
        &self,
        ground: &Ground<'_, R>,
        x: &DMatrix<R>,
    ) -> Result<(Potential<R>, Option<CrystalSolvationEval>)> {
        let gradient = ground.kind.gradient() || ground.kind.meta();
        let delta = self.spin_halves(x, gradient)?;
        let first = series(ground.kind, &ground.density, &delta)?.first;
        let half = R::constant(0.5);
        let mean = |a: &[R], b: &[R]| -> Vec<R> {
            a.iter().zip(b).map(|(a, b)| half * (*a + *b)).collect()
        };
        let s = mean(&first.s[0], &first.s[1]);
        let t = mean(&first.t[0], &first.t[1]);
        let v: [Vec<R>; 3] = std::array::from_fn(|a| mean(&first.v[0][a], &first.v[1][a]));
        let mut potential = Potential {
            s: [s.clone(), s],
            v: [v.clone(), v],
            t: [t.clone(), t],
        };
        if let Some(nl) = &ground.nonlocal {
            let [first, _] = nl.along(&delta);
            for spin in 0..2 {
                potential.add_curve(spin, R::ONE, &first);
            }
        }
        let response = self.solvent_response(ground, x)?;
        if let Some(response) = &response {
            for spin in 0..2 {
                for (a, b) in potential.s[spin].iter_mut().zip(&response.v_solv_atom) {
                    *a += R::constant(*b);
                }
            }
        }
        Ok((potential, response))
    }

    /// What the rVV10 pair sum adds to the sweep of the response density `x` beside the
    /// potential against `x`: the weight derivative of the pair sum (added to the integrand of
    /// `state` with `sign`), and the explicit derivative of its pair distances (returned).
    fn nonlocal_response(
        &self,
        ground: &Ground<'_, R>,
        x: &DMatrix<R>,
        sign: R,
        state: &mut State<R>,
    ) -> Result<Option<nonlocal::Curve<R>>> {
        let Some(nl) = &ground.nonlocal else {
            return Ok(None);
        };
        let delta = self.spin_halves(x, true)?;
        let [first, _] = nl.along(&delta);
        for (g, e) in state.energy_density.iter_mut().enumerate() {
            let mut potential = nl.potential.0[g] * (delta.n[0][g] + delta.n[1][g]);
            for a in 0..3 {
                potential += nl.potential.1[a][g] * (delta.grad[0][a][g] + delta.grad[1][a][g]);
            }
            *e += sign * (first.energy[g] - potential);
        }
        Ok(Some(first))
    }

    /// The `+U` potentials (restricted: one channel, one matrix per shell) of the density matrix
    /// `x`; without the constant part when `linear`.
    fn hubbard_field(&self, x: &DMatrix<R>, exact: f64, linear: bool) -> Result<Vec<DMatrix<R>>> {
        let occupations = self.hubbard_occupations_of(&[complex(&sym(x))], 1, exact);
        let mut v = self.hubbard_potentials(&occupations, &[])?.1.remove(0);
        if linear {
            let zero =
                self.hubbard_occupations_of(&[Matrix::<R>::zeros(self.m(), self.m())], 1, exact);
            for (v, v0) in v.iter_mut().zip(&self.hubbard_potentials(&zero, &[])?.1[0]) {
                *v -= v0;
            }
        }
        Ok(v)
    }

    /// The derivative with respect to the overlap of `E_U[D_t] + tr[R V_U(D_t)] - E_U[D_a]
    /// - tr[delta V_U(D_a)]` at fixed densities (the Loewdin shells move with the overlap only).
    fn hubbard_overlap_weight(
        &self,
        exact: f64,
        total: (&DMatrix<R>, &DMatrix<R>),
        active: (&DMatrix<R>, &DMatrix<R>),
    ) -> Result<DMatrix<R>> {
        let mut out = Matrix::<R>::zeros(self.m(), self.m());
        for ((d, response), sign) in [(total, R::ONE), (active, -R::ONE)] {
            let v = self.hubbard_field(d, exact, false)?;
            let dv = self.hubbard_field(response, exact, true)?;
            let z = self.hubbard_overlap_response(0, &complex(&sym(&(d + response))), &v)
                + self.hubbard_overlap_response(0, &complex(&sym(d)), &dv);
            out += z * Complex::new(sign, R::ZERO);
        }
        Ok(sym(&out.map(|z| z.re)))
    }

    /// `dF/dD . x`: the Hartree (or fitted), exchange-correlation, `+U` and exact-exchange
    /// response of the Kohn-Sham operator at the density of `ground`.
    fn kernel(&self, ground: &Ground<'_, R>, x: &DMatrix<R>) -> Result<DMatrix<R>> {
        let x = sym(x);
        let n = self.grid.len();
        let (v, reaction) = self.kernel_fields(ground, &x)?;
        let mut scalar = v.s[0].clone();
        let (orbitals, values) = self.decomposed(&x)?;
        let rho = self.point_fields(&x, false)?.0;
        let mut matrix = DMatrix::<R>::zeros(self.m(), self.m());
        if self.fit_coulomb {
            let coulomb = self.fitted_coulomb(&rho, &[orbitals], &[values])?;
            for (a, b) in scalar.iter_mut().zip(&coulomb.potential) {
                *a += *b;
            }
            if let Some(local) = coulomb.matrix {
                matrix += local.map(|z| z.re);
            }
        } else {
            for (a, b) in scalar.iter_mut().zip(self.gradient_hartree(&rho)?) {
                *a += b;
            }
        }
        debug_assert_eq!(scalar.len(), n);
        if let (Some(reaction), Some(workspace)) = (&reaction, self.solvation.get()) {
            matrix += workspace
                .box_fock::<R>(0, &reaction.box_potential)?
                .map(|z| z.re);
        }
        matrix += self
            .potential_matrix(0, &scalar, &v.v[0], &v.t[0])
            .map(|z| z.re);
        if self.has_hubbard() {
            let v = self.hubbard_field(&x, ground.state.exchange_fraction, true)?;
            matrix += self.hubbard_fock(0, &v).map(|z| z.re);
        }
        if ground.state.exchange_fraction > 0. {
            for (sign, part) in self.signed_parts(&x)?.into_iter().take(2).zip([1., -1.]) {
                let Some((c, f)) = sign else { continue };
                let k = self
                    .exchange_matrices(
                        &[c],
                        &[f],
                        (ground.state.exchange_fraction, ground.state.exchange_omega),
                        ground.state.degeneracy,
                    )?
                    .0;
                matrix += k[0].map(|z| z.re) * R::constant(part);
            }
        }
        Ok(sym(&matrix))
    }

    /// The positive part, the negative part (both with positive occupations) and the magnitude
    /// of a symmetric density matrix; `None` for a part that vanishes.
    #[allow(clippy::type_complexity)]
    fn signed_parts(&self, x: &DMatrix<R>) -> Result<[Option<(Matrix<R>, Vec<R>)>; 3]> {
        let (orbitals, values) = self.decomposed(x)?;
        let top = values.iter().fold(R::ZERO, |m, v| m.larger(v.mag()));
        let floor = top * R::constant(1e-12);
        Ok([1., -1., 0.].map(|sign| {
            let kept: Vec<R> = values
                .iter()
                .map(|&v| {
                    let w = if sign == 0. {
                        v.mag()
                    } else {
                        v * R::constant(sign)
                    };
                    if w > floor {
                        w
                    } else {
                        R::ZERO
                    }
                })
                .collect();
            kept.iter()
                .any(|v| *v != R::ZERO)
                .then(|| (orbitals.clone(), kept))
        }))
    }

    /// The Kohn-Sham operator, its energy-free point fields and the density of the doubly
    /// occupied orbitals `occupied`.
    fn ground_of<'a>(
        &'a self,
        options: &Options,
        state: &'a State<R>,
        occupied: &DMatrix<R>,
    ) -> Result<(DMatrix<R>, Ground<'a, R>)> {
        let m = self.m();
        let padded = self.completed(state.exchange_fraction, &complex(occupied))?;
        let occupation: Vec<R> = (0..m)
            .map(|j| {
                if j < occupied.ncols() {
                    R::constant(2.)
                } else {
                    R::ZERO
                }
            })
            .collect();
        let pass = self.fock_pass(
            options,
            (state.exchange_fraction, state.exchange_omega),
            &[padded],
            &[occupation],
            (1, 2.),
            None,
        )?;
        let fock = sym(&pass.next[0].map(|z| z.re));
        let definition = mandacaru_models::functional(&options.functional)?;
        let kind = definition.semilocal;
        let matrix = occupied * occupied.transpose() * R::constant(2.);
        let density = self.spin_halves(&matrix, kind.gradient() || kind.meta())?;
        let nonlocal = definition
            .nonlocal_b
            .map(|b| NonlocalGround::new(self, b, state.nonlocal_reach, &density));
        Ok((
            fock,
            Ground {
                state,
                kind,
                pass,
                density,
                nonlocal,
                matrix,
            },
        ))
    }

    /// A pass of the grid functional: the density matrix `x` in the point potentials `v` (the
    /// converged potential plus kernel fields), with the integrand `energy` of the weights.
    fn field_pass(
        &self,
        ground: &Ground<'_, R>,
        x: &DMatrix<R>,
        converged: Option<R>,
        kernel: Option<(&Potential<R>, R)>,
        with_energy: Energy<R>,
    ) -> Result<(State<R>, Part)> {
        let n = self.grid.len();
        let mut scalar = vec![R::ZERO; n];
        let mut vector: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
        let mut tau = vec![R::ZERO; n];
        let pass = &ground.pass;
        let add = |out: &mut [R], v: &[R], s: R| {
            for (a, b) in out.iter_mut().zip(v) {
                *a += s * *b;
            }
        };
        if let Some(sign) = converged {
            add(&mut scalar, &pass.scalar[0], sign);
            if !pass.vector.is_empty() && !pass.vector[0][0].is_empty() {
                for a in 0..3 {
                    add(&mut vector[a], &pass.vector[0][a], sign);
                }
            }
            if !pass.tau_slope.is_empty() && !pass.tau_slope[0].is_empty() {
                add(&mut tau, &pass.tau_slope[0], sign);
            }
        }
        if let Some((v, sign)) = kernel {
            add(&mut scalar, &v.s[0], sign);
            for a in 0..3 {
                add(&mut vector[a], &v.v[0][a], sign);
            }
            add(&mut tau, &v.t[0], sign);
        }
        let energy = match with_energy {
            Energy::Own(sign) => pass.eps.iter().map(|e| sign * *e).collect(),
            Energy::Potential => {
                let (rho, grad, kinetic) =
                    self.point_fields(x, ground.kind.gradient() || ground.kind.meta())?;
                (0..n)
                    .map(|g| {
                        let mut e = scalar[g] * rho[g] + tau[g] * kinetic[g];
                        for a in 0..3 {
                            e += vector[a][g] * grad[a][g];
                        }
                        e
                    })
                    .collect()
            }
        };
        let mut state = self.pseudo_state(x)?;
        state.degeneracy = ground.state.degeneracy;
        state.scalar = vec![scalar];
        if ground.kind.gradient() {
            state.vector = vec![vector];
        }
        if ground.kind.meta() {
            state.tau_slope = vec![tau];
        }
        state.energy_density = energy;
        Ok((state, Part::Field))
    }

    /// The force (and stress) of the state whose densities `densities` are over the orbitals of
    /// the embedded model of `state`, partitioned as `spec` says.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn embedded_variational_forces(
        &self,
        ctx: &Context,
        basis: &Basis,
        options: &Options,
        state: &State<R>,
        (active_atoms, spec): (&[usize], &EmbeddingSpec),
        densities: Densities<'_, R>,
        stress: bool,
    ) -> Result<Embedded<R>> {
        let single = std::mem::size_of::<R>() == 4;
        let (_, report, partition) = self.embed(ctx, options, state, active_atoms, spec)?;
        if !partition.converged {
            return Err(invalid(
                "the force of an embedded crystal needs a converged localization",
            ));
        }
        let real = |c: &Matrix<R>| -> Result<DMatrix<R>> {
            let tolerance = R::constant(if single { 1e-4 } else { 1e-7 });
            if c.iter().any(|z| z.im.mag() > tolerance) {
                return Err(invalid("the variational force needs real Gamma orbitals"));
            }
            Ok(c.map(|z| z.re))
        };
        let model = real(&partition.orbitals)?;
        let local_active = real(&partition.active)?;
        let environment = real(&partition.environment)?;
        let (m, na) = (self.m(), report.active_orbitals);
        let nb = environment.ncols();
        let nocc = na + nb;
        if model.ncols() + nb != m {
            return Err(invalid(
                "the embedded model and its environment do not span the basis",
            ));
        }
        // The canonical basis `[model occupied, environment, model virtual]` and the localized
        // one `basis_l = basis_c T`.
        let column = |i: usize| -> DVector<R> {
            if i < na {
                model.column(i).into_owned()
            } else if i < nocc {
                environment.column(i - na).into_owned()
            } else {
                model.column(i - nb).into_owned()
            }
        };
        let basis_c = DMatrix::from_columns(&(0..m).map(column).collect::<Vec<DVector<R>>>());
        let overlap = self.overlap_k(0).map(|z| z.re);
        let mut turn = DMatrix::<R>::identity(m, m);
        let p = model.columns(0, na).transpose() * &overlap * &local_active;
        turn.view_mut((0, 0), (na, na)).copy_from(&p);
        let basis_l = &basis_c * &turn;
        let occupied_l = basis_l.columns(0, nocc).into_owned();
        let active_l = basis_l.columns(0, na).into_owned();
        let (f_t, ground_t) = self.ground_of(options, state, &occupied_l)?;
        let (f_a, ground_a) = self.ground_of(&options.without_solvent(), state, &active_l)?;
        let two_ = R::constant(2.);
        let d_t = &occupied_l * occupied_l.transpose() * two_;
        let d_a = &active_l * active_l.transpose() * two_;

        // The densities of the state over the model orbitals it occupies.
        let na_active = densities.active.len();
        let integrals = self.pair_tensor(ctx, &complex(&basis_c))?;
        let integrals: Vec<R> = integrals.as_slice().iter().map(|z| z.re).collect();
        // `<pq|rs>` over the canonical basis.
        let g = |p: usize, q: usize, r: usize, s: usize| integrals[((p * m + q) * m + r) * m + s];
        let at = |p: usize| if p < na { p } else { p + nb };
        let (active_two, offset) = match densities.factorized {
            None => (std::borrow::Cow::Borrowed(densities.two), R::ZERO),
            Some(factorized) => {
                let active: Vec<usize> = densities.active.iter().map(|&p| at(p)).collect();
                let (density, offset) = super::variational::factorized_density(
                    ctx,
                    factorized,
                    na_active,
                    |p, r, q, s| g(active[p], active[q], active[r], active[s]),
                    densities.two,
                )?;
                (std::borrow::Cow::Owned(density), offset)
            }
        };
        let (one, two) = extended_rdms(densities.frozen.len(), densities.one, &active_two)?;
        let used: Vec<usize> = densities
            .frozen
            .iter()
            .chain(densities.active)
            .map(|&p| at(p))
            .collect();
        let t = used.len();
        let one = sym(&DMatrix::from_row_slice(t, t, &one));
        // The two-body density with the eightfold symmetry of the integrals.
        let two: Vec<R> = {
            let value = |p: usize, q: usize, r: usize, s: usize| two[((p * t + q) * t + r) * t + s];
            let eighth = R::constant(0.125);
            (0..t.pow(4))
                .map(|k| {
                    let (p, q, r, s) = (k / (t * t * t), (k / (t * t)) % t, (k / t) % t, k % t);
                    eighth
                        * (value(p, q, r, s)
                            + value(q, p, s, r)
                            + value(r, q, p, s)
                            + value(p, s, r, q)
                            + value(r, s, p, q)
                            + value(s, r, q, p)
                            + value(q, r, s, p)
                            + value(s, p, q, r))
                })
                .collect()
        };
        let orbitals_t = DMatrix::from_columns(
            &used
                .iter()
                .map(|&p| basis_c.column(p).into_owned())
                .collect::<Vec<_>>(),
        );
        let d = &orbitals_t * &one * orbitals_t.transpose();
        let core = (&self.kinetic[0] + &self.nuclear[0]).map(|z| z.re);
        let h_ao = &core + &f_t - &f_a;
        let h = basis_c.transpose() * &h_ao * &basis_c;

        // The energy of the model at these densities.
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let mut energy =
            R::constant(self.es.nuclear_repulsion + vm * na as f64) + partition.extra + offset;
        for a in 0..t {
            for b in 0..t {
                energy += h[(used[a], used[b])] * one[(a, b)];
            }
        }
        let half = R::constant(0.5);
        for a in 0..t {
            for b in 0..t {
                for c in 0..t {
                    for e in 0..t {
                        energy += half
                            * two[((a * t + b) * t + c) * t + e]
                            * g(used[a], used[b], used[c], used[e]);
                    }
                }
            }
        }

        // `W_qp = c_q . dE/dc_p` over the canonical basis.
        let mut w = DMatrix::<R>::zeros(m, m);
        let h_one = DMatrix::from_fn(m, t, |q, b| h[(q, used[b])]) * &one;
        for (a, &p) in used.iter().enumerate() {
            ctx.check_cancelled()?;
            for q in 0..m {
                let mut sum = h_one[(q, a)];
                for b in 0..t {
                    for c in 0..t {
                        for e in 0..t {
                            sum += two[((a * t + b) * t + c) * t + e]
                                * g(q, used[b], used[c], used[e]);
                        }
                    }
                }
                w[(q, p)] = two_ * sum;
            }
        }

        // Multipliers of the canonical conditions of the model orbitals, `<p|F|q> = 0`.
        let fock = basis_c.transpose() * &f_t * &basis_c;
        let degenerate = R::constant(if single { 1e-4 } else { 1e-7 });
        let mixing = R::constant(if single { 1e-4 } else { 1e-9 });
        let mut zc = DMatrix::<R>::zeros(m, m);
        for (start, end) in [(0, na), (nocc, m)] {
            for p in start..end {
                for q in p + 1..end {
                    let slope = w[(p, q)] - w[(q, p)];
                    let gap = fock[(p, p)] - fock[(q, q)];
                    if gap.mag() < degenerate {
                        if slope.mag() > mixing {
                            return Err(invalid(
                                "the variational force of a crystal state that mixes exactly degenerate orbitals is not built",
                            ));
                        }
                        continue;
                    }
                    zc[(p, q)] = -slope / gap;
                }
            }
        }
        // Their derivative of the orbitals, at fixed `F`.
        let zc_sym = (&zc + zc.transpose()) * half;
        w += &fock * (&zc_sym * two_);
        let zc_ao = sym(&(&basis_c * &zc_sym * basis_c.transpose()));

        let delta = &d - &d_a;
        let delta_t = &delta + &zc_ao;
        let m_t = &f_t + self.kernel(&ground_t, &delta_t)?;
        let m_a = -&f_t - self.kernel(&ground_a, &delta)?;
        let four = R::constant(4.);
        let add_columns = |w: &mut DMatrix<R>, operator: &DMatrix<R>, columns: usize| {
            let image = basis_c.transpose() * operator * basis_c.columns(0, columns);
            let turned = turn.view((0, 0), (columns, columns)).into_owned();
            // `tr[M D]` with `D = 2 L L^T`, `L` the localized columns.
            let image = image * &turned * turned.transpose() * four;
            for p in 0..columns {
                for q in 0..m {
                    w[(q, p)] += image[(q, p)];
                }
            }
        };
        add_columns(&mut w, &m_t, nocc);
        add_columns(&mut w, &m_a, na);
        let mut w = turn.transpose() * w * &turn;
        let fock_l = basis_l.transpose() * &f_t * &basis_l;

        // The localization conditions `g(st) = 0` among the occupied orbitals.
        let spade = spec.options.localizer == "spade";
        let n_atoms = self.numbers.len();
        let (root, root_vectors, root_values) = {
            let (values, vectors) = mandacaru_math::linalg::checked_lower_symmetric(sym(&overlap))?;
            let roots: Vec<R> = values.iter().map(|v| v.root()).collect();
            let scaled = DMatrix::from_fn(m, m, |i, j| vectors[(i, j)] * roots[j]);
            (&scaled * vectors.transpose(), vectors, roots)
        };
        let lowdin = spade
            || matches!(
                spec.options.population,
                crate::embedding::localize::Population::Lowdin
            );
        let regions: Vec<Vec<bool>> = if spade {
            vec![self
                .function_atom
                .iter()
                .map(|a| active_atoms.contains(a))
                .collect()]
        } else {
            (0..n_atoms)
                .map(|atom| self.function_atom.iter().map(|&a| a == atom).collect())
                .collect()
        };
        let projected = |x: &DMatrix<R>, rows: &[bool]| -> DMatrix<R> {
            DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| {
                if rows[i] {
                    x[(i, j)]
                } else {
                    R::ZERO
                }
            })
        };
        let operators: Vec<DMatrix<R>> = regions
            .iter()
            .map(|rows| {
                if lowdin {
                    sym(&(&root * projected(&root, rows)))
                } else {
                    sym(&projected(&overlap, rows))
                }
            })
            .collect();
        let occupied_l = basis_l.columns(0, nocc).into_owned();
        let q: Vec<DMatrix<R>> = operators
            .iter()
            .map(|o| sym(&(occupied_l.transpose() * o * &occupied_l)))
            .collect();
        let pairs: Vec<(usize, usize)> = (0..nocc)
            .flat_map(|s| (s + 1..nocc).map(move |u| (s, u)))
            .filter(|&(s, u)| !spade || (s < na && u >= na))
            .collect();
        let np = pairs.len();
        let mut z_loc = vec![R::ZERO; np];
        if np > 0 {
            let mut jacobian = DMatrix::<R>::zeros(np, np);
            for (col, &(u, v)) in pairs.iter().enumerate() {
                let mut theta = DMatrix::<R>::zeros(nocc, nocc);
                theta[(u, v)] = R::ONE;
                theta[(v, u)] = -R::ONE;
                for qa in &q {
                    let dq = qa * &theta - &theta * qa;
                    for (row, &(s, o)) in pairs.iter().enumerate() {
                        jacobian[(row, col)] += if spade {
                            dq[(s, o)]
                        } else {
                            dq[(s, o)] * (qa[(s, s)] - qa[(o, o)])
                                + qa[(s, o)] * (dq[(s, s)] - dq[(o, o)])
                        };
                    }
                }
            }
            let rhs = DVector::from_fn(np, |i, _| {
                let (s, u) = pairs[i];
                -(w[(s, u)] - w[(u, s)])
            });
            let (values, vectors) =
                mandacaru_math::linalg::checked_lower_symmetric(sym(&jacobian))?;
            let top = values.iter().fold(R::ZERO, |m, v| m.larger(v.mag()));
            let cut = top * R::constant(if single { 1e-4 } else { 1e-8 });
            let mut z = DVector::<R>::zeros(np);
            for (k, &value) in values.iter().enumerate() {
                let v = vectors.column(k);
                let along = v.dot(&rhs);
                if value.mag() > cut {
                    z += v * (along / value);
                } else if along.mag() > R::constant(if single { 1e-2 } else { 1e-6 }) {
                    return Err(invalid(
                        "the energy depends on a flat direction of the localization: the embedded force is not defined",
                    ));
                }
            }
            z_loc = z.iter().copied().collect();
        }
        let mut overlap_weight = DMatrix::<R>::zeros(m, m);
        for (atom, qa) in q.iter().enumerate() {
            let mut grad = DMatrix::<R>::zeros(nocc, nocc);
            for (&z, &(s, u)) in z_loc.iter().zip(&pairs) {
                if spade {
                    grad[(s, u)] += half * z;
                    grad[(u, s)] += half * z;
                } else {
                    let d = half * z * (qa[(s, s)] - qa[(u, u)]);
                    grad[(s, u)] += d;
                    grad[(u, s)] += d;
                    grad[(s, s)] += z * qa[(s, u)];
                    grad[(u, u)] -= z * qa[(s, u)];
                }
            }
            let image = basis_l.transpose() * &operators[atom] * &occupied_l * &grad * two_;
            for p in 0..nocc {
                for row in 0..m {
                    w[(row, p)] += image[(row, p)];
                }
            }
            let n = &occupied_l * &grad * occupied_l.transpose();
            let rows = &regions[atom];
            if lowdin {
                let pn = projected(&(&root * &n), rows);
                let z = &pn + pn.transpose();
                let mut inner = root_vectors.transpose() * z * &root_vectors;
                for i in 0..m {
                    for j in 0..m {
                        inner[(i, j)] /= root_values[i] + root_values[j];
                    }
                }
                overlap_weight += sym(&(&root_vectors * inner * root_vectors.transpose()));
            } else {
                overlap_weight += sym(&projected(&n, rows));
            }
        }

        // The coupled-perturbed solve `A z = -(W_ar - W_ra)` over virtual-occupied pairs.
        let nv = m - nocc;
        let virtuals = basis_l.columns(nocc, nv).into_owned();
        let f_oo = fock_l.view((0, 0), (nocc, nocc)).into_owned();
        let e_v: Vec<R> = (0..nv).map(|a| fock_l[(nocc + a, nocc + a)]).collect();
        let density_of = |z: &DMatrix<R>| sym(&(&virtuals * z * occupied_l.transpose()));
        let apply = |z: &DMatrix<R>| -> Result<DMatrix<R>> {
            let kernel = self.kernel(&ground_t, &density_of(z))?;
            let mut out = virtuals.transpose() * kernel * &occupied_l * four - z * &f_oo;
            for a in 0..nv {
                for r in 0..nocc {
                    out[(a, r)] += e_v[a] * z[(a, r)];
                }
            }
            Ok(out)
        };
        let rhs = DMatrix::from_fn(nv, nocc, |a, r| -(w[(nocc + a, r)] - w[(r, nocc + a)]));
        let precondition = |x: &DMatrix<R>| -> DMatrix<R> {
            DMatrix::from_fn(x.nrows(), x.ncols(), |a, r| {
                x[(a, r)] / (e_v[a] - f_oo[(r, r)]).larger(R::constant(0.05))
            })
        };
        let dot = |a: &DMatrix<R>, b: &DMatrix<R>| a.dot(b);
        let floor = if ground_t.pass.solvation_eval.is_some() {
            1e-9
        } else {
            1e-11
        };
        let tolerance = raised_tolerance::<R>(floor, 16);
        let mut z = DMatrix::<R>::zeros(nv, nocc);
        if nv > 0 && largest(&rhs) > R::ZERO {
            let mut r = rhs.clone();
            let mut s = precondition(&r);
            let mut p = s.clone();
            let mut rs = dot(&r, &s);
            let mut best = largest(&r);
            let mut stalled = 0;
            for _ in 0..200 {
                ctx.check_cancelled()?;
                let ap = apply(&p)?;
                let curvature = dot(&p, &ap);
                if curvature <= R::ZERO {
                    if largest(&r) <= tolerance.root() {
                        break;
                    }
                    return Err(invalid(
                        "the orbital Hessian of the Kohn-Sham state is not positive definite",
                    ));
                }
                let step = rs / curvature;
                z += &p * step;
                r -= ap * step;
                let size = largest(&r);
                if size <= tolerance {
                    break;
                }
                if size < best * R::constant(0.5) {
                    (best, stalled) = (size, 0);
                } else {
                    stalled += 1;
                    if (single || ground_t.pass.solvation_eval.is_some()) && stalled > 12 {
                        break;
                    }
                }
                s = precondition(&r);
                let next = dot(&r, &s);
                p = &s + p * (next / rs);
                rs = next;
            }
        }
        let z_ao = density_of(&z);
        // The explicit orbital derivative of `tr[Z F]` and its density dependence.
        let kernel_z = self.kernel(&ground_t, &z_ao)?;
        let columns = fock_l.columns(0, nocc) * z.transpose();
        for a in 0..nv {
            for q in 0..m {
                w[(q, nocc + a)] += columns[(q, a)];
            }
        }
        let columns = fock_l.columns(nocc, nv) * &z;
        let image = basis_l.transpose() * &kernel_z * &occupied_l * four;
        for r in 0..nocc {
            for q in 0..m {
                w[(q, r)] += columns[(q, r)] + image[(q, r)];
            }
        }
        let residual = largest(&(&w - w.transpose()));
        if !single && residual > R::constant(1e-4) {
            return Err(invalid(format!(
                "the embedded force Lagrangian is not stationary (residual {:e})",
                residual.report()
            )));
        }
        let mut weighted = sym(&(&basis_l * sym(&w) * basis_l.transpose())) * half - overlap_weight;

        // The explicit derivative at fixed coefficients.
        let response = &delta_t + &z_ao;
        if self.has_hubbard() {
            weighted -= self.hubbard_overlap_weight(
                state.exchange_fraction,
                (&d_t, &response),
                (&d_a, &delta),
            )?;
        }
        let one_ao = &d_t - &d_a + &zc_ao + &z_ao + &d;
        let mut forms = vec![
            (R::ONE, &response + &d_t),
            (-R::ONE, response.clone()),
            (-R::ONE, d.clone()),
            (R::ONE, delta.clone()),
        ];
        for form in two_body_forms(&two, t)? {
            forms.push((
                form.lambda,
                sym(&(&orbitals_t * form.dense() * orbitals_t.transpose())),
            ));
        }
        let (along_t, _) = self.kernel_fields(&ground_t, &response)?;
        let (along_a, _) = self.kernel_fields(&ground_a, &delta)?;
        let one_ = Some(R::ONE);
        let mut extra = vec![
            // `E_xc[D_t]` and the kernel along the response density.
            self.field_pass(
                &ground_t,
                &d_t,
                one_,
                Some((&along_t, R::ONE)),
                Energy::Own(R::ONE),
            )?,
            self.field_pass(
                &ground_a,
                &d_a,
                Some(-R::ONE),
                Some((&along_a, -R::ONE)),
                Energy::Own(-R::ONE),
            )?,
            self.field_pass(&ground_t, &response, one_, None, Energy::Potential)?,
            self.field_pass(&ground_a, &delta, Some(-R::ONE), None, Energy::Potential)?,
        ];
        // The reaction field moves with the atoms: `E_s[D_t]` sweeps with `D_t`, the term
        // `tr[X V_s[D_t]]` of the response density `X` with `X` (its potential) and with `D_t`
        // (the field's derivative along `X`, above), and the nuclei and the continuum take both.
        let reaction = ground_t.pass.solvation_eval.clone();
        let reaction_response = self.solvent_response(&ground_t, &response)?;
        if let Some(own) = &reaction {
            let mut of_ground = own.clone();
            let mut of_response = own.clone();
            of_response.v_solv_atom.iter_mut().for_each(|v| *v = 0.);
            if let Some(change) = &reaction_response {
                for (v, d) in of_ground.v_solv_atom.iter_mut().zip(&change.v_solv_atom) {
                    *v += *d;
                }
                for (g, d) in of_ground
                    .grad_v_solv_atom
                    .iter_mut()
                    .zip(&change.grad_v_solv_atom)
                {
                    for k in 0..3 {
                        g[k] += d[k];
                    }
                }
            }
            extra[0].0.solvation = Some(of_ground);
            extra[2].0.solvation = Some(of_response);
        }
        // The rVV10 pair sum moves with its pair distances: `E[D_t] - E[D_a]` and the potential
        // along the response densities (the sweeps carry only its point fields).
        let along_total = self.nonlocal_response(&ground_t, &response, R::ONE, &mut extra[2].0)?;
        let along_active = self.nonlocal_response(&ground_a, &delta, -R::ONE, &mut extra[3].0)?;
        if state.exchange_fraction > 0. {
            for (x, sign) in [
                (&d_t + &response, 1.),
                (response.clone(), -1.),
                (d.clone(), -1.),
                (delta.clone(), 1.),
            ] {
                for (part, scale) in self.signed_parts(&x)?.into_iter().zip([2., 2., -1.]) {
                    let Some((orbitals, values)) = part else {
                        continue;
                    };
                    let mut pass = self.pseudo_state(&DMatrix::zeros(m, m))?;
                    pass.coefficients = vec![orbitals];
                    pass.eigenvalues = vec![vec![R::ZERO; values.len()]];
                    pass.occupations = vec![values];
                    pass.degeneracy = state.degeneracy;
                    pass.exchange_fraction = sign * scale * state.exchange_fraction;
                    pass.exchange_omega = state.exchange_omega;
                    extra.push((pass, Part::Field));
                }
            }
        }
        let (mut forces, mut sigma) = self.variational_forces_with(
            basis,
            &one_ao,
            &weighted,
            &forms,
            stress.then_some(2. * na as f64),
            extra,
        )?;
        let mut pairs: Vec<(Vec<R>, [[R; 3]; 3], R)> = vec![];
        for (ground, sign) in [(&ground_t, R::ONE), (&ground_a, -R::ONE)] {
            if let Some(nl) = &ground.nonlocal {
                let (gradient, virial) = nl.pair();
                pairs.push((gradient, virial, sign));
            }
        }
        for (curve, sign) in [(along_total, R::ONE), (along_active, -R::ONE)] {
            if let Some(curve) = curve {
                pairs.push((curve.force, curve.virial, sign));
            }
        }
        let volume = self.grid.cell.given_volume();
        for field in [&reaction, &reaction_response].into_iter().flatten() {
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
        for (gradient, virial, sign) in &pairs {
            for (a, force) in forces.iter_mut().enumerate() {
                for k in 0..3 {
                    force[k] -= (*sign * gradient[3 * a + k]).report();
                }
            }
            if let Some(sigma) = &mut sigma {
                for i in 0..3 {
                    for j in 0..3 {
                        sigma[i][j] +=
                            (*sign * (virial[i][j] + virial[j][i])).report() * 0.5 / volume;
                    }
                }
            }
        }
        Ok((forces, sigma, energy, residual))
    }
}

/// The integrand of the partition weights of a grid pass.
enum Energy<R> {
    /// The converged energy density, signed.
    Own(R),
    /// The pass's potentials against its own density.
    Potential,
}
