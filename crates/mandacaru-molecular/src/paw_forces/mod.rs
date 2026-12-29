//! Analytic nuclear gradient of a converged restricted or unrestricted
//! Hartree-Fock or semilocal Kohn-Sham PAW-LCAO state.
//!
//! At a converged state the derivative of the energy is its partial derivative
//! at fixed atomic-orbital density minus the Pulay term (`-tr[W dS]`, `W` the
//! energy-weighted density of the occupied orbitals). It splits into named
//! terms, each the derivative of one energy term of the model:
//!
//! * the parts that act on the grid orbitals (kinetic, ionic long-range
//!   potential, Hartree, exchange-correlation, compensation potential, exact
//!   exchange, overlap) are contracted with the derivative of the basis
//!   functions ([`grid`]), one function at a time;
//! * the parts that live on the atoms' spheres (projections, short-range local
//!   potential, compensation charges, ionic potentials) and the potentials
//!   centered on an atom (long-range ionic, partial core) are differentiated
//!   in `molecular::paw::gradient`, which owns the setup's quadrature rules;
//! * the ion-ion repulsion is added here.
//!
//! A screened hybrid adds its exact-exchange terms (`hybrid_*`) and a DFT+U shell its
//! `hubbard/projection` term; the two are independent terms of one sum (`E = E_hybrid[D] +
//! E_U[n(D)]`, each with its own projection derivatives), so the combination needs no term of its
//! own. [`Use::MolecularForce`] owns whether a request with a hybrid reaches this contraction
//! (`models::hubbard_request::check_scope`).
use super::{
    dft, forces::Gradient, integrals::laplacian_of, invalid, real::MolecularReal, scf, MeanField,
    MolecularIntegrals,
};
use crate::{paw::gradient::GridState, paw::gradient::Occupied};
use mandacaru_math::fft::Poisson;
use mandacaru_math::{product, Buffer, Result};
use mandacaru_models::hubbard_request::Use;
use mandacaru_models::spin::SpinRep;
use mandacaru_models::xc;
use nalgebra::DMatrix;
use num_complex::Complex;

mod densities;
mod frame;
pub(crate) mod grid;
mod spinor_hartree_fock;
mod terms;

pub use densities::PreparedFixedDensity;
pub(crate) use frame::stationarity_limit;

/// The frozen description of a converged state that the force contraction consumes, in the
/// scalar of the calculation.
pub(crate) struct Frozen<R: MolecularReal = f64> {
    pub functional: Option<String>,
    pub unrestricted: bool,
    pub hf: bool,
    /// The valence spin densities on the grid (two blocks).
    pub valence: mandacaru_math::Buffer<R>,
    /// The Hartree potential of their sum.
    pub hartree: mandacaru_math::Buffer<R>,
    /// The exchange-correlation terms (potentials per spin channel) of a Kohn-Sham state.
    pub xc: Option<mandacaru_models::xc::Xc<R>>,
    pub orbitals: Vec<Occupied<R>>,
    pub stationarity: f64,
    /// Whether the contraction includes the exact exchange of `orbitals` (a hybrid's, or Hartree-Fock's pairs). A spinor state
    /// contracts its own ([`MolecularIntegrals::spinor_exchange_terms`]): its pseudo-orbitals
    /// carry the charge, not the exchange pairs.
    pub exact_exchange: bool,
    /// Whether the contraction includes the collinear DFT+U projection derivative. A spinor state
    /// contracts its own `2p x 2p` term ([`crate::paw::gradient::hubbard_spinor_force`]).
    pub hubbard: bool,
}

impl MolecularIntegrals {
    /// The energy-weighted density `W = sum_i f_i eps_i a_i a_i^T` of the
    /// occupied orbitals of a converged state in the atomic-orbital basis: the
    /// weight of the overlap derivative, `-tr[W dS]`, in the gradient.
    pub fn energy_weighted_density(&self, state: &MeanField) -> Result<DMatrix<f64>> {
        let fock = match state.functional.as_deref() {
            Some(name) => {
                self.require_hubbard_scope(name, Use::MolecularForce)?;
                dft::response(self, &state.densities, name)?.0
            }
            None => {
                self.hartree_fock_operators(state.method, &state.densities)?
                    .1
            }
        };
        let frame = frame::occupied(self, state, &fock)?;
        let m = self.m();
        let mut w = DMatrix::<f64>::zeros(m, m);
        for o in &frame.orbitals {
            let a = nalgebra::DVector::from_column_slice(&o.ao);
            w += &a * a.transpose() * o.w_weight;
        }
        Ok(w)
    }
    /// A test seam: the gradient of `state` with every occupied orbital carried as two entries, its
    /// density role (`w_weight = 0`) and its W role (`weight = 0`). It equals [`Self::gradient`] when
    /// the contraction keeps the two roles apart, as a spinor state's pseudo-orbitals need. It is
    /// gated on semilocal states only: on a screened hybrid it differs from [`Self::gradient`] by
    /// 8.6e-2 Ha/Bohr (measured 2026-11-22, with and without a +U shell), so it refuses one by name.
    #[doc(hidden)]
    pub fn gradient_with_split_roles(&self, state: &MeanField) -> Result<Gradient> {
        if let Some(name) = state.functional.as_deref() {
            if mandacaru_models::functional(name)?
                .screened_exchange
                .is_some()
            {
                return Err(mandacaru_math::Error::Unsupported(format!(
                    "gradient_with_split_roles is a test seam for semilocal states: it does not \
                     match the gradient of the screened hybrid functional '{name}'"
                )));
            }
        }
        let setup = self
            .paw_setup
            .as_ref()
            .ok_or_else(|| invalid("forces need a PAW setup"))?;
        self.context.run(|| {
            let mut frozen = self.freeze(state)?;
            let mut split = Vec::with_capacity(2 * frozen.orbitals.len());
            for o in frozen.orbitals {
                split.push(Occupied {
                    spin: o.spin,
                    weight: o.weight,
                    energy: 0.,
                    w_weight: 0.,
                    ao: o.ao.clone(),
                });
                split.push(Occupied {
                    spin: o.spin,
                    weight: 0.,
                    energy: o.energy,
                    w_weight: o.w_weight,
                    ao: o.ao,
                });
            }
            frozen.orbitals = split;
            self.contract_frozen(frozen, setup)
        })
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    pub(super) fn paw_gradient(&self, state: &MeanField<R>) -> Result<Gradient<R>> {
        let m = self.m();
        let setup = self.paw_setup.as_ref().ok_or_else(|| {
            invalid("forces need a PAW setup that rebuilds its geometry; custom molecular corrections have none")
        })?;
        if state.method == SpinRep::Spinor {
            return Err(invalid(
                "PAW forces support restricted and unrestricted collinear states only",
            ));
        }
        // rVV10 needs no term of its own: its kernel depends on the positions only through the
        // density, and `models::xc` folds its partials into the semilocal ones, which the grid
        // and core terms contract (`tests/paw_forces_dataset.rs`, the rVV10 gates).
        let channels = if state.method == SpinRep::Restricted {
            1
        } else {
            2
        };
        if state.densities.len() != channels
            || state.densities.iter().any(|d| d.shape() != (m, m))
            || state.particles.iter().any(|&n| n > m)
        {
            return Err(invalid(
                "SCF state dimensions do not match molecular integrals",
            ));
        }
        if state
            .densities
            .iter()
            .any(|d| d.iter().any(|v| v.im.mag() > R::constant(1e-12)))
        {
            return Err(invalid("PAW forces require real collinear densities"));
        }
        self.context.run(|| self.analytic_gradient(state, setup))
    }
    fn analytic_gradient(
        &self,
        state: &MeanField<R>,
        setup: &crate::paw::Setup,
    ) -> Result<Gradient<R>> {
        let stage = self.context.stage("force frozen state");
        let frozen = self.freeze(state)?;
        drop(stage);
        self.contract_frozen(frozen, setup)
    }

    /// Everything the force contraction needs from a converged collinear state: its fields at
    /// the converged densities, its occupied orbitals (with their density and W roles) and its
    /// stationarity. A spinor state builds the same description its own way
    /// (`molecular::spinor_dft`).
    fn freeze(&self, state: &MeanField<R>) -> Result<Frozen<R>> {
        if let Some(name) = state.functional.as_deref() {
            self.require_hubbard_scope(name, Use::MolecularForce)?;
        }
        let ctx = &self.context;
        let n = self.grid.index.points();
        let atoms = self.geometry.numbers().len();
        let _workspace = ctx.reserve(product(&[3 * atoms, 64])?)?;
        // The Fock matrices and grid potentials of the converged densities.
        let (fock, valence, hartree, xc, reference) =
            if let Some(name) = state.functional.as_deref() {
                let response = dft::kohn_sham_response(self, &state.densities, name)?;
                (
                    response.fock,
                    response.valence,
                    response.hartree,
                    Some(response.terms),
                    response.energy,
                )
            } else {
                let (core, fock) = self.hartree_fock_operators(state.method, &state.densities)?;
                let energy = scf::energy(&state.densities, &fock, &core, state.method);
                let valence = dft::grid_densities(self, &state.densities)?;
                // Only Hartree-Fock solves here: a Kohn-Sham state's potentials come with its fields.
                let mut poisson = Poisson::<R>::isolated(ctx, &self.grid)?;
                let mut source = ctx.allocate::<Complex<R>>(n)?;
                let mut solved = ctx.allocate::<Complex<R>>(n)?;
                for k in 0..n {
                    source.as_mut_slice()[k] =
                        Complex::new(valence.as_slice()[k] + valence.as_slice()[n + k], R::ZERO);
                }
                poisson.solve_into(source.as_slice(), solved.as_mut_slice())?;
                let mut hartree = ctx.allocate::<R>(n)?;
                for (to, from) in hartree.as_mut_slice().iter_mut().zip(solved.as_slice()) {
                    *to = from.re;
                }
                (fock, valence, hartree, None, energy)
            };
        // The energy of the state is reproduced to what its precision resolves in an energy:
        // 1e-7 Hartree, or the scalar's agreement of two evaluations of one state's energy at
        // the size of the energy ([`MolecularReal::STATE_ENERGY_ULPS`]).
        let agreement = R::constant(1e-7)
            .larger(self.state_energy_resolution() * state.electronic_energy.mag().larger(R::ONE));
        if (reference - state.electronic_energy).mag() > agreement {
            return Err(invalid(format!(
                "the SCF state does not reproduce its energy on these integrals; it was not \
                 computed with them (the state's {:.10e} Ha, these integrals' {:.10e} Ha, \
                 agreement asked {:.3e} Ha)",
                state.electronic_energy.widen(),
                reference.widen(),
                agreement.widen()
            )));
        }
        let frame = frame::occupied(self, state, &fock)?;
        Ok(Frozen {
            functional: state.functional.clone(),
            unrestricted: state.method == SpinRep::Unrestricted,
            hf: state.functional.is_none(),
            valence,
            hartree,
            xc,
            orbitals: frame.orbitals,
            stationarity: frame.stationarity,
            exact_exchange: true,
            hubbard: true,
        })
    }

    /// The force contraction of a frozen description.
    pub(crate) fn contract_frozen(
        &self,
        frozen: Frozen<R>,
        setup: &crate::paw::Setup,
    ) -> Result<Gradient<R>> {
        self.contract_frozen_with(frozen, setup, vec![])
    }

    /// [`Self::contract_frozen`] with the named pieces `extra` a caller computes (a spinor
    /// state's), summed with the rest through the term loop (`terms`).
    pub(crate) fn contract_frozen_with(
        &self,
        frozen: Frozen<R>,
        setup: &crate::paw::Setup,
        extra: Vec<(&'static str, Vec<R>)>,
    ) -> Result<Gradient<R>> {
        let ctx = &self.context;
        let n = self.grid.index.points();
        let atoms = self.geometry.numbers().len();
        let hf = frozen.hf;
        let _workspace = ctx.reserve(product(&[3 * atoms, 64])?)?;
        let Frozen {
            valence,
            hartree,
            xc,
            orbitals,
            stationarity,
            functional: frozen_functional,
            unrestricted: frozen_unrestricted,
            exact_exchange,
            hubbard: include_hubbard,
            ..
        } = frozen;
        let frame = frame::Frame {
            orbitals,
            stationarity,
        };
        let nocc = frame.orbitals.len();
        let occupied: &[Occupied<R>] = &frame.orbitals;
        let _orbital_memory = ctx.reserve(product(&[nocc.max(1), n, 8, 2])?)?;
        let stage = ctx.stage("force orbitals on grid");
        let psi = self.on_grid(occupied)?;
        let mut rho = ctx.allocate::<R>(n)?;
        for k in 0..n {
            rho.as_mut_slice()[k] = valence.as_slice()[k] + valence.as_slice()[n + k];
        }
        drop(valence);
        drop(stage);
        let response = setup.response(
            self,
            occupied,
            GridState {
                psi: psi.as_slice(),
                rho: rho.as_slice(),
            },
            hf,
            frozen_unrestricted,
            exact_exchange,
            frozen_functional.as_deref(),
        )?;
        let corrections = self
            .corrections
            .as_ref()
            .ok_or_else(|| invalid("PAW forces need the PAW corrections"))?;
        let stage = ctx.stage("force grid actions");
        let points = grid::points(self)?;
        let mut terms: Vec<(&'static str, Vec<R>)> = Vec::new();
        let mut kinetic_action = ctx.allocate::<R>(product(&[nocc.max(1), n])?)?;
        for i in 0..nocc {
            let lap = laplacian_of(
                ctx,
                &self.grid,
                &self.kinetic_method,
                &psi.as_slice()[i * n..(i + 1) * n],
            )?;
            for k in 0..n {
                kinetic_action.as_mut_slice()[i * n + k] = R::constant(-0.5) * lap.as_slice()[k];
            }
        }
        let coulomb = response.coulomb_potential()?;
        let mut xc_gradient_action = None;
        let mut xc_tau_action = None;
        if let Some(fields) = xc.as_ref() {
            if let Some(tau) = fields.tau_potentials.as_ref() {
                let mut action = ctx.allocate::<R>(product(&[nocc.max(1), n])?)?;
                kinetic_density_action(
                    self,
                    occupied,
                    psi.as_slice(),
                    tau.as_slice(),
                    &mut action,
                )?;
                xc_tau_action = Some(action);
            }
            if let Some(flux) = fields.gradient_potentials.as_ref() {
                let mut action = ctx.allocate::<R>(product(&[nocc.max(1), n])?)?;
                density_gradient_action(
                    self,
                    occupied,
                    psi.as_slice(),
                    flux.as_slice(),
                    &mut action,
                )?;
                xc_gradient_action = Some(action);
            }
        }
        drop(stage);
        let stage = ctx.stage("force grid contraction");
        let combined = grid::contract_combined(
            self,
            occupied,
            points.as_slice(),
            grid::CombinedInputs {
                psi: psi.as_slice(),
                external: corrections.external.as_slice(),
                hartree: hartree.as_slice(),
                xc: xc.as_ref().map(|fields| fields.potentials.as_slice()),
                coulomb: coulomb.as_slice(),
                kinetic: Some(kinetic_action.as_slice()),
                xc_gradient: xc_gradient_action.as_ref().map(|b| b.as_slice()),
                xc_tau: xc_tau_action.as_ref().map(|b| b.as_slice()),
            },
        );
        drop(stage);
        drop(hartree);
        drop(coulomb);
        drop(kinetic_action);
        drop(xc_gradient_action);
        drop(xc_tau_action);
        if let Some(kin) = combined.kinetic {
            terms.push(("kinetic/basis", kin));
        }
        terms.push(("external/basis", combined.external));
        terms.push(("hartree/basis", combined.hartree));
        if xc.is_some() {
            terms.push(("xc/basis", combined.xc));
            if let Some(tau) = combined.xc_tau {
                terms.push(("xc/tau_basis", tau));
            }
            if let Some(grad) = combined.xc_gradient {
                terms.push(("xc/gradient_basis", grad));
            }
        }
        terms.push(("pairs_coulomb/compensation_basis", combined.coulomb));
        terms.push(("pulay_grid/basis", combined.pulay));
        let stage = ctx.stage("force exact exchange");
        let hybrid = match frozen_functional.as_deref() {
            Some(name) if exact_exchange => mandacaru_models::functional(name)?.screened_exchange,
            _ => None,
        };
        let mut action = if hf || hybrid.is_some() {
            ctx.allocate::<R>(product(&[nocc.max(1), n])?)?
        } else {
            ctx.allocate::<R>(0)?
        };
        let contract = |name: &'static str, action: &Buffer<R>| {
            (
                name,
                grid::contract(self, occupied, points.as_slice(), action.as_slice()),
            )
        };
        if hf && exact_exchange {
            // The solver exists only for the exact exchange of Hartree-Fock, once the grid
            // potentials of the other terms are gone.
            let mut poisson = Poisson::<R>::isolated(ctx, &self.grid)?;
            contract_exchange(self, occupied, psi.as_slice(), &mut poisson, &mut action)?;
            terms.push(contract("exchange/basis", &action));
            let compensation = response.exchange_action()?;
            terms.push(contract("pairs_exchange/compensation_basis", &compensation));
        }
        let screened = hybrid
            .map(|(omega, fraction)| response.hybrid(omega, fraction, frozen_unrestricted))
            .transpose()?;
        if let (Some((omega, fraction)), Some(screened)) = (hybrid, screened.as_ref()) {
            let mut solver = Poisson::<R>::screened(ctx, &self.grid, omega)?;
            contract_exchange(self, occupied, psi.as_slice(), &mut solver, &mut action)?;
            for v in action.as_mut_slice() {
                *v *= R::constant(fraction);
            }
            terms.push(contract("hybrid_grid/basis", &action));
            let compensation = screened.exchange_action()?;
            terms.push(contract("hybrid_pairs/compensation_basis", &compensation));
        }
        drop(action);
        drop(points);
        drop(stage);
        let stage = ctx.stage("force core fields");
        let core = xc
            .as_ref()
            .map(|fields| core_fields(self, fields))
            .transpose()?;
        let core_view = core
            .as_ref()
            .map(|(p, t)| (p.as_slice(), t.as_ref().map(|t| t.as_slice())));
        drop(stage);
        for part in response.contributions(core_view, include_hubbard)? {
            terms.push((part.name, part.gradient));
        }
        if let Some(screened) = screened.as_ref() {
            for part in screened.contributions()? {
                terms.push((part.name, part.gradient));
            }
        }
        // The pieces of a spinor state its caller computes (the magnetization, the spin-orbit
        // term, the spinor +U and exchange) join the same claim.
        // The sum order the force declares (the pieces as computed, the ion-ion term, then a
        // spinor's own), like `System::MATRIX_ORDER`: the term loop decides who owns a piece,
        // this order keeps the total bit for bit.
        let _stage = ctx.stage("force term claims");
        let order: Vec<&'static str> = terms
            .iter()
            .map(|(name, _)| *name)
            .chain(["nuclear/ion_ion"])
            .chain(extra.iter().map(|(name, _)| *name))
            .collect();
        terms.extend(extra);
        let mut claimed = self::terms::run(
            &self::terms::Forces {
                integrals: self,
                corrections,
            },
            terms,
        )?;
        let mut total = ctx.allocate::<R>(3 * atoms)?;
        let mut named = Vec::new();
        for name in order {
            let at = claimed
                .iter()
                .position(|(n, _)| *n == name)
                .ok_or_else(|| invalid(format!("the force piece {name} was not emitted")))?;
            let (name, values) = claimed.remove(at);
            for (t, v) in total.as_mut_slice().iter_mut().zip(&values) {
                *t += *v;
            }
            let mut buffer = ctx.allocate::<R>(3 * atoms)?;
            buffer.as_mut_slice().copy_from_slice(&values);
            named.push((name, buffer));
        }
        if total.as_slice().iter().any(|v| !v.is_finite()) {
            return Err(invalid("nonfinite stationary gradient"));
        }
        Ok(Gradient {
            hellmann_feynman: None,
            pulay: None,
            total,
            scheme: "analytic",
            stationarity: Some(frame.stationarity),
            terms: named,
        })
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The occupied orbitals on the grid, from the stored samples (`occupied.len() x n`), in the
    /// scalar of the calculation: each stored row is read as `R` once and accumulated in it.
    pub(crate) fn on_grid(&self, occupied: &[Occupied<R>]) -> Result<Buffer<R>> {
        let (ctx, n, m) = (&self.context, self.grid.index.points(), self.m());
        let mut psi = ctx.allocate::<R>(product(&[occupied.len().max(1), n])?)?;
        psi.as_mut_slice().fill(R::ZERO);
        let mut row = ctx.allocate::<R>(n)?;
        for a in 0..m {
            self.samples.read_range(a * n, row.as_mut_slice())?;
            for (i, o) in occupied.iter().enumerate() {
                let c = o.ao[a];
                if c != R::ZERO {
                    for (to, from) in psi.as_mut_slice()[i * n..(i + 1) * n]
                        .iter_mut()
                        .zip(row.as_slice())
                    {
                        *to += c * *from;
                    }
                }
            }
        }
        Ok(psi)
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The explicit derivative of a screened hybrid's exact exchange (`omega`, `fraction`) of a
    /// spinor state of unit occupations, `spinors[i] = [c_i,up, c_i,dn]` in the atomic-orbital
    /// basis: [`crate::paw::Setup::spinor_hybrid`] on the four real
    /// pseudo-orbitals of each spinor, its grid actions contracted here with the basis derivative.
    pub(crate) fn spinor_exchange_terms(
        &self,
        setup: &crate::paw::Setup,
        spinors: &[[Vec<Complex<R>>; 2]],
        omega: f64,
        fraction: f64,
    ) -> Result<Vec<(&'static str, Vec<R>)>> {
        self.spinor_exchange_terms_coupled(setup, spinors, omega, fraction, None)
    }

    /// [`Self::spinor_exchange_terms`] with real symmetric pair couplings `couplings`
    /// (`count x count`), summed into one total gradient vector.
    pub(crate) fn spinor_coupled_exchange_gradient(
        &self,
        setup: &crate::paw::Setup,
        spinors: &[[Vec<Complex<R>>; 2]],
        couplings: &DMatrix<R>,
        omega: f64,
        fraction: f64,
    ) -> Result<Vec<R>> {
        let terms =
            self.spinor_exchange_terms_coupled(setup, spinors, omega, fraction, Some(couplings))?;
        let mut total = vec![R::ZERO; 3 * self.geometry.numbers().len()];
        for (_, part) in terms {
            for (t, v) in total.iter_mut().zip(part) {
                *t += v;
            }
        }
        Ok(total)
    }

    fn spinor_exchange_terms_coupled(
        &self,
        setup: &crate::paw::Setup,
        spinors: &[[Vec<Complex<R>>; 2]],
        omega: f64,
        fraction: f64,
        couplings: Option<&DMatrix<R>>,
    ) -> Result<Vec<(&'static str, Vec<R>)>> {
        use crate::paw::gradient::pseudo_index;
        let m = self.m();
        if spinors.iter().any(|c| c[0].len() != m || c[1].len() != m) {
            return Err(invalid("a spinor's components must span the basis"));
        }
        let mut pseudo: Vec<Occupied<R>> = Vec::with_capacity(4 * spinors.len());
        for (i, spinor) in spinors.iter().enumerate() {
            for (s, component) in spinor.iter().enumerate() {
                for part in 0..2 {
                    debug_assert_eq!(pseudo.len(), pseudo_index(i, s, part));
                    let ao = component
                        .iter()
                        .map(|c| if part == 0 { c.re } else { c.im })
                        .collect();
                    pseudo.push(Occupied {
                        spin: 0,
                        weight: R::ONE,
                        energy: R::ZERO,
                        w_weight: R::ZERO,
                        ao,
                    });
                }
            }
        }
        let psi = self.on_grid(&pseudo)?;
        let exchange = match couplings {
            Some(c) => {
                setup.spinor_coupled_exchange(self, omega, fraction, &pseudo, psi.as_slice(), c)?
            }
            None => setup.spinor_hybrid(self, omega, fraction, &pseudo, psi.as_slice())?,
        };
        drop(psi);
        let points = grid::points(self)?;
        let full_range = omega == 0.;
        let mut terms = vec![
            (
                if full_range {
                    "exchange/basis"
                } else {
                    "hybrid_grid/basis"
                },
                grid::contract(self, &pseudo, points.as_slice(), exchange.grid.as_slice()),
            ),
            (
                if full_range {
                    "pairs_exchange/compensation_basis"
                } else {
                    "hybrid_pairs/compensation_basis"
                },
                grid::contract(
                    self,
                    &pseudo,
                    points.as_slice(),
                    exchange.compensation.as_slice(),
                ),
            ),
        ];
        for part in exchange.contributions {
            terms.push((part.name, part.gradient));
        }
        Ok(terms)
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The explicit derivative (three per atom, Hartree per Bohr) of an energy whose derivative
    /// in the grid values of the orbitals `orbitals` (coefficients over the atomic-orbital basis)
    /// is `actions` (`[orbital][point]`, `dE = sum_i int A_i dpsi_i dv`), as the basis functions
    /// move with their atoms at fixed coefficients: a grid term that is not a density functional,
    /// such as a meta-GGA's current-density term.
    pub(crate) fn action_gradient(&self, orbitals: &[Vec<R>], actions: &[R]) -> Result<Vec<R>> {
        let (m, n) = (self.m(), self.grid.index.points());
        if orbitals.iter().any(|c| c.len() != m) || actions.len() != orbitals.len() * n {
            return Err(invalid(
                "an orbital action must span the basis and the grid",
            ));
        }
        // `grid::contract` weighs each action by twice the orbital's weight.
        let pseudo: Vec<Occupied<R>> = orbitals
            .iter()
            .map(|c| Occupied {
                spin: 0,
                weight: R::constant(0.5),
                energy: R::ZERO,
                w_weight: R::ZERO,
                ao: c.clone(),
            })
            .collect();
        let points = grid::points(self)?;
        Ok(grid::contract(self, &pseudo, points.as_slice(), actions))
    }
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The explicit derivative (three per atom, Hartree per Bohr) of the coupled screened
    /// exchange `-(fraction/2) sum_kl c_kl (rho_kl | rho_lk)` of the complex orbitals `orbitals`
    /// (coefficients over the atomic-orbital basis) with the real symmetric `couplings`
    /// ([`crate::paw::Setup::coupled_exchange`]), at fixed coefficients: an excited
    /// state's screened exchange along its directions.
    pub(crate) fn coupled_exchange_gradient(
        &self,
        setup: &crate::paw::Setup,
        orbitals: &[Vec<Complex<R>>],
        couplings: &DMatrix<R>,
        omega: f64,
        fraction: f64,
    ) -> Result<Vec<R>> {
        let m = self.m();
        if orbitals.iter().any(|c| c.len() != m) {
            return Err(invalid("a coupled orbital must span the basis"));
        }
        let pseudo: Vec<Occupied<R>> = orbitals
            .iter()
            .flat_map(|c| {
                [0, 1].map(|part| Occupied {
                    spin: 0,
                    weight: R::ONE,
                    energy: R::ZERO,
                    w_weight: R::ZERO,
                    ao: c
                        .iter()
                        .map(|z| if part == 0 { z.re } else { z.im })
                        .collect(),
                })
            })
            .collect();
        let psi = self.on_grid(&pseudo)?;
        let exchange =
            setup.coupled_exchange(self, omega, fraction, &pseudo, psi.as_slice(), couplings)?;
        drop(psi);
        let points = grid::points(self)?;
        let mut total = grid::contract(self, &pseudo, points.as_slice(), exchange.grid.as_slice());
        let compensation = grid::contract(
            self,
            &pseudo,
            points.as_slice(),
            exchange.compensation.as_slice(),
        );
        for part in std::iter::once(compensation)
            .chain(exchange.contributions.into_iter().map(|c| c.gradient))
        {
            for (t, v) in total.iter_mut().zip(part) {
                *t += v;
            }
        }
        Ok(total)
    }
}

/// `-sum_j psi_j v_ij` for every occupied orbital: the exact-exchange action,
/// from one Poisson solve per orbital pair of the same spin.
fn contract_exchange<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    psi: &[R],
    poisson: &mut Poisson<R>,
    action: &mut Buffer<R>,
) -> Result<()> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let mut source = ctx.allocate::<Complex<R>>(n)?;
    let mut solved = ctx.allocate::<Complex<R>>(n)?;
    action.as_mut_slice().fill(R::ZERO);
    for i in 0..occupied.len() {
        for j in 0..=i {
            if occupied[i].spin != occupied[j].spin {
                continue;
            }
            for k in 0..n {
                source.as_mut_slice()[k] = Complex::new(psi[i * n + k] * psi[j * n + k], R::ZERO);
            }
            poisson.solve_into(source.as_slice(), solved.as_mut_slice())?;
            for k in 0..n {
                let v = solved.as_slice()[k].re;
                action.as_mut_slice()[i * n + k] -= psi[j * n + k] * v;
                if i != j {
                    action.as_mut_slice()[j * n + k] -= psi[i * n + k] * v;
                }
            }
        }
    }
    Ok(())
}

/// Gradient of the ion-ion repulsion of the valence charges, formed in the scalar `R` from the
/// positions and charges, each rounded once.
fn nuclear_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    corrections: &super::integrals::MolecularCorrections,
) -> Vec<R> {
    let positions = integrals.geometry.positions();
    let mut out = vec![R::ZERO; 3 * positions.len()];
    for a in 0..positions.len() {
        for b in 0..a {
            let delta: [R; 3] = std::array::from_fn(|i| {
                R::constant(positions[a][i]) - R::constant(positions[b][i])
            });
            let r = delta.iter().fold(-R::ZERO, |sum, &v| sum + v * v).root();
            let factor = R::constant(corrections.charges[a]) * R::constant(corrections.charges[b])
                / (r * r * r);
            for axis in 0..3 {
                out[3 * a + axis] -= factor * delta[axis];
                out[3 * b + axis] += factor * delta[axis];
            }
        }
    }
    out
}

/// `-1/2 D (tau_pot D psi)` for every occupied orbital: the action of the
/// kinetic-energy-density potential of a meta-GGA, with `D` the (antisymmetric)
/// grid derivative.
fn kinetic_density_action<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    psi: &[R],
    tau: &[R],
    action: &mut Buffer<R>,
) -> Result<()> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let mut slope = ctx.allocate::<R>(n)?;
    let mut weighted = ctx.allocate::<R>(n)?;
    let mut derivative = ctx.allocate::<R>(n)?;
    action.as_mut_slice().fill(R::ZERO);
    for (i, o) in occupied.iter().enumerate() {
        for axis in 0..3 {
            xc::derivative(
                &integrals.grid,
                &psi[i * n..(i + 1) * n],
                axis,
                slope.as_mut_slice(),
            )?;
            for k in 0..n {
                weighted.as_mut_slice()[k] = slope.as_slice()[k] * tau[o.spin * n + k];
            }
            xc::derivative(
                &integrals.grid,
                weighted.as_slice(),
                axis,
                derivative.as_mut_slice(),
            )?;
            for k in 0..n {
                action.as_mut_slice()[i * n + k] -= R::constant(0.5) * derivative.as_slice()[k];
            }
        }
    }
    Ok(())
}
/// `w . D psi - D (w psi)` for every occupied orbital: the action of the flux
/// `dE / d(grad rho)` of the density gradient `2 psi grad psi` that a meta-GGA
/// takes from the orbitals' own product rule.
fn density_gradient_action<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    occupied: &[Occupied<R>],
    psi: &[R],
    flux: &[R],
    action: &mut Buffer<R>,
) -> Result<()> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let mut slope = ctx.allocate::<R>(n)?;
    let mut weighted = ctx.allocate::<R>(n)?;
    let mut divergence = ctx.allocate::<R>(n)?;
    action.as_mut_slice().fill(R::ZERO);
    for (i, o) in occupied.iter().enumerate() {
        for axis in 0..3 {
            let w = &flux[(o.spin * 3 + axis) * n..(o.spin * 3 + axis + 1) * n];
            xc::derivative(
                &integrals.grid,
                &psi[i * n..(i + 1) * n],
                axis,
                slope.as_mut_slice(),
            )?;
            for k in 0..n {
                weighted.as_mut_slice()[k] = w[k] * psi[i * n + k];
            }
            xc::derivative(
                &integrals.grid,
                weighted.as_slice(),
                axis,
                divergence.as_mut_slice(),
            )?;
            for k in 0..n {
                action.as_mut_slice()[i * n + k] +=
                    w[k] * slope.as_slice()[k] - divergence.as_slice()[k];
            }
        }
    }
    Ok(())
}
/// What the partial core density feels: its potential (the exchange-correlation
/// potentials of both spins, half the core each, and the divergence of the
/// density-gradient flux through its grid derivative) and, for a meta-GGA, the
/// kinetic-energy-density potential of both spins.
fn core_fields<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    fields: &xc::Xc<R>,
) -> Result<(Buffer<R>, Option<Buffer<R>>)> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let half = R::constant(0.5);
    let mut potential = ctx.allocate::<R>(n)?;
    for k in 0..n {
        potential.as_mut_slice()[k] =
            half * (fields.potentials.as_slice()[k] + fields.potentials.as_slice()[n + k]);
    }
    if let Some(flux) = fields.gradient_potentials.as_ref() {
        // sum_k flux . D (dcore) = - sum_k (D flux) dcore, the grid derivative being antisymmetric.
        let mut average = ctx.allocate::<R>(n)?;
        let mut derivative = ctx.allocate::<R>(n)?;
        for axis in 0..3 {
            for k in 0..n {
                average.as_mut_slice()[k] =
                    half * (flux.as_slice()[axis * n + k] + flux.as_slice()[(3 + axis) * n + k]);
            }
            xc::derivative(
                &integrals.grid,
                average.as_slice(),
                axis,
                derivative.as_mut_slice(),
            )?;
            for k in 0..n {
                potential.as_mut_slice()[k] -= derivative.as_slice()[k];
            }
        }
    }
    let tau = match fields.tau_potentials.as_ref() {
        Some(tau) => {
            let mut out = ctx.allocate::<R>(n)?;
            for k in 0..n {
                out.as_mut_slice()[k] = half * (tau.as_slice()[k] + tau.as_slice()[n + k]);
            }
            Some(out)
        }
        None => None,
    };
    Ok((potential, tau))
}
