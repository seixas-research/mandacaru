//! Analytic geometry derivative of the isolated PAW-LCAO energy at a converged
//! state: the terms that belong to the PAW setup (projections, compensation
//! multipoles, short-range and long-range ionic potentials, partial core).
//!
//! The derivative is the partial derivative of the energy at fixed
//! atomic-orbital density, `tr[D dh] - tr[W dS]` and the like, in which `W` is
//! the energy-weighted density of the occupied orbitals. Every piece that
//! depends on the geometry through the projections `C` is `tr[Gamma dC]`; the
//! pieces that move on the grid (basis functions, potentials centered on an
//! atom) are contracted by the caller or here, term by term.
mod compensation;
mod coupled;
mod densities;
mod hubbard;
mod projections;
mod radial;
mod screened;
mod sphere_remainders;
mod spheres;
mod spinor_screened;

pub use densities::{FormTerms, Increment, Prepared, PreparedTerms};
pub use hubbard::{
    imaginary_force as hubbard_imaginary_force, spinor_force as hubbard_spinor_force,
};
pub use radial::{core_slope, local_slope, long_range_slope, multipole_gradient, potential_slope};
pub use screened::HybridResponse;
pub(crate) use sphere_remainders::{
    derivative_samples as sphere_samples, operator_force as sphere_operator_force,
    spinor_force as sphere_spinor_force, spinor_operator_force_at as sphere_spinor_operator_force,
    Operators as SphereOperators,
};
pub use spinor_screened::{pseudo_index, SpinorExchange};

use super::Setup;
use crate::{real::MolecularReal, MolecularIntegrals};
use compensation::{Channel, Moments};
use mandacaru_math::{Buffer, Result};
use nalgebra::DVector;

/// An occupied spin orbital of the converged state in the atomic-orbital
/// (non-orthogonal) basis: `ao` are its coefficients over the basis functions.
///
/// It enters the force in two roles: the density `D = sum weight a a^T` and the
/// energy-weighted density `W = sum w_weight a a^T` of the overlap derivative
/// `-tr[W dS]`. A state's own orbitals have `w_weight = weight * energy`; a
/// spinor state's pseudo-orbitals carry the two roles in separate entries
/// (`w_weight = 0` for a density orbital, `weight = 0` for a `W` orbital),
/// because its `W` is not diagonal in the eigenbasis of its density.
pub struct Occupied<R = f64> {
    pub spin: usize,
    pub weight: R,
    pub energy: R,
    pub w_weight: R,
    pub ao: Vec<R>,
}
/// The occupied orbitals and the valence density on the grid, as the energy
/// builds them.
pub struct GridState<'a, R = f64> {
    /// `psi[i * n + k]`: orbital `i` at grid point `k`.
    pub psi: &'a [R],
    /// The valence density of both spins at each grid point.
    pub rho: &'a [R],
}
/// One named part of the nuclear gradient, `3 * atoms` values in Ha/Bohr.
/// The name is `term/part`; the term is the energy term the part belongs to.
pub struct Contribution<R = f64> {
    pub name: &'static str,
    pub gradient: Vec<R>,
}

/// The state-dependent quantities of the PAW terms, built once per gradient.
pub struct Response<'a, R: MolecularReal = f64> {
    setup: &'a Setup,
    integrals: &'a MolecularIntegrals<R>,
    occupied: &'a [Occupied<R>],
    grid: GridState<'a, R>,
    hf: bool,
    /// Whether the exchange pairs of the occupied orbitals themselves belong to the contraction
    /// (Hartree-Fock only; a spinor state contracts its own).
    pair_exchange: bool,
    unrestricted: bool,
    /// The functional of a Kohn-Sham state (the spheres' exact xc is the one of this functional).
    functional: Option<&'a str>,
    channels: Vec<Channel<'a, R>>,
    projected: Vec<Vec<DVector<R>>>,
    moments: Moments<R>,
}
impl Setup {
    /// `hf` selects the Hartree-Fock model (frozen-core exchange and one-center
    /// tensor in the model, exact exchange in the pairs when `pair_exchange`); otherwise the
    /// Kohn-Sham model. `unrestricted` is whether the state carries two spin channels.
    pub fn response<'a, R: MolecularReal>(
        &'a self,
        integrals: &'a MolecularIntegrals<R>,
        occupied: &'a [Occupied<R>],
        grid: GridState<'a, R>,
        hf: bool,
        unrestricted: bool,
        pair_exchange: bool,
        functional: Option<&'a str>,
    ) -> Result<Response<'a, R>> {
        let pair_exchange = hf && pair_exchange;
        if hf
            && integrals
                .corrections
                .as_ref()
                .is_some_and(|c| c.hubbard.is_some())
        {
            // The Hartree-Fock energy has no +U term: a +U force would not be its derivative.
            return Err(mandacaru_math::Error::Unsupported(
                "DFT+U is a Kohn-Sham correction: the Hartree-Fock gradient of a molecule with hubbard_u is not defined"
                    .into(),
            ));
        }
        let n = integrals.grid.index.points();
        let m = integrals.m();
        if grid.rho.len() != n
            || grid.psi.len() != occupied.len() * n
            || occupied.iter().any(|o| o.ao.len() != m)
        {
            return Err(super::invalid(
                "the occupied orbitals and the density must match the molecular grid",
            ));
        }
        let channels = compensation::channels::<R>(self);
        let stage = integrals.context.stage("force projections");
        let (_, projected) = projections::project(self, integrals, occupied)?;
        drop(stage);
        let _stage = integrals.context.stage("force multipole moments");
        // The bare channels match the calculation's cached electrostatic matrices.
        let cached = integrals
            .corrections
            .as_ref()
            .and_then(|c| Some((c.electrostatic.as_ref()?, c.ionic.as_deref()?)));
        let moments = compensation::moments(
            self,
            integrals,
            &channels,
            cached,
            (occupied, &projected),
            (grid.psi, grid.rho, pair_exchange),
        )?;
        Ok(Response {
            setup: self,
            integrals,
            occupied,
            grid,
            hf,
            pair_exchange,
            unrestricted,
            functional,
            channels,
            projected,
            moments,
        })
    }
}
impl<R: MolecularReal> Response<'_, R> {
    fn atoms(&self) -> usize {
        self.integrals.geometry.numbers().len()
    }
    /// The potential `sum_A q[A] phi_A(r)` of the compensation charges that the
    /// valence density feels, on the grid (the Coulomb action's local part).
    pub fn coulomb_potential(&self) -> Result<Buffer<R>> {
        let n = self.integrals.grid.index.points();
        let mut out = self.integrals.context.allocate::<R>(n)?;
        compensation::grid_actions(
            self.integrals,
            &self.channels,
            &self.moments,
            self.occupied,
            self.grid.psi,
            None,
            out.as_mut_slice(),
        )?;
        Ok(out)
    }
    /// The compensation part of the exact-exchange action on every occupied
    /// orbital, `nocc * n` values (Hartree-Fock only).
    pub fn exchange_action(&self) -> Result<Buffer<R>> {
        debug_assert!(
            self.pair_exchange,
            "the exchange action needs the exchange pairs"
        );
        let n = self.integrals.grid.index.points();
        let mut out = self
            .integrals
            .context
            .allocate::<R>(self.occupied.len() * n)?;
        let mut scratch = self.integrals.context.allocate::<R>(n)?;
        compensation::grid_actions(
            self.integrals,
            &self.channels,
            &self.moments,
            self.occupied,
            self.grid.psi,
            Some(out.as_mut_slice()),
            scratch.as_mut_slice(),
        )?;
        Ok(out)
    }
    /// Every part of the gradient that the caller does not contract on the grid
    /// orbitals: the projections, the short-range sphere, the compensation
    /// charges and the ionic potentials. `core` are what the partial core
    /// density feels (see the caller), for its motion. When `include_hubbard` is false, the
    /// collinear DFT+U projection term is omitted (a spinor state evaluates its `2p x 2p` spinor
    /// term itself via [`hubbard_spinor_force`]).
    pub fn contributions(
        &self,
        core: Option<(&[R], Option<&[R]>)>,
        include_hubbard: bool,
    ) -> Result<Vec<Contribution<R>>> {
        let (setup, integrals) = (self.setup, self.integrals);
        let nocc = self.occupied.len();
        let n = integrals.grid.index.points();
        // The derivative samples of the projections (three per matrix element of
        // `C`), the projection derivatives of the four terms and the matrices
        // `Gamma` contracted with them.
        let pmax = setup
            .atoms
            .iter()
            .map(|&s| setup.species_terms[s].projectors.len())
            .max()
            .unwrap_or(0);
        let atoms = self.atoms();
        let _memory = integrals.context.reserve(
            mandacaru_math::product(&[
                integrals
                    .m()
                    .checked_mul(pmax)
                    .and_then(|v| v.checked_mul(4))
                    .ok_or(mandacaru_math::Error::Overflow)?,
                atoms.max(1),
                8,
            ])?
            .checked_add(mandacaru_math::product(&[
                nocc.max(1),
                pmax.max(1),
                atoms.max(1),
                4,
                8,
            ])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
        )?;
        let mut out = Vec::new();
        let ctx = &integrals.context;
        let stage = ctx.stage("force projection terms");
        let samples = projections::derivative_samples(setup, integrals)?;
        let pi = projections::derivatives(
            setup,
            &self.channels,
            &self.moments,
            self.occupied,
            &self.projected,
            self.hf,
            self.pair_exchange,
        );
        let contract =
            |pi: &Vec<Vec<DVector<R>>>| projections::force(integrals, self.occupied, &samples, pi);
        out.push(Contribution {
            name: "projector_potential/projection",
            gradient: contract(&pi.potential),
        });
        out.push(Contribution {
            name: "pulay_projector/projection",
            gradient: contract(&pi.overlap),
        });
        out.push(Contribution {
            name: "pairs_coulomb/projection",
            gradient: contract(&pi.coulomb),
        });
        if include_hubbard {
            if let Some(grad) = hubbard::collinear_force(
                setup,
                integrals,
                self.occupied,
                &self.projected,
                &samples,
                self.unrestricted,
            )? {
                out.push(Contribution {
                    name: "hubbard/projection",
                    gradient: grad,
                });
            }
        }
        // The sphere remainders are the collinear Kohn-Sham ones (`include_hubbard` is the
        // collinear path's flag: a spinor state has its own terms).
        if let (true, false, Some(functional)) = (include_hubbard, self.hf, self.functional) {
            if let Some(grad) = sphere_remainders::projection_force(
                setup,
                integrals,
                self.occupied,
                &self.projected,
                &samples,
                (self.unrestricted, functional),
            )? {
                out.push(Contribution {
                    name: "sphere_remainders/projection",
                    gradient: grad,
                });
            }
        }
        drop(stage);
        let stage = ctx.stage("force local sphere");
        out.push(Contribution {
            name: "projector_potential/local_sphere",
            gradient: spheres::local_force(setup, integrals, self.occupied)?,
        });
        drop(stage);
        // The ionic potentials in the compensation spheres are weighted by the
        // moments of the projections.
        let stage = ctx.stage("force ionic spheres");
        out.push(Contribution {
            name: "projector_potential/ionic",
            gradient: compensation::ionic_force(setup, integrals, &self.channels, &self.moments.q)?,
        });
        drop(stage);
        let stage = ctx.stage("force electrostatic spheres");
        let weights = compensation::pair_weights(&self.moments, self.occupied, self.pair_exchange);
        out.push(Contribution {
            name: "pairs_coulomb/electrostatic",
            gradient: compensation::electrostatic_force(
                setup,
                integrals,
                &self.channels,
                &weights.coulomb,
            )?,
        });
        drop(stage);
        let stage = ctx.stage("force compensation centers");
        let q = &self.moments.q;
        let rho = self.grid.rho;
        out.push(Contribution {
            name: "pairs_coulomb/compensation_center",
            gradient: compensation::field_force(integrals, &self.channels, |a, k| q[a] * rho[k])?,
        });
        drop(stage);
        let stage = ctx.stage("force centered potentials");
        out.push(Contribution {
            name: "external/center",
            gradient: spheres::external_force(setup, integrals, rho),
        });
        if let Some((potential, tau)) = core {
            out.push(Contribution {
                name: "xc/core",
                gradient: spheres::core_force(setup, integrals, potential, tau),
            });
        }
        drop(stage);
        if self.pair_exchange {
            let stage = ctx.stage("force exchange spheres");
            out.push(Contribution {
                name: "pairs_exchange/projection",
                gradient: contract(&pi.exchange),
            });
            out.push(Contribution {
                name: "pairs_exchange/electrostatic",
                gradient: compensation::electrostatic_force(
                    setup,
                    integrals,
                    &self.channels,
                    &weights.exchange,
                )?,
            });
            let (xq, psi) = (&self.moments.xq, self.grid.psi);
            let occupied = self.occupied;
            out.push(Contribution {
                name: "pairs_exchange/compensation_center",
                gradient: compensation::field_force(integrals, &self.channels, |a, k| {
                    let mut sum = R::ZERO;
                    for i in 0..nocc {
                        for j in 0..nocc {
                            if occupied[i].spin == occupied[j].spin {
                                sum += occupied[i].weight
                                    * xq[(a * nocc + i) * nocc + j]
                                    * psi[i * n + k]
                                    * psi[j * n + k];
                            }
                        }
                    }
                    -sum
                })?,
            });
            drop(stage);
        }
        debug_assert!(out.iter().all(|c| c.gradient.len() == 3 * self.atoms()));
        Ok(out)
    }
}

/// Evaluate `(grad n~_c, hess n~_c, grad tau~_c)` of atom `b` at point `pt` for smooth PAW core
/// derivatives in `PAW-NAO` analytic forces.
fn core_atom_derivatives(
    species: &mandacaru_paw::data::Species,
    center: [f64; 3],
    pt: [f64; 3],
) -> ([f64; 3], [[f64; 3]; 3], [f64; 3]) {
    let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
    let r2 = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    let r = r2.sqrt();
    let mut grad_c = [0.0_f64; 3];
    let mut hess_c = [[0.0_f64; 3]; 3];
    let mut grad_t = [0.0_f64; 3];

    let knots = species.xc_core.knots.as_slice();
    if let Some(&r_cut) = knots.last() {
        if r_cut > 0.0 && r <= r_cut {
            let (val, slope) = species.xc_core.value_slope_regular_in(r, 0);
            if val > 0.0 {
                let (slope_over_r, second) = if r < knots[0] && knots[0] > 0.0 {
                    let (_, y0p) = species.xc_core.value_slope_in::<f64>(knots[0]);
                    let s2 = y0p / knots[0];
                    (s2, s2)
                } else {
                    let idx = mandacaru_math::spline::interval(knots, r);
                    let h = knots[idx + 1] - knots[idx];
                    let t = (r - knots[idx]) / h;
                    let curv = species.xc_core.curvature();
                    let s2 = (1.0 - t) * curv[idx] + t * curv[idx + 1];
                    let sr = if r > 1e-14 { slope / r } else { s2 };
                    (sr, s2)
                };
                for k in 0..3 {
                    grad_c[k] = slope_over_r * delta[k];
                    for i in 0..3 {
                        let iso = if i == k { slope_over_r } else { 0.0 };
                        let aniso = if r > 1e-14 {
                            (second - slope_over_r) * delta[i] * delta[k] / r2
                        } else {
                            0.0
                        };
                        hess_c[i][k] = iso + aniso;
                    }
                }
            }
        }
    }

    let t_knots = species.xc_core_tau.knots.as_slice();
    if let Some(&r_cut) = t_knots.last() {
        if r_cut > 0.0 && r <= r_cut {
            let (val, slope) = species.xc_core_tau.value_slope_regular_in(r, 0);
            if val > 0.0 && r > 1e-14 {
                let fac = slope / r;
                grad_t = [fac * delta[0], fac * delta[1], fac * delta[2]];
            }
        }
    }
    (grad_c, hess_c, grad_t)
}

/// Analytic nuclear gradient (`+dE/dR`, Ha/Bohr) of a converged collinear `PAW-NAO` Kohn-Sham
/// molecule (float64 only). Combines exact atom-centered grid derivatives (including partition
/// weights, smooth core, Hartree multipoles, and compensation potentials) with exact PAW
/// projector, one-center sphere, local-sphere, compensation-sphere, and ion-ion derivatives.
pub(crate) fn atomic_paw_gradient<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    state: &crate::scf::MeanField<R>,
) -> Result<crate::forces::Gradient<R>> {
    if R::precision() != mandacaru_math::storage::Precision::Float64 {
        return Err(crate::invalid(
            "PAW-NAO forces are float64 only; float32 is not supported",
        ));
    }
    if integrals.electric_field.is_some() {
        return Err(mandacaru_math::Error::Unsupported(
            "PAW-NAO analytic forces with an external electric field are not implemented yet"
                .into(),
        ));
    }
    let Some(functional) = state.functional.as_deref() else {
        return atomic_paw_hf_gradient(setup, integrals, state);
    };
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| crate::invalid("PAW-NAO forces require an atom-centered engine"))?;
    let corrections = integrals
        .corrections
        .as_ref()
        .ok_or_else(|| crate::invalid("PAW-NAO forces require PAW corrections"))?;
    let m = integrals.m();
    let restricted = state.method == mandacaru_models::spin::SpinRep::Restricted;
    let unrestricted = state.method == mandacaru_models::spin::SpinRep::Unrestricted;
    if !restricted && !unrestricted {
        return Err(crate::invalid(
            "PAW-NAO collinear forces support restricted and unrestricted states only",
        ));
    }
    let n_spins = if restricted { 1 } else { 2 };
    let n_atoms = setup.atoms.len();
    let l_mat = &integrals.lowdin;

    // Build AO spin densities, energy-weighted densities, and occupied orbital list.
    let mut spins_f64: Vec<nalgebra::DMatrix<f64>> = Vec::with_capacity(n_spins);
    let mut weighted_f64: Vec<nalgebra::DMatrix<f64>> = Vec::with_capacity(n_spins);
    let mut occupied: Vec<Occupied<R>> = Vec::new();
    for s in 0..n_spins {
        let d_ortho = state.densities[s].map(|c| c.re.widen());
        let l_f64 = l_mat.map(|v| v.widen());
        spins_f64.push(&l_f64 * &d_ortho * l_f64.transpose());
        let c_ortho = state.coefficients[s].map(|c| c.re.widen());
        let c_ao = &l_f64 * &c_ortho;
        let mut w_ao = nalgebra::DMatrix::<f64>::zeros(m, m);
        for i in 0..m {
            let occ = state.occupations[s][i].widen();
            if occ.abs() <= 1e-14 {
                continue;
            }
            let eps = state.energies[s][i].widen();
            let weight = if restricted { 2.0 * occ } else { occ };
            let col: Vec<R> = (0..m).map(|a| R::constant(c_ao[(a, i)])).collect();
            occupied.push(Occupied {
                spin: s,
                weight: R::constant(weight),
                energy: R::constant(eps),
                w_weight: R::constant(weight * eps),
                ao: col,
            });
            for a in 0..m {
                for b in 0..m {
                    w_ao[(a, b)] += occ * eps * c_ao[(a, i)] * c_ao[(b, i)];
                }
            }
        }
        weighted_f64.push(w_ao);
    }

    // Build compensation channels and moments `(q, w, U, ionic)` using the atom-centered grid.
    let channels = compensation::channels::<R>(setup);
    let (_, projected) = projections::project(setup, integrals, &occupied)?;
    let nch = channels.len();
    let mut q = vec![R::ZERO; nch];
    for (ci, ch) in channels.iter().enumerate() {
        let mut sum = R::ZERO;
        for (o_idx, o) in occupied.iter().enumerate() {
            let p_vec = &projected[ch.atom][o_idx];
            sum += o.weight * compensation::matrix_element(ch, p_vec, p_vec);
        }
        q[ci] = sum;
    }

    let total_f64 = if restricted {
        &spins_f64[0] * 2.0
    } else {
        &spins_f64[0] + &spins_f64[1]
    };
    let total_r = total_f64.map(R::constant);
    let rho_total_r = engine.density(&total_r);
    let rho_total_f64: Vec<f64> = rho_total_r.iter().map(|v| v.widen()).collect();
    let n_pts = engine.grid.len();
    let positions = integrals.geometry.positions();

    // Evaluate `w[ci] = int rho_total(r) V_{g_ci}(r - R_a) dr` and `u_ext(r)` on `engine.grid`.
    let q_f64: Vec<f64> = q.iter().map(|v| v.widen()).collect();
    let mut w_mom = vec![R::ZERO; nch];
    let mut u_ext = vec![0.0_f64; n_pts];
    for (g, &pt) in engine.grid.points.iter().enumerate() {
        let mut v_lr = 0.0_f64;
        for (a, &s) in setup.atoms.iter().enumerate() {
            let sp = &setup.species[s];
            let sigma = setup.species_sigma(s, &integrals.grid);
            let r = super::distance(pt, positions[a]);
            v_lr += super::long_range_in(sp.charge, sigma, r);
        }
        u_ext[g] = v_lr;
    }
    for (ci, ch) in channels.iter().enumerate() {
        let center = positions[ch.atom];
        let mut acc = 0.0_f64;
        for (g, &pt) in engine.grid.points.iter().enumerate() {
            let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
            let fval = ch.field(delta).widen();
            acc += engine.grid.weight[g].widen() * rho_total_f64[g] * fval;
            u_ext[g] += q_f64[ci] * fval;
        }
        w_mom[ci] = R::constant(acc);
    }

    let electro = corrections
        .electrostatic
        .as_ref()
        .zip(corrections.ionic.as_deref());
    let (usym, ionic) = compensation::coupling(setup, integrals, &channels, electro)?;
    let moments = Moments {
        q,
        w: w_mom,
        xq: vec![],
        xw: vec![],
        usym,
        ionic,
    };

    // 1. Grid-independent PAW projection, one-center sphere, local-sphere & compensation forces.
    let samples = projections::derivative_samples(setup, integrals)?;
    let pi = projections::derivatives(
        setup, &channels, &moments, &occupied, &projected, false, false,
    );
    let contract =
        |pi_vec: &Vec<Vec<DVector<R>>>| projections::force(integrals, &occupied, &samples, pi_vec);

    let mut terms_r: Vec<(&'static str, Vec<R>)> = vec![
        ("projector_potential/projection", contract(&pi.potential)),
        ("pulay_projector/projection", contract(&pi.overlap)),
        ("pairs_coulomb/projection", contract(&pi.coulomb)),
    ];
    if let Some(grad) = hubbard::collinear_force(
        setup,
        integrals,
        &occupied,
        &projected,
        &samples,
        unrestricted,
    )? {
        terms_r.push(("hubbard/projection", grad));
    }
    if let Some(grad) = sphere_remainders::projection_force(
        setup,
        integrals,
        &occupied,
        &projected,
        &samples,
        (unrestricted, functional),
    )? {
        terms_r.push(("sphere_remainders/projection", grad));
    }
    terms_r.push((
        "projector_potential/local_sphere",
        spheres::local_force(setup, integrals, &occupied)?,
    ));
    terms_r.push((
        "projector_potential/ionic",
        compensation::ionic_force(setup, integrals, &channels, &moments.q)?,
    ));
    let weights_pair = compensation::pair_weights(&moments, &occupied, false);
    terms_r.push((
        "pairs_coulomb/electrostatic",
        compensation::electrostatic_force(setup, integrals, &channels, &weights_pair.coulomb)?,
    ));

    // 2. Atom-centered grid forces (smooth kinetic, overlap, Hartree, XC + NLCC, u_ext, partition).
    let spins_r: Vec<nalgebra::DMatrix<R>> = spins_f64.iter().map(|d| d.map(R::constant)).collect();
    let weighted_r: Vec<nalgebra::DMatrix<R>> =
        weighted_f64.iter().map(|w| w.map(R::constant)).collect();
    let u_ext_r: Vec<R> = u_ext.iter().map(|&v| R::constant(v)).collect();
    let channels_f64 = compensation::channels::<f64>(setup);
    let g_ext_atom = |b: usize, pt: [f64; 3]| -> [f64; 3] {
        let s = setup.atoms[b];
        let sp = &setup.species[s];
        let sigma = setup.species_sigma(s, &integrals.grid);
        let center = positions[b];
        let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
        let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        let mut g_out = [0.0_f64; 3];
        if r > 1e-14 {
            let slope = radial::long_range_slope_in(sp.charge, sigma, r);
            let fac = slope / r;
            g_out[0] = fac * delta[0];
            g_out[1] = fac * delta[1];
            g_out[2] = fac * delta[2];
        }
        for (ci, ch) in channels_f64.iter().enumerate() {
            if ch.atom == b {
                let cg = ch.gradient(delta);
                g_out[0] += q_f64[ci] * cg[0];
                g_out[1] += q_f64[ci] * cg[1];
                g_out[2] += q_f64[ci] * cg[2];
            }
        }
        g_out
    };
    let core_atom = |b: usize, pt: [f64; 3]| -> ([f64; 3], [[f64; 3]; 3], [f64; 3]) {
        core_atom_derivatives(&setup.species[setup.atoms[b]], positions[b], pt)
    };
    let (hf_r, pulay_r, grid_r) = crate::atom_centered::gradient::paw_grid_gradient(
        engine,
        &integrals.basis,
        functional,
        &spins_r,
        &weighted_r,
        &u_ext_r,
        &g_ext_atom,
        &core_atom,
    )?;
    terms_r.push(("external/center", hf_r));
    terms_r.push(("grid/pulay", pulay_r));
    terms_r.push(("grid/motion_and_partition", grid_r));

    // 2b. Hybrid exact exchange (PBE0 / HSE06): smooth atom-centered exchange + PAW screened
    // one-center, compensation-compensation, one-body, polarization, and smooth-compensation
    // exchange cross terms (including partition-weight derivatives).
    if let Some((omega, fraction)) = mandacaru_models::functional(functional)?.screened_exchange {
        let occ_scaled: Vec<nalgebra::DMatrix<R>> = (0..n_spins)
            .map(|s| {
                let c = state.coefficients[s].map(|v| v.re);
                let idx: Vec<usize> = (0..m)
                    .filter(|&i| state.occupations[s][i] > R::constant(1e-14))
                    .collect();
                let scaled = nalgebra::DMatrix::from_fn(m, idx.len(), |a, k| {
                    c[(a, idx[k])] * state.occupations[s][idx[k]].root()
                });
                l_mat * scaled
            })
            .collect();
        let spin_weight = R::constant(if restricted { 2.0 } else { 1.0 });
        let (x_pulay, x_grid) = crate::atom_centered::exchange::exchange_gradient(
            engine,
            &integrals.basis,
            &occ_scaled,
            spin_weight,
            fraction,
            omega,
        )?;
        terms_r.push(("exchange/pulay", x_pulay));
        terms_r.push(("exchange/grid", x_grid));

        let x_atoms = setup.screened_atoms::<R>(&integrals.context, omega, fraction)?;
        let x_channels = compensation::screened_channels(setup, integrals, omega)?;
        let nocc = occupied.len();
        let mut xq = vec![R::ZERO; nch * nocc * nocc];
        for (a, ch) in x_channels.iter().enumerate() {
            for i in 0..nocc {
                for j in 0..nocc {
                    if occupied[i].spin == occupied[j].spin {
                        xq[(a * nocc + i) * nocc + j] = compensation::matrix_element(
                            ch,
                            &projected[ch.atom][i],
                            &projected[ch.atom][j],
                        );
                    }
                }
            }
        }
        // Occupied orbitals and gradients on `engine.grid`: `psi_mat` (`nocc x n_pts`).
        let c_occ = nalgebra::DMatrix::<R>::from_fn(nocc, m, |i, a| occupied[i].ao[a]);
        let psi_mat = mandacaru_math::gemm::real_product(&c_occ, engine.phi());
        let dpsi_mat: [nalgebra::DMatrix<R>; 3] = std::array::from_fn(|ax| {
            mandacaru_math::gemm::real_product(&c_occ, &engine.dphi()[ax])
        });
        let mut xw = vec![R::ZERO; nch * nocc * nocc];
        let mut ch_fields: Vec<Vec<R>> = Vec::with_capacity(nch);
        let mut ch_grads: Vec<Vec<[R; 3]>> = Vec::with_capacity(nch);
        for (a, ch) in x_channels.iter().enumerate() {
            let center = positions[ch.atom];
            let mut fvals = Vec::with_capacity(n_pts);
            let mut gvals = Vec::with_capacity(n_pts);
            for &pt in &engine.grid.points {
                let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
                fvals.push(ch.field(delta));
                gvals.push(ch.gradient(delta));
            }
            for i in 0..nocc {
                for j in 0..=i {
                    if occupied[i].spin != occupied[j].spin {
                        continue;
                    }
                    let mut sum = R::ZERO;
                    for g in 0..n_pts {
                        sum += engine.grid.weight[g] * psi_mat[(i, g)] * psi_mat[(j, g)] * fvals[g];
                    }
                    xw[(a * nocc + i) * nocc + j] = sum;
                    xw[(a * nocc + j) * nocc + i] = sum;
                }
            }
            ch_fields.push(fvals);
            ch_grads.push(gvals);
        }
        let x_electro = if omega == 0.0 { electro } else { None };
        let (x_usym, x_ionic) = compensation::coupling(setup, integrals, &x_channels, x_electro)?;
        let x_moments = Moments {
            q: vec![R::ZERO; nch],
            w: vec![R::ZERO; nch],
            xq,
            xw,
            usym: x_usym,
            ionic: x_ionic,
        };
        let frac_r = R::constant(fraction);
        let scaled = |mut v: Vec<R>| {
            for x in &mut v {
                *x *= frac_r;
            }
            v
        };
        let pi_x = projections::exchange_derivatives(
            setup,
            &x_channels,
            &x_moments,
            &occupied,
            &projected,
            &|s| (x_atoms[s].factors.clone(), x_atoms[s].weights.clone()),
        );
        terms_r.push((
            "hybrid_pairs/projection",
            scaled(projections::force(integrals, &occupied, &samples, &pi_x)),
        ));
        let x_weights = compensation::pair_weights(&x_moments, &occupied, true);
        terms_r.push((
            "hybrid_pairs/electrostatic",
            scaled(compensation::electrostatic_force(
                setup,
                integrals,
                &x_channels,
                &x_weights.exchange,
            )?),
        ));
        let one_body_pi: Vec<Vec<DVector<R>>> = setup
            .atoms
            .iter()
            .enumerate()
            .map(|(a, &s)| {
                let v = ((&x_atoms[s].v + x_atoms[s].v.transpose()) * 0.5).map(R::constant);
                occupied
                    .iter()
                    .enumerate()
                    .map(|(o, orbital)| {
                        &v * &projected[a][o] * (R::constant(-2.0) * orbital.weight)
                    })
                    .collect()
            })
            .collect();
        terms_r.push((
            "hybrid_one_body/projection",
            scaled(projections::force(
                integrals,
                &occupied,
                &samples,
                &one_body_pi,
            )),
        ));
        if unrestricted {
            let mut pol_pi: Vec<Vec<DVector<R>>> = Vec::with_capacity(n_atoms);
            for (a, &s) in setup.atoms.iter().enumerate() {
                let p = setup.species_terms[s].projectors.len();
                let mut density = [
                    nalgebra::DMatrix::<R>::zeros(p, p),
                    nalgebra::DMatrix::<R>::zeros(p, p),
                ];
                for (o, orbital) in occupied.iter().enumerate() {
                    let x = &projected[a][o];
                    density[orbital.spin] += x * x.transpose() * orbital.weight;
                }
                let p_terms = R::polarization(
                    &x_atoms[s].polarization,
                    &integrals.context,
                    &density[0],
                    &density[1],
                )?;
                let fock = [p_terms.up, p_terms.down];
                pol_pi.push(
                    occupied
                        .iter()
                        .enumerate()
                        .map(|(o, orbital)| {
                            let f = (&fock[orbital.spin] + fock[orbital.spin].transpose())
                                * R::constant(0.5);
                            &f * &projected[a][o] * (R::constant(-2.0) * orbital.weight)
                        })
                        .collect(),
                );
            }
            terms_r.push((
                "hybrid_polarization/projection",
                scaled(projections::force(integrals, &occupied, &samples, &pol_pi)),
            ));
        }

        // Smooth-compensation exchange cross-term derivatives on `engine.grid`:
        // E_cross = -fraction * sum_{i,j: s_i=s_j} w_ij * sum_A xq[A,i,j] * int psi_i psi_j V^SR_A.
        let mut comp_center = vec![R::ZERO; 3 * n_atoms];
        let mut cross_pulay = vec![R::ZERO; 3 * n_atoms];
        let mut cross_grid = vec![R::ZERO; 3 * n_atoms];
        let mut owners = vec![0usize; n_pts];
        for (ia, atom) in engine.grid.atoms.iter().enumerate() {
            let end = (atom.first + atom.count).min(n_pts);
            owners[atom.first..end].fill(ia);
        }
        let mut a_mat = nalgebra::DMatrix::<R>::zeros(nocc, n_pts);
        let mut fx_val = vec![R::ZERO; n_pts];
        let mut fx_grad = vec![[R::ZERO; 3]; n_pts];
        let half = R::constant(0.5);
        for g in 0..n_pts {
            let wg = engine.grid.weight[g];
            for i in 0..nocc {
                let pi_g = psi_mat[(i, g)];
                for j in 0..nocc {
                    if occupied[i].spin != occupied[j].spin {
                        continue;
                    }
                    let wij = half * (occupied[i].weight + occupied[j].weight);
                    let pij = pi_g * psi_mat[(j, g)];
                    let mut phi_ij = R::ZERO;
                    let mut gphi_ij = [R::ZERO; 3];
                    for (a, ch) in x_channels.iter().enumerate() {
                        let q_ij = x_moments.xq[(a * nocc + i) * nocc + j];
                        if q_ij == R::ZERO {
                            continue;
                        }
                        phi_ij += q_ij * ch_fields[a][g];
                        let cg = ch_grads[a][g];
                        let fac = frac_r * wij * q_ij * pij;
                        for ax in 0..3 {
                            let term = fac * cg[ax];
                            comp_center[3 * ch.atom + ax] += wg * term;
                            gphi_ij[ax] += q_ij * cg[ax];
                        }
                    }
                    let contrib = -frac_r * wij * pij * phi_ij;
                    fx_val[g] += contrib;
                    a_mat[(i, g)] += -R::constant(2.0) * frac_r * wij * phi_ij * psi_mat[(j, g)];
                    for ax in 0..3 {
                        fx_grad[g][ax] += -frac_r * wij * pij * gphi_ij[ax];
                    }
                }
            }
            for i in 0..nocc {
                let ai = a_mat[(i, g)];
                for ax in 0..3 {
                    fx_grad[g][ax] += ai * dpsi_mat[ax][(i, g)];
                }
            }
        }
        // Pulay term from basis motion: `-sum_g w_g (sum_i c_{mu,i} A_i(g)) grad phi_mu(g)`.
        let q_ao = mandacaru_math::gemm::real_product(&c_occ.transpose(), &a_mat);
        let dphi = engine.dphi();
        for (mu, orb) in integrals.basis.orbitals.iter().enumerate() {
            let b = orb.atom;
            for ax in 0..3 {
                let mut sum = R::ZERO;
                for g in 0..n_pts {
                    sum += engine.grid.weight[g] * q_ao[(mu, g)] * dphi[ax][(mu, g)];
                }
                cross_pulay[3 * b + ax] -= sum;
            }
        }
        // Grid-point motion + partition-weight derivatives of `fx_val`.
        let distances = crate::atom_centered::partition::pair_distances(&engine.grid.centers);
        let mut w_scratch = crate::atom_centered::partition::WeightScratch::with_kind(
            &distances,
            &engine.grid.numbers,
            engine.grid.partition,
        );
        for g in 0..n_pts {
            let owner = owners[g];
            let wg = engine.grid.weight[g];
            for ax in 0..3 {
                cross_grid[3 * owner + ax] += wg * fx_grad[g][ax];
            }
            let cell = engine.grid.cell[g];
            if cell >= R::TINY
                && fx_val[g] != R::ZERO
                && crate::atom_centered::partition::weight_derivatives_into(
                    &engine.grid.centers,
                    &distances,
                    engine.grid.points[g],
                    owner,
                    Some(owner),
                    &mut w_scratch,
                )
            {
                let scale = fx_val[g] * engine.grid.weight_over_cell(g);
                for (k, d) in w_scratch.values().iter().enumerate() {
                    for ax in 0..3 {
                        cross_grid[3 * k + ax] += scale * R::constant(d[ax]);
                    }
                }
            }
        }
        terms_r.push(("hybrid_pairs/compensation_center", comp_center));
        terms_r.push(("hybrid_pairs/cross_pulay", cross_pulay));
        terms_r.push(("hybrid_pairs/cross_grid", cross_grid));
    }

    // 3. Ion-ion repulsion gradient.
    let mut ion_ion = vec![R::ZERO; 3 * n_atoms];
    for a in 0..n_atoms {
        for b in 0..n_atoms {
            if a == b {
                continue;
            }
            let delta = [
                positions[a][0] - positions[b][0],
                positions[a][1] - positions[b][1],
                positions[a][2] - positions[b][2],
            ];
            let r3 = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).powf(1.5);
            let fac = -corrections.charges[a] * corrections.charges[b] / r3;
            for k in 0..3 {
                ion_ion[3 * a + k] += R::constant(fac * delta[k]);
            }
        }
    }
    terms_r.push(("nuclear/ion_ion", ion_ion));

    let ctx = &integrals.context;
    let mut total = ctx.allocate::<R>(3 * n_atoms)?;
    let mut named = Vec::with_capacity(terms_r.len());
    for (name, vec_g) in terms_r {
        for (dst, &v) in total.as_mut_slice().iter_mut().zip(&vec_g) {
            *dst += v;
        }
        let mut buf = ctx.allocate::<R>(3 * n_atoms)?;
        buf.as_mut_slice().copy_from_slice(&vec_g);
        named.push((name, buf));
    }

    Ok(crate::forces::Gradient {
        hellmann_feynman: None,
        pulay: None,
        total,
        scheme: "paw-nao-analytic",
        stationarity: None,
        terms: named,
    })
}

/// Analytic nuclear gradient (`+dE/dR`, Ha/Bohr) of a converged spinor (noncollinear / spin-orbit)
/// `PAW-NAO` Kohn-Sham molecule (float64 only). Supports LDA, PBE, r2SCAN, DFT+U, spin-orbit
/// coupling (`*-fr`), and global/screened hybrids (`PBE0`, `HSE06`).
pub(crate) fn atomic_paw_spinor_gradient<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    state: &crate::scf::MeanField<R>,
) -> Result<crate::forces::Gradient<R>> {
    use num_complex::Complex;
    if R::precision() != mandacaru_math::storage::Precision::Float64 {
        return Err(crate::invalid(
            "PAW-NAO spinor forces are float64 only; float32 is not supported",
        ));
    }
    if integrals.electric_field.is_some() {
        return Err(mandacaru_math::Error::Unsupported(
            "PAW-NAO analytic forces with an external electric field are not implemented yet"
                .into(),
        ));
    }
    let functional = state.functional.as_deref().ok_or_else(|| {
        mandacaru_math::Error::Unsupported(
            "PAW-NAO spinor forces currently support Kohn-Sham DFT states".into(),
        )
    })?;
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| crate::invalid("PAW-NAO spinor forces require an atom-centered engine"))?;
    let corrections = integrals
        .corrections
        .as_ref()
        .ok_or_else(|| crate::invalid("PAW-NAO spinor forces require PAW corrections"))?;
    let d = state
        .densities
        .first()
        .ok_or_else(|| crate::invalid("a spinor state holds one 2m x 2m density"))?;
    let m = integrals.m();
    let n_atoms = setup.atoms.len();
    let l_mat = &integrals.lowdin;
    let half = R::constant(0.5);

    // Recompute full spinor Fock `F` (including H_SO, spheres, Hubbard, and hybrid exchange) so
    // the spin-traced energy-weighted density `W = 0.5 * (D F + F D)` is exact.
    let h_one = crate::atom_centered::spinor::one_body(integrals)?;
    let eval = crate::atom_centered::spinor::evaluate(integrals, &h_one, d, functional)?;
    let f = &eval.fock;
    let stationarity = (f * d - d * f)
        .iter()
        .fold(R::ZERO, |a, v| a.larger(v.re.hyp(v.im)))
        .report();

    // Real AO Pauli density matrices `P_c = L Re(D_c) L^T` and spin-traced `W_ao`.
    let pauli_ao: Vec<nalgebra::DMatrix<R>> = (0..4)
        .map(|c| {
            let real = mandacaru_models::noncollinear::component(d, m, c).map(|v| v.re);
            l_mat * ((&real + real.transpose()) * half) * l_mat.transpose()
        })
        .collect();
    let df = (d * f + f * d) * Complex::new(half, R::ZERO);
    let w_ortho = mandacaru_models::noncollinear::component(&df, m, 0).map(|v| v.re);
    let w_ortho_sym = (&w_ortho + w_ortho.transpose()) * half;
    let w_ao = l_mat * &w_ortho_sym * l_mat.transpose();

    // Decompose total charge `D_0` and `W_0` into real pseudo-orbitals for PAW charge/overlap terms.
    let (weight_floor, w_floor) = (
        R::constant(1e-13).larger(R::EPS),
        R::constant(1e-15).larger(R::EPS),
    );
    let mut occupied: Vec<Occupied<R>> = Vec::new();
    let charge_ortho = mandacaru_models::noncollinear::component(d, m, 0).map(|v| v.re);
    let (c_vals, c_vecs) =
        mandacaru_math::linalg::real_eigen((&charge_ortho + charge_ortho.transpose()) * half)?;
    for (i, &weight) in c_vals.iter().enumerate() {
        if weight.mag() > weight_floor {
            let ao = l_mat * c_vecs.column(i);
            occupied.push(Occupied {
                spin: 0,
                weight,
                energy: R::ZERO,
                w_weight: R::ZERO,
                ao: ao.iter().copied().collect(),
            });
        }
    }
    let (w_vals, w_vecs) = mandacaru_math::linalg::real_eigen(w_ortho_sym)?;
    for (i, &w_weight) in w_vals.iter().enumerate() {
        if w_weight.mag() > w_floor {
            let ao = l_mat * w_vecs.column(i);
            occupied.push(Occupied {
                spin: 0,
                weight: R::ZERO,
                energy: R::ZERO,
                w_weight,
                ao: ao.iter().copied().collect(),
            });
        }
    }

    // Compensation channels and moments `(q, w, U, ionic)` on `engine.grid`.
    let channels = compensation::channels::<R>(setup);
    let (_, projected) = projections::project(setup, integrals, &occupied)?;
    let nch = channels.len();
    let mut q = vec![R::ZERO; nch];
    for (ci, ch) in channels.iter().enumerate() {
        let mut sum = R::ZERO;
        for (o_idx, o) in occupied.iter().enumerate() {
            if o.weight != R::ZERO {
                let p_vec = &projected[ch.atom][o_idx];
                sum += o.weight * compensation::matrix_element(ch, p_vec, p_vec);
            }
        }
        q[ci] = sum;
    }

    let rho_total_r = engine.density(&pauli_ao[0]);
    let rho_total_f64: Vec<f64> = rho_total_r.iter().map(|v| v.widen()).collect();
    let n_pts = engine.grid.len();
    let positions = integrals.geometry.positions();
    let q_f64: Vec<f64> = q.iter().map(|v| v.widen()).collect();
    let mut w_mom = vec![R::ZERO; nch];
    let mut u_ext = vec![0.0_f64; n_pts];
    for (g, &pt) in engine.grid.points.iter().enumerate() {
        let mut v_lr = 0.0_f64;
        for (a, &s) in setup.atoms.iter().enumerate() {
            let sp = &setup.species[s];
            let sigma = setup.species_sigma(s, &integrals.grid);
            let r = super::distance(pt, positions[a]);
            v_lr += super::long_range_in(sp.charge, sigma, r);
        }
        u_ext[g] = v_lr;
    }
    for (ci, ch) in channels.iter().enumerate() {
        let center = positions[ch.atom];
        let mut acc = 0.0_f64;
        for (g, &pt) in engine.grid.points.iter().enumerate() {
            let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
            let fval = ch.field(delta).widen();
            acc += engine.grid.weight[g].widen() * rho_total_f64[g] * fval;
            u_ext[g] += q_f64[ci] * fval;
        }
        w_mom[ci] = R::constant(acc);
    }

    let electro = corrections
        .electrostatic
        .as_ref()
        .zip(corrections.ionic.as_deref());
    let (usym, ionic) = compensation::coupling(setup, integrals, &channels, electro)?;
    let moments = Moments {
        q,
        w: w_mom,
        xq: vec![],
        xw: vec![],
        usym,
        ionic,
    };

    // 1. PAW projection, local-sphere, ionic, electrostatic, SOC, Hubbard, and sphere-remainder forces.
    let samples = projections::derivative_samples(setup, integrals)?;
    let pi = projections::derivatives(
        setup, &channels, &moments, &occupied, &projected, false, false,
    );
    let contract =
        |pi_vec: &Vec<Vec<DVector<R>>>| projections::force(integrals, &occupied, &samples, pi_vec);
    let mut terms_r: Vec<(&'static str, Vec<R>)> = vec![
        ("projector_potential/projection", contract(&pi.potential)),
        ("pulay_projector/projection", contract(&pi.overlap)),
        ("pairs_coulomb/projection", contract(&pi.coulomb)),
        (
            "projector_potential/local_sphere",
            spheres::local_force(setup, integrals, &occupied)?,
        ),
        (
            "projector_potential/ionic",
            compensation::ionic_force(setup, integrals, &channels, &moments.q)?,
        ),
    ];
    let weights_pair = compensation::pair_weights(&moments, &occupied, false);
    terms_r.push((
        "pairs_coulomb/electrostatic",
        compensation::electrostatic_force(setup, integrals, &channels, &weights_pair.coulomb)?,
    ));

    // Lift `2m x 2m` spinor density `d` to AO frame for SOC, Hubbard, and sphere remainders.
    let has_so = setup.has_spin_orbit();
    let has_hubbard = corrections.hubbard.is_some();
    let has_spheres = corrections.spheres.is_some();
    if has_so || has_hubbard || has_spheres {
        let li = l_mat.map(|v| Complex::new(v, R::ZERO));
        let mut lift = nalgebra::DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
        lift.view_mut((0, 0), (m, m)).copy_from(&li);
        lift.view_mut((m, m), (m, m)).copy_from(&li);
        let d_ao = &lift * d * lift.transpose();
        if has_so {
            let so = setup.spin_orbit_gradient(&integrals.context, positions, &d_ao)?;
            terms_r.push(("spin_orbit/projections", so.into_iter().flatten().collect()));
        }
        if let Some(hub_grad) = hubbard::spinor_force(setup, integrals, &d_ao)? {
            terms_r.push(("hubbard/projection", hub_grad));
        }
        if let Some(sp_grad) = sphere_remainders::spinor_force(setup, integrals, &d_ao, functional)?
        {
            terms_r.push(("sphere_remainders/projection", sp_grad));
        }
    }

    // 2. Atom-centered spinor grid forces (kinetic, overlap, Hartree, noncollinear XC + NLCC, partition).
    let u_ext_r: Vec<R> = u_ext.iter().map(|&v| R::constant(v)).collect();
    let channels_f64 = compensation::channels::<f64>(setup);
    let g_ext_atom = |b: usize, pt: [f64; 3]| -> [f64; 3] {
        let s = setup.atoms[b];
        let sp = &setup.species[s];
        let sigma = setup.species_sigma(s, &integrals.grid);
        let center = positions[b];
        let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
        let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        let mut g_out = [0.0_f64; 3];
        if r > 1e-14 {
            let slope = radial::long_range_slope_in(sp.charge, sigma, r);
            let fac = slope / r;
            g_out[0] = fac * delta[0];
            g_out[1] = fac * delta[1];
            g_out[2] = fac * delta[2];
        }
        for (ci, ch) in channels_f64.iter().enumerate() {
            if ch.atom == b {
                let cg = ch.gradient(delta);
                g_out[0] += q_f64[ci] * cg[0];
                g_out[1] += q_f64[ci] * cg[1];
                g_out[2] += q_f64[ci] * cg[2];
            }
        }
        g_out
    };
    let core_atom = |b: usize, pt: [f64; 3]| -> ([f64; 3], [[f64; 3]; 3], [f64; 3]) {
        core_atom_derivatives(&setup.species[setup.atoms[b]], positions[b], pt)
    };
    let (hf_r, pulay_r, grid_r) = crate::atom_centered::spinor_gradient::paw_spinor_grid_gradient(
        engine,
        &integrals.basis,
        functional,
        &pauli_ao,
        &w_ao,
        &u_ext_r,
        &g_ext_atom,
        &core_atom,
    )?;
    terms_r.push(("external/center", hf_r));
    terms_r.push(("grid/pulay", pulay_r));
    terms_r.push(("grid/motion_and_partition", grid_r));

    // 2b. Spinor hybrid exact exchange (PBE0 / HSE06): smooth spinor exchange + PAW screened terms.
    if let Some((omega, fraction)) = mandacaru_models::functional(functional)?.screened_exchange {
        let (eig_vals, eig_vecs) = mandacaru_math::linalg::eigen(d.clone())?;
        let occ_idx: Vec<usize> = (0..eig_vals.len())
            .filter(|&i| eig_vals[i] > R::constant(1e-12))
            .collect();
        let count = occ_idx.len();
        let block = |s: usize, part: fn(Complex<R>) -> R| {
            let x = nalgebra::DMatrix::<R>::from_fn(m, count, |a, k| {
                part(eig_vecs[(s * m + a, occ_idx[k])]) * eig_vals[occ_idx[k]].root()
            });
            l_mat * x
        };
        let components = [
            block(0, |c| c.re),
            block(1, |c| c.re),
            block(0, |c| c.im),
            block(1, |c| c.im),
        ];
        let (x_pulay, x_grid) = crate::atom_centered::spinor_exchange::spinor_exchange_gradient(
            engine,
            &integrals.basis,
            &components,
            fraction,
            omega,
            None,
            0,
        )?;
        terms_r.push(("exchange/pulay", x_pulay));
        terms_r.push(("exchange/grid", x_grid));

        // Four real pseudo-orbitals per natural spinor `(i, s, Re/Im)` for PAW projector contractions.
        let e_idx = spinor_screened::pseudo_index;
        let mut pseudo: Vec<Occupied<R>> = Vec::with_capacity(4 * count);
        for i in 0..count {
            for s in 0..2 {
                for part in 0..2 {
                    let mat = &components[part * 2 + s];
                    pseudo.push(Occupied {
                        spin: 0,
                        weight: R::ONE,
                        energy: R::ZERO,
                        w_weight: R::ZERO,
                        ao: (0..m).map(|a| mat[(a, i)]).collect(),
                    });
                }
            }
        }
        let x_atoms = setup.screened_atoms::<R>(&integrals.context, omega, fraction)?;
        let x_channels = compensation::screened_channels(setup, integrals, omega)?;
        let (_, x_proj) = projections::project(setup, integrals, &pseudo)?;
        let x_vec: Vec<Vec<[DVector<Complex<R>>; 2]>> = x_proj
            .iter()
            .map(|rows| {
                (0..count)
                    .map(|i| {
                        std::array::from_fn(|s| {
                            rows[e_idx(i, s, 0)].zip_map(&rows[e_idx(i, s, 1)], Complex::new)
                        })
                    })
                    .collect()
            })
            .collect();
        let x_electro = if omega == 0.0 { electro } else { None };
        let (x_usym, _) = compensation::coupling(setup, integrals, &x_channels, x_electro)?;

        // Natural spinor values and gradients on `engine.grid`: `psi_c[part*2+s]` is `count x n_pts`.
        let psi_r: [nalgebra::DMatrix<R>; 4] = std::array::from_fn(|idx| {
            mandacaru_math::gemm::real_product(&components[idx].transpose(), engine.phi())
        });
        let dpsi_r: [[nalgebra::DMatrix<R>; 3]; 4] = std::array::from_fn(|idx| {
            std::array::from_fn(|ax| {
                mandacaru_math::gemm::real_product(&components[idx].transpose(), &engine.dphi()[ax])
            })
        });
        let wave =
            |i: usize, s: usize, g: usize| Complex::new(psi_r[s][(i, g)], psi_r[2 + s][(i, g)]);
        let dwave = |i: usize, s: usize, ax: usize, g: usize| {
            Complex::new(dpsi_r[s][ax][(i, g)], dpsi_r[2 + s][ax][(i, g)])
        };

        let zero_c = Complex::new(R::ZERO, R::ZERO);
        let pair_idx = |a: usize, i: usize, j: usize| (a * count + i) * count + j;
        let blocks_c: Vec<nalgebra::DMatrix<Complex<R>>> = x_channels
            .iter()
            .map(|c| ((&c.lifted + c.lifted.transpose()) * half).map(|v| Complex::new(v, R::ZERO)))
            .collect();
        let mut xq_c = vec![zero_c; nch * count * count];
        let mut xw_c = vec![zero_c; nch * count * count];
        let mut ch_fields: Vec<Vec<R>> = Vec::with_capacity(nch);
        let mut ch_grads: Vec<Vec<[R; 3]>> = Vec::with_capacity(nch);
        for (a, ch) in x_channels.iter().enumerate() {
            let xa = &x_vec[ch.atom];
            for i in 0..count {
                for j in 0..count {
                    xq_c[pair_idx(a, i, j)] = (0..2)
                        .map(|s| xa[i][s].dotc(&(&blocks_c[a] * &xa[j][s])))
                        .sum();
                }
            }
            let center = positions[ch.atom];
            let mut fvals = Vec::with_capacity(n_pts);
            let mut gvals = Vec::with_capacity(n_pts);
            for &pt in &engine.grid.points {
                let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
                fvals.push(ch.field(delta));
                gvals.push(ch.gradient(delta));
            }
            for i in 0..count {
                for j in 0..count {
                    let mut sum = zero_c;
                    for g in 0..n_pts {
                        let rho_ij = wave(i, 0, g).conj() * wave(j, 0, g)
                            + wave(i, 1, g).conj() * wave(j, 1, g);
                        sum += rho_ij * Complex::new(engine.grid.weight[g] * fvals[g], R::ZERO);
                    }
                    xw_c[pair_idx(a, i, j)] = sum;
                }
            }
            ch_fields.push(fvals);
            ch_grads.push(gvals);
        }

        let frac_r = R::constant(fraction);
        let minus_two_c = Complex::new(R::constant(-2.0), R::ZERO);
        let force_c = |pi_c: Vec<Vec<[DVector<Complex<R>>; 2]>>| -> Vec<R> {
            let real: Vec<Vec<DVector<R>>> = pi_c
                .iter()
                .map(|rows| {
                    let mut out = vec![DVector::zeros(0); 4 * count];
                    for (i, row) in rows.iter().enumerate() {
                        for s in 0..2 {
                            out[e_idx(i, s, 0)] = row[s].map(|v| v.re);
                            out[e_idx(i, s, 1)] = row[s].map(|v| v.im);
                        }
                    }
                    out
                })
                .collect();
            projections::force(integrals, &pseudo, &samples, &real)
                .into_iter()
                .map(|v| v * frac_r)
                .collect()
        };

        // 1) PAW exchange projections (one-center + comp-comp + cross).
        let mut pairs_pi = Vec::with_capacity(n_atoms);
        for (atom, &sp_idx) in setup.atoms.iter().enumerate() {
            let own: Vec<usize> = (0..nch).filter(|&a| x_channels[a].atom == atom).collect();
            let factors_c: Vec<nalgebra::DMatrix<Complex<R>>> = x_atoms[sp_idx]
                .factors
                .iter()
                .map(|fm| fm.map(|v| Complex::new(R::constant(v), R::ZERO)))
                .collect();
            let xa = &x_vec[atom];
            let p = xa.first().map_or(0, |v| v[0].len());
            let mut rows = Vec::with_capacity(count);
            for o in 0..count {
                let mut pi_s: [DVector<Complex<R>>; 2] =
                    std::array::from_fn(|_| DVector::from_element(p, zero_c));
                for j in 0..count {
                    for &a in &own {
                        let coeff: Complex<R> = (0..nch)
                            .map(|b| xq_c[pair_idx(b, j, o)] * x_usym[(a, b)])
                            .sum::<Complex<R>>()
                            + xw_c[pair_idx(a, j, o)];
                        for s in 0..2 {
                            pi_s[s] += &blocks_c[a] * &xa[j][s] * coeff;
                        }
                    }
                    for (factor, &w) in factors_c.iter().zip(&x_atoms[sp_idx].weights) {
                        let w_r = R::constant(w);
                        let elem: Complex<R> =
                            (0..2).map(|s| xa[j][s].dotc(&(factor * &xa[o][s]))).sum();
                        for s in 0..2 {
                            pi_s[s] += factor * &xa[j][s] * (elem * w_r);
                        }
                    }
                }
                rows.push(pi_s.map(|v| v * minus_two_c));
            }
            pairs_pi.push(rows);
        }
        terms_r.push(("hybrid_pairs/projection", force_c(pairs_pi)));

        // 2) PAW electrostatic compensation-compensation exchange force.
        let mut x_elec_w = nalgebra::DMatrix::<R>::zeros(nch, nch);
        for a in 0..nch {
            for b in 0..nch {
                let mut sum = R::ZERO;
                for i in 0..count {
                    for j in 0..count {
                        sum += (xq_c[pair_idx(a, i, j)] * xq_c[pair_idx(b, j, i)]).re;
                    }
                }
                x_elec_w[(a, b)] = -half * sum;
            }
        }
        let elec_g: Vec<R> =
            compensation::electrostatic_force(setup, integrals, &x_channels, &x_elec_w)?
                .into_iter()
                .map(|v| v * frac_r)
                .collect();
        terms_r.push(("hybrid_pairs/electrostatic", elec_g));

        // 3) Frozen short-range/bare semilocal exchange one-body projection force.
        let one_body_pi: Vec<Vec<[DVector<Complex<R>>; 2]>> = setup
            .atoms
            .iter()
            .enumerate()
            .map(|(atom, &sp_idx)| {
                let v = ((&x_atoms[sp_idx].v + x_atoms[sp_idx].v.transpose()) * 0.5)
                    .map(|val| Complex::new(R::constant(val), R::ZERO));
                x_vec[atom]
                    .iter()
                    .map(|xi| std::array::from_fn(|s| &v * &xi[s] * minus_two_c))
                    .collect()
            })
            .collect();
        terms_r.push(("hybrid_one_body/projection", force_c(one_body_pi)));

        // 4) Noncollinear sphere polarization projection force.
        let mut pol_pi = Vec::with_capacity(n_atoms);
        let imag_i = Complex::new(R::ZERO, R::ONE);
        for (atom, &sp_idx) in setup.atoms.iter().enumerate() {
            let xa = &x_vec[atom];
            let p = xa.first().map_or(0, |v| v[0].len());
            let mut gamma: [[nalgebra::DMatrix<Complex<R>>; 2]; 2] = std::array::from_fn(|_| {
                std::array::from_fn(|_| nalgebra::DMatrix::from_element(p, p, zero_c))
            });
            for xi in xa {
                for s in 0..2 {
                    for t in 0..2 {
                        gamma[s][t] += &xi[s] * xi[t].adjoint();
                    }
                }
            }
            let pauli_sp: [nalgebra::DMatrix<R>; 4] = [
                (&gamma[0][0] + &gamma[1][1]).map(|v| v.re),
                (&gamma[0][1] + &gamma[1][0]).map(|v| v.re),
                ((&gamma[0][1] - &gamma[1][0]) * imag_i).map(|v| v.re),
                (&gamma[0][0] - &gamma[1][1]).map(|v| v.re),
            ];
            let p_terms = <R as crate::sphere_terms::SphereScalar>::vector_gradient(
                &x_atoms[sp_idx].polarization,
                &integrals.context,
                &pauli_sp,
            )?;
            let [o0, o1, o2, o3] = p_terms
                .operators
                .map(|o| ((&o + o.transpose()) * half).map(|val| Complex::new(val, R::ZERO)));
            let h_sp = [
                [&o0 + &o3, &o1 - &o2 * imag_i],
                [&o1 + &o2 * imag_i, &o0 - &o3],
            ];
            pol_pi.push(
                xa.iter()
                    .map(|xi| {
                        std::array::from_fn(|s| {
                            (&h_sp[s][0] * &xi[0] + &h_sp[s][1] * &xi[1]) * minus_two_c
                        })
                    })
                    .collect(),
            );
        }
        terms_r.push(("hybrid_polarization/projection", force_c(pol_pi)));

        // 5) Smooth-compensation spinor exchange cross-term on `engine.grid` (center, Pulay, grid+partition).
        let mut comp_center = vec![R::ZERO; 3 * n_atoms];
        let mut cross_pulay = vec![R::ZERO; 3 * n_atoms];
        let mut cross_grid = vec![R::ZERO; 3 * n_atoms];
        let mut owners = vec![0usize; n_pts];
        for (ia, atom) in engine.grid.atoms.iter().enumerate() {
            let end = (atom.first + atom.count).min(n_pts);
            owners[atom.first..end].fill(ia);
        }
        let mut a_comp: [nalgebra::DMatrix<R>; 4] =
            std::array::from_fn(|_| nalgebra::DMatrix::<R>::zeros(count, n_pts));
        let mut fx_val = vec![R::ZERO; n_pts];
        let mut fx_grad = vec![[R::ZERO; 3]; n_pts];
        for g in 0..n_pts {
            let wg = engine.grid.weight[g];
            for i in 0..count {
                let (wi0, wi1) = (wave(i, 0, g), wave(i, 1, g));
                for j in 0..count {
                    let (wj0, wj1) = (wave(j, 0, g), wave(j, 1, g));
                    let rho_ij = wi0.conj() * wj0 + wi1.conj() * wj1;
                    let mut phi_ij = zero_c;
                    let mut gphi_ij = [zero_c; 3];
                    for (a, ch) in x_channels.iter().enumerate() {
                        let q_ji = xq_c[pair_idx(a, j, i)];
                        if q_ji == zero_c {
                            continue;
                        }
                        phi_ij += q_ji * Complex::new(ch_fields[a][g], R::ZERO);
                        let cg = ch_grads[a][g];
                        let w_re = (q_ji * rho_ij).re;
                        for ax in 0..3 {
                            comp_center[3 * ch.atom + ax] += wg * frac_r * w_re * cg[ax];
                            gphi_ij[ax] += q_ji * Complex::new(cg[ax], R::ZERO);
                        }
                    }
                    fx_val[g] += -frac_r * (phi_ij * rho_ij).re;
                    let scale_a = phi_ij * Complex::new(-R::constant(2.0) * frac_r, R::ZERO);
                    let a0 = scale_a * wj0;
                    let a1 = scale_a * wj1;
                    a_comp[0][(i, g)] += a0.re;
                    a_comp[1][(i, g)] += a1.re;
                    a_comp[2][(i, g)] += a0.im;
                    a_comp[3][(i, g)] += a1.im;
                    for ax in 0..3 {
                        fx_grad[g][ax] += -frac_r * (gphi_ij[ax] * rho_ij).re;
                    }
                }
            }
            for i in 0..count {
                for s in 0..2 {
                    let ai = Complex::new(a_comp[s][(i, g)], a_comp[2 + s][(i, g)]);
                    for ax in 0..3 {
                        fx_grad[g][ax] += (ai.conj() * dwave(i, s, ax, g)).re;
                    }
                }
            }
        }
        let mut q_ao = nalgebra::DMatrix::<R>::zeros(m, n_pts);
        for idx in 0..4 {
            q_ao += mandacaru_math::gemm::real_product(&components[idx], &a_comp[idx]);
        }
        let dphi = engine.dphi();
        for (mu, orb) in integrals.basis.orbitals.iter().enumerate() {
            let b = orb.atom;
            for ax in 0..3 {
                let mut sum = R::ZERO;
                for g in 0..n_pts {
                    sum += engine.grid.weight[g] * q_ao[(mu, g)] * dphi[ax][(mu, g)];
                }
                cross_pulay[3 * b + ax] -= sum;
            }
        }
        let distances = crate::atom_centered::partition::pair_distances(&engine.grid.centers);
        let mut w_scratch = crate::atom_centered::partition::WeightScratch::with_kind(
            &distances,
            &engine.grid.numbers,
            engine.grid.partition,
        );
        for g in 0..n_pts {
            let owner = owners[g];
            let wg = engine.grid.weight[g];
            for ax in 0..3 {
                cross_grid[3 * owner + ax] += wg * fx_grad[g][ax];
            }
            let cell = engine.grid.cell[g];
            if cell >= R::TINY
                && fx_val[g] != R::ZERO
                && crate::atom_centered::partition::weight_derivatives_into(
                    &engine.grid.centers,
                    &distances,
                    engine.grid.points[g],
                    owner,
                    Some(owner),
                    &mut w_scratch,
                )
            {
                let scale = fx_val[g] * engine.grid.weight_over_cell(g);
                for (k, d) in w_scratch.values().iter().enumerate() {
                    for ax in 0..3 {
                        cross_grid[3 * k + ax] += scale * R::constant(d[ax]);
                    }
                }
            }
        }
        terms_r.push(("hybrid_pairs/compensation_center", comp_center));
        terms_r.push(("hybrid_pairs/cross_pulay", cross_pulay));
        terms_r.push(("hybrid_pairs/cross_grid", cross_grid));
    }

    // 3. Ion-ion repulsion gradient.
    let mut ion_ion = vec![R::ZERO; 3 * n_atoms];
    for a in 0..n_atoms {
        for b in 0..n_atoms {
            if a == b {
                continue;
            }
            let delta = [
                positions[a][0] - positions[b][0],
                positions[a][1] - positions[b][1],
                positions[a][2] - positions[b][2],
            ];
            let r3 = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).powf(1.5);
            let fac = -corrections.charges[a] * corrections.charges[b] / r3;
            for k in 0..3 {
                ion_ion[3 * a + k] += R::constant(fac * delta[k]);
            }
        }
    }
    terms_r.push(("nuclear/ion_ion", ion_ion));

    let ctx = &integrals.context;
    let mut total = ctx.allocate::<R>(3 * n_atoms)?;
    let mut named = Vec::with_capacity(terms_r.len());
    for (name, vec_g) in terms_r {
        for (dst, &v) in total.as_mut_slice().iter_mut().zip(&vec_g) {
            *dst += v;
        }
        let mut buf = ctx.allocate::<R>(3 * n_atoms)?;
        buf.as_mut_slice().copy_from_slice(&vec_g);
        named.push((name, buf));
    }

    Ok(crate::forces::Gradient {
        hellmann_feynman: None,
        pulay: None,
        total,
        scheme: "paw-nao-spinor-analytic",
        stationarity: Some(stationarity),
        terms: named,
    })
}

/// Analytic nuclear gradient (`+dE/dR`, Ha/Bohr) of a `PAW-NAO` fixed-density energy functional
/// `Tr[P h] + 1/2 sum_k lambda_k (X_k | X_k) - Tr[W S] + E_nn` (float64 only). Drives `PAW-NAO`
/// variational quantum forces (`vqe`, `adapt-vqe`, `vasqa`, `valsqa`, active spaces) as well as
/// `rhf`, `uhf`, and `ghf` forces.
pub(crate) fn atomic_paw_fixed_density_gradient<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    densities: &crate::variational_gradient::FixedDensities<R>,
) -> Result<crate::forces::Gradient<R>> {
    if R::precision() != mandacaru_math::storage::Precision::Float64 {
        return Err(crate::invalid(
            "PAW-NAO forces are float64 only; float32 is not supported",
        ));
    }
    if integrals.electric_field.is_some() {
        return Err(mandacaru_math::Error::Unsupported(
            "PAW-NAO analytic fixed-density forces with an external electric field are not implemented yet"
                .into(),
        ));
    }
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| crate::invalid("PAW-NAO forces require an atom-centered engine"))?;
    let corrections = integrals
        .corrections
        .as_ref()
        .ok_or_else(|| crate::invalid("PAW-NAO forces require PAW corrections"))?;
    let m = integrals.m();
    let n_atoms = setup.atoms.len();
    let r_frame = densities.frame.ncols();
    if densities.one.shape() != (m, m)
        || densities.weighted.shape() != (m, m)
        || densities.frame.nrows() != m
        || densities
            .two
            .iter()
            .any(|f| f.orbitals() != r_frame || f.u.shape() != f.v.shape())
    {
        return Err(crate::invalid("fixed densities must match the basis"));
    }

    let half = R::constant(0.5);
    let two = R::constant(2.0);
    let sym_r = |a: &nalgebra::DMatrix<R>| (a + a.transpose()) * half;
    let sym_f64 = |a: &nalgebra::DMatrix<f64>| (a + a.transpose()) * 0.5;
    let one = sym_r(&densities.one);
    let weighted = sym_r(&densities.weighted);
    let has_one = one.iter().any(|v| *v != R::ZERO);
    let has_weighted = weighted.iter().any(|v| *v != R::ZERO);

    let channels = compensation::channels::<R>(setup);
    let nch = channels.len();
    let (c_f64, _) = projections::project(setup, integrals, &[])?;
    let c_mats: Vec<nalgebra::DMatrix<R>> = c_f64.iter().map(|c| c.map(R::constant)).collect();
    let electro = corrections
        .electrostatic
        .as_ref()
        .zip(corrections.ionic.as_deref());
    let (u_mat, ionic) = compensation::coupling(setup, integrals, &channels, electro)?;
    let usym = sym_r(&u_mat);

    let charge_of = |x: &nalgebra::DMatrix<R>, ci: usize| -> R {
        let c = &c_mats[channels[ci].atom];
        sym_f64(channels[ci].block)
            .map(R::constant)
            .component_mul(&(c.transpose() * x * c))
            .sum()
    };
    let q_one: Vec<R> = (0..nch).map(|ci| charge_of(&one, ci)).collect();

    let positions = integrals.geometry.positions();
    let n_pts = engine.grid.len();
    let u_lr: Vec<R> = engine
        .grid
        .points
        .iter()
        .map(|&pt| {
            let mut v = 0.0_f64;
            for (a, &s) in setup.atoms.iter().enumerate() {
                let sp = &setup.species[s];
                let sigma = setup.species_sigma(s, &integrals.grid);
                v += super::long_range_in(sp.charge, sigma, super::distance(pt, positions[a]));
            }
            R::constant(v)
        })
        .collect();
    let g_lr_atom = |b: usize, pt: [f64; 3]| -> [f64; 3] {
        let s = setup.atoms[b];
        let sp = &setup.species[s];
        let sigma = setup.species_sigma(s, &integrals.grid);
        let center = positions[b];
        let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
        let r = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).sqrt();
        if r > 1e-14 {
            let fac = radial::long_range_slope_in(sp.charge, sigma, r) / r;
            [fac * delta[0], fac * delta[1], fac * delta[2]]
        } else {
            [0.0; 3]
        }
    };

    let (hf_one, pulay_one, grid_one) = crate::atom_centered::gradient::paw_one_body_grid_gradient(
        engine,
        &integrals.basis,
        &one,
        &weighted,
        &u_lr,
        &g_lr_atom,
    )?;

    let mut terms_r: Vec<(&'static str, Vec<R>)> = vec![
        ("external/center", hf_one),
        ("one_body/pulay", pulay_one),
        ("one_body/grid", grid_one),
    ];

    let unit: Vec<Occupied<R>> = (0..m)
        .map(|i| Occupied {
            spin: 0,
            weight: R::ONE,
            energy: R::ZERO,
            w_weight: R::ZERO,
            ao: (0..m)
                .map(|j| if i == j { R::ONE } else { R::ZERO })
                .collect(),
        })
        .collect();
    let rows_of = |gamma: &[nalgebra::DMatrix<R>]| -> Vec<Vec<DVector<R>>> {
        gamma
            .iter()
            .map(|g| (0..m).map(|i| g.row(i).transpose()).collect())
            .collect()
    };
    let samples = if has_one || has_weighted || !densities.two.is_empty() {
        Some(projections::derivative_samples(setup, integrals)?)
    } else {
        None
    };

    if has_one {
        let mut pot_gamma = Vec::with_capacity(n_atoms);
        for (a, &s) in setup.atoms.iter().enumerate() {
            let st = &setup.species_terms[s];
            let c = &c_mats[a];
            let mut hp = sym_f64(&st.coupling).map(R::constant);
            for (ci, ch) in channels.iter().enumerate() {
                if ch.atom == a {
                    hp += sym_f64(ch.block).map(R::constant) * ionic[ci];
                }
            }
            pot_gamma.push(&one * c * hp * two);
        }
        if let Some(s) = &samples {
            terms_r.push((
                "projector_potential/projection",
                projections::force(integrals, &unit, s, &rows_of(&pot_gamma)),
            ));
        }
        let (vals, vecs) = mandacaru_math::linalg::real_eigen(one.clone())?;
        let mut one_occ = Vec::new();
        for (j, &val) in vals.iter().enumerate() {
            if val.mag() > R::constant(1e-14) {
                one_occ.push(Occupied {
                    spin: 0,
                    weight: val,
                    energy: R::ZERO,
                    w_weight: R::ZERO,
                    ao: vecs.column(j).iter().copied().collect(),
                });
            }
        }
        terms_r.push((
            "projector_potential/local_sphere",
            spheres::local_force(setup, integrals, &one_occ)?,
        ));
        if q_one.iter().any(|&v| v != R::ZERO) {
            terms_r.push((
                "projector_potential/ionic",
                compensation::ionic_force(setup, integrals, &channels, &q_one)?,
            ));
        }
    }

    if has_weighted {
        let mut ov_gamma = Vec::with_capacity(n_atoms);
        for (a, &s) in setup.atoms.iter().enumerate() {
            let st = &setup.species_terms[s];
            let c = &c_mats[a];
            ov_gamma.push(&weighted * c * sym_f64(&st.overlap).map(R::constant) * (-two));
        }
        if let Some(s) = &samples {
            terms_r.push((
                "pulay_projector/projection",
                projections::force(integrals, &unit, s, &rows_of(&ov_gamma)),
            ));
        }
    }

    if !densities.two.is_empty() {
        let mut ch_fields: Vec<Vec<R>> = Vec::with_capacity(nch);
        let mut ch_grads: Vec<Vec<[R; 3]>> = Vec::with_capacity(nch);
        for ch in &channels {
            let center = positions[ch.atom];
            let mut fvals = Vec::with_capacity(n_pts);
            let mut gvals = Vec::with_capacity(n_pts);
            for &pt in &engine.grid.points {
                let delta = [pt[0] - center[0], pt[1] - center[1], pt[2] - center[2]];
                fvals.push(ch.field(delta));
                gvals.push(ch.gradient(delta));
            }
            ch_fields.push(fvals);
            ch_grads.push(gvals);
        }

        let mut hartree_pulay = vec![R::ZERO; 3 * n_atoms];
        let mut hartree_grid = vec![R::ZERO; 3 * n_atoms];
        let mut coulomb_gamma: Vec<nalgebra::DMatrix<R>> = c_mats
            .iter()
            .map(|c| nalgebra::DMatrix::zeros(m, c.ncols()))
            .collect();
        let mut elec_weights = nalgebra::DMatrix::<R>::zeros(nch, nch);
        let mut center_mats: Vec<nalgebra::DMatrix<R>> =
            (0..nch).map(|_| nalgebra::DMatrix::zeros(m, m)).collect();

        for form in &densities.two {
            if form.lambda == R::ZERO {
                continue;
            }
            let x_k = sym_r(&(&densities.frame * form.dense() * densities.frame.transpose()));
            let (fp, fg) = crate::atom_centered::gradient::hartree_gradient(
                engine,
                &integrals.basis,
                &(&x_k * half),
            )?;
            for i in 0..3 * n_atoms {
                hartree_pulay[i] += form.lambda * fp[i];
                hartree_grid[i] += form.lambda * fg[i];
            }

            let rho_k = engine.density(&x_k);
            let q_k: Vec<R> = (0..nch).map(|ci| charge_of(&x_k, ci)).collect();
            let w_k: Vec<R> = (0..nch)
                .map(|ci| {
                    let mut acc = R::ZERO;
                    for g in 0..n_pts {
                        acc += engine.grid.weight[g] * rho_k[g] * ch_fields[ci][g];
                    }
                    acc
                })
                .collect();

            for (a, &s) in setup.atoms.iter().enumerate() {
                let st = &setup.species_terms[s];
                let c = &c_mats[a];
                let proj_k = c.transpose() * &x_k * c;
                let mut coupling = nalgebra::DMatrix::<R>::zeros(c.ncols(), c.ncols());
                for (ci, ch) in channels.iter().enumerate() {
                    if ch.atom != a {
                        continue;
                    }
                    let mut coeff = w_k[ci];
                    for cj in 0..nch {
                        coeff += usym[(ci, cj)] * q_k[cj];
                    }
                    coupling += sym_f64(ch.block).map(R::constant) * coeff;
                }
                for (f, &weight) in st.factors.iter().zip(&st.weights) {
                    let moment: R = f.map(R::constant).component_mul(&proj_k).sum();
                    coupling += sym_f64(f).map(R::constant) * (R::constant(weight) * moment);
                }
                coulomb_gamma[a] += &x_k * c * coupling * (two * form.lambda);
            }
            for ci in 0..nch {
                let scale = form.lambda * q_k[ci];
                if scale != R::ZERO {
                    center_mats[ci] += &x_k * scale;
                }
                for cj in 0..nch {
                    elec_weights[(ci, cj)] += half * form.lambda * q_k[ci] * q_k[cj];
                }
            }
        }

        terms_r.push(("two_body/hartree_pulay", hartree_pulay));
        terms_r.push(("two_body/hartree_grid", hartree_grid));
        if let Some(s) = &samples {
            terms_r.push((
                "two_body/projection",
                projections::force(integrals, &unit, s, &rows_of(&coulomb_gamma)),
            ));
        }
        terms_r.push((
            "two_body/electrostatic",
            compensation::electrostatic_force(setup, integrals, &channels, &elec_weights)?,
        ));

        // Smooth-compensation cross term `E_cross = sum_c int rho_{M_c}(r) V_{g_c}(r - R_{a_c}) dr`
        // with `M_c = sum_k lambda_k q_k[c] X_k`: center motion, basis Pulay, grid-point motion,
        // and partition-weight derivatives on `engine.grid`.
        let mut comp_center = vec![R::ZERO; 3 * n_atoms];
        let mut cross_pulay = vec![R::ZERO; 3 * n_atoms];
        let mut cross_grid = vec![R::ZERO; 3 * n_atoms];
        let mut fx_val = vec![R::ZERO; n_pts];
        let mut fx_grad = vec![[R::ZERO; 3]; n_pts];
        let mut q_ao = nalgebra::DMatrix::<R>::zeros(m, n_pts);
        let phi = engine.phi();
        let dphi = engine.dphi();
        for (ci, ch) in channels.iter().enumerate() {
            if center_mats[ci].iter().all(|&v| v == R::ZERO) {
                continue;
            }
            let m_phi = mandacaru_math::gemm::real_product(&center_mats[ci], phi);
            for g in 0..n_pts {
                let wg = engine.grid.weight[g];
                let rho_mc = m_phi.column(g).dot(&phi.column(g));
                let fv = ch_fields[ci][g];
                let cg = ch_grads[ci][g];
                fx_val[g] += rho_mc * fv;
                for ax in 0..3 {
                    let term = rho_mc * cg[ax];
                    comp_center[3 * ch.atom + ax] -= wg * term;
                    fx_grad[g][ax] += term;
                }
                for mu in 0..m {
                    q_ao[(mu, g)] += fv * m_phi[(mu, g)];
                }
            }
        }
        for (mu, orb) in integrals.basis.orbitals.iter().enumerate() {
            let b = orb.atom;
            for ax in 0..3 {
                let mut sum = R::ZERO;
                for g in 0..n_pts {
                    let term = two * q_ao[(mu, g)] * dphi[ax][(mu, g)];
                    sum += engine.grid.weight[g] * term;
                    fx_grad[g][ax] += term;
                }
                cross_pulay[3 * b + ax] -= sum;
            }
        }
        let mut owners = vec![0usize; n_pts];
        for (ia, atom) in engine.grid.atoms.iter().enumerate() {
            let end = (atom.first + atom.count).min(n_pts);
            owners[atom.first..end].fill(ia);
        }
        let distances = crate::atom_centered::partition::pair_distances(&engine.grid.centers);
        let mut w_scratch = crate::atom_centered::partition::WeightScratch::with_kind(
            &distances,
            &engine.grid.numbers,
            engine.grid.partition,
        );
        for g in 0..n_pts {
            let owner = owners[g];
            let wg = engine.grid.weight[g];
            for ax in 0..3 {
                cross_grid[3 * owner + ax] += wg * fx_grad[g][ax];
            }
            let cell = engine.grid.cell[g];
            if cell >= R::TINY
                && fx_val[g] != R::ZERO
                && crate::atom_centered::partition::weight_derivatives_into(
                    &engine.grid.centers,
                    &distances,
                    engine.grid.points[g],
                    owner,
                    Some(owner),
                    &mut w_scratch,
                )
            {
                let scale = fx_val[g] * engine.grid.weight_over_cell(g);
                for (k, d) in w_scratch.values().iter().enumerate() {
                    for ax in 0..3 {
                        cross_grid[3 * k + ax] += scale * R::constant(d[ax]);
                    }
                }
            }
        }
        terms_r.push(("two_body/compensation_center", comp_center));
        terms_r.push(("two_body/cross_pulay", cross_pulay));
        terms_r.push(("two_body/cross_grid", cross_grid));
    }

    // Ion-ion repulsion gradient.
    let mut ion_ion = vec![R::ZERO; 3 * n_atoms];
    for a in 0..n_atoms {
        for b in 0..n_atoms {
            if a == b {
                continue;
            }
            let delta = [
                positions[a][0] - positions[b][0],
                positions[a][1] - positions[b][1],
                positions[a][2] - positions[b][2],
            ];
            let r3 = (delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]).powf(1.5);
            let fac = -corrections.charges[a] * corrections.charges[b] / r3;
            for k in 0..3 {
                ion_ion[3 * a + k] += R::constant(fac * delta[k]);
            }
        }
    }
    terms_r.push(("nuclear/ion_ion", ion_ion));

    if let Some(cluster) = &densities.cluster_frame {
        terms_r.push(("frame/cluster", cluster.molecule()?.to_vec()));
    }

    let ctx = &integrals.context;
    let mut total = ctx.allocate::<R>(3 * n_atoms)?;
    let mut named = Vec::with_capacity(terms_r.len());
    for (name, vec_g) in terms_r {
        for (dst, &v) in total.as_mut_slice().iter_mut().zip(&vec_g) {
            *dst += v;
        }
        let mut buf = ctx.allocate::<R>(3 * n_atoms)?;
        buf.as_mut_slice().copy_from_slice(&vec_g);
        named.push((name, buf));
    }
    if total.as_slice().iter().any(|v| !v.is_finite()) {
        return Err(crate::invalid("nonfinite PAW-NAO fixed-density gradient"));
    }

    Ok(crate::forces::Gradient {
        hellmann_feynman: None,
        pulay: None,
        total,
        scheme: "paw-nao-analytic",
        stationarity: None,
        terms: named,
    })
}

/// Analytic `-tr[W dS]` gradient (`3 * atoms`, Ha/Bohr) for `PAW-NAO`, combining the smooth
/// atom-centered overlap Pulay/grid-motion/partition derivative and the PAW projector overlap
/// derivative `pulay_projector/projection`.
pub(crate) fn atomic_paw_weighted_density_gradient<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    weighted: &nalgebra::DMatrix<R>,
) -> Result<Vec<R>> {
    if R::precision() != mandacaru_math::storage::Precision::Float64 {
        return Err(crate::invalid(
            "PAW-NAO forces are float64 only; float32 is not supported",
        ));
    }
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| crate::invalid("PAW-NAO forces require an atom-centered engine"))?;
    let m = integrals.m();
    let n_atoms = setup.atoms.len();
    let half = R::constant(0.5);
    let two = R::constant(2.0);
    let w_sym = (weighted + weighted.transpose()) * half;
    let zeros_m = nalgebra::DMatrix::<R>::zeros(m, m);
    let zeros_pts = vec![R::ZERO; engine.grid.len()];
    let (_, pulay, grid) = crate::atom_centered::gradient::paw_one_body_grid_gradient(
        engine,
        &integrals.basis,
        &zeros_m,
        &w_sym,
        &zeros_pts,
        &|_, _| [0.0; 3],
    )?;
    let (c_f64, _) = projections::project(setup, integrals, &[])?;
    let samples = projections::derivative_samples(setup, integrals)?;
    let unit: Vec<Occupied<R>> = (0..m)
        .map(|i| Occupied {
            spin: 0,
            weight: R::ONE,
            energy: R::ZERO,
            w_weight: R::ZERO,
            ao: (0..m)
                .map(|j| if i == j { R::ONE } else { R::ZERO })
                .collect(),
        })
        .collect();
    let mut ov_gamma = Vec::with_capacity(n_atoms);
    for (a, &s) in setup.atoms.iter().enumerate() {
        let st = &setup.species_terms[s];
        let c = c_f64[a].map(R::constant);
        let ov = ((&st.overlap + st.overlap.transpose()) * 0.5).map(R::constant);
        ov_gamma.push(&w_sym * &c * ov * (-two));
    }
    let rows: Vec<Vec<DVector<R>>> = ov_gamma
        .iter()
        .map(|g| (0..m).map(|i| g.row(i).transpose()).collect())
        .collect();
    let proj = projections::force(integrals, &unit, &samples, &rows);
    Ok((0..3 * n_atoms)
        .map(|i| pulay[i] + grid[i] + proj[i])
        .collect())
}

/// Analytic nuclear gradient (`+dE/dR`, Ha/Bohr) of a converged collinear `PAW-NAO` Hartree-Fock
/// (`rhf` or `uhf`) molecule via [`atomic_paw_fixed_density_gradient`].
pub(crate) fn atomic_paw_hf_gradient<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    state: &crate::scf::MeanField<R>,
) -> Result<crate::forces::Gradient<R>> {
    use crate::variational_gradient::{FixedDensities, Form};
    let restricted = state.method == mandacaru_models::spin::SpinRep::Restricted;
    let unrestricted = state.method == mandacaru_models::spin::SpinRep::Unrestricted;
    if !restricted && !unrestricted {
        return Err(crate::invalid(
            "PAW-NAO collinear Hartree-Fock forces support rhf and uhf only",
        ));
    }
    let m = integrals.m();
    let l = &integrals.lowdin;
    let n_spins = if restricted { 1 } else { 2 };
    let mult = R::constant(if restricted { 2.0 } else { 1.0 });
    let mut one = nalgebra::DMatrix::<R>::zeros(m, m);
    let mut weighted = nalgebra::DMatrix::<R>::zeros(m, m);
    let mut frame_cols: Vec<Vec<R>> = Vec::new();
    let mut occ_weights: Vec<R> = Vec::new();
    let mut spin_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_spins);

    for s in 0..n_spins {
        let start = frame_cols.len();
        let d_ao = l * state.densities[s].map(|c| c.re) * l.transpose();
        one += &d_ao * mult;
        let c_ao = l * state.coefficients[s].map(|c| c.re);
        for i in 0..m {
            let occ = state.occupations[s][i];
            if occ.mag() <= R::constant(1e-14) {
                continue;
            }
            let eps = state.energies[s][i];
            let col: Vec<R> = (0..m).map(|a| c_ao[(a, i)]).collect();
            for a in 0..m {
                for b in 0..m {
                    weighted[(a, b)] += mult * occ * eps * col[a] * col[b];
                }
            }
            frame_cols.push(col);
            occ_weights.push(occ);
        }
        spin_ranges.push((start, frame_cols.len()));
    }

    let nocc = frame_cols.len();
    let frame = nalgebra::DMatrix::<R>::from_fn(m, nocc, |a, k| frame_cols[k][a]);
    let mut two_forms = Vec::new();
    if nocc > 0 {
        let diag = nalgebra::DMatrix::from_diagonal(&DVector::from_iterator(
            nocc,
            occ_weights.iter().map(|&f| mult * f),
        ));
        two_forms.push(Form::from_matrix(R::ONE, &diag));
        for &(start, end) in &spin_ranges {
            for i in start..end {
                for j in i..end {
                    let mut u = nalgebra::DMatrix::<R>::zeros(nocc, 1);
                    let mut v = nalgebra::DMatrix::<R>::zeros(nocc, 1);
                    u[(i, 0)] = R::ONE;
                    v[(j, 0)] = R::ONE;
                    let pair_mult = if i == j {
                        -mult
                    } else {
                        R::constant(-2.0) * mult
                    };
                    let lambda = pair_mult * occ_weights[i] * occ_weights[j];
                    two_forms.push(Form { lambda, u, v });
                }
            }
        }
    }

    let densities = FixedDensities {
        one,
        weighted,
        frame,
        two: two_forms,
        cluster_frame: None,
    };
    atomic_paw_fixed_density_gradient(setup, integrals, &densities)
}

/// Analytic nuclear gradient (`+dE/dR`, Ha/Bohr) of a converged spinor `PAW-NAO` generalized
/// Hartree-Fock (`ghf`) molecule via [`atomic_paw_fixed_density_gradient`] plus PAW spin-orbit
/// projection derivatives.
pub(crate) fn atomic_paw_ghf_gradient<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    state: &crate::scf::MeanField<R>,
) -> Result<crate::forces::Gradient<R>> {
    use crate::variational_gradient::{FixedDensities, Form};
    use num_complex::Complex;
    if R::precision() != mandacaru_math::storage::Precision::Float64 {
        return Err(crate::invalid(
            "PAW-NAO forces are float64 only; float32 is not supported",
        ));
    }
    if state.method != mandacaru_models::spin::SpinRep::Spinor || state.functional.is_some() {
        return Err(crate::invalid(
            "PAW-NAO GHF gradient requires a spinor Hartree-Fock state",
        ));
    }
    let m = integrals.m();
    let d_ortho = state
        .densities
        .first()
        .ok_or_else(|| crate::invalid("a spinor state holds one density"))?;
    let c_ortho = state
        .coefficients
        .first()
        .ok_or_else(|| crate::invalid("a spinor state holds one coefficient matrix"))?;
    let occs = state
        .occupations
        .first()
        .ok_or_else(|| crate::invalid("a spinor state holds one occupation vector"))?;
    let energies = state
        .energies
        .first()
        .ok_or_else(|| crate::invalid("a spinor state holds one energy vector"))?;

    let l = &integrals.lowdin;
    let l_c = l.map(|v| Complex::new(v, R::ZERO));
    let mut l2 = nalgebra::DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
    l2.view_mut((0, 0), (m, m)).copy_from(&l_c);
    l2.view_mut((m, m), (m, m)).copy_from(&l_c);
    let d_ao = &l2 * d_ortho * l2.transpose();
    let c_ao = &l2 * c_ortho;

    let one = (d_ao.view((0, 0), (m, m)) + d_ao.view((m, m), (m, m))).map(|z| z.re);
    let mut w_spinor = nalgebra::DMatrix::<Complex<R>>::zeros(2 * m, 2 * m);
    let mut occ_cols: Vec<(Vec<Complex<R>>, Vec<Complex<R>>)> = Vec::new();
    for k in 0..2 * m {
        let occ = occs[k];
        if occ.mag() <= R::constant(1e-14) {
            continue;
        }
        let scale = Complex::new(occ * energies[k], R::ZERO);
        let col = c_ao.column(k);
        w_spinor += col * col.adjoint() * scale;
        let root = occ.root();
        let up: Vec<Complex<R>> = (0..m).map(|a| c_ao[(a, k)] * root).collect();
        let dn: Vec<Complex<R>> = (0..m).map(|a| c_ao[(m + a, k)] * root).collect();
        occ_cols.push((up, dn));
    }
    let weighted = (w_spinor.view((0, 0), (m, m)) + w_spinor.view((m, m), (m, m))).map(|z| z.re);

    let half = R::constant(0.5);
    let mut two_forms = vec![Form::from_matrix(R::ONE, &one)];
    let nocc = occ_cols.len();
    for k in 0..nocc {
        for l_idx in k..nocc {
            let mut x_re = nalgebra::DMatrix::<R>::zeros(m, m);
            let mut x_im = nalgebra::DMatrix::<R>::zeros(m, m);
            let (ref uk, ref dk) = occ_cols[k];
            let (ref ul, ref dl) = occ_cols[l_idx];
            for a in 0..m {
                for b in 0..m {
                    let prod = uk[a].conj() * ul[b] + dk[a].conj() * dl[b];
                    x_re[(a, b)] = prod.re;
                    x_im[(a, b)] = prod.im;
                }
            }
            let x_re_sym = (&x_re + x_re.transpose()) * half;
            let lambda = if k == l_idx {
                -R::ONE
            } else {
                R::constant(-2.0)
            };
            if x_re_sym.amax() > R::constant(1e-15) {
                two_forms.push(Form::from_matrix(lambda, &x_re_sym));
            }
            if k < l_idx {
                let x_im_sym = (&x_im + x_im.transpose()) * half;
                if x_im_sym.amax() > R::constant(1e-15) {
                    two_forms.push(Form::from_matrix(lambda, &x_im_sym));
                }
            }
        }
    }

    let densities = FixedDensities {
        one,
        weighted,
        frame: nalgebra::DMatrix::<R>::identity(m, m),
        two: two_forms,
        cluster_frame: None,
    };
    let mut grad = atomic_paw_fixed_density_gradient(setup, integrals, &densities)?;
    if integrals.has_spin_orbit() {
        let so: Vec<R> = setup
            .spin_orbit_gradient(&integrals.context, integrals.geometry.positions(), &d_ao)?
            .into_iter()
            .flatten()
            .collect();
        let mut buf = integrals.context.allocate::<R>(so.len())?;
        for ((tot, dst), &v) in grad
            .total
            .as_mut_slice()
            .iter_mut()
            .zip(buf.as_mut_slice())
            .zip(&so)
        {
            *tot += v;
            *dst = v;
        }
        grad.terms.push(("spin_orbit/projections", buf));
    }
    grad.scheme = "paw-nao-spinor-analytic";
    Ok(grad)
}
