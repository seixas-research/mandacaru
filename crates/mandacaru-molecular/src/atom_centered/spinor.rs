//! Spinor (noncollinear) Kohn-Sham on the atom-centered grid of an all-electron molecule.
//!
//! The `2m x 2m` density `D` (orthonormal frame, alpha block first) has the Pauli components
//! `D_0 = D_aa + D_bb` and `D_a` (`a = x, y, z`) of `noncollinear::component`; their densities
//! `n`, `m_x`, `m_y`, `m_z` at the atom-centered points are `sum_ab Re(D_c)_ab phi_a phi_b` of the
//! AO-frame matrices `L Re(D_c) L^T`. The Hartree matrix is that of the charge alone (the multipole
//! solver of the scalar engine). The exchange-correlation is the noncollinear gradient reduction
//! of `mandacaru_models::noncollinear_gga` at each point (exact for a collinear state, smooth at
//! every node of `m`, with no spin frame), which gives the scalar and the three vector potentials
//! and, for a gradient functional, the four fluxes; the channel matrices are assembled by the
//! engine's quadrature and joined as `sum_c sigma_c x V_c`. The spin-orbit operator of a
//! scalar-relativistic basis ([`Engine::spin_orbit_channels`]) is a fixed one-body term.
//!
//! LDA, PBE, r2SCAN (the four-branch reduction of `noncollinear_meta` on the Pauli kinetic densities
//! `tau_c = 1/2 sum_ab Re(D_c)_ab grad phi_a . grad phi_b`, the paramagnetic current neglected), the
//! global and screened hybrids and Hartree-Fock (the exact exchange `-f/2 tr[D K]` of the full
//! `2m x 2m` density from the Cholesky factors of the pair matrix) and DFT+U (the spinor shells of
//! [`crate::hubbard`]) run here, and the rVV10 nonlocal correlation of the charge density (summed on the coarse rule of [`super::kohn_sham::nonlocal_engine`]).
use crate::{real::MolecularReal, spinor_dft::SpinorEvaluation, MolecularIntegrals};
use mandacaru_math::{gemm::real_product, projection::Series, Error, Result};
use mandacaru_models::{
    noncollinear,
    noncollinear_gga::{Fields, Semilocal},
    noncollinear_meta::{self, MetaFields, R2scanRelativistic},
    term::{Energies, EnergySlot},
};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;

type Matrix<R> = DMatrix<Complex<R>>;

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!(
        "{what} is not implemented for the spinor Kohn-Sham of the NAO basis (LDA, PBE, r2SCAN, the hybrids, Hartree-Fock and DFT+U are)"
    ))
}

/// The spin-orbit term of the scalar-relativistic basis of `integrals` in the orthonormal frame,
/// `sigma_c x (-i L^T A_c L)` summed over `c`, or `None` for a nonrelativistic basis.
pub(crate) fn spin_orbit_term<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<Option<Matrix<R>>> {
    let Some(engine) = integrals.atomic.as_ref() else {
        return Ok(None);
    };
    let Some(channels) = engine.spin_orbit_channels() else {
        return Ok(None);
    };
    let (m, l) = (integrals.m(), &integrals.lowdin);
    let minus_i = Complex::new(R::ZERO, -R::ONE);
    let mut h = Matrix::<R>::zeros(2 * m, 2 * m);
    let mut parts = vec![Matrix::<R>::zeros(m, m)];
    for a in &channels {
        let ortho = l.transpose() * a * l;
        parts.push(ortho.map(|v| minus_i * v));
    }
    noncollinear::assemble_into(&mut h, &parts, m);
    Ok(Some(h))
}

/// What the atom-centered spinor evaluation can run for `name`; raises by name otherwise.
pub(crate) fn check(name: &str) -> Result<()> {
    let definition = mandacaru_models::functional(name)?;
    if !definition.semilocal.meta() && !definition.semilocal.noncollinear() {
        return Err(unsupported(&format!("the functional {name}")));
    }
    Ok(())
}

/// The exchange matrix `K^{st} = sum_L B_L D^{st} B_L` of the four spin blocks of the `2m x 2m`
/// density `d` with the Cholesky factors `B_L` of the pair matrix (`K_pq = (pr|sq) D_rs`).
pub(crate) fn spinor_exchange<R: MolecularReal>(
    eri: &crate::integrals::Eri<R>,
    m: usize,
    d: &Matrix<R>,
) -> Result<Matrix<R>> {
    let rank = eri
        .factor_count()
        .ok_or_else(|| crate::invalid("the exact exchange needs the factored pair matrix"))?;
    let mut k = Matrix::<R>::zeros(2 * m, 2 * m);
    let blocks: Vec<Matrix<R>> = (0..4)
        .map(|b| d.view(((b / 2) * m, (b % 2) * m), (m, m)).into_owned())
        .collect();
    for column in 0..rank {
        let b = eri.factor(column).map(|v| Complex::new(v, R::ZERO));
        for (index, block) in blocks.iter().enumerate() {
            let product = &b * block * &b;
            let mut target = k.view_mut(((index / 2) * m, (index % 2) * m), (m, m));
            target += product;
        }
    }
    Ok(k)
}

/// The energy and `2m x 2m` Fock matrix of the spinor density `d` with the fixed one-body operator
/// `h` (`2m x 2m`: the core Hamiltonian on both spin blocks and the spin-orbit term).
pub(crate) fn evaluate<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    h: &Matrix<R>,
    d: &Matrix<R>,
    name: &str,
) -> Result<SpinorEvaluation<R>> {
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| crate::invalid("the integrals carry no atom-centered engine"))?;
    evaluate_on_engine(integrals, engine, h, d, name)
}

/// [`evaluate`] with the Coulomb and exchange-correlation potentials of an explicit `engine`
/// (the level-0 grid of a multigrid SCF).
pub(crate) fn evaluate_on_engine<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    engine: &super::Engine<R>,
    h: &Matrix<R>,
    d: &Matrix<R>,
    name: &str,
) -> Result<SpinorEvaluation<R>> {
    check(name)?;
    let (m, l) = (integrals.m(), &integrals.lowdin);
    let definition = mandacaru_models::functional(name)?;
    // The AO-frame real symmetric matrix of each Pauli channel and its density at the points.
    let ao: Vec<DMatrix<R>> = (0..4)
        .map(|c| {
            let real = noncollinear::component(d, m, c).map(|v| v.re);
            l * ((&real + real.transpose()) * R::constant(0.5)) * l.transpose()
        })
        .collect();
    let (mut e_xc, xc_channels) = engine.spinor_exchange_correlation(name, &ao)?;
    // The rVV10 nonlocal correlation sees the charge alone: its energy and its potential matrix
    // (the same for either spin) on the coarse rule it is summed on.
    let nonlocal = match definition.nonlocal_b {
        Some(b) => {
            let half_charge = &ao[0] * R::constant(0.5);
            let (energy, mut matrices) = super::kohn_sham::nonlocal_engine(integrals)?
                .nonlocal_correlation(b, std::slice::from_ref(&half_charge))?;
            e_xc += energy;
            matrices.pop()
        }
        None => None,
    };
    let (mut e_hartree, mut coulomb) = engine.coulomb(&ao[0])?;
    if let Some(solv) = &integrals.solvent {
        let (e_solv, v_solv) = solv.evaluate(&integrals.context, engine, &ao[0])?;
        e_hartree += e_solv;
        coulomb += v_solv;
    }
    let mut channels = Vec::with_capacity(4);
    for (c, xc) in xc_channels.into_iter().enumerate() {
        let mut v = xc;
        if c == 0 {
            v += &coulomb;
            if let Some(nl) = &nonlocal {
                v += nl;
            }
        }
        let g = l.transpose() * v * l;
        let half = R::constant(0.5);
        channels.push(Matrix::<R>::from_fn(m, m, |a, b| {
            Complex::new(half * (g[(a, b)] + g[(b, a)]), R::ZERO)
        }));
    }
    let mut fock = h.clone();
    noncollinear::assemble_into(&mut fock, &channels, m);
    let mut one_body = Series::<R>::new();
    for a in 0..2 * m {
        for b in 0..2 * m {
            one_body.add((d[(a, b)] * h[(b, a)]).re);
        }
    }
    let mut energies = Energies::default();
    energies.add(EnergySlot::OneBody, one_body.value());
    energies.add(EnergySlot::Hartree, e_hartree);
    energies.add(EnergySlot::Xc, e_xc);
    // The exact exchange of the spinor density: `-f/2 tr[D K]` and `-f K` in the Fock matrix.
    if let Some((omega, fraction)) = definition.screened_exchange {
        let eri = if omega == 0. {
            integrals.grid_eri()?
        } else {
            super::kohn_sham::short_range_eri(integrals, omega)?
        };
        let k = spinor_exchange(&eri, m, d)?;
        let f = R::constant(fraction);
        let mut trace = R::ZERO;
        for a in 0..2 * m {
            for b in 0..2 * m {
                trace += (d[(a, b)] * k[(b, a)]).re;
            }
        }
        energies.add(EnergySlot::ExactExchange, -R::constant(0.5) * f * trace);
        fock -= k.map(|v| v * Complex::new(f, R::ZERO));
    }
    let (hubbard_energy, hubbard_report) = match integrals.atomic_hubbard.as_ref() {
        Some(hubbard) => {
            let (energy, shift, report) = hubbard.evaluate_spinor(&integrals.context, d)?;
            fock += shift;
            energies.add(EnergySlot::Hubbard, energy);
            (Some(energy), Some(report))
        }
        None => (None, None),
    };
    Ok(SpinorEvaluation {
        fock,
        energy: energies.total(),
        xc: e_xc,
        hartree: e_hartree,
        hubbard_energy,
        hubbard_report,
        terms: energies,
        xc_current: [R::ZERO; 3],
    })
}

/// The noncollinear exchange-correlation at the points: its energy, the energy per unit weight at
/// each point, the potentials of the four channels (`n`, `m_x`, `m_y`, `m_z`) and, for a gradient
/// functional, their fluxes `dE/d grad`, and for a meta-GGA the potentials of the four kinetic
/// densities.
pub(crate) struct XcFields<R> {
    pub energy: R,
    pub density: Vec<R>,
    pub potential: Vec<Vec<R>>,
    pub flux: Vec<[Vec<R>; 3]>,
    /// `dE / d tau_c` of the four kinetic densities of a meta-GGA (empty otherwise).
    pub tau: Vec<Vec<R>>,
}

/// The fields of [`XcFields`] from the channel densities `rho` and, for a gradient functional,
/// their gradients `slope` at the points of `engine`.
pub(crate) fn xc_point_fields<R: MolecularReal>(
    engine: &super::Engine<R>,
    name: &str,
    gradient: bool,
    rho: &[Vec<R>],
    slope: &[[Vec<R>; 3]],
    tau: &[Vec<R>],
) -> Result<XcFields<R>> {
    xc_point_fields_weighted(&engine.grid.weight, name, gradient, rho, slope, tau)
}

/// [`xc_point_fields`] at points with the energy weights `weight` (the grid's, or the orbit
/// weights of a wedge).
pub(crate) fn xc_point_fields_weighted<R: MolecularReal>(
    weight: &[R],
    name: &str,
    gradient: bool,
    rho: &[Vec<R>],
    slope: &[[Vec<R>; 3]],
    tau: &[Vec<R>],
) -> Result<XcFields<R>> {
    let n = weight.len();
    let kind = mandacaru_models::functional(name)?.semilocal;
    if matches!(kind, mandacaru_models::Semilocal::Hf) {
        // Hartree-Fock has no semilocal part.
        return Ok(XcFields {
            energy: R::ZERO,
            density: vec![R::ZERO; n],
            potential: vec![vec![R::ZERO; n]; 4],
            flux: (0..4).map(|_| std::array::from_fn(|_| vec![])).collect(),
            tau: vec![],
        });
    }
    let meta = kind.meta();
    let point = if meta {
        None
    } else {
        Some(Semilocal::new(name, false)?)
    };
    let partials = (0..n)
        .into_par_iter()
        .map(|g| {
            if rho[0][g] <= R::WEIGHT_CUTOFF {
                return Ok(None);
            }
            if meta {
                let mut fields = MetaFields {
                    n: rho[0][g],
                    m: [rho[1][g], rho[2][g], rho[3][g]],
                    tau: tau[0][g],
                    t: [tau[1][g], tau[2][g], tau[3][g]],
                    ..MetaFields::default()
                };
                for i in 0..3 {
                    fields.grad_n[i] = slope[0][i][g];
                    for a in 0..3 {
                        fields.grad_m[i][a] = slope[a + 1][i][g];
                    }
                }
                return noncollinear_meta::evaluate(&R2scanRelativistic(false), &fields).map(|p| {
                    Some(Point {
                        energy: p.energy,
                        n: p.n,
                        m: p.m,
                        flux_n: p.flux_n,
                        flux_m: p.flux_m,
                        tau: p.tau,
                        t: p.t,
                    })
                });
            }
            let mut fields = Fields {
                n: rho[0][g],
                m: [rho[1][g], rho[2][g], rho[3][g]],
                grad_n: [R::ZERO; 3],
                grad_m: [[R::ZERO; 3]; 3],
            };
            if gradient {
                for i in 0..3 {
                    fields.grad_n[i] = slope[0][i][g];
                    for a in 0..3 {
                        fields.grad_m[i][a] = slope[a + 1][i][g];
                    }
                }
            }
            let point = point
                .as_ref()
                .ok_or_else(|| crate::invalid("a gradient point function is needed"))?;
            R::noncollinear_point(point, &fields).map(|p| {
                Some(Point {
                    energy: p.energy,
                    n: p.n,
                    m: p.m,
                    flux_n: p.flux_n,
                    flux_m: p.flux_m,
                    tau: R::ZERO,
                    t: [R::ZERO; 3],
                })
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let mut e_xc = Series::<R>::new();
    let mut tau_potential: Vec<Vec<R>> = if meta {
        vec![vec![R::ZERO; n]; 4]
    } else {
        vec![]
    };
    let mut potential: Vec<Vec<R>> = vec![vec![R::ZERO; n]; 4];
    let mut flux: Vec<[Vec<R>; 3]> = (0..4)
        .map(|_| std::array::from_fn(|_| vec![R::ZERO; if gradient { n } else { 0 }]))
        .collect();
    for (g, partial) in partials.iter().enumerate() {
        let Some(p) = partial else { continue };
        e_xc.add(p.energy * weight[g]);
        potential[0][g] = p.n;
        for a in 0..3 {
            potential[a + 1][g] = p.m[a];
        }
        if meta {
            tau_potential[0][g] = p.tau;
            for a in 0..3 {
                tau_potential[a + 1][g] = p.t[a];
            }
        }
        if gradient {
            for i in 0..3 {
                flux[0][i][g] = p.flux_n[i];
                for a in 0..3 {
                    flux[a + 1][i][g] = p.flux_m[i][a];
                }
            }
        }
    }
    let mut density = vec![R::ZERO; n];
    for (g, partial) in partials.iter().enumerate() {
        if let Some(p) = partial {
            density[g] = p.energy;
        }
    }
    Ok(XcFields {
        energy: e_xc.value(),
        density,
        potential,
        flux,
        tau: tau_potential,
    })
}

/// The partials of one point of either reduction (the kinetic ones zero for a GGA).
struct Point<R> {
    energy: R,
    n: R,
    m: [R; 3],
    flux_n: [R; 3],
    flux_m: [[R; 3]; 3],
    tau: R,
    t: [R; 3],
}

/// The `2m x 2m` one-body operator of the atomic spinor route: the core Hamiltonian on both spin
/// blocks and the spin-orbit term of a scalar-relativistic basis.
pub(crate) fn one_body<R: MolecularReal>(integrals: &MolecularIntegrals<R>) -> Result<Matrix<R>> {
    let m = integrals.m();
    let core = integrals.kohn_sham_core();
    let mut h = Matrix::<R>::zeros(2 * m, 2 * m);
    h.view_mut((0, 0), (m, m)).copy_from(&core);
    h.view_mut((m, m), (m, m)).copy_from(&core);
    if let Some(so) = spin_orbit_term(integrals)? {
        h += so;
    }
    Ok(h)
}

impl<R: MolecularReal> super::Engine<R> {
    /// The exchange-correlation energy and the four channel potential matrices (charge, `m_x`,
    /// `m_y`, `m_z`; AO frame, gradient and kinetic terms included) of the AO-frame Pauli channel
    /// matrices `ao`. A state invariant under the point group of the grid (and its antiunitary
    /// part: time reversal times an operation that reverses the magnetization) sweeps the wedge
    /// when [`Self::enable_group`] is on; any other sweeps the whole grid.
    pub fn spinor_exchange_correlation(
        &self,
        name: &str,
        ao: &[DMatrix<R>],
    ) -> Result<(R, Vec<DMatrix<R>>)> {
        if let Some((wedge, actions)) = self.symmetric_wedge_spinor(ao) {
            return self.spinor_exchange_correlation_in(wedge, &actions, name, ao);
        }
        let n = self.grid.len();
        let definition = mandacaru_models::functional(name)?;
        let gradient = definition.semilocal.gradient();
        let meta = definition.semilocal.meta();
        let coefficients: Vec<DMatrix<R>> = ao.iter().map(|a| real_product(a, &self.phi)).collect();
        let rho: Vec<Vec<R>> = coefficients
            .iter()
            .map(|c| {
                (0..n)
                    .map(|g| c.column(g).dot(&self.phi.column(g)))
                    .collect()
            })
            .collect();
        let slope: Vec<[Vec<R>; 3]> = if gradient {
            coefficients
                .iter()
                .map(|c| {
                    std::array::from_fn(|a| {
                        (0..n)
                            .map(|g| R::constant(2.) * c.column(g).dot(&self.dphi[a].column(g)))
                            .collect()
                    })
                })
                .collect()
        } else {
            vec![]
        };
        let tau: Vec<Vec<R>> = if meta {
            ao.iter().map(|a| self.kinetic_density(a)).collect()
        } else {
            vec![]
        };
        let XcFields {
            energy,
            density: _,
            potential,
            flux,
            tau: tau_potential,
        } = xc_point_fields(self, name, gradient, &rho, &slope, &tau)?;
        let weighted = |f: &[R]| -> Vec<R> {
            f.iter()
                .zip(&self.grid.weight)
                .map(|(v, w)| *v * *w)
                .collect()
        };
        let mut channels = Vec::with_capacity(4);
        for c in 0..4 {
            let mut v = self.matrix_of(&potential[c]);
            if gradient {
                for i in 0..3 {
                    let part = real_product(
                        &super::engine::column_scaled(&self.phi, &weighted(&flux[c][i])),
                        &self.dphi[i].transpose(),
                    );
                    v += &part + part.transpose();
                }
            }
            if meta {
                let factor: Vec<R> = weighted(&tau_potential[c])
                    .iter()
                    .map(|t| *t * R::constant(0.5))
                    .collect();
                for i in 0..3 {
                    v += real_product(
                        &super::engine::column_scaled(&self.dphi[i], &factor),
                        &self.dphi[i].transpose(),
                    );
                }
            }
            channels.push(v);
        }
        Ok((energy, channels))
    }
}
