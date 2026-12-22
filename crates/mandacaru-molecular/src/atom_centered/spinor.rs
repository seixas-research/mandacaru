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
//! LDA and PBE (the functionals the reduction covers) run here; a meta-GGA, the nonlocal
//! correlation and a hybrid raise by name.
use crate::{real::MolecularReal, spinor_dft::SpinorEvaluation, MolecularIntegrals};
use mandacaru_math::{gemm::real_product, Error, Result};
use mandacaru_models::{
    noncollinear,
    noncollinear_gga::{Fields, Semilocal},
    term::{Energies, EnergySlot},
};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;

type Matrix<R> = DMatrix<Complex<R>>;

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!(
        "{what} is not implemented for the spinor Kohn-Sham of the NAO-AE basis (LDA and PBE are)"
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
    if definition.semilocal.meta() {
        return Err(unsupported("a meta-GGA"));
    }
    if definition.nonlocal_b.is_some() {
        return Err(unsupported("the nonlocal correlation"));
    }
    if definition.screened_exchange.is_some() {
        return Err(unsupported("exact exchange"));
    }
    if !definition.semilocal.noncollinear() {
        return Err(unsupported(&format!("the functional {name}")));
    }
    Ok(())
}

/// The energy and `2m x 2m` Fock matrix of the spinor density `d` with the fixed one-body operator
/// `h` (`2m x 2m`: the core Hamiltonian on both spin blocks and the spin-orbit term).
pub(crate) fn evaluate<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    h: &Matrix<R>,
    d: &Matrix<R>,
    name: &str,
) -> Result<SpinorEvaluation<R>> {
    check(name)?;
    if integrals.atomic_hubbard.is_some() {
        return Err(unsupported("DFT+U"));
    }
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| crate::invalid("the integrals carry no atom-centered engine"))?;
    let (m, l) = (integrals.m(), &integrals.lowdin);
    let n = engine.grid.len();
    let gradient = mandacaru_models::functional(name)?.semilocal.gradient();
    // The AO-frame real symmetric matrix of each Pauli channel and its density at the points.
    let ao: Vec<DMatrix<R>> = (0..4)
        .map(|c| {
            let real = noncollinear::component(d, m, c).map(|v| v.re);
            l * ((&real + real.transpose()) * R::constant(0.5)) * l.transpose()
        })
        .collect();
    let coefficients: Vec<DMatrix<R>> = ao.iter().map(|a| real_product(a, &engine.phi)).collect();
    let rho: Vec<Vec<R>> = coefficients
        .iter()
        .map(|c| {
            (0..n)
                .map(|g| c.column(g).dot(&engine.phi.column(g)))
                .collect()
        })
        .collect();
    let slope: Vec<[Vec<R>; 3]> = if gradient {
        coefficients
            .iter()
            .map(|c| {
                std::array::from_fn(|a| {
                    (0..n)
                        .map(|g| R::constant(2.) * c.column(g).dot(&engine.dphi[a].column(g)))
                        .collect()
                })
            })
            .collect()
    } else {
        vec![]
    };
    let XcFields {
        energy: e_xc,
        density: _,
        potential,
        flux,
    } = xc_point_fields(engine, name, gradient, &rho, &slope)?;
    let (e_hartree, coulomb) = engine.coulomb(&ao[0])?;
    let weighted = |f: &[R]| -> Vec<R> {
        f.iter()
            .zip(&engine.grid.weight)
            .map(|(v, w)| *v * *w)
            .collect()
    };
    let mut channels = Vec::with_capacity(4);
    for c in 0..4 {
        let mut v = engine.matrix_of(&potential[c]);
        if gradient {
            for i in 0..3 {
                let part = real_product(
                    &super::engine::column_scaled(&engine.phi, &weighted(&flux[c][i])),
                    &engine.dphi[i].transpose(),
                );
                v += &part + part.transpose();
            }
        }
        if c == 0 {
            v += &coulomb;
        }
        let g = l.transpose() * v * l;
        let half = R::constant(0.5);
        channels.push(Matrix::<R>::from_fn(m, m, |a, b| {
            Complex::new(half * (g[(a, b)] + g[(b, a)]), R::ZERO)
        }));
    }
    let mut fock = h.clone();
    noncollinear::assemble_into(&mut fock, &channels, m);
    let mut one_body = R::ZERO;
    for a in 0..2 * m {
        for b in 0..2 * m {
            one_body += (d[(a, b)] * h[(b, a)]).re;
        }
    }
    let mut energies = Energies::default();
    energies.add(EnergySlot::OneBody, one_body);
    energies.add(EnergySlot::Hartree, e_hartree);
    energies.add(EnergySlot::Xc, e_xc);
    Ok(SpinorEvaluation {
        fock,
        energy: energies.total(),
        xc: e_xc,
        hartree: e_hartree,
        hubbard_energy: None,
        hubbard_report: None,
        terms: energies,
        xc_current: [R::ZERO; 3],
    })
}

/// The noncollinear exchange-correlation at the points: its energy, the energy per unit weight at
/// each point, the potentials of the four channels (`n`, `m_x`, `m_y`, `m_z`) and, for a gradient
/// functional, their fluxes `dE/d grad`.
pub(crate) struct XcFields<R> {
    pub energy: R,
    pub density: Vec<R>,
    pub potential: Vec<Vec<R>>,
    pub flux: Vec<[Vec<R>; 3]>,
}

/// The fields of [`XcFields`] from the channel densities `rho` and, for a gradient functional,
/// their gradients `slope` at the points of `engine`.
pub(crate) fn xc_point_fields<R: MolecularReal>(
    engine: &super::Engine<R>,
    name: &str,
    gradient: bool,
    rho: &[Vec<R>],
    slope: &[[Vec<R>; 3]],
) -> Result<XcFields<R>> {
    let n = engine.grid.len();
    let point = Semilocal::new(name, false)?;
    let partials = (0..n)
        .into_par_iter()
        .map(|g| {
            if rho[0][g] <= R::WEIGHT_CUTOFF {
                return Ok(None);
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
            R::noncollinear_point(&point, &fields).map(Some)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut e_xc = R::ZERO;
    let mut potential: Vec<Vec<R>> = vec![vec![R::ZERO; n]; 4];
    let mut flux: Vec<[Vec<R>; 3]> = (0..4)
        .map(|_| std::array::from_fn(|_| vec![R::ZERO; if gradient { n } else { 0 }]))
        .collect();
    for (g, partial) in partials.iter().enumerate() {
        let Some(p) = partial else { continue };
        e_xc += p.energy * engine.grid.weight[g];
        potential[0][g] = p.n;
        for a in 0..3 {
            potential[a + 1][g] = p.m[a];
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
        energy: e_xc,
        density,
        potential,
        flux,
    })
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
