//! The Kohn-Sham Fock matrices of an atom-centered all-electron molecule: the evaluation the
//! uniform-grid term system (`dft::evaluate_with`) hands over when the integrals carry an engine.
use crate::{invalid, real::MolecularReal, MolecularIntegrals};
use mandacaru_math::projection::Series;
use mandacaru_models::term::{Energies, EnergySlot};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R> = DMatrix<Complex<R>>;

/// The exchange-correlation of a reference (the real-time Hartree kernel): its energy, potential
/// matrices and density matrices in the nonorthogonal basis, per spin channel; the term at another
/// density is `E_0 + sum_s tr[V_0,s (D_s - D_0,s)]` with the same matrices.
pub(crate) struct AtomicFrozen<R: MolecularReal> {
    pub(crate) energy: R,
    pub(crate) potentials: Vec<DMatrix<R>>,
    pub(crate) densities: Vec<DMatrix<R>>,
}

impl<R: MolecularReal> AtomicFrozen<R> {
    /// The reference of the orthonormal-frame spin densities `d`.
    pub(crate) fn new(
        integrals: &MolecularIntegrals<R>,
        d: &[Matrix<R>],
        name: &str,
    ) -> mandacaru_math::Result<Self> {
        let engine = integrals
            .atomic
            .as_ref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let l = &integrals.lowdin;
        let spins: Vec<DMatrix<R>> = d
            .iter()
            .map(|density| l * density.map(|c| c.re) * l.transpose())
            .collect();
        let (mut energy, mut potentials) = engine.exchange_correlation(name, &spins)?;
        if let Some((e_nl, v_nl)) = nonlocal_terms(integrals, name, &spins)? {
            energy += e_nl;
            for (v, extra) in potentials.iter_mut().zip(&v_nl) {
                *v += extra;
            }
        }
        Ok(Self {
            energy,
            potentials,
            densities: spins,
        })
    }
}

/// The rVV10 nonlocal correlation of `name` of the AO spin densities, or `None` for a functional
/// without one: the pair sum over the points is quadratic in their number and the kernel is smooth
/// (at least 1.4 bohr wide), so it runs on the coarsest atom-centered rule.
#[allow(clippy::type_complexity)]
fn nonlocal_terms<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    name: &str,
    spins: &[DMatrix<R>],
) -> mandacaru_math::Result<Option<(R, Vec<DMatrix<R>>)>> {
    match mandacaru_models::functional(name)?.nonlocal_b {
        Some(b) => Ok(Some(
            nonlocal_engine(integrals)?.nonlocal_correlation(b, spins)?,
        )),
        None => Ok(None),
    }
}

/// The Fock matrices (orthonormal frame, one per spin channel of `d`) and the energy slots of the
/// spin densities `d` (a single matrix stands for two equal spins) with the one-body matrix `h`.
pub(crate) fn evaluate<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    h: &Matrix<R>,
    d: &[Matrix<R>],
    name: &str,
    frozen: Option<&AtomicFrozen<R>>,
) -> mandacaru_math::Result<(Vec<Matrix<R>>, Energies<R>)> {
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
    evaluate_on_engine(integrals, engine, h, d, name, frozen)
}

/// Like [`evaluate`], evaluating the Coulomb and exchange-correlation potentials on an explicit
/// `engine` (e.g. a coarse level-0 grid sharing the same `Basis` and `lowdin` frame for
/// multi-level Cascadic / FAS V-cycle SCF).
pub(crate) fn evaluate_on_engine<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    engine: &crate::atom_centered::Engine<R>,
    h: &Matrix<R>,
    d: &[Matrix<R>],
    name: &str,
    frozen: Option<&AtomicFrozen<R>>,
) -> mandacaru_math::Result<(Vec<Matrix<R>>, Energies<R>)> {
    let definition = mandacaru_models::functional(name)?;
    let exact = definition.screened_exchange;
    if exact.is_none() && integrals.basis.fit.is_some() {
        return Err(invalid(format!(
            "a density fit (two_body ri-v, ri-lvl) fits the exact exchange, and the functional \
             '{name}' has none"
        )));
    }
    let m = integrals.m();
    let l = &integrals.lowdin;
    let ao = |density: &Matrix<R>| -> DMatrix<R> {
        let real = density.map(|c| c.re);
        l * real * l.transpose()
    };
    let spins: Vec<DMatrix<R>> = d.iter().map(ao).collect();
    let imaginary: Vec<DMatrix<R>> = if definition.requires_tau
        && d.iter()
            .any(|density| density.iter().any(|c| c.im != R::ZERO))
    {
        d.iter()
            .map(|density| {
                let im = density.map(|c| c.im);
                l * im * l.transpose()
            })
            .collect()
    } else {
        vec![]
    };
    let restricted = d.len() == 1;
    let total = if restricted {
        &spins[0] * R::constant(2.)
    } else {
        &spins[0] + &spins[1]
    };
    let (mut e_hartree, e_xc, mut j_plus_v, current) = match frozen {
        // The reference's potential matrices, to first order in the density change.
        Some(frozen) => {
            let (e_h, coulomb) = engine.coulomb(&total)?;
            let mut e = frozen.energy;
            let mut combined = Vec::with_capacity(frozen.potentials.len());
            for (s, v0) in frozen.potentials.iter().enumerate() {
                let weight = if restricted { R::constant(2.) } else { R::ONE };
                let change = &spins[s] - &frozen.densities[s];
                e += weight * (v0.transpose() * change).trace();
                combined.push(&coulomb + v0);
            }
            (e_h, e, combined, vec![])
        }
        None => {
            let (e_h, mut e, mut jv, current) =
                engine.coulomb_and_xc_current(name, &spins, &imaginary)?;
            if let Some((e_nl, v_nl)) = nonlocal_terms(integrals, name, &spins)? {
                e += e_nl;
                for (v, extra) in jv.iter_mut().zip(&v_nl) {
                    *v += extra;
                }
            }
            (e_h, e, jv, current)
        }
    };
    if let Some(solv) = &integrals.solvent {
        let (e_solv, v_solv) = solv.evaluate(&integrals.context, engine, &total)?;
        e_hartree += e_solv;
        for v in &mut j_plus_v {
            *v += &v_solv;
        }
    }
    let eri = match exact {
        Some((0., _)) => Some(integrals.grid_eri()?),
        Some((omega, _)) => Some(short_range_eri(integrals, omega)?),
        None => None,
    };
    let mut f = vec![];
    let mut one_body = Series::<R>::new();
    let mut e_exact = R::ZERO;
    for (s, density) in d.iter().enumerate() {
        let weight = if restricted { R::constant(2.) } else { R::ONE };
        for a in 0..m {
            for b in 0..m {
                one_body.add(weight * density[(a, b)].re * h[(b, a)].re);
            }
        }
        let g = l.transpose() * &j_plus_v[s] * l;
        let c = current.get(s).map(|c| l.transpose() * c * l);
        let mut fock = Matrix::<R>::from_fn(m, m, |a, b| {
            Complex::new(
                h[(a, b)].re + R::constant(0.5) * (g[(a, b)] + g[(b, a)]),
                c.as_ref().map_or(R::ZERO, |c| c[(a, b)]),
            )
        });
        if let (Some((_, fraction)), Some(eri)) = (exact, &eri) {
            let fraction = R::constant(fraction);
            let (_, k) = crate::scf::jk(eri, m, density);
            // `Re tr[D K]` of the (possibly complex, real-time) density and exchange matrix.
            let mut trace = R::ZERO;
            for a in 0..m {
                for b in 0..m {
                    trace += density[(a, b)].re * k[(b, a)].re - density[(a, b)].im * k[(b, a)].im;
                }
            }
            e_exact -= R::constant(0.5) * fraction * trace * weight;
            fock -= k.map(|v| Complex::new(fraction * v.re, fraction * v.im));
        }
        f.push(fock);
    }
    let mut energies = Energies::default();
    energies.add(EnergySlot::OneBody, one_body.value());
    energies.add(EnergySlot::Hartree, e_hartree);
    energies.add(EnergySlot::Xc, e_xc);
    if exact.is_some() {
        energies.add(EnergySlot::ExactExchange, e_exact);
    }
    Ok((f, energies))
}

/// The Cholesky factors of the short-range interaction `erfc(w r) / r` between the orthonormal
/// orbitals, built once per `omega` (the pair matrix of the multipole map with the error-function
/// kernel taken out of the Coulomb one).
pub(crate) fn short_range_eri<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    omega: f64,
) -> mandacaru_math::Result<std::sync::Arc<crate::integrals::Eri<R>>> {
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
    let key = omega.to_bits();
    let mut held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, factors)) = held.iter().find(|(bits, _)| *bits == key) {
        if let Ok(eri) = factors.clone().downcast::<crate::integrals::Eri<R>>() {
            return Ok(eri);
        }
    }
    let eri = if integrals.basis.fit.is_some() {
        drop(held);
        let eri = std::sync::Arc::new(super::ri::fitted_eri(
            &integrals.context,
            engine,
            &integrals.basis,
            &integrals.lowdin,
            omega,
        )?);
        held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
        eri
    } else {
        let _stage = integrals
            .context
            .stage("exact-exchange factors (pair-density Cholesky)");
        let kernel = engine.kernel(omega);
        let values =
            engine.pair_matrix_with(&integrals.context, &integrals.lowdin, Some(&kernel))?;
        let packed = crate::integrals::Eri::Packed {
            m: integrals.m(),
            values,
        };
        std::sync::Arc::new(packed.cholesky(&integrals.context, integrals.cholesky_tolerance())?)
    };
    held.retain(|(bits, _)| *bits != key);
    held.push((key, eri.clone()));
    Ok(eri)
}

/// The engine the nonlocal correlation is summed on: the coarsest rule (level 0) of the same
/// basis, built once and kept with the engine; the engine itself when it is already that rule.
pub(crate) fn nonlocal_engine<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> mandacaru_math::Result<std::sync::Arc<crate::atom_centered::Engine<R>>> {
    use crate::atom_centered::Level;
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
    if integrals.basis.atomic_grid.unwrap_or(0) == 0 {
        return Ok(engine.clone());
    }
    const KEY: u64 = u64::MAX;
    let mut held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, any)) = held.iter().find(|(key, _)| *key == KEY) {
        if let Ok(coarse) = any.clone().downcast::<crate::atom_centered::Engine<R>>() {
            return Ok(coarse);
        }
    }
    let levels = engine
        .numbers
        .iter()
        .map(|&z| Level::preset(0, z))
        .collect::<mandacaru_math::Result<Vec<_>>>()?;
    let coarse = std::sync::Arc::new(
        crate::atom_centered::Engine::<R>::new(
            &integrals.context,
            &integrals.basis,
            &engine.numbers,
            &engine.grid.centers,
            &levels,
        )?
        .with_charges(engine.charges.clone()),
    );
    held.push((KEY, coarse.clone()));
    Ok(coarse)
}

/// Build an uncached coarse (`integration_level = 0`) [`crate::atom_centered::Engine`] sharing
/// `integrals.basis` and geometry, optionally enabling the point-group wedge, for multi-level
/// Cascadic / FAS V-cycle SCF. Dropping the returned `Engine` immediately frees its memory.
pub(crate) fn build_coarse_engine<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    wedge_on: bool,
) -> mandacaru_math::Result<crate::atom_centered::Engine<R>> {
    use crate::atom_centered::{groups::GROUP_TOLERANCE, Engine, Level};
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
    let levels = engine
        .numbers
        .iter()
        .map(|&z| Level::preset(0, z))
        .collect::<mandacaru_math::Result<Vec<_>>>()?;
    let coarse = Engine::<R>::new_oriented(
        &integrals.context,
        &integrals.basis,
        &engine.numbers,
        &engine.grid.centers,
        &levels,
        wedge_on,
    )?
    .with_charges(engine.charges.clone());
    if wedge_on {
        coarse.enable_group(GROUP_TOLERANCE);
    }
    Ok(coarse)
}
