//! The Kohn-Sham Fock matrices of an atom-centered all-electron molecule: the evaluation the
//! uniform-grid term system (`dft::evaluate_with`) hands over when the integrals carry an engine.
use crate::{invalid, real::MolecularReal, MolecularIntegrals};
use mandacaru_math::{gemm::real_product, projection::Series};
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
    pub(crate) spheres: Option<crate::sphere_terms::FrozenSpheres<R>>,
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
        let spheres = integrals
            .corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())
            .map(|s| s.freeze_xc(&integrals.context, name, d))
            .transpose()?;
        Ok(Self {
            energy,
            potentials,
            densities: spins,
            spheres,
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
    let l_t = l.transpose();
    let ao = |density: &Matrix<R>| -> DMatrix<R> {
        let real = density.map(|c| c.re);
        real_product(&real_product(l, &real), &l_t)
    };
    let spins: Vec<DMatrix<R>> = d.iter().map(ao).collect();
    let imaginary: Vec<DMatrix<R>> = if definition.requires_tau
        && d.iter()
            .any(|density| density.iter().any(|c| c.im != R::ZERO))
    {
        d.iter()
            .map(|density| {
                let im = density.map(|c| c.im);
                real_product(&real_product(l, &im), &l_t)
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
    let (mut e_hartree, mut e_xc, mut j_plus_v, current) = match frozen {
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
    // PAW-NAO compensation leaves (smooth-compensation cross term `2 W Q` + `Q U Q`) and exact
    // one-center atomic sphere remainders (`MolecularSpheres`), both in the orthonormal frame.
    let mut paw_aug = Matrix::<R>::zeros(m, m);
    let mut paw_constant = R::ZERO;
    if let Some(paw) = integrals.corrections.as_ref().and_then(|c| c.dft.as_ref()) {
        let mut charge_ortho = DMatrix::<f64>::zeros(m, m);
        for density in d {
            for a in 0..m {
                for b in 0..m {
                    charge_ortho[(a, b)] += density[(a, b)].re.widen();
                }
            }
        }
        if restricted {
            charge_ortho *= 2.0;
        }
        let mut aug_f64 = DMatrix::<mandacaru_math::C64>::zeros(m, m);
        for (weight, factor) in paw.pairs.iter() {
            let moment = factor.trace_with(&charge_ortho);
            e_hartree += R::constant(0.5 * weight * moment * moment);
            factor.add_scaled(&mut aug_f64, mandacaru_math::C64::new(weight * moment, 0.0));
        }
        for a in 0..m {
            for b in 0..m {
                paw_aug[(a, b)] = Complex::new(R::constant(aug_f64[(a, b)].re), R::ZERO);
            }
        }
        paw_constant = R::constant(paw.constant);
    }
    let sphere_focks = if let Some(spheres) = integrals
        .corrections
        .as_ref()
        .and_then(|c| c.spheres.as_ref())
    {
        let (sp_h, sp_xc, sp_f) = spheres.evaluate_with(
            &integrals.context,
            name,
            d,
            frozen.and_then(|f| f.spheres.as_ref()),
        )?;
        e_hartree += sp_h;
        e_xc += sp_xc;
        Some(sp_f)
    } else {
        None
    };
    let eri = match exact {
        Some((0., _)) => Some(integrals.smooth_eri()?),
        Some((omega, _)) => Some(short_range_eri(integrals, omega)?),
        None => None,
    };
    let paw_hybrid = match exact {
        Some((omega, fraction)) => paw_screened(integrals, name, omega, fraction)?,
        None => None,
    };
    let paw_polarization = match paw_hybrid.as_deref() {
        Some(screened) if d.len() == 2 => {
            let (up, down) = (d[0].map(|v| v.re), d[1].map(|v| v.re));
            Some(screened.spin.polarization(&integrals.context, &up, &down)?)
        }
        _ => None,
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
        let g = real_product(&real_product(&l_t, &j_plus_v[s]), l);
        let c = current
            .get(s)
            .map(|c| real_product(&real_product(&l_t, c), l));
        let mut fock = Matrix::<R>::from_fn(m, m, |a, b| {
            Complex::new(
                h[(a, b)].re + R::constant(0.5) * (g[(a, b)] + g[(b, a)]) + paw_aug[(a, b)].re,
                c.as_ref().map_or(R::ZERO, |c| c[(a, b)]),
            )
        });
        if let Some(sp_f) = &sphere_focks {
            fock += &sp_f[s];
        }
        if let (Some((_, fraction)), Some(eri)) = (exact, &eri) {
            let fraction = R::constant(fraction);
            let (_, mut k) = crate::scf::jk(eri, m, density);
            if let Some(screened) = paw_hybrid.as_deref() {
                let mut dummy_j = Matrix::<R>::zeros(m, m);
                for (pair_weight, factor) in screened.pairs.iter() {
                    R::add_pair_jk(factor, pair_weight, density, &mut dummy_j, &mut k);
                }
            }
            // `Re tr[D K]` of the (possibly complex, real-time) density and exchange matrix.
            let mut trace = R::ZERO;
            for a in 0..m {
                for b in 0..m {
                    trace += density[(a, b)].re * k[(b, a)].re - density[(a, b)].im * k[(b, a)].im;
                }
            }
            e_exact -= R::constant(0.5) * fraction * trace * weight;
            fock -= k.map(|v| Complex::new(fraction * v.re, fraction * v.im));
            if let Some(screened) = paw_hybrid.as_deref() {
                let frozen = screened
                    .one_body
                    .map(|v| Complex::new(R::constant(v), R::ZERO));
                let mut one_trace = R::ZERO;
                for a in 0..m {
                    for b in 0..m {
                        one_trace += density[(a, b)].re * frozen[(b, a)].re
                            - density[(a, b)].im * frozen[(b, a)].im;
                    }
                }
                e_exact -= fraction * one_trace * weight;
                fock -= frozen.map(|v| Complex::new(fraction * v.re, fraction * v.im));
            }
            if let Some((_, spheres)) = &paw_polarization {
                fock -= spheres[s].map(|v| Complex::new(fraction * v, R::ZERO));
            }
        }
        f.push(fock);
    }
    if let (Some((_, frac)), Some(screened)) = (exact, paw_hybrid.as_deref()) {
        e_exact -= R::constant(frac * screened.constant);
        if let Some((pol_e, _)) = &paw_polarization {
            e_exact -= R::constant(frac) * *pol_e;
        }
    }
    let mut energies = Energies::default();
    energies.add(EnergySlot::OneBody, one_body.value());
    energies.add(EnergySlot::Hartree, e_hartree);
    energies.add(EnergySlot::Xc, e_xc);
    if paw_constant != R::ZERO {
        energies.add(EnergySlot::Constant, paw_constant);
    }
    if exact.is_some() {
        energies.add(EnergySlot::ExactExchange, e_exact);
    }
    Ok((f, energies))
}

/// The cached PAW screened/bare hybrid exchange data (`Screened`) for `PAW-NAO`, or `None` for
/// all-electron `NAO` integrals without a PAW setup.
pub(crate) fn paw_screened<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    name: &str,
    omega: f64,
    fraction: f64,
) -> mandacaru_math::Result<Option<std::sync::Arc<crate::paw::Screened>>> {
    let Some(setup) = integrals.paw_setup.as_ref() else {
        return Ok(None);
    };
    if let Some(c) = integrals
        .corrections
        .as_ref()
        .filter(|c| !c.hybrid_core_supported)
    {
        let reason = c
            .core_refusal
            .as_deref()
            .unwrap_or("missing or open frozen-core states");
        return Err(invalid(format!(
            "{name} takes {fraction} of exact exchange, which requires closed frozen-core \
             orbitals in every PAW dataset ({reason})"
        )));
    }
    let engine = integrals
        .atomic
        .as_ref()
        .ok_or_else(|| invalid("PAW-NAO hybrid exchange requires an atom-centered engine"))?;
    let key = omega.to_bits() ^ fraction.to_bits().rotate_left(17);
    {
        let held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, any)) = held
            .iter()
            .find(|(k, any)| *k == key && any.is::<crate::paw::Screened>())
        {
            if let Ok(screened) = any.clone().downcast::<crate::paw::Screened>() {
                return Ok(Some(screened));
            }
        }
    }
    let screened = std::sync::Arc::new(setup.screened_exchange(integrals, omega, fraction)?);
    let mut held = engine.factors.lock().unwrap_or_else(|e| e.into_inner());
    held.retain(|(k, any)| !(*k == key && any.is::<crate::paw::Screened>()));
    held.push((key, screened.clone()));
    Ok(Some(screened))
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
        .map(|&z| Level::from_options(0, z, &integrals.basis.grid_options))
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
        .map(|&z| Level::from_options(0, z, &integrals.basis.grid_options))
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
