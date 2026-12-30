//! The energy and analytic nuclear gradient of one excited state of a Kohn-Sham molecule of the
//! all-electron numerical-orbital basis (`NAO`, adiabatic LDA or PBE, closed shell singlet or
//! triplet, or unrestricted; Tamm-Dancoff or Casida), from the atom-centered engine.
//!
//! The Lagrangian of Furche and Ahlrichs (J. Chem. Phys. 117, 7433 (2002)) in the spin-orbital
//! form, with `U = X + Y`, `V = X - Y` per spin and `X_s` the AO change of a spin's density by
//! `U` (`C_o U C_v^T + (.)^T`):
//!
//! ```text
//! omega = 1/2 sum (e_a - e_i)(U^2 + V^2) + 1/4 sum_s tr(X_s F1_s[X]),
//! L = E[D] + tr(P0 F[D]) + 1/4 E''[D](X, X) + 1/2 tr(Zsym F[D]) - sum W (C^T S C - 1),
//! ```
//!
//! with `P0` the unrelaxed difference density (`C_v Q_vv C_v^T - C_o Q_oo C_o^T`, `Q = (U U^T +
//! V V^T) / 2`), `F1` the engine's first-order Fock (Hartree and the exchange-correlation kernel
//! of [`crate::atom_centered::kernel`]) and `Z` the Z-vector. The derivative of `L` with respect
//! to the orbital coefficients `G` gives the Z-vector equation (the occupied-virtual block of
//! `C^T G` must be symmetric) and the energy-weighted density `W = C^T G / 2`. At the converged
//! state the derivative is the explicit one at fixed coefficients: the fixed-density gradient of
//! the energy `G(D)`, its first derivative along the relaxed difference density `P = P0 + Zsym /
//! 2` and `1/4` of its second derivative along the transition density `X`, minus `tr(W S')`.
//!
//! The terms of `G` that are polynomial in the density (the one-body and the Hartree energy) are
//! taken exactly from the engine's gradient of one density (the one-body part is linear, the
//! Hartree part quadratic, so its polarization and second derivative are exact differences); the
//! exchange-correlation terms are passes of
//! [`field_gradient`](crate::atom_centered::gradient::field_gradient) with the point fields of
//! the ground state and of its first and second change along the direction
//! ([`crate::atom_centered::kernel::XcKernel`]).
use super::hubbard::AtomicHubbard;
use super::*;
use crate::atom_centered::exchange::{exchange_gradient, exchange_gradient_cross};
use crate::atom_centered::gradient as engine_gradient;
use crate::atom_centered::kernel::{XcFieldSet, XcKernel};
use crate::atom_centered::nonlocal_curve::nonlocal_curve;
use crate::atom_centered::nonlocal_kernel::NonlocalResponse;
use crate::atom_centered::ri_gradient::{
    fitted_coulomb_gradient, fitted_exchange_gradient, screened_coulomb_gradient,
};
use crate::excitations::response::{each_factor_in, Factor};
use std::ops::{AddAssign, SubAssign};

/// The pieces of the state the caller adds to its own record.
pub(super) struct AtomicState<R: MolecularReal> {
    pub gradient: Gradient<R>,
    pub parts: Vec<(&'static str, Vec<R>)>,
    pub relaxed: DMatrix<R>,
    pub transition: [DMatrix<R>; 2],
    pub energy_weighted: DMatrix<R>,
    pub z_residual: R,
    pub z_iterations: usize,
}

fn scale_columns<R: MolecularReal>(a: &DMatrix<R>, d: &[R]) -> DMatrix<R> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)] * d[j])
}

fn add_into<R: MolecularReal>(total: &mut [R], part: &[R], factor: R) {
    for (t, p) in total.iter_mut().zip(part) {
        *t += factor * *p;
    }
}

/// The refusal of an excited-state gradient of the all-electron basis, or the semilocal kind.
pub(crate) fn check_atomic<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
) -> Result<Kind> {
    let unsupported = |what: &str| Err(mandacaru_math::Error::Unsupported(what.into()));
    if reference.method == SpinRep::Spinor {
        return unsupported(
            "excited-state forces of a spinor reference are not implemented on the all-electron NAO basis",
        );
    }
    if integrals.corrections.is_some() {
        return unsupported(
            "excited-state forces of a PAW dataset are not implemented on the all-electron NAO basis",
        );
    }
    let Some(name) = reference.functional.as_deref() else {
        return Ok(Kind::Hf);
    };
    let definition = mandacaru_models::functional(name)?;
    if !matches!(
        definition.semilocal,
        Kind::Lda | Kind::Pbe | Kind::RegPbe | Kind::Pbe0 | Kind::Hse06 | Kind::R2scan
    ) {
        return unsupported(
            "excited-state forces on the all-electron NAO basis are implemented for Hartree-Fock and the functionals xc='lda', 'pbe', 'pbe0', 'hse06' and 'r2scan' (with or without +U or the rVV10 nonlocal correlation); spinor references are not implemented yet",
        );
    }
    Ok(definition.semilocal)
}

/// The exact exchange of the reference as general AO matrices: its range and fraction and the
/// weighted pair factors in the raw atomic basis, `(ab|cd) = sum_P w_P L^P_ab L^P_cd`, the same
/// integrals the response operator reads.
struct ExactExchange<R: MolecularReal> {
    omega: f64,
    fraction: f64,
    factors: Vec<(R, DMatrix<R>)>,
}

impl<R: MolecularReal> ExactExchange<R> {
    fn new(integrals: &MolecularIntegrals<R>, name: Option<&str>) -> Result<Option<Self>> {
        let (omega, fraction, eri) = match name {
            None => (0., 1., R::whole_eri(integrals)?),
            Some(name) => {
                let Some(screening) = integrals.screening(name)? else {
                    return Ok(None);
                };
                let omega = mandacaru_models::functional(name)?
                    .screened_exchange
                    .map_or(0., |(w, _)| w);
                (omega, screening.fraction, screening.eri)
            }
        };
        let m = integrals.m();
        let inverse = integrals
            .lowdin
            .clone()
            .try_inverse()
            .ok_or_else(|| invalid("the orthonormal frame of the reference is singular"))?;
        let mut factors = Vec::new();
        let mut unsupported = false;
        each_factor_in(&eri, m, |weight, factor| match factor {
            Factor::Column(b) => {
                factors.push((R::constant(weight), inverse.transpose() * b * &inverse))
            }
            Factor::Correction(_) => unsupported = true,
        })?;
        if unsupported {
            return Err(invalid(
                "the exact exchange of an all-electron reference has no one-center corrections",
            ));
        }
        Ok(Some(Self {
            omega,
            fraction,
            factors,
        }))
    }

    /// The Coulomb potential of a symmetric raw-AO change `c` from the same factors: the whole
    /// Coulomb kernel's when the factors are Hartree-Fock's.
    fn coulomb(&self, c: &DMatrix<R>) -> DMatrix<R> {
        let m = c.nrows();
        let mut out = DMatrix::zeros(m, m);
        for (w, l) in &self.factors {
            out += l * (*w * l.component_mul(c).sum());
        }
        out
    }

    /// The first-order Fock change `-f K[c_s]` of the spin changes `c` (general raw-AO matrices).
    fn fock(&self, c: [&DMatrix<R>; 2]) -> [DMatrix<R>; 2] {
        let m = c[0].nrows();
        let mut out = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
        let scale = -R::constant(self.fraction);
        for (w, l) in &self.factors {
            for s in 0..2 {
                out[s] += (l * c[s] * l) * (*w * scale);
            }
        }
        out
    }
}

/// The positive and the negative part of a symmetric matrix as orbital sets: columns `x` with
/// `x x^T` the part (the eigenvectors scaled by the square roots of the eigenvalues' magnitudes).
fn signed_sets<R: MolecularReal>(matrix: &DMatrix<R>) -> Result<(DMatrix<R>, DMatrix<R>)> {
    let m = matrix.nrows();
    let (values, vectors) = real_eigen((matrix + matrix.transpose()) * R::constant(0.5))?;
    let largest = values.iter().fold(R::ZERO, |a, v| a.larger(v.mag()));
    let cutoff = raised_tolerance::<R>(1e-14, 16) * largest;
    let pick = |positive: bool| -> DMatrix<R> {
        let chosen: Vec<usize> = (0..m)
            .filter(|&k| values[k].mag() > cutoff && (values[k] > R::ZERO) == positive)
            .collect();
        DMatrix::from_fn(m, chosen.len(), |a, c| {
            vectors[(a, chosen[c])] * values[chosen[c]].mag().sqrt()
        })
    };
    Ok((pick(true), pick(false)))
}

/// The gradient of root `root` of `found` (a closed-shell or an unrestricted reference).
pub(super) fn state_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    found: &crate::excitations::Excitations<R>,
    root: usize,
    spin: Spin,
) -> Result<AtomicState<R>> {
    let engine = integrals
        .atomic
        .as_deref()
        .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
    // `None` is Hartree-Fock: the Hartree and the whole exact exchange, no semilocal kernel.
    let name = reference.functional.as_deref();
    let basis = &integrals.basis;
    let m = integrals.m();
    let atoms = integrals.geometry.numbers().len();
    let half = R::constant(0.5);
    let two = R::constant(2.);
    let quarter = R::constant(0.25);
    let unrestricted = spin == Spin::Unrestricted;
    // The canonical orbitals of each spin (a closed shell has one set for both) and the orbital
    // Hessian the Z-vector solves with: a closed shell's singlet whatever the root's spin (the
    // unrelaxed difference density and the right-hand side are the same in both spins), an
    // unrestricted reference's spin-conserving one.
    type Channels<R> = Vec<(usize, Vec<R>, DMatrix<R>)>;
    let (channels, hessian): (Channels<R>, Box<dyn Hessian<R> + '_>) = if unrestricted {
        let open = Unrestricted::new(integrals, reference, realtime::Kernel::Adiabatic)?;
        let channels = (0..2)
            .map(|s| {
                (
                    found.channels[s].occupied,
                    open.orbital_energies(s).to_vec(),
                    open.orbitals(s).clone(),
                )
            })
            .collect();
        (channels, Box::new(open))
    } else {
        let singlet = Response::new(
            integrals,
            reference,
            Spin::Singlet,
            realtime::Kernel::Adiabatic,
        )?;
        let channel = (
            singlet.occupied(),
            singlet.orbital_energies().to_vec(),
            singlet.orbitals().clone(),
        );
        (vec![channel.clone(), channel], Box::new(singlet))
    };
    let o: [usize; 2] = [channels[0].0, channels[1].0];
    let v: [usize; 2] = [m - o[0], m - o[1]];
    for s in 0..if unrestricted { 2 } else { 1 } {
        if found.channels[s].occupied != o[s] || found.channels[s].virtual_orbitals != v[s] {
            return Err(invalid(
                "the excitation and the gradient see different canonical orbitals",
            ));
        }
    }
    let c_orth: [DMatrix<R>; 2] = [channels[0].2.clone(), channels[1].2.clone()];
    let c_raw: [DMatrix<R>; 2] = [0, 1].map(|s| &integrals.lowdin * &c_orth[s]);
    let co: [DMatrix<R>; 2] = [0, 1].map(|s| c_raw[s].columns(0, o[s]).into_owned());
    let cv: [DMatrix<R>; 2] = [0, 1].map(|s| c_raw[s].columns(o[s], v[s]).into_owned());
    let overlap = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
    let energies: [Vec<R>; 2] = [channels[0].1.clone(), channels[1].1.clone()];
    let fco: [DMatrix<R>; 2] =
        [0, 1].map(|s| scale_columns(&(&overlap * &co[s]), &energies[s][..o[s]]));
    let fcv: [DMatrix<R>; 2] =
        [0, 1].map(|s| scale_columns(&(&overlap * &cv[s]), &energies[s][o[s]..]));
    // Spin-orbital amplitudes of each spin: a closed shell's spin-adapted root is 1/sqrt(2) of
    // each spin, with the triplet's sign on the second.
    let (us, vs): ([DMatrix<R>; 2], [DMatrix<R>; 2]) = if unrestricted {
        (
            [found.plus[root][0].clone(), found.plus[root][1].clone()],
            [found.minus[root][0].clone(), found.minus[root][1].clone()],
        )
    } else {
        let root_half = R::constant(std::f64::consts::FRAC_1_SQRT_2);
        let sign = if spin == Spin::Triplet {
            -R::ONE
        } else {
            R::ONE
        };
        let x = &found.plus[root][0] * root_half;
        let y = &found.minus[root][0] * root_half;
        ([x.clone(), &x * sign], [y.clone(), &y * sign])
    };
    let qvv = [0, 1].map(|s| (us[s].transpose() * &us[s] + vs[s].transpose() * &vs[s]) * half);
    let qoo = [0, 1].map(|s| (&us[s] * us[s].transpose() + &vs[s] * vs[s].transpose()) * half);
    let symmetric = |a: DMatrix<R>| &a + a.transpose();
    let transition = [0, 1].map(|s| symmetric(&co[s] * &us[s] * cv[s].transpose()));
    let p0 =
        [0, 1].map(|s| &cv[s] * &qvv[s] * cv[s].transpose() - &co[s] * &qoo[s] * co[s].transpose());
    let ground: [DMatrix<R>; 2] = [0, 1].map(|s| &co[s] * co[s].transpose());
    // The engine's first- and third-order Fock of AO changes of the two spins.
    let kernel = name.map(|n| engine.xc_kernel(n, &ground)).transpose()?;
    // The transition densities' Hartree and exchange-correlation terms, on the rule the
    // eigenvalue problem used (a meta-GGA's finer one); the ground state, the relaxed density and
    // the Z-vector stay on the SCF's.
    let fine = match name {
        Some(n) => crate::excitations::engine_kernel::transition_engine(integrals, n)?,
        None => None,
    };
    let x_engine: &crate::atom_centered::Engine<R> = fine.as_deref().unwrap_or(engine);
    let fine_kernel = match (&fine, name) {
        (Some(fine), Some(n)) => Some(fine.xc_kernel(n, &ground)?),
        _ => None,
    };
    let x_kernel = fine_kernel.as_ref().or(kernel.as_ref());
    let exchange = ExactExchange::new(integrals, name)?;
    let hubbard = AtomicHubbard::new(integrals)?;
    // The rVV10 nonlocal correlation: the engine of its coarse rule, the response of its pair sum
    // and its curve along the transition density.
    let nonlocal = match name {
        Some(n) => match mandacaru_models::functional(n)?.nonlocal_b {
            Some(b) => Some((
                b,
                crate::atom_centered::kohn_sham::nonlocal_engine(integrals)?,
            )),
            None => None,
        },
        None => None,
    };
    let nonlocal_response = nonlocal
        .as_ref()
        .map(|(b, coarse)| NonlocalResponse::new(coarse.clone(), *b, &ground));
    let nonlocal_x = nonlocal
        .as_ref()
        .map(|(b, coarse)| nonlocal_curve(coarse, *b, &ground, &(&transition[0] + &transition[1])));
    // A density-fitted molecule's exact exchange is the fit's, and so is a Hartree-Fock
    // reference's Coulomb energy (a Kohn-Sham one keeps the grid's).
    let fitted = integrals.fitted();
    let fitted_coulomb = fitted && name.is_none();
    let fock_on = |engine: &crate::atom_centered::Engine<R>,
                   kernel: Option<&XcKernel<R>>,
                   c: [&DMatrix<R>; 2]|
     -> Result<[DMatrix<R>; 2]> {
        let hartree = match &exchange {
            Some(exchange) if fitted_coulomb => exchange.coulomb(&(c[0] + c[1])),
            _ => engine.hartree_matrix(&(c[0] + c[1]))?,
        };
        let mut out = [hartree.clone(), hartree];
        if let Some(kernel) = kernel {
            let [a, b] = kernel.apply(engine, c)?;
            out[0] += a;
            out[1] += b;
        }
        if let Some(exchange) = &exchange {
            let [a, b] = exchange.fock(c);
            out[0] += a;
            out[1] += b;
        }
        if let Some(hubbard) = &hubbard {
            let [a, b] = hubbard.fock(c, false)?;
            out[0] += a;
            out[1] += b;
        }
        if let Some(response) = &nonlocal_response {
            let both = response.apply(&(c[0] + c[1]));
            out[0] += &both;
            out[1] += both;
        }
        Ok(out)
    };
    // The reaction field of a solvated reference: the excitation kernel holds it frozen, the
    // orbitals respond through it and it has its own derivative along the relaxed density.
    let reaction = integrals.reaction_about(&ground[0] + &ground[1]);
    let fock1 = |c: [&DMatrix<R>; 2]| -> Result<[DMatrix<R>; 2]> {
        let mut out = fock_on(engine, kernel.as_ref(), c)?;
        if let Some(reaction) = &reaction {
            let v = reaction.response(&integrals.context, engine, &(c[0] + c[1]))?;
            out[0] += &v;
            out[1] += v;
        }
        Ok(out)
    };
    // The third-order Fock along the transition density.
    let fock2 = |c: [&DMatrix<R>; 2]| -> Result<[DMatrix<R>; 2]> {
        let mut out = match x_kernel {
            Some(kernel) => x_engine.matrices_of_fields(&kernel.second_fields(x_engine, c)?),
            None => [DMatrix::zeros(m, m), DMatrix::zeros(m, m)],
        };
        if let (Some((_, coarse)), Some(curve)) = (&nonlocal, &nonlocal_x) {
            let [a, b] = coarse.matrices_of_fields(&curve.second);
            out[0] += a;
            out[1] += b;
        }
        Ok(out)
    };
    // omega rebuilt from the amplitudes against the root.
    let f1_x = fock_on(x_engine, x_kernel, [&transition[0], &transition[1]])?;
    // The antisymmetric (imaginary) transition density of each spin, `C_o V C_v^T - (.)^T`: the
    // exact exchange's `A - B` acts on it (the semilocal and the Hartree kernels do not).
    let antisymmetric: [DMatrix<R>; 2] = [0, 1].map(|s| {
        let a = &co[s] * &vs[s] * cv[s].transpose();
        &a - a.transpose()
    });
    let mut f1_v: [DMatrix<R>; 2] = match &exchange {
        Some(exchange) => exchange.fock([&antisymmetric[0], &antisymmetric[1]]),
        None => [DMatrix::zeros(m, m), DMatrix::zeros(m, m)],
    };
    if let Some(hubbard) = &hubbard {
        let [a, b] = hubbard.fock([&antisymmetric[0], &antisymmetric[1]], true)?;
        f1_v[0] += a;
        f1_v[1] += b;
    }
    let mut omega_check = R::ZERO;
    for s in 0..2 {
        for i in 0..o[s] {
            for a in 0..v[s] {
                omega_check += half
                    * (energies[s][o[s] + a] - energies[s][i])
                    * (us[s][(i, a)].powi(2) + vs[s][(i, a)].powi(2));
            }
        }
        omega_check += quarter * (transition[s].component_mul(&f1_x[s])).sum();
        omega_check += quarter * (antisymmetric[s].component_mul(&f1_v[s])).sum();
    }
    let omega = found.energies[root];
    // The identities the Lagrangian rests on: its `omega` is the root.
    let tolerance = raised_tolerance::<R>(1e-6, 1 << 12);
    if (omega_check - omega).mag() > tolerance * (R::ONE + omega.mag()) {
        return Err(invalid(format!(
            "the excitation energy rebuilt from the amplitudes ({omega_check:.8e}) is not the root's ({omega:.8e} Ha)"
        )));
    }
    let f1_p = fock1([&p0[0], &p0[1]])?;
    let f2_x = fock2([&transition[0], &transition[1]])?;
    // The derivative of the Lagrangian with respect to the coefficients, without the Z part.
    let g0_o: [DMatrix<R>; 2] = [0, 1].map(|s| {
        &fco[s] * two - &fco[s] * &qoo[s] * two
            + &f1_p[s] * &co[s] * two
            + &f1_x[s] * &cv[s] * us[s].transpose()
            + &f1_v[s] * &cv[s] * vs[s].transpose()
            + &f2_x[s] * &co[s] * half
    });
    let g0_v: [DMatrix<R>; 2] = [0, 1]
        .map(|s| &fcv[s] * &qvv[s] * two + &f1_x[s] * &co[s] * &us[s] - &f1_v[s] * &co[s] * &vs[s]);
    // The Z-vector: the occupied-virtual block of `C^T G` is symmetric, in each spin.
    let right_hand =
        |s: usize| (cv[s].transpose() * &g0_o[s]).transpose() - co[s].transpose() * &g0_v[s];
    let mut rhs: Vec<R> = vec![];
    for s in 0..if unrestricted { 2 } else { 1 } {
        let r = right_hand(s);
        rhs.extend(
            (0..o[s])
                .flat_map(|i| (0..v[s]).map(move |a| (i, a)))
                .map(|(i, a)| -r[(i, a)]),
        );
    }
    let (z, z_residual, z_iterations) = match &reaction {
        None => z_vector(&*hessian, &rhs, z_tolerance::<R>(), 500)?,
        Some(reaction) => {
            // The orbital Hessian gains the reaction field of the change of the density.
            let spins = if unrestricted { 2 } else { 1 };
            let extra = |z: &DVector<R>| -> Result<DVector<R>> {
                let mut total = DMatrix::<R>::zeros(m, m);
                let mut first = 0;
                for s in 0..spins {
                    let block = DMatrix::from_row_slice(
                        o[s],
                        v[s],
                        &z.as_slice()[first..first + o[s] * v[s]],
                    );
                    total += symmetric(&co[s] * block * cv[s].transpose());
                    first += o[s] * v[s];
                }
                if !unrestricted {
                    total *= two;
                }
                let field = reaction.response(&integrals.context, engine, &total)?;
                let mut out = Vec::with_capacity(z.len());
                for s in 0..spins {
                    let block = co[s].transpose() * &field * &cv[s];
                    out.extend(
                        (0..o[s])
                            .flat_map(|i| (0..v[s]).map(move |a| (i, a)))
                            .map(|at| block[at]),
                    );
                }
                Ok(DVector::from_vec(out))
            };
            let reacting = crate::excitations::gradient::Reacting {
                hessian: &*hessian,
                extra: &extra,
            };
            // The field's derivative comes from continuum solves of their own residual.
            let tolerance = z_tolerance::<R>().larger(R::constant(1e-7));
            z_vector(&reacting, &rhs, tolerance, 500)?
        }
    };
    drop(hessian);
    let zs: [DMatrix<R>; 2] = if unrestricted {
        let split = o[0] * v[0];
        [
            DMatrix::from_row_slice(o[0], v[0], &z[..split]),
            DMatrix::from_row_slice(o[1], v[1], &z[split..]),
        ]
    } else {
        let alpha = DMatrix::from_row_slice(o[0], v[0], &z);
        [alpha.clone(), alpha]
    };
    let z_sym = [0, 1].map(|s| symmetric(&co[s] * &zs[s] * cv[s].transpose()));
    let f1_z = fock1([&z_sym[0], &z_sym[1]])?;
    let mut w_ao: [DMatrix<R>; 2] = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
    let mut w_mo: [DMatrix<R>; 2] = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
    let mut asymmetry = R::ZERO;
    for s in 0..2 {
        let g_o = &g0_o[s] + &fcv[s] * zs[s].transpose() + &f1_z[s] * &co[s];
        let g_v = &g0_v[s] + &fco[s] * &zs[s];
        let mut g = DMatrix::<R>::zeros(m, m);
        g.columns_mut(0, o[s]).copy_from(&g_o);
        g.columns_mut(o[s], v[s]).copy_from(&g_v);
        let w = c_raw[s].transpose() * g * half;
        for i in 0..o[s] {
            for a in o[s]..m {
                asymmetry = asymmetry.larger((w[(i, a)] - w[(a, i)]).mag());
            }
        }
        let w = (&w + w.transpose()) * half;
        w_ao[s] = &c_raw[s] * &w * c_raw[s].transpose();
        w_mo[s] = w;
    }
    // The Z-vector makes the occupied-virtual block of `W` symmetric (the stationarity of `L`).
    if asymmetry > raised_tolerance::<R>(1e-6, 1 << 12) * (R::ONE + omega.mag()) {
        return Err(invalid(format!(
            "the Lagrangian of the excited state is not stationary in the orbitals (asymmetry {asymmetry:.2e})"
        )));
    }
    let p_r = [0, 1].map(|s| &p0[s] + &z_sym[s] * half);
    // The explicit derivative.
    let mut hf = vec![R::ZERO; 3 * atoms];
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid = vec![R::ZERO; 3 * atoms];
    let one = R::ONE;
    // `E[D]` at fixed density (the ground state's own, without its overlap term).
    let (h0, mut p0g, mut g0g) = if fitted_coulomb {
        engine_gradient::one_body_gradient(engine, basis, &ground, &[])?
    } else {
        engine_gradient::gradient(engine, basis, name, &ground, &[])?
    };
    if fitted_coulomb {
        let form = [(R::ONE, &ground[0] + &ground[1])];
        let (p, g) = fitted_coulomb_gradient(&integrals.context, engine, basis, &form)?;
        add_into(&mut p0g, &p, one);
        add_into(&mut g0g, &g, one);
    }
    add_into(&mut hf, &h0, one);
    add_into(&mut pulay, &p0g, one);
    add_into(&mut grid, &g0g, one);
    // The solvent: the derivative of the solvation energy at the ground density and that of the
    // derivative along the relaxed difference density.
    if let Some(reaction) = &reaction {
        add_into(
            &mut hf,
            &reaction.explicit(integrals, engine, reaction.density())?,
            one,
        );
        let p_total = &p_r[0] + &p_r[1];
        add_into(
            &mut hf,
            &reaction.explicit_along(integrals, engine, &p_total)?,
            one,
        );
    }
    // The one-body part along the relaxed difference density, with the overlap term of `W`.
    // The `+U` terms depend on the geometry through the overlap alone: their derivative joins the
    // energy-weighted density as for the ground state.
    let mut w_total = w_ao.clone();
    if let Some(hubbard) = &hubbard {
        let z = hubbard.overlap_response(
            [&ground[0], &ground[1]],
            [&p_r[0], &p_r[1]],
            [&transition[0], &transition[1]],
            [&antisymmetric[0], &antisymmetric[1]],
        )?;
        for (w, z) in w_total.iter_mut().zip(z) {
            *w -= z;
        }
    }
    let (h1, p1, g1) = engine_gradient::one_body_gradient(engine, basis, &p_r, &w_total)?;
    add_into(&mut hf, &h1, one);
    add_into(&mut pulay, &p1, one);
    add_into(&mut grid, &g1, one);
    // The Hartree energy is quadratic: its derivative along `P` is the polarization of the
    // gradient of the total density, its second along `X` is twice the form at `X`.
    let hartree = |t: &DMatrix<R>| -> Result<(Vec<R>, Vec<R>)> {
        if fitted_coulomb {
            let form = [(R::ONE, t.clone())];
            fitted_coulomb_gradient(&integrals.context, engine, basis, &form)
        } else {
            engine_gradient::hartree_gradient(engine, basis, &(t * half))
        }
    };
    let d_total = &ground[0] + &ground[1];
    let p_total = &p_r[0] + &p_r[1];
    let x_total = &transition[0] + &transition[1];
    let (plus_p, plus_g) = hartree(&(&d_total + &p_total))?;
    let (minus_p, minus_g) = hartree(&(&d_total - &p_total))?;
    add_into(&mut pulay, &plus_p, half);
    add_into(&mut pulay, &minus_p, -half);
    add_into(&mut grid, &plus_g, half);
    add_into(&mut grid, &minus_g, -half);
    let (x_p, x_g) = match &fine {
        Some(fine) => engine_gradient::hartree_gradient(fine, basis, &(&x_total * half))?,
        None => hartree(&x_total)?,
    };
    add_into(&mut pulay, &x_p, half);
    add_into(&mut grid, &x_g, half);
    // The exchange-correlation terms: the fields of the ground state against the density of the
    // direction, and the changed fields against the density of the ground state.
    let mut field_pass = |engine: &crate::atom_centered::Engine<R>,
                          fields: &XcFieldSet<R>,
                          densities: [&DMatrix<R>; 2],
                          weight_energy: Option<&[R]>,
                          factor: R|
     -> Result<()> {
        field_gradient_pass(
            engine,
            basis,
            fields,
            densities,
            weight_energy,
            factor,
            (&mut pulay, &mut grid),
        )
    };
    if let Some(kernel) = &kernel {
        let ground_fields = kernel.ground_fields(engine)?;
        let along_p = kernel.first_fields(engine, [&p_r[0], &p_r[1]])?;
        field_pass(
            engine,
            &ground_fields,
            [&p_r[0], &p_r[1]],
            Some(&along_p.energy),
            one,
        )?;
        field_pass(engine, &along_p, [&ground[0], &ground[1]], None, one)?;
    }
    if let Some(kernel) = x_kernel {
        let along_x = kernel.first_fields(x_engine, [&transition[0], &transition[1]])?;
        let second_x = kernel.second_fields(x_engine, [&transition[0], &transition[1]])?;
        field_pass(
            x_engine,
            &along_x,
            [&transition[0], &transition[1]],
            None,
            half,
        )?;
        field_pass(
            x_engine,
            &second_x,
            [&ground[0], &ground[1]],
            Some(&second_x.energy),
            quarter,
        )?;
    }
    // The nonlocal correlation: its gradient at the ground density, its first derivative along
    // the relaxed difference density and `1/4` of its second along the transition density, with
    // the pair-distance force (the points move with their atoms) of the same curves.
    if let (Some((b, coarse)), Some(x_curve)) = (&nonlocal, &nonlocal_x) {
        let coarse = &**coarse;
        let p_curve = nonlocal_curve(coarse, *b, &ground, &(&p_r[0] + &p_r[1]));
        field_pass(
            coarse,
            &p_curve.ground,
            [&p_r[0], &p_r[1]],
            Some(&p_curve.first.energy),
            one,
        )?;
        field_pass(coarse, &p_curve.first, [&ground[0], &ground[1]], None, one)?;
        field_pass(
            coarse,
            &x_curve.first,
            [&transition[0], &transition[1]],
            None,
            half,
        )?;
        field_pass(
            coarse,
            &x_curve.second,
            [&ground[0], &ground[1]],
            Some(&x_curve.second.energy),
            quarter,
        )?;
        add_into(&mut grid, &p_curve.force_first, one);
        add_into(&mut grid, &x_curve.force_second, quarter);
        let (p, g) = engine_gradient::nonlocal_gradient(coarse, basis, *b, &ground)?;
        add_into(&mut pulay, &p, one);
        add_into(&mut grid, &g, one);
    }
    // The exact exchange is quadratic in the density, `E_x[D] = Q(D, D)`: its explicit derivative
    // is the ground state's, `2 Q(D, P)` along the relaxed difference density and `1/2 E_x[X]` for
    // the quarter of its second derivative along the transition density. A change is not a
    // density, so it is cut into its positive and negative parts (orbital sets): the cross terms
    // with the occupied orbitals and between the two parts are gradients of joint sets.
    if let Some(exchange) = &exchange {
        let (fraction, omega) = (exchange.fraction, exchange.omega);
        let spin_weight = R::ONE;
        let occupied = [co[0].clone(), co[1].clone()];
        // The exchange energy's derivative and that of its cross term between two sets joined
        // as columns: the fit's when the exchange is fitted (a quadratic form of the density,
        // so the cross term is the joint set's less the two alone).
        let derivative = ExchangeDerivative {
            integrals,
            engine,
            fraction,
            omega,
        };
        let whole = |sets: &[DMatrix<R>], weight: R| derivative.whole(sets, weight);
        let cross = |sets: &[DMatrix<R>], split: &[usize]| derivative.cross(sets, split);
        let (p, g) = whole(&occupied, spin_weight)?;
        add_into(&mut pulay, &p, one);
        add_into(&mut grid, &g, one);
        let relaxed: Vec<(DMatrix<R>, DMatrix<R>)> =
            p_r.iter().map(signed_sets).collect::<Result<Vec<_>>>()?;
        for (sign, part) in [(one, 0), (-one, 1)] {
            let sets: Vec<DMatrix<R>> = (0..2)
                .map(|s| {
                    let b = if part == 0 {
                        &relaxed[s].0
                    } else {
                        &relaxed[s].1
                    };
                    let mut joint = DMatrix::zeros(m, o[s] + b.ncols());
                    joint.columns_mut(0, o[s]).copy_from(&co[s]);
                    joint.columns_mut(o[s], b.ncols()).copy_from(b);
                    joint
                })
                .collect();
            let (p, g) = cross(&sets, &[o[0], o[1]])?;
            add_into(&mut pulay, &p, sign);
            add_into(&mut grid, &g, sign);
        }
        let changes: Vec<(DMatrix<R>, DMatrix<R>)> = transition
            .iter()
            .map(signed_sets)
            .collect::<Result<Vec<_>>>()?;
        let positive: Vec<DMatrix<R>> = changes.iter().map(|c| c.0.clone()).collect();
        let negative: Vec<DMatrix<R>> = changes.iter().map(|c| c.1.clone()).collect();
        for (sets, sign) in [(&positive, half), (&negative, half)] {
            let (p, g) = whole(sets, spin_weight)?;
            add_into(&mut pulay, &p, sign);
            add_into(&mut grid, &g, sign);
        }
        let joint: Vec<DMatrix<R>> = (0..2)
            .map(|s| {
                let (a, b) = (&positive[s], &negative[s]);
                let mut joint = DMatrix::zeros(m, a.ncols() + b.ncols());
                joint.columns_mut(0, a.ncols()).copy_from(a);
                joint.columns_mut(a.ncols(), b.ncols()).copy_from(b);
                joint
            })
            .collect();
        let split = [positive[0].ncols(), positive[1].ncols()];
        let (p, g) = cross(&joint, &split)?;
        add_into(&mut pulay, &p, -half);
        add_into(&mut grid, &g, -half);
        // The exchange's `A - B` on the antisymmetric transition density `a = sum_k s_k (p_k q_k^T
        // - q_k p_k^T)` (the singular value decomposition of the amplitudes `V`, `p = C_o x`, `q =
        // C_v y`): `1/2 Q(a, a)` with `Q(a, a) = -f/2 sum a_ac a_bd (ab|cd)` is a sum of Coulomb
        // energies between pair densities, `-f sum_kl s_k s_l [(p_k p_l | q_k q_l) - (p_k q_l |
        // q_k p_l)]`, each the polarization of the Hartree energy.
        // The interaction is the exchange's own: the short-range `erfc(w r) / r` of a screened one.
        let screened = |t: &DMatrix<R>| -> Result<(Vec<R>, Vec<R>)> {
            if fitted {
                let form = [(R::ONE, t.clone())];
                screened_coulomb_gradient(&integrals.context, engine, basis, &form, omega)
            } else {
                engine_gradient::screened_hartree_gradient(engine, basis, &(t * half), omega)
            }
        };
        let coulomb = |first: &DMatrix<R>, second: &DMatrix<R>| -> Result<(Vec<R>, Vec<R>)> {
            let sum = screened(&(first + second))?;
            let (a, b) = (screened(first)?, screened(second)?);
            Ok((
                (0..3 * atoms).map(|k| sum.0[k] - a.0[k] - b.0[k]).collect(),
                (0..3 * atoms).map(|k| sum.1[k] - a.1[k] - b.1[k]).collect(),
            ))
        };
        let pair = |x: &DMatrix<R>, y: &DMatrix<R>| {
            let product = x * y.transpose();
            (&product + product.transpose()) * half
        };
        for s in 0..2 {
            if o[s] == 0 || v[s] == 0 || vs[s].amax() == R::ZERO {
                continue;
            }
            let svd = vs[s].clone().svd(true, true);
            let (Some(left), Some(right)) = (svd.u, svd.v_t) else {
                return Err(invalid(
                    "the singular value decomposition of the amplitudes failed",
                ));
            };
            let rank = svd.singular_values.len();
            let p: Vec<DMatrix<R>> = (0..rank)
                .map(|k| &co[s] * left.columns(k, 1).into_owned())
                .collect();
            let q: Vec<DMatrix<R>> = (0..rank)
                .map(|k| &cv[s] * right.rows(k, 1).transpose())
                .collect();
            for k in 0..rank {
                for l in k..rank {
                    let weight = svd.singular_values[k]
                        * svd.singular_values[l]
                        * if k == l { R::ONE } else { two };
                    let direct = coulomb(&pair(&p[k], &p[l]), &pair(&q[k], &q[l]))?;
                    let swapped = coulomb(&pair(&p[k], &q[l]), &pair(&q[k], &p[l]))?;
                    let scale = -R::constant(fraction) * half * weight;
                    for i in 0..3 * atoms {
                        pulay[i] += scale * (direct.0[i] - swapped.0[i]);
                        grid[i] += scale * (direct.1[i] - swapped.1[i]);
                    }
                }
            }
        }
    }
    let nuclear_gradient = {
        let mut out = vec![R::ZERO; 3 * atoms];
        integrals.add_nuclear_repulsion_gradient(&mut out);
        out
    };
    add_into(&mut hf, &nuclear_gradient, one);
    let total: Vec<R> = (0..3 * atoms).map(|k| hf[k] + pulay[k] + grid[k]).collect();
    if total.iter().any(|t| !t.is_finite_value()) {
        return Err(invalid("nonfinite excited-state gradient"));
    }
    let mut gradient = integrals.gradient(reference)?;
    let ground_total = gradient.total.as_slice().to_vec();
    gradient.total.as_mut_slice().copy_from_slice(&total);
    gradient.terms.clear();
    let parts: Vec<(&'static str, Vec<R>)> = vec![
        ("ground", ground_total.clone()),
        (
            "excitation",
            (0..3 * atoms).map(|k| total[k] - ground_total[k]).collect(),
        ),
    ];
    // The relaxed difference and transition densities and `W` in the orthonormal frame.
    let framed = |s: usize, a: &DMatrix<R>| &c_orth[s] * a * c_orth[s].transpose();
    let mut relaxed = DMatrix::<R>::zeros(m, m);
    let mut energy_weighted = DMatrix::<R>::zeros(m, m);
    let mut transition_orth: [DMatrix<R>; 2] = [DMatrix::zeros(m, m), DMatrix::zeros(m, m)];
    for s in 0..2 {
        let (os, vn) = (o[s], v[s]);
        let mut relaxed_mo = DMatrix::<R>::zeros(m, m);
        relaxed_mo.view_mut((os, os), (vn, vn)).add_assign(&qvv[s]);
        relaxed_mo.view_mut((0, 0), (os, os)).sub_assign(&qoo[s]);
        relaxed_mo
            .view_mut((0, os), (os, vn))
            .add_assign(&(&zs[s] * half));
        relaxed_mo
            .view_mut((os, 0), (vn, os))
            .add_assign(&(zs[s].transpose() * half));
        relaxed += framed(s, &relaxed_mo);
        energy_weighted += framed(s, &w_mo[s]);
        let mut t = DMatrix::<R>::zeros(m, m);
        t.view_mut((0, os), (os, vn)).copy_from(&(&us[s] * half));
        t.view_mut((os, 0), (vn, os))
            .copy_from(&(us[s].transpose() * half));
        transition_orth[s] = framed(s, &t);
    }
    Ok(AtomicState {
        gradient,
        parts,
        relaxed,
        transition: transition_orth,
        energy_weighted,
        z_residual,
        z_iterations,
    })
}

/// The XC fields `fields` against the density changes `densities` of the two spins (and the energy
/// density `weight_energy` against the partition weights), added to `pulay` and `grid` times
/// `factor`.
fn field_gradient_pass<R: MolecularReal>(
    engine: &crate::atom_centered::Engine<R>,
    basis: &mandacaru_basis::Basis,
    fields: &XcFieldSet<R>,
    densities: [&DMatrix<R>; 2],
    weight_energy: Option<&[R]>,
    factor: R,
    (pulay, grid): (&mut [R], &mut [R]),
) -> Result<()> {
    let zeros = DMatrix::<R>::zeros(densities[0].nrows(), densities[0].ncols());
    let place = |s: usize, d: &DMatrix<R>| -> [DMatrix<R>; 2] {
        if s == 0 {
            [d.clone(), zeros.clone()]
        } else {
            [zeros.clone(), d.clone()]
        }
    };
    let none = vec![R::ZERO; engine.grid.len()];
    for s in 0..2 {
        let spins = place(s, densities[s]);
        let eps = match (s, weight_energy) {
            (0, Some(e)) => e,
            _ => none.as_slice(),
        };
        let (pu, gr) = engine_gradient::field_gradient(
            engine,
            basis,
            &spins,
            &fields.scalar[s],
            &fields.vector[s],
            &fields.kinetic[s],
            eps,
        )?;
        add_into(pulay, &pu, factor);
        add_into(grid, &gr, factor);
    }
    Ok(())
}

/// The explicit derivative of the exact-exchange energy of orbital sets (of the fit when the
/// exchange is fitted).
struct ExchangeDerivative<'a, R: MolecularReal> {
    integrals: &'a MolecularIntegrals<R>,
    engine: &'a crate::atom_centered::Engine<R>,
    fraction: f64,
    omega: f64,
}

impl<R: MolecularReal> ExchangeDerivative<'_, R> {
    /// The derivative of the exchange energy of `sets` (per spin), `weight` each: the fit's when
    /// the exchange is fitted (a quadratic form of the density, so the cross term is the joint
    /// set's less the two alone).
    fn whole(&self, sets: &[DMatrix<R>], weight: R) -> Result<(Vec<R>, Vec<R>)> {
        let integrals = self.integrals;
        let (engine, basis) = (self.engine, &integrals.basis);
        if !integrals.fitted() {
            return exchange_gradient(engine, basis, sets, weight, self.fraction, self.omega);
        }
        let atoms = integrals.geometry.numbers().len();
        let filled: Vec<DMatrix<R>> = sets.iter().filter(|x| x.ncols() > 0).cloned().collect();
        if filled.is_empty() {
            return Ok((vec![R::ZERO; 3 * atoms], vec![R::ZERO; 3 * atoms]));
        }
        let ctx = &integrals.context;
        fitted_exchange_gradient(
            ctx,
            engine,
            basis,
            &filled,
            weight,
            self.fraction,
            self.omega,
        )
    }

    /// The derivative of the cross term `2 Q(D_A, D_B)` between the first `split[s]` columns of
    /// each set and the rest of them.
    fn cross(&self, sets: &[DMatrix<R>], split: &[usize]) -> Result<(Vec<R>, Vec<R>)> {
        let (engine, basis) = (self.engine, &self.integrals.basis);
        if !self.integrals.fitted() {
            return exchange_gradient_cross(engine, basis, sets, split, self.fraction, self.omega);
        }
        let first: Vec<DMatrix<R>> = sets
            .iter()
            .zip(split)
            .map(|(x, &s)| x.columns(0, s).into_owned())
            .collect();
        let second: Vec<DMatrix<R>> = sets
            .iter()
            .zip(split)
            .map(|(x, &s)| x.columns(s, x.ncols() - s).into_owned())
            .collect();
        let (mut p, mut g) = self.whole(sets, R::ONE)?;
        for part in [&first, &second] {
            let (a, b) = self.whole(part, R::ONE)?;
            add_into(&mut p, &a, -R::ONE);
            add_into(&mut g, &b, -R::ONE);
        }
        Ok((p, g))
    }
}

/// The Kohn-Sham operator of an all-electron molecule at one ground density: its first-order
/// response and the explicit derivative of `E_KS[D] + tr[X F_KS[D]]` (with no one-body part for
/// `X` and no `+U`). The embedded force of a variational state differentiates the whole system's
/// and the active subsystem's.
pub(crate) struct KsResponse<'a, R: MolecularReal> {
    integrals: &'a MolecularIntegrals<R>,
    name: String,
    ground: [DMatrix<R>; 2],
    kernel: Option<XcKernel<R>>,
    exchange: Option<ExactExchange<R>>,
    hubbard: Option<AtomicHubbard<'a, R>>,
    nonlocal: Option<(f64, std::sync::Arc<crate::atom_centered::Engine<R>>)>,
    nonlocal_response: Option<NonlocalResponse<R>>,
}

type Triple<R> = (Vec<R>, Vec<R>, Vec<R>);

impl<'a, R: MolecularReal> KsResponse<'a, R> {
    /// At the spin densities `ground` (atomic basis) of functional `name`.
    pub(crate) fn new(
        integrals: &'a MolecularIntegrals<R>,
        name: &str,
        ground: [DMatrix<R>; 2],
    ) -> Result<Self> {
        let engine = integrals
            .atomic
            .as_deref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let kernel = Some(engine.xc_kernel(name, &ground)?);
        let exchange = ExactExchange::new(integrals, Some(name))?;
        let hubbard = AtomicHubbard::new(integrals)?;
        let nonlocal = match mandacaru_models::functional(name)?.nonlocal_b {
            Some(b) => Some((
                b,
                crate::atom_centered::kohn_sham::nonlocal_engine(integrals)?,
            )),
            None => None,
        };
        let nonlocal_response = nonlocal
            .as_ref()
            .map(|(b, coarse)| NonlocalResponse::new(coarse.clone(), *b, &ground));
        Ok(Self {
            integrals,
            name: name.to_string(),
            ground,
            kernel,
            exchange,
            hubbard,
            nonlocal,
            nonlocal_response,
        })
    }

    /// This response without the exact exchange (a spinor state adds its own, over all four
    /// spin blocks).
    pub(crate) fn without_exchange(mut self) -> Self {
        self.exchange = None;
        self
    }

    /// The change of the two spins' Fock matrices along the changes `c` of their densities (atomic
    /// basis, symmetric).
    pub(crate) fn fock(&self, c: [&DMatrix<R>; 2]) -> Result<[DMatrix<R>; 2]> {
        let engine = self
            .integrals
            .atomic
            .as_deref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let hartree = engine.hartree_matrix(&(c[0] + c[1]))?;
        let mut out = [hartree.clone(), hartree];
        if let Some(kernel) = &self.kernel {
            let [a, b] = kernel.apply(engine, c)?;
            out[0] += a;
            out[1] += b;
        }
        if let Some(exchange) = &self.exchange {
            let [a, b] = exchange.fock(c);
            out[0] += a;
            out[1] += b;
        }
        if let Some(hubbard) = &self.hubbard {
            let [a, b] = hubbard.fock(c, false)?;
            out[0] += a;
            out[1] += b;
        }
        if let Some(response) = &self.nonlocal_response {
            let both = response.apply(&(c[0] + c[1]));
            out[0] += &both;
            out[1] += both;
        }
        Ok(out)
    }

    /// The `+U` overlap matrices `Z` (`tr[Z dS]`) of `E_U[D] + tr[X V_U[D]]`, per spin; `None`
    /// without a `+U` request.
    pub(crate) fn hubbard_overlap(&self, x: [&DMatrix<R>; 2]) -> Result<Option<[DMatrix<R>; 2]>> {
        let Some(hubbard) = &self.hubbard else {
            return Ok(None);
        };
        let zero = DMatrix::zeros(x[0].nrows(), x[0].ncols());
        Ok(Some(hubbard.overlap_response(
            [&self.ground[0], &self.ground[1]],
            x,
            [&zero, &zero],
            [&zero, &zero],
        )?))
    }

    /// The Hellmann-Feynman, Pulay and grid parts (three per atom) of the explicit derivative of
    /// `E_KS[D] + tr[X (F_KS[D] - h)]` at fixed atomic-orbital coefficients: `occupied` are the
    /// ground density's orbitals per spin (`D = C C^T`), `x` the changes per spin.
    pub(crate) fn explicit(
        &self,
        occupied: [&DMatrix<R>; 2],
        x: [&DMatrix<R>; 2],
    ) -> Result<Triple<R>> {
        let integrals = self.integrals;
        let engine = integrals
            .atomic
            .as_deref()
            .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
        let basis = &integrals.basis;
        let m = integrals.m();
        let atoms = integrals.geometry.numbers().len();
        let (half, one) = (R::constant(0.5), R::ONE);
        let ground = &self.ground;
        let (mut hf, mut pulay, mut grid) = engine_gradient::gradient_with_field(
            engine,
            basis,
            Some(&self.name),
            ground,
            &[],
            integrals.electric_field,
        )?;
        // The Hartree energy `(X|D)` is the polarization of the gradient of a density.
        let hartree =
            |t: &DMatrix<R>| engine_gradient::hartree_gradient(engine, basis, &(t * half));
        let d_total = &ground[0] + &ground[1];
        let x_total = x[0] + x[1];
        let (plus_p, plus_g) = hartree(&(&d_total + &x_total))?;
        let (minus_p, minus_g) = hartree(&(&d_total - &x_total))?;
        add_into(&mut pulay, &plus_p, half);
        add_into(&mut pulay, &minus_p, -half);
        add_into(&mut grid, &plus_g, half);
        add_into(&mut grid, &minus_g, -half);
        if let Some(kernel) = &self.kernel {
            let fields = kernel.ground_fields(engine)?;
            let along = kernel.first_fields(engine, x)?;
            field_gradient_pass(
                engine,
                basis,
                &fields,
                x,
                Some(&along.energy),
                one,
                (&mut pulay, &mut grid),
            )?;
            field_gradient_pass(
                engine,
                basis,
                &along,
                [&ground[0], &ground[1]],
                None,
                one,
                (&mut pulay, &mut grid),
            )?;
        }
        if let Some((b, coarse)) = &self.nonlocal {
            let coarse = &**coarse;
            let curve = nonlocal_curve(coarse, *b, ground, &x_total);
            field_gradient_pass(
                coarse,
                basis,
                &curve.ground,
                x,
                Some(&curve.first.energy),
                one,
                (&mut pulay, &mut grid),
            )?;
            field_gradient_pass(
                coarse,
                basis,
                &curve.first,
                [&ground[0], &ground[1]],
                None,
                one,
                (&mut pulay, &mut grid),
            )?;
            add_into(&mut grid, &curve.force_first, one);
            let (p, g) = engine_gradient::nonlocal_gradient(coarse, basis, *b, ground)?;
            add_into(&mut pulay, &p, one);
            add_into(&mut grid, &g, one);
        }
        if let Some(exchange) = &self.exchange {
            let derivative = ExchangeDerivative {
                integrals,
                engine,
                fraction: exchange.fraction,
                omega: exchange.omega,
            };
            let sets = [occupied[0].clone(), occupied[1].clone()];
            let (p, g) = derivative.whole(&sets, one)?;
            add_into(&mut pulay, &p, one);
            add_into(&mut grid, &g, one);
            let parts: Vec<(DMatrix<R>, DMatrix<R>)> = x
                .iter()
                .map(|x| signed_sets(x))
                .collect::<Result<Vec<_>>>()?;
            for (sign, part) in [(one, 0), (-one, 1)] {
                let joint: Vec<DMatrix<R>> = (0..2)
                    .map(|s| {
                        let b = if part == 0 { &parts[s].0 } else { &parts[s].1 };
                        let o = occupied[s].ncols();
                        let mut joint = DMatrix::zeros(m, o + b.ncols());
                        joint.columns_mut(0, o).copy_from(occupied[s]);
                        joint.columns_mut(o, b.ncols()).copy_from(b);
                        joint
                    })
                    .collect();
                let split = [occupied[0].ncols(), occupied[1].ncols()];
                let (p, g) = derivative.cross(&joint, &split)?;
                add_into(&mut pulay, &p, sign);
                add_into(&mut grid, &g, sign);
            }
        }
        hf.truncate(3 * atoms);
        pulay.truncate(3 * atoms);
        grid.truncate(3 * atoms);
        Ok((hf, pulay, grid))
    }
}
