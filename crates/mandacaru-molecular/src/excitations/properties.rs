//! Transition moments, oscillator strengths, dominant transitions, natural transition orbitals
//! and the one-center diagnostic of the solved roots.
use super::response::{rounded, widened};
use super::{
    invalid, response::Response, unrestricted::Unrestricted, Channel, ExcitationSymmetry,
    Excitations, Request, Solved, Spin, Transition,
};
use crate::real::MolecularReal;
use crate::{
    multipoles::gradient_integrals, multipoles::position_integrals, MeanField, MolecularIntegrals,
};
use mandacaru_math::{linalg::real_eigen, raised_tolerance, Result};
use mandacaru_paw::pair_leaves::PairFactor;
use nalgebra::DMatrix;

/// Transitions below this weight are left out of a root's list (the largest is always kept).
const SMALLEST_WEIGHT: f64 = 0.01;
/// At most this many transitions are listed per root.
const MOST_TRANSITIONS: usize = 10;

/// `max(v, 0)`: a negative eigenvalue (rounding noise of a positive semidefinite matrix) is zero.
fn nonnegative<R: MolecularReal>(v: R) -> R {
    if v > R::ZERO {
        v
    } else {
        R::ZERO
    }
}

pub(super) fn assemble<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    response: &Response<'_, R>,
    request: &Request,
    solved: Solved<R>,
    count: usize,
    symmetry: ExcitationSymmetry,
) -> Result<Excitations<R>> {
    let (o, v) = (response.occupied(), response.virtual_orbitals());
    let orbitals = response.orbitals();
    let (co, cv) = (orbitals.columns(0, o), orbitals.columns(o, v));
    let singlet = response.spin() == Spin::Singlet;
    let dipoles = if singlet {
        let r = position_integrals(integrals, [0.; 3])?;
        Some(r.map(|d| co.transpose() * d * cv))
    } else {
        None
    };
    let velocities = if singlet {
        let g = gradient_integrals(integrals)?;
        Some(g.map(|d| co.transpose() * d * cv))
    } else {
        None
    };
    // The one-center Coulomb factors the Kohn-Sham energy linearizes (PAW-LCAO only): the
    // dataset's tables are applied to the orbitals widened exactly and rounded once.
    let one_center = match (
        &integrals.paw_setup,
        reference.functional.is_some(),
        &integrals.corrections,
    ) {
        (Some(setup), true, Some(corrections)) => {
            let pairs = &corrections.pairs;
            if setup.one_center_factor_count() != pairs.centered_count() {
                return Err(invalid(
                    "PAW one-center factors disagree with the pair corrections",
                ));
            }
            let (co, cv) = (widened(&co.into_owned()), widened(&cv.into_owned()));
            Some(
                pairs
                    .centered()
                    .map(|(w, b)| (w, rounded::<R>(b.block(&co, &cv))))
                    .collect::<Vec<_>>(),
            )
        }
        _ => None,
    };
    let mut out = Excitations {
        approximation: request.approximation,
        spin: response.spin(),
        coupling: request.coupling,
        functional: reference.functional.clone(),
        energies: solved.values[..count].to_vec(),
        oscillator_strengths: Vec::with_capacity(count),
        transition_dipoles: Vec::with_capacity(count),
        transition_velocities: Vec::with_capacity(count),
        velocity_oscillator_strengths: Vec::with_capacity(count),
        plus: Vec::with_capacity(count),
        minus: Vec::with_capacity(count),
        transitions: Vec::with_capacity(count),
        nto_weights: Vec::with_capacity(count),
        one_center_hartree: one_center.as_ref().map(|_| Vec::with_capacity(count)),
        one_center_xc: None,
        channels: vec![Channel {
            occupied: o,
            virtual_orbitals: v,
            orbital_energies: response.orbital_energies().to_vec(),
            atomic_orbitals: &integrals.lowdin * orbitals,
        }],
        spin_squared: None,
        reference_spin_squared: None,
        requested: request.num_states,
        added: count - request.num_states,
        residuals: solved.residuals[..count].to_vec(),
        iterations: solved.iterations,
        applications: solved.applications,
        products: solved.products,
        work: solved.work,
        symmetry,
        spinor: None,
    };
    let sqrt_two = R::constant(std::f64::consts::SQRT_2);
    let two_thirds = R::constant(2. / 3.);
    for root in 0..count {
        let plus = response.matrix(solved.plus.column(root).as_slice());
        let minus = response.matrix(solved.minus.column(root).as_slice());
        let omega = solved.values[root];
        let mu = match &dipoles {
            Some(d) => d.clone().map(|d| sqrt_two * d.dot(&plus)),
            None => [R::ZERO; 3],
        };
        out.oscillator_strengths
            .push(two_thirds * omega * mu.iter().map(|&x| x * x).sum::<R>());
        out.transition_dipoles.push(mu);
        let p = match &velocities {
            Some(g) => g.clone().map(|g| sqrt_two * g.dot(&minus)),
            None => [R::ZERO; 3],
        };
        out.velocity_oscillator_strengths
            .push(two_thirds * p.iter().map(|&x| x * x).sum::<R>() / omega);
        out.transition_velocities.push(p);
        let mut transitions: Vec<Transition<R>> = (0..o)
            .flat_map(|i| (0..v).map(move |a| (i, a)))
            .map(|(i, a)| Transition {
                channel: 0,
                occupied: i,
                virtual_orbital: o + a,
                weight: plus[(i, a)] * minus[(i, a)],
            })
            .collect();
        keep_dominant(&mut transitions);
        out.transitions.push(transitions);
        out.nto_weights.push(singular_weights(&plus)?);
        if let (Some(factors), Some(shifts)) = (&one_center, out.one_center_hartree.as_mut()) {
            // First order in the missing kernel: 2 sum_P w_P (L^P . (X + Y))^2 for a singlet
            // (the Coulomb-type kernel cancels between the spins of a triplet).
            let shift = if singlet {
                R::constant(2.)
                    * factors
                        .iter()
                        .map(|(w, l)| {
                            let moment = l.dot(&plus);
                            R::constant(*w) * (moment * moment)
                        })
                        .sum::<R>()
            } else {
                R::ZERO
            };
            shifts.push(shift);
        }
        out.plus.push(vec![plus]);
        out.minus.push(vec![minus]);
    }
    out.one_center_xc = one_center_xc(integrals, reference, &out)?;
    Ok(out)
}

/// The one-center exchange-correlation shift of every root ([`Excitations::one_center_xc`]):
/// per atom, the projected transition density `P^T T P` of each spin moved about the reference
/// atom. A spin-adapted singlet moves both spins by `T / sqrt(2)` (its charge by `sqrt(2) T`),
/// a triplet by `+-T / sqrt(2)`, an unrestricted root each spin by its own `T_s`. `None` off
/// PAW-LCAO Kohn-Sham, and for functionals other than LDA and PBE.
fn one_center_xc<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    out: &Excitations<R>,
) -> Result<Option<Vec<R>>> {
    let (Some(setup), Some(functional), Some(projections)) = (
        &integrals.paw_setup,
        reference.functional.as_deref(),
        integrals
            .corrections
            .as_ref()
            .and_then(|c| c.projections.as_ref()),
    ) else {
        return Ok(None);
    };
    if !["lda", "pbe", "pbe+rvv10", "r2scan", "r2scan+rvv10"].contains(&functional) {
        return Ok(None);
    }
    let spheres = setup.xc_spheres(functional)?;
    let half = R::constant(std::f64::consts::FRAC_1_SQRT_2);
    let mut shifts = Vec::with_capacity(out.energies.len());
    for root in 0..out.energies.len() {
        let (first, second, scale) = match out.spin {
            Spin::Singlet => (out.transition_density(root, 0)?, None, [half, half]),
            Spin::Triplet => (out.transition_density(root, 0)?, None, [half, -half]),
            _ => (
                out.transition_density(root, 0)?,
                Some(out.transition_density(root, 1)?),
                [R::ONE, R::ONE],
            ),
        };
        let mut shift = R::ZERO;
        for (atom, c) in projections.iter().enumerate() {
            // The projections are rounded once and the products and the sphere's contraction run
            // in `R`.
            let c = c.map(R::constant);
            let up = c.transpose() * &first * &c * scale[0];
            let down = match &second {
                Some(t) => c.transpose() * t * &c * scale[1],
                None => &up * (scale[1] / scale[0]),
            };
            shift += spheres.second_change(atom, &up, &down)?;
        }
        shifts.push(shift);
    }
    Ok(Some(shifts))
}

/// The dominant transitions of a root, largest weight first: at most [`MOST_TRANSITIONS`], those
/// below [`SMALLEST_WEIGHT`] left out (the largest is always kept).
pub(super) fn keep_dominant<R: MolecularReal>(transitions: &mut Vec<Transition<R>>) {
    transitions.sort_by(|x, y| {
        y.weight
            .total_order(x.weight)
            .then((x.channel, x.occupied, x.virtual_orbital).cmp(&(
                y.channel,
                y.occupied,
                y.virtual_orbital,
            )))
    });
    let smallest = R::constant(SMALLEST_WEIGHT);
    let keep = transitions
        .iter()
        .take(MOST_TRANSITIONS)
        .take_while(|t| t.weight >= smallest)
        .count()
        .max(1);
    transitions.truncate(keep);
}

/// `sigma_k^2 / sum sigma^2` of `t`, descending, from the eigenvalues of `t t^T`.
fn singular_weights<R: MolecularReal>(t: &DMatrix<R>) -> Result<Vec<R>> {
    let (values, _) = real_eigen(t * t.transpose())?;
    let total: R = values.iter().map(|&v| nonnegative(v)).sum();
    if !(total > R::ZERO) {
        return Err(invalid("an excitation amplitude vanishes"));
    }
    Ok(values
        .iter()
        .rev()
        .map(|&v| nonnegative(v) / total)
        .collect())
}

/// Weights and orbital pairs of the natural transition orbitals of `t` (occupied x virtual):
/// `t = U diag(sigma) V^T`, occupied orbitals `C_o U`, empty ones `C_v V`, descending weight,
/// each pair signed so the occupied orbital's largest atomic coefficient is positive.
pub(super) fn natural_transition_orbitals<R: MolecularReal>(
    t: &DMatrix<R>,
    atomic: &DMatrix<R>,
    o: usize,
) -> Result<(Vec<R>, DMatrix<R>, DMatrix<R>)> {
    let v = atomic.ncols() - o;
    if t.shape() != (o, v) {
        return Err(invalid(
            "an excitation amplitude does not match the orbitals",
        ));
    }
    let (values, u) = real_eigen(t * t.transpose())?;
    let total: R = values.iter().map(|&x| nonnegative(x)).sum();
    if !(total > R::ZERO) {
        return Err(invalid("an excitation amplitude vanishes"));
    }
    let negligible = raised_tolerance::<R>(1e-12, 64);
    let mut weights = Vec::with_capacity(o);
    let mut occupied = DMatrix::zeros(atomic.nrows(), o);
    let mut empty = DMatrix::zeros(atomic.nrows(), o);
    for (column, k) in (0..o).rev().enumerate() {
        let sigma = nonnegative(values[k]).root();
        weights.push(nonnegative(values[k]) / total);
        let uk = u.column(k).into_owned();
        let mut hole = atomic.columns(0, o) * &uk;
        let mut particle = if sigma > negligible {
            atomic.columns(o, v) * (t.transpose() * &uk) / sigma
        } else {
            nalgebra::DVector::zeros(atomic.nrows())
        };
        let mut pivot = 0;
        for i in 1..hole.len() {
            if hole[i].mag() > hole[pivot].mag() {
                pivot = i;
            }
        }
        if hole[pivot] < R::ZERO {
            hole = -hole;
            particle = -particle;
        }
        occupied.set_column(column, &hole);
        empty.set_column(column, &particle);
    }
    Ok((weights, occupied, empty))
}

/// The properties of the roots of an unrestricted reference: transition moments summed over both
/// spins (spin orbitals: no spin-adaptation factor), the dominant transitions with their spin,
/// the natural-transition-orbital weights over both spins, the one-center diagnostic, and `<S^2>`.
pub(super) fn assemble_unrestricted<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    operator: &Unrestricted<'_, R>,
    request: &Request,
    solved: Solved<R>,
    count: usize,
    symmetry: ExcitationSymmetry,
) -> Result<Excitations<R>> {
    let blocks = |m: &DMatrix<R>, spin: usize| {
        let (o, v) = operator.channel(spin);
        let c = operator.orbitals(spin);
        c.columns(0, o).transpose() * m * c.columns(o, v)
    };
    // The dataset's tables apply to the orbitals widened exactly; the result is rounded once.
    let leaf_blocks = |leaf: PairFactor<'_>, spin: usize| {
        let (o, v) = operator.channel(spin);
        let c = operator.orbitals(spin);
        rounded::<R>(leaf.block(
            &widened(&c.columns(0, o).into_owned()),
            &widened(&c.columns(o, v).into_owned()),
        ))
    };
    let r = position_integrals(integrals, [0.; 3])?;
    let g = gradient_integrals(integrals)?;
    let dipoles: [[DMatrix<R>; 3]; 2] =
        std::array::from_fn(|s| std::array::from_fn(|axis| blocks(&r[axis], s)));
    let velocities: [[DMatrix<R>; 3]; 2] =
        std::array::from_fn(|s| std::array::from_fn(|axis| blocks(&g[axis], s)));
    let one_center = match (
        &integrals.paw_setup,
        reference.functional.is_some(),
        &integrals.corrections,
    ) {
        (Some(setup), true, Some(corrections)) => {
            let pairs = &corrections.pairs;
            if setup.one_center_factor_count() != pairs.centered_count() {
                return Err(invalid(
                    "PAW one-center factors disagree with the pair corrections",
                ));
            }
            Some(
                pairs
                    .centered()
                    .map(|(w, b)| (w, [leaf_blocks(b, 0), leaf_blocks(b, 1)]))
                    .collect::<Vec<_>>(),
            )
        }
        _ => None,
    };
    let overlap = operator.orbitals(0).transpose() * operator.orbitals(1);
    let particles = reference.particles;
    let s_z = R::constant(0.5 * (particles[0] as f64 - particles[1] as f64));
    let (oa, ob) = (particles[0], particles[1]);
    let reference_spin_squared = s_z * (s_z + R::ONE) + R::constant(ob as f64)
        - overlap
            .view((0, 0), (oa, ob))
            .iter()
            .map(|&x| x * x)
            .sum::<R>();
    let channels = (0..2)
        .map(|s| {
            let (o, v) = operator.channel(s);
            Channel {
                occupied: o,
                virtual_orbitals: v,
                orbital_energies: operator.orbital_energies(s).to_vec(),
                atomic_orbitals: &integrals.lowdin * operator.orbitals(s),
            }
        })
        .collect();
    let mut out = Excitations {
        approximation: request.approximation,
        spin: Spin::Unrestricted,
        coupling: request.coupling,
        functional: reference.functional.clone(),
        energies: solved.values[..count].to_vec(),
        oscillator_strengths: Vec::with_capacity(count),
        transition_dipoles: Vec::with_capacity(count),
        transition_velocities: Vec::with_capacity(count),
        velocity_oscillator_strengths: Vec::with_capacity(count),
        plus: Vec::with_capacity(count),
        minus: Vec::with_capacity(count),
        transitions: Vec::with_capacity(count),
        nto_weights: Vec::with_capacity(count),
        one_center_hartree: one_center.as_ref().map(|_| Vec::with_capacity(count)),
        one_center_xc: None,
        channels,
        spin_squared: Some(Vec::with_capacity(count)),
        reference_spin_squared: Some(reference_spin_squared),
        requested: request.num_states,
        added: count - request.num_states,
        residuals: solved.residuals[..count].to_vec(),
        iterations: solved.iterations,
        applications: solved.applications,
        products: solved.products,
        work: solved.work,
        symmetry,
        spinor: None,
    };
    let two_thirds = R::constant(2. / 3.);
    for root in 0..count {
        let plus = operator.matrices(solved.plus.column(root).as_slice());
        let minus = operator.matrices(solved.minus.column(root).as_slice());
        let omega = solved.values[root];
        let mu: [R; 3] =
            std::array::from_fn(|axis| (0..2).map(|s| dipoles[s][axis].dot(&plus[s])).sum());
        let p: [R; 3] =
            std::array::from_fn(|axis| (0..2).map(|s| velocities[s][axis].dot(&minus[s])).sum());
        out.oscillator_strengths
            .push(two_thirds * omega * mu.iter().map(|&x| x * x).sum::<R>());
        out.transition_dipoles.push(mu);
        out.velocity_oscillator_strengths
            .push(two_thirds * p.iter().map(|&x| x * x).sum::<R>() / omega);
        out.transition_velocities.push(p);
        let mut transitions: Vec<Transition<R>> = Vec::new();
        for s in 0..2 {
            let (o, v) = operator.channel(s);
            for i in 0..o {
                for a in 0..v {
                    transitions.push(Transition {
                        channel: s,
                        occupied: i,
                        virtual_orbital: o + a,
                        weight: plus[s][(i, a)] * minus[s][(i, a)],
                    });
                }
            }
        }
        keep_dominant(&mut transitions);
        out.transitions.push(transitions);
        // Singular values of both spin blocks together.
        let mut values = Vec::new();
        for block in &plus {
            if block.nrows() > 0 && block.ncols() > 0 {
                values.extend(
                    real_eigen(block * block.transpose())?
                        .0
                        .into_iter()
                        .map(nonnegative),
                );
            }
        }
        let total: R = values.iter().copied().sum();
        if !(total > R::ZERO) {
            return Err(invalid("an excitation amplitude vanishes"));
        }
        values.sort_by(|a, b| b.total_order(*a));
        out.nto_weights
            .push(values.iter().map(|&v| v / total).collect());
        if let (Some(factors), Some(shifts)) = (&one_center, out.one_center_hartree.as_mut()) {
            // First order in the missing Coulomb-type kernel, 2 sum_P w_P (sum_s L^P_s . T_s)^2 / 2.
            shifts.push(
                factors
                    .iter()
                    .map(|(w, l)| {
                        let moment = l[0].dot(&plus[0]) + l[1].dot(&plus[1]);
                        R::constant(*w) * (moment * moment)
                    })
                    .sum::<R>(),
            );
        }
        let squared = spin_squared(&overlap, particles, &plus, &minus)?;
        if let Some(values) = out.spin_squared.as_mut() {
            values.push(squared);
        }
        out.plus.push(plus.to_vec());
        out.minus.push(minus.to_vec());
    }
    out.one_center_xc = one_center_xc(integrals, reference, &out)?;
    Ok(out)
}

/// `<S^2>` of the singles combination `sum_s sum_ia X_s,ia |Phi_i^a(s)>` of the reference's
/// determinants, with `X = (plus + minus) / 2` normalized (the Tamm-Dancoff `X` itself), and
/// `overlap` the alpha-beta orbital overlap `C_a^T C_b` (orthogonal: both are complete in the
/// basis). With `Gamma_s` the singles part of each spin's density matrix,
///
/// ```text
/// <S^2> = S_z (S_z + 1) + N_b - tr(Gamma_a M P_b M^T) - tr(P_a M Gamma_b M^T)
///         - 2 sum_ij M_ij (X_a M_vv X_b^T)_ij,
/// ```
///
/// (`M` the overlap, `P_s` the occupied projector of spin `s`, `M_vv` its empty-empty block).
/// It is 0 for a singlet and 2 for the `M_s = 0` triplet of a closed shell, exactly. An
/// approximation of the interacting state's value, as the reference determinant is.
fn spin_squared<R: MolecularReal>(
    overlap: &DMatrix<R>,
    particles: [usize; 2],
    plus: &[DMatrix<R>; 2],
    minus: &[DMatrix<R>; 2],
) -> Result<R> {
    let mut x: Vec<DMatrix<R>> = (0..2)
        .map(|s| (&plus[s] + &minus[s]) * R::constant(0.5))
        .collect();
    let norm = (x[0].norm_squared() + x[1].norm_squared()).root();
    if !(norm > R::ZERO) {
        return Err(invalid("an excitation amplitude vanishes"));
    }
    for block in &mut x {
        *block /= norm;
    }
    let (oa, ob) = (particles[0], particles[1]);
    let m = overlap.nrows();
    let (va, vb) = (m - oa, m - ob);
    let s_z = R::constant(0.5 * (oa as f64 - ob as f64));
    // tr(Gamma_a Q) with Q = M P_b M^T in the alpha basis; Gamma_a = [n_a I - X X^T, 0; 0, X^T X].
    let mut traces = R::ZERO;
    for (s, (o, v)) in [(oa, va), (ob, vb)].into_iter().enumerate() {
        let weight = x[s].norm_squared();
        // The other spin's occupied projector, carried into this spin's orbitals.
        let q = if s == 0 {
            let mb = overlap.columns(0, ob);
            mb * mb.transpose()
        } else {
            let ma = overlap.rows(0, oa);
            ma.transpose() * ma
        };
        let q_oo = q.view((0, 0), (o, o));
        let q_vv = q.view((o, o), (v, v));
        let xx = &x[s] * x[s].transpose();
        let xtx = x[s].transpose() * &x[s];
        traces += weight * q_oo.trace() - (xx.component_mul(&q_oo.transpose())).sum()
            + (xtx.component_mul(&q_vv.transpose())).sum();
    }
    // The two singles of opposite spin coupled by the spin-flip operator.
    let m_oo = overlap.view((0, 0), (oa, ob));
    let m_vv = overlap.view((oa, ob), (va, vb));
    let cross = R::constant(2.) * m_oo.component_mul(&(&x[0] * m_vv * x[1].transpose())).sum();
    Ok(s_z * (s_z + R::ONE) + R::constant(ob as f64) - traces - cross)
}
