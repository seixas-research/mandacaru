//! `models::hubbard_spinor`: the noncollinear Dudarev functional on the full 2p x 2p
//! occupation matrix. The closed forms, rotation invariance, the orientation of
//! V (the energy cannot see it), the collinear embedding, refusals and memory.
use crate::hubbard_spinor_support;

use hubbard_spinor_support::*;
use mandacaru_math::{Context, Error};
use mandacaru_models::hubbard_liechtenstein;
use mandacaru_models::{hubbard, hubbard::Form, hubbard::Hubbard, hubbard::Spin};
use mandacaru_models::{hubbard_slater::Basis, hubbard_slater::Coupling, hubbard_slater::Ratios};
use mandacaru_models::{
    hubbard_spinor as spinor, hubbard_spinor::Layout, hubbard_spinor::Occupation,
    hubbard_spinor::Potential,
};
use nalgebra::DMatrix;
use num_complex::Complex64 as C64;

#[test]
fn the_energy_and_potential_follow_from_the_spectrum() {
    let mut rng = Lcg(11);
    for (l, real) in CASES {
        let lay = layout(l, real);
        let (n, q, lam) = random_state(lay.size(), &mut rng);
        let (u, j) = (3.7, 0.5);
        let u_eff = u - j;
        let e = eval(&hub(u, j), lay, &n);
        let want: f64 = lam.iter().map(|x| 0.5 * u_eff * x * (1. - x)).sum();
        assert!((e.energy - want).abs() < 1e-13, "l={l} real={real}");
        let vd = DMatrix::from_fn(lay.size(), lay.size(), |a, b| {
            C64::new(
                if a == b {
                    0.5 * u_eff * (1. - 2. * lam[a])
                } else {
                    0.
                },
                0.,
            )
        });
        assert!(max_abs(&(potential(&e) - &q * vd * q.adjoint())) < 1e-13);
        let (lo, hi) = spinor::eigenvalue_range(&context(), &occ(lay, &n)).unwrap();
        let (wlo, whi) = (
            lam.iter().cloned().fold(f64::INFINITY, f64::min),
            lam.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        );
        assert!((lo - wlo).abs() < 1e-12 && (hi - whi).abs() < 1e-12);
    }
}

#[test]
fn the_energy_is_invariant_and_the_potential_covariant_under_u_2p() {
    let mut rng = Lcg(23);
    let hb = hub(3.7, 0.);
    for (l, real) in CASES {
        let lay = layout(l, real);
        let (n, _, _) = random_state(lay.size(), &mut rng);
        let base = eval(&hb, lay, &n);
        let q = unitary(lay.size(), &mut rng);
        let rotated = eval(&hb, lay, &(&q * &n * q.adjoint()));
        assert!((rotated.energy - base.energy).abs() < 1e-13);
        let expected = &q * potential(&base) * q.adjoint();
        assert!(max_abs(&(potential(&rotated) - expected)) < 1e-13);
        // The SU(2) spin rotation is one such unitary; the stored one is a second witness.
        let w = spin_rotation(lay.width(), &mut rng);
        let spin = eval(&hb, lay, &(&w * &n * w.adjoint()));
        assert!((spin.energy - base.energy).abs() < 1e-13);
        // Negative control: a non-unitary change of basis is not a symmetry.
        let s = DMatrix::from_fn(lay.size(), lay.size(), |i, j| {
            C64::new(
                if i == j {
                    1. + 0.1 * (i as f64 + 1.) / lay.size() as f64
                } else {
                    0.
                },
                0.,
            )
        });
        let scaled = eval(&hb, lay, &(&s * &n * s.adjoint()));
        assert!((scaled.energy - base.energy).abs() > 1e-3);
    }
}

// ---------------------------------------------------------------- orientation

#[test]
fn the_potential_is_the_derivative_in_the_stated_orientation() {
    // dE = tr[V dn] with V_ab = dE/dn_ba. The energy is blind to n <-> n^T, V is not.
    let mut rng = Lcg(31);
    for (name, l, u_eff) in [("d", 2usize, 4.0), ("f", 3, 3.0)] {
        let (hb, lay) = (hub(u_eff, 0.), layout(l, false));
        let (n, _, _) = random_state(lay.size(), &mut rng);
        let stored_h = hermitian_direction(lay.size(), &mut rng);
        let random_h = hermitian_direction(lay.size(), &mut rng);
        // purely imaginary Hermitian direction: V^T and conj(V) flip its sign
        let a = DMatrix::from_fn(lay.size(), lay.size(), |_, _| C64::new(rng.next(), 0.));
        let imaginary = (&a - a.transpose()) * C64::new(0., 1.);
        for (label, h) in [
            ("first", stored_h),
            ("second", random_h),
            ("imaginary", imaginary),
        ] {
            let v = potential(&eval(&hb, lay, &n));
            let fd = finite_difference(&hb, lay, &n, &h);
            let tr = tr_vh(&v, &h);
            assert!((fd - tr).abs() < 1e-9, "{name} {label}: fd {fd} tr {tr}");
            // The model's own first-order helper agrees with the test-local trace.
            let ev = eval(&hb, lay, &n);
            let first = ev.potential.first_order(&flat(&h)).unwrap();
            assert!((first - tr).abs() < 1e-13);
            // Negative controls must fail by far more than the agreement above.
            assert!(
                (fd - tr_vh(&v.transpose(), &h)).abs() > 1e-3,
                "{name} {label}: V^T"
            );
            assert!(
                (fd - tr_vh(&v.conjugate(), &h)).abs() > 1e-3,
                "{name} {label}: conj V"
            );
            assert!((fd - 1.01 * tr).abs() > 1e-4, "{name} {label}: 1.01 V");
        }
    }
}

#[test]
fn a_pure_state_is_an_eigenvector_of_v_and_not_of_its_transpose() {
    // n_ij = c_i conj(c_j) = <i|rho|j> for rho = |c><c|; V = U/2 (1 - 2 |c><c|), so V c = -U/2 c.
    let mut rng = Lcg(37);
    for (l, real) in CASES {
        let lay = layout(l, real);
        let d = lay.size();
        let c: Vec<C64> = (0..d).map(|_| C64::new(rng.next(), rng.next())).collect();
        let norm = c.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        let c = nalgebra::DVector::from_iterator(d, c.into_iter().map(|x| x / norm));
        let n = DMatrix::from_fn(d, d, |i, j| c[i] * c[j].conj());
        let u = 3.0;
        let e = eval(&hub(u, 0.), lay, &n);
        let v = potential(&e);
        assert!(
            e.energy.abs() < 1e-13,
            "a pure state is idempotent: E_U = 0"
        );
        assert!((&v * &c + &c * C64::new(0.5 * u, 0.)).norm() < 1e-13);
        assert!((v.transpose() * &c + &c * C64::new(0.5 * u, 0.)).norm() > 1e-2);
        // The block constructor uses the same orientation: block (s, s') holds <a s|rho|b s'>.
        let p = lay.width();
        let block = |s: usize, t: usize| -> Vec<C64> {
            (0..p * p)
                .map(|k| n[(s * p + k / p, t * p + k % p)])
                .collect()
        };
        let (uu, ud, du, dd) = (block(0, 0), block(0, 1), block(1, 0), block(1, 1));
        let built = Occupation::from_blocks(&context(), lay, [&uu, &ud, &du, &dd]).unwrap();
        assert_eq!(built.as_slice(), &flat(&n)[..]);
        assert_eq!(built.entry(1, p + 2), n[(1, p + 2)]);
    }
}

// ---------------------------------------------------------------- the collinear model

#[test]
fn a_block_diagonal_occupation_reproduces_the_collinear_model() {
    let mut rng = Lcg(41);
    for (l, real) in CASES {
        let lay = layout(l, real);
        let p = lay.width();
        for (u, j) in [(3.7, 0.), (4.2, 0.9)] {
            let hb = hub(u, j);
            let (up, _, _) = random_state(p, &mut rng);
            let (dn, _, _) = random_state(p, &mut rng);
            let mut n = DMatrix::<C64>::zeros(2 * p, 2 * p);
            n.view_mut((0, 0), (p, p)).copy_from(&up);
            n.view_mut((p, p), (p, p)).copy_from(&dn);
            let e = eval(&hb, lay, &n);
            let (fu, fd) = (flat(&up), flat(&dn));
            let c = hubbard::evaluate(
                &context(),
                &hb,
                l,
                Spin::Unrestricted,
                &[fu.as_slice(), fd.as_slice()],
            )
            .unwrap();
            let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1.);
            // The spinor sums the same two blocks in the same order and adds exact zeros.
            assert_eq!(e.energy.to_bits(), c.energy.to_bits());
            assert!(rel(e.interaction, c.interaction) < 1e-13);
            assert!(rel(e.double_counting, c.double_counting) < 1e-13);
            let v = potential(&e);
            for (s, block) in c.potentials.iter().enumerate() {
                for a in 0..p {
                    for b in 0..p {
                        // Bit for bit: the same expression on the same Hermitian part.
                        assert_eq!(v[(s * p + a, s * p + b)], block.as_slice()[a * p + b]);
                    }
                }
            }
            for a in 0..p {
                for b in 0..p {
                    assert_eq!(v[(a, p + b)], C64::default());
                    assert_eq!(v[(p + a, b)], C64::default());
                }
            }
            // A spin-flip block is not decoration: the collinear model cannot see it.
            let mut flipped = n.clone();
            flipped[(0, p)] = C64::new(0.1, 0.05);
            flipped[(p, 0)] = C64::new(0.1, -0.05);
            assert!((eval(&hb, lay, &flipped).energy - e.energy).abs() > 1e-4);
        }
    }
}

#[test]
fn the_double_counting_uses_the_spin_vector_and_is_rotation_invariant() {
    let mut rng = Lcg(43);
    let mut control_shift = 0f64;
    for (l, real) in CASES {
        let lay = layout(l, real);
        let p = lay.width();
        let (hb, (u, j)) = (hub(4.2, 0.9), (4.2, 0.9));
        let (n, _, _) = random_state(lay.size(), &mut rng);
        let e = eval(&hb, lay, &n);
        let big_n: f64 = (0..2 * p).map(|a| n[(a, a)].re).sum();
        let m = pauli(p, &n);
        let m2: f64 = m.iter().map(|x| x * x).sum();
        let want_dc =
            0.5 * u * big_n * (big_n - 1.) - 0.5 * j * (0.5 * (big_n * big_n + m2) - big_n);
        assert!((e.double_counting - want_dc).abs() < 1e-12);
        assert!((e.interaction - e.double_counting - e.energy).abs() < 1e-12);
        for (got, want) in e.spin_vector.iter().zip(m) {
            assert!((got - want).abs() < 1e-13);
        }
        let w = spin_rotation(p, &mut rng);
        let r = eval(&hb, lay, &(&w * &n * w.adjoint()));
        assert!((r.double_counting - e.double_counting).abs() < 1e-12);
        assert!((r.interaction - e.interaction).abs() < 1e-12);
        // Control: a z-only moment, the collinear reading, changes under the rotation.
        let mz = pauli(p, &(&w * &n * w.adjoint()))[2];
        control_shift = control_shift.max((mz * mz - m[2] * m[2]).abs());
    }
    assert!(
        control_shift > 1e-3,
        "m_z^2 must not be rotation invariant: {control_shift}"
    );
}

#[test]
fn a_bad_request_raises_and_nothing_is_kept() {
    let ctx = context();
    assert!(matches!(Layout::new(4, false), Err(Error::Invalid(_))));
    let lay = layout(2, false);
    let d = lay.size();
    let good = flat(&DMatrix::<C64>::identity(d, d));
    assert!(matches!(
        Occupation::new(&ctx, lay, &good[1..]),
        Err(Error::Invalid(_))
    ));
    let mut bad = good.clone();
    bad[3] = C64::new(f64::NAN, 0.);
    assert!(matches!(
        Occupation::new(&ctx, lay, &bad),
        Err(Error::Invalid(_))
    ));
    let mut skew = good.clone();
    skew[1] = C64::new(0.2, 0.1);
    skew[d] = C64::new(0.2, 0.1); // not the conjugate
    assert!(
        matches!(Occupation::new(&ctx, lay, &skew), Err(Error::Invalid(m)) if m.contains("Hermitian"))
    );
    let p = lay.width();
    let short = vec![C64::default(); p * p - 1];
    let ok = vec![C64::default(); p * p];
    let r = Occupation::from_blocks(&ctx, lay, [&ok, &ok, &ok, &short]);
    assert!(matches!(r, Err(Error::Invalid(_))));
    assert_eq!(ctx.memory_used(), 0, "a refused request keeps nothing");
    // Budget: the occupation fits, the potential does not, and the failure frees what it took.
    let small = Context::new(Some(1), d * d * 16 + 100).unwrap();
    let o = Occupation::new(&small, lay, &good).unwrap();
    let used = small.memory_used();
    assert!(matches!(
        spinor::evaluate(&small, &hub(2.0, 0.), &o),
        Err(Error::Budget { .. })
    ));
    assert_eq!(small.memory_used(), used);
    assert!(matches!(
        Occupation::new(&Context::new(Some(1), 64).unwrap(), lay, &good),
        Err(Error::Budget { .. })
    ));
}

#[test]
fn zero_u_is_the_identity_and_the_hellmann_feynman_factor_survives() {
    let mut rng = Lcg(67);
    let lay = layout(2, false);
    let (n, _, _) = random_state(lay.size(), &mut rng);
    let e = eval(&hub(2.0, 2.0), lay, &n);
    assert_eq!(e.energy, 0.);
    assert!(potential(&e).iter().all(|x| *x == C64::default()));
    let tr = (0..lay.size()).map(|a| n[(a, a)].re).sum::<f64>();
    let sq = (&n * &n).trace().re;
    assert!((e.per_u_eff - 0.5 * (tr - sq)).abs() < 1e-13);
    // dE/dU = E / U_eff at fixed n.
    let (a, b) = (eval(&hub(3.0, 0.), lay, &n), eval(&hub(3.001, 0.), lay, &n));
    assert!(((b.energy - a.energy) / 0.001 - a.per_u_eff).abs() < 1e-10);
    let _: &Potential = &a.potential;
}

// ---------------------------------------------------------------- spinor Liechtenstein

fn hub_liech(u: f64, j: f64) -> Hubbard {
    Hubbard::with_form(u, j, Form::Liechtenstein).unwrap()
}

fn eval_liech(u: f64, j: f64, lay: Layout, m: &DMatrix<C64>) -> spinor::Evaluation {
    eval(&hub_liech(u, j), lay, m)
}

/// Real-space or complex-harmonic SO(3) orbital rotation `D` lifted to `D x I_2` on spinors.
fn orbital_so3(l: usize, real: bool, axis: [f64; 3], angle: f64) -> DMatrix<C64> {
    let p = 2 * l + 1;
    let norm = axis.iter().map(|x| x * x).sum::<f64>().sqrt();
    let unit = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let ls = ls_matrix(l, real);
    // Generator of orbital rotation: L_i on orbital block from (L . n).
    // Even simpler: use spin-diagonal block of J_orb from explicit L_z, L_+- in complex basis
    // then transform with T if `real == true`.
    let mut jz = DMatrix::<C64>::zeros(p, p);
    let mut jx = DMatrix::<C64>::zeros(p, p);
    let mut jy = DMatrix::<C64>::zeros(p, p);
    let lf = l as f64;
    for i in 0..p {
        let m = i as f64 - lf;
        jz[(i, i)] = C64::new(m, 0.);
        if i + 1 < p {
            let c_plus = (lf * (lf + 1.) - m * (m + 1.)).sqrt();
            jx[(i + 1, i)] += C64::new(0.5 * c_plus, 0.);
            jx[(i, i + 1)] += C64::new(0.5 * c_plus, 0.);
            jy[(i + 1, i)] += C64::new(0., -0.5 * c_plus);
            jy[(i, i + 1)] += C64::new(0., 0.5 * c_plus);
        }
    }
    let _ = ls;
    let gen =
        &jx * C64::new(unit[0], 0.) + &jy * C64::new(unit[1], 0.) + &jz * C64::new(unit[2], 0.);
    let steps = 8usize;
    let dt = angle / (1usize << steps) as f64;
    let mut step = DMatrix::<C64>::identity(p, p);
    let mut term = DMatrix::<C64>::identity(p, p);
    for k in 1..=12 {
        term = &term * &gen * C64::new(0., -dt / k as f64);
        step += &term;
    }
    let mut rot = step;
    for _ in 0..steps {
        rot = &rot * &rot;
    }
    if real {
        let t_flat = mandacaru_models::hubbard_slater::real_coefficients::<f64>(l).unwrap();
        let t = dm(p, &t_flat);
        rot = t.map(|x| x.conj()) * rot * t.transpose();
    }
    DMatrix::from_fn(2 * p, 2 * p, |i, j| {
        if i / p == j / p {
            rot[(i % p, j % p)]
        } else {
            C64::default()
        }
    })
}

#[test]
fn liechtenstein_energy_is_the_interaction_minus_the_fully_localized_double_counting() {
    let ctx = context();
    let mut rng = Lcg(97);
    // Slater integrals (F0, F2, F4[, F6]) in eV-like units with the hydrogenic-like ratios.
    for (name, l, f) in [
        ("d", 2usize, vec![4.0, 7.0, 4.375]),
        ("f", 3, vec![4.0, 7.0, 4.76, 3.43]),
    ] {
        let u = f[0];
        let coupling = Coupling::<f64>::new(&ctx, l, Basis::Complex).unwrap();
        let j = coupling.exchange_j(&f).unwrap();
        let ratios = Ratios::new(
            l,
            Some(f[1 + 1] / f[1]),
            if l == 3 { Some(f[3] / f[1]) } else { None },
        )
        .unwrap();
        let lay = layout(l, false);
        let (n, _, _) = random_state(lay.size(), &mut rng);
        let hb = hub_liech(u, j);
        let ev =
            spinor::evaluate_liechtenstein_with_ratios(&ctx, &hb, &ratios, &occ(lay, &n)).unwrap();
        assert!(ev.interaction.is_finite() && ev.interaction > 0., "{name}");
        assert!(
            (ev.energy - (ev.interaction - ev.double_counting)).abs() < 1e-13,
            "{name}"
        );
        // The double counting of the spin-vector form, written out here:
        // U / 2 N (N - 1) - J / 2 [N^2 / 2 - N + |m|^2 / 2], with N the shell charge and m its
        // Pauli (spin) vector.
        let p = lay.width();
        let total_n = (0..2 * p).map(|a| n[(a, a)].re).sum::<f64>();
        let m = pauli(p, &n);
        let m2 = m.iter().map(|x| x * x).sum::<f64>();
        let want_dc = 0.5 * u * total_n * (total_n - 1.)
            - 0.5 * j * (0.5 * total_n * total_n - total_n + 0.5 * m2);
        assert!(
            (ev.double_counting - want_dc).abs() < 1e-12 * want_dc.abs().max(1.),
            "{name}: double counting {} against {want_dc}",
            ev.double_counting
        );
    }
}

#[test]
fn liechtenstein_reduces_to_dudarev_when_j_is_zero() {
    let mut rng = Lcg(71);
    for (l, real) in CASES {
        let lay = layout(l, real);
        let (n, _, _) = random_state(lay.size(), &mut rng);
        let dud = eval(&hub(3.7, 0.), lay, &n);
        let lie = eval_liech(3.7, 0., lay, &n);
        assert!((lie.energy - dud.energy).abs() < 1e-12);
        assert!((lie.interaction - dud.interaction).abs() < 1e-12);
        assert!((lie.double_counting - dud.double_counting).abs() < 1e-12);
        assert!(max_abs(&(potential(&lie) - potential(&dud))) < 1e-12);
    }
}

#[test]
fn liechtenstein_block_diagonal_reproduces_the_collinear_model() {
    let mut rng = Lcg(73);
    for (l, real) in CASES {
        let lay = layout(l, real);
        let p = lay.width();
        let basis = if real { Basis::Real } else { Basis::Complex };
        for (u, j) in [(2.5, 0.), (4.2, 0.9)] {
            let (up, _, _) = random_state(p, &mut rng);
            let (dn, _, _) = random_state(p, &mut rng);
            let mut n = DMatrix::<C64>::zeros(2 * p, 2 * p);
            n.view_mut((0, 0), (p, p)).copy_from(&up);
            n.view_mut((p, p), (p, p)).copy_from(&dn);
            let e = eval_liech(u, j, lay, &n);
            let (fu, fd) = (flat(&up), flat(&dn));
            let c = hubbard_liechtenstein::evaluate_with_basis(
                &context(),
                u,
                j,
                l,
                basis,
                Spin::Unrestricted,
                &[fu.as_slice(), fd.as_slice()],
            )
            .unwrap();
            let tol = 1e-12 * c.energy.abs().max(1.);
            assert!((e.energy - c.energy).abs() < tol, "l={l} real={real}");
            assert!((e.interaction - c.interaction).abs() < 1e-12 * c.interaction.abs().max(1.));
            assert!((e.double_counting - c.double_counting).abs() < 1e-12);
            let v = potential(&e);
            for (s, block) in c.potentials.iter().enumerate() {
                for a in 0..p {
                    for b in 0..p {
                        assert!(
                            (v[(s * p + a, s * p + b)] - block.as_slice()[a * p + b]).norm()
                                < 1e-12
                        );
                    }
                }
            }
            for a in 0..p {
                for b in 0..p {
                    assert_eq!(v[(a, p + b)], C64::default());
                    assert_eq!(v[(p + a, b)], C64::default());
                }
            }
            // Spin-flip block changes E_U when U > 0.
            let mut flipped = n.clone();
            flipped[(0, p)] = C64::new(0.12, -0.04);
            flipped[(p, 0)] = C64::new(0.12, 0.04);
            assert!((eval_liech(u, j, lay, &flipped).energy - e.energy).abs() > 1e-4);
        }
    }
}

#[test]
fn liechtenstein_is_invariant_under_su2_so3_and_time_reversal_and_covariant() {
    let mut rng = Lcg(79);
    let hb = hub_liech(4.8, 0.9);
    for (l, real) in CASES {
        let lay = layout(l, real);
        let p = lay.width();
        let (n, _, _) = random_state(lay.size(), &mut rng);
        let base = eval(&hb, lay, &n);

        // 1. Pure SU(2) spin rotation.
        let w = spin_rotation(p, &mut rng);
        let spin_rot = eval(&hb, lay, &(&w * &n * w.adjoint()));
        assert!((spin_rot.energy - base.energy).abs() < 1e-11);
        assert!(max_abs(&(potential(&spin_rot) - &w * potential(&base) * w.adjoint())) < 1e-11);

        // 2. Simultaneous SO(3) orbital x SU(2) spin rotation.
        let d = orbital_so3(l, real, [1.2, -0.7, 0.5], 1.15);
        let comb = &d * &w;
        let both_rot = eval(&hb, lay, &(&comb * &n * comb.adjoint()));
        let diff_e = (both_rot.energy - base.energy).abs();
        assert!(
            diff_e < 1e-11,
            "l={l} real={real} both_rot energy diff {diff_e:e}"
        );
        assert!(
            max_abs(&(potential(&both_rot) - &comb * potential(&base) * comb.adjoint())) < 1e-11
        );

        // 3. Time reversal Theta.
        let tr_n = spinor::time_reversed(&context(), &occ(lay, &n)).unwrap();
        let tr_eval = spinor::evaluate(&context(), &hb, &tr_n).unwrap();
        assert!((tr_eval.energy - base.energy).abs() < 1e-11);

        // 4. Negative control: arbitrary U(2p) orbital+spin mixing breaks rotational invariance.
        let q = unitary(lay.size(), &mut rng);
        let broken = eval(&hb, lay, &(&q * &n * q.adjoint()));
        assert!((broken.energy - base.energy).abs() > 1e-3);
    }
}

#[test]
fn liechtenstein_potential_matches_complex_hermitian_finite_difference() {
    let mut rng = Lcg(83);
    for (u, j) in [(5.1, 1.1), (3.0, 3.0)] {
        let hb = hub_liech(u, j);
        for (l, real) in CASES {
            let lay = layout(l, real);
            let (n, _, _) = random_state(lay.size(), &mut rng);
            let h_dir = hermitian_direction(lay.size(), &mut rng);
            let ev = eval(&hb, lay, &n);
            let v = potential(&ev);
            assert!(max_abs(&(&v - v.adjoint())) < 1e-14);
            let fd = finite_difference(&hb, lay, &n, &h_dir);
            let analytical = tr_vh(&v, &h_dir);
            assert!(
                (analytical - fd).abs() < 1e-9 * fd.abs().max(1.),
                "u={u} j={j} l={l} real={real}: analytical={analytical} fd={fd}"
            );
            // Negative controls: V^T and V * 1.01 must fail.
            assert!((tr_vh(&v.transpose(), &h_dir) - fd).abs() > 1e-3);
            assert!((tr_vh(&(&v * C64::new(1.01, 0.)), &h_dir) - fd).abs() > 1e-3);
        }
    }
}

#[test]
fn liechtenstein_refusals_inert_and_memory_budget() {
    let ctx = context();
    let mut rng = Lcg(89);
    // p shell (l = 1) is accepted by spinor Liechtenstein (U8-b) and returns a finite energy.
    let lay_p = layout(1, false);
    let (n_p, _, _) = random_state(lay_p.size(), &mut rng);
    let o_p = Occupation::new(&ctx, lay_p, &flat(&n_p)).unwrap();
    let eval_p = spinor::evaluate(&ctx, &hub_liech(3.0, 0.5), &o_p).unwrap();
    assert!(eval_p.energy.is_finite());

    // Wrong form passed to evaluate_liechtenstein_with_ratios is rejected with 0 bytes retained.
    let used = ctx.memory_used();
    assert!(matches!(
        spinor::evaluate_liechtenstein_with_ratios(
            &ctx,
            &Hubbard::new(3.0, 0.5).unwrap(),
            &Ratios::default_for(1).unwrap(),
            &o_p
        ),
        Err(Error::Invalid(_))
    ));
    assert_eq!(ctx.memory_used(), used);

    // U = 0, J = 0 is inert; U = J != 0 is active!
    let lay_d = layout(2, false);
    let (n_d, _, _) = random_state(lay_d.size(), &mut rng);
    let inert = eval_liech(0., 0., lay_d, &n_d);
    assert_eq!(inert.energy, 0.);
    assert_eq!(inert.interaction, 0.);
    assert_eq!(inert.double_counting, 0.);
    assert!(potential(&inert).iter().all(|x| *x == C64::default()));

    let active = eval_liech(3.0, 3.0, lay_d, &n_d);
    assert!(potential(&active).norm() > 1e-2);

    // Budget exhaustion inside Liechtenstein evaluation keeps no partial allocation.
    let d = lay_d.size();
    let small = Context::new(Some(1), d * d * 16 + 100).unwrap();
    let o_small = Occupation::new(&small, lay_d, &flat(&n_d)).unwrap();
    let used_small = small.memory_used();
    assert!(matches!(
        spinor::evaluate(&small, &hub_liech(3.0, 0.5), &o_small),
        Err(Error::Budget { .. })
    ));
    assert_eq!(small.memory_used(), used_small);
}

#[test]
fn amf_spinor_uniform_shell_vanishes_collinear_parity_and_kernel_linearity_symmetry() {
    let ctx = context();
    let mut rng = Lcg(1337);
    let spdf_cases = [
        (0, false, 4.2, 0.0),
        (0, true, 4.2, 0.0),
        (1, false, 5.1, 0.9),
        (1, true, 5.1, 0.9),
        (2, false, 6.0, 1.0),
        (2, true, 6.0, 1.0),
        (3, false, 7.0, 0.8),
        (3, true, 7.0, 0.8),
    ];

    for (l, real, u, j) in spdf_cases {
        let lay = layout(l, real);
        let p = lay.width();
        let d = lay.size();
        let hb = Hubbard::with_form(u, j, Form::Amf).unwrap();
        let ratios = Ratios::default_for(l).unwrap();
        let basis = if real { Basis::Real } else { Basis::Complex };

        // 1. Uniform noncollinear shell: n = (n0 I_2 + m . sigma) x I_p vanishes identically.
        for (n0, mx, my, mz) in [(0.45, 0.0, 0.0, 0.0), (0.52, 0.14, -0.09, 0.21)] {
            let mut n_unif = DMatrix::zeros(d, d);
            for a in 0..p {
                n_unif[(a, a)] = C64::new(n0 + mz, 0.0);
                n_unif[(p + a, p + a)] = C64::new(n0 - mz, 0.0);
                n_unif[(a, p + a)] = C64::new(mx, -my);
                n_unif[(p + a, a)] = C64::new(mx, my);
            }
            let e_unif = eval(&hb, lay, &n_unif);
            assert!(
                e_unif.energy.abs() < 1e-14,
                "l={l} real={real} uniform E_U^AMF = {:e}",
                e_unif.energy
            );
            assert!(
                e_unif.per_u_eff.abs() < 1e-14,
                "l={l} real={real} uniform per_u_eff = {:e}",
                e_unif.per_u_eff
            );
            let max_v = max_abs(&potential(&e_unif));
            assert!(
                max_v < 1e-14,
                "l={l} real={real} uniform max |V^AMF| = {max_v:e}"
            );
        }

        // 2. Exact collinear-spinor embedding parity (< 1e-14) for E, V, and kernel.
        let (up, _, _) = random_state(p, &mut rng);
        let (dn, _, _) = random_state(p, &mut rng);
        let mut n_col = DMatrix::zeros(d, d);
        n_col.view_mut((0, 0), (p, p)).copy_from(&up);
        n_col.view_mut((p, p), (p, p)).copy_from(&dn);
        let e_sp = eval(&hb, lay, &n_col);
        let (fu, fd) = (flat(&up), flat(&dn));
        let e_co = hubbard_liechtenstein::evaluate_with_form_and_ratios(
            &ctx,
            &hb,
            l,
            &ratios,
            basis,
            Spin::Unrestricted,
            &[fu.as_slice(), fd.as_slice()],
        )
        .unwrap();
        assert!(
            (e_sp.energy - e_co.energy).abs() < 1e-14 * e_co.energy.abs().max(1.0),
            "l={l} real={real} energy parity diff = {:e}",
            (e_sp.energy - e_co.energy).abs()
        );
        assert!(
            (e_sp.double_counting - e_co.double_counting).abs()
                < 1e-14 * e_co.double_counting.abs().max(1.0),
            "l={l} real={real} dc parity diff"
        );
        assert!(
            (e_sp.per_u_eff - e_co.per_u_eff).abs() < 1e-14,
            "l={l} real={real} per_u_eff parity diff"
        );
        let v_sp = potential(&e_sp);
        for (s, blk) in e_co.potentials.iter().enumerate() {
            for a in 0..p {
                for b in 0..p {
                    assert!(
                        (v_sp[(s * p + a, s * p + b)] - blk.as_slice()[a * p + b]).norm() < 1e-14,
                        "l={l} real={real} V parity mismatch"
                    );
                }
            }
        }
        for a in 0..p {
            for b in 0..p {
                assert_eq!(v_sp[(a, p + b)], C64::default());
                assert_eq!(v_sp[(p + a, b)], C64::default());
            }
        }

        // Kernel collinear-spinor parity
        let k_sp = spinor::spinor_linear(&ctx, &hb, &ratios, &occ(lay, &n_col)).unwrap();
        let k_co = hubbard_liechtenstein::linear(
            &ctx,
            &hb,
            l,
            &ratios,
            basis,
            Spin::Unrestricted,
            &[fu.as_slice(), fd.as_slice()],
        )
        .unwrap();
        for (s, blk) in k_co.iter().enumerate() {
            for a in 0..p {
                for b in 0..p {
                    let sp_val = k_sp.as_slice()[(s * p + a) * d + (s * p + b)];
                    assert!(
                        (sp_val - blk.as_slice()[a * p + b]).norm() < 1e-14,
                        "l={l} real={real} kernel parity mismatch"
                    );
                }
            }
        }

        // 3. Spinor kernel linearity & symmetry (at both m = 0 and noncollinear m != 0).
        let (n_nc, _, _) = random_state(d, &mut rng);
        let n_m0 = DMatrix::identity(d, d) * C64::new(0.4, 0.0);
        let (d1, _, _) = random_state(d, &mut rng);
        let (d2, _, _) = random_state(d, &mut rng);
        let k1 = spinor::spinor_linear(&ctx, &hb, &ratios, &occ(lay, &d1)).unwrap();
        let k2 = spinor::spinor_linear(&ctx, &hb, &ratios, &occ(lay, &d2)).unwrap();
        for n_ref in [&n_m0, &n_nc] {
            let v0 = potential(&eval(&hb, lay, n_ref));
            let vp = potential(&eval(&hb, lay, &(n_ref + &d1)));
            let kv = DMatrix::from_fn(d, d, |r, c| k1.as_slice()[r * d + c]);
            let diff = max_abs(&((vp - v0) - kv));
            assert!(
                diff < 1e-14 * d as f64,
                "l={l} real={real} spinor kernel linearity diff = {diff:e}"
            );
        }
        let mut lhs = 0.0;
        let mut rhs = 0.0;
        let mut scale = 1.0_f64;
        for a in 0..d {
            for b in 0..d {
                let t1 = d1[(a, b)] * k2.as_slice()[b * d + a];
                let t2 = d2[(a, b)] * k1.as_slice()[b * d + a];
                lhs += t1.re;
                rhs += t2.re;
                scale += t1.norm() + t2.norm();
            }
        }
        assert!(
            (lhs - rhs).abs() < 1e-14 * scale,
            "l={l} real={real} spinor kernel symmetry diff = {:e} (rel = {:e})",
            (lhs - rhs).abs(),
            (lhs - rhs).abs() / scale
        );

        // 4. SU(2) spin rotation and SO(3) x SU(2) covariance for AMF.
        let w = spin_rotation(p, &mut rng);
        let base = eval(&hb, lay, &n_nc);
        let rot = eval(&hb, lay, &(&w * &n_nc * w.adjoint()));
        assert!((rot.energy - base.energy).abs() < 1e-12);
        assert!(max_abs(&(potential(&rot) - &w * potential(&base) * w.adjoint())) < 1e-12);
    }
}
