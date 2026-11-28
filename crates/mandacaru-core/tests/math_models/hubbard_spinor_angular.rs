//! `models::hubbard_spinor`: the j-resolved atomic limit built from
//! `models::spin_orbit::angular`, and the real basis of `math::angular` behind the layout.
use crate::hubbard_spinor_support;

use hubbard_spinor_support::*;
use mandacaru_math::angular;
use nalgebra::DMatrix;
use num_complex::Complex64 as C64;

/// `(P_{l+1/2}, P_{l-1/2})` from L.S: eigenvalues l/2 and -(l+1)/2.
fn j_projectors(l: usize, real: bool) -> (DMatrix<C64>, DMatrix<C64>) {
    let ls = ls_matrix(l, real);
    let d = ls.nrows();
    let one = DMatrix::<C64>::identity(d, d);
    let lf = l as f64;
    let hi = (&ls + &one * C64::new(0.5 * (lf + 1.), 0.)) * C64::new(1. / (lf + 0.5), 0.);
    let lo = &one - &hi;
    (hi, lo)
}

#[test]
fn the_j_projectors_from_the_angular_operator_are_orthogonal_projectors_of_the_right_rank() {
    for (name, l) in [("d", 2usize), ("f", 3)] {
        for real in [false, true] {
            let (hi, lo) = j_projectors(l, real);
            let d = hi.nrows();
            let one = DMatrix::<C64>::identity(d, d);
            assert!(max_abs(&(&hi * &hi - &hi)) < 1e-14 && max_abs(&(&lo * &lo - &lo)) < 1e-14);
            // Complementary, orthogonal to each other and Hermitian.
            assert!(max_abs(&(&hi + &lo - &one)) < 1e-14, "{name} real={real}");
            assert!(max_abs(&(&hi * &lo)) < 1e-14, "{name} real={real}");
            assert!(max_abs(&(&hi - hi.adjoint())) < 1e-14, "{name} real={real}");
            assert!((hi.trace().re - (2 * l + 2) as f64).abs() < 1e-13);
            assert!((lo.trace().re - (2 * l) as f64).abs() < 1e-13);
        }
    }
}

#[test]
fn the_atomic_limit_reproduces_the_exact_fractions_in_both_bases() {
    let hb = hub(1.0, 0.);
    // The occupations (j = l + 1/2, j = l - 1/2) of the atomic cases: filled, empty, half and
    // fractional shells.
    let cases = [
        (1., 0.),
        (0., 1.),
        (1., 1.),
        (0.5, 0.5),
        (1. / 3., 2. / 3.),
        (0.25, 0.75),
        (1., 0.5),
    ];
    for (name, l) in [("d", 2usize), ("f", 3)] {
        for real in [false, true] {
            let (hi, lo) = j_projectors(l, real);
            let lay = layout(l, real);
            let p = lay.width();
            let mut control_moved = false;
            for (f_hi, f_lo) in cases {
                let n = &hi * C64::new(f_hi, 0.) + &lo * C64::new(f_lo, 0.);
                let e = eval(&hb, lay, &n);
                // n has the eigenvalue f_hi on 2l + 2 states and f_lo on 2l: E_U / U_eff is
                // half the sum of lambda (1 - lambda).
                let exact = 0.5
                    * ((2 * l + 2) as f64 * f_hi * (1. - f_hi)
                        + (2 * l) as f64 * f_lo * (1. - f_lo));
                assert!(
                    (e.energy - exact).abs() < 1e-13,
                    "{name} real={real} ({f_hi}, {f_lo})"
                );
                let v = &hi * C64::new(0.5 - f_hi, 0.) + &lo * C64::new(0.5 - f_lo, 0.);
                assert!(max_abs(&(potential(&e) - v)) < 1e-13);
                let mut dropped = n.clone();
                for a in 0..p {
                    for b in 0..p {
                        dropped[(a, p + b)] = C64::default();
                        dropped[(p + a, b)] = C64::default();
                    }
                }
                control_moved |= (eval(&hb, lay, &dropped).energy - exact).abs() > 0.05;
            }
            assert!(
                control_moved,
                "a collinear model must fail some atomic case"
            );
        }
    }
}

#[test]
fn a_pure_single_state_has_no_u_energy_and_a_half_gap_in_v() {
    for (l, real) in CASES {
        let lay = layout(l, real);
        let d = lay.size();
        // The stretched state |m = l, up> is a j = l + 1/2 state in the complex basis; any
        // basis vector is a rank-1 idempotent, which is all this test needs.
        let mut n = DMatrix::<C64>::zeros(d, d);
        let k = lay.index(0, 2 * l).unwrap();
        n[(k, k)] = C64::new(1., 0.);
        let e = eval(&hub(2.0, 0.), lay, &n);
        assert!(e.energy.abs() < 1e-15);
        let v = potential(&e);
        assert!((v[(k, k)].re + 1.0).abs() < 1e-15);
        let other = lay.index(1, 0).unwrap();
        assert!((v[(other, other)].re - 1.0).abs() < 1e-15);
    }
}

#[test]
fn the_real_basis_of_angular_is_the_real_harmonic_of_math_angular() {
    // `angular` writes S_k = sum u[k, k'] Y_k' (complex Y_lm, Condon-Shortley) and
    // L.S(real) = W L.S(complex) W^dagger with W = blockdiag(conj u). The time-reversal
    // operator of the real basis is only i sigma_y K if S_k is `math::angular::cartesian`.
    let mut rng = Lcg(71);
    for l in 1..=3usize {
        let p = 2 * l + 1;
        let root = std::f64::consts::FRAC_1_SQRT_2;
        let mut u = DMatrix::<C64>::zeros(p, p);
        u[(l, l)] = C64::new(1., 0.);
        for m in 1..=l {
            let sign = if m % 2 == 0 { 1. } else { -1. };
            u[(l + m, l + m)] = C64::new(sign * root, 0.);
            u[(l + m, l - m)] = C64::new(root, 0.);
            u[(l - m, l - m)] = C64::new(0., root);
            u[(l - m, l + m)] = C64::new(0., -sign * root);
        }
        let w = DMatrix::from_fn(2 * p, 2 * p, |i, j| {
            if i / p == j / p {
                u[(i % p, j % p)].conj()
            } else {
                C64::default()
            }
        });
        // This copy of u is the one angular() uses ...
        let mapped = &w * ls_matrix(l, false) * w.adjoint();
        assert!(max_abs(&(mapped - ls_matrix(l, true))) < 1e-14, "l={l}");
        // ... and it maps the complex harmonics of math::angular onto its real ones.
        for _ in 0..6 {
            let v = [rng.next(), rng.next(), rng.next()];
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let dir = [v[0] / r, v[1] / r, v[2] / r];
            for k in 0..p {
                let from_complex: C64 = (0..p)
                    .map(|kp| u[(k, kp)] * angular::complex(l, kp as i32 - l as i32, dir))
                    .sum();
                let real = angular::cartesian(l, k as i32 - l as i32, dir);
                assert!(
                    (from_complex - C64::new(real, 0.)).norm() < 1e-12,
                    "l={l} k={k}"
                );
            }
        }
    }
}
