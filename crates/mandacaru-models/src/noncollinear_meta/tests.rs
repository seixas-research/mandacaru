use super::*;
use crate::frame_clamp::KINETIC_NOISE;

/// `f = n_up tau_up + n_dn tau_dn`: `f~ = (n tau_0 + m . T) / 2` (the quotient `q2`).
struct DensityKinetic;
/// `f = s_uu tau_up + s_dd tau_dn`: `f~ = (g + C) tau_0 / 4 + w . T / 2` (`q3`).
struct GradientKinetic;
/// `f = n_up s_uu + n_dn s_dd`: `f~ = n (g + C) / 4 + m . w / 2` (`q1`).
struct DensityGradient;

fn bilinear(x: [f64; 7], i: usize, j: usize, k: usize, l: usize) -> (f64, [f64; 7], [[f64; 7]; 7]) {
    let mut p = [0.; 7];
    let mut h = [[0.; 7]; 7];
    p[i] += x[j];
    p[j] += x[i];
    p[k] += x[l];
    p[l] += x[k];
    h[i][j] = 1.;
    h[j][i] = 1.;
    h[k][l] = 1.;
    h[l][k] = 1.;
    (x[i] * x[j] + x[k] * x[l], p, h)
}
impl MetaPoint for DensityKinetic {
    fn third(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7], [[[f64; 7]; 7]; 7])> {
        let (f, p, h) = self.hessian(x)?;
        Ok((f, p, h, [[[0.; 7]; 7]; 7]))
    }
    fn partials(&self, x: [f64; 7]) -> Result<(f64, [f64; 7])> {
        let (f, p, _) = bilinear(x, 0, 5, 1, 6);
        Ok((f, p))
    }
    fn hessian(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
        Ok(bilinear(x, 0, 5, 1, 6))
    }
}
impl MetaPoint for GradientKinetic {
    fn third(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7], [[[f64; 7]; 7]; 7])> {
        let (f, p, h) = self.hessian(x)?;
        Ok((f, p, h, [[[0.; 7]; 7]; 7]))
    }
    fn partials(&self, x: [f64; 7]) -> Result<(f64, [f64; 7])> {
        let (f, p, _) = bilinear(x, 2, 5, 4, 6);
        Ok((f, p))
    }
    fn hessian(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
        Ok(bilinear(x, 2, 5, 4, 6))
    }
}
impl MetaPoint for DensityGradient {
    fn third(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7], [[[f64; 7]; 7]; 7])> {
        let (f, p, h) = self.hessian(x)?;
        Ok((f, p, h, [[[0.; 7]; 7]; 7]))
    }
    fn partials(&self, x: [f64; 7]) -> Result<(f64, [f64; 7])> {
        let (f, p, _) = bilinear(x, 0, 2, 1, 4);
        Ok((f, p))
    }
    fn hessian(&self, x: [f64; 7]) -> Result<(f64, [f64; 7], [[f64; 7]; 7])> {
        Ok(bilinear(x, 0, 2, 1, 4))
    }
}

fn d3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A noncollinear state whose magnetization, gradient split and kinetic split scale with
/// `em`, `ew` and `et` (each from 1 down to 1e-9).
fn state(em: f64, ew: f64, et: f64) -> MetaFields {
    MetaFields {
        n: 0.3,
        m: [0.05 * em, -0.03 * em, 0.07 * em],
        grad_n: [0.11, -0.07, 0.05],
        grad_m: [
            [0.02 * ew, 0.01 * ew, -0.03 * ew],
            [-0.01 * ew, 0.04 * ew, 0.02 * ew],
            [0.03 * ew, -0.02 * ew, 0.01 * ew],
        ],
        tau: 0.42,
        t: [-0.04 * et, 0.06 * et, 0.02 * et],
    }
}

fn worst(got: &MetaPartials, want: &MetaPartials) -> f64 {
    let flat = |p: &MetaPartials| -> Vec<f64> {
        let mut v = vec![p.energy, p.n, p.tau];
        v.extend(p.m);
        v.extend(p.flux_n);
        v.extend(p.flux_m.iter().flatten());
        v.extend(p.t);
        v
    };
    let (a, b) = (flat(got), flat(want));
    let scale = b.iter().fold(0f64, |s, x| s.max(x.abs()));
    a.iter()
        .zip(&b)
        .fold(0f64, |s, (x, y)| s.max((x - y).abs()))
        / scale
}

#[test]
fn the_polynomial_models_reduce_to_their_closed_forms_at_every_decade() {
    let decades = [1., 1e-1, 1e-3, 1e-5, 1e-7, 1e-9, 0.];
    let mut largest: f64 = 0.;
    for &em in &decades {
        for &ew in &decades {
            for &et in &decades {
                let s = state(em, ew, et);
                let g = d3(s.grad_n, s.grad_n);
                let c: f64 = s.grad_m.iter().flatten().map(|v| v * v).sum();
                let w: [f64; 3] =
                    std::array::from_fn(|a| (0..3).map(|i| s.grad_n[i] * s.grad_m[i][a]).sum());
                // n_up tau_up + n_dn tau_dn
                let want = MetaPartials {
                    energy: 0.5 * (s.n * s.tau + d3(s.m, s.t)),
                    n: 0.5 * s.tau,
                    m: s.t.map(|v| 0.5 * v),
                    tau: 0.5 * s.n,
                    t: s.m.map(|v| 0.5 * v),
                    ..Default::default()
                };
                largest = largest.max(worst(&evaluate(&DensityKinetic, &s).unwrap(), &want));
                // s_uu tau_up + s_dd tau_dn
                let want = MetaPartials {
                    energy: 0.25 * (g + c) * s.tau + 0.5 * d3(w, s.t),
                    flux_n: std::array::from_fn(|i| {
                        0.5 * s.grad_n[i] * s.tau + 0.5 * d3(s.grad_m[i], s.t)
                    }),
                    flux_m: std::array::from_fn(|i| {
                        std::array::from_fn(|a| {
                            0.5 * s.grad_m[i][a] * s.tau + 0.5 * s.grad_n[i] * s.t[a]
                        })
                    }),
                    tau: 0.25 * (g + c),
                    t: w.map(|v| 0.5 * v),
                    ..Default::default()
                };
                largest = largest.max(worst(&evaluate(&GradientKinetic, &s).unwrap(), &want));
                // n_up s_uu + n_dn s_dd
                let want = MetaPartials {
                    energy: 0.25 * s.n * (g + c) + 0.5 * d3(s.m, w),
                    n: 0.25 * (g + c),
                    m: w.map(|v| 0.5 * v),
                    flux_n: std::array::from_fn(|i| {
                        0.5 * s.n * s.grad_n[i] + 0.5 * d3(s.m, s.grad_m[i])
                    }),
                    flux_m: std::array::from_fn(|i| {
                        std::array::from_fn(|a| {
                            0.5 * s.n * s.grad_m[i][a] + 0.5 * s.m[a] * s.grad_n[i]
                        })
                    }),
                    ..Default::default()
                };
                largest = largest.max(worst(&evaluate(&DensityGradient, &s).unwrap(), &want));
            }
        }
    }
    // The quotients' round-off is about 1e-16 / ratio, ratio down to `SERIES_META` (1e-4).
    assert!(largest < 1e-12, "{largest:e}");
}

/// `m = s e`, `grad m_a = e_a grad s`, `T = t e`: the unrestricted r2SCAN and its partials,
/// the transverse ones zero, for every relative sign of `s`, `grad s` and `t`.
#[test]
fn a_collinear_state_is_the_unrestricted_r2scan_with_its_partials() {
    let e = {
        let v = [0.3, -0.5, 0.81];
        let l = d3(v, v).sqrt();
        v.map(|x| x / l)
    };
    let (n, gn, tau) = (0.3, [0.11, -0.07, 0.05], 0.42);
    let mut largest: f64 = 0.;
    for &s in &[0.08, -0.08, 1e-4, -1e-4] {
        for &gsign in &[1., -1.] {
            for &t in &[0.05, -0.05, 1e-5] {
                let gs = [0.04 * gsign, 0.02, -0.03 * gsign];
                let up: [f64; 3] = std::array::from_fn(|i| 0.5 * (gn[i] + gs[i]));
                let dn: [f64; 3] = std::array::from_fn(|i| 0.5 * (gn[i] - gs[i]));
                let x = [
                    0.5 * (n + s),
                    0.5 * (n - s),
                    d3(up, up),
                    d3(up, dn),
                    d3(dn, dn),
                    0.5 * (tau + t),
                    0.5 * (tau - t),
                ];
                let (f, p) = R2scan.partials(x).unwrap();
                let flux_n: [f64; 3] = std::array::from_fn(|i| {
                    p[2] * up[i] + 0.5 * p[3] * (up[i] + dn[i]) + p[4] * dn[i]
                });
                let flux_s: [f64; 3] = std::array::from_fn(|i| {
                    p[2] * up[i] + 0.5 * p[3] * (dn[i] - up[i]) - p[4] * dn[i]
                });
                let want = MetaPartials {
                    energy: f,
                    n: 0.5 * (p[0] + p[1]),
                    m: e.map(|v| v * 0.5 * (p[0] - p[1])),
                    flux_n,
                    flux_m: std::array::from_fn(|i| e.map(|v| v * flux_s[i])),
                    tau: 0.5 * (p[5] + p[6]),
                    t: e.map(|v| v * 0.5 * (p[5] - p[6])),
                };
                let fields = MetaFields {
                    n,
                    m: e.map(|v| v * s),
                    grad_n: gn,
                    grad_m: std::array::from_fn(|i| e.map(|v| v * gs[i])),
                    tau,
                    t: e.map(|v| v * t),
                };
                largest = largest.max(worst(&evaluate(&R2scan, &fields).unwrap(), &want));
            }
        }
    }
    assert!(largest < 1e-12, "{largest:e}");
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// A global rotation of the spin vectors leaves the energy unchanged, so the torque of the
/// partials vanishes: `m x df/dm + sum_i d_i m x df/d(d_i m) + T x df/dT = 0`.
#[test]
fn the_torque_of_the_partials_vanishes_on_noncollinear_states() {
    let mut largest: f64 = 0.;
    for &(em, ew, et) in &[
        (1., 1., 1.),
        (1e-3, 1., 1.),
        (1., 1e-4, 1e-2),
        (1e-6, 1e-6, 1e-6),
        (0.5, 2., 0.3),
    ] {
        let s = state(em, ew, et);
        let p = evaluate(&R2scan, &s).unwrap();
        let mut torque = cross(s.m, p.m);
        for i in 0..3 {
            let c = cross(s.grad_m[i], p.flux_m[i]);
            for a in 0..3 {
                torque[a] += c[a];
            }
        }
        let c = cross(s.t, p.t);
        let scale =
            p.m.iter()
                .chain(p.t.iter())
                .chain(p.flux_m.iter().flatten())
                .fold(0f64, |x, v| x.max(v.abs()));
        for a in 0..3 {
            torque[a] += c[a];
        }
        largest = largest.max(torque.iter().fold(0f64, |x, v| x.max(v.abs())) / scale.max(1e-300));
    }
    assert!(largest < 1e-12, "{largest:e}");
}

/// The closed-form second partials of the three models (cubic polynomials of the fields).
fn closed_hessians(s: &MetaFields) -> [[[f64; K]; K]; 3] {
    let x = s.to_array();
    let (n, gn, gm, tau, m, t) = (0, 4, 7, 16, 1, 17);
    let mut h = [[[0.; K]; K]; 3];
    let mut set = |which: usize, i: usize, j: usize, v: f64| {
        h[which][i][j] += v;
        if i != j {
            h[which][j][i] += v;
        }
    };
    // (n tau_0 + m . T) / 2
    set(0, n, tau, 0.5);
    for a in 0..3 {
        set(0, m + a, t + a, 0.5);
    }
    // (g + C) tau_0 / 4 + w . T / 2,  w_a = sum_i d_i n d_i m_a
    for i in 0..3 {
        set(1, gn + i, gn + i, 0.5 * x[tau]);
        set(1, gn + i, tau, 0.5 * x[gn + i]);
        for a in 0..3 {
            let gma = gm + 3 * i + a;
            set(1, gma, gma, 0.5 * x[tau]);
            set(1, gma, tau, 0.5 * x[gma]);
            set(1, gn + i, gma, 0.5 * x[t + a]);
            set(1, gn + i, t + a, 0.5 * x[gma]);
            set(1, gma, t + a, 0.5 * x[gn + i]);
        }
    }
    // n (g + C) / 4 + m . w / 2
    for i in 0..3 {
        set(2, n, gn + i, 0.5 * x[gn + i]);
        set(2, gn + i, gn + i, 0.5 * x[n]);
        for a in 0..3 {
            let gma = gm + 3 * i + a;
            set(2, n, gma, 0.5 * x[gma]);
            set(2, gma, gma, 0.5 * x[n]);
            set(2, m + a, gn + i, 0.5 * x[gma]);
            set(2, m + a, gma, 0.5 * x[gn + i]);
            set(2, gn + i, gma, 0.5 * x[m + a]);
        }
    }
    h
}

/// The kernel of the models is their closed-form Hessian at every decade of `mu`, `omega`,
/// `|T|`, an unpolarized point (the shifted mean) included.
#[test]
fn the_kernel_of_the_models_is_their_closed_form_hessian() {
    let decades = [1., 1e-3, 1e-7, 1e-9, 0.];
    let mut largest: f64 = 0.;
    for &em in &decades {
        for &ew in &decades {
            for &et in &decades {
                let s = state(em, ew, et);
                let want = closed_hessians(&s);
                let got = [
                    hessian(&DensityKinetic, &s).unwrap(),
                    hessian(&GradientKinetic, &s).unwrap(),
                    hessian(&DensityGradient, &s).unwrap(),
                ];
                for which in 0..3 {
                    let scale = want[which]
                        .iter()
                        .flatten()
                        .fold(0f64, |a, v| a.max(v.abs()));
                    for i in 0..K {
                        for j in 0..K {
                            largest =
                                largest.max((got[which][i][j] - want[which][i][j]).abs() / scale);
                        }
                    }
                }
            }
        }
    }
    // The second partials that carry `1 / omega` (the slopes of `w^`, `A_omega / omega`) come
    // from branch values good to round-off: about `1e-16 / omega~` (3.5e-9 at `omega~` 1e-7),
    // the band the gradient layer's kernel has as well.
    assert!(largest < 1e-8, "{largest:e}");
}

/// A global rotation of the spin vectors only rotates the partials, so the kernel applied to
/// the change of an infinitesimal rotation about `a` is `a x` the spin partials (and leaves the
/// scalar partials): an exact identity of the second partials, on noncollinear r2SCAN states.
#[test]
fn the_kernel_turns_the_partials_with_a_rotation_of_the_spins() {
    let axis = [0.3, -0.7, 0.5];
    let mut largest: f64 = 0.;
    for &(em, ew, et) in &[(1., 1., 1.), (0.5, 2., 0.3), (1e-2, 1., 1.)] {
        let s = state(em, ew, et);
        let p = evaluate(&R2scan, &s).unwrap();
        let h = hessian(&R2scan, &s).unwrap();
        let turned = MetaFields {
            n: 0.,
            m: cross(axis, s.m),
            grad_n: [0.; 3],
            grad_m: std::array::from_fn(|i| cross(axis, s.grad_m[i])),
            tau: 0.,
            t: cross(axis, s.t),
        }
        .to_array();
        let got: [f64; K] = std::array::from_fn(|i| (0..K).map(|j| h[i][j] * turned[j]).sum());
        let want = MetaPartials {
            energy: 0.,
            n: 0.,
            m: cross(axis, p.m),
            flux_n: [0.; 3],
            flux_m: std::array::from_fn(|i| cross(axis, p.flux_m[i])),
            tau: 0.,
            t: cross(axis, p.t),
        }
        .to_array();
        let scale = want.iter().fold(0f64, |a, v| a.max(v.abs()));
        for i in 0..K {
            largest = largest.max((got[i] - want[i]).abs() / scale);
        }
    }
    assert!(largest < 1e-10, "{largest:e}");
}

/// The kernel on the collinear directions of a collinear state (`m = s e`, `grad m = e grad s`,
/// `T = t e`) is the unrestricted r2SCAN's Hessian in `(n, s, grad n, grad s, tau_0, t)` by the
/// chain rule, for every relative sign of `s`, `grad s` and `t`, an iso-orbital minority included.
#[test]
fn the_kernel_of_a_collinear_state_is_the_unrestricted_hessian() {
    let e = {
        let v = [0.3, -0.5, 0.81];
        let l = d3(v, v).sqrt();
        v.map(|x| x / l)
    };
    // The collinear variables in the twenty quantities, and in the point function's arguments.
    let lift_dir = |v: usize| -> [f64; K] {
        let mut d = [0.; K];
        match v {
            0 => d[0] = 1.,
            1 => (0..3).for_each(|a| d[1 + a] = e[a]),
            2..=4 => d[4 + v - 2] = 1.,
            5..=7 => (0..3).for_each(|a| d[7 + 3 * (v - 5) + a] = e[a]),
            8 => d[16] = 1.,
            _ => (0..3).for_each(|a| d[17 + a] = e[a]),
        }
        d
    };
    let mut largest: f64 = 0.;
    for &(s, gsign, t, tau) in &[
        (0.08, 1., 0.05, 0.42),
        (-0.08, -1., 0.05, 0.42),
        (0.08, 1., -0.05, 0.42),
        (0.1, 1., 0.0, 0.0),
    ] {
        let (n, gn) = (0.3, [0.11, -0.07, 0.05]);
        let gs = [0.04 * gsign, 0.02, -0.03 * gsign];
        let up: [f64; 3] = std::array::from_fn(|i| 0.5 * (gn[i] + gs[i]));
        let dn: [f64; 3] = std::array::from_fn(|i| 0.5 * (gn[i] - gs[i]));
        // tau = 0: an iso-orbital minority is replaced by its von Weizsaecker value.
        let (tau, t) = if tau == 0. {
            let (nu, nd) = (0.5 * (n + s), 0.5 * (n - s));
            let (tu, td) = (d3(up, up) / (8. * nu) + 0.05, d3(dn, dn) / (8. * nd));
            (tu + td, tu - td)
        } else {
            (tau, t)
        };
        let x = [
            0.5 * (n + s),
            0.5 * (n - s),
            d3(up, up),
            d3(up, dn),
            d3(dn, dn),
            0.5 * (tau + t),
            0.5 * (tau - t),
        ];
        let (_, p, h) = R2scan.hessian(x).unwrap();
        // d x / d (n, s, gn, gs, tau, t) and the second partials of the contractions.
        let mut jac = [[0.; 7]; 10];
        jac[0][0] = 0.5;
        jac[0][1] = 0.5;
        jac[1][0] = 0.5;
        jac[1][1] = -0.5;
        for i in 0..3 {
            jac[2 + i][2] = up[i];
            jac[2 + i][3] = 0.5 * (up[i] + dn[i]);
            jac[2 + i][4] = dn[i];
            jac[5 + i][2] = up[i];
            jac[5 + i][3] = 0.5 * (dn[i] - up[i]);
            jac[5 + i][4] = -dn[i];
        }
        jac[8][5] = 0.5;
        jac[8][6] = 0.5;
        jac[9][5] = 0.5;
        jac[9][6] = -0.5;
        let mut want = [[0.; 10]; 10];
        for u in 0..10 {
            for v in 0..10 {
                for j in 0..7 {
                    for k in 0..7 {
                        want[u][v] += h[j][k] * jac[u][j] * jac[v][k];
                    }
                }
            }
        }
        // s_uu = |gn + gs|^2 / 4, s_ud = (|gn|^2 - |gs|^2) / 4, s_dd = |gn - gs|^2 / 4.
        for i in 0..3 {
            let (gn_i, gs_i) = (2 + i, 5 + i);
            want[gn_i][gn_i] += 0.5 * (p[2] + p[3] + p[4]);
            want[gs_i][gs_i] += 0.5 * (p[2] - p[3] + p[4]);
            want[gn_i][gs_i] += 0.5 * (p[2] - p[4]);
            want[gs_i][gn_i] += 0.5 * (p[2] - p[4]);
        }
        let fields = MetaFields {
            n,
            m: e.map(|v| v * s),
            grad_n: gn,
            grad_m: std::array::from_fn(|i| e.map(|v| v * gs[i])),
            tau,
            t: e.map(|v| v * t),
        };
        let got = hessian(&R2scan, &fields).unwrap();
        let scale = want.iter().flatten().fold(0f64, |a, v| a.max(v.abs()));
        for u in 0..10 {
            for v in 0..10 {
                let (du, dv) = (lift_dir(u), lift_dir(v));
                let mut value = 0.;
                for i in 0..K {
                    for j in 0..K {
                        value += du[i] * got[i][j] * dv[j];
                    }
                }
                largest = largest.max((value - want[u][v]).abs() / scale);
            }
        }
    }
    assert!(largest < 1e-10, "{largest:e}");
}

/// A kinetic frame density that rounds to a tiny negative number is round-off of a nonnegative
/// quantity: the clamp sets it to zero and keeps its slopes, as it does for a tiny positive one.
/// A clearly negative one is cut off with its slopes, as before.
#[test]
fn a_kinetic_clamp_keeps_its_slopes_within_round_off_of_zero() {
    let at = |v: f64| {
        let mut d = D::<f64>::c(v);
        d.d[16] = 0.5;
        d.d[17] = -0.25;
        d
    };
    let band = KINETIC_NOISE * 7e-3;
    // Round-off below zero (relative -1e-17 of the 7e-3 it is a difference of): zero value, the
    // slopes and the indicator of the positive side.
    let (tiny, kept) = at(-1e-17 * 7e-3).clamp_kinetic(band);
    let (above, above_kept) = at(1e-17 * 7e-3).clamp_kinetic(band);
    assert_eq!((tiny.v, kept), (0., 1.));
    assert_eq!(tiny.d, above.d);
    assert_eq!(above_kept, 1.);
    // The band is a statement about round-off: below it the value is cut off with its slopes.
    let (cut, cut_kept) = at(-1e-3 * 7e-3).clamp_kinetic(band);
    assert_eq!((cut.v, cut.d, cut_kept), (0., [0.; K], 0.));
    // A band of width zero is the plain clamp.
    let (plain, plain_kept) = at(-1e-17 * 7e-3).clamp_kinetic(0.);
    assert_eq!((plain.v, plain.d, plain_kept), (0., [0.; K], 0.));
}

/// A fully polarized state whose minority frame density is zero (`|m| = n`): the potentials of
/// `n` and of `m` are the same for `|m|` a rounding above `n` (a tiny negative minority density)
/// as for one a rounding below it, and the minority density stays in them (`f = n_up tau_up +
/// n_dn tau_dn` gives `v_n = (tau_up + tau_dn) / 2`, `v_m = (tau_up - tau_dn) / 2` with `T` along
/// `m`). A minority density that is clearly negative (`|m|` above `n` by `1e-3` of it) is still
/// cut off, with its slopes.
#[test]
fn the_potentials_of_n_and_m_do_not_depend_on_the_sign_of_a_rounding() {
    let e = [0., 0., 1.];
    let (n, tau, abs_t) = (0.3, 0.42, 0.2);
    let gn = [0.11, -0.07, 0.05];
    let potentials = |magnitude: f64| {
        let fields = MetaFields {
            n,
            m: e.map(|v| v * magnitude),
            grad_n: gn,
            grad_m: std::array::from_fn(|i| e.map(|v| v * gn[i])),
            tau,
            t: e.map(|v| v * abs_t),
        };
        let p = evaluate(&DensityKinetic, &fields).unwrap();
        (p.n, p.m[2])
    };
    let ulp = |k: i64| f64::from_bits((n.to_bits() as i64 + k) as u64);
    let (want_n, want_m) = (0.5 * tau, 0.5 * abs_t);
    for k in [-3, -2, -1, 0, 1, 2, 3] {
        let (v_n, v_m) = potentials(ulp(k));
        assert!((v_n - want_n).abs() < 1e-12, "{k} ulp: v_n {v_n:e}");
        assert!((v_m - want_m).abs() < 1e-12, "{k} ulp: v_m {v_m:e}");
    }
    let (cut_n, cut_m) = potentials(n * (1. + 1e-3));
    assert!(
        (cut_n - want_n).abs() > 1e-2 && (cut_m - want_m).abs() > 1e-2,
        "cut: v_n {cut_n}, v_m {cut_m}"
    );
}

/// A fully polarized state whose minority frame kinetic density is zero (`|T| = tau_0`, the
/// minority channel of one orbital at a stationary point): the potential of `tau` is the same
/// for `|T|` a rounding above `tau_0` (a tiny negative minority density) as for one a rounding
/// below it. A minority density that is clearly negative (`|T|` above `tau_0` by `2e-3` of it) is
/// still cut off: the minority density drops out of the potential of `tau`.
#[test]
fn the_potential_of_tau_does_not_depend_on_the_sign_of_a_rounding() {
    let e = [0., 0., 1.];
    let (n, s, tau) = (0.3, 0.08, 0.42);
    let gn = [0.11, -0.07, 0.05];
    let gs = [0.04, 0.02, -0.03];
    let potential = |abs_t: f64| {
        let fields = MetaFields {
            n,
            m: e.map(|v| v * s),
            grad_n: gn,
            grad_m: std::array::from_fn(|i| e.map(|v| v * gs[i])),
            tau,
            t: e.map(|v| v * abs_t),
        };
        evaluate(&DensityKinetic, &fields).unwrap().tau
    };
    let ulp = |k: i64| f64::from_bits((tau.to_bits() as i64 + k) as u64);
    let (below, above) = (potential(ulp(-2)), potential(ulp(2)));
    // `f = n_up tau_up + n_dn tau_dn` with `T` along `m`: both densities enter, `n / 2`.
    assert!((below - 0.5 * n).abs() < 1e-14, "{below:e}");
    assert!((above - below).abs() < 1e-14, "{:e}", above - below);
    // The minority density of the cut-off side is `(n - m) / 2`: only the majority is left.
    let cut = potential(tau * (1. + 2e-3));
    assert!((cut - 0.5 * 0.5 * (n + s)).abs() < 1e-14, "{cut:e}");
}

/// The float32 r2SCAN of a fully polarized point holds float64's slopes: the empty channel's
/// density slope comes from `1 - z`, which float32 formed by cancellation at float64's
/// polarization gap (`1 - (1 - 1e-12)`, 0.0205 against 10.68 before `xc::spin_split`).
#[test]
fn a_float32_fully_polarized_point_keeps_the_empty_channel_slope() {
    let x = [0.3, 0., 0.08, 0., 0., 0.42, 0.];
    let (_, want) = <R2scan as MetaPoint<f64>>::partials(&R2scan, x).unwrap();
    let (_, got) = <R2scan as MetaPoint<f32>>::partials(&R2scan, x.map(|v| v as f32)).unwrap();
    for k in 0..7 {
        let d = (f64::from(got[k]) - want[k]).abs();
        assert!(
            d <= 1e-4 * want[k].abs().max(1.),
            "partial {k}: {} against {}",
            got[k],
            want[k]
        );
    }
}

/// The float32 lifted kernel of a fully polarized spinor state matches float64 where float32's
/// rounding of `tau_0`, `T` and the magnetization's gradient is the size of the quantity itself
/// (fields of the H2+ r2SCAN reference): at the bond midpoint (`tau_0 = |T| ~ 2e-9`, rounding,
/// the transverse gradient a rounding), at the n = 0.19 points (`|T| ~ 1e-4` against a kinetic
/// scale near 0.1) and at a far-tail point (n = 1e-9, where the forward chain overflows float32),
/// which runs finite down to n = 1e-20.
#[test]
fn the_float32_kernel_of_a_fully_polarized_spinor_state_holds_float64s() {
    let midpoint: [f32; 20] = [
        0.15502393,
        0.,
        0.,
        0.15502393,
        7.846132e-8,
        -7.5735485e-8,
        1.4528632e-6,
        0.,
        0.,
        7.846132e-8,
        0.,
        0.,
        -7.5735485e-8,
        0.,
        0.,
        1.4528632e-6,
        2.0870299e-9,
        0.,
        0.,
        2.0870299e-9,
    ];
    let bond: [f32; 20] = [
        0.19178653,
        0.,
        0.,
        0.19178653,
        1.3851756e-7,
        -6.7894064e-8,
        0.013488777,
        0.,
        0.,
        1.3851756e-7,
        0.,
        0.,
        -6.7894064e-8,
        0.,
        0.,
        0.013488777,
        0.00011858303,
        0.,
        0.,
        0.00011858303,
    ];
    let tail: [f32; 20] = [
        1.0582798e-9,
        0.,
        0.,
        1.0582798e-9,
        -3.4705085e-9,
        -3.4705052e-9,
        -4.9764535e-9,
        0.,
        0.,
        -3.4705085e-9,
        0.,
        0.,
        -3.4705052e-9,
        0.,
        0.,
        -4.9764535e-9,
        5.770425e-9,
        0.,
        0.,
        5.770425e-9,
    ];
    // (point, entries, relative bound): the midpoint's transverse gradient curvatures (float32
    // took the corner quotient of a rounding, -3.5e-2 against -1.8e-2), the n = 0.19 transverse
    // kinetic curvature, the far tail's kinetic block (not finite before).
    let cases: [(&[f32; 20], &[(usize, usize)], f64); 3] = [
        (
            &midpoint,
            &[(7, 7), (8, 8), (13, 13), (14, 14), (1, 17), (19, 19)],
            1e-3,
        ),
        (
            &bond,
            &[(17, 17), (18, 18), (16, 16), (19, 19), (1, 17)],
            1e-3,
        ),
        (&tail, &[(16, 16), (16, 19), (19, 19)], 1e-3),
    ];
    // Deeper in the same tail (the density scaled by 1e-1 to 1e-11, the gradients by its 4/3
    // power, the kinetic densities by its 5/3 power) the float32 kernel is finite and runs.
    for k in 1..12 {
        let scale = 10f32.powi(-k);
        let deep: [f32; 20] = std::array::from_fn(|i| match i {
            0..=3 => tail[i] * scale,
            4..=15 => tail[i] * scale.powf(4. / 3.),
            _ => tail[i] * scale.powf(5. / 3.),
        });
        let h = hessian(&R2scan, &MetaFields::<f32>::from_array(deep))
            .unwrap_or_else(|e| panic!("n {:e}: {e}", deep[0]));
        assert!(h.iter().flatten().all(|v| v.is_finite()), "n {:e}", deep[0]);
    }
    for (p, entries, bound) in cases {
        let h32 = hessian(&R2scan, &MetaFields::<f32>::from_array(*p)).unwrap();
        let h64 = hessian(&R2scan, &MetaFields::<f64>::from_array(p.map(f64::from))).unwrap();
        for &(i, j) in entries {
            let (got, want) = (f64::from(h32[i][j]), h64[i][j]);
            assert!(
                (got - want).abs() <= bound * want.abs(),
                "n {:e} ({i},{j}): {got:e} against {want:e}",
                p[0]
            );
        }
    }
}

/// The second change of a collinear magnetized point along its own axis is the unrestricted
/// r2SCAN's third derivative: the two spin channels along the curve, by the chain rule. Down to a
/// minority density of 1e-3 of the charge, where the functional's derivatives change on a scale
/// that a difference of the kernel does not resolve.
#[test]
fn the_second_change_of_a_collinear_state_is_the_unrestricted_third_derivative() {
    let e = {
        let v = [0.3, -0.5, 0.81];
        let l = d3(v, v).sqrt();
        v.map(|x| x / l)
    };
    let (n, gn, tau) = (0.3, [0.11, -0.07, 0.05], 0.12);
    let (dn, dgn, dtau) = (0.013, [-0.02, 0.01, 0.03], 0.017);
    let (ds, dgs, dt) = (-0.008, [0.012, 0.02, -0.01], 0.004);
    let along = |v: f64| e.map(|x| x * v);
    for minority in [0.3, 0.03, 1e-3] {
        let s = n * (1. - 2. * minority);
        let gs = gn.map(|v| v * (1. - 2. * minority) + 0.01 * minority);
        let t = tau * (1. - 2.5 * minority);
        let fields = MetaFields {
            n,
            m: along(s),
            grad_n: gn,
            grad_m: std::array::from_fn(|i| along(gs[i])),
            tau,
            t: along(t),
        };
        let change = MetaFields {
            n: dn,
            m: along(ds),
            grad_n: dgn,
            grad_m: std::array::from_fn(|i| along(dgs[i])),
            tau: dtau,
            t: along(dt),
        };
        let signs = [1., -1.];
        let g: [[f64; 3]; 2] = signs.map(|x| std::array::from_fn(|i| 0.5 * (gn[i] + x * gs[i])));
        let c: [[f64; 3]; 2] = signs.map(|x| std::array::from_fn(|i| 0.5 * (dgn[i] + x * dgs[i])));
        let mut curve = [[0.; 3]; 7];
        for (i, x) in signs.into_iter().enumerate() {
            curve[i] = [0.5 * (n + x * s), 0.5 * (dn + x * ds), 0.];
            curve[5 + i] = [0.5 * (tau + x * t), 0.5 * (dtau + x * dt), 0.];
        }
        curve[2] = [d3(g[0], g[0]), 2. * d3(g[0], c[0]), d3(c[0], c[0])];
        curve[3] = [
            d3(g[0], g[1]),
            d3(g[0], c[1]) + d3(c[0], g[1]),
            d3(c[0], c[1]),
        ];
        curve[4] = [d3(g[1], g[1]), 2. * d3(g[1], c[1]), d3(c[1], c[1])];
        let r = R2scan.curve(curve).unwrap();
        let flux: [[f64; 3]; 2] = std::array::from_fn(|spin| {
            let own = [2, 4][spin];
            std::array::from_fn(|i| {
                2. * (r[own][2] * g[spin][i] + r[own][1] * c[spin][i])
                    + r[3][2] * g[1 - spin][i]
                    + r[3][1] * c[1 - spin][i]
            })
        });
        let want = MetaPartials {
            energy: 0.,
            n: 0.5 * (r[0][2] + r[1][2]),
            m: along(0.5 * (r[0][2] - r[1][2])),
            flux_n: std::array::from_fn(|i| 0.5 * (flux[0][i] + flux[1][i])),
            flux_m: std::array::from_fn(|i| along(0.5 * (flux[0][i] - flux[1][i]))),
            tau: 0.5 * (r[5][2] + r[6][2]),
            t: along(0.5 * (r[5][2] - r[6][2])),
        };
        let got = second_change_on_series(&R2scan, &fields, &change, [0.; 4]).unwrap();
        let miss = worst(&got, &want);
        eprintln!("minority {minority:e}: float64 {miss:.2e}");
        assert!(miss < 1e-9, "minority {minority:e}: {miss:e}");
    }
}

#[test]
fn a_fully_polarized_spin_flip_has_a_symmetric_third_derivative_in_every_direction() {
    // `T(y, y, d)` from the change `y` dotted with `d` equals `T(y, d, y)` from the changes
    // `y + d` and `y - d` dotted with `y`, for a spin flip `y` and a change `d` that keeps full
    // polarization; neither depends on the direction of the moment. The series takes its fourth
    // partials by a difference, which leaves 2e-4; without the empty channel's slopes the two
    // sides differ by more than half.
    let f = R2scanRelativistic(false);
    for (n, g) in [(1e-4, [3e-4, 2e-4, 1e-4]), (0.3, [0.02, 0.01, 0.3])] {
        let tau = 1.5 * g.iter().map(|v: &f64| v * v).sum::<f64>() / (8. * n);
        let mut values = vec![];
        for direction in [[0., 0., 1.], [0.3, -0.5, 0.8], [1., 1., 1.]] {
            let size = direction.iter().map(|v: &f64| v * v).sum::<f64>().sqrt();
            let e: [f64; 3] = direction.map(|v| v / size);
            let across = [e[2], 0., -e[0]];
            let width = across.iter().map(|v| v * v).sum::<f64>().sqrt();
            let a = across.map(|v| v / width);
            let (mut x, mut y, mut d) = ([0.; K], [0.; K], [0.; K]);
            (x[0], x[16]) = (n, tau);
            (d[0], d[16]) = (0.2 * n, 0.3 * tau);
            for c in 0..3 {
                (x[1 + c], x[4 + c], x[17 + c]) = (n * e[c], g[c], tau * e[c]);
                (y[1 + c], y[17 + c]) = (0.4 * n * a[c], 0.3 * tau * a[c]);
                (d[1 + c], d[4 + c], d[17 + c]) = (d[0] * e[c], 0.1 * g[c], d[16] * e[c]);
                for i in 0..3 {
                    (x[7 + 3 * i + c], d[7 + 3 * i + c]) = (g[i] * e[c], 0.1 * g[i] * e[c]);
                    y[7 + 3 * i + c] = 0.2 * g[i] * a[c];
                }
            }
            let change = |v: [f64; K]| {
                let (at, v) = (MetaFields::from_array(x), MetaFields::from_array(v));
                second_change_on_series(&f, &at, &v, [0.; 4])
                    .unwrap()
                    .to_array()
            };
            let dot = |u: [f64; K], v: [f64; K]| (0..K).map(|i| u[i] * v[i]).sum::<f64>();
            let direct = dot(change(y), d);
            let plus = change(std::array::from_fn(|i| y[i] + d[i]));
            let minus = change(std::array::from_fn(|i| y[i] - d[i]));
            let mixed = 0.25 * (dot(plus, y) - dot(minus, y));
            assert!(
                (direct - mixed).abs() < 1e-2 * direct.abs(),
                "n {n:e} {direction:?}: {direct:e} {mixed:e}"
            );
            values.push(direct);
        }
        for value in &values {
            assert!(
                (value - values[0]).abs() < 1e-2 * values[0].abs(),
                "{values:?}"
            );
        }
    }
}
