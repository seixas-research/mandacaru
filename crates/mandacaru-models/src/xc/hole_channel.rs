//! The hole model of one spin channel as a Taylor tensor in `(rho, sigma)`.
//!
//! The excited-state gradient asks for the hole's partials along many curves of the same grid
//! point (every direction of the Lagrangian): the expression, its quadrature and its tangent
//! arithmetic are the cost of each. The function `D(rho, sigma) = hole(0) - fraction hole(omega)`
//! of a point does not depend on the curve, so its Taylor tensor to the order the arithmetic holds
//! is formed once (memoized on the point: a pure function of its key) and every curve takes the
//! polynomial in its own arithmetic, whatever its nest of tangent slots.
//!
//! The tensor is read from the hole's power series along five directions of the plane (series
//! arithmetic of [`Series`], the screened quadrature through [`super::hole_series`]): the degree
//! `n` part of the series along a direction `u` is the homogeneous polynomial `sum c_ij u^i u^j`
//! of the tensor, and five directions fix its coefficients (a Vandermonde system per degree).
use super::hole_series::Plain;
use super::hybrid::{hole_exchange_in, Quadrature};
use super::series::Series;
use super::*;
use std::cell::RefCell;
use std::collections::HashMap;

const ENTRIES: usize = 15;
const MEMO_LIMIT: usize = 1 << 18;
type Key = (u64, u64, u64, u64, u8);

/// The memo of a plain arithmetic: its tensors by point.
pub(super) trait Channel: Plain {
    fn channel_memo<R>(f: impl FnOnce(&mut HashMap<Key, [Self; ENTRIES]>) -> R) -> R;
}
macro_rules! channel {
    ($t:ty) => {
        impl Channel for $t {
            fn channel_memo<R>(f: impl FnOnce(&mut HashMap<Key, [$t; ENTRIES]>) -> R) -> R {
                thread_local! {
                    static MEMO: RefCell<HashMap<Key, [$t; ENTRIES]>> = RefCell::new(HashMap::new());
                }
                MEMO.with(|m| f(&mut m.borrow_mut()))
            }
        }
    };
}
channel!(f64);
channel!(f32);

/// The position of the `(i, j)` coefficient of the polynomial, `i + j <= 4`.
const fn index(i: usize, j: usize) -> usize {
    5 * i - i * i.saturating_sub(1) / 2 + j
}

/// Solves the Vandermonde system `sum_j x_j s_k^j = g_k` for the five nodes `s_k`.
fn solve<B: Plain>(nodes: &[f64; 5], rows: usize, g: &[B; 5]) -> [B; 5] {
    // Gaussian elimination with partial pivoting on the (rows x rows) leading system, the nodes
    // `s_0 .. s_{rows - 1}` being distinct.
    let mut a = [[B::constant(0.); 6]; 5];
    for k in 0..rows {
        for j in 0..rows {
            a[k][j] = B::constant(nodes[k].powi(j as i32));
        }
        a[k][rows] = g[k];
    }
    for c in 0..rows {
        let mut best = c;
        for r in c + 1..rows {
            if a[r][c].re().abs() > a[best][c].re().abs() {
                best = r;
            }
        }
        a.swap(c, best);
        for r in c + 1..rows {
            let f = a[r][c] / a[c][c];
            for j in c..=rows {
                a[r][j] = a[r][j] - f * a[c][j];
            }
        }
    }
    let mut x = [B::constant(0.); 5];
    for r in (0..rows).rev() {
        let mut s = a[r][rows];
        for j in r + 1..rows {
            s = s - a[r][j] * x[j];
        }
        x[r] = s / a[r][r];
    }
    x
}

/// The size of the change of `sigma` the polynomial counts in: `sigma` itself, or a thousandth of
/// the reduced-gradient scale `rho^(8/3)` where it is nearly zero (the choice only conditions the
/// tensor: the polynomial is the same in any positive scale).
fn sigma_scale<B: Scalar>(rho0: f64, sigma0: f64) -> B {
    let floor = B::constant(1e-3) * B::constant(rho0).powf(8. / 3.);
    if B::constant(sigma0).re() > floor.re() {
        B::constant(sigma0)
    } else {
        floor
    }
}

fn tensor<B: Channel>(
    rho0: f64,
    sigma0: f64,
    omega: f64,
    fraction: f64,
    order: usize,
) -> Result<[B; ENTRIES]> {
    let key = (
        rho0.to_bits(),
        sigma0.to_bits(),
        omega.to_bits(),
        fraction.to_bits(),
        order as u8,
    );
    if let Some(found) = B::channel_memo(|m| m.get(&key).copied()) {
        return Ok(found);
    }
    // The scale of the sigma direction keeps the system conditioned: sigma's own size, or a
    // fraction of the reduced-gradient scale `rho^(8/3)` where it is nearly zero.
    let (r0, s0) = (B::constant(rho0), B::constant(sigma0));
    let scale_s = sigma_scale::<B>(rho0, sigma0);
    let nodes = [-2., -1., 0., 1., 2.];
    let mut series = [[B::constant(0.); 5]; 5];
    for (k, s) in nodes.iter().enumerate() {
        let var = |c0: B, c1: B| {
            let mut c = [B::constant(0.); 5];
            c[0] = c0;
            c[1] = c1;
            Jet::<Series<B>, 0> {
                v: Series::from_coefficients(c),
                d: [],
            }
        };
        let rho = var(r0, r0);
        let sigma = var(s0, B::constant(*s) * scale_s);
        let mut h = hole_exchange_in(rho, sigma, 0., Quadrature::Direct)?;
        if fraction != 0. {
            h = h - fraction * hole_exchange_in(rho, sigma, omega, Quadrature::Series(order))?;
        }
        series[k] = h.v.coefficients();
    }
    let mut out = [B::constant(0.); ENTRIES];
    for n in 0..=order {
        let g: [B; 5] = std::array::from_fn(|k| series[k][n]);
        let x = solve::<B>(&nodes, n + 1, &g);
        // `x_j = c_{n-j, j} rho0^(n-j) scale_s^j`: the coefficient of the polynomial in the
        // changes `(rho - rho0) / rho0` and `(sigma - sigma0) / scale_s`, of the size of the
        // hole itself (the coefficients in the changes themselves leave the range of single
        // precision at a thin density: `rho^-4` against `(rho - rho0)^4`).
        for (j, xj) in x.iter().enumerate().take(n + 1) {
            out[index(n - j, j)] = *xj;
        }
    }
    B::channel_memo(|m| {
        if m.len() >= MEMO_LIMIT {
            m.clear();
        }
        m.insert(key, out);
    });
    Ok(out)
}

/// `hole(0) - fraction hole(omega)` of one spin channel carried on the seven tangent slots, from
/// the Taylor tensor of the point as a polynomial in the arithmetic of the channel's arguments,
/// to the total `order` the arithmetic holds (`fraction = 0`: the hole at zero screening alone).
pub(super) fn hole_difference<S: Scalar>(
    rho: Jet<S>,
    sigma: Jet<S>,
    omega: f64,
    fraction: f64,
    order: usize,
) -> Result<Jet<S>> {
    let order = order.min(4);
    let (rho0, sigma0) = (rho.re(), sigma.re());
    // The tensor and the inverse scales of the changes, in the plain arithmetic of the curve's
    // (`f32` for single precision), handed over as the constants of the polynomial.
    fn prepare<B: Channel>(
        (rho0, sigma0, omega, fraction, order): (f64, f64, f64, f64, usize),
    ) -> Result<([f64; ENTRIES], f64, f64)> {
        let table = tensor::<B>(rho0, sigma0, omega, fraction, order)?;
        let one = B::constant(1.);
        Ok((
            table.map(|x| x.re()),
            (one / B::constant(rho0)).re(),
            (one / sigma_scale::<B>(rho0, sigma0)).re(),
        ))
    }
    let arguments = (rho0, sigma0, omega, fraction, order);
    let (table, inverse_rho, inverse_sigma) = if S::ROUNDING > 1e-10 {
        prepare::<f32>(arguments)?
    } else {
        prepare::<f64>(arguments)?
    };
    let dr = (Jet::<S, 2>::variable(rho.v, 0) - Jet::c(rho0)) * Jet::c(inverse_rho);
    let ds = (Jet::<S, 2>::variable(sigma.v, 1) - Jet::c(sigma0)) * Jet::c(inverse_sigma);
    let mut dr_power = [Jet::c(1.); 5];
    let mut ds_power = [Jet::c(1.); 5];
    for k in 1..5 {
        dr_power[k] = dr_power[k - 1] * dr;
        ds_power[k] = ds_power[k - 1] * ds;
    }
    let mut e = Jet::<S, 2>::c(0.);
    for i in 0..=order {
        for j in 0..=(order - i) {
            let c = S::constant(table[index(i, j)]);
            let m = dr_power[i] * ds_power[j];
            e = e + Jet {
                v: c * m.v,
                d: m.d.map(|x| c * x),
            };
        }
    }
    Ok(Jet {
        v: e.v,
        d: std::array::from_fn(|k| e.d[0] * rho.d[k] + e.d[1] * sigma.d[k]),
    })
}
