//! Shell-grouped simultaneous `(value, gradient)` evaluation for atom-centered orbitals.
//!
//! All `2l + 1` orbitals sharing an atom center, angular momentum `l`, and radial table evaluate
//! the radial spline once per `(point, atom, translation)` and combine it with real solid-harmonic
//! values and gradients computed in one branchless real-arithmetic pass up to `max_l` (no
//! `Complex::powu`, no `powi`, and no duplicate value/gradient spline lookups).
use super::{center_limit, Orbital, Radial, RadialMemo};
use mandacaru_math::Real;
use std::f64::consts::PI;
use std::sync::Arc;

const MAX_STACK_L: usize = 4;
const MAX_STACK_LM: usize = (MAX_STACK_L + 1) * (MAX_STACK_L + 1);

/// Precomputed normalization constants for real spherical harmonics `l = 0..=4`.
const C00: f64 = 0.282_094_791_773_878_14; // sqrt(1 / (4 pi))
const C1: f64 = 0.488_602_511_902_919_9; // sqrt(3 / (4 pi))
const C2A: f64 = 1.092_548_430_592_079_2; // sqrt(15 / (4 pi))
const C20: f64 = 0.315_391_565_252_520_05; // sqrt(5 / (16 pi))
const C22: f64 = 0.546_274_215_296_039_6; // sqrt(15 / (16 pi))
const C30: f64 = 0.373_176_332_590_115_4; // sqrt(7 / (16 pi))
const C31: f64 = 0.457_045_799_464_465_74; // sqrt(21 / (32 pi))
const C32A: f64 = 2.890_611_442_640_554; // sqrt(105 / (4 pi))
const C32H: f64 = 1.445_305_721_320_277; // sqrt(105 / (16 pi))
const C33: f64 = 0.590_043_589_926_643_5; // sqrt(35 / (32 pi))
const C40: f64 = 0.105_785_546_915_204_31; // sqrt(9 / (256 pi))
const C41: f64 = 0.669_046_543_557_289_2; // sqrt(45 / (32 pi))
const C42: f64 = 0.473_087_347_878_780_04; // sqrt(45 / (64 pi))
const C42A: f64 = 0.946_174_695_757_560_1; // sqrt(45 / (16 pi))
const C43: f64 = 1.770_130_769_779_930_4; // sqrt(315 / (32 pi))
const C44: f64 = 0.625_835_735_449_176_1; // sqrt(315 / (256 pi))
const C44A: f64 = 2.503_342_941_796_704_6; // sqrt(315 / (16 pi))

#[derive(Clone)]
enum ShellRadial {
    Numerical(Arc<super::radial::Table>),
    Tabulated(Arc<mandacaru_math::spline::Cubic>),
    Other,
}

/// One radial shell `(atom, center, l, radial table)` and all orbitals sharing it.
#[derive(Clone)]
struct RadialShell {
    l: usize,
    radius_sq: f64,
    radial: ShellRadial,
    /// `(orbital_index, m)` for every orbital in this shell.
    members: Vec<(usize, i32)>,
}

/// All shells belonging to one atom, ready for fast simultaneous `(value, gradient)` evaluation.
#[derive(Clone)]
pub struct AtomShells {
    pub center: [f64; 3],
    pub max_l: usize,
    pub max_radius: f64,
    shells: Vec<RadialShell>,
}

fn orbital_radius(orbital: &Orbital) -> f64 {
    match &orbital.radial {
        Radial::Numerical(t) => t.support_radius(),
        Radial::Tabulated(t) => t.knots.as_slice().last().copied().unwrap_or(0.),
        Radial::Gaussian { .. } => f64::INFINITY,
    }
}

/// Groups `orbitals` by atom and by shared radial table `(l, radial_ptr)`.
pub fn group_by_atom(
    orbitals: &[Orbital],
    n_atoms: usize,
    fallback_centers: &[[f64; 3]],
) -> Vec<AtomShells> {
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; n_atoms];
    for (o, orb) in orbitals.iter().enumerate() {
        by_atom[orb.atom].push(o);
    }
    (0..n_atoms)
        .map(|at| {
            let list = &by_atom[at];
            let center = list
                .first()
                .map_or(fallback_centers[at], |&o| orbitals[o].center);
            let mut max_l = 0usize;
            let mut max_radius = 0.0_f64;
            let mut shells: Vec<RadialShell> = Vec::new();
            for &o in list {
                let orb = &orbitals[o];
                let rad = orbital_radius(orb);
                if rad > max_radius {
                    max_radius = rad;
                }
                if orb.l > max_l {
                    max_l = orb.l;
                }
                let same_center = (0..3).all(|k| (orb.center[k] - center[k]).abs() < 1e-12);
                if !same_center {
                    shells.push(RadialShell {
                        l: orb.l,
                        radius_sq: rad * rad,
                        radial: ShellRadial::Other,
                        members: vec![(o, orb.m)],
                    });
                    continue;
                }
                let found = match &orb.radial {
                    Radial::Numerical(t) => {
                        let ptr = Arc::as_ptr(t);
                        shells.iter_mut().find(|s| {
                            s.l == orb.l
                                && matches!(&s.radial, ShellRadial::Numerical(st) if Arc::as_ptr(st) == ptr)
                        })
                    }
                    Radial::Tabulated(t) => {
                        let ptr = Arc::as_ptr(t);
                        shells.iter_mut().find(|s| {
                            s.l == orb.l
                                && matches!(&s.radial, ShellRadial::Tabulated(st) if Arc::as_ptr(st) == ptr)
                        })
                    }
                    Radial::Gaussian { .. } => None,
                };
                if let Some(shell) = found {
                    shell.members.push((o, orb.m));
                } else {
                    let radial = match &orb.radial {
                        Radial::Numerical(t) => ShellRadial::Numerical(Arc::clone(t)),
                        Radial::Tabulated(t) => ShellRadial::Tabulated(Arc::clone(t)),
                        Radial::Gaussian { .. } => ShellRadial::Other,
                    };
                    shells.push(RadialShell {
                        l: orb.l,
                        radius_sq: rad * rad,
                        radial,
                        members: vec![(o, orb.m)],
                    });
                }
            }
            AtomShells {
                center,
                max_l,
                max_radius,
                shells,
            }
        })
        .collect()
}

/// Computes `(Y_{lm}(u), grad S_{lm}(u))` on the unit sphere `u = [ux, uy, uz]` for `0 <= l <= max_l`
/// in flat `l*l + (m + l)` layout.
#[inline]
fn unit_solid_harmonics<R: Real>(
    max_l: usize,
    [ux, uy, uz]: [R; 3],
    need_grad: bool,
    y_out: &mut [R],
    g_out: &mut [[R; 3]],
) {
    let z = R::ZERO;
    let c0 = R::constant(C00);
    y_out[0] = c0;
    if need_grad {
        g_out[0] = [z, z, z];
    }
    if max_l == 0 {
        return;
    }

    // l = 1: m = -1, 0, +1 -> indices 1, 2, 3
    let c1 = R::constant(C1);
    y_out[1] = c1 * uy;
    y_out[2] = c1 * uz;
    y_out[3] = c1 * ux;
    if need_grad {
        g_out[1] = [z, c1, z];
        g_out[2] = [z, z, c1];
        g_out[3] = [c1, z, z];
    }
    if max_l == 1 {
        return;
    }

    // l = 2: m = -2, -1, 0, +1, +2 -> indices 4, 5, 6, 7, 8
    let two = R::constant(2.);
    let three = R::constant(3.);
    let four = R::constant(4.);
    let c2a = R::constant(C2A);
    let c20 = R::constant(C20);
    let c22 = R::constant(C22);
    let xx = ux * ux;
    let yy = uy * uy;
    let zz = uz * uz;
    let xy = ux * uy;
    let yz = uy * uz;
    let xz = ux * uz;
    y_out[4] = c2a * xy;
    y_out[5] = c2a * yz;
    y_out[6] = c20 * (three * zz - R::ONE);
    y_out[7] = c2a * xz;
    y_out[8] = c22 * (xx - yy);
    if need_grad {
        let m2c20 = -two * c20;
        let f4c20 = four * c20;
        let t2c22 = two * c22;
        g_out[4] = [c2a * uy, c2a * ux, z];
        g_out[5] = [z, c2a * uz, c2a * uy];
        g_out[6] = [m2c20 * ux, m2c20 * uy, f4c20 * uz];
        g_out[7] = [c2a * uz, z, c2a * ux];
        g_out[8] = [t2c22 * ux, -t2c22 * uy, z];
    }
    if max_l == 2 {
        return;
    }

    // l = 3: m = -3..=+3 -> indices 9..=15
    let c30 = R::constant(C30);
    let c31 = R::constant(C31);
    let c32a = R::constant(C32A);
    let c32h = R::constant(C32H);
    let c33 = R::constant(C33);
    let five = R::constant(5.);
    let six = R::constant(6.);
    let eight = R::constant(8.);
    let five_zz_m1 = five * zz - R::ONE;
    y_out[9] = c33 * uy * (three * xx - yy);
    y_out[10] = c32a * xy * uz;
    y_out[11] = c31 * uy * five_zz_m1;
    y_out[12] = c30 * uz * (five * zz - three);
    y_out[13] = c31 * ux * five_zz_m1;
    y_out[14] = c32h * uz * (xx - yy);
    y_out[15] = c33 * ux * (xx - three * yy);
    if need_grad {
        let t3_xx_yy = three * (xx - yy);
        let s6xy = six * xy;
        let f4zz = four * zz;
        g_out[9] = [c33 * s6xy, c33 * t3_xx_yy, z];
        g_out[10] = [c32a * yz, c32a * xz, c32a * xy];
        g_out[11] = [
            -two * c31 * xy,
            c31 * (f4zz - xx - three * yy),
            eight * c31 * yz,
        ];
        g_out[12] = [
            -six * c30 * xz,
            -six * c30 * yz,
            c30 * (six * zz - three * (xx + yy)),
        ];
        g_out[13] = [
            c31 * (f4zz - three * xx - yy),
            -two * c31 * xy,
            eight * c31 * xz,
        ];
        g_out[14] = [two * c32h * xz, -two * c32h * yz, c32h * (xx - yy)];
        g_out[15] = [c33 * t3_xx_yy, -c33 * s6xy, z];
    }
    if max_l == 3 {
        return;
    }

    // l = 4: m = -4..=+4 -> indices 16..=24 (closed-form real polynomials, avoiding Complex::powu
    // for heavy-element g-polarization orbitals such as Au 5d/4f/g-pol).
    let c40 = R::constant(C40);
    let c41 = R::constant(C41);
    let c42 = R::constant(C42);
    let c42a = R::constant(C42A);
    let c43 = R::constant(C43);
    let c44 = R::constant(C44);
    let c44a = R::constant(C44A);
    let seven = R::constant(7.);
    let twelve = R::constant(12.);
    let fifteen = R::constant(15.);
    let sixteen = R::constant(16.);
    let thirty = R::constant(30.);
    let thirty_five = R::constant(35.);
    let xx_m_yy = xx - yy;
    let t3xx_m_yy = three * xx - yy;
    let xx_m_t3yy = xx - three * yy;
    let s7zz_m1 = seven * zz - R::ONE;
    let s7zz_m3 = seven * zz - three;
    let xyz = xy * uz;
    y_out[16] = c44a * xy * xx_m_yy;
    y_out[17] = c43 * yz * t3xx_m_yy;
    y_out[18] = c42a * xy * s7zz_m1;
    y_out[19] = c41 * yz * s7zz_m3;
    y_out[20] = c40 * (thirty_five * zz * zz - thirty * zz + three);
    y_out[21] = c41 * xz * s7zz_m3;
    y_out[22] = c42 * xx_m_yy * s7zz_m1;
    y_out[23] = c43 * xz * xx_m_t3yy;
    y_out[24] = c44 * (xx * xx - six * xx * yy + yy * yy);
    if need_grad {
        let s6xyz = six * xyz;
        let t3_z_xx_yy = three * uz * xx_m_yy;
        let f15zz_m3 = fifteen * zz - three;
        let m5zz_p1 = R::ONE - five * zz;
        g_out[16] = [c44a * uy * t3xx_m_yy, c44a * ux * xx_m_t3yy, z];
        g_out[17] = [c43 * s6xyz, c43 * t3_z_xx_yy, c43 * uy * t3xx_m_yy];
        g_out[18] = [
            c42a * uy * (s7zz_m1 - two * xx),
            c42a * ux * (s7zz_m1 - two * yy),
            c42a * twelve * xyz,
        ];
        g_out[19] = [
            -c41 * s6xyz,
            c41 * uz * (s7zz_m3 - six * yy),
            c41 * uy * f15zz_m3,
        ];
        g_out[20] = [
            c40 * twelve * ux * m5zz_p1,
            c40 * twelve * uy * m5zz_p1,
            c40 * sixteen * uz * (five * zz - three),
        ];
        g_out[21] = [
            c41 * uz * (s7zz_m3 - six * xx),
            -c41 * s6xyz,
            c41 * ux * f15zz_m3,
        ];
        g_out[22] = [
            c42 * two * ux * (s7zz_m1 - xx_m_yy),
            c42 * two * uy * (-s7zz_m1 - xx_m_yy),
            c42 * twelve * uz * xx_m_yy,
        ];
        g_out[23] = [c43 * t3_z_xx_yy, -c43 * s6xyz, c43 * ux * xx_m_t3yy];
        g_out[24] = [c44 * four * ux * xx_m_t3yy, -c44 * four * uy * t3xx_m_yy, z];
    }
    if max_l == 4 {
        return;
    }

    // General recurrence for l >= 5 (exact match to mandacaru-basis gradient_at on the unit sphere).
    use num_complex::Complex;
    let c0z = Complex::new(z, z);
    let xy_c = Complex::new(ux, uy);
    for l in 5..=max_l {
        for m in -(l as i32)..=(l as i32) {
            let idx = l * l + (m + l as i32) as usize;
            let order = m.unsigned_abs() as usize;
            let mut norm = R::ONE / R::constant(4. * PI).root();
            for k in 1..=order {
                norm *= -(R::constant((2 * k + 1) as f64) / R::constant((2 * k) as f64)).root();
            }
            let mut value = xy_c.powu(order as u32) * norm;
            let factor = if order > 0 {
                xy_c.powu(order.saturating_sub(1) as u32) * (norm * R::constant(order as f64))
            } else {
                c0z
            };
            let mut grad = [factor, factor * Complex::<R>::i(), c0z];
            if l > order {
                let mut previous = value;
                let mut gp = grad;
                let scale = R::constant((2 * order + 3) as f64).root();
                value *= scale * uz;
                grad = std::array::from_fn(|i| {
                    (grad[i] * uz + if i == 2 { previous } else { c0z }) * scale
                });
                for degree in order + 2..=l {
                    let d = R::constant(degree as f64);
                    let o = R::constant(order as f64);
                    let a = ((four * d * d - R::ONE) / (d * d - o * o)).root();
                    let b = (((d - R::ONE).powi(2) - o * o)
                        / (four * (d - R::ONE).powi(2) - R::ONE))
                        .root();
                    let next = (value * uz - previous * b) * a;
                    let next_grad = std::array::from_fn(|i| {
                        ((if i == 2 { value } else { c0z }) + grad[i] * uz
                            - (previous * (two * [ux, uy, uz][i]) + gp[i]) * b)
                            * a
                    });
                    previous = value;
                    gp = grad;
                    value = next;
                    grad = next_grad;
                }
            }
            let pick = |v: Complex<R>| {
                if m == 0 {
                    v.re
                } else {
                    R::constant(2.).root()
                        * if order % 2 == 0 { R::ONE } else { -R::ONE }
                        * if m > 0 { v.re } else { v.im }
                }
            };
            y_out[idx] = pick(value);
            if need_grad {
                g_out[idx] = [pick(grad[0]), pick(grad[1]), pick(grad[2])];
            }
        }
    }
}

/// Computes unnormalized real solid harmonics `(S_{lm}(x,y,z), grad S_{lm}, hess S_{lm})` for
/// `0 <= l <= max_l` and `-l <= m <= l` in ONE shared recurrence per `(point, atom_image)`,
/// matching [`Orbital::derivatives_in`] to machine precision without per-orbital `Complex::powu`.
fn solid_harmonics_hessian<R: Real>(
    max_l: usize,
    xs: [R; 3],
    r2: R,
    a0_out: &mut [R],
    a1_out: &mut [[R; 3]],
    a2_out: &mut [[[R; 3]; 3]],
) {
    use num_complex::Complex;
    let [x, y, z] = xs;
    let c0 = Complex::new(R::ZERO, R::ZERO);
    let ci = Complex::new(R::ZERO, R::ONE);
    let xy = Complex::new(x, y);
    let two = R::constant(2.);
    let four = R::constant(4.);
    let sqrt2 = two.root();

    let mut norm = R::ONE / R::constant(4. * PI).root();
    let mut xy_pow = Complex::new(R::ONE, R::ZERO);
    let mut xy_prev = c0;
    let mut xy_prev2 = c0;

    let store = |l: usize,
                 order: usize,
                 val: Complex<R>,
                 gr: [Complex<R>; 3],
                 hs: [[Complex<R>; 3]; 3],
                 a0_out: &mut [R],
                 a1_out: &mut [[R; 3]],
                 a2_out: &mut [[[R; 3]; 3]]| {
        let base = l * l;
        if order == 0 {
            let idx = base + l;
            a0_out[idx] = val.re;
            a1_out[idx] = [gr[0].re, gr[1].re, gr[2].re];
            a2_out[idx] = std::array::from_fn(|i| std::array::from_fn(|j| hs[i][j].re));
        } else {
            let s = if order % 2 == 0 { sqrt2 } else { -sqrt2 };
            let idx_p = base + l + order;
            let idx_m = base + l - order;
            a0_out[idx_p] = s * val.re;
            a0_out[idx_m] = s * val.im;
            for i in 0..3 {
                a1_out[idx_p][i] = s * gr[i].re;
                a1_out[idx_m][i] = s * gr[i].im;
                for j in 0..3 {
                    a2_out[idx_p][i][j] = s * hs[i][j].re;
                    a2_out[idx_m][i][j] = s * hs[i][j].im;
                }
            }
        }
    };

    for order in 0..=max_l {
        if order > 0 {
            norm *= -(R::constant((2 * order + 1) as f64) / R::constant((2 * order) as f64)).root();
            xy_prev2 = xy_prev;
            xy_prev = xy_pow;
            xy_pow *= xy;
        }
        let mut value = xy_pow * norm;
        let factor = if order > 0 {
            xy_prev * (norm * R::constant(order as f64))
        } else {
            c0
        };
        let mut grad = [factor, factor * ci, c0];
        let second = if order > 1 {
            xy_prev2 * (norm * R::constant((order * (order - 1)) as f64))
        } else {
            c0
        };
        let mut hess = [[c0; 3]; 3];
        hess[0][0] = second;
        hess[0][1] = second * ci;
        hess[1][0] = hess[0][1];
        hess[1][1] = -second;
        store(order, order, value, grad, hess, a0_out, a1_out, a2_out);

        if max_l > order {
            let mut previous = value;
            let mut gp = grad;
            let mut hp = hess;
            let scale = R::constant((2 * order + 3) as f64).root();
            value = previous * (scale * z);
            grad =
                std::array::from_fn(|i| (gp[i] * z + if i == 2 { previous } else { c0 }) * scale);
            hess = std::array::from_fn(|i| {
                std::array::from_fn(|j| {
                    (hp[i][j] * z
                        + if j == 2 { gp[i] } else { c0 }
                        + if i == 2 { gp[j] } else { c0 })
                        * scale
                })
            });
            store(order + 1, order, value, grad, hess, a0_out, a1_out, a2_out);

            let o = R::constant(order as f64);
            for degree in order + 2..=max_l {
                let d = R::constant(degree as f64);
                let a = ((four * d * d - R::ONE) / (d * d - o * o)).root();
                let b = (((d - R::ONE).powi(2) - o * o) / (four * (d - R::ONE).powi(2) - R::ONE))
                    .root();
                let next = (value * z - previous * (b * r2)) * a;
                let next_grad: [Complex<R>; 3] = std::array::from_fn(|i| {
                    ((if i == 2 { value } else { c0 }) + grad[i] * z
                        - (previous * (two * xs[i]) + gp[i] * r2) * b)
                        * a
                });
                let next_hess: [[Complex<R>; 3]; 3] = std::array::from_fn(|i| {
                    std::array::from_fn(|j| {
                        let product = hess[i][j] * z
                            + if j == 2 { grad[i] } else { c0 }
                            + if i == 2 { grad[j] } else { c0 };
                        let lower = hp[i][j] * r2
                            + gp[i] * (two * xs[j])
                            + gp[j] * (two * xs[i])
                            + if i == j { previous * two } else { c0 };
                        (product - lower * b) * a
                    })
                });
                previous = value;
                gp = grad;
                hp = hess;
                value = next;
                grad = next_grad;
                hess = next_hess;
                store(degree, order, value, grad, hess, a0_out, a1_out, a2_out);
            }
        }
    }
}

impl AtomShells {
    /// Collects the indices of shells whose support radius reaches `min_d2` (`radius_sq >= min_d2`)
    /// along with all global orbital indices belonging to those active shells.
    ///
    /// Lossless: any shell with `radius_sq < min_d2` is identically zero at every point whose
    /// squared distance to `self.center` is at least `min_d2`.
    #[inline]
    pub fn collect_active_shells(
        &self,
        min_d2: f64,
        out_shells: &mut Vec<usize>,
        out_orbs: &mut Vec<usize>,
    ) {
        out_shells.clear();
        for (si, shell) in self.shells.iter().enumerate() {
            if min_d2 <= shell.radius_sq {
                out_shells.push(si);
                for &(o, _) in &shell.members {
                    out_orbs.push(o);
                }
            }
        }
    }

    /// Evaluates only the specified subset `shell_indices` of this atom's shells at shifted point
    /// `q` (`q - center` has squared distance `d2`), invoking `emit(orb_index, [val, gx, gy, gz])`
    /// for every active orbital in those shells.
    ///
    /// Solid harmonics are computed only up to the maximum angular momentum present in
    /// `shell_indices`. When `need_grad` is `false`, `gx, gy, gz` are zero.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_shells_into<'a, R: Real>(
        &self,
        orbitals: &'a [Orbital],
        shell_indices: &[usize],
        q: [f64; 3],
        d2: f64,
        need_grad: bool,
        memo: &mut RadialMemo<'a, R>,
        mut emit: impl FnMut(usize, [R; 4]),
    ) {
        if shell_indices.is_empty() {
            return;
        }
        let dx = R::constant(q[0] - self.center[0]);
        let dy = R::constant(q[1] - self.center[1]);
        let dz = R::constant(q[2] - self.center[2]);
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.root();
        let center_lim = center_limit(q.map(R::constant));

        if r <= center_lim {
            for &si in shell_indices {
                let shell = &self.shells[si];
                if d2 > shell.radius_sq {
                    continue;
                }
                for &(o, _) in &shell.members {
                    let orb = &orbitals[o];
                    let v = orb.evaluate_from_in(q, memo);
                    let val = if need_grad {
                        let gr = orb.gradient_from_in(q, memo);
                        [v, gr[0], gr[1], gr[2]]
                    } else {
                        [v, R::ZERO, R::ZERO, R::ZERO]
                    };
                    emit(o, val);
                }
            }
            return;
        }

        let mut active_max_l = 0usize;
        let mut any_hit = false;
        for &si in shell_indices {
            let shell = &self.shells[si];
            if d2 <= shell.radius_sq {
                any_hit = true;
                if shell.l > active_max_l {
                    active_max_l = shell.l;
                }
            }
        }
        if !any_hit {
            return;
        }

        let inv_r = R::ONE / r;
        let ux = dx * inv_r;
        let uy = dy * inv_r;
        let uz = dz * inv_r;

        let nlm = (active_max_l + 1) * (active_max_l + 1);
        let mut y_stack = [R::ZERO; MAX_STACK_LM];
        let mut g_stack = [[R::ZERO; 3]; MAX_STACK_LM];
        let mut y_heap = Vec::new();
        let mut g_heap = Vec::new();
        let (y_buf, g_buf): (&mut [R], &mut [[R; 3]]) = if active_max_l <= MAX_STACK_L {
            (&mut y_stack[..nlm], &mut g_stack[..nlm])
        } else {
            y_heap.resize(nlm, R::ZERO);
            g_heap.resize(nlm, [R::ZERO; 3]);
            (&mut y_heap[..], &mut g_heap[..])
        };
        unit_solid_harmonics(active_max_l, [ux, uy, uz], need_grad, y_buf, g_buf);

        for &si in shell_indices {
            let shell = &self.shells[si];
            if d2 > shell.radius_sq {
                continue;
            }
            let l = shell.l;
            let (rv, rd) = match &shell.radial {
                ShellRadial::Numerical(table) => table.value_slope_in(r),
                ShellRadial::Tabulated(table) => table.value_slope_regular_in(r, l),
                ShellRadial::Other => {
                    for &(o, _) in &shell.members {
                        let orb = &orbitals[o];
                        let v = orb.evaluate_from_in(q, memo);
                        let val = if need_grad {
                            let gr = orb.gradient_from_in(q, memo);
                            [v, gr[0], gr[1], gr[2]]
                        } else {
                            [v, R::ZERO, R::ZERO, R::ZERO]
                        };
                        emit(o, val);
                    }
                    continue;
                }
            };
            let base = l * l;
            if need_grad {
                let radial_part = rd - R::constant(l as f64) * rv * inv_r;
                let ang_scale = rv * inv_r;
                for &(o, m) in &shell.members {
                    let idx = base + (m + l as i32) as usize;
                    let y = y_buf[idx];
                    let g = g_buf[idx];
                    let coeff = radial_part * y;
                    emit(
                        o,
                        [
                            rv * y,
                            ang_scale * g[0] + coeff * ux,
                            ang_scale * g[1] + coeff * uy,
                            ang_scale * g[2] + coeff * uz,
                        ],
                    );
                }
            } else {
                for &(o, m) in &shell.members {
                    let idx = base + (m + l as i32) as usize;
                    emit(o, [rv * y_buf[idx], R::ZERO, R::ZERO, R::ZERO]);
                }
            }
        }
    }

    /// Evaluates `(gradient, hessian)` for ONLY the specified active `shell_indices` of this atom
    /// at shifted point `q` (`q - center` has squared distance `d2`), sharing ONE solid-harmonic
    /// Hessian recurrence per `(point, atom_image)` and ONE radial spline lookup per shell across
    /// all `2l + 1` magnetic quantum numbers.
    #[inline]
    pub fn evaluate_shells_hessian_into<R: Real>(
        &self,
        orbitals: &[Orbital],
        shell_indices: &[usize],
        q: [f64; 3],
        d2: f64,
        mut emit: impl FnMut(usize, [R; 3], [[R; 3]; 3]),
    ) {
        if shell_indices.is_empty() || d2 > self.max_radius * self.max_radius {
            return;
        }
        let mut active_max_l = 0usize;
        let mut any_active = false;
        for &si in shell_indices {
            let sh = &self.shells[si];
            if d2 <= sh.radius_sq {
                any_active = true;
                if sh.l > active_max_l {
                    active_max_l = sh.l;
                }
            }
        }
        if !any_active {
            return;
        }
        let qr = [R::constant(q[0]), R::constant(q[1]), R::constant(q[2])];
        let xs = [
            qr[0] - R::constant(self.center[0]),
            qr[1] - R::constant(self.center[1]),
            qr[2] - R::constant(self.center[2]),
        ];
        let r2 = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2];
        let r = r2.root();
        let on_axis = r > crate::center_limit(qr);
        let inv_r = if on_axis { R::ONE / r } else { R::ZERO };
        let n_dir = [xs[0] * inv_r, xs[1] * inv_r, xs[2] * inv_r];

        let n_harm = (active_max_l + 1) * (active_max_l + 1);
        let mut a0_stack = [R::ZERO; 25];
        let mut a1_stack = [[R::ZERO; 3]; 25];
        let mut a2_stack = [[[R::ZERO; 3]; 3]; 25];
        let mut a0_heap = Vec::new();
        let mut a1_heap = Vec::new();
        let mut a2_heap = Vec::new();
        let (a0_buf, a1_buf, a2_buf) = if n_harm <= 25 {
            (
                &mut a0_stack[..n_harm],
                &mut a1_stack[..n_harm],
                &mut a2_stack[..n_harm],
            )
        } else {
            a0_heap.resize(n_harm, R::ZERO);
            a1_heap.resize(n_harm, [R::ZERO; 3]);
            a2_heap.resize(n_harm, [[R::ZERO; 3]; 3]);
            (&mut a0_heap[..], &mut a1_heap[..], &mut a2_heap[..])
        };
        solid_harmonics_hessian(active_max_l, xs, r2, a0_buf, a1_buf, a2_buf);

        let safe = crate::at_least(r, R::constant(1e-15));
        let inv_safe = R::ONE / safe;
        let inv_safe2 = inv_safe * inv_safe;
        let two = R::constant(2.);

        for &si in shell_indices {
            let shell = &self.shells[si];
            if d2 > shell.radius_sq {
                continue;
            }
            let l = shell.l;
            let (f0, f1, f2) = match &shell.radial {
                ShellRadial::Numerical(table) => {
                    let (v, d, c) = table.value_slope_curvature_in(safe);
                    let lf = R::constant(l as f64);
                    let inv_p = if l == 0 {
                        R::ONE
                    } else {
                        R::ONE / safe.powi(l as i32)
                    };
                    (
                        v * inv_p,
                        (d - lf * v * inv_safe) * inv_p,
                        (c - two * lf * d * inv_safe + lf * (lf + R::ONE) * v * inv_safe2) * inv_p,
                    )
                }
                ShellRadial::Tabulated(_) | ShellRadial::Other => {
                    for &(o, _) in &shell.members {
                        if let Some((gr, hs)) = orbitals[o].derivatives_in(qr) {
                            emit(o, gr, hs);
                        }
                    }
                    continue;
                }
            };
            let base = l * l;
            let f1_over_r = f1 * inv_r;
            if on_axis {
                let n0 = n_dir[0];
                let n1 = n_dir[1];
                let n2 = n_dir[2];
                let f1_n = [f1 * n0, f1 * n1, f1 * n2];
                let c_diag = [
                    f2 * n0 * n0 + f1_over_r * (R::ONE - n0 * n0),
                    f2 * n1 * n1 + f1_over_r * (R::ONE - n1 * n1),
                    f2 * n2 * n2 + f1_over_r * (R::ONE - n2 * n2),
                ];
                let c_01 = (f2 - f1_over_r) * n0 * n1;
                let c_02 = (f2 - f1_over_r) * n0 * n2;
                let c_12 = (f2 - f1_over_r) * n1 * n2;
                for &(o, m) in &shell.members {
                    let idx = base + (m + l as i32) as usize;
                    let a0 = a0_buf[idx];
                    let a1 = a1_buf[idx];
                    let a2 = a2_buf[idx];
                    let grad = [
                        f0 * a1[0] + f1_n[0] * a0,
                        f0 * a1[1] + f1_n[1] * a0,
                        f0 * a1[2] + f1_n[2] * a0,
                    ];
                    let h00 = f0 * a2[0][0] + c_diag[0] * a0 + two * f1_n[0] * a1[0];
                    let h11 = f0 * a2[1][1] + c_diag[1] * a0 + two * f1_n[1] * a1[1];
                    let h22 = f0 * a2[2][2] + c_diag[2] * a0 + two * f1_n[2] * a1[2];
                    let h01 = f0 * a2[0][1] + c_01 * a0 + f1_n[0] * a1[1] + f1_n[1] * a1[0];
                    let h02 = f0 * a2[0][2] + c_02 * a0 + f1_n[0] * a1[2] + f1_n[2] * a1[0];
                    let h12 = f0 * a2[1][2] + c_12 * a0 + f1_n[1] * a1[2] + f1_n[2] * a1[1];
                    emit(o, grad, [[h00, h01, h02], [h01, h11, h12], [h02, h12, h22]]);
                }
            } else {
                for &(o, m) in &shell.members {
                    let idx = base + (m + l as i32) as usize;
                    let a1 = a1_buf[idx];
                    let a2 = a2_buf[idx];
                    let grad = [f0 * a1[0], f0 * a1[1], f0 * a1[2]];
                    let hess = std::array::from_fn(|i| std::array::from_fn(|j| f0 * a2[i][j]));
                    emit(o, grad, hess);
                }
            }
        }
    }

    /// Evaluates all orbitals of this atom at shifted point `q` (`q - center` has squared distance
    /// `d2 <= max_radius^2`), invoking `emit(orb_index, [val, gx, gy, gz])` for every active
    /// orbital.
    ///
    /// When `need_grad` is `false`, `gx, gy, gz` are zero.
    #[inline]
    pub fn evaluate_into<'a, R: Real>(
        &self,
        orbitals: &'a [Orbital],
        q: [f64; 3],
        d2: f64,
        need_grad: bool,
        memo: &mut RadialMemo<'a, R>,
        mut emit: impl FnMut(usize, [R; 4]),
    ) {
        if self.shells.is_empty() {
            return;
        }
        let dx = R::constant(q[0] - self.center[0]);
        let dy = R::constant(q[1] - self.center[1]);
        let dz = R::constant(q[2] - self.center[2]);
        let r2 = dx * dx + dy * dy + dz * dz;
        let r = r2.root();
        let center_lim = center_limit(q.map(R::constant));

        // Near the atom center, fall back to the exact per-orbital cusp-handling routines.
        if r <= center_lim {
            for shell in &self.shells {
                if d2 > shell.radius_sq {
                    continue;
                }
                for &(o, _) in &shell.members {
                    let orb = &orbitals[o];
                    let v = orb.evaluate_from_in(q, memo);
                    let val = if need_grad {
                        let gr = orb.gradient_from_in(q, memo);
                        [v, gr[0], gr[1], gr[2]]
                    } else {
                        [v, R::ZERO, R::ZERO, R::ZERO]
                    };
                    emit(o, val);
                }
            }
            return;
        }

        let inv_r = R::ONE / r;
        let ux = dx * inv_r;
        let uy = dy * inv_r;
        let uz = dz * inv_r;

        let nlm = (self.max_l + 1) * (self.max_l + 1);
        let mut y_stack = [R::ZERO; MAX_STACK_LM];
        let mut g_stack = [[R::ZERO; 3]; MAX_STACK_LM];
        let mut y_heap = Vec::new();
        let mut g_heap = Vec::new();
        let (y_buf, g_buf): (&mut [R], &mut [[R; 3]]) = if self.max_l <= MAX_STACK_L {
            (&mut y_stack[..nlm], &mut g_stack[..nlm])
        } else {
            y_heap.resize(nlm, R::ZERO);
            g_heap.resize(nlm, [R::ZERO; 3]);
            (&mut y_heap[..], &mut g_heap[..])
        };
        unit_solid_harmonics(self.max_l, [ux, uy, uz], need_grad, y_buf, g_buf);

        for shell in &self.shells {
            if d2 > shell.radius_sq {
                continue;
            }
            let l = shell.l;
            let (rv, rd) = match &shell.radial {
                ShellRadial::Numerical(table) => table.value_slope_in(r),
                ShellRadial::Tabulated(table) => table.value_slope_regular_in(r, l),
                ShellRadial::Other => {
                    for &(o, _) in &shell.members {
                        let orb = &orbitals[o];
                        let v = orb.evaluate_from_in(q, memo);
                        let val = if need_grad {
                            let gr = orb.gradient_from_in(q, memo);
                            [v, gr[0], gr[1], gr[2]]
                        } else {
                            [v, R::ZERO, R::ZERO, R::ZERO]
                        };
                        emit(o, val);
                    }
                    continue;
                }
            };
            let base = l * l;
            if need_grad {
                let radial_part = rd - R::constant(l as f64) * rv * inv_r;
                let ang_scale = rv * inv_r;
                for &(o, m) in &shell.members {
                    let idx = base + (m + l as i32) as usize;
                    let y = y_buf[idx];
                    let g = g_buf[idx];
                    let coeff = radial_part * y;
                    emit(
                        o,
                        [
                            rv * y,
                            ang_scale * g[0] + coeff * ux,
                            ang_scale * g[1] + coeff * uy,
                            ang_scale * g[2] + coeff * uz,
                        ],
                    );
                }
            } else {
                for &(o, m) in &shell.members {
                    let idx = base + (m + l as i32) as usize;
                    emit(o, [rv * y_buf[idx], R::ZERO, R::ZERO, R::ZERO]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radial::Table;
    use mandacaru_math::Context;

    #[test]
    fn shell_evaluator_matches_orbital_value_and_gradient_through_l4() {
        let ctx = Context::new(Some(2), 1 << 26).unwrap();
        let center = [0.25, -0.4, 0.7];
        let n_pts = 80;
        let step = 0.08;
        let mut orbitals = Vec::new();
        for l in 0..=4 {
            let vals: Vec<f64> = (0..n_pts)
                .map(|i| {
                    let r = i as f64 * step;
                    let end = (n_pts - 1) as f64 * step;
                    let cut = ((end - r) / end).max(0.0).powi(3);
                    r.powi(l as i32) * (-0.7 * r * r).exp() * cut
                })
                .collect();
            let buf = ctx.copy_slice(&vals).unwrap();
            let table = Arc::new(Table::new(&ctx, step, buf, -0.5, l).unwrap());
            for m in -(l as i32)..=(l as i32) {
                orbitals.push(Orbital {
                    atom: 0,
                    l,
                    m,
                    center,
                    radial: Radial::Numerical(Arc::clone(&table)),
                });
            }
        }
        let grouped = group_by_atom(&orbitals, 1, &[center]);
        let test_points = [
            center,
            [center[0] + 1e-13, center[1], center[2]],
            [center[0] + 0.37, center[1] - 0.81, center[2] + 0.53],
            [center[0] - 1.22, center[1] + 0.49, center[2] - 0.95],
            [center[0] + 0.0, center[1] + 0.0, center[2] + 1.15],
            [center[0] + 1.8, center[1] - 1.1, center[2] + 0.2],
        ];
        for &pt in &test_points {
            let d2: f64 = (0..3).map(|k| (pt[k] - center[k]).powi(2)).sum();
            let mut got = vec![[0.0_f64; 4]; orbitals.len()];
            let mut memo = RadialMemo::<f64>::default();
            grouped[0].evaluate_into(&orbitals, pt, d2, true, &mut memo, |o, v| {
                got[o] = v;
            });
            for (o, orb) in orbitals.iter().enumerate() {
                let v_ref = orb.evaluate_from_in(pt, &mut memo);
                let g_ref = orb.gradient_from_in(pt, &mut memo);
                assert!(
                    (got[o][0] - v_ref).abs() < 1e-13,
                    "val mismatch l={} m={} pt={:?}: {} vs {}",
                    orb.l,
                    orb.m,
                    pt,
                    got[o][0],
                    v_ref
                );
                for k in 0..3 {
                    assert!(
                        (got[o][1 + k] - g_ref[k]).abs() < 1e-13,
                        "grad[{}] mismatch l={} m={} pt={:?}: {} vs {}",
                        k,
                        orb.l,
                        orb.m,
                        pt,
                        got[o][1 + k],
                        g_ref[k]
                    );
                }
            }
            // Also verify `evaluate_shells_hessian_into` matches `Orbital::derivatives_in`
            // across all `0 <= l <= 4` and all test points (including on-center!).
            let all_shells: Vec<usize> = (0..grouped[0].shells.len()).collect();
            let mut got_g = vec![[0.0_f64; 3]; orbitals.len()];
            let mut got_h = vec![[[0.0_f64; 3]; 3]; orbitals.len()];
            grouped[0].evaluate_shells_hessian_into(&orbitals, &all_shells, pt, d2, |o, gr, hs| {
                got_g[o] = gr;
                got_h[o] = hs;
            });
            for (o, orb) in orbitals.iter().enumerate() {
                let (gr_ref, hs_ref) = orb.derivatives_in(pt).unwrap();
                for i in 0..3 {
                    assert!(
                        (got_g[o][i] - gr_ref[i]).abs() < 1e-12,
                        "hess-grad[{}] mismatch l={} m={} pt={:?}: {} vs {}",
                        i,
                        orb.l,
                        orb.m,
                        pt,
                        got_g[o][i],
                        gr_ref[i]
                    );
                    for j in 0..3 {
                        let tol = 1e-11 * (1.0 + hs_ref[i][j].abs());
                        assert!(
                            (got_h[o][i][j] - hs_ref[i][j]).abs() < tol,
                            "hess[{}][{}] mismatch l={} m={} pt={:?}: {} vs {}",
                            i,
                            j,
                            orb.l,
                            orb.m,
                            pt,
                            got_h[o][i][j],
                            hs_ref[i][j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn au_dzp_support_radii_shrink_core_shells() {
        let ctx = mandacaru_math::Context::new(Some(4), 1 << 30).unwrap();
        let geom = mandacaru_math::Geometry::new(
            vec![79],
            vec![[0.0; 3]],
            [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]],
            [false; 3],
            mandacaru_math::LengthUnit::Bohr,
        )
        .unwrap();
        let spec = serde_json::json!({
            "name": "NAO",
            "n_zeta": 2,
            "n_polarization": 1,
            "diffuse": 0,
            "onset": 5.669_178_25,
            "width": 1.889_726_08,
            "wall_radius": 7.558_904_33,
            "scale": 1.0,
            "linear_dependence_tol": 1e-4,
            "tail_norm": 1e-4,
            "points": 1600,
            "r_max": 25.0,
            "relativity": "auto",
            "reference_functional": "pbe",
            "energy_shift": 0.01,
            "tier": "auto",
        })
        .to_string();
        let basis = crate::Basis::build(&ctx, &geom, &spec).unwrap();
        let grouped = group_by_atom(&basis.orbitals, 1, &[[0.0; 3]]);
        let mut core_under_4 = 0usize;
        let mut total_orbs = 0usize;
        for (i, sh) in grouped[0].shells.iter().enumerate() {
            let full_r = match &sh.radial {
                ShellRadial::Numerical(t) => t.radius(),
                _ => 0.0,
            };
            let sup_r = sh.radius_sq.sqrt();
            total_orbs += sh.members.len();
            eprintln!(
                "Au shell {:2}: l={} n_orbs={:2} full_r={:6.2} B -> support_r={:6.2} B",
                i,
                sh.l,
                sh.members.len(),
                full_r,
                sup_r
            );
            if sup_r < 4.0 {
                core_under_4 += sh.members.len();
            }
        }
        eprintln!("TOTAL Au DZP orbs={total_orbs}, core_under_4={core_under_4}");
        assert!(
            core_under_4 >= 20,
            "expected >=20 Au core orbitals with support_r < 4 Bohr, got {core_under_4}"
        );
    }
}
