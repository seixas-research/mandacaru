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

/// Precomputed normalization constants for real spherical harmonics `l = 0..=3`.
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
        Radial::Numerical(t) => t.radius(),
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

    // General recurrence for l >= 4 (exact match to mandacaru-basis gradient_at on the unit sphere).
    use num_complex::Complex;
    let c0z = Complex::new(z, z);
    let xy_c = Complex::new(ux, uy);
    for l in 4..=max_l {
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
        }
    }
}
