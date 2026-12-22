//! rVV10 nonlocal correlation of a crystal: the pair sum of `atom_centered::nonlocal` with the
//! sources of every lattice image. The kernel falls like `R^-6`, so the sum is cut at `REACH`
//! with a smooth switch (quintic, over the last `SWITCH` Bohr): the energy is that of the switched
//! kernel, and its potentials, forces and stress are exact derivatives of it.
use super::lattice::Cell;
use crate::atom_centered::nonlocal::{locals, Local, Nonlocal, SOURCE_FLOOR};
use mandacaru_math::Real;
use mandacaru_models::nonlocal::beta;
use rayon::prelude::*;

/// The width of the switch that closes the kernel at the cutoff (Bohr).
pub const SWITCH: f64 = 2.;

/// The default reach of the pair sum (Bohr), `Options::nonlocal_reach`: sources of every lattice image closer than this to a target
/// are summed, the kernel switched off over the last [`SWITCH`] Bohr.
pub const REACH: f64 = 8.;

/// The switch `s` and `ds/d(R^2)` (`s = 1` below `reach - SWITCH`, `0` at `reach`).
fn switch<R: Real>(x: R, reach: f64) -> (R, R) {
    let inner = (reach - SWITCH).max(0.);
    if x <= R::constant(inner * inner) {
        return (R::ONE, R::ZERO);
    }
    if x >= R::constant(reach * reach) {
        return (R::ZERO, R::ZERO);
    }
    let r = x.sqrt();
    let u = (R::constant(reach) - r) / R::constant(reach - inner);
    let s = u * u * u * (R::constant(10.) - R::constant(15.) * u + R::constant(6.) * u * u);
    let ds_du = R::constant(30.) * u * u * (R::ONE - u) * (R::ONE - u);
    // du/dR = -1 / width, dR/d(R^2) = 1 / (2R)
    (
        s,
        -ds_du / (R::constant(reach - inner) * R::constant(2.) * r),
    )
}

/// A cell list of the sources over the lattice translations that can matter: a bin grid of side
/// `reach` over the sources, and every translation `t` for which a target and a source can be
/// closer than `reach` once shifted by `t`. A target visits the bins around its position less `t`,
/// so the work is proportional to the pairs within the reach, not to all pairs.
struct Index {
    origin: [f64; 3],
    bins: [usize; 3],
    cells: Vec<Vec<u32>>,
    shifts: Vec<[f64; 3]>,
    reach: f64,
}

impl Index {
    fn new<R>(kept: &[&Source<R>], targets: &[[f64; 3]], cell: &Cell, reach: f64) -> Self {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for s in kept {
            for k in 0..3 {
                lo[k] = lo[k].min(s.exact[k]);
                hi[k] = hi[k].max(s.exact[k]);
            }
        }
        if kept.is_empty() {
            return Self {
                origin: [0.; 3],
                bins: [0; 3],
                cells: vec![],
                shifts: vec![],
                reach,
            };
        }
        let (mut tlo, mut thi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in targets {
            for k in 0..3 {
                tlo[k] = tlo[k].min(p[k]);
                thi[k] = thi[k].max(p[k]);
            }
        }
        let bins: [usize; 3] =
            std::array::from_fn(|k| (((hi[k] - lo[k]) / reach).floor() as usize + 1).max(1));
        let mut cells = vec![vec![]; bins[0] * bins[1] * bins[2]];
        for (n, s) in kept.iter().enumerate() {
            let c: [usize; 3] = std::array::from_fn(|k| {
                (((s.exact[k] - lo[k]) / reach).floor() as usize).min(bins[k] - 1)
            });
            cells[(c[0] * bins[1] + c[1]) * bins[2] + c[2]].push(n as u32);
        }
        // The translations: those within `reach` of the box of target-minus-source separations.
        let tau = 2. * std::f64::consts::PI;
        let span: [(f64, f64); 3] = std::array::from_fn(|k| (tlo[k] - hi[k], thi[k] - lo[k]));
        let mut shifts = vec![];
        let range: [i32; 3] = std::array::from_fn(|i| {
            let norm = cell.b[i].iter().map(|v| v * v).sum::<f64>().sqrt() / tau;
            let width = (0..3)
                .map(|k| span[k].1.abs().max(span[k].0.abs()))
                .fold(0., f64::max);
            ((width + reach) * norm * 1.75).ceil() as i32 + 1
        });
        for n0 in -range[0]..=range[0] {
            for n1 in -range[1]..=range[1] {
                for n2 in -range[2]..=range[2] {
                    let t: [f64; 3] = std::array::from_fn(|k| {
                        n0 as f64 * cell.a[0][k]
                            + n1 as f64 * cell.a[1][k]
                            + n2 as f64 * cell.a[2][k]
                    });
                    let gap: f64 = (0..3)
                        .map(|k| {
                            let d = (span[k].0 - t[k]).max(t[k] - span[k].1).max(0.);
                            d * d
                        })
                        .sum();
                    if gap < reach * reach {
                        shifts.push(t);
                    }
                }
            }
        }
        Self {
            origin: lo,
            bins,
            cells,
            shifts,
            reach,
        }
    }

    /// Calls `f(source index, translation)` for every source that may lie within the reach of a
    /// target at `p` shifted by a translation (the exact distance is checked by the caller).
    fn visit(&self, p: [f64; 3], mut f: impl FnMut(usize, &[f64; 3])) {
        for t in &self.shifts {
            let mut range = [(0usize, 0usize); 3];
            let mut empty = false;
            for k in 0..3 {
                let q = (p[k] - t[k] - self.origin[k]) / self.reach;
                let (lo, hi) = (q.floor() as i64 - 1, q.floor() as i64 + 1);
                let (lo, hi) = (lo.max(0), hi.min(self.bins[k] as i64 - 1));
                if lo > hi {
                    empty = true;
                    break;
                }
                range[k] = (lo as usize, hi as usize);
            }
            if empty {
                continue;
            }
            for c0 in range[0].0..=range[0].1 {
                for c1 in range[1].0..=range[1].1 {
                    for c2 in range[2].0..=range[2].1 {
                        for &j in &self.cells[(c0 * self.bins[1] + c1) * self.bins[2] + c2] {
                            f(j as usize, t);
                        }
                    }
                }
            }
        }
    }
}

/// A source of the pair sum: `w T`, `h`, its position, the position in `f64` and its atom.
struct Source<R> {
    wt: R,
    h: R,
    at: [R; 3],
    exact: [f64; 3],
    owner: usize,
}

fn sources<R: Real>(
    points: &[[f64; 3]],
    weight: &[R],
    owner: &[usize],
    local: &[Option<Local<R>>],
) -> (Vec<usize>, Vec<Source<R>>) {
    let active: Vec<usize> = (0..points.len()).filter(|&g| local[g].is_some()).collect();
    let source = active
        .iter()
        .map(|&g| {
            let l = local[g].as_ref().unwrap();
            Source {
                wt: weight[g] * l.t,
                h: l.h,
                at: points[g].map(R::constant),
                exact: points[g],
                owner: owner[g],
            }
        })
        .collect();
    (active, source)
}

/// The kernel `K` and its derivatives, all times the switch: `dh` is `dK/dh_i`, `slope` is
/// `dK/d(R^2)`.
struct Pair<R> {
    k: R,
    dh: R,
    slope: R,
}

#[inline(always)]
fn pair<R: Real>(hi: R, hj: R, x: R, reach: f64) -> Option<Pair<R>> {
    if x >= R::constant(reach * reach) {
        return None;
    }
    let d1 = hi * x + R::ONE;
    let d2 = hj * x + R::ONE;
    let d3 = (hi + hj) * x + R::constant(2.);
    let k = R::ONE / (d1 * d2 * d3);
    let (s, ds) = switch(x, reach);
    let slope = -k * k * (hi * d2 * d3 + hj * d1 * d3 + (hi + hj) * d1 * d2);
    Some(Pair {
        k: k * s,
        dh: -x * k * k * (d2 * d3 + d1 * d2) * s,
        slope: slope * s + k * ds,
    })
}

/// The nonlocal energy and its derivatives on the points of one cell, the sources summed over
/// the lattice images within [`REACH`].
pub fn evaluate<R: Real>(
    points: &[[f64; 3]],
    weight: &[R],
    (n, sigma): (&[R], &[R]),
    (b, cutoff): (f64, R),
    (cell, reach): (&Cell, f64),
) -> Nonlocal<R> {
    let count = points.len();
    let local = locals(n, sigma, b, cutoff);
    let owner = vec![0usize; count];
    let (active, source) = sources(points, weight, &owner, &local);
    let kept: Vec<&Source<R>> = source
        .iter()
        .filter(|s| s.wt > R::constant(SOURCE_FLOOR))
        .collect();
    let index = Index::new(
        &kept,
        &source.iter().map(|s| s.exact).collect::<Vec<_>>(),
        cell,
        reach,
    );
    // Every active point is a target and sums over the kept sources within the reach, in the
    // fixed order of the cell list: the result does not depend on the thread count.
    let sums: Vec<(R, R)> = source
        .par_iter()
        .map(|i| {
            let (mut f, mut gsum) = (R::ZERO, R::ZERO);
            index.visit(i.exact, |j, t| {
                let j = kept[j];
                let d: [R; 3] = std::array::from_fn(|k| i.at[k] - j.at[k] - R::constant(t[k]));
                let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if let Some(p) = pair(i.h, j.h, x, reach) {
                    f += j.wt * p.k;
                    gsum += j.wt * p.dh;
                }
            });
            (f, gsum)
        })
        .collect();
    let mut out = Nonlocal {
        energy: R::ZERO,
        weight_derivative: vec![R::ZERO; count],
        density: vec![R::ZERO; count],
        sigma: vec![R::ZERO; count],
    };
    let correction = R::constant(beta(b));
    let three_halves = R::constant(1.5);
    for g in 0..count {
        if local[g].is_some() {
            out.energy += correction * weight[g] * n[g];
            out.density[g] = correction;
            out.weight_derivative[g] = correction * n[g];
        }
    }
    for (k, &g) in active.iter().enumerate() {
        let l = local[g].as_ref().unwrap();
        let (f, gsum) = sums[k];
        out.energy -= R::constant(0.75) * source[k].wt * f;
        out.weight_derivative[g] -= three_halves * l.t * f;
        out.density[g] -= three_halves * (f * l.dt_dn + l.t * gsum * l.dh_dn);
        out.sigma[g] -= three_halves * l.t * gsum * l.dh_ds;
    }
    out
}

/// The explicit pair derivative: the gradient `dE/dR` on every atom (`3 * atoms`) and the strain
/// derivative `dE/d eps_ab` of the pair term, the points riding with their atoms (`owner[i]` is
/// the atom of point `i`, `centers` the atom positions).
pub fn pair_derivatives<R: Real>(
    points: &[[f64; 3]],
    weight: &[R],
    (n, sigma): (&[R], &[R]),
    (b, cutoff): (f64, R),
    (cell, reach): (&Cell, f64),
    (owner, centers): (&[usize], &[[f64; 3]]),
) -> (Vec<R>, [[R; 3]; 3]) {
    let local = locals(n, sigma, b, cutoff);
    let (active, source) = sources(points, weight, owner, &local);
    let kept: Vec<&Source<R>> = source
        .iter()
        .filter(|s| s.wt > R::constant(SOURCE_FLOOR))
        .collect();
    let index = Index::new(
        &kept,
        &source.iter().map(|s| s.exact).collect::<Vec<_>>(),
        cell,
        reach,
    );
    let rows: Vec<([R; 3], [[R; 3]; 3])> = source
        .par_iter()
        .map(|i| {
            let oi = centers[i.owner];
            let mut force = [R::ZERO; 3];
            let mut virial = [[R::ZERO; 3]; 3];
            index.visit(i.exact, |j, t| {
                let j = kept[j];
                let oj = centers[j.owner];
                let d: [R; 3] = std::array::from_fn(|k| i.at[k] - j.at[k] - R::constant(t[k]));
                let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if let Some(p) = pair(i.h, j.h, x, reach) {
                    let w = j.wt * p.slope;
                    let delta: [R; 3] = std::array::from_fn(|k| R::constant(oi[k] - oj[k] - t[k]));
                    for a in 0..3 {
                        force[a] += w * d[a];
                        for c in 0..3 {
                            virial[a][c] += w * d[a] * delta[c];
                        }
                    }
                }
            });
            (
                force.map(|v| R::constant(-3.) * i.wt * v),
                virial.map(|row| row.map(|v| R::constant(-1.5) * i.wt * v)),
            )
        })
        .collect();
    let atoms = centers.len();
    let mut forces = vec![R::ZERO; 3 * atoms];
    let mut virial = [[R::ZERO; 3]; 3];
    for (k, &g) in active.iter().enumerate() {
        for a in 0..3 {
            forces[3 * owner[g] + a] += rows[k].0[a];
            for c in 0..3 {
                virial[a][c] += rows[k].1[a][c];
            }
        }
    }
    (forces, virial)
}
