//! rVV10 nonlocal correlation of a crystal: the pair sum of `atom_centered::nonlocal` with the
//! sources of every lattice image. The kernel falls like `R^-6`, so the sum is cut at `REACH`
//! with a smooth switch (quintic, over the last `SWITCH` Bohr): the energy is that of the switched
//! kernel, and its potentials, forces and stress are exact derivatives of it.
use super::lattice::Cell;
use crate::atom_centered::nonlocal::{locals, seconds, Local, Nonlocal, Second, SOURCE_FLOOR};
use crate::atom_centered::nonlocal_curve::{local, Ser};
use mandacaru_math::Real;
use mandacaru_models::nonlocal::beta;
use rayon::prelude::*;

/// The bins of a [`Kernel`]'s cell list have the side `reach / SPLIT`.
const SPLIT: usize = 2;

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
/// so the work is proportional to the pairs within the reach, not to all pairs. The list is in the
/// scalar of the run: the lattice vectors and the positions enter as `f64` (the cell and the grid
/// store them so) and are converted once, at the entry of [`evaluate`], [`pair_derivatives`] and
/// [`Kernel::new`].
struct Index<R> {
    origin: [R; 3],
    bins: [usize; 3],
    cells: Vec<Vec<u32>>,
    shifts: Vec<[R; 3]>,
    reach: R,
    /// The bin side is `reach / split`.
    split: usize,
}

/// The larger of two values (a plain comparison, so it is the same at either precision).
fn larger<R: Real>(a: R, b: R) -> R {
    if b > a {
        b
    } else {
        a
    }
}

impl<R: Real> Index<R> {
    fn new(kept: &[&Source<R>], targets: &[[R; 3]], cell: &Cell, reach: f64) -> Self {
        Self::with_split(kept, targets, cell, reach, 1)
    }

    /// The cell list with bins of side `reach / split` (`split = 1` is the bin of side `reach`).
    fn with_split(
        kept: &[&Source<R>],
        targets: &[[R; 3]],
        cell: &Cell,
        reach: f64,
        split: usize,
    ) -> Self {
        let reach_r = R::constant(reach);
        let side = reach_r / R::constant(split as f64);
        let big = R::constant(f64::MAX);
        let (mut lo, mut hi) = ([big; 3], [-big; 3]);
        for s in kept {
            for k in 0..3 {
                if s.at[k] < lo[k] {
                    lo[k] = s.at[k];
                }
                if s.at[k] > hi[k] {
                    hi[k] = s.at[k];
                }
            }
        }
        if kept.is_empty() {
            return Self {
                origin: [R::ZERO; 3],
                bins: [0; 3],
                cells: vec![],
                shifts: vec![],
                reach: reach_r,
                split,
            };
        }
        let (mut tlo, mut thi) = ([big; 3], [-big; 3]);
        for p in targets {
            for k in 0..3 {
                if p[k] < tlo[k] {
                    tlo[k] = p[k];
                }
                if p[k] > thi[k] {
                    thi[k] = p[k];
                }
            }
        }
        let bins: [usize; 3] = std::array::from_fn(|k| {
            (((hi[k] - lo[k]) / side).floor_index().max(0) as usize + 1).max(1)
        });
        let mut cells = vec![vec![]; bins[0] * bins[1] * bins[2]];
        for (n, s) in kept.iter().enumerate() {
            let c: [usize; 3] = std::array::from_fn(|k| {
                (((s.at[k] - lo[k]) / side).floor_index().max(0) as usize).min(bins[k] - 1)
            });
            cells[(c[0] * bins[1] + c[1]) * bins[2] + c[2]].push(n as u32);
        }
        // The translations: those within `reach` of the box of target-minus-source separations.
        let a: [[R; 3]; 3] = cell.a.map(|v| v.map(R::constant));
        let b: [[R; 3]; 3] = cell.b.map(|v| v.map(R::constant));
        let tau = R::constant(2. * std::f64::consts::PI);
        let span: [(R, R); 3] = std::array::from_fn(|k| (tlo[k] - hi[k], thi[k] - lo[k]));
        let mut shifts = vec![];
        let range: [i32; 3] = std::array::from_fn(|i| {
            let norm = (b[i][0] * b[i][0] + b[i][1] * b[i][1] + b[i][2] * b[i][2]).sqrt() / tau;
            let width = (0..3).fold(R::ZERO, |m, k| {
                larger(m, larger(span[k].1.mag(), span[k].0.mag()))
            });
            ((width + reach_r) * norm * R::constant(1.75))
                .ceil()
                .floor_index() as i32
                + 1
        });
        let reach_squared = reach_r * reach_r;
        for n0 in -range[0]..=range[0] {
            for n1 in -range[1]..=range[1] {
                for n2 in -range[2]..=range[2] {
                    let t: [R; 3] = std::array::from_fn(|k| {
                        R::constant(n0 as f64) * a[0][k]
                            + R::constant(n1 as f64) * a[1][k]
                            + R::constant(n2 as f64) * a[2][k]
                    });
                    let mut gap = R::ZERO;
                    for k in 0..3 {
                        let d = larger(larger(span[k].0 - t[k], t[k] - span[k].1), R::ZERO);
                        gap += d * d;
                    }
                    if gap < reach_squared {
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
            reach: reach_r,
            split,
        }
    }

    /// The sources in the order of the bins (bin index `(c0 * bins1 + c1) * bins2 + c2`): the
    /// source at each position and the first position of every bin (one more entry at the end).
    /// The sources of a run of bins that differ only in `c2` are contiguous.
    fn layout(&self) -> (Vec<u32>, Vec<usize>) {
        let mut order = Vec::new();
        let mut starts = Vec::with_capacity(self.cells.len() + 1);
        for c in &self.cells {
            starts.push(order.len());
            order.extend_from_slice(c);
        }
        starts.push(order.len());
        (order, starts)
    }

    /// Calls `f(first, last, translation)` for every contiguous run of positions (of
    /// [`Self::layout`]) whose sources may lie within the reach of a target at `p` shifted by a
    /// translation (the exact distance is checked by the caller).
    fn runs(&self, starts: &[usize], p: [R; 3], mut f: impl FnMut(usize, usize, &[R; 3])) {
        let side = self.reach / R::constant(self.split as f64);
        let w = self.split as i64;
        for t in &self.shifts {
            let mut range = [(0usize, 0usize); 3];
            let mut empty = false;
            for k in 0..3 {
                let q = ((p[k] - t[k] - self.origin[k]) / side).floor_index();
                let (lo, hi) = ((q - w).max(0), (q + w).min(self.bins[k] as i64 - 1));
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
                    let base = (c0 * self.bins[1] + c1) * self.bins[2];
                    let (first, last) = (starts[base + range[2].0], starts[base + range[2].1 + 1]);
                    if last > first {
                        f(first, last, t);
                    }
                }
            }
        }
    }
}

/// A source of the pair sum: `w T`, `h`, its position and its atom.
struct Source<R> {
    wt: R,
    h: R,
    at: [R; 3],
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

/// Cached geometry-only spatial index and lattice shift table for periodic rVV10, built once per
/// `(grid, reach)` and reused across every SCF iteration.
pub(crate) struct NonlocalGeo<R: Real> {
    points_r: Vec<[R; 3]>,
    index: Index<R>,
    order: Vec<u32>,
    starts: Vec<usize>,
    packed_at: [Vec<R>; 3],
    reach: f64,
}

impl<R: Real> NonlocalGeo<R> {
    pub(crate) fn new(points: &[[f64; 3]], cell: &Cell, reach: f64) -> Self {
        let points_r: Vec<[R; 3]> = points.iter().map(|p| p.map(R::constant)).collect();
        let dummy: Vec<Source<R>> = points_r
            .iter()
            .map(|&at| Source {
                wt: R::ONE,
                h: R::ZERO,
                at,
                owner: 0,
            })
            .collect();
        let refs: Vec<&Source<R>> = dummy.iter().collect();
        let index = Index::new(&refs, &points_r, cell, reach);
        let (order, starts) = index.layout();
        let m = order.len();
        let mut packed_at: [Vec<R>; 3] = std::array::from_fn(|_| Vec::with_capacity(m));
        for &g in &order {
            let p = points_r[g as usize];
            for k in 0..3 {
                packed_at[k].push(p[k]);
            }
        }
        Self {
            points_r,
            index,
            order,
            starts,
            packed_at,
            reach,
        }
    }
}

/// Evaluates periodic rVV10 using a precomputed [`NonlocalGeo`], skipping repeated cell-list
/// binning and lattice-shift discovery on every SCF iteration.
pub(crate) fn evaluate_cached<R: Real>(
    geo: &NonlocalGeo<R>,
    weight: &[R],
    (n, sigma): (&[R], &[R]),
    (b, cutoff): (f64, R),
) -> Nonlocal<R> {
    let count = geo.points_r.len();
    let local = locals(n, sigma, b, cutoff);
    let m = geo.order.len();
    let mut packed_wt = vec![R::ZERO; m];
    let mut packed_h = vec![R::ZERO; m];
    let floor = R::constant(SOURCE_FLOOR);
    for (s, &g_u) in geo.order.iter().enumerate() {
        let g = g_u as usize;
        if let Some(l) = &local[g] {
            let wt = weight[g] * l.t;
            if wt > floor {
                packed_wt[s] = wt;
                packed_h[s] = l.h;
            }
        }
    }
    let active: Vec<usize> = (0..count).filter(|&g| local[g].is_some()).collect();
    let reach = geo.reach;
    let sums: Vec<(R, R)> = active
        .par_iter()
        .map(|&g| {
            let pi = geo.points_r[g];
            let hi = local[g].as_ref().unwrap().h;
            let (mut f, mut gsum) = (R::ZERO, R::ZERO);
            geo.index.runs(&geo.starts, pi, |first, last, t| {
                for s in first..last {
                    let wt = packed_wt[s];
                    if wt == R::ZERO {
                        continue;
                    }
                    let d0 = pi[0] - geo.packed_at[0][s] - t[0];
                    let d1 = pi[1] - geo.packed_at[1][s] - t[1];
                    let d2 = pi[2] - geo.packed_at[2][s] - t[2];
                    let x = d0 * d0 + d1 * d1 + d2 * d2;
                    if let Some(p) = pair(hi, packed_h[s], x, reach) {
                        f += wt * p.k;
                        gsum += wt * p.dh;
                    }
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
        let wt = weight[g] * l.t;
        out.energy -= R::constant(0.75) * wt * f;
        out.weight_derivative[g] -= three_halves * l.t * f;
        out.density[g] -= three_halves * (f * l.dt_dn + l.t * gsum * l.dh_dn);
        out.sigma[g] -= three_halves * l.t * gsum * l.dh_ds;
    }
    out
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
    let kept: Vec<usize> = (0..source.len())
        .filter(|&k| source[k].wt > R::constant(SOURCE_FLOOR))
        .collect();
    let refs: Vec<&Source<R>> = kept.iter().map(|&k| &source[k]).collect();
    let index = Index::new(
        &refs,
        &source.iter().map(|s| s.at).collect::<Vec<_>>(),
        cell,
        reach,
    );
    let packed = Packed::new(&source, &kept, &index);
    // Every active point is a target and sums over the kept sources within the reach, in the
    // fixed order of the cell list (the runs of the packed arrays visit them in that order): the
    // result does not depend on the thread count.
    let sums: Vec<(R, R)> = source
        .par_iter()
        .map(|i| {
            let (mut f, mut gsum) = (R::ZERO, R::ZERO);
            index.runs(&packed.starts, i.at, |first, last, t| {
                for s in first..last {
                    let d: [R; 3] = std::array::from_fn(|k| i.at[k] - packed.at[k][s] - t[k]);
                    let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if let Some(p) = pair(i.h, packed.h[s], x, reach) {
                        f += packed.wt[s] * p.k;
                        gsum += packed.wt[s] * p.dh;
                    }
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
    let kept: Vec<usize> = (0..source.len())
        .filter(|&k| source[k].wt > R::constant(SOURCE_FLOOR))
        .collect();
    let refs: Vec<&Source<R>> = kept.iter().map(|&k| &source[k]).collect();
    let index = Index::new(
        &refs,
        &source.iter().map(|s| s.at).collect::<Vec<_>>(),
        cell,
        reach,
    );
    let packed = Packed::new(&source, &kept, &index);
    // The atom positions enter as `f64` and are converted once.
    let center: Vec<[R; 3]> = centers.iter().map(|c| c.map(R::constant)).collect();
    let rows: Vec<([R; 3], [[R; 3]; 3])> = source
        .par_iter()
        .map(|i| {
            let oi = center[i.owner];
            let mut force = [R::ZERO; 3];
            let mut virial = [[R::ZERO; 3]; 3];
            index.runs(&packed.starts, i.at, |first, last, t| {
                let shift = *t;
                for s in first..last {
                    let oj = center[source[packed.owner[s]].owner];
                    let d: [R; 3] = std::array::from_fn(|k| i.at[k] - packed.at[k][s] - shift[k]);
                    let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if let Some(p) = pair(i.h, packed.h[s], x, reach) {
                        let w = packed.wt[s] * p.slope;
                        let delta: [R; 3] = std::array::from_fn(|k| oi[k] - oj[k] - t[k]);
                        for a in 0..3 {
                            force[a] += w * d[a];
                            for c in 0..3 {
                                virial[a][c] += w * d[a] * delta[c];
                            }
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

/// The pair kernel with the second derivatives the linear response needs, all times the switch:
/// `K`, `dK/dh_i`, `dK/dh_j`, `d2K/dh_i2` and `d2K/dh_i dh_j`.
struct PairSecond<R> {
    k: R,
    d_i: R,
    d_j: R,
    d_ii: R,
    d_ij: R,
}

#[inline(always)]
fn pair_second<R: Real>(hi: R, hj: R, x: R, reach: f64) -> Option<PairSecond<R>> {
    if x >= R::constant(reach * reach) {
        return None;
    }
    let d1 = hi * x + R::ONE;
    let d2 = hj * x + R::ONE;
    let d3 = (hi + hj) * x + R::constant(2.);
    let (s, _) = switch(x, reach);
    // One division: `1/d1 = d2 d3 / (d1 d2 d3)` and so on.
    let inverse = R::ONE / (d1 * d2 * d3);
    let k = s * inverse;
    let (a, b, c) = (d2 * d3 * inverse, d1 * d3 * inverse, d1 * d2 * inverse);
    Some(PairSecond {
        k,
        d_i: -x * k * (a + c),
        d_j: -x * k * (b + c),
        d_ii: x * x * k * ((a + c) * (a + c) + a * a + c * c),
        d_ij: x * x * k * ((b + c) * (a + c) + c * c),
    })
}

/// The kept sources of a [`Kernel`] in the order of the bins of its cell list.
struct Packed<R> {
    /// The source (index into `Kernel::source`) at each position.
    owner: Vec<usize>,
    /// The first position of every bin, plus the end.
    starts: Vec<usize>,
    wt: Vec<R>,
    h: Vec<R>,
    at: [Vec<R>; 3],
}

impl<R: Real> Packed<R> {
    /// The kept sources (`kept`: indices into `source`) in the bin order of `index`.
    fn new(source: &[Source<R>], kept: &[usize], index: &Index<R>) -> Self {
        let (position, starts) = index.layout();
        let owner: Vec<usize> = position.iter().map(|&q| kept[q as usize]).collect();
        Self {
            wt: owner.iter().map(|&k| source[k].wt).collect(),
            h: owner.iter().map(|&k| source[k].h).collect(),
            at: std::array::from_fn(|a| owner.iter().map(|&k| source[k].at[a]).collect()),
            owner,
            starts,
        }
    }
}

/// The linearization of [`evaluate`] about a ground density: the change of its potentials, the
/// derivative with respect to the density `dV` and the one with respect to `sigma = |grad n|^2`
/// `dS`, under a change `(dn, dsigma)` of the fields at the points. It is the exact second
/// derivative of the pair-sum energy: the pair sums of `F`, `G = dF/dh_i` and `H = d2F/dh_i2` of
/// the ground state are formed once, and every application is one pair sum of the first-order
/// source terms `w T' dn` and `w T dh`.
pub struct Kernel<R> {
    reach: f64,
    weight: Vec<R>,
    local: Vec<Option<Local<R>>>,
    second: Vec<Option<Second<R>>>,
    active: Vec<usize>,
    source: Vec<Source<R>>,
    index: Index<R>,
    /// The kept sources in the order of the bins of `index`, as contiguous arrays.
    packed: Packed<R>,
    /// `F`, `G` and `H` at the active points.
    sums: Vec<[R; 3]>,
    /// The ground potential `dE/d sigma` per unit weight at every point.
    pub sigma_potential: Vec<R>,
}

impl<R: Real> Kernel<R> {
    pub fn new(
        points: &[[f64; 3]],
        weight: &[R],
        (n, sigma): (&[R], &[R]),
        (b, cutoff): (f64, R),
        (cell, reach): (&Cell, f64),
    ) -> Self {
        let count = points.len();
        let local = locals(n, sigma, b, cutoff);
        let second = seconds(n, sigma, b, cutoff);
        let owner = vec![0usize; count];
        let (active, source) = sources(points, weight, &owner, &local);
        let kept: Vec<usize> = (0..source.len())
            .filter(|&k| source[k].wt > R::constant(SOURCE_FLOOR))
            .collect();
        let refs: Vec<&Source<R>> = kept.iter().map(|&k| &source[k]).collect();
        // Bins of half the reach: a third of the sources in the bins around a target are within
        // its reach (a seventh with bins of the reach itself).
        let index = Index::with_split(
            &refs,
            &source.iter().map(|s| s.at).collect::<Vec<_>>(),
            cell,
            reach,
            SPLIT,
        );
        let packed = Packed::new(&source, &kept, &index);
        let sums: Vec<[R; 3]> = source
            .par_iter()
            .map(|i| {
                let (mut f, mut g, mut h) = (R::ZERO, R::ZERO, R::ZERO);
                index.runs(&packed.starts, i.at, |first, last, t| {
                    let shifted: [R; 3] = std::array::from_fn(|k| i.at[k] - t[k]);
                    for s in first..last {
                        let d: [R; 3] = std::array::from_fn(|k| shifted[k] - packed.at[k][s]);
                        let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if let Some(p) = pair_second(i.h, packed.h[s], x, reach) {
                            f += packed.wt[s] * p.k;
                            g += packed.wt[s] * p.d_i;
                            h += packed.wt[s] * p.d_ii;
                        }
                    }
                });
                [f, g, h]
            })
            .collect();
        let mut sigma_potential = vec![R::ZERO; count];
        for (k, &g) in active.iter().enumerate() {
            let l = local[g].as_ref().unwrap();
            sigma_potential[g] = R::constant(-1.5) * l.t * sums[k][1] * l.dh_ds;
        }
        Self {
            reach,
            weight: weight.to_vec(),
            local,
            second,
            active,
            source,
            index,
            packed,
            sums,
            sigma_potential,
        }
    }

    /// `(dV, dS)` at every point for the change `(dn, dsigma)` (zero where the ground density is
    /// below the cutoff).
    pub fn apply(&self, dn: &[R], dsigma: &[R]) -> (Vec<R>, Vec<R>) {
        let count = self.local.len();
        let reach = self.reach;
        // The first-order sources of the active points and their change of `h`.
        let dh: Vec<R> = self
            .active
            .iter()
            .map(|&g| {
                let l = self.local[g].as_ref().unwrap();
                l.dh_dn * dn[g] + l.dh_ds * dsigma[g]
            })
            .collect();
        let p: Vec<R> = self
            .active
            .iter()
            .map(|&g| {
                let l = self.local[g].as_ref().unwrap();
                self.weight[g] * l.dt_dn * dn[g]
            })
            .collect();
        let r: Vec<R> = self
            .source
            .iter()
            .zip(&dh)
            .map(|(s, d)| s.wt * *d)
            .collect();
        // The first-order sources in the order of the packed arrays.
        let ps: Vec<R> = self.packed.owner.iter().map(|&k| p[k]).collect();
        let rs: Vec<R> = self.packed.owner.iter().map(|&k| r[k]).collect();
        let pairs: Vec<[R; 2]> = self
            .source
            .par_iter()
            .map(|i| {
                let (mut df, mut dg) = (R::ZERO, R::ZERO);
                self.index
                    .runs(&self.packed.starts, i.at, |first, last, t| {
                        let shifted: [R; 3] = std::array::from_fn(|k| i.at[k] - t[k]);
                        for s in first..last {
                            let d: [R; 3] =
                                std::array::from_fn(|k| shifted[k] - self.packed.at[k][s]);
                            let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if let Some(q) = pair_second(i.h, self.packed.h[s], x, reach) {
                                df += ps[s] * q.k + rs[s] * q.d_j;
                                dg += ps[s] * q.d_i + rs[s] * q.d_ij;
                            }
                        }
                    });
                [df, dg]
            })
            .collect();
        let (mut d_v, mut d_s) = (vec![R::ZERO; count], vec![R::ZERO; count]);
        let c = R::constant(-1.5);
        for (k, &g) in self.active.iter().enumerate() {
            let l = self.local[g].as_ref().unwrap();
            let sec = self.second[g].as_ref().unwrap();
            let [f, gs, hs] = self.sums[k];
            let (dnk, dsk) = (dn[g], dsigma[g]);
            let d_t = l.dt_dn * dnk;
            let d_f = pairs[k][0] + gs * dh[k];
            let d_g = pairs[k][1] + hs * dh[k];
            let d_hn = sec.h_nn * dnk + sec.h_ns * dsk;
            let d_hs = sec.h_ns * dnk + sec.h_ss * dsk;
            d_v[g] = c
                * (d_f * l.dt_dn
                    + f * sec.t2 * dnk
                    + d_t * gs * l.dh_dn
                    + l.t * d_g * l.dh_dn
                    + l.t * gs * d_hn);
            d_s[g] = c * (d_t * gs * l.dh_ds + l.t * d_g * l.dh_ds + l.t * gs * d_hs);
        }
        (d_v, d_s)
    }
}

/// The first or second derivative, along a change of the density, of everything the pair sum
/// gives: the point potentials, the energy per unit weight and the explicit pair derivative.
pub struct Curve<R> {
    /// `dE/dn` per unit weight.
    pub scalar: Vec<R>,
    /// `dE/d(grad n)` per unit weight.
    pub vector: [Vec<R>; 3],
    /// The derivative of the energy with respect to the weight of each point.
    pub energy: Vec<R>,
    /// The gradient of [`pair_derivatives`] (`3 * atoms`) and its strain derivative.
    pub force: Vec<R>,
    pub virial: [[R; 3]; 3],
}

/// The pair sum along `n + t dn` (gradients `grad + t dgrad`): the first and the second
/// derivative at `t = 0` of the fields of [`evaluate`] and of [`pair_derivatives`], by truncated
/// Taylor series of the same expressions (one pass over the pairs for both).
#[allow(clippy::too_many_arguments)]
pub fn curve<R: Real>(
    points: &[[f64; 3]],
    weight: &[R],
    (n, grad): (&[R], &[Vec<R>; 3]),
    (dn, dgrad): (&[R], &[Vec<R>; 3]),
    (b, cutoff): (f64, R),
    (cell, reach): (&Cell, f64),
    (owner, centers): (&[usize], &[[f64; 3]]),
) -> [Curve<R>; 2] {
    let count = points.len();
    let two = R::constant(2.);
    let zero = Ser::constant(R::ZERO);
    let active: Vec<usize> = (0..count).filter(|&g| n[g] > cutoff).collect();
    let density = |g: usize| Ser([n[g], dn[g], R::ZERO]);
    let locals_of: Vec<_> = active
        .iter()
        .map(|&g| {
            let dot = |a: &[Vec<R>; 3], b: &[Vec<R>; 3]| -> R {
                (0..3).fold(R::ZERO, |s, k| s + a[k][g] * b[k][g])
            };
            let sigma = Ser([dot(grad, grad), two * dot(grad, dgrad), dot(dgrad, dgrad)]);
            local(density(g), sigma, b)
        })
        .collect();
    // The ground state decides which sources the sum keeps and where they are.
    let source: Vec<Source<R>> = active
        .iter()
        .zip(&locals_of)
        .map(|(&g, l)| Source {
            wt: weight[g] * l.t.0[0],
            h: l.h.0[0],
            at: points[g].map(R::constant),
            owner: owner[g],
        })
        .collect();
    let weighted: Vec<Ser<R>> = active
        .iter()
        .zip(&locals_of)
        .map(|(&g, l)| l.t.scale(weight[g]))
        .collect();
    let kept: Vec<usize> = (0..source.len())
        .filter(|&k| source[k].wt > R::constant(SOURCE_FLOOR))
        .collect();
    let refs: Vec<&Source<R>> = kept.iter().map(|&k| &source[k]).collect();
    let index = Index::new(
        &refs,
        &source.iter().map(|s| s.at).collect::<Vec<_>>(),
        cell,
        reach,
    );
    let packed = Packed::new(&source, &kept, &index);
    let center: Vec<[R; 3]> = centers.iter().map(|c| c.map(R::constant)).collect();
    // `F`, `G = dF/dh_i`, the force and the virial of each target.
    type Row<R> = (Ser<R>, Ser<R>, [Ser<R>; 3], [[Ser<R>; 3]; 3]);
    let rows: Vec<Row<R>> = (0..source.len())
        .into_par_iter()
        .map(|target| {
            let i = &source[target];
            let hi = locals_of[target].h;
            let oi = center[i.owner];
            let (mut f, mut gsum) = (zero, zero);
            let mut force = [zero; 3];
            let mut virial = [[zero; 3]; 3];
            index.runs(&packed.starts, i.at, |first, last, t| {
                for s in first..last {
                    let j = packed.owner[s];
                    let oj = center[source[j].owner];
                    let d: [R; 3] = std::array::from_fn(|k| i.at[k] - packed.at[k][s] - t[k]);
                    let x = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if x >= R::constant(reach * reach) {
                        continue;
                    }
                    let hj = locals_of[j].h;
                    let one = Ser::constant(R::ONE);
                    let d1 = hi.scale(x) + one;
                    let d2 = hj.scale(x) + one;
                    let d3 = (hi + hj).scale(x) + Ser::constant(two);
                    let d12 = d1 * d2;
                    let k = (d12 * d3).inverse();
                    let k2 = k * k;
                    let (sw, dsw) = switch(x, reach);
                    let wt = weighted[j];
                    f += (wt * k).scale(sw);
                    gsum -= (wt * k2 * (d2 * d3 + d12)).scale(x * sw);
                    let slope = k.scale(dsw)
                        - (k2 * (hi * d2 * d3 + hj * d1 * d3 + (hi + hj) * d12)).scale(sw);
                    let w = wt * slope;
                    let delta: [R; 3] = std::array::from_fn(|k| oi[k] - oj[k] - t[k]);
                    for a in 0..3 {
                        force[a] += w.scale(d[a]);
                        for c in 0..3 {
                            virial[a][c] += w.scale(d[a] * delta[c]);
                        }
                    }
                }
            });
            let wi = weighted[target];
            (
                f,
                gsum,
                force.map(|v| (wi * v).scale(R::constant(-3.))),
                virial.map(|row| row.map(|v| (wi * v).scale(R::constant(-1.5)))),
            )
        })
        .collect();
    let take = |s: Ser<R>| [s.0[1], two * s.0[2]];
    let empty = || Curve {
        scalar: vec![R::ZERO; count],
        vector: std::array::from_fn(|_| vec![R::ZERO; count]),
        energy: vec![R::ZERO; count],
        force: vec![R::ZERO; 3 * centers.len()],
        virial: [[R::ZERO; 3]; 3],
    };
    let mut out = [empty(), empty()];
    let correction = R::constant(beta(b));
    let three_halves = R::constant(1.5);
    let mut force = vec![[zero; 3]; centers.len()];
    let mut virial = [[zero; 3]; 3];
    for (k, &g) in active.iter().enumerate() {
        let l = &locals_of[k];
        let (f, gs, ref pair_force, ref pair_virial) = rows[k];
        let energy = take(density(g).scale(correction) - (l.t * f).scale(three_halves));
        let scalar = take(
            Ser::constant(correction) - (f * l.dt_dn + l.t * gs * l.dh_dn).scale(three_halves),
        );
        let slope = -(l.t * gs * l.dh_ds).scale(three_halves);
        let flux: [[R; 2]; 3] =
            std::array::from_fn(|a| take(slope * Ser([grad[a][g], dgrad[a][g], R::ZERO])));
        for (order, curve) in out.iter_mut().enumerate() {
            curve.energy[g] = energy[order];
            curve.scalar[g] = scalar[order];
            for a in 0..3 {
                curve.vector[a][g] = two * flux[a][order];
            }
        }
        for a in 0..3 {
            force[owner[g]][a] += pair_force[a];
            for c in 0..3 {
                virial[a][c] += pair_virial[a][c];
            }
        }
    }
    for (order, curve) in out.iter_mut().enumerate() {
        for (atom, f) in force.iter().enumerate() {
            for a in 0..3 {
                curve.force[3 * atom + a] = take(f[a])[order];
            }
        }
        curve.virial = virial.map(|row| row.map(|v| take(v)[order]));
    }
    out
}
