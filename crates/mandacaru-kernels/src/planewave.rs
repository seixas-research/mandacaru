//! Sums over reciprocal vectors at batches of points, for the lattice electrostatics.
//!
//! The phase of the vector `(n0, n1, n2)` at a point is the product of three one-axis phases,
//! `(e0 e1) e2`, and the sums here take it from the one-axis tables of the point. Every
//! accumulator receives its terms in the order of the vector list, one product and one addition
//! at a time, so a result has the bits of the plain loop over one point and one vector: the
//! lanes of a batch are independent accumulators, and no multiplication is fused.
//!
//! On x86-64 the loops are also compiled for AVX2 (without FMA, which would change the bits) and
//! that build is taken when the processor has it.
use std::ops::{Add, Mul, Neg, Sub};

/// The points of one batch.
pub const LANES: usize = 8;

/// The scalar of an accumulator: `f64` or `f32`. The phases are formed in `f64` and rounded once.
pub trait PhaseScalar:
    Copy
    + Default
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
    + Send
    + Sync
{
    /// An `f64` rounded into this scalar.
    fn rounded(value: f64) -> Self;
}
impl PhaseScalar for f64 {
    #[inline(always)]
    fn rounded(value: f64) -> Self {
        value
    }
}
impl PhaseScalar for f32 {
    #[inline(always)]
    fn rounded(value: f64) -> Self {
        value as f32
    }
}

/// Consecutive vectors of the list that share `(n0, n1)` and count `n2` upwards.
#[derive(Clone, Copy)]
struct Run {
    first: usize,
    len: usize,
    /// The table rows (`n + reach`) of the first vector.
    row: [usize; 3],
}

/// A list of reciprocal vectors prepared for the tables of one-axis phases.
pub struct Vectors {
    runs: Vec<Run>,
    len: usize,
    reach: [usize; 3],
}

impl Vectors {
    /// The vectors `indices` with every `|n_i| <= reach_i`.
    ///
    /// # Panics
    ///
    /// When an index lies beyond the reach.
    #[must_use]
    pub fn new(indices: impl IntoIterator<Item = [i32; 3]>, reach: [i32; 3]) -> Self {
        let mut runs: Vec<Run> = vec![];
        let mut len = 0;
        for n in indices {
            let row: [usize; 3] = std::array::from_fn(|i| {
                assert!(n[i].abs() <= reach[i], "a vector beyond the reach");
                (n[i] + reach[i]) as usize
            });
            match runs.last_mut() {
                Some(r)
                    if r.row[0] == row[0] && r.row[1] == row[1] && r.row[2] + r.len == row[2] =>
                {
                    r.len += 1;
                }
                _ => runs.push(Run {
                    first: len,
                    len: 1,
                    row,
                }),
            }
            len += 1;
        }
        Self {
            runs,
            len,
            reach: reach.map(|r| r.max(0) as usize),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Empty tables of `L` points for these vectors.
    #[must_use]
    pub fn phases<const L: usize>(&self) -> Phases<L> {
        Phases {
            cos: std::array::from_fn(|i| vec![[0.; L]; 2 * self.reach[i] + 1]),
            sin: std::array::from_fn(|i| vec![[0.; L]; 2 * self.reach[i] + 1]),
        }
    }
}

/// The one-axis phases of `L` points: `cos[axis][n + reach][lane]` and `sin` likewise.
pub struct Phases<const L: usize> {
    cos: [Vec<[f64; L]>; 3],
    sin: [Vec<[f64; L]>; 3],
}

impl<const L: usize> Phases<L> {
    /// Sets one lane from the `(cos, sin)` tables of a point, each over `-reach..=reach`.
    ///
    /// # Panics
    ///
    /// When a table does not have the length of its axis.
    pub fn set(&mut self, lane: usize, tables: [&[(f64, f64)]; 3]) {
        for (axis, table) in tables.iter().enumerate() {
            assert_eq!(
                table.len(),
                self.cos[axis].len(),
                "a table of another reach"
            );
            for (n, &(c, s)) in table.iter().enumerate() {
                self.cos[axis][n][lane] = c;
                self.sin[axis][n][lane] = s;
            }
        }
    }
}

/// Calls `run` once, compiled for AVX2 when the processor has it.
#[inline(always)]
fn dispatch<O>(run: impl FnOnce() -> O) -> O {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            /// # Safety
            ///
            /// The processor has AVX2.
            #[target_feature(enable = "avx2")]
            unsafe fn avx2<O>(run: impl FnOnce() -> O) -> O {
                run()
            }
            // SAFETY: the feature was detected on this processor.
            return unsafe { avx2(run) };
        }
    }
    run()
}

/// The phase `(e0 e1)` of a run at every lane.
macro_rules! leading {
    ($phases:ident, $run:ident) => {{
        let (c0, s0) = (&$phases.cos[0][$run.row[0]], &$phases.sin[0][$run.row[0]]);
        let (c1, s1) = (&$phases.cos[1][$run.row[1]], &$phases.sin[1][$run.row[1]]);
        let mut c = [0.; L];
        let mut s = [0.; L];
        for l in 0..L {
            c[l] = c0[l] * c1[l] - s0[l] * s1[l];
            s[l] = c0[l] * s1[l] + s0[l] * c1[l];
        }
        (c, s)
    }};
}

/// `sum_G a_G cos(G.r) - b_G sin(G.r)` of every lane, `coefficients[G] = (a_G, b_G)`.
///
/// # Panics
///
/// When the coefficients are not one per vector.
#[must_use]
pub fn sum<T: PhaseScalar, const L: usize>(
    vectors: &Vectors,
    phases: &Phases<L>,
    coefficients: &[(T, T)],
) -> [T; L] {
    assert_eq!(coefficients.len(), vectors.len);
    dispatch(
        #[inline(always)]
        || {
            let mut total = [T::default(); L];
            for run in &vectors.runs {
                let (c01, s01) = leading!(phases, run);
                let c2 = &phases.cos[2][run.row[2]..run.row[2] + run.len];
                let s2 = &phases.sin[2][run.row[2]..run.row[2] + run.len];
                let own = &coefficients[run.first..run.first + run.len];
                for ((&(a, b), c2), s2) in own.iter().zip(c2).zip(s2) {
                    for l in 0..L {
                        let c = T::rounded(c01[l] * c2[l] - s01[l] * s2[l]);
                        let s = T::rounded(c01[l] * s2[l] + s01[l] * c2[l]);
                        total[l] = total[l] + (a * c - b * s);
                    }
                }
            }
            total
        },
    )
}

/// Adds `-(a_{G,j} sin(G.r) + b_{G,j} cos(G.r)) G` of every lane to `totals[j][axis][lane]`:
/// `coefficients[G * totals.len() + j] = (a, b)` and `components[G]` the vector `G`.
///
/// # Panics
///
/// When the lengths do not agree.
pub fn gradients<T: PhaseScalar, const L: usize>(
    vectors: &Vectors,
    phases: &Phases<L>,
    components: &[[f64; 3]],
    coefficients: &[(T, T)],
    totals: &mut [[[T; L]; 3]],
) {
    let sets = totals.len();
    assert_eq!(components.len(), vectors.len);
    assert_eq!(coefficients.len(), vectors.len * sets);
    if sets == 0 {
        return;
    }
    dispatch(
        #[inline(always)]
        || {
            for run in &vectors.runs {
                let (c01, s01) = leading!(phases, run);
                for k in 0..run.len {
                    let ig = run.first + k;
                    let c2 = &phases.cos[2][run.row[2] + k];
                    let s2 = &phases.sin[2][run.row[2] + k];
                    let mut c = [T::default(); L];
                    let mut s = [T::default(); L];
                    for l in 0..L {
                        c[l] = T::rounded(c01[l] * c2[l] - s01[l] * s2[l]);
                        s[l] = T::rounded(c01[l] * s2[l] + s01[l] * c2[l]);
                    }
                    let g = components[ig].map(T::rounded);
                    for (total, &(a, b)) in totals
                        .iter_mut()
                        .zip(&coefficients[ig * sets..(ig + 1) * sets])
                    {
                        let mut amount = [T::default(); L];
                        for l in 0..L {
                            amount[l] = -(a * s[l] + b * c[l]);
                        }
                        for (total, &g) in total.iter_mut().zip(&g) {
                            for l in 0..L {
                                total[l] = total[l] + amount[l] * g;
                            }
                        }
                    }
                }
            }
        },
    );
}

/// The transposed sum of one point: `re[G] += w cos(G.r)`, `im[G] -= w sin(G.r)`.
///
/// # Panics
///
/// When `re` and `im` are not one per vector.
pub fn project<T: PhaseScalar>(
    vectors: &Vectors,
    phases: &Phases<1>,
    weight: T,
    re: &mut [T],
    im: &mut [T],
) {
    const L: usize = 1;
    assert_eq!(re.len(), vectors.len);
    assert_eq!(im.len(), vectors.len);
    dispatch(
        #[inline(always)]
        || {
            for run in &vectors.runs {
                let (c01, s01) = leading!(phases, run);
                let (c01, s01) = (c01[0], s01[0]);
                let c2 = phases.cos[2][run.row[2]..run.row[2] + run.len].as_flattened();
                let s2 = phases.sin[2][run.row[2]..run.row[2] + run.len].as_flattened();
                let re = &mut re[run.first..run.first + run.len];
                let im = &mut im[run.first..run.first + run.len];
                for k in 0..run.len {
                    let c = T::rounded(c01 * c2[k] - s01 * s2[k]);
                    let s = T::rounded(c01 * s2[k] + s01 * c2[k]);
                    re[k] = re[k] + weight * c;
                    im[k] = im[k] - weight * s;
                }
            }
        },
    );
}

/// The weighted moments of one point for every vector: with `c, s` its phase, `sums[G]` gains
/// `[w c, w s, w c o_x, w c o_y, w c o_z, w s o_x, w s o_y, w s o_z]`.
///
/// # Panics
///
/// When `sums` is not one row per vector.
pub fn moments<T: PhaseScalar>(
    vectors: &Vectors,
    phases: &Phases<1>,
    weight: T,
    offset: [T; 3],
    sums: &mut [[T; 8]],
) {
    const L: usize = 1;
    assert_eq!(sums.len(), vectors.len);
    dispatch(
        #[inline(always)]
        || {
            for run in &vectors.runs {
                let (c01, s01) = leading!(phases, run);
                let (c01, s01) = (c01[0], s01[0]);
                let c2 = phases.cos[2][run.row[2]..run.row[2] + run.len].as_flattened();
                let s2 = phases.sin[2][run.row[2]..run.row[2] + run.len].as_flattened();
                for (k, e) in sums[run.first..run.first + run.len].iter_mut().enumerate() {
                    let c = T::rounded(c01 * c2[k] - s01 * s2[k]);
                    let s = T::rounded(c01 * s2[k] + s01 * c2[k]);
                    let (wc, ws) = (weight * c, weight * s);
                    e[0] = e[0] + wc;
                    e[1] = e[1] + ws;
                    for j in 0..3 {
                        e[2 + j] = e[2 + j] + wc * offset[j];
                        e[5 + j] = e[5 + j] + ws * offset[j];
                    }
                }
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const REACH: i32 = 3;

    fn table(s: f64) -> Vec<(f64, f64)> {
        (-REACH..=REACH)
            .map(|n| {
                let a = std::f64::consts::TAU * f64::from(n) * s;
                (a.cos(), a.sin())
            })
            .collect()
    }

    /// The batched sums have the bits of the loop over one point and one vector.
    #[test]
    fn batched_sums_have_the_bits_of_the_plain_loop() {
        let mut list = vec![];
        for n0 in -REACH..=REACH {
            for n1 in -2..=1 {
                // Gaps in `n2` end a run.
                list.extend(
                    (-REACH..=REACH)
                        .filter(|&n2| (n0 + n2) % 3 != 0)
                        .map(|n2| [n0, n1, n2]),
                );
            }
        }
        let vectors = Vectors::new(list.iter().copied(), [REACH; 3]);
        let coefficients: Vec<(f64, f64)> = (0..list.len())
            .map(|i| ((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()))
            .collect();
        let components: Vec<[f64; 3]> = list.iter().map(|n| n.map(f64::from)).collect();
        let tables: Vec<[Vec<(f64, f64)>; 3]> = (0..LANES)
            .map(|p| std::array::from_fn(|k| table(0.013 * (p + 1) as f64 + 0.21 * k as f64)))
            .collect();
        let mut phases = vectors.phases::<LANES>();
        for (lane, t) in tables.iter().enumerate() {
            phases.set(lane, [&t[0], &t[1], &t[2]]);
        }
        let values = sum(&vectors, &phases, &coefficients);
        let mut slopes = [[[0.; LANES]; 3]];
        gradients(&vectors, &phases, &components, &coefficients, &mut slopes);
        for (lane, t) in tables.iter().enumerate() {
            let mut one = vectors.phases::<1>();
            one.set(0, [&t[0], &t[1], &t[2]]);
            let (mut re, mut im) = (vec![0.; list.len()], vec![0.; list.len()]);
            project(&vectors, &one, 0.4, &mut re, &mut im);
            let mut sums = vec![[0.; 8]; list.len()];
            moments(&vectors, &one, 0.4, [0.1, -0.2, 0.3], &mut sums);
            let (mut value, mut slope) = (0., [0.; 3]);
            for (i, n) in list.iter().enumerate() {
                let [(c0, s0), (c1, s1), (c2, s2)] =
                    std::array::from_fn(|k| t[k][(n[k] + REACH) as usize]);
                let (c01, s01) = (c0 * c1 - s0 * s1, c0 * s1 + s0 * c1);
                let (c, s) = (c01 * c2 - s01 * s2, c01 * s2 + s01 * c2);
                let (a, b) = coefficients[i];
                value += a * c - b * s;
                let amount = -(a * s + b * c);
                for k in 0..3 {
                    slope[k] += amount * components[i][k];
                }
                assert_eq!((re[i], im[i]), (0.4 * c, -(0.4 * s)));
                assert_eq!((sums[i][0], sums[i][1]), (0.4 * c, 0.4 * s));
                assert_eq!(sums[i][3], 0.4 * c * -0.2);
                assert_eq!(sums[i][7], 0.4 * s * 0.3);
            }
            assert_eq!(values[lane].to_bits(), value.to_bits());
            for k in 0..3 {
                assert_eq!(slopes[0][k][lane].to_bits(), slope[k].to_bits());
            }
        }
    }
}
