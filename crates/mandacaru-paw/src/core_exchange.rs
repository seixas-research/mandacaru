//! The exchange of the valence with a frozen core, one-center, for the PAW Hartree-Fock
//! Hamiltonian.
//!
//! A frozen core subshell `(n_c, l_c)` holding `q_c` electrons, spherically averaged (a closed
//! shell is spherical already), exchanges with a valence function of angular momentum `l`
//! through every multipole `L` the triangle `(l, L, l_c)` allows. Summed over the core's `m_c`,
//! the matrix of the core-valence exchange between two partial waves `phi_i`, `phi_j` of the
//! channel is diagonal in `m` and the same for every `m`:
//!
//! ```text
//! X_ij = - sum_c (q_c / 2) sum_L (l L l_c; 0 0 0)^2 R^L[phi_i R_c, phi_j R_c]
//! ```
//!
//! with `R_c = u_c / r` the core's radial function (the record's `core_wave` is `u_c`), `q_c / 2`
//! the electrons of one spin (the valence electron exchanges with its own spin), and `R^L` the
//! radial Slater integral of `pair_tables::coulomb`, symmetrized over its two arguments because
//! the discrete kernel is not exactly symmetric. For a closed `s` core (`q_c = 2`, `l_c = 0`) only
//! `L = l` survives, with `(l l 0; 0 0 0)^2 = 1 / (2l + 1)`: the term the PAW Hartree-Fock
//! Hamiltonian has used since it existed for a single closed 1s shell.
//!
//! [`FrozenCore`] is the core of a record's stored states, one owner for the molecule and the
//! PAW-LCAO supercell (`molecular::paw::data::Species`): it refuses, by reason, a core with no
//! operator (a subshell that is not closed, states that do not hold the core's electrons or do
//! not reproduce the stored core density). The operator enters the one-center coupling in the raw
//! projector basis as `V^-1 X V^-T`.
use super::{
    invalid,
    onecenter_radial::{long_range_radial_kernel_rows_in, three_j_squared_in},
    pair_tables::coulomb,
};
use mandacaru_math::{
    raised_tolerance, smearing::Erfc, spline::simpson_weights, Context, Real, Result,
};
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// Largest pointwise difference between the density of a record's core states and its stored
/// core density, relative to the stored density's peak.
pub const DENSITY_TOLERANCE: f64 = 1e-7;
/// Largest difference (electrons) between the charge of a record's core states and its stored
/// core charge.
pub const CHARGE_TOLERANCE: f64 = 1e-7;

/// One frozen core subshell on the radial grid.
pub struct CoreShell<'a, R: Real = f64> {
    pub l: usize,
    /// Electrons in the subshell, `0 < occupation <= 2 (2l + 1)`.
    pub occupation: f64,
    /// `R(r) = u(r) / r` on the grid, in the scalar of the exchange.
    pub radial: &'a [R],
}

/// `X_ij` of the partial waves `waves` (on `r`, in the layout the species stores them) of the
/// channel `l`, over the first `extent` points of the grid (the core's support).
pub fn core_valence_exchange<W: AsRef<[f64]>>(
    r: &[f64],
    l: usize,
    waves: &[W],
    core: &[CoreShell<'_>],
    extent: usize,
) -> Result<DMatrix<f64>> {
    core_valence_exchange_in::<f64, W>(r, l, waves, core, extent)
}

/// [`core_valence_exchange`] in the scalar `R` of the radial arrays (the one implementation:
/// float64 is the arithmetic it always was).
pub fn core_valence_exchange_in<R: Real, W: AsRef<[R]>>(
    r: &[R],
    l: usize,
    waves: &[W],
    core: &[CoreShell<'_, R>],
    extent: usize,
) -> Result<DMatrix<R>> {
    let (pairs_of, terms) = pairs_and_terms(r, l, waves, core, extent)?;
    Ok(assemble(
        &r[..extent],
        core,
        waves.len(),
        &pairs_of,
        &terms,
        None,
    ))
}

/// Screened `erfc(omega R)/R` core-valence exchange `X_ij^SR(omega)` of the channel `l` over the
/// first `extent` points of `r` (bare [`core_valence_exchange`] when `omega == 0`).
pub fn screened_core_valence_exchange<W: AsRef<[f64]>>(
    ctx: &Context,
    r: &[f64],
    l: usize,
    waves: &[W],
    core: &[CoreShell<'_>],
    extent: usize,
    omega: f64,
) -> Result<DMatrix<f64>> {
    screened_core_valence_exchange_in(ctx, r, l, waves, core, extent, omega)
}

/// [`screened_core_valence_exchange`] in the scalar `R` of the radial grid, the waves and the
/// core: the screened kernel, its contractions and the multipole sums are `R`'s (at `f64` the same
/// operations).
pub fn screened_core_valence_exchange_in<R: Real + Erfc, W: AsRef<[R]>>(
    ctx: &Context,
    r: &[R],
    l: usize,
    waves: &[W],
    core: &[CoreShell<'_, R>],
    extent: usize,
    omega: f64,
) -> Result<DMatrix<R>> {
    if !omega.is_finite() || omega < 0. {
        return Err(invalid("omega must be finite and nonnegative"));
    }
    if omega == 0. {
        return core_valence_exchange_in::<R, W>(r, l, waves, core, extent);
    }
    let (pairs_of, terms) = pairs_and_terms(r, l, waves, core, extent)?;
    let r = &r[..extent];
    let screened = screened_contractions(ctx, omega, r, &pairs_of, &terms)?;
    Ok(assemble(
        r,
        core,
        waves.len(),
        &pairs_of,
        &terms,
        Some(&screened),
    ))
}

/// The core's radial functions times the waves, and the multipoles the triangle keeps (the
/// checks of the arguments first).
#[allow(clippy::type_complexity)]
fn pairs_and_terms<R: Real, W: AsRef<[R]>>(
    r: &[R],
    l: usize,
    waves: &[W],
    core: &[CoreShell<'_, R>],
    extent: usize,
) -> Result<(Vec<Vec<Vec<R>>>, Vec<Vec<(usize, R)>>)> {
    if extent < 4 || extent > r.len() {
        return Err(invalid("invalid core radial extent"));
    }
    if waves.iter().any(|w| w.as_ref().len() < extent)
        || core.iter().any(|c| c.radial.len() < extent)
    {
        return Err(invalid(
            "a wave or a core orbital is shorter than the core's extent",
        ));
    }
    for shell in core {
        let capacity = (2 * (2 * shell.l + 1)) as f64;
        if !(shell.occupation > 0. && shell.occupation <= capacity + 1e-12) {
            return Err(invalid(format!(
                "a core subshell with l = {} holds {} electrons",
                shell.l, shell.occupation
            )));
        }
    }
    let pairs_of: Vec<Vec<Vec<R>>> = core
        .iter()
        .map(|shell| {
            waves
                .iter()
                .map(|w| {
                    let w = w.as_ref();
                    (0..extent).map(|k| w[k] * shell.radial[k]).collect()
                })
                .collect()
        })
        .collect();
    let mut terms: Vec<Vec<(usize, R)>> = Vec::with_capacity(core.len());
    for shell in core {
        let mut kept = Vec::new();
        for big_l in l.abs_diff(shell.l)..=l + shell.l {
            let angular = three_j_squared_in::<R>(l, big_l, shell.l)?;
            if angular != R::ZERO {
                kept.push((big_l, angular));
            }
        }
        terms.push(kept);
    }
    Ok((pairs_of, terms))
}

/// `X_ij = sum_s sum_L -(q_s / 2) (l L l_s; 0 0 0)^2 (R^L_ij - long_ij)`, `long` the screened
/// kernel's contraction when `screened` has it (zero otherwise).
fn assemble<R: Real>(
    r: &[R],
    core: &[CoreShell<'_, R>],
    refs: usize,
    pairs_of: &[Vec<Vec<R>>],
    terms: &[Vec<(usize, R)>],
    screened: Option<&Vec<Vec<Vec<Vec<R>>>>>,
) -> DMatrix<R> {
    let mut out = DMatrix::<R>::zeros(refs, refs);
    let half = R::constant(0.5);
    for (s, shell) in core.iter().enumerate() {
        let pairs = &pairs_of[s];
        for (t, &(big_l, angular)) in terms[s].iter().enumerate() {
            let factor = -half * R::constant(shell.occupation) * angular;
            let contracted = screened.map(|c| &c[s][t]);
            for i in 0..refs {
                for j in i..refs {
                    let bare = half
                        * (coulomb(r, &pairs[i], &pairs[j], big_l)
                            + coulomb(r, &pairs[j], &pairs[i], big_l));
                    let long = match &contracted {
                        Some(rows) => {
                            let dot = |a: &[R], b: &[R]| -> R {
                                a.iter()
                                    .zip(b)
                                    .map(|(x, y)| *x * *y)
                                    .fold(-R::ZERO, |sum, term| sum + term)
                            };
                            half * (dot(&pairs[i], &rows[j]) + dot(&pairs[j], &rows[i]))
                        }
                        None => R::ZERO,
                    };
                    let val = factor * (bare - long);
                    out[(i, j)] += val;
                    if j != i {
                        out[(j, i)] += val;
                    }
                }
            }
        }
    }
    out
}

/// Bytes of the screened kernel's rows a block of [`screened_contractions`] holds at a time.
const KERNEL_BLOCK_BYTES: usize = 64 << 20;

/// `weights[row] * sum_j K_L[row, j] w_j pair_j` for every core subshell `s`, kept multipole
/// `terms[s][t] = (L, _)` and wave `p`, the long-range `erf(omega R)/R` side of the screened
/// exchange (`out[s][t][p][row]`, `w_j = weights[j] * pair_j`). `K_L` is `extent x extent` for each
/// of the levels, which for a core as extended as gold's (thousands of points) is gigabytes, so it
/// is made [`KERNEL_BLOCK_BYTES`] of rows at a time and contracted at once: each entry of a
/// row is the same number the whole kernel holds, summed in the same order, so the result is the
/// one the dense kernel gives.
fn screened_contractions<R: Real + Erfc>(
    ctx: &Context,
    omega: f64,
    r: &[R],
    pairs_of: &[Vec<Vec<R>>],
    terms: &[Vec<(usize, R)>],
) -> Result<Vec<Vec<Vec<Vec<R>>>>> {
    let extent = r.len();
    let mut levels: Vec<usize> = terms.iter().flatten().map(|&(big_l, _)| big_l).collect();
    levels.sort_unstable();
    levels.dedup();
    let waves = pairs_of.first().map_or(0, Vec::len);
    let kept: usize = terms.iter().map(Vec::len).sum();
    let _held = ctx.reserve(mandacaru_math::product(&[
        kept + 2 * pairs_of.len(),
        waves.max(1),
        extent,
        8,
    ])?)?;
    let weights: Vec<R> = simpson_weights(r)?
        .into_iter()
        .zip(r)
        .map(|(w, &rk)| w * rk * rk)
        .collect();
    let weighted: Vec<Vec<Vec<R>>> = pairs_of
        .iter()
        .map(|pairs| {
            pairs
                .iter()
                .map(|pair| pair.iter().zip(&weights).map(|(p, w)| *p * *w).collect())
                .collect()
        })
        .collect();
    let mut out: Vec<Vec<Vec<Vec<R>>>> = terms
        .iter()
        .map(|shell| vec![vec![vec![R::ZERO; extent]; waves]; shell.len()])
        .collect();
    if levels.is_empty() || extent == 0 {
        return Ok(out);
    }
    let row_bytes = mandacaru_math::product(&[levels.len(), extent, 8])?;
    let block = (KERNEL_BLOCK_BYTES / row_bytes).clamp(1, extent);
    let mut start = 0;
    while start < extent {
        let end = (start + block).min(extent);
        let kernels =
            long_range_radial_kernel_rows_in(ctx, r, r, &levels, omega, None, start..end)?;
        for (s, shell_terms) in terms.iter().enumerate() {
            for (t, &(big_l, _)) in shell_terms.iter().enumerate() {
                let idx = levels
                    .binary_search(&big_l)
                    .map_err(|_| invalid("missing screened multipole kernel level"))?;
                let kernel = &kernels[idx];
                for (p, vector) in weighted[s].iter().enumerate() {
                    for row in start..end {
                        let at = (row - start) * extent;
                        out[s][t][p][row] = weights[row]
                            * kernel[at..at + extent]
                                .iter()
                                .zip(vector)
                                .map(|(k, v)| *k * *v)
                                .fold(-R::ZERO, |sum, term| sum + term);
                    }
                }
            }
        }
        start = end;
    }
    Ok(out)
}

/// One core subshell as a record stores it: `orbital` is `u = r R(r)` on the record's radial grid
/// (the function its core density sums, `PawDataset::core_states`).
pub struct StoredShell<'a> {
    pub n: u32,
    pub l: u32,
    pub occupation: f64,
    pub orbital: &'a [f64],
}

/// The frozen core of a species as the core-valence exchange needs it: its occupied subshells as
/// `R = u / r` on the record's grid and the first `extent` points of the grid that hold them (the
/// trapezoid charge of the stored core density reaches `1 - 1e-14` of its total, plus two).
pub struct FrozenCore {
    shells: Vec<(usize, f64, Vec<f64>)>,
    extent: usize,
    closed: bool,
}

impl FrozenCore {
    /// Whether every core subshell is closed (`occupation == 2(2l + 1)`).
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// The number of grid points the core-valence integrals run over.
    pub fn extent(&self) -> usize {
        self.extent
    }

    /// The core of `symbol` from its stored subshells, or the reason the Hartree-Fock exchange of
    /// this core has no operator: states missing for a nonzero core, an unphysical subshell
    /// occupation, states that do not hold the `electrons` of the core, or states that do not
    /// reproduce the stored core `density` to [`DENSITY_TOLERANCE`] of its peak at every point (a
    /// corrupted or mismatched file). Open subshells (`0 < q_c < 2(2l_c + 1)`) use the
    /// spin-averaged fractional occupancy `q_c / (2(2l_c + 1))`.
    pub fn from_states(
        symbol: &str,
        r: &[f64],
        density: &[f64],
        electrons: f64,
        states: &[StoredShell<'_>],
    ) -> std::result::Result<Self, String> {
        Self::from_states_in::<f64>(symbol, r, density, electrons, states)
    }

    /// [`Self::from_states`] with the radial functions, the rebuilt density and the integrals
    /// formed in the scalar `R` from the record's numbers (each rounded once), the radial functions
    /// stored widened. The tolerances of the checks are the entered ones, never below a few
    /// roundings of the quantity they bound (float64: as entered, the same operations as before).
    pub fn from_states_in<R: Real>(
        symbol: &str,
        r: &[f64],
        density: &[f64],
        electrons: f64,
        states: &[StoredShell<'_>],
    ) -> std::result::Result<Self, String> {
        if states.is_empty() {
            if electrons <= 1e-6 && density.iter().all(|v| v.abs() <= 1e-12) {
                return Ok(Self {
                    shells: Vec::new(),
                    extent: r.len().min(4),
                    closed: true,
                });
            }
            return Err(format!("{symbol}: the dataset lists no core states"));
        }
        let (zero, four_pi) = (R::ZERO, R::constant(4.) * R::constant(PI));
        let nodes: Vec<R> = r.iter().map(|x| R::constant(*x)).collect();
        let stored: Vec<R> = density.iter().map(|x| R::constant(*x)).collect();
        let mut held = zero;
        let mut closed = true;
        let mut rebuilt = vec![zero; r.len()];
        let mut shells = Vec::with_capacity(states.len());
        for s in states {
            let capacity = (2 * (2 * s.l + 1)) as f64;
            if s.occupation < 0. || s.occupation > capacity + 1e-9 {
                return Err(format!(
                    "{symbol}: the core subshell ({}, {}) holds {} of {capacity} electrons",
                    s.n, s.l, s.occupation
                ));
            }
            if (s.occupation - capacity).abs() > 1e-9 {
                closed = false;
            }
            if s.orbital.len() != r.len() {
                return Err(format!(
                    "{symbol}: the core state ({}, {}) has {} points on a grid of {}",
                    s.n,
                    s.l,
                    s.orbital.len(),
                    r.len()
                ));
            }
            let occupation = R::constant(s.occupation);
            held += occupation;
            let radial: Vec<R> = s
                .orbital
                .iter()
                .zip(&nodes)
                .map(|(u, x)| R::constant(*u) / *x)
                .collect();
            for (rho, f) in rebuilt.iter_mut().zip(&radial) {
                *rho += occupation * *f * *f / four_pi;
            }
            if s.occupation > 0. {
                shells.push((
                    s.l as usize,
                    s.occupation,
                    radial.iter().map(|v| v.report()).collect(),
                ));
            }
        }
        if (held - R::constant(electrons)).mag() > raised_tolerance::<R>(CHARGE_TOLERANCE, 64) {
            return Err(format!(
                "{symbol}: the core states hold {} electrons, the dataset's core {electrons}",
                held.report()
            ));
        }
        let peak = stored
            .iter()
            .fold(zero, |m, v| if v.mag() > m { v.mag() } else { m });
        let deviation = if peak == zero {
            if rebuilt.iter().all(|v| v.mag() <= R::constant(1e-12)) {
                zero
            } else {
                R::constant(f64::INFINITY)
            }
        } else {
            rebuilt.iter().zip(&stored).fold(zero, |m, (a, b)| {
                let d = (*a - *b).mag();
                if d > m {
                    d
                } else {
                    m
                }
            }) / peak
        };
        let tolerance = raised_tolerance::<R>(DENSITY_TOLERANCE, 64);
        if !(deviation <= tolerance) {
            return Err(format!(
                "{symbol}: the core states differ from the stored core density by {:.2e} of \
                 its peak (tolerance {:e})",
                deviation.report(),
                tolerance.report()
            ));
        }
        mandacaru_math::radial::validate(r, density).map_err(|e| format!("{symbol}: {e}"))?;
        let half = R::constant(0.5);
        let total = nodes
            .windows(2)
            .zip(stored.windows(2))
            .map(|(x, n)| {
                let (a, b) = (four_pi * x[0] * x[0] * n[0], four_pi * x[1] * x[1] * n[1]);
                half * (x[1] - x[0]) * (a + b)
            })
            .fold(-zero, |sum, term| sum + term);
        let mut extent = r.len();
        let interval = |i: usize| {
            half * (nodes[i] - nodes[i - 1])
                * R::constant(4.)
                * R::constant(PI)
                * (nodes[i - 1] * nodes[i - 1] * stored[i - 1] + nodes[i] * nodes[i] * stored[i])
        };
        if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
            let mut integrated = zero;
            let reach = R::ONE - R::constant(1e-14);
            for i in 1..r.len() {
                integrated += interval(i);
                if integrated >= reach * total {
                    extent = (i + 2).min(r.len());
                    break;
                }
            }
        } else {
            // `1 - 1e-14` is not a float32 number: the charge still outside the first `i`
            // intervals is summed inward from the far end and compared with `1e-14` of the total,
            // the same test (the core-valence exchange reads the orbitals' tails, which the
            // density's tail squares, so a looser reach would cut the exchange itself).
            let mut outside = vec![zero; r.len()];
            for i in (1..r.len() - 1).rev() {
                outside[i] = outside[i + 1] + interval(i + 1);
            }
            for (i, remaining) in outside.iter().enumerate().skip(1) {
                if *remaining <= R::constant(1e-14) * total {
                    extent = (i + 2).min(r.len());
                    break;
                }
            }
        }
        extent = extent.max(4.min(r.len()));
        Ok(Self {
            shells,
            extent,
            closed,
        })
    }

    fn core_shells(&self) -> Vec<CoreShell<'_>> {
        self.shells
            .iter()
            .map(|(l, occupation, radial)| CoreShell {
                l: *l,
                occupation: *occupation,
                radial,
            })
            .collect()
    }

    /// The core-valence exchange `X` of the partial waves `waves` (on the record's grid) of the
    /// channel `l` ([`core_valence_exchange`]).
    pub fn exchange<W: AsRef<[f64]>>(
        &self,
        r: &[f64],
        l: usize,
        waves: &[W],
    ) -> Result<DMatrix<f64>> {
        core_valence_exchange(r, l, waves, &self.core_shells(), self.extent)
    }

    /// [`Self::exchange`] in the scalar `R`: the core's radial functions are rounded once from the
    /// record's and the exchange is formed in `R` ([`core_valence_exchange_in`]).
    pub fn exchange_in<R: Real>(&self, r: &[R], l: usize, waves: &[Vec<R>]) -> Result<DMatrix<R>> {
        let radials: Vec<Vec<R>> = self
            .shells
            .iter()
            .map(|(_, _, radial)| radial.iter().map(|v| R::constant(*v)).collect())
            .collect();
        let core: Vec<CoreShell<'_, R>> = self
            .shells
            .iter()
            .zip(&radials)
            .map(|((l, occupation, _), radial)| CoreShell {
                l: *l,
                occupation: *occupation,
                radial,
            })
            .collect();
        core_valence_exchange_in(r, l, waves, &core, self.extent)
    }

    /// Screened short-range `erfc(omega R)/R` core-valence exchange `X^SR(omega)` of `waves`.
    pub fn screened_exchange<W: AsRef<[f64]>>(
        &self,
        ctx: &Context,
        r: &[f64],
        l: usize,
        waves: &[W],
        omega: f64,
    ) -> Result<DMatrix<f64>> {
        screened_core_valence_exchange(ctx, r, l, waves, &self.core_shells(), self.extent, omega)
    }

    /// [`Self::screened_exchange`] in the scalar `R`: the core's radial functions are rounded once
    /// from the record's and the screened exchange is formed in `R`
    /// ([`screened_core_valence_exchange_in`]).
    pub fn screened_exchange_in<R: Real + Erfc>(
        &self,
        ctx: &Context,
        r: &[R],
        l: usize,
        waves: &[Vec<R>],
        omega: f64,
    ) -> Result<DMatrix<R>> {
        let radials: Vec<Vec<R>> = self
            .shells
            .iter()
            .map(|(_, _, radial)| radial.iter().map(|v| R::constant(*v)).collect())
            .collect();
        let core: Vec<CoreShell<'_, R>> = self
            .shells
            .iter()
            .zip(&radials)
            .map(|((l, occupation, _), radial)| CoreShell {
                l: *l,
                occupation: *occupation,
                radial,
            })
            .collect();
        screened_core_valence_exchange_in(ctx, r, l, waves, &core, self.extent, omega)
    }
}
