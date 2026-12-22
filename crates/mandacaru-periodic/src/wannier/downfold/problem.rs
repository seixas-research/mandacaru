//! The many-body problem of a fragment of Wannier functions: the Kohn-Sham one-body block, the
//! Kohn-Sham density matrix, the double counting and the two-body integrals, bare or screened,
//! and the same model in the natural orbitals of the density matrix.
//!
//! Notation (Hartree). `h` is the Kohn-Sham Hamiltonian between the fragment's functions,
//! `gamma_pq = <c_p^+ c_q> = <w_q|D|w_p>` the one-particle density matrix (a restricted crystal's
//! one holds both spins), `(pq|rs)` the Coulomb integrals of `rho_pq = w_p^* w_q` (chemists')
//! and `<pq|rs> = (pr|qs)` the same in physicists' order. The double counting is the Hartree and
//! exchange potential of the fragment's own electrons at the Kohn-Sham density,
//!
//! ```text
//! V^{dc,s}_pq = sum_t sum_rs gamma^t_rs (pq|rs)^{st}  -  sum_rs gamma^s_rs (ps|rq)^{ss}
//! ```
//!
//! (a restricted crystal: `sum_rs gamma_rs [(pq|rs) - 1/2 (ps|rq)]`), so that the model's one-body
//! part `h - V^dc` has the Fock matrix of `gamma` equal to `h`.
use super::pairs::Integrals;
use crate::{invalid, real::PeriodicReal};
use mandacaru_math::{linalg::eigen, raised_tolerance, running_sum, Real, Result};
use nalgebra::{ComplexField, DMatrix};
use num_complex::Complex;

pub type Matrix<R = f64> = DMatrix<Complex<R>>;

/// Two occupations closer than this share a natural orbital block (float64; a coarser precision
/// raises it to what its occupations resolve, [`raised_tolerance`]).
pub const NATURAL_DEGENERACY: f64 = 1e-6;

/// A model's tensors in one orbital basis.
#[derive(Clone)]
pub struct Basis<R: Real = f64> {
    /// `h - V^dc` per spin channel.
    pub one_body: Vec<Matrix<R>>,
    /// `<pq|rs>` for `(s, t)` flattened as `s * spins + t`; each `n^4` in `[((p*n+q)*n+r)*n+s]`.
    pub two_body: Vec<Vec<Complex<R>>>,
}

impl<R: Real> Basis<R> {
    /// Every tensor widened exactly to float64: what crosses the interface.
    pub fn reported(&self) -> Basis<f64> {
        Basis {
            one_body: self.one_body.iter().map(widened).collect(),
            two_body: self
                .two_body
                .iter()
                .map(|t| t.iter().map(|z| widen(*z)).collect())
                .collect(),
        }
    }
}

fn widen<R: Real>(z: Complex<R>) -> Complex<f64> {
    Complex::new(z.re.report(), z.im.report())
}

fn widened<R: Real>(m: &Matrix<R>) -> Matrix<f64> {
    m.map(widen)
}

pub struct Problem<R: PeriodicReal = f64> {
    /// The fragment's modes `(function, R)`.
    pub modes: Vec<(usize, [i64; 3])>,
    pub spins: usize,
    pub spinor: bool,
    pub n: usize,
    pub kohn_sham: Vec<Matrix<R>>,
    pub density_matrix: Vec<Matrix<R>>,
    pub double_counting: Vec<Matrix<R>>,
    pub wannier: Basis<R>,
    pub natural: Basis<R>,
    /// Occupations of the natural orbitals, most occupied first, per spin channel, and the
    /// orbitals as columns in the fragment's functions. A spinor fragment's are in the slots of
    /// its quantum model ([`spinor_slots`]), not in that order.
    pub occupations: Vec<Vec<R>>,
    pub rotation: Vec<Matrix<R>>,
    pub num_particles: [usize; 2],
    pub dielectric_head: Option<R>,
}

impl<R: PeriodicReal> Problem<R> {
    /// The problem widened exactly to float64, which is what the interface hands over.
    pub fn reported(&self) -> Problem<f64> {
        Problem {
            modes: self.modes.clone(),
            spins: self.spins,
            spinor: self.spinor,
            n: self.n,
            kohn_sham: self.kohn_sham.iter().map(widened).collect(),
            density_matrix: self.density_matrix.iter().map(widened).collect(),
            double_counting: self.double_counting.iter().map(widened).collect(),
            wannier: self.wannier.reported(),
            natural: self.natural.reported(),
            occupations: self
                .occupations
                .iter()
                .map(|o| o.iter().map(|v| v.report()).collect())
                .collect(),
            rotation: self.rotation.iter().map(widened).collect(),
            num_particles: self.num_particles,
            dielectric_head: self.dielectric_head.map(|v| v.report()),
        }
    }

    /// The spatial orbitals of the fragment: `n`, or the `n / 2` spin pairs of a spinor fragment
    /// (`n` spin-orbitals), which must pair up.
    pub fn spatial_orbitals(&self) -> Result<usize> {
        if !self.spinor {
            return Ok(self.n);
        }
        if self.n % 2 != 0 {
            return Err(invalid(format!(
                "spinor fragment has {} spin-orbitals, which is not a whole number of spatial pairs",
                self.n
            )));
        }
        Ok(self.n / 2)
    }

    /// The electrons of the fragment, both spins.
    pub fn electrons(&self) -> usize {
        self.num_particles[0] + self.num_particles[1]
    }

    /// The model in the Wannier functions (`"wannier"`) or in the natural orbitals of the density
    /// matrix (`"natural"`).
    pub fn basis(&self, name: &str) -> Result<&Basis<R>> {
        match name {
            "wannier" => Ok(&self.wannier),
            "natural" => Ok(&self.natural),
            other => Err(invalid(format!(
                "basis must be 'wannier' or 'natural'; got {other:?}"
            ))),
        }
    }
}

/// Chemists' `(pq|rs)` to physicists' `<pq|rs> = (pr|qs)`.
fn physicists<R: PeriodicReal>(chemist: &Integrals<R>) -> Result<Vec<Complex<R>>> {
    let n = chemist.first;
    if chemist.second != n {
        return Err(invalid(
            "a fragment's integrals are square in its functions",
        ));
    }
    let mut out = vec![Complex::new(R::ZERO, R::ZERO); n * n * n * n];
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    out[((p * n + q) * n + r) * n + s] =
                        chemist.values[((p * n + r) * n + q) * n + s];
                }
            }
        }
    }
    Ok(out)
}

/// `tr(gamma)` of every channel must be within this of an integer for the electron count to be
/// taken from it.
const INTEGER_COUNT: f64 = 0.1;

/// Builds the problem from the chemists' integrals `chemist[s][t]` and the per-channel blocks.
pub fn assemble<R: PeriodicReal>(
    modes: Vec<(usize, [i64; 3])>,
    chemist: &[Vec<Integrals<R>>],
    kohn_sham: Vec<Matrix<R>>,
    gamma: Vec<Matrix<R>>,
    num_particles: Option<[usize; 2]>,
    head: Option<R>,
    spinor: bool,
) -> Result<Problem<R>> {
    let zero = Complex::new(R::ZERO, R::ZERO);
    let half = Complex::new(R::constant(0.5), R::ZERO);
    let spins = kohn_sham.len();
    let n = modes.len();
    if spins == 0
        || spins > 2
        || (spinor && spins != 1)
        || gamma.len() != spins
        || chemist.len() != spins
        || chemist.iter().any(|row| row.len() != spins)
        || kohn_sham.iter().chain(&gamma).any(|m| m.shape() != (n, n))
        || chemist
            .iter()
            .flatten()
            .any(|c| c.first != n || c.second != n)
    {
        return Err(invalid(
            "the blocks of a downfolded problem disagree in shape",
        ));
    }
    // V^dc per channel.
    let mut double = Vec::with_capacity(spins);
    for s in 0..spins {
        let mut d = Matrix::<R>::zeros(n, n);
        for t in 0..spins {
            let c = &chemist[s][t];
            for p in 0..n {
                for q in 0..n {
                    let mut hartree = zero;
                    for r in 0..n {
                        for u in 0..n {
                            hartree += gamma[t][(r, u)] * c.values[((p * n + q) * n + r) * n + u];
                        }
                    }
                    d[(p, q)] += hartree;
                }
            }
        }
        let c = &chemist[s][s];
        // restricted spatial: half the exchange of the spin-summed density;
        // unrestricted or spinor spin-orbitals: full channel exchange.
        let weight = R::constant(if spins == 1 && !spinor { 0.5 } else { 1. });
        for p in 0..n {
            for q in 0..n {
                let mut exchange = zero;
                for r in 0..n {
                    for u in 0..n {
                        exchange += gamma[s][(r, u)] * c.values[((p * n + u) * n + r) * n + q];
                    }
                }
                d[(p, q)] -= exchange.scale(weight);
            }
        }
        double.push((&d + d.adjoint()) * half);
    }
    let traces: Vec<R> = gamma.iter().map(|g| g.trace().re).collect();
    let particles = match num_particles {
        Some(counts) => counts,
        None => {
            let counts: Vec<usize> = traces
                .iter()
                .map(|t| {
                    let rounded = t.round();
                    (if rounded > R::ZERO { rounded } else { R::ZERO }).report() as usize
                })
                .collect();
            if traces
                .iter()
                .zip(&counts)
                .any(|(t, c)| (*t - R::constant(*c as f64)).mag() > R::constant(INTEGER_COUNT))
            {
                return Err(invalid(format!(
                    "the fragment holds {:.3} Kohn-Sham electrons ({} per channel), not near an \
                     integer: give num_particles",
                    running_sum(traces.iter().copied()).report(),
                    traces
                        .iter()
                        .map(|t| format!("{:.3}", t.report()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )));
            }
            if spins == 1 {
                [counts[0] - counts[0] / 2, counts[0] / 2]
            } else {
                [counts[0], counts[1]]
            }
        }
    };
    let two_body = chemist
        .iter()
        .flatten()
        .map(physicists)
        .collect::<Result<Vec<_>>>()?;
    let wannier = Basis::<R> {
        one_body: (0..spins).map(|s| &kohn_sham[s] - &double[s]).collect(),
        two_body,
    };
    let mut occupations = vec![];
    let mut rotation = vec![];
    for s in 0..spins {
        let (values, vectors) = natural_orbitals(&gamma[s], &kohn_sham[s])?;
        if spinor {
            let slots = spinor_slots(n);
            occupations.push(slots.iter().map(|&j| values[j]).collect());
            rotation.push(Matrix::<R>::from_fn(n, n, |i, j| vectors[(i, slots[j])]));
            continue;
        }
        occupations.push(values);
        rotation.push(vectors);
    }
    let natural = rotated(&wannier, &rotation, n, spins);
    Ok(Problem {
        modes,
        spins,
        spinor,
        n,
        kohn_sham,
        density_matrix: gamma,
        double_counting: double,
        wannier,
        natural,
        occupations,
        rotation,
        num_particles: particles,
        dielectric_head: head,
    })
}

/// The column of each vector times the phase that makes its largest entry real and positive: an
/// eigenvector's arbitrary phase fixed, so the eigenvectors of a real matrix stay real.
fn real_columns<R: PeriodicReal>(vectors: &mut Matrix<R>) {
    let slack = raised_tolerance::<R>(1e-12, 16);
    for j in 0..vectors.ncols() {
        let mut at = 0;
        for i in 0..vectors.nrows() {
            if vectors[(i, j)].modulus() > vectors[(at, j)].modulus() + slack {
                at = i;
            }
        }
        let entry = vectors[(at, j)];
        if entry.modulus() > R::ZERO {
            let phase = Complex::new(entry.modulus(), R::ZERO) / entry;
            for i in 0..vectors.nrows() {
                vectors[(i, j)] *= phase;
            }
        }
    }
}

/// The natural spinors of a spinor fragment, in the slots of the quantum model: spinor `2k` of the
/// order most occupied first goes to slot `k` and spinor `2k + 1` to slot `n/2 + k`. The model's
/// reference determinant fills slots `0..ceil(N/2)` and `n/2..n/2 + floor(N/2)`, which are then
/// exactly the `N` most occupied spinors (the frame of a molecular spinor model, `MeanField`).
pub fn spinor_slots(n: usize) -> Vec<usize> {
    (0..n)
        .map(|slot| {
            if slot < n / 2 {
                2 * slot
            } else {
                2 * (slot - n / 2) + 1
            }
        })
        .collect()
}

/// `(occupations, C)`: the eigenvectors of `gamma` (columns, in the fragment's functions), most
/// occupied first; within a block of equal occupations (a full or an empty channel, say) the
/// eigenvectors of `h`, lowest first.
pub fn natural_orbitals<R: PeriodicReal>(
    gamma: &Matrix<R>,
    h: &Matrix<R>,
) -> Result<(Vec<R>, Matrix<R>)> {
    let n = gamma.nrows();
    let half = Complex::new(R::constant(0.5), R::ZERO);
    let (mut values, vectors) = eigen((gamma + gamma.adjoint()) * half)?;
    values.reverse();
    let mut vectors = Matrix::<R>::from_fn(n, n, |i, j| vectors[(i, n - 1 - j)]);
    real_columns(&mut vectors);
    let degeneracy = raised_tolerance::<R>(NATURAL_DEGENERACY, 16);
    let mut start = 0;
    while start < n {
        let mut stop = start + 1;
        while stop < n && (values[stop] - values[start]).mag() < degeneracy {
            stop += 1;
        }
        if stop - start > 1 {
            let block = vectors.columns(start, stop - start).into_owned();
            let projected = block.adjoint() * h * &block;
            let (_, rotation) = eigen((&projected + projected.adjoint()) * half)?;
            let mut mixed = &block * rotation;
            real_columns(&mut mixed);
            for j in 0..stop - start {
                vectors.set_column(start + j, &mixed.column(j));
            }
        }
        start = stop;
    }
    Ok((values, vectors))
}

/// The model in the orbitals `c[s]` (columns): `h' = C^+ h C` and
/// `<pq|rs>' = sum conj(C_ap) conj(C_bq) C_cr C_ds <ab|cd>` with the electron-1 orbitals of spin
/// `s` and the electron-2 orbitals of spin `t`.
pub fn rotated<R: PeriodicReal>(
    basis: &Basis<R>,
    c: &[Matrix<R>],
    n: usize,
    spins: usize,
) -> Basis<R> {
    let one_body = (0..spins)
        .map(|s| c[s].adjoint() * &basis.one_body[s] * &c[s])
        .collect();
    let mut two_body = Vec::with_capacity(spins * spins);
    for s in 0..spins {
        for t in 0..spins {
            let source = &basis.two_body[s * spins + t];
            let (cs, ct) = (&c[s], &c[t]);
            // contract one index at a time: a, b, c, d
            let mut x = source.clone();
            x = transform(&x, n, 0, |a, p| cs[(a, p)].conj());
            x = transform(&x, n, 1, |a, p| ct[(a, p)].conj());
            x = transform(&x, n, 2, |a, p| cs[(a, p)]);
            x = transform(&x, n, 3, |a, p| ct[(a, p)]);
            two_body.push(x);
        }
    }
    Basis { one_body, two_body }
}

/// Replaces index `axis` of an `n^4` tensor by `sum_a t[..a..] u(a, p)`.
fn transform<R: PeriodicReal>(
    t: &[Complex<R>],
    n: usize,
    axis: usize,
    u: impl Fn(usize, usize) -> Complex<R>,
) -> Vec<Complex<R>> {
    let zero = Complex::new(R::ZERO, R::ZERO);
    let stride = n.pow(3 - axis as u32);
    let mut out = vec![zero; t.len()];
    for (index, slot) in out.iter_mut().enumerate() {
        let p = (index / stride) % n;
        let base = index - p * stride;
        let mut sum = zero;
        for a in 0..n {
            sum += t[base + a * stride] * u(a, p);
        }
        *slot = sum;
    }
    out
}
