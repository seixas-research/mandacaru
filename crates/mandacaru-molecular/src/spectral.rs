//! One-particle spectral function of a correlated state, by the Lehmann representation.
//!
//! For a normalized state `|psi>` of energy `E0 = <psi|H|psi>` and a creation operator
//! `c+ = sum_p w_p a+_{p sigma}`,
//!
//! `A(omega) = sum_n |<n, N+1| c+ |psi>|^2 delta(omega - (E_n - E0))
//!           + sum_n |<n, N-1| c |psi>|^2 delta(omega - (E0 - E_n))`,
//!
//! the addition and removal parts of `-Im G(omega) / pi`. The `N +- 1` eigenstates are those of
//! the same second-quantized Hamiltonian in the neighboring particle sectors; each part is
//! resolved by a Lanczos recursion started from `c+|psi>` (or `c|psi>`), with full
//! reorthogonalization. The poles are the Ritz values and the weights `|c+psi|^2 U_0j^2`: the
//! Gauss quadrature of the spectral measure, which reproduces its first `2K` moments for `K`
//! Krylov vectors and is the exact Lehmann sum once `K` reaches the sector dimension (the
//! recursion stops earlier only when the Krylov space closes, which is also exact). The total
//! weight is `<psi| {c, c+} |psi> = |w|^2` whatever `K` is: the sum rule.
//!
//! When `|psi>` is a variational state rather than an eigenstate, `E0` is its energy and the
//! result is the spectral function of that state, not of the exact ground state. Everything here
//! holds sector-sized vectors: it is an exact-state analysis, never part of a shot-based run.
//!
//! Every number of the sum (the state, the operators' coefficients, the model Hamiltonian of each
//! sector, the Lanczos vectors, the poles) is of the run's real scalar `T`: the model's 64-bit
//! operator and the caller's coefficients are rounded once where they enter, and `f64` is the
//! instance that was always there.
use super::transform::Model;
use mandacaru_algebra::{sparse::SparseMatrix, Basis, Encoding, Operator, Scalar};
use mandacaru_math::gemm::running_sum;
use mandacaru_math::{Context, Error, Result};
use num_complex::Complex;

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}
fn bit(n: usize, j: usize) -> u64 {
    1 << (n - 1 - j)
}
/// The poles (Hartree, excitation energies relative to `E0`, so removal poles are `E0 - E_n`)
/// and weights of one part of one spectral function.
#[derive(Clone, Debug, Default)]
pub struct Poles<T: Scalar = f64> {
    pub energies: Vec<T>,
    pub weights: Vec<T>,
}
impl<T: Scalar> Poles<T> {
    pub fn weight(&self) -> T {
        running_sum(self.weights.iter().copied())
    }
}
/// The spectral functions of a set of creation operators, per spin.
#[derive(Clone, Debug)]
pub struct Spectral<T: Scalar = f64> {
    /// `<psi|H|psi>`, including the model constant.
    pub ground_energy: T,
    /// `addition[o][s]`: operator `o`, spin `s`.
    pub addition: Vec<[Poles<T>; 2]>,
    pub removal: Vec<[Poles<T>; 2]>,
}
/// A state in occupation (Jordan-Wigner) form: `(occupations, amplitude)`, mode `j` (spin-orbital
/// `p + sigma m`) at bit `2m - 1 - j`, the convention of [`Encoding`].
pub type OccupationState<T = f64> = [(u64, Complex<T>)];

/// The model's Jordan-Wigner Hamiltonian in the precision `T` of the run: the model holds its
/// integrals in 64 bits, and the operator is rounded once into `T` (a copy of itself at `f64`).
fn hamiltonian<T: Scalar>(ctx: &Context, model: &Model) -> Result<Operator<T>> {
    let wide = model.operator(ctx, "jordan_wigner")?;
    match (Box::new(wide) as Box<dyn std::any::Any>).downcast::<Operator<T>>() {
        Ok(same) => Ok(*same),
        Err(other) => other
            .downcast::<Operator<f64>>()
            .map_err(|_| invalid("the model Hamiltonian is not a 64-bit operator"))?
            .rounded::<T>(ctx),
    }
}

/// Apply `sum_p w_p a+_{p + base}` (`dagger`) or `sum_p conj(w_p) a_{p + base}` to `state` of
/// `n` modes, into the sector `basis` (`base = sigma m` for spin `sigma` of a collinear model,
/// `0` for the spinors of a spinor model).
fn ladder<T: Scalar>(
    n: usize,
    base: usize,
    w: &[Complex<T>],
    dagger: bool,
    state: &OccupationState<T>,
    basis: &Basis,
    out: &mut [Complex<T>],
) -> Result<()> {
    let zero = Complex::new(T::ZERO, T::ZERO);
    out.fill(zero);
    for &(ket, amplitude) in state {
        for (p, &coefficient) in w.iter().enumerate() {
            if coefficient == zero {
                continue;
            }
            let j = p + base;
            let mask = bit(n, j);
            if (ket & mask != 0) == dagger {
                continue;
            }
            // Occupied modes before j sit at the bits above `mask`.
            let before = !(mask | (mask - 1)) & ((1u64 << n) - 1);
            let sign = if (ket & before).count_ones() % 2 == 0 {
                T::ONE
            } else {
                -T::ONE
            };
            let target = ket ^ mask;
            let row = basis
                .index(target)
                .ok_or_else(|| invalid("a ladder image left its particle sector"))?;
            let factor = if dagger {
                coefficient
            } else {
                coefficient.conj()
            };
            out[row] += factor * amplitude * sign;
        }
    }
    Ok(())
}

/// The Lanczos poles of `h` from `start` (not normalized): the Ritz values and weights
/// `|start|^2 U_0j^2` of the shared recursion ([`mandacaru_math::lanczos`]).
fn lanczos<T: Scalar>(
    ctx: &Context,
    h: &SparseMatrix<T>,
    start: &[Complex<T>],
    krylov: usize,
) -> Result<Poles<T>> {
    let ritz = mandacaru_math::lanczos::poles(ctx, start, krylov, |v, out| {
        h.apply_into(v, out);
        Ok(())
    })?;
    Ok(Poles {
        energies: ritz.energies,
        weights: ritz.weights,
    })
}

/// `state` on the sector `basis`, normalized (its nonzero entries), and its energy under `h`.
fn prepared<T: Scalar>(
    ctx: &Context,
    basis: &Basis,
    h: &SparseMatrix<T>,
    state: &OccupationState<T>,
) -> Result<(Vec<(u64, Complex<T>)>, T)> {
    let zero = Complex::new(T::ZERO, T::ZERO);
    let mut psi = ctx.allocate::<Complex<T>>(basis.len())?;
    for &(ket, amplitude) in state {
        if !amplitude.re.is_finite_value() || !amplitude.im.is_finite_value() {
            return Err(invalid("the state must be finite"));
        }
        let row = basis
            .index(ket)
            .ok_or_else(|| invalid("the state leaves its particle sector"))?;
        psi.as_mut_slice()[row] += amplitude;
    }
    let norm2: T = running_sum(psi.as_slice().iter().map(|v| v.norm_sqr()));
    if norm2 <= T::constant(1e-24) {
        return Err(invalid("the state is zero"));
    }
    let scale = T::ONE / norm2.root();
    let normalized: Vec<(u64, Complex<T>)> = basis
        .indices
        .as_slice()
        .iter()
        .zip(psi.as_slice())
        .filter(|(_, v)| v.norm_sqr() > T::ZERO)
        .map(|(&ket, v)| (ket, v * scale))
        .collect();
    let mut work = vec![zero; basis.len()];
    let dense: Vec<Complex<T>> = psi.as_slice().iter().map(|v| v * scale).collect();
    h.apply_into(&dense, &mut work);
    let ground_energy: T = running_sum(dense.iter().zip(&work).map(|(v, x)| (v.conj() * x).re));
    Ok((normalized, ground_energy))
}

/// The Lehmann spectral functions of a spinor `model` (its `2m` spinors, sectors of the total
/// electron number only): `operators[o][sigma]` holds the `2m` coefficients over the model's
/// spinors of the spin-`sigma` component of operator `o` (a Bloch orbital of either spin), in the
/// state `state` of `electrons` electrons. The result has the collinear layout, `sigma` the spin
/// of the operator; each total weight is `|w|^2` (the sum rule).
pub fn lehmann_spinor<T: Scalar>(
    ctx: &Context,
    model: &Model,
    electrons: usize,
    state: &OccupationState<T>,
    operators: &[[Vec<Complex<T>>; 2]],
    krylov: usize,
) -> Result<Spectral<T>> {
    if !model.spinor {
        return Err(invalid("lehmann_spinor needs a spinor model"));
    }
    let n = 2 * model.m;
    if krylov == 0 {
        return Err(invalid("the Krylov dimension must be positive"));
    }
    if operators.iter().flatten().any(|w| {
        w.len() != n
            || w.iter()
                .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
    }) {
        return Err(invalid(
            "every operator needs one finite coefficient per spinor of the model",
        ));
    }
    if electrons == 0 || electrons > n {
        return Err(invalid("the state must hold between 1 and 2m electrons"));
    }
    let hamiltonian = hamiltonian::<T>(ctx, model)?;
    let sector = |count: usize| -> Result<(Basis, SparseMatrix<T>)> {
        let encoding = Encoding::new("jordan_wigner", n, [count - count / 2, count / 2])?;
        let basis = Basis::total_number(ctx, &encoding)?;
        let matrix = SparseMatrix::new(ctx, &basis, &hamiltonian)?;
        Ok((basis, matrix))
    };
    let (basis, h) = sector(electrons)?;
    let (normalized, ground_energy) = prepared(ctx, &basis, &h, state)?;
    drop((h, basis));
    let mut addition = vec![[Poles::default(), Poles::default()]; operators.len()];
    let mut removal = vec![[Poles::default(), Poles::default()]; operators.len()];
    for dagger in [true, false] {
        let target = if dagger { electrons + 1 } else { electrons - 1 };
        if target > n {
            continue;
        }
        let (basis, h) = sector(target)?;
        let mut start = vec![Complex::new(T::ZERO, T::ZERO); basis.len()];
        for (o, components) in operators.iter().enumerate() {
            for (sigma, w) in components.iter().enumerate() {
                ladder(n, 0, w, dagger, &normalized, &basis, &mut start)?;
                let mut poles = lanczos(ctx, &h, &start, krylov)?;
                for e in &mut poles.energies {
                    *e = if dagger {
                        *e - ground_energy
                    } else {
                        ground_energy - *e
                    };
                }
                if dagger {
                    addition[o][sigma] = poles;
                } else {
                    poles.energies.reverse();
                    poles.weights.reverse();
                    removal[o][sigma] = poles;
                }
            }
        }
    }
    Ok(Spectral {
        ground_energy,
        addition,
        removal,
    })
}

/// The Lehmann spectral functions of `operators` (each `m` coefficients `w_p` over the model's
/// spatial orbitals) in the state `state` of the restricted, collinear `model`, which holds
/// `particles` electrons. `krylov` bounds the Lanczos vectors per part.
pub fn lehmann<T: Scalar>(
    ctx: &Context,
    model: &Model,
    particles: [usize; 2],
    state: &OccupationState<T>,
    operators: &[Vec<Complex<T>>],
    krylov: usize,
) -> Result<Spectral<T>> {
    if model.spinor {
        return Err(invalid(
            "the spectral function needs a collinear (spin-blocked) model",
        ));
    }
    let m = model.m;
    let n = 2 * m;
    if krylov == 0 {
        return Err(invalid("the Krylov dimension must be positive"));
    }
    if operators.iter().any(|w| {
        w.len() != m
            || w.iter()
                .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
    }) {
        return Err(invalid(
            "every operator needs one finite coefficient per spatial orbital",
        ));
    }
    let hamiltonian = hamiltonian::<T>(ctx, model)?;
    let sector = |p: [usize; 2]| -> Result<(Basis, SparseMatrix<T>)> {
        let encoding = Encoding::new("jordan_wigner", n, p)?;
        let basis = Basis::new(ctx, &encoding, true)?;
        let matrix = SparseMatrix::new(ctx, &basis, &hamiltonian)?;
        Ok((basis, matrix))
    };
    // The state on its own sector, normalized, and its energy.
    let (basis, h) = sector(particles)?;
    let (normalized, ground_energy) = prepared(ctx, &basis, &h, state)?;
    drop((h, basis));
    let mut addition = vec![[Poles::default(), Poles::default()]; operators.len()];
    let mut removal = vec![[Poles::default(), Poles::default()]; operators.len()];
    for sigma in 0..2 {
        for dagger in [true, false] {
            let mut target = particles;
            if dagger {
                if target[sigma] == m {
                    continue;
                }
                target[sigma] += 1;
            } else {
                if target[sigma] == 0 {
                    continue;
                }
                target[sigma] -= 1;
            }
            let (basis, h) = sector(target)?;
            let mut start = vec![Complex::new(T::ZERO, T::ZERO); basis.len()];
            for (o, w) in operators.iter().enumerate() {
                ladder(n, sigma * m, w, dagger, &normalized, &basis, &mut start)?;
                let mut poles = lanczos(ctx, &h, &start, krylov)?;
                for e in &mut poles.energies {
                    *e = if dagger {
                        *e - ground_energy
                    } else {
                        ground_energy - *e
                    };
                }
                if !dagger {
                    poles.energies.reverse();
                    poles.weights.reverse();
                }
                if dagger {
                    addition[o][sigma] = poles;
                } else {
                    removal[o][sigma] = poles;
                }
            }
        }
    }
    Ok(Spectral {
        ground_energy,
        addition,
        removal,
    })
}

/// `sum_j w_j (eta / pi) / ((omega - e_j)^2 + eta^2)` on `axis`: the Lorentzian broadening of a
/// set of poles, the spectral function at a finite distance `eta` above the real axis.
pub fn lorentzian<T: Scalar>(poles: &[&Poles<T>], axis: &[T], eta: T) -> Result<Vec<T>> {
    if !eta.is_finite_value() || eta <= T::ZERO {
        return Err(invalid("the broadening must be positive and finite"));
    }
    if !axis.iter().all(|v| v.is_finite_value()) {
        return Err(invalid("energy axis must contain only finite values"));
    }
    let pi = T::constant(std::f64::consts::PI);
    Ok(axis
        .iter()
        .map(|&omega| {
            running_sum(
                poles
                    .iter()
                    .flat_map(|p| p.energies.iter().zip(&p.weights))
                    .map(|(&e, &w)| {
                        let distance = omega - e;
                        w * eta / pi / (distance * distance + eta * eta)
                    }),
            )
        })
        .collect())
}
