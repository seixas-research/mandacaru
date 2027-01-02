//! The nuclear gradient of the exact exchange on the atom-centered grid. The exchange energy
//! `-f/2 sum_s sum_ij (ij|ji)` is a sum of Hartree energies of the pair densities `chi_i chi_j` of
//! the occupied orbitals, `-f sum_s sum_ij E_H[chi_i chi_j]`, so each pair density's potential
//! (the mean of the multipole map and its adjoint, the derivative of the discrete energy) gives the
//! orbital-motion terms, and its field gives the grid terms exactly as the Hartree energy does in
//! [`super::gradient`]. With a range-separation parameter the kernel is the short-range
//! `erfc(w r) / r` of [`super::screened`].
//!
//! A state invariant under the point group of the grid sweeps one point of each orbit (the wedge,
//! [`super::exchange_sweep`]) and completes the per-atom sums by the group average; the result
//! equals the whole-grid sweep to roundoff.
use super::engine::Engine;
use super::exchange_sweep::Sweep;
use mandacaru_basis::Basis;
use mandacaru_math::{gemm::real_product, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;

/// The orbitals' motion without the terms of each point's own atom (the float32 form of the two
/// exchange sweeps): with `q[(a, g)] = sum_i X_ai T_i(g)`, the point's motion gains
/// `factor grad phi_a q` of every function `a` of the other atoms and their atom's Pulay term loses
/// the same.
pub(super) fn own_free_motion<R: GridReal>(
    basis: &Basis,
    sweep: &Sweep<R>,
    owner: &[usize],
    q: &DMatrix<R>,
    factor: R,
    moved: &mut [[R; 3]],
    pulay: &mut [R],
) {
    for (index, orbital) in basis.orbitals.iter().enumerate() {
        for a in 0..3 {
            let mut sum = R::ZERO;
            for (g, at) in moved.iter_mut().enumerate() {
                if owner[g] == orbital.atom {
                    continue;
                }
                let term = factor * sweep.dphi[a][(index, g)] * q[(index, g)];
                at[a] += term;
                sum += sweep.weight[g] * term;
            }
            pulay[3 * orbital.atom + a] -= sum;
        }
    }
}

/// The exchange terms of the gradient, `3 * atoms` values each: the orbital motion (the Pulay part)
/// and the grid. `orbitals` holds, per spin channel, the occupied orbitals in the atomic basis
/// scaled by the square root of their occupation (`m x occupied`); `spin_weight` is 2 for a closed
/// shell, whose single channel stands for both spins; `omega` is zero for the Coulomb kernel.
pub fn exchange_gradient<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    orbitals: &[DMatrix<R>],
    spin_weight: R,
    fraction: f64,
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    let densities: Vec<DMatrix<R>> = orbitals.iter().map(|x| x * x.transpose()).collect();
    let wedge = engine.symmetric_wedge_force(&densities, &[]);
    exchange_gradient_on(
        engine,
        basis,
        orbitals,
        spin_weight,
        fraction,
        omega,
        &Sweep::new(engine, wedge),
        None,
    )
}

/// The gradient of the exchange energy's cross term between two sets of orbitals: with the columns
/// of `orbitals[s]` holding the first set (`split[s]` columns) and the second after it, the
/// difference `E[A | B] - E[A] - E[B]` of the exchange energies of the joint set and of the sets
/// alone, `2 Q(D_A, D_B)` of the bilinear form `Q` of the energy `E[D] = Q(D, D)`. Only the pair
/// densities of one orbital of each set are formed, so an indefinite change of a density is
/// contracted with the occupied orbitals at the cost of occupied times rank (the weights of the
/// second set are the squares of its columns' scales, signs are the caller's).
pub fn exchange_gradient_cross<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    orbitals: &[DMatrix<R>],
    split: &[usize],
    fraction: f64,
    omega: f64,
) -> Result<(Vec<R>, Vec<R>)> {
    if split.len() != orbitals.len() {
        return Err(crate::invalid("one split per spin channel"));
    }
    let mut densities: Vec<DMatrix<R>> = Vec::new();
    for (x, &s) in orbitals.iter().zip(split) {
        let (a, b) = (x.columns(0, s), x.columns(s, x.ncols() - s));
        densities.push(a * a.transpose());
        densities.push(b * b.transpose());
    }
    let wedge = engine.symmetric_wedge_force(&densities, &[]);
    exchange_gradient_on(
        engine,
        basis,
        orbitals,
        R::ONE,
        fraction,
        omega,
        &Sweep::new(engine, wedge),
        Some(split),
    )
}

/// The most pairs one pass over the grid takes.
const PAIR_BATCH: usize = 32;

/// The bytes one pair of a batch holds: its density, the two potentials, the atom fields, the
/// radial potentials and the adjoint's spread.
fn pair_bytes<R: GridReal>(engine: &Engine<R>, np: usize) -> usize {
    let n = engine.grid.len();
    let atoms = engine.grid.atoms.len();
    let nlm = (engine.lmax + 1) * (engine.lmax + 1);
    let nodes: usize = engine.grid.atoms.iter().map(|a| a.radial.len()).sum();
    let widest = engine.grid.atoms.iter().map(|a| a.radial.len()).max();
    let spread = n.div_ceil(2048) * nlm * widest.unwrap_or(0);
    (3 * n + np * (1 + 3 * atoms) + 4 * nlm * nodes + spread) * std::mem::size_of::<R>()
}

/// The pairs of a batch: what a quarter of the free budget holds, at least one.
fn pair_batch<R: GridReal>(engine: &Engine<R>, np: usize) -> usize {
    (engine.free_bytes() / 4 / pair_bytes(engine, np)).clamp(1, PAIR_BATCH)
}

/// [`exchange_gradient`] over the points of `sweep`; with `cross` (the first-set size of each
/// channel's columns) only the pairs of one orbital of each set.
#[allow(clippy::too_many_arguments)]
pub(super) fn exchange_gradient_on<R: GridReal>(
    engine: &Engine<R>,
    basis: &Basis,
    orbitals: &[DMatrix<R>],
    spin_weight: R,
    fraction: f64,
    omega: f64,
    sweep: &Sweep<R>,
    cross: Option<&[usize]>,
) -> Result<(Vec<R>, Vec<R>)> {
    let n = engine.grid.len();
    let np = sweep.points.len();
    let atoms = engine.grid.centers.len();
    let kernel = (omega > 0.).then(|| engine.kernel(omega));
    let kernel = kernel.as_deref();
    let whole = sweep.wedge.is_none();
    // The derivative of each point's cell weight with respect to every center does not depend on
    // the density.
    let (owner, w0, slopes) = sweep.partition(engine);
    // A point moves with its owner atom, so the terms of the owner's own functions and fields
    // cancel exactly between the two derivative accumulators. float32 drops them (as the
    // mean-field gradient does); float64 keeps both sums.
    let cancel_own = std::mem::size_of::<R>() == 4;
    let c0 = -R::constant(fraction) * spin_weight;
    let half = R::constant(0.5);
    let mut pulay = vec![R::ZERO; 3 * atoms];
    let mut grid_term = vec![R::ZERO; 3 * atoms];
    let mut value = vec![R::ZERO; np];
    let mut moved = vec![[R::ZERO; 3]; np];
    for (channel, x) in orbitals.iter().enumerate() {
        let k = x.ncols();
        if k == 0 {
            continue;
        }
        let first_set = cross.map(|split| split[channel]);
        let xt = x.transpose();
        let chi = real_product(&xt, sweep.phi);
        // The pair densities of the whole grid (their multipole moments need every point).
        let chi_whole = if whole {
            None
        } else {
            Some(real_product(&xt, engine.phi()))
        };
        let full = chi_whole.as_ref().unwrap_or(&chi);
        let dchi: Vec<DMatrix<R>> = (0..3).map(|a| real_product(&xt, &sweep.dphi[a])).collect();
        let mut t = DMatrix::<R>::zeros(k, np);
        let pairs: Vec<(usize, usize)> = (0..k)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .filter(|&(i, j)| first_set.is_none_or(|s| (i < s) != (j < s)))
            .collect();
        // The pairs go through the Hartree maps in batches, which share the geometry of the grid.
        let batch = pair_batch(engine, np);
        for group in pairs.chunks(batch) {
            let _held = engine.reserve(group.len() * pair_bytes(engine, np))?;
            let mut rho = vec![R::ZERO; group.len() * n];
            for (rho, &(i, j)) in rho.chunks_exact_mut(n).zip(group) {
                for g in 0..n {
                    rho[g] = full[(i, g)] * full[(j, g)];
                }
            }
            let maps = sweep.means_and_fields(engine, &rho, group.len(), kernel)?;
            for (&(i, j), (mean, fields)) in group.iter().zip(maps) {
                let pair = if i == j { R::ONE } else { R::constant(2.) };
                let cc = c0 * pair;
                for g in 0..np {
                    let r = chi[(i, g)] * chi[(j, g)];
                    t[(i, g)] += mean[g] * chi[(j, g)];
                    if i != j {
                        t[(j, g)] += mean[g] * chi[(i, g)];
                    }
                    let w = sweep.weight[g];
                    value[g] += cc * r * mean[g];
                    for a in 0..3 {
                        let slope = dchi[a][(i, g)] * chi[(j, g)] + chi[(i, g)] * dchi[a][(j, g)];
                        let mut field = R::ZERO;
                        for (b, atom_field) in fields.iter().enumerate() {
                            if !(cancel_own && b == owner[g]) {
                                field += atom_field[g][a];
                            }
                        }
                        // float32 takes the orbitals' motion from the other atoms' functions,
                        // after the pairs.
                        moved[g][a] += if cancel_own {
                            cc * half * r * field
                        } else {
                            cc * (mean[g] * slope + half * r * field)
                        };
                        for (b, atom_field) in fields.iter().enumerate() {
                            if !(cancel_own && b == owner[g]) {
                                grid_term[3 * b + a] -= cc * half * w * r * atom_field[g][a];
                            }
                        }
                    }
                }
            }
        }
        // The orbitals move with their atoms: dE = 2 c0 sum_i int w T_i dchi_i, dchi_i = -sum_a X_ai
        // grad phi_a . dR.
        if cancel_own {
            own_free_motion(
                basis,
                sweep,
                &owner,
                &real_product(x, &t),
                R::constant(2.) * c0,
                &mut moved,
                &mut pulay,
            );
            continue;
        }
        let mut weighted = t;
        for (g, mut column) in weighted.column_iter_mut().enumerate() {
            column *= sweep.weight[g];
        }
        let wt = weighted.transpose();
        for a in 0..3 {
            let product = real_product(&sweep.dphi[a], &wt);
            for (index, orbital) in basis.orbitals.iter().enumerate() {
                let mut sum = R::ZERO;
                for i in 0..k {
                    sum += x[(index, i)] * product[(index, i)];
                }
                pulay[3 * orbital.atom + a] -= R::constant(2.) * c0 * sum;
            }
        }
    }
    for g in 0..np {
        for a in 0..3 {
            grid_term[3 * owner[g] + a] += sweep.weight[g] * moved[g][a];
        }
        for (b, d) in slopes[g].iter().enumerate() {
            for a in 0..3 {
                grid_term[3 * b + a] += w0[g] * R::constant(d[a]) * value[g];
            }
        }
    }
    sweep.complete(engine, &mut pulay);
    sweep.complete(engine, &mut grid_term);
    Ok((pulay, grid_term))
}
