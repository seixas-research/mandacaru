//! The linear-response `U` of a crystal's Loewdin shells (Cococcioni): the element-uniform shift
//! `alpha` of the shells of an element, the bare response `chi0` of the Kohn-Sham states at fixed
//! potentials (sum over states, no self-consistency, the Fermi-surface term and the shift of the
//! chemical potential of a smeared state included) and `U = 1/chi0 - 1/chi`, `chi` the
//! self-consistent response (the coupled-perturbed one of [`super::coupled`], or the central
//! difference of the driver's runs at `+-alpha`).
use super::super::{Matrix, Options, Solid, State};

use crate::real::MolecularReal;
use mandacaru_math::Result;
use nalgebra::DMatrix;

/// The shells of one element and angular momentum.
#[derive(Clone, Debug)]
pub struct ShellGroup {
    pub symbol: String,
    pub l: usize,
    /// The indices of its shells (one per atom).
    pub shells: Vec<usize>,
}

/// The weights of the independent-particle response of one block: `w_pq = -(f_p - f_q) /
/// (e_p - e_q)` (the occupations hold the spin degeneracy), the derivative `g = -df/de` on a
/// level pair closer than a thousandth of the smearing (the Fermi-surface term) and zero on a pair
/// of equal occupations; `g_p` is `-df/de` of each level (zero without smearing).
pub(in super::super) struct PairWeights<R: MolecularReal> {
    pub w: DMatrix<R>,
    pub g: Vec<R>,
}

pub(in super::super) fn pair_weights<R: MolecularReal>(
    levels: &[R],
    occupations: &[R],
    smearing: f64,
    degeneracy: f64,
) -> PairWeights<R> {
    let m = levels.len();
    let d = R::constant(degeneracy);
    let sigma = R::constant(smearing);
    let half = R::constant(0.5);
    let g: Vec<R> = occupations
        .iter()
        .map(|&f| {
            if smearing > 0. {
                let value = f * (d - f) / (d * sigma);
                if value > R::ZERO {
                    value
                } else {
                    R::ZERO
                }
            } else {
                R::ZERO
            }
        })
        .collect();
    let near = R::constant(if smearing > 0. {
        1e-3 * smearing
    } else {
        1e-10
    });
    let w = DMatrix::from_fn(m, m, |p, q| {
        let de = levels[p] - levels[q];
        if de.abs() > near {
            -(occupations[p] - occupations[q]) / de
        } else if smearing > 0. {
            (g[p] + g[q]) * half
        } else {
            R::ZERO
        }
    });
    PairWeights { w, g }
}

/// The blocks that share one chemical potential (one particle number): every block of a channel,
/// or both channels' blocks when the moment is free.
pub(in super::super) fn constraint_blocks(
    options: &Options,
    channels: usize,
    blocks_per_channel: usize,
) -> Vec<Vec<usize>> {
    if channels == 2 && options.free_moment && options.moment.is_none() {
        vec![(0..2 * blocks_per_channel).collect()]
    } else {
        (0..channels)
            .map(|c| (c * blocks_per_channel..(c + 1) * blocks_per_channel).collect())
            .collect()
    }
}

/// The k-point weight, levels, occupations and spin degeneracy of the blocks of a state, and the
/// blocks that share a chemical potential.
pub(in super::super) struct Bands<'a, R: MolecularReal> {
    pub weights: Vec<R>,
    pub levels: &'a [Vec<R>],
    pub occupations: &'a [Vec<R>],
    pub degeneracy: f64,
    pub smearing: f64,
    pub constraints: Vec<Vec<usize>>,
}

/// The bare response of every group: for each group, `sum_b w_b [ -sum_pq w_pq |M_pq|^2 ] +
/// sum_constraints (sum_b w_b sum_p g_p M_pp)^2 / (sum_b w_b sum_p g_p)` with `M = C^dagger P C`
/// of the group's shell projector `P` (`shells(block, group)` is `M`). The first term is the sum
/// over states, with the Fermi-surface term on the diagonal and the nearly degenerate pairs; the
/// second is the shift of the chemical potential that keeps the particle number (zero for
/// integer occupations). Accumulated in `R`.
pub(in super::super) fn bare_response<R: MolecularReal>(
    bands: &Bands<'_, R>,
    groups: usize,
    shells: &dyn Fn(usize, usize) -> Matrix<R>,
) -> Vec<R> {
    let mut out = vec![R::ZERO; groups];
    let mut diagonal = vec![vec![R::ZERO; groups]; bands.weights.len()];
    let mut density = vec![R::ZERO; bands.weights.len()];
    for b in 0..bands.weights.len() {
        let pairs = pair_weights(
            &bands.levels[b],
            &bands.occupations[b],
            bands.smearing,
            bands.degeneracy,
        );
        density[b] = pairs.g.iter().copied().sum::<R>();
        let m = pairs.g.len();
        for (gi, total) in out.iter_mut().enumerate() {
            let matrix = shells(b, gi);
            let mut sum = R::ZERO;
            for p in 0..m {
                for q in 0..m {
                    sum += pairs.w[(p, q)] * matrix[(p, q)].norm_sqr();
                }
            }
            *total -= bands.weights[b] * sum;
            diagonal[b][gi] = (0..m).map(|p| pairs.g[p] * matrix[(p, p)].re).sum::<R>();
        }
    }
    for set in &bands.constraints {
        let weight: R = set.iter().map(|&b| bands.weights[b] * density[b]).sum();
        if !(weight > R::ZERO) {
            continue;
        }
        for (gi, total) in out.iter_mut().enumerate() {
            let shift: R = set
                .iter()
                .map(|&b| bands.weights[b] * diagonal[b][gi])
                .sum();
            *total += shift * shift / weight;
        }
    }
    out
}

impl<R: MolecularReal> Solid<R> {
    /// The shells of the request grouped by element (and angular momentum).
    pub fn hubbard_groups(&self) -> Vec<ShellGroup> {
        let Some(h) = self.hubbard.as_ref() else {
            return vec![];
        };
        let mut groups: Vec<ShellGroup> = vec![];
        for (s, shell) in h.model.shells.iter().enumerate() {
            match groups
                .iter_mut()
                .find(|g| g.symbol == shell.symbol && g.l == shell.l)
            {
                Some(g) => g.shells.push(s),
                None => groups.push(ShellGroup {
                    symbol: shell.symbol.clone(),
                    l: shell.l,
                    shells: vec![s],
                }),
            }
        }
        groups
    }

    /// The shift of every shell for the element shifts of `options` (zero for the others).
    pub(in super::super) fn hubbard_shifts(&self, shifts: &[(String, f64)]) -> Vec<R> {
        let Some(h) = self.hubbard.as_ref() else {
            return vec![];
        };
        if shifts.is_empty() {
            return vec![];
        }
        h.model
            .shells
            .iter()
            .map(|s| {
                R::constant(
                    shifts
                        .iter()
                        .filter(|(symbol, _)| *symbol == s.symbol)
                        .map(|(_, a)| *a)
                        .sum::<f64>(),
                )
            })
            .collect()
    }

    /// The bare response of the occupations of every group to its own uniform shift, summed over
    /// the shells of the group: `sum_{s,t in group} dn_s/dalpha_t` of the Kohn-Sham states at
    /// fixed potentials, with `P = sum_s S^(1/2) Q_s Q_s^T S^(1/2)` (the occupations hold the spin
    /// degeneracy; see [`bare_response`] for the Fermi-surface term of a smeared state).
    /// Accumulated in `R`.
    pub fn hubbard_bare_response(&self, state: &State<R>, options: &Options) -> Result<Vec<R>> {
        if self.hubbard.is_none() {
            return Ok(vec![]);
        }
        let nk = self.kpoints.len();
        let groups = self.hubbard_groups();
        let bands = Bands {
            weights: (0..state.channels * nk)
                .map(|b| R::constant(self.kpoints[b % nk].weight))
                .collect(),
            levels: &state.eigenvalues,
            occupations: &state.occupations,
            degeneracy: state.degeneracy,
            smearing: options.smearing,
            constraints: constraint_blocks(options, state.channels, nk),
        };
        Ok(bare_response(&bands, groups.len(), &|b, gi| {
            self.hubbard_shell_matrix(&state.coefficients[b], b, &groups[gi].shells)
        }))
    }

    /// The projector `P = sum_s S^(1/2) Q_s Q_s^T S^(1/2)` of the shells `shells` in the basis of
    /// the bands `c` of block `b`: `M = sum_s (Q_s^T S^(1/2) C)^dagger (Q_s^T S^(1/2) C)`.
    pub(in super::super) fn hubbard_shell_matrix(
        &self,
        c: &Matrix<R>,
        b: usize,
        shells: &[usize],
    ) -> Matrix<R> {
        let m = self.m();
        let k = b % self.kpoints.len();
        let mut matrix = Matrix::<R>::zeros(m, m);
        let Some(h) = self.hubbard.as_ref() else {
            return matrix;
        };
        for &s in shells {
            let index = &h.indices[s];
            let rows = DMatrix::from_fn(index.len(), m, |i, j| h.root[k][(index[i], j)]);
            let g = rows * c;
            matrix += g.adjoint() * g;
        }
        matrix
    }
}
