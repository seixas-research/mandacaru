//! Restricted open-shell Kohn-Sham (ROKS): one set of spatial orbitals, `n_d` doubly occupied and
//! `n_s` singly occupied (alpha spin), whose alpha and beta densities feed the collinear
//! functional. The orbitals are the eigenvectors of Roothaan's effective Fock matrix
//! (Roothaan, Rev. Mod. Phys. 32, 179, 1960), built from the two spin Fock matrices in the blocks
//! of the doubly occupied (c), singly occupied (o) and empty (v) orbitals:
//!
//! - the diagonal blocks (cc, oo, vv) and the cv block hold `(F^a + F^b) / 2`,
//! - the co block holds `F^b`, the ov block holds `F^a`.
//!
//! These are the couplings that vanish at the energy minimum under the constraint: rotating a
//! doubly occupied orbital into a singly occupied one changes only the beta energy, a singly
//! occupied one into an empty one only the alpha energy, a doubly occupied one into an empty one
//! both.
//!
//! The iteration is Pulay DIIS on the effective Fock matrix with a level shift of the empty
//! block while the error is large. `step` evaluates the spin Fock matrices and the energy of a
//! pair of densities, so that the same loop solves the whole system and the embedded subsystem.
use crate::embedding::operators::{hermitian_part, largest, scaled, Matrix};
use crate::real::MolecularReal;
use crate::scf::Diis;
use crate::{invalid, MolecularIntegrals, ScfOptions};
use mandacaru_math::{linalg::eigen, Result};

/// A converged (or not) restricted open-shell state.
#[derive(Clone, Debug)]
pub struct RoksState<R: MolecularReal> {
    pub functional: String,
    /// Doubly and singly occupied orbital counts.
    pub counts: [usize; 2],
    /// The orbitals (`m x m` columns): doubly occupied, singly occupied, empty.
    pub coefficients: Matrix<R>,
    /// The eigenvalues of the effective Fock matrix.
    pub levels: Vec<R>,
    /// `[alpha, beta]` densities.
    pub densities: Vec<Matrix<R>>,
    /// Electronic energy.
    pub energy: R,
    pub converged: bool,
    pub iterations: usize,
}

impl<R: MolecularReal> RoksState<R> {
    /// Electrons per spin `[alpha, beta]`.
    pub fn particles(&self) -> [usize; 2] {
        [self.counts[0] + self.counts[1], self.counts[0]]
    }
}

/// What [`MolecularIntegrals::roks_iterate`] reached.
pub(crate) struct RoksRun<R: MolecularReal> {
    pub coefficients: Matrix<R>,
    pub levels: Vec<R>,
    pub densities: Vec<Matrix<R>>,
    pub energy: R,
    pub converged: bool,
    pub iterations: usize,
}

/// The projector of columns `from..to` of `c`.
fn projector<R: MolecularReal>(c: &Matrix<R>, from: usize, to: usize) -> Matrix<R> {
    let columns = c.columns(from, to - from);
    columns * columns.adjoint()
}

/// How the blocks (doubly occupied, singly occupied, empty) of the iteration are chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Configuration {
    /// The first steps settle the configuration the guess gives by the order of the levels, then
    /// the blocks follow the maximum-overlap rule.
    Settle,
    /// The start is a configuration to keep (the active subsystem of a whole state): every step
    /// follows the maximum-overlap rule.
    Keep,
}

impl Configuration {
    /// The first iteration whose blocks follow the maximum-overlap rule instead of the order of
    /// the levels.
    fn follow_from(self) -> usize {
        match self {
            Self::Settle => 4,
            Self::Keep => 1,
        }
    }
}

/// The columns of `next` regrouped into the blocks of the doubly occupied, singly occupied and
/// empty orbitals: each occupied block takes the `counts` columns with the largest weight in the
/// projector (`blocks`) of the same block of the last step, the rest are the empty block. Within a
/// block the columns keep their order.
fn keep_blocks<R: MolecularReal>(
    next: &Matrix<R>,
    blocks: &[&Matrix<R>; 2],
    counts: [usize; 2],
) -> Matrix<R> {
    let m = next.ncols();
    let mut free: Vec<usize> = (0..m).collect();
    let mut order = Vec::with_capacity(m);
    for (block, &count) in blocks.iter().zip(&counts) {
        let weight = |j: usize| (next.column(j).adjoint() * *block * next.column(j))[(0, 0)].re;
        let mut ranked = free.clone();
        ranked.sort_by(|&a, &b| {
            weight(b)
                .partial_cmp(&weight(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut chosen: Vec<usize> = ranked.into_iter().take(count).collect();
        chosen.sort_unstable();
        free.retain(|j| !chosen.contains(j));
        order.extend(chosen);
    }
    order.extend(free);
    Matrix::<R>::from_fn(m, m, |i, j| next[(i, order[j])])
}

/// Roothaan's effective Fock matrix of the spin Fock matrices `fa`, `fb` for the projectors
/// `pc`, `po`, `pv` of the doubly occupied, singly occupied and empty orbitals.
fn effective_fock<R: MolecularReal>(
    fa: &Matrix<R>,
    fb: &Matrix<R>,
    pc: &Matrix<R>,
    po: &Matrix<R>,
    pv: &Matrix<R>,
) -> Matrix<R> {
    let mean = scaled(&(fa + fb), R::constant(0.5));
    let mut out = Matrix::<R>::zeros(fa.nrows(), fa.ncols());
    for p in [pc, po, pv] {
        out += p * &mean * p;
    }
    out += pc * fb * po + po * fb * pc;
    out += po * fa * pv + pv * fa * po;
    out += pc * &mean * pv + pv * &mean * pc;
    hermitian_part(&out)
}

/// Roothaan's effective Fock matrix of the spin Fock matrices `fock` (alpha, beta) in the
/// orbitals `c` with the occupation `counts`.
pub(crate) fn effective_fock_of<R: MolecularReal>(
    fock: &[Matrix<R>],
    c: &Matrix<R>,
    counts: [usize; 2],
) -> Matrix<R> {
    let m = c.ncols();
    let (nd, ns) = (counts[0], counts[1]);
    effective_fock(
        &fock[0],
        &fock[1],
        &projector(c, 0, nd),
        &projector(c, nd, nd + ns),
        &projector(c, nd + ns, m),
    )
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The restricted open-shell Kohn-Sham state of `particles` (`[alpha, beta]`, alpha at least
    /// beta) for `functional`.
    pub fn restricted_open_shell(
        &self,
        functional: &str,
        particles: [usize; 2],
        options: &ScfOptions,
    ) -> Result<RoksState<R>> {
        if particles[0] < particles[1] || particles[0] > self.m() {
            return Err(invalid(
                "restricted open-shell Kohn-Sham needs at least as many alpha as beta electrons, \
                 and no more than the basis holds",
            ));
        }
        if self.has_spin_orbit() {
            return Err(mandacaru_math::Error::Unsupported(
                "restricted open-shell Kohn-Sham cannot carry the spin-orbit term".into(),
            ));
        }
        let counts = [particles[1], particles[0] - particles[1]];
        let (_, core) = eigen(self.kohn_sham_core())?;
        let run = self.roks_iterate(
            &core,
            counts,
            options,
            Configuration::Settle,
            |d: &[Matrix<R>]| self.kohn_sham_fock(functional, d),
        )?;
        Ok(RoksState {
            functional: functional.to_string(),
            counts,
            coefficients: run.coefficients,
            levels: run.levels,
            densities: run.densities,
            energy: run.energy,
            converged: run.converged,
            iterations: run.iterations,
        })
    }

    /// The ROKS iteration from the orbitals `start`, for the doubly and singly occupied counts
    /// `counts` and the evaluation `step` of `[alpha, beta]` densities to their Fock matrices
    /// and energy.
    pub(crate) fn roks_iterate(
        &self,
        start: &Matrix<R>,
        counts: [usize; 2],
        options: &ScfOptions,
        configuration: Configuration,
        mut step: impl FnMut(&[Matrix<R>]) -> Result<(Vec<Matrix<R>>, R)>,
    ) -> Result<RoksRun<R>> {
        let m = start.nrows();
        let (nd, ns) = (counts[0], counts[1]);
        if nd + ns > m || options.max_iterations == 0 || !(options.tolerance > 0.) {
            return Err(invalid(
                "invalid restricted open-shell occupation or controls",
            ));
        }
        let tolerance = R::constant(options.tolerance).larger(self.scf_resolution().0);
        let mut c = start.clone();
        let mut mixer = Diis::<R>::new();
        let mut previous: Option<R> = None;
        for iteration in 1..=options.max_iterations {
            let pc = projector(&c, 0, nd);
            let po = projector(&c, nd, nd + ns);
            let pv = projector(&c, nd + ns, m);
            let densities = vec![&pc + &po, pc.clone()];
            let (f, energy) = step(&densities)?;
            if f.len() != 2 {
                return Err(invalid(
                    "the open-shell Fock build must return two spin matrices",
                ));
            }
            let effective = effective_fock(&f[0], &f[1], &pc, &po, &pv);
            let occupied = &pc + &po;
            // The orbital gradient of Roothaan's matrix: its couplings between the blocks.
            let gradient = largest(&(&effective * &pc - &pc * &effective))
                .larger(largest(&(&effective * &occupied - &occupied * &effective)));
            let delta = previous.map(|p| energy - p);
            previous = Some(energy);
            if delta.is_some_and(|d| d.mag() < tolerance) && gradient < tolerance {
                return self.roks_finish(&mut step, c, counts, iteration, true);
            }
            let extrapolated = mixer
                .extrapolate(&[effective.clone(), effective], &[pc.clone(), occupied])
                .swap_remove(0);
            let shift = if iteration < 8 {
                R::constant(0.5)
            } else if gradient > R::constant(1e-2) {
                R::constant(0.2)
            } else {
                R::ZERO
            };
            let shifted = extrapolated + scaled(&pv, shift);
            let (_, next) = eigen(self.fock_hermitian(shifted))?;
            c = if iteration < configuration.follow_from() {
                next
            } else {
                // Maximum overlap with the blocks of the last step: two near-degenerate orbitals
                // of the doubly and singly occupied blocks (the pi pair of a radical) would
                // otherwise swap their roles at every step.
                keep_blocks(&next, &[&pc, &po], counts)
            };
        }
        self.roks_finish(&mut step, c, counts, options.max_iterations, false)
    }

    /// The densities, energy and levels of the orbitals `c` after the last iteration.
    fn roks_finish(
        &self,
        step: &mut impl FnMut(&[Matrix<R>]) -> Result<(Vec<Matrix<R>>, R)>,
        c: Matrix<R>,
        counts: [usize; 2],
        iterations: usize,
        converged: bool,
    ) -> Result<RoksRun<R>> {
        let m = c.nrows();
        let (nd, ns) = (counts[0], counts[1]);
        let pc = projector(&c, 0, nd);
        let po = projector(&c, nd, nd + ns);
        let pv = projector(&c, nd + ns, m);
        let densities = vec![&pc + &po, pc.clone()];
        let (f, energy) = step(&densities)?;
        let effective = effective_fock(&f[0], &f[1], &pc, &po, &pv);
        // The orbitals that built the densities, with the level of each in the effective Fock.
        let levels = (0..m)
            .map(|j| (c.column(j).adjoint() * &effective * c.column(j))[(0, 0)].re)
            .collect();
        Ok(RoksRun {
            coefficients: c,
            levels,
            densities,
            energy,
            converged,
            iterations,
        })
    }
}
