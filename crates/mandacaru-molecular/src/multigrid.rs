//! Two-level integration-grid SCF of a molecule on the atom-centered engine: the same basis on
//! the target grid and on the level-0 grid. Both levels build Fock matrices in the same
//! orbital space, so nothing is interpolated between the grids.
//!
//! - Cascadic: converge on the coarse grid and hand its orbitals to the caller, which finishes
//!   on the target grid.
//! - V-cycle: full approximation scheme by defect correction. Each cycle makes one Fock build on
//!   the target grid and solves `F_coarse[D] + (F_fine - F_coarse)` self-consistently on the
//!   coarse grid; the fixed point is that of the target grid alone.
use super::dft::Filling;
use super::real::MolecularReal;
use super::{
    occupation,
    scf::{self, Iteration},
    MolecularIntegrals, MultigridScf, ScfOptions,
};
use mandacaru_math::smearing::Smearing;
use mandacaru_math::Result;
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// Why a requested mode cannot run, for the run log.
pub(crate) const NO_HIERARCHY: &str =
    "only the atom-centered (NAO-AE) engine has a hierarchy of integration grids";
pub(crate) const NO_COARSER_GRID: &str = "integration_level 0 has no coarser grid";
/// The integer-occupation rerun from the density of a lightly smeared SCF.
pub(crate) const SETTLED: &str =
    "a lightly smeared SCF started the run, which finished on the target grid";
/// A V-cycle of a crystal hybrid: fewer target-grid builds, little or no time saved (LiH PBE0
/// and a spinor H chain).
pub(crate) const CRYSTAL_HYBRID: &str = "the exact exchange is rebuilt in every Fock build of \
    both grids and sets the cost, so fewer target-grid builds save little";

/// What the run log adds to the build counts of a mode that ran: a V-cycle that stopped
/// contracting, or a hybrid functional, whose exact exchange is not coarsened on a molecule.
pub(crate) fn reason(stalled: bool, hybrid: bool) -> Option<&'static str> {
    if stalled {
        Some("the V-cycle stopped contracting and DIIS finished on the target grid")
    } else if hybrid {
        Some(
            "the exact-exchange pair matrix of the target grid serves both grids, so only the \
             semilocal and Hartree builds are coarsened",
        )
    } else {
        None
    }
}

/// How the orbitals of a run are filled.
pub(crate) struct Channels<'a> {
    /// Electrons of each channel.
    pub electrons: &'a [usize],
    /// The smearing of the occupations; `None` is the aufbau determinant.
    pub smearing: Option<Smearing>,
    /// The smearing width (Hartree).
    pub width: f64,
    /// Electrons per orbital a channel stands for (2 for a spin-restricted channel).
    pub degeneracy: f64,
    /// Solve every coarse start (else the first converged one ends the search).
    pub every_start: bool,
}

/// The state a V-cycle converged on the target grid.
pub(crate) struct CycleState<R: MolecularReal, T> {
    /// Kohn-Sham energy without the entropy term.
    pub energy: R,
    /// What the target-grid build returned beside the energy.
    pub parts: T,
    pub coefficients: Vec<Matrix<R>>,
    pub levels: Vec<Vec<R>>,
    pub densities: Vec<Matrix<R>>,
    pub occupations: Vec<Vec<R>>,
    /// `-width S` of the occupations.
    pub entropy: R,
    pub history: Vec<Iteration<R>>,
}

pub(crate) enum Outcome<R: MolecularReal, T> {
    /// Orbitals and their levels to finish on the target grid.
    Warm(Vec<Matrix<R>>, Vec<Vec<R>>),
    Converged(Box<CycleState<R, T>>),
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// Run `mode` (cascadic or V-cycle) from `starts`: `coarse` and `fine` are the Fock matrix and
    /// energy of a density on the two grids, `diagonalize` the eigensolver of a Fock matrix.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn multigrid<T>(
        &self,
        mode: MultigridScf,
        starts: &[(Vec<Matrix<R>>, Vec<Vec<R>>)],
        channels: &Channels<'_>,
        options: &ScfOptions,
        projector: Option<&std::sync::Arc<scf::DensityProjector<R>>>,
        mut coarse: impl FnMut(&[Matrix<R>]) -> Result<(Vec<Matrix<R>>, R)>,
        mut fine: impl FnMut(&[Matrix<R>]) -> Result<(Vec<Matrix<R>>, R, T)>,
        diagonalize: impl Fn(Matrix<R>) -> Result<(Vec<R>, Matrix<R>)>,
    ) -> Result<Outcome<R, T>> {
        fn filling<'a, R: MolecularReal>(
            channels: &Channels<'_>,
            levels: &'a [Vec<R>],
        ) -> Option<Filling<'a, R>> {
            channels.smearing.map(|smearing| Filling {
                levels,
                width: channels.width,
                degeneracy: channels.degeneracy,
                smearing,
                density_mixing: None,
            })
        }
        let rayleigh = |f: &[Matrix<R>], c: &[Matrix<R>]| -> Vec<Vec<R>> {
            f.iter()
                .zip(c)
                .map(|(fm, cm)| {
                    (0..cm.ncols())
                        .map(|j| (cm.column(j).adjoint() * fm * cm.column(j))[(0, 0)].re)
                        .collect()
                })
                .collect()
        };

        // The starts on the coarse grid (silenced): the lowest free energy is kept.
        let mut coarse_opts = options.clone();
        coarse_opts.tolerance = (options.tolerance * 1e4).clamp(1e-5, 1e-4);
        coarse_opts.max_iterations = options.max_iterations.min(60);
        let mut best: Option<(Vec<Matrix<R>>, Vec<Vec<R>>, R)> = None;
        for (start, levels) in starts {
            let run = self.context.without_progress(|| {
                self.iterate_start(
                    start,
                    channels.electrons,
                    filling(channels, levels),
                    &coarse_opts,
                    projector,
                    &mut coarse,
                )
            })?;
            let (f_c, e_c) = coarse(&run.densities)?;
            let c_levels = rayleigh(&f_c, &run.coefficients);
            let free_e = e_c + run.entropy;
            if best.as_ref().is_none_or(|b| free_e < b.2) {
                best = Some((run.coefficients, c_levels, free_e));
            }
            if run.converged && !channels.every_start {
                break;
            }
        }
        let Some((mut cur_c, mut cur_levels, _)) = best else {
            return Err(super::invalid("a multigrid SCF needs at least one start"));
        };
        if mode != MultigridScf::VCycle {
            return Ok(Outcome::Warm(cur_c, cur_levels));
        }

        let degen = R::constant(channels.degeneracy);
        let (resolved_res, resolved_e) = self.scf_resolution();
        let tol_res = R::constant(options.tolerance).larger(resolved_res);
        let tol_e = R::constant(options.tolerance).larger(resolved_e);
        let mut history: Vec<Iteration<R>> = Vec::new();
        let mut e_old: Option<R> = None;
        let mut prev_res = f64::INFINITY;
        let max_outer = options.max_iterations.clamp(2, 20);

        for outer in 0..max_outer {
            self.context.check_cancelled()?;
            let mut cur_d = Vec::with_capacity(cur_c.len());
            let mut cur_occ = Vec::with_capacity(cur_c.len());
            let mut entropy = R::ZERO;
            for ((cm, &n_el), lvls) in cur_c.iter().zip(channels.electrons).zip(&cur_levels) {
                let occ = match channels.smearing {
                    Some(scheme) => {
                        let (occ, ent) = occupation::occupations_and_entropy(
                            lvls,
                            n_el,
                            scheme,
                            R::constant(channels.width),
                        )?;
                        // The same -width * degeneracy * S as `iterate_start`.
                        entropy -= ent * R::constant(channels.width) * degen;
                        occ
                    }
                    None => occupation::aufbau(cm.ncols(), n_el),
                };
                cur_d.push(occupation::density(cm, &occ));
                cur_occ.push(occ);
            }
            // One build on the target grid.
            let (f_fine, e_elec, parts) = fine(&cur_d)?;
            let e_free = e_elec + entropy;
            let res_f = cur_d
                .iter()
                .zip(&f_fine)
                .map(|(d_s, f_s)| {
                    let comm = f_s * d_s - d_s * f_s;
                    comm.iter()
                        .map(|z| z.re * z.re + z.im * z.im)
                        .sum::<R>()
                        .root()
                })
                .fold(R::ZERO, R::larger);
            let delta = e_old.map(|old| e_free - old);
            e_old = Some(e_free);
            history.push(Iteration {
                iteration: outer + 1,
                energy: e_free,
                delta,
                residual: res_f,
            });
            self.context.report(|| {
                mandacaru_math::progress::Progress::new("scf")
                    .count("iteration", outer + 1)
                    .energy("energy", e_free.report())
                    .energy_if("delta", delta.map(|d| d.report()))
                    .number("residual", res_f.report())
            });

            let tol_comm = R::constant(options.tolerance.sqrt() * 1e-2).larger(tol_res);
            let e_ok = delta.is_some_and(|d| d.mag() < tol_e) || res_f < tol_res;
            if res_f < tol_comm && e_ok {
                // Final orbitals from the converged target-grid Fock matrix.
                let mut coefficients = Vec::with_capacity(f_fine.len());
                let mut levels = Vec::with_capacity(f_fine.len());
                for fm in f_fine {
                    let (evals, evecs) = diagonalize(fm)?;
                    coefficients.push(evecs);
                    levels.push(evals);
                }
                return Ok(Outcome::Converged(Box::new(CycleState {
                    energy: e_elec,
                    parts,
                    coefficients,
                    levels,
                    densities: cur_d,
                    occupations: cur_occ,
                    entropy,
                    history,
                })));
            }

            // A cycle that stops contracting ends here; the caller finishes with target-grid DIIS.
            if outer >= 2 && res_f.report() > 0.5 * prev_res {
                break;
            }
            prev_res = res_f.report();

            // One coarse build at the same density gives the defect F_fine - F_coarse.
            let (f_coarse, _) = coarse(&cur_d)?;
            let defect: Vec<Matrix<R>> = f_fine
                .iter()
                .zip(&f_coarse)
                .map(|(ff, fc)| ff - fc)
                .collect();

            let mut inner_opts = options.clone();
            inner_opts.tolerance = (0.05 * res_f.report()).max(0.2 * options.tolerance);
            inner_opts.max_iterations = 20;
            // The inner solve starts from the eigenvectors of the target-grid Fock matrix.
            let mut start_c = Vec::with_capacity(f_fine.len());
            let mut start_l = Vec::with_capacity(f_fine.len());
            for fm in f_fine {
                let (ev, ec) = diagonalize(fm)?;
                start_c.push(ec);
                start_l.push(ev);
            }
            let mut corrected = |d: &[Matrix<R>]| -> Result<(Vec<Matrix<R>>, R)> {
                let (mut fc, mut energy) = coarse(d)?;
                for (s, (f_s, d_s)) in fc.iter_mut().zip(d).enumerate() {
                    *f_s += &defect[s];
                    energy += degen * (d_s * &defect[s]).trace().re;
                }
                Ok((fc, energy))
            };
            let inner = self.context.without_progress(|| {
                self.iterate_start(
                    &start_c,
                    channels.electrons,
                    filling(channels, &start_l),
                    &inner_opts,
                    projector,
                    &mut corrected,
                )
            })?;
            let (f_end, _) = corrected(&inner.densities)?;
            cur_levels = rayleigh(&f_end, &inner.coefficients);
            cur_c = inner.coefficients;
        }
        Ok(Outcome::Warm(cur_c, cur_levels))
    }
}
