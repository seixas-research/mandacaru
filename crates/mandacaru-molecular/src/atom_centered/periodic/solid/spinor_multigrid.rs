//! The two-level V-cycle of a spinor crystal: one Fock build on the target grid per cycle and a
//! self-consistent solve of `F_coarse[D] + (F_fine - F_coarse)` on the level-0 grid.
use super::{blocks_of, numbers_of, Matrix, Options, Output, Solid, SpinorState};
use crate::real::MolecularReal;
use mandacaru_basis::Basis;
use mandacaru_math::Result;

impl<R: MolecularReal> Solid<R> {
    /// [`Solid::solve_spinor_state`] by the V-cycle with `coarse`, the same basis and k-points on
    /// the level-0 grid. The fixed point is that of this grid alone.
    pub fn solve_spinor_vcycle(
        &self,
        coarse: &Solid<R>,
        basis: &Basis,
        options: &Options,
        starts: &[[f64; 3]],
    ) -> Result<(Output, SpinorState<R>)> {
        let (m2, nk) = (2 * self.m(), self.kpoints.len());
        let hybrid = mandacaru_models::functional(&options.functional)?
            .screened_exchange
            .is_some()
            .then_some(crate::multigrid::CRYSTAL_HYBRID);
        let mut first = options.clone();
        first.tolerance = (options.tolerance * 1e4).clamp(1e-5, 1e-4);
        first.max_iterations = options.max_iterations.min(45);
        let (start, _) = self
            .ctx
            .without_progress(|| coarse.solve_spinor_state(basis, &first, starts))?;
        let (mut target_builds, mut coarse_builds) = (0, start.iterations);
        let mut one = options.clone();
        one.max_iterations = 1;
        let zero: [Matrix<R>; 0] = [];
        let mut x = start.fock;
        let mut energy = R::ZERO;
        let mut previous = f64::INFINITY;
        let mut rows = vec![];
        let mut stalled = false;
        for outer in 0..options.max_iterations.clamp(2, 20) {
            one.guess = x.clone();
            let (mut fine, state) =
                self.solve_spinor_pass(basis, &one, starts, Some((&zero, energy)))?;
            target_builds += 1;
            let mut row = fine.scf_iterations[0].clone();
            row.iteration = outer + 1;
            row.delta = (outer > 0).then(|| fine.energy - energy.report());
            let residual = row.residual;
            rows.push(row);
            energy = R::constant(fine.energy);
            if fine.converged {
                fine.scf_iterations = rows;
                fine.iterations = outer + 1;
                fine.multigrid = Some(crate::scf::MultigridNote {
                    mode: "vcycle",
                    target: target_builds,
                    coarse: coarse_builds,
                    reason: hybrid,
                });
                return Ok((fine, state));
            }
            let f_fine = blocks_of::<R>(&fine.fock, nk, m2)?;
            if outer >= 2 && residual > 0.5 * previous {
                stalled = true;
                x = fine.fock;
                break;
            }
            previous = residual;
            let (at_x, _) = coarse.solve_spinor_pass(basis, &one, starts, Some((&zero, energy)))?;
            coarse_builds += 1;
            let defect: Vec<Matrix<R>> = f_fine
                .iter()
                .zip(blocks_of::<R>(&at_x.fock, nk, m2)?)
                .map(|(f, c)| f - c)
                .collect();
            // The inner solve stops at a residual a twentieth of the fine one.
            let target = 0.05 * residual;
            let mut inner = options.clone();
            inner.tolerance = (100. * target * target).clamp(options.tolerance, 1e-4);
            inner.max_iterations = 20;
            inner.guess = fine.fock;
            let (solved, _) = self.ctx.without_progress(|| {
                coarse.solve_spinor_pass(basis, &inner, starts, Some((&defect, R::ZERO)))
            })?;
            coarse_builds += solved.iterations;
            x = solved.fock;
        }
        // Not contracting: finish with DIIS on this grid.
        let mut rest = options.clone();
        rest.guess = numbers_of(&blocks_of::<R>(&x, nk, m2)?);
        let (mut out, state) = self.solve_spinor_state(basis, &rest, starts)?;
        out.multigrid = Some(crate::scf::MultigridNote {
            mode: "vcycle",
            target: target_builds,
            coarse: coarse_builds,
            reason: crate::multigrid::reason(stalled, false).or(hybrid),
        });
        Ok((out, state))
    }
}
