//! Projection-based embedding of a Gamma, spin-restricted, closed-shell crystal state: the
//! occupied orbitals of the Kohn-Sham solution are localized (Pipek-Mezey with Lowdin/Mulliken
//! populations or SPADE), partitioned into active `gamma_A` and environment `gamma_B`, and solved
//! self-consistently in the embedded operator `F_A[gamma] = F[gamma] + v_emb + P_B` with either
//! the shifted Huzinaga projector `P_B = -((F - mu_ref S) gamma_B S + S gamma_B (F - mu_ref S))`
//! or the Manby-Miller level-shift projector `P_B = mu S gamma_B S`.
//!
//! For the second-quantized WF-in-DFT model, the occupied environment subspace `O_B` is projected
//! out explicitly via [`complement_basis`] (`gamma_B S C_A = 0`) before diagonalizing the embedded
//! Fock matrix, preventing Pauli-violating excitations into already-occupied environment orbitals
//! and guaranteeing a vanishing projector residual in the active space.
use super::{real_phase, Matrix, Options, Solid, State};
use crate::embedding::{
    build_projector, complement_basis,
    localize::{localizer, LocalizationFrame},
    operators::{congruence, hermitian_part, hermiticity_error, trace_product},
    EmbeddingSpec, Selection,
};
use crate::{invalid, real::MolecularReal, transform::Model};
use mandacaru_math::{linalg::eigen, raised_tolerance, Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use serde_json::{json, Value};

/// What the partition, embedded SCF, and energies of an embedded crystal say.
#[derive(Clone, Debug)]
pub struct EmbeddingReport {
    /// The occupied localized orbitals on the active atoms and in the environment.
    pub active_orbitals: usize,
    pub environment_orbitals: usize,
    /// The Kohn-Sham electronic energy of the whole system, of the active density alone, and the
    /// constant the embedded energy adds to the expectation value of the embedded Hamiltonian.
    pub energy_total: f64,
    pub energy_active: f64,
    pub constant: f64,
    /// The population of each localized orbital on the active atoms.
    pub weights: Vec<f64>,
    /// The DFT-in-DFT total energy (Hartree, ion-ion included) from the embedded Kohn-Sham SCF.
    pub dft_in_dft_energy: f64,
    /// Whether the embedded Kohn-Sham SCF converged.
    pub embedded_scf_converged: bool,
    /// Largest `|<p|P_B|q>|` in the complement active space.
    pub projector_residual: f64,
    /// Unified JSON diagnostics matching `run_log::embedding`.
    pub diagnostics: Value,
}

fn real_part<R: MolecularReal>(a: &Matrix<R>) -> DMatrix<R> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| a[(i, j)].re)
}

fn complex<R: MolecularReal>(a: &DMatrix<R>) -> Matrix<R> {
    DMatrix::from_fn(a.nrows(), a.ncols(), |i, j| {
        Complex::new(a[(i, j)], R::ZERO)
    })
}

/// Real symmetric eigenvectors of a real-valued Hermitian matrix (avoids complex mixing of
/// degenerate Gamma eigenvectors that would lose orthogonality upon taking real parts).
fn real_symmetric_eigen<R: MolecularReal>(matrix: &Matrix<R>) -> Result<(Vec<R>, DMatrix<R>)> {
    let imag_max = matrix.iter().fold(R::ZERO, |acc, z| acc.larger(z.im.mag()));
    if imag_max < R::constant(1e-8) {
        let sym = DMatrix::from_fn(matrix.nrows(), matrix.ncols(), |i, j| {
            R::constant(0.5) * (matrix[(i, j)].re + matrix[(j, i)].re)
        });
        let (eigenvalues, eigenvectors) = mandacaru_math::linalg::checked_lower_symmetric(sym)?;
        let eig = nalgebra::SymmetricEigen {
            eigenvalues,
            eigenvectors,
        };
        let mut order: Vec<usize> = (0..eig.eigenvalues.len()).collect();
        order.sort_by(|&a, &b| {
            eig.eigenvalues[a]
                .report()
                .total_cmp(&eig.eigenvalues[b].report())
        });
        let values: Vec<R> = order.iter().map(|&i| eig.eigenvalues[i]).collect();
        let vectors = DMatrix::from_fn(matrix.nrows(), order.len(), |i, j| {
            eig.eigenvectors[(i, order[j])]
        });
        return Ok((values, vectors));
    }
    let (values, mut vectors) = eigen(super::hermitian(matrix))?;
    real_phase(&mut vectors);
    Ok((values, real_part(&vectors)))
}

/// Pulay DIIS extrapolation of a single Hermitian Fock matrix history, hardened via
/// `mandacaru_math::pulay::pulay_weights` with a diagonally scaled minimum-norm fallback
/// whenever plain LU is singular or produces unbounded coefficients.
pub(crate) fn diis_gamma<R: MolecularReal>(history: &[(Matrix<R>, Matrix<R>)]) -> Matrix<R> {
    let n = history.len();
    let m = history[0].0.nrows();
    if n <= 1 {
        return history[0].0.clone();
    }
    let mut gram = DMatrix::<R>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            gram[(i, j)] = trace_product(&history[i].1.adjoint(), &history[j].1);
        }
    }
    let minimizes = |w: &[R]| -> bool {
        let mut combined = R::ZERO;
        for i in 0..n {
            for j in 0..n {
                combined += w[i] * gram[(i, j)] * w[j];
            }
        }
        let smallest = (0..n)
            .map(|i| gram[(i, i)])
            .fold(R::constant(f64::INFINITY), |a, b| if b < a { b } else { a });
        combined <= smallest * R::constant(1.0 + 1e-6)
    };
    let bound = R::constant(1e3);
    let weights = mandacaru_math::pulay::pulay_weights(&gram, false, R::constant(1e-10), |w| {
        w.iter().all(|v| v.mag() <= bound) && minimizes(w)
    })
    .or_else(|| {
        mandacaru_math::pulay::pulay_weights(&gram, true, R::constant(1e-10), |w| {
            w.iter().all(|v| v.mag() <= bound) && minimizes(w)
        })
    });
    match weights {
        Some(w) => {
            let mut out = Matrix::<R>::zeros(m, m);
            for (i, (fock, _)) in history.iter().enumerate() {
                out += fock * Complex::new(w[i], R::ZERO);
            }
            out
        }
        None => history[n - 1].0.clone(),
    }
}

/// Largest singular-value gap cut (matches `embedding::partition::largest_gap`).
pub(super) fn spade_gap_cut(sigma: &[f64], threshold: f64) -> usize {
    match sigma.len() {
        0 => 0,
        1 => usize::from(sigma[0] * sigma[0] >= threshold),
        n => {
            let gap = |c: usize| sigma[c - 1] - sigma.get(c).copied().unwrap_or(0.);
            let tail = sigma[n - 1] * sigma[n - 1] >= threshold;
            let last = if tail { n } else { n - 1 };
            (1..=last).fold(1, |best, c| if gap(c) > gap(best) { c } else { best })
        }
    }
}

impl<R: MolecularReal> Solid<R> {
    /// The `m` columns of a Fock build of the orbitals `columns` (S-orthonormal). The exact
    /// exchange forms its operator between the orbitals of the block, so with one (`fraction`
    /// positive) the block is completed by the orbitals S-orthogonal to `columns`, else the
    /// operator would lack every block outside the occupied one; without it the rest is zero.
    pub(super) fn completed(&self, fraction: f64, columns: &Matrix<R>) -> Result<Matrix<R>> {
        let (m, k) = (self.m(), columns.ncols());
        let mut out = Matrix::<R>::zeros(m, m);
        out.columns_mut(0, k).copy_from(columns);
        if fraction > 0. && k < m {
            let x = self.orthogonalizer(0)?;
            let frame = x.adjoint() * &self.overlap[0] * columns;
            // Ascending eigenvalues: the `m - k` zero ones are the complement of the orbitals.
            let (_, vectors) = eigen(super::hermitian(&(&frame * frame.adjoint())))?;
            let rest = &x * vectors.columns(0, m - k);
            out.columns_mut(k, m - k).copy_from(&rest);
        }
        Ok(out)
    }

    /// The Fock matrix and the electronic energy (no ion-ion term) of the closed-shell density
    /// of the orbitals `columns` (each doubly occupied).
    fn fock_of(
        &self,
        options: &Options,
        state: &State<R>,
        columns: &Matrix<R>,
    ) -> Result<(Matrix<R>, R)> {
        let m = self.m();
        let k = columns.ncols();
        let padded = self.completed(state.exchange_fraction, columns)?;
        let occupation: Vec<R> = (0..m)
            .map(|j| if j < k { R::constant(2.) } else { R::ZERO })
            .collect();
        let pass = self.fock_pass(
            options,
            (state.exchange_fraction, state.exchange_omega),
            &[padded],
            &[occupation],
            (1, 2.),
            None,
        )?;
        let energy = pass.e_kin
            + pass.e_en
            + pass.e_h
            + pass.e_xc
            + pass.e_exact
            + pass.e_hubbard
            + pass.e_solvation;
        Ok((super::hermitian(&pass.next[0]), energy))
    }

    /// The embedded model of the restricted closed-shell `state` at Gamma with the atoms
    /// `active` (indices of this cell) as subsystem A, using default Pipek-Mezey / Lowdin /
    /// Huzinaga settings.
    pub fn embedded_model(
        &self,
        ctx: &Context,
        options: &Options,
        state: &State<R>,
        (active, threshold): (&[usize], f64),
    ) -> Result<(Model<R>, EmbeddingReport)> {
        let mut spec = EmbeddingSpec::parse(&format!(
            r#"{{"active_atoms": [0], "xc": {:?}, "threshold": {threshold}}}"#,
            options.functional
        ))?;
        spec.options.threshold = threshold;
        self.embedded_model_with_spec(ctx, options, state, active, &spec)
    }

    /// Full projection-based embedding of a Gamma, spin-restricted, closed-shell `NAO` crystal
    /// state supporting Pipek-Mezey (`lowdin`/`mulliken`) and SPADE localization, Huzinaga and
    /// Manby-Miller level-shift projectors, embedded DFT-in-DFT SCF, strict complement-subspace
    /// projection (`gamma_B S C_A = 0`), and `frozen`/`active_orbitals` selection.
    pub fn embedded_model_with_spec(
        &self,
        ctx: &Context,
        options: &Options,
        state: &State<R>,
        active: &[usize],
        spec: &EmbeddingSpec,
    ) -> Result<(Model<R>, EmbeddingReport)> {
        let (model, report, _) = self.embed(ctx, options, state, active, spec)?;
        Ok((model, report))
    }

    /// [`Self::embedded_model_with_spec`] with the orbitals it was built from, which the force
    /// differentiates.
    pub(super) fn embed(
        &self,
        ctx: &Context,
        options: &Options,
        state: &State<R>,
        active: &[usize],
        spec: &EmbeddingSpec,
    ) -> Result<(Model<R>, EmbeddingReport, Partition<R>)> {
        if self.kpoints.len() != 1 || state.channels != 1 {
            return Err(invalid(
                "the embedding of a NAO crystal is built at Gamma, spin-restricted (fold the mesh into a supercell)",
            ));
        }
        if let Some(&bad) = active.iter().find(|&&a| a >= self.numbers.len()) {
            return Err(invalid(format!(
                "active atom {bad} is not an atom of the cell"
            )));
        }
        let m = self.m();
        let filled: Vec<usize> = (0..m)
            .filter(|&i| state.occupations[0][i] > R::constant(0.5))
            .collect();
        let nocc = filled.len();
        if nocc == 0
            || state.occupations[0]
                .iter()
                .any(|&o| o > R::constant(1e-6) && (o - R::constant(2.)).mag() > R::constant(1e-6))
        {
            return Err(invalid(
                "the embedding of a NAO crystal needs a closed-shell solution (fixed filling)",
            ));
        }
        let x = self.orthogonalizer(0)?;
        let overlap = &self.overlap[0];
        let root = overlap * &x;
        // Re-diagonalize the whole-system Gamma density projector in the real symmetric orthonormal
        // frame so degenerate occupied orbitals remain strictly real and S-orthonormal.
        let occupied_raw =
            Matrix::<R>::from_fn(m, nocc, |i, j| state.coefficients[0][(i, filled[j])]);
        let gamma_raw = &occupied_raw * occupied_raw.adjoint();
        let ortho_projector = &root * &gamma_raw * root.adjoint();
        let (proj_vals, proj_vecs) = real_symmetric_eigen(&ortho_projector)?;
        let orthonormal = DMatrix::from_fn(m, nocc, |i, j| proj_vecs[(i, m - nocc + j)]);
        let _ = proj_vals;

        let frame = LocalizationFrame {
            atoms: self.function_atom.clone(),
            n_atoms: self.numbers.len(),
            lowdin: real_part(&x),
            overlap: real_part(overlap),
        };
        let region_rows: Vec<bool> = self
            .function_atom
            .iter()
            .map(|a| active.contains(a))
            .collect();
        let loc = localizer::<R>(
            &spec.options.localizer,
            spec.options.population,
            &region_rows,
        )?;
        let localized = loc.localize(&frame, &orthonormal)?;
        let weights: Vec<R> = (0..nocc)
            .map(|i| active.iter().map(|&a| localized.populations[(i, a)]).sum())
            .collect();

        let mut selection_records: Vec<Value> = Vec::new();
        let (in_a, in_b): (Vec<usize>, Vec<usize>) = if let Some(sigma) = &localized.singular_values
        {
            let sigma_f64: Vec<f64> = sigma.iter().map(|v| v.report()).collect();
            let (count_a, rule) = match &spec.options.selection {
                Selection::Auto => {
                    let c = spade_gap_cut(&sigma_f64, spec.options.threshold);
                    (
                        c,
                        if sigma_f64.len() <= 1 {
                            "threshold"
                        } else {
                            "gap"
                        },
                    )
                }
                Selection::Orbitals(list) => {
                    if list.len() != 1 {
                        return Err(invalid(format!(
                            "spade_orbitals needs 1 count for a closed-shell crystal, got {}",
                            list.len()
                        )));
                    }
                    if list[0] > nocc {
                        return Err(invalid(format!(
                            "spade_orbitals {} exceeds the {nocc} occupied orbitals",
                            list[0]
                        )));
                    }
                    (list[0], "orbitals")
                }
                Selection::Electrons(target) => {
                    if target % 2 != 0 {
                        return Err(invalid(format!(
                            "spade_electrons {target} must be even for a closed-shell crystal"
                        )));
                    }
                    let c = target / 2;
                    if c > nocc {
                        return Err(invalid(format!(
                            "spade_electrons {target} exceeds the {} occupied electrons",
                            2 * nocc
                        )));
                    }
                    (c, "electrons")
                }
            };
            let gap = if count_a == 0 {
                0.0
            } else {
                sigma_f64[count_a - 1] - sigma_f64.get(count_a).copied().unwrap_or(0.0)
            };
            selection_records.push(json!({
                "shell": "closed",
                "rule": rule,
                "singular_values": sigma_f64,
                "active_orbitals": count_a,
                "gap": gap,
            }));
            ((0..count_a).collect(), (count_a..nocc).collect())
        } else {
            let a: Vec<usize> = (0..nocc)
                .filter(|&i| weights[i] >= R::constant(spec.options.threshold))
                .collect();
            let b: Vec<usize> = (0..nocc).filter(|i| !a.contains(i)).collect();
            (a, b)
        };

        if in_a.is_empty() {
            return Err(invalid(
                "no occupied orbital sits on the active atoms: the active region holds no electrons",
            ));
        }

        let ao = |cols: &[usize]| -> Matrix<R> {
            let o = DMatrix::from_fn(m, cols.len(), |i, j| localized.orbitals[(i, cols[j])]);
            &x * complex(&o)
        };
        let (ca, cb) = (ao(&in_a), ao(&in_b));
        let both = Matrix::<R>::from_fn(m, nocc, |i, j| {
            if j < in_a.len() {
                ca[(i, j)]
            } else {
                cb[(i, j - in_a.len())]
            }
        });
        // An implicit solvent is the reaction field of the whole Kohn-Sham density, part of the
        // embedding potential: the densities of the active subsystem alone have none of their own.
        let gas = options.without_solvent();
        let (f_total, e_total) = self.fock_of(options, state, &both)?;
        let (f_a, e_a) = self.fock_of(&gas, state, &ca)?;
        let gamma_a = &ca * ca.adjoint();
        let gamma_b = &cb * cb.adjoint();
        let v_emb = super::hermitian(&(&f_total - &f_a));

        let overlap_residual = {
            let prod = &gamma_a * overlap * &gamma_b;
            prod.iter()
                .fold(0.0f64, |acc, z| acc.max(z.re.hyp(z.im).report()))
        };

        let mu_ref = state.eigenvalues[0][nocc - 1] + R::constant(0.5);
        let projector_kind = spec.options.projector;
        let projector = if in_b.is_empty() {
            Matrix::<R>::zeros(m, m)
        } else {
            super::hermitian(&build_projector(
                projector_kind,
                &f_total,
                &gamma_b,
                overlap,
                mu_ref,
            ))
        };
        let projector_hermiticity = hermiticity_error(&projector).report();
        let projector_trace_active =
            (R::constant(2.) * trace_product(&projector, &gamma_a)).report();

        // Embedded Kohn-Sham SCF of subsystem A in the fixed field (v_emb + P_B) with Pulay DIIS.
        let shift = &v_emb + &projector;
        let na = in_a.len();
        let core = &self.kinetic[0] + &self.nuclear[0];
        let (_, init_vecs) = eigen(super::hermitian(&(x.adjoint() * (&core + &shift) * &x)))?;
        let mut c_emb = &x * init_vecs.columns(0, na).into_owned();
        let tol = R::constant(options.tolerance).larger(raised_tolerance::<R>(0., 64));
        let max_iter = options.max_iterations.max(20);
        let mut history: Vec<(Matrix<R>, Matrix<R>)> = Vec::new();
        let mut prev_energy = R::constant(f64::MAX);
        let mut dft_in_dft_electronic = e_total;
        let mut embedded_scf_converged = false;
        let mut f_emb_final = super::hermitian(&(&f_total + &projector));
        for iter in 0..max_iter {
            let (f_cur, e_cur) = self.fock_of(&gas, state, &c_emb)?;
            let f_emb = super::hermitian(&(&f_cur + &shift));
            let gamma_cur = &c_emb * c_emb.adjoint();
            let frame_f = super::hermitian(&(x.adjoint() * &f_emb * &x));
            let ortho_d = x.adjoint() * overlap * &gamma_cur * overlap * &x;
            let err = &frame_f * &ortho_d - &ortho_d * &frame_f;
            let residual = err
                .iter()
                .fold(R::ZERO, |acc, z| acc.larger(z.re.hyp(z.im)));
            let delta = &gamma_cur - &gamma_a;
            dft_in_dft_electronic = e_cur + e_total - e_a
                + R::constant(2.) * trace_product(&v_emb, &delta)
                + R::constant(2.) * trace_product(&projector, &gamma_cur);
            f_emb_final = f_emb;
            if iter > 0 && residual < tol && (dft_in_dft_electronic - prev_energy).mag() < tol {
                embedded_scf_converged = true;
                break;
            }
            prev_energy = dft_in_dft_electronic;
            history.push((frame_f, err));
            if history.len() > 8 {
                history.remove(0);
            }
            let extrapolated = diis_gamma(&history);
            let (_, vecs) = eigen(super::hermitian(&extrapolated))?;
            c_emb = &x * vecs.columns(0, na).into_owned();
        }
        let dft_in_dft_energy = dft_in_dft_electronic.report() + self.es.nuclear_repulsion;

        // Project out the occupied environment subspace O_B explicitly so no active virtual
        // orbital can overlap with O_B (enforces strict Pauli exclusion for WF-in-DFT).
        let space = if in_b.is_empty() {
            x.clone()
        } else {
            complement_basis(&gamma_b, overlap)?
        };
        let space_orbitals = space.ncols();
        let reduced_fock = hermitian_part(&congruence(&f_emb_final, &space));
        let (space_energies, space_vecs) = real_symmetric_eigen(&reduced_fock)?;
        let mut orbitals = &space * complex(&space_vecs);
        real_phase(&mut orbitals);
        let unframed = self.frame_degenerate(&mut orbitals, &space_energies, na)?;

        let proj_in_space = congruence(&projector, &orbitals);
        let projector_residual = proj_in_space
            .iter()
            .fold(0.0f64, |acc, z| acc.max(z.re.hyp(z.im).report()));

        let one_body = &self.kinetic[0] + &self.nuclear[0] + &v_emb + &projector;
        let trace = R::constant(2.) * trace_product(&gamma_a, &v_emb);
        let extra = e_total - e_a - trace;
        let mut full_model = self.model_in(ctx, &orbitals, &one_body, 2 * na, extra)?;
        full_model.unframed_levels = unframed;

        let frozen = spec.active.frozen;
        let active_space_count = spec
            .active
            .active_orbitals
            .unwrap_or(space_orbitals - frozen);
        let model = if frozen > 0 || spec.active.active_orbitals.is_some() {
            let active_json = json!({
                "frozen": frozen,
                "orbitals": active_space_count,
            })
            .to_string();
            full_model.with_active_space(ctx, &active_json)?
        } else {
            full_model
        };

        let orbital_records: Vec<Value> = (0..nocc)
            .map(|i| {
                let mut dominant_atom = 0usize;
                let mut best_pop = R::constant(f64::NEG_INFINITY);
                for a in 0..self.numbers.len() {
                    if localized.populations[(i, a)] > best_pop {
                        best_pop = localized.populations[(i, a)];
                        dominant_atom = a;
                    }
                }
                json!({
                    "shell": "closed",
                    "index": i,
                    "active_weight": weights[i].report(),
                    "active": in_a.contains(&i),
                    "dominant_atom": dominant_atom,
                })
            })
            .collect();
        let ambiguous = weights
            .iter()
            .filter(|w| {
                let x = w.report();
                x > 0.25 && x < 0.75
            })
            .count();
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let madelung = vm * (2 * na) as f64 / 2.0;

        let diagnostics = json!({
            "functional": options.functional,
            "spin": "rks",
            "localizer": spec.options.localizer,
            "population": spec.options.population.name(),
            "threshold": spec.options.threshold,
            "projector": projector_kind.name(),
            "level_shift": projector_kind.level_shift(),
            "electrons_active": [na, na],
            "electrons_environment": [in_b.len(), in_b.len()],
            "sz_active": 0.0,
            "sz_environment": 0.0,
            "sz_total": 0.0,
            "overlap_residual": [overlap_residual],
            "ambiguous_orbitals": ambiguous,
            "localization_converged": localized.converged,
            "embedded_scf_converged": embedded_scf_converged,
            "selection": selection_records,
            "orbitals": orbital_records,
            "projector_trace_active": projector_trace_active,
            "projector_residual": projector_residual,
            "projector_hermiticity": projector_hermiticity,
            "carrier": "spin-free",
            "frozen_orbitals": frozen,
            "active_orbitals": model.m,
            "space_orbitals": space_orbitals,
            "active_electrons": model.particles,
            "dft_in_dft_energy": dft_in_dft_energy,
            "energy": {
                "nuclear": self.es.nuclear_repulsion,
                "madelung": madelung,
                "quadrupole": 0.0,
                "environment": extra.report(),
                "frozen_core": 0.0,
                "dft_whole_electronic": e_total.report(),
                "dft_active_electronic": e_a.report(),
            },
            // Legacy fields preserved for backwards compatibility
            "environment_orbitals": in_b.len(),
            "energy_total_hartree": e_total.report(),
            "energy_active_hartree": e_a.report(),
            "constant_hartree": extra.report(),
            "weights": weights.iter().map(|w| w.report()).collect::<Vec<_>>(),
        });

        Ok((
            model,
            EmbeddingReport {
                active_orbitals: na,
                environment_orbitals: in_b.len(),
                energy_total: e_total.report(),
                energy_active: e_a.report(),
                constant: extra.report(),
                weights: weights.iter().map(|w| w.report()).collect(),
                dft_in_dft_energy,
                embedded_scf_converged,
                projector_residual,
                diagnostics,
            },
            Partition {
                orbitals,
                active: ca,
                environment: cb,
                extra,
                converged: localized.converged,
            },
        ))
    }
}

/// The orbitals an embedded model is built from (atomic-orbital columns).
pub(super) struct Partition<R: MolecularReal> {
    /// The model orbitals: the complement of the environment, the active occupied ones first.
    pub orbitals: Matrix<R>,
    /// The localized occupied orbitals of the active atoms and of the environment.
    pub active: Matrix<R>,
    pub environment: Matrix<R>,
    /// What the embedding adds to the constant of the model.
    pub extra: R,
    /// Whether the localization converged.
    pub converged: bool,
}
