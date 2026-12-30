//! Projection-based embedding of a Gamma, time-reversal symmetric, closed-shell spinor
//! (spin-orbit) crystal state: the spinor form of [`super::embedding`]. The occupied spinors are
//! partitioned in Kramers pairs: localized by a quaternion Pipek-Mezey rotation (the unitary
//! rotations of the pairs that keep the time-reversal pairing) or by SPADE, the active and
//! environment pairs give `v_emb = F[D_total] - F[D_A]`, the Huzinaga or Manby-Miller projector,
//! an embedded spinor SCF in that field, and the second-quantized model over the spinors of the
//! complement of the environment, with the frame of [`Solid::spinor_model`].
use super::embedding::{diis_gamma, spade_gap_cut, EmbeddingReport};
use super::spinor::{blkdiag, SpinorState};
use super::spinor_model::{kramers_orthonormalize, Frame};
use super::{Matrix, Options, Solid};
use crate::embedding::{
    build_projector, complement_basis,
    localize::Population,
    operators::{congruence, hermitian_part, hermiticity_error, trace_product},
    EmbeddingSpec, Selection,
};
use crate::{invalid, real::MolecularReal, transform::Model};
use mandacaru_basis::Basis;
use mandacaru_math::{
    linalg::{eigen, real_eigen},
    raised_tolerance, Context, Result,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use serde_json::{json, Value};

/// The orbitals an embedded spinor model is built from and what the force differentiates.
pub(super) struct SpinorPartition<R: MolecularReal> {
    /// The model spinors (`2m x n`) in the order of their embedded levels, the `2 na` occupied
    /// active ones first, in the deterministic pair frame.
    pub levels_frame: Matrix<R>,
    /// The localized occupied spinors of the active atoms and of the environment (`2m` rows),
    /// Kramers partners in adjacent columns.
    pub active: Matrix<R>,
    pub environment: Matrix<R>,
    /// What the embedding adds to the constant of the model.
    pub extra: R,
    /// Whether the localization converged.
    pub converged: bool,
    /// The model slot of every level of `levels_frame` is `slot_of[level]`.
    pub slot_of: Vec<usize>,
}

/// The `2 x 2` unit quaternions `1, i sigma_x, i sigma_y, i sigma_z` (they commute with time
/// reversal: the rotations of a Kramers pair onto a Kramers pair).
pub(crate) fn quaternion_units<R: MolecularReal>() -> [[[Complex<R>; 2]; 2]; 4] {
    let o = Complex::new(R::ZERO, R::ZERO);
    let one = Complex::new(R::ONE, R::ZERO);
    let i = Complex::new(R::ZERO, R::ONE);
    [
        [[one, o], [o, one]],
        [[o, i], [i, o]],
        [[o, one], [-one, o]],
        [[i, o], [o, -i]],
    ]
}

/// The pair block `Q[pair i, pair j]` of a time-reversal even operator as quaternion components
/// `n_k = Re tr(U_k^+ Q_ij) / 2`.
pub(crate) fn quaternion_of<R: MolecularReal>(q: &Matrix<R>, i: usize, j: usize) -> [R; 4] {
    let units = quaternion_units::<R>();
    std::array::from_fn(|k| {
        let mut total = R::ZERO;
        for a in 0..2 {
            for b in 0..2 {
                total += (units[k][a][b].conj() * q[(2 * i + a, 2 * j + b)]).re;
            }
        }
        total * R::constant(0.5)
    })
}

/// The population of pair `i` (the mean of its two diagonal elements).
pub(crate) fn pair_population<R: MolecularReal>(q: &Matrix<R>, i: usize) -> R {
    (q[(2 * i, 2 * i)].re + q[(2 * i + 1, 2 * i + 1)].re) * R::constant(0.5)
}

/// Quaternion Pipek-Mezey of the Kramers pairs (columns `2i, 2i + 1`): Jacobi rotations of two
/// pairs maximizing `sum_A sum_i (Q^A_ii)^2`, each the top eigenvector of a `5 x 5` matrix (the
/// cosine of twice the angle and the quaternion times its sine). `operators` are the atomic
/// populations `Q^A` (rotated in place); returns the unitary rotation and whether it converged.
fn localize_pairs<R: MolecularReal>(
    operators: &mut [Matrix<R>],
    pairs: usize,
) -> Result<(Matrix<R>, bool)> {
    let n = 2 * pairs;
    let mut rotation = Matrix::<R>::identity(n, n);
    let units = quaternion_units::<R>();
    let tolerance = raised_tolerance::<R>(1e-10, 64);
    let mut converged = pairs <= 1;
    for _ in 0..200 {
        if converged {
            break;
        }
        let mut turned = false;
        for i in 0..pairs {
            for j in i + 1..pairs {
                let mut matrix = DMatrix::<R>::zeros(5, 5);
                for q in operators.iter() {
                    let n4 = quaternion_of(q, i, j);
                    let diff = (pair_population(q, i) - pair_population(q, j)) * R::constant(0.5);
                    let v = [diff, n4[0], n4[1], n4[2], n4[3]];
                    for a in 0..5 {
                        for b in 0..5 {
                            matrix[(a, b)] += v[a] * v[b];
                        }
                    }
                }
                // The functional at the present angle and the norm of its gradient there.
                let present = matrix[(0, 0)];
                let gradient = (1..5)
                    .fold(R::ZERO, |a, k| a + matrix[(0, k)] * matrix[(0, k)])
                    .root();
                let (values, vectors) = real_eigen(matrix)?;
                // A pair the populations do not couple keeps its orbitals.
                if values[4] <= R::ZERO {
                    continue;
                }
                // So does a stationary pair no angle improves: along a flat direction (two
                // orbitals of one atom) the top eigenvector is arbitrary. Both numbers are
                // invariant under a rotation of either pair, unlike the step angle.
                if gradient <= tolerance
                    && values[4] - present <= tolerance * values[4].larger(R::ONE)
                {
                    continue;
                }
                let mut x: Vec<R> = vectors.column(4).iter().copied().collect();
                if x[0] < R::ZERO {
                    x.iter_mut().for_each(|v| *v = -*v);
                }
                let sine2 = x[1..].iter().fold(R::ZERO, |a, v| a + *v * *v).root();
                let c = ((R::ONE + x[0]) * R::constant(0.5)).root();
                let s = sine2 / (R::constant(2.) * c);
                if s <= tolerance {
                    continue;
                }
                turned = true;
                // U = sum q_k U_k of the unit quaternion q.
                let mut u = [[Complex::new(R::ZERO, R::ZERO); 2]; 2];
                for k in 0..4 {
                    let weight = x[k + 1] / sine2;
                    for a in 0..2 {
                        for b in 0..2 {
                            u[a][b] += units[k][a][b] * weight;
                        }
                    }
                }
                // [[c I, -s U], [s U^+, c I]] on the columns of the two pairs.
                let mut step = Matrix::<R>::identity(n, n);
                for a in 0..2 {
                    step[(2 * i + a, 2 * i + a)] = Complex::new(c, R::ZERO);
                    step[(2 * j + a, 2 * j + a)] = Complex::new(c, R::ZERO);
                    for b in 0..2 {
                        step[(2 * i + a, 2 * j + b)] = -u[a][b] * s;
                        step[(2 * j + a, 2 * i + b)] = u[b][a].conj() * s;
                    }
                }
                for q in operators.iter_mut() {
                    *q = step.adjoint() * &*q * &step;
                }
                rotation = &rotation * &step;
            }
        }
        // A sweep that finds every pair stationary and without gain ends the localization.
        converged = !turned;
    }
    Ok((rotation, converged))
}

/// The partition of the occupied Kramers pairs.
pub(crate) struct PairPartition<R: MolecularReal> {
    /// The localized pairs (`2m x nocc`, orthonormal Loewdin functions).
    pub localized: Matrix<R>,
    /// Whether the localization converged.
    pub converged: bool,
    /// The pairs of the active subsystem and of the environment.
    pub in_a: Vec<usize>,
    pub in_b: Vec<usize>,
    pub selection: Vec<Value>,
    /// The population of each pair on each atom, and on the active atoms.
    pub populations: DMatrix<R>,
    pub weights: Vec<R>,
}

/// Localize the occupied spinors `orthonormal` (`2m x nocc` Loewdin functions, exact Kramers
/// pairs in adjacent columns) by quaternion Pipek-Mezey or SPADE and select the pairs of the
/// atoms `active`; `overlap` is the atomic overlap (`m x m`) and `inverse2` the spin-blocked
/// `S^(-1/2)`.
pub(crate) fn partition_pairs<R: MolecularReal>(
    orthonormal: &Matrix<R>,
    overlap: &Matrix<R>,
    inverse2: &Matrix<R>,
    (function_atom, region_rows, n_atoms): (&[usize], &[bool], usize),
    active: &[usize],
    spec: &EmbeddingSpec,
) -> Result<PairPartition<R>> {
    let (m, nocc) = (function_atom.len(), orthonormal.ncols());
    let (m2, pairs) = (2 * m, nocc / 2);
    // The population operators on the occupied pairs.
    let ao = inverse2 * orthonormal;
    let overlap2 = blkdiag(overlap);
    let population = |atom: usize| -> Matrix<R> {
        let on = |mu: usize| function_atom[mu % m] == atom;
        let (left, right) = match spec.options.population {
            Population::Lowdin => (orthonormal.clone(), orthonormal.clone()),
            Population::Mulliken => (ao.clone(), &overlap2 * &ao),
        };
        let projected = |x: &Matrix<R>| {
            Matrix::<R>::from_fn(m2, nocc, |mu, j| {
                if on(mu) {
                    x[(mu, j)]
                } else {
                    Complex::new(R::ZERO, R::ZERO)
                }
            })
        };
        let half = Complex::new(R::constant(0.5), R::ZERO);
        (left.adjoint() * projected(&right) + right.adjoint() * projected(&left)) * half
    };

    let (localized, converged, singular) = match spec.options.localizer.as_str() {
        "spade" => {
            let projected = Matrix::<R>::from_fn(m2, nocc, |mu, j| {
                if region_rows[mu] {
                    orthonormal[(mu, j)]
                } else {
                    Complex::new(R::ZERO, R::ZERO)
                }
            });
            let gram = projected.adjoint() * &projected;
            let (values, vectors) = eigen(super::hermitian(&gram))?;
            let turn = Matrix::<R>::from_fn(nocc, nocc, |i, j| vectors[(i, nocc - 1 - j)]);
            let mut rotated = orthonormal * turn;
            kramers_orthonormalize(&mut rotated, 0..nocc)?;
            let sigma: Vec<R> = (0..pairs)
                .map(|p| {
                    let square =
                        (values[nocc - 1 - 2 * p] + values[nocc - 2 - 2 * p]) * R::constant(0.5);
                    square.larger(R::ZERO).root()
                })
                .collect();
            (rotated, true, Some(sigma))
        }
        "pipek-mezey" => {
            let mut operators: Vec<Matrix<R>> = (0..n_atoms).map(population).collect();
            let (rotation, converged) = localize_pairs(&mut operators, pairs)?;
            (orthonormal * rotation, converged, None)
        }
        other => {
            return Err(invalid(format!(
                "the embedding localizer {other:?} is not built for a spin-orbit NAO state"
            )))
        }
    };
    // Populations of each localized pair on each atom.
    let ao_localized = inverse2 * &localized;
    let s_ao = &overlap2 * &ao_localized;
    let populations = DMatrix::from_fn(pairs, n_atoms, |p, atom| {
        let mut total = R::ZERO;
        for mu in (0..m2).filter(|&mu| function_atom[mu % m] == atom) {
            for j in [2 * p, 2 * p + 1] {
                total += match spec.options.population {
                    Population::Lowdin => localized[(mu, j)].norm_sqr(),
                    Population::Mulliken => (ao_localized[(mu, j)].conj() * s_ao[(mu, j)]).re,
                };
            }
        }
        total * R::constant(0.5)
    });
    let weights: Vec<R> = (0..pairs)
        .map(|p| active.iter().map(|&a| populations[(p, a)]).sum())
        .collect();

    let mut selection_records: Vec<Value> = Vec::new();
    let (in_a, in_b): (Vec<usize>, Vec<usize>) = if let Some(sigma) = &singular {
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
                        "spade_orbitals needs 1 count for a closed-shell state, got {}",
                        list.len()
                    )));
                }
                if list[0] > pairs {
                    return Err(invalid(format!(
                        "spade_orbitals {} exceeds the {pairs} occupied Kramers pairs",
                        list[0]
                    )));
                }
                (list[0], "orbitals")
            }
            Selection::Electrons(target) => {
                if target % 2 != 0 {
                    return Err(invalid(format!(
                        "spade_electrons {target} must be even for a closed-shell state"
                    )));
                }
                let c = target / 2;
                if c > pairs {
                    return Err(invalid(format!(
                        "spade_electrons {target} exceeds the {nocc} occupied electrons"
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
        ((0..count_a).collect(), (count_a..pairs).collect())
    } else {
        let a: Vec<usize> = (0..pairs)
            .filter(|&i| weights[i] >= R::constant(spec.options.threshold))
            .collect();
        let b: Vec<usize> = (0..pairs).filter(|i| !a.contains(i)).collect();
        (a, b)
    };
    Ok(PairPartition {
        localized,
        converged,
        in_a,
        in_b,
        selection: selection_records,
        populations,
        weights,
    })
}

impl<R: MolecularReal> Solid<R> {
    /// `columns` (S-orthonormal spinors, `2m x k`) completed to `2m` by the spinors S-orthogonal
    /// to them, the form a Fock build takes its filled block in.
    pub(super) fn completed_spinors(&self, columns: &Matrix<R>) -> Result<Matrix<R>> {
        let (m2, k) = (2 * self.m(), columns.ncols());
        let mut out = Matrix::<R>::zeros(m2, m2);
        out.columns_mut(0, k).copy_from(columns);
        if k < m2 {
            let x = blkdiag(&self.orthogonalizer(0)?);
            let s = blkdiag(self.overlap_k(0));
            let frame = x.adjoint() * s * columns;
            // Ascending eigenvalues: the `m2 - k` zero ones are the complement of the orbitals.
            let (_, vectors) = eigen(super::hermitian(&(&frame * frame.adjoint())))?;
            let rest = &x * vectors.columns(0, m2 - k);
            out.columns_mut(k, m2 - k).copy_from(&rest);
        }
        Ok(out)
    }

    /// The Fock matrix, the electronic energy and the point fields of the state filling the
    /// spinors `columns` (one electron each, S-orthonormal Kramers pairs).
    pub(super) fn fock_of_spinors(
        &self,
        basis: &Basis,
        options: &Options,
        columns: &Matrix<R>,
    ) -> Result<(Matrix<R>, R, SpinorState<R>)> {
        let padded = self.completed_spinors(columns)?;
        self.spinor_fock_of(basis, options, &padded, columns.ncols())
    }

    /// The model, the report and the partition of the embedded spinor crystal at Gamma, with the
    /// atoms `active` (indices of this cell) as subsystem A.
    pub(super) fn embed_spinor(
        &self,
        ctx: &Context,
        basis: &Basis,
        options: &Options,
        state: &SpinorState<R>,
        active: &[usize],
        spec: &EmbeddingSpec,
    ) -> Result<(Frame<R>, Matrix<R>, EmbeddingReport, SpinorPartition<R>)> {
        if self.kpoints.len() != 1 || state.magnetic {
            return Err(invalid(
                "the embedding of a spin-orbit NAO crystal is built at Gamma on a time-reversal symmetric state (fold the mesh into a supercell; no start moment)",
            ));
        }
        if let Some(&bad) = active.iter().find(|&&a| a >= self.numbers.len()) {
            return Err(invalid(format!(
                "active atom {bad} is not an atom of the cell"
            )));
        }
        let m = self.m();
        let m2 = 2 * m;
        let filled: Vec<usize> = (0..state.coefficients[0].ncols())
            .filter(|&i| state.occupations[0][i] > R::constant(0.5))
            .collect();
        let nocc = filled.len();
        if nocc == 0
            || nocc % 2 != 0
            || state.occupations[0]
                .iter()
                .any(|&o| o > R::constant(1e-6) && (o - R::ONE).mag() > R::constant(1e-6))
        {
            return Err(invalid(
                "the embedding of a spin-orbit NAO crystal needs a closed-shell solution with an even electron count (no smearing)",
            ));
        }
        let pairs = nocc / 2;
        // The symmetric roots of the (real) Gamma overlap: the localization and the pair frame
        // live in the Loewdin functions, where time reversal is `(up, down) -> (-down*, up*)`.
        let overlap_real = self.overlap_k(0).map(|z| z.re);
        let (values, vectors) =
            real_eigen((&overlap_real + overlap_real.transpose()) * R::constant(0.5))?;
        let power = |sign: f64| -> DMatrix<R> {
            let scaled = DMatrix::from_fn(m, m, |i, j| {
                let root = values[j].larger(R::ZERO).root();
                let factor = if sign > 0. {
                    root
                } else if root > R::ZERO {
                    R::ONE / root
                } else {
                    R::ZERO
                };
                vectors[(i, j)] * factor
            });
            scaled * vectors.transpose()
        };
        let (root, inverse) = (power(1.), power(-1.));
        let complex = |a: &DMatrix<R>| a.map(|v| Complex::new(v, R::ZERO));
        let (root2, inverse2) = (blkdiag(&complex(&root)), blkdiag(&complex(&inverse)));

        let occupied = Matrix::<R>::from_fn(m2, nocc, |i, j| state.coefficients[0][(i, filled[j])]);
        let mut orthonormal = &root2 * &occupied;
        kramers_orthonormalize(&mut orthonormal, 0..nocc)?;

        let region_rows: Vec<bool> = (0..m2)
            .map(|mu| active.contains(&self.function_atom[mu % m]))
            .collect();
        let n_atoms = self.numbers.len();
        let PairPartition {
            localized,
            converged,
            in_a,
            in_b,
            selection: selection_records,
            populations,
            weights,
        } = partition_pairs(
            &orthonormal,
            self.overlap_k(0),
            &inverse2,
            (&self.function_atom, &region_rows, n_atoms),
            active,
            spec,
        )?;
        if in_a.is_empty() {
            return Err(invalid(
                "no occupied orbital sits on the active atoms: the active region holds no electrons",
            ));
        }
        let columns = |list: &[usize]| -> Matrix<R> {
            let o = Matrix::<R>::from_fn(m2, 2 * list.len(), |i, j| {
                localized[(i, 2 * list[j / 2] + j % 2)]
            });
            &inverse2 * o
        };
        let (ca, cb) = (columns(&in_a), columns(&in_b));
        let na = in_a.len();
        let both = Matrix::<R>::from_fn(m2, nocc, |i, j| {
            if j < 2 * na {
                ca[(i, j)]
            } else {
                cb[(i, j - 2 * na)]
            }
        });
        let overlap2 = blkdiag(self.overlap_k(0));
        // An implicit solvent is the reaction field of the whole Kohn-Sham density, part of the
        // embedding potential: the densities of the active subsystem alone have none of their own.
        let gas = options.without_solvent();
        let (f_total, e_total, _) = self.fock_of_spinors(basis, options, &both)?;
        let (f_a, e_a, _) = self.fock_of_spinors(basis, &gas, &ca)?;
        let gamma_a = &ca * ca.adjoint();
        let gamma_b = &cb * cb.adjoint();
        let v_emb = super::hermitian(&(&f_total - &f_a));
        let overlap_residual = {
            let prod = &gamma_a * &overlap2 * &gamma_b;
            prod.iter()
                .fold(0.0f64, |acc, z| acc.max(z.re.hyp(z.im).report()))
        };

        let mu_ref = state.eigenvalues[0][nocc - 1] + R::constant(0.5);
        let projector_kind = spec.options.projector;
        let projector = if in_b.is_empty() {
            Matrix::<R>::zeros(m2, m2)
        } else {
            super::hermitian(&build_projector(
                projector_kind,
                &f_total,
                &gamma_b,
                &overlap2,
                mu_ref,
            ))
        };
        let projector_hermiticity = hermiticity_error(&projector).report();
        let projector_trace_active = trace_product(&projector, &gamma_a).report();

        // Embedded Kohn-Sham SCF of subsystem A in the fixed field (v_emb + P_B) with Pulay DIIS.
        let shift = &v_emb + &projector;
        let electrons_active = 2 * na;
        let x = blkdiag(&self.orthogonalizer(0)?);
        let core = self.spinor_one_body(basis);
        let (_, init) = eigen(super::hermitian(&(x.adjoint() * (&core + &shift) * &x)))?;
        let mut c_emb = &x * init.columns(0, electrons_active).into_owned();
        let tol = R::constant(options.tolerance).larger(raised_tolerance::<R>(0., 64));
        let max_iter = options.max_iterations.max(20);
        let mut history: Vec<(Matrix<R>, Matrix<R>)> = Vec::new();
        let mut prev_energy = R::constant(f64::MAX);
        let mut dft_in_dft_electronic = e_total;
        let mut embedded_scf_converged = false;
        let mut f_emb_final = super::hermitian(&(&f_total + &projector));
        for iter in 0..max_iter {
            ctx.check_cancelled()?;
            let (f_cur, e_cur, _) = self.fock_of_spinors(basis, &gas, &c_emb)?;
            let f_emb = super::hermitian(&(&f_cur + &shift));
            let gamma_cur = &c_emb * c_emb.adjoint();
            let frame_f = super::hermitian(&(x.adjoint() * &f_emb * &x));
            let ortho_d = x.adjoint() * &overlap2 * &gamma_cur * &overlap2 * &x;
            let err = &frame_f * &ortho_d - &ortho_d * &frame_f;
            let residual = err
                .iter()
                .fold(R::ZERO, |acc, z| acc.larger(z.re.hyp(z.im)));
            let delta = &gamma_cur - &gamma_a;
            dft_in_dft_electronic = e_cur + e_total - e_a
                + trace_product(&v_emb, &delta)
                + trace_product(&projector, &gamma_cur);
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
            c_emb = &x * vecs.columns(0, electrons_active).into_owned();
        }
        let dft_in_dft_energy = dft_in_dft_electronic.report() + self.es.nuclear_repulsion;

        // Project out the occupied environment explicitly, so no model spinor overlaps it.
        let space = if in_b.is_empty() {
            x.clone()
        } else {
            complement_basis(&gamma_b, &overlap2)?
        };
        let space_orbitals = space.ncols() / 2;
        let reduced_fock = hermitian_part(&congruence(&f_emb_final, &space));
        let (space_energies, space_vectors) = eigen(super::hermitian(&reduced_fock))?;
        let space_energies: Vec<R> = space_energies.to_vec();
        let n_model = space_energies.len();
        if n_model % 2 != 0 || n_model < electrons_active {
            return Err(invalid(
                "the embedded spinor space has no Kramers-paired frame",
            ));
        }
        let framed = self.paired_frame(
            &space * space_vectors,
            &space_energies,
            electrons_active,
            (&root2, &inverse2),
        )?;
        let half = n_model / 2;
        let source = |j: usize| {
            if j < half {
                2 * j
            } else {
                2 * (j - half) + 1
            }
        };
        let mut slot_of = vec![0; n_model];
        for j in 0..n_model {
            slot_of[source(j)] = j;
        }
        let (vm, _) = super::super::exchange::madelung(&self.grid.cell, &self.es.gvectors);
        let frame = Frame {
            coefficients: Matrix::from_fn(m2, n_model, |i, j| framed[(i, source(j))]),
            energies: (0..n_model)
                .map(|j| {
                    let level = space_energies[source(j)];
                    if source(j) < electrons_active {
                        level - R::constant(vm)
                    } else {
                        level
                    }
                })
                .collect(),
            occupied: (0..n_model).map(|j| source(j) < electrons_active).collect(),
            root: root.clone(),
            inverse: inverse.clone(),
        };
        let projector_residual = congruence(&projector, &framed)
            .iter()
            .fold(0.0f64, |acc, z| acc.max(z.re.hyp(z.im).report()));
        let one_body = &core + &v_emb + &projector;
        let extra = e_total - e_a - trace_product(&gamma_a, &v_emb);

        let orbital_records: Vec<Value> = (0..pairs)
            .map(|i| {
                let mut dominant_atom = 0usize;
                let mut best = R::constant(f64::NEG_INFINITY);
                for a in 0..n_atoms {
                    if populations[(i, a)] > best {
                        best = populations[(i, a)];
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
        let diagnostics = json!({
            "functional": options.functional,
            "spin": "spinor",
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
            "localization_converged": converged,
            "embedded_scf_converged": embedded_scf_converged,
            "selection": selection_records,
            "orbitals": orbital_records,
            "projector_trace_active": projector_trace_active,
            "projector_residual": projector_residual,
            "projector_hermiticity": projector_hermiticity,
            "carrier": "spinor",
            "frozen_orbitals": spec.active.frozen,
            "active_orbitals": spec.active.active_orbitals.unwrap_or(space_orbitals - spec.active.frozen),
            "space_orbitals": space_orbitals,
            "active_electrons": [na, na],
            "dft_in_dft_energy": dft_in_dft_energy,
            "energy": {
                "nuclear": self.es.nuclear_repulsion,
                "madelung": vm * electrons_active as f64 / 2.0,
                "quadrupole": 0.0,
                "environment": extra.report(),
                "frozen_core": 0.0,
                "dft_whole_electronic": e_total.report(),
                "dft_active_electronic": e_a.report(),
            },
            "environment_orbitals": in_b.len(),
            "energy_total_hartree": e_total.report(),
            "energy_active_hartree": e_a.report(),
            "constant_hartree": extra.report(),
            "weights": weights.iter().map(|w| w.report()).collect::<Vec<_>>(),
        });
        let report = EmbeddingReport {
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
        };
        let partition = SpinorPartition {
            levels_frame: framed,
            active: ca,
            environment: cb,
            extra,
            converged,
            slot_of,
        };
        Ok((frame, one_body, report, partition))
    }

    /// [`Self::embed_spinor`] with the model (and its double factorization and active space)
    /// built.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn embedded_spinor_model(
        &self,
        ctx: &Context,
        basis: &Basis,
        options: &Options,
        state: &SpinorState<R>,
        active: &[usize],
        spec: &EmbeddingSpec,
        factorization: Option<(Option<&str>, f64)>,
    ) -> Result<(Model<R>, EmbeddingReport)> {
        let (frame, one_body, report, partition) =
            self.embed_spinor(ctx, basis, options, state, active, spec)?;
        let selection =
            (spec.active.frozen > 0 || spec.active.active_orbitals.is_some()).then(|| {
                let space = frame.coefficients.ncols() / 2;
                json!({
                    "frozen": spec.active.frozen,
                    "orbitals": spec.active.active_orbitals.unwrap_or(space - spec.active.frozen),
                })
                .to_string()
            });
        let model = match factorization {
            Some((requested, truncation)) => self.spinor_factorized_of(
                ctx,
                &frame,
                (&one_body, partition.extra),
                (selection.as_deref(), requested),
                truncation,
            )?,
            None => {
                let full = self.spinor_model_from(ctx, &frame, &one_body, partition.extra)?;
                match &selection {
                    Some(spec) => full.with_active_space(ctx, spec)?,
                    None => full,
                }
            }
        };
        Ok((model, report))
    }
}
