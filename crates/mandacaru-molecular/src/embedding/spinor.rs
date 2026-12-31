//! Projection-based embedding of a time-reversal symmetric, closed-shell spinor (spin-orbit)
//! state of a molecule (`NAO`), and the analytic force of a variational state of the embedded
//! model: the molecular form of the crystal's spinor embedding.
//!
//! The occupied spinors are partitioned in Kramers pairs (quaternion Pipek-Mezey or SPADE),
//! subsystem A is embedded in `v_emb = F[D] - F[D_A]` with the projector on the environment, and
//! the model is written over the spinors of the complement of the environment. Every density of
//! the problem is time-reversal even, so the functional, the rVV10 term and the Coulomb terms act
//! on the charge density alone (the collinear kernel and derivative on its two halves), the exact
//! exchange and the spin-orbit operator on the whole spinor density.
use super::{
    build_projector, complement_basis, conjugate_gradient, operators, EmbeddingSpec,
    LocalizationFrame,
};
use crate::atom_centered::periodic::solid::{
    diis_gamma, kramers_orthonormalize, pair_population, partition_pairs, quaternion_of,
    quaternion_units, PairPartition,
};
use crate::excitations::gradient::KsResponse;
use crate::kramers_frame::fix_pair;
use crate::transform::Model;
use crate::variational_gradient::{
    embed_active_state, pair_density_forms, pair_frame_source, FixedDensities, VariationalDensities,
};
use crate::{invalid, real::MolecularReal, scf::ScfOptions, MeanField, MolecularIntegrals};
use mandacaru_math::{linalg::eigen, raised_tolerance, Error, Result};
use nalgebra::{DMatrix, DVector};
use num_complex::Complex;
use serde_json::{json, Value};

type Matrix<R> = DMatrix<Complex<R>>;

/// What a force needs of the spinor embedding an embedded model was built from (orthonormal
/// frame, spin-blocked rows).
#[derive(Clone, Debug)]
pub struct SpinorRecord<R: MolecularReal> {
    /// The model spinors (`2m x n`) in the order of their embedded levels, the occupied ones of
    /// A first.
    pub levels: Matrix<R>,
    /// The localized occupied spinors of A and of the environment, Kramers partners adjacent.
    pub active: Matrix<R>,
    pub environment: Matrix<R>,
    /// The model slot of level `l` is `slot_of[l]`.
    pub slot_of: Vec<usize>,
    /// Whether the localization converged.
    pub converged: bool,
}

impl<R: MolecularReal> SpinorRecord<R> {
    pub(crate) fn converted<S: MolecularReal>(&self) -> SpinorRecord<S> {
        let to = |x: &Matrix<R>| {
            x.map(|z| Complex::new(S::constant(z.re.widen()), S::constant(z.im.widen())))
        };
        SpinorRecord {
            levels: to(&self.levels),
            active: to(&self.active),
            environment: to(&self.environment),
            slot_of: self.slot_of.clone(),
            converged: self.converged,
        }
    }
}

fn zero<R: MolecularReal>() -> Complex<R> {
    Complex::new(R::ZERO, R::ZERO)
}

fn complex<R: MolecularReal>(x: &DMatrix<R>) -> Matrix<R> {
    x.map(|v| Complex::new(v, R::ZERO))
}

fn blkdiag<R: MolecularReal>(a: &Matrix<R>) -> Matrix<R> {
    let m = a.nrows();
    let mut out = Matrix::<R>::zeros(2 * m, 2 * m);
    out.view_mut((0, 0), (m, m)).copy_from(a);
    out.view_mut((m, m), (m, m)).copy_from(a);
    out
}

fn herm<R: MolecularReal>(x: &Matrix<R>) -> Matrix<R> {
    (x + x.adjoint()).map(|z| z * Complex::new(R::constant(0.5), R::ZERO))
}

fn largest<R: MolecularReal>(x: &Matrix<R>) -> R {
    x.iter().fold(R::ZERO, |m, z| m.larger(z.re.hyp(z.im)))
}

/// The charge density `Re (x_uu + x_dd)`, symmetrized, of a spinor density matrix.
fn charge<R: MolecularReal>(x: &Matrix<R>) -> DMatrix<R> {
    let m = x.nrows() / 2;
    let block = DMatrix::from_fn(m, m, |p, q| x[(p, q)].re + x[(m + p, m + q)].re);
    (&block + block.transpose()) * R::constant(0.5)
}

/// The largest violation of time-reversal evenness: `x_uu = conj(x_dd)`, `x_ud = -conj(x_du)`.
fn odd_part<R: MolecularReal>(x: &Matrix<R>) -> R {
    let m = x.nrows() / 2;
    let mut worst = R::ZERO;
    for p in 0..m {
        for q in 0..m {
            let d = x[(p, q)] - x[(m + p, m + q)].conj();
            let o = x[(p, m + q)] + x[(m + p, q)].conj();
            worst = worst.larger(d.re.hyp(d.im)).larger(o.re.hyp(o.im));
        }
    }
    worst
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!(
        "{what} is not built for the embedding of a spin-orbit molecule"
    ))
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The core Hamiltonian of the spinor Kohn-Sham problem, spin-orbit term included.
    fn spinor_embedding_core(&self) -> Result<Matrix<R>> {
        let mut core = blkdiag(&self.kohn_sham_core());
        if let Some(term) = crate::atom_centered::spinor::spin_orbit_term(self)? {
            core += term;
        }
        Ok(core)
    }

    /// The model, the diagnostics, the DFT-in-DFT energy and the force record of the embedding of
    /// the spinor Kohn-Sham `state`.
    pub(super) fn embed_spinor_molecule(
        &self,
        state: &MeanField<R>,
        spec: &EmbeddingSpec,
        scf: &ScfOptions,
    ) -> Result<(Model<R>, Value, R, SpinorRecord<R>)> {
        let ctx = &self.context;
        if std::mem::size_of::<R>() == 4 {
            return Err(invalid(
                "the embedding of a spin-orbit molecule is not implemented at precision='float32'",
            ));
        }
        if self.atomic.is_none() || self.paw_supercell.is_some() {
            return Err(unsupported(
                "a basis other than the all-electron NAO basis of a molecule",
            ));
        }
        if self.solvent.is_some() {
            return Err(unsupported("an implicit solvent"));
        }
        if spec.options.localizer != "pipek-mezey" && spec.options.localizer != "spade" {
            return Err(unsupported(&format!(
                "the localization {:?}",
                spec.options.localizer
            )));
        }
        if spec.reference != super::ReferenceKind::Auto
            && spec.reference != super::ReferenceKind::Rks
        {
            return Err(invalid(
                "a spin-orbit embedding has the closed-shell spinor reference: reference 'auto' or 'rks'",
            ));
        }
        if spec.active.buffer.is_some() {
            return Err(unsupported("a buffer"));
        }
        let m = self.m();
        let m2 = 2 * m;
        let nocc = state.particles[0] + state.particles[1];
        let density = state
            .densities
            .first()
            .ok_or_else(|| invalid("a spinor state holds one density"))?;
        if !state.converged || nocc == 0 || nocc % 2 != 0 || density.shape() != (m2, m2) {
            return Err(invalid(
                "the embedding of a spin-orbit molecule needs a converged closed-shell spinor state",
            ));
        }
        let (levels, vectors) = eigen(herm(density))?;
        let half = R::constant(0.5);
        if levels.iter().filter(|&&f| f > half).count() != nocc
            || levels
                .iter()
                .any(|&f| f > R::constant(1e-6) && (f - R::ONE).mag() > R::constant(1e-6))
            || odd_part(density) > R::constant(1e-6)
        {
            return Err(invalid(
                "the embedding of a spin-orbit molecule needs a time-reversal symmetric state with \
                 integer occupations (no magnetic moment, no smearing)",
            ));
        }
        let mut orthonormal = Matrix::<R>::from_fn(m2, nocc, |i, j| vectors[(i, m2 - nocc + j)]);
        kramers_orthonormalize(&mut orthonormal, 0..nocc)?;

        let frame = LocalizationFrame::from_integrals(self);
        let rows = spec.options.region.rows(&frame)?;
        let n_atoms = frame.n_atoms;
        let active: Vec<usize> = (0..n_atoms)
            .filter(|&a| (0..m).any(|mu| frame.atoms[mu] == a && rows[mu]))
            .collect();
        if (0..m).any(|mu| rows[mu] != active.contains(&frame.atoms[mu])) {
            return Err(unsupported("a region that splits an atom"));
        }
        let region_rows: Vec<bool> = (0..m2).map(|mu| rows[mu % m]).collect();
        let overlap = DMatrix::from_row_slice(m, m, self.overlap.as_slice());
        let lowdin = &self.lowdin;
        let inverse2 = blkdiag(&complex(lowdin));
        let PairPartition {
            localized,
            converged,
            in_a,
            in_b,
            selection,
            populations,
            weights,
        } = partition_pairs(
            &orthonormal,
            &complex(&overlap),
            &inverse2,
            (&frame.atoms, &region_rows, n_atoms),
            &active,
            spec,
        )?;
        if in_a.is_empty() {
            return Err(invalid(
                "no occupied orbital sits on the active atoms: the active region holds no electrons",
            ));
        }
        let columns = |list: &[usize]| -> Matrix<R> {
            Matrix::<R>::from_fn(m2, 2 * list.len(), |i, j| {
                localized[(i, 2 * list[j / 2] + j % 2)]
            })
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
        let gamma_a = &ca * ca.adjoint();
        let gamma_b = &cb * cb.adjoint();
        let functional = spec.xc.as_str();
        let fock = |d: &Matrix<R>| self.spinor_kohn_sham_fock(functional, d);
        let (f_total, e_total) = fock(&(&both * both.adjoint()))?;
        let (f_a, e_a) = fock(&gamma_a)?;
        let v_emb = herm(&(&f_total - &f_a));
        let identity = Matrix::<R>::identity(m2, m2);
        let overlap_residual = largest(&(&gamma_a * &gamma_b)).report();
        // Occupied levels of the whole system, and the projector's reference above them.
        let occupied_levels = eigen(herm(&(both.adjoint() * &f_total * &both)))?.0;
        let mu_ref = occupied_levels
            .iter()
            .fold(R::constant(f64::NEG_INFINITY), |m, &v| m.larger(v))
            + R::constant(0.5);
        let projector_kind = spec.options.projector;
        let projector = if in_b.is_empty() {
            Matrix::<R>::zeros(m2, m2)
        } else {
            herm(&build_projector(
                projector_kind,
                &f_total,
                &gamma_b,
                &identity,
                mu_ref,
            ))
        };
        let projector_hermiticity = operators::hermiticity_error(&projector).report();
        let projector_trace_active = operators::trace_product(&projector, &gamma_a).report();

        // Embedded Kohn-Sham SCF of subsystem A in the fixed field (v_emb + P_B) with Pulay DIIS.
        let shift = &v_emb + &projector;
        let electrons = 2 * na;
        let core = self.spinor_embedding_core()?;
        let (_, initial) = eigen(herm(&(&core + &shift)))?;
        let mut c_emb = initial.columns(0, electrons).into_owned();
        let tolerance = R::constant(scf.tolerance).larger(raised_tolerance::<R>(0., 64));
        let mut history: Vec<(Matrix<R>, Matrix<R>)> = Vec::new();
        let mut previous = R::constant(f64::MAX);
        let mut electronic = e_total;
        let mut scf_converged = false;
        let mut f_embedded = herm(&(&f_total + &projector));
        for iteration in 0..scf.max_iterations.max(20) {
            ctx.check_cancelled()?;
            let gamma = &c_emb * c_emb.adjoint();
            let (f, e) = fock(&gamma)?;
            let f_emb = herm(&(&f + &shift));
            let error = &f_emb * &gamma - &gamma * &f_emb;
            let residual = largest(&error);
            electronic = e + e_total - e_a
                + operators::trace_product(&v_emb, &(&gamma - &gamma_a))
                + operators::trace_product(&projector, &gamma);
            f_embedded = f_emb.clone();
            if iteration > 0 && residual < tolerance && (electronic - previous).mag() < tolerance {
                scf_converged = true;
                break;
            }
            previous = electronic;
            history.push((f_emb, error));
            if history.len() > 8 {
                history.remove(0);
            }
            let (_, orbitals) = eigen(herm(&diis_gamma(&history)))?;
            c_emb = orbitals.columns(0, electrons).into_owned();
        }
        if !scf_converged {
            return Err(invalid(
                "the embedded Kohn-Sham problem of the active subsystem did not converge",
            ));
        }
        let nuclear = self.nuclear_for(nocc);
        let dft_in_dft_energy = electronic + nuclear;

        // The model spinors: the complement of the environment, in the embedded levels.
        let space = if in_b.is_empty() {
            identity.clone()
        } else {
            complement_basis(&gamma_b, &identity)?
        };
        let (space_levels, space_vectors) = eigen(herm(&(space.adjoint() * &f_embedded * &space)))?;
        let n_model = space_levels.len();
        if n_model % 2 != 0 || n_model < electrons {
            return Err(invalid(
                "the embedded spinor space has no Kramers-paired frame",
            ));
        }
        let mut model_spinors = &space * space_vectors;
        let space_levels: Vec<R> = space_levels.to_vec();
        for pair in crate::frame::clusters(
            &space_levels,
            &[(0..electrons).collect(), (electrons..n_model).collect()],
        )? {
            if let [first, second] = pair[..] {
                fix_pair(&mut model_spinors, [first, second]);
            }
        }
        kramers_orthonormalize(&mut model_spinors, 0..electrons)?;
        kramers_orthonormalize(&mut model_spinors, electrons..n_model)?;
        // The model slot `j` holds the level `2j` (j < M) or `2 (j - M) + 1`.
        let half_n = n_model / 2;
        let source = |j: usize| {
            if j < half_n {
                2 * j
            } else {
                2 * (j - half_n) + 1
            }
        };
        let mut slot_of = vec![0; n_model];
        for j in 0..n_model {
            slot_of[source(j)] = j;
        }
        let orbitals = Matrix::<R>::from_fn(m2, n_model, |i, j| model_spinors[(i, source(j))]);

        let one_body = &core + &v_emb + &projector;
        let transformed = orbitals.adjoint() * &one_body * &orbitals;
        let mut one = ctx.allocate::<Complex<R>>(mandacaru_math::product(&[n_model, n_model])?)?;
        for i in 0..n_model {
            for j in 0..n_model {
                one.as_mut_slice()[i * n_model + j] = transformed[(i, j)];
            }
        }
        let eri = R::whole_eri(self)?;
        let mut two = ctx.allocate::<Complex<R>>(mandacaru_math::product(&[
            n_model, n_model, n_model, n_model,
        ])?)?;
        for alpha in 0..2 {
            for beta in 0..2 {
                let ca_ = orbitals.rows(alpha * m, m).into_owned();
                let cb_ = orbitals.rows(beta * m, m).into_owned();
                let block = crate::transform::four(ctx, &eri, [&ca_, &cb_, &ca_, &cb_])?;
                for (a, b) in two.as_mut_slice().iter_mut().zip(block.as_slice()) {
                    *a += b;
                }
            }
        }
        let two = crate::two_body::TwoBody::from_dense(n_model, two)?;
        let extra = e_total - e_a - operators::trace_product(&gamma_a, &v_emb);
        let full = Model::with_two(ctx, half_n, [na, na], one, two, nuclear + extra, true)?;
        let model = if spec.active.frozen > 0 || spec.active.active_orbitals.is_some() {
            let selection = json!({
                "frozen": spec.active.frozen,
                "orbitals": spec.active.active_orbitals.unwrap_or(half_n - spec.active.frozen),
            })
            .to_string();
            full.with_active_space(ctx, &selection)?
        } else {
            full
        };

        let orbital_records: Vec<Value> = (0..nocc / 2)
            .map(|i| {
                let mut dominant = 0;
                for a in 1..n_atoms {
                    if populations[(i, a)] > populations[(i, dominant)] {
                        dominant = a;
                    }
                }
                json!({
                    "shell": "closed",
                    "index": i,
                    "active_weight": weights[i].report(),
                    "active": in_a.contains(&i),
                    "dominant_atom": dominant,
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
        let projected = operators::congruence(&projector, &orbitals);
        let diagnostics = json!({
            "functional": spec.xc,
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
            "embedded_scf_converged": scf_converged,
            "selection": selection,
            "orbitals": orbital_records,
            "projector_trace_active": projector_trace_active,
            "projector_residual": largest(&projected).report(),
            "projector_hermiticity": projector_hermiticity,
            "carrier": "spinor",
            "frozen_orbitals": spec.active.frozen,
            "active_orbitals": spec.active.active_orbitals.unwrap_or(half_n - spec.active.frozen),
            "space_orbitals": half_n,
            "active_electrons": [na, na],
            "energy": {
                "nuclear": nuclear.report(),
                "madelung": 0.0,
                "quadrupole": 0.0,
                "environment": extra.report(),
                "frozen_core": 0.0,
                "reference": dft_in_dft_energy.report(),
                "dft_whole_electronic": e_total.report(),
                "dft_active_electronic": e_a.report(),
            },
        });
        let record = SpinorRecord {
            levels: model_spinors,
            active: ca,
            environment: cb,
            slot_of,
            converged,
        };
        Ok((model, diagnostics, dft_in_dft_energy, record))
    }
}

/// The Lagrange multipliers of the localization conditions among the occupied Kramers pairs
/// (`na` pairs of A, `pairs` in all; quaternion Pipek-Mezey populations over `regions`, or the
/// SPADE block of the one region) for the Lagrangian `w` over the basis `basis_l`: adds their
/// derivative to `w` and returns their weight of the overlap derivative.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spinor_localization_multipliers<R: MolecularReal>(
    overlap_real: &DMatrix<R>,
    regions: &[Vec<bool>],
    (lowdin, spade): (bool, bool),
    (na, pairs): (usize, usize),
    basis_l: &Matrix<R>,
    w: &mut Matrix<R>,
) -> Result<DMatrix<R>> {
    let single = std::mem::size_of::<R>() == 4;
    let (m, m2, nocc) = (overlap_real.nrows(), w.nrows(), 2 * pairs);
    let half = R::constant(0.5);
    let two_ = Complex::new(R::constant(2.), R::ZERO);
    let (values, vectors) = mandacaru_math::linalg::checked_lower_symmetric(
        (overlap_real + overlap_real.transpose()) * half,
    )?;
    let root_values: Vec<R> = values.iter().map(|v| v.root()).collect();
    let root_vectors = vectors;
    let scaled = DMatrix::from_fn(m, m, |i, j| root_vectors[(i, j)] * root_values[j]);
    let root = &scaled * root_vectors.transpose();
    let projected = |x: &DMatrix<R>, rows: &[bool]| -> DMatrix<R> {
        DMatrix::from_fn(x.nrows(), x.ncols(), |i, j| {
            if rows[i] {
                x[(i, j)]
            } else {
                R::ZERO
            }
        })
    };
    let operators: Vec<DMatrix<R>> = regions
        .iter()
        .map(|rows| {
            let o = if lowdin {
                &root * projected(&root, rows)
            } else {
                projected(overlap_real, rows)
            };
            (&o + o.transpose()) * half
        })
        .collect();
    let operators2: Vec<Matrix<R>> = operators.iter().map(|o| blkdiag(&complex(o))).collect();
    let occupied_l = basis_l.columns(0, nocc).into_owned();
    let q: Vec<Matrix<R>> = operators2
        .iter()
        .map(|o| herm(&(occupied_l.adjoint() * o * &occupied_l)))
        .collect();
    let pair_list: Vec<(usize, usize)> = (0..pairs)
        .flat_map(|i| (i + 1..pairs).map(move |j| (i, j)))
        .filter(|&(i, j)| !spade || (i < na && j >= na))
        .collect();
    let units = quaternion_units::<R>();
    let conditions: Vec<(usize, usize, usize)> = pair_list
        .iter()
        .flat_map(|&(i, j)| (0..4).map(move |k| (i, j, k)))
        .collect();
    let np = conditions.len();
    let mut z_loc = vec![R::ZERO; np];
    if np > 0 {
        let mut jacobian = DMatrix::<R>::zeros(np, np);
        for (col, &(u, v, k)) in conditions.iter().enumerate() {
            let mut kappa = Matrix::<R>::zeros(nocc, nocc);
            for a in 0..2 {
                for b in 0..2 {
                    kappa[(2 * u + a, 2 * v + b)] = units[k][a][b];
                    kappa[(2 * v + a, 2 * u + b)] = -units[k][b][a].conj();
                }
            }
            for qa in &q {
                let dq = qa * &kappa - &kappa * qa;
                for (row, &(s, o, l)) in conditions.iter().enumerate() {
                    let dn = quaternion_of(&dq, s, o)[l];
                    jacobian[(row, col)] += if spade {
                        dn
                    } else {
                        let diff = pair_population(qa, s) - pair_population(qa, o);
                        let ddiff = pair_population(&dq, s) - pair_population(&dq, o);
                        dn * diff + quaternion_of(qa, s, o)[l] * ddiff
                    };
                }
            }
        }
        let rhs = DVector::from_fn(np, |row, _| {
            let (i, j, k) = conditions[row];
            // `dE / d theta` of the generator `kappa` of the condition.
            let mut value = R::ZERO;
            for a in 0..2 {
                for b in 0..2 {
                    value += (w[(2 * i + a, 2 * j + b)].conj() * units[k][a][b]).re;
                    value -= (w[(2 * j + a, 2 * i + b)].conj() * units[k][b][a].conj()).re;
                }
            }
            -value
        });
        let symmetric = (&jacobian + jacobian.transpose()) * half;
        let (values, vectors) = mandacaru_math::linalg::checked_lower_symmetric(symmetric)?;
        let top = values.iter().fold(R::ZERO, |m, v| m.larger(v.mag()));
        let cut = top * R::constant(if single { 1e-4 } else { 1e-8 });
        let mut z = DVector::<R>::zeros(np);
        for (k, &value) in values.iter().enumerate() {
            let v = vectors.column(k);
            let along = v.dot(&rhs);
            if value.mag() > cut {
                z += v * (along / value);
            } else if along.mag() > R::constant(if single { 1e-2 } else { 1e-6 }) {
                return Err(invalid(
                    "the energy depends on a flat direction of the localization: the embedded force is not defined",
                ));
            }
        }
        z_loc = z.iter().copied().collect();
    }
    let mut overlap_weight = DMatrix::<R>::zeros(m, m);
    let quarter = R::constant(0.25);
    for (atom, qa) in q.iter().enumerate() {
        let mut grad = Matrix::<R>::zeros(nocc, nocc);
        for (&z, &(i, j, k)) in z_loc.iter().zip(&conditions) {
            let (diff, n) = if spade {
                (R::ONE, R::ZERO)
            } else {
                (
                    pair_population(qa, i) - pair_population(qa, j),
                    quaternion_of(qa, i, j)[k],
                )
            };
            for a in 0..2 {
                for b in 0..2 {
                    let value = units[k][a][b] * (z * diff * quarter);
                    grad[(2 * i + a, 2 * j + b)] += value;
                    grad[(2 * j + b, 2 * i + a)] += value.conj();
                }
                grad[(2 * i + a, 2 * i + a)] += Complex::new(z * n * half, R::ZERO);
                grad[(2 * j + a, 2 * j + a)] -= Complex::new(z * n * half, R::ZERO);
            }
        }
        let image = basis_l.adjoint() * &operators2[atom] * &occupied_l * &grad * two_;
        for p in 0..nocc {
            for row in 0..m2 {
                w[(row, p)] += image[(row, p)];
            }
        }
        let n = charge(&(&occupied_l * &grad * occupied_l.adjoint()));
        let rows = &regions[atom];
        if lowdin {
            let pn = projected(&(&root * &n), rows);
            let z = &pn + pn.transpose();
            let mut inner = root_vectors.transpose() * z * &root_vectors;
            for i in 0..m {
                for j in 0..m {
                    inner[(i, j)] /= root_values[i] + root_values[j];
                }
            }
            let back = &root_vectors * inner * root_vectors.transpose();
            overlap_weight += (&back + back.transpose()) * half;
        } else {
            let p = projected(&n, rows);
            overlap_weight += (&p + p.transpose()) * half;
        }
    }
    Ok(overlap_weight)
}

/// The relaxed densities of the variational state of density matrices `one` and `two` over the
/// spinors of the embedded `model` of the spinor Kohn-Sham `reference`.
pub fn relaxed_embedded_spinor_densities<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    model: &Model<R>,
    one: &[Complex<R>],
    two: &[Complex<R>],
) -> Result<VariationalDensities<R>> {
    let ctx = &integrals.context;
    let data = model
        .embedded
        .as_deref()
        .ok_or_else(|| invalid("the model is not an embedded one"))?;
    let record = data
        .spinor
        .as_ref()
        .ok_or_else(|| invalid("the embedded model is not a spinor one"))?;
    if !model.spinor {
        return Err(invalid("the embedded model is not a spinor one"));
    }
    if reference.functional.as_deref() != Some(data.functional.as_str()) || !reference.converged {
        return Err(invalid(
            "the embedded force needs the converged Kohn-Sham reference of the embedding",
        ));
    }
    if !record.converged {
        return Err(invalid(
            "the force of an embedded molecule needs a converged localization",
        ));
    }
    if integrals.atomic_hubbard.is_some() {
        return Err(unsupported("the force with DFT+U"));
    }
    let functional = data.functional.as_str();
    let definition = mandacaru_models::functional(functional)?;
    let (omega, fraction) = definition.screened_exchange.unwrap_or((0., 0.));
    let engine = integrals
        .atomic
        .as_deref()
        .ok_or_else(|| invalid("the integrals carry no atom-centered engine"))?;
    let m = integrals.m();
    let m2 = 2 * m;
    let half = R::constant(0.5);
    let two_ = Complex::new(R::constant(2.), R::ZERO);
    let model_levels = &record.levels;
    let (n_model, nae) = (model_levels.ncols(), record.active.ncols());
    let na = nae / 2;
    let nbe = record.environment.ncols();
    let nocc = nae + nbe;
    if n_model + nbe != m2 {
        return Err(invalid(
            "the embedded model and its environment do not span the basis",
        ));
    }
    let overlap_real = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
    let lowdin = &integrals.lowdin;
    // `S L`: an orthonormal-frame operator `F` is `(S L) F (S L)^T` in the atomic basis, a density
    // `D` of the atomic basis is `(S L)^T D (S L)` in the orthonormal frame.
    let transform = blkdiag(&complex(&(&overlap_real * lowdin)));
    let lowdin2 = blkdiag(&complex(lowdin));
    // The canonical basis `[model occupied, environment, model virtual]` and the localized one
    // `basis_l = basis_c T`; `at(l)` is the canonical column of the model level `l`.
    let at = |level: usize| if level < nae { level } else { level + nbe };
    let column = |i: usize| -> DVector<Complex<R>> {
        if i < nae {
            model_levels.column(i).into_owned()
        } else if i < nocc {
            record.environment.column(i - nae).into_owned()
        } else {
            model_levels.column(i - nbe).into_owned()
        }
    };
    let canonical =
        Matrix::<R>::from_columns(&(0..m2).map(column).collect::<Vec<DVector<Complex<R>>>>());
    let p = model_levels.columns(0, nae).adjoint() * &record.active;
    let leak = largest(&(&p * p.adjoint() - Matrix::<R>::identity(nae, nae)));
    if leak > R::constant(1e-6) {
        return Err(Error::Unsupported(format!(
            "the embedded Kohn-Sham problem of A converged to another state than the whole \
             system's (deviation {:e}): the embedded force is not built",
            leak.report()
        )));
    }
    let mut turn = Matrix::<R>::identity(m2, m2);
    turn.view_mut((0, 0), (nae, nae)).copy_from(&p);
    let canonical_l = &canonical * &turn;
    let basis_c = &lowdin2 * &canonical;
    let basis_l = &lowdin2 * &canonical_l;
    let occupied_l = basis_l.columns(0, nocc).into_owned();
    let active_l = basis_l.columns(0, nae).into_owned();
    let d_t = &occupied_l * occupied_l.adjoint();
    let d_a = &active_l * active_l.adjoint();
    let orth_density = |d: &Matrix<R>| herm(&(transform.transpose() * d * &transform));
    let atomic = |f: &Matrix<R>| herm(&(&transform * f * transform.transpose()));
    let fock_of = |d: &Matrix<R>| -> Result<(Matrix<R>, R)> {
        let (f, e) = integrals.spinor_kohn_sham_fock(functional, &orth_density(d))?;
        Ok((atomic(&f), e))
    };
    let (f_t, e_t) = fock_of(&d_t)?;
    let (f_a, e_a) = fock_of(&d_a)?;

    // The semilocal and Coulomb response of the whole system and of A at their charge densities.
    let halves = |x: &Matrix<R>| -> DMatrix<R> { charge(x) * half };
    let ground_t =
        KsResponse::new(integrals, functional, [halves(&d_t), halves(&d_t)])?.without_exchange();
    let ground_a =
        KsResponse::new(integrals, functional, [halves(&d_a), halves(&d_a)])?.without_exchange();
    let eri_exchange = if fraction != 0. {
        Some(if omega == 0. {
            integrals.grid_eri()?
        } else {
            crate::atom_centered::kohn_sham::short_range_eri(integrals, omega)?
        })
    } else {
        None
    };
    // `dF/dD . x` of the spinor Kohn-Sham operator for a time-reversal even density `x`.
    let kernel = |ground: &KsResponse<'_, R>, x: &Matrix<R>| -> Result<Matrix<R>> {
        let x = herm(x);
        let c = halves(&x);
        let [local, _] = ground.fock([&c, &c])?;
        let mut out = blkdiag(&complex(&((&local + local.transpose()) * half)));
        if let Some(eri) = &eri_exchange {
            let k = crate::atom_centered::spinor::spinor_exchange(eri, m, &orth_density(&x))?;
            out -= atomic(&k).map(|v| v * Complex::new(R::constant(fraction), R::ZERO));
        }
        Ok(herm(&out))
    };

    // The densities of the state over the model spinors it occupies, in canonical columns.
    let frozen = &model.frozen_indices;
    let active = &model.orbital_indices;
    let size = active.len();
    if one.len() != size * size || two.len() != size.pow(4) {
        return Err(invalid(
            "the spinor densities must be N^2 and N^4 over the model's spinors",
        ));
    }
    let _memory = ctx.reserve(mandacaru_math::product(&[m2, m2, m2, m2, 16 * 4])?)?;
    let mut part = Model::canonical_view(ctx, n_model / 2, [na, na])?;
    part.spinor = true;
    part.orbital_indices = active.to_vec();
    part.frozen_indices = frozen.to_vec();
    let (one_full, two_full) = embed_active_state(&part, n_model, one, two)?;
    let used: Vec<usize> = frozen.iter().chain(active).copied().collect();
    let t = used.len();
    let mut level_of = vec![0; n_model];
    for (level, &slot) in record.slot_of.iter().enumerate() {
        level_of[slot] = level;
    }
    let columns: Vec<usize> = used.iter().map(|&s| at(level_of[s])).collect();
    let one = Matrix::<R>::from_fn(t, t, |a, b| one_full[used[a] * n_model + used[b]]);
    let one = herm(&one);
    let two: Vec<Complex<R>> = {
        let nm = n_model;
        (0..t.pow(4))
            .map(|k| {
                let (a, b, c, d) = (k / (t * t * t), (k / (t * t)) % t, (k / t) % t, k % t);
                two_full[((used[a] * nm + used[b]) * nm + used[c]) * nm + used[d]]
            })
            .collect()
    };
    let pick = |basis: &Matrix<R>| {
        Matrix::<R>::from_columns(
            &columns
                .iter()
                .map(|&c| basis.column(c).into_owned())
                .collect::<Vec<_>>(),
        )
    };
    let orbitals_t = pick(&basis_c);
    let d = herm(&(&orbitals_t * one.transpose() * orbitals_t.adjoint()));
    // `<q b|c e>`, `q` any canonical spinor, `b`, `c`, `e` the model's.
    let eri = integrals.same_level_eri()?;
    let used_orth = pick(&canonical);
    let mut rows = ctx.allocate::<Complex<R>>(mandacaru_math::product(&[m2, t, t, t])?)?;
    for alpha in 0..2 {
        for beta in 0..2 {
            let qa = canonical.rows(alpha * m, m).into_owned();
            let ua = used_orth.rows(alpha * m, m).into_owned();
            let ub = used_orth.rows(beta * m, m).into_owned();
            let block = crate::transform::four(ctx, &eri, [&qa, &ub, &ua, &ub])?;
            for (a, b) in rows.as_mut_slice().iter_mut().zip(block.as_slice()) {
                *a += b;
            }
        }
    }
    let g = |q: usize, b: usize, c: usize, e: usize| rows.as_slice()[((q * t + b) * t + c) * t + e];
    // A double-factorized model's energy is the dense one at the density with the response of its
    // truncation, plus `offset`; the frozen block of the density is the input's.
    let mut offset = R::ZERO;
    let mut two = two;
    if let Some(factorized) = model.spinor_factorized.as_deref() {
        let (f, size) = (frozen.len(), active.len());
        let factors = crate::spinor_pairs::PairSpectrum::new(ctx, size, |p, r, q, s| {
            g(columns[f + p], f + q, f + r, f + s)
        })?;
        let mut inner = Vec::with_capacity(size.pow(4));
        for k in 0..size.pow(4) {
            let (a, b) = (k / (size * size * size), (k / (size * size)) % size);
            let (c, e) = ((k / size) % size, k % size);
            inner.push(two[(((f + a) * t + f + b) * t + f + c) * t + f + e]);
        }
        let (density, shift) = factors.density(ctx, factorized, &inner)?;
        for (k, value) in density.into_iter().enumerate() {
            let (a, b) = (k / (size * size * size), (k / (size * size)) % size);
            let (c, e) = ((k / size) % size, k % size);
            two[(((f + a) * t + f + b) * t + f + c) * t + f + e] = value;
        }
        offset = shift;
    }
    let core_ao = atomic(&integrals.spinor_embedding_core()?);
    let h = basis_c.adjoint() * (&core_ao + &f_t - &f_a) * &basis_c;

    // The energy of the model at these densities.
    let trace = |a: &Matrix<R>, b: &Matrix<R>| operators::trace_product(a, b);
    let mut energy = integrals.nuclear_for(nocc) + e_t - e_a - trace(&d_a, &(&f_t - &f_a));
    for a in 0..t {
        for b in 0..t {
            energy += (h[(columns[a], columns[b])] * one[(a, b)]).re;
        }
    }
    for a in 0..t {
        for b in 0..t {
            for c in 0..t {
                for e in 0..t {
                    energy +=
                        half * (two[((a * t + b) * t + c) * t + e] * g(columns[a], b, c, e)).re;
                }
            }
        }
    }

    energy += offset;
    // `W_qp = 2 (generalized Fock)`, so that `dE = Re <W, kappa>` over the canonical basis.
    let mut w = Matrix::<R>::zeros(m2, m2);
    let h_one = Matrix::<R>::from_fn(m2, t, |q, b| h[(q, columns[b])]) * one.transpose();
    for (a, &p) in columns.iter().enumerate() {
        ctx.check_cancelled()?;
        for q in 0..m2 {
            let mut sum = h_one[(q, a)];
            for b in 0..t {
                for c in 0..t {
                    for e in 0..t {
                        sum += two[((a * t + b) * t + c) * t + e] * g(q, b, c, e);
                    }
                }
            }
            w[(q, p)] = two_ * sum;
        }
    }

    // The pair frame of the model spinors.
    let fock = basis_c.adjoint() * &f_t * &basis_c;
    let resolution = crate::frame::degeneracy_tolerance::<R>();
    let eps: Vec<R> = (0..m2)
        .map(|p| {
            if (nae..nocc).contains(&p) {
                // The localized environment spinors are no eigenvectors: no partners.
                R::constant(-1e6 - (p as f64))
            } else {
                fock[(p, p)].re
            }
        })
        .collect();
    {
        let mut anti = (&w - w.adjoint()).map(|z| z * Complex::new(half, R::ZERO));
        let original = anti.clone();
        let occupied = |p: usize| p < nocc;
        pair_frame_source(&canonical, &eps, &occupied, &[], &mut anti)?;
        for p in 0..m2 {
            for q in 0..m2 {
                if p != q && occupied(p) == occupied(q) && (eps[p] - eps[q]).mag() < resolution {
                    anti[(p, q)] = zero();
                }
            }
        }
        w += anti - original;
    }

    // Multipliers of the canonical conditions of the model spinors, `<p|F|q> = 0`.
    let mixing = R::constant(1e-9);
    let mut zc = Matrix::<R>::zeros(m2, m2);
    for (start, end) in [(0, nae), (nocc, m2)] {
        for p in start..end {
            for q in p + 1..end {
                let slope = w[(p, q)] - w[(q, p)].conj();
                let gap = fock[(p, p)].re - fock[(q, q)].re;
                if gap.mag() < resolution {
                    if slope.re.hyp(slope.im) > mixing {
                        return Err(unsupported(
                            "the variational force of a state that mixes exactly degenerate spinors",
                        ));
                    }
                    continue;
                }
                zc[(p, q)] = -slope / Complex::new(gap, R::ZERO);
            }
        }
    }
    let zc_sym = (&zc + zc.adjoint()).map(|z| z * Complex::new(half, R::ZERO));
    w += &fock * &zc_sym * two_;
    let zc_ao = herm(&(&basis_c * &zc_sym * basis_c.adjoint()));

    let delta = &d - &d_a;
    let delta_t = &delta + &zc_ao;
    if odd_part(&orth_density(&d)) > R::constant(1e-6) {
        return Err(unsupported(
            "the force of a variational state that is not time-reversal even",
        ));
    }
    let m_t = &f_t + kernel(&ground_t, &delta_t)?;
    let m_a = -&f_t - kernel(&ground_a, &delta)?;
    let add_columns = |w: &mut Matrix<R>, operator: &Matrix<R>, count: usize| {
        let image = basis_c.adjoint() * operator * basis_c.columns(0, count);
        let turned = turn.view((0, 0), (count, count)).into_owned();
        // `tr[M D]` with `D = L L^+`, `L` the localized columns.
        let image = image * &turned * turned.adjoint() * two_;
        for p in 0..count {
            for q in 0..m2 {
                w[(q, p)] += image[(q, p)];
            }
        }
    };
    add_columns(&mut w, &m_t, nocc);
    add_columns(&mut w, &m_a, nae);
    let mut w = turn.adjoint() * w * &turn;
    let fock_l = basis_l.adjoint() * &f_t * &basis_l;

    // The localization conditions among the occupied Kramers pairs.
    let options = &data.spec.options;
    let spade = options.localizer == "spade";
    let localization_frame = LocalizationFrame::from_integrals(integrals);
    let region = options.region.rows(&localization_frame)?;
    let regions: Vec<Vec<bool>> = if spade {
        vec![region]
    } else {
        (0..localization_frame.n_atoms)
            .map(|atom| {
                localization_frame
                    .atoms
                    .iter()
                    .map(|&a| a == atom)
                    .collect()
            })
            .collect()
    };
    let population_lowdin = spade || matches!(options.population, super::Population::Lowdin);
    let overlap_weight = spinor_localization_multipliers(
        &overlap_real,
        &regions,
        (population_lowdin, spade),
        (na, nocc / 2),
        &basis_l,
        &mut w,
    )?;

    // The coupled-perturbed solve `A z = -(W_vo - W_ov^+)` over virtual-occupied pairs; the
    // complex unknown is held as the real matrix `[Re z, Im z]`.
    let nv = m2 - nocc;
    let occupied_l = basis_l.columns(0, nocc).into_owned();
    let virtuals = basis_l.columns(nocc, nv).into_owned();
    let f_oo = fock_l.view((0, 0), (nocc, nocc)).into_owned();
    let e_v: Vec<R> = (0..nv).map(|a| fock_l[(nocc + a, nocc + a)].re).collect();
    let pack = |z: &Matrix<R>| -> DMatrix<R> {
        DMatrix::from_fn(nv, 2 * nocc, |a, r| {
            if r < nocc {
                z[(a, r)].re
            } else {
                z[(a, r - nocc)].im
            }
        })
    };
    let unpack = |z: &DMatrix<R>| -> Matrix<R> {
        Matrix::<R>::from_fn(nv, nocc, |a, r| Complex::new(z[(a, r)], z[(a, r + nocc)]))
    };
    let density_of = |z: &Matrix<R>| herm(&(&virtuals * z * occupied_l.adjoint()));
    let apply = |packed: &DMatrix<R>| -> Result<DMatrix<R>> {
        let z = unpack(packed);
        let dd = density_of(&z).map(|v| v * two_);
        let k = kernel(&ground_t, &dd)?;
        let mut out = virtuals.adjoint() * k * &occupied_l - &z * &f_oo;
        for a in 0..nv {
            for r in 0..nocc {
                out[(a, r)] += z[(a, r)] * e_v[a];
            }
        }
        Ok(pack(&out))
    };
    let rhs = pack(&Matrix::<R>::from_fn(nv, nocc, |a, r| {
        -(w[(nocc + a, r)] - w[(r, nocc + a)].conj())
    }));
    let precondition = |x: &DMatrix<R>| -> DMatrix<R> {
        DMatrix::<R>::from_fn(x.nrows(), x.ncols(), |a, r| {
            x[(a, r)] / (e_v[a] - f_oo[(r % nocc, r % nocc)].re).larger(R::constant(0.05))
        })
    };
    let packed = if nv > 0 {
        conjugate_gradient(
            ctx,
            &rhs,
            apply,
            precondition,
            raised_tolerance::<R>(1e-11, 16),
            false,
        )?
    } else {
        DMatrix::<R>::zeros(0, 2 * nocc)
    };
    let cphf_residual = if nv > 0 {
        (apply(&packed)? - &rhs)
            .iter()
            .fold(R::ZERO, |m, v| m.larger(v.mag()))
    } else {
        R::ZERO
    };
    let z = unpack(&packed);
    let z_ao = density_of(&z);
    // The explicit orbital derivative of `tr[Z F]` and its density dependence.
    let kernel_z = kernel(&ground_t, &z_ao)?;
    let added = fock_l.columns(0, nocc) * z.adjoint();
    for a in 0..nv {
        for q in 0..m2 {
            w[(q, nocc + a)] += added[(q, a)];
        }
    }
    let added = fock_l.columns(nocc, nv) * &z;
    let image = basis_l.adjoint() * &kernel_z * &occupied_l * two_;
    for r in 0..nocc {
        for q in 0..m2 {
            w[(q, r)] += added[(q, r)] + image[(q, r)];
        }
    }
    let residual = largest(&(&w - w.adjoint()));
    if residual > R::constant(1e-4) {
        return Err(invalid(format!(
            "the embedded force Lagrangian is not stationary (residual {:e})",
            residual.report()
        )));
    }
    let weighted_ao = herm(&(&basis_l * herm(&w) * basis_l.adjoint()));
    let weighted = charge(&weighted_ao) * half - overlap_weight;

    // The explicit derivative at fixed coefficients: `E_KS[D_t] + tr[R (F[D_t] - h)]` minus the
    // same of A, the exact exchange and the spin-orbit operator on the spinor densities.
    let x = &zc_ao + &z_ao;
    let response = &delta_t + &z_ao;
    let none = DMatrix::<R>::zeros(m, 0);
    let (response_half, delta_half) = (halves(&response), halves(&delta));
    let whole = ground_t.explicit([&none, &none], [&response_half, &response_half])?;
    let part = ground_a.explicit([&none, &none], [&delta_half, &delta_half])?;
    let atoms = integrals.geometry.numbers().len();
    let mut kohn_sham: Vec<R> = (0..3 * atoms)
        .map(|k| (whole.0[k] + whole.1[k] + whole.2[k]) - (part.0[k] + part.1[k] + part.2[k]))
        .collect();
    let one_total = &d_t - &d_a + &x + &d;
    for (total, value) in kohn_sham
        .iter_mut()
        .zip(integrals.atomic_spin_orbit_gradient(&one_total)?)
    {
        *total += value;
    }
    if fraction != 0. {
        // The exchange energy of the indefinite density `x = P - N` from semidefinite ones:
        // `E(P - N) = 2 E(P) + 2 E(N) - E(P + N)`.
        let gradient = |density: &Matrix<R>| -> Result<Option<Vec<R>>> {
            let (values, vectors) = eigen(orth_density(density))?;
            let kept: Vec<usize> = (0..values.len())
                .filter(|&i| values[i] > raised_tolerance::<R>(1e-12, 16))
                .collect();
            if kept.is_empty() {
                return Ok(None);
            }
            let block = |s: usize, part: fn(Complex<R>) -> R| {
                let x = DMatrix::<R>::from_fn(m, kept.len(), |a, k| {
                    part(vectors[(s * m + a, kept[k])]) * values[kept[k]].root()
                });
                lowdin * x
            };
            let components = [
                block(0, |c| c.re),
                block(1, |c| c.re),
                block(0, |c| c.im),
                block(1, |c| c.im),
            ];
            let (pulay, grid) = if integrals.fitted() {
                crate::atom_centered::ri_gradient::fitted_spinor_exchange_gradient(
                    ctx,
                    engine,
                    &integrals.basis,
                    &components,
                    fraction,
                    omega,
                )?
            } else {
                crate::atom_centered::spinor_exchange::spinor_exchange_gradient(
                    engine,
                    &integrals.basis,
                    &components,
                    fraction,
                    omega,
                    None,
                    0,
                )?
            };
            Ok(Some((0..3 * atoms).map(|k| pulay[k] + grid[k]).collect()))
        };
        let signed = |density: &Matrix<R>, sign: R, total: &mut Vec<R>| -> Result<()> {
            let orth = orth_density(density);
            let (values, vectors) = eigen(orth)?;
            let of = |positive: bool| {
                let weights = Matrix::<R>::from_fn(m2, m2, |i, j| {
                    let v = if positive { values[j] } else { -values[j] };
                    vectors[(i, j)] * v.larger(R::ZERO)
                });
                let orth = weights * vectors.adjoint();
                // Back to the atomic basis.
                herm(&(&lowdin2 * orth * lowdin2.adjoint()))
            };
            let (p, n) = (of(true), of(false));
            let mut terms = vec![];
            if largest(&n) > raised_tolerance::<R>(1e-12, 16) {
                terms.push((R::constant(2.), p.clone()));
                terms.push((R::constant(2.), n.clone()));
                terms.push((-R::ONE, &p + &n));
            } else {
                terms.push((R::ONE, p));
            }
            for (weight, density) in terms {
                if let Some(value) = gradient(&density)? {
                    for (t, v) in total.iter_mut().zip(value) {
                        *t += sign * weight * v;
                    }
                }
            }
            Ok(())
        };
        signed(&(&d_t + &response), R::ONE, &mut kohn_sham)?;
        signed(&response, -R::ONE, &mut kohn_sham)?;
        signed(&d, -R::ONE, &mut kohn_sham)?;
        signed(&delta, R::ONE, &mut kohn_sham)?;
    }

    let densities = FixedDensities {
        one: charge(&(&d + &x)),
        weighted,
        frame: DMatrix::identity(m, m),
        two: pair_density_forms(&orbitals_t, two, None)?,
        cluster_frame: None,
    };
    let stationarity = (0..nv)
        .flat_map(|a| (0..nocc).map(move |r| (a, r)))
        .fold(R::ZERO, |w, (a, r)| {
            w.larger(fock_l[(nocc + a, r)].re.hyp(fock_l[(nocc + a, r)].im))
        });
    if stationarity > R::constant(1e-6) {
        return Err(invalid(format!(
            "the Kohn-Sham reference is not stationary (occupied-virtual Fock {:e})",
            stationarity.report()
        )));
    }
    Ok(VariationalDensities {
        densities,
        energy,
        stationarity,
        cphf_residual,
        factorized: None,
        spin_orbit: None,
        orbital_response: None,
        boys_gradient: None,
        kohn_sham_gradient: Some(kohn_sham),
    })
}
