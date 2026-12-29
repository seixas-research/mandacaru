//! Active spaces and a frozen core for a spinor (generalized Hartree-Fock) reference, by Kramers
//! pairs.
//!
//! A spinor has no spatial orbital to select. The selection unit is the pair of consecutive
//! reference spinors `(2k, 2k + 1)` (the model slots `k` and `m + k`): for a time-reversal
//! symmetric reference exactly a Kramers doublet, the spinor counterpart of a spatial orbital of a
//! closed shell. `frozen` counts, lists or (with `"auto"`) takes by atomic number the core pairs,
//! and `orbitals` selects the active pairs, with the same forms as a spatial selection (a count, a
//! list of pair indices, `{"occupied", "virtual"}` counts). A frozen pair is fully occupied; the
//! half-filled pair of an odd electron count is active. The reference determinant keeps its slot
//! layout, so the reference state and every pool built for a spinor model apply unchanged.
//!
//! An exactly degenerate group of spinors (levels within the degeneracy tolerance) must lie whole
//! in the frozen, the active or the deleted spinors: a cut through it would make the model depend
//! on the eigensolver's choice inside the group, and is refused by name. The selection is by
//! orbital energy only; MP2 ranking, occupation thresholds and correlating partners are not
//! available for a spinor reference. `symmetry` selects nothing: it turns each degenerate cluster
//! into eigenvectors of the point group's Abelian double subgroup and labels the spinors with its
//! characters (`super::spinor_irreps`), so that the ADAPT pool is pruned; the analytic force of
//! such a model is refused by name (its frame is no longer the reference's).
use super::active::{core_orbitals, indices, ActiveSpaceMethod};
use super::double_factorized::Representation;
use super::frame::clusters;
use super::real::MolecularReal;
use super::spinor_factorized::SpinorFactorized;
use super::transform::{Model, OrbitalRotation};
use super::{invalid, MeanField, MolecularIntegrals};
use mandacaru_math::{linalg::eigen, product, raised_tolerance, Result};
use nalgebra::DMatrix;
use num_complex::Complex;
use serde_json::Value;
use std::sync::Arc;

/// The multiples of the rounding unit of the scalar the occupation thresholds are never under
/// (float64: the thresholds as entered).
const OCCUPATION_UNITS: u32 = 64;

impl<R: MolecularReal> MeanField<R> {
    /// The active-space model of a spinor reference for the `specification` already parsed into
    /// `spec` ([`Self::active_model_with`]).
    pub(super) fn active_spinor_model(
        &self,
        integrals: &MolecularIntegrals<R>,
        spec: &Value,
        representation: Representation,
        replay: Option<&[usize]>,
    ) -> Result<Model<R>> {
        let unsupported = |what: &str| {
            mandacaru_math::Error::Unsupported(format!(
                "{what} is not available for an active space of a spinor (generalized \
                 Hartree-Fock) reference"
            ))
        };
        let method_name = if spec["method"].is_null() {
            "energy"
        } else {
            spec["method"]
                .as_str()
                .ok_or_else(|| invalid("active-space method must be a string"))?
        };
        let Some(method) = ActiveSpaceMethod::parse(method_name) else {
            return Err(invalid(format!(
                "unknown active-space method {method_name:?}; expected 'energy' or 'mp2'"
            )));
        };
        if method == ActiveSpaceMethod::DlpnoMp2 {
            return Err(unsupported("the selection method \"dlpno-mp2\""));
        }
        let symmetry = match &spec["symmetry"] {
            Value::Null => false,
            Value::Bool(flag) => *flag,
            _ => return Err(invalid("active-space symmetry must be a boolean")),
        };
        let threshold = match &spec["threshold"] {
            Value::Null | Value::Bool(false) => None,
            Value::Bool(true) => Some(1e-3),
            v => Some(
                v.as_f64()
                    .filter(|v| v.is_finite() && *v > 0. && *v < 2.)
                    .ok_or_else(|| {
                        invalid("occupation threshold must be positive and below two")
                    })?,
            ),
        };
        if threshold.is_some() && method == ActiveSpaceMethod::Energy {
            return Err(invalid("an occupation threshold requires MP2 ranking"));
        }
        if method != ActiveSpaceMethod::Energy && spec["orbitals"].is_array() {
            return Err(invalid("explicit orbital indices require energy ordering"));
        }
        if method != ActiveSpaceMethod::Energy && symmetry {
            return Err(unsupported(
                "point-group symmetry labeling with MP2 natural-orbital selection",
            ));
        }
        for key in [
            "correlating_pairs",
            "pno_cutoff",
            "full_domains",
            "amplitude_tolerance",
        ] {
            if !matches!(spec[key], Value::Null | Value::Bool(false)) {
                return Err(unsupported(&format!("the option {key:?}")));
            }
        }
        if method == ActiveSpaceMethod::Mp2 {
            self.require_determinant("MP2 active-space selection")?;
        }
        if !self.converged {
            return Err(invalid(
                "active spaces require a converged mean-field state",
            ));
        }
        let ctx = &integrals.context;
        let m = integrals.m();
        let n = 2 * m;
        let electrons = self.particles[0] + self.particles[1];
        if self.model_orbitals.shape() != (n, n)
            || self.energies.first().is_none_or(|e| e.len() != n)
        {
            return Err(invalid("the spinor reference has no model frame"));
        }
        // Pairs `0..full` are fully occupied, pair `full` holds the odd electron (or smeared pairs
        // lie between `full` and `occupied_pairs`).
        let (full, occupied_pairs) = if self.is_ensemble() {
            let occ = &self.occupations[0];
            let negligible = raised_tolerance::<R>(1e-10, OCCUPATION_UNITS);
            let full = (0..m)
                .filter(|&k| {
                    occ[2 * k] >= R::ONE - negligible && occ[2 * k + 1] >= R::ONE - negligible
                })
                .count();
            let occ_pairs = (0..m)
                .filter(|&k| occ[2 * k] > negligible || occ[2 * k + 1] > negligible)
                .count();
            (full, occ_pairs)
        } else {
            (electrons / 2, electrons.div_ceil(2))
        };
        let mut frozen = match &spec["frozen"] {
            Value::Null => vec![],
            Value::String(s) if s == "auto" => (0..core_orbitals(integrals)).collect(),
            value => indices(value, m)?,
        };
        if frozen.iter().any(|&k| k >= full) {
            return Err(invalid("frozen Kramers pairs must be fully occupied"));
        }
        let mut rotation = DMatrix::<Complex<R>>::identity(n, n);
        let mut occupations: Vec<R> = Vec::new();
        let mut correlation_energy = None;
        let mut occupied_density = None;
        if method == ActiveSpaceMethod::Mp2 {
            let eri = R::whole_eri(integrals)?;
            let mp2 = super::correlation::spinor_natural_orbitals(
                ctx,
                &eri,
                &self.model_orbitals,
                &self.energies[0],
                electrons,
                R::constant(integrals.exchange_madelung()?),
                None,
            )?;
            rotation = mp2.rotation;
            occupations = mp2.pair_occupations;
            correlation_energy = Some(mp2.correlation_energy);
            occupied_density = Some(mp2.occupied_density);
            if let Some(t) = threshold {
                for (k, &occ) in occupations[..full].iter().enumerate() {
                    if R::constant(2.) - occ < R::constant(t) && !frozen.contains(&k) {
                        frozen.push(k);
                    }
                }
                frozen.sort_unstable();
            }
        }
        let candidates: Vec<usize> = (0..m).filter(|k| !frozen.contains(k)).collect();
        let mut active: Vec<usize> = match &spec["orbitals"] {
            Value::Null => candidates,
            Value::Array(_) => indices(&spec["orbitals"], m)?,
            Value::Number(_) => {
                let count = spec["orbitals"].as_u64().unwrap_or(0) as usize;
                if count == 0 || count > candidates.len() {
                    return Err(invalid(
                        "active count exceeds remaining Kramers pairs or is zero",
                    ));
                }
                candidates[..count].to_vec()
            }
            Value::Object(counts) => {
                if counts
                    .keys()
                    .any(|k| !["occupied", "virtual"].contains(&k.as_str()))
                {
                    return Err(invalid("orbital counts accept occupied and virtual"));
                }
                let available = occupied_pairs - frozen.len();
                let get = |key: &str, default: usize| -> Result<usize> {
                    counts.get(key).map_or(Ok(default), |v| {
                        v.as_u64()
                            .and_then(|i| usize::try_from(i).ok())
                            .filter(|&i| i <= default)
                            .ok_or_else(|| invalid("active count exceeds available Kramers pairs"))
                    })
                };
                let keep = get("occupied", available)?;
                let virtuals = get("virtual", m - occupied_pairs)?;
                let extra: Vec<usize> = (0..full)
                    .filter(|k| !frozen.contains(k))
                    .take(available - keep)
                    .collect();
                if extra.len() != available - keep {
                    return Err(invalid(
                        "the half-filled Kramers pair cannot be frozen: keep at least one occupied pair",
                    ));
                }
                frozen.extend(extra);
                frozen.sort_unstable();
                (0..occupied_pairs + virtuals)
                    .filter(|k| !frozen.contains(k))
                    .collect()
            }
            _ => return Err(invalid("invalid active orbital selection")),
        };
        if let Some(t) = threshold {
            active.retain(|&k| k < occupied_pairs || occupations[k] >= R::constant(t));
        }
        if active.is_empty()
            || active.iter().any(|k| frozen.contains(k))
            || (0..occupied_pairs).any(|k| !frozen.contains(&k) && !active.contains(&k))
        {
            return Err(invalid(
                "occupied Kramers pairs must be frozen or active, and the active space must be nonempty",
            ));
        }
        if let Some(density) = occupied_density {
            let keep: Vec<usize> = (0..full).filter(|k| !frozen.contains(k)).collect();
            if !keep.is_empty() {
                let mut occ_idx = Vec::with_capacity(2 * keep.len());
                for &k in &keep {
                    occ_idx.push(k);
                }
                for &k in &keep {
                    occ_idx.push(occupied_pairs + k);
                }
                let sub = DMatrix::from_fn(occ_idx.len(), occ_idx.len(), |r, c| {
                    density[(occ_idx[r], occ_idx[c])]
                });
                let (vals, vecs) = eigen(sub)?;
                let len = occ_idx.len();
                for (p, &k) in keep.iter().enumerate() {
                    let i1 = len - 1 - 2 * p;
                    let i2 = len - 2 - 2 * p;
                    occupations[k] = vals[i1] + vals[i2];
                    for (r, &orig_k) in keep.iter().enumerate() {
                        rotation[(orig_k, k)] = vecs[(r, i1)];
                        rotation[(m + orig_k, k)] = vecs[(keep.len() + r, i1)];
                        rotation[(orig_k, m + k)] = vecs[(r, i2)];
                        rotation[(m + orig_k, m + k)] = vecs[(keep.len() + r, i2)];
                    }
                }
            }
        }
        // No exactly degenerate group of spinors / natural pairs may be cut.
        if method == ActiveSpaceMethod::Mp2 {
            let role_pair = |k: usize| {
                if frozen.contains(&k) {
                    0
                } else if active.contains(&k) {
                    1
                } else {
                    2
                }
            };
            for group in clusters(&occupations, &[(0..m).collect()])? {
                if group.iter().any(|&k| role_pair(k) != role_pair(group[0])) {
                    return Err(mandacaru_math::Error::Unsupported(format!(
                        "the active space splits an exactly degenerate group of natural spinor \
                         pairs (Kramers pairs {group:?}, occupation {:.9}): choose an active space \
                         that keeps the group whole",
                        occupations[group[0]].report(),
                    )));
                }
            }
        } else {
            let role = |spinor: usize| {
                let k = spinor / 2;
                if frozen.contains(&k) {
                    0
                } else if active.contains(&k) {
                    1
                } else {
                    2
                }
            };
            let irrep_labels = if self.frame_adapted || symmetry {
                self.spinor_irreps(integrals)
                    .ok()
                    .filter(|(ir, _)| ir.reason.is_none())
                    .map(|(ir, _)| ir.labels)
            } else {
                None
            };
            // A PAW-LCAO supercell's frame resolves its degenerate spinors into Kramers pairs
            // fixed by operators of the crystal, so a cut between pairs is deterministic.
            let framed = integrals.paw_supercell.is_some() && !self.frame_unresolved;
            for group in clusters(&self.energies[0], &[(0..n).collect()])? {
                if framed {
                    break;
                }
                let unresolved_split = match &irrep_labels {
                    Some(labels) => group.iter().any(|&a| {
                        group
                            .iter()
                            .any(|&b| role(a) != role(b) && labels.get(a) == labels.get(b))
                    }),
                    None => group.iter().any(|&s| role(s) != role(group[0])),
                };
                if unresolved_split {
                    return Err(mandacaru_math::Error::Unsupported(format!(
                        "the active space splits an exactly degenerate group of spinors (reference \
                         spinors {group:?}, level {:.9} Ha, Kramers pairs {:?}): no deterministic \
                         frame fixes the spinors inside a group of more than one pair, so the model \
                         would depend on the eigensolver's choice; choose an active space that keeps \
                         the group whole",
                        self.energies[0][group[0]].report(),
                        group
                            .iter()
                            .map(|s| s / 2)
                            .collect::<std::collections::BTreeSet<_>>()
                    )));
                }
            }
        }
        // With `symmetry` the frame is the reference's turned into eigenvectors of the generators of
        // the Abelian double subgroup inside each degenerate cluster (`spinor_irreps`), and the
        // spinors carry its labels; otherwise it is the reference's own (rotated by MP2 if used).
        let found = symmetry
            .then(|| self.spinor_irreps(integrals))
            .transpose()?;
        let (irreps, adapted) = match found {
            Some((record, frame)) => (Some(Arc::new(record)), frame),
            None => (None, None),
        };
        let frame = adapted.unwrap_or_else(|| &self.model_orbitals * &rotation);
        let label = |mut model: Model<R>| -> Result<Model<R>> {
            if let Some(irreps) = &irreps {
                model.crystal_point_symmetry =
                    irreps.point_symmetry(&model.orbital_indices, &model)?;
                model.orbital_irreps = Some(irreps.clone());
            }
            if let Some(energy) = correlation_energy {
                model.orbital_rotation = Some(Arc::new(OrbitalRotation {
                    matrix: rotation.clone(),
                    occupations: occupations.clone(),
                    correlation_energy: energy,
                    local: None,
                    _memory: ctx.reserve(
                        product(&[n, n, std::mem::size_of::<Complex<R>>()])?
                            .checked_add(product(&[m, std::mem::size_of::<R>()])?)
                            .ok_or(mandacaru_math::Error::Overflow)?,
                    )?,
                }));
            }
            Ok(model)
        };
        if let Representation::DoubleFactorized { truncation } = representation {
            let model = self
                .factorized_spinor_model(integrals, &frame, &frozen, &active, truncation, replay)?;
            return label(model);
        }
        // The selected pairs in ascending order (every occupied one comes first), as the model
        // of their spinors; then the frozen core is folded in by the pair reduction.
        let mut selected: Vec<usize> = frozen.iter().chain(&active).copied().collect();
        selected.sort_unstable();
        let columns: Vec<usize> = selected
            .iter()
            .copied()
            .chain(selected.iter().map(|&k| m + k))
            .collect();
        let orbitals = DMatrix::from_fn(n, columns.len(), |r, c| frame[(r, columns[c])]);
        let (one, two) = self.model_tensors(integrals, &orbitals, None)?;
        let mut reference = Model::with_two(
            ctx,
            selected.len(),
            [electrons.div_ceil(2), electrons / 2],
            one,
            two,
            integrals.nuclear,
            true,
        )?;
        reference.frame_adapted = self.frame_adapted;
        reference.exchange_madelung = R::constant(integrals.exchange_madelung()?);
        let position = |k: &usize| selected.iter().position(|s| s == k).unwrap_or(0);
        let mut model = reference.reduce(
            ctx,
            &frozen.iter().map(position).collect::<Vec<_>>(),
            &active.iter().map(position).collect::<Vec<_>>(),
        )?;
        // The indices name the slots of the full spinor frame, not of the temporary model.
        let slots = |pairs: &[usize]| -> Vec<usize> {
            pairs
                .iter()
                .copied()
                .chain(pairs.iter().map(|&k| m + k))
                .collect()
        };
        model.orbital_indices = slots(&active);
        model.frozen_indices = slots(&frozen);
        label(model)
    }
}

impl<R: MolecularReal> MeanField<R> {
    /// The active-space model of the frozen and active Kramers pairs (`frozen`, `active`: pair
    /// indices, ascending) with its two-body part double-factorized: the leaves of the active
    /// spinors truncated at `truncation` Hartree, the frozen core folded in from the whole leaves
    /// ([`SpinorFactorized::from_eri`]). No `(2m)^4` tensor exists on this route.
    fn factorized_spinor_model(
        &self,
        integrals: &MolecularIntegrals<R>,
        frame: &DMatrix<Complex<R>>,
        frozen: &[usize],
        active: &[usize],
        truncation: f64,
        replay: Option<&[usize]>,
    ) -> Result<Model<R>> {
        let ctx = &integrals.context;
        let m = integrals.m();
        let n = 2 * m;
        let slots = |pairs: &[usize]| -> Vec<usize> {
            pairs
                .iter()
                .copied()
                .chain(pairs.iter().map(|&k| m + k))
                .collect()
        };
        let (core, kept) = (slots(frozen), slots(active));
        let columns: Vec<usize> = core.iter().chain(&kept).copied().collect();
        let orbitals = DMatrix::from_fn(n, columns.len(), |r, c| frame[(r, columns[c])]);
        let eri = R::whole_eri(integrals)?;
        let (factorized, terms) = match replay {
            Some(kept_counts) => SpinorFactorized::from_eri_replaying(
                ctx,
                &eri,
                &orbitals,
                core.len(),
                truncation,
                kept_counts,
            )?,
            None => SpinorFactorized::from_eri(ctx, &eri, &orbitals, core.len(), truncation)?,
        };
        let size = kept.len();
        let h = orbitals.adjoint() * integrals.core_operator(self.method)? * &orbitals;
        let mut constant = integrals.nuclear + terms.constant;
        constant += (0..core.len()).map(|i| h[(i, i)].re).sum::<R>();
        let mut one = ctx.allocate::<Complex<R>>(product(&[size, size])?)?;
        for p in 0..size {
            for q in 0..size {
                one.as_mut_slice()[p * size + q] =
                    h[(core.len() + p, core.len() + q)] + terms.one[p * size + q];
            }
        }
        let electrons = self.particles[0] + self.particles[1] - core.len();
        let mut model = Model::spinor_double_factorized(
            ctx,
            [electrons.div_ceil(2), electrons / 2],
            one,
            factorized,
            constant,
        )?;
        model.frame_adapted = self.frame_adapted;
        model.exchange_madelung = R::constant(integrals.exchange_madelung()?);
        model.orbital_indices = kept;
        model.frozen_indices = core;
        Ok(model)
    }
}
