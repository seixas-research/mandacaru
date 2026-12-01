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
use super::active::{core_orbitals, indices};
use super::double_factorized::Representation;
use super::frame::clusters;
use super::spinor_factorized::SpinorFactorized;
use super::transform::Model;
use super::{invalid, MeanField, MolecularIntegrals};
use mandacaru_math::{product, Result, C64};
use nalgebra::DMatrix;
use serde_json::Value;
use std::sync::Arc;

impl MeanField {
    /// The active-space model of a spinor reference for the `specification` already parsed into
    /// `spec` ([`Self::active_model_with`]).
    pub(super) fn active_spinor_model(
        &self,
        integrals: &MolecularIntegrals,
        spec: &Value,
        representation: Representation,
    ) -> Result<Model> {
        let unsupported = |what: &str| {
            mandacaru_math::Error::Unsupported(format!(
                "{what} is not available for an active space of a spinor (generalized \
                 Hartree-Fock) reference: its pairs are selected by orbital energy, with 'frozen' \
                 and 'orbitals' only ('symmetry' labels the chosen spinors, it never selects)"
            ))
        };
        let method_name = spec["method"].as_str().unwrap_or("energy");
        if super::active::ActiveSpaceMethod::parse(method_name)
            != Some(super::active::ActiveSpaceMethod::Energy)
        {
            return Err(unsupported(&format!(
                "the selection method {method_name:?}"
            )));
        }
        let symmetry = match &spec["symmetry"] {
            Value::Null => false,
            Value::Bool(flag) => *flag,
            _ => return Err(invalid("active-space symmetry must be a boolean")),
        };
        for key in [
            "threshold",
            "correlating_pairs",
            "pno_cutoff",
            "full_domains",
            "amplitude_tolerance",
        ] {
            if !matches!(spec[key], Value::Null | Value::Bool(false)) {
                return Err(unsupported(&format!("the option {key:?}")));
            }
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
        // Pairs `0..full` are fully occupied, pair `full` holds the odd electron.
        let full = electrons / 2;
        let occupied_pairs = electrons.div_ceil(2);
        let mut frozen = match &spec["frozen"] {
            Value::Null => vec![],
            Value::String(s) if s == "auto" => (0..core_orbitals(integrals)).collect(),
            value => indices(value, m)?,
        };
        if frozen.iter().any(|&k| k >= full) {
            return Err(invalid("frozen Kramers pairs must be fully occupied"));
        }
        let candidates: Vec<usize> = (0..m).filter(|k| !frozen.contains(k)).collect();
        let active: Vec<usize> = match &spec["orbitals"] {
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
        if active.is_empty()
            || active.iter().any(|k| frozen.contains(k))
            || (0..occupied_pairs).any(|k| !frozen.contains(&k) && !active.contains(&k))
        {
            return Err(invalid(
                "occupied Kramers pairs must be frozen or active, and the active space must be nonempty",
            ));
        }
        // No exactly degenerate group of spinors may be cut.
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
        for group in clusters(&self.energies[0], &[(0..n).collect()])? {
            if group.iter().any(|&s| role(s) != role(group[0])) {
                return Err(mandacaru_math::Error::Unsupported(format!(
                    "the active space splits an exactly degenerate group of spinors (reference \
                     spinors {group:?}, level {:.9} Ha, Kramers pairs {:?}): no deterministic \
                     frame fixes the spinors inside a group of more than one pair, so the model \
                     would depend on the eigensolver's choice; choose an active space that keeps \
                     the group whole",
                    self.energies[0][group[0]],
                    group
                        .iter()
                        .map(|s| s / 2)
                        .collect::<std::collections::BTreeSet<_>>()
                )));
            }
        }
        // With `symmetry` the frame is the reference's turned into eigenvectors of the generators of
        // the Abelian double subgroup inside each degenerate cluster (`spinor_irreps`), and the
        // spinors carry its labels; otherwise it is the reference's own, untouched.
        let irreps = symmetry
            .then(|| self.spinor_irreps(integrals).map(Arc::new))
            .transpose()?;
        let frame = irreps
            .as_ref()
            .and_then(|irreps| irreps.frame.clone())
            .unwrap_or_else(|| self.model_orbitals.clone());
        let label = |mut model: Model| -> Result<Model> {
            if let Some(irreps) = &irreps {
                model.crystal_point_symmetry =
                    irreps.point_symmetry(&model.orbital_indices, &model)?;
                model.orbital_irreps = Some(irreps.clone());
            }
            Ok(model)
        };
        if let Representation::DoubleFactorized { truncation } = representation {
            let model =
                self.factorized_spinor_model(integrals, &frame, &frozen, &active, truncation)?;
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
        reference.exchange_madelung = integrals.exchange_madelung()?;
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

impl MeanField {
    /// The active-space model of the frozen and active Kramers pairs (`frozen`, `active`: pair
    /// indices, ascending) with its two-body part double-factorized: the leaves of the active
    /// spinors truncated at `truncation` Hartree, the frozen core folded in from the whole leaves
    /// ([`SpinorFactorized::from_eri`]). No `(2m)^4` tensor exists on this route.
    fn factorized_spinor_model(
        &self,
        integrals: &MolecularIntegrals,
        frame: &DMatrix<C64>,
        frozen: &[usize],
        active: &[usize],
        truncation: f64,
    ) -> Result<Model> {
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
        let eri = integrals.eri()?;
        let (factorized, terms) =
            SpinorFactorized::from_eri(ctx, &eri, &orbitals, core.len(), truncation)?;
        let size = kept.len();
        let h = orbitals.adjoint() * integrals.core_operator(self.method)? * &orbitals;
        let mut constant = integrals.nuclear + terms.constant;
        constant += (0..core.len()).map(|i| h[(i, i)].re).sum::<f64>();
        let mut one = ctx.allocate::<C64>(product(&[size, size])?)?;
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
        model.exchange_madelung = integrals.exchange_madelung()?;
        model.orbital_indices = kept;
        model.frozen_indices = core;
        Ok(model)
    }
}
