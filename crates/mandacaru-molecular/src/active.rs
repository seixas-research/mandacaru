//! Integral-direct orbital selection and frozen-natural-orbital Hamiltonians.
use super::double_factorized::{DoubleFactorized, Replay, Representation};
use super::two_body::{TwoBody, TwoBodyBlocking, SKIPPED_BOUND};
use super::{
    correlation, frame, invalid, local_correlation, scf, transform, MeanField, MolecularIntegrals,
};
use crate::real::MolecularReal;
use mandacaru_math::{linalg::real_eigen, product, raised_tolerance, Result};
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;
use num_complex::Complex;
use serde_json::Value;
use std::sync::Arc;

/// The multiples of the rounding unit of the scalar that the occupation and imaginary-part
/// tolerances below are never under (float64: the values as entered, whose unit is zero).
const TOLERANCE_UNITS: u32 = 64;

/// The active-space selection methods, in one place (the bibliography sweep reads them).
pub const METHODS: &[&str] = &["energy", "mp2", "dlpno-mp2"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ActiveSpaceMethod {
    Energy,
    Mp2,
    DlpnoMp2,
}

impl ActiveSpaceMethod {
    pub(super) fn parse(name: &str) -> Option<Self> {
        match name {
            "energy" => Some(Self::Energy),
            "mp2" => Some(Self::Mp2),
            "dlpno-mp2" => Some(Self::DlpnoMp2),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Energy => "energy",
            Self::Mp2 => "mp2",
            Self::DlpnoMp2 => "dlpno-mp2",
        }
    }
}

/// The number of core orbitals (doubly occupied spatial orbitals, or Kramers pairs of a spinor
/// reference) that `frozen: "auto"` freezes: the filled shells below the valence of each atom.
pub(super) fn core_orbitals<R: MolecularReal>(integrals: &MolecularIntegrals<R>) -> usize {
    if integrals.corrections.is_some() || integrals.paw_supercell.is_some() {
        return 0;
    }
    integrals
        .geometry
        .numbers()
        .iter()
        .map(|z| match z {
            0..=2 => 0,
            3..=10 => 1,
            11..=18 => 5,
            19..=36 => 9,
            37..=54 => 18,
            55..=86 => 27,
            _ => 43,
        })
        .sum()
}

pub(super) fn indices(value: &Value, m: usize) -> Result<Vec<usize>> {
    let mut out = if let Some(n) = value.as_u64() {
        if n > m as u64 {
            return Err(invalid("orbital count exceeds the basis"));
        }
        (0..n as usize).collect()
    } else {
        value
            .as_array()
            .ok_or_else(|| invalid("orbitals must be counts or index lists"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&i| i < m)
                    .ok_or_else(|| invalid("invalid orbital index"))
            })
            .collect::<Result<Vec<_>>>()?
    };
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// The local-correlation settings of the `pno_cutoff`, `full_domains` and `amplitude_tolerance`
/// keys of a `dlpno-mp2` specification (the defaults of [`local_correlation::Options`] for a key
/// left out); any of them with another method raises.
fn local_options(spec: &Value, method: ActiveSpaceMethod) -> Result<local_correlation::Options> {
    let mut options = local_correlation::Options::default();
    for key in ["pno_cutoff", "full_domains", "amplitude_tolerance"] {
        let value = &spec[key];
        if value.is_null() {
            continue;
        }
        if method != ActiveSpaceMethod::DlpnoMp2 {
            return Err(invalid(format!(
                "the active_space option {key:?} applies to the dlpno-mp2 method only"
            )));
        }
        let number = |what: &str, allowed: fn(f64) -> bool| {
            value
                .as_f64()
                .filter(|v| v.is_finite() && allowed(*v))
                .ok_or_else(|| invalid(format!("active-space {key} must be {what}")))
        };
        match key {
            "pno_cutoff" => options.pno_cutoff = number("a finite number >= 0", |v| v >= 0.)?,
            "amplitude_tolerance" => {
                options.amplitude_tolerance = number("a finite number > 0", |v| v > 0.)?
            }
            _ => {
                options.full_domains = value
                    .as_bool()
                    .ok_or_else(|| invalid("active-space full_domains must be a boolean"))?
            }
        }
    }
    Ok(options)
}

impl<R: MolecularReal> transform::Model<R> {
    /// The model restricted to the active space `specification` (a JSON object of the
    /// `active_space` option) chosen among the orbitals the model itself holds: the frozen core
    /// is folded into the one-body part and the constant, as [`Self::reduce`] does.
    ///
    /// A model has the integrals of its orbitals and no reference, so the selections that read
    /// one (an MP2 ranking, an occupation threshold, correlating pairs, the point-group
    /// restriction, `frozen: "auto"`, which counts the core shells of the atoms) are refused by
    /// name; what remains is the energy ordering of the model's own orbitals: `frozen` (a count
    /// or a list of doubly occupied orbitals) and `orbitals` (a count, taken after the frozen
    /// ones, a list, or a count of `occupied` and `virtual` orbitals).
    pub fn with_active_space(
        &self,
        ctx: &mandacaru_math::Context,
        specification: &str,
    ) -> Result<Self> {
        let spec: Value =
            serde_json::from_str(specification).map_err(|e| invalid(e.to_string()))?;
        let object = spec
            .as_object()
            .ok_or_else(|| invalid("active_space must be an object"))?;
        for key in object.keys() {
            match key.as_str() {
                "frozen" | "orbitals" => {}
                "method" if spec["method"].as_str() == Some("energy") => {}
                other => {
                    return Err(invalid(format!(
                        "the active_space option {other:?} selects orbitals from a reference \
                         calculation, which a supplied native model does not hold: give \
                         'frozen' and 'orbitals' (counts or index lists) of the model's own \
                         orbitals"
                    )))
                }
            }
        }
        let m = self.m;
        let occupied = self.particles[0].max(self.particles[1]);
        let doubly = self.particles[0].min(self.particles[1]);
        let mut frozen = match &spec["frozen"] {
            Value::Null => vec![],
            Value::String(_) => {
                return Err(invalid(
                    "frozen: 'auto' counts the core shells of the atoms of a geometry; give a \
                     count or an index list to a supplied native model",
                ))
            }
            value => indices(value, m)?,
        };
        if frozen.iter().any(|&i| i >= doubly) {
            return Err(invalid("frozen orbitals must be doubly occupied"));
        }
        let candidates: Vec<usize> = (0..m).filter(|i| !frozen.contains(i)).collect();
        let active = match &spec["orbitals"] {
            Value::Null => candidates,
            Value::Array(_) => indices(&spec["orbitals"], m)?,
            Value::Object(counts) => {
                if counts
                    .keys()
                    .any(|k| !["occupied", "virtual"].contains(&k.as_str()))
                {
                    return Err(invalid("orbital counts accept occupied and virtual"));
                }
                let available = doubly - frozen.len();
                let get = |key: &str, default: usize| -> Result<usize> {
                    counts.get(key).map_or(Ok(default), |v| {
                        v.as_u64()
                            .and_then(|i| usize::try_from(i).ok())
                            .filter(|&i| i <= default)
                            .ok_or_else(|| invalid("active count exceeds available orbitals"))
                    })
                };
                let keep = get("occupied", available)?;
                let virtuals = get("virtual", m - occupied)?;
                let extra: Vec<usize> = (0..doubly)
                    .filter(|i| !frozen.contains(i))
                    .take(available - keep)
                    .collect();
                frozen.extend(extra);
                frozen.sort_unstable();
                (0..occupied + virtuals)
                    .filter(|i| !frozen.contains(i))
                    .collect()
            }
            value => {
                let n = value
                    .as_u64()
                    .filter(|&n| n > 0 && n <= candidates.len() as u64)
                    .ok_or_else(|| invalid("active count exceeds remaining orbitals or is zero"))?;
                candidates[..n as usize].to_vec()
            }
        };
        self.reduce(ctx, &frozen, &active)
    }
}

impl<R: MolecularReal> MeanField<R> {
    /// Put the clusters of the natural-orbital `rotation` (columns over the model orbitals)
    /// that lie inside one `domain` of orbital indices into the deterministic frame of
    /// [`frame::fix_cluster_gauge`]; their labels are the natural `occupations`. The
    /// moments are those of the orbitals `model_orbitals * rotation`.
    fn fix_rotation_frame(
        &self,
        integrals: &MolecularIntegrals<R>,
        rotation: &mut DMatrix<Complex<R>>,
        occupations: &[R],
        domain: Vec<usize>,
    ) -> Result<()> {
        let basis = self.model_orbitals.map(|v| v.re);
        let mut lab = frame::lab_moments(integrals);
        let mut in_model_frame =
            |block: &DMatrix<R>, operators: bool| lab(&(&basis * block), operators);
        if !integrals.is_supercell() {
            frame::fix_cluster_gauge(rotation, occupations, &[domain], &mut in_model_frame)?;
            return Ok(());
        }
        // A supercell, as `fix_frame`: one cluster at a time, nothing outside a cluster touched,
        // and a cluster no operator separates left as the eigensolver returned it.
        for cluster in frame::clusters(occupations, &[domain])? {
            match frame::fix_cluster_gauge(rotation, occupations, &[cluster], &mut in_model_frame) {
                Ok(_) | Err(mandacaru_math::Error::Unsupported(_)) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    /// Build only the selected four-index tensor. MP2 first requests an oovv
    /// block from Coulomb factors, never a full source-MO tensor.
    pub fn active_model(
        &self,
        integrals: &MolecularIntegrals<R>,
        specification: &str,
    ) -> Result<transform::Model<R>> {
        self.active_model_with(integrals, specification, Representation::Dense)
    }
    /// [`Self::active_model`] with its two-body part in `representation`; the double-factorized
    /// one rotates the two-electron factors into the active orbitals and never forms the
    /// tensor.
    pub fn active_model_with(
        &self,
        integrals: &MolecularIntegrals<R>,
        specification: &str,
        representation: Representation,
    ) -> Result<transform::Model<R>> {
        self.active_model_planned(integrals, specification, representation, None)
    }
    /// The double-factorized active model of `integrals` with the truncation and the kept counts
    /// of `plan`, a model of the same active space at another geometry: the replay of a finite
    /// difference of the truncated energy, as
    /// [`MolecularIntegrals::at_geometry_with_fixed_pivots`] replays the Coulomb pivots.
    pub fn active_model_replaying(
        &self,
        integrals: &MolecularIntegrals<R>,
        specification: &str,
        plan: &Replay,
    ) -> Result<transform::Model<R>> {
        self.active_model_planned(
            integrals,
            specification,
            Representation::DoubleFactorized {
                truncation: plan.truncation,
            },
            Some(&plan.kept),
        )
    }
    fn active_model_planned(
        &self,
        integrals: &MolecularIntegrals<R>,
        specification: &str,
        representation: Representation,
        replay: Option<&[usize]>,
    ) -> Result<transform::Model<R>> {
        integrals.require_hartree_fock_core()?;
        self.require_frame()?;
        let spec: Value =
            serde_json::from_str(specification).map_err(|e| invalid(e.to_string()))?;
        let object = spec
            .as_object()
            .ok_or_else(|| invalid("active_space must be an object"))?;
        if object.keys().any(|k| {
            ![
                "method",
                "orbitals",
                "threshold",
                "frozen",
                "symmetry",
                "correlating_pairs",
                "pno_cutoff",
                "full_domains",
                "amplitude_tolerance",
            ]
            .contains(&k.as_str())
        }) {
            return Err(invalid("unknown active_space option"));
        }
        if self.method == SpinRep::Spinor {
            return self.active_spinor_model(integrals, &spec, representation, replay);
        }
        let tolerance = raised_tolerance::<R>(1e-10, TOLERANCE_UNITS);
        let pairs = match &spec["correlating_pairs"] {
            Value::Null => false,
            Value::Bool(b) => *b,
            _ => return Err(invalid("active-space correlating_pairs must be a boolean")),
        };
        let symmetry = spec["symmetry"].as_bool().unwrap_or(false);
        if !spec["symmetry"].is_null() && spec["symmetry"].as_bool().is_none() {
            return Err(invalid("active-space symmetry must be a boolean"));
        }
        let method_name = if spec["method"].is_null() {
            "energy"
        } else {
            spec["method"]
                .as_str()
                .ok_or_else(|| invalid("active-space method must be a string"))?
        };
        let Some(method) = ActiveSpaceMethod::parse(method_name) else {
            return Err(invalid(format!(
                "unknown active-space method {method_name:?}; expected 'energy', 'mp2' or 'dlpno-mp2'"
            )));
        };
        if method != ActiveSpaceMethod::Energy {
            self.require_determinant("MP2 active-space selection")?;
        }
        if pairs {
            self.require_determinant("correlating_pairs active-space selection")?;
        }
        let local = local_options(&spec, method)?;
        if !self.converged {
            return Err(invalid(
                "active spaces require a converged mean-field state",
            ));
        }
        let open_shell = self.method == SpinRep::Unrestricted;
        let m = integrals.m();
        let (occupied, doubly) = if self.is_ensemble() && self.method != SpinRep::Spinor {
            if open_shell {
                (
                    self.natural_occupations
                        .iter()
                        .filter(|&&n| n > tolerance)
                        .count(),
                    self.natural_occupations
                        .iter()
                        .filter(|&&n| n >= R::constant(2.) - tolerance)
                        .count(),
                )
            } else {
                let occ = &self.occupations[0];
                (
                    occ.iter().filter(|&&f| f > tolerance).count(),
                    occ.iter().filter(|&&f| f >= R::ONE - tolerance).count(),
                )
            }
        } else {
            (
                self.particles[0].max(self.particles[1]),
                self.particles[0].min(self.particles[1]),
            )
        };
        let mut frozen = match &spec["frozen"] {
            Value::Null => vec![],
            Value::String(s) if s == "auto" => (0..core_orbitals(integrals)).collect(),
            value => indices(value, m)?,
        };
        if frozen.iter().any(|&i| i >= doubly) {
            return Err(invalid("frozen orbitals must be doubly occupied"));
        }
        // The requested core: never paired (it is not a bonding orbital), unlike an occupied
        // orbital a count or a threshold freezes below.
        let core = frozen.clone();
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
        let ctx = &integrals.context;
        let _workspace = ctx.reserve(product(&[m, m, 16, 16])?)?;
        let eri = R::whole_eri(integrals)?;
        let mut rotation = DMatrix::<Complex<R>>::identity(m, m);
        let mut occupations: Vec<R> = vec![];
        let mut correlation_energy = None;
        let mut occupied_density = None;
        let mut selection = None;
        if method != ActiveSpaceMethod::Energy {
            if occupied == 0 || occupied == m {
                return Err(invalid("MP2 selection needs occupied and virtual orbitals"));
            }
            let c = &self.model_orbitals;
            if c.iter().any(|v| v.im.mag() > tolerance) {
                return Err(invalid("MP2 selection requires real reference orbitals"));
            }
            let mp2 = if method == ActiveSpaceMethod::DlpnoMp2 {
                let mp2 = local_correlation::calculate(integrals, self, &frozen, &local)?.mp2;
                selection = Some(local_correlation::Selection {
                    options: local,
                    frozen_core: frozen.len(),
                    frozen: frozen.clone(),
                });
                mp2
            } else if open_shell {
                correlation::open_shell_natural_orbitals(
                    integrals,
                    c,
                    self.particles[0],
                    self.particles[1],
                )?
            } else {
                let co = c.columns(0, occupied).into_owned();
                let cv = c.columns(occupied, m - occupied).into_owned();
                let block = transform::four(ctx, &eri, [&co, &co, &cv, &cv])?;
                if block.as_slice().iter().any(|v| v.im.mag() > tolerance) {
                    return Err(invalid("MP2 selection requires real integrals"));
                }
                let mut real = ctx.allocate::<R>(block.as_slice().len())?;
                for (out, value) in real.as_mut_slice().iter_mut().zip(block.as_slice()) {
                    *out = value.re;
                }
                let canonical: Vec<R> = (0..m * m)
                    .map(|i| if i / m == i % m { R::ONE } else { R::ZERO })
                    .collect();
                correlation::from_block(
                    ctx,
                    real.as_slice(),
                    &correlation::denominator_levels(
                        &self.energies[0],
                        occupied,
                        R::constant(integrals.exchange_madelung()?),
                    ),
                    occupied,
                    &canonical,
                )?
            };
            rotation = DMatrix::from_fn(m, m, |i, j| {
                Complex::new(mp2.rotation.as_slice()[i * m + j], R::ZERO)
            });
            occupations.extend_from_slice(mp2.occupied_occupations.as_slice());
            occupations.extend_from_slice(mp2.virtual_occupations.as_slice());
            // The virtual natural orbitals are arbitrary inside a degenerate occupation: fix
            // their frame before anything (the threshold, the partners) reads them.
            if self.frame_covered(integrals) {
                self.fix_rotation_frame(
                    integrals,
                    &mut rotation,
                    &occupations,
                    (occupied..m).collect(),
                )?;
            }
            correlation_energy = Some(mp2.correlation_energy);
            occupied_density = Some(mp2.occupied_density);
            if let Some(t) = threshold {
                for (i, &n) in occupations[..doubly].iter().enumerate() {
                    if R::constant(2.) - n < R::constant(t) && !frozen.contains(&i) {
                        frozen.push(i);
                    }
                }
                frozen.sort_unstable();
            }
        }
        let candidates: Vec<_> = (0..m).filter(|i| !frozen.contains(i)).collect();
        let mut active = if spec["orbitals"].is_null() {
            candidates
        } else if spec["orbitals"].is_array() {
            indices(&spec["orbitals"], m)?
        } else if let Some(n) = spec["orbitals"].as_u64() {
            if n == 0 || n > candidates.len() as u64 {
                return Err(invalid(
                    "active count exceeds remaining orbitals or is zero",
                ));
            }
            candidates[..n as usize].to_vec()
        } else if let Some(counts) = spec["orbitals"].as_object() {
            if counts
                .keys()
                .any(|k| !["occupied", "virtual"].contains(&k.as_str()))
            {
                return Err(invalid("orbital counts accept occupied and virtual"));
            }
            let available = doubly - frozen.len();
            let get = |key: &str, default: usize| -> Result<usize> {
                counts.get(key).map_or(Ok(default), |v| {
                    v.as_u64()
                        .and_then(|i| usize::try_from(i).ok())
                        .filter(|&i| i <= default)
                        .ok_or_else(|| invalid("active count exceeds available orbitals"))
                })
            };
            let keep = get("occupied", available)?;
            let virtuals = get("virtual", m - occupied)?;
            let extra: Vec<_> = (0..doubly)
                .filter(|i| !frozen.contains(i))
                .take(available - keep)
                .collect();
            frozen.extend(extra);
            frozen.sort_unstable();
            (0..occupied + virtuals)
                .filter(|i| !frozen.contains(i))
                .collect()
        } else {
            return Err(invalid("invalid active orbital selection"));
        };
        if let Some(t) = threshold.filter(|_| !symmetry) {
            active.retain(|&i| i < occupied || occupations[i] >= R::constant(t));
        }
        if let Some(setup) = &integrals.paw_setup {
            mandacaru_basis::diffuse::refuse_energy_ranking(
                method.name(),
                setup.diffuse_functions(),
                m - occupied,
                active.iter().filter(|&&i| i >= occupied).count(),
            )?;
        }
        let mut required_partners = Vec::new();
        if pairs {
            let paired: Vec<usize> = (0..doubly).filter(|i| !core.contains(i)).collect();
            let partners = correlating_partners(
                integrals,
                &(&self.model_orbitals * &rotation),
                &self.particles,
                &paired,
                &(occupied..m).collect::<Vec<_>>(),
            )?;
            let required: Vec<usize> = partners
                .iter()
                .filter(|(i, _)| !frozen.contains(i))
                .map(|&(_, a)| a)
                .collect();
            required_partners = required.clone();
            if spec["orbitals"].is_array() {
                // An explicit list is the user's choice: checked, not changed.
                let missing: Vec<_> = partners
                    .iter()
                    .filter(|(i, a)| !frozen.contains(i) && !active.contains(a))
                    .collect();
                if !missing.is_empty() {
                    return Err(invalid(format!(
                        "the active_space 'orbitals' list leaves out the correlating partner of \
                         an active occupied orbital (occupied, virtual): {missing:?}; add those \
                         virtual orbitals or drop 'correlating_pairs'"
                    )));
                }
            } else if !spec["orbitals"].is_null() || threshold.is_some() {
                let barred: Vec<usize> = partners
                    .iter()
                    .filter(|(i, _)| frozen.contains(i))
                    .map(|&(_, a)| a)
                    .collect();
                // The register keeps the virtual count it asked for (no cap for a threshold
                // alone): the required partners first, then the rest in rank order.
                let current: Vec<usize> =
                    active.iter().copied().filter(|&i| i >= occupied).collect();
                let cap = (!spec["orbitals"].is_null()).then_some(current.len());
                if cap.is_some_and(|c| required.len() > c) {
                    return Err(invalid(format!(
                        "the active space asks for {} virtual orbitals and its active occupied \
                         orbitals need {} correlating partners; enlarge it or drop \
                         'correlating_pairs'",
                        current.len(),
                        required.len()
                    )));
                }
                let mut chosen = required.clone();
                for a in occupied..m {
                    if cap.is_some_and(|c| chosen.len() >= c) {
                        break;
                    }
                    if chosen.contains(&a)
                        || barred.contains(&a)
                        || threshold.is_some_and(|t| occupations[a] < R::constant(t))
                    {
                        continue;
                    }
                    chosen.push(a);
                }
                active.retain(|&i| i < occupied);
                active.extend(chosen);
                active.sort_unstable();
            }
        }
        if active.is_empty()
            || active.iter().any(|i| frozen.contains(i))
            || (0..occupied).any(|i| !frozen.contains(&i) && !active.contains(&i))
        {
            return Err(invalid(
                "occupied orbitals must be frozen or active, and the active space must be nonempty",
            ));
        }
        if let Some(density) = occupied_density {
            let keep: Vec<_> = (0..doubly).filter(|i| !frozen.contains(i)).collect();
            if !keep.is_empty() {
                // The occupied block of the MP2 density, `occupied` rows (equal to `doubly` for
                // a closed shell); only the active doubly occupied orbitals mix, which keeps
                // the reference determinant.
                let d = DMatrix::from_fn(keep.len(), keep.len(), |i, j| {
                    density.as_slice()[keep[i] * occupied + keep[j]]
                });
                let (values, vectors) = real_eigen(d)?;
                for (j, &target) in keep.iter().enumerate() {
                    occupations[target] = values[keep.len() - 1 - j];
                    for (i, &source) in keep.iter().enumerate() {
                        rotation[(source, target)] =
                            Complex::new(vectors[(i, keep.len() - 1 - j)], R::ZERO);
                    }
                }
                // Likewise the occupied natural orbitals of a degenerate density block.
                if self.frame_covered(integrals) {
                    self.fix_rotation_frame(integrals, &mut rotation, &occupations, keep.clone())?;
                }
            }
        }
        let mut symmetry_sets = Vec::new();
        let mut orbital_irreps = None;
        if symmetry {
            let symmetry = super::symmetry::orbitals(integrals, self, &rotation)?;
            active = symmetry.select(
                occupied,
                doubly,
                &frozen,
                &active,
                &occupations,
                threshold,
                &required_partners,
            )?;
            symmetry_sets = symmetry.sets.clone();
            // The irreps are data about the selection, never an input to it. Operations that are
            // not a group (`Error::Unsupported`) make the record `OrbitalIrreps::unavailable`,
            // carrying the reason, so the selection goes on without irreps (the group search is
            // the one place on this path that raises `Unsupported`). Any other error (a
            // memory budget the representations do not fit, an invalid input) is real and
            // propagates through `?`: a failure is never swallowed into a missing record.
            orbital_irreps =
                super::irreps::OrbitalIrreps::of_molecule(integrals, self, &rotation, &symmetry)?
                    .map(Arc::new);
            if active.is_empty() {
                return Err(invalid(
                    "symmetry and occupation thresholds leave an empty active space",
                ));
            }
        }
        let selected = DMatrix::from_fn(m, active.len(), |i, j| rotation[(i, active[j])]);
        let c = &self.model_orbitals * selected;
        let two = Complex::new(R::constant(2.), R::ZERO);
        let h = DMatrix::from_fn(m, m, |i, j| {
            Complex::new(integrals.one.as_slice()[i * m + j], R::ZERO)
        });
        let mut effective = h.clone();
        let mut constant = integrals.nuclear;
        if !frozen.is_empty() {
            let core =
                DMatrix::from_fn(m, frozen.len(), |i, j| self.model_orbitals[(i, frozen[j])]);
            let density = &core * core.adjoint();
            let (j, k) = scf::jk(&eri, m, &density);
            let potential = j * two - k;
            constant += (density.clone() * (h * two + &potential)).trace().re;
            effective += potential;
        }
        let n = active.len();
        let h = c.adjoint() * effective * &c;
        let mut one = ctx.allocate::<Complex<R>>(product(&[n, n])?)?;
        for i in 0..n {
            for j in 0..n {
                one.as_mut_slice()[i * n + j] = h[(i, j)];
            }
        }
        let particles = [
            self.particles[0] - frozen.len(),
            self.particles[1] - frozen.len(),
        ];
        let mut blocking = None;
        let mut model = match representation {
            Representation::Dense => {
                let (two, record) =
                    two_body_tensor(ctx, &eri, &c, orbital_irreps.as_deref(), &active)?;
                blocking = record;
                transform::Model::with_two(ctx, n, particles, one, two, constant, false)?
            }
            Representation::DoubleFactorized { truncation } => {
                let factorized = DoubleFactorized::from_eri(ctx, &eri, &c, truncation, replay)?;
                transform::Model::double_factorized(ctx, particles, one, factorized, constant)?
            }
        };
        model.frame_adapted = self.frame_adapted;
        model.two_body_blocking = blocking;
        model.orbital_indices = active;
        model.frozen_indices = frozen;
        model.exchange_madelung = R::constant(integrals.exchange_madelung()?);
        model.orbital_symmetry_sets = symmetry_sets;
        if let Some(irreps) = orbital_irreps {
            model.crystal_point_symmetry = irreps.point_symmetry(&model.orbital_indices, &model)?;
            model.orbital_irreps = Some(irreps);
        }
        if let Some(energy) = correlation_energy {
            model.orbital_rotation = Some(Arc::new(transform::OrbitalRotation {
                matrix: rotation,
                occupations,
                correlation_energy: energy,
                local: selection,
                _memory: ctx.reserve(
                    product(&[m, m, 16])?
                        .checked_add(product(&[m, 8])?)
                        .ok_or(mandacaru_math::Error::Overflow)?,
                )?,
            }));
        }
        Ok(model)
    }
}

/// The two-body tensor of the active orbitals `c` (source orbitals `active`), and what was done
/// about storing it per point-group irrep. With `irreps` (the selection was made with `symmetry`
/// on) the tensor keeps only the elements whose four orbital irreps multiply to the totally
/// symmetric one ([`transform::two_electron_blocked`]) when the irreps select it
/// ([`super::irreps::OrbitalIrreps::blocks`]) and a sample of the elements it leaves out is
/// below [`SKIPPED_BOUND`]. Otherwise it is the whole packed tensor and the record says why: a
/// tensor is never cut on a symmetry the integrals were not measured to have. Without `irreps`
/// nothing is asked and nothing is recorded.
fn two_body_tensor<R: MolecularReal>(
    ctx: &mandacaru_math::Context,
    eri: &super::integrals::Eri<R>,
    c: &DMatrix<Complex<R>>,
    irreps: Option<&super::irreps::OrbitalIrreps>,
    active: &[usize],
) -> Result<(TwoBody<R>, Option<TwoBodyBlocking>)> {
    let Some(irreps) = irreps else {
        return Ok((transform::two_electron(ctx, eri, c)?, None));
    };
    let whole = |reason: String| -> Result<(TwoBody<R>, Option<TwoBodyBlocking>)> {
        Ok((
            transform::two_electron(ctx, eri, c)?,
            Some(TwoBodyBlocking::Whole(reason)),
        ))
    };
    let rule = match irreps.blocks(active) {
        Ok(rule) => rule,
        Err(reason) => return whole(reason),
    };
    match transform::two_electron_blocked(ctx, eri, c, &rule) {
        Ok((two, cut)) if cut.largest_skipped <= SKIPPED_BOUND => {
            Ok((two, Some(TwoBodyBlocking::Blocked(cut))))
        }
        Ok((two, cut)) => {
            drop(two);
            let measured = if cut.exhaustive {
                format!("the {} elements the irreps forbid reach", cut.sampled)
            } else {
                format!(
                    "a sample of {} elements the irreps forbid reaches",
                    cut.sampled
                )
            };
            whole(format!(
                "{measured} {:.1e} Ha, above {:.0e} Ha: the integrals do not have the \
                 symmetry of the orbitals",
                cut.largest_skipped, SKIPPED_BOUND
            ))
        }
        Err(mandacaru_math::Error::Unsupported(reason)) => whole(reason),
        Err(error) => Err(error),
    }
}

/// The correlating partner of each occupied orbital in `occupied`: the one-to-one assignment
/// of maximum total weight `|<ii|aa>| / (F_aa - F_ii)` over the `virtuals` (an exchange-type
/// integral, large when `i` and `a` share a region of space with a node between them, over the
/// energy the pair excitation `i^2 -> a^2` costs). `orbitals` are the selection's orbitals
/// (columns over the orthonormal basis); `F` is the Fock operator of the reference occupations
/// (2, 1 or 0 per orbital, the open shell's singly occupied orbitals 1).
pub fn correlating_partners<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    orbitals: &DMatrix<Complex<R>>,
    particles: &[usize; 2],
    occupied: &[usize],
    virtuals: &[usize],
) -> Result<Vec<(usize, usize)>> {
    if occupied.is_empty() || virtuals.is_empty() {
        return Ok(vec![]);
    }
    let ctx = &integrals.context;
    let m = integrals.m();
    let eri = R::whole_eri(integrals)?;
    let (high, low) = (
        particles[0].max(particles[1]),
        particles[0].min(particles[1]),
    );
    let mut density = DMatrix::<Complex<R>>::zeros(m, m);
    for p in 0..high {
        let weight = if p < low { 2. } else { 1. };
        let c = orbitals.column(p);
        density += c * c.adjoint() * Complex::new(R::constant(weight), R::ZERO);
    }
    let (j, k) = scf::jk(&eri, m, &density);
    let h = DMatrix::from_fn(m, m, |i, j| {
        Complex::new(integrals.one.as_slice()[i * m + j], R::ZERO)
    });
    let fock = h + j - k * Complex::new(R::constant(0.5), R::ZERO);
    let diagonal =
        |p: usize| (orbitals.column(p).adjoint() * &fock * orbitals.column(p))[(0, 0)].re;
    let co = DMatrix::from_fn(m, occupied.len(), |r, c| orbitals[(r, occupied[c])]);
    let cv = DMatrix::from_fn(m, virtuals.len(), |r, c| orbitals[(r, virtuals[c])]);
    let (no, nv) = (occupied.len(), virtuals.len());
    let block = transform::four(ctx, &eri, [&co, &co, &cv, &cv])?;
    let size = no.max(nv);
    let mut cost = DMatrix::<R>::zeros(size, size);
    let floor = R::constant(1e-6);
    for (r, &i) in occupied.iter().enumerate() {
        for (c, &a) in virtuals.iter().enumerate() {
            let element = block.as_slice()[((r * no + r) * nv + c) * nv + c];
            let exchange = element.re.hyp(element.im);
            let gap = R::larger(diagonal(a) - diagonal(i), floor);
            cost[(r, c)] = -exchange / gap;
        }
    }
    let assigned = mandacaru_math::assignment::minimum(ctx, &cost)?;
    let mut pairs: Vec<(usize, usize)> = (0..no)
        .filter(|&r| assigned[r] < nv)
        .map(|r| (occupied[r], virtuals[assigned[r]]))
        .collect();
    pairs.sort_unstable();
    Ok(pairs)
}
