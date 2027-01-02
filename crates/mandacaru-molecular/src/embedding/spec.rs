//! The `embedding` option of a calculation: its JSON form, its validation, and the whole
//! pipeline from a converged Kohn-Sham reference to the model a quantum solver takes.
//!
//! ```text
//! {"active_atoms": [0, 1, 2],          // or "active_basis_functions": [...] (exactly one)
//!  "xc": "lda",                        // the functional of the environment (and of the DFT reference)
//!  "reference": "auto",                // "rks", "uks", "roks"
//!  "localization": "pipek-mezey",      // or "spade" (cut at the largest singular-value gap)
//!  "population": "lowdin", "threshold": 0.5,
//!  "spade_orbitals": null,             // SPADE: orbitals of A, one count per shell (or one number)
//!  "spade_electrons": null,            // SPADE: electrons of A (whole orbitals), instead
//!  "frozen": 0, "active_orbitals": null}
//! ```
use super::hamiltonian::{ActiveOptions, EmbeddedActiveSpace, EmbeddedHamiltonian};
use super::localize::{Population, LOCALIZERS, UNAVAILABLE};
use super::operators::ProjectorKind;
use super::partition::{Region, Selection};
use super::{Embedding, EmbeddingOptions, Reference};
use crate::real::MolecularReal;
use crate::transform::Model;
use crate::{invalid, MeanField, MolecularIntegrals, ScfOptions};
use mandacaru_math::{product, Result};
use mandacaru_models::spin::SpinRep;
use serde_json::{json, Value};

/// The spin representation of the environment's Kohn-Sham reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceKind {
    /// Restricted when the alpha and beta electrons are equal and the run is not unrestricted,
    /// unrestricted otherwise.
    Auto,
    Rks,
    Uks,
    Roks,
}

impl ReferenceKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Rks => "rks",
            Self::Uks => "uks",
            Self::Roks => "roks",
        }
    }
    /// The kind to run for `particles` and an `unrestricted` request.
    pub fn resolve(self, particles: [usize; 2], unrestricted: bool) -> Result<Self> {
        match self {
            Self::Auto if particles[0] == particles[1] && !unrestricted => Ok(Self::Rks),
            Self::Auto => Ok(Self::Uks),
            Self::Rks if particles[0] != particles[1] => Err(invalid(
                "reference \"rks\" needs equal alpha and beta electrons: use \"roks\" or \"uks\"",
            )),
            other => Ok(other),
        }
    }
}

/// A validated `embedding` option.
#[derive(Clone, Debug)]
pub struct EmbeddingSpec {
    pub xc: String,
    pub reference: ReferenceKind,
    pub options: EmbeddingOptions,
    pub active: ActiveOptions,
    /// The Wannier request of `"localization": "mlwf"`: `{"centers": [[x, y, z], ...]}` in
    /// Angstrom (one s trial per occupied band), or that per channel under `"alpha"` and `"beta"`;
    /// optionally `"windows"`: `{"outer": [lo, hi], "frozen": [lo, hi]}` in eV, which disentangle a
    /// channel whose outer window holds more bands than it has occupied ones.
    pub wannier: Option<Value>,
    /// Optional `RI-MP2` or `DLPNO-MP2` active-space compression inside embedded subsystem A.
    pub active_space: Option<EmbeddedActiveSpace>,
    /// Raw JSON of `active_space` preserved for `describe()` round-tripping.
    pub active_space_raw: Option<Value>,
}

const KEYS: &[&str] = &[
    "active_atoms",
    "active_basis_functions",
    "xc",
    "reference",
    "localization",
    "population",
    "threshold",
    "spade_orbitals",
    "spade_electrons",
    "wannier",
    "frozen",
    "active_orbitals",
    "active_space",
    "buffer",
    "projector",
    "level_shift",
];

fn parse_embedded_active_space(value: &Value) -> Result<EmbeddedActiveSpace> {
    let obj = value
        .as_object()
        .ok_or_else(|| invalid("embedding active_space must be a mapping"))?;
    let allowed = [
        "method",
        "threshold",
        "occ_min",
        "occ_max",
        "max_active_orbitals",
        "max_qubits",
        "ranking",
        "pno_cutoff",
        "t_cut_pno",
        "pair_cutoff",
        "t_cut_pairs",
        "semicanonical",
        "frozen",
        "orbitals",
        "localization",
    ];
    if let Some(bad) = obj.keys().find(|k| !allowed.contains(&k.as_str())) {
        return Err(invalid(format!(
            "unknown embedding active_space key {bad:?}"
        )));
    }
    let method_raw = obj
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("ri-mp2");
    let method = match method_raw {
        "ri-mp2" | "ri_mp2" => "ri-mp2".to_string(),
        "dlpno-mp2" | "dlpno_mp2" => "dlpno-mp2".to_string(),
        other => {
            return Err(invalid(format!(
                "embedding active_space method must be 'ri-mp2' or 'dlpno-mp2', got {other:?}"
            )))
        }
    };
    let occ_window = match obj.get("threshold").unwrap_or(&Value::Null) {
        Value::Null | Value::Bool(false) => {
            let lo = obj.get("occ_min").and_then(Value::as_f64);
            let hi = obj.get("occ_max").and_then(Value::as_f64);
            match (lo, hi) {
                (None, None) => None,
                (lo, hi) => {
                    let a = lo.unwrap_or(0.02);
                    let b = hi.unwrap_or(1.98);
                    if !(a.is_finite() && b.is_finite() && a > 0. && b < 2. && a < b) {
                        return Err(invalid(
                            "embedding active_space occ_min/occ_max must satisfy 0 < occ_min < occ_max < 2",
                        ));
                    }
                    Some((a, b))
                }
            }
        }
        Value::Bool(true) => Some((0.02, 1.98)),
        Value::Array(arr) if arr.len() == 2 => {
            let a = arr[0]
                .as_f64()
                .ok_or_else(|| invalid("embedding active_space threshold pair must be numbers"))?;
            let b = arr[1]
                .as_f64()
                .ok_or_else(|| invalid("embedding active_space threshold pair must be numbers"))?;
            if !(a.is_finite() && b.is_finite() && a > 0. && b < 2. && a < b) {
                return Err(invalid(
                    "embedding active_space threshold must satisfy 0 < occ_min < occ_max < 2",
                ));
            }
            Some((a, b))
        }
        v => {
            let t = v
                .as_f64()
                .filter(|x| x.is_finite() && *x > 0. && *x < 2.)
                .ok_or_else(|| invalid("embedding active_space threshold must lie in (0, 2)"))?;
            Some((t, 2. - t))
        }
    };
    let from_orb = obj
        .get("max_active_orbitals")
        .or_else(|| obj.get("orbitals"))
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x >= 2)
                .ok_or_else(|| {
                    invalid("embedding active_space max_active_orbitals must be an integer >= 2")
                })
        })
        .transpose()?;
    let from_qubits = obj
        .get("max_qubits")
        .filter(|v| !v.is_null())
        .map(|v| {
            v.as_u64()
                .and_then(|x| usize::try_from(x).ok())
                .filter(|&x| x >= 4)
                .ok_or_else(|| invalid("embedding active_space max_qubits must be an integer >= 4"))
                .map(|q| q / 2)
        })
        .transpose()?;
    let max_active_orbitals = match (from_orb, from_qubits) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let ranking = match obj.get("ranking").unwrap_or(&Value::Null) {
        Value::Null => "occupation".to_string(),
        Value::String(s) if s == "occupation" || s == "entropy" => s.clone(),
        _ => {
            return Err(invalid(
                "embedding active_space ranking must be 'occupation' or 'entropy'",
            ))
        }
    };
    let pno_cutoff = obj
        .get("pno_cutoff")
        .or_else(|| obj.get("t_cut_pno"))
        .and_then(Value::as_f64)
        .unwrap_or(1e-7);
    let pair_cutoff = obj
        .get("pair_cutoff")
        .or_else(|| obj.get("t_cut_pairs"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0);
    let semicanonical = obj
        .get("semicanonical")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(EmbeddedActiveSpace {
        method,
        occ_window,
        max_active_orbitals,
        ranking,
        pno_cutoff,
        pair_cutoff,
        semicanonical,
    })
}

/// The `wannier` option checked: `centers` (a restricted reference) or `alpha` and `beta` (each a
/// mapping with its `centers`), each a nonempty list of three-vectors in Angstrom; `windows`
/// (optional): `outer` and optionally `frozen`, ordered energy pairs in eV; nothing else.
fn check_wannier(value: &Value) -> Result<Value> {
    let map = value
        .as_object()
        .ok_or_else(|| invalid("embedding wannier must be a mapping"))?;
    if let Some(key) = map
        .keys()
        .find(|k| !["centers", "alpha", "beta", "windows"].contains(&k.as_str()))
    {
        return Err(invalid(format!(
            "unknown embedding wannier key {key:?}; the keys are centers, alpha, beta and windows"
        )));
    }
    let list = |centers: &Value| -> Result<()> {
        let centers = centers
            .as_array()
            .filter(|c| !c.is_empty())
            .ok_or_else(|| invalid("embedding wannier needs a nonempty list of centers"))?;
        for center in centers {
            let ok = center
                .as_array()
                .is_some_and(|v| v.len() == 3 && v.iter().all(|x| x.as_f64().is_some()));
            if !ok {
                return Err(invalid(
                    "each embedding wannier center is three numbers (Angstrom)",
                ));
            }
        }
        Ok(())
    };
    match (map.get("centers"), map.get("alpha"), map.get("beta")) {
        (Some(centers), None, None) => list(centers)?,
        (None, Some(alpha), Some(beta)) => {
            for channel in [alpha, beta] {
                let channel = channel.as_object().ok_or_else(|| {
                    invalid("embedding wannier alpha and beta are mappings with their centers")
                })?;
                if channel.keys().any(|k| k != "centers") {
                    return Err(invalid(
                        "an embedding wannier alpha or beta channel takes only its centers",
                    ));
                }
                list(channel.get("centers").unwrap_or(&Value::Null))?;
            }
        }
        _ => {
            return Err(invalid(
                "embedding wannier takes \"centers\" (a restricted reference) or both \"alpha\" \
                 and \"beta\", each with its \"centers\" (an unrestricted or open-shell one)",
            ))
        }
    }
    if let Some(windows) = map.get("windows").filter(|w| !w.is_null()) {
        let windows = windows
            .as_object()
            .filter(|w| w.keys().all(|k| k == "outer" || k == "frozen"))
            .ok_or_else(|| invalid("embedding wannier windows take outer and frozen"))?;
        let pair = |name: &str| -> Result<Option<[f64; 2]>> {
            match windows.get(name).filter(|v| !v.is_null()) {
                None => Ok(None),
                Some(v) => {
                    let p = v
                        .as_array()
                        .filter(|p| p.len() == 2)
                        .and_then(|p| Some([p[0].as_f64()?, p[1].as_f64()?]))
                        .filter(|p| p[0] < p[1])
                        .ok_or_else(|| {
                            invalid(format!(
                                "the {name} window of the embedding wannier is an ordered pair of \
                                 energies in eV, low then high"
                            ))
                        })?;
                    Ok(Some(p))
                }
            }
        };
        let outer = pair("outer")?
            .ok_or_else(|| invalid("embedding wannier windows need an outer window"))?;
        if let Some(frozen) = pair("frozen")? {
            if frozen[0] < outer[0] || frozen[1] > outer[1] {
                return Err(invalid(
                    "the frozen window of the embedding wannier must lie inside the outer one",
                ));
            }
        }
    }
    Ok(value.clone())
}

fn indices(value: &Value, what: &str) -> Result<Vec<usize>> {
    value
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or_else(|| {
            invalid(format!(
                "embedding {what} must be a nonempty list of indices"
            ))
        })?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| invalid(format!("embedding {what} must be nonnegative integers")))
        })
        .collect()
}

impl EmbeddingSpec {
    pub fn parse(text: &str) -> Result<Self> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| invalid(format!("the embedding option is not valid JSON: {e}")))?;
        let map = value
            .as_object()
            .ok_or_else(|| invalid("the embedding option must be a mapping"))?;
        if let Some(key) = map.keys().find(|k| !KEYS.contains(&k.as_str())) {
            return Err(invalid(format!(
                "unknown embedding key {key:?}; the keys are {KEYS:?}"
            )));
        }
        let region = match (map.get("active_atoms"), map.get("active_basis_functions")) {
            (Some(atoms), None) => Region::Atoms(indices(atoms, "active_atoms")?),
            (None, Some(rows)) => Region::BasisFunctions(indices(rows, "active_basis_functions")?),
            _ => {
                return Err(invalid(
                    "the embedding option needs exactly one of active_atoms and \
                     active_basis_functions",
                ))
            }
        };
        let text_of = |key: &str, default: &str| -> Result<String> {
            match map.get(key) {
                None | Some(Value::Null) => Ok(default.to_string()),
                Some(Value::String(s)) => Ok(s.clone()),
                Some(_) => Err(invalid(format!("embedding {key} must be a string"))),
            }
        };
        let xc = text_of("xc", "lda")?;
        let definition = mandacaru_models::functional(&xc)?;
        if definition.double_hybrid.is_some() {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "embedding with double-hybrid functional {xc:?} is not supported (requires \
                 partitioned second-order correlation): use a semilocal, meta-GGA, or hybrid \
                 functional"
            )));
        }
        let reference = match text_of("reference", "auto")?.as_str() {
            "auto" => ReferenceKind::Auto,
            "rks" => ReferenceKind::Rks,
            "uks" => ReferenceKind::Uks,
            "roks" => ReferenceKind::Roks,
            other => {
                return Err(invalid(format!(
                    "unknown embedding reference {other:?} (auto, rks, uks or roks)"
                )))
            }
        };
        let localizer = text_of("localization", "pipek-mezey")?;
        if UNAVAILABLE.contains(&localizer.as_str()) {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "the embedding localizer {localizer:?} is not available yet; the available \
                 localizers are {LOCALIZERS:?}"
            )));
        }
        if !LOCALIZERS.contains(&localizer.as_str()) {
            return Err(invalid(format!(
                "unknown embedding localizer {localizer:?}; the available localizers are \
                 {LOCALIZERS:?}"
            )));
        }
        let population = Population::parse(&text_of("population", "lowdin")?)?;
        let threshold = match map.get("threshold") {
            None | Some(Value::Null) => 0.5,
            Some(v) => v
                .as_f64()
                .filter(|t| *t > 0. && *t < 1.)
                .ok_or_else(|| invalid("embedding threshold must lie in (0, 1)"))?,
        };
        let count = |key: &str| -> Result<Option<usize>> {
            match map.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .map(Some)
                    .ok_or_else(|| {
                        invalid(format!("embedding {key} must be a nonnegative integer"))
                    }),
            }
        };
        let selection = match (map.get("spade_orbitals"), map.get("spade_electrons")) {
            (None | Some(Value::Null), None | Some(Value::Null)) => Selection::Auto,
            (Some(a), Some(v)) if !a.is_null() && !v.is_null() => {
                return Err(invalid(
                    "give at most one of spade_orbitals and spade_electrons",
                ))
            }
            (Some(orbitals), _) if !orbitals.is_null() => {
                let number = |v: &Value| -> Result<usize> {
                    v.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| {
                            invalid("embedding spade_orbitals must be nonnegative integers")
                        })
                };
                match orbitals {
                    Value::Array(list) if !list.is_empty() => {
                        Selection::Orbitals(list.iter().map(number).collect::<Result<_>>()?)
                    }
                    Value::Array(_) => {
                        return Err(invalid("embedding spade_orbitals must not be empty"))
                    }
                    single => Selection::Orbitals(vec![number(single)?]),
                }
            }
            (_, Some(electrons)) => Selection::Electrons(
                electrons
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .filter(|&n| n > 0)
                    .ok_or_else(|| {
                        invalid("embedding spade_electrons must be a positive integer")
                    })?,
            ),
            _ => Selection::Auto,
        };
        if selection != Selection::Auto && localizer != "spade" {
            return Err(invalid(
                "spade_orbitals and spade_electrons need \"localization\": \"spade\"",
            ));
        }
        let wannier = match map.get("wannier") {
            None | Some(Value::Null) => None,
            Some(v) => Some(check_wannier(v)?),
        };
        if localizer == "mlwf" && wannier.is_none() {
            return Err(invalid(
                "\"localization\": \"mlwf\" needs \"wannier\": {\"centers\": [[x, y, z], ...]} \
                 (Angstrom, one starting s function per occupied band)",
            ));
        }
        if localizer != "mlwf" && wannier.is_some() {
            return Err(invalid("\"wannier\" needs \"localization\": \"mlwf\""));
        }
        let projector_name = text_of("projector", "huzinaga")?;
        let level_shift = match map.get("level_shift") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .ok_or_else(|| invalid("embedding level_shift must be a number (Hartree)"))?,
            ),
        };
        let projector = ProjectorKind::parse(&projector_name, level_shift)?;
        let (active_space, active_space_raw) = match map.get("active_space") {
            None | Some(Value::Null) => (None, None),
            Some(v) => (Some(parse_embedded_active_space(v)?), Some(v.clone())),
        };
        Ok(Self {
            xc,
            reference,
            wannier,
            active_space,
            active_space_raw,
            options: EmbeddingOptions {
                region,
                localizer,
                population,
                threshold,
                selection,
                projector,
            },
            active: ActiveOptions {
                frozen: count("frozen")?.unwrap_or(0),
                active_orbitals: count("active_orbitals")?,
                buffer: match map.get("buffer") {
                    None | Some(Value::Null) => None,
                    Some(v) => Some(
                        v.as_f64()
                            .filter(|r| r.is_finite() && *r > 0.)
                            .ok_or_else(|| {
                                invalid("embedding buffer is a positive radius in Angstrom")
                            })?
                            * mandacaru_math::units::ANGSTROM_TO_BOHR,
                    ),
                },
            },
        })
    }
}

impl EmbeddingSpec {
    /// The validated option with every default filled in, in the form [`Self::parse`] reads back.
    pub fn describe(&self) -> Value {
        let (region, indices) = match &self.options.region {
            Region::Atoms(atoms) => ("active_atoms", atoms),
            Region::BasisFunctions(rows) => ("active_basis_functions", rows),
        };
        json!({
            region: indices,
            "xc": self.xc,
            "reference": self.reference.name(),
            "localization": self.options.localizer,
            "population": self.options.population.name(),
            "threshold": self.options.threshold,
            "spade_orbitals": match &self.options.selection {
                Selection::Orbitals(counts) => json!(counts),
                _ => Value::Null,
            },
            "wannier": self.wannier.clone().unwrap_or(Value::Null),
            "spade_electrons": match &self.options.selection {
                Selection::Electrons(n) => json!(n),
                _ => Value::Null,
            },
            "frozen": self.active.frozen,
            "active_orbitals": self.active.active_orbitals,
            "active_space": self.active_space_raw.clone().unwrap_or(Value::Null),
            "buffer": self.active.buffer.map(|r| r * mandacaru_math::units::BOHR_TO_ANGSTROM),
            "projector": self.options.projector.name(),
            "level_shift": self.options.projector.level_shift(),
        })
    }

    /// The bibliography keys of this embedding: the projector scheme and its operator, the
    /// localizer, the populations that partition the orbitals, and an open-shell reference's
    /// Fock operator.
    pub fn citations(&self) -> Vec<&'static str> {
        let mut keys = vec!["ManbyStellaGoodpasterMiller2012"];
        if matches!(self.options.projector, ProjectorKind::Huzinaga) {
            keys.push("Huzinaga1971");
        }
        match self.options.localizer.as_str() {
            "pipek-mezey" => keys.push("Pipek1989"),
            "spade" => keys.push("ClaudinoMayhall2019"),
            "mlwf" => keys.push("Marzari1997"),
            _ => {}
        }
        keys.push(match self.options.population {
            Population::Lowdin => "Loewdin1950",
            Population::Mulliken => "Mulliken1955",
        });
        if self.reference == ReferenceKind::Roks {
            keys.push("Roothaan1960");
        }
        if let Some(as_spec) = &self.active_space {
            keys.push("Moller1934");
            keys.push("Sosa1989");
            if as_spec.method == "dlpno-mp2" {
                keys.push("Pinski2015");
                keys.push("Pulay1983");
            }
        }
        keys
    }
}

/// What the pipeline hands to the quantum solver and the run log.
pub struct EmbeddedProblem<R: MolecularReal = f64> {
    pub model: Model<R>,
    /// The same Hamiltonian with the determinant of each other configuration of a near-degenerate
    /// shell as its reference ([`Embedding::swaps`]); empty unless the open shell has one. The
    /// diagnostics' `candidates` list the primary model first, then these in order.
    pub alternatives: Vec<Model<R>>,
    pub diagnostics: Value,
    /// The total energy (Hartree) the embedded Kohn-Sham problem of A gives: the DFT-in-DFT
    /// energy, equal to the whole system's.
    pub dft_in_dft_energy: R,
}

impl<R: MolecularReal> EmbeddedHamiltonian<R> {
    /// The model with the dense two-body tensor the solvers take, in the scalar of the molecule.
    pub fn dense_model(&self, ctx: &mandacaru_math::Context) -> Result<Model<R>> {
        let source = &self.model;
        let n = if source.spinor {
            2 * source.m
        } else {
            source.m
        };
        let two = source.dense_two(ctx, "the embedded Hamiltonian")?;
        let mut one = ctx.allocate::<num_complex::Complex<R>>(product(&[n, n])?)?;
        one.as_mut_slice().copy_from_slice(source.one.as_slice());
        let mut dense = ctx.allocate::<num_complex::Complex<R>>(product(&[n, n, n, n])?)?;
        for (to, from) in dense.as_mut_slice().iter_mut().zip(two.iter()) {
            *to = *from;
        }
        Model::new(
            ctx,
            source.m,
            source.particles,
            one,
            dense,
            source.constant,
            source.spinor,
        )
    }
}

impl<R: MolecularReal> Embedding<R> {
    /// The diagnostics of the partition and the potential as the run log and the result carry
    /// them.
    pub fn diagnostics(&self, hamiltonian: &EmbeddedHamiltonian<R>, converged: bool) -> Value {
        let report = &self.partition.report;
        let potential = &self.potential;
        let orbitals: Vec<Value> = report
            .orbitals
            .iter()
            .map(|o| {
                json!({
                    "shell": o.shell,
                    "index": o.index,
                    "active_weight": o.active_weight,
                    "active": o.active,
                    "dominant_atom": o.dominant_atom,
                })
            })
            .collect();
        let h = &hamiltonian.report;
        let hermiticity = potential
            .p_b
            .iter()
            .map(|p| super::operators::hermiticity_error(p).widen())
            .fold(0f64, f64::max);
        json!({
            "functional": self.functional,
            "spin": match self.kind {
                super::SpinKind::Restricted => "rks",
                super::SpinKind::Unrestricted => "uks",
                super::SpinKind::RestrictedOpenShell => "roks",
            },
            "localizer": report.localizer,
            "threshold": report.threshold,
            "electrons_active": report.n_a,
            "electrons_environment": report.n_b,
            "sz_active": report.sz_a,
            "sz_environment": report.sz_b,
            "sz_total": report.sz_total,
            "overlap_residual": report.overlap_residual,
            "ambiguous_orbitals": report.ambiguous,
            "localization_converged": report.all_converged,
            "selection": report
                .selections
                .iter()
                .map(|s| json!({
                    "shell": s.shell,
                    "rule": s.rule,
                    "singular_values": s.singular_values,
                    "active_orbitals": s.active,
                    "gap": s.gap,
                }))
                .collect::<Vec<_>>(),
            "orbitals": orbitals,
            "projector": potential.projector.name(),
            "level_shift": potential.projector.level_shift(),
            "projector_trace_active": potential.projector_trace(&self.partition.gamma_a).widen(),
            "projector_residual": h.projector_residual.widen(),
            "projector_hermiticity": hermiticity,
            "embedded_scf_converged": converged,
            "carrier": h.carrier,
            "frozen_orbitals": h.frozen,
            "active_orbitals": h.active,
            "space_orbitals": h.space,
            "active_electrons": h.electrons,
            "energy": {
                "nuclear": h.nuclear.widen(),
                "madelung": h.madelung.widen(),
                "quadrupole": h.quadrupole.widen(),
                "environment": h.environment.widen(),
                "frozen_core": h.frozen_core.widen(),
                "reference": h.reference_energy.widen(),
                "dft_whole_electronic": potential.energy_total.widen(),
                "dft_active_electronic": potential.energy_a.widen(),
            },
            "active_space": h.active_space_summary.clone().unwrap_or(Value::Null),
        })
    }
}

impl<R: MolecularReal + mandacaru_periodic::solver::Solvable> MolecularIntegrals<R>
where
    num_complex::Complex<R>: mandacaru_math::archive::Scalar,
{
    /// The reference of `spec` from the converged Kohn-Sham state of the whole system: the state
    /// itself for a restricted or unrestricted request, the restricted open-shell state of the
    /// same electrons (a new SCF) for `roks`.
    pub fn embedding_reference(
        &self,
        state: &MeanField<R>,
        spec: &EmbeddingSpec,
        scf: &ScfOptions,
    ) -> Result<Reference<R>> {
        let unrestricted = state.method == SpinRep::Unrestricted;
        match spec.reference.resolve(state.particles, unrestricted)? {
            ReferenceKind::Roks => {
                let roks = self.restricted_open_shell(&spec.xc, state.particles, scf)?;
                Reference::from_roks(&roks)
            }
            ReferenceKind::Rks if unrestricted => Err(invalid(
                "reference \"rks\" needs the restricted Kohn-Sham state: the calculation ran \
                 unrestricted",
            )),
            ReferenceKind::Uks if !unrestricted => Err(invalid(
                "reference \"uks\" needs the unrestricted Kohn-Sham state: run the calculation \
                 with unrestricted=True",
            )),
            _ => Reference::from_mean_field(state),
        }
    }

    /// The whole pipeline: partition the occupied manifolds of the Kohn-Sham `state`, embed A in
    /// B, solve the embedded Kohn-Sham problem of A, and build the Hamiltonian of A over its
    /// active orbitals. An embedded problem that does not converge raises.
    pub fn embedded_problem(
        &self,
        state: &MeanField<R>,
        spec: &EmbeddingSpec,
        scf: &ScfOptions,
    ) -> Result<EmbeddedProblem<R>> {
        if state.functional.as_deref() != Some(spec.xc.as_str()) {
            return Err(invalid(format!(
                "the embedding names the functional {:?} but the reference was solved with {:?}",
                spec.xc, state.functional
            )));
        }
        if state.method == SpinRep::Spinor {
            let (model, diagnostics, dft_in_dft_energy, record) =
                self.embed_spinor_molecule(state, spec, scf)?;
            let mut model = model;
            model.embedded = Some(std::sync::Arc::new(super::EmbeddedResponse {
                spec: spec.clone(),
                functional: spec.xc.clone(),
                kind: super::SpinKind::Restricted,
                frozen: 0,
                channels: Vec::new(),
                spinor: Some(record),
            }));
            return Ok(EmbeddedProblem {
                model,
                alternatives: Vec::new(),
                diagnostics,
                dft_in_dft_energy,
            });
        }
        let reference = self.embedding_reference(state, spec, scf)?;
        let (embedding, partition_diagnostics) = if spec.options.localizer == "mlwf" {
            let (embedding, record) = self.embed_mlwf(state, &reference, spec, scf)?;
            (embedding, Some(record))
        } else {
            (self.embed_reference(&reference, &spec.options)?, None)
        };
        let embedded = embedding.solve_embedded(self, scf)?;
        if !embedded.converged {
            return Err(invalid(
                "the embedded Kohn-Sham problem of the active subsystem did not converge",
            ));
        }
        let hamiltonian = embedding.hamiltonian_compressed(
            self,
            &embedded,
            &spec.active,
            None,
            spec.active_space.as_ref(),
        )?;
        let record = |h: &EmbeddedHamiltonian<R>, model: &mut Model<R>| -> Result<()> {
            // Only a molecule's model carries the embedding's orbitals to its force (MP2-compressed
            // embedded spaces have no analytic orbital response yet).
            if self.atomic.is_some()
                && self.corrections.is_none()
                && self.paw_supercell.is_none()
                && spec.active_space.is_none()
            {
                model.embedded = Some(std::sync::Arc::new(super::EmbeddedResponse::new(
                    &embedding,
                    spec,
                    h.report.frozen,
                    &h.space,
                    h.order.clone(),
                )?));
            }
            Ok(())
        };
        let mut model = hamiltonian.dense_model(&self.context)?;
        record(&hamiltonian, &mut model)?;
        let dft_in_dft_energy = embedding.dft_in_dft_energy(self, &embedded);
        let mut diagnostics = embedding.diagnostics(&hamiltonian, embedded.converged);
        // A JSON number is float64: the report is the outside interface.
        diagnostics["dft_in_dft_energy"] = json!(dft_in_dft_energy.widen());
        diagnostics["population"] = json!(spec.options.population.name());
        if let Some(record) = partition_diagnostics {
            diagnostics["mlwf"] = record;
        }
        let mut candidates = vec![json!({
            "swap": null,
            "reference": hamiltonian.report.reference_energy.widen(),
        })];
        let mut alternatives = Vec::new();
        let swaps = if spec.active_space.is_some() {
            Vec::new()
        } else {
            embedding.swaps(self, &embedded, &spec.active)?
        };
        for swap in swaps {
            let other = embedding.hamiltonian_with(self, &embedded, &spec.active, Some(&swap))?;
            candidates.push(json!({
                "swap": {
                    "channel": swap.channel,
                    "orbitals": [swap.occupied - spec.active.frozen, swap.occupied + 1 - spec.active.frozen],
                    "gap": swap.gap,
                },
                "reference": other.report.reference_energy.widen(),
            }));
            let mut alternative = other.dense_model(&self.context)?;
            record(&other, &mut alternative)?;
            alternatives.push(alternative);
        }
        diagnostics["candidates"] = json!(candidates);
        Ok(EmbeddedProblem {
            model,
            alternatives,
            diagnostics,
            dft_in_dft_energy,
        })
    }
}
