//! Compact pre-optimized per-element `NAO` basis recipe database (`Z = 1..=86`, H to Rn).
//!
//! Embedded at compile time from `data/nao_recipes.json` (~30–50 KB), each element entry stores:
//! - Solid-state-calibrated per-valence-channel cutoff radii `shell_cutoffs_bohr` (skipping the
//!   expensive per-shell Brent confinement search at runtime and capping overly diffuse free-atom
//!   tails in crystals).
//! - Variationally optimized **Tier 1** (`DZP`-class) and **Tier 2** (`TZ2P`-class) extra radial
//!   functions (`hydrogenic` with element-specific `z_eff` and compact `r_c`, or core-projected
//!   `perturbative` polarization), optimized on homonuclear dimers across bond lengths, heteronuclear
//!   oxides/hydrides, and validated on bulk crystals.

use serde_json::{json, Map, Value};
use std::{collections::BTreeMap, sync::OnceLock};

/// Tier preset selecting how many pre-optimized extra shells from [`ElementRecipe`] are included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NaoTier {
    /// Disabled: use the on-the-fly heuristic generator (`size`, `energy_shift`, `onset`/`width`).
    Off,
    /// Fast screening tier: Tier 1 extra functions with tightened solid-state cutoff radii.
    Fast,
    /// Balanced production tier: Tier 1 (`DZP`-class) optimized for molecules and crystals.
    Standard,
    /// High-accuracy tier: Tier 1 + Tier 2 (`TZ2P`-class) for near-complete-basis accuracy.
    Accurate,
}

impl NaoTier {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "heuristic" => Some(Self::Off),
            "fast" | "light" => Some(Self::Fast),
            "standard" | "default" | "tier1" => Some(Self::Standard),
            "accurate" | "tight" | "tier2" => Some(Self::Accurate),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Fast => "fast",
            Self::Standard => "standard",
            Self::Accurate => "accurate",
        }
    }
}

/// One pre-optimized extra radial basis function in an element's recipe.
#[derive(Clone, Debug)]
pub struct ExtraOrbitalRecipe {
    /// `"hydrogenic"` or `"perturbative"`.
    pub kind: String,
    /// Principal quantum number `n` (for `"hydrogenic"`), or `parent_l` (for `"perturbative"`).
    pub n: usize,
    /// Angular momentum `l` of this orbital.
    pub l: usize,
    /// Effective charge `z_eff` (for `"hydrogenic"`); `0.0` for `"perturbative"`.
    pub param: f64,
    /// Parent valence angular momentum channel (for inheriting cutoff walls).
    pub parent_l: usize,
    /// Compact cutoff radius `r_c` in Bohr.
    pub r_c: f64,
}

impl ExtraOrbitalRecipe {
    pub fn from_value(v: &Value) -> Result<Self, String> {
        let obj = v
            .as_object()
            .ok_or_else(|| "ExtraOrbitalRecipe must be a JSON object".to_string())?;
        let kind = obj
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| "ExtraOrbitalRecipe missing string field 'kind'".to_string())?
            .to_string();
        let n = obj
            .get("n")
            .and_then(Value::as_u64)
            .ok_or_else(|| "ExtraOrbitalRecipe missing integer field 'n'".to_string())?
            as usize;
        let l = obj
            .get("l")
            .and_then(Value::as_u64)
            .ok_or_else(|| "ExtraOrbitalRecipe missing integer field 'l'".to_string())?
            as usize;
        let param = obj
            .get("param")
            .and_then(Value::as_f64)
            .ok_or_else(|| "ExtraOrbitalRecipe missing float field 'param'".to_string())?;
        let parent_l = obj
            .get("parent_l")
            .and_then(Value::as_u64)
            .ok_or_else(|| "ExtraOrbitalRecipe missing integer field 'parent_l'".to_string())?
            as usize;
        let r_c = obj
            .get("r_c")
            .and_then(Value::as_f64)
            .ok_or_else(|| "ExtraOrbitalRecipe missing float field 'r_c'".to_string())?;
        Ok(Self {
            kind,
            n,
            l,
            param,
            parent_l,
            r_c,
        })
    }

    pub fn to_value(&self) -> Value {
        json!({
            "kind": self.kind,
            "n": self.n,
            "l": self.l,
            "param": self.param,
            "parent_l": self.parent_l,
            "r_c": self.r_c,
        })
    }
}

/// Validation & provenance summary recorded when generating an element's recipe.
#[derive(Clone, Debug, Default)]
pub struct RecipeMetrics {
    /// Training bond length `R_0` (Bohr) of the homonuclear dimer.
    pub dimer_bond_bohr: f64,
    /// RMS error (meV/atom) of heuristic `DZP` vs reference across training geometries.
    pub heuristic_dzp_err_mev: f64,
    /// RMS error (meV/atom) of optimized Tier 1 vs reference across training geometries.
    pub tier1_err_mev: f64,
    /// RMS error (meV/atom) of optimized Tier 1 + Tier 2 vs reference across training geometries.
    pub tier2_err_mev: f64,
    /// Maximum valence cutoff radius (Bohr) of Tier 1.
    pub max_cutoff_bohr: f64,
}

impl RecipeMetrics {
    pub fn from_value(v: &Value) -> Self {
        let Some(obj) = v.as_object() else {
            return Self::default();
        };
        Self {
            dimer_bond_bohr: obj
                .get("dimer_bond_bohr")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            heuristic_dzp_err_mev: obj
                .get("heuristic_dzp_err_mev")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            tier1_err_mev: obj
                .get("tier1_err_mev")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            tier2_err_mev: obj
                .get("tier2_err_mev")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            max_cutoff_bohr: obj
                .get("max_cutoff_bohr")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        }
    }

    pub fn to_value(&self) -> Value {
        json!({
            "dimer_bond_bohr": self.dimer_bond_bohr,
            "heuristic_dzp_err_mev": self.heuristic_dzp_err_mev,
            "tier1_err_mev": self.tier1_err_mev,
            "tier2_err_mev": self.tier2_err_mev,
            "max_cutoff_bohr": self.max_cutoff_bohr,
        })
    }
}

/// Pre-optimized `NAO` basis recipe for a single chemical element.
#[derive(Clone, Debug)]
pub struct ElementRecipe {
    pub symbol: String,
    pub r_ref_bohr: f64,
    /// Per-valence-channel confinement cutoff radii `r_c(l)` in Bohr (`l -> r_c`).
    pub shell_cutoffs_bohr: BTreeMap<usize, f64>,
    /// Tier 1 (`DZP`-class) extra radial functions.
    pub tier1: Vec<ExtraOrbitalRecipe>,
    /// Tier 2 (`TZ2P`-class) additional radial functions stacked on top of Tier 1.
    pub tier2: Vec<ExtraOrbitalRecipe>,
    pub metrics: RecipeMetrics,
}

impl ElementRecipe {
    pub fn from_value(v: &Value) -> Result<Self, String> {
        let obj = v
            .as_object()
            .ok_or_else(|| "ElementRecipe must be a JSON object".to_string())?;
        let symbol = obj
            .get("symbol")
            .and_then(Value::as_str)
            .ok_or_else(|| "ElementRecipe missing string field 'symbol'".to_string())?
            .to_string();
        let r_ref_bohr = obj
            .get("r_ref_bohr")
            .and_then(Value::as_f64)
            .ok_or_else(|| "ElementRecipe missing float field 'r_ref_bohr'".to_string())?;
        let mut shell_cutoffs_bohr = BTreeMap::new();
        let cut_obj = obj
            .get("shell_cutoffs_bohr")
            .and_then(Value::as_object)
            .ok_or_else(|| "ElementRecipe missing object field 'shell_cutoffs_bohr'".to_string())?;
        for (k, val) in cut_obj {
            let l = k
                .parse::<usize>()
                .map_err(|_| format!("invalid angular momentum key {k:?}"))?;
            let rc = val
                .as_f64()
                .ok_or_else(|| format!("invalid cutoff radius for l={l}"))?;
            shell_cutoffs_bohr.insert(l, rc);
        }
        let tier1 = obj
            .get("tier1")
            .and_then(Value::as_array)
            .ok_or_else(|| "ElementRecipe missing array field 'tier1'".to_string())?
            .iter()
            .map(ExtraOrbitalRecipe::from_value)
            .collect::<Result<Vec<_>, _>>()?;
        let tier2 = obj
            .get("tier2")
            .and_then(Value::as_array)
            .ok_or_else(|| "ElementRecipe missing array field 'tier2'".to_string())?
            .iter()
            .map(ExtraOrbitalRecipe::from_value)
            .collect::<Result<Vec<_>, _>>()?;
        let metrics = obj
            .get("metrics")
            .map(RecipeMetrics::from_value)
            .unwrap_or_default();
        Ok(Self {
            symbol,
            r_ref_bohr,
            shell_cutoffs_bohr,
            tier1,
            tier2,
            metrics,
        })
    }

    pub fn to_value(&self) -> Value {
        let mut cut = Map::new();
        for (&l, &rc) in &self.shell_cutoffs_bohr {
            cut.insert(l.to_string(), json!(rc));
        }
        json!({
            "symbol": self.symbol,
            "r_ref_bohr": self.r_ref_bohr,
            "shell_cutoffs_bohr": Value::Object(cut),
            "tier1": self.tier1.iter().map(ExtraOrbitalRecipe::to_value).collect::<Vec<_>>(),
            "tier2": self.tier2.iter().map(ExtraOrbitalRecipe::to_value).collect::<Vec<_>>(),
            "metrics": self.metrics.to_value(),
        })
    }
}

/// Full periodic-table recipe database embedded from `data/nao_recipes.json`.
#[derive(Clone, Debug)]
pub struct RecipeDatabase {
    pub version: u32,
    pub elements: BTreeMap<String, ElementRecipe>,
}

impl RecipeDatabase {
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root: Value = serde_json::from_str(text).map_err(|e| format!("parse json: {e}"))?;
        let obj = root
            .as_object()
            .ok_or_else(|| "RecipeDatabase root must be a JSON object".to_string())?;
        let version = obj.get("version").and_then(Value::as_u64).unwrap_or(1) as u32;
        let mut elements = BTreeMap::new();
        if let Some(el_obj) = obj.get("elements").and_then(Value::as_object) {
            for (k, v) in el_obj {
                elements.insert(k.clone(), ElementRecipe::from_value(v)?);
            }
        }
        Ok(Self { version, elements })
    }

    pub fn to_json_pretty(&self) -> Result<String, String> {
        // Order element keys numerically (1, 2, ..., 86) for clean readable JSON diffs.
        let mut entries: Vec<(u32, &str, &ElementRecipe)> = self
            .elements
            .iter()
            .map(|(k, v)| (k.parse::<u32>().unwrap_or(999), k.as_str(), v))
            .collect();
        entries.sort_by_key(|&(num, k, _)| (num, k));
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str(&format!("  \"version\": {},\n", self.version));
        out.push_str("  \"elements\": {\n");
        for (idx, (_, k, rec)) in entries.iter().enumerate() {
            let pretty =
                serde_json::to_string_pretty(&rec.to_value()).map_err(|e| e.to_string())?;
            let indented = pretty.replace('\n', "\n    ");
            let comma = if idx + 1 < entries.len() { "," } else { "" };
            out.push_str(&format!("    \"{k}\": {indented}{comma}\n"));
        }
        out.push_str("  }\n}\n");
        Ok(out)
    }
}

static DATABASE: OnceLock<RecipeDatabase> = OnceLock::new();

/// Embedded pre-optimized `NAO` recipe database (`Z = 1..=86`).
pub fn database() -> &'static RecipeDatabase {
    DATABASE.get_or_init(|| {
        RecipeDatabase::from_json_str(include_str!("../data/nao_recipes.json"))
            .expect("embedded data/nao_recipes.json must be valid JSON")
    })
}

/// Look up the pre-optimized recipe for atomic number `z` (`None` if not tabulated).
pub fn lookup(z: u8) -> Option<&'static ElementRecipe> {
    database().elements.get(&z.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Basis;
    use mandacaru_math::{Context, Geometry, LengthUnit};

    #[test]
    fn recipe_database_covers_all_elements_h_to_rn() {
        let db = database();
        assert_eq!(db.elements.len(), 86);
        for z in 1u8..=86 {
            let rec = lookup(z).unwrap_or_else(|| panic!("missing recipe for Z={z}"));
            assert!(!rec.symbol.is_empty());
            assert!(rec.r_ref_bohr.is_finite() && rec.r_ref_bohr > 0.0);
            assert!(!rec.shell_cutoffs_bohr.is_empty());
            for &rc in rec.shell_cutoffs_bohr.values() {
                assert!(rc.is_finite() && (3.0..=20.0).contains(&rc));
            }
            assert!(!rec.tier1.is_empty(), "Z={z} tier1 empty");
            assert!(!rec.tier2.is_empty(), "Z={z} tier2 empty");
            for ex in rec.tier1.iter().chain(&rec.tier2) {
                assert!(ex.r_c.is_finite() && (3.0..=20.0).contains(&ex.r_c));
                match ex.kind.as_str() {
                    "hydrogenic" => assert!(ex.param.is_finite() && ex.param > 0.0),
                    "perturbative" => assert!(ex.param == 0.0),
                    other => panic!("unexpected kind {other:?} for Z={z}"),
                }
            }
        }
    }

    #[test]
    fn tier_names_parse_and_build_across_blocks() {
        assert_eq!(NaoTier::parse("fast"), Some(NaoTier::Fast));
        assert_eq!(NaoTier::parse("standard"), Some(NaoTier::Standard));
        assert_eq!(NaoTier::parse("accurate"), Some(NaoTier::Accurate));
        assert_eq!(NaoTier::parse("off"), Some(NaoTier::Off));
        assert_eq!(NaoTier::Fast.name(), "fast");
        assert_eq!(NaoTier::Standard.name(), "standard");
        assert_eq!(NaoTier::Accurate.name(), "accurate");

        let ctx = Context::new(Some(2), 1 << 30).unwrap();
        let cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]];
        for z in [1u8, 6, 8, 14, 26, 47, 58, 79, 86] {
            let geom =
                Geometry::new(vec![z], vec![[0.0; 3]], cell, [false; 3], LengthUnit::Bohr).unwrap();
            let make = |tier: &str, nz: u8, np: u8| {
                json!({
                    "name": "NAO",
                    "n_zeta": nz,
                    "n_polarization": np,
                    "diffuse": 0,
                    "onset": 5.669_178_25,
                    "width": 1.889_726_08,
                    "wall_radius": 7.558_904_33,
                    "scale": 1.0,
                    "linear_dependence_tol": 1e-4,
                    "tail_norm": 1e-4,
                    "points": 1600,
                    "r_max": 25.0,
                    "relativity": "auto",
                    "reference_functional": "pbe",
                    "energy_shift": 0.01,
                    "tier": tier,
                })
                .to_string()
            };
            let fast = Basis::build(&ctx, &geom, &make("fast", 2, 1)).unwrap();
            let std_b = Basis::build(&ctx, &geom, &make("standard", 2, 1)).unwrap();
            let acc = Basis::build(&ctx, &geom, &make("accurate", 3, 2)).unwrap();
            let auto_std = Basis::build(&ctx, &geom, &make("auto", 2, 1)).unwrap();
            assert_eq!(
                fast.orbitals.len(),
                std_b.orbitals.len(),
                "Z={z} fast vs standard count"
            );
            assert_eq!(
                auto_std.orbitals.len(),
                std_b.orbitals.len(),
                "Z={z} auto vs standard count"
            );
            assert!(
                acc.orbitals.len() > std_b.orbitals.len(),
                "Z={z} accurate should have more functions"
            );
        }
    }
}
