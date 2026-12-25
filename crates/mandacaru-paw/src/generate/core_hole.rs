//! Core-hole and half-core-hole PAW-LCAO dataset generation (TP-DFT / HCH, FCH, XCH).

use super::{generate_with_atom, recipe::Recipe, reference::solve_reference, Generated};
use crate::invalid;
use mandacaru_math::{Context, Result};
use mandacaru_models::{relativity::Treatment, selection::relaxed_configuration};

/// Core-hole specification for XAS / XANES absorbing atoms.
#[derive(Debug, Clone, PartialEq)]
pub struct CoreHole {
    /// Core subshell `(n, l)`, e.g. `(1, 0)` for `1s`, `(2, 0)` for `2s`, `(2, 1)` for `2p`.
    pub subshell: (usize, usize),
    /// Electrons removed from `subshell` (`0.5` for half-core-hole, `1.0` for full-core-hole).
    pub hole: f64,
    /// When `true` (XCH), place `hole` electrons into the lowest available valence subshell.
    pub xch: bool,
    /// Canonical label (e.g. `"hch1s"`, `"fch1s"`, `"xch1s"`).
    pub label: String,
}

impl CoreHole {
    /// Parse a core-hole preset name (`"hch1s"`, `"fch1s"`, `"xch1s"`, `"hch2s"`, `"fch2s"`,
    /// `"xch2s"`, `"hch2p"`, `"fch2p"`, `"xch2p"`, or `"gs"`).
    pub fn parse(spec: &str) -> Result<Self> {
        let lower = spec.trim().to_ascii_lowercase();
        let (hole, xch, rest) = if let Some(r) = lower.strip_prefix("hch") {
            (0.5, false, r)
        } else if let Some(r) = lower.strip_prefix("fch") {
            (1.0, false, r)
        } else if let Some(r) = lower.strip_prefix("xch") {
            (1.0, true, r)
        } else if lower == "gs" || lower == "none" {
            return Ok(Self {
                subshell: (1, 0),
                hole: 0.0,
                xch: false,
                label: "gs".into(),
            });
        } else if let Some(r) = lower.strip_prefix("gs") {
            (0.0, false, r)
        } else {
            return Err(invalid(format!(
                "unknown core_hole_type {spec:?}; expected e.g. 'hch1s', 'fch1s', 'xch1s', 'hch2p', 'gs', 'gs2p'"
            )));
        };
        let subshell = match rest {
            "1s" => (1, 0),
            "2s" => (2, 0),
            "2p" => (2, 1),
            "3s" => (3, 0),
            "3p" => (3, 1),
            _ => {
                return Err(invalid(format!(
                    "unsupported core-hole subshell {rest:?} in {spec:?}; expected 1s, 2s, 2p, 3s, or 3p"
                )))
            }
        };
        Ok(Self {
            subshell,
            hole,
            xch,
            label: lower,
        })
    }

    /// Angular momentum quantum number `l_c` of the core state.
    pub fn l_core(&self) -> u32 {
        self.subshell.1 as u32
    }

    /// Principal quantum number `n_c` of the core state.
    pub fn n_core(&self) -> u32 {
        self.subshell.0 as u32
    }
}

/// Generate a PAW-LCAO dataset for `symbol` with the requested [`CoreHole`] configuration.
pub fn generate_core_hole(
    ctx: &Context,
    symbol: &str,
    functional: &str,
    relativity: Treatment,
    core_hole: &CoreHole,
) -> Result<Generated> {
    let mut recipe = Recipe::for_dataset(symbol, functional, relativity)?;
    if core_hole.hole <= 0.0 {
        let atom = solve_reference(ctx, &recipe)?;
        let mut gen = generate_with_atom(ctx, &recipe, &atom)?;
        gen.dataset
            .energies
            .insert("atom_total".to_string(), atom.energy);
        gen.dataset.core_hole = Some("gs".to_string());
        return Ok(gen);
    }
    let occupations = relaxed_configuration(
        ctx,
        recipe.atomic_number,
        &recipe.functional,
        recipe.relativity,
        recipe.r_max,
        Some(recipe.points),
    )?;
    let Some(&(_, _, occ_0)) = occupations
        .iter()
        .find(|&&(n, l, _)| (n, l) == core_hole.subshell)
    else {
        return Err(invalid(format!(
            "element {symbol} has no occupied {:?} core subshell",
            core_hole.subshell
        )));
    };
    if core_hole.hole >= occ_0 {
        return Err(invalid(format!(
            "cannot remove {} electrons from {symbol} {:?} (occupation {occ_0})",
            core_hole.hole, core_hole.subshell
        )));
    }
    recipe
        .reference_configuration
        .push((core_hole.subshell, occ_0 - core_hole.hole));
    if core_hole.xch {
        // Place the excited electron into the outermost valence subshell (with open capacity).
        let Some(&(vn, vl, vocc)) = occupations.iter().rev().find(|&&(n, l, occ)| {
            (n, l) != core_hole.subshell && occ + core_hole.hole <= 2.0 * (2 * l + 1) as f64 + 1e-9
        }) else {
            return Err(invalid(format!(
                "{symbol} has no valence subshell with room for the excited electron of {}; an \
                 excited core hole needs one (use the full core hole instead)",
                core_hole.label
            )));
        };
        recipe
            .reference_configuration
            .push(((vn, vl), vocc + core_hole.hole));
    }
    let atom = solve_reference(ctx, &recipe)?;
    let mut gen = generate_with_atom(ctx, &recipe, &atom)?;
    gen.dataset
        .energies
        .insert("atom_total".to_string(), atom.energy);
    gen.dataset.core_hole = Some(core_hole.label.clone());
    Ok(gen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generates_hch1s_and_fch1s_for_oxygen() {
        let ctx = Context::new(Some(1), 1 << 28).unwrap();
        let gs = generate_core_hole(
            &ctx,
            "O",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("gs").unwrap(),
        )
        .unwrap();
        let hch = generate_core_hole(
            &ctx,
            "O",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("hch1s").unwrap(),
        )
        .unwrap();
        let fch = generate_core_hole(
            &ctx,
            "O",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("fch1s").unwrap(),
        )
        .unwrap();

        fn core_1s(g: &Generated) -> &crate::record::CoreState {
            g.dataset
                .core_states
                .as_ref()
                .unwrap()
                .iter()
                .find(|s| s.n == 1 && s.l == 0)
                .unwrap()
        }
        assert!((core_1s(&gs).occupation - 2.0).abs() < 1e-9);
        assert!((core_1s(&hch).occupation - 1.5).abs() < 1e-9);
        assert!((core_1s(&fch).occupation - 1.0).abs() < 1e-9);
        // Core hole deepens the 1s orbital binding energy.
        assert!(core_1s(&hch).energy < core_1s(&gs).energy);
        assert!(core_1s(&fch).energy < core_1s(&hch).energy);
    }

    /// Neon's valence shell is full, so an excited core hole has nowhere to put its electron. It
    /// was generated as a full core hole without a word until 2026-12-14.
    #[test]
    fn an_excited_core_hole_without_valence_room_is_refused() {
        let ctx = Context::new(Some(1), 1 << 28).unwrap();
        let Err(error) = generate_core_hole(
            &ctx,
            "Ne",
            "pbe",
            Treatment::Scalar,
            &CoreHole::parse("xch1s").unwrap(),
        ) else {
            panic!("a full valence shell has no room for the excited electron");
        };
        assert!(error.to_string().contains("no valence subshell"), "{error}");
    }
}
