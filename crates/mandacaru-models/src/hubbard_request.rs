//! The `hubbard_u` option: what the user asked for, parsed and checked once.
//!
//! The option is a mapping from an element symbol to its correlated shell, written in eV:
//!
//! ```json
//! {"Ni": {"l": "d", "U": 6.0, "J": 0.0, "form": "dudarev"}}
//! ```
//!
//! `l` (`"d"` or `"f"`) and `U` are required; `J` defaults to 0 and `form` to `"dudarev"`.
//! Optional `"f4_f2"` and `"f6_f2"` (Slater integral ratios) are accepted when `form` is
//! `"liechtenstein"` (`f6_f2` on `f` shells only). [`Request::parse`] reads that mapping as JSON text and resolves it
//! into [`Entry`] values: the shell as an angular momentum, a [`Form`], and `U` and `J` in
//! Hartree (the one place the unit changes, by division with
//! [`HARTREE_TO_EV`](mandacaru_math::units::HARTREE_TO_EV)). A new functional form is one new [`Form`]
//! variant; a new key is one new field of [`Entry`]; the reading of the mapping does not change
//! for either. Every refusal is an [`Error`](mandacaru_math::Error) whose message names `hubbard_u`, the
//! element and the reason.
//!
//! The text is the JSON a Python caller writes with `json.dumps`, so the non-finite numbers
//! `NaN`, `Infinity` and `-Infinity` that encoder emits are read as values and then refused as
//! "not a finite number", exactly like any other value that is not one.
use super::{
    elements::atomic_number,
    functional,
    hubbard::{shell_l, shell_letter, Form, Projector},
    hubbard_slater::Ratios,
    invalid,
};
use mandacaru_math::{units::HARTREE_TO_EV, Error, Result};
use serde_json::Value;
use std::borrow::Cow;

/// The shape of the option, quoted in the message for a mapping that is not one.
const EXAMPLE: &str = "{'Ni': {'l': 'd', 'U': 6.0, 'J': 0.0}}";
/// The keys a shell may carry.
const UJ_KEYS: [&str; 4] = ["U", "J", "f4_f2", "f6_f2"];
const SLATER_KEYS: [&str; 4] = ["F0", "F2", "F4", "F6"];
const ALL_KEYS: [&str; 11] = [
    "l",
    "form",
    "projector",
    "U",
    "J",
    "f4_f2",
    "f6_f2",
    "F0",
    "F2",
    "F4",
    "F6",
];

/// One element's correlated shell.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub symbol: String,
    /// Angular momentum of the shell: 0 for `s`, 1 for `p`, 2 for `d`, 3 for `f`.
    pub l: usize,
    pub form: Form,
    /// Subspace projector mode (`"raw"` default `HU-D1`, or `"orthonormal"` Löwdin).
    pub projector: Projector,
    /// Hartree.
    pub u: f64,
    /// Hartree.
    pub j: f64,
    /// Slater integral ratios `F^4/F^2` and (for `f` shells) `F^6/F^2`.
    pub ratios: Ratios,
}

impl Entry {
    /// `U - J` in Hartree.
    pub fn u_eff(&self) -> f64 {
        self.u - self.j
    }
    /// The shell letter: `'s'`, `'p'`, `'d'`, or `'f'`.
    pub fn letter(&self) -> char {
        shell_letter(self.l).unwrap_or('?')
    }
}

/// The validated option: one entry per element, ordered by symbol.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    pub entries: Vec<Entry>,
}

/// Quotes the bare `NaN`, `Infinity` and `-Infinity` tokens outside strings so the reader sees
/// them as (non-numeric) values.
fn quote_non_finite(text: &str) -> Cow<'_, str> {
    const TOKENS: [&str; 3] = ["-Infinity", "Infinity", "NaN"];
    if !TOKENS.iter().any(|t| text.contains(t)) {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 8);
    let (mut inside, mut escaped) = (false, false);
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if inside {
            out.push(c);
            (inside, escaped) = match (escaped, c) {
                (true, _) => (true, false),
                (false, '\\') => (true, true),
                (false, '"') => (false, false),
                _ => (true, false),
            };
            rest = &rest[c.len_utf8()..];
        } else if let Some(token) = TOKENS.iter().find(|t| rest.starts_with(**t)) {
            out.push('"');
            out.push_str(token);
            out.push('"');
            rest = &rest[token.len()..];
        } else {
            out.push(c);
            inside = c == '"';
            rest = &rest[c.len_utf8()..];
        }
    }
    Cow::Owned(out)
}

/// A shell energy in eV: a finite JSON number >= 0 (not a boolean, not a string).
fn energy(symbol: &str, name: &str, value: &Value) -> Result<f64> {
    value
        .as_f64()
        .filter(|v| v.is_finite() && *v >= 0.)
        .ok_or_else(|| {
            invalid(format!(
                "hubbard_u['{symbol}']: {name} must be a finite number >= 0 in eV, got {value}"
            ))
        })
}

/// A finite JSON number for a dimensionless Slater integral ratio (validated by `Ratios::new`).
fn ratio(symbol: &str, name: &str, value: &Value) -> Result<f64> {
    value.as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
        invalid(format!(
            "hubbard_u['{symbol}']: {name} must be a finite number, got {value}"
        ))
    })
}

impl Entry {
    fn parse(symbol: &str, value: &Value) -> Result<Self> {
        if atomic_number(symbol).is_none() {
            return Err(invalid(format!(
                "hubbard_u: '{symbol}' is not an element symbol"
            )));
        }
        let Some(shell) = value.as_object() else {
            return Err(invalid(format!(
                "hubbard_u['{symbol}'] needs the keys 'l' and 'U' (or 'F0' for form='liechtenstein' or 'amf') \
                 and may have 'J', 'form', 'projector', 'f4_f2', 'f6_f2', 'F2', 'F4', and 'F6', got {value}"
            )));
        };
        if !shell.contains_key("l")
            || !shell.keys().all(|k| ALL_KEYS.contains(&k.as_str()))
            || (!shell.contains_key("U") && !shell.contains_key("F0"))
        {
            return Err(invalid(format!(
                "hubbard_u['{symbol}'] needs the keys 'l' and 'U' (or 'F0' for form='liechtenstein' or 'amf') \
                 and may have 'J', 'form', 'projector', 'f4_f2', 'f6_f2', 'F2', 'F4', and 'F6', got {value}"
            )));
        }
        let has_uj = UJ_KEYS.iter().any(|k| shell.contains_key(*k));
        let has_slater = SLATER_KEYS.iter().any(|k| shell.contains_key(*k));
        if has_uj && has_slater {
            return Err(invalid(format!(
                "hubbard_u['{symbol}']: cannot mix 'U'/'J'/'f4_f2'/'f6_f2' with explicit Slater \
                 integrals 'F0'/'F2'/'F4'/'F6'"
            )));
        }
        let l = shell["l"].as_str().and_then(shell_l).ok_or_else(|| {
            invalid(format!(
                "hubbard_u['{symbol}']: the shell 'l' must be 's', 'p', 'd', or 'f', got {}",
                shell["l"]
            ))
        })?;
        let form = match shell.get("form") {
            None => Form::ALL[0],
            Some(name) => name
                .as_str()
                .ok_or_else(|| {
                    invalid(format!(
                        "hubbard_u['{symbol}']: form must be a string, got {name}"
                    ))
                })
                .and_then(Form::parse)
                .map_err(|e| invalid(format!("hubbard_u['{symbol}']: {e}")))?,
        };
        let projector = match shell.get("projector") {
            None => Projector::Raw,
            Some(name) => name
                .as_str()
                .ok_or_else(|| {
                    invalid(format!(
                        "hubbard_u['{symbol}']: projector must be a string, got {name}"
                    ))
                })
                .and_then(Projector::parse)
                .map_err(|e| invalid(format!("hubbard_u['{symbol}']: {e}")))?,
        };
        let (u, j, ratios) = if has_slater {
            if !form.uses_slater_tensor() {
                return Err(invalid(format!(
                    "hubbard_u['{symbol}']: explicit Slater integrals 'F0'/'F2'/'F4'/'F6' are \
                     only valid with form='{}' or '{}'",
                    Form::Liechtenstein.name(),
                    Form::Amf.name()
                )));
            }
            parse_slater_integrals(symbol, l, shell)?
        } else {
            let u = energy(symbol, "U", &shell["U"])?;
            let j = match shell.get("J") {
                None => 0.,
                Some(j) => energy(symbol, "J", j)?,
            };
            if form == Form::Dudarev && j > u {
                return Err(invalid(format!(
                    "hubbard_u['{symbol}']: J = {j} eV exceeds U = {u} eV (U_eff = U - J would be \
                     negative)"
                )));
            }
            let f4_f2 = shell
                .get("f4_f2")
                .map(|v| ratio(symbol, "f4_f2", v))
                .transpose()?;
            let f6_f2 = shell
                .get("f6_f2")
                .map(|v| ratio(symbol, "f6_f2", v))
                .transpose()?;
            if !form.uses_slater_tensor() && (f4_f2.is_some() || f6_f2.is_some()) {
                return Err(invalid(format!(
                    "hubbard_u['{symbol}']: 'f4_f2' and 'f6_f2' are only valid with form='{}' or '{}'",
                    Form::Liechtenstein.name(),
                    Form::Amf.name()
                )));
            }
            let ratios = Ratios::new(l, f4_f2, f6_f2)
                .map_err(|e| invalid(format!("hubbard_u['{symbol}']: {e}")))?;
            (u, j, ratios)
        };
        Ok(Self {
            symbol: symbol.to_string(),
            l,
            form,
            projector,
            u: u / HARTREE_TO_EV,
            j: j / HARTREE_TO_EV,
            ratios,
        })
    }
}

/// Resolves explicit Slater integrals `("F0", "F2", "F4", "F6")` (in eV) into `(U, J, Ratios)`
/// using the exact FLL tensor-trace formulas (`HL-D4`).
fn parse_slater_integrals(
    symbol: &str,
    l: usize,
    shell: &serde_json::Map<String, Value>,
) -> Result<(f64, f64, Ratios)> {
    let f0 = energy(symbol, "F0", &shell["F0"])?;
    let f2 = shell
        .get("F2")
        .map(|v| energy(symbol, "F2", v))
        .transpose()?;
    let f4 = shell
        .get("F4")
        .map(|v| energy(symbol, "F4", v))
        .transpose()?;
    let f6 = shell
        .get("F6")
        .map(|v| energy(symbol, "F6", v))
        .transpose()?;
    match l {
        0 => {
            if f2.is_some() || f4.is_some() || f6.is_some() {
                return Err(invalid(format!(
                    "hubbard_u['{symbol}']: an 's' shell only has Slater integral 'F0'"
                )));
            }
            Ok((f0, 0., Ratios::default_for(0)?))
        }
        1 => {
            if f4.is_some() || f6.is_some() {
                return Err(invalid(format!(
                    "hubbard_u['{symbol}']: a 'p' shell only has Slater integrals 'F0' and 'F2'"
                )));
            }
            let f2 = f2.unwrap_or(0.);
            Ok((f0, f2 / 5., Ratios::default_for(1)?))
        }
        2 => {
            if f6.is_some() {
                return Err(invalid(format!(
                    "hubbard_u['{symbol}']: a 'd' shell only has Slater integrals 'F0', 'F2', and 'F4'"
                )));
            }
            let f2 = f2.unwrap_or(0.);
            let f4 = match (f2 > 0., f4) {
                (true, Some(v)) => v,
                (true, None) => {
                    return Err(invalid(format!(
                        "hubbard_u['{symbol}']: a 'd' shell with F2 > 0 requires 'F4'"
                    )));
                }
                (false, Some(v)) if v > 0. => {
                    return Err(invalid(format!(
                        "hubbard_u['{symbol}']: 'F2' must be positive when 'F4' is nonzero"
                    )));
                }
                (false, _) => 0.,
            };
            let j = (f2 + f4) / 14.;
            let ratios = if f2 > 0. {
                Ratios::new(2, Some(f4 / f2), None)
                    .map_err(|e| invalid(format!("hubbard_u['{symbol}']: {e}")))?
            } else {
                Ratios::default_for(2)?
            };
            Ok((f0, j, ratios))
        }
        3 => {
            let f2 = f2.unwrap_or(0.);
            let (f4, f6) = match (f2 > 0., f4, f6) {
                (true, Some(v4), Some(v6)) => (v4, v6),
                (true, _, _) => {
                    return Err(invalid(format!(
                        "hubbard_u['{symbol}']: an 'f' shell with F2 > 0 requires 'F4' and 'F6'"
                    )));
                }
                (false, Some(v4), _) if v4 > 0. => {
                    return Err(invalid(format!(
                        "hubbard_u['{symbol}']: 'F2' must be positive when 'F4' or 'F6' is nonzero"
                    )));
                }
                (false, _, Some(v6)) if v6 > 0. => {
                    return Err(invalid(format!(
                        "hubbard_u['{symbol}']: 'F2' must be positive when 'F4' or 'F6' is nonzero"
                    )));
                }
                (false, _, _) => (0., 0.),
            };
            let j = (2. / 45.) * f2 + (1. / 33.) * f4 + (50. / 1287.) * f6;
            let ratios = if f2 > 0. {
                Ratios::new(3, Some(f4 / f2), Some(f6 / f2))
                    .map_err(|e| invalid(format!("hubbard_u['{symbol}']: {e}")))?
            } else {
                Ratios::default_for(3)?
            };
            Ok((f0, j, ratios))
        }
        _ => Err(invalid(format!(
            "hubbard_u['{symbol}']: unsupported shell l = {l}"
        ))),
    }
}

impl Request {
    /// Reads and validates the option from its JSON text.
    pub fn parse(text: &str) -> Result<Self> {
        let mapping = serde_json::from_str::<Value>(&quote_non_finite(text))
            .map_err(|e| invalid(format!("hubbard_u is not valid JSON ({e}): {text}")))?;
        let Some(elements) = mapping.as_object().filter(|m| !m.is_empty()) else {
            return Err(invalid(format!(
                "hubbard_u must map an element symbol to its shell, for example {EXAMPLE} (eV), \
                 got {mapping}"
            )));
        };
        let entries = elements
            .iter()
            .map(|(symbol, shell)| Entry::parse(symbol, shell))
            .collect::<Result<Vec<_>>>()?;
        if let Some(other) = entries.iter().find(|e| e.form != entries[0].form) {
            return Err(invalid(format!(
                "hubbard_u: {} uses the form '{}' and {} uses '{}'; one form applies to the \
                 whole calculation",
                entries[0].symbol,
                entries[0].form.name(),
                other.symbol,
                other.form.name()
            )));
        }
        if let Some(other) = entries.iter().find(|e| e.projector != entries[0].projector) {
            return Err(invalid(format!(
                "hubbard_u: {} uses the projector '{}' and {} uses '{}'; one projector applies to \
                 the whole calculation",
                entries[0].symbol,
                entries[0].projector.name(),
                other.symbol,
                other.projector.name()
            )));
        }
        Ok(Self { entries })
    }

    /// Refuses what a crystal's SCF does not take ([`Use::CrystalScf`]): a precision other than
    /// float64 (unvalidated). A screened hybrid takes the +U layer here; the one crystal of a
    /// hybrid that the arm leaves out (a spinor) is refused by [`check_crystal_case`], which
    /// needs the crystal.
    pub fn require_scope(&self, xc: &str, precision: &str) -> Result<()> {
        check_scope(xc, precision, Use::CrystalScf)
    }

    /// The form of the calculation (the entries agree).
    pub fn form(&self) -> Form {
        self.entries[0].form
    }

    /// The projector mode of the calculation (the entries agree).
    pub fn projector(&self) -> Projector {
        self.entries[0].projector
    }

    /// The entry for the element `symbol`.
    pub fn entry(&self, symbol: &str) -> Option<&Entry> {
        self.entries.iter().find(|e| e.symbol == symbol)
    }
}

/// The consumer that asks whether a `hubbard_u` request is in scope: the one table of the scope.
/// A screened hybrid composes with the +U layer (`E = E_hybrid[D] + E_U[n(D)]`, the +U functional
/// of the hybrid's own density matrices) only where this table lifts it; every other consumer
/// refuses it by name, so a lifted guard never runs a consumer ungated. An arm flips in the
/// change whose gates pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Use {
    /// The molecular SCF and the energy and Fock of a given density matrix.
    MolecularScf,
    /// The analytic force of a molecule.
    MolecularForce,
    /// The SCF of a crystal.
    CrystalScf,
    /// The analytic forces of a crystal.
    CrystalForce,
    /// The analytic stress of a crystal.
    CrystalStress,
    /// Bands, Berry-phase and Wannier-sampling frames rebuilt from a converged crystal.
    Postprocess,
    /// Two-component (spinor) calculations.
    Spinor,
    /// The linear response of the shell occupations (`hubbard_response`).
    Response,
    /// Molecular excited states and their gradients.
    Excitation,
    /// Molecular real-time propagation.
    RealTime,
    /// Wannier functions and cRPA downfolding.
    Wannier,
}

impl Use {
    /// Every consumer of the table.
    pub const ALL: [Use; 11] = [
        Use::MolecularScf,
        Use::MolecularForce,
        Use::CrystalScf,
        Use::CrystalForce,
        Use::CrystalStress,
        Use::Postprocess,
        Use::Spinor,
        Use::Response,
        Use::Excitation,
        Use::RealTime,
        Use::Wannier,
    ];

    /// How a refusal names the consumer.
    pub fn name(self) -> &'static str {
        match self {
            Use::MolecularScf => "a molecular SCF",
            Use::MolecularForce => "the molecular force",
            Use::CrystalScf => "a crystal SCF",
            Use::CrystalForce => "crystal forces",
            Use::CrystalStress => "crystal stress",
            Use::Postprocess => "crystal bands, Berry phase and Wannier sampling",
            Use::Spinor => "a spinor (two-component) calculation",
            Use::Response => {
                "hubbard_response (a hybrid's exchange kernel responds, so chi^0 is not defined)"
            }
            Use::Excitation => "excited states (linear response and its gradients)",
            Use::RealTime => "real-time propagation",
            Use::Wannier => "Wannier functions and cRPA downfolding",
        }
    }

    /// Whether a screened hybrid takes the +U layer for this consumer.
    fn takes_hybrid(self) -> bool {
        matches!(
            self,
            Use::MolecularScf
                | Use::MolecularForce
                | Use::CrystalScf
                | Use::CrystalForce
                | Use::CrystalStress
                | Use::Postprocess
        )
    }
}

fn is_hybrid(xc: &str) -> bool {
    functional(xc).is_ok_and(|f| f.screened_exchange.is_some())
}

/// The refusal of a screened hybrid for the consumer `what`.
fn refuse_hybrid(xc: &str, what: &str) -> Error {
    Error::Unsupported(format!(
        "hubbard_u with the hybrid functional '{xc}' is not implemented for {what}"
    ))
}

/// Refuses DFT+U combinations outside the engine's supported scope for the consumer `scope`: a
/// screened hybrid functional where [`Use`] does not lift it, and a precision other than
/// `float64`.
pub fn check_scope(xc: &str, precision: &str, scope: Use) -> Result<()> {
    if !scope.takes_hybrid() && is_hybrid(xc) {
        return Err(refuse_hybrid(xc, scope.name()));
    }
    if precision != "float64" {
        return Err(invalid(
            "hubbard_u needs precision='float64' (single precision is unvalidated)",
        ));
    }
    Ok(())
}

/// Refuses the crystal the hybrid arms of [`Use::CrystalScf`], [`Use::CrystalForce`] and
/// [`Use::CrystalStress`] leave out, by name: a spinor ([`Use::Spinor`]). Every collinear crystal
/// is in scope: one spin channel or two (a spin-polarized or antiferromagnetic cell), on the whole
/// mesh, on its time-reversal half or on the mesh the space-group operations reduce. Call it after
/// [`check_scope`] with one of those uses, for a calculation that carries a `hubbard_u` request; a
/// semilocal functional has no such case.
pub fn check_crystal_case(xc: &str, spinor: bool) -> Result<()> {
    if spinor && is_hybrid(xc) {
        return Err(refuse_hybrid(xc, Use::Spinor.name()));
    }
    Ok(())
}
