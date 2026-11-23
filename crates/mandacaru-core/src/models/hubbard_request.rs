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
//! [`HARTREE_TO_EV`](crate::units::HARTREE_TO_EV)). A new functional form is one new [`Form`]
//! variant; a new key is one new field of [`Entry`]; the reading of the mapping does not change
//! for either. Every refusal is an [`Error`](crate::Error) whose message names `hubbard_u`, the
//! element and the reason.
//!
//! The text is the JSON a Python caller writes with `json.dumps`, so the non-finite numbers
//! `NaN`, `Infinity` and `-Infinity` that encoder emits are read as values and then refused as
//! "not a finite number", exactly like any other value that is not one.
use super::{
    elements::atomic_number,
    functional,
    hubbard::{shell_l, shell_letter, Form},
    hubbard_slater::Ratios,
    invalid,
};
use crate::{units::HARTREE_TO_EV, Error, Result};
use serde_json::Value;
use std::borrow::Cow;

/// The shape of the option, quoted in the message for a mapping that is not one.
const EXAMPLE: &str = "{'Ni': {'l': 'd', 'U': 6.0, 'J': 0.0}}";
/// The keys a shell may carry.
const REQUIRED: [&str; 2] = ["l", "U"];
const OPTIONAL: [&str; 4] = ["J", "form", "f4_f2", "f6_f2"];

/// One element's correlated shell.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    pub symbol: String,
    /// Angular momentum of the shell: 2 for `d`, 3 for `f`.
    pub l: usize,
    pub form: Form,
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
    /// The shell letter, `'d'` or `'f'`.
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
        let keys = value.as_object().filter(|shell| {
            REQUIRED.iter().all(|k| shell.contains_key(*k))
                && shell
                    .keys()
                    .all(|k| REQUIRED.contains(&k.as_str()) || OPTIONAL.contains(&k.as_str()))
        });
        let Some(shell) = keys else {
            return Err(invalid(format!(
                "hubbard_u['{symbol}'] needs the keys 'l' and 'U' and may have 'J', 'form', \
                 'f4_f2', and 'f6_f2', got {value}"
            )));
        };
        let l = shell["l"].as_str().and_then(shell_l).ok_or_else(|| {
            invalid(format!(
                "hubbard_u['{symbol}']: the shell 'l' must be 'd' or 'f', got {}",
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
        let u = energy(symbol, "U", &shell["U"])?;
        let j = match shell.get("J") {
            None => 0.,
            Some(j) => energy(symbol, "J", j)?,
        };
        if j > u {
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
        if form != Form::Liechtenstein && (f4_f2.is_some() || f6_f2.is_some()) {
            return Err(invalid(format!(
                "hubbard_u['{symbol}']: 'f4_f2' and 'f6_f2' are only valid with form='{}'",
                Form::Liechtenstein.name()
            )));
        }
        let ratios = Ratios::new(l, f4_f2, f6_f2)
            .map_err(|e| invalid(format!("hubbard_u['{symbol}']: {e}")))?;
        Ok(Self {
            symbol: symbol.to_string(),
            l,
            form,
            u: u / HARTREE_TO_EV,
            j: j / HARTREE_TO_EV,
            ratios,
        })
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
        Ok(Self { entries })
    }

    /// Refuses what a crystal's SCF does not take ([`Use::CrystalScf`]): a precision other than
    /// float64 (unvalidated). A screened hybrid takes the +U layer here; the crystals of a hybrid
    /// that the arm leaves out are refused by [`check_crystal_case`], which needs the crystal.
    pub fn require_scope(&self, xc: &str, precision: &str) -> Result<()> {
        check_scope(xc, precision, Use::CrystalScf)
    }

    /// The form of the calculation (the entries agree).
    pub fn form(&self) -> Form {
        self.entries[0].form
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

/// What a crystal is, as far as the scope of a hybrid + U crystal depends on it
/// ([`check_crystal_case`]): the setup and the snapshot loader fill it from what each knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrystalCase {
    /// Two-component (spinor) bands.
    pub spinor: bool,
    /// Collinear spin channels: 2 for a spin-polarized or magnetic cell.
    pub spins: usize,
    /// The k mesh is reduced by space-group operations beyond time reversal (the whole mesh and
    /// its time-reversal half are not).
    pub reduced_mesh: bool,
}

/// Refuses the crystals the hybrid arms of [`Use::CrystalScf`], [`Use::CrystalForce`] and
/// [`Use::CrystalStress`] leave out, by name: a spinor ([`Use::Spinor`]), two spin channels and a
/// mesh reduced beyond time reversal. Call it after [`check_scope`] with one of those uses, for a
/// calculation that carries a `hubbard_u` request; a semilocal functional has no such case.
pub fn check_crystal_case(xc: &str, case: CrystalCase) -> Result<()> {
    if !is_hybrid(xc) {
        return Ok(());
    }
    if case.spinor {
        return Err(refuse_hybrid(xc, Use::Spinor.name()));
    }
    if case.spins != 1 {
        return Err(refuse_hybrid(
            xc,
            "a crystal with two spin channels (a spin-polarized or antiferromagnetic cell): only \
             the unpolarized crystal is gated",
        ));
    }
    if case.reduced_mesh {
        return Err(refuse_hybrid(
            xc,
            "a crystal whose k mesh the space-group operations reduce beyond time reversal \
             (symmetry=False keeps the whole mesh or its time-reversal half)",
        ));
    }
    Ok(())
}
