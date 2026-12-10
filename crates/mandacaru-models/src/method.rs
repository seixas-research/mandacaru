//! The `Method` of a calculation: its functional and its dispersion, parsed once from the user's
//! `xc` and `vdw` options. The composition rules (`vdw="rvv10"` folds into the functional,
//! `vdw="ts"` refuses one that already carries nonlocal correlation) live here and nowhere else.
use crate::capability::{check, Feature, Property, System};
use crate::{Functional, FUNCTIONALS};
use mandacaru_math::{Error, Result};

/// The dispersion of a method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispersion {
    /// Nonlocal correlation, part of the functional (`pbe+rvv10`, `r2scan+rvv10`).
    Rvv10,
    /// The Tkatchenko-Scheffler pairwise correction, added to the energy and forces.
    Ts,
    /// Many-Body Dispersion (`MBD@rsSCS`), added to the energy, free energy, forces, and stress.
    Mbd,
    /// Nonlocal Many-Body Dispersion (`MBD-NL`, Hermann & Tkatchenko 2020), added to the energy,
    /// free energy, forces, and stress.
    MbdNl,
}

impl Dispersion {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rvv10 => "rvv10",
            Self::Ts => "ts",
            Self::Mbd => "mbd",
            Self::MbdNl => "mbd-nl",
        }
    }
}

/// The `vdw` option as the user gave it: not given, switched off, or named.
#[derive(Clone, Copy, Debug)]
pub enum VdwRequest<'a> {
    Unset,
    Off,
    Named(&'a str),
}

/// A calculation's functional and dispersion.
#[derive(Clone, Copy, Debug)]
pub struct Method {
    /// `None`: the method's default functional applies.
    pub functional: Option<&'static Functional>,
    pub dispersion: Option<Dispersion>,
}

/// `value` as Python's `repr` writes a plain string (the messages the options have always used).
fn repr(value: Option<&str>) -> String {
    value.map_or_else(|| "None".to_string(), |v| format!("'{v}'"))
}

impl Method {
    /// Parse `xc` and `vdw`. With `vdw` unset, an rvv10 functional implies `vdw="rvv10"`; with
    /// `vdw="rvv10"` the functional (`pbe` by default) gains its rvv10 form.
    pub fn parse(xc: Option<&str>, vdw: VdwRequest) -> Result<Self> {
        let lowered = |default: &str| xc.map_or(default.to_string(), |x| x.trim().to_lowercase());
        let mut name = xc.map(str::to_string);
        let dispersion = match vdw {
            VdwRequest::Off => None,
            VdwRequest::Unset => lowered("").ends_with("+rvv10").then_some(Dispersion::Rvv10),
            VdwRequest::Named(raw) => match raw.trim().to_lowercase().as_str() {
                "rvv10" => {
                    let base = lowered("pbe");
                    if !base.ends_with("+rvv10") {
                        if !matches!(base.as_str(), "pbe" | "r2scan" | "hse06") {
                            return Err(Error::Invalid(format!(
                                "vdw='rvv10' can only be combined with 'pbe', 'r2scan' or 'hse06', not {}",
                                repr(xc)
                            )));
                        }
                        name = Some(format!("{base}+rvv10"));
                    }
                    Some(Dispersion::Rvv10)
                }
                "ts" => {
                    if lowered("lda").ends_with("+rvv10") {
                        check(
                            Feature::TsWithRvv10,
                            System::Any,
                            Property::Options,
                            &lowered("lda"),
                        )?;
                    }
                    Some(Dispersion::Ts)
                }
                "mbd" => {
                    if lowered("lda").ends_with("+rvv10") {
                        check(
                            Feature::MbdWithRvv10,
                            System::Any,
                            Property::Options,
                            &lowered("lda"),
                        )?;
                    }
                    Some(Dispersion::Mbd)
                }
                "mbd-nl" => {
                    if lowered("lda").ends_with("+rvv10") {
                        check(
                            Feature::MbdWithRvv10,
                            System::Any,
                            Property::Options,
                            &lowered("lda"),
                        )?;
                    }
                    Some(Dispersion::MbdNl)
                }
                _ => {
                    return Err(Error::Invalid(format!(
                        "unknown vdw choice {}; supported vdw options are 'rvv10', 'ts', 'mbd' and 'mbd-nl'",
                        repr(Some(raw))
                    )))
                }
            },
        };
        let functional = match name.as_deref() {
            None => None,
            Some(name) => Some(
                FUNCTIONALS
                    .iter()
                    .filter(|f| f.name != "hf")
                    .find(|f| f.name == name)
                    .ok_or_else(|| {
                        let names: Vec<String> = FUNCTIONALS
                            .iter()
                            .filter(|f| f.name != "hf")
                            .map(|f| format!("'{}'", f.name))
                            .collect();
                        Error::Invalid(format!(
                            "expected a canonical XC name in ({})",
                            names.join(", ")
                        ))
                    })?,
            ),
        };
        if let Some(func) = functional {
            if func.double_hybrid.is_some() && dispersion.is_some() {
                return Err(Error::Unsupported(
                    "double-hybrid functionals (b2plyp, pbe0-dh, hse06-dh) cannot be combined with vdw dispersion corrections".into(),
                ));
            }
        }
        Ok(Self {
            functional,
            dispersion,
        })
    }

    /// The canonical functional name, `None` when the method's default applies.
    pub fn xc(&self) -> Option<&'static str> {
        self.functional.map(|f| f.name)
    }
}

/// A total a result reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Total {
    Energy,
    FreeEnergy,
    Forces,
    Stress,
}

impl Total {
    pub fn parse(key: &str) -> Result<Self> {
        Ok(match key {
            "energy" => Self::Energy,
            "free_energy" => Self::FreeEnergy,
            "forces" => Self::Forces,
            "stress" => Self::Stress,
            _ => {
                return Err(Error::Invalid(format!(
                    "unknown total {key:?}; expected energy, free_energy, forces or stress"
                )))
            }
        })
    }
}

impl Dispersion {
    /// Whether this dispersion adds its own term to `total` of a `system`: rVV10 is inside the
    /// functional (never a separate term), and the pairwise TS term adds to the energy, the free
    /// energy, the forces, and a crystal's stress.
    pub fn adds_to(self, _total: Total, _system: System) -> Result<bool> {
        match self {
            Self::Rvv10 => Ok(false),
            Self::Ts | Self::Mbd | Self::MbdNl => Ok(true),
        }
    }
}

/// The addends of `total`, in order: `parts`, then the dispersion energy where it adds a term.
pub fn addends(
    parts: &[f64],
    dispersion: Option<(Dispersion, f64)>,
    total: Total,
    system: System,
) -> Result<Vec<f64>> {
    let mut out = parts.to_vec();
    if let Some((kind, energy)) = dispersion {
        if kind.adds_to(total, system)? {
            out.push(energy);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_options_compose_as_they_always_have() {
        let named = |xc: Option<&str>, vdw| Method::parse(xc, VdwRequest::Named(vdw));
        let pbe = named(None, "rvv10").unwrap();
        assert_eq!(
            (pbe.xc(), pbe.dispersion),
            (Some("pbe+rvv10"), Some(Dispersion::Rvv10))
        );
        assert_eq!(
            named(Some("R2SCAN"), " RVV10 ").unwrap().xc(),
            Some("r2scan+rvv10")
        );
        let ts = named(Some("pbe"), "ts").unwrap();
        assert_eq!(
            (ts.xc(), ts.dispersion),
            (Some("pbe"), Some(Dispersion::Ts))
        );
        let implied = Method::parse(Some("pbe+rvv10"), VdwRequest::Unset).unwrap();
        assert_eq!(implied.dispersion, Some(Dispersion::Rvv10));
        let off = Method::parse(Some("pbe+rvv10"), VdwRequest::Off).unwrap();
        assert_eq!(off.dispersion, None);
        let message = |r: Result<Method>| r.unwrap_err().to_string();
        assert_eq!(
            message(named(Some("lda"), "rvv10")),
            "vdw='rvv10' can only be combined with 'pbe', 'r2scan' or 'hse06', not 'lda'"
        );
        let hse_rvv10 = named(Some("hse06"), "rvv10").unwrap();
        assert_eq!(hse_rvv10.xc(), Some("hse06+rvv10"));
        assert_eq!(hse_rvv10.dispersion, Some(Dispersion::Rvv10));
        assert_eq!(
            message(named(Some("pbe+rvv10"), "ts")),
            "cannot combine vdw='ts' with an rvv10 functional"
        );
        assert_eq!(
            message(named(None, "d4")),
            "unknown vdw choice 'd4'; supported vdw options are 'rvv10', 'ts', 'mbd' and 'mbd-nl'"
        );
        let mbd = named(Some("pbe"), " MBD ").unwrap();
        assert_eq!(
            (mbd.xc(), mbd.dispersion),
            (Some("pbe"), Some(Dispersion::Mbd))
        );
        let mbd_nl = named(Some("pbe"), "mbd-nl").unwrap();
        assert_eq!(
            (mbd_nl.xc(), mbd_nl.dispersion),
            (Some("pbe"), Some(Dispersion::MbdNl))
        );
        assert_eq!(
            message(named(Some("r2scan+rvv10"), "mbd")),
            "cannot combine vdw='mbd' with an rvv10 functional"
        );
        assert_eq!(
            message(Method::parse(Some("PBE"), VdwRequest::Unset)),
            "expected a canonical XC name in ('lda', 'pbe', 'reg-pbe', 'rpbe', 'pbesol', 'r2scan', 'hse06', 'b3lyp', 'pbe0', 'b2plyp', 'pbe0-dh', 'hse06-dh', 'pbe+rvv10', 'r2scan+rvv10', 'hse06+rvv10')"
        );
        let ts = Dispersion::Ts;
        assert_eq!(
            addends(
                &[1.0, 2.0],
                Some((ts, 0.5)),
                Total::Energy,
                System::Molecule
            )
            .unwrap(),
            [1.0, 2.0, 0.5]
        );
        assert_eq!(
            addends(
                &[1.0],
                Some((Dispersion::Rvv10, 0.5)),
                Total::Energy,
                System::Crystal
            )
            .unwrap(),
            [1.0]
        );
        assert!(matches!(
            ts.adds_to(Total::Stress, System::Crystal),
            Ok(true)
        ));
        let mbd_disp = Dispersion::Mbd;
        assert_eq!(
            addends(
                &[1.0, 2.0],
                Some((mbd_disp, -0.25)),
                Total::Energy,
                System::Molecule
            )
            .unwrap(),
            [1.0, 2.0, -0.25]
        );
        assert!(matches!(
            mbd_disp.adds_to(Total::Stress, System::Crystal),
            Ok(true)
        ));
    }
}
