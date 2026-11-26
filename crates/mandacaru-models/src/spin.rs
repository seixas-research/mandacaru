//! The spin representation of a mean-field determinant, parsed once from its method name.

/// How a mean-field state represents spin: one spatial channel holding both spins (`"rhf"`,
/// restricted Hartree-Fock or Kohn-Sham), two collinear channels (`"uhf"`, unrestricted), or
/// one two-component spinor channel (`"ghf"`, generalized).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinRep {
    Restricted,
    Unrestricted,
    Spinor,
}

impl SpinRep {
    /// The representation named by a mean-field method (`"rhf"`, `"uhf"` or `"ghf"`); `None`
    /// for any other name, which the caller refuses in its own words.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "rhf" => Some(Self::Restricted),
            "uhf" => Some(Self::Unrestricted),
            "ghf" => Some(Self::Spinor),
            _ => None,
        }
    }
    /// The method name of the representation, as files, the run log and the bindings write it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Restricted => "rhf",
            Self::Unrestricted => "uhf",
            Self::Spinor => "ghf",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpinRep;

    #[test]
    fn names_round_trip_and_others_are_refused() {
        for rep in [SpinRep::Restricted, SpinRep::Unrestricted, SpinRep::Spinor] {
            assert_eq!(SpinRep::parse(rep.name()), Some(rep));
        }
        for name in ["", "RHF", "dft", "rks", "ghf "] {
            assert_eq!(SpinRep::parse(name), None);
        }
    }
}
