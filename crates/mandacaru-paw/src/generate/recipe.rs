//! The recipe of a PAW-LCAO or UPAW-LCAO dataset: every choice the generator makes before it
//! looks at the solved reference atom, resolved from the policy tables of the dataset.
//!
//! A [`Recipe`] is fully resolved: `for_dataset` / `upaw` lay the per-dataset repairs, the
//! per-element defaults and the generic defaults over one another in that order (the order of
//! the generator this replaces), and a caller who wants something else assigns the field. What
//! cannot be known without the atom (a cutoff from the peak of a reference orbital, the local
//! radius from the largest cutoff) stays a rule in the recipe and is evaluated by the reference
//! step. There is no switch that selects another calculation: a functional other than LDA and
//! PBE and an inconsistent option raise. A Dirac recipe is the scalar-relativistic construction
//! plus the j-resolved spin-orbit term ([`super::spin_orbit`]); it is the same recipe with the
//! reference atom solved with the Dirac equation.
use super::{
    tables_cutoffs, tables_elements as elements, tables_elements::Subshell, tables_hardness,
    tables_repairs as repairs, tables_upaw,
};
use crate::{invalid, record::Family};
use mandacaru_math::Result;
use mandacaru_models::{elements::atomic_number, relativity::Treatment};
use std::collections::BTreeMap;

/// Where the augmentation radii come from.
#[derive(Debug, Clone, PartialEq)]
pub enum Cutoffs {
    /// The recipe's table, then `rc_factor` times the outermost peak of the first bound reference.
    Rule,
    /// One radius for every channel of the valence.
    Uniform(f64),
    /// One radius per valence channel; a missing channel raises.
    PerChannel(BTreeMap<usize, f64>),
}

/// The nonlinear core correction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Nlcc {
    Off,
    /// The pseudized frozen core the dataset already carries.
    SmoothCore,
    /// The true core re-pseudized at this radius (Bohr).
    Radius(f64),
}

/// Every choice of the generator that does not depend on the solved atom.
#[derive(Debug, Clone, PartialEq)]
pub struct Recipe {
    pub symbol: String,
    pub atomic_number: u8,
    pub family: Family,
    /// `"lda"` or `"pbe"`.
    pub functional: String,
    /// The treatment of the reference atom: `None`, `Scalar` or `Dirac` (the partial waves of a
    /// Dirac dataset are scalar-relativistic; the spin-orbit term is built per `j`).
    pub relativity: Treatment,
    pub cutoffs: Cutoffs,
    /// The radii of the policy tables for this dataset (element, then dataset on top), consulted
    /// by [`Cutoffs::Rule`]; also the radii a semicore channel keeps (they win over its rule).
    pub cutoff_table: BTreeMap<usize, f64>,
    pub rc_factor: f64,
    /// Radius of the local potential; `None` is `local_factor` times the largest radius.
    pub local_radius: Option<f64>,
    pub local_factor: f64,
    /// Raise of the local potential at the origin (Hartree).
    pub local_shift: f64,
    pub q_cut: f64,
    /// The cutoff of single channels (Bohr^-1), overriding `q_cut` there: a d channel can be hard
    /// while s and p stay soft. Empty is `q_cut` everywhere.
    pub q_cut_by_l: BTreeMap<usize, f64>,
    /// Second reference energy above the bound state (Hartree).
    pub energy_offset: f64,
    /// Absolute second reference energies of single channels (Hartree).
    pub second_reference: BTreeMap<usize, f64>,
    pub n_bessel: usize,
    /// Fraction of the all-electron inner norm the smooth waves give up; `None` builds free
    /// smooth waves without a norm constraint.
    pub norm_deficit: Option<f64>,
    /// Radial points of the reference atom.
    pub points: usize,
    pub r_max: f64,
    pub nlcc: Nlcc,
    /// Empty channels added above the highest valence one.
    pub extra_l: usize,
    /// Angular momenta below the highest valence one that carry no valence shell and still get an
    /// empty channel of their own (the p of a copper whose 3s3p are frozen): both references
    /// scatter, as in the channels of `extra_l`.
    pub empty_channels: Vec<usize>,
    /// Radius of the empty channels (those of `extra_l` and `empty_channels`); `None` is the
    /// widest valence radius.
    pub empty_radius: Option<f64>,
    /// The first reference energy (Hartree) of those empty channels; `None` is the rule of
    /// [`super::reference::anchors`] (the highest occupied level, falling back to the channel's
    /// own level and to scattering energies when the smooth waves gain a node).
    pub extra_anchor: Option<f64>,
    /// A third reference of every channel, an unbound scattering wave at this energy (Hartree):
    /// the completeness of the projectors above the first scattering energy that GW and BSE
    /// states reach. A channel whose references already reach the energy keeps its own; `None`
    /// is the two references of every library file.
    pub third_reference: Option<f64>,
    /// Take the scattering references of every channel orthogonal in the sphere to the bound ones
    /// and to each other, each of this norm there ([`super::rebasis`]): the same space, a basis
    /// in which a third reference nearly in the span of the first two leaves `B` well conditioned.
    /// `None` keeps the references as the all-electron atom gives them.
    pub rebasis: Option<f64>,
    /// The third reference goes to the channels the valence occupies only, not to the empty
    /// channels added above them: those scatter to the same accuracy without it, and a third
    /// reference of an empty channel is the one nearest to its span.
    pub third_valence_only: bool,
    pub highest_channel: Option<usize>,
    /// Occupied valence subshells generated into the frozen core.
    pub frozen_subshells: Vec<Subshell>,
    /// Filled core subshells generated into the valence.
    pub semicore_subshells: Vec<Subshell>,
    /// Occupancies laid over the relaxed ground-state configuration of the reference atom.
    pub reference_configuration: Vec<(Subshell, f64)>,
    /// Radius at which the frozen core is pseudized, when not the compensation radius.
    pub core_radius: Option<f64>,
    /// Radius of the compact compensation charge `g(r) ~ (1 - r^2/r_g^2)^3`; `None` is the
    /// smallest cutoff. A larger radius softens the charge (the plane-wave cutoff it needs) at
    /// the price of reaching out of the smallest sphere.
    pub compensation_radius: Option<f64>,
}

fn radii(entries: &[(usize, f64)]) -> BTreeMap<usize, f64> {
    entries.iter().copied().collect()
}

pub(crate) fn is_supported_functional(functional: &str) -> bool {
    matches!(
        functional,
        "lda" | "pbe" | "reg-pbe" | "rpbe" | "pbesol" | "r2scan"
    )
}

fn policy_functional(functional: &str) -> &str {
    if functional == "lda" {
        "lda"
    } else {
        "pbe"
    }
}

impl Recipe {
    /// The wave-vector cutoff of channel `l` (Bohr^-1).
    pub fn q_cut_of(&self, l: usize) -> f64 {
        self.q_cut_by_l.get(&l).copied().unwrap_or(self.q_cut)
    }

    /// The PAW-LCAO recipe of `symbol` in `functional` (`"lda"`, `"pbe"`, `"reg-pbe"`, `"rpbe"`,
    /// `"pbesol"`, or `"r2scan"`): the recipe of the library's files, empty d channel of the sp
    /// elements included ([`elements::empty_d_anchor`]). `request::resolve` starts from this
    /// recipe too, so a dataset generated in a process and one the library ships come from the
    /// same table lookups.
    pub fn for_dataset(symbol: &str, functional: &str, relativity: Treatment) -> Result<Self> {
        Ok(Self::tabulated(symbol, functional, relativity, true)?.hardened())
    }

    /// The recipe with the dataset's entry of [`tables_hardness`] laid over it: the radii, the
    /// first reference of the empty channels and the second-reference offset that keep every
    /// smooth partial wave soft. The PAW-LCAO family only: the UPAW-LCAO tables are its own.
    pub(crate) fn hardened(mut self) -> Self {
        if let Some(entry) =
            tables_hardness::entry(&self.symbol, policy_functional(&self.functional))
        {
            if let Some(anchor) = entry.extra_anchor {
                self.extra_anchor = Some(anchor);
            }
            if let Some(offset) = entry.energy_offset {
                self.energy_offset = offset;
            }
            if let Some(q_cut) = entry.q_cut {
                self.q_cut = q_cut;
            }
            if let Some(count) = entry.n_bessel {
                self.n_bessel = count;
            }
            self.cutoff_table.extend(radii(entry.radii));
            self.second_reference.extend(radii(entry.second));
        }
        self
    }

    /// The policy tables of `symbol`, with or without the empty d channel of the PAW-LCAO files
    /// of the sp elements. A caller who names `extra_l` chooses the channels of the file himself
    /// and the UPAW-LCAO family keeps its own table: both take the recipe without it.
    pub(crate) fn tabulated(
        symbol: &str,
        functional: &str,
        relativity: Treatment,
        empty_d_channel: bool,
    ) -> Result<Self> {
        let z = atomic_number(symbol)
            .ok_or_else(|| invalid(format!("{symbol:?} is not a chemical symbol")))?;
        if !is_supported_functional(functional) {
            return Err(invalid(format!(
                "PAW-LCAO generation supports the functionals lda, pbe, reg-pbe, rpbe, pbesol and r2scan, not {functional:?}"
            )));
        }
        let policy = policy_functional(functional);
        let mut cutoff_table = radii(tables_cutoffs::by_element(symbol).unwrap_or(&[]));
        cutoff_table.extend(radii(
            tables_cutoffs::by_dataset(symbol, functional)
                .or_else(|| tables_cutoffs::by_dataset(symbol, policy))
                .unwrap_or(&[]),
        ));
        let semicore_subshells = elements::semicore_subshells(symbol).to_vec();
        let second_ref = {
            let own = elements::second_references(symbol, functional);
            if own.is_empty() && policy != functional {
                elements::second_references(symbol, policy)
            } else {
                own
            }
        };
        let mut recipe = Self {
            symbol: symbol.to_string(),
            atomic_number: z,
            family: Family::PawLcao,
            functional: functional.to_string(),
            relativity,
            cutoffs: Cutoffs::Rule,
            cutoff_table,
            rc_factor: elements::RC_FACTOR,
            local_radius: None,
            local_factor: elements::LOCAL_FACTOR,
            local_shift: repairs::local_shift(symbol, functional)
                .or_else(|| repairs::local_shift(symbol, policy))
                .or_else(|| elements::local_shift(symbol))
                .unwrap_or(0.),
            q_cut: elements::Q_CUT,
            q_cut_by_l: BTreeMap::new(),
            energy_offset: repairs::energy_offset(symbol, functional)
                .or_else(|| repairs::energy_offset(symbol, policy))
                .or_else(|| elements::energy_offset(symbol))
                .unwrap_or(elements::ENERGY_OFFSET),
            second_reference: radii(second_ref),
            n_bessel: elements::n_bessel(symbol, functional)
                .or_else(|| elements::n_bessel(symbol, policy))
                .or_else(|| repairs::s_channel(symbol, functional).map(|e| e.0))
                .or_else(|| repairs::s_channel(symbol, policy).map(|e| e.0))
                .unwrap_or(elements::N_BESSEL),
            norm_deficit: Some(
                repairs::norm_deficit(symbol, functional)
                    .or_else(|| repairs::norm_deficit(symbol, policy))
                    .or_else(|| elements::norm_deficit(symbol))
                    .unwrap_or(elements::NORM_DEFICIT),
            ),
            points: elements::generation_points(z),
            r_max: elements::R_MAX,
            nlcc: Nlcc::SmoothCore,
            extra_l: 0,
            empty_channels: Vec::new(),
            empty_radius: None,
            extra_anchor: None,
            third_reference: None,
            rebasis: None,
            third_valence_only: false,
            highest_channel: elements::highest_channel(symbol),
            frozen_subshells: elements::frozen_subshells(symbol).to_vec(),
            semicore_subshells,
            reference_configuration: elements::reference_configuration(symbol).to_vec(),
            core_radius: elements::core_radius(symbol),
            compensation_radius: None,
        };
        if let Some(energy) = elements::empty_d_anchor(symbol).filter(|_| empty_d_channel) {
            recipe.highest_channel = recipe.highest_channel.max(Some(2));
            recipe.extra_anchor = Some(energy);
        }
        Ok(recipe)
    }

    /// The UPAW-LCAO recipe: the PAW-LCAO one at norm deficit zero, with the family's own
    /// per-dataset options laid over the defaults.
    pub fn upaw(symbol: &str, functional: &str, relativity: Treatment) -> Result<Self> {
        let mut recipe = Self::tabulated(symbol, functional, relativity, false)?;
        let own = tables_upaw::recipe(symbol, functional);
        recipe.family = Family::UpawLcao;
        recipe.norm_deficit = Some(0.);
        if let Some(extra_l) = own.extra_l {
            recipe.extra_l = extra_l;
        }
        if let Some(shift) = own.local_shift {
            recipe.local_shift = shift;
        }
        if let Some(offset) = own.energy_offset {
            recipe.energy_offset = offset;
        }
        if let Some(count) = own.n_bessel {
            recipe.n_bessel = count;
        }
        if let Some(semicore) = own.semicore_subshells {
            recipe.semicore_subshells = semicore.to_vec();
        }
        if let Some(table) = own.radii {
            recipe.cutoffs = Cutoffs::PerChannel(radii(table));
        }
        if let Some(configuration) = own.reference_configuration {
            recipe.reference_configuration = configuration.to_vec();
        }
        Ok(recipe)
    }

    /// Refuse a recipe the generator cannot honor.
    pub fn validate(&self) -> Result<()> {
        let positive = |name: &str, value: f64| -> Result<()> {
            if value.is_finite() && value > 0. {
                Ok(())
            } else {
                Err(invalid(format!("{name} must be a positive number")))
            }
        };
        if !is_supported_functional(&self.functional) {
            return Err(invalid(
                "PAW-LCAO generation supports the functionals lda, pbe, reg-pbe, rpbe, pbesol and r2scan",
            ));
        }
        positive("q_cut", self.q_cut)?;
        for &q in self.q_cut_by_l.values() {
            positive("q_cut_by_l", q)?;
        }
        positive("rc_factor", self.rc_factor)?;
        positive("local_factor", self.local_factor)?;
        positive("r_max", self.r_max)?;
        if !self.energy_offset.is_finite() || !self.local_shift.is_finite() {
            return Err(invalid("energy_offset and local_shift must be finite"));
        }
        if self.points < 16 || self.n_bessel == 0 {
            return Err(invalid(
                "a PAW reference needs a radial grid and Bessel functions",
            ));
        }
        if let Some(deficit) = self.norm_deficit {
            if !(0. ..1.).contains(&deficit) {
                return Err(invalid("norm_deficit must lie in [0, 1)"));
            }
            if self.family == Family::UpawLcao && deficit != 0. {
                return Err(invalid(
                    "a UPAW-LCAO dataset is defined by norm_deficit = 0; a nonzero value is a PAW-LCAO dataset",
                ));
            }
        } else if self.family == Family::UpawLcao {
            return Err(invalid(
                "a UPAW-LCAO dataset is defined by norm_deficit = 0; free waves (norm_deficit = None) are not UPAW-LCAO",
            ));
        }
        match &self.cutoffs {
            Cutoffs::Uniform(radius) => positive("r_cut", *radius)?,
            Cutoffs::PerChannel(table) => {
                for radius in table.values() {
                    positive("r_cut", *radius)?;
                }
            }
            Cutoffs::Rule => {}
        }
        if let Some(radius) = self.local_radius {
            positive("r_cut_local", radius)?;
        }
        if let Nlcc::Radius(radius) = self.nlcc {
            positive("nlcc radius", radius)?;
        }
        Ok(())
    }
}
