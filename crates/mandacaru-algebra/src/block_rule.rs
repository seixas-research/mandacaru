//! The one selection rule of the two-body tensor: a label of an Abelian group per orbital, and an
//! element `<pq|rs> = (pr|qs)` that can be nonzero only when the labels of its four orbitals
//! multiply to the identity.
//!
//! Two rules implement it: the crystal momentum of Bloch orbitals ([`MomentumBlocks`], the group
//! of the mesh) and the irrep of a molecule's orbital in an Abelian point group
//! ([`IrrepBlocks`], the group `Z2^k` of the subgroup's generator signs, whose product is the XOR
//! of the sign bits). The Hamiltonian build (`transform` of `mandacaru-molecular`) takes a
//! `&dyn BlockRule` and computes only the elements it allows, so neither rule has a loop of its
//! own.
//!
//! A rule built on pairs also names the class of each unordered orbital pair
//! ([`BlockRule::pair_class`]): the element is allowed exactly when the classes of `(p, r)` and
//! `(q, s)` are equal, which is what lets a real tensor be stored per class and not only be
//! computed per class.
use crate::momentum_blocks::MomentumBlocks;
use mandacaru_math::{Error, Result};

/// Which elements `<pq|rs>` of a two-body tensor a symmetry allows.
pub trait BlockRule {
    /// The number of orbitals the rule labels.
    fn orbitals(&self) -> usize;
    /// What the rule selects by, for the text of a refusal (`"momentum"`, `"irrep"`).
    fn noun(&self) -> &'static str;
    /// Whether the element `<pq|rs>` may be nonzero.
    fn allows(&self, p: usize, q: usize, r: usize, s: usize) -> bool;
    /// Fills `out` with the orbitals `s`, ascending, that [`Self::allows`] `(p, q, r, s)`.
    fn targets(&self, p: usize, q: usize, r: usize, out: &mut Vec<usize>);
    /// The reason the rule tested at the representative of an eight-fold orbit of a real tensor
    /// does not stand for the whole orbit, or `None` when it does. A real tensor is packed by that
    /// orbit, so a rule that has a reason cannot select a packed tensor.
    fn orbit_refusal(&self) -> Option<&'static str>;
    /// The number of pair classes ([`Self::pair_class`] is below it).
    fn pair_classes(&self) -> usize;
    /// The class of the unordered pair `(p, r)`, when [`Self::orbit_refusal`] is `None`: the
    /// element `(p, q, r, s)` is allowed exactly when `pair_class(p, r) == pair_class(q, s)`, and
    /// `pair_class(p, r) == pair_class(r, p)`.
    fn pair_class(&self, p: usize, r: usize) -> Option<usize>;
}

impl BlockRule for MomentumBlocks {
    fn orbitals(&self) -> usize {
        MomentumBlocks::orbitals(self)
    }
    fn noun(&self) -> &'static str {
        "momentum"
    }
    fn allows(&self, p: usize, q: usize, r: usize, s: usize) -> bool {
        MomentumBlocks::allows(self, p, q, r, s)
    }
    fn targets(&self, p: usize, q: usize, r: usize, out: &mut Vec<usize>) {
        MomentumBlocks::targets(self, p, q, r, out);
    }
    fn orbit_refusal(&self) -> Option<&'static str> {
        (!self.is_self_conjugate()).then_some(
            "a momentum-selected tensor of real orbitals is packed by the eight-fold \
             symmetry, which holds only when every orbital's momentum is its own negative \
             (k = 0 or the zone boundary); an orbital at another momentum is complex",
        )
    }
    fn pair_classes(&self) -> usize {
        self.points()
    }
    fn pair_class(&self, p: usize, r: usize) -> Option<usize> {
        self.is_self_conjugate().then(|| self.transfer(p, r))
    }
}

/// The irrep of each orbital in an Abelian point group of exponent two (every irrep one
/// dimensional, every character `+-1`): the bit `j` of an orbital's label is set when the
/// generator `j` has the sign `-1` on it. The product of irreps is the XOR of the labels, so the
/// element `<pq|rs>` is allowed when `l_p ^ l_q ^ l_r ^ l_s == 0`, in any order of the four.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IrrepBlocks {
    labels: Vec<usize>,
    classes: usize,
    /// Per label, the ascending orbitals that carry it.
    members: Vec<Vec<usize>>,
}

impl IrrepBlocks {
    /// The rule of the orbitals whose labels are `labels` (bits of `generators` generators). A
    /// label outside `0..2^generators` raises.
    pub fn new(labels: Vec<usize>, generators: usize) -> Result<Self> {
        if generators > 8 {
            return Err(Error::Invalid(
                "an irrep selection holds at most 8 generators".into(),
            ));
        }
        let classes = 1usize << generators;
        if let Some((orbital, label)) = labels.iter().enumerate().find(|(_, &l)| l >= classes) {
            return Err(Error::Invalid(format!(
                "orbital {orbital} has the irrep label {label}, outside the {classes} irreps \
                 of {generators} generators"
            )));
        }
        Ok(Self {
            members: Self::group(&labels, classes),
            labels,
            classes,
        })
    }

    /// The label of `orbital`.
    pub fn label(&self, orbital: usize) -> usize {
        self.labels[orbital]
    }

    /// The labels of every orbital.
    pub fn labels(&self) -> &[usize] {
        &self.labels
    }

    /// How many distinct irreps the orbitals carry.
    pub fn occupied_irreps(&self) -> usize {
        self.members.iter().filter(|m| !m.is_empty()).count()
    }

    /// The rule of the orbitals `orbitals` of this one, in that order. An orbital outside the rule
    /// raises.
    pub fn select(&self, orbitals: &[usize]) -> Result<Self> {
        let labels = orbitals
            .iter()
            .map(|&orbital| {
                self.labels.get(orbital).copied().ok_or_else(|| {
                    Error::Invalid(format!(
                        "orbital {orbital} is not one of the {} orbitals of the irrep rule",
                        self.labels.len()
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            members: Self::group(&labels, self.classes),
            labels,
            classes: self.classes,
        })
    }

    fn group(labels: &[usize], classes: usize) -> Vec<Vec<usize>> {
        let mut members = vec![Vec::new(); classes];
        for (orbital, &label) in labels.iter().enumerate() {
            members[label].push(orbital);
        }
        members
    }
}

impl BlockRule for IrrepBlocks {
    fn orbitals(&self) -> usize {
        self.labels.len()
    }
    fn noun(&self) -> &'static str {
        "irrep"
    }
    fn allows(&self, p: usize, q: usize, r: usize, s: usize) -> bool {
        self.labels[p] ^ self.labels[q] ^ self.labels[r] ^ self.labels[s] == 0
    }
    fn targets(&self, p: usize, q: usize, r: usize, out: &mut Vec<usize>) {
        out.clear();
        out.extend_from_slice(&self.members[self.labels[p] ^ self.labels[q] ^ self.labels[r]]);
    }
    fn orbit_refusal(&self) -> Option<&'static str> {
        None
    }
    fn pair_classes(&self) -> usize {
        self.classes
    }
    fn pair_class(&self, p: usize, r: usize) -> Option<usize> {
        Some(self.labels[p] ^ self.labels[r])
    }
}
