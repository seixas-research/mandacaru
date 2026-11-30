//! The symmetry labels of a determinant: the one owner of what "the same symmetry sector" means
//! for a basis, a pool filter and a checkpoint.
//!
//! A label has three integer parts, so two labels compare exactly and never by a tolerance:
//!
//! * `z2`: the parities `parity(encoded & tau_i)` of the Z-type generators of a Z2 tapering;
//! * `momentum`: the total crystal momentum of the occupied spin orbitals, reduced modulo the
//!   k-mesh;
//! * `point`: the total exponent of every Abelian point-group character, in units of `1 / Q`
//!   (`Q` the common order of [`CrystalPointSymmetry::exponents`]), reduced modulo `Q`.
//!
//! The labels are additive over disjoint sets of modes (the `z2` parities by XOR, because the
//! encoding is linear over GF(2); the other two by integer addition), which is what lets a
//! sector be enumerated as classes of alpha strings joined with classes of beta strings without
//! ever listing the number sector.
use crate::{CrystalMomentum, CrystalPointSymmetry, Encoding};
use mandacaru_math::{Error, Result};

fn invalid(message: &str) -> Error {
    Error::Invalid(message.into())
}

/// The symmetry label of one determinant or of a part of one (see the module documentation).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Label {
    pub z2: u64,
    pub momentum: [i64; 3],
    pub point: Vec<u32>,
}

/// The conserved quantities that define a symmetry sector, and the label of the reference
/// determinant, which is the sector.
#[derive(Clone, Debug)]
pub struct SectorLabels {
    z2: Vec<u64>,
    momentum: Option<CrystalMomentum>,
    point_labels: Vec<String>,
    order: u32,
    point: Vec<Vec<u32>>,
    target: Label,
}

impl SectorLabels {
    /// The labels of `z2` (Z-type generator masks over the encoded register), the optional
    /// crystal momentum and the optional Abelian point characters, with the sector fixed by the
    /// reference determinant of `encoding`. A character that is no root of unity of order at
    /// most 48 raises (see [`CrystalPointSymmetry::exponents`]).
    pub fn new(
        encoding: &Encoding,
        z2: &[u64],
        momentum: Option<&CrystalMomentum>,
        point: Option<&CrystalPointSymmetry>,
    ) -> Result<Self> {
        let n = encoding.n_qubits();
        if z2.len() > 64 || z2.iter().any(|&mask| n < 64 && mask >> n != 0) {
            return Err(invalid(
                "a Z2 generator mask does not fit the register of the encoding",
            ));
        }
        let modes = encoding.modes;
        let fits = |count: usize| count == modes / 2 || count == modes;
        if let Some(momentum) = momentum {
            if !fits(momentum.orbital_k.len()) {
                return Err(invalid(
                    "crystal momentum orbital count must match the problem's spatial or spin orbitals",
                ));
            }
        }
        let (order, exponents, point_labels) = match point {
            Some(symmetry) => {
                if !fits(symmetry.n_orbitals()) {
                    return Err(invalid(
                        "crystal point symmetry orbital count must match the problem's spatial or spin orbitals",
                    ));
                }
                let (order, exponents) = symmetry.exponents()?;
                (order, exponents, symmetry.labels.clone())
            }
            None => (1, Vec::new(), Vec::new()),
        };
        let mut out = Self {
            z2: z2.to_vec(),
            momentum: momentum.cloned(),
            point_labels,
            order,
            point: exponents,
            target: Label::default(),
        };
        out.target = out.label(encoding, encoding.decode(encoding.reference()));
        Ok(out)
    }

    /// The label of the reference determinant: the label every determinant of the sector has.
    pub fn target(&self) -> &Label {
        &self.target
    }

    /// The Z-type generator masks.
    pub fn z2(&self) -> &[u64] {
        &self.z2
    }

    /// The crystal momentum the sector conserves, when it does.
    pub fn momentum(&self) -> Option<&CrystalMomentum> {
        self.momentum.as_ref()
    }

    /// The labels of the Abelian point symmetries the sector conserves, in order.
    pub fn point_labels(&self) -> &[String] {
        &self.point_labels
    }

    /// The common order `Q` of the point exponents (`1` without point symmetry).
    pub fn order(&self) -> u32 {
        self.order
    }

    /// Whether every determinant has the same label, so the sector is the number sector.
    pub fn is_trivial(&self) -> bool {
        self.z2.is_empty()
            && self
                .momentum
                .as_ref()
                .is_none_or(|k| k.mesh.iter().all(|&extent| extent == 1))
            && (self.point.is_empty() || self.order == 1)
    }

    /// The label of the occupation word `occupation` (mode `j` at bit `modes - 1 - j`).
    pub fn label(&self, encoding: &Encoding, occupation: u64) -> Label {
        let mut out = Label::default();
        self.label_into(encoding, occupation, &mut out);
        out
    }

    /// [`Self::label`] into `out`, reusing its storage.
    pub fn label_into(&self, encoding: &Encoding, occupation: u64, out: &mut Label) {
        let modes = encoding.modes;
        let encoded = encoding.encode(occupation);
        out.z2 = self.z2.iter().enumerate().fold(0, |bits, (i, &tau)| {
            bits | (u64::from((encoded & tau).count_ones() % 2) << i)
        });
        out.momentum = [0; 3];
        out.point.clear();
        out.point.resize(self.point.len(), 0);
        if self.momentum.is_none() && self.point.is_empty() {
            return;
        }
        let mut rest = occupation;
        while rest != 0 {
            let at = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            let mode = modes - 1 - at;
            if let Some(k) = &self.momentum {
                let orbital = k.orbital_k[mode % k.orbital_k.len()];
                for (sum, &v) in out.momentum.iter_mut().zip(&orbital) {
                    *sum += v;
                }
            }
            for (sum, row) in out.point.iter_mut().zip(&self.point) {
                *sum = (*sum + row[mode % row.len()]) % self.order;
            }
        }
        if let Some(k) = &self.momentum {
            for (sum, &extent) in out.momentum.iter_mut().zip(&k.mesh) {
                *sum = sum.rem_euclid(extent as i64);
            }
        }
    }

    /// Whether the determinant `occupation` is in the sector (its label is the target).
    pub fn contains(&self, encoding: &Encoding, occupation: u64, scratch: &mut Label) -> bool {
        self.label_into(encoding, occupation, scratch);
        *scratch == self.target
    }

    /// The label the other half of a determinant must have for the whole to be in the sector:
    /// the target minus `half`.
    pub fn needed(&self, half: &Label) -> Label {
        let mut momentum = [0i64; 3];
        for (a, out) in momentum.iter_mut().enumerate() {
            let extent = self.momentum.as_ref().map_or(1, |k| k.mesh[a] as i64);
            *out = (self.target.momentum[a] - half.momentum[a]).rem_euclid(extent);
        }
        Label {
            z2: self.target.z2 ^ half.z2,
            momentum,
            point: self
                .target
                .point
                .iter()
                .zip(&half.point)
                .map(|(&t, &h)| (t + self.order - h) % self.order)
                .collect(),
        }
    }

    /// Whether a term with X support `x` (a flip of the encoded register) changes the Z2 parities.
    /// Momentum and point labels change with the occupation a flip acts on, so a Pauli string is
    /// judged against them only through the basis (`Basis::check_invariant`).
    pub fn leaks(&self, x: u64) -> bool {
        self.z2.iter().any(|&tau| (x & tau).count_ones() % 2 == 1)
    }
}
