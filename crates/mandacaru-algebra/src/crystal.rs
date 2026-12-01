//! Crystal-momentum and point-symmetry labels of orbitals, which the pools and the
//! molecular models use to keep an excitation inside one symmetry sector.
use mandacaru_math::{Error, Result, C64};

/// Crystal-momentum specification on a periodic Born–von Karman k-mesh for Bloch pools.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CrystalMomentum {
    pub mesh: [usize; 3],
    pub orbital_k: Vec<[i64; 3]>,
}

impl CrystalMomentum {
    /// Validate positive k-mesh extents and per-spatial-orbital integer crystal momenta.
    pub fn new(mesh: [usize; 3], orbital_k: Vec<[i64; 3]>) -> Result<Self> {
        if mesh.contains(&0) || orbital_k.is_empty() {
            return Err(Error::Invalid(
                "crystal momentum needs positive k-mesh dimensions and at least one spatial orbital"
                    .into(),
            ));
        }
        Ok(Self { mesh, orbital_k })
    }

    /// The total crystal momentum of the spin orbitals occupied in `occupation` (mode `j` at bit
    /// `modes - 1 - j`, orbital `j % m`), not reduced modulo the mesh.
    pub fn total(&self, modes: usize, occupation: u64) -> [i64; 3] {
        let m = self.orbital_k.len();
        let mut sum = [0i64; 3];
        for bit in 0..modes {
            if (occupation >> (modes - 1 - bit)) & 1 != 0 {
                for (s, &v) in sum.iter_mut().zip(&self.orbital_k[bit % m]) {
                    *s += v;
                }
            }
        }
        sum
    }

    /// The crystal momentum `sum(create) - sum(annihilate)` that exciting `annihilate -> create`
    /// gives the state, each axis reduced into `0..mesh`. The one place the momentum rule is
    /// written: [`Self::conserves_modes`] (the pools) and [`crate::MomentumBlocks`] (the
    /// two-body tensor of Bloch orbitals) both read it.
    pub fn net_modes(&self, annihilate: &[usize], create: &[usize]) -> [i64; 3] {
        let m = self.orbital_k.len();
        let mut delta = [0i64; 3];
        for &q in create {
            let k = self.orbital_k[q % m];
            for (d, &v) in delta.iter_mut().zip(&k) {
                *d += v;
            }
        }
        for &p in annihilate {
            let k = self.orbital_k[p % m];
            for (d, &v) in delta.iter_mut().zip(&k) {
                *d -= v;
            }
        }
        std::array::from_fn(|axis| delta[axis].rem_euclid(self.mesh[axis] as i64))
    }

    /// Return `true` iff exciting `annihilate -> create` conserves total crystal momentum modulo `mesh`.
    pub fn conserves_modes(&self, annihilate: &[usize], create: &[usize]) -> bool {
        self.net_modes(annihilate, create) == [0; 3]
    }
}

/// Whose group a set of orbital characters comes from. The characters of a molecule and of a
/// crystal share one type, and the consumers that treat them alike (the pool pruning, the
/// symmetry sector) do not look at this; the ones that must tell them apart (the proposal graph
/// of a trained model, which was built on crystals only) read it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PointGroupKind {
    /// A crystal's point or space group (the default of [`CrystalPointSymmetry::new`]).
    #[default]
    Crystal,
    /// A molecule's point group (`OrbitalIrreps::point_characters`).
    Molecule,
}

/// Crystal point-/space-group Abelian orbital characters (`characters[s][p]` is the unit-modulus
/// eigenvalue of spatial orbital `p` under symmetry `s`). A molecule's point-group characters use
/// the same type and say so in `kind`.
#[derive(Clone, Debug, PartialEq)]
pub struct CrystalPointSymmetry {
    pub labels: Vec<String>,
    pub characters: Vec<Vec<C64>>,
    pub kind: PointGroupKind,
}

impl CrystalPointSymmetry {
    /// These characters with the origin `kind` ([`Self::new`] gives a crystal's).
    pub fn with_kind(mut self, kind: PointGroupKind) -> Self {
        self.kind = kind;
        self
    }

    /// Validate symmetry labels and unit-modulus orbital characters of uniform spatial width `m > 0`.
    pub fn new(labels: Vec<String>, characters: Vec<Vec<C64>>) -> Result<Self> {
        if labels.len() != characters.len() || characters.is_empty() {
            return Err(Error::Invalid(
                "crystal point symmetry needs matching non-empty symmetry labels and characters"
                    .into(),
            ));
        }
        let m = characters[0].len();
        if m == 0
            || characters.iter().any(|row| {
                row.len() != m
                    || row.iter().any(|c| {
                        !c.re.is_finite() || !c.im.is_finite() || (c.norm() - 1.).abs() > 1e-4
                    })
            })
        {
            return Err(Error::Invalid(
                "crystal point symmetry characters must be unit-modulus numbers of uniform spatial orbital length".into(),
            ));
        }
        Ok(Self {
            labels,
            characters,
            kind: PointGroupKind::Crystal,
        })
    }

    /// Spatial orbital count `m`.
    pub fn n_orbitals(&self) -> usize {
        self.characters.first().map_or(0, Vec::len)
    }

    /// Every character as an integer exponent of one common root of unity: `(Q, exponents)` with
    /// `character[s][p] = exp(2 pi i exponents[s][p] / Q)`. Each character snaps to the smallest
    /// order `q <= 48` with `|c^q - 1| < 1e-6`, and `Q` is the least common multiple of those
    /// orders. The products of characters the pool filter multiplies drift to the `1e-4` that the
    /// constructor admits, so a basis filter compares these integers instead. A character that is
    /// no such root of unity (a continuous phase, a non-Abelian label) raises, naming it.
    pub fn exponents(&self) -> Result<(u32, Vec<Vec<u32>>)> {
        const MAX_ORDER: u32 = 48;
        const SNAP: f64 = 1e-6;
        let mut snapped = Vec::with_capacity(self.characters.len());
        let mut order = 1u64;
        for (label, row) in self.labels.iter().zip(&self.characters) {
            let mut out = Vec::with_capacity(row.len());
            for (p, c) in row.iter().enumerate() {
                let q = (1..=MAX_ORDER)
                    .find(|&q| (c.powu(q) - C64::new(1., 0.)).norm() < SNAP)
                    .ok_or_else(|| {
                        Error::Invalid(format!(
                            "the character of orbital {p} under {label:?} ({c}) is not a root of \
                             unity of order at most {MAX_ORDER}: the symmetry sector compares \
                             integer labels and cannot hold it"
                        ))
                    })?;
                let turns = (c.arg() / std::f64::consts::TAU * f64::from(q)).round() as i64;
                out.push((q, turns.rem_euclid(i64::from(q)) as u32));
                let (mut a, mut b) = (order, u64::from(q));
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                order = (order / a)
                    .checked_mul(u64::from(q))
                    .filter(|&o| o <= u64::from(u32::MAX))
                    .ok_or_else(|| {
                        Error::Invalid("the point characters have no common small order".into())
                    })?;
            }
            snapped.push(out);
        }
        let order = u32::try_from(order).map_err(|_| Error::Overflow)?;
        let exponents = snapped
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(q, k)| k * (order / q))
                    .collect::<Vec<u32>>()
            })
            .collect();
        Ok((order, exponents))
    }

    /// Return `true` iff exciting `annihilate -> create` transforms trivially under every symmetry.
    pub fn conserves_modes(&self, annihilate: &[usize], create: &[usize]) -> bool {
        let m = self.n_orbitals();
        if m == 0 {
            return true;
        }
        self.characters.iter().all(|row| {
            let mut prod = C64::new(1., 0.);
            for &q in create {
                prod *= row[q % m];
            }
            for &p in annihilate {
                prod *= row[p % m].conj();
            }
            (prod - C64::new(1., 0.)).norm() <= 1e-4
        })
    }

    /// Total symmetry character tuple across all occupied spatial orbitals encoded in `occ`
    /// (`occ` bit `2*m - 1 - bit`).
    pub fn occupation_characters(&self, modes: usize, occ: u64) -> Vec<C64> {
        let m = self.n_orbitals();
        self.characters
            .iter()
            .map(|row| {
                let mut prod = C64::new(1., 0.);
                for bit in 0..modes {
                    if (occ >> (modes - 1 - bit)) & 1 != 0 {
                        prod *= row[bit % m];
                    }
                }
                prod
            })
            .collect()
    }
}
