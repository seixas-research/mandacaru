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

    /// Return `true` iff exciting `annihilate -> create` conserves total crystal momentum modulo `mesh`.
    pub fn conserves_modes(&self, annihilate: &[usize], create: &[usize]) -> bool {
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
        delta
            .iter()
            .zip(&self.mesh)
            .all(|(&d, &m)| d.rem_euclid(m as i64) == 0)
    }
}

/// Crystal point-/space-group Abelian orbital characters (`characters[s][p]` is the unit-modulus
/// eigenvalue of spatial orbital `p` under symmetry `s`).
#[derive(Clone, Debug, PartialEq)]
pub struct CrystalPointSymmetry {
    pub labels: Vec<String>,
    pub characters: Vec<Vec<C64>>,
}

impl CrystalPointSymmetry {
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
        Ok(Self { labels, characters })
    }

    /// Spatial orbital count `m`.
    pub fn n_orbitals(&self) -> usize {
        self.characters.first().map_or(0, Vec::len)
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
