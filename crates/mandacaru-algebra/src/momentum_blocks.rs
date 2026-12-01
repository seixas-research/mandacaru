//! The crystal-momentum selection rule of the two-body tensor over Bloch orbitals.
//!
//! The Coulomb interaction of a Born-von Karman supercell is invariant under the lattice
//! translations, so the element `<pq|rs> = (pr|qs)` of orbitals that are Bloch states of the
//! mesh momenta `k_p, k_q, k_r, k_s` vanishes unless `k_p + k_q = k_r + k_s` modulo the mesh. Of
//! the `N_k^4` blocks of the momentum labels only `N_k^3` survive, and so does a fraction
//! `1 / N_k` of the elements of the tensor.
//!
//! The rule is [`CrystalMomentum::conserves_modes`], the one the pools prune excitations with:
//! this module reads it (through [`CrystalMomentum::net_modes`]) and does not restate it, so the
//! pools and the Hamiltonian build cannot disagree. Every orbital has the one momentum it was
//! taken at (a k-space orbital that mixed two momenta is refused where the selection is built,
//! `BlochBasis::blocks` of `mandacaru-molecular`).
use crate::crystal::CrystalMomentum;
use mandacaru_math::{Error, Result};

/// The momentum of each orbital, and the rule that keeps an element of the two-body tensor of
/// those orbitals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MomentumBlocks {
    /// The mesh and the integer coordinates of each orbital's momentum.
    momentum: CrystalMomentum,
    /// Per mesh point (the flat index `(q0 * mesh[1] + q1) * mesh[2] + q2`), the ascending
    /// orbitals at it.
    members: Vec<Vec<usize>>,
}

impl MomentumBlocks {
    /// The rule for orbitals at the mesh points `points` (one per orbital, as flat indices
    /// `(q0 * mesh[1] + q1) * mesh[2] + q2`). A point outside the mesh raises.
    pub fn new(mesh: [usize; 3], points: Vec<usize>) -> Result<Self> {
        if mesh.contains(&0) {
            return Err(Error::Invalid(
                "a crystal-momentum selection needs positive mesh extents".into(),
            ));
        }
        let total = mesh.iter().product::<usize>();
        let mut members = vec![Vec::new(); total];
        let mut orbital_k = Vec::with_capacity(points.len());
        for (orbital, &k) in points.iter().enumerate() {
            if k >= total {
                return Err(Error::Invalid(format!(
                    "orbital {orbital} has no crystal momentum inside the {mesh:?} mesh"
                )));
            }
            members[k].push(orbital);
            orbital_k.push([
                (k / (mesh[1] * mesh[2])) as i64,
                ((k / mesh[2]) % mesh[1]) as i64,
                (k % mesh[2]) as i64,
            ]);
        }
        Ok(Self {
            momentum: CrystalMomentum { mesh, orbital_k },
            members,
        })
    }

    /// The number of orbitals.
    pub fn orbitals(&self) -> usize {
        self.momentum.orbital_k.len()
    }

    /// The number of mesh points, the extent of every mesh point index of this type.
    pub fn points(&self) -> usize {
        self.members.len()
    }

    /// The flat mesh point `(k0 * mesh[1] + k1) * mesh[2] + k2` of integer coordinates `k`.
    fn flat(&self, k: [i64; 3]) -> usize {
        let mesh = self.momentum.mesh;
        (k[0] as usize * mesh[1] + k[1] as usize) * mesh[2] + k[2] as usize
    }

    /// The mesh point of `orbital`.
    pub fn point(&self, orbital: usize) -> usize {
        self.flat(self.momentum.orbital_k[orbital])
    }

    /// The rule for the orbitals `orbitals` of this one, in that order (the active orbitals of a
    /// model that also holds its frozen core). An orbital outside the rule raises.
    pub fn select(&self, orbitals: &[usize]) -> Result<Self> {
        let points = orbitals
            .iter()
            .map(|&orbital| {
                if orbital < self.orbitals() {
                    Ok(self.point(orbital))
                } else {
                    Err(Error::Invalid(format!(
                        "orbital {orbital} is not one of the {} orbitals of the momentum rule",
                        self.orbitals()
                    )))
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Self::new(self.momentum.mesh, points)
    }

    /// The momentum transfer of the matrix element `(p, r)` of a one-body operator, `k_p - k_r`
    /// modulo the mesh, as a mesh point ([`CrystalMomentum::net_modes`] of `r -> p`). Two elements
    /// `(p, r)` and `(q, s)` are paired by [`Self::allows`] `(p, q, r, s)` exactly when their
    /// transfers are opposite: `transfer(p, r) == opposite(transfer(q, s))`.
    pub fn transfer(&self, p: usize, r: usize) -> usize {
        self.flat(self.momentum.net_modes(&[r], &[p]))
    }

    /// The mesh point `-k` modulo the mesh of the mesh point `point`.
    pub fn opposite(&self, point: usize) -> usize {
        let mesh = self.momentum.mesh;
        let k = [
            point / (mesh[1] * mesh[2]),
            (point / mesh[2]) % mesh[1],
            point % mesh[2],
        ];
        self.flat(std::array::from_fn(|axis| {
            ((mesh[axis] - k[axis]) % mesh[axis]) as i64
        }))
    }

    /// Whether every orbital's momentum is its own negative modulo the mesh (`k = 0` or the zone
    /// boundary of each axis), the only momenta a real orbital has. The packed two-body tensor
    /// of real orbitals stores one number per orbit of the eight-fold permutation symmetry and
    /// tests [`Self::allows`] at the orbit's representative, which stands for the whole orbit
    /// only then.
    pub fn is_self_conjugate(&self) -> bool {
        self.momentum.orbital_k.iter().all(|k| {
            k.iter()
                .zip(&self.momentum.mesh)
                .all(|(&c, &extent)| (2 * c).rem_euclid(extent as i64) == 0)
        })
    }

    /// Whether the element `<pq|rs> = (pr|qs)` may be nonzero: `k_p + k_q = k_r + k_s` modulo
    /// the mesh, that is [`CrystalMomentum::conserves_modes`] of `[r, s] -> [p, q]`.
    pub fn allows(&self, p: usize, q: usize, r: usize, s: usize) -> bool {
        self.momentum.conserves_modes(&[r, s], &[p, q])
    }

    /// Fills `out` with the orbitals `s`, ascending, that [`Self::allows`] `(p, q, r, s)`: those
    /// at the momentum `k_p + k_q - k_r` ([`CrystalMomentum::net_modes`]).
    pub fn targets(&self, p: usize, q: usize, r: usize, out: &mut Vec<usize>) {
        out.clear();
        let [k0, k1, k2] = self.momentum.net_modes(&[r], &[p, q]).map(|c| c as usize);
        let mesh = self.momentum.mesh;
        out.extend_from_slice(&self.members[(k0 * mesh[1] + k1) * mesh[2] + k2]);
    }
}
