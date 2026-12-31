//! The wavefunction half of the embedding: the Hamiltonian of A in B over a set of active
//! orbitals, in the form every quantum solver takes ([`Model`]).
//!
//! The orbitals of A are the canonical orbitals of its embedded Kohn-Sham operator in the space
//! orthogonal to the occupied orbitals of B ([`complement_basis`]), so that the Huzinaga
//! projector, which has no matrix element in that space, adds nothing to the wavefunction and the
//! energy of A is not penalized for a weight on B (the residual is reported, not assumed). The
//! lowest `frozen` orbitals of each spin are a frozen core; the next `active_orbitals` are the
//! active space, occupied orbitals first.
//!
//! The Hamiltonian is `H = sum_pq h_emb pq a+_p a_q + 1/2 sum <pq|rs> a+_p a+_q a_s a_r + E_0` with
//! `h_emb^s = h + v_emb^s + P_B^s` folded with the frozen core, and the constant
//!
//! `E_0 = E_nuc + E[gamma_A + gamma_B] - E[gamma_A] - sum_s Tr[v_emb^s gamma_A^s] + E_frozen`,
//!
//! so that the expectation value of a state of the active space is the WF-in-DFT energy
//! `E_WF[Psi] + E[gamma_A + gamma_B] - E[gamma_A] + sum_s Tr[(gamma_WF^s - gamma_A^s) v_emb^s]`
//! (the projector term `Tr[gamma_WF P_B]` vanishes in the space of A).
//!
//! The Hamiltonian is the Kohn-Sham model's own: its core operator (the frozen atomic one-center
//! difference of a PAW setup included) and its Coulomb integrals ([`MolecularIntegrals::same_level_eri`]:
//! the grid factors and the compensation pairs the Fock build's Hartree term has, plus the exact
//! sphere Hartree `1/2 (X - X0) DeltaW (X - X0)` of the PAW spheres, whose quadratic part
//! `1/2 X DeltaW X` is a set of one-center pair terms, the linear part `-DeltaW X0` in the
//! one-body operator and `1/2 X0 DeltaW X0` in the constant; a PAW-LCAO supercell does the same
//! with its crystal's tensor, with the spheres' exchange-correlation expanded to first order about
//! the empty spheres: [`MolecularIntegrals::paw_supercell_core`],
//! [`MolecularIntegrals::paw_supercell_constant`]).
//! The wavefunction and the functional then differ by the exchange-correlation alone, which is what
//! the embedding replaces, and the Hartree energy that the double-counting term subtracts is the
//! Hartree energy the wavefunction Hamiltonian adds.
//!
//! A spin-restricted embedding (equal alpha and beta, one orbital set) gives the spin-free model
//! whose pools keep the spin of an excitation. An unrestricted one has an alpha and a beta
//! orbital set and spin-dependent one-body operators, which the spin-free model cannot hold: it
//! gives the spin-blocked model (`2 n` spin orbitals, the first `n` alpha, the next `n` beta),
//! the form of the generalized (spinor) models, with the pools that form allows.
use super::operators::{complement_basis, congruence, hermitian_part, Matrix};
use super::subsystem::EmbeddedState;
use super::Embedding;
use crate::real::MolecularReal;
use crate::transform::{self, Model};
use crate::{invalid, MolecularIntegrals};
use mandacaru_math::{
    gemm::real_product,
    linalg::{eigen, real_eigen},
    product,
    storage::Sample,
    Result,
};
use mandacaru_paw::pair_leaves::PairCorrection;
use nalgebra::DMatrix;
use num_complex::Complex;
use serde_json::{json, Value};

/// Automatic `RI-MP2` or `DLPNO-MP2` natural-orbital compression applied to the embedded active
/// subsystem `A` inside PBET (strictly inside the subspace orthogonal to environment `B`).
#[derive(Clone, Debug)]
pub struct EmbeddedActiveSpace {
    /// `"ri-mp2"` or `"dlpno-mp2"`.
    pub method: String,
    /// Occupation window `(occ_min, occ_max)` in `(0, 2)` when threshold mode is requested.
    pub occ_window: Option<(f64, f64)>,
    /// Qubit-budget spatial orbital limit (`max_active_orbitals` or `max_qubits / 2`).
    pub max_active_orbitals: Option<usize>,
    /// Ranking metric for qubit-budget mode: `"occupation"` (`min(n, 2-n)`) or `"entropy"`.
    pub ranking: String,
    /// PNO occupation cutoff `T_CutPNO` (DLPNO-MP2 only).
    pub pno_cutoff: f64,
    /// Pair energy prescreening cutoff `T_CutPairs` in Hartree (DLPNO-MP2 only).
    pub pair_cutoff: f64,
    /// Semi-canonical mode `SC-DLPNO-MP2` (DLPNO-MP2 only).
    pub semicanonical: bool,
}

/// Two orbitals of a channel whose levels are closer than this (Hartree) belong to one shell the
/// environment splits: the occupied one and the empty one at the Aufbau boundary give two
/// determinants of one configuration (the two pi holes of a hydroxyl radical), which may belong
/// to different irreps of the molecule's symmetry. 50 mHa: measured on OH hydrogen bonded to a
/// water, the pi levels of the embedded Fock are 26 mHa apart while the two determinants differ
/// by 3.7 mHa of energy (the level splitting overstates it: the exchange splits an occupied from
/// an empty orbital of the same spin), and the next level is 0.45 Ha away.
pub const NEAR_DEGENERACY: f64 = 0.05;

/// An exchange of the occupied orbital at the Aufbau boundary of one channel with the empty
/// orbital just above it: the determinant of another configuration of a degenerate shell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Swap {
    pub channel: usize,
    /// The orbital index (after the frozen ones are counted) of the last occupied orbital; the
    /// first empty one is the next.
    pub occupied: usize,
    /// The level gap (Hartree) between the two.
    pub gap: f64,
}

/// The active space of A.
#[derive(Clone, Debug, Default)]
pub struct ActiveOptions {
    /// Doubly (restricted) or spin-wise frozen lowest orbitals of A.
    pub frozen: usize,
    /// Active orbitals per spin after the frozen ones; `None` is every orbital of the space of A.
    pub active_orbitals: Option<usize>,
    /// The radius (Bohr) around the atoms that carry A's region within which the basis functions
    /// span the orbitals of A beyond its occupied ones: the space of A is that of the functions
    /// of the atoms inside the radius (the buffer) with the occupied orbitals of A, orthogonal to
    /// B. `None`: every basis function.
    pub buffer: Option<f64>,
}

/// The pieces of the energy constant and the checks of a built Hamiltonian.
#[derive(Clone, Debug)]
pub struct HamiltonianReport<R: MolecularReal> {
    pub frozen: usize,
    pub active: usize,
    /// Active electrons per spin `[alpha, beta]`.
    pub electrons: [usize; 2],
    pub nuclear: R,
    /// The correction of the exchange's dropped `G = 0` term in a periodic supercell,
    /// `v_M N_A / 2` (zero for a molecule; see [`MolecularIntegrals::exchange_madelung`]).
    pub madelung: R,
    /// The second-order image error of the exchange of A in a periodic supercell,
    /// `c_ab sum_s Tr[g_s r_a (1 - g_s) r_b]` at the determinant of the occupied orbitals
    /// ([`super::image_exchange`]); zero for a molecule.
    pub quadrupole: R,
    /// `E[gamma_A + gamma_B] - E[gamma_A] - sum_s Tr[v_emb^s gamma_A^s]`.
    pub environment: R,
    /// The energy of the frozen core in the embedded one-body operator and its own repulsion.
    pub frozen_core: R,
    /// The largest `|<p|P_B|q>|` over the frozen and active orbitals: the Huzinaga projector
    /// has no weight in the space of A, so this is the rounding of the orthogonality.
    pub projector_residual: R,
    /// The total energy of the determinant of the occupied active orbitals in this Hamiltonian
    /// (HF-like treatment of A inside B, the embedded Kohn-Sham orbitals as orbitals).
    pub reference_energy: R,
    /// `"spin-free"` or `"spin-blocked"` ([module](self)).
    pub carrier: &'static str,
    /// The orbitals of the space of A (per spin, the smaller of the channels) the active window is
    /// taken from: the basis minus B's occupied orbitals, or the buffer's span.
    pub space: usize,
    /// Diagnostics of `RI-MP2` / `DLPNO-MP2` active-space compression on subsystem A, when used.
    pub active_space_summary: Option<Value>,
}

/// The model and what is needed to read it back.
pub struct EmbeddedHamiltonian<R: MolecularReal> {
    pub model: Model<R>,
    pub report: HamiltonianReport<R>,
    /// The frozen and active orbitals per channel (`m x (frozen + active)`, orthonormal frame).
    pub orbitals: Vec<Matrix<R>>,
    /// The whole space of A per channel, ascending, before any [`Swap`].
    pub space: Vec<Matrix<R>>,
    /// The column of `space` of each of `orbitals` per channel.
    pub order: Vec<Vec<usize>>,
}

/// The constant of the image-error operator and its value at the reference determinant.
struct ImageCorrection<R: MolecularReal> {
    constant: R,
    reference: R,
}

/// `<pq|rs>` of the orbital sets of two spins: `G(s1, s2)[p, q, r, s]` with `p, r` in the set of
/// `s1` and `q, s` in that of `s2`.
struct Blocks<R: MolecularReal> {
    n: usize,
    channels: usize,
    blocks: Vec<mandacaru_math::Buffer<Complex<R>>>,
}

impl<R: MolecularReal> Blocks<R> {
    fn get(&self, s1: usize, s2: usize, p: usize, q: usize, r: usize, s: usize) -> Complex<R> {
        let block = if self.channels == 1 { 0 } else { 2 * s1 + s2 };
        let n = self.n;
        self.blocks[block].as_slice()[((p * n + q) * n + r) * n + s]
    }
}

impl<R: MolecularReal> Embedding<R> {
    /// The orbitals of A in the space orthogonal to B, ascending in the level of the embedded
    /// operator `fock`: columns over the orthonormal frame.
    fn space_of_a(
        &self,
        integrals: &MolecularIntegrals<R>,
        fock: &Matrix<R>,
        channel: usize,
        buffer: Option<f64>,
    ) -> Result<(Matrix<R>, Vec<R>)> {
        let space = match buffer {
            None => complement_basis(&self.partition.gamma_b[channel], &self.metric)?,
            Some(radius) => self.buffered_space(integrals, channel, radius)?,
        };
        let reduced = hermitian_part(&congruence(fock, &space));
        let (levels, vectors) = eigen(reduced)?;
        Ok((&space * vectors, levels))
    }

    /// The `S`-orthonormal basis of the part of the space orthogonal to B that the buffer holds:
    /// the projection onto it of every basis function of the atoms within `radius` of an atom
    /// that carries A's region, and the occupied orbitals of A (which a function's projection
    /// need not contain). Every column is orthogonal to B's occupied orbitals.
    fn buffered_space(
        &self,
        integrals: &MolecularIntegrals<R>,
        channel: usize,
        radius: f64,
    ) -> Result<Matrix<R>> {
        let m = self.metric.nrows();
        let atom_of: Vec<usize> = integrals.basis.orbitals.iter().map(|o| o.atom).collect();
        let hosts: std::collections::BTreeSet<usize> = (0..m)
            .filter(|&mu| self.partition.region_rows[mu])
            .map(|mu| atom_of[mu])
            .collect();
        let positions = integrals.geometry.positions();
        let cell = integrals.geometry.cell();
        let pbc = integrals.geometry.pbc();
        // The distance of two atoms is the shortest over the images of a periodic cell, so a
        // neighbor across the boundary of a supercell is inside the buffer.
        let distance = |a: usize, b: usize| -> f64 {
            let shifts = |axis: usize| if pbc[axis] { -1i32..=1 } else { 0..=0 };
            let mut shortest = f64::INFINITY;
            for i in shifts(0) {
                for j in shifts(1) {
                    for k in shifts(2) {
                        let d: f64 = (0..3)
                            .map(|x| {
                                positions[a][x] - positions[b][x]
                                    + f64::from(i) * cell[0][x]
                                    + f64::from(j) * cell[1][x]
                                    + f64::from(k) * cell[2][x]
                            })
                            .map(|v| v * v)
                            .sum();
                        shortest = shortest.min(d);
                    }
                }
            }
            shortest.sqrt()
        };
        let near = |atom: usize| hosts.iter().any(|&host| distance(atom, host) <= radius);
        let rows: Vec<usize> = (0..m).filter(|&mu| near(atom_of[mu])).collect();
        let outside = Matrix::<R>::identity(m, m) - &self.partition.gamma_b[channel] * &self.metric;
        let occupied = &self.partition.gamma_a[channel] * &self.metric;
        let candidates = Matrix::<R>::from_fn(m, rows.len() + m, |i, j| {
            if j < rows.len() {
                outside[(i, rows[j])]
            } else {
                occupied[(i, j - rows.len())]
            }
        });
        // Orthonormalize the span (the candidates are far from independent).
        let gram = hermitian_part(&(candidates.adjoint() * &self.metric * &candidates));
        let (values, vectors) = eigen(gram)?;
        let floor = values.iter().fold(R::ZERO, |top, v| top.larger(*v))
            * R::constant(
                if R::precision() == mandacaru_math::storage::Precision::Float32 {
                    1e-4
                } else {
                    1e-9
                },
            );
        let kept: Vec<usize> = (0..values.len()).filter(|&i| values[i] > floor).collect();
        let columns = Matrix::<R>::from_fn(vectors.nrows(), kept.len(), |i, j| {
            vectors[(i, kept[j])] * Complex::new(R::ONE / values[kept[j]].root(), R::ZERO)
        });
        Ok(candidates * columns)
    }

    /// The center of the region of A: the atoms that host its rows, about the first of them
    /// (minimum image on a periodic cell), in Bohr.
    fn region_center(&self, integrals: &MolecularIntegrals<R>) -> [f64; 3] {
        let atom_of: Vec<usize> = integrals.basis.orbitals.iter().map(|o| o.atom).collect();
        let hosts: std::collections::BTreeSet<usize> = (0..self.metric.nrows())
            .filter(|&mu| self.partition.region_rows[mu])
            .map(|mu| atom_of[mu])
            .collect();
        let positions = integrals.geometry.positions();
        let Some(&first) = hosts.iter().next() else {
            return [0.; 3];
        };
        let cell = integrals.geometry.cell();
        let mut center = [0.; 3];
        for &atom in &hosts {
            let d = super::image_exchange::minimum_image(cell, positions[atom], positions[first]);
            for x in 0..3 {
                center[x] += d[x] / hosts.len() as f64;
            }
        }
        std::array::from_fn(|x| positions[first][x] + center[x])
    }

    /// Adds the image-error operator of the exchange of A to the one-body operators `h_emb` and
    /// the Coulomb blocks `g` over the orbital sets `sets` (`occupied` orbitals per spin, the
    /// frozen first), and returns its constant and its value at the reference determinant.
    fn image_correction(
        &self,
        integrals: &MolecularIntegrals<R>,
        sets: &[Matrix<R>],
        occupied: [usize; 2],
        h_emb: &mut [Matrix<R>],
        g: &mut Blocks<R>,
    ) -> Result<ImageCorrection<R>> {
        let none = ImageCorrection {
            constant: R::ZERO,
            reference: R::ZERO,
        };
        let center = self.region_center(integrals);
        let Some(moments) = integrals.image_moments(&self.functional, center)? else {
            return Ok(none);
        };
        let c = moments.quadrupole;
        let channels = sets.len();
        let nt = g.n;
        let lift = |x: &DMatrix<R>| x.map(|v| Complex::new(v, R::ZERO));
        let dipole: Vec<Vec<Matrix<R>>> = (0..channels)
            .map(|s| {
                (0..3)
                    .map(|a| congruence(&lift(&moments.dipole[a]), &sets[s]))
                    .collect()
            })
            .collect();
        let second: Vec<Vec<Vec<Matrix<R>>>> = (0..channels)
            .map(|s| {
                (0..3)
                    .map(|a| {
                        (0..3)
                            .map(|b| congruence(&lift(&moments.second[a][b]), &sets[s]))
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let ch = |spin: usize| if channels == 1 { 0 } else { spin };
        // The dipole of the reference determinant (both spins, the frozen orbitals included).
        let mut d = [R::ZERO; 3];
        for spin in 0..2 {
            for i in 0..occupied[spin] {
                for (a, d) in d.iter_mut().enumerate() {
                    *d += dipole[ch(spin)][a][(i, i)].re;
                }
            }
        }
        let weight = |a: usize, b: usize| R::constant(c[a][b]);
        // One-body: c_ab M_ab - 2 c_ab d_a D_b.
        for (channel, h) in h_emb.iter_mut().enumerate() {
            for a in 0..3 {
                for b in 0..3 {
                    *h += &second[channel][a][b] * Complex::new(weight(a, b), R::ZERO);
                    *h -= &dipole[channel][b]
                        * Complex::new(R::constant(2.) * weight(a, b) * d[a], R::ZERO);
                }
            }
        }
        // Two-body: <pq|rs> += 2 c_ab D_a[p, r] D_b[q, s].
        for s1 in 0..channels {
            for s2 in 0..channels {
                let block = if channels == 1 { 0 } else { 2 * s1 + s2 };
                let out = g.blocks[block].as_mut_slice();
                for a in 0..3 {
                    for b in 0..3 {
                        let w = Complex::new(R::constant(2.) * weight(a, b), R::ZERO);
                        for p in 0..nt {
                            for q in 0..nt {
                                for r in 0..nt {
                                    let left = dipole[s1][a][(p, r)] * w;
                                    for s in 0..nt {
                                        out[((p * nt + q) * nt + r) * nt + s] +=
                                            left * dipole[s2][b][(q, s)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut constant = R::ZERO;
        let mut reference = R::ZERO;
        for a in 0..3 {
            for b in 0..3 {
                constant += weight(a, b) * d[a] * d[b];
            }
        }
        // The value at the reference determinant: c_ab sum_s (Tr[g M_ab] - Tr[g D_a g D_b]).
        for spin in 0..2 {
            let set = ch(spin);
            for a in 0..3 {
                for b in 0..3 {
                    let mut value = R::ZERO;
                    for i in 0..occupied[spin] {
                        value += second[set][a][b][(i, i)].re;
                        for j in 0..occupied[spin] {
                            value -= (dipole[set][a][(i, j)] * dipole[set][b][(j, i)]).re;
                        }
                    }
                    reference += weight(a, b) * value;
                }
            }
        }
        Ok(ImageCorrection {
            constant,
            reference,
        })
    }

    /// The active-space Hamiltonian of A in B ([module](self)) over the embedded Kohn-Sham
    /// orbitals of `state`.
    pub fn hamiltonian(
        &self,
        integrals: &MolecularIntegrals<R>,
        state: &EmbeddedState<R>,
        options: &ActiveOptions,
    ) -> Result<EmbeddedHamiltonian<R>> {
        self.hamiltonian_with(integrals, state, options, None)
    }

    /// The boundary exchanges that give another determinant of a near-degenerate shell
    /// ([`NEAR_DEGENERACY`]): per spin channel of an open-shell reference, the last occupied
    /// orbital of the window and the first empty one, when their levels lie within the
    /// threshold. Empty for a closed shell and when the boundary is not degenerate.
    pub fn swaps(
        &self,
        integrals: &MolecularIntegrals<R>,
        state: &EmbeddedState<R>,
        options: &ActiveOptions,
    ) -> Result<Vec<Swap>> {
        let channels = self.partition.channels;
        let occupied = self.partition.report.n_a;
        let mut found = Vec::new();
        if channels == 1 {
            return Ok(found);
        }
        for channel in 0..channels {
            let (orbitals, levels) =
                self.space_of_a(integrals, &state.fock[channel], channel, options.buffer)?;
            let last = occupied[channel.min(1)];
            if last == 0 || last >= orbitals.ncols() || last <= options.frozen {
                continue;
            }
            let window = options.frozen + options.active_orbitals.unwrap_or(orbitals.ncols());
            if last >= window {
                continue;
            }
            let gap = (levels[last] - levels[last - 1]).widen();
            if gap.abs() < NEAR_DEGENERACY {
                found.push(Swap {
                    channel,
                    occupied: last - 1,
                    gap,
                });
            }
        }
        Ok(found)
    }

    /// [`Self::hamiltonian`] with the occupied and the empty orbital of `swap` exchanged in
    /// their channel: the same operator over the same orbitals, with the determinant of another
    /// configuration of the degenerate shell as the reference.
    pub fn hamiltonian_with(
        &self,
        integrals: &MolecularIntegrals<R>,
        state: &EmbeddedState<R>,
        options: &ActiveOptions,
        swap: Option<&Swap>,
    ) -> Result<EmbeddedHamiltonian<R>> {
        self.hamiltonian_compressed(integrals, state, options, swap, None)
    }

    /// [`Self::hamiltonian_with`] with optional `RI-MP2` / `DLPNO-MP2` natural-orbital compression
    /// strictly inside subsystem A's space orthogonal to environment B.
    pub fn hamiltonian_compressed(
        &self,
        integrals: &MolecularIntegrals<R>,
        state: &EmbeddedState<R>,
        options: &ActiveOptions,
        swap: Option<&Swap>,
        active_space: Option<&EmbeddedActiveSpace>,
    ) -> Result<EmbeddedHamiltonian<R>> {
        let ctx = &integrals.context;
        let channels = self.partition.channels;
        let occupied = self.partition.report.n_a;
        let mut frozen = options.frozen;
        let h = integrals.same_level_core(&self.functional)?;
        // The orbitals of each channel: frozen then active.
        let mut spaces = Vec::with_capacity(channels);
        let mut levels_all = Vec::with_capacity(channels);
        for channel in 0..channels {
            let (orbitals, levels) =
                self.space_of_a(integrals, &state.fock[channel], channel, options.buffer)?;
            if frozen > occupied[channel.min(1)] {
                return Err(invalid(format!(
                    "{frozen} frozen orbitals of A, which holds {} electrons of this spin",
                    occupied[channel.min(1)]
                )));
            }
            spaces.push(orbitals);
            levels_all.push(levels);
        }
        let full = spaces.clone();
        if let Some(swap) = swap {
            spaces[swap.channel].swap_columns(swap.occupied, swap.occupied + 1);
        }
        // Every channel has the same number of active orbitals: the most the smallest space holds.
        let room = spaces.iter().map(|c| c.ncols()).min().unwrap_or(0);
        let mut active_space_summary = None;
        let (active, sets, order) = if let Some(as_spec) = active_space {
            let (new_frozen, new_active, new_sets, new_order, summary) = self
                .compress_embedded_active_space(
                    integrals,
                    &spaces,
                    &levels_all,
                    occupied,
                    frozen,
                    options.active_orbitals,
                    as_spec,
                )?;
            frozen = new_frozen;
            active_space_summary = Some(summary);
            (new_active, new_sets, new_order)
        } else {
            let widest = occupied[0].max(occupied[1]) - frozen;
            let active = options.active_orbitals.unwrap_or(room - frozen);
            if active < widest || frozen + active > room {
                return Err(invalid(format!(
                    "the active space of A needs between {widest} and {} orbitals per spin after \
                     {frozen} frozen, not {active}",
                    room - frozen
                )));
            }
            let nt = frozen + active;
            let sets: Vec<Matrix<R>> = spaces
                .into_iter()
                .map(|c| c.columns(0, nt).into_owned())
                .collect();
            let order: Vec<Vec<usize>> = (0..channels)
                .map(|channel| {
                    let mut order: Vec<usize> = (0..nt).collect();
                    if let Some(swap) = swap.filter(|swap| swap.channel == channel) {
                        order.swap(swap.occupied, swap.occupied + 1);
                    }
                    order
                })
                .collect();
            (active, sets, order)
        };
        let nt = frozen + active;
        // The one-body operator of each channel in its orbitals.
        let one_body = |channel: usize| {
            let operator = &h + &self.potential.v_emb[channel] + &self.potential.p_b[channel];
            hermitian_part(&congruence(&operator, &sets[channel]))
        };
        let mut h_emb: Vec<Matrix<R>> = (0..channels).map(one_body).collect();
        let projector_residual = (0..channels).fold(R::ZERO, |worst, channel| {
            let reduced = congruence(&self.potential.p_b[channel], &sets[channel]);
            worst.larger(super::operators::largest(&reduced))
        });
        // The two-electron integrals over the orbital sets.
        let eri = integrals.same_level_eri()?;
        let mut blocks = Vec::new();
        for s1 in 0..channels {
            for s2 in 0..channels {
                blocks.push(transform::four(
                    ctx,
                    &eri,
                    [&sets[s1], &sets[s2], &sets[s1], &sets[s2]],
                )?);
            }
        }
        let mut g = Blocks {
            n: nt,
            channels,
            blocks,
        };
        let ch = |spin: usize| if channels == 1 { 0 } else { spin };
        // The second-order image error of the exchange in a periodic supercell, as an operator
        // over the frozen and active orbitals ([`super::image_exchange`]).
        let image = self.image_correction(integrals, &sets, occupied, &mut h_emb, &mut g)?;
        // Frozen core: its energy and its field on the active orbitals.
        let half = R::constant(0.5);
        let mut frozen_core = R::ZERO;
        for s1 in 0..2 {
            for i in 0..frozen {
                frozen_core += h_emb[ch(s1)][(i, i)].re;
                for s2 in 0..2 {
                    for j in 0..frozen {
                        let mut v = g.get(s1, s2, i, j, i, j).re;
                        if s1 == s2 {
                            v -= g.get(s1, s1, i, j, j, i).re;
                        }
                        frozen_core += half * v;
                    }
                }
            }
        }
        let effective = |spin: usize, p: usize, q: usize| -> Complex<R> {
            let (p, q) = (frozen + p, frozen + q);
            let mut value = h_emb[ch(spin)][(p, q)];
            for s2 in 0..2 {
                for i in 0..frozen {
                    value += g.get(spin, s2, p, i, q, i);
                    if s2 == spin {
                        value -= g.get(spin, spin, p, i, i, q);
                    }
                }
            }
            value
        };
        let total_electrons =
            occupied.iter().sum::<usize>() + self.partition.report.n_b.iter().sum::<usize>();
        let nuclear = integrals.nuclear_for(total_electrons);
        let environment = self.potential.constant(&self.partition.gamma_a);
        // The exact exchange of A in a periodic supercell lacks the `G = 0` term of its Coulomb
        // kernel: for orthonormal orbitals it is the constant `-v_M N_A / 2` per electron count
        // of A (`v_M` the Madelung constant, negative), which the correction restores. The
        // environment's exchange is the functional's and has no such term.
        let a_electrons: usize = occupied.iter().sum();
        let madelung = R::constant(0.5 * integrals.exchange_madelung()? * a_electrons as f64);
        let constant = nuclear
            + image.constant
            + environment
            + frozen_core
            + integrals.same_level_constant(&self.functional, total_electrons)?
            + madelung;
        let electrons = [occupied[0] - frozen, occupied[1] - frozen];
        // The energy of the determinant of the occupied active orbitals.
        let mut reference = constant;
        for s1 in 0..2 {
            for i in 0..electrons[s1] {
                reference += effective(s1, i, i).re;
                for s2 in 0..2 {
                    for j in 0..electrons[s2] {
                        let (a, b) = (frozen + i, frozen + j);
                        let mut v = g.get(s1, s2, a, b, a, b).re;
                        if s1 == s2 {
                            v -= g.get(s1, s1, a, b, b, a).re;
                        }
                        reference += half * v;
                    }
                }
            }
        }
        let n = active;
        let model = if channels == 1 {
            let mut one = ctx.allocate::<Complex<R>>(product(&[n, n])?)?;
            for p in 0..n {
                for q in 0..n {
                    one.as_mut_slice()[p * n + q] = effective(0, p, q);
                }
            }
            let mut two = ctx.allocate::<Complex<R>>(product(&[n, n, n, n])?)?;
            for p in 0..n {
                for q in 0..n {
                    for r in 0..n {
                        for s in 0..n {
                            two.as_mut_slice()[((p * n + q) * n + r) * n + s] =
                                g.get(0, 0, frozen + p, frozen + q, frozen + r, frozen + s);
                        }
                    }
                }
            }
            Model::new(ctx, n, electrons, one, two, constant, false)?
        } else {
            let w = 2 * n;
            let mut one = ctx.allocate::<Complex<R>>(product(&[w, w])?)?;
            for spin in 0..2 {
                for p in 0..n {
                    for q in 0..n {
                        one.as_mut_slice()[(spin * n + p) * w + spin * n + q] =
                            effective(spin, p, q);
                    }
                }
            }
            let mut two = ctx.allocate::<Complex<R>>(product(&[w, w, w, w])?)?;
            for s1 in 0..2 {
                for s2 in 0..2 {
                    for p in 0..n {
                        for q in 0..n {
                            for r in 0..n {
                                for s in 0..n {
                                    let index = (((s1 * n + p) * w + s2 * n + q) * w + s1 * n + r)
                                        * w
                                        + s2 * n
                                        + s;
                                    two.as_mut_slice()[index] = g.get(
                                        s1,
                                        s2,
                                        frozen + p,
                                        frozen + q,
                                        frozen + r,
                                        frozen + s,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            Model::new(ctx, n, electrons, one, two, constant, true)?
        };
        let carrier = if channels == 1 {
            "spin-free"
        } else {
            "spin-blocked"
        };
        Ok(EmbeddedHamiltonian {
            model,
            report: HamiltonianReport {
                frozen,
                active,
                electrons,
                nuclear,
                madelung,
                quadrupole: image.reference,
                environment,
                frozen_core,
                projector_residual,
                reference_energy: reference,
                carrier,
                space: room,
                active_space_summary,
            },
            orbitals: sets,
            space: full,
            order,
        })
    }

    /// Compress subsystem A's space orthogonal to B using 3-index `RI-MP2` or `DLPNO-MP2`
    /// natural orbitals. Unselected doubly-occupied NOs are folded cleanly into `frozen_eff`,
    /// preserving the exact embedded reference determinant and strict orthogonality to B.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn compress_embedded_active_space(
        &self,
        integrals: &MolecularIntegrals<R>,
        spaces: &[Matrix<R>],
        levels_all: &[Vec<R>],
        occupied: [usize; 2],
        frozen_core: usize,
        explicit_active: Option<usize>,
        as_spec: &EmbeddedActiveSpace,
    ) -> Result<(usize, usize, Vec<Matrix<R>>, Vec<Vec<usize>>, Value)> {
        if std::mem::size_of::<R>() == 4 {
            return Err(mandacaru_math::Error::Unsupported(
                "embedded RI-MP2 / DLPNO-MP2 active-space selection is built at float64 only"
                    .into(),
            ));
        }
        let channels = spaces.len();
        let m = self.metric.nrows();
        let score_occ = |n: f64| -> f64 {
            let n = n.clamp(0.0, 2.0);
            if as_spec.ranking == "entropy" {
                let p = (0.5 * n).clamp(1e-15, 1.0 - 1e-15);
                -(p * p.ln() + (1.0 - p) * (1.0 - p).ln())
            } else {
                n.min(2.0 - n)
            }
        };
        if channels == 1 {
            let c_space = &spaces[0];
            let lv = &levels_all[0];
            let n_space = c_space.ncols();
            let n_occ_tot = occupied[0];
            let n_o = n_occ_tot.saturating_sub(frozen_core);
            let n_v = n_space.saturating_sub(n_occ_tot);
            if n_o == 0 || n_v == 0 {
                return Err(invalid(
                    "embedded MP2 active-space compression needs correlated occupied and virtual orbitals of A",
                ));
            }
            let c_occ = DMatrix::from_fn(m, n_o, |mu, i| c_space[(mu, frozen_core + i)].re);
            let c_virt = DMatrix::from_fn(m, n_v, |mu, a| c_space[(mu, n_occ_tot + a)].re);
            let eps_o = &lv[frozen_core..n_occ_tot];
            let eps_v = &lv[n_occ_tot..n_space];
            let (e_corr, doo, dvv) = if as_spec.method == "dlpno-mp2" {
                crate::ri_mp2::embedded_dlpno_closed_shell_blocks(
                    integrals,
                    &c_occ,
                    &c_virt,
                    eps_o,
                    eps_v,
                    as_spec.pno_cutoff,
                    as_spec.pair_cutoff,
                    as_spec.semicanonical,
                )?
            } else {
                crate::ri_mp2::closed_shell_blocks(integrals, &c_occ, &c_virt, eps_o, eps_v)?
            };
            let two = R::constant(2.);
            let (o_vals, o_vecs) = real_eigen(DMatrix::<R>::identity(n_o, n_o) * two + &doo)?;
            let (v_vals, v_vecs) = real_eigen(dvv)?;
            // Rotate occupied and virtual blocks strictly inside `c_space` (descending NOONs).
            let u_occ = DMatrix::from_fn(n_o, n_o, |r, j| o_vecs[(r, n_o - 1 - j)]);
            let u_virt = DMatrix::from_fn(n_v, n_v, |r, j| v_vecs[(r, n_v - 1 - j)]);
            let c_occ_no = real_product(&c_occ, &u_occ);
            let c_virt_no = real_product(&c_virt, &u_virt);
            let occ_noons: Vec<f64> = (0..n_o).map(|j| o_vals[n_o - 1 - j].report()).collect();
            let virt_noons: Vec<f64> = (0..n_v).map(|j| v_vals[n_v - 1 - j].report()).collect();

            // Select active occupied (`0..n_o`) and active virtual (`0..n_v`) natural orbitals.
            let mut active_occ: Vec<usize> = (0..n_o).collect();
            let mut active_virt: Vec<usize> = (0..n_v).collect();
            if let Some((occ_min, occ_max)) = as_spec.occ_window {
                active_occ.retain(|&i| occ_noons[i] <= occ_max);
                active_virt.retain(|&a| virt_noons[a] >= occ_min);
                if active_occ.is_empty() {
                    active_occ.push(n_o - 1);
                }
                if active_virt.is_empty() {
                    active_virt.push(0);
                }
            }
            let budget = as_spec.max_active_orbitals.or(explicit_active);
            if let Some(budget) = budget {
                if budget < 2 {
                    return Err(invalid(
                        "embedded MP2 active-space budget must be at least 2 spatial orbitals",
                    ));
                }
                let mut occ_ranked = active_occ.clone();
                let mut virt_ranked = active_virt.clone();
                occ_ranked.sort_by(|&a, &b| {
                    score_occ(occ_noons[b])
                        .total_cmp(&score_occ(occ_noons[a]))
                        .then_with(|| b.cmp(&a))
                });
                virt_ranked.sort_by(|&a, &b| {
                    score_occ(virt_noons[b])
                        .total_cmp(&score_occ(virt_noons[a]))
                        .then_with(|| a.cmp(&b))
                });
                let mut chosen_occ = Vec::new();
                let mut chosen_virt = Vec::new();
                if !occ_ranked.is_empty() && !virt_ranked.is_empty() {
                    chosen_occ.push(occ_ranked.remove(0));
                    chosen_virt.push(virt_ranked.remove(0));
                }
                // Rank remaining occupied and virtual candidates together by correlation score.
                let mut pool: Vec<(bool, usize, f64)> = occ_ranked
                    .into_iter()
                    .map(|i| (true, i, score_occ(occ_noons[i])))
                    .chain(
                        virt_ranked
                            .into_iter()
                            .map(|a| (false, a, score_occ(virt_noons[a]))),
                    )
                    .collect();
                pool.sort_by(|a, b| b.2.total_cmp(&a.2));
                for (is_occ, idx, _) in pool {
                    if chosen_occ.len() + chosen_virt.len() >= budget {
                        break;
                    }
                    if is_occ {
                        chosen_occ.push(idx);
                    } else {
                        chosen_virt.push(idx);
                    }
                }
                chosen_occ.sort_unstable();
                chosen_virt.sort_unstable();
                active_occ = chosen_occ;
                active_virt = chosen_virt;
            }
            let inactive_occ: Vec<usize> = (0..n_o).filter(|i| !active_occ.contains(i)).collect();
            let frozen_eff = frozen_core + inactive_occ.len();
            let active_eff = active_occ.len() + active_virt.len();
            let nt = frozen_eff + active_eff;
            let mut set = Matrix::<R>::zeros(m, nt);
            // Columns `0..frozen_core`: original frozen core of A.
            for slot in 0..frozen_core {
                set.set_column(slot, &c_space.column(slot));
            }
            // Columns `frozen_core..frozen_eff`: inactive doubly-occupied NOs folded into E_core/h_eff.
            for (k, &idx) in inactive_occ.iter().enumerate() {
                for mu in 0..m {
                    set[(mu, frozen_core + k)] = Complex::new(c_occ_no[(mu, idx)], R::ZERO);
                }
            }
            // Columns `frozen_eff..n_occ_tot`: active occupied NOs of A.
            for (k, &idx) in active_occ.iter().enumerate() {
                for mu in 0..m {
                    set[(mu, frozen_eff + k)] = Complex::new(c_occ_no[(mu, idx)], R::ZERO);
                }
            }
            // Columns `n_occ_tot..nt`: active virtual NOs of A.
            for (k, &idx) in active_virt.iter().enumerate() {
                for mu in 0..m {
                    set[(mu, n_occ_tot + k)] = Complex::new(c_virt_no[(mu, idx)], R::ZERO);
                }
            }
            let mut all_noons = vec![2.0; frozen_core];
            all_noons.extend_from_slice(&occ_noons);
            all_noons.extend_from_slice(&virt_noons);
            let first_act = occ_noons[*active_occ.first().unwrap()];
            let last_act = virt_noons[*active_virt.last().unwrap()];
            let summary = json!({
                "method": as_spec.method,
                "mp2_correlation_Ha": e_corr.widen(),
                "frozen_orbitals": frozen_eff,
                "active_orbitals": active_eff,
                "active_electrons": [active_occ.len(), active_occ.len()],
                "virtual_deleted": n_v - active_virt.len(),
                "qubits": 2 * active_eff,
                "boundary_occupations": [first_act, last_act],
                "occupations": all_noons,
            });
            Ok((
                frozen_eff,
                active_eff,
                vec![set],
                vec![(0..nt).collect()],
                summary,
            ))
        } else {
            if as_spec.method == "dlpno-mp2" {
                return Err(mandacaru_math::Error::Unsupported(
                    "open-shell embedded active-space compression currently supports method='ri-mp2'"
                        .into(),
                ));
            }
            let n_a = occupied[0];
            let n_b = occupied[1];
            let (n_sa, n_sb) = (spaces[0].ncols(), spaces[1].ncols());
            let (n_oa, n_va) = (n_a.saturating_sub(frozen_core), n_sa.saturating_sub(n_a));
            let (n_ob, n_vb) = (n_b.saturating_sub(frozen_core), n_sb.saturating_sub(n_b));
            let ca_occ = DMatrix::from_fn(m, n_oa, |mu, i| spaces[0][(mu, frozen_core + i)].re);
            let ca_virt = DMatrix::from_fn(m, n_va, |mu, a| spaces[0][(mu, n_a + a)].re);
            let cb_occ = DMatrix::from_fn(m, n_ob, |mu, i| spaces[1][(mu, frozen_core + i)].re);
            let cb_virt = DMatrix::from_fn(m, n_vb, |mu, a| spaces[1][(mu, n_b + a)].re);
            let (e_corr, [dooa, doob], [dvva, dvvb]) = crate::ri_mp2::open_shell_blocks(
                integrals,
                &ca_occ,
                &ca_virt,
                &cb_occ,
                &cb_virt,
                &levels_all[0][frozen_core..n_a],
                &levels_all[0][n_a..n_sa],
                &levels_all[1][frozen_core..n_b],
                &levels_all[1][n_b..n_sb],
            )?;
            let rotate_spin = |c_sp: &Matrix<R>,
                               c_o: &DMatrix<R>,
                               c_v: &DMatrix<R>,
                               doo: DMatrix<R>,
                               dvv: DMatrix<R>|
             -> Result<(DMatrix<R>, DMatrix<R>, Vec<f64>, Vec<f64>)> {
                let no = c_o.ncols();
                let nv = c_v.ncols();
                let (o_no, o_noons) = if no > 0 {
                    let (vals, vecs) = real_eigen(DMatrix::<R>::identity(no, no) + &doo)?;
                    let u = DMatrix::from_fn(no, no, |r, j| vecs[(r, no - 1 - j)]);
                    let occs = (0..no).map(|j| vals[no - 1 - j].report()).collect();
                    (real_product(c_o, &u), occs)
                } else {
                    (DMatrix::zeros(m, 0), Vec::new())
                };
                let (v_no, v_noons) = if nv > 0 {
                    let (vals, vecs) = real_eigen(dvv)?;
                    let u = DMatrix::from_fn(nv, nv, |r, j| vecs[(r, nv - 1 - j)]);
                    let occs = (0..nv).map(|j| vals[nv - 1 - j].report()).collect();
                    (real_product(c_v, &u), occs)
                } else {
                    (DMatrix::zeros(m, 0), Vec::new())
                };
                let _ = c_sp;
                Ok((o_no, v_no, o_noons, v_noons))
            };
            let (ca_o_no, ca_v_no, oa_noons, va_noons) =
                rotate_spin(&spaces[0], &ca_occ, &ca_virt, dooa, dvva)?;
            let (cb_o_no, cb_v_no, ob_noons, vb_noons) =
                rotate_spin(&spaces[1], &cb_occ, &cb_virt, doob, dvvb)?;
            let room = n_sa.min(n_sb);
            let widest = n_a.max(n_b) - frozen_core;
            let mut active_eff = as_spec
                .max_active_orbitals
                .or(explicit_active)
                .unwrap_or_else(|| {
                    if let Some((occ_min, _)) = as_spec.occ_window {
                        let ka = va_noons.iter().filter(|&&v| v >= 0.5 * occ_min).count();
                        let kb = vb_noons.iter().filter(|&&v| v >= 0.5 * occ_min).count();
                        (widest + ka.max(kb).max(1)).min(room - frozen_core)
                    } else {
                        room - frozen_core
                    }
                });
            active_eff = active_eff.max(widest).min(room - frozen_core);
            let nt = frozen_core + active_eff;
            let build_set =
                |c_sp: &Matrix<R>, n_occ_s: usize, co: &DMatrix<R>, cv: &DMatrix<R>| -> Matrix<R> {
                    let mut set = Matrix::<R>::zeros(m, nt);
                    for slot in 0..frozen_core {
                        set.set_column(slot, &c_sp.column(slot));
                    }
                    for i in 0..co.ncols() {
                        for mu in 0..m {
                            set[(mu, frozen_core + i)] = Complex::new(co[(mu, i)], R::ZERO);
                        }
                    }
                    let nv_keep = nt - n_occ_s;
                    for a in 0..nv_keep {
                        for mu in 0..m {
                            set[(mu, n_occ_s + a)] = Complex::new(cv[(mu, a)], R::ZERO);
                        }
                    }
                    set
                };
            let set_a = build_set(&spaces[0], n_a, &ca_o_no, &ca_v_no);
            let set_b = build_set(&spaces[1], n_b, &cb_o_no, &cb_v_no);
            let summary = json!({
                "method": as_spec.method,
                "mp2_correlation_Ha": e_corr.widen(),
                "frozen_orbitals": frozen_core,
                "active_orbitals": active_eff,
                "active_electrons": [n_a - frozen_core, n_b - frozen_core],
                "virtual_deleted": room - nt,
                "qubits": 2 * active_eff,
                "occupations_alpha": oa_noons.iter().chain(&va_noons).copied().collect::<Vec<f64>>(),
                "occupations_beta": ob_noons.iter().chain(&vb_noons).copied().collect::<Vec<f64>>(),
            });
            Ok((
                frozen_core,
                active_eff,
                vec![set_a, set_b],
                vec![(0..nt).collect(), (0..nt).collect()],
                summary,
            ))
        }
    }
}

/// The terms of the energy of spin densities `d` in the Hamiltonian of the embedding, which are
/// the Kohn-Sham model's own where it has them.
pub struct SameLevelEnergy<R: MolecularReal> {
    /// `Tr[h d]` over the spins, `h` the Kohn-Sham core operator.
    pub one_body: R,
    /// The Coulomb energy of the total density.
    pub hartree: R,
    /// The exact exchange energy (same-spin), negative.
    pub exchange: R,
    /// The PAW constant of the setup.
    pub constant: R,
}

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The Coulomb integrals of the Hamiltonian of an embedding: those of
    /// [`Self::eri`] with the pair correction of the Kohn-Sham model (the dense compensation
    /// leaves and the quadratic part of the spheres' exact Hartree) in place of the Hartree-Fock
    /// model's. An all-electron molecule has one set. A PAW-LCAO supercell keeps its own: the
    /// pair columns of the crystal's electrostatics and the one-center remainder
    /// `1/2 X DeltaW X` of its spheres.
    pub fn same_level_eri(&self) -> Result<std::sync::Arc<crate::integrals::Eri<R>>> {
        use crate::integrals::Eri;
        let whole = R::whole_eri(self)?;
        // A PAW-LCAO supercell has no Kohn-Sham pair correction of its own: its integrals are the
        // pair columns of the crystal's electrostatics and the one-center remainder
        // `1/2 X DeltaW X` of the spheres, which is the quadratic part of the crystal's exact sphere
        // Hartree `1/2 (X - X0) DeltaW (X - X0)` (its linear part is in the one-body operator
        // [`Self::paw_supercell_core`], its constant in [`Self::paw_supercell_constant`]).
        if self.paw_supercell.is_some() {
            return Ok(whole);
        }
        let Some(ks) = self.corrections.as_ref().and_then(|c| c.dft.as_ref()) else {
            return Ok(whole);
        };
        match whole.as_ref() {
            Eri::Augmented { m, base, .. } => {
                let spheres = self.sphere_hartree_leaves();
                let correction = if spheres.is_empty() {
                    ks.pairs.dense_part(self.context.reserve(0)?)
                } else {
                    let count = ks.pairs.dense().count() + spheres.len();
                    let memory = self.context.reserve(product(&[count, *m, *m, 8])?)?;
                    let leaves = ks
                        .pairs
                        .dense()
                        .map(|(w, l)| (w, l.clone()))
                        .chain(
                            spheres
                                .iter()
                                .map(|(w, g, _)| (w.widen(), g.map(Sample::widen))),
                        )
                        .collect();
                    PairCorrection::dense_only(leaves, memory)
                };
                Ok(std::sync::Arc::new(Eri::Augmented {
                    m: *m,
                    base: base.clone(),
                    correction: std::sync::Arc::new(correction),
                }))
            }
            _ => Err(invalid(
                "the Coulomb integrals of a PAW setup carry no pair correction to replace",
            )),
        }
    }

    /// The pair leaves of the spheres' exact Hartree that a PAW molecule's Kohn-Sham energy holds
    /// beyond the datasets' linearized one-center terms (none without spheres, and none for a
    /// PAW-LCAO supercell, whose crystal carries its own).
    fn sphere_hartree_leaves(&self) -> Vec<(R, DMatrix<R>, R)> {
        if self.paw_supercell.is_some() {
            return Vec::new();
        }
        self.corrections
            .as_ref()
            .and_then(|c| c.spheres.as_ref())
            .map_or_else(Vec::new, |s| s.hartree_leaves())
    }

    /// `(1/2) sum_k w_k x0_k^2`: the part of the spheres' exact Hartree that holds no density.
    fn sphere_constant(&self) -> R {
        self.sphere_hartree_leaves()
            .iter()
            .fold(R::ZERO, |sum, (w, _, x0)| {
                sum + R::constant(0.5) * *w * *x0 * *x0
            })
    }

    /// The PAW constant of the Kohn-Sham model (zero for an all-electron molecule).
    pub fn paw_constant(&self) -> R {
        self.corrections
            .as_ref()
            .and_then(|c| c.dft.as_ref())
            .map_or(R::ZERO, |ks| R::constant(ks.constant))
    }

    /// The one-body operator of the Hamiltonian of an embedding: the Kohn-Sham core; for a
    /// PAW-LCAO supercell the one of the crystal whose unit cell is the supercell
    /// ([`Self::paw_supercell_core`]).
    pub fn same_level_core(&self, functional: &str) -> Result<Matrix<R>> {
        if self.paw_supercell.is_some() {
            return R::supercell_core(self, functional);
        }
        let mut core = self.kohn_sham_core();
        for (w, g, x0) in self.sphere_hartree_leaves() {
            core -= g.map(|v| Complex::new(v, R::ZERO)) * Complex::new(w * x0, R::ZERO);
        }
        Ok(core)
    }

    /// What the Hamiltonian of an embedding adds to `nuclear_for(electrons)` to be the model's
    /// density-independent energy: the PAW constant of the Kohn-Sham model, or, for a PAW-LCAO
    /// supercell, the model's constant `X0` of the crystal (ions' electrostatics and the setup's
    /// constants, [`Self::paw_supercell_constant`]) less the nuclear repulsion the integrals
    /// carry, which holds the Hartree-Fock model's Madelung term.
    pub fn same_level_constant(&self, functional: &str, electrons: usize) -> Result<R> {
        if self.paw_supercell.is_some() {
            return Ok(R::supercell_constant(self, functional)? - self.nuclear_for(electrons));
        }
        Ok(self.paw_constant() + self.sphere_constant())
    }

    /// The energy of `d` (one restricted density, or alpha and beta) in the Hamiltonian of the
    /// embedding, by its parts. With the Kohn-Sham model's exchange-correlation in place of the
    /// exchange this is the Kohn-Sham energy: the parts equal the slots of
    /// [`Self::kohn_sham_terms`] one by one.
    pub fn same_level_energy(
        &self,
        functional: &str,
        d: &[Matrix<R>],
    ) -> Result<SameLevelEnergy<R>> {
        let m = self.m();
        if d.is_empty() || d.len() > 2 || d.iter().any(|d| d.shape() != (m, m)) {
            return Err(invalid("the energy needs one or two spin densities"));
        }
        let weight = R::constant(if d.len() == 1 { 2. } else { 1. });
        let eri = self.same_level_eri()?;
        let h = self.same_level_core(functional)?;
        let mut total = d[0].clone() * Complex::new(weight, R::ZERO);
        if d.len() == 2 {
            total += &d[1];
        }
        let mut one_body = R::ZERO;
        for density in d {
            for p in 0..m {
                for q in 0..m {
                    one_body += weight * (h[(p, q)] * density[(q, p)]).re;
                }
            }
        }
        let half = R::constant(0.5);
        let (mut hartree, mut exchange) = (R::ZERO, R::ZERO);
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        let g = eri.value(p, q, r, s);
                        hartree += half * (total[(p, r)] * total[(q, s)]).re * g;
                        for density in d {
                            exchange -= half * weight * (density[(p, s)] * density[(q, r)]).re * g;
                        }
                    }
                }
            }
        }
        Ok(SameLevelEnergy {
            one_body,
            hartree,
            exchange,
            constant: self.paw_constant() + self.sphere_constant(),
        })
    }
}
