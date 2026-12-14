//! The PAW sphere terms of $G_0W_0$: what $\Sigma_x$ and $V_{xc}$ hold inside the augmentation
//! spheres, evaluated in projector space so the two are set against each other on one footing.
//!
//! ```text
//! Sigma_x^1(n) = -sum_{st} sum_{ad} <psi_n^s|p_a> K^{st}_ad <p_d|psi_n^t> + sum_s <psi_n^s|X_core|psi_n^s>,
//! K^{st}_ad = sum_{bc} Delta W[ab, cd] D^{st}_bc,   D^{st}_bc = 1/N_k sum_{k, m occupied} <p_b|psi_mk^s> <psi_mk^t|p_c>,
//! V_xc^1(n) = sum_s <psi_n^s| xc^1 |psi_n^s>
//! ```
//!
//! `Delta W` is the all-electron less the smooth-plus-compensation pair-pair Coulomb energy of each
//! atom's projectors ([`crate::setup::remainder::onsite_remainder`]): with it the grid part of
//! $\Sigma_x$ is the pseudo plus compensation pair density alone, whose plane-wave sum converges
//! at the density grid, and the sharp in-sphere structure is exact instead of a truncated
//! plane-wave series. `xc^1` is the reference atom's one-center exchange-correlation the
//! dataset's coupling holds (the fixed Hamiltonian $V_{xc}$ is otherwise read against), and
//! `X_core` the frozen core's exchange with the valence; both are the molecular Hartree-Fock
//! path's own blocks ([`mandacaru_paw::atom_terms::hartree_fock_onsite_channels`]).
use crate::{
    invalid, response::setup::Setup, setup::remainder::onsite_remainder,
    setup::remainder::projector_columns, wannier::downfold::pairs::coulomb_symmetrized,
    wannier::sampling::Frame,
};
use mandacaru_math::{Context, Result, C64};
use mandacaru_paw::{
    atom_terms::{hartree_fock_onsite_channels, HartreeFockChannel},
    onecenter::{Basis, Projector},
};
use nalgebra::DMatrix;
use std::collections::BTreeMap;

/// One atom's sphere terms in the crystal's projector layout (its own columns `own`).
struct Atom {
    own: Vec<usize>,
    /// `Delta W[a, b, c, d]`, `n^4`, Coulomb symmetrized.
    w: Vec<C64>,
    xc: DMatrix<C64>,
    core: DMatrix<C64>,
}

/// The sphere terms of every atom with projectors.
pub(crate) struct Spheres {
    atoms: Vec<Atom>,
}

/// The exchange operators `K^{st}` of one spin channel, per atom (`components^2` blocks, `s` major).
pub(crate) struct Exchange {
    blocks: Vec<Vec<DMatrix<C64>>>,
}

impl Spheres {
    pub(crate) fn new(ctx: &Context, setup: &Setup) -> Result<Self> {
        let owners = setup.projector_atoms();
        let labels = setup.projector_labels();
        let mut channels: BTreeMap<usize, Vec<HartreeFockChannel>> = BTreeMap::new();
        let mut atoms = Vec::new();
        for atom in 0..setup.sites().atoms.len() {
            let own = projector_columns(&owners, atom);
            if own.is_empty() {
                continue;
            }
            let key = setup.species()[atom];
            if let std::collections::btree_map::Entry::Vacant(entry) = channels.entry(key) {
                entry.insert(hartree_fock_onsite_channels(ctx, setup.dataset(atom))?);
            }
            let species = &channels[&key];
            let projectors: Vec<Projector> = own
                .iter()
                .map(|&j| Projector {
                    l: labels[j].0,
                    m: labels[j].1,
                    index: labels[j].2,
                    real: false,
                })
                .collect();
            let tensor = coulomb_symmetrized(&onsite_remainder(
                ctx,
                setup.dataset(atom),
                Basis::Raw,
                &projectors,
            )?);
            let n = own.len();
            if tensor.n != n {
                return Err(invalid(
                    "the one-center tensor of an atom does not match its projectors",
                ));
            }
            let block = |pick: fn(&HartreeFockChannel) -> &DMatrix<f64>| -> Result<DMatrix<C64>> {
                let mut out = DMatrix::<C64>::zeros(n, n);
                for (a, pa) in projectors.iter().enumerate() {
                    for (b, pb) in projectors.iter().enumerate() {
                        if pa.l != pb.l || pa.m != pb.m {
                            continue;
                        }
                        let channel = species.iter().find(|c| c.l == pa.l).ok_or_else(|| {
                            invalid("a projector channel has no one-center block")
                        })?;
                        out[(a, b)] = C64::new(pick(channel)[(pa.index, pb.index)], 0.);
                    }
                }
                Ok(out)
            };
            atoms.push(Atom {
                xc: block(|c| &c.xc)?,
                core: block(|c| &c.core_exchange)?,
                own,
                w: tensor.data,
            });
        }
        Ok(Self { atoms })
    }

    /// `K^{st}` of the channel whose `nk` frames are `channel`, with `occupied` bands filled.
    pub(crate) fn exchange(&self, channel: &[Frame], occupied: usize) -> Exchange {
        let nk = channel.len() as f64;
        let blocks = self
            .atoms
            .iter()
            .map(|atom| {
                let n = atom.own.len();
                let components = channel.first().map_or(1, |f| f.components);
                let mut density = vec![DMatrix::<C64>::zeros(n, n); components * components];
                for frame in channel {
                    let bands = frame.energies.as_slice().len();
                    for m in 0..occupied {
                        for s in 0..components {
                            for t in 0..components {
                                let d = &mut density[s * components + t];
                                for (b, &pb) in atom.own.iter().enumerate() {
                                    let left = frame.projections[(s * bands + m, pb)].conj();
                                    for (c, &pc) in atom.own.iter().enumerate() {
                                        d[(b, c)] +=
                                            left * frame.projections[(t * bands + m, pc)] / nk;
                                    }
                                }
                            }
                        }
                    }
                }
                let at = |a: usize, b: usize, c: usize, d: usize| ((a * n + b) * n + c) * n + d;
                density
                    .iter()
                    .map(|d| {
                        DMatrix::from_fn(n, n, |a, e| {
                            let mut sum = C64::default();
                            for b in 0..n {
                                for c in 0..n {
                                    sum += atom.w[at(a, b, c, e)] * d[(b, c)];
                                }
                            }
                            sum
                        })
                    })
                    .collect()
            })
            .collect();
        Exchange { blocks }
    }

    /// `(Sigma_x^1, V_xc^1)` of band `band` of `frame` (Hartree), `exchange` its channel's `K`.
    pub(crate) fn state(&self, exchange: &Exchange, frame: &Frame, band: usize) -> (f64, f64) {
        let bands = frame.energies.as_slice().len();
        let components = frame.components;
        let (mut sigma, mut vxc) = (0.0, 0.0);
        for (atom, k) in self.atoms.iter().zip(&exchange.blocks) {
            let p = |s: usize, a: usize| frame.projections[(s * bands + band, atom.own[a])];
            let expect = |op: &DMatrix<C64>, s: usize, t: usize| -> f64 {
                let mut sum = C64::default();
                for a in 0..atom.own.len() {
                    for d in 0..atom.own.len() {
                        sum += p(s, a) * op[(a, d)] * p(t, d).conj();
                    }
                }
                sum.re
            };
            for s in 0..components {
                for t in 0..components {
                    sigma -= expect(&k[s * components + t], s, t);
                }
                sigma += expect(&atom.core, s, s);
                vxc += expect(&atom.xc, s, s);
            }
        }
        (sigma, vxc)
    }
}
