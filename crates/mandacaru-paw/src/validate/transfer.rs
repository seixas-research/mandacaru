//! G-transfer: the frozen-core PAW atom by radial self-consistent field, against the all-electron
//! radial atom, over a set of configurations of the valence shells.
//!
//! The atom is spherical and spin-unpolarized. Each channel `l` is the generalized radial problem
//! of [`crate::spectrum::eigenpair`] on the nodes of the dataset's own table (every `stride`-th
//! one), with the smooth Hamiltonian the crystal engine applies,
//!
//! `H_l = T_l + v_ion + v_H[n~ + n^] + v_xc[n~ + n~_c] + sum |p_i> (D_ij + q_ij int v_H g + O_ij) <p_j|`,
//!
//! `D_ij` the record's coupling (the one-center terms linearized at the reference atom), `q_ij`
//! its overlap correction, `g` the compensation shape of the monopole and `O` the exact one-center
//! terms of the sphere: the Hartree remainder `Delta W . (X - X0)`
//! ([`crate::onecenter_dataset::onsite_remainder`], the tensor the crystal reads) and the
//! exchange-correlation remainder `V(D) - V(D0)` of [`crate::onecenter_xc::SphereXc`] (the
//! evaluator the crystal reads), both in the dual basis. Both are the derivatives of the
//! energy `1/2 dX . Delta W . dX` and `E_xc(D) - E_xc(D0) - Tr[V(D0)(D - D0)]`, so the
//! Hamiltonian is the gradient of one energy and the energy difference between two
//! configurations is the integral of the eigenvalues along the path of the occupations
//! (Janak's theorem, five-point Boole rule): no total energy is formed.
//!
//! The all-electron reference is [`mandacaru_models::atom::solve_model`] with the dataset's
//! functional and treatment at the generator's grid, tolerance and mixing, its core relaxed (the
//! PAW core is frozen: the difference of the two is part of every error reported).
//!
//! Every eigenvalue is also split into the terms of the Hamiltonian, so an error says which term
//! carries it.
use super::report::Row;
use crate::{
    atom_terms::view,
    data::Species,
    diagnose::reference::recipe_of,
    generate::reference::solve_with_retries,
    generate::tables_elements::{
        REFERENCE_MAX_ITERATIONS, REFERENCE_MIXING, REFERENCE_RETRY_MIXINGS, REFERENCE_TOLERANCE,
    },
    invalid,
    multipole::shape_function,
    onecenter::{Basis, Projector},
    onecenter_dataset::{contract_row, onsite_remainder},
    onecenter_xc::{SphereXc, SPHERE_DEGREE},
    pair_tables::layout,
    record::PawDataset,
    spectrum::{eigenpair, Channel as RadialChannel},
};
use mandacaru_math::{Context, Result};
use mandacaru_models::{
    atom::{self, AtomModel, AtomOptions},
    configuration::JShares,
    selection::relaxed_configuration,
    spherical,
};
use nalgebra::DMatrix;
use std::f64::consts::PI;

/// The farthest radius (Bohr) of the radial box.
pub const REACH: f64 = 16.;
/// The default stride: the dataset table is read at every node. The finite-difference error of
/// the radial equation falls as the square of the stride (carbon, 2s2 2p2 to 2s1 2p3: -0.7, -1.2
/// and -2.3 meV at strides 1, 2 and 4), so a gate reads every node.
pub const STRIDE: usize = 1;

/// The electrons (spin-summed) of one valence subshell.
#[derive(Clone, Copy, Debug)]
pub struct Shell {
    pub n: u32,
    pub l: u32,
    pub electrons: f64,
}

/// A configuration of the valence subshells.
#[derive(Clone, Debug)]
pub struct Configuration {
    pub label: String,
    pub shells: Vec<Shell>,
}

/// The terms of an eigenvalue (Hartree): they sum to it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Terms {
    pub kinetic: f64,
    pub ion: f64,
    pub coupling: f64,
    pub hartree: f64,
    pub compensation: f64,
    pub xc: f64,
    pub onecenter_hartree: f64,
    pub onecenter_xc: f64,
    /// The compression wall of [`RadialAtom::with_wall`] at the strength of the solve (zero
    /// without one).
    pub wall: f64,
}

impl Terms {
    pub fn total(&self) -> f64 {
        self.kinetic
            + self.ion
            + self.coupling
            + self.hartree
            + self.compensation
            + self.xc
            + self.onecenter_hartree
            + self.onecenter_xc
            + self.wall
    }
    fn add(&mut self, other: &Terms, weight: f64) {
        self.kinetic += weight * other.kinetic;
        self.ion += weight * other.ion;
        self.coupling += weight * other.coupling;
        self.hartree += weight * other.hartree;
        self.compensation += weight * other.compensation;
        self.xc += weight * other.xc;
        self.onecenter_hartree += weight * other.onecenter_hartree;
        self.onecenter_xc += weight * other.onecenter_xc;
        self.wall += weight * other.wall;
    }
}

/// One shell of a converged atom.
#[derive(Clone, Debug)]
pub struct Level {
    pub n: u32,
    pub l: u32,
    pub electrons: f64,
    pub energy: f64,
    pub terms: Terms,
}

/// A converged radial PAW atom.
#[derive(Clone, Debug)]
pub struct Converged {
    pub levels: Vec<Level>,
    /// `sum_i f_i <u_i| w |u_i>` (Hartree per unit strength): the derivative of the energy with
    /// respect to the strength of the wall of [`RadialAtom::with_wall`] (Hellmann-Feynman); zero
    /// without one.
    pub wall_derivative: f64,
    pub iterations: usize,
    pub change: f64,
}

struct ChannelTables {
    l: usize,
    rank: usize,
    /// `p_i(r) r` on the nodes, `rank x nodes`.
    projectors: Vec<f64>,
    coupling: DMatrix<f64>,
    overlap: DMatrix<f64>,
    reference: Vec<f64>,
    /// The principal quantum number of the lowest valence state.
    first_n: u32,
    /// The one-center matrix of the wall at unit strength, `<phi_i|w|phi_j> - <phi~_i|w|phi~_j>`
    /// (zero without a wall: [`RadialAtom::with_wall`]).
    wall_delta: DMatrix<f64>,
}

/// The dataset's tables on the nodes of the radial box and the one-center terms of its sphere.
pub struct RadialAtom {
    nodes: Vec<f64>,
    step: f64,
    v_ion: Vec<f64>,
    smooth_core: Vec<f64>,
    shape: Vec<f64>,
    channels: Vec<ChannelTables>,
    functional: String,
    relativistic: bool,
    reference_density: Vec<f64>,
    exact: Option<Exact>,
    /// The shape (Hartree at unit strength) of an external compression wall on the nodes; empty
    /// without one.
    wall: Vec<f64>,
    /// The wall's energy on the frozen core at unit strength (Hartree).
    wall_core: f64,
}

struct Exact {
    /// `Delta W[a, b, c, d]` of the dual projectors, `n^4`, in `layout` order.
    tensor: Vec<f64>,
    n: usize,
    /// Position `(l index, radial)` -> first entry of the layout of that channel (`m = -l`).
    offsets: Vec<usize>,
    sphere: SphereXc<f64>,
    x0: DMatrix<f64>,
    v0: DMatrix<f64>,
}

impl RadialAtom {
    /// The atom of `ds`; `exact` adds the crystal's one-center remainders (otherwise the
    /// dataset's linear terms are all there is).
    pub fn new(ctx: &Context, ds: &PawDataset, exact: bool, stride: usize) -> Result<Self> {
        let table = ds.r.as_slice();
        let h0 = ds.step();
        let step = stride as f64 * h0;
        let count = ((REACH.min(*table.last().unwrap_or(&0.)) / step) as usize).max(2);
        let indices: Vec<usize> = (1..=count).map(|j| j * stride - 1).collect();
        if indices.last().is_none_or(|&i| i >= table.len()) {
            return Err(invalid("the dataset table is shorter than the radial box"));
        }
        // The table is uniform to its printed digits; the nodes are exactly so, as the solver asks.
        let nodes: Vec<f64> = (1..=count).map(|j| j as f64 * step).collect();
        let pick = |values: &[f64]| -> Vec<f64> { indices.iter().map(|&i| values[i]).collect() };
        let smooth_core = if ds.nlcc.applied {
            pick(ds.smooth_core_density.as_slice())
        } else {
            vec![0.; nodes.len()]
        };
        // The compensation shape of the monopole, unit integral over space.
        let raw_shape = shape_function(&nodes, ds.compensation_radius, 0)?;
        let norm: f64 = nodes
            .windows(2)
            .zip(raw_shape.windows(2))
            .map(|(r, g)| 0.5 * (r[1] - r[0]) * 4. * PI * (r[0] * r[0] * g[0] + r[1] * r[1] * g[1]))
            .sum::<f64>()
            + 4. * PI * nodes[0].powi(3) / 3. * raw_shape[0];
        let shape: Vec<f64> = raw_shape.iter().map(|g| g / norm).collect();
        let mut channels = Vec::new();
        let core = ds
            .core_states
            .as_ref()
            .ok_or_else(|| invalid("the radial atom needs the stored core states"))?;
        for (&l, ch) in &ds.channels {
            let rank = ch.projectors.len();
            let mut projectors = Vec::with_capacity(rank * nodes.len());
            for p in &ch.projectors {
                let values = p.as_slice();
                projectors.extend(indices.iter().zip(&nodes).map(|(&i, &r)| values[i] * r));
            }
            let first_n = l + 1 + core.iter().filter(|c| c.l == l).count() as u32;
            channels.push(ChannelTables {
                l: l as usize,
                rank,
                projectors,
                coupling: DMatrix::from_row_slice(rank, rank, ch.coupling.data()),
                overlap: DMatrix::from_row_slice(rank, rank, ch.overlap_correction.data()),
                reference: ch.occupations.data().to_vec(),
                first_n,
                wall_delta: DMatrix::zeros(rank, rank),
            });
        }
        let exact = if exact {
            Some(Exact::new(ctx, ds)?)
        } else {
            None
        };
        Ok(Self {
            v_ion: pick(ds.v_local.as_slice()),
            reference_density: pick(ds.valence_density.as_slice()),
            smooth_core,
            shape,
            channels,
            nodes,
            step,
            functional: ds.xc.clone(),
            relativistic: ds.relativistic_exchange,
            exact,
            wall: Vec::new(),
            wall_core: 0.,
        })
    }

    /// The same atom with an external potential `strength * shape(r)` (`strength` is given at each
    /// solve). The smooth Hamiltonian carries it on the nodes, the one-center terms carry
    /// `<phi_i|w|phi_j> - <phi~_i|w|phi~_j>` of the partial waves, stored as `R(r)` so the radial weight is `r^2` (a wall that reaches into a
    /// sphere acts on the all-electron waves there), and the frozen core carries its own energy
    /// in it; a wall that starts outside every sphere has no one-center part.
    pub fn with_wall(mut self, ds: &PawDataset, shape: impl Fn(f64) -> f64) -> Result<Self> {
        self.wall = self.nodes.iter().map(|&r| shape(r)).collect();
        let table = ds.r.as_slice();
        let h0 = ds.step();
        let w: Vec<f64> = table.iter().map(|&r| shape(r)).collect();
        for c in &mut self.channels {
            let ch = ds
                .channels
                .get(&(c.l as u32))
                .ok_or_else(|| invalid("a channel of the radial atom is missing in the record"))?;
            if ch.ae_waves.len() != c.rank || ch.pseudo_waves.len() != c.rank {
                return Err(invalid("the partial waves do not match the projectors"));
            }
            for i in 0..c.rank {
                for j in 0..c.rank {
                    let (ae_i, ae_j) = (ch.ae_waves[i].as_slice(), ch.ae_waves[j].as_slice());
                    let (ps_i, ps_j) =
                        (ch.pseudo_waves[i].as_slice(), ch.pseudo_waves[j].as_slice());
                    c.wall_delta[(i, j)] = h0
                        * (0..table.len())
                            .map(|k| {
                                w[k] * table[k] * table[k] * (ae_i[k] * ae_j[k] - ps_i[k] * ps_j[k])
                            })
                            .sum::<f64>();
                }
            }
        }
        let core = ds.core_density.as_slice();
        self.wall_core = h0
            * (0..table.len())
                .map(|k| 4. * PI * table[k] * table[k] * core[k] * w[k])
                .sum::<f64>();
        Ok(self)
    }

    fn channel_of(&self, l: u32) -> Result<&ChannelTables> {
        self.channels
            .iter()
            .find(|c| c.l == l as usize)
            .ok_or_else(|| invalid(format!("the dataset has no channel l = {l}")))
    }

    /// The reference atom's own configuration: the stored occupations of the bound states.
    pub fn reference_shells(&self) -> Vec<Shell> {
        let mut out = Vec::new();
        for c in &self.channels {
            for (k, &f) in c.reference.iter().enumerate() {
                if f > 0. {
                    out.push(Shell {
                        n: c.first_n + k as u32,
                        l: c.l as u32,
                        electrons: f,
                    });
                }
            }
        }
        out
    }

    /// The self-consistent atom of the valence `shells` (a shell of another principal number than
    /// the channel's states is refused; a core shell is not valence and is left out).
    pub fn solve(&self, ctx: &Context, shells: &[Shell]) -> Result<Converged> {
        self.solve_at(ctx, shells, 0.)
    }

    /// [`Self::solve`] with the wall of [`Self::with_wall`] at `strength`.
    pub fn solve_at(&self, ctx: &Context, shells: &[Shell], strength: f64) -> Result<Converged> {
        let wall: Vec<f64> = if self.wall.is_empty() {
            vec![0.; self.nodes.len()]
        } else {
            self.wall.clone()
        };
        let nodes = &self.nodes;
        let count = nodes.len();
        let h = self.step;
        let valence: Vec<Shell> = shells
            .iter()
            .filter(|s| {
                self.channel_of(s.l)
                    .map(|c| s.n >= c.first_n)
                    .unwrap_or(false)
            })
            .copied()
            .collect();
        // Densities: start from the dataset's reference atom.
        let mut density = self.reference_density.clone();
        let mut matrices: Vec<DMatrix<f64>> = self
            .channels
            .iter()
            .map(|c| DMatrix::from_diagonal(&nalgebra::DVector::from_vec(c.reference.clone())))
            .collect();
        let mut result: Vec<(Shell, f64, Terms)> = Vec::new();
        let (mut iterations, mut change) = (0, f64::INFINITY);
        let mut wall_derivative = 0.;
        let mut mix = 0.5;
        let mut previous = f64::INFINITY;
        for iteration in 1..=600 {
            iterations = iteration;
            // Compensation charge of the monopole and the potentials.
            let charge: f64 = self
                .channels
                .iter()
                .zip(&matrices)
                .map(|(c, d)| {
                    (0..c.rank)
                        .map(|i| {
                            (0..c.rank)
                                .map(|j| d[(i, j)] * c.overlap[(i, j)])
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                })
                .sum();
            let total: Vec<f64> = (0..count)
                .map(|i| density[i] + charge * self.shape[i])
                .collect();
            let v_h_buffer = spherical::hartree(ctx, nodes, &total)?;
            let v_h = v_h_buffer.as_slice();
            let smooth: Vec<f64> = (0..count)
                .map(|i| (density[i] + self.smooth_core[i]).max(0.))
                .collect();
            let v_xc = spherical::exchange_correlation(
                ctx,
                nodes,
                &smooth,
                &self.functional,
                self.relativistic,
            )?
            .potential;
            let v_xc = v_xc.as_slice();
            let compensation_integral: f64 = nodes
                .windows(2)
                .enumerate()
                .map(|(i, r)| {
                    0.5 * (r[1] - r[0])
                        * 4.
                        * PI
                        * (r[0] * r[0] * v_h[i] * self.shape[i]
                            + r[1] * r[1] * v_h[i + 1] * self.shape[i + 1])
                })
                .sum();
            let remainders = match &self.exact {
                Some(exact) => Some(exact.operators(ctx, &self.channels, &matrices)?),
                None => None,
            };
            // Solve every channel for the states it holds.
            let mut new_density = vec![0.; count];
            let mut new_matrices: Vec<DMatrix<f64>> = self
                .channels
                .iter()
                .map(|c| DMatrix::zeros(c.rank, c.rank))
                .collect();
            result.clear();
            wall_derivative = 0.;
            for (ci, c) in self.channels.iter().enumerate() {
                let wanted: Vec<&Shell> = valence.iter().filter(|s| s.l as usize == c.l).collect();
                let Some(top) = wanted.iter().map(|s| (s.n - c.first_n) as usize).max() else {
                    continue;
                };
                let l = c.l as f64;
                let potential: Vec<f64> = (0..count)
                    .map(|i| {
                        self.v_ion[i]
                            + v_h[i]
                            + v_xc[i]
                            + l * (l + 1.) / (2. * nodes[i] * nodes[i])
                            + strength * wall[i]
                    })
                    .collect();
                let mut coupling = c.coupling.clone() + &c.overlap * compensation_integral;
                if strength != 0. {
                    coupling += &c.wall_delta * strength;
                }
                let mut o_h = DMatrix::zeros(c.rank, c.rank);
                let mut o_xc = DMatrix::zeros(c.rank, c.rank);
                if let Some((hartree, xc)) = &remainders {
                    o_h = hartree[ci].clone();
                    o_xc = xc[ci].clone();
                    coupling += &o_h + &o_xc;
                }
                let flat_coupling: Vec<f64> = coupling.transpose().as_slice().to_vec();
                let flat_overlap: Vec<f64> = c.overlap.transpose().as_slice().to_vec();
                for k in 0..=top {
                    let Some(shell) = wanted.iter().find(|s| (s.n - c.first_n) as usize == k)
                    else {
                        continue;
                    };
                    let pair = eigenpair(
                        ctx,
                        RadialChannel {
                            radii: nodes,
                            potential: &potential,
                            projectors: &c.projectors,
                            coupling: &flat_coupling,
                            overlap: &flat_overlap,
                            rank: c.rank,
                        },
                        k,
                        true,
                    )?;
                    let u = pair
                        .vector
                        .ok_or_else(|| invalid("the radial eigenstate has no vector"))?;
                    let u = u.as_slice();
                    let coefficients: Vec<f64> = (0..c.rank)
                        .map(|i| {
                            (0..count)
                                .map(|n| c.projectors[i * count + n] * u[n])
                                .sum::<f64>()
                                * h
                        })
                        .collect();
                    let f = shell.electrons;
                    for n in 0..count {
                        new_density[n] += f * u[n] * u[n] / (4. * PI * nodes[n] * nodes[n]);
                    }
                    for i in 0..c.rank {
                        for j in 0..c.rank {
                            new_matrices[ci][(i, j)] += f * coefficients[i] * coefficients[j];
                        }
                    }
                    // The terms of the eigenvalue.
                    let quad = |m: &DMatrix<f64>| -> f64 {
                        (0..c.rank)
                            .map(|i| {
                                (0..c.rank)
                                    .map(|j| coefficients[i] * m[(i, j)] * coefficients[j])
                                    .sum::<f64>()
                            })
                            .sum()
                    };
                    let local = |v: &dyn Fn(usize) -> f64| -> f64 {
                        h * (0..count).map(|n| u[n] * u[n] * v(n)).sum::<f64>()
                    };
                    let kinetic = h * (0..count).map(|n| u[n] * u[n]).sum::<f64>() / (h * h)
                        - h * (0..count - 1).map(|n| u[n] * u[n + 1]).sum::<f64>() / (h * h)
                        + local(&|n| l * (l + 1.) / (2. * nodes[n] * nodes[n]));
                    let wall_unit = local(&|n| wall[n]) + quad(&c.wall_delta);
                    let terms = Terms {
                        kinetic,
                        ion: local(&|n| self.v_ion[n]),
                        coupling: quad(&c.coupling),
                        hartree: local(&|n| v_h[n]),
                        compensation: compensation_integral * quad(&c.overlap),
                        xc: local(&|n| v_xc[n]),
                        onecenter_hartree: quad(&o_h),
                        onecenter_xc: quad(&o_xc),
                        wall: strength * wall_unit,
                    };
                    wall_derivative += f * wall_unit;
                    result.push((**shell, pair.energy, terms));
                }
            }
            wall_derivative += self.wall_core;
            // Mix and test.
            let mut worst = 0f64;
            for n in 0..count {
                worst = worst.max((new_density[n] - density[n]).abs() * nodes[n] * nodes[n]);
            }
            for (old, new) in matrices.iter_mut().zip(&new_matrices) {
                for (a, b) in old.iter().zip(new.iter()) {
                    worst = worst.max((a - b).abs());
                }
                *old = &*old * (1. - mix) + new * mix;
            }
            for n in 0..count {
                density[n] = (1. - mix) * density[n] + mix * new_density[n];
            }
            if worst > previous {
                mix = (mix * 0.7).max(0.02);
            }
            previous = worst;
            change = worst;
            if worst < 1e-9 {
                break;
            }
        }
        if change >= 1e-6 {
            return Err(invalid(format!(
                "the radial PAW atom did not converge: change {change:e} after {iterations} iterations"
            )));
        }
        Ok(Converged {
            wall_derivative,
            levels: result
                .into_iter()
                .map(|(s, energy, terms)| Level {
                    n: s.n,
                    l: s.l,
                    electrons: s.electrons,
                    energy,
                    terms,
                })
                .collect(),
            iterations,
            change,
        })
    }

    /// `config` with the reference atom's occupations of the valence shells it does not name.
    pub fn completed(&self, config: &Configuration) -> Configuration {
        let mut out = config.clone();
        for shell in self.reference_shells() {
            if !out.shells.iter().any(|s| s.n == shell.n && s.l == shell.l) {
                out.shells.push(shell);
            }
        }
        out
    }

    /// `E(b) - E(a)` (Hartree) by the integral of the eigenvalues along the straight path of the
    /// occupations (Boole's rule), with the contribution of each term of the Hamiltonian.
    pub fn difference(
        &self,
        ctx: &Context,
        a: &Configuration,
        b: &Configuration,
    ) -> Result<Difference> {
        const WEIGHTS: [f64; 5] = [7. / 90., 32. / 90., 12. / 90., 32. / 90., 7. / 90.];
        let (a, b) = (&self.completed(a), &self.completed(b));
        let shell_of = |c: &Configuration, n: u32, l: u32| {
            c.shells
                .iter()
                .find(|s| s.n == n && s.l == l)
                .map_or(0., |s| s.electrons)
        };
        let mut keys: Vec<(u32, u32)> = a
            .shells
            .iter()
            .chain(&b.shells)
            .map(|s| (s.n, s.l))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        let mut total = 0.;
        let mut terms = Terms::default();
        let mut bound = true;
        for (point, weight) in WEIGHTS.iter().enumerate() {
            let t = point as f64 / 4.;
            let shells: Vec<Shell> = keys
                .iter()
                .map(|&(n, l)| Shell {
                    n,
                    l,
                    electrons: (1. - t) * shell_of(a, n, l) + t * shell_of(b, n, l),
                })
                .collect();
            let atom = self.solve(ctx, &shells)?;
            if point == 4 {
                bound = atom.levels.iter().all(|l| l.energy < 0.);
            }
            for level in &atom.levels {
                let delta = shell_of(b, level.n, level.l) - shell_of(a, level.n, level.l);
                total += weight * level.energy * delta;
                terms.add(&level.terms, weight * delta);
            }
        }
        Ok(Difference {
            energy: total,
            terms,
            bound,
        })
    }
}

impl Exact {
    fn new(ctx: &Context, ds: &PawDataset) -> Result<Self> {
        let species = Species::from_dataset(ctx, ds, false)?;
        let sphere = SphereXc::new(&species, &ds.xc, SPHERE_DEGREE)?;
        let real = layout(&view(&species));
        let n = real.len();
        // The complex-harmonic projector list of the Hartree tensor, in the layout's order.
        let projectors: Vec<Projector> = real
            .iter()
            .map(|q| Projector {
                l: q.l,
                m: q.m,
                index: q.radial,
                real: false,
            })
            .collect();
        let tensor = onsite_remainder(ctx, ds, Basis::Dual, &projectors)?.exchange_symmetrized();
        // The tensor is real for a spherical density: its real part is what is contracted.
        let mut offsets = Vec::new();
        for c in 0..species.channels.len() {
            offsets.push(real.iter().position(|q| q.channel == c).unwrap_or(0));
        }
        let mut x0 = DMatrix::zeros(n, n);
        for (a, qa) in real.iter().enumerate() {
            for (b, qb) in real.iter().enumerate() {
                if qa.channel == qb.channel && qa.m == qb.m {
                    x0[(a, b)] = species.channels[qa.channel].reference[(qa.radial, qb.radial)];
                }
            }
        }
        let v0 = sphere.evaluate(ctx, std::slice::from_ref(&x0))?.potentials[0].clone();
        Ok(Self {
            tensor: tensor.data.iter().map(|z| z.re).collect(),
            n,
            offsets,
            sphere,
            x0,
            v0,
        })
    }

    /// The Hartree and exchange-correlation remainders `O_ij` of every channel for the radial
    /// occupation matrices (`sum_k f c_i c_j`, over the `2l+1` values of `m`).
    fn operators(
        &self,
        ctx: &Context,
        channels: &[ChannelTables],
        matrices: &[DMatrix<f64>],
    ) -> Result<(Vec<DMatrix<f64>>, Vec<DMatrix<f64>>)> {
        let n = self.n;
        let mut x = DMatrix::zeros(n, n);
        for (c, ch) in channels.iter().enumerate() {
            let size = 2 * ch.l + 1;
            for m in 0..size {
                let base = self.offsets[c] + m * ch.rank;
                for i in 0..ch.rank {
                    for j in 0..ch.rank {
                        x[(base + i, base + j)] = matrices[c][(i, j)] / size as f64;
                    }
                }
            }
        }
        let delta = &x - &self.x0;
        // `dX[c n + d]`, the layout of the tensor's rows.
        let delta_flat: Vec<f64> = delta.transpose().iter().copied().collect();
        let potentials = self
            .sphere
            .evaluate(ctx, std::slice::from_ref(&x))?
            .potentials[0]
            .clone();
        let mut hartree = Vec::new();
        let mut xc = Vec::new();
        for (c, ch) in channels.iter().enumerate() {
            let size = 2 * ch.l + 1;
            // The block `m = 0` (the middle one) of the channel.
            let base = self.offsets[c] + (size / 2) * ch.rank;
            let mut h = DMatrix::zeros(ch.rank, ch.rank);
            let mut v = DMatrix::zeros(ch.rank, ch.rank);
            for i in 0..ch.rank {
                for j in 0..ch.rank {
                    let (a, b) = (base + i, base + j);
                    let row = &self.tensor[(a * n + b) * n * n..(a * n + b + 1) * n * n];
                    h[(i, j)] = contract_row(row, &delta_flat);
                    v[(i, j)] = potentials[(a, b)] - self.v0[(a, b)];
                }
            }
            hartree.push(h);
            xc.push(v);
        }
        Ok((hartree, xc))
    }
}

/// The configurations of the elements the gate runs on, as the occupations (spin-summed) of the
/// valence subshells that vary (`n`, `l`, electrons) over the fixed `rest`.
pub fn configurations(symbol: &str) -> Vec<Configuration> {
    let make = |label: &str, shells: &[(u32, u32, f64)]| Configuration {
        label: label.to_string(),
        shells: shells
            .iter()
            .map(|&(n, l, electrons)| Shell { n, l, electrons })
            .collect(),
    };
    match symbol {
        "C" => vec![
            make("2s2 2p2", &[(2, 0, 2.), (2, 1, 2.)]),
            make("2s1 2p3", &[(2, 0, 1.), (2, 1, 3.)]),
            make("2s2 2p1 (+)", &[(2, 0, 2.), (2, 1, 1.)]),
            make("2s2 2p3 (-)", &[(2, 0, 2.), (2, 1, 3.)]),
        ],
        "N" => vec![
            make("2s2 2p3", &[(2, 0, 2.), (2, 1, 3.)]),
            make("2s1 2p4", &[(2, 0, 1.), (2, 1, 4.)]),
            make("2s2 2p2 (+)", &[(2, 0, 2.), (2, 1, 2.)]),
        ],
        "O" => vec![
            make("2s2 2p4", &[(2, 0, 2.), (2, 1, 4.)]),
            make("2s1 2p5", &[(2, 0, 1.), (2, 1, 5.)]),
            make("2s2 2p3 (+)", &[(2, 0, 2.), (2, 1, 3.)]),
            make("2s2 2p5 (-)", &[(2, 0, 2.), (2, 1, 5.)]),
        ],
        "F" => vec![
            make("2s2 2p5", &[(2, 0, 2.), (2, 1, 5.)]),
            make("2s1 2p6", &[(2, 0, 1.), (2, 1, 6.)]),
            make("2s2 2p4 (+)", &[(2, 0, 2.), (2, 1, 4.)]),
            make("2s2 2p6 (-)", &[(2, 0, 2.), (2, 1, 6.)]),
        ],
        "Cu" => vec![
            make("3d10 4s1", &[(3, 2, 10.), (4, 0, 1.)]),
            make("3d9 4s2", &[(3, 2, 9.), (4, 0, 2.)]),
            make("3d10 (+)", &[(3, 2, 10.), (4, 0, 0.)]),
        ],
        "Ni" => vec![
            make("3d8 4s2", &[(3, 2, 8.), (4, 0, 2.)]),
            make("3d9 4s1", &[(3, 2, 9.), (4, 0, 1.)]),
            make("3d8 4s1 (+)", &[(3, 2, 8.), (4, 0, 1.)]),
        ],
        "Fe" => vec![
            make("3d6 4s2", &[(3, 2, 6.), (4, 0, 2.)]),
            make("3d7 4s1", &[(3, 2, 7.), (4, 0, 1.)]),
            make("3d6 4s1 (+)", &[(3, 2, 6.), (4, 0, 1.)]),
        ],
        // Hydrogen has one bound shell: a half-ionized atom (one half electron removed) is the
        // cation the radial solver can treat without an empty atom, and the anion is not bound.
        "H" => vec![
            make("1s1", &[(1, 0, 1.)]),
            make("1s0.5 (+1/2)", &[(1, 0, 0.5)]),
        ],
        "Si" => vec![
            make("3s2 3p2", &[(3, 0, 2.), (3, 1, 2.)]),
            make("3s1 3p3", &[(3, 0, 1.), (3, 1, 3.)]),
            make("3s2 3p1 (+)", &[(3, 0, 2.), (3, 1, 1.)]),
        ],
        "Al" => vec![
            make("3s2 3p1", &[(3, 0, 2.), (3, 1, 1.)]),
            make("3s1 3p2", &[(3, 0, 1.), (3, 1, 2.)]),
            make("3s2 3p0 (+)", &[(3, 0, 2.), (3, 1, 0.)]),
        ],
        "Mg" => vec![
            make("3s2", &[(3, 0, 2.), (3, 1, 0.)]),
            make("3s1 3p1", &[(3, 0, 1.), (3, 1, 1.)]),
            make("3s1 (+)", &[(3, 0, 1.), (3, 1, 0.)]),
        ],
        "Na" => vec![
            make("3s1", &[(3, 0, 1.), (3, 1, 0.)]),
            make("3s0 3p1", &[(3, 0, 0.), (3, 1, 1.)]),
            make("3s0 (+)", &[(3, 0, 0.), (3, 1, 0.)]),
        ],
        "Ti" => vec![
            make("3d2 4s2", &[(3, 2, 2.), (4, 0, 2.)]),
            make("3d3 4s1", &[(3, 2, 3.), (4, 0, 1.)]),
            make("3d2 4s1 (+)", &[(3, 2, 2.), (4, 0, 1.)]),
        ],
        "Zn" => vec![
            make("3d10 4s2", &[(3, 2, 10.), (4, 0, 2.), (4, 1, 0.)]),
            make("3d10 4s1 4p1", &[(3, 2, 10.), (4, 0, 1.), (4, 1, 1.)]),
            make("3d10 4s1 (+)", &[(3, 2, 10.), (4, 0, 1.), (4, 1, 0.)]),
        ],
        "Ga" => vec![
            make("4s2 4p1", &[(4, 0, 2.), (4, 1, 1.)]),
            make("4s1 4p2", &[(4, 0, 1.), (4, 1, 2.)]),
            make("4s2 4p0 (+)", &[(4, 0, 2.), (4, 1, 0.)]),
        ],
        "As" => vec![
            make("4s2 4p3", &[(4, 0, 2.), (4, 1, 3.)]),
            make("4s1 4p4", &[(4, 0, 1.), (4, 1, 4.)]),
            make("4s2 4p2 (+)", &[(4, 0, 2.), (4, 1, 2.)]),
        ],
        _ => Vec::new(),
    }
}

/// The all-electron radial energy (Hartree) of the reference atom of `ds` with the valence
/// `config` laid over its ground state: the same atom, functional, treatment and grid the
/// dataset was generated on.
pub fn all_electron_energy(ctx: &Context, ds: &PawDataset, config: &Configuration) -> Result<f64> {
    Ok(all_electron_atom(ctx, ds, config)?.energy)
}

/// The all-electron radial atom of [`all_electron_energy`], with its eigenvalues.
pub fn all_electron_atom(
    ctx: &Context,
    ds: &PawDataset,
    config: &Configuration,
) -> Result<atom::Atom> {
    let atom = all_electron_solution(ctx, ds, config)?;
    if !atom.converged {
        return Err(invalid(format!(
            "the all-electron atom of {} did not converge for {}",
            ds.symbol, config.label
        )));
    }
    Ok(atom)
}

/// The all-electron radial atom after the retries of the reference generator, converged or not.
fn all_electron_solution(
    ctx: &Context,
    ds: &PawDataset,
    config: &Configuration,
) -> Result<atom::Atom> {
    all_electron_walled(ctx, ds, config, None)
}

/// [`all_electron_atom`] inside an external potential `wall(r)` (Hartree, `r` in Bohr) added to
/// the Kohn-Sham potential: its energy includes the wall (the band energy carries it), so the
/// difference of two walled atoms is the energy of the compression.
pub fn all_electron_walled(
    ctx: &Context,
    ds: &PawDataset,
    config: &Configuration,
    wall: Option<&dyn Fn(f64) -> f64>,
) -> Result<atom::Atom> {
    let recipe = recipe_of(ds)?;
    // The recipe grid of the radial solver: `r_i = i h`, `h = r_max / (points + 1)`.
    let confinement: Option<Vec<f64>> = wall.map(|w| {
        let h = recipe.r_max / (recipe.points as f64 + 1.);
        (1..=recipe.points).map(|i| w(i as f64 * h)).collect()
    });
    let z = recipe.atomic_number;
    let mut occupations = relaxed_configuration(
        ctx,
        z,
        &recipe.functional,
        recipe.relativity,
        recipe.r_max,
        Some(recipe.points),
    )?;
    for s in &config.shells {
        let key = (s.n as usize, s.l as usize);
        match occupations.iter_mut().find(|o| (o.0, o.1) == key) {
            Some(o) => o.2 = s.electrons,
            None => occupations.push((key.0, key.1, s.electrons)),
        }
    }
    occupations.retain(|o| o.2 > 0.);
    let solve = |mixing: f64| {
        atom::solve_model(
            ctx,
            z,
            &AtomOptions {
                points: recipe.points,
                r_max: recipe.r_max,
                max_iterations: REFERENCE_MAX_ITERATIONS,
                tolerance: REFERENCE_TOLERANCE,
                mixing,
            },
            &AtomModel {
                functional: recipe.functional.clone(),
                relativity: recipe.relativity,
                j_shares: JShares::Proportional,
            },
            Some(&occupations),
            confinement.as_deref(),
        )
    };
    solve_with_retries(REFERENCE_MIXING, REFERENCE_RETRY_MIXINGS, solve)
}

/// The energy difference of two configurations by the integral of the eigenvalues.
#[derive(Clone, Debug)]
pub struct Difference {
    /// Hartree.
    pub energy: f64,
    pub terms: Terms,
    /// Every occupied level of the final configuration lies below zero. An unbound state is held
    /// by the walls of the box and its energy depends on them, in the all-electron atom as much
    /// as in this one: the difference is then no measurement of the dataset.
    pub bound: bool,
}

/// One row of the table: a configuration measured from the first.
#[derive(Clone, Debug)]
pub struct Transfer {
    pub label: String,
    /// NaN when the final configuration is unbound (`bound` is false).
    pub all_electron: f64,
    pub paw: f64,
    pub error: f64,
    pub terms: Terms,
    pub bound: bool,
}

/// The excitation and ionization energies of `ds` in `configurations(symbol)` (the first is the
/// reference of the others), PAW minus all-electron, in Hartree.
pub fn transfer(
    ctx: &Context,
    ds: &PawDataset,
    exact: bool,
    stride: usize,
) -> Result<Vec<Transfer>> {
    let configs = configurations(&ds.symbol);
    let Some(first) = configs.first() else {
        return Err(invalid(format!(
            "no transfer configurations for {}",
            ds.symbol
        )));
    };
    let atom = RadialAtom::new(ctx, ds, exact, stride)?;
    let base = all_electron_energy(ctx, ds, first)?;
    let mut out = Vec::new();
    for config in configs.iter().skip(1) {
        let Difference {
            energy: paw,
            terms,
            bound,
        } = atom.difference(ctx, first, config)?;
        // An unbound final state is no measurement, and its all-electron atom may not converge
        // either (the anion of oxygen: the all-electron solver gives up on it): it is not solved
        // when the PAW atom already found it unbound, and an all-electron atom that gives up is
        // an unbound state too. Its energy and error are NaN.
        let (ae, bound) = if bound {
            let atom = all_electron_solution(ctx, ds, config)?;
            if atom.converged {
                (atom.energy - base, true)
            } else {
                (f64::NAN, false)
            }
        } else {
            (f64::NAN, false)
        };
        out.push(Transfer {
            label: format!("{} -> {}", first.label, config.label),
            all_electron: ae,
            paw,
            error: paw - ae,
            terms,
            bound,
        });
    }
    Ok(out)
}

/// Hartree to meV.
const HARTREE_MEV: f64 = 27_211.386_245_988;

/// The bound (meV) on the PAW-minus-all-electron error of an excitation or ionization energy of
/// the configurations of [`configurations`], measured on datasets whose reference is the
/// element's ground state: carbon 2s2 2p2 to 2s1 2p3 and to 2s2 2p1 differ by 0.7 and 0.1 meV
/// from the all-electron atom. The first-row bound is 10 meV (0.23 kcal/mol, a tenth of the
/// 2 kcal/mol molecular atomization bound), raised from 2 meV by the owner's order of
/// 2026-12-20 to stop rejecting files on errors far below what the molecules and solids
/// resolve. A 3d element laid on its ground state carries the error of moving one electron
/// away from its reference, about 170 meV for Cu at d9s2 or d10s1 and 4 to 6 meV at the
/// half-way reference (d9.5 s1.5), so its bound is 25 meV (raised from 10 meV on the same
/// date): a dataset has to be generated for the configurations it will be used at. The sp
/// elements H, Si, Al, Mg, Na, Ga and As carry the 10 meV bound and the d elements Ti and Zn the
/// 25 meV bound (order of 2026-12-20). Other elements are measured and not bounded.
pub fn bound_mev(symbol: &str) -> Option<f64> {
    match symbol {
        "H" | "C" | "N" | "O" | "F" | "Si" | "Al" | "Mg" | "Na" | "Ga" | "As" => Some(10.),
        "Fe" | "Ni" | "Cu" | "Ti" | "Zn" => Some(25.),
        _ => None,
    }
}

/// The T0 rows (G-transfer) of `ds`: one per excitation, ionization or attachment of
/// [`configurations`], the largest absolute error against the all-electron atom, in meV.
pub fn rows(ctx: &Context, ds: &PawDataset) -> Result<Vec<Row>> {
    let check = |label: &str| format!("G-transfer {label}");
    if configurations(&ds.symbol).is_empty() {
        return Ok(vec![Row::not_applicable(
            "T0",
            "G-transfer",
            format!("no configurations are tabulated for {}", ds.symbol),
        )]);
    }
    let mut out = Vec::new();
    for t in transfer(ctx, ds, true, STRIDE)? {
        let name = check(&t.label);
        let error = (t.error * HARTREE_MEV).abs();
        out.push(if !t.bound {
            Row::not_applicable(
                "T0",
                name,
                "the final configuration has a level above zero: its energy depends on the box",
            )
        } else {
            match bound_mev(&ds.symbol) {
                Some(bound) => Row::at_most("T0", name, error, bound),
                None => Row::measured("T0", name, error, "meV, no bound for this element"),
            }
        });
    }
    Ok(out)
}
