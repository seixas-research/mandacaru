//! The screened interaction of a downfolded fragment: constrained or full RPA, static, from the
//! Kohn-Sham states, not self-consistent.
//!
//! ```text
//! W = [1 - v chi_r]^-1 v,   chi_r = chi without the transitions inside the correlated subspace
//! ```
//!
//! on the vectors `|q + G| <= cutoff` of every mesh point `q`, with the periodic Coulomb
//! interaction `v = 4 pi / |q + G|^2` of the Dyson equation (`G = 0` left out at `q = 0`). The
//! divergent head is the long-wavelength limit `eps^-1_00(q -> 0)` of the same polarizability at a
//! small `q` along each Cartesian axis, averaged, with each state keeping the weight of its band;
//! it scales the bare integrals' own `G = 0` term (the truncated kernel's `2 pi R_c^2`); the wings
//! are dropped. The correction `W - v` is contracted with the fragment's pair densities
//! ([`correction`]) and added to the bare integrals.
use super::{
    coulomb::{truncated, Cell},
    pairs::{Integrals, Pairs},
    stars::{self, Constrained, QReduction, ScreeningPlan},
    Screening,
};
use crate::{
    invalid, real::PeriodicReal, response::setup::Setup, screening::bloch::Bloch, screening::dyson,
    screening::interaction::conjugate_polarizability, screening::interaction::over_mesh,
    screening::interaction::solve, screening::medium::frames_bytes, screening::medium::within,
    screening::medium::Held, screening::medium::Medium, screening::medium::Paw,
    screening::transitions::components_of, screening::transitions::Augmentation,
    screening::transitions::Engine, screening::transitions::Remainders, wannier::model::Channel,
    wannier::sampling::Frame, wannier::setup::Wannier, Crystal,
};
use mandacaru_math::{product, running_sum, Error, Real, Result};
use nalgebra::{DMatrix, Vector3};
use num_complex::Complex;
use std::f64::consts::PI;

/// Cutoff of the screened vectors when none is given (Bohr^-1).
pub const SCREENING_CUTOFF: f64 = 3.;
/// The small wave vector of the long-wavelength head (Bohr^-1).
pub const HEAD_WAVEVECTOR: f64 = 0.02;

/// `W - v` on the vectors of one mesh point.
pub struct Block<R: Real = f64> {
    /// Supercell frequencies `S g + q` of the vectors.
    pub m: Vec<[i64; 3]>,
    pub delta: DMatrix<Complex<R>>,
}

/// `W - v` of one mesh vector and the integer coordinates `G` of its vectors.
type Solved<R> = (DMatrix<Complex<R>>, Vec<[i64; 3]>);

pub struct Screened<R: Real = f64> {
    pub blocks: Vec<Block<R>>,
    /// `eps^-1_00(q -> 0)`.
    pub head: R,
    /// Which mesh vectors were computed and how the others followed.
    pub q_reduction: QReduction,
}

/// The weights `p_a(k) = sum_{n in T} |U_an(k)|^2` of the first `bands` states of a channel's
/// frames in the Bloch subspace of the functions `targets` (zeros without targets).
fn weights<R: PeriodicReal>(channel: &Channel<R>, targets: &[usize], bands: usize) -> Vec<Vec<R>> {
    channel
        .localized
        .gauge
        .iter()
        .map(|gauge| {
            (0..bands)
                .map(|a| {
                    let weight = running_sum(targets.iter().map(|&n| gauge[(a, n)].norm_sqr()));
                    if weight < R::ONE {
                        weight
                    } else {
                        R::ONE
                    }
                })
                .collect()
        })
        .collect()
}

fn view<R: PeriodicReal>(
    frame: &Frame<R>,
    target: Vec<R>,
    bands: usize,
    points: usize,
) -> Bloch<'_, R> {
    Bloch {
        fractional: frame.fractional,
        energies: &frame.energies.as_slice()[..bands],
        target,
        samples: &frame.samples,
        projections: Some(&frame.projections),
        points,
        components: frame.components,
    }
}

/// The index of the mesh point `k + q` (cells in C order).
fn partner(k: usize, q: [i64; 3], size: [usize; 3]) -> usize {
    let at = [
        k / (size[1] * size[2]),
        (k / size[2]) % size[1],
        k % size[2],
    ];
    let moved: [usize; 3] =
        std::array::from_fn(|a| (at[a] as i64 + q[a]).rem_euclid(size[a] as i64) as usize);
    (moved[0] * size[1] + moved[1]) * size[2] + moved[2]
}

/// The index of the mesh point `-q`.
fn negated(t: usize, cell: &Cell) -> usize {
    let q = cell.cell_vector(t);
    partner(
        0,
        std::array::from_fn(|a| (-q[a]).rem_euclid(cell.size[a] as i64)),
        cell.size,
    )
}

/// The Kohn-Sham states of a Wannier calculation as the response reads them: every spin channel's
/// states on the mesh with their weights in the correlated subspace, and the medium.
pub(crate) struct Rest<'a, R: PeriodicReal = f64> {
    wannier: &'a Wannier<R>,
    pub medium: Medium<'a, R>,
    states: Vec<Vec<Bloch<'a, R>>>,
    weights: Vec<Vec<Vec<R>>>,
    pub cell: &'a Cell,
    pub cutoff: f64,
    pub bands: usize,
    /// Pair the mesh vectors the crystal's symmetry makes equal (the default); `false` computes
    /// every one.
    pub reduce: bool,
}

impl<'a, R: PeriodicReal> Rest<'a, R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    /// `ids`: the functions of the home cell whose Bloch subspace is the correlated one (constrained
    /// RPA; ignored for the full RPA).
    pub(crate) fn new(
        wannier: &'a Wannier<R>,
        setup: &'a Setup,
        remainders: &'a Remainders<R>,
        cell: &'a Cell,
        ids: &[usize],
        screening: Screening,
        cutoff: Option<f64>,
        bands: Option<usize>,
    ) -> Result<Self> {
        let crystal: &Crystal<R> = &wannier.crystal;
        let frame_bands = wannier.channels[0].frames[0].energies.as_slice().len();
        let bands = bands.unwrap_or(frame_bands);
        if bands > frame_bands {
            return Err(Error::Unsupported(format!(
                "screening_bands = {bands}, but the Wannier calculation kept {frame_bands} \
                 Kohn-Sham states per k-point: run wannier(..., windows=...) or bands=... with \
                 the states the screening should include"
            )));
        }
        let points = crystal.grid.index.points();
        let targets: &[usize] = if screening == Screening::Crpa {
            ids
        } else {
            &[]
        };
        let weights: Vec<Vec<Vec<R>>> = wannier
            .channels
            .iter()
            .map(|c| weights(c, targets, bands))
            .collect();
        let states = wannier
            .channels
            .iter()
            .zip(&weights)
            .map(|(channel, weight)| {
                channel
                    .frames
                    .iter()
                    .zip(weight)
                    .map(|(frame, w)| view(frame, w.clone(), bands, points))
                    .collect()
            })
            .collect();
        let medium = Medium {
            ctx: &crystal.context,
            grid: &crystal.grid,
            volume: cell.lattice.determinant().abs(),
            fermi: wannier.state.fermi.report(),
            width: wannier.state.options.width,
            degeneracy: crystal.degeneracy(),
            smearing: wannier.state.options.smearing,
            constrained: screening == Screening::Crpa,
            workers: None,
            paw: Some(Paw {
                crystal,
                setup,
                remainders,
            }),
        };
        Ok(Self {
            wannier,
            medium,
            states,
            weights,
            cell,
            cutoff: cutoff.unwrap_or(SCREENING_CUTOFF),
            bands,
            reduce: true,
        })
    }

    /// `(chi, Q, G)` at the mesh point `q_cell` (integer mesh coordinates), reserved.
    pub(crate) fn polarizability(&self, q_cell: [i64; 3]) -> Result<Held<R>> {
        let cell = self.cell;
        let mesh = cell.cells;
        let q = cell.vector::<R>(q_cell);
        let g = within(&cell.lattice.map(R::constant), q, R::constant(self.cutoff));
        let mut pairs: Vec<(&Bloch<'_, R>, &Bloch<'_, R>)> =
            Vec::with_capacity(self.states.len() * mesh);
        for channel in &self.states {
            for k in 0..mesh {
                pairs.push((&channel[k], &channel[partner(k, q_cell, cell.size)]));
            }
        }
        self.medium.polarizability_held(q, g, &pairs, mesh)
    }

    /// The bytes of the frames a transition of this fragment's states reads ([`frames_bytes`]).
    fn frames(&self) -> usize {
        frames_bytes(self.states.iter().flatten())
    }

    /// `rho_ab(Q = 0)` of every pair of states of mesh point `k` of a spin channel.
    pub(crate) fn norms(&self, spin: usize, k: usize) -> Result<DMatrix<Complex<R>>> {
        let ctx = self.medium.ctx;
        let paw = self
            .medium
            .paw
            .ok_or_else(|| invalid("screened downfold requires PAW data"))?;
        let state = &self.states[spin][k];
        let engine = Engine::new(ctx, self.medium.grid, [R::ZERO; 3], &[[0, 0, 0]])?;
        let mut scratch = engine.scratch(ctx)?;
        let augmentation =
            Augmentation::new(paw.crystal, paw.setup, paw.remainders, &engine.vectors)?;
        let n = state.points;
        let components = state.components;
        let bands = state.bands();
        let zero = Complex::new(R::ZERO, R::ZERO);
        let mut scratch_samples = vec![zero; components * bands * n];
        let samples = R::rows(state.samples, 0, &mut scratch_samples)?;
        let mut out = DMatrix::<Complex<R>>::zeros(bands, bands);
        let mut density = [zero];
        for a in 0..bands {
            for b in 0..bands {
                engine.smooth_components(
                    &mut scratch,
                    &components_of(samples, bands, n, components, a),
                    &components_of(samples, bands, n, components, b),
                    &mut density,
                )?;
                for c in 0..components {
                    augmentation.add(
                        &state.component_projection(a, c),
                        &state.component_projection(b, c),
                        &mut density,
                    );
                }
                out[(a, b)] = density[0];
            }
        }
        Ok(out)
    }

    /// `W - v` of every mesh point and the long-wavelength head.
    pub(crate) fn interaction(&self, radius: f64) -> Result<Screened<R>> {
        let cell = self.cell;
        // The mesh points on the lanes of the shared loop of `periodic::screening::interaction`:
        // each vector is one serial polarizability and Dyson solve.
        // When the crystal is time-reversal invariant and the constrained target weights keep
        // `p_a(-k) = p_a(k)`, pair `(q, -q)` via `chi_{GG'}(-q)^* = chi_{-G,-G'}(q)`.
        let energies: Vec<Vec<&[R]>> = self
            .states
            .iter()
            .map(|channel| channel.iter().map(|state| state.energies).collect())
            .collect();
        let constrained = Constrained {
            weights: &self.weights,
            energies: &energies,
        };
        let can_reduce_q = self.reduce
            && self.wannier.crystal.time_reversal
            && (!self.medium.constrained || stars::even_under_inversion(constrained, cell.size));
        let paired = if can_reduce_q {
            (0..cell.cells).filter(|&t| t <= negated(t, cell)).count()
        } else {
            cell.cells
        };
        // The space group's stars, where they leave fewer vectors than the pairing does.
        let stars = if self.reduce {
            match stars::find(&self.wannier.crystal, cell, constrained)? {
                ScreeningPlan::Reduced {
                    representatives, ..
                } if representatives.len() >= paired => ScreeningPlan::Declined(format!(
                    "the operations of the space group leave {} mesh vectors, no fewer than the {paired} \
                     of time reversal",
                    representatives.len()
                )),
                found => found,
            }
        } else {
            ScreeningPlan::Declined("every mesh vector was asked for".into())
        };
        let (mut blocks, q_reduction) = match &stars {
            ScreeningPlan::Reduced {
                representatives,
                operations,
                ..
            } => (
                self.starred_blocks(&stars)?,
                QReduction {
                    mesh: cell.cells,
                    paired,
                    computed: representatives.len(),
                    operations: *operations,
                    declined: None,
                },
            ),
            ScreeningPlan::Declined(why) => (
                self.paired_blocks(can_reduce_q)?,
                QReduction {
                    mesh: cell.cells,
                    paired,
                    computed: paired,
                    operations: 0,
                    declined: Some(why.clone()),
                },
            ),
        };
        let head_stage = self.medium.ctx.stage("screening head");
        let head = long_wavelength_head(
            self.wannier,
            &self.medium,
            cell,
            &self.states,
            &self.weights,
            self.cutoff,
            self.bands,
        )?;
        drop(head_stage);
        // The mesh's first vector is `q = 0` and keeps its own `G = 0` slot, which the head fills.
        let at = blocks[0]
            .m
            .iter()
            .position(|v| *v == [0, 0, 0])
            .ok_or_else(|| invalid("the screened vectors of q = 0 lack G = 0"))?;
        blocks[0].delta[(at, at)] = Complex::new(
            (head - R::ONE) * truncated(R::ZERO, R::constant(radius)),
            R::ZERO,
        );
        Ok(Screened {
            blocks,
            head,
            q_reduction,
        })
    }

    /// `W - v` of every mesh point, one polarizability each, or one per time-reversal pair.
    fn paired_blocks(&self, can_reduce_q: bool) -> Result<Vec<Block<R>>> {
        let cell = self.cell;
        let ctx = self.medium.ctx;
        let mut blocks = Vec::with_capacity(cell.cells);
        let lattice = cell.lattice.map(R::constant);
        let reciprocal = lattice
            .try_inverse()
            .ok_or_else(|| invalid("degenerate cell lattice in screened downfolding"))?
            .transpose()
            * (R::constant(2.0) * R::constant(PI));
        // The vectors that are computed: every one, or with time reversal the smaller of each
        // pair `(q, -q)`, whose task derives the other's polarizability by conjugation. A task is
        // one serial computation, so a vector's matrix is the same whatever lane ran it.
        let computed: Vec<usize> = (0..cell.cells)
            .filter(|&t| !can_reduce_q || t <= negated(t, cell))
            .collect();
        // A lane holds the widest of a vector and of its partner (derived from it, or computed
        // alone when the vector sets do not match).
        let widest = self.widest(
            computed
                .iter()
                .flat_map(|&t| [cell.cell_vector(t), cell.cell_vector(negated(t, cell))]),
        );
        let solve_one =
            |chi: &DMatrix<Complex<R>>,
             vectors: &[[R; 3]],
             g: Vec<[i64; 3]>|
             -> Result<Solved<R>> { Ok((dyson(ctx, chi, vectors)?.correction, g)) };
        let tasks = over_mesh(
            &self.medium,
            computed.len(),
            self.medium.lane_bytes(widest, self.frames()),
            |i| -> Result<Vec<(usize, Solved<R>)>> {
                let t = computed[i];
                let held = self.polarizability(cell.cell_vector(t))?;
                let mut solved = Vec::with_capacity(2);
                solved.push((t, solve_one(&held.chi, &held.vectors, held.g.clone())?));
                let neg_t = negated(t, cell);
                if can_reduce_q && t < neg_t {
                    // The partner `-q` (the mesh vector `neg_t`) from `chi(q)`:
                    // `chi_{GG'}(-q) = chi_{-G,-G'}(q)^*`, folded by the reciprocal vector that
                    // brings `-q` into the cell; the partner's own polarizability when the two
                    // vector sets do not match.
                    let q_cell = cell.cell_vector(neg_t);
                    let neg_q_cell = cell.cell_vector(t);
                    let q_phys = cell.vector::<R>(q_cell);
                    let partner_g = within(&lattice, q_phys, R::constant(self.cutoff));
                    let g_shift =
                        std::array::from_fn(|a| (q_cell[a] + neg_q_cell[a]) / cell.size[a] as i64);
                    let n = partner_g.len();
                    let _partner = ctx.reserve(product(&[n, n, 16])?.saturating_add(n * 48))?;
                    match conjugate_polarizability(&held.chi, &held.g, &partner_g, g_shift) {
                        Some(conjugated) => {
                            let vectors: Vec<[R; 3]> = partner_g
                                .iter()
                                .map(|gi| {
                                    let g_cart = reciprocal
                                        * Vector3::new(
                                            R::constant(gi[0] as f64),
                                            R::constant(gi[1] as f64),
                                            R::constant(gi[2] as f64),
                                        );
                                    [
                                        q_phys[0] + g_cart[0],
                                        q_phys[1] + g_cart[1],
                                        q_phys[2] + g_cart[2],
                                    ]
                                })
                                .collect();
                            solved.push((neg_t, solve_one(&conjugated, &vectors, partner_g)?));
                        }
                        None => {
                            let own = self.polarizability(q_cell)?;
                            solved.push((neg_t, solve_one(&own.chi, &own.vectors, own.g.clone())?));
                        }
                    }
                }
                Ok(solved)
            },
        )?;
        let mut by_vector: Vec<Option<Solved<R>>> = (0..cell.cells).map(|_| None).collect();
        for (t, solved) in tasks.into_iter().flatten() {
            by_vector[t] = Some(solved);
        }
        for (t, solved) in by_vector.into_iter().enumerate() {
            let (correction, g) =
                solved.ok_or_else(|| invalid("a mesh vector was left without a screened block"))?;
            let q_cell = cell.cell_vector(t);
            blocks.push(Block {
                m: g.iter()
                    .map(|v| std::array::from_fn(|a| cell.size[a] as i64 * v[a] + q_cell[a]))
                    .collect(),
                delta: correction,
            });
        }
        Ok(blocks)
    }

    /// The most plane waves any of the mesh vectors `cells` has: what a lane of the loop over
    /// the mesh holds at its widest.
    fn widest(&self, cells: impl Iterator<Item = [i64; 3]>) -> usize {
        cells
            .map(|q| {
                within(
                    &self.cell.lattice.map(R::constant),
                    self.cell.vector::<R>(q),
                    R::constant(self.cutoff),
                )
                .len()
            })
            .max()
            .unwrap_or(0)
    }

    /// `W - v` of every mesh point from the star representatives alone: each representative's
    /// block is solved, and a star member's is the same matrix on the rotated vectors
    /// (conjugated after time reversal), `delta_{W^-T Q, W^-T Q'}(W^-T q) = delta_{QQ'}(q)`.
    fn starred_blocks(&self, stars: &ScreeningPlan) -> Result<Vec<Block<R>>> {
        let ScreeningPlan::Reduced {
            reach,
            representatives,
            ..
        } = stars
        else {
            return Err(invalid("a declined reduction has no stars to rotate"));
        };
        let cell = self.cell;
        let solved = solve(
            &self.medium,
            representatives.len(),
            self.widest(representatives.iter().map(|&t| cell.cell_vector(t))),
            self.frames(),
            |i| self.polarizability(cell.cell_vector(representatives[i])),
            |_, solution, _, g| Ok((solution.correction, g)),
        )?;
        let mut blocks = Vec::with_capacity(cell.cells);
        for (t, r) in reach.iter().enumerate() {
            let at = representatives
                .binary_search(&r.representative)
                .map_err(|_| invalid("a mesh vector has no representative among the stars'"))?;
            let (correction, g) = &solved[at];
            let own = cell.cell_vector(r.representative);
            let q = cell.cell_vector(t);
            let m: Vec<[i64; 3]> = g
                .iter()
                .map(|v| {
                    r.frequencies(std::array::from_fn(|a| cell.size[a] as i64 * v[a] + own[a]))
                })
                .collect();
            if m.iter()
                .any(|v| (0..3).any(|a| (v[a] - q[a]).rem_euclid(cell.size[a] as i64) != 0))
            {
                return Err(invalid(
                    "a rotated screening vector left the mesh vector it stands for",
                ));
            }
            blocks.push(Block {
                m,
                delta: if r.reversed {
                    correction.map(|c| c.conj())
                } else {
                    correction.clone()
                },
            });
        }
        Ok(blocks)
    }
}

/// `eps^-1_00(q -> 0)` from the polarizability at `q = HEAD_WAVEVECTOR` along each Cartesian
/// axis, averaged: the states at `k + q` come from the setup's matrices at the shifted points,
/// each keeping the weight of its band at `k`.
fn long_wavelength_head<R: PeriodicReal>(
    wannier: &Wannier<R>,
    medium: &Medium<'_, R>,
    cell: &Cell,
    states: &[Vec<Bloch<'_, R>>],
    target_weights: &[Vec<Vec<R>>],
    cutoff: f64,
    bands: usize,
) -> Result<R>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let provider = &wannier.setup;
    let crystal: &Crystal<R> = &wannier.crystal;
    let ctx = &crystal.context;
    let points = crystal.grid.index.points();
    let mesh = cell.cells;
    let spins = wannier.channels.len();
    let weights = vec![1. / mesh as f64; mesh];
    let parallel = medium.workers() > 1;
    // The states at `k + q` of one axis: one call sets the matrices of every shifted point up
    // (a call has a fixed cost, 0.25 s for the H2 chain against 0.008 s per point, that chunks
    // would multiply) and the eigensolves, one per point and spin, follow. Every point is
    // independent, so an axis's points run on the layout's lanes; each frame is computed
    // alone, so nothing depends on the number of workers.
    let shifted_frames = |axis: usize| -> Result<Vec<Vec<Frame<R>>>> {
        let mut q = [0.; 3];
        q[axis] = HEAD_WAVEVECTOR;
        let shift = Vector3::from(q);
        let fractional: Vec<[f64; 3]> = states[0]
            .iter()
            .map(|s| {
                std::array::from_fn(|a| {
                    s.fractional[a] + cell.lattice.column(a).dot(&shift) / (2. * PI)
                })
            })
            .collect();
        let kpoints: Vec<crate::KPoint<R>> = provider.matrices_at(ctx, &fractional, &weights)?;
        let one = |point: &crate::KPoint<R>| -> Result<Vec<Frame<R>>> {
            (0..spins)
                .map(|spin| Frame::from_point(crystal, &wannier.state, point, spin, &wannier.bands))
                .collect()
        };
        let per_point: Vec<Vec<Frame<R>>> = if parallel {
            ctx.map_independent(kpoints.len(), |k| one(&kpoints[k]))?
        } else {
            kpoints.iter().map(one).collect::<Result<Vec<_>>>()?
        };
        let mut shifted: Vec<Vec<Frame<R>>> =
            (0..spins).map(|_| Vec::with_capacity(mesh)).collect();
        for frames in per_point {
            for (spin, frame) in frames.into_iter().enumerate() {
                shifted[spin].push(frame);
            }
        }
        Ok(shifted)
    };
    // The axes one after another (each sets its shifted matrices up through the setup, which may
    // use the pool), the points of an axis on the lanes: one level of lanes, never nested.
    let axes: Vec<Vec<Vec<Frame<R>>>> = (0..3).map(shifted_frames).collect::<Result<Vec<_>>>()?;
    // One polarizability and Dyson solve per axis, the three of them on lanes like the mesh
    // vectors; the axes' heads are added in axis order.
    let wavevector = |axis: usize| -> [R; 3] {
        let mut q = [R::ZERO; 3];
        q[axis] = R::constant(HEAD_WAVEVECTOR);
        q
    };
    let lattice = cell.lattice.map(R::constant);
    let widest = (0..3)
        .map(|axis| within(&lattice, wavevector(axis), R::constant(cutoff)).len())
        .max()
        .unwrap_or(0);
    let head_of = |axis: usize| -> Result<R> {
        let shifted = &axes[axis];
        let q = wavevector(axis);
        let views: Vec<Vec<Bloch<'_, R>>> = shifted
            .iter()
            .zip(target_weights)
            .map(|(frames, weight)| {
                frames
                    .iter()
                    .zip(weight)
                    .map(|(frame, w)| view(frame, w.clone(), bands, points))
                    .collect()
            })
            .collect();
        let g = within(&lattice, q, R::constant(cutoff));
        let head = g
            .iter()
            .position(|v| *v == [0, 0, 0])
            .ok_or_else(|| invalid("the head vectors lack G = 0"))?;
        let pairs: Vec<(&Bloch<'_, R>, &Bloch<'_, R>)> = states
            .iter()
            .zip(&views)
            .flat_map(|(own, moved)| own.iter().zip(moved))
            .collect();
        let held = medium.polarizability_held(q, g, &pairs, mesh)?;
        let interaction = dyson(ctx, &held.chi, &held.vectors)?;
        Ok(interaction.inverse_dielectric[(head, head)].re)
    };
    let frames = frames_bytes(states.iter().flatten());
    let heads = over_mesh(medium, 3, medium.lane_bytes(widest, frames), head_of)?;
    let total = heads.iter().fold(R::ZERO, |sum, head| sum + *head);
    Ok(total / R::constant(3.))
}

/// What the screening adds to the bare integrals,
/// `1/Omega_s sum_{q G G'} rho_qp(q+G)^* [W - v]_{GG'}(q) rho_rs(q+G')`, between the pair
/// densities of two spin channels (each with its augmentation remainder).
pub(crate) fn correction<R: PeriodicReal>(
    setup: &Setup,
    remainders: &Remainders<R>,
    cell: &Cell,
    first: &Pairs<R>,
    second: &Pairs<R>,
    screened: &Screened<R>,
) -> Result<Integrals<R>> {
    let (n1, n2) = (first.n, second.n);
    let (a, b) = (n1 * n1, n2 * n2);
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut values = vec![zero; a * b];
    for block in &screened.blocks {
        let count = block.m.len();
        let left = first.at(setup, cell, remainders, &block.m)?;
        let right = second.at(setup, cell, remainders, &block.m)?;
        // delta * right: (count x count) (count x b)
        for p in 0..n1 {
            for q in 0..n1 {
                // The pair (pq) enters as the conjugate of (qp), as in the bare integral.
                let swapped = &left[(q * n1 + p) * count..][..count];
                for r in 0..b {
                    let column = &right[r * count..][..count];
                    let mut sum = zero;
                    for (g, l) in swapped.iter().enumerate() {
                        let mut row = zero;
                        for (h, c) in column.iter().enumerate() {
                            row += block.delta[(g, h)] * c;
                        }
                        sum += l.conj() * row;
                    }
                    values[(p * n1 + q) * b + r] += sum;
                }
            }
        }
    }
    let scale = R::ONE / R::constant(cell.volume);
    for v in &mut values {
        *v = v.scale(scale);
    }
    Ok(Integrals {
        first: n1,
        second: n2,
        values,
    })
}
