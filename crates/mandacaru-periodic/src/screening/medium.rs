//! The static Kohn-Sham polarizability `chi_{GG'}(q)` of a mesh of Bloch states:
//!
//! ```text
//! chi_{GG'}(q) = 1/(N Omega) sum_{k,a,b} w_ab  rho_ab(q+G) rho_ab(q+G')^*,
//! w_ab = g (f_a - f_b) / (e_a - e_b) (1 - p_a p_b),
//! ```
//!
//! over the pairs `(a at k, b at k+q)` of every spin channel, `f` the Fermi-Dirac or other
//! smearing occupation of the SCF, `g` the spin degeneracy, `p` each state's weight in the target
//! subspace (constrained RPA; `p = 0` gives the full RPA) and `rho` the transition density with
//! its PAW augmentation ([`transitions`](super::transitions)). A degenerate pair takes the slope
//! of the smearing. Atomic units, Bohr^-3 Hartree^-1.
use super::{
    bloch::Bloch,
    transitions::{components_of, Augmentation, Engine, Remainders, Scratch},
    Options, Polarizability, State,
};
use crate::{
    invalid,
    real::{read_samples, PeriodicReal},
    response::setup::Setup,
    spectrum::Smearing,
    Crystal,
};
use mandacaru_math::{product, Context, Real, Reservation, Result, SpatialGrid, C64};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::mem::size_of;

/// Transition densities computed per dispatch to the pool.
const BATCH: usize = 256;

/// The PAW data the transition densities of a crystal are augmented with.
pub struct Paw<'a, R: PeriodicReal = f64> {
    pub(crate) crystal: &'a Crystal<R>,
    pub(crate) setup: &'a Setup,
    pub(crate) remainders: &'a Remainders<R>,
}

impl<R: PeriodicReal> Clone for Paw<'_, R> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<R: PeriodicReal> Copy for Paw<'_, R> {}

/// What the response of a crystal's electrons needs besides its states.
pub struct Medium<'a, R: PeriodicReal = f64> {
    pub ctx: &'a Context,
    pub grid: &'a SpatialGrid,
    /// The cell volume (Bohr^3).
    pub volume: f64,
    pub fermi: f64,
    pub width: f64,
    pub degeneracy: f64,
    pub smearing: Smearing,
    /// Remove the transitions inside the target subspace (`1 - p_a p_b`).
    pub constrained: bool,
    pub paw: Option<Paw<'a, R>>,
    /// Workers of the context's pool a polarizability uses for its transition loop, and the most
    /// lanes a loop over wave vectors runs on; `None`: all of them. The result does not depend
    /// on it.
    pub workers: Option<usize>,
}

impl<'a, R: PeriodicReal> Medium<'a, R> {
    /// The workers of the context's pool a parallel region uses: `workers` capped at the pool,
    /// one without a pool.
    pub fn workers(&self) -> usize {
        if self.ctx.pool().is_some() {
            self.workers
                .unwrap_or(self.ctx.width())
                .clamp(1, self.ctx.width())
        } else {
            1
        }
    }
    /// The lanes a loop over wave vectors may run on: the workers a request for fewer than the
    /// pool's gave (`None`: no cap beyond the layout's).
    pub(crate) fn lane_cap(&self) -> usize {
        self.workers.unwrap_or(usize::MAX)
    }
    /// The bytes [`Medium::polarizability`] allocates outside the `Context`'s accounting at
    /// `vectors` wave vectors, which it reserves before it allocates them: the engine's tables
    /// (the plane-wave phases over the cell grid, the vector lists) and the augmentation's (the
    /// compensation shapes and every atom's remainder transforms).
    pub(crate) fn tables_bytes(&self, vectors: usize) -> usize {
        let complex = size_of::<Complex<R>>();
        // The compensation shapes and the remainder transforms are built in float64 and rounded
        // once into `R`: their float64 size is the peak.
        let per_vector = 8
            + complex
            + 24
            + self.paw.map_or(0, |paw| {
                16 * (paw.crystal.channels + paw.remainders.entries())
            });
        vectors
            .saturating_mul(per_vector)
            .saturating_add(self.grid.index.points().saturating_mul(complex))
    }
    /// The bytes one wave vector's polarizability and Dyson solve hold at `vectors` plane waves,
    /// the most a lane of a loop over wave vectors needs at once: the engine's and
    /// augmentation's tables, the accumulator's blocks and the batch of transition densities,
    /// the worker's transform scratch, the two frames of the pair being transformed
    /// (`frames`, see [`frames_bytes`]: a frame the states hold archived or in single precision is
    /// read into a complex double array of its own), the polarizability itself and the Dyson
    /// solve's matrices (counted as `14` complex `vectors x vectors` matrices). A bound for
    /// sizing the lanes; each allocation is reserved from the `Context` on its own.
    pub(crate) fn lane_bytes(&self, vectors: usize, frames: usize) -> usize {
        let (complex, real) = (size_of::<Complex<R>>(), size_of::<R>());
        let blocks =
            vectors.saturating_mul(BATCH * complex + 128 * (complex + real + real + complex));
        let matrices = vectors.saturating_mul(vectors).saturating_mul(14 * complex);
        let scratch = self.grid.index.points().saturating_mul(2 * complex);
        self.tables_bytes(vectors)
            .saturating_add(blocks)
            .saturating_add(matrices)
            .saturating_add(scratch)
            .saturating_add(frames)
    }
    /// `(chi, Q)` at `q` (Cartesian, Bohr^-1) on the vectors `Q = q + G` of the integer cell
    /// coordinates `g`, from `pairs` of `(k, k + q)` states, `mesh` the number of k-points the
    /// sum is averaged over.
    pub fn polarizability(
        &self,
        q: [R; 3],
        g: &[[i64; 3]],
        pairs: &[(&Bloch<'_, R>, &Bloch<'_, R>)],
        mesh: usize,
    ) -> Result<(DMatrix<Complex<R>>, Vec<[R; 3]>)> {
        let Held { chi, vectors, .. } = self.polarizability_held(q, g.to_vec(), pairs, mesh)?;
        Ok((chi, vectors))
    }
    /// [`Medium::polarizability`] for the loop over wave vectors: the polarizability, its vectors
    /// `Q` and the integer vectors `g` it was given, with the reservations that cover them
    /// handed to the caller, so that none of them ever exists unreserved.
    pub(crate) fn polarizability_held(
        &self,
        q: [R; 3],
        g: Vec<[i64; 3]>,
        pairs: &[(&Bloch<'_, R>, &Bloch<'_, R>)],
        mesh: usize,
    ) -> Result<Held<R>> {
        self.polarizability_held_at(q, g, pairs, mesh, 0.0)
    }

    pub(crate) fn polarizability_held_at(
        &self,
        q: [R; 3],
        g: Vec<[i64; 3]>,
        pairs: &[(&Bloch<'_, R>, &Bloch<'_, R>)],
        mesh: usize,
        omega_imag: f64,
    ) -> Result<Held<R>> {
        let ctx = self.ctx;
        if mesh == 0 || g.is_empty() {
            return Err(invalid(
                "a polarizability needs a mesh and reciprocal vectors",
            ));
        }
        let setup_stage = ctx.stage("response setup");
        let mut tables = ctx.reserve(self.tables_bytes(g.len()))?;
        let engine = Engine::<R>::new(ctx, self.grid, q, &g)?;
        let augmentation = self
            .paw
            .map(|p| Augmentation::new(p.crystal, p.setup, p.remainders, &engine.vectors))
            .transpose()?;
        let mut accumulator = Polarizability::<R>::new_at(
            ctx,
            g.len(),
            Options {
                cell_volume: self.volume,
                kpoints: mesh,
                fermi: self.fermi,
                width: self.width,
                degeneracy: self.degeneracy,
                smearing: self.smearing,
                constrained: self.constrained,
            },
            omega_imag,
        )?;
        // The transition densities are independent of each other, so they are computed on the
        // context's pool, one contiguous share of a batch per worker with its own scratch, and
        // then added to the accumulator one by one in the order of the loops below: the sum does
        // not depend on the thread count (no atomic or per-thread partial sums).
        let workers = self.workers();
        let mut scratch = (0..workers)
            .map(|_| engine.scratch(ctx))
            .collect::<Result<Vec<_>>>()?;
        let nv = g.len();
        let mut batch = ctx.allocate::<Complex<R>>(product(&[BATCH, nv])?)?;
        drop(setup_stage);
        for (left, right) in pairs {
            left.check()?;
            right.check()?;
            if left.components != right.components {
                return Err(invalid(
                    "a transition pairs states of different component counts",
                ));
            }
            let (n, components) = (left.points, left.components);
            let l = read_samples::<R>(ctx, left.samples, 0, components * left.bands() * n)?;
            let r = read_samples::<R>(ctx, right.samples, 0, components * right.bands() * n)?;
            let (lb, rb) = (left.bands(), right.bands());
            let state = |bloch: &Bloch<'_, R>, a: usize| State {
                energy: bloch.energies[a],
                target: bloch.target[a],
            };
            let mut todo: Vec<(usize, usize)> = vec![];
            for a in 0..left.bands() {
                for b in 0..right.bands() {
                    if accumulator
                        .transition_weight(state(left, a), state(right, b))?
                        .mag()
                        > R::constant(1e-12)
                    {
                        todo.push((a, b));
                    }
                }
            }
            for chunk in todo.chunks(BATCH) {
                let share = chunk.len().div_ceil(workers);
                let out = &mut batch.as_mut_slice()[..chunk.len() * nv];
                let densities_stage = ctx.stage("transition densities");
                let compute = |(pieces, own): (&[(usize, usize)], &mut Scratch<R>),
                               rows: &mut [Complex<R>]|
                 -> Result<()> {
                    for (&(a, b), row) in pieces.iter().zip(rows.chunks_mut(nv)) {
                        engine.smooth_components(
                            own,
                            &components_of(&l, lb, n, components, a),
                            &components_of(&r, rb, n, components, b),
                            row,
                        )?;
                        if let Some(augmentation) = &augmentation {
                            for c in 0..components {
                                augmentation.add(
                                    &left.component_projection(a, c),
                                    &right.component_projection(b, c),
                                    row,
                                );
                            }
                        }
                    }
                    Ok(())
                };
                match ctx.pool().filter(|_| workers > 1) {
                    Some(pool) => pool.install(|| {
                        chunk
                            .par_chunks(share)
                            .zip(scratch.par_iter_mut())
                            .zip(out.par_chunks_mut(share * nv))
                            .try_for_each(|((pieces, own), rows)| compute((pieces, own), rows))
                    })?,
                    None => compute((chunk, &mut scratch[0]), out)?,
                }
                drop(densities_stage);
                let _sums = ctx.stage("polarizability sums");
                for (&(a, b), row) in chunk.iter().zip(out.chunks(nv)) {
                    accumulator.add(state(left, a), state(right, b), row)?;
                }
            }
        }
        let _sums = ctx.stage("polarizability sums");
        let (chi, chi_memory) = accumulator.finish()?;
        // What the caller keeps besides the polarizability: the vectors `Q` and the integer
        // vectors `g` (a `[f64; 3]` and a `[i64; 3]` each), which stay reserved as long as it
        // holds them; the rest of the tables is released with the engine and the augmentation.
        tables.shrink_to(product(&[g.len(), 48])?)?;
        Ok(Held {
            chi,
            vectors: engine.vectors,
            g,
            _chi: chi_memory,
            _tables: tables,
        })
    }
}

/// A polarizability with the vectors it is on and the memory that covers them (see
/// [`Medium::polarizability_held`]): the reservations end when the value does.
pub(crate) struct Held<R: PeriodicReal = f64> {
    pub chi: DMatrix<Complex<R>>,
    /// `Q = q + G`.
    pub vectors: Vec<[R; 3]>,
    /// The integer cell coordinates `G`.
    pub g: Vec<[i64; 3]>,
    _chi: Reservation,
    _tables: Reservation,
}

/// The bytes the two frames of a transition pair may be read into: a frame held archived or in
/// the other precision is read into a complex array of the scalar of its own (`components *
/// bands * points` elements), so the widest frame of `states` twice.
pub(crate) fn frames_bytes<'a, 'b: 'a, R: PeriodicReal>(
    states: impl IntoIterator<Item = &'a Bloch<'b, R>>,
) -> usize {
    states
        .into_iter()
        .map(|state| {
            state
                .components
                .saturating_mul(state.bands())
                .saturating_mul(state.points)
                .saturating_mul(size_of::<Complex<R>>())
        })
        .max()
        .unwrap_or(0)
        .saturating_mul(2)
}

/// Vectors whose lengths agree to this share of the cutoff are one shell: the vectors of a star of
/// the space group have one `|q + G|` to rounding, and to the distortion of the lattice when the
/// cell is symmetric only to the tolerance of the detection (about 1e-5 of a cell edge), so a cut
/// that falls between them takes the whole shell or none.
pub const SHELL_TOLERANCE: f64 = 1e-5;

/// The integer cell coordinates `g` with `|q + B g| <= cutoff`, `B` the cell's reciprocal
/// vectors (columns of `2 pi A^-T`), `G = 0` first among equals by lexicographic order.
///
/// The cut is shell-closed: vectors whose lengths differ by at most [`SHELL_TOLERANCE`] of the
/// cutoff, chained, are one shell, and a shell whose shortest vector is inside the cutoff is
/// taken whole (a cutoff that lies on a shell would otherwise keep part of a star, which no
/// symmetry operation maps onto itself). Where no shell lies on the cutoff the set is the plain
/// `|q + B g| <= cutoff`.
pub fn within<R: Real>(lattice: &Matrix3<R>, q: [R; 3], cutoff: R) -> Vec<[i64; 3]> {
    let Some(inverse) = lattice.try_inverse() else {
        return Vec::new();
    };
    let two_pi = R::constant(2.) * R::constant(PI);
    let reciprocal = inverse.transpose() * two_pi;
    let q = Vector3::from(q);
    let reach: [i64; 3] = std::array::from_fn(|a| {
        (cutoff * lattice.column(a).norm() / two_pi).ceil().report() as i64 + 1
    });
    let slack = R::constant(SHELL_TOLERANCE) * cutoff;
    // A shell reaches past the cutoff by its own spread, a few times the tolerance at most.
    let limit = cutoff + R::constant(4.) * slack;
    let mut candidates: Vec<([i64; 3], R)> = Vec::new();
    for x in -reach[0]..=reach[0] {
        for y in -reach[1]..=reach[1] {
            for z in -reach[2]..=reach[2] {
                let step = Vector3::new(
                    R::constant(x as f64),
                    R::constant(y as f64),
                    R::constant(z as f64),
                );
                let norm = (q + reciprocal * step).norm();
                if norm <= limit {
                    candidates.push(([x, y, z], norm));
                }
            }
        }
    }
    if candidates.iter().all(|c| c.1 <= cutoff) {
        return candidates.into_iter().map(|c| c.0).collect();
    }
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        candidates[a]
            .1
            .partial_cmp(&candidates[b].1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept = vec![false; candidates.len()];
    let mut shell: Vec<usize> = Vec::new();
    let mut last = R::constant(f64::NEG_INFINITY);
    for &i in order.iter().chain(std::iter::once(&usize::MAX)) {
        let norm = candidates
            .get(i)
            .map_or(R::constant(f64::INFINITY), |c| c.1);
        if norm - last > slack && !shell.is_empty() {
            if candidates[shell[0]].1 <= cutoff {
                shell.iter().for_each(|&s| kept[s] = true);
            }
            shell.clear();
        }
        if i != usize::MAX {
            shell.push(i);
            last = norm;
        }
    }
    candidates
        .into_iter()
        .zip(kept)
        .filter_map(|(c, keep)| keep.then_some(c.0))
        .collect()
}

/// The polarizability of the Gamma-point Kohn-Sham states of `crystal` alone, on the vectors
/// `Q = B m` of the integer coordinates `m` of its own reciprocal lattice (every pair of its
/// states at `q = 0`). For a crystal that is the Born-von Karman supercell of a mesh this is the
/// mesh's polarizability `chi_{GG'}(q)` on `Q = q + G`: the same transitions counted without the
/// pairing of `k` with `k + q`. An audit seam of the mesh sum, not a route to a result.
///
/// The states' energies are the raw eigenvalues plus `energy_shift` (a frame's own crystal
/// `reference` is taken out), so the caller puts them on the scale of the Fermi level it passes.
pub fn gamma_polarizability(
    crystal: &Crystal,
    result: &crate::PeriodicResult,
    spin: usize,
    energy_shift: f64,
    fermi: f64,
    width: f64,
    smearing: Smearing,
    m: &[[i64; 3]],
) -> Result<DMatrix<C64>> {
    use crate::wannier::sampling::Frame;
    let ctx = &crystal.context;
    let setup = Setup::new(crystal)?;
    let remainders = Remainders::new(ctx, &setup)?;
    let bands: Vec<usize> = (0..crystal.bands()).collect();
    let frame = Frame::from_point(crystal, result, &crystal.points[0], spin, &bands)?;
    let energies: Vec<f64> = frame
        .energies
        .as_slice()
        .iter()
        .map(|e| e - crystal.reference + energy_shift)
        .collect();
    let points = crystal.grid.index.points();
    let state = Bloch {
        fractional: frame.fractional,
        energies: &energies,
        target: vec![0.; energies.len()],
        samples: &frame.samples,
        projections: Some(&frame.projections),
        points,
        components: frame.components,
    };
    let lattice = crate::wannier::sampling::lattice(&crystal.grid);
    let medium = Medium::<f64> {
        ctx,
        grid: &crystal.grid,
        volume: lattice.determinant().abs(),
        fermi,
        width,
        degeneracy: crystal.degeneracy(),
        smearing,
        constrained: false,
        workers: None,
        paw: Some(Paw {
            crystal,
            setup: &setup,
            remainders: &remainders,
        }),
    };
    let (chi, _) = medium.polarizability([0.; 3], m, &[(&state, &state)], 1)?;
    Ok(chi)
}
