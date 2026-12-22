//! Transition densities `rho_ab(q + G) = int_cell psi_{ak}^*(r) psi_{b,k+q}(r) e^{-i(q+G).r} dr` of
//! pseudo Bloch states, with the PAW augmentation of the pair:
//!
//! ```text
//! rho_ab(Q) = smooth(Q) + sum_c Q^c_ab g_c(Q) + sum_A sum_{ij in A} <psi_a|p_i> <p_j|psi_b> E^A_ij(Q),
//! Q^c_ab = sum_ij <psi_a|p_i> B_c[i,j] <p_j|psi_b>
//! ```
//!
//! the smooth product on the cell grid, the compensation charge of every multipole channel `c`
//! (shape `g_c`, moment blocks `B_c`) and the remainder the compensation leaves of the
//! augmentation density of each atom's projector pairs (`E^A`, [`Remainder`]). Atomic units.
use crate::real::PeriodicReal;
use crate::{
    invalid, response::setup::Setup, setup::remainder::projector_columns,
    setup::remainder::Remainder, Crystal,
};
use mandacaru_math::{fft::Fft3, product, Buffer, Context, Real, Result, SpatialGrid, C64};
use nalgebra::{Matrix3, Vector3};
use num_complex::Complex;
use std::f64::consts::PI;

/// A table of the geometry (float64: the compensation shapes, the remainder transforms, the
/// phases of the grid) rounded once into the scalar `R` of the calculation.
pub(crate) fn rounded<R: Real>(z: C64) -> Complex<R> {
    Complex::new(R::constant(z.re), R::constant(z.im))
}

/// The remainder tables of every atom with projectors, built once per setup.
pub struct Remainders<R: Real = f64> {
    atoms: Vec<(Vec<usize>, Remainder<R>)>,
}

impl<R: Real> Remainders<R> {
    pub(crate) fn new(ctx: &Context, setup: &Setup) -> Result<Self> {
        let owners = setup.projector_atoms();
        let labels = setup.projector_labels();
        let sites = setup.sites();
        let mut atoms = vec![];
        for atom in 0..sites.atoms.len() {
            let columns = projector_columns(&owners, atom);
            if columns.is_empty() {
                continue;
            }
            let projectors: Vec<mandacaru_paw::onecenter::Projector> = columns
                .iter()
                .map(|&j| mandacaru_paw::onecenter::Projector {
                    l: labels[j].0,
                    m: labels[j].1,
                    index: labels[j].2,
                    real: false,
                })
                .collect();
            let remainder = Remainder::new(
                ctx,
                setup.dataset(atom),
                setup.shapes(),
                mandacaru_paw::onecenter::Basis::Raw,
                &projectors,
                sites.atoms[atom].center,
            )?;
            atoms.push((columns, remainder));
        }
        Ok(Self { atoms })
    }
    /// No remainders: the pair densities of the self-consistent field, which has none
    /// (`optics::dielectric::dielectric_without_remainders`).
    pub(crate) fn absent() -> Self {
        Self { atoms: vec![] }
    }
    /// The entries of `E_ab(Q)` per wave vector, summed over the atoms (`sum m^2`): what
    /// [`Remainders::tables`] stores for each vector.
    pub(crate) fn entries(&self) -> usize {
        self.atoms
            .iter()
            .map(|(columns, _)| columns.len() * columns.len())
            .sum()
    }
    /// For each atom with projectors: its columns and `E_ab(Q)` at `vectors`,
    /// `[(a * m + b) * vectors.len() + v]`.
    pub fn tables(&self, vectors: &[[R; 3]]) -> Result<Vec<(&[usize], Vec<Complex<R>>)>> {
        self.atoms
            .iter()
            .map(|(columns, remainder)| {
                let m = columns.len();
                let mut table = vec![Complex::new(R::ZERO, R::ZERO); m * m * vectors.len()];
                remainder.transforms(vectors, &mut table)?;
                Ok((columns.as_slice(), table))
            })
            .collect()
    }
}

/// The augmentation of the pair densities at one set of wave vectors.
pub struct Augmentation<'a, R: Real = f64> {
    blocks: &'a [Complex<R>],
    p: usize,
    count: usize,
    /// The projector columns each multipole channel's atom owns.
    own: Vec<Vec<usize>>,
    /// `shape[c * count + v]`: the compensation shape of channel `c` at `Q_v`.
    shape: Vec<Complex<R>>,
    /// Per atom: its projector columns and `E_ab(Q_v)`.
    remainders: Vec<(&'a [usize], Vec<Complex<R>>)>,
}

impl<'a, R: PeriodicReal> Augmentation<'a, R> {
    pub(crate) fn new(
        crystal: &'a Crystal<R>,
        setup: &'a Setup,
        remainders: &'a Remainders<R>,
        vectors: &[[R; 3]],
    ) -> Result<Self> {
        let channels = crystal.channels;
        let mut shape = vec![C64::default(); channels * vectors.len()];
        // The setup's shape tables are float64 geometry: they read the wave vectors as they were
        // rounded into `R`.
        let wide: Vec<[f64; 3]> = vectors.iter().map(|v| v.map(|x| x.report())).collect();
        setup
            .shapes()
            .transforms(&setup.sites(), &wide, &mut shape, vectors.len())?;
        let owners = setup.projector_atoms();
        let own = setup
            .sites()
            .channels
            .iter()
            .map(|&(atom, _, _)| projector_columns(&owners, atom))
            .collect();
        Ok(Self {
            blocks: crystal.blocks.as_slice(),
            p: crystal.p,
            count: vectors.len(),
            own,
            shape: shape.into_iter().map(rounded::<R>).collect(),
            remainders: remainders.tables(vectors)?,
        })
    }
    /// Adds the augmentation of the pair `(a, b)` with projector overlaps `pa = <psi_a|p>` and
    /// `pb = <psi_b|p>` to `out` (the smooth part is already there).
    pub fn add(&self, pa: &[Complex<R>], pb: &[Complex<R>], out: &mut [Complex<R>]) {
        let (p, count) = (self.p, self.count);
        for (c, own) in self.own.iter().enumerate() {
            let mut charge = Complex::new(R::ZERO, R::ZERO);
            for &i in own {
                for &j in own {
                    charge += pa[i] * self.blocks[(c * p + i) * p + j] * pb[j].conj();
                }
            }
            if charge.norm_sqr() == R::ZERO {
                continue;
            }
            let row = &self.shape[c * count..(c + 1) * count];
            for (o, s) in out.iter_mut().zip(row) {
                *o += charge * s;
            }
        }
        for (columns, table) in &self.remainders {
            let m = columns.len();
            for (a, &i) in columns.iter().enumerate() {
                for (b, &j) in columns.iter().enumerate() {
                    let pair = pa[i] * pb[j].conj();
                    if pair.norm_sqr() == R::ZERO {
                        continue;
                    }
                    let row = &table[(a * m + b) * count..(a * m + b + 1) * count];
                    for (o, e) in out.iter_mut().zip(row) {
                        *o += pair * e;
                    }
                }
            }
        }
    }
}

/// The grid values of state `a` of `bands` states of `components` components stored
/// `[component][state][point]` (a frame's layout), one slice per component.
pub fn components_of<R: Real>(
    values: &[Complex<R>],
    bands: usize,
    points: usize,
    components: usize,
    a: usize,
) -> Vec<&[Complex<R>]> {
    (0..components)
        .map(|c| &values[(c * bands + a) * points..(c * bands + a + 1) * points])
        .collect()
}

/// What one worker needs to transform a product: its own FFT plan and work array.
pub struct Scratch<R: Real = f64> {
    fft: Fft3<R>,
    work: Buffer<Complex<R>>,
}

/// The smooth transition densities at the wave vectors `q + G` of a cell grid. Shared read-only
/// by the workers, each of which owns a [`Scratch`]. The phases and the factors of the grid are
/// tables of the geometry (float64), rounded once into `R`.
pub struct Engine<R: Real = f64> {
    shape: [usize; 3],
    points: usize,
    q_phase: Vec<Complex<R>>,
    index: Vec<usize>,
    to_g: Vec<Complex<R>>,
    pub vectors: Vec<[R; 3]>,
}

impl<R: Real> Engine<R> {
    /// `g`: integer reciprocal-lattice coordinates of the cell; `q`: Cartesian. The geometry of the
    /// grid (its step and origin, the points) is read in the scalar `R`: float64 reads it as it is
    /// and float32 rounds it once and forms the cell, the reciprocal vectors and every phase in
    /// float32.
    pub fn new(ctx: &Context, grid: &SpatialGrid, q: [R; 3], g: &[[i64; 3]]) -> Result<Self> {
        let shape = grid.index.shape();
        let points = grid.index.points();
        let cell: Matrix3<R> = grid.step.map(R::constant)
            * Matrix3::from_diagonal(&Vector3::from(shape.map(|n| R::constant(n as f64))));
        let reciprocal = cell
            .try_inverse()
            .ok_or_else(|| invalid("singular cell"))?
            .transpose()
            * (R::constant(2.) * R::constant(PI));
        let origin = grid.origin.map(R::constant);
        let dv = R::constant(grid.index.dv());
        let mut index = Vec::with_capacity(g.len());
        let mut to_g = Vec::with_capacity(g.len());
        let mut vectors = Vec::with_capacity(g.len());
        for v in g {
            if (0..3).any(|a| 2 * v[a].unsigned_abs() as usize >= shape[a]) {
                return Err(invalid(
                    "a screened reciprocal vector reaches the grid's Nyquist wave number: lower \
                     the screening cutoff or refine the grid",
                ));
            }
            let wrapped: [usize; 3] =
                std::array::from_fn(|a| v[a].rem_euclid(shape[a] as i64) as usize);
            index.push((wrapped[0] * shape[1] + wrapped[1]) * shape[2] + wrapped[2]);
            let k = reciprocal
                * Vector3::new(
                    R::constant(v[0] as f64),
                    R::constant(v[1] as f64),
                    R::constant(v[2] as f64),
                );
            let angle = -(k[0] * origin[0] + k[1] * origin[1] + k[2] * origin[2]);
            to_g.push(Complex::new(dv * angle.cos(), dv * angle.sin()));
            vectors.push([q[0] + k[0], q[1] + k[1], q[2] + k[2]]);
        }
        let q_phase = (0..points)
            .map(|x| {
                let r = grid.point(x).map(R::constant);
                let angle = -(q[0] * r[0] + q[1] * r[1] + q[2] * r[2]);
                Complex::new(angle.cos(), angle.sin())
            })
            .collect();
        let _ = ctx;
        Ok(Self {
            shape,
            points,
            q_phase,
            index,
            to_g,
            vectors,
        })
    }
    /// One worker's scratch.
    pub fn scratch(&self, ctx: &Context) -> Result<Scratch<R>> {
        Ok(Scratch {
            fft: Fft3::new(ctx, self.shape)?,
            work: ctx.allocate(product(&[self.points])?)?,
        })
    }
    /// `out[g] = dv e^{-i r0.G} DFT[psi_a^* psi_b e^{-i q.r}](G)` for the `G` of the engine.
    pub fn smooth(
        &self,
        scratch: &mut Scratch<R>,
        a: &[Complex<R>],
        b: &[Complex<R>],
        out: &mut [Complex<R>],
    ) -> Result<()> {
        self.smooth_components(scratch, &[a], &[b], out)
    }
    /// [`Self::smooth`] of two states of one or two components (a spinor's spin-up and
    /// spin-down grid values): the charge transition density, `psi_a^dagger psi_b` summed over
    /// the components before the one transform.
    pub fn smooth_components(
        &self,
        scratch: &mut Scratch<R>,
        a: &[&[Complex<R>]],
        b: &[&[Complex<R>]],
        out: &mut [Complex<R>],
    ) -> Result<()> {
        if a.is_empty()
            || a.len() != b.len()
            || a.iter().chain(b).any(|x| x.len() != self.points)
            || out.len() != self.index.len()
        {
            return Err(invalid("a transition density has the wrong size"));
        }
        let work = scratch.work.as_mut_slice();
        for (((w, x), y), phase) in work.iter_mut().zip(a[0]).zip(b[0]).zip(&self.q_phase) {
            *w = x.conj() * y * phase;
        }
        for (x, y) in a[1..].iter().zip(&b[1..]) {
            for (((w, x), y), phase) in work.iter_mut().zip(*x).zip(*y).zip(&self.q_phase) {
                *w += x.conj() * y * phase;
            }
        }
        scratch.fft.transform(work, false)?;
        for ((o, &i), s) in out.iter_mut().zip(&self.index).zip(&self.to_g) {
            *o = work[i] * s;
        }
        Ok(())
    }
}
