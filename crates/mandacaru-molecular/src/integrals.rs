use super::{growing_rows::GrowingRows, invalid, SpatialGrid};
use crate::real::MolecularReal;
use mandacaru_basis::Basis;
use mandacaru_math::fft::{spectral_laplacian, Poisson};
use mandacaru_math::linalg::real_eigen;
use mandacaru_math::C64;
use mandacaru_math::{product, Buffer, Context, Geometry, Reservation, Result};
use mandacaru_math::{
    storage::Precision, storage::RealSamples, storage::Sample, storage::SampleBlocks, with_rows,
};
use mandacaru_paw::{pair_leaves::PairColumns, pair_leaves::PairCorrection};
use nalgebra::DMatrix;
use std::sync::{Arc, Mutex};

/// The default stopping threshold of the pivoted Cholesky factorization, in eV. The `two_body` option of `Mandacaru` reads this value from the extension, and
/// every constructor below falls back to it when no tolerance is passed: one definition.
pub const DEFAULT_CHOLESKY_TOLERANCE_EV: f64 = 1e-8;
/// [`DEFAULT_CHOLESKY_TOLERANCE_EV`] in Hartree (3.6749322175654994e-10).
pub const DEFAULT_CHOLESKY_TOLERANCE_HA: f64 =
    DEFAULT_CHOLESKY_TOLERANCE_EV / mandacaru_math::units::HARTREE_TO_EV;

pub fn pair(a: usize, b: usize) -> usize {
    let (a, b) = (a.max(b), a.min(b));
    a * (a + 1) / 2 + b
}

pub(crate) fn unpack_pair(p: usize) -> (usize, usize) {
    let mut a = (((8 * p + 1) as f64).sqrt() as usize).saturating_sub(1) / 2;
    while a * (a + 1) / 2 > p {
        a -= 1;
    }
    while (a + 1) * (a + 2) / 2 <= p {
        a += 1;
    }
    (a, p - a * (a + 1) / 2)
}

pub(crate) fn packed_len(n: usize) -> Result<usize> {
    n.checked_mul(n.checked_add(1).ok_or(mandacaru_math::Error::Overflow)?)
        .map(|v| v / 2)
        .ok_or(mandacaru_math::Error::Overflow)
}
/// Density-independent additions from a separable pseudopotential setup.
pub struct MolecularCorrections {
    pub external: Buffer<f64>,
    pub overlap: DMatrix<f64>,
    pub potential: DMatrix<f64>,
    pub pairs: Arc<PairCorrection>,
    pub charges: Vec<f64>,
    pub electrons: usize,
    pub dft: Option<PawKohnSham>,
    /// Why Hartree-Fock has no frozen-core exchange for one of the molecule's species (it names
    /// the element); `None` when every core is empty or has its core-valence exchange in `one`.
    pub core_refusal: Option<String>,
    /// Whether every species' core is one a screened hybrid supports (empty or a valid closed
    /// `FrozenCore`).
    pub hybrid_core_supported: bool,
    pub hubbard: Option<crate::hubbard::MolecularHubbard>,
    /// The spheres' exact one-center Hartree and exchange-correlation remainders (a setup of
    /// datasets; `None` for custom corrections, which keep the linearized one-center terms).
    pub spheres: Option<crate::sphere_terms::MolecularSpheres>,
    pub projections: Option<Vec<DMatrix<f64>>>,
    pub electrostatic: Option<DMatrix<f64>>,
    pub ionic: Option<Vec<f64>>,
}
/// Frozen atomic one-center KS model, separate from the interacting HF model.
pub struct PawKohnSham {
    pub one: DMatrix<f64>,
    pub pairs: PairCorrection,
    pub core: Buffer<f64>,
    pub core_tau: Buffer<f64>,
    pub constant: f64,
    pub relativistic_exchange: bool,
    pub memory: Reservation,
}
pub enum Eri<R: MolecularReal = f64> {
    Augmented {
        m: usize,
        base: Arc<Eri<R>>,
        correction: Arc<PairCorrection>,
    },
    Packed {
        m: usize,
        values: Buffer<R>,
    },
    Cholesky {
        m: usize,
        rank: usize,
        factors: RealSamples,
        /// Maximum unused diagonal when measured by adaptive pivot selection.
        /// Fixed-pivot response does not scan unused Coulomb columns.
        residual: Option<R>,
        pivots: Buffer<usize>,
    },
    /// The Cholesky factors of a pair matrix the lattice translations of a supercell leave
    /// invariant, stored once per translation orbit of pivots
    /// ([`cholesky_by_translation_orbits`]): factor `(o, t)` is the stored vector `o` carried by
    /// translation `t`, `L_pq = w_o[pair(t^-1 p, t^-1 q)]`, over the distinct translates of the
    /// orbit's pivot (`columns`, in factor order).
    Translated {
        m: usize,
        /// The stored vectors, pair-major `n x stored`.
        stored: usize,
        factors: Buffer<R>,
        translations: Arc<Translations>,
        /// (stored vector, translation) of every factor.
        columns: Vec<(usize, usize)>,
        /// As for [`Eri::Cholesky`].
        residual: Option<R>,
        /// The representative pivot of every orbit and how many eigenvalues of its block were
        /// kept: the plan a fixed-pivot factorization replays.
        pivots: Buffer<usize>,
        kept: Vec<usize>,
    },
    /// A pair matrix with negative eigenvalues, factored with their sign: the factored base of
    /// its positive part minus the squares of the symmetric `m x m` matrices of its negative part,
    /// `(pq|rs) = sum_P L^P_pq L^P_rs - sum_Q N^Q_pq N^Q_rs`, all in the scalar `R`.
    Signed {
        m: usize,
        positive: Arc<Eri<R>>,
        negative: Vec<DMatrix<R>>,
        memory: Reservation,
    },
}
/// The pivots of a fixed-pivot Cholesky factorization of the packed pair matrix (`pair(p, r)`
/// indices of the orthonormal frame) and its triangle: `W[S,S] = T T^T` with `T` lower triangular
/// and the factors `L = W[:,S] T^-T` carrying `L[S,:] = T` ([`Eri::fixed_pivot_plan`]).
#[derive(Clone, Debug)]
pub struct PivotPlan<R: MolecularReal = f64> {
    pub m: usize,
    /// The packed pair of each pivot, in pivot order.
    pub pivots: Vec<usize>,
    /// `T`, `rank x rank`, lower triangular with a positive diagonal.
    pub triangle: DMatrix<R>,
}
impl<R: MolecularReal> PivotPlan<R> {
    pub fn rank(&self) -> usize {
        self.pivots.len()
    }
    /// The orbital pair `(a, b)`, `a >= b`, of pivot `s`.
    pub fn orbitals(&self, s: usize) -> (usize, usize) {
        unpack_pair(self.pivots[s])
    }
}
/// The lattice translations of a Born-von Karman supercell as permutations of its orbitals:
/// `orbital[t][p]` is the orbital translation `t` carries `p` to, `inverse[t]` its inverse;
/// translation 0 is the identity.
pub struct Translations {
    pub orbital: Vec<Vec<usize>>,
    pub inverse: Vec<Vec<usize>>,
}
impl Translations {
    pub fn new(orbital: Vec<Vec<usize>>) -> Result<Self> {
        let m = orbital.first().map_or(0, Vec::len);
        let mut inverse = vec![vec![usize::MAX; m]; orbital.len()];
        for (map, back) in orbital.iter().zip(&mut inverse) {
            if map.len() != m {
                return Err(invalid("every translation must permute the same orbitals"));
            }
            for (p, &q) in map.iter().enumerate() {
                if q >= m || back[q] != usize::MAX {
                    return Err(invalid(
                        "a translation must be a permutation of the orbitals",
                    ));
                }
                back[q] = p;
            }
        }
        if orbital
            .first()
            .is_some_and(|t| t.iter().enumerate().any(|(p, &q)| p != q))
        {
            return Err(invalid("translation 0 must be the identity"));
        }
        Ok(Self { orbital, inverse })
    }
    /// The identity alone: the plain pivoted Cholesky.
    fn identity(m: usize) -> Self {
        Self {
            orbital: vec![(0..m).collect()],
            inverse: vec![(0..m).collect()],
        }
    }
}
/// How a two-body factorization is stored, for a log: the representation, the
/// rank of the augmentation correction when there is one, and for a Cholesky
/// base its rank and the largest unused diagonal (`None` when the pivots were
/// fixed and the diagonal was not scanned).
#[derive(Debug, Clone, PartialEq)]
pub struct EriReport {
    pub representation: &'static str,
    pub augmentation_rank: Option<usize>,
    pub cholesky: Option<(usize, Option<f64>)>,
}
impl<R: MolecularReal> Eri<R> {
    pub fn report(&self) -> EriReport {
        match self {
            Self::Augmented {
                base, correction, ..
            } => EriReport {
                representation: "cholesky+augmentation",
                augmentation_rank: Some(correction.len()),
                cholesky: base.report().cholesky,
            },
            Self::Signed { positive, .. } => EriReport {
                representation: "cholesky+signed",
                augmentation_rank: None,
                cholesky: positive.report().cholesky,
            },
            Self::Packed { .. } => EriReport {
                representation: "packed",
                augmentation_rank: None,
                cholesky: None,
            },
            Self::Cholesky { rank, residual, .. } => EriReport {
                representation: "cholesky",
                augmentation_rank: None,
                cholesky: Some((*rank, residual.map(Sample::widen))),
            },
            // The rank of the approximation: the directions kept, not the translates of an
            // orbit whose block dropped eigenvalues.
            Self::Translated { kept, residual, .. } => EriReport {
                representation: "cholesky",
                augmentation_rank: None,
                cholesky: Some((kept.iter().sum(), residual.map(Sample::widen))),
            },
        }
    }
    pub fn pivots(&self) -> Option<&[usize]> {
        match self {
            Self::Cholesky { rank, pivots, .. } => Some(&pivots.as_slice()[..*rank]),
            Self::Translated { stored, pivots, .. } => Some(&pivots.as_slice()[..*stored]),
            Self::Augmented { base, .. } => base.pivots(),
            Self::Packed { .. } | Self::Signed { .. } => None,
        }
    }
    /// The fixed-pivot plan of a Cholesky base (through an augmentation): the packed pivot pairs
    /// in pivot order and the triangle `T` with `W[S,S] = T T^T` (empty for [`Self::Translated`],
    /// whose factors use the orbit eigenprojectors instead of `T`). Refused by name for a packed
    /// table.
    pub fn fixed_pivot_plan(&self) -> Result<PivotPlan<R>> {
        match self {
            Self::Augmented { base, .. } => base.fixed_pivot_plan(),
            Self::Cholesky {
                m,
                rank,
                factors,
                pivots,
                ..
            } => {
                let pivots = pivots.as_slice()[..*rank].to_vec();
                let triangle = with_rows!(factors.rows(), |rows| {
                    DMatrix::from_fn(*rank, *rank, |s, l| {
                        if l <= s {
                            R::constant(rows[pivots[s] * rank + l].widen())
                        } else {
                            R::ZERO
                        }
                    })
                });
                Ok(PivotPlan {
                    m: *m,
                    pivots,
                    triangle,
                })
            }
            Self::Translated {
                m,
                stored,
                translations,
                columns,
                pivots,
                ..
            } => {
                let stored_pivots = &pivots.as_slice()[..*stored];
                let mut all_pivots = Vec::with_capacity(columns.len());
                for &(o, t) in columns {
                    let (pa, pb) = unpack_pair(stored_pivots[o]);
                    let map = &translations.orbital[t];
                    all_pivots.push(pair(map[pa], map[pb]));
                }
                Ok(PivotPlan {
                    m: *m,
                    pivots: all_pivots,
                    triangle: DMatrix::zeros(0, 0),
                })
            }
            Self::Packed { .. } => Err(mandacaru_math::Error::Unsupported(
                "a packed Coulomb table has no pivots to differentiate".into(),
            )),
            Self::Signed { .. } => Err(mandacaru_math::Error::Unsupported(
                "a signed Coulomb factorization has no pivot plan to differentiate".into(),
            )),
        }
    }
    /// The eigenvalues kept per orbit of a factorization stored per translation orbit.
    pub fn kept(&self) -> Option<&[usize]> {
        match self {
            Self::Translated { kept, .. } => Some(kept),
            Self::Augmented { base, .. } => base.kept(),
            Self::Cholesky { .. } | Self::Packed { .. } | Self::Signed { .. } => None,
        }
    }
    pub fn m(&self) -> usize {
        match self {
            Self::Packed { m, .. }
            | Self::Cholesky { m, .. }
            | Self::Translated { m, .. }
            | Self::Augmented { m, .. }
            | Self::Signed { m, .. } => *m,
        }
    }
    /// How many Cholesky factors a factored base has (`None` for a packed table or an
    /// augmentation, whose base and correction are read apart).
    pub fn factor_count(&self) -> Option<usize> {
        match self {
            Self::Cholesky { rank, .. } => Some(*rank),
            Self::Translated { columns, .. } => Some(columns.len()),
            Self::Packed { .. } | Self::Augmented { .. } | Self::Signed { .. } => None,
        }
    }
    /// Cholesky factor `column` of a factored base as the symmetric `m x m` matrix `L_pq`
    /// (`(pq|rs) = sum_P L^P_pq L^P_rs`); empty for any other representation.
    pub fn factor(&self, column: usize) -> DMatrix<R> {
        match self {
            Self::Cholesky {
                m, rank, factors, ..
            } => with_rows!(factors.rows(), |rows| {
                DMatrix::from_fn(*m, *m, |p, q| {
                    R::constant(rows[pair(p, q) * rank + column].widen())
                })
            }),
            Self::Translated {
                m,
                stored,
                factors,
                translations,
                columns,
                ..
            } => {
                let (o, t) = columns[column];
                let back = &translations.inverse[t];
                DMatrix::from_fn(*m, *m, |p, q| {
                    factors.as_slice()[pair(back[p], back[q]) * stored + o]
                })
            }
            Self::Packed { .. } | Self::Augmented { .. } | Self::Signed { .. } => {
                DMatrix::zeros(0, 0)
            }
        }
    }
    pub fn value(&self, p: usize, q: usize, r: usize, s: usize) -> R {
        let a = pair(p, r);
        let b = pair(q, s);
        match self {
            Self::Augmented {
                base, correction, ..
            } => base.value(p, q, r, s) + R::constant(correction.value(p, r, q, s)),
            Self::Signed {
                positive, negative, ..
            } => negative
                .iter()
                .fold(positive.value(p, q, r, s), |v, l| v - l[(p, r)] * l[(q, s)]),
            Self::Packed { values, .. } => values.as_slice()[pair(a, b)],
            Self::Cholesky { rank, factors, .. } => with_rows!(factors.rows(), |rows| {
                (0..*rank)
                    .map(|k| {
                        R::constant(rows[a * rank + k].widen())
                            * R::constant(rows[b * rank + k].widen())
                    })
                    .sum()
            }),
            Self::Translated {
                stored,
                factors,
                translations,
                columns,
                ..
            } => columns
                .iter()
                .map(|&(o, t)| {
                    let back = &translations.inverse[t];
                    factors.as_slice()[pair(back[p], back[r]) * stored + o]
                        * factors.as_slice()[pair(back[q], back[s]) * stored + o]
                })
                .sum(),
        }
    }
    pub fn dense(&self, ctx: &Context) -> Result<Buffer<R>> {
        let m = self.m();
        let mut out = ctx.allocate(product(&[m, m, m, m])?)?;
        for p in 0..m {
            for q in 0..m {
                for r in 0..m {
                    for s in 0..m {
                        out.as_mut_slice()[((p * m + q) * m + r) * m + s] = self.value(p, q, r, s);
                    }
                }
            }
        }
        Ok(out)
    }
    pub fn cholesky(self, ctx: &Context, tolerance: f64) -> Result<Self> {
        self.cholesky_with_precision(ctx, tolerance, R::precision())
    }
    pub fn cholesky_with_precision(
        self,
        ctx: &Context,
        tolerance: f64,
        precision: Precision,
    ) -> Result<Self> {
        match precision {
            Precision::Float64 => self.cholesky_as::<f64>(ctx, tolerance),
            Precision::Float32 => self.cholesky_as::<f32>(ctx, tolerance),
        }
    }
    fn cholesky_as<T: Sample>(self, ctx: &Context, tolerance: f64) -> Result<Self> {
        if !tolerance.is_finite() || tolerance <= 0. {
            return Err(invalid("Cholesky tolerance must be finite and positive"));
        }
        let m = self.m();
        let n = packed_len(m)?;
        let mut residual = ctx.allocate::<R>(n)?;
        let mut columns = ctx.allocate::<T>(product(&[n, n])?)?;
        let indices: Vec<_> = (0..m).flat_map(|p| (0..=p).map(move |q| (p, q))).collect();
        for (a, &(p, q)) in indices.iter().enumerate() {
            residual.as_mut_slice()[a] = self.value(p, p, q, q);
        }
        let max_initial_diag = residual.as_slice().iter().copied().fold(R::ZERO, R::larger);
        let effective_tol = R::constant(tolerance).larger(R::CHOLESKY_FLOOR);
        let psd_slack = -R::PSD_SLACK_ABSOLUTE.larger(R::PSD_SLACK_RELATIVE * max_initial_diag);
        let mut rank = 0;
        let mut pivots = ctx.allocate::<usize>(n)?;
        while let Some(pivot) =
            (0..n).max_by(|&a, &b| residual.as_slice()[a].total_order(residual.as_slice()[b]))
        {
            let diagonal = residual.as_slice()[pivot];
            if diagonal <= effective_tol || rank == n {
                break;
            }
            let (p, r) = indices[pivot];
            pivots.as_mut_slice()[rank] = pivot;
            for (a, &(q, s)) in indices.iter().enumerate() {
                let previous: R = (0..rank)
                    .map(|k| {
                        R::from_stored(columns.as_slice()[a * n + k])
                            * R::from_stored(columns.as_slice()[pivot * n + k])
                    })
                    .sum();
                let rounded =
                    ((self.value(p, q, r, s) - previous) / diagonal.root()).to_stored::<T>();
                columns.as_mut_slice()[a * n + rank] = rounded;
                let value = R::from_stored(rounded);
                residual.as_mut_slice()[a] -= value * value;
            }
            rank += 1;
        }
        let error = residual.as_slice().iter().copied().fold(R::ZERO, R::larger);
        if residual.as_slice().iter().any(|d| *d < psd_slack) {
            return Err(invalid(
                "Coulomb pair matrix is not positive semidefinite at the requested accuracy",
            ));
        }
        let mut factors = ctx.allocate::<T>(product(&[n, rank])?)?;
        for a in 0..n {
            for k in 0..rank {
                factors.as_mut_slice()[a * rank + k] = columns.as_slice()[a * n + k];
            }
        }
        Ok(Self::Cholesky {
            m,
            rank,
            factors: T::into_samples(factors),
            residual: Some(error),
            pivots,
        })
    }
}
pub struct MolecularIntegrals<R: MolecularReal = f64> {
    pub context: Context,
    pub geometry: Geometry,
    /// The integration grid of a basis on a uniform grid. An all-electron basis integrates on
    /// its atom-centered points and holds a placeholder here, with no samples beside it.
    pub grid: SpatialGrid,
    /// The uniform grid sampled fields of an all-electron basis default to (`None` for a basis
    /// on a uniform grid, whose [`Self::grid`] is that default). No number reads it.
    pub output: Option<SpatialGrid>,
    pub basis: Basis,
    pub samples: Arc<RealSamples>,
    pub orthonormal_samples: Arc<RealSamples>,
    pub overlap: Buffer<R>,
    pub kinetic: Buffer<R>,
    pub potential: Buffer<R>,
    pub lowdin: DMatrix<R>,
    pub one: Buffer<R>,
    eri: Mutex<Option<Arc<Eri<R>>>>,
    cholesky_tolerance: f64,
    fixed_pivots: Option<Buffer<usize>>,
    /// The kept eigenvalue counts that go with `fixed_pivots` of a factorization stored per
    /// translation orbit.
    fixed_kept: Option<Vec<usize>>,
    pub nuclear: R,
    pub kinetic_method: String,
    pub overlap_min: R,
    pub resolution_ratios: Vec<R>,
    pub corrections: Option<Arc<MolecularCorrections>>,
    pub paw_setup: Option<Arc<crate::paw::Setup>>,
    /// The Born-von Karman supercell this Hamiltonian describes, when the grid is periodic
    /// (`molecular::periodic`); `None` for a molecule.
    pub supercell: Option<Arc<super::periodic::Supercell>>,
    /// The Madelung term `1/2 N_e v_M` of a periodic cell, already included in `nuclear`;
    /// zero for a molecule.
    pub madelung: f64,
    /// The PAW-LCAO supercell this Hamiltonian was built from (`molecular::periodic::paw`);
    /// `None` for every other kind.
    pub paw_supercell: Option<Arc<PawSupercellSource<R>>>,
    /// The atom-centered engine of an all-electron numerical-orbital basis (`NAO`): its
    /// overlap, kinetic, nuclear, Hartree, exchange-correlation and two-electron terms are
    /// formed there, not on the uniform grid. `None` for every other basis.
    pub atomic: Option<Arc<crate::atom_centered::Engine<R>>>,
    /// The correlated shells of a `hubbard_u` request on an all-electron basis: each is the
    /// Löwdin-orthonormalized valence radial function of the shell's channel on its atom
    /// (`with_atomic_hubbard`); `None` for no request.
    pub atomic_hubbard: Option<Arc<crate::hubbard::MolecularHubbard>>,
    /// A molecule's spin-orbit term in the orthonormal frame (`spinor_dft::spin_orbit_term`), formed
    /// on its first use: it depends on the geometry and the basis alone, which these integrals fix
    /// (a supercell's folded term is in `paw_supercell`).
    pub(crate) spin_orbit: std::sync::OnceLock<Option<nalgebra::DMatrix<num_complex::Complex<R>>>>,
    /// Optional uniform external electric field `(field_ha_bohr, origin_bohr)` applied to `one`
    /// and `nuclear` via [`crate::nlo::apply_electric_field`]; `None` at zero field.
    pub electric_field: Option<([f64; 3], [f64; 3])>,
    /// Optional implicit continuum solvent workspace (SCCS-GPE reaction field) for `NAO` molecules.
    pub solvent: Option<std::sync::Arc<crate::solvation::MolecularSolvation>>,
    /// The frozen reaction field of a solvated Hartree-Fock reference, already in `one` and
    /// `nuclear` (`solvated_hartree_fock`); `solvent` is then `None`.
    pub(crate) reaction: Option<std::sync::Arc<crate::solvation::ReactionField<R>>>,
    _matrices: Reservation,
}
mod atomic;
mod quadrature;
pub use quadrature::{orbital_samples, output_grid_of, OUTPUT_GRID_SPACING};
mod atomic_hubbard;
pub use atomic::ScaledZora;
mod atomic_gradient;
mod cholesky;
mod convert;
mod grid;
pub use cholesky::{cholesky_by_translation_orbits, cholesky_from_columns};
pub(crate) use grid::Factorization;
pub(super) use grid::{cholesky_from_grid, laplacian_of, PeriodicElectrostatics};
pub use grid::{pair_integrals, PawSupercellSource};
use grid::{stored_kinetic, ExactBlocks};

impl MolecularIntegrals {
    /// Rebuild on the same fixed integration grid with the same basis recipe
    /// and PAW species. Numerical setup objects stay owned in Rust.
    pub fn at_geometry(&self, geometry: Geometry) -> Result<Self> {
        if geometry.numbers() != self.geometry.numbers()
            || geometry.ghosts() != self.geometry.ghosts()
            || geometry.pbc() != self.geometry.pbc()
        {
            return Err(invalid(
                "geometry continuation needs the same atomic composition and boundary conditions",
            ));
        }
        self.context.run(|| {
            if let Some(source) = &self.paw_supercell {
                return super::periodic::paw::continued(self, source, geometry);
            }
            if let Some(setup) = &self.paw_setup {
                return setup.at_geometry(
                    &self.context,
                    geometry,
                    self.grid.clone(),
                    &self.kinetic_method,
                    self.cholesky_tolerance,
                );
            }
            if self.corrections.is_some() {
                return Err(invalid(
                    "custom molecular corrections have no geometry-dependent setup",
                ));
            }
            let mut orbitals = self.basis.orbitals.clone();
            for orbital in &mut orbitals {
                orbital.center = geometry.positions()[orbital.atom];
            }
            let mut basis = Basis::from_orbitals(&self.context, orbitals)?;
            basis.atomic_grid = self.basis.atomic_grid;
            basis.oriented_grid = self.basis.oriented_grid;
            basis.zora = self.basis.zora.clone();
            basis.fit = self.basis.fit.clone();
            if let Some(supercell) = &self.supercell {
                return super::periodic::build(
                    &self.context,
                    supercell.clone(),
                    geometry,
                    self.grid.clone(),
                    basis,
                    Some(self.cholesky_tolerance),
                );
            }
            let grid = self.output_grid();
            let samples = orbital_samples(&self.context, &basis, grid, Precision::Float64)?;
            Self::from_basis(
                &self.context,
                geometry,
                grid.clone(),
                basis,
                samples,
                &self.kinetic_method,
                Some(self.cholesky_tolerance),
                None,
            )
        })
    }
    /// Build Coulomb factors only when a solver or Hamiltonian asks for them.
    /// Failed allocations do not poison the cache and can be retried.
    pub fn eri(&self) -> Result<Arc<Eri>> {
        let mut cache = self.eri.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(value) = cache.as_ref() {
            return Ok(value.clone());
        }
        if let Some(engine) = &self.atomic {
            let base = if self.basis.fit.is_some() {
                Arc::new(crate::atom_centered::ri::fitted_eri(
                    &self.context,
                    engine,
                    &self.basis,
                    &self.lowdin,
                    0.,
                )?)
            } else {
                let _stage = self
                    .context
                    .stage("exact-exchange factors (pair-density Cholesky)");
                let values = engine.pair_matrix(&self.context, &self.lowdin)?;
                let packed = Eri::Packed {
                    m: self.m(),
                    values,
                };
                Arc::new(packed.cholesky(&self.context, self.cholesky_tolerance)?)
            };
            let factors = if let Some(correction) = self.corrections.as_ref() {
                Arc::new(Eri::Augmented {
                    m: self.m(),
                    base,
                    correction: correction.pairs.clone(),
                })
            } else {
                base
            };
            *cache = Some(factors.clone());
            return Ok(factors);
        }
        if let Some(source) = &self.paw_supercell {
            let fixed =
                match (&self.fixed_pivots, &self.fixed_kept) {
                    (Some(pivots), Some(kept)) => Some((pivots.as_slice(), kept.as_slice())),
                    (None, _) => None,
                    (Some(_), None) => return Err(invalid(
                        "fixed Coulomb pivots of a supercell need the kept counts of their orbits",
                    )),
                };
            let base = Arc::new(cholesky_by_translation_orbits(
                &self.context,
                source.columns.as_ref(),
                &source.translations,
                self.cholesky_tolerance,
                fixed,
            )?);
            let factors = Arc::new(Eri::Augmented {
                m: self.m(),
                base,
                correction: source.correction.clone(),
            });
            *cache = Some(factors.clone());
            return Ok(factors);
        }
        let fixed = self.fixed_pivots.as_ref().map(|p| p.as_slice());
        let samples = <f64 as mandacaru_math::storage::Sample>::view(&self.orthonormal_samples)
            .ok_or_else(|| invalid("the orthonormal samples are not stored in float64"))?;
        let base = Arc::new(grid::cholesky_from_grid_with_solver(
            &self.context,
            &self.grid,
            samples,
            self.m(),
            self.cholesky_tolerance,
            &mut self.grid_poisson::<f64>()?,
            fixed,
        )?);
        let factors = if let Some(correction) = self.corrections.as_ref() {
            Arc::new(Eri::Augmented {
                m: self.m(),
                base,
                correction: correction.pairs.clone(),
            })
        } else {
            base
        };
        *cache = Some(factors.clone());
        Ok(factors)
    }
}

/// The particle counts of a calculation: the electrons and the moment, whatever the scalar.
impl<R: MolecularReal> MolecularIntegrals<R> {
    /// Whether these are the integrals of a Born-von Karman supercell (PAW-LCAO or Gaussian).
    pub(crate) fn is_supercell(&self) -> bool {
        self.paw_supercell.is_some() || self.supercell.is_some()
    }
    /// [`Self::particles`] from the initial magnetic moment of each atom (their sum is the
    /// total moment).
    pub fn particles_from_moments(
        &self,
        charge: i32,
        moments: &[f64],
        electrons: Option<usize>,
    ) -> Result<[usize; 2]> {
        if moments.iter().any(|m| !m.is_finite()) {
            return Err(invalid("initial magnetic moments must be finite"));
        }
        self.particles(charge, moments.iter().sum(), electrons)
    }
    pub fn particles(
        &self,
        charge: i32,
        moment: f64,
        electrons: Option<usize>,
    ) -> Result<[usize; 2]> {
        if !moment.is_finite() {
            return Err(invalid("initial magnetic moment must be finite"));
        }
        let neutral = self.neutral_electrons() as i128;
        let total = electrons
            .map(|n| n as i128)
            .unwrap_or_else(|| neutral - charge as i128);
        if total < 0 || total > 2 * self.m() as i128 {
            return Err(invalid("electron count does not fit the spatial basis"));
        }
        let n = total as usize;
        let unpaired = if moment.abs() > 1e-8 {
            moment.abs().round_ties_even() as usize
        } else {
            n % 2
        };
        if unpaired > n || (n - unpaired) % 2 != 0 {
            return Err(invalid(
                "electron count and initial magnetic moment have inconsistent parity",
            ));
        }
        let particles = [(n + unpaired) / 2, (n - unpaired) / 2];
        if particles.iter().any(|p| *p > self.m()) {
            return Err(invalid("spin occupation does not fit the spatial basis"));
        }
        Ok(particles)
    }
    /// The electrons of the neutral system the Hamiltonian describes: the valence electrons of
    /// a PAW one (molecule or supercell), every electron of an all-electron one.
    pub fn neutral_electrons(&self) -> usize {
        if let Some(source) = &self.paw_supercell {
            return source.electrons;
        }
        self.corrections.as_ref().map_or_else(
            || self.geometry.charges().iter().map(|&z| z as usize).sum(),
            |c| c.electrons,
        )
    }
    /// Nuclear repulsion plus the Madelung term for `electrons` (identical to `self.nuclear` for
    /// a neutral cell or an isolated molecule; for a charged periodic supercell, replaces
    /// `0.5 * N_neutral * v_M` with `0.5 * electrons * v_M`). The shift is a geometry constant,
    /// formed in float64 and rounded once into `R`.
    pub fn nuclear_for(&self, electrons: usize) -> R {
        if self.supercell.is_none() {
            return self.nuclear;
        }
        let neutral = self.neutral_electrons();
        if electrons == neutral || neutral == 0 {
            return self.nuclear;
        }
        let v_m = 2. * self.madelung / neutral as f64;
        self.nuclear + R::constant(0.5 * (electrons as f64 - neutral as f64) * v_m)
    }
    /// `v_M` (Hartree): the exchange's dropped `G = 0` term of a periodic Hamiltonian (an
    /// all-electron or PAW-LCAO supercell), the Madelung constant of its own lattice; zero for a molecule. The
    /// supercell's occupied levels lie `-v_M` above the isolated system's (the virtual ones do
    /// not move), so MP-type denominators add `v_M` to the occupied levels
    /// ([`super::correlation::natural_orbitals`]); the stored levels, the Fock and every orbital
    /// Hessian (A + B, CPHF, z-vector) keep it, where it cancels against the `+v_M` of `(ab|ij)`.
    /// Summed in the scalar `R` of the model; the float64 returned holds that value exactly.
    pub fn exchange_madelung(&self) -> Result<f64> {
        Ok(self.exchange_madelung_in()?.report())
    }

    /// [`Self::exchange_madelung`] in the scalar `R` of the model.
    pub fn exchange_madelung_in(&self) -> Result<R> {
        use super::periodic::paw::HamiltonianKind;
        match self.kind() {
            HamiltonianKind::AllElectronSupercell | HamiltonianKind::PawSupercell => {
                super::periodic::madelung_constant_in::<R>(&self.context, self.geometry.cell())
            }
            HamiltonianKind::PawMolecule | HamiltonianKind::AllElectronMolecule => Ok(R::ZERO),
        }
    }
}

impl MolecularIntegrals {
    /// The float64 integrals of an isolated molecule. A float32 calculation is the same request
    /// in the scalar `f32`: [`MolecularIntegrals::new_in`].
    pub fn new(
        ctx: &Context,
        geometry: Geometry,
        grid: SpatialGrid,
        basis_spec: &str,
        kinetic: &str,
        cholesky: Option<f64>,
    ) -> Result<Self> {
        let basis = Basis::build(ctx, &geometry, basis_spec)?;
        let samples = orbital_samples(ctx, &basis, &grid, Precision::Float64)?;
        Self::from_basis(ctx, geometry, grid, basis, samples, kinetic, cholesky, None)
    }
    /// Float64 integrals from a basis and its raw orbital samples on `grid`; float32 samples
    /// belong to [`MolecularIntegrals::<f32>::build`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_basis(
        ctx: &Context,
        geometry: Geometry,
        grid: SpatialGrid,
        basis: Basis,
        samples: RealSamples,
        kinetic: &str,
        cholesky: Option<f64>,
        corrections: Option<MolecularCorrections>,
    ) -> Result<Self> {
        if grid.periodic {
            return Err(invalid("molecular integrals require an isolated grid; a periodic cell is built by molecular::periodic (the Born-von Karman supercell)"));
        }
        Self::assemble(
            ctx,
            (geometry, grid, basis),
            samples,
            (kinetic, cholesky),
            corrections,
            None,
        )
    }
    /// The shared assembly: isolated electrostatics when `periodic` is `None`, the
    /// lattice sums of `molecular::periodic` otherwise (then `samples` are image-summed).
    pub(super) fn assemble(
        ctx: &Context,
        (geometry, grid, basis): (Geometry, SpatialGrid, Basis),
        samples: RealSamples,
        (kinetic, cholesky): (&str, Option<f64>),
        mut corrections: Option<MolecularCorrections>,
        periodic: Option<PeriodicElectrostatics>,
    ) -> Result<Self> {
        if grid.periodic != periodic.is_some() {
            return Err(invalid("a periodic grid needs lattice-summed electrostatics, and only a periodic grid has them"));
        }
        if periodic.is_some() && (corrections.is_some() || kinetic != "spectral") {
            return Err(invalid("the periodic supercell Hamiltonian takes an all-electron basis and the spectral kinetic operator"));
        }
        if kinetic != "spectral" && kinetic != "fd" {
            return Err(invalid("kinetic must be spectral or fd"));
        }
        if basis.atomic_grid.is_some() {
            if corrections.is_some() || periodic.is_some() {
                return Err(invalid("NAO is an isolated all-electron basis"));
            }
            return Self::build_atomic(ctx, (geometry, grid, basis), (kinetic, cholesky));
        }
        if geometry.has_ghosts() {
            return Err(invalid("ghost atoms are built for the NAO basis only"));
        }
        let m = basis.orbitals.len();
        let g = grid.index.points();
        if let Some(c) = &corrections {
            if c.external.as_slice().len() != g
                || c.overlap.shape() != (m, m)
                || c.potential.shape() != (m, m)
                || c.charges.len() != geometry.numbers().len()
            {
                return Err(invalid(
                    "molecular correction dimensions disagree with the basis/grid",
                ));
            }
            mandacaru_math::finite(c.external.as_slice(), "external potential")?;
            mandacaru_math::finite(c.overlap.as_slice(), "overlap correction")?;
            mandacaru_math::finite(c.potential.as_slice(), "potential correction")?;
            mandacaru_math::finite(&c.charges, "ionic charges")?;
            c.pairs.check(m)?;
        }
        let matrices = ctx.reserve(product(&[m, m, 8, 12])?)?;
        if samples.len() != product(&[m, g])? {
            return Err(invalid("orbital samples must match the basis and grid"));
        }
        if samples.precision() != Precision::Float64 {
            return Err(invalid(
                "float32 orbital samples are the integrals of the scalar f32: MolecularIntegrals::<f32>::build",
            ));
        }
        let mut overlap = ctx.allocate::<f64>(product(&[m, m])?)?;
        let mut t = ctx.allocate::<f64>(product(&[m, m])?)?;
        let mut v = ctx.allocate::<f64>(product(&[m, m])?)?;
        if periodic
            .as_ref()
            .is_some_and(|p| p.external.as_slice().len() != g)
        {
            return Err(invalid(
                "the periodic external potential does not match the grid",
            ));
        }
        let mut external = ctx.allocate::<f64>(g)?;
        let softening = 0.5 * grid.spacings().into_iter().fold(f64::INFINITY, f64::min);
        let stage = ctx.stage("one-body external potential");
        for k in 0..g {
            if let Some(c) = &corrections {
                external.as_mut_slice()[k] = c.external.as_slice()[k];
                continue;
            }
            if let Some(p) = &periodic {
                external.as_mut_slice()[k] = p.external.as_slice()[k];
                continue;
            }
            let point = grid.point(k);
            external.as_mut_slice()[k] = geometry
                .numbers()
                .iter()
                .zip(geometry.positions())
                .map(|(&z, r)| {
                    let distance = (0..3)
                        .map(|j| (point[j] - r[j]).powi(2))
                        .sum::<f64>()
                        .sqrt()
                        .max(softening);
                    -(z as f64) / distance
                })
                .sum();
        }
        // Matrix elements are contracted from the EXACT float64 orbital values,
        // not from rounded stored rows: the nuclear potential weights a few
        // points so heavily that rounding noise in stored values would move the
        // spectrum by 1e-6 Ha. A float64 stack IS the exact value; a float32
        // stack re-evaluates the orbitals, so the stack is only ever read to
        // build the orthonormal rows. Overlap and potential run over point
        // blocks (all orbitals of a block at once), the kinetic matrix over
        // rows (the Laplacian is a whole-row operation).
        drop(stage);
        let stage = ctx.stage("one-body overlap and potential");
        let mut exact = ExactBlocks::new(ctx, &basis, &grid, &samples)?;
        let stride = exact.stride;
        for start in (0..g).step_by(stride) {
            let (count, phi) = exact.load(start)?;
            let ext = &external.as_slice()[start..start + count];
            for a in 0..m {
                let left = &phi[a * stride..a * stride + count];
                for b in a..m {
                    let right = &phi[b * stride..b * stride + count];
                    let mut s = overlap.as_slice()[a * m + b];
                    let mut potential = v.as_slice()[a * m + b];
                    for i in 0..count {
                        s += left[i] * right[i];
                        potential += left[i] * right[i] * ext[i];
                    }
                    overlap.as_mut_slice()[a * m + b] = s;
                    v.as_mut_slice()[a * m + b] = potential;
                }
            }
        }
        drop(stage);
        let stage = ctx.stage("one-body kinetic");
        // A float64 stack is exact: one Laplacian row per lane at a time.
        let stored = f64::view(&samples)
            .ok_or_else(|| invalid("a float64 stack holds its samples as float64"))?;
        stored_kinetic(ctx, &grid, kinetic, stored, m, t.as_mut_slice())?;
        drop(stage);
        for a in 0..m {
            for b in a..m {
                let s = overlap.as_slice()[a * m + b] * grid.index.dv();
                let potential = v.as_slice()[a * m + b] * grid.index.dv();
                overlap.as_mut_slice()[a * m + b] = s;
                overlap.as_mut_slice()[b * m + a] = s;
                v.as_mut_slice()[a * m + b] = potential;
                v.as_mut_slice()[b * m + a] = potential;
            }
        }
        if let Some(c) = &corrections {
            for a in 0..m {
                for b in 0..m {
                    overlap.as_mut_slice()[a * m + b] += c.overlap[(a, b)];
                    v.as_mut_slice()[a * m + b] += c.potential[(a, b)];
                }
            }
        }
        let (values, vectors) = real_eigen(DMatrix::from_row_slice(m, m, overlap.as_slice()))?;
        let overlap_min = values[0];
        if overlap_min <= 1e-10 {
            return Err(invalid(format!(
                "basis is linearly dependent on this grid (overlap eigenvalue {overlap_min:e})"
            )));
        }
        let lowdin = &vectors
            * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                m,
                values.iter().map(|s| 1. / s.sqrt()),
            ))
            * vectors.transpose();
        if let Some(c) = corrections.as_mut() {
            let pairs = Arc::get_mut(&mut c.pairs)
                .ok_or_else(|| invalid("setup Coulomb corrections require unique ownership"))?;
            // The Kohn-Sham store holds the very matrices of the Hartree-Fock store: each is
            // mapped once and stays shared, and each atom's frame is mapped once for all its leaves.
            if let Some(dft) = c.dft.as_mut() {
                dft.one = lowdin.transpose() * &dft.one * &lowdin;
                PairCorrection::congruence(&mut [pairs, &mut dft.pairs], &lowdin);
            } else {
                PairCorrection::congruence(&mut [pairs], &lowdin);
            }
            if let Some(spheres) = c.spheres.as_mut() {
                spheres.set_frame_in(&lowdin);
            }
            if let Some(hubbard) = c.hubbard.as_mut() {
                for shell in &mut hubbard.shells {
                    let q_raw = lowdin.transpose() * &shell.q_ao;
                    match hubbard.projector {
                        mandacaru_models::hubbard::Projector::Raw => {
                            shell.q = q_raw;
                            shell.metric = None;
                        }
                        mandacaru_models::hubbard::Projector::Orthonormal => {
                            let gram = q_raw.transpose() * &q_raw;
                            let metric =
                                mandacaru_paw::shell::RealOrthonormalMetric::from_gram(&gram)?;
                            shell.q = &q_raw * &metric.inv_sqrt;
                            shell.metric = Some(metric);
                        }
                    }
                }
            }
        }
        let h = DMatrix::from_fn(m, m, |a, b| {
            0.5 * (t.as_slice()[a * m + b]
                + v.as_slice()[a * m + b]
                + t.as_slice()[b * m + a]
                + v.as_slice()[b * m + a])
        });
        let h = lowdin.transpose() * h * &lowdin;
        let mut one = ctx.allocate(m * m)?;
        for a in 0..m {
            for b in 0..m {
                one.as_mut_slice()[a * m + b] = h[(a, b)];
            }
        }
        // Orthonormal rows by point blocks: widen a raw block to float64,
        // multiply by the Lowdin matrix there and round the block once into
        // the second stack. Only O(m B) float64 scratch exists.
        let mut orthonormal_samples =
            RealSamples::zeros(ctx, Precision::Float64, product(&[m, g])?)?;
        {
            let _stage = ctx.stage("one-body orthonormal samples");
            let stride = exact.stride;
            let mut block = ctx.allocate::<f64>(product(&[m, stride])?)?;
            let _packing = if m >= 16 {
                Some(ctx.reserve(product(&[m, 256, 16])?)?)
            } else {
                None
            };
            for start in (0..g).step_by(stride) {
                let (count, raw) = exact.load(start)?;
                if m >= 16 {
                    let input = nalgebra::DMatrixView::from_slice(raw, stride, m);
                    let mut output =
                        nalgebra::DMatrixViewMut::from_slice(block.as_mut_slice(), stride, m);
                    output.gemm(1., &input, &lowdin, 0.);
                } else {
                    block.as_mut_slice().fill(0.);
                    for p in 0..m {
                        for a in 0..m {
                            for k in 0..count {
                                block.as_mut_slice()[p * stride + k] +=
                                    lowdin[(a, p)] * raw[a * stride + k];
                            }
                        }
                    }
                }
                for p in 0..m {
                    orthonormal_samples.fill_range(
                        p * g + start,
                        &block.as_slice()[p * stride..p * stride + count],
                    )?;
                }
            }
        }
        drop(exact);
        let cholesky_tolerance = cholesky.unwrap_or(DEFAULT_CHOLESKY_TOLERANCE_HA);
        if !cholesky_tolerance.is_finite() || cholesky_tolerance <= 0. {
            return Err(invalid("Cholesky tolerance must be finite and positive"));
        }
        let mut nuclear = 0.;
        let isolated = periodic.is_none();
        for a in 0..geometry.numbers().len() {
            for b in 0..a {
                if !isolated {
                    break;
                }
                let distance = (0..3)
                    .map(|j| (geometry.positions()[a][j] - geometry.positions()[b][j]).powi(2))
                    .sum::<f64>()
                    .sqrt();
                if distance < 1e-12 {
                    return Err(invalid("nuclei must not coincide"));
                }
                let charges = |i| {
                    corrections
                        .as_ref()
                        .map_or(geometry.numbers()[i] as f64, |c| c.charges[i])
                };
                nuclear += charges(a) * charges(b) / distance;
            }
        }
        let (madelung, supercell) = match periodic {
            Some(p) => {
                nuclear = p.ions + p.madelung;
                (p.madelung, Some(p.supercell))
            }
            None => (0., None),
        };
        let resolution_ratios = basis
            .orbitals
            .iter()
            .enumerate()
            .map(|(a, o)| {
                t.as_slice()[a * m + a] / overlap.as_slice()[a * m + a] / o.exact_kinetic()
            })
            .collect();
        Ok(Self {
            context: ctx.clone(),
            geometry,
            grid,
            basis,
            samples: Arc::new(samples),
            orthonormal_samples: Arc::new(orthonormal_samples),
            overlap,
            kinetic: t,
            potential: v,
            lowdin,
            one,
            eri: Mutex::new(None),
            cholesky_tolerance,
            fixed_pivots: None,
            fixed_kept: None,
            nuclear,
            kinetic_method: kinetic.into(),
            overlap_min,
            resolution_ratios,
            corrections: corrections.map(Arc::new),
            paw_setup: None,
            output: None,
            supercell,
            madelung,
            paw_supercell: None,
            atomic: None,
            atomic_hubbard: None,
            spin_orbit: Default::default(),
            electric_field: None,
            solvent: None,
            reaction: None,
            _matrices: matrices,
        })
    }
}

impl MolecularIntegrals<f32> {
    /// These integrals at the molecule of `geometry`, on the same grid, with the same basis
    /// recipe or PAW setup, all in float32 (the continuation of [`MolecularReal::continue_at`]).
    pub fn at_geometry(&self, geometry: Geometry) -> Result<Self> {
        if geometry.numbers() != self.geometry.numbers()
            || geometry.ghosts() != self.geometry.ghosts()
            || geometry.pbc() != self.geometry.pbc()
        {
            return Err(invalid(
                "geometry continuation needs the same atomic composition and boundary conditions",
            ));
        }
        self.context.run(|| {
            if let Some(source) = &self.paw_supercell {
                return super::periodic::paw::continued(self, source, geometry);
            }
            if let Some(setup) = &self.paw_setup {
                return setup.at_geometry_float32(
                    &self.context,
                    geometry,
                    self.grid.clone(),
                    &self.kinetic_method,
                    self.cholesky_tolerance,
                );
            }
            if self.corrections.is_some() {
                return Err(invalid(
                    "custom molecular corrections have no geometry-dependent setup",
                ));
            }
            let mut orbitals = self.basis.orbitals.clone();
            for orbital in &mut orbitals {
                orbital.center = geometry.positions()[orbital.atom];
            }
            let mut basis = Basis::from_orbitals(&self.context, orbitals)?;
            basis.atomic_grid = self.basis.atomic_grid;
            basis.oriented_grid = self.basis.oriented_grid;
            basis.zora = self.basis.zora.clone();
            basis.fit = self.basis.fit.clone();
            if let Some(supercell) = &self.supercell {
                return super::periodic::build_in::<f32>(
                    &self.context,
                    supercell.clone(),
                    geometry,
                    self.grid.clone(),
                    basis,
                    Some(self.cholesky_tolerance),
                );
            }
            let grid = self.output_grid();
            let samples = orbital_samples(&self.context, &basis, grid, Precision::Float32)?;
            Self::build(
                &self.context,
                (geometry, grid.clone(), basis),
                samples,
                (&self.kinetic_method, Some(self.cholesky_tolerance)),
            )
        })
    }
}

/// `term` added to `sum` with the rounding of the addition kept in `error` (Neumaier): the
/// compensated total is `sum + error`.
///
/// The scalar whose runs are single terms (`SUM_CHUNK == 1`, float64) adds plainly: its sums
/// are the ones it always formed, bit for bit.
fn add_compensated<R: MolecularReal>(sum: &mut R, error: &mut R, term: R) {
    if R::SUM_CHUNK == 1 {
        *sum += term;
        return;
    }
    let total = *sum + term;
    *error += if *sum * *sum >= term * term {
        (*sum - total) + term
    } else {
        (term - total) + *sum
    };
    *sum = total;
}

/// The points an overlap or potential element adds up in one pass over a block of the grid.
const POINT_BLOCK: usize = SampleBlocks::BLOCK;

impl<R: MolecularReal> MolecularIntegrals<R> {
    /// The Cholesky tolerance this Hamiltonian factors its integrals with.
    pub fn cholesky_tolerance(&self) -> f64 {
        self.cholesky_tolerance
    }
    /// Precision of the stored orbital stacks.
    pub fn precision(&self) -> Precision {
        self.samples.precision()
    }
    pub fn m(&self) -> usize {
        self.basis.orbitals.len()
    }
    /// Where this Hamiltonian comes from: the one seam the routes that differ by kind dispatch on.
    pub fn kind(&self) -> super::periodic::paw::HamiltonianKind {
        use super::periodic::paw::HamiltonianKind;
        match (&self.paw_supercell, &self.supercell, &self.paw_setup) {
            (Some(_), _, _) => HamiltonianKind::PawSupercell,
            (None, Some(_), _) => HamiltonianKind::AllElectronSupercell,
            (None, None, Some(_)) => HamiltonianKind::PawMolecule,
            (None, None, None) => HamiltonianKind::AllElectronMolecule,
        }
    }
    /// Attach an implicit continuum solvent model (`NAO` molecules only).
    pub fn with_solvent(
        mut self,
        model: mandacaru_periodic::solvation::SolventModel,
    ) -> Result<Self> {
        if self.atomic.is_none() || self.corrections.is_some() {
            let msg = if self.corrections.is_some() && self.atomic.is_some() {
                "molecular implicit solvation is not implemented for PAW-NAO yet; use basis='NAO'"
            } else {
                "molecular implicit solvation is implemented for the NAO basis (use basis='NAO', or a periodic box with PAW-LCAO)"
            };
            return Err(mandacaru_math::Error::Unsupported(msg.into()));
        }
        let centers = self.geometry.positions();
        let solv =
            crate::solvation::MolecularSolvation::new(&self.context, &self.basis, centers, model)?;
        self.solvent = Some(std::sync::Arc::new(solv));
        Ok(self)
    }

    /// Whether the Hamiltonian carries a spin-orbit term: a PAW-LCAO molecule or supercell of a
    /// spin-orbit dataset. The all-electron basis forms its term when a spinor solve asks for it
    /// and keeps it: that cache says nothing about the Hamiltonian, so the collinear routes of the
    /// same integrals run before and after a spinor solve alike.
    pub fn has_spin_orbit(&self) -> bool {
        self.paw_setup.as_ref().is_some_and(|s| s.has_spin_orbit())
            || self
                .paw_supercell
                .as_ref()
                .is_some_and(|s| s.spin_orbit.is_some())
            || (self.atomic.is_none() && self.spin_orbit.get().is_some_and(Option::is_some))
    }
    /// Refuse a Hartree-Fock Hamiltonian when a PAW species' frozen core has no exchange
    /// operator with the valence (the guard sits at the Hartree-Fock
    /// entry points, not on the Coulomb integrals, which Kohn-Sham runs on every element use
    /// without that term). The entry points are every route that builds the second-quantized
    /// Hamiltonian over the frozen core, whatever the reference's method: an HF mean field and
    /// its continuation, TDHF and CIS, real-time TDHF, the model and active-space Hamiltonians
    /// (and the MP2 natural orbitals and correlating partners an active space selects with),
    /// local MP2 and the analytic variational force.
    pub fn require_hartree_fock_core(&self) -> Result<()> {
        if let Some(reason) = self
            .corrections
            .as_ref()
            .and_then(|c| c.core_refusal.as_ref())
        {
            return Err(invalid(format!(
                "native PAW frozen-core exchange is not available: {reason}. Hartree-Fock of this \
                 molecule, its excitations and every Hamiltonian over its frozen core (the model \
                 or an active space, MP2, a quantum method) are refused; Kohn-Sham DFT runs on \
                 every element"
            )));
        }
        Ok(())
    }
    pub(crate) fn require_no_supercell_hubbard(&self) -> Result<()> {
        if self
            .paw_supercell
            .as_ref()
            .is_some_and(|s| s.setup.hubbard.is_some())
        {
            return Err(mandacaru_math::Error::Unsupported(
                "DFT+U is a Kohn-Sham correction: Hartree-Fock on a PAW-LCAO supercell with \
                 hubbard_u is not defined"
                    .into(),
            ));
        }
        Ok(())
    }
    /// The Poisson solver of this grid, in the scalar `T`, that the Coulomb columns are solved
    /// with.
    fn grid_poisson<T: MolecularReal>(&self) -> Result<Poisson<T>> {
        if self.grid.periodic {
            Poisson::periodic(&self.context, &self.grid)
        } else {
            Poisson::isolated(&self.context, &self.grid)
        }
    }
    /// This rank's rows of the pivoted Cholesky factors of the Coulomb integrals
    /// ([`grid::factorize`]) for a group of `ranks`. The cases the split does not run are refused
    /// by name, alike on every rank, before any message.
    pub(crate) fn factorize_on(
        &self,
        ranks: mandacaru_communications::Ranks<'_>,
    ) -> Result<Factorization<'_, R>> {
        let unsupported = |what: &str| {
            Err(mandacaru_math::Error::Unsupported(format!(
                "{what} is not run on a group of ranks: only the grid Cholesky factors of a \
                 molecule split their pivoted columns"
            )))
        };
        if self.paw_supercell.is_some() || self.supercell.is_some() {
            return unsupported("a periodic supercell");
        }
        if self.fixed_pivots.is_some() {
            return unsupported("a fixed pivot plan (a geometry continuation or a force)");
        }
        if self.atomic.is_some() {
            return unsupported("an all-electron basis, whose ranks each hold its factors");
        }
        let samples = R::view(&self.orthonormal_samples).ok_or_else(|| {
            invalid("the orthonormal samples are not stored in the calculation's scalar")
        })?;
        // The Poisson solver of every rank, which the ranks agree on before the first message.
        let mut solver = ranks.together(self.grid_poisson::<R>())?;
        grid::factorize(
            &self.context,
            &self.grid,
            samples,
            self.m(),
            self.cholesky_tolerance,
            &mut solver,
            None,
            ranks,
        )
    }
    /// Keep the same low-rank Coulomb approximation while differentiating a
    /// geometry: the pivots (and the kept counts of a factorization per translation orbit) of
    /// these factors carry over to the continuation, so a geometry derivative differentiates one
    /// fixed approximation. Fresh calculations continue to select their own pivots.
    pub fn at_geometry_with_fixed_pivots(&self, geometry: Geometry) -> Result<Self> {
        let source = R::whole_eri(self)?;
        let plan = source
            .pivots()
            .ok_or_else(|| invalid("geometry response needs a Coulomb factorization"))?;
        let mut rebuilt = R::continue_at(self, geometry)?;
        let mut pivots = self.context.allocate::<usize>(plan.len())?;
        pivots.as_mut_slice().copy_from_slice(plan);
        rebuilt.fixed_pivots = Some(pivots);
        rebuilt.fixed_kept = source.kept().map(<[usize]>::to_vec);
        Ok(rebuilt)
    }
    /// Whether the Coulomb factors exist already.
    pub fn has_eri(&self) -> bool {
        self.eri.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }
    /// The pivoted Cholesky factors of the Coulomb integrals of the grid, in the scalar `R`,
    /// built when they are first asked for. Failed allocations do not poison the cache.
    pub fn grid_eri(&self) -> Result<Arc<Eri<R>>> {
        let mut cache = self.eri.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(value) = cache.as_ref() {
            return Ok(value.clone());
        }
        if let Some(engine) = &self.atomic {
            let base = if self.basis.fit.is_some() {
                Arc::new(crate::atom_centered::ri::fitted_eri(
                    &self.context,
                    engine,
                    &self.basis,
                    &self.lowdin,
                    0.,
                )?)
            } else {
                let _stage = self
                    .context
                    .stage("exact-exchange factors (pair-density Cholesky)");
                let values = engine.pair_matrix(&self.context, &self.lowdin)?;
                let packed = Eri::Packed {
                    m: self.m(),
                    values,
                };
                Arc::new(packed.cholesky(&self.context, self.cholesky_tolerance)?)
            };
            let factors = if let Some(correction) = self.corrections.as_ref() {
                Arc::new(Eri::Augmented {
                    m: self.m(),
                    base,
                    correction: correction.pairs.clone(),
                })
            } else {
                base
            };
            *cache = Some(factors.clone());
            return Ok(factors);
        }
        if let Some(source) = &self.paw_supercell {
            let fixed =
                match (&self.fixed_pivots, &self.fixed_kept) {
                    (Some(pivots), Some(kept)) => Some((pivots.as_slice(), kept.as_slice())),
                    (None, _) => None,
                    (Some(_), None) => return Err(invalid(
                        "fixed Coulomb pivots of a supercell need the kept counts of their orbits",
                    )),
                };
            // The pair columns of the supercell and their factors are the scalar of the
            // calculation's.
            let base = cholesky_by_translation_orbits(
                &self.context,
                source.columns.as_ref(),
                &source.translations,
                self.cholesky_tolerance,
                fixed,
            )?;
            let factors = Arc::new(Eri::Augmented {
                m: self.m(),
                base: Arc::new(base),
                correction: source.correction.clone(),
            });
            *cache = Some(factors.clone());
            return Ok(factors);
        }
        let samples = R::view(&self.orthonormal_samples).ok_or_else(|| {
            invalid("the orthonormal samples are not stored in the calculation's scalar")
        })?;
        let base = Arc::new(grid::cholesky_from_grid_with_solver(
            &self.context,
            &self.grid,
            samples,
            self.m(),
            self.cholesky_tolerance,
            &mut self.grid_poisson::<R>()?,
            self.fixed_pivots.as_ref().map(|p| p.as_slice()),
        )?);
        let factors = match self.corrections.as_ref() {
            Some(correction) => Arc::new(Eri::Augmented {
                m: self.m(),
                base,
                correction: correction.pairs.clone(),
            }),
            None => base,
        };
        *cache = Some(factors.clone());
        Ok(factors)
    }

    /// The smooth (un-augmented) Coulomb factors of [`Self::grid_eri`], without any PAW pair
    /// corrections: used by hybrid DFT routes that add PAW screened/bare exchange pairs separately.
    pub(crate) fn smooth_eri(&self) -> Result<Arc<Eri<R>>> {
        let eri = self.grid_eri()?;
        match eri.as_ref() {
            Eri::Augmented { base, .. } => Ok(base.clone()),
            _ => Ok(eri),
        }
    }
    /// The integrals of an isolated all-electron molecule in the scalar `R` from its basis
    /// recipe: the orbitals are sampled directly in `R` ([`Self::build`]).
    pub fn new_in(
        ctx: &Context,
        geometry: Geometry,
        grid: SpatialGrid,
        basis_spec: &str,
        kinetic: &str,
        cholesky: Option<f64>,
    ) -> Result<Self> {
        let basis = Basis::build(ctx, &geometry, basis_spec)?;
        let samples = orbital_samples(ctx, &basis, &grid, <R as mandacaru_math::Real>::PRECISION)?;
        Self::build(ctx, (geometry, grid, basis), samples, (kinetic, cholesky))
    }
    /// The integrals of an isolated all-electron molecule in the scalar `R`, from the orbital
    /// samples `samples` of its basis on the grid, stored as `R`. The one-body matrices, the
    /// Lowdin frame, the orthonormal rows and every sum between them are `R`: the samples are
    /// read where they are stored, a block of points at a time, and each element joins the sum
    /// over the grid in runs of [`GridReal::SUM_CHUNK`] points.
    pub fn build(
        ctx: &Context,
        parts: (Geometry, SpatialGrid, Basis),
        samples: RealSamples,
        options: (&str, Option<f64>),
    ) -> Result<Self> {
        Self::build_with(ctx, parts, samples, options, None)
    }
    /// [`Self::build`] of a PAW-LCAO molecule: with the one-center `corrections` of its setup
    /// (the overlap and potential matrices, the external potential, the ionic charges and the
    /// pair terms, which stay float64 data and go to the orthonormal frame by the Lowdin matrix
    /// of the calculation).
    pub fn build_with(
        ctx: &Context,
        parts: (Geometry, SpatialGrid, Basis),
        samples: RealSamples,
        options: (&str, Option<f64>),
        corrections: Option<MolecularCorrections>,
    ) -> Result<Self> {
        Self::build_core(ctx, parts, samples, options, corrections, None)
    }
    /// [`Self::build`] of a periodic supercell: `periodic` carries the lattice-summed external
    /// potential, the ion-ion and Madelung energies and the supercell (geometry constants, each
    /// rounded once into `R`); `samples` are the image-summed rows, stored as `R`.
    pub(super) fn build_periodic(
        ctx: &Context,
        parts: (Geometry, SpatialGrid, Basis),
        samples: RealSamples,
        cholesky: Option<f64>,
        periodic: PeriodicElectrostatics<R>,
    ) -> Result<Self> {
        Self::build_core(
            ctx,
            parts,
            samples,
            ("spectral", cholesky),
            None,
            Some(periodic),
        )
    }
    fn build_core(
        ctx: &Context,
        (geometry, grid, basis): (Geometry, SpatialGrid, Basis),
        samples: RealSamples,
        (kinetic, cholesky): (&str, Option<f64>),
        mut corrections: Option<MolecularCorrections>,
        periodic: Option<PeriodicElectrostatics<R>>,
    ) -> Result<Self> {
        if grid.periodic && periodic.is_none() {
            return Err(invalid("molecular integrals require an isolated grid; a periodic cell is built by molecular::periodic (the Born-von Karman supercell)"));
        }
        if grid.periodic != periodic.is_some() {
            return Err(invalid("a periodic grid needs lattice-summed electrostatics, and only a periodic grid has them"));
        }
        if periodic.is_some() && (corrections.is_some() || kinetic != "spectral") {
            return Err(invalid("the periodic supercell Hamiltonian takes an all-electron basis and the spectral kinetic operator"));
        }
        if kinetic != "spectral" && kinetic != "fd" {
            return Err(invalid("kinetic must be spectral or fd"));
        }
        if basis.atomic_grid.is_some() {
            if corrections.is_some() || periodic.is_some() {
                return Err(invalid("NAO is an all-electron basis without corrections"));
            }
            return Self::build_atomic(ctx, (geometry, grid, basis), (kinetic, cholesky));
        }
        if geometry.has_ghosts() {
            return Err(invalid("ghost atoms are built for the NAO basis only"));
        }
        let m = basis.orbitals.len();
        let g = grid.index.points();
        if let Some(c) = &corrections {
            if c.external.as_slice().len() != g
                || c.overlap.shape() != (m, m)
                || c.potential.shape() != (m, m)
                || c.charges.len() != geometry.numbers().len()
            {
                return Err(invalid(
                    "molecular correction dimensions disagree with the basis/grid",
                ));
            }
            mandacaru_math::finite(c.external.as_slice(), "external potential")?;
            mandacaru_math::finite(c.overlap.as_slice(), "overlap correction")?;
            mandacaru_math::finite(c.potential.as_slice(), "potential correction")?;
            mandacaru_math::finite(&c.charges, "ionic charges")?;
            c.pairs.check(m)?;
        }
        let width = std::mem::size_of::<R>();
        let matrices = ctx.reserve(product(&[m, m, width, 12])?)?;
        if samples.len() != product(&[m, g])? {
            return Err(invalid("orbital samples must match the basis and grid"));
        }
        let stored = R::view(&samples).ok_or_else(|| {
            invalid("the orbital samples are not stored in the calculation's scalar")
        })?;
        if periodic
            .as_ref()
            .is_some_and(|p| p.external.as_slice().len() != g)
        {
            return Err(invalid(
                "the periodic external potential does not match the grid",
            ));
        }
        let mut overlap = ctx.allocate::<R>(product(&[m, m])?)?;
        let mut t = ctx.allocate::<R>(product(&[m, m])?)?;
        let mut v = ctx.allocate::<R>(product(&[m, m])?)?;
        let zero = R::ZERO;
        let dv = R::constant(grid.index.dv());
        let mut external = ctx.allocate::<R>(g)?;
        let spacing = grid.spacings().into_iter().fold(f64::INFINITY, f64::min);
        let softening = R::constant(0.5 * spacing);
        let nuclei: Vec<(R, [R; 3])> = geometry
            .numbers()
            .iter()
            .zip(geometry.positions())
            .enumerate()
            .map(|(i, (&z, r))| {
                let charge = corrections.as_ref().map_or(z as f64, |c| c.charges[i]);
                (R::constant(charge), r.map(R::constant))
            })
            .collect();
        let stage = ctx.stage("one-body external potential");
        for k in 0..g {
            if let Some(c) = &corrections {
                external.as_mut_slice()[k] = R::constant(c.external.as_slice()[k]);
                continue;
            }
            if let Some(p) = &periodic {
                external.as_mut_slice()[k] = p.external.as_slice()[k];
                continue;
            }
            let point = grid.point(k).map(R::constant);
            external.as_mut_slice()[k] = nuclei
                .iter()
                .map(|(z, r)| {
                    let distance = (0..3)
                        .map(|j| (point[j] - r[j]) * (point[j] - r[j]))
                        .sum::<R>()
                        .root()
                        .larger(softening);
                    -*z / distance
                })
                .sum();
        }
        drop(stage);
        let stage = ctx.stage("one-body overlap and potential");
        // The runs join each element's sum with a compensation (Neumaier), in the scalar: the
        // sum over a few hundred runs would otherwise carry that many roundings of its size.
        let mut overlap_error = vec![zero; m * m];
        let mut potential_error = vec![zero; m * m];
        for start in (0..g).step_by(POINT_BLOCK) {
            let count = POINT_BLOCK.min(g - start);
            let ext = &external.as_slice()[start..start + count];
            for a in 0..m {
                let left = &stored[a * g + start..a * g + start + count];
                for b in a..m {
                    let right = &stored[b * g + start..b * g + start + count];
                    let mut s = overlap.as_slice()[a * m + b];
                    let mut potential = v.as_slice()[a * m + b];
                    let (mut s_error, mut potential_error_ab) =
                        (overlap_error[a * m + b], potential_error[a * m + b]);
                    for first in (0..count).step_by(R::SUM_CHUNK) {
                        let last = (first + R::SUM_CHUNK).min(count);
                        let (mut run_s, mut run_p) = (zero, zero);
                        for i in first..last {
                            let joint = left[i] * right[i];
                            run_s += joint;
                            run_p += joint * ext[i];
                        }
                        add_compensated(&mut s, &mut s_error, run_s);
                        add_compensated(&mut potential, &mut potential_error_ab, run_p);
                    }
                    overlap.as_mut_slice()[a * m + b] = s;
                    v.as_mut_slice()[a * m + b] = potential;
                    overlap_error[a * m + b] = s_error;
                    potential_error[a * m + b] = potential_error_ab;
                }
            }
        }
        for i in 0..m * m {
            overlap.as_mut_slice()[i] += overlap_error[i];
            v.as_mut_slice()[i] += potential_error[i];
        }
        drop(stage);
        let stage = ctx.stage("one-body kinetic");
        stored_kinetic(ctx, &grid, kinetic, stored, m, t.as_mut_slice())?;
        drop(stage);
        for a in 0..m {
            for b in a..m {
                let s = overlap.as_slice()[a * m + b] * dv;
                let potential = v.as_slice()[a * m + b] * dv;
                overlap.as_mut_slice()[a * m + b] = s;
                overlap.as_mut_slice()[b * m + a] = s;
                v.as_mut_slice()[a * m + b] = potential;
                v.as_mut_slice()[b * m + a] = potential;
            }
        }
        if let Some(c) = &corrections {
            for a in 0..m {
                for b in 0..m {
                    overlap.as_mut_slice()[a * m + b] += R::constant(c.overlap[(a, b)]);
                    v.as_mut_slice()[a * m + b] += R::constant(c.potential[(a, b)]);
                }
            }
        }
        let (values, vectors) = real_eigen(DMatrix::from_row_slice(m, m, overlap.as_slice()))?;
        let overlap_min = values[0];
        if overlap_min <= R::OVERLAP_FLOOR {
            return Err(invalid(format!(
                "basis is linearly dependent on this grid (overlap eigenvalue {:e})",
                overlap_min.widen()
            )));
        }
        let lowdin = &vectors
            * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                m,
                values.iter().map(|s| R::ONE / s.root()),
            ))
            * vectors.transpose();
        if let Some(c) = corrections.as_mut() {
            let pairs = Arc::get_mut(&mut c.pairs)
                .ok_or_else(|| invalid("setup Coulomb corrections require unique ownership"))?;
            if let Some(dft) = c.dft.as_mut() {
                // The Kohn-Sham one-body term goes to the frame in the calculation's scalar and is
                // stored as the exact float64 widening of the result.
                dft.one =
                    (lowdin.transpose() * dft.one.map(R::constant) * &lowdin).map(Sample::widen);
                PairCorrection::congruence_in(&mut [pairs, &mut dft.pairs], &lowdin);
            } else {
                PairCorrection::congruence_in(&mut [pairs], &lowdin);
            }
            if let Some(spheres) = c.spheres.as_mut() {
                spheres.set_frame_in(&lowdin);
            }
            if let Some(hubbard) = c.hubbard.as_mut() {
                // The shell projectors go to the orthonormal frame in the calculation's scalar
                // (the stored `q_ao` rounded once, the Gram matrix, its eigenproblem and the
                // products are `R`'s) and are stored as the exact float64 widenings of the result.
                for shell in &mut hubbard.shells {
                    let q_raw = lowdin.transpose() * shell.q_ao.map(R::constant);
                    match hubbard.projector {
                        mandacaru_models::hubbard::Projector::Raw => {
                            shell.q = q_raw.map(|v| v.report());
                            shell.metric = None;
                        }
                        mandacaru_models::hubbard::Projector::Orthonormal => {
                            let gram = q_raw.transpose() * &q_raw;
                            let metric = mandacaru_paw::shell::RealOrthonormalMetric::from_gram_in::<
                                R,
                            >(&gram)?;
                            shell.q =
                                (&q_raw * metric.inv_sqrt.map(R::constant)).map(|v| v.report());
                            shell.metric = Some(metric);
                        }
                    }
                }
            }
        }
        let half = R::constant(0.5);
        let h = DMatrix::from_fn(m, m, |a, b| {
            half * (t.as_slice()[a * m + b]
                + v.as_slice()[a * m + b]
                + t.as_slice()[b * m + a]
                + v.as_slice()[b * m + a])
        });
        let h = lowdin.transpose() * h * &lowdin;
        let mut one = ctx.allocate::<R>(m * m)?;
        for a in 0..m {
            for b in 0..m {
                // The frame's congruence of a symmetric matrix is symmetric to the scalar's
                // rounding only: where that matters the operator is held exactly symmetric.
                one.as_mut_slice()[a * m + b] = if R::SYMMETRIZE_ONE_BODY {
                    half * (h[(a, b)] + h[(b, a)])
                } else {
                    h[(a, b)]
                };
            }
        }
        // The orthonormal rows by blocks of points: the block of every raw orbital is multiplied
        // by the Lowdin matrix and goes into the second stack.
        let mut orthonormal_samples = RealSamples::zeros(ctx, R::precision(), product(&[m, g])?)?;
        {
            let _stage = ctx.stage("one-body orthonormal samples");
            let rows = R::view_mut(&mut orthonormal_samples).ok_or_else(|| {
                invalid("the orthonormal samples are not stored in the calculation's scalar")
            })?;
            let stride = POINT_BLOCK.min(g);
            let mut raw = ctx.allocate::<R>(product(&[m, stride])?)?;
            let mut block = ctx.allocate::<R>(product(&[m, stride])?)?;
            let _packing = if m >= 16 {
                Some(ctx.reserve(product(&[m, 256, 16])?)?)
            } else {
                None
            };
            for start in (0..g).step_by(stride) {
                let count = stride.min(g - start);
                for a in 0..m {
                    raw.as_mut_slice()[a * stride..a * stride + count]
                        .copy_from_slice(&stored[a * g + start..a * g + start + count]);
                }
                if m >= 16 {
                    let input = nalgebra::DMatrixView::from_slice(raw.as_slice(), stride, m);
                    let mut output =
                        nalgebra::DMatrixViewMut::from_slice(block.as_mut_slice(), stride, m);
                    output.gemm(R::ONE, &input, &lowdin, zero);
                } else {
                    block.as_mut_slice().fill(zero);
                    for p in 0..m {
                        for a in 0..m {
                            for k in 0..count {
                                block.as_mut_slice()[p * stride + k] +=
                                    lowdin[(a, p)] * raw.as_slice()[a * stride + k];
                            }
                        }
                    }
                }
                for p in 0..m {
                    rows[p * g + start..p * g + start + count]
                        .copy_from_slice(&block.as_slice()[p * stride..p * stride + count]);
                }
            }
        }
        let cholesky_tolerance = cholesky.unwrap_or(DEFAULT_CHOLESKY_TOLERANCE_HA);
        if !cholesky_tolerance.is_finite() || cholesky_tolerance <= 0. {
            return Err(invalid("Cholesky tolerance must be finite and positive"));
        }
        let mut nuclear = zero;
        let coincident = R::constant(1e-12);
        let isolated = periodic.is_none();
        for a in 0..nuclei.len() {
            for b in 0..a {
                if !isolated {
                    break;
                }
                let distance = (0..3)
                    .map(|j| {
                        let difference = nuclei[a].1[j] - nuclei[b].1[j];
                        difference * difference
                    })
                    .sum::<R>()
                    .root();
                if distance < coincident {
                    return Err(invalid("nuclei must not coincide"));
                }
                nuclear += nuclei[a].0 * nuclei[b].0 / distance;
            }
        }
        // A supercell's ion-ion and Madelung energies are its lattice sums in `R`.
        let (madelung, supercell) = match periodic {
            Some(p) => {
                nuclear = p.ions + p.madelung;
                (p.madelung.report(), Some(p.supercell))
            }
            None => (0., None),
        };
        let resolution_ratios = basis
            .orbitals
            .iter()
            .enumerate()
            .map(|(a, o)| {
                t.as_slice()[a * m + a]
                    / overlap.as_slice()[a * m + a]
                    / R::constant(o.exact_kinetic())
            })
            .collect();
        Ok(Self {
            context: ctx.clone(),
            geometry,
            grid,
            basis,
            samples: Arc::new(samples),
            orthonormal_samples: Arc::new(orthonormal_samples),
            overlap,
            kinetic: t,
            potential: v,
            lowdin,
            one,
            eri: Mutex::new(None),
            cholesky_tolerance,
            fixed_pivots: None,
            fixed_kept: None,
            nuclear,
            kinetic_method: kinetic.into(),
            overlap_min,
            resolution_ratios,
            corrections: corrections.map(Arc::new),
            paw_setup: None,
            output: None,
            supercell,
            madelung,
            paw_supercell: None,
            atomic: None,
            atomic_hubbard: None,
            spin_orbit: Default::default(),
            electric_field: None,
            solvent: None,
            reaction: None,
            _matrices: matrices,
        })
    }
}
