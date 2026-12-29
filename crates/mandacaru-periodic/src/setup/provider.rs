//! The Rust setup as a geometry provider of the crystal force
//! ([`crate::gradient::Derivatives`]).
//!
//! Everything that depends on the atoms and not on the converged state is implemented here from
//! the finished pieces of the setup: the row-center blocks of the matrix terms
//! ([`super::pulay`]), the projections and their center derivative, and the explicit lattice
//! sums ([`super::gradients`], [`super::dense`]). Derivatives are `dE/dtau` of the named
//! quantity, one k-point at a time (the derivative samples of the last k-point are kept for
//! the four terms that read them and dropped for the next).
//!
//! [`fields`](Derivatives::fields) and [`bands`](Derivatives::bands) exist once the geometry is
//! tied to the SCF crystal whose state is differentiated ([`SetupDerivatives::with_scf`]): they
//! are the potentials of the output density, the re-diagonalization with them and the Fermi level
//! over the whole mesh, from [`crate::gradient::scf`]. Without that crystal they raise
//! `Unsupported`, and a caller builds the [`Frozen`](crate::gradient::Frozen) state
//! itself and contracts it with [`contract`](crate::gradient::contract).
//!
//! A hybrid crystal also gets its exact-exchange terms (`hybrid`, a child module): the fields
//! re-diagonalize with `-a K[D_out]`, and [`exchange_gradient`](Derivatives::exchange_gradient)
//! returns the explicit derivative of the screened exchange, the basis functions moving.
//!
//! A spinor crystal (`Layout::request.spinor`, described by the SCALAR `M` functions and `P`
//! projectors) is presented to the engine in the doubled frame of
//! [`gradient::spinor`](crate::gradient::spinor): `2M`, `2P`, `I2 x (.)` operators and
//! projections, the Pauli sum of the local term. Its spin-orbit projectors and couplings come
//! with [`SetupDerivatives::with_spin_orbit`] (`spinor`, a child module).
mod hybrid;
mod spinor;

use super::{
    basis_gradient::ShortRange,
    electrostatics::ion_charge,
    gradients::{
        dense_gradients_of, hat_overlaps, ion_constants_gradient, ion_overlaps,
        short_range_ion_compensation_gradient, DenseGradients,
    },
    ions::LocalPotential,
    projection_table::{Formation, ProjectionTable, SetupTables},
    pulay::{
        core_gradient, core_kinetic_gradient, cross_streamed, kinetic_setup, mesh_dot, tau_cross,
        KSamples, Ket, Matrix, Mesh,
    },
    shapes::{Shapes, Sites},
    shells::Shells,
    sphere_table::SphereTable,
    spheres::Projector,
};
use crate::{
    gradient::matrix_at, gradient::scf, gradient::scf::OutputFields, gradient::spinor::doubled,
    gradient::spinor::doubled_layout, gradient::Bands, gradient::Dense, gradient::Derivatives,
    gradient::Hubbard, gradient::Layout, gradient::SpinOrbit, gradient::State, gradient::Term,
    hybrid_gradient, invalid, point_group::PointGroup, real::PeriodicReal, Crystal, Options,
};
use mandacaru_communications::Ranks;
use mandacaru_math::{
    archive::Scalar, Context, Error, Real, Reservation, Result, SpatialGrid, C64,
};
use num_complex::Complex;
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::ThreadId;

/// Gates of the geometry tie of [`SetupDerivatives::with_scf`]: the change of basis between the
/// setup's lattice and the grid's cell is an integer matrix to `CELL_TOLERANCE`, and the ion table
/// of a Rust setup agrees with the Python-built one to 3.4e-16 relative (measured on Si, Al2 and
/// LiH, `periodic_gradient_crystals_setup.rs`) against `ION_TOLERANCE`.
const CELL_TOLERANCE: f64 = 1e-9;
const ION_TOLERANCE: f64 = 1e-11;

/// The relative gap between the setup's ion table and the crystal's that is still the same table
/// in `R`: [`ION_TOLERANCE`] at float64, 16 epsilons of `R` where that is larger (the crystal's
/// entries are the setup's rounded once). Measured (`periodic_float32_forces_and_stress`, LiH and
/// Si): the relative gap is 1.5e-8 at float32 against the gate of 1.9e-6, and 0 at float64.
pub(crate) fn ion_tolerance<R: Real>() -> f64 {
    ION_TOLERANCE.max(16.0 * R::EPS.report())
}

/// One atom's smooth core density: the radial table the placement samples.
#[derive(Clone, Copy)]
pub struct Core<'a> {
    pub radius: &'a [f64],
    pub values: &'a [f64],
    /// The kinetic-energy density of this core when the record stores one (version 4); `None`
    /// takes the von Weizsaecker form of `values`.
    pub kinetic: Option<&'a [f64]>,
}

/// The plain inputs of the geometry (borrowed; nothing here is a dataset).
#[derive(Clone, Copy)]
pub struct Inputs<'a> {
    pub grid: &'a SpatialGrid,
    pub shells: &'a Shells,
    pub projectors: &'a [Projector],
    /// Cartesian k-points (Bohr^-1), in the order of `Layout::weights`.
    pub kpoints: &'a [[f64; 3]],
    pub sites: Sites<'a>,
    pub shapes: &'a Shapes,
    /// One local potential per atom (its short-range sphere).
    pub potentials: &'a [LocalPotential],
    /// One smooth core per atom, `None` without.
    pub cores: &'a [Option<Core<'a>>],
    /// The reciprocal cutoff of the dense sums (as of `electrostatics::couplings`).
    pub dense_cutoff: f64,
    /// The radius of the truncated Coulomb kernel of a cluster in a box (`Pins::truncation`);
    /// `None` for a periodic crystal.
    pub truncation: Option<f64>,
}

/// The state-independent operators the contraction needs: the channel blocks `B_a`, `q` and
/// `D_ion` (all `p x p`).
pub struct Operators<R: Real = f64> {
    pub blocks: Vec<crate::gradient::Matrix<R>>,
    pub augmentation: crate::gradient::Matrix<R>,
    pub ion_operator: crate::gradient::Matrix<R>,
}

impl Operators {
    /// The operators as `R`, each entry rounded once from the float64 the setup builds them in.
    pub fn rounded<R: Real>(&self) -> Operators<R> {
        Operators {
            blocks: self
                .blocks
                .iter()
                .map(crate::gradient::matrix_at::<R>)
                .collect(),
            augmentation: crate::gradient::matrix_at(&self.augmentation),
            ion_operator: crate::gradient::matrix_at(&self.ion_operator),
        }
    }
}

/// The fields of one density as the geometry reads them. `local[s]` is the potential the basis
/// sees in spin channel `s` on the mesh, `xc` the exchange-correlation potential against which
/// the partial core is differentiated (ONE array: the partial core is spin-unpolarized, so it
/// sees the spin average `(v_up + v_dn) / 2` of a polarized run, never `v_up` alone; no sum rule
/// catches the factor), `weights` the reciprocal weights `K rho^* / V` of the
/// hats and ions (one per node), `moments` the channel potentials `m_a`.
pub struct Fields<R: Real = f64> {
    pub local: Vec<Vec<R>>,
    pub xc: Vec<R>,
    pub weights: Vec<Complex<R>>,
    pub moments: Vec<Complex<R>>,
    /// A meta-GGA's `v_tau`, one block per spin channel, and its spin average, the potential
    /// the partial core's kinetic density is differentiated against (the core tau is split in
    /// halves between the spins, as the core density is). `None` for every other functional.
    pub kinetic: Option<(Vec<Vec<R>>, Vec<R>)>,
    /// The re-diagonalized bands of the density, when the fields come from a real SCF crystal
    /// ([`SetupDerivatives::with_scf`]): the Fermi level needs the whole mesh, so
    /// [`Derivatives::bands`] returns these.
    bands: Vec<Vec<Bands<R>>>,
    hats: OnceLock<Vec<[Complex<R>; 3]>>,
    ions: OnceLock<Vec<[Complex<R>; 3]>>,
    _held: Option<Reservation>,
}

impl<R: Real> Fields<R> {
    pub fn new(
        local: Vec<Vec<R>>,
        xc: Vec<R>,
        weights: Vec<Complex<R>>,
        moments: Vec<Complex<R>>,
    ) -> Self {
        Self {
            local,
            xc,
            weights,
            moments,
            kinetic: None,
            bands: Vec::new(),
            hats: OnceLock::new(),
            ions: OnceLock::new(),
            _held: None,
        }
    }
}

/// The row-center derivatives of the grid terms at one k-point, three `m x m` matrices each:
/// the overlap, the local potential of every channel of the fields, and the kinetic operator.
pub struct GridCross<R: Real = f64> {
    overlap: [crate::gradient::Matrix<R>; 3],
    local: Vec<[crate::gradient::Matrix<R>; 3]>,
    kinetic: [crate::gradient::Matrix<R>; 3],
}

/// The matrices the engine reads, as the scalar `R` it contracts in.
type Block<R> = crate::gradient::Matrix<R>;

/// What the ties of [`SetupDerivatives::with_scf`] measured against the gates they were held to
/// (a test-visible diagnostic: the gates are per-type constants and their measured values are
/// printed next to them by `periodic_float32_forces_and_stress`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ties {
    /// The largest ion-table gap relative to the largest ion entry, and its gate.
    pub ion_gap: f64,
    pub ion_gate: f64,
    /// The largest `h^SO` gap over the k-points, the peak of the crystal's block it was measured
    /// against, the numerical-zero floor and the relative gate (all zero without spin-orbit).
    pub spin_orbit_gap: f64,
    pub spin_orbit_peak: f64,
    pub spin_orbit_floor: f64,
    pub spin_orbit_gate: f64,
}

/// The geometry provider, differentiating a crystal solved in `R` (the setup itself, its tables
/// and its lattice sums are float64 geometry and are rounded once into `R` where the engine reads
/// them).
pub struct SetupDerivatives<'a, R: PeriodicReal = f64> {
    ctx: &'a Context,
    inputs: Inputs<'a>,
    /// The layout the engine reads: the scalar one, or its doubled frame for a spinor.
    layout: Layout,
    /// The number of basis functions of one spin block (`layout.m` is `2M` for a spinor).
    functions: usize,
    operators: Operators<R>,
    spin_orbit: Option<spinor::SpinOrbitData<'a, R>>,
    mesh: Mesh,
    /// The derivative samples of the last k-point of each thread (one thread: the serial
    /// engine's one cache; with k-point lanes, one per lane), dropped for that thread's next.
    samples: Mutex<Vec<(ThreadId, Arc<KSamples>)>>,
    spheres: Mutex<Vec<(ThreadId, usize, Arc<Vec<[Block<R>; 3]>>)>>,
    /// The streamed grid terms of the last k-point of each thread, formed once for all four.
    grids: Mutex<Vec<(ThreadId, usize, Arc<GridCross<R>>)>>,
    dense: OnceLock<DenseGradients>,
    /// The image-resolved projections, formed once for every k-point and shared with whoever
    /// holds the same cache ([`SetupDerivatives::with_projections`]).
    projections: Arc<SetupTables>,
    linear: OnceLock<Vec<Vec<[C64; 3]>>>,
    constants: OnceLock<Vec<[f64; 3]>>,
    scf: Option<(&'a Crystal<R>, Options)>,
    /// The operations of a symmetry-reduced mesh (from the SCF crystal), averaged over by the engine.
    point_group: Option<PointGroup>,
    ties: Ties,
}

impl<'a, R: PeriodicReal> SetupDerivatives<'a, R>
where
    Complex<R>: Scalar,
{
    pub fn new(
        ctx: &'a Context,
        inputs: Inputs<'a>,
        layout: Layout,
        operators: Operators<R>,
    ) -> Result<Self> {
        if layout.spins != 1 && layout.spins != 2 {
            return Err(invalid("crystal gradient: one or two spin channels"));
        }
        let atoms = inputs.sites.atoms.len();
        let p = inputs.projectors.len();
        let functions = layout.m;
        let consistent = layout.atoms == atoms
            && layout.m == inputs.shells.functions()
            && layout.p == p
            && layout.weights.len() == inputs.kpoints.len()
            && inputs.potentials.len() == atoms
            && inputs.cores.len() == atoms
            && operators.blocks.len() == inputs.sites.channels.len()
            && inputs.projectors.iter().all(|q| q.atom < atoms)
            && layout
                .projector_owner
                .iter()
                .zip(inputs.projectors)
                .all(|(owner, q)| *owner == q.atom);
        if !consistent {
            return Err(invalid(
                "crystal gradient: the layout, the operators and the setup disagree",
            ));
        }
        let (layout, operators) = if layout.request.spinor {
            let operators = Operators {
                blocks: operators.blocks.iter().map(doubled).collect(),
                augmentation: doubled(&operators.augmentation),
                ion_operator: doubled(&operators.ion_operator),
            };
            (doubled_layout(&layout)?, operators)
        } else {
            (layout, operators)
        };
        Ok(Self {
            ctx,
            mesh: Mesh::new(ctx, inputs.grid)?,
            inputs,
            layout,
            functions,
            operators,
            spin_orbit: None,
            samples: Mutex::new(Vec::new()),
            spheres: Mutex::new(Vec::new()),
            grids: Mutex::new(Vec::new()),
            dense: OnceLock::new(),
            projections: Arc::new(SetupTables::new()),
            linear: OnceLock::new(),
            constants: OnceLock::new(),
            scf: None,
            point_group: None,
            ties: Ties::default(),
        })
    }

    /// Ties the geometry to the SCF crystal whose state is differentiated, so that
    /// [`Derivatives::fields`] and [`Derivatives::bands`] exist: the layout, the mesh, the
    /// k-points, the dimensions, the cell and the atoms (through the crystal's ion table) must be
    /// the crystal's, and the crystal one this engine differentiates ([`crate::scope::forces`]).
    /// `options` are those of the SCF (smearing and width define the occupations).
    pub fn with_scf(mut self, crystal: &'a Crystal<R>, options: Options) -> Result<Self> {
        crate::scope::forces(crystal)?;
        let l = &self.layout;
        let agree = self.functions == crystal.m
            && self.inputs.projectors.len() == crystal.p
            && l.request.spinor == crystal.spinor
            && l.spins == crystal.spins
            && l.degeneracy == crystal.degeneracy()
            && R::constant(l.reference) == crystal.reference
            && l.weights.len() == crystal.points.len()
            && self.inputs.sites.channels.len() == crystal.channels
            && self.mesh.len() == crystal.grid.index.points()
            && l.weights
                .iter()
                .zip(&crystal.points)
                .all(|(w, p)| R::constant(*w) == p.weight)
            && self
                .inputs
                .kpoints
                .iter()
                .zip(&crystal.points)
                .all(|(k, p)| (0..3).all(|a| (k[a] - p.k[a]).abs() < 1e-12))
            && l.request.functional == crystal.functional;
        if !agree {
            return Err(invalid(
                "crystal gradient: the geometry and the SCF crystal disagree (sizes, k-points, \
                 weights, reference, degeneracy or functional)",
            ));
        }
        self.ties.ion_gate = ion_tolerance::<R>();
        self.ties.ion_gap = self.same_cell_and_ions(crystal)?;
        self.same_spheres(crystal)?;
        self.point_group = crystal
            .description
            .as_ref()
            .and_then(|d| d.point_group.clone());
        self.scf = Some((crystal, options));
        self.same_spin_orbit()?;
        Ok(self)
    }

    /// What the ties of [`Self::with_scf`] and `with_spin_orbit` measured against their gates.
    #[doc(hidden)]
    pub fn ties(&self) -> Ties {
        self.ties
    }

    /// Replaces the operations the engine averages over (those of the SCF crystal, set by
    /// [`Self::with_scf`]); `None` leaves the k-sum of a reduced mesh unaveraged. For the controls
    /// of the symmetrizer: a caller of the engine takes the crystal's own.
    #[doc(hidden)]
    pub fn set_point_group(&mut self, group: Option<PointGroup>) {
        self.point_group = group;
    }

    /// The setup's lattice and atom centers are those the crystal's grid and ion charges were
    /// built from. Both matrices hold the cell vectors as COLUMNS: the grid's are `shape[j]`
    /// steps long, and they must generate the setup's lattice (the two bases differ by an integer
    /// unimodular matrix: a primitive cell and its transpose can be one lattice, as the circulant fcc cell
    /// is, and then the energy is the same). The Gaussian ions of the setup's atoms must
    /// reproduce the crystal's ion table, which carries every center, charge and width,
    /// translations included. A transposed lattice or a moved atom would otherwise
    /// differentiate another energy without any other symptom.
    fn same_cell_and_ions(&self, crystal: &Crystal<R>) -> Result<f64> {
        let shape = crystal.grid.index.shape();
        let lattice = &self.inputs.sites.lattice;
        let cell = nalgebra::Matrix3::from_fn(|i, j| shape[j] as f64 * crystal.grid.step[(i, j)]);
        let same = lattice.try_inverse().is_some_and(|inverse| {
            let change = inverse * cell;
            let integer = change
                .iter()
                .all(|x| (x - x.round()).abs() < CELL_TOLERANCE);
            integer && (change.determinant().abs() - 1.).abs() < CELL_TOLERANCE
        });
        if !same {
            return Err(invalid(
                "crystal gradient: the setup's lattice does not generate the SCF crystal's cell \
                 (a transposed or rescaled lattice?)",
            ));
        }
        let ions = ion_charge(self.ctx, &crystal.grid, &self.inputs.sites)?;
        // The crystal's table is rounded once into `R` from the setup's float64 ions, so the two
        // agree to the epsilon of `R` when that is the coarser: the gate is the larger of the
        // float64 gate and 16 epsilons of `R` (measured and printed by the float32 force test).
        let (gap, scale) = ions.as_slice().iter().zip(crystal.ion.as_slice()).fold(
            (0f64, 0f64),
            |(gap, scale), (a, b)| {
                let b = Complex::new(b.re.report(), b.im.report());
                (gap.max((a - b).norm()), scale.max(b.norm()))
            },
        );
        if gap > ion_tolerance::<R>() * scale {
            return Err(invalid(
                "crystal gradient: the setup's atoms do not reproduce the SCF crystal's ion \
                 charges (centers, charges or ion width differ)",
            ));
        }
        Ok(if scale > 0. { gap / scale } else { 0. })
    }

    /// The row-center derivative of one matrix term in the SCALAR frame (`M x M`).
    fn scalar_cross(
        &self,
        spin: usize,
        k: usize,
        term: Term,
        fields: &Fields<R>,
    ) -> Result<[Block<R>; 3]> {
        match term {
            Term::Overlap => self.with_grid(k, fields, |g| g.overlap.clone()),
            Term::Kinetic => self.with_grid(k, fields, |g| g.kinetic.clone()),
            Term::Local => {
                let channel = fields
                    .local
                    .get(spin)
                    .map(|_| spin)
                    .ok_or_else(|| invalid("crystal gradient: one local potential per spin"))?;
                self.with_grid(k, fields, |g| g.local[channel].clone())
            }
            Term::KineticDensity => {
                let (blocks, _) = fields.kinetic.as_ref().ok_or_else(|| {
                    invalid("crystal gradient: the meta-GGA term needs the fields' v_tau")
                })?;
                let v = blocks
                    .get(spin)
                    .ok_or_else(|| invalid("crystal gradient: one v_tau per spin"))?;
                self.with_samples(k, |s| tau_cross(self.ctx, self.inputs.grid, s, v))
            }
            // The rows' share of every sphere: the sum over the spheres of `G_A`.
            Term::ShortRange => self.with_spheres(k, |blocks| {
                let m = self.functions;
                std::array::from_fn(|axis| {
                    blocks
                        .iter()
                        .fold(Block::<R>::zeros(m, m), |sum, g| sum + &g[axis])
                })
            }),
        }
    }

    fn kpoint(&self, k: usize) -> Result<[f64; 3]> {
        self.inputs
            .kpoints
            .get(k)
            .copied()
            .ok_or_else(|| invalid("crystal gradient: k-point out of range"))
    }

    /// Runs `f` on the derivative samples of k-point `k`, forming them once for the four terms.
    fn with_samples<T>(&self, k: usize, f: impl FnOnce(&KSamples) -> Result<T>) -> Result<T> {
        let kpoint = self.kpoint(k)?;
        let thread = std::thread::current().id();
        let lock = || self.samples.lock().unwrap_or_else(|e| e.into_inner());
        let held = lock()
            .iter()
            .find(|(owner, s)| *owner == thread && s.k == kpoint)
            .map(|(_, s)| s.clone());
        let samples = match held {
            Some(samples) => samples,
            None => {
                // Release this thread's previous k-point before the next is reserved.
                lock().retain(|(owner, _)| *owner != thread);
                let samples = Arc::new(KSamples::new(
                    self.ctx,
                    self.inputs.shells,
                    &self.inputs.sites.lattice,
                    &self.mesh,
                    kpoint,
                )?);
                lock().push((thread, samples.clone()));
                samples
            }
        };
        f(&samples)
    }

    /// The grid terms of k-point `k`, streamed over blocks of mesh points and formed once for the
    /// overlap, every local channel and the kinetic operator (the kinetic ket is the one array of
    /// the size of the mesh and the basis; nothing else is).
    pub(super) fn with_grid<T>(
        &self,
        k: usize,
        fields: &Fields<R>,
        f: impl FnOnce(&GridCross<R>) -> T,
    ) -> Result<T> {
        let kpoint = self.kpoint(k)?;
        let thread = std::thread::current().id();
        let lock = || self.grids.lock().unwrap_or_else(|e| e.into_inner());
        let held = lock()
            .iter()
            .find(|(owner, held, _)| *owner == thread && *held == k)
            .map(|(_, _, blocks)| blocks.clone());
        if let Some(blocks) = held {
            return Ok(f(&blocks));
        }
        lock().retain(|(owner, _, _)| *owner != thread);
        let kinetic = kinetic_setup(
            self.ctx,
            self.inputs.grid,
            &self.mesh,
            self.inputs.shells,
            &self.inputs.sites.lattice,
            kpoint,
            false,
        )?;
        let mut kets: Vec<Ket<R>> = vec![Ket::Weighted(None)];
        kets.extend(fields.local.iter().map(|v| Ket::Weighted(Some(v))));
        kets.push(Ket::Columns(&kinetic.ket));
        let mut rows = cross_streamed(
            self.ctx,
            self.inputs.shells,
            &self.inputs.sites.lattice,
            &self.mesh,
            kpoint,
            &kets,
        )?;
        drop(kets);
        drop(kinetic);
        let kinetic = rows
            .pop()
            .ok_or_else(|| invalid("the kinetic cross is missing"))?;
        let overlap = rows.remove(0);
        let grid = Arc::new(GridCross {
            overlap,
            local: rows,
            kinetic,
        });
        lock().push((thread, k, grid.clone()));
        Ok(f(&grid))
    }

    /// `G_A` of every sphere at k-point `k`, shared by the rows' share and the sphere's share.
    fn with_spheres<T>(&self, k: usize, f: impl FnOnce(&[[Block<R>; 3]]) -> T) -> Result<T> {
        let kpoint = self.kpoint(k)?;
        let thread = std::thread::current().id();
        let lock = || self.spheres.lock().unwrap_or_else(|e| e.into_inner());
        let held = lock()
            .iter()
            .find(|(owner, held, _)| *owner == thread && *held == k)
            .map(|(_, _, blocks)| blocks.clone());
        if let Some(blocks) = held {
            return Ok(f(&blocks));
        }
        lock().retain(|(owner, _, _)| *owner != thread);
        {
            let blocks: Vec<[Block<R>; 3]> = self
                .sphere_tables()?
                .iter()
                .map(|table| {
                    table
                        .gradient(kpoint, self.functions)
                        .map(|g| g.map(R::from_geometry))
                })
                .collect::<Result<_>>()?;
            let blocks = Arc::new(blocks);
            lock().push((thread, k, blocks.clone()));
            Ok(f(&blocks))
        }
    }

    /// The image-resolved short-range sphere tables of every atom, formed on first use (by every
    /// rank together, in [`Derivatives::prepare`], on a group).
    fn sphere_tables(&self) -> Result<&[SphereTable]> {
        self.sphere_tables_as(Formation::Lazy)
    }

    fn sphere_tables_as(&self, formation: Formation<'_>) -> Result<&[SphereTable]> {
        let spheres: Vec<ShortRange> = self
            .inputs
            .sites
            .atoms
            .iter()
            .zip(self.inputs.potentials)
            .map(|(atom, potential)| ShortRange {
                center: atom.center,
                potential,
                sigma: self.inputs.sites.sigma,
            })
            .collect();
        self.projections.short_range_as(
            formation,
            self.ctx,
            self.inputs.shells,
            &self.inputs.sites.lattice,
            &spheres,
        )
    }

    /// The projections of the scalar projectors on the Bloch sums of every k-point.
    fn projection_table(&self) -> Result<&ProjectionTable> {
        self.projection_table_as(Formation::Lazy)
    }

    fn projection_table_as(&self, formation: Formation<'_>) -> Result<&ProjectionTable> {
        self.projections.scalar_as(
            formation,
            self.ctx,
            self.inputs.shells,
            &self.inputs.sites.lattice,
            self.inputs.projectors,
        )
    }

    /// The same for the spin-orbit union projectors of a spinor crystal.
    pub(super) fn spin_orbit_table(&self) -> Result<&ProjectionTable> {
        self.projections.spin_orbit(
            self.ctx,
            self.inputs.shells,
            &self.inputs.sites.lattice,
            self.spin_orbit_data()?.projectors,
        )
    }

    /// Reads the projections from `cache`, which a stress of the same setup shares.
    pub fn with_projections(mut self, cache: Arc<SetupTables>) -> Self {
        self.projections = cache;
        self
    }

    fn hats<'f>(&self, fields: &'f Fields<R>) -> Result<&'f [[Complex<R>; 3]]> {
        if fields.weights.len() != self.mesh.len() {
            return Err(invalid("crystal gradient: one reciprocal weight per node"));
        }
        if let Some(v) = fields.hats.get() {
            return Ok(v);
        }
        let value = hat_overlaps(
            self.ctx,
            self.inputs.grid,
            self.inputs.shapes,
            &self.inputs.sites,
            &fields.weights,
        )?;
        let _ = fields.hats.set(value);
        fields
            .hats
            .get()
            .map(Vec::as_slice)
            .ok_or_else(|| invalid("crystal gradient: hats cache uninitialized"))
    }

    fn ions<'f>(&self, fields: &'f Fields<R>) -> Result<&'f [[Complex<R>; 3]]> {
        if fields.weights.len() != self.mesh.len() {
            return Err(invalid("crystal gradient: one reciprocal weight per node"));
        }
        if let Some(v) = fields.ions.get() {
            return Ok(v);
        }
        let value = ion_overlaps(
            self.ctx,
            self.inputs.grid,
            &self.inputs.sites,
            &fields.weights,
        )?;
        let _ = fields.ions.set(value);
        fields
            .ions
            .get()
            .map(Vec::as_slice)
            .ok_or_else(|| invalid("crystal gradient: ions cache uninitialized"))
    }

    fn dense_gradients(&self) -> Result<&DenseGradients> {
        if let Some(v) = self.dense.get() {
            return Ok(v);
        }
        let value = dense_gradients_of(
            self.ctx,
            self.inputs.shapes,
            &self.inputs.sites,
            self.inputs.dense_cutoff,
            self.inputs.truncation,
        )?;
        let _ = self.dense.set(value);
        self.dense
            .get()
            .ok_or_else(|| invalid("crystal gradient: dense cache uninitialized"))
    }
}

fn axis_of(axis: usize) -> Result<usize> {
    if axis < 3 {
        Ok(axis)
    } else {
        Err(invalid("a gradient axis is 0, 1 or 2"))
    }
}

impl<R: PeriodicReal> Derivatives<R> for SetupDerivatives<'_, R>
where
    Complex<R>: Scalar,
{
    type Fields = Fields<R>;

    fn hubbard(&self) -> Option<&dyn Hubbard<R>> {
        self.scf.as_ref().and_then(|(c, _)| c.hubbard_hook())
    }

    fn point_group(&self) -> Option<&PointGroup> {
        self.point_group.as_ref()
    }

    fn symmetrize_moments(&self, q: &mut [Complex<R>]) -> Result<()> {
        let Some((crystal, _)) = &self.scf else {
            return Ok(());
        };
        let channels = crystal.channels;
        if q.len() != channels {
            return Err(invalid(format!(
                "the channel moments have {} entries, the SCF crystal's moment symmetrization \
                 acts on {channels}",
                q.len()
            )));
        }
        let raw = q.to_vec();
        for (a, out) in q.iter_mut().enumerate() {
            *out = (0..channels)
                .map(|b| crystal.qsym.as_slice()[a * channels + b] * raw[b])
                .sum::<Complex<R>>();
        }
        Ok(())
    }

    fn layout(&self) -> &Layout {
        &self.layout
    }
    fn context(&self) -> Option<&Context> {
        Some(self.ctx)
    }
    fn prepare(&self, ranks: Ranks<'_>) -> Result<()> {
        self.projections.serve(ranks);
        self.projection_table_as(Formation::Together(ranks))?;
        self.sphere_tables_as(Formation::Together(ranks))?;
        if self.layout.request.spinor {
            self.spin_orbit_table()?;
        }
        Ok(())
    }
    fn blocks(&self) -> &[Block<R>] {
        &self.operators.blocks
    }
    fn augmentation(&self) -> &Block<R> {
        &self.operators.augmentation
    }
    fn ion_operator(&self) -> &Block<R> {
        &self.operators.ion_operator
    }
    fn projection(&self, k: usize) -> Result<Block<R>> {
        Ok(self.frame(self.projection_table()?.value(self.kpoint(k)?)?))
    }
    fn projection_gradient(&self, k: usize) -> Result<[Block<R>; 3]> {
        let g = self.projection_table()?.gradient(self.kpoint(k)?)?;
        Ok(g.map(|g| self.frame(g)))
    }
    fn cross(
        &self,
        spin: usize,
        k: usize,
        term: Term,
        fields: &Fields<R>,
    ) -> Result<[Block<R>; 3]> {
        if self.layout.request.spinor && term == Term::Local {
            return self.spinor_local(k, fields);
        }
        if self.layout.request.spinor && term == Term::KineticDensity {
            return self.spinor_kinetic(k, fields);
        }
        Ok(self
            .scalar_cross(spin, k, term, fields)?
            .map(|g| self.frame_in(g)))
    }
    fn sphere_cross(
        &self,
        _spin: usize,
        k: usize,
        _fields: &Fields<R>,
    ) -> Result<Vec<[Block<R>; 3]>> {
        self.with_spheres(k, |blocks| {
            blocks
                .iter()
                .map(|g| g.clone().map(|g| self.frame_in(g)))
                .collect()
        })
    }

    fn fields(&self, state: &State<R>, q: &[Complex<R>]) -> Result<Fields<R>> {
        self.fields_on(Ranks::whole(), state, q)
    }

    fn fields_on(&self, ranks: Ranks<'_>, state: &State<R>, q: &[Complex<R>]) -> Result<Fields<R>> {
        let Some((crystal, options)) = &self.scf else {
            return Err(Error::Unsupported(
                "the potentials of a density need the SCF crystal: tie the geometry to it with \
                 with_scf, or build the frozen state outside and contract it"
                    .into(),
            ));
        };
        // What the fields keep for the whole contraction, reserved before it is formed: the copies
        // of the potentials, weights and moments, and the re-diagonalized bands (`m x m`
        // coefficients, eigenvalues and occupations for every spin and k-point).
        let (n, m) = (self.mesh.len(), self.layout.m);
        let scalar = std::mem::size_of::<R>();
        let mesh_bytes = mandacaru_math::product(&[
            crystal.field_channels() * n + n + 2 * n + 2 * q.len(),
            scalar,
        ])?;
        let band_bytes = mandacaru_math::product(&[
            self.layout.spins * crystal.share.points.len(),
            m * m * 2 * scalar + 2 * m * scalar,
        ])?;
        let held = self.ctx.reserve(mesh_bytes + band_bytes)?;
        // A hybrid holds the exchange matrices (`m x m` per spin and k-point) while it diagonalizes.
        let exchange_bytes = if crystal.screened_exchange()?.is_some() {
            band_bytes
        } else {
            0
        };
        let _transient = self.ctx.reserve(exchange_bytes)?;
        let densities = scf::densities(crystal, &state.bands)?;
        let output = scf::output_fields_on(crystal, ranks, &densities, q)?;
        let exchange = scf::exchange_operators(crystal, &densities, options.exxdiv_treatment)?;
        let hubbard = scf::hubbard_operators_per_k_on(crystal, ranks, &densities)?;
        let bands =
            scf::rediagonalize_per_k_on(crystal, ranks, &output, options, &exchange, &hubbard)?;
        let OutputFields {
            local,
            moments,
            xc,
            core_kinetic,
            weights,
            kinetic,
        } = output;
        let mut fields = Fields::new(
            local.as_slice().chunks(n).map(<[R]>::to_vec).collect(),
            xc.as_slice().to_vec(),
            weights.as_slice().to_vec(),
            moments.as_slice().to_vec(),
        );
        // E6's potential, `output_fields`'s `core_kinetic`: the spin average of the frame's
        // `v_tau` (the core tau is unpolarized).
        fields.kinetic = kinetic.zip(core_kinetic).map(|(v, average)| {
            (
                v.as_slice().chunks(n).map(<[R]>::to_vec).collect(),
                average.as_slice().to_vec(),
            )
        });
        fields.bands = bands;
        fields._held = Some(held);
        Ok(fields)
    }
    fn moments<'f>(&self, fields: &'f Fields<R>) -> &'f [Complex<R>] {
        &fields.moments
    }
    fn bands(
        &self,
        spin: usize,
        k: usize,
        fields: &Fields<R>,
        hubbard: Option<&Block<R>>,
    ) -> Result<Bands<R>> {
        if hubbard.is_some()
            && !self.scf.as_ref().is_some_and(|(c, _)| {
                c.hubbard.as_ref().is_some_and(|h| h.is_active()) || c.has_sphere()
            })
        {
            return Err(Error::Unsupported(
                "crystal forces are not available for a DFT+U crystal".into(),
            ));
        }
        fields
            .bands
            .get(spin)
            .and_then(|s| s.get(k))
            .cloned()
            .ok_or_else(|| {
                Error::Unsupported(
                    "the bands of a density come from the SCF crystal (with_scf); fields built \
                     outside carry none"
                        .into(),
                )
            })
    }

    fn spin_orbit(&self) -> Result<&SpinOrbit<R>> {
        self.spin_orbit_data().map(|so| &so.operator)
    }
    fn spin_orbit_projection(&self, k: usize) -> Result<Block<R>> {
        Ok(R::from_geometry(
            self.spin_orbit_table()?.value(self.kpoint(k)?)?,
        ))
    }
    fn spin_orbit_projection_gradient(&self, k: usize) -> Result<[Block<R>; 3]> {
        Ok(self
            .spin_orbit_table()?
            .gradient(self.kpoint(k)?)?
            .map(R::from_geometry))
    }

    fn exchange_gradient(&self, state: &State<R>) -> Result<hybrid_gradient::Gradient<R>> {
        R::exchange_gradient(self, state)
    }

    fn hat_overlap(&self, fields: &Fields<R>, atom: usize, axis: usize) -> Result<Vec<Complex<R>>> {
        let axis = axis_of(axis)?;
        let all = self.hats(fields)?;
        // A channel moves with its owner alone.
        Ok(self
            .inputs
            .sites
            .channels
            .iter()
            .zip(all)
            .map(|(channel, d)| {
                if channel.0 == atom {
                    d[axis]
                } else {
                    Complex::new(R::ZERO, R::ZERO)
                }
            })
            .collect())
    }
    fn ion_overlap(&self, fields: &Fields<R>, atom: usize, axis: usize) -> Result<R> {
        let axis = axis_of(axis)?;
        self.ions(fields)?
            .get(atom)
            .map(|d| d[axis].re)
            .ok_or_else(|| invalid("crystal gradient: atom out of range"))
    }
    fn ion_energy(&self, atom: usize, axis: usize) -> Result<R> {
        let axis = axis_of(axis)?;
        if atom >= self.layout.atoms {
            return Err(invalid("crystal gradient: atom out of range"));
        }
        Ok(R::constant(self.dense_gradients()?.get(atom, axis).e_ion))
    }
    fn dense(&self, atom: usize, axis: usize) -> Result<Dense<R>> {
        let axis = axis_of(axis)?;
        if atom >= self.layout.atoms {
            return Err(invalid("crystal gradient: atom out of range"));
        }
        let channels = self.inputs.sites.channels.len();
        let item = self.dense_gradients()?.get(atom, axis);
        let linear = if let Some(v) = self.linear.get() {
            v
        } else {
            let value = short_range_ion_compensation_gradient(
                self.ctx,
                &self.inputs.sites,
                self.inputs.potentials,
            )?;
            let _ = self.linear.set(value);
            self.linear
                .get()
                .ok_or_else(|| invalid("crystal gradient: linear cache uninitialized"))?
        };
        let rounded = |z: &C64| Complex::new(R::constant(z.re), R::constant(z.im));
        Ok(Dense {
            u: matrix_at::<R>(&Matrix::from_row_slice(channels, channels, &item.u)),
            uion: item.u_ion.iter().map(rounded).collect(),
            linear: linear.iter().map(|row| rounded(&row[atom][axis])).collect(),
        })
    }
    fn constant(&self, atom: usize, axis: usize) -> Result<R> {
        let axis = axis_of(axis)?;
        let constants = if let Some(v) = self.constants.get() {
            v
        } else {
            let value = ion_constants_gradient(&self.inputs.sites)?;
            let _ = self.constants.set(value);
            self.constants
                .get()
                .ok_or_else(|| invalid("crystal gradient: constants cache uninitialized"))?
        };
        constants
            .get(atom)
            .map(|d| R::constant(d[axis]))
            .ok_or_else(|| invalid("crystal gradient: atom out of range"))
    }
    fn core_overlap(&self, fields: &Fields<R>, atom: usize, axis: usize) -> Result<R> {
        let axis = axis_of(axis)?;
        let Some(core) = self
            .inputs
            .cores
            .get(atom)
            .ok_or_else(|| invalid("crystal gradient: atom out of range"))?
        else {
            return Ok(R::ZERO);
        };
        let slope = core_gradient(
            self.ctx,
            self.inputs.grid,
            core.radius,
            core.values,
            self.inputs.sites.atoms[atom].center,
            axis,
        )?;
        mesh_dot(&self.mesh, &fields.xc, slope.as_slice())
    }
    fn core_kinetic_overlap(&self, fields: &Fields<R>, atom: usize, axis: usize) -> Result<R> {
        let axis = axis_of(axis)?;
        let (_, average) = fields.kinetic.as_ref().ok_or_else(|| {
            invalid("crystal gradient: the meta-GGA core term needs the fields' v_tau")
        })?;
        let Some(core) = self
            .inputs
            .cores
            .get(atom)
            .ok_or_else(|| invalid("crystal gradient: atom out of range"))?
        else {
            return Ok(R::ZERO);
        };
        let slope = core_kinetic_gradient::<R>(
            self.ctx,
            self.inputs.grid,
            core.radius,
            core.values,
            core.kinetic,
            self.inputs.sites.atoms[atom].center,
            axis,
        )?;
        mesh_dot(&self.mesh, average, slope.as_slice())
    }
}
