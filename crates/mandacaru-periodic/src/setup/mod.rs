//! Setup of the periodic PAW problem: the compensation shapes, the lattice sums
//! of the compact charges and the Gaussian ions, and the density-independent
//! fields. Atomic units; the inputs are plain structs, not datasets.

pub mod basis_gradient;
pub mod blocks;
pub mod dense;
pub mod electrostatics;
pub mod fields;
pub mod gradients;
pub mod images;
pub mod ions;
pub mod kmesh;
pub mod matrices;
pub mod medium;
pub mod parse;
pub mod projection_table;
pub mod provider;
pub mod pulay;
pub mod remainder;
pub mod shapes;
pub mod shells;
pub mod snapshot;
pub mod sphere_table;
pub mod spheres;
pub mod spin_orbit;
pub mod spinor_tau;
pub mod strain_grid;
pub mod strain_provider;
pub mod strain_pulay;
pub mod strain_samples;
pub mod strain_spheres;
pub mod strain_sums;
pub mod symmetry;

// Re-exports
pub use blocks::{ion_operator, multipole_blocks, overlap_operator};
pub use matrices::{kpoint_matrices, MatrixAssembly};
pub use parse::{
    create_medium_setup, create_medium_setup_directed, create_setup, create_setup_directed,
    create_setup_with_ghosts, parse_directions_json, parse_ghosts_json, parse_input_json, AtomSpec,
    SetupInput,
};
pub use provider::{Core, Inputs, Operators, SetupDerivatives};
pub use symmetry::Symmetry;

use crate::{
    input::Crystal,
    input::CrystalComponents,
    input::KPoint,
    invalid,
    ranks::{refuse_on_group, Distributed, Features, Share},
};
use mandacaru_communications::Ranks;
use mandacaru_math::{product, storage::Precision, Context, Result, SpatialGrid};
use mandacaru_paw::record::PawDataset;
use nalgebra::Matrix3;
use num_complex::Complex64;
use std::sync::Arc;

/// Retained discretizations held constant under strain differencing and analytic stress.
#[derive(Clone, Debug)]
pub struct Pins {
    pub sigma: f64,
    pub filter_cutoff: f64,
    pub grid_shape: [usize; 3],
    pub alias_operations: usize,
    pub dense_cutoff: f64,
    pub compensation_cutoff: f64,
    /// The radius of the truncated Coulomb kernel of a cluster in a box with open boundaries
    /// ([`PeriodicSetup::with_open_boundaries`]); `None` for a periodic crystal.
    pub truncation: Option<f64>,
    /// The k-points are the targets of an exact exchange built from the states of another listing
    /// of the same cell ([`PeriodicSetup::with_exchange_targets`]), so they need not form a mesh.
    pub exchange_targets: bool,
}

/// The complete recipe and geometry of a periodic PAW problem.
pub struct PeriodicSetup {
    /// Which setup this is, for the results that keep what they solved with it
    /// ([`crate::kept_bands`]): drawn once when it is built, never reused in the process.
    pub(crate) identity: crate::kept_bands::Identity,
    /// The projectors and operator blocks are in the dual basis (`projector_basis="dual"`).
    pub dual: bool,
    pub grid: SpatialGrid,
    pub lattice: Matrix3<f64>,
    pub shells: shells::Shells,
    pub projectors: Vec<spheres::Projector>,
    pub spin_orbit_projectors: Vec<spheres::Projector>,
    pub spin_orbit_couplings:
        std::collections::BTreeMap<(usize, usize), mandacaru_models::spin_orbit::Coupling>,
    pub potentials: Vec<ions::LocalPotential>,
    pub datasets: Vec<Arc<PawDataset>>,
    pub kpoints_cart: Vec<[f64; 3]>,
    pub kpoints_frac: Vec<[f64; 3]>,
    pub weights: Vec<f64>,
    pub atoms_species: Vec<usize>,
    pub centers: Vec<[f64; 3]>,
    pub channels: Vec<shapes::Channel>,
    pub symmetry: Option<Symmetry>,
    /// Why a collinear magnet with an operation that exchanges the spin channels keeps only the
    /// operations that preserve each moment, `None` when it keeps the exchanging ones or has none
    /// to decline: the setup's record of its own decision, which the run log prints.
    pub spin_flip_declined: Option<&'static str>,
    pub functional: String,
    pub precision: Precision,
    pub relativistic: bool,
    pub spins: usize,
    pub moments: Vec<f64>,
    /// The unit direction each atom's initial moment points along (`+z` for a collinear start).
    pub directions: Vec<[f64; 3]>,
    pub spinor: bool,
    pub time_reversal: bool,
    pub pins: Pins,
    pub constant: f64,
    pub sigma: f64,
    pub description: Option<crate::description::Description>,
    pub hubbard: Option<crate::hubbard::Spec>,
    pub charge: Option<f64>,
    /// Per-atom ghost flag (`true` = basis functions only, `Z = 0`, no PAW projectors or local
    /// potential).
    pub ghosts: Vec<bool>,
    /// The request this setup was created from (before its k mesh was reduced), for
    /// [`PeriodicSetup::with_geometry`]; `None` when there is none to rebuild from.
    pub recipe: Option<SetupInput>,
    /// Implicit solvation continuum model (SCCS), if enabled.
    pub solvent: Option<crate::solvation::SolventModel>,
    pub electric_field: Option<crate::electric_field::ElectricFieldSpec>,
}

impl PeriodicSetup {
    /// Whether atom `atom` is a ghost atom (`Z = 0`, basis functions only).
    pub fn is_ghost(&self, atom: usize) -> bool {
        self.ghosts.get(atom).copied().unwrap_or(false)
    }

    /// Attach or replace the implicit solvation model on this setup.
    pub fn with_solvent(mut self, solvent: Option<crate::solvation::SolventModel>) -> Self {
        self.solvent = solvent;
        self
    }
    pub fn with_electric_field(
        mut self,
        electric_field: Option<crate::electric_field::ElectricFieldSpec>,
    ) -> Self {
        self.electric_field = electric_field;
        self
    }
    /// Dataset for each atom, in atom order. Setup stores datasets by species,
    /// whereas the projector and multipole assemblers index them by atom.
    fn atom_datasets(&self) -> Result<Vec<Arc<PawDataset>>> {
        self.atoms_species
            .iter()
            .map(|&species| {
                self.datasets
                    .get(species)
                    .cloned()
                    .ok_or_else(|| invalid("atom dataset index is out of range"))
            })
            .collect()
    }

    /// Build the nonlocal and multipole operators for the setup's atoms.
    pub fn operators(&self) -> Result<Operators> {
        let datasets = self.atom_datasets()?;
        if self.dual {
            blocks::operators(&self.projectors, &datasets, &self.channels)
        } else {
            blocks::raw_operators(&self.projectors, &datasets, &self.channels)
        }
    }

    /// The one-center remainders of the plane wave `e^{-ib.(r-R_a)}` for `|b| = length` (1/Bohr),
    /// one `P x P` matrix per compensation channel, in the projector basis of the crystal
    /// ([`blocks::plane_wave_remainders`]).
    pub fn plane_wave_remainders(&self, ctx: &Context, length: f64) -> Result<Vec<pulay::Matrix>> {
        let datasets = self.atom_datasets()?;
        blocks::plane_wave_remainders(
            ctx,
            &self.projectors,
            &datasets,
            &self.channels,
            self.dual,
            length,
        )
    }

    /// Build the full [`Crystal`] structure ready for the Kohn-Sham SCF solver.
    pub fn build(&self, ctx: &Context) -> Result<Crystal> {
        self.build_share(ctx, Ranks::whole(), &Share::whole(self.kpoints_cart.len()))
    }

    /// Build the crystal of this rank of `ranks`: the matrices of the k-points the rank owns
    /// ([`Ranks::block`]) on the rank's own context, placeholders for the other ranks' points.
    /// Every rank builds from the same setup; the crystal is solved and differentiated on the
    /// same group ([`Distributed::solve_on`](crate::ranks::Distributed::solve_on),
    /// [`Response::breakdown_on`](crate::response::Response::breakdown_on)). One rank builds
    /// the whole crystal, on its context. A group of more ranks than k-points raises.
    pub fn build_on(&self, ranks: Ranks<'_>) -> Result<Distributed> {
        let ctx = ranks
            .context()
            .ok_or_else(|| invalid("a crystal built on one process takes its own context"))?;
        let points = self.kpoints_cart.len();
        if ranks.size() > points {
            return Err(invalid(format!(
                "{} ranks cannot share {points} k-points: a rank owns at least one point",
                ranks.size()
            )));
        }
        let share = Share::on(ranks, points);
        if !share.is_whole() {
            let definition = mandacaru_models::functional(&self.functional)?;
            refuse_on_group(Features {
                spinor: self.spinor,
                hubbard: self.hubbard.as_ref().is_some_and(|h| h.is_active()),
                hybrid: definition.screened_exchange.is_some(),
                meta_gga: definition.requires_tau,
                shifts: false,
            })?;
        }
        Ok(Distributed::new(self.build_share(ctx, ranks, &share)?))
    }

    /// The crystal with the k-points of `share`; the k-independent shape tables are formed by
    /// the ranks of `ranks` together.
    fn build_share(&self, ctx: &Context, ranks: Ranks<'_>, share: &Share) -> Result<Crystal> {
        let components = self.components(ctx, ranks, share)?;
        let _assembly = ctx.stage("setup assembly");
        let mut crystal = Crystal::from_components(ctx, components)?;
        crystal.share = share.clone();
        Ok(crystal)
    }

    /// The crystal in the scalar `R`: the setup is built in float64 and its components rounded
    /// once to `R` ([`CrystalComponents::narrowed`]).
    pub fn build_in<R: mandacaru_math::Real>(&self, ctx: &Context) -> Result<Crystal<R>> {
        let share = Share::whole(self.kpoints_cart.len());
        let components = self
            .components(ctx, Ranks::whole(), &share)?
            .narrowed::<R>(ctx)?;
        let _assembly = ctx.stage("setup assembly");
        let mut crystal = Crystal::from_components(ctx, components)?;
        crystal.share = share;
        Ok(crystal)
    }

    /// The float64 components of the crystal with the k-points of `share`.
    fn components(
        &self,
        ctx: &Context,
        ranks: Ranks<'_>,
        share: &Share,
    ) -> Result<CrystalComponents> {
        if !self.has_orbitals() {
            return Err(mandacaru_math::Error::Unsupported(
                "this setup has no orbital basis, so it has no orbital crystal: build its \
                 `medium_in`"
                    .into(),
            ));
        }
        self.components_with(ctx, ranks, share)
    }

    /// The projectors of a float32 setup in a raw projector basis on the dual radial functions of
    /// the datasets ([`crate::projector_carry`]); `None` at float64 and in the dual basis, which
    /// keep the projections they have.
    fn dual_projectors(&self, ctx: &Context) -> Result<Option<Vec<spheres::Projector>>> {
        if self.dual || self.precision != mandacaru_math::storage::Precision::Float32 {
            return Ok(None);
        }
        crate::projector_carry::dual_projectors(
            ctx,
            &self.datasets,
            &self.atoms_species,
            &self.projectors,
        )
        .map(Some)
    }

    /// [`Self::components`] for a setup with or without orbitals: the k points of a setup
    /// without them are records of a label and a weight.
    fn components_with(
        &self,
        ctx: &Context,
        ranks: Ranks<'_>,
        share: &Share,
    ) -> Result<CrystalComponents> {
        let m = self.shells.functions();
        let p = self.projectors.len();
        let n_ch = self.channels.len();

        // 1. Build state-independent operators
        let operators_stage = ctx.stage("setup operators");
        let datasets_by_atom = self.atom_datasets()?;
        let ops = if self.dual {
            blocks::operators(&self.projectors, &datasets_by_atom, &self.channels)?
        } else {
            blocks::raw_operators(&self.projectors, &datasets_by_atom, &self.channels)?
        };
        drop(operators_stage);

        // 2. Build k-point matrices
        let dual = self.dual_projectors(ctx)?;
        let points = if self.has_orbitals() {
            let assembly = MatrixAssembly {
                grid: &self.grid,
                shells: &self.shells,
                projectors: &self.projectors,
                potentials: &self.potentials,
                centers: &self.centers,
                lattice: &self.lattice,
                kpoints_cart: &self.kpoints_cart,
                kpoints_frac: &self.kpoints_frac,
                weights: &self.weights,
                operators: &ops,
                spin_orbit_couplings: self.spinor.then_some(&self.spin_orbit_couplings),
                spin_orbit_projectors: self.spinor.then_some(self.spin_orbit_projectors.as_slice()),
                sigma: self.sigma,
                precision: self.precision,
                dual_projectors: dual.as_deref(),
            };
            matrices::kpoint_matrices_for(ctx, &assembly, share)?
        } else {
            (0..self.kpoints_cart.len())
                .map(|k| {
                    KPoint::elsewhere(
                        ctx,
                        self.precision,
                        (self.kpoints_cart[k], self.kpoints_frac[k], self.weights[k]),
                    )
                })
                .collect::<Result<Vec<_>>>()?
        };

        // 3. Compensation multipole blocks
        // Reuse the operators already assembled for the k-point matrices.
        let electrostatics_stage = ctx.stage("setup electrostatics");
        let blocks = blocks::store_multipole_blocks(ctx, &ops.blocks, p)?;
        drop(ops);

        // 4. Sites and Shapes
        let atoms: Vec<shapes::Atom> = self
            .centers
            .iter()
            .zip(&self.atoms_species)
            .enumerate()
            .map(|(i, (&center, &sp))| {
                let ds = &self.datasets[sp];
                shapes::Atom {
                    center,
                    charge: if self.is_ghost(i) {
                        0.0
                    } else {
                        ds.valence_charge
                    },
                    compensation_radius: ds.compensation_radius,
                }
            })
            .collect();

        let sites = shapes::Sites {
            atoms: &atoms,
            channels: &self.channels,
            lattice: self.lattice,
            sigma: self.sigma,
        };

        let q_max = electrostatics::max_wavenumber(ctx, &self.grid)?;
        let shapes = shapes::Shapes::new_on(ranks, ctx, &sites, q_max)?;

        // 5. Electrostatic fields
        let kernel = electrostatics::kernel_of(ctx, &self.grid, self.pins.truncation)?;
        let ion = electrostatics::ion_charge(ctx, &self.grid, &sites)?;
        let hats = electrostatics::hats_samples(ctx, &self.grid, &shapes, &sites, self.precision)?;
        let hats = {
            let elem_bytes = if self.precision == Precision::Float32 {
                8
            } else {
                16
            };
            if ctx.offloads(product(&[n_ch, self.grid.index.points(), elem_bytes])?) {
                hats.into_archived(ctx)?
            } else {
                hats
            }
        };
        let couplings_stage = ctx.stage("setup couplings");
        let couplings = electrostatics::couplings_of(
            ctx,
            &shapes,
            &sites,
            self.pins.dense_cutoff,
            self.pins.truncation,
        )?;
        drop(couplings_stage);
        let u = couplings.u;
        let uion = couplings.u_ion;
        let eion = couplings.e_ion;
        drop(electrostatics_stage);

        let fields_stage = ctx.stage("setup fields");
        let valence_sum: f64 = self
            .atoms_species
            .iter()
            .enumerate()
            .filter(|&(i, _)| !self.is_ghost(i))
            .map(|(_, &s)| self.datasets[s].valence_charge)
            .sum();
        let charge = self.charge.unwrap_or(0.0);
        if !charge.is_finite() {
            return Err(invalid("charged crystal requires a finite cell charge"));
        }
        let electrons = valence_sum - charge;
        if electrons <= 0.0 {
            return Err(invalid("charged crystal must have positive electron count"));
        }

        // 6. Ions terms (include the G = 0 neutralizing-jellium / Gaussian-ion background shift
        // `-reference * Q_net` so total energies and stresses of charged cells remain independent
        // of the ion-split width `sigma` while neutral cells `Q_net == 0` are untouched).
        // A cluster in a box has no such shift: the truncated kernel is the open-space one, whose
        // potential is zero at infinity, so the levels are measured from the vacuum.
        let reference = if self.pins.truncation.is_some() {
            0.0
        } else {
            fields::reference(&sites)
        };
        let ion_constant = ions::ion_constants(&sites)? - reference * charge;
        let linear_vec = ions::linear(ctx, &sites, &self.potentials)?;
        let mut linear = ctx.allocate::<Complex64>(linear_vec.len())?;
        linear.as_mut_slice().copy_from_slice(&linear_vec);

        // 7. Density-independent fields
        let species_tables: Vec<fields::Tables<'_>> = self
            .datasets
            .iter()
            .map(|ds| {
                Ok(fields::Tables {
                    radius: ds.r.as_slice(),
                    valence_density: ds.valence_density.as_slice(),
                    core: fields::core_table(
                        ds.nlcc.applied,
                        ds.nlcc.source.as_deref().unwrap_or(""),
                        ds.smooth_core_density.as_slice(),
                    )?,
                    core_tau: ds.smooth_core_tau.as_ref().map(|t| t.as_slice()),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let placed_atoms: Vec<fields::Placed> = self
            .centers
            .iter()
            .zip(&self.atoms_species)
            .enumerate()
            .filter(|&(i, _)| !self.is_ghost(i))
            .map(|(_, (&center, &species))| fields::Placed { species, center })
            .collect();

        let core = fields::core(ctx, &self.grid, &species_tables, &placed_atoms, false)?;
        let definition = mandacaru_models::functional(&self.functional)?;
        let core_tau = if definition.requires_tau {
            Some(fields::core(
                ctx,
                &self.grid,
                &species_tables,
                &placed_atoms,
                true,
            )?)
        } else {
            None
        };

        let initial = fields::initial_density(ctx, &self.grid, &species_tables, &placed_atoms)?;
        let charges: Vec<f64> = self
            .atoms_species
            .iter()
            .enumerate()
            .filter(|&(i, _)| !self.is_ghost(i))
            .map(|(_, &s)| self.datasets[s].valence_charge)
            .collect();
        let real_moments: Vec<f64> = self
            .moments
            .iter()
            .enumerate()
            .filter(|&(i, _)| !self.is_ghost(i))
            .map(|(_, &m)| m)
            .collect();
        let magnetization = |moments: &[f64]| {
            fields::initial_magnetization(
                ctx,
                &self.grid,
                &species_tables,
                &placed_atoms,
                &charges,
                moments,
            )
        };
        let initial_m = if self.spinor {
            // `m_x, m_y, m_z` as three blocks: each atom's moment along its own direction.
            let n = self.grid.index.points();
            let mut vector = ctx.allocate::<f64>(product(&[3, n])?)?;
            for axis in 0..3 {
                let along: Vec<f64> = self
                    .moments
                    .iter()
                    .zip(&self.directions)
                    .enumerate()
                    .filter(|&(i, _)| !self.is_ghost(i))
                    .map(|(_, (&m, d))| m * d[axis])
                    .collect();
                let field = magnetization(&along)?;
                vector.as_mut_slice()[axis * n..(axis + 1) * n].copy_from_slice(field.as_slice());
            }
            vector
        } else {
            magnetization(&real_moments)?
        };

        let comp_charges: Vec<f64> = self
            .atoms_species
            .iter()
            .enumerate()
            .map(|(i, &s)| {
                if self.is_ghost(i) {
                    0.0
                } else {
                    self.datasets[s].compensation_charge
                }
            })
            .collect();
        let init_q_vec = fields::initial_charges(&sites, &comp_charges)?;
        let mut initial_q = ctx.allocate::<Complex64>(init_q_vec.len())?;
        initial_q.as_mut_slice().copy_from_slice(&init_q_vec);

        let kerker = fields::kerker(ctx, &self.grid)?;
        let phase = fields::phase(ctx, &self.grid)?;
        let xc_wave = mandacaru_math::reciprocal::symmetric_wavevectors(ctx, &self.grid)?;

        // The core offset belongs to the dataset's own functional and
        // exchange convention, which may differ from the requested functional.
        let mut constants = vec![None; self.datasets.len()];
        let mut total_constant = 0.;
        for (i, &species) in self.atoms_species.iter().enumerate() {
            if self.is_ghost(i) {
                continue;
            }
            let value = match constants[species] {
                Some(c) => c,
                None => {
                    let ds = &self.datasets[species];
                    let table = &species_tables[species];
                    let xc = if ds.xc.is_empty() { "lda" } else { &ds.xc };
                    let c = fields::species_constant(
                        ctx,
                        ds.one_center_energy,
                        table.radius,
                        table.valence_density,
                        table.core,
                        xc,
                        ds.relativistic_exchange,
                    )?;
                    constants[species] = Some(c);
                    c
                }
            };
            total_constant += value;
        }

        drop(fields_stage);

        // 8. Symmetry
        let maps_stage = ctx.stage("setup symmetry maps");
        let qsym = if let Some(ref sym) = self.symmetry {
            sym.qsym(ctx, &self.channels)?
        } else {
            let mut eye = ctx.allocate::<Complex64>(product(&[n_ch, n_ch])?)?;
            let slice = eye.as_mut_slice();
            slice.fill(Complex64::new(0., 0.));
            for i in 0..n_ch {
                slice[i * n_ch + i] = Complex64::new(1., 0.);
            }
            eye
        };

        let mut permutations = Vec::new();
        if let Some(ref sym) = self.symmetry {
            permutations.reserve_exact(sym.len());
            for op in 0..sym.len() {
                permutations.push(sym.node_map(op)?);
            }
        }
        drop(maps_stage);

        // The PAW spheres of a screened hybrid, built here from the same datasets, centers and
        // moment blocks as the crystal (the `sites` block a snapshot carries holds exactly these).
        let hybrid = match definition.screened_exchange {
            Some(range) => {
                if !self.pins.exchange_targets {
                    crate::input::hybrid_needs_a_complete_mesh(&points, permutations.len())?;
                }
                let description = self.description.as_ref().ok_or_else(|| {
                    invalid("a hybrid crystal needs the description of its PAW spheres")
                })?;
                let sites = serde_json::json!({
                    "centers": self.centers,
                    "projector_basis": description.projector_basis,
                    "datasets": description.datasets.iter()
                        .map(|(file, digest)| serde_json::json!({"file": file, "content_sha256": digest}))
                        .collect::<Vec<_>>(),
                });
                Some(crate::hybrid_setup::Hybrid::parse(
                    ctx,
                    &self.grid,
                    (p, &self.channels, blocks.as_slice()),
                    &sites,
                    range,
                    (self.spinor, self.time_reversal),
                )?)
            }
            None => None,
        };

        let components = CrystalComponents {
            grid: self.grid.clone(),
            m,
            p,
            channels: n_ch,
            points,
            blocks,
            core,
            core_tau,
            precision: self.precision,
            initial,
            initial_m,
            initial_q,
            kernel,
            xc_wave,
            phase,
            kerker,
            ion,
            hats,
            u,
            uion,
            linear,
            eion,
            ion_constant,
            constant: total_constant,
            reference,
            electrons,
            spins: self.spins,
            spinor: self.spinor,
            time_reversal: self.time_reversal,
            functional: self.functional.clone(),
            relativistic: self.relativistic,
            permutations,
            spin_flip: self
                .symmetry
                .as_ref()
                .and_then(|sym| sym.spin_flips())
                .map(<[bool]>::to_vec),
            qsym,
            hubbard: self.hubbard.clone(),
            hybrid,
            description: if let Some(ref d) = self.description {
                Some(d.try_clone(ctx)?)
            } else {
                None
            },
            // Forces and stress are rebuilt from `description`. Their parity with the frozen
            // references of the deleted Python build is pinned by
            // `test/migration/test_native_periodic_response.py` and `tests/setup_matrices.rs`.
            description_unavailable: None,
            solvent: self.solvent.clone(),
            electric_field: self.electric_field.clone(),
        };

        Ok(components)
    }

    /// The Cartesian wave vectors (1/Bohr) of fractional ones, `k = 2 pi L^-T f`: the vectors
    /// [`PeriodicSetup::matrices_at`] builds its blocks at.
    pub fn cartesian_kpoints(&self, fractional_k: &[[f64; 3]]) -> Result<Vec<[f64; 3]>> {
        let inv_lattice = self
            .lattice
            .try_inverse()
            .ok_or_else(|| invalid("singular crystal lattice matrix"))?;
        let rec_lattice = 2.0 * std::f64::consts::PI * inv_lattice.transpose();

        let mut cart = Vec::with_capacity(fractional_k.len());
        for f in fractional_k {
            let f_vec = nalgebra::Vector3::new(f[0], f[1], f[2]);
            let k = rec_lattice * f_vec;
            cart.push([k[0], k[1], k[2]]);
        }
        Ok(cart)
    }

    /// Compute k-point matrices at arbitrary fractional k-points (off-mesh band structures).
    pub fn matrices_at(
        &self,
        ctx: &Context,
        fractional_k: &[[f64; 3]],
        weights: &[f64],
    ) -> Result<Vec<KPoint>> {
        let cart = self.cartesian_kpoints(fractional_k)?;

        let ops = self.operators()?;
        let dual = self.dual_projectors(ctx)?;

        let assembly = MatrixAssembly {
            grid: &self.grid,
            shells: &self.shells,
            projectors: &self.projectors,
            potentials: &self.potentials,
            centers: &self.centers,
            lattice: &self.lattice,
            kpoints_cart: &cart,
            kpoints_frac: fractional_k,
            weights,
            operators: &ops,
            spin_orbit_couplings: self.spinor.then_some(&self.spin_orbit_couplings),
            spin_orbit_projectors: self.spinor.then_some(self.spin_orbit_projectors.as_slice()),
            sigma: self.sigma,
            precision: self.precision,
            dual_projectors: dual.as_deref(),
        };

        matrices::kpoint_matrices(ctx, &assembly)
    }

    /// Strain the crystal cell with pinned discretizations held constant ([`Pins`]).
    pub fn with_cell(&self, _ctx: &Context, new_lattice: &Matrix3<f64>) -> Result<Self> {
        let shape = self.pins.grid_shape;
        let mut step = [0.; 9];
        for row in 0..3 {
            for col in 0..3 {
                step[row * 3 + col] = new_lattice[(row, col)] / shape[col] as f64;
            }
        }
        let grid = SpatialGrid::new(shape, [0.; 3], step, true)?;

        // Recompute Cartesian centers from fractional positions
        let inv_old = self
            .lattice
            .try_inverse()
            .ok_or_else(|| invalid("singular lattice"))?;
        let mut new_centers = Vec::with_capacity(self.centers.len());
        for c in &self.centers {
            let old_v = nalgebra::Vector3::new(c[0], c[1], c[2]);
            let frac = inv_old * old_v;
            let new_v = new_lattice * frac;
            new_centers.push([new_v[0], new_v[1], new_v[2]]);
        }

        // Recompute Cartesian k-points from fractional k-points
        let inv_new = new_lattice
            .try_inverse()
            .ok_or_else(|| invalid("singular new lattice"))?;
        let rec_new = 2.0 * std::f64::consts::PI * inv_new.transpose();
        let mut new_kpoints_cart = Vec::with_capacity(self.kpoints_frac.len());
        for f in &self.kpoints_frac {
            let f_vec = nalgebra::Vector3::new(f[0], f[1], f[2]);
            let k = rec_new * f_vec;
            new_kpoints_cart.push([k[0], k[1], k[2]]);
        }

        // Update shells with new centers
        let mut new_shells_vec = Vec::new();
        for s in self.shells.shells() {
            let atom_idx = self
                .centers
                .iter()
                .position(|&c| {
                    (nalgebra::Vector3::from(c) - nalgebra::Vector3::from(s.center)).norm() < 1e-6
                })
                .unwrap_or(0);
            new_shells_vec.push(shells::Shell {
                center: new_centers[atom_idx],
                l: s.l,
                ms: s.ms.clone(),
                rows: s.rows.clone(),
                radial: s.radial.clone(),
            });
        }
        let shells = shells::Shells::new(new_shells_vec)?;

        // Update projectors with new centers
        let mut projectors = Vec::with_capacity(self.projectors.len());
        for p in &self.projectors {
            let mut p_new = p.clone();
            p_new.center = new_centers[p.atom];
            projectors.push(p_new);
        }
        let spin_orbit_projectors = self
            .spin_orbit_projectors
            .iter()
            .map(|p| {
                let mut moved = p.clone();
                moved.center = new_centers[p.atom];
                moved
            })
            .collect();

        let potentials = self
            .potentials
            .iter()
            .map(|p| p.clone_with(_ctx))
            .collect::<Result<Vec<_>>>()?;

        let description = if let Some(ref d) = self.description {
            let mut d_new = d.try_clone(_ctx)?;
            d_new.centers = new_centers.clone();
            Some(d_new)
        } else {
            None
        };

        // Another geometry is another setup: its own identity, not the copied one's.
        Ok(Self {
            identity: crate::kept_bands::Identity::fresh(),
            dual: self.dual,
            grid,
            lattice: *new_lattice,
            shells,
            projectors,
            spin_orbit_projectors,
            spin_orbit_couplings: self.spin_orbit_couplings.clone(),
            potentials,
            datasets: self.datasets.clone(),
            kpoints_cart: new_kpoints_cart,
            kpoints_frac: self.kpoints_frac.clone(),
            weights: self.weights.clone(),
            atoms_species: self.atoms_species.clone(),
            centers: new_centers,
            channels: self.channels.clone(),
            symmetry: self.symmetry.clone(),
            spin_flip_declined: self.spin_flip_declined,
            functional: self.functional.clone(),
            precision: self.precision,
            relativistic: self.relativistic,
            spins: self.spins,
            moments: self.moments.clone(),
            directions: self.directions.clone(),
            spinor: self.spinor,
            time_reversal: self.time_reversal,
            pins: self.pins.clone(),
            constant: self.constant,
            sigma: self.pins.sigma,
            description,
            hubbard: self.hubbard.clone(),
            charge: self.charge,
            ghosts: self.ghosts.clone(),
            recipe: self.recipe.clone().map(|mut recipe| {
                recipe.lattice = *new_lattice;
                recipe
            }),
            solvent: self.solvent.clone(),
            electric_field: self.electric_field.clone(),
        })
    }

    /// The same recipe on another geometry: the cell `lattice` (columns, Bohr) and the atoms'
    /// `fractional` coordinates, with this setup's discretization held (the grid shape, the filter
    /// cutoff and the ion width of its [`Pins`]). The symmetry group and the k reduction are those
    /// of the new geometry: a displaced atom or a strained cell keeps only the operations it has.
    pub fn with_geometry(
        &self,
        ctx: &Context,
        lattice: &Matrix3<f64>,
        fractional: &[[f64; 3]],
    ) -> Result<Self> {
        let mut input = self.recipe.clone().ok_or_else(|| {
            mandacaru_math::Error::Unsupported(
                "this setup holds no request to rebuild another geometry from".into(),
            )
        })?;
        if fractional.len() != input.atoms.len() {
            return Err(invalid("one fractional position per atom of the setup"));
        }
        input.lattice = *lattice;
        for (atom, position) in input.atoms.iter_mut().zip(fractional) {
            atom.fractional = *position;
        }
        input.grid_shape = self.pins.grid_shape;
        input.filter_cutoff = Some(self.pins.filter_cutoff);
        input.sigma = Some(self.pins.sigma);
        create_setup_with_ghosts(
            ctx,
            input,
            self.directions.clone(),
            self.ghosts.clone(),
            self.datasets.clone(),
        )
    }

    /// [`PeriodicSetup::with_geometry`] on this cell: the atoms moved to `fractional`.
    pub fn with_positions(&self, ctx: &Context, fractional: &[[f64; 3]]) -> Result<Self> {
        self.with_geometry(ctx, &self.lattice, fractional)
    }

    /// This recipe and geometry at the explicit fractional k-points `kpoints` with `weights`, its
    /// discretization held (as [`PeriodicSetup::with_geometry`]) and no symmetry operation (a
    /// density of these points is not averaged over a group): the crystal of a PAW-LCAO
    /// supercell's mesh, whose engines the supercell's force contracts.
    pub fn with_kpoints(
        &self,
        ctx: &Context,
        kpoints: &[[f64; 3]],
        weights: &[f64],
    ) -> Result<Self> {
        let mut input = self.recipe.clone().ok_or_else(|| {
            mandacaru_math::Error::Unsupported(
                "this setup holds no request to rebuild at other k-points from".into(),
            )
        })?;
        input.mesh = None;
        input.kpoints_frac = kpoints.to_vec();
        input.weights = weights.to_vec();
        input.symmetry = false;
        // The points are listed as given: there is no mesh to pair `k` with `-k` on.
        input.collinear.time_reversal = false;
        input.grid_shape = self.pins.grid_shape;
        input.filter_cutoff = Some(self.pins.filter_cutoff);
        input.sigma = Some(self.pins.sigma);
        create_setup_with_ghosts(
            ctx,
            input,
            self.directions.clone(),
            self.ghosts.clone(),
            self.datasets.clone(),
        )
    }

    /// The fractional coordinates of the atoms in this cell.
    pub fn fractional(&self) -> Result<Vec<[f64; 3]>> {
        let inverse = self
            .lattice
            .try_inverse()
            .ok_or_else(|| invalid("singular lattice"))?;
        Ok(self
            .centers
            .iter()
            .map(|c| {
                let s = inverse * nalgebra::Vector3::from(*c);
                [s[0], s[1], s[2]]
            })
            .collect())
    }
}
