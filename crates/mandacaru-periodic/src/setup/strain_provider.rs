//! The Rust setup as a strain provider of the crystal stress
//! ([`crate::stress_terms::Strain`]).
//!
//! Everything that depends on the cell and not on the converged state is implemented here from the
//! finished strain pieces of the setup: the weighted Bloch tangents ([`super::strain_samples`])
//! and the grid forms built on them ([`super::strain_pulay`]), the sphere derivatives
//! ([`super::strain_spheres`]), the grid arrays ([`super::strain_grid`]) and the dense sums
//! ([`super::strain_sums`]). The inputs are the force provider's ([`super::provider::Inputs`],
//! [`super::provider::Operators`]); the output-density data a strain term reads beyond the
//! potentials ([`StrainFields`]: the reciprocal density, the xc energy and, for a GGA, the
//! gradients and the flux) are handed in by the caller, who owns the state (a real SCF crystal
//! fills them from its state; a test builds them from a density it holds).
//!
//! A spinor crystal (`Layout::request.spinor`, described by the SCALAR `M` functions and `P`
//! projectors) is presented in the doubled frame of the force engine (`spinor`, a child module):
//! `2M`, `2P`, `I2 x (.)` operators, projections and matrix tangents, the Pauli sum of the local
//! term's channel tangents, and the spin-orbit union-projector term of
//! [`StrainSetup::with_spin_orbit`].
//!
//! The dense sums run over the ball `|G| <= dense_cutoff` of the REFERENCE cell, or over a
//! caller-supplied list of reciprocal vectors ([`StrainSetup::with_dense_vectors`], the pinned
//! integer triples at the reference cell): the derivative of a
//! re-enumerated list would add a jump that is not a derivative.
mod matrix;
mod spinor;

use super::{
    electrostatics::{hats, ion_charge},
    gradients::ion_constants_strain,
    projection_table::{Formation, ProjectionTable, SetupTables},
    provider::{Inputs, Operators},
    pulay::{mesh_dot, Matrix, Mesh},
    shapes::visit_lattice,
    strain_grid::{core_strain, hats_strain, ions_strain, kernel_strain, VOIGT},
    strain_spheres::linear_strain,
    strain_sums::CouplingsStrainSum,
};
use crate::{
    gradient::matrix_at, gradient::Layout, gradient::Matrix as Block, gradient::SpinOrbit,
    gradient::Term, invalid, point_group::PointGroup, real::PeriodicReal,
    stress_terms::electrostatic, stress_terms::electrostatic::Grid,
    stress_terms::electrostatic::Hartree, stress_terms::xc, stress_terms::Dense,
    stress_terms::Direction, stress_terms::Directions, stress_terms::SpinMatrices,
    stress_terms::Strain, stress_terms::Tensor,
};
use mandacaru_communications::Ranks;
use mandacaru_math::{Context, Real, Result, C64};
use mandacaru_models as models;
use num_complex::Complex;
use std::sync::Arc;

/// The output-density data of the xc strain terms.
#[derive(Clone, Debug)]
pub struct XcFields<R: Real = f64> {
    /// `E_xc[rho + rho_core]` of the output density (Hartree).
    pub energy: R,
    /// The spin-averaged xc potential `(v_up + v_dn) / 2` per node (what the partial core sees).
    pub potential: Vec<R>,
    /// `partial_c n_s` for the two rotated spin channels, `(6, n)` with row `3 s + c`; `None` for
    /// a local functional.
    pub gradients: Option<Vec<R>>,
    /// `d f / d (partial_c n_s)`, the same layout; `None` for a local functional.
    pub flux: Option<Vec<R>>,
    /// X-6, `dE_nl / d eps_ab` of the rVV10 kernel's wave numbers at the output density
    /// (`nonlocal::strain`); `Some` exactly for a functional with the rVV10 correction.
    pub nonlocal: Option<[[R; 3]; 3]>,
}

/// The fields of one output density as the strain terms read them.
#[derive(Clone, Debug)]
pub struct StrainFields<R: Real = f64> {
    /// The potential the basis sees in spin channel `s` (`v_ee + v_xc`) per node.
    pub local: Vec<Vec<R>>,
    /// The channel potentials `m_a`.
    pub moments: Vec<Complex<R>>,
    /// `K rho_G^* / Omega`.
    pub weights: Vec<Complex<R>>,
    /// `rho_G = dv sum_i rho_i e^{-iG.r_i}` (the spin sum), per node of the reciprocal set.
    pub density: Vec<Complex<R>>,
    pub xc: XcFields<R>,
    /// A meta-GGA's `v_tau`, one block per spin channel (per Pauli channel for a spinor), and its
    /// spin average, the potential the partial core's kinetic density is differentiated against
    /// (X-5). `None` for every other functional.
    pub kinetic: Option<(Vec<Vec<R>>, Vec<R>)>,
}

/// The strain provider, differentiating a crystal solved in `R` (the setup tables and the sphere
/// and lattice sums are float64 geometry, rounded once into `R` where the contraction reads them).
pub struct StrainSetup<'a, R: PeriodicReal = f64> {
    ctx: &'a Context,
    inputs: Inputs<'a>,
    /// The layout the contraction reads: the scalar one, or its doubled frame for a spinor.
    layout: Layout,
    /// The number of basis functions of one spin block (`layout.m` is `2M` for a spinor).
    functions: usize,
    operators: Operators<R>,
    spin_orbit: Option<spinor::SpinOrbitData<'a, R>>,
    mesh: Mesh,
    dense_vectors: Option<Vec<[f64; 3]>>,
    /// The strain directions of the contraction: the invariant basis of the operations of a
    /// symmetry-reduced mesh (six symmetric tensors without).
    directions: Directions,
    /// The image-resolved projections, shared with the force provider of the same setup.
    projections: Arc<SetupTables>,
    /// Net cell charge `sum Z_A - N_e` (`0` for neutral crystals) for the `-reference * Q_net`
    /// neutralizing-background strain derivative `+reference * Q_net delta_ab`.
    net_charge: f64,
}

impl<'a, R: PeriodicReal> StrainSetup<'a, R> {
    pub fn new(
        ctx: &'a Context,
        inputs: Inputs<'a>,
        layout: Layout,
        operators: Operators<R>,
    ) -> Result<Self> {
        let atoms = inputs.sites.atoms.len();
        let p = inputs.projectors.len();
        let consistent = layout.atoms == atoms
            && layout.m == inputs.shells.functions()
            && layout.p == p
            && layout.weights.len() == inputs.kpoints.len()
            && inputs.potentials.len() == atoms
            && inputs.cores.len() == atoms
            && operators.blocks.len() == inputs.sites.channels.len()
            && operators.augmentation.shape() == (p, p)
            && operators.ion_operator.shape() == (p, p)
            && operators.blocks.iter().all(|b| b.shape() == (p, p))
            && inputs.projectors.iter().all(|q| q.atom < atoms);
        if !consistent {
            return Err(invalid(
                "crystal stress: the layout, the operators and the setup disagree",
            ));
        }
        let functions = layout.m;
        let (layout, operators) = spinor::frame_of(layout, operators)?;
        Ok(Self {
            ctx,
            mesh: Mesh::new(ctx, inputs.grid)?,
            inputs,
            layout,
            functions,
            operators,
            spin_orbit: None,
            dense_vectors: None,
            directions: Directions::invariant(None)?,
            projections: Arc::new(SetupTables::new()),
            net_charge: 0.0,
        })
    }

    /// Sets the net cell charge `sum Z_A - N_e` for neutralizing-jellium background stress.
    pub fn with_net_charge(mut self, net_charge: f64) -> Self {
        self.net_charge = net_charge;
        self
    }

    /// Contracts along the strain directions invariant under the operations a symmetry-reduced
    /// mesh was built with; without operations, along the six symmetric tensors.
    pub fn with_point_group(mut self, group: Option<PointGroup>) -> Result<Self> {
        self.set_point_group(group)?;
        Ok(self)
    }

    /// The same, in place (the controls of the symmetrizer replace the crystal's own group).
    #[doc(hidden)]
    pub fn set_point_group(&mut self, group: Option<PointGroup>) -> Result<()> {
        self.directions = Directions::invariant(group.as_ref())?;
        Ok(())
    }

    /// Contracts along these directions ([`Directions::all_entries`] for the nine entries of
    /// `g_ab`, the finite-difference tests' and the torque diagnostic's).
    #[doc(hidden)]
    pub fn set_directions(&mut self, directions: Directions) {
        self.directions = directions;
    }

    /// Reads the projections from `cache`, which the force provider of the same setup shares.
    pub fn with_projections(mut self, cache: Arc<SetupTables>) -> Self {
        self.projections = cache;
        self
    }

    fn projection_table(&self) -> Result<&ProjectionTable> {
        self.projection_table_as(Formation::Lazy)
    }

    fn projection_table_as(&self, formation: Formation<'_>) -> Result<&ProjectionTable> {
        self.projections.scalar_as(
            formation,
            self.ctx,
            self.inputs.shells,
            self.lattice(),
            self.inputs.projectors,
        )
    }

    /// Sums the dense sums over these reciprocal vectors (Cartesian, at the reference cell)
    /// instead of the ball of the reference cell.
    pub fn with_dense_vectors(mut self, vectors: Vec<[f64; 3]>) -> Self {
        self.dense_vectors = Some(vectors);
        self
    }

    fn kpoint(&self, k: usize) -> Result<[f64; 3]> {
        self.inputs
            .kpoints
            .get(k)
            .copied()
            .ok_or_else(|| invalid("crystal stress: k-point out of range"))
    }

    fn lattice(&self) -> &nalgebra::Matrix3<f64> {
        &self.inputs.sites.lattice
    }

    fn check_fields(&self, fields: &StrainFields<R>) -> Result<()> {
        let n = self.mesh.len();
        let channels = if self.layout.request.spinor {
            matches!(fields.local.len(), 1 | 4)
        } else {
            fields.local.len() == self.layout.spins
        };
        let fine = channels
            && fields.local.iter().all(|v| v.len() == n)
            && fields.weights.len() == n
            && fields.density.len() == n
            && fields.xc.potential.len() == n
            && fields.moments.len() == self.inputs.sites.channels.len()
            && fields.kinetic.as_ref().is_none_or(|(blocks, average)| {
                blocks.len() == fields.local.len()
                    && blocks.iter().all(|v| v.len() == n)
                    && average.len() == n
            });
        if fine {
            Ok(())
        } else {
            Err(invalid(
                "crystal stress: the fields need one value per mesh node and one moment per channel",
            ))
        }
    }
}

fn collect<T>(f: impl Fn(usize, usize) -> T) -> Tensor<T> {
    std::array::from_fn(|a| std::array::from_fn(|b| f(a, b)))
}

impl<R: PeriodicReal> Strain<R> for StrainSetup<'_, R> {
    type Fields = StrainFields<R>;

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
    fn directions(&self) -> &Directions {
        &self.directions
    }
    fn lane_bytes(&self, terms: usize) -> Result<usize> {
        // The kinetic ket (one array of the mesh and the basis) and, for the streamed block, the
        // Bloch sums, one tangent and the contracted kets of every form (an overlap, a potential or
        // a kinetic form per spin channel).
        let forms = 2 * self.layout.spins.max(1) * terms.max(1) + 6;
        let block = super::pulay::block_len(self.functions, self.mesh.len(), forms);
        let element = std::mem::size_of::<Complex<R>>();
        mandacaru_math::product(&[self.functions, self.mesh.len(), element])?
            .checked_add(mandacaru_math::product(&[
                self.functions,
                block,
                element,
                forms,
            ])?)
            .ok_or(mandacaru_math::Error::Overflow)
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
    fn volume(&self) -> f64 {
        self.mesh.volume
    }

    fn projection(&self, k: usize) -> Result<Block<R>> {
        Ok(self.frame(self.projection_table()?.value(self.kpoint(k)?)?))
    }

    fn projection_strain(&self, k: usize, directions: &[Direction]) -> Result<Vec<Block<R>>> {
        Ok(self
            .projection_table()?
            .strain(self.kpoint(k)?, directions)?
            .into_iter()
            .map(|dc| self.frame(dc))
            .collect())
    }

    fn matrix_strain(
        &self,
        k: usize,
        fields: &StrainFields<R>,
        matrices: &[SpinMatrices<R>],
        terms: &[Term],
        directions: &[Direction],
    ) -> Result<Vec<Vec<Vec<R>>>> {
        self.matrix_terms(k, fields, matrices, terms, directions)
    }

    fn moments<'f>(&self, fields: &'f StrainFields<R>) -> &'f [Complex<R>] {
        &fields.moments
    }

    fn hartree(&self, fields: &StrainFields<R>, q: &[Complex<R>]) -> Result<Hartree<R>> {
        self.check_fields(fields)?;
        let (ctx, grid, sites) = (self.ctx, self.inputs.grid, &self.inputs.sites);
        let (shapes, n) = (self.inputs.shapes, self.mesh.len());
        if q.len() != sites.channels.len() {
            return Err(invalid("crystal stress: one moment per channel"));
        }
        let table = hats(ctx, grid, shapes, sites)?;
        let ion = ion_charge(ctx, grid, sites)?;
        // The ion charges and the hat functions are float64 geometry tables, rounded once.
        let round = |z: &C64| Complex::new(R::constant(z.re), R::constant(z.im));
        let mut charge = ctx.allocate::<Complex<R>>(n)?;
        for (j, to) in charge.as_mut_slice().iter_mut().enumerate() {
            *to = round(&ion.as_slice()[j])
                + q.iter()
                    .enumerate()
                    .map(|(a, qa)| *qa * round(&table.as_slice()[a * n + j]))
                    .sum::<Complex<R>>();
        }
        electrostatic::hartree(&Grid {
            volume: self.mesh.volume,
            density: &fields.density,
            weights: &fields.weights,
            charge,
            kernel: kernel_strain::<R>(ctx, grid)?,
            hats: hats_strain(ctx, grid, shapes, sites, q)?,
            ions: ions_strain::<R>(ctx, grid, sites)?,
        })
    }

    fn dense(&self) -> Result<Dense<R>> {
        let (ctx, sites, shapes) = (self.ctx, &self.inputs.sites, self.inputs.shapes);
        let sums = match &self.dense_vectors {
            Some(vectors) => {
                let mut sum = CouplingsStrainSum::new(ctx, shapes, sites)?;
                for chunk in vectors.chunks(sum.block()) {
                    sum.add(chunk)?;
                }
                sum.finish()
            }
            None => {
                // The ball of the reference cell, enumerated as `couplings` does.
                let mut sum = CouplingsStrainSum::new(ctx, shapes, sites)?;
                let block = sum.block();
                visit_lattice(
                    &sites.reciprocal()?,
                    self.inputs.dense_cutoff,
                    true,
                    block,
                    &mut |vectors| sum.add(vectors),
                )?;
                sum.finish()
            }
        };
        let c = sites.channels.len();
        let linear = linear_strain(ctx, sites, self.inputs.potentials)?;
        let round = |z: &C64| Complex::new(R::constant(z.re), R::constant(z.im));
        Ok(Dense {
            u: collect(|a, b| matrix_at::<R>(&Matrix::from_row_slice(c, c, sums.u(a, b)))),
            u_ion: collect(|a, b| sums.u_ion(a, b).iter().map(round).collect()),
            linear: collect(|a, b| linear.iter().map(|channel| round(&channel[a][b])).collect()),
            e_ion: collect(|a, b| R::constant(sums.e_ion[a][b])),
        })
    }

    fn constants(&self) -> Result<Tensor<R>> {
        let mut out = ion_constants_strain(&self.inputs.sites)?;
        if self.net_charge != 0.0 {
            let diag = self.layout.reference * self.net_charge;
            for a in 0..3 {
                out[a][a] += diag;
            }
        }
        Ok(collect(|a, b| R::constant(out[a][b])))
    }

    fn spin_orbit(&self) -> Result<&SpinOrbit<R>> {
        Ok(&self.spin_orbit_data()?.operator)
    }

    fn spin_orbit_projection(&self, k: usize) -> Result<Block<R>> {
        Ok(R::from_geometry(
            self.spin_orbit_table()?.value(self.kpoint(k)?)?,
        ))
    }

    fn spin_orbit_strain(&self, k: usize, directions: &[Direction]) -> Result<Vec<Block<R>>> {
        Ok(self
            .spin_orbit_table()?
            .strain(self.kpoint(k)?, directions)?
            .into_iter()
            .map(R::from_geometry)
            .collect())
    }

    fn xc(&self, fields: &StrainFields<R>) -> Result<xc::Terms<R>> {
        self.check_fields(fields)?;
        // A gradient functional without its gradients and flux would give a silently zero term.
        let definition = models::functional(&self.layout.request.functional)?;
        let gga = definition.semilocal.gradient();
        if definition.requires_tau != fields.kinetic.is_some() {
            return Err(invalid(
                "crystal stress: a meta-GGA needs its v_tau and the spin average, another \
                 functional has none",
            ));
        }
        if gga != fields.xc.gradients.is_some() || gga != fields.xc.flux.is_some() {
            return Err(invalid(
                "crystal stress: a gradient functional needs the gradients and the flux of its \
                 channels, a local one has none",
            ));
        }
        if definition.nonlocal_b.is_some() != fields.xc.nonlocal.is_some() {
            return Err(invalid(
                "crystal stress: the rVV10 functional needs the strain derivative of its \
                 kernel, another functional has none",
            ));
        }
        let (ctx, grid) = (self.ctx, self.inputs.grid);
        let n = self.mesh.len();
        let mut core = [[R::ZERO; 3]; 3];
        let mut core_kinetic = [[R::ZERO; 3]; 3];
        for (atom, table) in self.inputs.cores.iter().enumerate() {
            let Some(table) = table else { continue };
            let center = self.inputs.sites.atoms[atom].center;
            // X-5: the von Weizsaecker kinetic density of the same smooth core (the table the SCF
            // samples for a meta-GGA), against the spin-averaged v_tau.
            let kinetic = match &fields.kinetic {
                Some((_, average)) => {
                    let density = mandacaru_math::spline::Cubic::new(
                        ctx,
                        ctx.copy_slice(table.radius)?,
                        ctx.copy_slice(table.kinetic.unwrap_or(table.values))?,
                    )?;
                    let tau = if table.kinetic.is_some() {
                        density
                    } else {
                        mandacaru_paw::fields::core_kinetic_in::<R>(ctx, &density)?
                    };
                    Some((tau, average))
                }
                None => None,
            };
            for &(a, b) in &VOIGT {
                let slope = core_strain(ctx, grid, table.radius, table.values, &[center], (a, b))?;
                let mut t = [
                    mesh_dot(&self.mesh, &fields.xc.potential, slope.as_slice())?,
                    R::ZERO,
                ];
                if let Some((tau, average)) = &kinetic {
                    let slope = core_strain(
                        ctx,
                        grid,
                        table.radius,
                        tau.values.as_slice(),
                        &[center],
                        (a, b),
                    )?;
                    t[1] = mesh_dot(&self.mesh, average, slope.as_slice())?;
                }
                for (to, value) in [&mut core, &mut core_kinetic].into_iter().zip(t) {
                    to[a][b] += value;
                    if a != b {
                        to[b][a] += value;
                    }
                }
            }
        }
        Ok(xc::Terms {
            jacobian: xc::jacobian(fields.xc.energy),
            gradient: xc::gradient(
                R::constant(self.mesh.dv),
                n,
                fields.xc.gradients.as_deref(),
                fields.xc.flux.as_deref(),
            )?,
            core,
            core_kinetic,
            nonlocal: fields.xc.nonlocal.unwrap_or_default(),
        })
    }
}
