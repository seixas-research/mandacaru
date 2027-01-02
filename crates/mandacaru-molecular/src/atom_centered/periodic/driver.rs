//! A periodic all-electron calculation from a geometry and a basis recipe: the basis, the grid and
//! the solution, with the analytic forces and stress of the converged state (the basis functions
//! are fixed in Bohr, so the strain derivative carries every Pulay term), and the linear-response
//! `U` of the `+U` shells of an insulating cell.
use super::{
    lattice::Cell, solid::Matrix, solid::Options, solid::Output, solid::Solid, solid::SpinorState,
};
use crate::{atom_centered::grid::Level, invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{product, Context, Geometry, LengthUnit, Result};
use num_complex::Complex;

#[derive(Clone, Debug)]
pub struct Problem {
    pub numbers: Vec<u8>,
    /// The atoms that are ghosts (empty: none): their basis functions only, no nucleus or electrons.
    pub ghosts: Vec<bool>,
    /// Bohr.
    pub positions: Vec<[f64; 3]>,
    /// One lattice vector per row (Bohr).
    pub cell: [[f64; 3]; 3],
    /// The `NAO` recipe, as the molecular route reads it.
    pub spec: String,
    pub options: Options,
}

impl Problem {
    /// The lattice of the problem, with the directions it is not periodic in.
    pub(super) fn lattice(&self) -> Result<Cell> {
        if (0..3).any(|i| self.options.isolated[i] && self.options.mesh[i] != 1) {
            return Err(invalid(
                "a direction that is not periodic has one k-point: give 1 in kpts there",
            ));
        }
        Cell::new(self.cell)?.with_isolated(self.options.isolated)
    }
    /// Refuse the forces and stress of a double hybrid: the gradient of its second-order
    /// correlation is not built.
    pub fn require_analytic_derivatives(&self) -> Result<()> {
        if mandacaru_models::functional(&self.options.functional)?
            .double_hybrid
            .is_some()
        {
            return Err(mandacaru_math::Error::Unsupported(
                "the forces and stress of a double-hybrid NAO crystal need the analytic second-order gradient, which is not built: use a hybrid or a semilocal functional, or the energy"
                    .into(),
            ));
        }
        Ok(())
    }
    /// Refuse `what` on a chain or a layer: it is built with the three-dimensional Coulomb
    /// kernel and long-wavelength limit.
    pub(super) fn require_periodic(&self, what: &str) -> Result<()> {
        if self.options.isolated.iter().any(|&i| i) {
            return Err(invalid(format!(
                "{what} of a NAO crystal is built for three periodic directions, not for a chain or a layer"
            )));
        }
        Ok(())
    }
}

/// The energy and its derivatives: forces `-dE/dR` (Hartree/Bohr) and the stress `(1/V) dE/d eps`
/// (Hartree/Bohr^3, the tensile-positive convention).
#[derive(Clone, Debug)]
pub struct Derivatives {
    pub forces: Vec<[f64; 3]>,
    pub stress: [[f64; 3]; 3],
}

pub fn solve<R: MolecularReal>(ctx: &Context, problem: &Problem) -> Result<Output> {
    Ok(solve_with_forces::<R>(ctx, problem, false, false)?.0)
}

/// The analytic forces (Hartree/Bohr) and the stress (Hartree/Bohr^3) when asked.
type Analytic = (Vec<[f64; 3]>, Option<[[f64; 3]; 3]>);

/// The text the identity of a state file is the digest of: everything that fixes the SCF's
/// fixed point (the geometry bit by bit, the basis, the functional and every physical option, the
/// float type), and nothing that only steers the iteration.
fn description<R: MolecularReal>(problem: &Problem) -> String {
    let mut options = problem.options.clone();
    options.guess = super::solid::StateBlocks::default();
    options.save_state = None;
    options.load_state = None;
    // The route of a k mesh, not the state: a folded state is identified by its supercell.
    options.fold_mesh = false;
    options.tolerance = 0.;
    options.max_iterations = 0;
    format!(
        "{} {:?} {:?} {:?} {:?} {} {:?}",
        std::any::type_name::<R>(),
        problem.numbers,
        problem.ghosts,
        problem.positions,
        problem.cell,
        problem.spec,
        options
    )
}

/// The solution and, when asked, the analytic derivatives. A problem with `load_state` starts its
/// SCF from the Fock matrices of that file (a state of the same problem), one with `save_state`
/// writes its last Fock matrices there (a hybrid on a k mesh that is folded into its supercell
/// files the state of that supercell).
pub fn solve_with_forces<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    forces: bool,
    stress: bool,
) -> Result<(Output, Option<Analytic>)> {
    let (output, held) = solve_filed::<R>(ctx, problem, forces || stress)?;
    let analytic = if forces || stress {
        Some(held.analytic(stress)?)
    } else {
        None
    };
    Ok((output, analytic))
}

/// [`solve_core`] with the state files of the problem: a problem with `load_state` starts from
/// the Fock matrices of that file, one with `save_state` writes its last ones. A hybrid that is
/// folded into its supercell reads and writes them at the supercell, the problem the file
/// belongs to.
pub fn solve_filed<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    derivatives: bool,
) -> Result<(Output, Held<R>)> {
    ctx.install_pool(|| solve_filed_inner::<R>(ctx, problem, derivatives))
}

fn solve_filed_inner<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    derivatives: bool,
) -> Result<(Output, Held<R>)> {
    let options = &problem.options;
    let hybrid_mesh = options.mesh != [1, 1, 1]
        && mandacaru_models::functional(&options.functional)?
            .screened_exchange
            .is_some();
    let folds = hybrid_mesh && !samples_mesh(problem)?;
    if folds || (options.load_state.is_none() && options.save_state.is_none()) {
        return solve_core::<R>(ctx, problem, derivatives);
    }
    let identity = super::state_file::identity(&description::<R>(problem));
    let mut started;
    let problem = match &options.load_state {
        Some(path) => {
            started = problem.clone();
            started.options.guess = match super::state_file::load(ctx, path, &identity) {
                Ok(guess) => guess,
                // A state of the folded supercell (the route of this mesh before the pair loop
                // on it) is read by that route.
                Err(_) if hybrid_mesh => {
                    let mut old = problem.clone();
                    old.options.fold_mesh = true;
                    return solve_filed_inner::<R>(ctx, &old, derivatives);
                }
                Err(error) => return Err(error),
            };
            &started
        }
        None => problem,
    };
    let (output, held) = solve_core::<R>(ctx, problem, derivatives)?;
    if let Some(path) = &problem.options.save_state {
        super::state_file::save(ctx, path, &identity, &output.fock)?;
    }
    Ok((output, held))
}

/// A converged crystal state kept after its SCF, so the forces and stress asked for later are one
/// gradient sweep of that state and not another SCF (the numbers are those of the solve that asks
/// for them at once).
pub enum Held<R: MolecularReal> {
    Collinear {
        basis: Basis,
        solid: Solid<R>,
        state: super::solid::State<R>,
    },
    Spinor {
        basis: Basis,
        solid: Solid<R>,
        state: super::solid::SpinorState<R>,
    },
    /// A hybrid on a k mesh solved as its Gamma supercell: the forces of the first copy of the
    /// `atoms` atoms of the cell.
    Folded { held: Box<Held<R>>, atoms: usize },
    /// A hybrid on a k mesh solved on the mesh itself (the exact exchange per pair of mesh
    /// points): `mesh` is its converged state, whose gradient is the pair loop's; `problem` is the
    /// same problem folded into its supercell, which the routes built on the supercell solve.
    Refold {
        ctx: Context,
        problem: Box<Problem>,
        mesh: Box<Held<R>>,
    },
}

impl<R: MolecularReal> Held<R> {
    /// The forces (Hartree/Bohr) and, when asked, the stress (Hartree/Bohr^3) of the kept state.
    pub fn derivatives(&self, stress: bool) -> Result<Derivatives> {
        let (forces, sigma) = self.analytic(stress)?;
        Ok(Derivatives {
            forces,
            stress: sigma.unwrap_or([[0.; 3]; 3]),
        })
    }

    fn analytic(&self, stress: bool) -> Result<Analytic> {
        match self {
            Held::Collinear {
                basis,
                solid,
                state,
            } => solid
                .ctx
                .install_pool(|| super::gradient::derivatives(solid, state, basis, stress)),
            Held::Spinor {
                basis,
                solid,
                state,
            } => solid
                .ctx
                .install_pool(|| super::spinor_gradient::derivatives(solid, state, basis, stress)),
            Held::Folded { held, atoms } => {
                let (forces, sigma) = held.analytic(stress)?;
                Ok((forces[..*atoms].to_vec(), sigma))
            }
            Held::Refold { mesh, .. } => mesh.analytic(stress),
        }
    }
}

/// The energy-only solution of `problem` (the state files read and written as
/// [`solve_with_forces`] does) with its converged state kept for [`Held::derivatives`].
pub fn solve_kept<R: MolecularReal>(ctx: &Context, problem: &Problem) -> Result<(Output, Held<R>)> {
    solve_filed::<R>(ctx, problem, false)
}

/// The SCF of `problem` and its converged state (`derivatives`: the forces or stress will be
/// asked, which a double hybrid refuses before the SCF).
fn solve_core<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    derivatives: bool,
) -> Result<(Output, Held<R>)> {
    let shifted = problem.options.shifted;
    let hybrid_mesh = problem.options.mesh != [1, 1, 1]
        && mandacaru_models::functional(&problem.options.functional)?
            .screened_exchange
            .is_some();
    let folds = hybrid_mesh && !samples_mesh(problem)?;
    if folds && shifted.iter().any(|&s| s) {
        return Err(invalid(
            "a hybrid functional on a k mesh folds into a Gamma-centered supercell: use kpts={'size': ..., 'gamma': True}",
        ));
    }
    if folds {
        return folded::<R>(ctx, problem, derivatives);
    }
    let on_mesh = |held: Held<R>| -> Held<R> {
        // The density fit sampled on the mesh is its own route: its state is kept as it is.
        if !hybrid_mesh || !matches!(fit_of(problem), Ok(false)) {
            return held;
        }
        let mut folded = problem.clone();
        folded.options.fold_mesh = true;
        folded.options.load_state = None;
        folded.options.save_state = None;
        Held::Refold {
            ctx: ctx.clone(),
            problem: Box::new(folded),
            mesh: Box::new(held),
        }
    };
    let definition = mandacaru_models::functional(&problem.options.functional)?;
    let double_hybrid = definition
        .double_hybrid
        .zip(definition.screened_exchange.map(|(_, fraction)| fraction));
    if derivatives {
        problem.require_analytic_derivatives()?;
    }
    let (basis, target_level) = build_crystal_basis(ctx, problem)?;
    // An explicit mode runs on every route (hybrid, solvent, `+U`, restarts); `auto` keeps the
    // cold semilocal collinear start only.
    let requested = crate::dft::multigrid_name(problem.options.multigrid_scf);
    let blocked = (target_level == 0).then_some(crate::multigrid::NO_COARSER_GRID);
    let not_run = requested
        .zip(blocked)
        .map(|(mode, why)| crate::scf::MultigridNote::not_run(mode, why));
    // The level-0 start of a cascadic run, as its run-log note counts it.
    let cascaded = |builds: usize| crate::scf::MultigridNote {
        mode: "cascadic",
        target: 0,
        coarse: builds,
        reason: None,
    };
    let coarsened = |options: &Options| {
        let mut coarse = options.clone();
        coarse.multigrid_scf = crate::MultigridScf::Off;
        coarse.tolerance = (options.tolerance * 1e3).clamp(1e-5, 1e-4);
        coarse.max_iterations = options.max_iterations.min(45);
        coarse
    };
    if problem.options.spinor {
        let mut options = problem.options.clone();
        let mode = requested.filter(|_| blocked.is_none());
        let solid;
        let (mut output, state) = if mode == Some("vcycle") {
            let solid_c = solid_from_basis::<R>(ctx, problem, &basis, 0, false)?;
            solid = solid_from_basis::<R>(ctx, problem, &basis, target_level, true)?;
            solid.solve_spinor_vcycle(&solid_c, &basis, &options, &options.spinor_starts)?
        } else {
            let mut note = not_run;
            if mode == Some("cascadic") {
                let coarse = solid_from_basis::<R>(ctx, problem, &basis, 0, false)?;
                let coarse_opts = coarsened(&options);
                let (out, _) = ctx.without_progress(|| {
                    coarse.solve_spinor_state(&basis, &coarse_opts, &coarse_opts.spinor_starts)
                })?;
                note = Some(cascaded(out.iterations));
                options.guess = out.fock;
            }
            solid = solid_from_basis::<R>(ctx, problem, &basis, target_level, true)?;
            let (mut output, state) =
                solid.solve_spinor_state(&basis, &options, &options.spinor_starts)?;
            output.multigrid = note;
            (output, state)
        };
        if requested.is_none() {
            output.multigrid = None;
        }
        return Ok((
            output,
            on_mesh(Held::Spinor {
                basis,
                solid,
                state,
            }),
        ));
    }
    let mut options = problem.options.clone();
    options.second_order = double_hybrid.is_some();
    let resolved_mg = options.multigrid_scf.resolve(target_level);
    let plain = options.guess.is_empty()
        && options.solvent.is_none()
        && definition.screened_exchange.is_none();
    let mg_mode = if blocked.is_none() && (requested.is_some() || plain) {
        resolved_mg
    } else {
        crate::MultigridScf::Off
    };

    let (solid, mut output, state) = match mg_mode {
        crate::MultigridScf::Cascadic => {
            // 1. Pre-converge on coarse level-0 grid sharing the same Basis, then drop L0.
            let solid_c = solid_from_basis::<R>(ctx, problem, &basis, 0, false)?;
            let coarse_opts = coarsened(&options);
            let (coarse_out, _) = ctx.without_progress(|| solid_c.solve_state(&coarse_opts))?;
            let builds = coarse_out.iterations;
            let coarse_fock = coarse_out.fock;
            drop(solid_c);
            // 2. Build fine target grid and finish tight SCF warm-started from L0.
            let solid_f = solid_from_basis::<R>(ctx, problem, &basis, target_level, true)?;
            let mut fine_opts = options.clone();
            fine_opts.multigrid_scf = crate::MultigridScf::Off;
            fine_opts.guess = coarse_fock;
            let (mut out, st) = solid_f.solve_state(&fine_opts)?;
            out.multigrid = Some(cascaded(builds));
            (solid_f, out, st)
        }
        crate::MultigridScf::VCycle => {
            // Build coarse L0 and fine L_target sharing the same Basis; run 2-level FAS V-cycle.
            let solid_c = solid_from_basis::<R>(ctx, problem, &basis, 0, false)?;
            let solid_f = solid_from_basis::<R>(ctx, problem, &basis, target_level, true)?;
            let (out, st) = solid_f.solve_state_vcycle(&solid_c, &options)?;
            drop(solid_c);
            (solid_f, out, st)
        }
        crate::MultigridScf::Off | crate::MultigridScf::Auto => {
            let solid = solid_from_basis::<R>(ctx, problem, &basis, target_level, true)?;
            let (mut out, st) = solid.solve_state(&options)?;
            out.multigrid = not_run;
            (solid, out, st)
        }
    };
    // `auto` asked for nothing: it writes no note.
    if requested.is_none() {
        output.multigrid = None;
    }
    if let Some((scale, fraction)) = double_hybrid {
        let (opposite, same) = solid.second_order(ctx, &state, fraction)?;
        output.second_order = (R::constant(scale) * (opposite + same)).report();
        output.energy += output.second_order;
    }
    Ok((
        output,
        on_mesh(Held::Collinear {
            basis,
            solid,
            state,
        }),
    ))
}

/// Whether a hybrid functional on a k mesh takes its exact exchange on the mesh itself, not
/// folded into a supercell: collinear or spinor, on a Gamma-centered or a shifted mesh, with or
/// without forces and stress. The pair route (exact integrals) and both density fits (`"ri-v"`,
/// `"ri-lvl"`) loop over the irreducible points of the space or magnetic group against the whole
/// mesh; a double hybrid with a fit folds. The pair route covers `+U` shells, chains, layers and
/// the second-order correlation of a double hybrid.
fn samples_mesh(problem: &Problem) -> Result<bool> {
    let options = &problem.options;
    if options.mesh == [1, 1, 1] || options.fold_mesh {
        return Ok(false);
    }
    let definition = mandacaru_models::functional(&options.functional)?;
    if definition.screened_exchange.is_none() {
        return Ok(false);
    }
    Ok(!fit_of(problem)? || definition.double_hybrid.is_none())
}

/// Whether the basis recipe asks for a density fit of the exact exchange.
fn fit_of(problem: &Problem) -> Result<bool> {
    let spec: serde_json::Value = serde_json::from_str(&problem.spec)
        .map_err(|e| invalid(format!("the basis specification is not JSON: {e}")))?;
    Ok(mandacaru_basis::auxiliary::Fit::from_spec(&spec)?.is_some())
}

/// Build the `NAO` basis and return `(basis, integration_level)` once per problem.
fn build_crystal_basis(ctx: &Context, problem: &Problem) -> Result<(Basis, u8)> {
    let geometry = Geometry::new(
        problem.numbers.clone(),
        problem.positions.clone(),
        problem.cell,
        [false; 3],
        LengthUnit::Bohr,
    )?;
    let geometry = if problem.ghosts.is_empty() {
        geometry
    } else {
        geometry.with_ghosts(problem.ghosts.clone())?
    };
    let basis = Basis::build(ctx, &geometry, &problem.spec)?;
    let level = basis
        .atomic_grid
        .ok_or_else(|| invalid("the periodic engine takes the NAO basis"))?;
    Ok((basis, level))
}

/// Build a [`Solid`] at integration level `level` sharing an already-built `basis`.
fn solid_from_basis<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    basis: &Basis,
    level: u8,
    report: bool,
) -> Result<Solid<R>> {
    let shifted = problem.options.shifted;
    let cell = problem.lattice()?;
    let geometry = Geometry::new(
        problem.numbers.clone(),
        problem.positions.clone(),
        problem.cell,
        [false; 3],
        LengthUnit::Bohr,
    )?;
    let geometry = if problem.ghosts.is_empty() {
        geometry
    } else {
        geometry.with_ghosts(problem.ghosts.clone())?
    };
    let levels = problem
        .numbers
        .iter()
        .map(|&z| Level::from_options(level, z, &basis.grid_options))
        .collect::<Result<Vec<_>>>()?;
    let charges = geometry.charges();
    let magnetic = problem.options.spinor
        && problem
            .options
            .spinor_starts
            .iter()
            .any(|v| v.iter().any(|c| c.abs() > 1e-12));
    // Time reversal pairs k and -k only for a state without a noncollinear magnetization (with
    // spin-orbit coupling a magnetized crystal has E(k) != E(-k)): a magnetic spinor state keeps
    // the whole mesh and the antiunitary operations of its group reduce it.
    // The sampled density fit keeps every point; the pair loop takes the whole list so the group
    // can be detected on it, and the merged one when there is no group.
    let whole = samples_mesh(problem)? && (fit_of(problem)? || problem.options.symmetry);
    let kpoints = if magnetic || whole {
        super::lattice::mesh_unreduced(problem.options.mesh, shifted)?
    } else {
        super::lattice::mesh_with(problem.options.mesh, shifted)?
    };
    let none: &[f64] = &[];
    let request = if problem.options.spinor {
        // The double group acts on a non-magnetic spinor state, the magnetic space group of the
        // start moment vectors on a magnetic one.
        symmetry_request(&problem.options)?.map(|(tolerance, _)| (tolerance, none))
    } else {
        symmetry_request(&problem.options)?
    };
    let solid = match request {
        Some((tolerance, _)) if magnetic => Solid::<R>::with_magnetic_symmetry(
            ctx,
            basis,
            &cell,
            (&problem.numbers, &charges),
            &problem.positions,
            &levels,
            kpoints,
            (tolerance, &problem.options.spinor_starts),
        )?,
        request => Solid::<R>::with_symmetry(
            ctx,
            basis,
            &cell,
            (&problem.numbers, &charges),
            &problem.positions,
            &levels,
            kpoints,
            request,
        )?,
    };
    let mut solid = match &problem.options.hubbard {
        Some(request) => solid.with_hubbard(basis, request)?,
        None => solid,
    };
    // A magnetized state has no time reversal, with a group or without.
    solid.time_reversal &= !magnetic;
    if report {
        report_crystal_setup::<R>(ctx, problem, basis, level, &solid);
    }
    Ok(solid)
}

/// The basis and the solid of a problem on its own k mesh (the space group of the symmetry option,
/// the magnetic space group of a magnetic spinor start, the `+U` shells of the request).
fn crystal_solid<R: MolecularReal>(ctx: &Context, problem: &Problem) -> Result<(Basis, Solid<R>)> {
    let (basis, level) = build_crystal_basis(ctx, problem)?;
    let solid = solid_from_basis::<R>(ctx, problem, &basis, level, true)?;
    Ok((basis, solid))
}

/// Emit the canonical `[BASIS]` and `[SCF SETUP]` blocks once the NAO basis and periodic
/// quadrature grid are built, immediately before SCF iteration 1.
fn report_crystal_setup<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    basis: &Basis,
    level: u8,
    solid: &Solid<R>,
) {
    // The resolved specification holds the size as its two counts, both already validated by
    // the basis build.
    let spec = serde_json::from_str::<serde_json::Value>(&problem.spec).unwrap_or_default();
    let zeta = match spec["n_zeta"].as_u64() {
        Some(1) => "SZ",
        Some(2) => "DZ",
        Some(3) => "TZ",
        _ => "QZ",
    };
    let size = match spec["n_polarization"].as_u64() {
        Some(0) => zeta.to_string(),
        Some(1) => format!("{zeta}P"),
        _ => format!("{zeta}2P"),
    };
    let precision = if std::mem::size_of::<R>() == 4 {
        "float32"
    } else {
        "float64"
    };
    let n_points = solid.grid.len();
    let m_orbitals = basis.orbitals.len();
    let m = problem.options.mesh;
    let bloch_mib = solid.bloch.working_bytes() as f64 / (1024. * 1024.);
    ctx.report(|| {
        let mut p = mandacaru_math::progress::Progress::new("setup")
            .text("section", "BASIS")
            .text("name", "NAO")
            .text("size", &size)
            .count("integration_level", usize::from(level))
            .text("radial_grid", basis.grid_options.radial_grid.as_str())
            .text(
                "angular_pruning",
                basis.grid_options.angular_pruning.as_str(),
            )
            .text("partition", basis.grid_options.partition.as_str());
        if let Some(d) = basis.grid_options.angular_degree {
            p = p.count("angular_degree", d);
        }
        p.count("m_orbitals", m_orbitals)
            .count("n_points", n_points)
            .text("precision", precision)
            .text(
                "integration_grid",
                "atom-centered (grid_spacing ignored for integration)",
            )
    });
    let compute_device = match ctx.device() {
        Some(dev) => format!("GPU ({}, {})", dev.name(), dev.backend()),
        None => ctx.device_report(),
    };
    let is_f64 = std::mem::size_of::<R>() == 8;
    let has_exact = problem.options.functional.eq_ignore_ascii_case("hf")
        || mandacaru_models::functional(&problem.options.functional)
            .map(|f| f.screened_exchange.is_some())
            .unwrap_or(false);
    let gamma_only = m == [1, 1, 1] && !problem.options.shifted.iter().any(|&s| s);
    let unrestricted = problem.options.moment.is_some()
        || problem.options.free_moment
        || problem.options.starts.iter().any(|&v| v.abs() > 0.0);
    let es_raw = problem
        .options
        .eigensolver
        .as_deref()
        .unwrap_or("auto")
        .to_ascii_lowercase()
        .replace('_', "-");
    let eigensolver_label = if es_raw == "auto" {
        let pexsi_auto = is_f64
            && m_orbitals >= 1000
            && gamma_only
            && !has_exact
            && problem.options.smearing > 0.0
            && problem.options.scheme == mandacaru_math::smearing::Smearing::FermiDirac
            && !(problem.options.free_moment && unrestricted)
            && !solid.has_hubbard()
            && problem.options.solvent.is_none();
        if pexsi_auto {
            "pexsi (auto)".to_string()
        } else {
            "direct".to_string()
        }
    } else {
        es_raw
    };
    let mixer_label = problem
        .options
        .algorithm
        .as_deref()
        .unwrap_or("pulay-diis")
        .to_ascii_lowercase();
    let guess_label = if !problem.options.guess.is_empty() {
        "warm-start".to_string()
    } else {
        match problem.options.initial_guess.as_deref() {
            None => if is_f64 { "sap" } else { "hcore" }.to_string(),
            Some(g) if g.eq_ignore_ascii_case("auto") => {
                if is_f64 { "sap" } else { "hcore" }.to_string()
            }
            Some(g) => g.to_ascii_lowercase(),
        }
    };
    let default_precond_label = || match problem.options.kerker_q0.filter(|&q| q > 0.0) {
        Some(q0) => (format!("kerker (q0={q0:.2})"), true),
        None if is_f64 && !has_exact => (
            format!(
                "resta (q0=0.68, eps0={:.1})",
                problem.options.resta_eps0.unwrap_or(10.0)
            ),
            true,
        ),
        None => ("none".to_string(), false),
    };
    let (precond_label, has_precond) = match problem.options.preconditioner.as_deref() {
        Some(p) => match p.to_ascii_lowercase().replace('_', "-").as_str() {
            "auto" => default_precond_label(),
            "none" | "off" => ("none".to_string(), false),
            "kerker" => (
                format!(
                    "kerker (q0={:.2})",
                    problem.options.kerker_q0.unwrap_or(0.6)
                ),
                true,
            ),
            "resta" => (
                format!(
                    "resta (q0={:.2}, eps0={:.1})",
                    problem.options.kerker_q0.unwrap_or(0.68),
                    problem.options.resta_eps0.unwrap_or(10.0)
                ),
                true,
            ),
            "thomas-fermi" | "tf" | "inhomogeneous-kerker" => (
                format!(
                    "thomas-fermi (q_max={:.2})",
                    problem.options.kerker_q0.unwrap_or(1.5)
                ),
                true,
            ),
            "herbst-levitt" | "hl" | "ldos" => (
                format!(
                    "herbst-levitt (eps_r={:.1})",
                    problem.options.resta_eps0.unwrap_or(1.0)
                ),
                true,
            ),
            "herbst-levitt-hybrid" | "hl-hybrid" | "hybrid-ldos" => (
                format!(
                    "herbst-levitt-hybrid (eps_r={:.1})",
                    problem.options.resta_eps0.unwrap_or(10.0)
                ),
                true,
            ),
            other => (other.to_string(), true),
        },
        None => default_precond_label(),
    };
    let resolved_beta = problem
        .options
        .mixing
        .or(has_precond.then_some(if unrestricted { 0.3 } else { 0.5 }));
    let resolved_spin_beta = problem
        .options
        .spin_mixing
        .or(unrestricted.then_some(resolved_beta).flatten());
    ctx.report(|| {
        let mut block = mandacaru_math::progress::Progress::new("setup")
            .text("section", "SCF SETUP")
            .text("functional", &problem.options.functional)
            .text("scf_eigensolver", &eigensolver_label)
            .text("scf_mixer", &mixer_label)
            .text("scf_initial_guess", &guess_label)
            .text("scf_preconditioner", &precond_label);
        if let Some(beta) = resolved_beta {
            block = block.text("scf_mixing", format!("{beta:.3}"));
        }
        if let Some(sbeta) = resolved_spin_beta {
            block = block.text("scf_spin_mixing", format!("{sbeta:.3}"));
        }
        if let Some(shift) = problem.options.level_shift.filter(|&s| s > 0.0) {
            block = block.text("scf_level_shift_Ha", format!("{shift:.3}"));
        }
        if has_exact {
            let exxdiv_label = if problem.options.isolated.iter().any(|&i| i) {
                "truncated"
            } else if problem.options.gygi_baldereschi {
                "gygi-baldereschi (voronoi-sphere)"
            } else if mandacaru_models::functional(&problem.options.functional)
                .map(|f| f.screened_exchange.is_some_and(|(range, _)| range > 0.0))
                .unwrap_or(false)
            {
                "none (point-limit)"
            } else {
                "gygi-baldereschi (ewald-madelung)"
            };
            block = block.text("scf_exxdiv_treatment", exxdiv_label);
        }
        block = block
            .text("mesh", format!("({}, {}, {})", m[0], m[1], m[2]))
            .count("nk_full", solid.full_kpoints.len())
            .count("nk_ibz", solid.kpoints.len())
            .count("symmetry_operations", solid.symmetry_operations());
        if solid.broken_operations > 0 {
            block = block.count("operations_broken_by_moments", solid.broken_operations);
        }
        block
            .count("n_points", n_points)
            .count("m_orbitals", m_orbitals)
            .text("bloch_memory_mib", format!("{bloch_mib:.3}"))
            .text("compute_device", &compute_device)
    });
}

/// The tolerance (Bohr) of the space group the grid is made invariant under and the start moments
/// its operations keep, or `None` when the option is off. A hybrid keeps the group: its exact
/// exchange is built on the pair classes of the group (the whole grid when the occupied space
/// breaks it), the electrostatics and the exchange potential and gradient use the group.
fn symmetry_request(options: &super::Options) -> Result<Option<(f64, &[f64])>> {
    if !options.symmetry {
        return Ok(None);
    }
    let tolerance = options.symmetry_tolerance;
    if !(tolerance > 0. && tolerance <= 1e-3) {
        return Err(invalid("the symmetry tolerance must lie in (0, 1e-3] Bohr"));
    }
    Ok(Some((tolerance, options.starts.as_slice())))
}

/// The basis, the cell and its levels of a problem, and the solid on its own k mesh.
struct Built<R: MolecularReal> {
    basis: Basis,
    cell: Cell,
    levels: Vec<Level>,
    charges: Vec<f64>,
    solid: Solid<R>,
}

/// `symmetric` builds the grid invariant under the space group (when the option asks for it); the
/// bands along a path need the plain grid, the one the path's own solid builds.
fn built<R: MolecularReal>(ctx: &Context, problem: &Problem, symmetric: bool) -> Result<Built<R>> {
    built_on(ctx, problem, symmetric, true)
}

/// [`built`] with `merged` choosing whether `k` and `-k` are one point of the mesh (time reversal)
/// or two (a field that is odd under time reversal, as the vector potential of a kick, needs both).
fn built_on<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    symmetric: bool,
    merged: bool,
) -> Result<Built<R>> {
    built_along(ctx, problem, symmetric, merged, None)
}

/// The solid of the unreduced mesh on the operations `only` of the space group.
fn built_subgroup<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    built: &Built<R>,
    only: &[super::symmetry::Operation],
) -> Result<Option<Solid<R>>> {
    let Some(request) = symmetry_request(&problem.options)? else {
        return Ok(None);
    };
    let kpoints = super::lattice::mesh_unreduced(problem.options.mesh, problem.options.shifted)?;
    let solid = Solid::<R>::with_subgroup(
        ctx,
        &built.basis,
        &built.cell,
        (&problem.numbers, &built.charges),
        &problem.positions,
        &built.levels,
        kpoints,
        request,
        only,
    )?;
    Ok(Some(match &problem.options.hubbard {
        Some(request) => solid.with_hubbard(&built.basis, request)?,
        None => solid,
    }))
}

/// [`built_on`], or with `field` (a Cartesian direction) the solid of a calculation under a
/// uniform field: `k` and `-k` are two points and, when the symmetry option is on, the group is
/// the little group of the field.
fn built_along<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    symmetric: bool,
    merged: bool,
    field: Option<[f64; 3]>,
) -> Result<Built<R>> {
    let cell = problem.lattice()?;
    let geometry = Geometry::new(
        problem.numbers.clone(),
        problem.positions.clone(),
        problem.cell,
        [false; 3],
        LengthUnit::Bohr,
    )?;
    let geometry = if problem.ghosts.is_empty() {
        geometry
    } else {
        geometry.with_ghosts(problem.ghosts.clone())?
    };
    let basis = Basis::build(ctx, &geometry, &problem.spec)?;
    let level = basis
        .atomic_grid
        .ok_or_else(|| invalid("the periodic engine takes the NAO basis"))?;
    let levels = problem
        .numbers
        .iter()
        .map(|&z| Level::from_options(level, z, &basis.grid_options))
        .collect::<Result<Vec<_>>>()?;
    let charges = geometry.charges();
    let kpoints = if merged && field.is_none() {
        super::lattice::mesh_with(problem.options.mesh, problem.options.shifted)?
    } else {
        super::lattice::mesh_unreduced(problem.options.mesh, problem.options.shifted)?
    };
    let request = match field {
        Some(e) => symmetry_request(&problem.options)?.map(|r| (r, e)),
        None => None,
    };
    let solid = match request {
        Some(((tolerance, starts), e)) => {
            // A spinor state has the double group of its non-magnetic crystal, or the magnetic
            // space group of its start moment vectors.
            let spinor = problem.options.spinor;
            let magnetic = problem
                .options
                .spinor_starts
                .iter()
                .flatten()
                .any(|&m| m != 0.);
            let starts: &[f64] = if spinor { &[] } else { starts };
            let vectors: &[[f64; 3]] = if spinor && magnetic {
                &problem.options.spinor_starts
            } else {
                &[]
            };
            Solid::<R>::with_field_symmetry(
                ctx,
                &basis,
                &cell,
                (&problem.numbers, &charges),
                &problem.positions,
                &levels,
                kpoints,
                (tolerance, starts, vectors),
                e,
            )?
        }
        None => Solid::<R>::with_symmetry(
            ctx,
            &basis,
            &cell,
            (&problem.numbers, &charges),
            &problem.positions,
            &levels,
            kpoints,
            if symmetric {
                symmetry_request(&problem.options)?
            } else {
                None
            },
        )?,
    };
    let solid = match &problem.options.hubbard {
        Some(request) => solid.with_hubbard(&basis, request)?,
        None => solid,
    };
    Ok(Built {
        basis,
        cell,
        levels,
        charges,
        solid,
    })
}

/// The solution and the bands (Hartree, channel x path point x band) at `path` (fractional
/// k-points): one non-self-consistent pass over the converged point fields on the path's own
/// Bloch sums. A hybrid functional raises (its exact exchange has no point field).
pub fn solve_bands<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    path: &[[f64; 3]],
) -> Result<(Output, Vec<Vec<Vec<f64>>>)> {
    if mandacaru_models::functional(&problem.options.functional)?
        .screened_exchange
        .is_some()
    {
        return Err(invalid(
            "the bands along a path of a NAO crystal need the point fields of the state: a hybrid functional's exact exchange has none",
        ));
    }
    let Built {
        basis,
        cell,
        levels,
        charges,
        solid,
    } = built::<R>(ctx, problem, false)?;
    let (output, state) = solid.solve_state(&problem.options)?;
    let points = path
        .iter()
        .map(|&fraction| super::lattice::KPoint {
            fraction,
            weight: 1. / path.len().max(1) as f64,
        })
        .collect();
    let along = Solid::<R>::with_kpoints(
        ctx,
        &basis,
        &cell,
        (&problem.numbers, &charges),
        &problem.positions,
        &levels,
        points,
    )?;
    let bands = along.bands(&state)?;
    Ok((output, bands))
}

/// The solution and the density per spin channel at `points` (Cartesian, Bohr).
pub fn solve_density<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    points: &[[f64; 3]],
) -> Result<(Output, Vec<Vec<f64>>)> {
    let Built { basis, solid, .. } = built::<R>(ctx, problem, true)?;
    let (output, state) = solid.solve_state(&problem.options)?;
    let density = solid.density_at(&basis, &state, points)?;
    Ok((output, density))
}

/// The solution with the derivatives asked for. The step sizes are per type: float32 energies
/// carry about seven digits, so its differences use wider steps.
pub fn run<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    forces: bool,
    stress: bool,
) -> Result<(Output, Option<Derivatives>)> {
    let (output, analytic) = solve_with_forces::<R>(ctx, problem, forces, stress)?;
    Ok((
        output,
        analytic.map(|(forces, sigma)| Derivatives {
            forces,
            stress: sigma.unwrap_or([[0.; 3]; 3]),
        }),
    ))
}

/// The `n1 x n2 x n3` supercell of `problem` at Gamma: the atoms of every copy and the long cell.
fn supercell(problem: &Problem) -> Problem {
    supercell_with(problem, problem.options.mesh)
}

/// Build an explicit `size[0] x size[1] x size[2]` supercell of `problem` at Gamma (with cell
/// vectors scaled by `size` and atoms laid out copy-by-copy in `(i, j, k)` row-major order).
pub(super) fn supercell_with(problem: &Problem, size: [usize; 3]) -> Problem {
    let n = size;
    let atoms = problem.numbers.len();
    let mut big = problem.clone();
    big.options.mesh = [1, 1, 1];
    // The charge of the problem is per cell: the supercell holds one per copy.
    let copies = n[0] * n[1] * n[2];
    big.options.charge *= copies as f64;
    // The moment of the problem is per cell, like the charge, and the start moments of the atoms
    // repeat in every copy (atoms are pushed copy by copy below), so the magnetic group of the
    // supercell is that of the magnetized crystal.
    big.options.moment = big.options.moment.map(|m| m * copies as f64);
    big.options.starts = (0..copies)
        .flat_map(|_| problem.options.starts.iter().copied())
        .collect();
    big.options.spinor_starts = (0..copies)
        .flat_map(|_| problem.options.spinor_starts.iter().copied())
        .collect();
    big.numbers.clear();
    big.positions.clear();
    big.ghosts.clear();
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                let shift: [f64; 3] = std::array::from_fn(|x| {
                    i as f64 * problem.cell[0][x]
                        + j as f64 * problem.cell[1][x]
                        + k as f64 * problem.cell[2][x]
                });
                for a in 0..atoms {
                    big.numbers.push(problem.numbers[a]);
                    big.positions
                        .push(std::array::from_fn(|x| problem.positions[a][x] + shift[x]));
                    if !problem.ghosts.is_empty() {
                        big.ghosts.push(problem.ghosts[a]);
                    }
                }
            }
        }
    }
    for (row, count) in big.cell.iter_mut().zip(n) {
        for v in row.iter_mut() {
            *v *= count as f64;
        }
    }
    big
}

/// A hybrid functional on a k mesh: the pair densities between the cell and its images at the
/// mesh wave vectors are those of the `n1 x n2 x n3` supercell at Gamma, so the mesh is folded
/// into that supercell and the energy per cell is the supercell energy over the cell count. The
/// forces are those of the first copy of each atom and the stress is intensive.
fn folded<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    derivatives: bool,
) -> Result<(Output, Held<R>)> {
    let n = problem.options.mesh;
    let copies = (n[0] * n[1] * n[2]) as f64;
    let atoms = problem.numbers.len();
    let big = supercell(problem);
    let (mut output, held) = solve_filed::<R>(ctx, &big, derivatives)?;
    for v in [
        &mut output.energy,
        &mut output.kinetic,
        &mut output.electron_nuclear,
        &mut output.hartree,
        &mut output.exchange_correlation,
        &mut output.nuclear_repulsion,
        &mut output.entropy_term,
        &mut output.second_order,
        &mut output.exact_exchange,
        &mut output.hubbard_energy,
        &mut output.grid_electrons,
    ] {
        *v /= copies;
    }
    // The `+U` shells of the first copy of the cell.
    output.hubbard.retain(|shell| shell.atom < atoms);
    // The moment and the per-atom reports are those of one cell.
    output.magnetic_moment /= copies;
    for list in [
        &mut output.atomic_charges,
        &mut output.mulliken_charges,
        &mut output.mulliken_spin,
    ] {
        list.truncate(atoms);
    }
    output.kpoints = vec![([0.; 3], 1.)];
    Ok((
        output,
        Held::Folded {
            held: Box::new(held),
            atoms,
        },
    ))
}

fn strained(problem: &Problem, e: [[f64; 3]; 3]) -> Problem {
    let apply = |v: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|i| v[i] + (0..3).map(|j| e[i][j] * v[j]).sum::<f64>())
    };
    let mut out = problem.clone();
    out.positions = problem.positions.iter().map(|p| apply(*p)).collect();
    out.cell = [
        apply(problem.cell[0]),
        apply(problem.cell[1]),
        apply(problem.cell[2]),
    ];
    out
}

/// Forces and stress by central differences of the solved energy: `atom_step` Bohr for the
/// positions, `strain_step` for the strain. The last atom's force follows from translation
/// invariance.
pub fn derivatives<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    atom_step: f64,
    strain_step: f64,
    forces: bool,
    stress: bool,
) -> Result<Derivatives> {
    let n = problem.numbers.len();
    let mut out = Derivatives {
        forces: vec![[0.; 3]; n],
        stress: [[0.; 3]; 3],
    };
    if forces {
        for a in 0..n.saturating_sub(1) {
            for axis in 0..3 {
                let mut energies = [0.; 2];
                for (s, sign) in [1., -1.].iter().enumerate() {
                    let mut p = problem.clone();
                    p.positions[a][axis] += sign * atom_step;
                    energies[s] = solve::<R>(ctx, &p)?.energy;
                }
                out.forces[a][axis] = -(energies[0] - energies[1]) / (2. * atom_step);
            }
        }
        for axis in 0..3 {
            out.forces[n - 1][axis] = -(0..n - 1).map(|a| out.forces[a][axis]).sum::<f64>();
        }
    }
    if stress {
        let lattice = problem.lattice()?;
        let volume = lattice.volume;
        for i in 0..3 {
            for j in i..3 {
                let mut unit = [[0.; 3]; 3];
                unit[i][j] += 0.5;
                unit[j][i] += 0.5;
                // A chain or a layer has no strain across its vacuum.
                if lattice
                    .periodic_strain(unit)
                    .iter()
                    .flatten()
                    .all(|v| v.abs() < 1e-12)
                {
                    continue;
                }
                let mut energies = [0.; 2];
                for (s, sign) in [1., -1.].iter().enumerate() {
                    let mut e = [[0.; 3]; 3];
                    let amount = sign * strain_step;
                    if i == j {
                        e[i][i] = amount;
                    } else {
                        e[i][j] = amount / 2.;
                        e[j][i] = amount / 2.;
                    }
                    energies[s] =
                        solve::<R>(ctx, &strained(problem, lattice.periodic_strain(e)))?.energy;
                }
                let value = (energies[0] - energies[1]) / (2. * strain_step * volume);
                out.stress[i][j] = value;
                out.stress[j][i] = value;
            }
        }
    }
    Ok(out)
}

/// The second-quantized model of the Hartree-Fock orbitals of the crystal at Gamma (a k mesh is
/// folded into its supercell) and the Hartree-Fock energy of that supercell (Hartree).
pub fn quantum_model<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
) -> Result<(crate::transform::Model<R>, f64)> {
    ctx.install_pool(|| {
        let mut hf = problem.clone();
        hf.options.functional = "hf".into();
        Ok(model_of::<R>(ctx, &hf, None)?.0)
    })
}

/// The active subsystem of a projection-based embedding in the Kohn-Sham crystal (the functional
/// of `problem.options`): the model of the atoms `active` of the cell (every copy of them in the
/// folded supercell) with `threshold` the population an occupied localized orbital needs on them,
/// the Kohn-Sham energy of the supercell and the report of the partition.
pub fn embedded_model<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    active: &[usize],
    threshold: f64,
) -> Result<(
    (crate::transform::Model<R>, f64),
    super::solid::EmbeddingReport,
)> {
    let spec = crate::embedding::EmbeddingSpec::parse(&format!(
        r#"{{"active_atoms": [0], "xc": {:?}, "threshold": {threshold}}}"#,
        problem.options.functional
    ))?;
    embedded_model_with_spec(ctx, problem, active, &spec)
}

/// Full projection-based embedding of a `NAO` crystal according to `spec` (supports
/// Pipek-Mezey and SPADE, Lowdin and Mulliken populations, Huzinaga and Manby-Miller projectors,
/// and `frozen`/`active_orbitals`).
pub fn embedded_model_with_spec<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    active: &[usize],
    spec: &crate::embedding::EmbeddingSpec,
) -> Result<(
    (crate::transform::Model<R>, f64),
    super::solid::EmbeddingReport,
)> {
    ctx.install_pool(|| {
        let (model, report) = model_of::<R>(ctx, problem, Some((active, spec)))?;
        Ok((model, report.ok_or_else(|| invalid("no embedding report"))?))
    })
}

/// The embedded spinor model of the crystal (the environment functional `problem.options`),
/// optionally double-factorized with the calculation's active space applied
/// (`factorization = (active_space, truncation)`), with the Kohn-Sham energy of the supercell.
fn spinor_embedded_model<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    active: &[usize],
    spec: &crate::embedding::EmbeddingSpec,
    factorization: Option<(Option<&str>, f64)>,
) -> Result<(
    (crate::transform::Model<R>, f64),
    super::solid::EmbeddingReport,
)> {
    let (f, state, energy) = solve_spinor_of::<R>(ctx, problem)?;
    if let Some(&bad) = active.iter().find(|&&a| a >= f.atoms) {
        return Err(invalid(format!(
            "active atom {bad} is not an atom of the cell"
        )));
    }
    let all: Vec<usize> = (0..f.copies)
        .flat_map(|c| active.iter().map(move |&a| c * f.atoms + a))
        .collect();
    let (model, report) = f.solid.embedded_spinor_model(
        ctx,
        &f.basis,
        &f.problem.options,
        &state,
        &all,
        spec,
        factorization,
    )?;
    Ok(((model, energy), report))
}

/// [`embedded_model_with_spec`] of a spin-orbit crystal with its model double-factorized
/// (`(active_space, truncation)`).
pub fn embedded_spinor_model_factorized<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    active: &[usize],
    spec: &crate::embedding::EmbeddingSpec,
    factorization: (Option<&str>, f64),
) -> Result<(
    (crate::transform::Model<R>, f64),
    super::solid::EmbeddingReport,
)> {
    ctx.install_pool(|| spinor_embedded_model::<R>(ctx, problem, active, spec, Some(factorization)))
}

/// The crystal of `problem` folded into its Gamma supercell and solved: the solid, its basis, the
/// converged state, the SCF output, the supercell problem and the atoms per cell and copies.
struct Folded<R: MolecularReal> {
    solid: Solid<R>,
    basis: Basis,
    state: super::solid::State<R>,
    output: super::solid::Output,
    problem: Problem,
    atoms: usize,
    copies: usize,
}

/// The model of [`quantum_model`], its Hartree-Fock energy, and what the Bloch views read of
/// the same solution (`None` when the supercell basis is linearly dependent: no bands then).
pub type ReferencedModel<R> = (
    crate::transform::Model<R>,
    f64,
    Option<crate::periodic::BlochReference<R>>,
);

/// [`quantum_model`] with the reference of the Bloch views of the k mesh.
pub fn quantum_model_with_reference<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
) -> Result<ReferencedModel<R>> {
    let (model, energy, reference, _) = quantum_model_with_finite_size::<R>(ctx, problem, None)?;
    Ok((model, energy, reference))
}

/// [`ReferencedModel`] with what the finite-size corrections of a state of the model read, of
/// either a spatial or a spinor model.
pub type FiniteSizeModel<R> = (
    crate::transform::Model<R>,
    f64,
    Option<crate::periodic::BlochReference<R>>,
    Option<super::solid::FiniteSizeData<R>>,
);

/// [`quantum_model_with_reference`] with the finite-size view of the supercell (no Bloch reference
/// is built for a spinor state). `factorization` `(active_space, truncation)` asks a spinor model
/// for its double-factorized form ([`Solid::spinor_factorized_model`]), the active space applied.
pub fn quantum_model_with_finite_size<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    factorization: Option<(Option<&str>, f64)>,
) -> Result<FiniteSizeModel<R>> {
    ctx.install_pool(|| {
        let mut hf = problem.clone();
        hf.options.functional = "hf".into();
        if hf.options.spinor {
            refuse_spinor_solvent(&hf)?;
            let (f, state, energy) = fold_and_solve_spinor::<R>(ctx, &hf)?;
            let model = match factorization {
                Some((active, truncation)) => f
                    .solid
                    .spinor_factorized_model(ctx, &f.basis, &state, active, truncation)?,
                None => f.solid.spinor_model(ctx, &f.basis, &state)?,
            };
            let finite_size =
                f.solid
                    .spinor_finite_size_data(ctx, &state, (&f.problem.positions, &f.basis))?;
            return Ok((model, energy, None, Some(finite_size)));
        }
        let Folded {
            solid,
            basis,
            state,
            output,
            problem: folded,
            ..
        } = fold_and_solve::<R>(ctx, &hf)?;
        let model = solid.model(ctx, &state)?;
        let primitive = Geometry::new(
            problem.numbers.clone(),
            problem.positions.clone(),
            problem.cell,
            problem.options.isolated.map(|i| !i),
            LengthUnit::Bohr,
        )?;
        let (supercell, _) = crate::periodic::Supercell::new(&primitive, problem.options.mesh)?;
        let reference = solid
            .bloch_reference(ctx, &state, std::sync::Arc::new(supercell), &basis)
            .ok();
        let finite_size =
            solid.finite_size_data(ctx, &state, &model, (&folded.positions, &basis))?;
        Ok((model, output.energy, reference, Some(finite_size)))
    })
}

/// The crystal of a quantum method folded into its Gamma supercell, before its self-consistency:
/// the solid (with the fitted Coulomb term of a density fit), its basis, the supercell problem and
/// the atoms per cell and copies.
struct Supercelled<R: MolecularReal> {
    solid: Solid<R>,
    basis: Basis,
    problem: Problem,
    atoms: usize,
    copies: usize,
}

fn fold_solid<R: MolecularReal>(ctx: &Context, problem: &Problem) -> Result<Supercelled<R>> {
    if problem.options.shifted.iter().any(|&s| s) {
        return Err(invalid(
            "a quantum method folds the k mesh into a Gamma-centered supercell: use kpts={'size': ..., 'gamma': True}",
        ));
    }
    problem.lattice()?;
    let atoms = problem.numbers.len();
    let copies: usize = problem.options.mesh.iter().product();
    let mut problem = supercell(problem);
    problem.options.moment = None;
    let cell = problem.lattice()?;
    let geometry = Geometry::new(
        problem.numbers.clone(),
        problem.positions.clone(),
        problem.cell,
        [false; 3],
        LengthUnit::Bohr,
    )?;
    let geometry = if problem.ghosts.is_empty() {
        geometry
    } else {
        geometry.with_ghosts(problem.ghosts.clone())?
    };
    let basis = Basis::build(ctx, &geometry, &problem.spec)?;
    let level = basis
        .atomic_grid
        .ok_or_else(|| invalid("the periodic engine takes the NAO basis"))?;
    let levels = problem
        .numbers
        .iter()
        .map(|&z| Level::from_options(level, z, &basis.grid_options))
        .collect::<Result<Vec<_>>>()?;
    let solid = Solid::<R>::with_charges(
        ctx,
        &basis,
        &cell,
        (&problem.numbers, &geometry.charges()),
        &problem.positions,
        &levels,
        [1, 1, 1],
    )?
    // A quantum method with a density fit: the reference, its model and its forces share the
    // fit's integrals.
    .with_fitted_coulomb();
    // +U on the environment of an embedding: the only quantum route that takes it.
    let solid = match &problem.options.hubbard {
        Some(request) => solid.with_hubbard(&basis, request)?,
        None => solid,
    };
    Ok(Supercelled {
        solid,
        basis,
        problem,
        atoms,
        copies,
    })
}

fn fold_and_solve<R: MolecularReal>(ctx: &Context, problem: &Problem) -> Result<Folded<R>> {
    let Supercelled {
        solid,
        basis,
        problem,
        atoms,
        copies,
    } = fold_solid::<R>(ctx, problem)?;
    let (output, state) = solid.solve_state(&problem.options)?;
    if !output.converged {
        return Err(invalid(
            "the self-consistent solution of the crystal did not converge",
        ));
    }
    Ok(Folded {
        solid,
        basis,
        state,
        output,
        problem,
        atoms,
        copies,
    })
}

/// [`fold_and_solve`] of the generalized (spinor, spin-orbit) Hartree-Fock crystal.
fn fold_and_solve_spinor<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
) -> Result<(Supercelled<R>, SpinorState<R>, f64)> {
    let mut problem = problem.clone();
    problem.options.functional = "hf".into();
    solve_spinor_of(ctx, &problem)
}

/// [`fold_and_solve_spinor`] with the functional of `problem`.
fn solve_spinor_of<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
) -> Result<(Supercelled<R>, SpinorState<R>, f64)> {
    let folded = fold_solid::<R>(ctx, problem)?;
    let (output, state) = folded.solid.solve_spinor_state(
        &folded.basis,
        &folded.problem.options,
        &folded.problem.options.spinor_starts,
    )?;
    if !output.converged {
        return Err(invalid(
            "the self-consistent solution of the crystal did not converge",
        ));
    }
    Ok((folded, state, output.energy))
}

/// The analytic force (Hartree/Bohr, per cell) and, when asked, the stress of a variational state
/// of the spinor model of the crystal at Gamma, from its density matrices over the active spinor
/// slots `orbitals.1` (the slots `orbitals.0` frozen): see
/// [`Solid::relaxed_spinor_forces`].
pub fn quantum_spinor_forces<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    orbitals: (&[usize], &[usize]),
    densities: (&[Complex<R>], &[Complex<R>]),
    factorized: Option<&crate::spinor_factorized::SpinorFactorized<R>>,
    stress: bool,
    embedding: Option<&crate::embedding::EmbeddingSpec>,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>, R, R)> {
    ctx.install_pool(|| {
        let (forces, sigma, energy, stationarity, atoms, copies) = match embedding {
            None => {
                refuse_spinor_solvent(problem)?;
                let (f, state, _) = fold_and_solve_spinor::<R>(ctx, problem)?;
                let (a, b, c, d) = f.solid.relaxed_spinor_forces(
                    ctx, &f.basis, &state, orbitals, densities, factorized, stress,
                )?;
                (a, b, c, d, f.atoms, f.copies)
            }
            Some(spec) => {
                let mut reference = problem.clone();
                reference.options.functional = spec.xc.clone();
                let (f, state, _) = solve_spinor_of::<R>(ctx, &reference)?;
                let crate::embedding::Region::Atoms(active) = &spec.options.region else {
                    return Err(invalid(
                        "the embedding of a NAO crystal names its active_atoms",
                    ));
                };
                let all: Vec<usize> = (0..f.copies)
                    .flat_map(|c| active.iter().map(move |&a| c * f.atoms + a))
                    .collect();
                let (a, b, c, d) = f.solid.embedded_spinor_forces(
                    ctx,
                    &f.basis,
                    &f.problem.options,
                    &state,
                    (&all, spec),
                    orbitals,
                    densities,
                    factorized,
                    stress,
                )?;
                (a, b, c, d, f.atoms, f.copies)
            }
        };
        Ok((
            per_cell(&forces, atoms, copies),
            sigma,
            energy,
            stationarity,
        ))
    })
}

/// The spinor model of a quantum method holds no reaction field.
fn refuse_spinor_solvent(problem: &Problem) -> Result<()> {
    if problem.options.solvent.is_some() {
        return Err(invalid(
            "a quantum method on a spin-orbit crystal does not build an implicit solvent",
        ));
    }
    Ok(())
}

/// The mean over the `copies` of the forces on the supercell's atoms.
fn per_cell(forces: &[[f64; 3]], atoms: usize, copies: usize) -> Vec<[f64; 3]> {
    (0..atoms)
        .map(|a| {
            std::array::from_fn(|k| {
                (0..copies).map(|c| forces[c * atoms + a][k]).sum::<f64>() / copies as f64
            })
        })
        .collect()
}

/// The analytic force (Hartree/Bohr, per cell: the mean over the copies of the folded supercell)
/// of a variational state of the Hartree-Fock crystal at Gamma, from its density matrices over
/// the orbitals `active` (the `frozen` ones doubly occupied): see
/// [`Solid::relaxed_variational_forces`]. Returns the forces, the energy of the relaxed
/// densities and the stationarity of the reference.
pub fn quantum_forces<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    orbitals: (&[usize], &[usize]),
    densities: (&[R], &[R]),
    factorized: Option<&crate::double_factorized::DoubleFactorized<R>>,
    stress: bool,
    embedding: Option<&crate::embedding::EmbeddingSpec>,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>, R, R)> {
    ctx.install_pool(|| {
        let mut reference = problem.clone();
        reference.options.functional =
            embedding.map_or_else(|| "hf".into(), |spec| spec.xc.clone());
        let f = fold_and_solve::<R>(ctx, &reference)?;
        let (forces, sigma, energy, stationarity) = match embedding {
            None => f.solid.relaxed_variational_forces(
                ctx, &f.basis, &f.state, orbitals, densities, factorized, stress,
            )?,
            Some(spec) => {
                let crate::embedding::Region::Atoms(active) = &spec.options.region else {
                    return Err(invalid(
                        "the embedding of a NAO crystal names its active_atoms",
                    ));
                };
                // Every copy of the active atoms in the folded supercell.
                let all: Vec<usize> = (0..f.copies)
                    .flat_map(|c| active.iter().map(move |&a| c * f.atoms + a))
                    .collect();
                f.solid.embedded_variational_forces(
                    ctx,
                    &f.basis,
                    &f.problem.options,
                    &f.state,
                    (&all, spec),
                    super::solid::Densities {
                        frozen: orbitals.0,
                        active: orbitals.1,
                        one: densities.0,
                        two: densities.1,
                        factorized,
                    },
                    stress,
                )?
            }
        };
        // The stress is intensive: the supercell's equals the cell's.
        Ok((
            per_cell(&forces, f.atoms, f.copies),
            sigma,
            energy,
            stationarity,
        ))
    })
}

fn model_of<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    embedding: Option<(&[usize], &crate::embedding::EmbeddingSpec)>,
) -> Result<(
    (crate::transform::Model<R>, f64),
    Option<super::solid::EmbeddingReport>,
)> {
    if problem.options.spinor {
        if let Some((active, spec)) = embedding {
            let ((model, energy), report) =
                spinor_embedded_model::<R>(ctx, problem, active, spec, None)?;
            return Ok(((model, energy), Some(report)));
        }
        let (f, state, energy) = fold_and_solve_spinor::<R>(ctx, problem)?;
        return Ok(((f.solid.spinor_model(ctx, &f.basis, &state)?, energy), None));
    }
    let Folded {
        solid,
        state,
        output,
        problem,
        atoms,
        copies,
        ..
    } = fold_and_solve::<R>(ctx, problem)?;
    if let Some((active, spec)) = embedding {
        if let Some(&bad) = active.iter().find(|&&a| a >= atoms) {
            return Err(invalid(format!(
                "active atom {bad} is not an atom of the cell"
            )));
        }
        let all: Vec<usize> = (0..copies)
            .flat_map(|c| active.iter().map(move |&a| c * atoms + a))
            .collect();
        let (model, report) =
            solid.embedded_model_with_spec(ctx, &problem.options, &state, &all, spec)?;
        return Ok(((model, output.energy), Some(report)));
    }
    Ok(((solid.model(ctx, &state)?, output.energy), None))
}

/// The linear response of the occupations of the correlated shells of one element.
#[derive(Clone, Debug)]
pub struct ShellResponse {
    pub symbol: String,
    pub l: usize,
    /// The shells of the element in the cell (one per atom).
    pub shells: usize,
    /// `dn/dalpha` per shell (1/Hartree) of the Kohn-Sham states at fixed potentials (with the
    /// Fermi-surface term of a smeared state).
    pub bare: f64,
    /// The same of the self-consistent response: the coupled-perturbed solve where it covers the
    /// state, else the central difference of two runs at `+-alpha`.
    pub screened: f64,
    /// `1/bare - 1/screened` (Hartree): the linear-response `U` of the shell.
    pub u: f64,
    /// The screened response is the coupled-perturbed one (no shift, no difference of runs).
    pub analytic: bool,
}

/// The linear-response `U` (Cococcioni) of every element of the `hubbard_u` request of `problem`
/// (its `U` and `J` values are ignored: the shells are the bare Loewdin shells). The bare response
/// is the sum over states at the converged potentials (the Fermi-surface term and the shift of the
/// chemical potential of a smeared state included). The screened response is the
/// coupled-perturbed one for a restricted, collinear or spinor state (magnetized included) of a
/// semilocal, meta-GGA, hybrid or rVV10 functional ([`Solid::hubbard_coupled_response`]: no
/// shift, no difference of runs, so float32 follows float64); any other state (a magnetized
/// spinor meta-GGA) takes the
/// central difference of two self-consistent runs with every shell of the element shifted by
/// `alpha` (Hartree) at once, so the shifted cell keeps the space group of the crystal, converged
/// to `problem.options.tolerance`. The cell is the periodic image of the perturbation (a
/// supercell isolates it). A vanishing response (shells that span the basis) raises.
/// Everything is accumulated in `R`; only the returned rows are `f64`.
pub fn hubbard_response<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    alpha: f64,
) -> Result<Vec<ShellResponse>> {
    response_rows::<R>(ctx, problem, alpha, true)
}

/// [`hubbard_response`] with the screened response always the central difference of two shifted
/// runs (the reference the coupled-perturbed one is checked against).
pub fn hubbard_response_difference<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    alpha: f64,
) -> Result<Vec<ShellResponse>> {
    response_rows::<R>(ctx, problem, alpha, false)
}

fn response_rows<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    alpha: f64,
    allow_coupled: bool,
) -> Result<Vec<ShellResponse>> {
    if !(alpha > 0. && alpha <= 0.05) {
        return Err(invalid(
            "the shift of the linear response of U must lie in (0, 0.05] Hartree",
        ));
    }
    let Some(request) = problem.options.hubbard.as_ref() else {
        return Err(invalid(
            "the linear response of U names its shells through the hubbard_u request (its U values are ignored)",
        ));
    };
    let mut bare_request = request.clone();
    for entry in &mut bare_request.entries {
        entry.u = 0.;
        entry.j = 0.;
    }
    // A hybrid functional on a k mesh is solved in the Gamma supercell of the mesh (as the SCF
    // is); a uniform shift of every shell of the supercell is the shift of the crystal, so the
    // response per shell is the same.
    let hybrid = mandacaru_models::functional(&problem.options.functional)?
        .screened_exchange
        .is_some();
    if hybrid && problem.options.mesh != [1, 1, 1] && problem.options.shifted.iter().any(|&s| s) {
        return Err(invalid(
            "a hybrid functional on a k mesh folds into a Gamma-centered supercell: use kpts={'size': ..., 'gamma': True}",
        ));
    }
    let mut base = if hybrid && problem.options.mesh != [1, 1, 1] {
        supercell(problem)
    } else {
        problem.clone()
    };
    if std::mem::size_of::<R>() == 8 {
        // Linear-response susceptibilities (and especially finite-difference shifts `alpha ~ 1e-3`)
        // depend linearly on orbital/occupation residuals while energy is quadratic; tighten the
        // ground-state SCF tolerance in float64 so `chi0` and `chi` are independent of mixing path.
        base.options.tolerance = base.options.tolerance.min(1e-10);
    }
    base.options.hubbard = Some(bare_request);
    base.options.hubbard_shift = vec![];
    let spinor = base.options.spinor;
    let (basis, solid) = if spinor {
        crystal_solid::<R>(ctx, &base)?
    } else {
        let Built { basis, solid, .. } = built::<R>(ctx, &base, true)?;
        (basis, solid)
    };
    // The unperturbed state: its bare response and, when the coupled-perturbed solve covers it,
    // the screened one.
    let (bare, coupled) = if spinor {
        let (output, state) =
            solid.solve_spinor_state(&basis, &base.options, &base.options.spinor_starts)?;
        if !output.converged {
            return Err(invalid(
                "the unperturbed state of the linear response did not converge",
            ));
        }
        let bare = solid.hubbard_spinor_bare_response(
            (&state.coefficients, &state.occupations, &state.eigenvalues),
            &base.options,
        )?;
        let coupled = if allow_coupled
            && solid
                .hubbard_spinor_coupled_refusal(&base.options)
                .is_none()
        {
            Some(solid.hubbard_spinor_coupled_response(
                &state,
                &base.options,
                &base.options.spinor_starts,
            )?)
        } else {
            None
        };
        (bare, coupled)
    } else {
        let (output, state) = solid.solve_state(&base.options)?;
        if !output.converged {
            return Err(invalid(
                "the unperturbed state of the linear response did not converge",
            ));
        }
        let bare = solid.hubbard_bare_response(&state, &base.options)?;
        let coupled = if allow_coupled
            && solid
                .hubbard_coupled_refusal(&state, &base.options)
                .is_none()
        {
            Some(solid.hubbard_coupled_response(&state, &base.options)?)
        } else {
            None
        };
        (bare, coupled)
    };
    let groups = solid.hubbard_groups();
    let mut out = Vec::with_capacity(groups.len());
    for (g, group) in groups.iter().enumerate() {
        let size = R::constant(group.shells.len() as f64);
        let screened = match &coupled {
            Some(chi) => chi[g] / size,
            None => {
                let mut n = [R::ZERO; 2];
                for (i, sign) in [1., -1.].iter().enumerate() {
                    let mut options = base.options.clone();
                    if std::mem::size_of::<R>() == 8 {
                        options.tolerance = options.tolerance.min(1e-11);
                    }
                    options.hubbard_shift = vec![(group.symbol.clone(), sign * alpha)];
                    let shifted = if spinor {
                        solid
                            .solve_spinor_state(&basis, &options, &options.spinor_starts)?
                            .0
                    } else {
                        solid.solve_state(&options)?.0
                    };
                    if !shifted.converged {
                        return Err(invalid(
                            "a shifted state of the linear response of U did not converge",
                        ));
                    }
                    let mut population = R::ZERO;
                    for &s in &group.shells {
                        let shell = &shifted.hubbard[s];
                        let p = 2 * shell.l + 1;
                        let spins = R::constant(if shell.occupations.len() == 1 { 2. } else { 1. });
                        for m in &shell.occupations {
                            for a in 0..p {
                                population += spins * R::constant(m[a * p + a]);
                            }
                        }
                    }
                    n[i] = population / size;
                }
                (n[0] - n[1]) / R::constant(2. * alpha)
            }
        };
        let bare = bare[g] / size;
        let floor = R::constant(1e-6);
        if !(bare.abs() > floor && screened.abs() > floor) {
            return Err(invalid(format!(
                "the shells of {} have no response to a uniform shift (bare {:.3e}, screened {:.3e} per Hartree): they span the whole basis, so U is undefined; use a basis with more functions than the shell",
                group.symbol,
                bare.report(),
                screened.report()
            )));
        }
        out.push(ShellResponse {
            symbol: group.symbol.clone(),
            l: group.l,
            shells: group.shells.len(),
            bare: bare.report(),
            screened: screened.report(),
            u: (R::ONE / bare - R::ONE / screened).report(),
            analytic: coupled.is_some(),
        });
    }
    Ok(out)
}

/// The solution and the linear response (Tamm-Dancoff or Casida excitations, optical moments) of
/// the crystal at `q = 0`. A hybrid functional on a k mesh takes its exchange kernel between the
/// transitions of the mesh, at every momentum (the mesh, Gamma-centered or shifted, folds into
/// a supercell); with a density fit or `fold_mesh` the SCF runs on that supercell too.
pub fn excitations<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &super::response::Request,
) -> Result<(Output, super::response::Response)> {
    let mesh = problem.options.mesh;
    let hybrid = mandacaru_models::functional(&problem.options.functional)?
        .screened_exchange
        .is_some();
    let folds = hybrid && mesh != [1, 1, 1] && (problem.options.fold_mesh || fit_of(problem)?);
    if hybrid && mesh != [1, 1, 1] && !folds {
        return excitations_of_mesh::<R>(ctx, problem, request);
    }
    let (problem, points) = if folds {
        (supercell(problem), 1)
    } else {
        (problem.clone(), mesh[0] * mesh[1] * mesh[2])
    };
    let mut request = request.clone();
    request.mesh_points = points;
    if problem.options.symmetry {
        // The irreducible points of the space, double or magnetic group: the response of the
        // other points of the mesh is their image.
        let (basis, level) = build_crystal_basis(ctx, &problem)?;
        let solid = solid_from_basis::<R>(ctx, &problem, &basis, level, false)?;
        if problem.options.spinor {
            let (output, state) = solid.solve_spinor_state(
                &basis,
                &problem.options,
                &problem.options.spinor_starts,
            )?;
            let response = solid.response_spinor(&state, &problem.options.functional, &request)?;
            return Ok((output, response));
        }
        let (output, state) = solid.solve_state(&problem.options)?;
        let response = solid.response(&state, &problem.options.functional, &request)?;
        return Ok((output, response));
    }
    if problem.options.spinor {
        // A magnetized spinor state has no time reversal: the whole mesh, no merged partners.
        let magnetic = problem
            .options
            .spinor_starts
            .iter()
            .any(|v| v.iter().any(|c| c.abs() > 1e-12));
        let Built {
            mut solid, basis, ..
        } = built_on::<R>(ctx, &problem, false, !magnetic)?;
        solid.time_reversal &= !magnetic;
        let (output, state) =
            solid.solve_spinor_state(&basis, &problem.options, &problem.options.spinor_starts)?;
        let response = solid.response_spinor(&state, &problem.options.functional, &request)?;
        return Ok((output, response));
    }
    let Built { solid, .. } = built::<R>(ctx, &problem, false)?;
    let (output, state) = solid.solve_state(&problem.options)?;
    let response = solid.response(&state, &problem.options.functional, &request)?;
    Ok((output, response))
}

/// The excitations of a hybrid on a k mesh at every momentum of the mesh: the self-consistency
/// runs on the pairs of the whole mesh, and its orbitals, written as the Gamma orbitals of the
/// supercell the mesh folds into ([`folded_orbitals`]), go to the Gamma response of that
/// supercell, which needs no self-consistency of its own. The solution returned is per cell; the
/// response is that of the supercell, its roots those of every momentum transfer of the mesh.
fn excitations_of_mesh<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &super::response::Request,
) -> Result<(Output, super::response::Response)> {
    let mesh = problem.options.mesh;
    // Every point of the mesh is solved: no space group and no time-reversed partners.
    let mut whole = problem.clone();
    whole.options.symmetry = false;
    let big = supercell(&whole);
    let magnetic = whole
        .options
        .spinor_starts
        .iter()
        .any(|v| v.iter().any(|c| c.abs() > 1e-12));
    let mut request = request.clone();
    request.mesh_points = 1;
    let Built {
        mut solid, basis, ..
    } = built_on::<R>(ctx, &whole, false, false)?;
    solid.time_reversal = false;
    let fractions: Vec<[f64; 3]> = solid.kpoints.iter().map(|k| k.fraction).collect();
    let Built {
        solid: mut large,
        basis: large_basis,
        ..
    } = built_on::<R>(ctx, &big, false, !(problem.options.spinor && magnetic))?;
    if problem.options.spinor {
        let (output, state) =
            solid.solve_spinor_state(&basis, &whole.options, &whole.options.spinor_starts)?;
        large.time_reversal &= !magnetic;
        let (c, e, f) = folded_orbitals(
            ctx,
            &state.coefficients,
            (&state.eigenvalues, &state.occupations),
            &fractions,
            mesh,
            2,
        )?;
        let folded = super::solid::SpinorState {
            coefficients: vec![c.0],
            eigenvalues: vec![e],
            occupations: vec![f],
            hartree: vec![],
            potential: vec![],
            flux: vec![],
            energy_density: vec![],
            adjoint_density: vec![],
            tau: vec![],
            magnetic: state.magnetic,
            exchange_fraction: state.exchange_fraction,
            exchange_omega: state.exchange_omega,
            nonlocal_b: state.nonlocal_b,
            nonlocal_reach: state.nonlocal_reach,
            total_gradient: vec![],
            solvation: None,
        };
        let response = large.response_spinor(&folded, &big.options.functional, &request)?;
        drop(large_basis);
        return Ok((output, response));
    }
    let (output, state) = solid.solve_state(&whole.options)?;
    let nk = fractions.len();
    let mut held = vec![];
    let (mut coefficients, mut eigenvalues, mut occupations) = (vec![], vec![], vec![]);
    for channel in 0..state.channels {
        let own = channel * nk..(channel + 1) * nk;
        let (c, e, f) = folded_orbitals(
            ctx,
            &state.coefficients[own.clone()],
            (&state.eigenvalues[own.clone()], &state.occupations[own]),
            &fractions,
            mesh,
            1,
        )?;
        coefficients.push(c.0);
        held.push(c.1);
        eigenvalues.push(e);
        occupations.push(f);
    }
    let folded = super::State {
        coefficients,
        occupations,
        eigenvalues,
        hartree: vec![],
        scalar: vec![],
        vector: vec![],
        tau_slope: vec![],
        energy_density: vec![],
        channels: state.channels,
        adjoint_density: vec![],
        total_gradient: vec![],
        nonlocal_b: state.nonlocal_b,
        nonlocal_reach: state.nonlocal_reach,
        exchange_fraction: state.exchange_fraction,
        exchange_omega: state.exchange_omega,
        degeneracy: state.degeneracy,
        solvation: None,
    };
    let response = large.response(&folded, &big.options.functional, &request)?;
    Ok((output, response))
}

/// Orbitals with their reservation, levels and fillings, as [`folded_orbitals`] returns them.
type FoldedOrbitals<R> = (
    (super::solid::Matrix<R>, mandacaru_math::Reservation),
    Vec<R>,
    Vec<R>,
);

/// The Bloch orbitals of one spin channel on the whole mesh (`components` spin rows: 1, or 2 of
/// a spinor) as orthonormal Gamma orbitals of the supercell of [`supercell`], copy `n` of the
/// cell taking `e^{2 pi i f . n} / sqrt(N)` times the coefficients of the point `f`; occupied
/// first, then by level, as the response reads them.
fn folded_orbitals<R: MolecularReal>(
    ctx: &Context,
    blocks: &[super::solid::Matrix<R>],
    (levels, fillings): (&[Vec<R>], &[Vec<R>]),
    fractions: &[[f64; 3]],
    mesh: [usize; 3],
    components: usize,
) -> Result<FoldedOrbitals<R>> {
    let count = mesh[0] * mesh[1] * mesh[2];
    if blocks.len() != count {
        return Err(invalid(
            "the supercell orbitals need every point of the mesh",
        ));
    }
    let m = blocks[0].nrows() / components;
    let rows = components * count * m;
    let columns: usize = blocks.iter().map(|c| c.ncols()).sum();
    let bytes = product(&[rows, columns, 2, std::mem::size_of::<R>()])?;
    let held = ctx.reserve(bytes)?;
    let mut order: Vec<(usize, usize)> = blocks
        .iter()
        .enumerate()
        .flat_map(|(k, c)| (0..c.ncols()).map(move |i| (k, i)))
        .collect();
    let above = |a: R, b: R| a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal);
    order.sort_by(|&(k, i), &(l, j)| {
        above(fillings[l][j], fillings[k][i]).then(above(levels[k][i], levels[l][j]))
    });
    let cells: Vec<[usize; 3]> = (0..mesh[0])
        .flat_map(|i| (0..mesh[1]).flat_map(move |j| (0..mesh[2]).map(move |k| [i, j, k])))
        .collect();
    let norm = 1. / (count as f64).sqrt();
    let phases: Vec<Vec<num_complex::Complex<R>>> = fractions
        .iter()
        .map(|f| {
            cells
                .iter()
                .map(|n| {
                    let angle =
                        2. * std::f64::consts::PI * (0..3).map(|i| f[i] * n[i] as f64).sum::<f64>();
                    num_complex::Complex::new(
                        R::constant(angle.cos() * norm),
                        R::constant(angle.sin() * norm),
                    )
                })
                .collect()
        })
        .collect();
    let mut out = super::solid::Matrix::<R>::zeros(rows, columns);
    for (column, &(k, i)) in order.iter().enumerate() {
        for (copy, phase) in phases[k].iter().enumerate() {
            for s in 0..components {
                for mu in 0..m {
                    out[(s * count * m + copy * m + mu, column)] =
                        blocks[k][(s * m + mu, i)] * *phase;
                }
            }
        }
    }
    let e = order.iter().map(|&(k, i)| levels[k][i]).collect();
    let f = order.iter().map(|&(k, i)| fillings[k][i]).collect();
    Ok(((out, held), e, f))
}

/// The solution and the analytic forces (and stress) of one excited state of a collinear crystal
/// ([`Solid::excited_forces`]): the self-consistency on every point of the k mesh, with no
/// merged time-reversed partners (the densities of one excited state are invariant under neither
/// them nor the space group). With the space group asked for, the response rows are formed on its
/// irreducible points and the gradient sweeps run on the operations that keep the densities.
pub fn excited_forces<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &super::response::gradient::Request,
) -> Result<(Output, super::response::gradient::Forces)> {
    let mut built = built_on::<R>(ctx, problem, false, false)?;
    built.solid.time_reversal = false;
    // With the space group asked for, the response is solved on its irreducible points and the
    // gradient sweeps run on the operations that keep the densities of the excited state.
    let group = if symmetry_request(&problem.options)?.is_some() {
        Some(built_on::<R>(ctx, problem, true, false)?)
    } else {
        None
    };
    let grouped = group.as_ref().map(|g| &g.solid);
    if problem.options.spinor {
        let (output, state) = built.solid.solve_spinor_state(
            &built.basis,
            &problem.options,
            &problem.options.spinor_starts,
        )?;
        let mesh = problem.options.mesh;
        let mut request = request.clone();
        request.mesh_points = mesh[0] * mesh[1] * mesh[2];
        let forces = built.solid.excited_forces_spinor(
            &built.basis,
            &state,
            &problem.options.functional,
            &request,
            grouped,
        )?;
        return Ok((output, forces));
    }
    let (output, state) = built.solid.solve_state(&problem.options)?;
    let mesh = problem.options.mesh;
    let mut request = request.clone();
    request.mesh_points = mesh[0] * mesh[1] * mesh[2];
    let reduce = |densities: &[&[Matrix<R>]]| -> Result<Option<Solid<R>>> {
        let Some(group) = &group else {
            return Ok(None);
        };
        let keep = built.solid.invariant_operations(&group.solid, densities)?;
        if keep.len() < 2 {
            return Ok(None);
        }
        built_subgroup(ctx, problem, &built, &keep)
    };
    let forces = built.solid.excited_forces(
        &built.basis,
        &state,
        &problem.options.functional,
        &request,
        grouped,
        &reduce,
    )?;
    Ok((output, forces))
}

/// The solution and the real-time propagation of the crystal under a step of the vector
/// potential (velocity gauge) on the whole k mesh (both `k` and `-k`). On a chain or a layer the
/// Hartree potential is the truncated one of the SCF, the current is per volume of the cell as
/// given (vacuum included, as in the linear response) and the mesh has one point across the
/// vacuum. A hybrid functional on a k mesh takes its exact exchange over the pairs of the mesh;
/// with a density fit or `fold_mesh` it runs on the Gamma supercell.
pub fn real_time<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &super::solid::realtime::Request,
) -> Result<(Output, super::solid::realtime::RealTime)> {
    let mesh = problem.options.mesh;
    let hybrid = mandacaru_models::functional(&problem.options.functional)?
        .screened_exchange
        .is_some();
    let folds = hybrid && mesh != [1, 1, 1] && (problem.options.fold_mesh || fit_of(problem)?);
    let problem = if folds {
        supercell(problem)
    } else {
        problem.clone()
    };
    let norm = request.direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    // A zero direction keeps no group (the propagation refuses it).
    let field = (norm > 0.).then(|| request.direction.map(|v| v / norm));
    if problem.options.spinor {
        // The kick is odd under time reversal: both k and -k, on the little group of the field.
        let Built {
            mut solid, basis, ..
        } = built_along::<R>(ctx, &problem, false, false, field)?;
        solid.time_reversal = false;
        let (output, state) =
            solid.solve_spinor_state(&basis, &problem.options, &problem.options.spinor_starts)?;
        let run = solid.real_time_spinor(&state, &basis, &problem.options, request)?;
        return Ok((output, run));
    }
    let Built { mut solid, .. } = built_along::<R>(ctx, &problem, false, false, field)?;
    // A propagated state has no time reversal: `k` and `-k` are two points.
    solid.time_reversal = false;
    let (output, state) = solid.solve_state(&problem.options)?;
    let run = solid.real_time(&state, &problem.options, request)?;
    Ok((output, run))
}
