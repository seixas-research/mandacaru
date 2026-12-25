//! A periodic all-electron calculation from a geometry and a basis recipe: the basis, the grid and
//! the solution, with the analytic forces and stress of the converged state (the basis functions
//! are fixed in Bohr, so the strain derivative carries every Pulay term), and the linear-response
//! `U` of the `+U` shells of an insulating cell.
use super::{lattice::Cell, solid::Options, solid::Output, solid::Solid};
use crate::{atom_centered::grid::Level, invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{Context, Geometry, LengthUnit, Result};

#[derive(Clone, Debug)]
pub struct Problem {
    pub numbers: Vec<u8>,
    /// The atoms that are ghosts (empty: none): their basis functions only, no nucleus or electrons.
    pub ghosts: Vec<bool>,
    /// Bohr.
    pub positions: Vec<[f64; 3]>,
    /// One lattice vector per row (Bohr).
    pub cell: [[f64; 3]; 3],
    /// The `NAO-AE` recipe, as the molecular route reads it.
    pub spec: String,
    pub options: Options,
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
/// writes its last Fock matrices there (a hybrid on a k mesh is solved as its supercell, which is
/// the problem the file belongs to).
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
    let folds = options.mesh != [1, 1, 1]
        && mandacaru_models::functional(&options.functional)?
            .screened_exchange
            .is_some()
        && !fit_samples_mesh(problem, derivatives)?;
    if folds || (options.load_state.is_none() && options.save_state.is_none()) {
        return solve_core::<R>(ctx, problem, derivatives);
    }
    let identity = super::state_file::identity(&description::<R>(problem));
    let mut started;
    let problem = match &options.load_state {
        Some(path) => {
            started = problem.clone();
            started.options.guess = super::state_file::load(ctx, path, &identity)?;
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
    /// A hybrid on a k mesh solved for its energy on the mesh itself (the exact exchange per pair
    /// of mesh points): its gradient is the folded supercell's, which is solved when the forces
    /// or stress are asked for.
    Refold { ctx: Context, problem: Box<Problem> },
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
            Held::Refold { ctx, problem } => {
                solve_filed::<R>(ctx, problem, true)?.1.analytic(stress)
            }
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
    if shifted.iter().any(|&s| s)
        && (problem.options.mesh != [1, 1, 1]
            && mandacaru_models::functional(&problem.options.functional)?
                .screened_exchange
                .is_some())
        && !fit_samples_mesh(problem, derivatives)?
    {
        return Err(invalid(
            "a hybrid functional on a k mesh folds into a Gamma-centered supercell: use kpts={'size': ..., 'gamma': True}",
        ));
    }
    if problem.options.mesh != [1, 1, 1]
        && mandacaru_models::functional(&problem.options.functional)?
            .screened_exchange
            .is_some()
        && !fit_samples_mesh(problem, derivatives)?
    {
        return folded::<R>(ctx, problem, derivatives);
    }
    let definition = mandacaru_models::functional(&problem.options.functional)?;
    let double_hybrid = definition
        .double_hybrid
        .zip(definition.screened_exchange.map(|(_, fraction)| fraction));
    if double_hybrid.is_some() && derivatives {
        return Err(mandacaru_math::Error::Unsupported(
            "the forces and stress of a double-hybrid NAO-AE crystal need the analytic second-order gradient, which is not built: use a hybrid or a semilocal functional, or the energy"
                .into(),
        ));
    }
    let (basis, target_level) = build_crystal_basis(ctx, problem)?;
    if problem.options.spinor {
        let solid = solid_from_basis::<R>(ctx, problem, &basis, target_level, true)?;
        let (output, state) =
            solid.solve_spinor_state(&basis, &problem.options, &problem.options.spinor_starts)?;
        return Ok((
            output,
            Held::Spinor {
                basis,
                solid,
                state,
            },
        ));
    }
    let mut options = problem.options.clone();
    options.second_order = double_hybrid.is_some();
    let resolved_mg = options.multigrid_scf.resolve(target_level);
    let mg_eligible = resolved_mg != crate::MultigridScf::Off
        && target_level > 0
        && options.guess.is_empty()
        && options.solvent.is_none()
        && definition.screened_exchange.is_none();

    let (solid, mut output, state) = if mg_eligible {
        match resolved_mg {
            crate::MultigridScf::Cascadic => {
                // 1. Pre-converge on coarse level-0 grid sharing the same Basis, then drop L0.
                let solid_c = solid_from_basis::<R>(ctx, problem, &basis, 0, false)?;
                let mut coarse_opts = options.clone();
                coarse_opts.multigrid_scf = crate::MultigridScf::Off;
                coarse_opts.tolerance = (options.tolerance * 1e3).clamp(1e-5, 1e-4);
                coarse_opts.max_iterations = options.max_iterations.min(45);
                let (coarse_out, _) = ctx.without_progress(|| solid_c.solve_state(&coarse_opts))?;
                let coarse_fock = coarse_out.fock;
                drop(solid_c);
                // 2. Build fine target grid and finish tight SCF warm-started from L0.
                let solid_f = solid_from_basis::<R>(ctx, problem, &basis, target_level, true)?;
                let mut fine_opts = options.clone();
                fine_opts.multigrid_scf = crate::MultigridScf::Off;
                fine_opts.guess = coarse_fock;
                let (out, st) = solid_f.solve_state(&fine_opts)?;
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
            crate::MultigridScf::Off | crate::MultigridScf::Auto => unreachable!(),
        }
    } else {
        let solid = solid_from_basis::<R>(ctx, problem, &basis, target_level, true)?;
        let (out, st) = solid.solve_state(&options)?;
        (solid, out, st)
    };
    if let Some((scale, fraction)) = double_hybrid {
        let (opposite, same) = solid.second_order(ctx, &state, fraction)?;
        output.second_order = (R::constant(scale) * (opposite + same)).report();
        output.energy += output.second_order;
    }
    // The gradient of the exact exchange on a k mesh is that of the folded supercell, not of the
    // state on the mesh: keep the problem, not the state.
    if !derivatives && definition.screened_exchange.is_some() && solid.exact_on_mesh() {
        return Ok((
            output,
            Held::Refold {
                ctx: ctx.clone(),
                problem: Box::new(problem.clone()),
            },
        ));
    }
    Ok((
        output,
        Held::Collinear {
            basis,
            solid,
            state,
        },
    ))
}

/// Whether a hybrid functional on a k mesh takes its exact exchange from the Coulomb-metric
/// density fit sampled on the mesh itself (every mesh point kept, Bloch auxiliary functions per
/// wave vector), not folded into a supercell: the symmetry-free case of the fit `"ri-v"`,
/// collinear or spinor, on a Gamma-centered or a shifted mesh, with or without forces and stress
/// (the localized fit folds the mesh). The exact exchange of the pair route takes the mesh itself
/// for the energy of a collinear mesh only (`derivatives`: forces or stress fold it).
fn fit_samples_mesh(problem: &Problem, derivatives: bool) -> Result<bool> {
    let options = &problem.options;
    if options.mesh == [1, 1, 1] || options.fold_mesh || options.symmetry {
        return Ok(false);
    }
    if mandacaru_models::functional(&options.functional)?
        .screened_exchange
        .is_none()
    {
        return Ok(false);
    }
    let spec: serde_json::Value = serde_json::from_str(&problem.spec)
        .map_err(|e| invalid(format!("the basis specification is not JSON: {e}")))?;
    Ok(match mandacaru_basis::auxiliary::Fit::from_spec(&spec)? {
        Some(_) => mandacaru_models::functional(&options.functional)?
            .double_hybrid
            .is_none(),
        // The exact exchange on the mesh: the pair densities of every pair of mesh points. The
        // second-order correlation of a double hybrid and the `+U` shells fold the mesh.
        None => {
            !derivatives
                && !options.spinor
                && options.hubbard.is_none()
                && mandacaru_models::functional(&options.functional)?
                    .double_hybrid
                    .is_none()
        }
    })
}

/// Build the `NAO-AE` basis and return `(basis, integration_level)` once per problem.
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
        .ok_or_else(|| invalid("the periodic engine takes the NAO-AE basis"))?;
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
    let cell = Cell::new(problem.cell)?;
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
        .map(|&z| Level::preset(level, z))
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
    let kpoints = if magnetic || fit_samples_mesh(problem, false)? {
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
    let solid = match &problem.options.hubbard {
        Some(request) => solid.with_hubbard(basis, request)?,
        None => solid,
    };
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

/// Emit the canonical `[BASIS]` and `[SCF SETUP]` blocks once the NAO-AE basis and periodic
/// quadrature grid are built, immediately before SCF iteration 1.
fn report_crystal_setup<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    basis: &Basis,
    level: u8,
    solid: &Solid<R>,
) {
    let size = serde_json::from_str::<serde_json::Value>(&problem.spec)
        .ok()
        .and_then(|v| v.get("size").and_then(|s| s.as_str()).map(str::to_string))
        .unwrap_or_else(|| "DZP".to_string());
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
        mandacaru_math::progress::Progress::new("setup")
            .text("section", "BASIS")
            .text("name", "NAO-AE")
            .text("size", &size)
            .count("integration_level", usize::from(level))
            .count("m_orbitals", m_orbitals)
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
    ctx.report(|| {
        mandacaru_math::progress::Progress::new("setup")
            .text("section", "SCF SETUP")
            .text("functional", &problem.options.functional)
            .text("mesh", format!("({}, {}, {})", m[0], m[1], m[2]))
            .count("nk_full", solid.full_kpoints.len())
            .count("nk_ibz", solid.kpoints.len())
            .count("symmetry_operations", solid.symmetry_operations())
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
    let cell = Cell::new(problem.cell)?;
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
        .ok_or_else(|| invalid("the periodic engine takes the NAO-AE basis"))?;
    let levels = problem
        .numbers
        .iter()
        .map(|&z| Level::preset(level, z))
        .collect::<Result<Vec<_>>>()?;
    let charges = geometry.charges();
    let solid = Solid::<R>::with_symmetry(
        ctx,
        &basis,
        &cell,
        (&problem.numbers, &charges),
        &problem.positions,
        &levels,
        if merged {
            super::lattice::mesh_with(problem.options.mesh, problem.options.shifted)?
        } else {
            super::lattice::mesh_unreduced(problem.options.mesh, problem.options.shifted)?
        },
        if symmetric {
            symmetry_request(&problem.options)?
        } else {
            None
        },
    )?;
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
            "the bands along a path of a NAO-AE crystal need the point fields of the state: a hybrid functional's exact exchange has none",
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
        let volume = Cell::new(problem.cell)?.volume;
        for i in 0..3 {
            for j in i..3 {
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
                    energies[s] = solve::<R>(ctx, &strained(problem, e))?.energy;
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

/// Full projection-based embedding of a `NAO-AE` crystal according to `spec` (supports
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

fn fold_and_solve<R: MolecularReal>(ctx: &Context, problem: &Problem) -> Result<Folded<R>> {
    if problem.options.shifted.iter().any(|&s| s) {
        return Err(invalid(
            "a quantum method folds the k mesh into a Gamma-centered supercell: use kpts={'size': ..., 'gamma': True}",
        ));
    }
    let atoms = problem.numbers.len();
    let copies: usize = problem.options.mesh.iter().product();
    let mut problem = supercell(problem);
    problem.options.moment = None;
    let cell = Cell::new(problem.cell)?;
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
        .ok_or_else(|| invalid("the periodic engine takes the NAO-AE basis"))?;
    let levels = problem
        .numbers
        .iter()
        .map(|&z| Level::preset(level, z))
        .collect::<Result<Vec<_>>>()?;
    let solid = Solid::<R>::with_charges(
        ctx,
        &basis,
        &cell,
        (&problem.numbers, &geometry.charges()),
        &problem.positions,
        &levels,
        [1, 1, 1],
    )?;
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
    stress: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>, R, R)> {
    ctx.install_pool(|| {
        let mut hf = problem.clone();
        hf.options.functional = "hf".into();
        let f = fold_and_solve::<R>(ctx, &hf)?;
        let (forces, sigma, energy, stationarity) = f
            .solid
            .relaxed_variational_forces(ctx, &f.basis, &f.state, orbitals, densities, stress)?;
        let per_cell = (0..f.atoms)
            .map(|a| {
                std::array::from_fn(|k| {
                    (0..f.copies)
                        .map(|c| forces[c * f.atoms + a][k])
                        .sum::<f64>()
                        / f.copies as f64
                })
            })
            .collect();
        // The stress is intensive: the supercell's equals the cell's.
        Ok((per_cell, sigma, energy, stationarity))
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
/// the crystal at `q = 0`. A hybrid functional on a k mesh runs on the Gamma supercell that mesh
/// folds into (its roots are the zone-folded ones of the cell).
pub fn excitations<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &super::response::Request,
) -> Result<(Output, super::response::Response)> {
    let mesh = problem.options.mesh;
    let hybrid = mandacaru_models::functional(&problem.options.functional)?
        .screened_exchange
        .is_some();
    let (problem, points) = if hybrid && mesh != [1, 1, 1] {
        (supercell(problem), 1)
    } else {
        (problem.clone(), mesh[0] * mesh[1] * mesh[2])
    };
    let mut request = request.clone();
    request.mesh_points = points;
    if problem.options.spinor {
        // A magnetized spinor state has no time reversal: the whole mesh, no merged partners.
        let magnetic = problem
            .options
            .spinor_starts
            .iter()
            .any(|v| v.iter().any(|c| c.abs() > 1e-12));
        let Built { solid, basis, .. } = built_on::<R>(ctx, &problem, false, !magnetic)?;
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

/// The solution and the analytic forces of one Tamm-Dancoff excited state of the closed-shell
/// local-density crystal at Gamma ([`Solid::excited_forces`]).
pub fn excited_forces<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &super::solid::excited::Request,
) -> Result<(Output, super::solid::excited::Forces)> {
    let Built { solid, basis, .. } = built::<R>(ctx, problem, false)?;
    let (output, state) = solid.solve_state(&problem.options)?;
    let forces = solid.excited_forces(&basis, &state, &problem.options.functional, request)?;
    Ok((output, forces))
}

/// The solution and the real-time propagation of the crystal under a step of the vector
/// potential (velocity gauge) on the whole k mesh (both `k` and `-k`). A hybrid functional on a
/// k mesh runs on the Gamma supercell.
pub fn real_time<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    request: &super::solid::realtime::Request,
) -> Result<(Output, super::solid::realtime::RealTime)> {
    let mesh = problem.options.mesh;
    let hybrid = mandacaru_models::functional(&problem.options.functional)?
        .screened_exchange
        .is_some();
    let problem = if hybrid && mesh != [1, 1, 1] {
        supercell(problem)
    } else {
        problem.clone()
    };
    if problem.options.spinor {
        // The kick is odd under time reversal: the whole mesh, both k and -k.
        let Built { solid, basis, .. } = built_on::<R>(ctx, &problem, false, false)?;
        let (output, state) =
            solid.solve_spinor_state(&basis, &problem.options, &problem.options.spinor_starts)?;
        let run = solid.real_time_spinor(&state, &basis, &problem.options, request)?;
        return Ok((output, run));
    }
    let Built { solid, .. } = built_on::<R>(ctx, &problem, false, false)?;
    let (output, state) = solid.solve_state(&problem.options)?;
    let run = solid.real_time(&state, &problem.options, request)?;
    Ok((output, run))
}
