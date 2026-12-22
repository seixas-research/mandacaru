//! A periodic all-electron calculation from a geometry and a basis recipe: the basis, the grid and
//! the solution, with the derivatives of the energy by central differences of the solved energy
//! (the basis functions are fixed in Bohr, so the strain derivative carries every Pulay term).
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

/// The solution and, when asked, the analytic derivatives.
pub fn solve_with_forces<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    forces: bool,
    stress: bool,
) -> Result<(Output, Option<Analytic>)> {
    let shifted = problem.options.shifted;
    if shifted.iter().any(|&s| s)
        && (problem.options.mesh != [1, 1, 1]
            && mandacaru_models::functional(&problem.options.functional)?
                .screened_exchange
                .is_some())
    {
        return Err(invalid(
            "a hybrid functional on a k mesh folds into a Gamma-centered supercell: use kpts={'size': ..., 'gamma': True}",
        ));
    }
    if problem.options.mesh != [1, 1, 1]
        && mandacaru_models::functional(&problem.options.functional)?
            .screened_exchange
            .is_some()
    {
        return folded::<R>(ctx, problem, forces, stress);
    }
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
    let solid = Solid::<R>::with_symmetry(
        ctx,
        &basis,
        &cell,
        (&problem.numbers, &geometry.charges()),
        &problem.positions,
        &levels,
        super::lattice::mesh_with(problem.options.mesh, shifted)?,
        symmetry_request(&problem.options)?,
    )?;
    let (output, state) = solid.solve_state(&problem.options)?;
    let forces = if forces || stress {
        Some(super::gradient::derivatives(
            &solid, &state, &basis, stress,
        )?)
    } else {
        None
    };
    Ok((output, forces))
}

/// The tolerance (Bohr) of the space group the grid is made invariant under, or `None` when the
/// option is off or the functional is a hybrid (its exact exchange runs on the full grid).
fn symmetry_request(options: &super::Options) -> Result<Option<f64>> {
    if !options.symmetry {
        return Ok(None);
    }
    let tolerance = options.symmetry_tolerance;
    if !(tolerance > 0. && tolerance <= 1e-3) {
        return Err(invalid("the symmetry tolerance must lie in (0, 1e-3] Bohr"));
    }
    let hybrid = mandacaru_models::functional(&options.functional)?
        .screened_exchange
        .is_some();
    Ok((!hybrid).then_some(tolerance))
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
        super::lattice::mesh_with(problem.options.mesh, problem.options.shifted)?,
        if symmetric {
            symmetry_request(&problem.options)?
        } else {
            None
        },
    )?;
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
    let n = problem.options.mesh;
    let atoms = problem.numbers.len();
    let mut big = problem.clone();
    big.options.mesh = [1, 1, 1];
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
    forces: bool,
    stress: bool,
) -> Result<(Output, Option<Analytic>)> {
    let n = problem.options.mesh;
    let copies = (n[0] * n[1] * n[2]) as f64;
    let atoms = problem.numbers.len();
    let big = supercell(problem);
    let (mut output, analytic) = solve_with_forces::<R>(ctx, &big, forces, stress)?;
    for v in [
        &mut output.energy,
        &mut output.kinetic,
        &mut output.electron_nuclear,
        &mut output.hartree,
        &mut output.exchange_correlation,
        &mut output.nuclear_repulsion,
        &mut output.entropy_term,
        &mut output.exact_exchange,
        &mut output.grid_electrons,
    ] {
        *v /= copies;
    }
    output.kpoints = vec![([0.; 3], 1.)];
    let analytic = analytic.map(|(f, s)| (f[..atoms].to_vec(), s));
    Ok((output, analytic))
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
    let mut hf = problem.clone();
    hf.options.functional = "hf".into();
    Ok(model_of::<R>(ctx, &hf, None)?.0)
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
    let (model, report) = model_of::<R>(ctx, problem, Some((active, threshold)))?;
    Ok((model, report.ok_or_else(|| invalid("no embedding report"))?))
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
) -> Result<(Vec<[f64; 3]>, R, R)> {
    let mut hf = problem.clone();
    hf.options.functional = "hf".into();
    let f = fold_and_solve::<R>(ctx, &hf)?;
    let (forces, energy, stationarity) = f
        .solid
        .relaxed_variational_forces(ctx, &f.basis, &f.state, orbitals, densities)?;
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
    Ok((per_cell, energy, stationarity))
}

fn model_of<R: MolecularReal>(
    ctx: &Context,
    problem: &Problem,
    embedding: Option<(&[usize], f64)>,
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
    if let Some((active, threshold)) = embedding {
        if let Some(&bad) = active.iter().find(|&&a| a >= atoms) {
            return Err(invalid(format!(
                "active atom {bad} is not an atom of the cell"
            )));
        }
        let all: Vec<usize> = (0..copies)
            .flat_map(|c| active.iter().map(move |&a| c * atoms + a))
            .collect();
        let (model, report) =
            solid.embedded_model(ctx, &problem.options, &state, (&all, threshold))?;
        return Ok(((model, output.energy), Some(report)));
    }
    Ok(((solid.model(ctx, &state)?, output.energy), None))
}
