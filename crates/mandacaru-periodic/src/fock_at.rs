//! The Kohn-Sham matrices and the energy of a Gamma-point crystal at density matrices given from
//! outside, and the crystal of a supercell as its own unit cell.
//!
//! The SCF finds the density that its own matrices produce. A caller that holds the density
//! (an embedding: the density of a subsystem, of the whole system, of the part of a supercell
//! that is not translation invariant) needs the matrices and the energy of that density: the
//! same composition the SCF's iteration and the force's output fields make, outside the loop.
//! A density that is not invariant under the primitive lattice is a density of the supercell,
//! so [`supercell_setup`] builds the crystal whose unit cell is the supercell: the primitive
//! lattice scaled by the mesh, the atoms of every cell repeated cell by cell (the first mesh
//! index slowest, the primitive atoms in order inside a cell), the grid scaled by the mesh,
//! Gamma only, no symmetry. Its basis functions are the primitive ones, `R m + mu`.
use crate::real::PeriodicReal;
use crate::setup::{create_setup_with_ghosts, PeriodicSetup};
use crate::{invalid, solver, terms, Crystal};
use mandacaru_communications::Ranks;
use mandacaru_math::{archive::Scalar, fft::Fft3, Context, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// The setup of the `mesh` supercell of `setup` as a crystal of its own: Gamma only, symmetry
/// off, the grid and the lattice scaled by the mesh, the filter and the smearing pinned to the
/// primitive's, the atoms of cell `R` (the first index slowest) at the fractional positions
/// `(x + R) / mesh`.
pub fn supercell_setup(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
) -> Result<PeriodicSetup> {
    if mesh.contains(&0) {
        return Err(invalid("a supercell mesh needs at least one cell per axis"));
    }
    let mut input = setup.recipe.clone().ok_or_else(|| {
        mandacaru_math::Error::Unsupported(
            "this setup holds no request to build its supercell from".into(),
        )
    })?;
    let primitive = input.atoms.len();
    let mut atoms = Vec::with_capacity(primitive * mesh[0] * mesh[1] * mesh[2]);
    let mut directions = Vec::with_capacity(atoms.capacity());
    let mut ghosts = Vec::with_capacity(atoms.capacity());
    for i in 0..mesh[0] {
        for j in 0..mesh[1] {
            for k in 0..mesh[2] {
                for (a, atom) in input.atoms.iter().enumerate() {
                    let mut copy = atom.clone();
                    let shift = [i as f64, j as f64, k as f64];
                    copy.fractional =
                        std::array::from_fn(|x| (atom.fractional[x] + shift[x]) / mesh[x] as f64);
                    atoms.push(copy);
                    directions.push(setup.directions.get(a).copied().unwrap_or([0., 0., 1.]));
                    ghosts.push(setup.is_ghost(a));
                }
            }
        }
    }
    // A per-atom provenance list follows its atoms into every cell (the order of the loop above);
    // a per-species one is unchanged.
    if let Some(files) = input.dataset_files.as_mut() {
        if files.len() == primitive {
            let per_atom = files.clone();
            *files = (0..mesh[0] * mesh[1] * mesh[2])
                .flat_map(|_| per_atom.iter().cloned())
                .collect();
        }
    }
    input.atoms = atoms;
    for axis in 0..3 {
        for x in 0..3 {
            input.lattice[(x, axis)] *= mesh[axis] as f64;
        }
    }
    input.grid_shape = std::array::from_fn(|a| setup.pins.grid_shape[a] * mesh[a]);
    input.mesh = None;
    input.kpoints_frac = vec![[0.; 3]];
    input.weights = vec![1.];
    input.symmetry = false;
    input.collinear.time_reversal = false;
    input.filter_cutoff = Some(setup.pins.filter_cutoff);
    input.sigma = Some(setup.pins.sigma);
    create_setup_with_ghosts(ctx, input, directions, ghosts, setup.datasets.clone())
}

/// The setup of `setup` on the unreduced Gamma-centered `mesh` (every point of the mesh, weight
/// `1 / n`, symmetry off, the filter cutoff and ion width of `setup` kept): the crystal whose
/// Bloch states a k-mesh embedding partitions. The same cell, atoms and basis; only the sampling
/// changes. A mesh point's matrices are the Born-von Karman supercell's, folded. The functional
/// is `functional`; `moments` (one per atom, the collinear moments the spin-polarized crystal starts
/// from) make the crystal spin-polarized.
pub fn mesh_setup(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: [usize; 3],
    functional: &str,
    moments: Option<&[f64]>,
) -> Result<PeriodicSetup> {
    if mesh.contains(&0) {
        return Err(invalid("a k mesh needs at least one point per axis"));
    }
    let mut input = setup.recipe.clone().ok_or_else(|| {
        mandacaru_math::Error::Unsupported(
            "this setup holds no request to build its k mesh from".into(),
        )
    })?;
    let count = mesh[0] * mesh[1] * mesh[2];
    input.mesh = None;
    input.kpoints_frac = (0..count)
        .map(|k| crate::wannier::sampling::mesh_point(mesh, k))
        .collect::<Result<Vec<_>>>()?;
    input.weights = vec![1. / count as f64; count];
    input.symmetry = false;
    input.functional = functional.to_string();
    if let Some(moments) = moments {
        if moments.len() != input.atoms.len() {
            return Err(invalid("one initial moment per atom of the cell is needed"));
        }
        for (atom, moment) in input.atoms.iter_mut().zip(moments) {
            atom.moment = *moment;
        }
        input.spin = true;
    }
    input.filter_cutoff = Some(setup.pins.filter_cutoff);
    input.sigma = Some(setup.pins.sigma);
    let directions: Vec<[f64; 3]> = (0..input.atoms.len())
        .map(|a| setup.directions.get(a).copied().unwrap_or([0., 0., 1.]))
        .collect();
    let ghosts: Vec<bool> = (0..input.atoms.len()).map(|a| setup.is_ghost(a)).collect();
    create_setup_with_ghosts(ctx, input, directions, ghosts, setup.datasets.clone())
}

/// The Kohn-Sham matrices (one per density) and the total energy (Hartree, the cell's, the
/// constants of the setup included) of a density.
pub struct Fock<R: PeriodicReal> {
    pub matrices: Vec<DMatrix<Complex<R>>>,
    pub energy: R,
    /// The exchange-correlation slot of the energy (the partial core's included).
    pub xc: R,
}

/// The Kohn-Sham matrices and the energy of the density matrices `densities` of a Gamma-point
/// scalar crystal: one density matrix per spin channel in the crystal's basis (a closed-shell
/// crystal's single one holds both spins, as the SCF's occupations do). A functional of the
/// kinetic density, a screened hybrid, `+U`, a continuum solvent or a field are refused by name:
/// the composition here is the semilocal one.
pub fn fock_at<R: PeriodicReal>(
    c: &Crystal<R>,
    densities: &[DMatrix<Complex<R>>],
) -> Result<Fock<R>>
where
    Complex<R>: Scalar,
{
    if c.points.len() != 1 {
        return Err(invalid(
            "the Kohn-Sham matrix at a given density takes a Gamma-point crystal here: a k mesh \
             goes through `fock_mesh`",
        ));
    }
    fock_mesh(c, densities)
}

/// [`fock_at`] over every k-point of a scalar crystal: `densities` holds one density matrix (in
/// the AO basis of the point, both spins in a closed-shell crystal's) per spin channel and point,
/// spin-major (`spin * points + k`), the weights of the points entering the density as in the
/// SCF; `Fock::matrices` has the same layout, the Kohn-Sham matrix of each point and spin in the
/// AO basis. The energy is the cell's. The points are the crystal's, taken as they are (the
/// whole mesh, not reduced by symmetry, when the matrices are wanted at every k).
pub fn fock_mesh<R: PeriodicReal>(
    c: &Crystal<R>,
    densities: &[DMatrix<Complex<R>>],
) -> Result<Fock<R>>
where
    Complex<R>: Scalar,
{
    let refuse = |what: &str| {
        Err(mandacaru_math::Error::Unsupported(format!(
            "the Kohn-Sham matrix at a given density does not take {what}"
        )))
    };
    let definition = mandacaru_models::functional(&c.functional)?;
    if c.spinor {
        return Err(invalid(
            "the Kohn-Sham matrix at a given density takes a collinear crystal",
        ));
    }
    if definition.requires_tau {
        return refuse("a functional of the kinetic energy density");
    }
    if definition.screened_exchange.is_some() || c.hybrid.is_some() {
        return refuse("a screened hybrid");
    }
    if c.hubbard.is_some() {
        return refuse("DFT+U");
    }
    if c.solvent.is_some() || c.electric_field.is_some() {
        return refuse("a continuum solvent or an electric field");
    }
    let nk = c.points.len();
    if densities.len() != c.spins * nk || densities.iter().any(|d| d.shape() != (c.m, c.m)) {
        return Err(invalid(
            "one density matrix of the crystal's basis per spin channel and k-point",
        ));
    }
    let n = c.grid.index.points();
    let (rho, q) = solver::density(c, densities)?;
    let mut fft = Fft3::<R>::new(&c.context, c.grid.index.shape())?;
    let xc = solver::exchange_correlation_in(c, &mut fft, rho.as_slice(), None)?;
    let potential = solver::local_potential_in(
        c,
        &mut fft,
        rho.as_slice(),
        q.as_slice(),
        xc.potential,
        None,
    )?;
    let mut matrices = Vec::with_capacity(c.spins * nk);
    for spin in 0..c.spins {
        for point in &c.points {
            matrices.push(terms::hamiltonian(
                c,
                point,
                &terms::Potentials {
                    local: &potential.local.as_slice()[spin * n..(spin + 1) * n],
                    moments: potential.moments.as_slice(),
                    kinetic: None,
                    hubbard: None,
                    sphere: None,
                    exchange: None,
                },
                None,
            )?);
        }
    }
    let energies = solver::energy_in(
        c,
        Ranks::whole(),
        &mut fft,
        densities,
        rho.as_slice(),
        q.as_slice(),
        None,
    )?;
    Ok(Fock {
        matrices,
        energy: energies.total(),
        xc: energies
            .get(mandacaru_models::term::EnergySlot::Xc)
            .unwrap_or(R::ZERO),
    })
}

/// The one-body operator of a Gamma-point scalar crystal: its Kohn-Sham matrix at zero density
/// without exchange-correlation (the kinetic and PAW terms, the Gaussian ions' field and the
/// compensation charges' coupling to it), the part no density changes. The same composition as
/// [`fock_at`] with the density and the exchange-correlation potential zero.
pub fn core_at<R: PeriodicReal>(c: &Crystal<R>) -> Result<DMatrix<Complex<R>>>
where
    Complex<R>: Scalar,
{
    if c.points.len() != 1 || c.spinor {
        return Err(invalid(
            "the one-body operator at a given density takes a collinear Gamma-point crystal",
        ));
    }
    let n = c.grid.index.points();
    let empty = vec![DMatrix::<Complex<R>>::zeros(c.m, c.m); c.spins];
    let (zero_density, zero_charge) = solver::density(c, &empty)?;
    let zero_xc = c.context.allocate::<R>(c.spins * n)?;
    let mut fft = Fft3::<R>::new(&c.context, c.grid.index.shape())?;
    let potential = solver::local_potential_in(
        c,
        &mut fft,
        zero_density.as_slice(),
        zero_charge.as_slice(),
        zero_xc,
        None,
    )?;
    terms::hamiltonian(
        c,
        &c.points[0],
        &terms::Potentials {
            local: &potential.local.as_slice()[..n],
            moments: potential.moments.as_slice(),
            kinetic: None,
            hubbard: None,
            sphere: None,
            exchange: None,
        },
        None,
    )
}
