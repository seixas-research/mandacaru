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
    /// The projected matrices of the density's PAW spheres, one block per atom and spin channel
    /// ([`crate::sphere_hartree::SphereHartree::blocks`], in the layout the spheres work in):
    /// the state [`SphereZero::xc_first_order`] expands the spheres' exchange-correlation at.
    /// Empty for a crystal without sphere terms.
    pub sphere_blocks: Vec<Vec<Complex<R>>>,
}

/// The crystal's exact PAW sphere terms at the empty valence density, the point a wavefunction
/// model of the crystal expands them about: the sphere Hartree and exchange-correlation of a
/// density are `E(0) + Tr[O(0) X] + ...`, with the constant `E(0)` and the operator `O(0)` of
/// the empty spheres (`(1/2) X0 DeltaW X0` and `-DeltaW X0` for the Hartree part, which is
/// quadratic: the model takes its remainder as two-body integrals; the exact
/// exchange-correlation remainder at zero and its slope, which are the model's constant and
/// one-body operator). The rest of the exchange-correlation is what a wavefunction replaces.
pub struct SphereZero<R: PeriodicReal> {
    spheres: std::sync::Arc<crate::sphere_hartree::SphereHartree<R>>,
    zero: Vec<Vec<Complex<R>>>,
    at: crate::sphere_hartree::Evaluation<R>,
}

impl<R: PeriodicReal> SphereZero<R> {
    /// The sphere terms of `c` at zero valence density, `None` for a crystal without them.
    pub fn of(c: &Crystal<R>) -> Result<Option<Self>> {
        let Some(spheres) = c.sphere_hartree()? else {
            return Ok(None);
        };
        let working = spheres.working();
        let empty = vec![DMatrix::<Complex<R>>::zeros(c.p, c.p); working.channels()];
        let zero = working.blocks(&empty);
        let at = working.evaluate(&c.context, c.p, &zero)?;
        Ok(Some(Self { spheres, zero, at }))
    }

    /// The spheres' operator at zero density (`p x p`, in the working layout: Hartree and
    /// exchange-correlation) and whether that layout is the dual projector one.
    pub fn operator(&self) -> (&DMatrix<Complex<R>>, bool) {
        (&self.at.operators[0], self.spheres.is_dual())
    }

    /// The spheres' exchange-correlation remainder expanded to first order about zero at the
    /// blocks `toward` of a density ([`Fock::sphere_blocks`]): `xc(0) + Tr[O_xc(0) X]`. Zero
    /// when the spheres' exchange-correlation is the dataset's linearized one.
    pub fn xc_first_order(&self, toward: &[Vec<Complex<R>>]) -> Result<R> {
        Ok(self
            .spheres
            .working()
            .energies_toward(&self.at, &self.zero, toward)?
            .1)
    }
}

/// The Kohn-Sham matrices and the energy of the density matrices `densities` of a Gamma-point
/// scalar crystal: one density matrix per spin channel in the crystal's basis (a closed-shell
/// crystal's single one holds both spins, as the SCF's occupations do). A functional of the
/// kinetic density, a screened hybrid, `+U`, a continuum solvent or a field are refused by name:
/// the composition here is the semilocal one, the SCF's own: the crystal's exact PAW sphere terms
/// are in it ([`fock_mesh`]).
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
/// whole mesh, not reduced by symmetry, when the matrices are wanted at every k). The matrices and
/// the energy are the SCF's own: a crystal whose PAW spheres carry the exact Hartree and
/// exchange-correlation terms ([`Crystal::sphere_hartree`]) has them here, so the energy of the
/// converged density is the crystal's.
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
    // The exact PAW sphere terms of the crystal (its Hartree and, for a semilocal functional, its
    // exchange-correlation inside the spheres) are part of the SCF's operator and energy: the
    // projected density's blocks give the one-center operators and the two energy slots, the way
    // the SCF's last iteration forms them (the state is its own output here).
    let spheres = c.sphere_hartree()?;
    let evaluated = match &spheres {
        Some(spheres) => {
            let working = spheres.working();
            let mut blocks =
                working.blocks(&c.projected_on(Ranks::whole(), densities, spheres.is_dual())?);
            working.complete(c, &mut blocks)?;
            let at = working.evaluate(&c.context, c.p, &blocks)?;
            let (hartree, xc) = working.energies_toward(&at, &blocks, &blocks)?;
            Some((at, hartree, xc, spheres.is_dual(), blocks))
        }
        None => None,
    };
    let mut matrices = Vec::with_capacity(c.spins * nk);
    for spin in 0..c.spins {
        let own = evaluated
            .as_ref()
            .map(|(at, _, _, dual, _)| (&at.operators[spin.min(at.operators.len() - 1)], *dual));
        for point in &c.points {
            matrices.push(terms::hamiltonian(
                c,
                point,
                &terms::Potentials {
                    local: &potential.local.as_slice()[spin * n..(spin + 1) * n],
                    moments: potential.moments.as_slice(),
                    kinetic: None,
                    // The raw layout's operator enters as the SCF gives it, through the
                    // projector-space slot of the one-center operators; the dual layout's has
                    // its own.
                    hubbard: own.filter(|(_, dual)| !*dual).map(|(o, _)| o),
                    sphere: own.filter(|(_, dual)| *dual).map(|(o, _)| o),
                    exchange: None,
                },
                None,
            )?);
        }
    }
    let mut energies = solver::energy_in(
        c,
        Ranks::whole(),
        &mut fft,
        densities,
        rho.as_slice(),
        q.as_slice(),
        None,
    )?;
    if let Some((_, hartree, xc, _, _)) = &evaluated {
        energies.add(mandacaru_models::term::EnergySlot::Hartree, *hartree);
        energies.add(mandacaru_models::term::EnergySlot::Xc, *xc);
    }
    Ok(Fock {
        matrices,
        energy: energies.total(),
        xc: energies
            .get(mandacaru_models::term::EnergySlot::Xc)
            .unwrap_or(R::ZERO),
        sphere_blocks: evaluated.map(|(.., blocks)| blocks).unwrap_or_default(),
    })
}

/// The one-body operator of a Gamma-point scalar crystal: its Kohn-Sham matrix at zero density
/// without the grid's exchange-correlation (the kinetic and PAW terms, the Gaussian ions' field
/// and the compensation charges' coupling to it) and with the spheres' operator at zero valence
/// density ([`SphereZero`]), the part no density changes. The same composition as [`fock_at`]
/// with the density and the grid's exchange-correlation potential zero.
pub fn core_at<R: PeriodicReal>(c: &Crystal<R>) -> Result<DMatrix<Complex<R>>>
where
    Complex<R>: Scalar,
{
    let zero = SphereZero::of(c)?;
    core_with(c, zero.as_ref())
}

/// [`core_at`] with the spheres' state at zero density already formed (`zero` is
/// `SphereZero::of(c)`).
pub fn core_with<R: PeriodicReal>(
    c: &Crystal<R>,
    zero: Option<&SphereZero<R>>,
) -> Result<DMatrix<Complex<R>>>
where
    Complex<R>: Scalar,
{
    if c.points.len() != 1 || c.spinor {
        return Err(invalid(
            "the one-body operator at a given density takes a collinear Gamma-point crystal",
        ));
    }
    let own = zero.map(SphereZero::operator);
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
            hubbard: own.filter(|(_, dual)| !*dual).map(|(o, _)| o),
            sphere: own.filter(|(_, dual)| *dual).map(|(o, _)| o),
            exchange: None,
        },
        None,
    )
}
