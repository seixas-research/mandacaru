//! Parsing of periodic PAW setup specifications from JSON or structured data.
//!
//! Converts geometry (cell, atom positions, species), k-point grid, and options into
//! the Rust types needed to construct a [`super::PeriodicSetup`].

use super::{
    ions::LocalPotential,
    shells::{Radial, Shell, Shells},
    spheres::Projector,
    symmetry::{Geometry, Symmetry},
    PeriodicSetup, Pins,
};
use crate::invalid;
use crate::space_group::{Detection, Magnetism, Tolerances};
use mandacaru_math::{Context, Result, SpatialGrid};
use mandacaru_paw::record::PawDataset;
use nalgebra::Matrix3;
use serde_json::Value;
use std::sync::Arc;

/// A parsed atom specification.
#[derive(Clone, Debug)]
pub struct AtomSpec {
    pub species: usize,
    pub symbol: String,
    pub fractional: [f64; 3],
    pub moment: f64,
}

/// Structured input to construct a [`PeriodicSetup`].
#[derive(Clone, Debug)]
pub struct SetupInput {
    pub lattice: Matrix3<f64>,
    pub grid_shape: [usize; 3],
    pub atoms: Vec<AtomSpec>,
    pub kpoints_frac: Vec<[f64; 3]>,
    pub weights: Vec<f64>,
    /// A Monkhorst-Pack mesh `(size, gamma)` the setup reduces itself (by the operations that keep
    /// it, then time reversal; whole for a magnetic crystal with `symmetry` off and a
    /// non-time-reversal spinor crystal; a hybrid by the same operations when they reduce it
    /// beyond time reversal, its exact exchange rotating the states of each star, and otherwise by
    /// time reversal alone). When set, `kpoints_frac` and `weights` are its output and must be
    /// empty on input.
    pub mesh: Option<([usize; 3], bool)>,
    pub functional: String,
    pub precision: String,
    /// Basis size, such as SZ, DZP or TZ2P.
    pub basis_size: String,
    pub spinor: bool,
    /// Request a collinear two-spin calculation even when moments are zero.
    pub spin: bool,
    pub symmetry: bool,
    /// What a collinear magnet may use beyond the operations that keep each moment.
    pub collinear: CollinearReduction,
    pub filter_cutoff: Option<f64>,
    pub sigma: Option<f64>,
    pub dataset_files: Option<Vec<(String, String)>>,
    pub hubbard_u: Option<mandacaru_models::hubbard_request::Request>,
    pub charge: Option<f64>,
    /// Each element's basis recipe (`paw::basis_recipe::Recipe::from_json`; a `"cutoff"` of
    /// `"auto"` is the grid's Nyquist wave-vector); `None`: the default recipe of `basis_size`.
    pub recipes: Option<std::collections::BTreeMap<String, Value>>,
    /// The projector basis, `"raw"` (the default) or `"dual"`: which projectors the projections
    /// are built from, and the basis of every operator block.
    pub projector_basis: String,
}

/// What a collinear magnet (initial moments, no spin-orbit coupling) may use to reduce its
/// operations and its mesh beyond the operations that keep the moment of every atom. Its
/// antiferromagnetic spin flips (the operations that map an atom onto one of the opposite moment,
/// each combined with the exchange of the up and down channels,
/// [`Magnetism::CollinearFlipping`]) are always kept where the model can average with them and
/// they reduce the mesh ([`SetupInput::spin_flip_declined`] says why they are not).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CollinearReduction {
    /// Pair `k` with `-k` on a mesh the setup reduces although `symmetry` is off: a scalar
    /// collinear Hamiltonian is real in each channel, so the pairing is exact. Refused for a
    /// spinor crystal and for a hybrid, whose exchange is formed over the whole mesh.
    pub time_reversal: bool,
}

impl SetupInput {
    /// Whether any atom carries an initial moment.
    pub fn is_magnetic(&self) -> bool {
        self.atoms.iter().any(|a| a.moment != 0.)
    }

    /// Whether time reversal pairs `k` with `-k` of a magnetic crystal's mesh by request
    /// ([`CollinearReduction::time_reversal`]): a collinear one only.
    fn pairs_magnetic_mesh(&self) -> bool {
        self.collinear.time_reversal && !self.spinor
    }

    /// Whether the setup lets time reversal halve a mesh: not for a magnetic crystal (any atom with
    /// a moment) unless a collinear one was asked to pair `k` with `-k`, nor for a spinor crystal
    /// with two spin channels, whose mesh is whole or reduced by its operations alone. The one
    /// owner of the rule: the reduction below and the run log's `kmesh_symmetry` line
    /// (`KMeshReport::time_reversal`) both read it.
    pub fn halves_mesh_by_time_reversal(&self) -> bool {
        self.halves_mesh_of(self.is_magnetic())
    }

    /// [`Self::halves_mesh_by_time_reversal`] for a crystal that is magnetic or not as `magnetic`
    /// says: the setup built from this request reads it from its own moments, which are what the
    /// crystal is built from.
    pub fn halves_mesh_of(&self, magnetic: bool) -> bool {
        !((magnetic && !self.pairs_magnetic_mesh()) || (self.spinor && self.spin))
    }

    /// Why a request for time reversal on a mesh without operations
    /// ([`CollinearReduction::time_reversal`]) cannot be served (`Some`), or `None`: it can, or it
    /// was not made. An unsupported request raises, so the option never runs a calculation that
    /// ignores it: the setup refuses on this, and `halves_mesh_by_time_reversal` is true whenever
    /// this is `None` and the option is set. A real-time run lists the whole mesh itself
    /// (`optics::realtime` clears the request before it rebuilds its setup), so a field is no
    /// refusal here.
    pub fn time_reversal_refusal(&self) -> Result<Option<&'static str>> {
        if !self.collinear.time_reversal {
            return Ok(None);
        }
        if self.spinor && (self.is_magnetic() || self.spin) {
            return Ok(Some(
                "time reversal does not pair k with -k of a spin-orbit crystal with two spin \
                 channels or initial moments",
            ));
        }
        if self.mesh.is_none() {
            return Ok(Some(
                "time reversal pairs the points of a k mesh the setup reduces: explicit k points \
                 are listed as given",
            ));
        }
        if self.is_magnetic()
            && mandacaru_models::functional(&self.functional)?
                .screened_exchange
                .is_some()
        {
            return Ok(Some(
                "a hybrid functional forms its exact exchange over the whole mesh of a magnetic \
                 crystal: time reversal does not pair its k-points",
            ));
        }
        Ok(None)
    }

    /// Why this collinear magnet keeps only the operations that preserve each moment (`Some`), or
    /// `None` when its model lets it keep the spin-flip operations as well (the setup then keeps
    /// them only where they reduce the mesh, [`SPIN_FLIP_NO_REDUCTION`]). The one owner of the
    /// rule: the setup, the run log and the views read it. A run uses the flips only if every
    /// spin-resolved quantity it symmetrizes is averaged with the exchange of the channels (the
    /// density, the kinetic-energy density and the potentials are; the DFT+U occupations and the
    /// exact exchange of a hybrid are not).
    pub fn spin_flip_declined(&self) -> Result<Option<&'static str>> {
        spin_flip_declined_by(&self.functional, self.hubbard_u.is_some())
    }
}

/// Why a run with this functional (and DFT+U or not) cannot average its spin-resolved quantities
/// with the exchange of the two spin channels, `None` when it can: the part of
/// [`SetupInput::spin_flip_declined`] that is a property of the model, so a view that has no setup
/// asks the same question.
pub fn spin_flip_declined_by(functional: &str, hubbard: bool) -> Result<Option<&'static str>> {
    if hubbard {
        return Ok(Some(
            "the DFT+U occupations are averaged without the exchange of the spin channels",
        ));
    }
    let definition = mandacaru_models::functional(functional)?;
    if definition.screened_exchange.is_some() {
        return Ok(Some(
            "the exact exchange of a hybrid rotates the states of each star without the \
             exchange of the spin channels",
        ));
    }
    if definition.requires_tau {
        return Ok(Some(
            "a meta-GGA's kinetic-energy density is not checked against the whole mesh with \
             the exchange of the spin channels",
        ));
    }
    if definition.nonlocal_b.is_some() {
        return Ok(Some(
            "a nonlocal (rVV10) correlation is not checked against the whole mesh with the \
             exchange of the spin channels",
        ));
    }
    Ok(None)
}

/// Why a collinear magnet whose operations include spin flips keeps only the ones that preserve
/// each moment: the flips would list as many irreducible k points as the operations without them
/// (a flip that is a translation, an inversion or a rotation another operation has), so they cost
/// an exchange in every average and an extra constraint on the state for no saving.
pub const SPIN_FLIP_NO_REDUCTION: &str =
    "they would not reduce the k mesh, so the state stays free to break the exchange";

/// Why a collinear magnet with explicit k points keeps only the operations that preserve each
/// moment: the flips reduce a mesh, and the points are listed as given.
pub const SPIN_FLIP_NO_MESH: &str = "explicit k points have no mesh for them to reduce";

/// Construct a [`PeriodicSetup`] from structured inputs and loaded datasets. Every initial moment
/// points along `+z` (its sign is the moment's): [`create_setup_directed`] aims them.
pub fn create_setup(
    ctx: &Context,
    input: SetupInput,
    datasets: Vec<Arc<PawDataset>>,
) -> Result<PeriodicSetup> {
    let directions = vec![[0., 0., 1.]; input.atoms.len()];
    create_setup_directed(ctx, input, directions, datasets)
}

/// [`create_setup`] with the initial moment of atom `a` along the unit vector `directions[a]`
/// (length `|moment|`): the start of a noncollinear spinor crystal. The magnetic group keeps the
/// operations that map the moment vectors onto themselves ([`Magnetism::Axial`]).
pub fn create_setup_directed(
    ctx: &Context,
    input: SetupInput,
    directions: Vec<[f64; 3]>,
    datasets: Vec<Arc<PawDataset>>,
) -> Result<PeriodicSetup> {
    let ghosts = vec![false; input.atoms.len()];
    create_setup_with(ctx, input, directions, ghosts, datasets, None, true)
}

/// [`create_setup_directed`] with per-atom ghost flags (`true` = basis functions only, `Z = 0`,
/// no PAW projectors, no compensation charges, no local potential).
pub fn create_setup_with_ghosts(
    ctx: &Context,
    input: SetupInput,
    directions: Vec<[f64; 3]>,
    ghosts: Vec<bool>,
    datasets: Vec<Arc<PawDataset>>,
) -> Result<PeriodicSetup> {
    create_setup_with(ctx, input, directions, ghosts, datasets, None, true)
}

/// The setup of a crystal with no atomic-orbital basis: the grid, the ions, the PAW projectors and
/// their moment blocks, the symmetry and the k points, everything the density level of a crystal
/// needs, and no shell (`shells.functions() == 0`), so a basis of plane waves can stand where the
/// orbitals stood ([`PeriodicSetup::medium`]). `input.basis_size` is read for nothing. A DFT+U
/// shell is a table over the projectors, which the setup builds the same way. A ghost
/// atom and a screened hybrid belong to the orbital crystal for now and raise by
/// name. A spinor crystal's moments point along z; [`create_medium_setup_directed`] points them.
pub fn create_medium_setup(
    ctx: &Context,
    input: SetupInput,
    datasets: Vec<Arc<PawDataset>>,
) -> Result<PeriodicSetup> {
    let directions = vec![[0., 0., 1.]; input.atoms.len()];
    create_medium_setup_directed(ctx, input, directions, datasets)
}

/// [`create_medium_setup`] with the initial moment of atom `a` along the unit vector
/// `directions[a]`, the start of a noncollinear spinor crystal ([`create_setup_directed`]).
pub fn create_medium_setup_directed(
    ctx: &Context,
    input: SetupInput,
    directions: Vec<[f64; 3]>,
    datasets: Vec<Arc<PawDataset>>,
) -> Result<PeriodicSetup> {
    let ghosts = vec![false; input.atoms.len()];
    create_setup_with(ctx, input, directions, ghosts, datasets, None, false)
}

/// [`create_setup`] for a crystal in a uniform vector potential along `axis` (the real-time
/// propagation of `optics::realtime`): the operations are the little group of the field
/// ([`Symmetry::keeping_field`]), which the grid fields, the multipoles and the k-mesh
/// reduction all follow, and time reversal no longer pairs `k` with `-k` (the whole mesh is
/// listed whatever `input.collinear.time_reversal` says: a vector potential breaks that pairing,
/// so the request is not honored here and is no refusal). `input.symmetry` off keeps no
/// operation, as for any setup. `directions` are the initial moments' unit vectors of the
/// crystal's SCF (a spinor magnet's unitary operations map them onto themselves, so the group
/// of the field is the SCF's). The k points the reduced mesh lists are moved by `shift`
/// (fractional coordinates of the field's wave vector `A e`, or zero) after the reduction: an
/// operation with `R e = e` maps `k + A e` to `R k + A e`, so the shifted mesh has the stars of
/// the unshifted one and keeps its weights. Explicit k points are listed as given, unshifted.
pub fn create_setup_in_field(
    ctx: &Context,
    input: SetupInput,
    datasets: Vec<Arc<PawDataset>>,
    directions: Vec<[f64; 3]>,
    axis: [f64; 3],
    shift: [f64; 3],
) -> Result<PeriodicSetup> {
    let ghosts = vec![false; input.atoms.len()];
    create_setup_with(
        ctx,
        input,
        directions,
        ghosts,
        datasets,
        Some(InField { axis, shift }),
        true,
    )
}

/// The uniform vector potential of [`create_setup_in_field`].
#[derive(Clone, Copy)]
struct InField {
    axis: [f64; 3],
    shift: [f64; 3],
}

fn create_setup_with(
    ctx: &Context,
    mut input: SetupInput,
    directions: Vec<[f64; 3]>,
    ghosts: Vec<bool>,
    datasets: Vec<Arc<PawDataset>>,
    field: Option<InField>,
    orbitals: bool,
) -> Result<PeriodicSetup> {
    // A meta-GGA the records were not generated with reads their sphere terms for its own
    // functional (`mandacaru_paw::meta_sphere`); every other functional reads them as stored.
    // The shift is formed in the scalar of the calculation.
    let datasets = match mandacaru_math::storage::Precision::parse(&input.precision)? {
        mandacaru_math::storage::Precision::Float32 => {
            <f32 as crate::real::PeriodicReal>::spheres_for(ctx, datasets, &input.functional)?
        }
        mandacaru_math::storage::Precision::Float64 => {
            <f64 as crate::real::PeriodicReal>::spheres_for(ctx, datasets, &input.functional)?
        }
    };
    // The request as given, before the mesh is reduced: what `PeriodicSetup::with_geometry`
    // rebuilds a perturbed cell from.
    let recipe = input.clone();
    if input.atoms.is_empty() {
        return Err(invalid("periodic setup needs at least one atom"));
    }
    if ghosts.len() != input.atoms.len() {
        return Err(invalid("one ghost flag per atom is needed"));
    }
    if ghosts.iter().all(|&g| g) {
        return Err(invalid("periodic setup needs at least one non-ghost atom"));
    }
    for (atom, &is_ghost) in input.atoms.iter().zip(&ghosts) {
        if is_ghost && atom.moment != 0. {
            return Err(invalid(
                "a ghost atom cannot carry an initial magnetic moment",
            ));
        }
    }
    if directions.len() != input.atoms.len()
        || directions
            .iter()
            .any(|d| (d.iter().map(|x| x * x).sum::<f64>() - 1.).abs() > 1e-9)
    {
        return Err(invalid(
            "one unit direction per atom is needed for the initial moments",
        ));
    }
    if input.mesh.is_some() != input.kpoints_frac.is_empty() {
        return Err(invalid(
            "periodic setup needs either a k mesh or explicit k-points",
        ));
    }
    let hybrid = mandacaru_models::functional(&input.functional)?
        .screened_exchange
        .is_some();
    if let Some(request) = &input.hubbard_u {
        request.require_scope(&input.functional, &input.precision)?;
    }
    if let Some(why) = input.time_reversal_refusal()? {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "symmetry='time_reversal' cannot be served: {why}"
        )));
    }
    let (zeta_count, polarization_count) = match input.basis_size.to_ascii_uppercase().as_str() {
        "SZ" => (1, 0),
        "SZP" => (1, 1),
        "DZ" => (2, 0),
        "DZP" => (2, 1),
        "DZ2P" => (2, 2),
        "TZ" => (3, 0),
        "TZP" => (3, 1),
        "TZ2P" => (3, 2),
        "QZ" => (4, 0),
        "QZP" => (4, 1),
        "QZ2P" => (4, 2),
        _ => {
            return Err(mandacaru_math::Error::Unsupported(
                "unsupported native periodic basis size".into(),
            ))
        }
    };
    if input.grid_shape.contains(&0)
        || input.lattice.iter().any(|x| !x.is_finite())
        || input.lattice.determinant().abs() < 1e-12
        || input
            .atoms
            .iter()
            .any(|a| !a.moment.is_finite() || a.fractional.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid("invalid lattice, grid or atom coordinates"));
    }
    if input.mesh.is_none()
        && (input.kpoints_frac.len() != input.weights.len()
            || input.kpoints_frac.iter().flatten().any(|x| !x.is_finite())
            || input.weights.iter().any(|w| !w.is_finite() || *w <= 0.)
            || (input.weights.iter().sum::<f64>() - 1.).abs() > 1e-10)
    {
        return Err(invalid(
            "k-point coordinates and positive normalized weights must agree",
        ));
    }
    if input.atoms.iter().any(|a| a.species >= datasets.len()) {
        return Err(invalid("atom dataset index is out of range"));
    }
    if input
        .atoms
        .iter()
        .any(|a| !a.symbol.is_empty() && a.symbol != datasets[a.species].symbol)
    {
        return Err(invalid("atom symbol does not match its PAW dataset"));
    }
    let has_spin_orbit = input
        .atoms
        .iter()
        .any(|a| !datasets[a.species].spin_orbit.is_empty());
    if let Some(request) = &input.hubbard_u {
        if has_spin_orbit {
            use crate::hubbard_table::Dataset;
            let ds: Vec<Dataset<'_>> = datasets
                .iter()
                .map(|d| Dataset {
                    symbol: &d.symbol,
                    source: "",
                    occupations: d
                        .channels
                        .iter()
                        .map(|(&l, c)| (l as usize, c.occupations.data()))
                        .collect(),
                })
                .collect();
            crate::hubbard_table::check_datasets(request, input.spinor, &ds)?;
        }
    }
    if input.spinor && !has_spin_orbit {
        return Err(invalid(
            "spinor setup needs a dataset with spin-orbit projectors",
        ));
    }
    let relativistic = datasets[input.atoms[0].species].relativistic_exchange;
    if input
        .atoms
        .iter()
        .any(|a| datasets[a.species].relativistic_exchange != relativistic)
    {
        return Err(invalid(
            "datasets mix relativistic and non-relativistic exchange",
        ));
    }
    if input
        .filter_cutoff
        .is_some_and(|v| !v.is_finite() || v <= 0.)
        || input.sigma.is_some_and(|v| !v.is_finite() || v <= 0.)
    {
        return Err(invalid(
            "filter cutoff and sigma must be finite and positive",
        ));
    }
    if let Some(charge) = input.charge {
        if !charge.is_finite() {
            return Err(invalid("cell charge must be finite"));
        }
        let valence_sum: f64 = input
            .atoms
            .iter()
            .enumerate()
            .filter(|&(i, _)| !ghosts[i])
            .map(|(_, a)| datasets[a.species].valence_charge)
            .sum();
        if valence_sum - charge <= 0.0 {
            return Err(invalid("charged crystal must have positive electron count"));
        }
    }
    if input
        .dataset_files
        .as_ref()
        .is_some_and(|files| files.len() != input.atoms.len() && files.len() != datasets.len())
    {
        return Err(invalid("dataset provenance must match atoms or species"));
    }

    let n_atoms = input.atoms.len();
    let shape = input.grid_shape;

    // Grid step vectors are columns of lattice divided by node counts
    let mut step = [0.; 9];
    for row in 0..3 {
        for col in 0..3 {
            step[row * 3 + col] = input.lattice[(row, col)] / shape[col] as f64;
        }
    }
    let grid = SpatialGrid::new(shape, [0.; 3], step, true)?;

    let spacing = grid
        .step
        .column(0)
        .norm()
        .max(grid.step.column(1).norm())
        .max(grid.step.column(2).norm());

    let k_c = input
        .filter_cutoff
        .unwrap_or_else(|| std::f64::consts::PI / spacing.max(1e-12));

    let sigma = input
        .sigma
        .unwrap_or_else(|| mandacaru_paw::local_split::ion_width(spacing));

    // Compute Cartesian positions and centers
    let mut centers = Vec::with_capacity(n_atoms);
    let mut fractional_atoms = Vec::with_capacity(n_atoms);
    let mut atoms_species = Vec::with_capacity(n_atoms);
    let mut atomic_numbers = Vec::with_capacity(n_atoms);
    let mut moments = Vec::with_capacity(n_atoms);

    for (i, a) in input.atoms.iter().enumerate() {
        let f = nalgebra::Vector3::new(a.fractional[0], a.fractional[1], a.fractional[2]);
        let c = input.lattice * f;
        centers.push([c[0], c[1], c[2]]);
        fractional_atoms.push(a.fractional);
        atoms_species.push(a.species);
        let z = if ghosts[i] {
            0
        } else {
            datasets[a.species].atomic_number
        };
        atomic_numbers.push(z);
        moments.push(a.moment);
    }

    // The recipes are written into the snapshot whole (and its load refuses a map longer than the
    // atom list): a recipe for an element the structure does not have is refused here, by name,
    // rather than saved and refused on load.
    if let Some(table) = &input.recipes {
        let present: Vec<&str> = input
            .atoms
            .iter()
            .map(|a| &*datasets[a.species].symbol)
            .collect();
        let extra: Vec<&str> = table
            .keys()
            .map(String::as_str)
            .filter(|symbol| !present.contains(symbol))
            .collect();
        if !extra.is_empty() {
            return Err(invalid(format!(
                "the setup block: recipe lists element recipes for {}, which the structure does not have",
                extra.join(", ")
            )));
        }
    }

    // Build minimal SZ basis from datasets
    let basis_stage = ctx.stage("setup basis tables");
    let mut shells_vec = Vec::new();
    let mut tables = Vec::new();
    let mut function_atom = Vec::new();
    let mut function_m = Vec::new();
    let mut function_table = Vec::new();
    let mut row_idx = 0;
    // Radial data are independent of the atom's position. Share the splines and
    // description tables for every atom using the same dataset.
    use mandacaru_paw::{basis_recipe, basis_recipe::Recipe};
    let recipe_of = |symbol: &str| -> Result<Recipe> {
        match &input.recipes {
            None => Ok(Recipe::new(zeta_count, polarization_count, Some(k_c))),
            Some(table) => Recipe::from_json(
                table.get(symbol).ok_or_else(|| {
                    invalid(format!("the basis recipes name no recipe for {symbol}"))
                })?,
                Some(k_c),
            ),
        }
    };
    let mut species_shells: Vec<Option<Vec<(usize, usize, Arc<Radial>)>>> =
        (0..datasets.len()).map(|_| None).collect();

    // A crystal without orbitals forms no shell.
    let shell_atoms = if orbitals { atoms_species.len() } else { 0 };
    for (atom_idx, &species_idx) in atoms_species.iter().enumerate().take(shell_atoms) {
        let ds = &datasets[species_idx];
        let center = centers[atom_idx];

        let cached = if let Some(ref cached) = species_shells[species_idx] {
            cached
        } else {
            let recipe = recipe_of(&ds.symbol)?;
            let (shells, _report) =
                match mandacaru_math::storage::Precision::parse(&input.precision)? {
                    mandacaru_math::storage::Precision::Float64 => {
                        basis_recipe::species(ctx, ds, &recipe)?
                    }
                    mandacaru_math::storage::Precision::Float32 => {
                        basis_recipe::species_in::<f32>(ctx, ds, &recipe)?
                    }
                };
            let mut cached = Vec::with_capacity(shells.len());
            for shell in shells {
                let table_idx = tables.len();
                let radial = Arc::new(Radial::new(ctx, ds.r.as_slice(), &shell.values, None)?);
                tables.push(crate::description::Table {
                    l: shell.l,
                    r: ds.r.as_slice().to_vec(),
                    values: shell.values,
                    confinement: None,
                });
                cached.push((shell.l, table_idx, radial));
            }
            species_shells[species_idx].insert(cached)
        };
        for &(l_usize, table_idx, ref radial) in cached {
            let ms: Vec<i32> = (-(l_usize as i32)..=l_usize as i32).collect();
            let n_m = ms.len();
            let rows: Vec<usize> = (row_idx..row_idx + n_m).collect();
            row_idx += n_m;

            for &m in &ms {
                function_atom.push(atom_idx);
                function_m.push(m);
                function_table.push(table_idx);
            }

            shells_vec.push(Shell {
                center,
                l: l_usize,
                ms,
                rows,
                radial: radial.clone(),
            });
        }
    }

    // The j-resolved spin-orbit projectors are distinct from the scalar raw
    // projectors. Retain their own radial tables and coupling blocks.
    let mut spin_orbit_projectors = Vec::new();
    let mut spin_orbit_couplings = std::collections::BTreeMap::new();
    if input.spinor {
        for (atom, &species) in atoms_species.iter().enumerate() {
            if ghosts[atom] {
                continue;
            }
            let ds = &datasets[species];
            for (&l, entry) in &ds.spin_orbit {
                let channel = ds
                    .channels
                    .get(&l)
                    .ok_or_else(|| invalid("spin-orbit channel has no scalar channel"))?;
                let radials: Vec<_> = entry
                    .projectors
                    .iter()
                    .map(|t| Radial::new(ctx, ds.r.as_slice(), t.as_slice(), None).map(Arc::new))
                    .collect::<Result<_>>()?;
                for m in -(l as i32)..=l as i32 {
                    for (index, radial) in radials.iter().enumerate() {
                        spin_orbit_projectors.push(Projector {
                            atom,
                            l: l as usize,
                            m,
                            index,
                            center: centers[atom],
                            r_cut: channel.r_cut.max(ds.r_cut_local),
                            radial: radial.clone(),
                        });
                    }
                }
                spin_orbit_couplings.insert(
                    (atom, l as usize),
                    mandacaru_models::spin_orbit::Coupling {
                        radial: entry.coupling.shape()[0],
                        values: entry.coupling.data().to_vec(),
                    },
                );
            }
        }
    }
    let shells = Shells::new(shells_vec)?;

    let dual = match input.projector_basis.as_str() {
        "raw" => false,
        "dual" => true,
        other => {
            return Err(invalid(format!(
                "projector_basis must be raw or dual, got {other:?}"
            )))
        }
    };

    // Build Projectors list
    let mut projectors = Vec::new();
    let mut proj_tuples = Vec::new();
    let mut species_projectors: Vec<Option<Vec<(usize, Vec<Arc<Radial>>)>>> =
        (0..datasets.len()).map(|_| None).collect();
    for (atom_idx, &species_idx) in atoms_species.iter().enumerate() {
        if ghosts[atom_idx] {
            continue;
        }
        let ds = &datasets[species_idx];
        let center = centers[atom_idx];
        let cached = if let Some(ref cached) = species_projectors[species_idx] {
            cached
        } else {
            let mut cached = Vec::new();
            for (&l, channel) in &ds.channels {
                if channel.raw_projectors.len() != channel.projectors.len() {
                    return Err(invalid("raw projector count does not match the channel"));
                }
                let tables = if dual {
                    &channel.projectors
                } else {
                    &channel.raw_projectors
                };
                let radials = tables
                    .iter()
                    .map(|t| Radial::new(ctx, ds.r.as_slice(), t.as_slice(), None).map(Arc::new))
                    .collect::<Result<Vec<_>>>()?;
                cached.push((l as usize, radials));
            }
            species_projectors[species_idx].insert(cached)
        };
        for (l_usize, radials) in cached {
            let channel = &ds.channels[&(*l_usize as u32)];

            for m in -(*l_usize as i32)..=*l_usize as i32 {
                for (index, radial) in radials.iter().enumerate() {
                    proj_tuples.push((atom_idx, *l_usize, m, index));
                    projectors.push(Projector {
                        atom: atom_idx,
                        l: *l_usize,
                        m,
                        index,
                        center,
                        r_cut: channel.r_cut.max(ds.r_cut_local),
                        radial: radial.clone(),
                    });
                }
            }
        }
    }

    // Atoms of a species share the immutable local-potential spline; ghost atoms have zero
    // local potential.
    let mut potentials = Vec::with_capacity(n_atoms);
    let mut species_potentials: Vec<Option<LocalPotential>> =
        (0..datasets.len()).map(|_| None).collect();
    let mut zero_potential: Option<LocalPotential> = None;
    for (atom_idx, &species_idx) in atoms_species.iter().enumerate() {
        if ghosts[atom_idx] {
            let pot = match &zero_potential {
                Some(p) => p.clone(),
                None => {
                    let p = LocalPotential::zero(ctx)?;
                    zero_potential = Some(p.clone());
                    p
                }
            };
            potentials.push(pot);
            continue;
        }
        let ds = &datasets[species_idx];
        let pot = if let Some(ref pot) = species_potentials[species_idx] {
            pot
        } else {
            let made = match mandacaru_math::storage::Precision::parse(&input.precision)? {
                mandacaru_math::storage::Precision::Float32 => {
                    LocalPotential::from_dataset_in::<f32>(ctx, ds)?
                }
                mandacaru_math::storage::Precision::Float64 => {
                    LocalPotential::from_dataset(ctx, ds)?
                }
            };
            species_potentials[species_idx].insert(made)
        };
        potentials.push(pot.clone());
    }

    drop(basis_stage);

    // Symmetry operations
    let symmetry_stage = ctx.stage("setup symmetry and mesh");
    let magnetic = input.atoms.iter().any(|a| a.moment != 0.);
    if !input.spinor
        && directions
            .iter()
            .any(|d| d[0].abs() > 1e-9 || d[1].abs() > 1e-9)
    {
        return Err(invalid(
            "an initial moment off the z axis needs a spinor crystal (a spin-orbit dataset)",
        ));
    }
    let spins = if input.spinor {
        1
    } else if input.spin || magnetic {
        2
    } else {
        1
    };
    // A collinear moment pattern keeps the operations that map every atom onto an atom of the SAME
    // element and the SAME signed moment. A nonmagnetic spinor crystal keeps the full space group
    // (carries charge alone). A magnetic spinor crystal keeps the magnetic little group: unitary
    // ops preserving (det R) R m_a = m_{s(a)} and anti-unitary ops T * g preserving -(det R) R m_a = m_{s(a)}.
    let spin_rotation_free = !input.spinor || (!input.spin && !magnetic);
    let magnetic_spinor = input.spinor && magnetic;
    // A hybrid's exchange rotates the states of the listed points to their stars (`periodic::star`):
    // the setup reduces its mesh by the space group only when it builds the mesh itself.
    let hybrid_reducible = !hybrid || input.mesh.is_some();
    let max_l = 4.max(
        atoms_species
            .iter()
            .map(|&species| {
                2 * datasets[species]
                    .channels
                    .keys()
                    .copied()
                    .max()
                    .unwrap_or(0) as usize
            })
            .max()
            .unwrap_or(0),
    );
    let mut spin_flip_declined: Option<&'static str> = None;
    let symmetry = if input.symmetry && (spin_rotation_free || magnetic_spinor) && hybrid_reducible
    {
        let vectors: Vec<[f64; 3]> = moments
            .iter()
            .zip(&directions)
            .map(|(&m, d)| [m * d[0], m * d[1], m * d[2]])
            .collect();
        // One detection: collinear moments keep the operations that map each atom onto an atom of
        // its species and moment class; a magnetic spinor crystal keeps the magnetic little group
        // (unitary and anti-unitary operations); a nonmagnetic one keeps the space group.
        let tolerances = Tolerances::DEFAULT;
        let mut magnetism = Magnetism::of(input.spinor, &vectors, &tolerances)?;
        // A real-time propagation keeps the operations that preserve each moment: it averages no
        // spin-resolved field with an exchange of the channels.
        if field.is_none() {
            magnetism = magnetism.with_spin_flips();
        }
        let geom = Geometry {
            lattice: input.lattice,
            fractional: &fractional_atoms,
            species: &atomic_numbers,
            grid: shape,
            tolerances,
            max_l,
        };
        // The detection asks for the operations that exchange the spin channels, and the setup
        // keeps them where they pay: only a plain semilocal run can average with the exchange,
        // and it does so only when the flips list fewer irreducible k points than the operations
        // that keep every moment (else they cost an exchange in every average and a constraint on
        // the state for no saving). The reason it does not is recorded, and only for a structure
        // that has an operation to decline.
        let detection = Symmetry::detect(ctx, &geom, &magnetism)?;
        let space_group = if detection.flipped_count() == 0 {
            Symmetry::from_detection(detection, &geom)?
        } else {
            let plain = |from: Detection| Symmetry::from_detection(from.without_flips(), &geom);
            if let Some(why) = input.spin_flip_declined()? {
                spin_flip_declined = Some(why);
                plain(detection)?
            } else if let Some((size, gamma)) = input.mesh {
                let flipping =
                    Symmetry::from_detection(detection, &geom)?.keeping_mesh(size, gamma)?;
                let with = flipping.mesh(ctx, size, gamma)?.points.len();
                let without = flipping.mesh_without_flips(ctx, size, gamma)?.points.len();
                if with < without {
                    flipping
                } else {
                    spin_flip_declined = Some(SPIN_FLIP_NO_REDUCTION);
                    plain(flipping.detection().clone())?
                }
            } else {
                spin_flip_declined = Some(SPIN_FLIP_NO_MESH);
                plain(detection)?
            }
        };
        Some(match field {
            Some(in_field) => space_group.keeping_field(in_field.axis)?,
            None => space_group,
        })
    } else {
        None
    };

    // The k mesh, reduced here when the request names one.
    let mut symmetry = symmetry;
    if let Some((size, gamma)) = input.mesh {
        let whole = field.is_some() || !input.halves_mesh_by_time_reversal();
        let reduced = if let Some(sym) = symmetry.take() {
            let kept = sym.keeping_mesh(size, gamma)?;
            let reduced = kept.mesh(ctx, size, gamma)?;
            let baseline = if hybrid {
                Some(crate::spectrum::mesh(ctx, size, gamma, &[], !whole)?)
            } else {
                None
            };
            match baseline {
                // Keep the operations only when they reduce the mesh beyond the zero-op baseline
                // (time-reversal halved when !whole; whole mesh when magnetic).
                Some(base) if base.points.len() == reduced.points.len() => {
                    crate::spectrum::mesh(ctx, size, gamma, &[], !whole)?
                }
                _ => {
                    symmetry = Some(kept);
                    reduced
                }
            }
        } else {
            // Without operations the mesh is halved by time reversal alone (whole when magnetic).
            crate::spectrum::mesh(ctx, size, gamma, &[], !whole)?
        };
        input.kpoints_frac = reduced.points.clone();
        input.weights = reduced.weights.clone();
        if let Some(in_field) = field {
            for point in &mut input.kpoints_frac {
                for (value, shift) in point.iter_mut().zip(in_field.shift) {
                    *value += shift;
                }
            }
        }
    }
    drop(symmetry_stage);
    // A hybrid + U crystal outside the gated cases (a spinor) is refused by name.
    if input.hubbard_u.is_some() {
        mandacaru_models::hubbard_request::check_crystal_case(&input.functional, input.spinor)?;
    }

    // Convert fractional k-points to Cartesian k-points: k = 2 pi (lattice^-1)^T f
    let inv_lattice = input
        .lattice
        .try_inverse()
        .ok_or_else(|| invalid("singular crystal lattice matrix"))?;
    let rec_lattice = 2.0 * std::f64::consts::PI * inv_lattice.transpose();

    let mut kpoints_cart = Vec::with_capacity(input.kpoints_frac.len());
    for f in &input.kpoints_frac {
        let f_vec = nalgebra::Vector3::new(f[0], f[1], f[2]);
        let k = rec_lattice * f_vec;
        kpoints_cart.push([k[0], k[1], k[2]]);
    }

    // Compensation shapes channels: (atom, l, m)
    let mut channels = Vec::new();
    for (atom_idx, &species_idx) in atoms_species.iter().enumerate() {
        if ghosts[atom_idx] {
            continue;
        }
        let ds = &datasets[species_idx];
        let max_l = ds.channels.keys().copied().max().unwrap_or(0) as usize;
        let l_max = 2 * max_l;
        for l in 0..=l_max {
            for m in -(l as i32)..=l as i32 {
                channels.push((atom_idx, l, m));
            }
        }
    }

    // Pins
    let alias_ops = mandacaru_math::reciprocal::operation_count(ctx, &grid)?;
    let pins = Pins {
        sigma,
        filter_cutoff: k_c,
        grid_shape: shape,
        alias_operations: alias_ops,
        dense_cutoff: super::shapes::dense_cutoff(sigma),
        compensation_cutoff: super::shapes::COMPENSATION_CUTOFF,
        truncation: None,
        exchange_targets: false,
    };

    let precision = mandacaru_math::storage::Precision::parse(&input.precision)?;

    let point_group = if let Some(ref sym) = symmetry {
        Some(sym.to_point_group(n_atoms)?)
    } else {
        None
    };
    // The same operations in the form a snapshot's `setup` block carries (`description::parse`):
    // integer rotations row by row, fractional translations and the atom map of each.
    let operations = symmetry.as_ref().filter(|sym| !sym.is_empty()).map(|sym| {
        let mut map = vec![0; n_atoms];
        let mut out = crate::description::Operations {
            rotations: vec![],
            translations: vec![],
            atom_maps: vec![],
            anti_unitary: sym.anti_unitary_flags().map(<[bool]>::to_vec),
        };
        for k in 0..sym.len() {
            let w = sym.rotation(k);
            let mut r = [0i32; 9];
            for i in 0..3 {
                for j in 0..3 {
                    r[3 * i + j] = w[(i, j)];
                }
            }
            out.rotations.push(r);
            out.translations.push(sym.translation(k));
            sym.atom_map(k, &mut map);
            out.atom_maps.push(map.clone());
        }
        out
    });

    let dataset_files: Vec<(String, String)> = match input.dataset_files {
        Some(ref files) if files.len() == atoms_species.len() => files.clone(),
        Some(ref files) if files.len() == datasets.len() => {
            atoms_species.iter().map(|&sp| files[sp].clone()).collect()
        }
        _ => atoms_species
            .iter()
            .map(|&sp| (datasets[sp].symbol.clone(), String::new()))
            .collect(),
    };

    let hubbard = if let Some(ref request) = input.hubbard_u {
        use crate::{
            hubbard_table::build_paw_in, hubbard_table::PawLayout,
            hubbard_table::Projector as HubbardProjector,
        };
        let labels: Vec<_> = projectors
            .iter()
            .map(|p| HubbardProjector {
                symbol: datasets[atoms_species[p.atom]].symbol.clone(),
                basis: input.projector_basis.clone(),
                atom: p.atom,
                l: p.l,
                m: p.m as i64,
                index: p.index,
            })
            .collect();
        let sources: Vec<_> = (0..datasets.len())
            .map(|species| {
                atoms_species
                    .iter()
                    .position(|&s| s == species)
                    .map(|atom| dataset_files[atom].0.clone())
                    .unwrap_or_default()
            })
            .collect();
        let build = match mandacaru_math::storage::Precision::parse(&input.precision)? {
            mandacaru_math::storage::Precision::Float32 => build_paw_in::<f32>,
            mandacaru_math::storage::Precision::Float64 => build_paw_in::<f64>,
        };
        Some(build(
            ctx,
            request,
            &PawLayout {
                projectors: &labels,
                species_of_atom: &atoms_species,
                species: &datasets,
                sources: &sources,
                moments: &moments,
                spin_orbit: input.spinor,
            },
        )?)
    } else {
        None
    };

    let description = Some(crate::description::Description::from_parts(
        ctx,
        sigma,
        tables,
        function_atom,
        function_m,
        function_table,
        proj_tuples,
        point_group,
        centers.clone(),
        dataset_files,
        input.projector_basis.clone(),
        channels.clone(),
        operations,
        Some(crate::description::Recipe {
            mesh: input.mesh,
            basis_size: input.basis_size.clone(),
            symmetry: input.symmetry,
            time_reversal: input.collinear.time_reversal,
            filter_cutoff: input.filter_cutoff,
            moments: input.atoms.iter().map(|a| a.moment).collect(),
            recipes: input.recipes.clone(),
        }),
    )?);

    Ok(PeriodicSetup {
        identity: crate::kept_bands::Identity::fresh(),
        dual,
        grid,
        lattice: input.lattice,
        shells,
        projectors,
        potentials,
        datasets,
        kpoints_cart,
        kpoints_frac: input.kpoints_frac,
        weights: input.weights,
        atoms_species,
        centers,
        channels,
        symmetry,
        spin_flip_declined,
        functional: input.functional,
        precision,
        relativistic,
        spins,
        moments,
        directions,
        spinor: input.spinor,
        time_reversal: input.spinor && !input.spin && !magnetic,
        spin_orbit_projectors,
        spin_orbit_couplings,
        pins,
        constant: 0.0,
        sigma,
        description,
        hubbard,
        charge: input.charge,
        ghosts,
        // The request of a crystal without orbitals rebuilds no perturbed cell: `with_geometry`
        // would build it with the orbitals.
        recipe: orbitals.then_some(recipe),
        solvent: None,
        electric_field: None,
    })
}

/// Parse an optional `electric_field` (V/Angstrom), `dipole_correction` (bool), and
/// `sawtooth_center` (fractional `[0, 1)^3`) specification from request JSON.
pub fn parse_electric_field_json(
    v: &Value,
) -> Result<Option<crate::electric_field::ElectricFieldSpec>> {
    const V_PER_ANG_TO_HA_PER_BOHR: f64 = 1.0 / 51.422_067_476_325_89;
    let has_ef = !v["electric_field"].is_null();
    let dipole_correction = v["dipole_correction"].as_bool().unwrap_or(false);
    if !has_ef && !dipole_correction {
        return Ok(None);
    }
    let field = if has_ef {
        let arr = v["electric_field"]
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| {
                invalid("electric_field must be a 3-element vector [Ex, Ey, Ez] in V/Angstrom")
            })?;
        [
            arr[0]
                .as_f64()
                .ok_or_else(|| invalid("electric_field components must be numbers"))?
                * V_PER_ANG_TO_HA_PER_BOHR,
            arr[1]
                .as_f64()
                .ok_or_else(|| invalid("electric_field components must be numbers"))?
                * V_PER_ANG_TO_HA_PER_BOHR,
            arr[2]
                .as_f64()
                .ok_or_else(|| invalid("electric_field components must be numbers"))?
                * V_PER_ANG_TO_HA_PER_BOHR,
        ]
    } else {
        [0.0, 0.0, 0.0]
    };
    let sawtooth_center = if !v["sawtooth_center"].is_null() {
        let arr = v["sawtooth_center"]
            .as_array()
            .filter(|a| a.len() == 3)
            .ok_or_else(|| invalid("sawtooth_center must be a 3-element fractional vector"))?;
        Some([
            arr[0]
                .as_f64()
                .ok_or_else(|| invalid("sawtooth_center components must be numbers"))?,
            arr[1]
                .as_f64()
                .ok_or_else(|| invalid("sawtooth_center components must be numbers"))?,
            arr[2]
                .as_f64()
                .ok_or_else(|| invalid("sawtooth_center components must be numbers"))?,
        ])
    } else {
        None
    };
    let spec = crate::electric_field::ElectricFieldSpec {
        field,
        dipole_correction,
        sawtooth_center,
    };
    Ok(spec.is_active().then_some(spec))
}

/// Parse an optional `solvent` + `solvent_optical_mode` specification from request JSON.
pub fn parse_solvent_json(v: &Value) -> Result<Option<crate::solvation::SolventModel>> {
    const ALLOWED_SOLVENT_KEYS: &[&str] = &[
        "name",
        "eps_static",
        "eps_optical",
        "surface_tension",
        "rho_min",
        "rho_max",
        "debye_length",
        "optical_mode",
        "electrolyte_conc",
        "ionic_valence",
        "temperature",
        "electrolyte_temperature",
        "pb_mode",
        "ion_exclusion_scale",
    ];
    let orphan_keys = [
        "solvent_optical_mode",
        "electrolyte_conc",
        "ionic_valence",
        "electrolyte_temperature",
        "pb_mode",
        "ion_exclusion_scale",
    ];
    let check_orphans = || -> Result<()> {
        for key in orphan_keys {
            if !v[key].is_null() {
                return Err(invalid(format!(
                    "{key} requires an active solvent=... specification"
                )));
            }
        }
        Ok(())
    };
    let raw = &v["solvent"];
    if raw.is_null() {
        check_orphans()?;
        return Ok(None);
    }
    let mut model = if let Some(name) = raw.as_str() {
        let lower = name.trim().to_ascii_lowercase();
        if lower == "vacuum" || lower == "none" {
            check_orphans()?;
            return Ok(None);
        }
        crate::solvation::SolventModel::preset(name)?
    } else if let Some(obj) = raw.as_object() {
        if let Some(bad) = obj
            .keys()
            .find(|k| !ALLOWED_SOLVENT_KEYS.contains(&k.as_str()))
        {
            return Err(invalid(format!(
                "unknown solvent key {bad:?}; allowed keys are {ALLOWED_SOLVENT_KEYS:?}"
            )));
        }
        let name = obj.get("name").and_then(|s| s.as_str()).unwrap_or("water");
        let lower = name.trim().to_ascii_lowercase();
        let mut base = if lower == "vacuum" || lower == "none" {
            check_orphans()?;
            return Ok(None);
        } else {
            crate::solvation::SolventModel::preset(name)?
        };
        if let Some(v) = obj.get("eps_static").and_then(|x| x.as_f64()) {
            base.eps_static = v;
        }
        if let Some(v) = obj.get("eps_optical").and_then(|x| x.as_f64()) {
            base.eps_optical = v;
        }
        if let Some(v) = obj.get("surface_tension").and_then(|x| x.as_f64()) {
            base.surface_tension = v;
        }
        if let Some(v) = obj.get("rho_min").and_then(|x| x.as_f64()) {
            base.rho_min = v;
        }
        if let Some(v) = obj.get("rho_max").and_then(|x| x.as_f64()) {
            base.rho_max = v;
        }
        if let Some(v) = obj.get("debye_length").and_then(|x| x.as_f64()) {
            base.debye_length = Some(v);
        }
        if let Some(m) = obj.get("optical_mode").and_then(|x| x.as_str()) {
            base.optical_mode = crate::solvation::SolventOpticalMode::parse(m)?;
        }
        base
    } else {
        return Err(invalid("solvent must be a preset string or JSON object"));
    };
    if let Some(m) = v["solvent_optical_mode"].as_str() {
        model.optical_mode = crate::solvation::SolventOpticalMode::parse(m)?;
    }
    let conc = v["electrolyte_conc"]
        .as_f64()
        .or_else(|| raw.get("electrolyte_conc").and_then(|x| x.as_f64()))
        .or_else(|| v["electrolyte"]["concentration_m"].as_f64());
    if let Some(c0) = conc {
        let mut el = model.electrolyte.clone().unwrap_or_default();
        el.concentration_m = c0;
        if let Some(z) = v["ionic_valence"]
            .as_f64()
            .or_else(|| raw.get("ionic_valence").and_then(|x| x.as_f64()))
            .or_else(|| v["electrolyte"]["valence"].as_f64())
        {
            el.valence = z;
        }
        if let Some(t) = v["electrolyte_temperature"]
            .as_f64()
            .or_else(|| v["temperature"].as_f64())
            .or_else(|| raw.get("electrolyte_temperature").and_then(|x| x.as_f64()))
            .or_else(|| raw.get("temperature").and_then(|x| x.as_f64()))
            .or_else(|| v["electrolyte"]["temperature_k"].as_f64())
        {
            el.temperature_k = t;
        }
        if let Some(m) = v["pb_mode"]
            .as_str()
            .or_else(|| raw.get("pb_mode").and_then(|x| x.as_str()))
            .or_else(|| v["electrolyte"]["pb_mode"].as_str())
        {
            el.pb_mode = crate::solvation::PbMode::parse(m)?;
        }
        if let Some(sc) = v["ion_exclusion_scale"]
            .as_f64()
            .or_else(|| raw.get("ion_exclusion_scale").and_then(|x| x.as_f64()))
            .or_else(|| v["electrolyte"]["ion_exclusion_scale"].as_f64())
        {
            el.ion_exclusion_scale = sc;
        }
        model = model.with_electrolyte(el);
    }
    model.validate()?;
    Ok(Some(model))
}

/// Parse an optional constant-potential GC-DFT configuration from request JSON.
pub fn parse_electrochemistry_json(
    v: &Value,
) -> Result<Option<crate::electrochemistry::ElectrochemistryConfig>> {
    let enabled = v["constant_potential"].as_bool().unwrap_or(false);
    if !enabled {
        return Ok(None);
    }
    let mut cfg = crate::electrochemistry::ElectrochemistryConfig::default();
    if let Some(u) = v["target_potential"].as_f64() {
        cfg.target_potential = u;
    }
    if let Some(r) = v["potential_ref"].as_str() {
        cfg.potential_ref = crate::electrochemistry::PotentialReference::parse(r)?;
    }
    if let Some(she) = v["she_reference"].as_f64() {
        cfg.she_reference = she;
    }
    if let Some(tol) = v["potential_tol"].as_f64() {
        cfg.potential_tol = tol;
    }
    if let Some(steps) = v["max_outer_steps"].as_u64() {
        cfg.max_outer_steps = steps as usize;
    }
    if let Some(area) = v["surface_area_bohr2"].as_f64() {
        cfg.surface_area_bohr2 = Some(area);
    }
    Ok(Some(cfg))
}

/// Parse a JSON `"periodic-paw-input"` specification into [`SetupInput`].
/// The initial moment of an atom request and the unit direction it points along. A number is a
/// moment along `+z` (signed); a vector of three is a moment of its length along its direction, a
/// vector along `z` being the number `m_z`.
fn moment_of(value: Option<&Value>) -> Result<(f64, [f64; 3])> {
    let bad = || invalid("atom moment must be finite: a number or a vector of three numbers");
    let Some(value) = value else {
        return Ok((0., [0., 0., 1.]));
    };
    if let Some(m) = value.as_f64() {
        return if m.is_finite() {
            Ok((m, [0., 0., 1.]))
        } else {
            Err(bad())
        };
    }
    let mut vector = [0.; 3];
    let entries = value.as_array().filter(|a| a.len() == 3).ok_or_else(bad)?;
    for (to, entry) in vector.iter_mut().zip(entries) {
        *to = entry.as_f64().filter(|x| x.is_finite()).ok_or_else(bad)?;
    }
    if vector[0] == 0. && vector[1] == 0. {
        return Ok((vector[2], [0., 0., 1.]));
    }
    let length = vector.iter().map(|x| x * x).sum::<f64>().sqrt();
    Ok((length, vector.map(|x| x / length)))
}

/// The unit direction of each atom's initial moment in a request (see [`create_setup_directed`]).
pub fn parse_directions_json(v: &Value) -> Result<Vec<[f64; 3]>> {
    v["atoms"]
        .as_array()
        .map(|atoms| {
            atoms
                .iter()
                .map(|item| moment_of(item.get("moment")).map(|(_, direction)| direction))
                .collect()
        })
        .unwrap_or_else(|| Ok(Vec::new()))
}

/// Per-atom ghost flags (`true` = basis functions only, `Z = 0`) from the request JSON.
pub fn parse_ghosts_json(v: &Value) -> Result<Vec<bool>> {
    let mut ghosts: Vec<bool> = v["atoms"]
        .as_array()
        .map(|atoms| {
            atoms
                .iter()
                .map(|item| match item.get("ghost") {
                    None | Some(Value::Null) => Ok(false),
                    Some(val) => val
                        .as_bool()
                        .ok_or_else(|| invalid("atom ghost must be a boolean")),
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?
        .unwrap_or_default();
    if let Some(arr) = v.get("ghosts").filter(|g| !g.is_null()) {
        let items = arr.as_array().ok_or_else(|| {
            invalid("ghosts must be an array of atom indices or ghost atom specifications")
        })?;
        for item in items {
            if let Some(idx) = item.as_u64().and_then(|u| usize::try_from(u).ok()) {
                if idx >= ghosts.len() {
                    return Err(invalid(format!(
                        "ghost atom index {idx} is out of range for {} atoms",
                        ghosts.len()
                    )));
                }
                ghosts[idx] = true;
            } else if item.is_object() {
                ghosts.push(true);
            } else {
                return Err(invalid(
                    "each ghosts entry must be a nonnegative atom index or a ghost atom object",
                ));
            }
        }
    }
    Ok(ghosts)
}

pub fn parse_input_json(v: &Value) -> Result<SetupInput> {
    if v.get("diffuse").is_some_and(|d| !d.is_null() && d != false) {
        return Err(invalid(
            "the 'diffuse' basis option is for molecules: in a crystal a diffuse \
             shell is nearly linearly dependent on the neighbors' valence \
             functions, and its Bloch sum runs over several times the images of \
             a confined orbital. Drop 'diffuse' for a periodic geometry",
        ));
    }
    if v.get("hubbard").is_some() {
        return Err(mandacaru_math::Error::Unsupported(
            "native periodic setup does not yet support option \"hubbard\"".into(),
        ));
    }
    if v.get("size").is_some() {
        return Err(invalid(
            "misplaced periodic setup option \"size\": set it in each element's \"recipes\" \
             entry rather than at the top level",
        ));
    }
    if v.get("basis").is_some() {
        return Err(invalid(
            "misplaced periodic setup option \"basis\": periodic calculations use PAW-LCAO with \
             \"recipes\" rather than a molecular \"basis\"",
        ));
    }
    // A basis option belongs to an element's recipe (`recipes`), never to the request itself:
    // refused rather than ignored.
    for name in [
        "energy_shift",
        "confinement_potential",
        "polarization_method",
        "zeta_split",
    ] {
        if v.get(name).is_some() {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "the basis option {name:?} is an entry of each element's recipe (\"recipes\"), \
                 not of the request"
            )));
        }
    }
    fn triple(value: &Value, name: &str) -> Result<[f64; 3]> {
        let array = value
            .as_array()
            .ok_or_else(|| invalid(format!("{name} must contain three numbers")))?;
        if array.len() != 3 {
            return Err(invalid(format!("{name} must contain three numbers")));
        }
        let mut out = [0.; 3];
        for (to, value) in out.iter_mut().zip(array) {
            *to = value
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid(format!("{name} must contain three finite numbers")))?;
        }
        Ok(out)
    }
    let lattice_vals = v["lattice"]
        .as_array()
        .ok_or_else(|| invalid("missing lattice in input"))?;
    if lattice_vals.len() != 9 {
        return Err(invalid("lattice must have 9 elements"));
    }
    let mut lattice = Matrix3::zeros();
    for i in 0..3 {
        for j in 0..3 {
            lattice[(i, j)] = lattice_vals[i * 3 + j]
                .as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid("lattice must contain finite numbers"))?;
        }
    }

    let shape_arr = v["grid_shape"]
        .as_array()
        .ok_or_else(|| invalid("missing grid_shape"))?;
    if shape_arr.len() != 3 {
        return Err(invalid("grid_shape must contain three positive integers"));
    }
    let mut grid_shape = [0usize; 3];
    for (to, value) in grid_shape.iter_mut().zip(shape_arr) {
        *to = value
            .as_u64()
            .and_then(|v| usize::try_from(v).ok())
            .filter(|v| *v > 0)
            .ok_or_else(|| invalid("grid_shape must contain three positive integers"))?;
    }

    let mut atoms = Vec::new();
    if let Some(arr) = v["atoms"].as_array() {
        for item in arr {
            let species = match item.get("species") {
                None => 0,
                Some(value) => value
                    .as_u64()
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or_else(|| invalid("atom species must be a nonnegative dataset index"))?,
            };
            let symbol = match item.get("symbol") {
                None => String::new(),
                Some(value) => value
                    .as_str()
                    .ok_or_else(|| invalid("atom symbol must be a string"))?
                    .to_string(),
            };
            let fractional = triple(&item["fractional"], "atom fractional")?;
            let (moment, _) = moment_of(item.get("moment"))?;
            atoms.push(AtomSpec {
                species,
                symbol,
                fractional,
                moment,
            });
        }
    }
    if let Some(arr) = v.get("ghosts").filter(|g| !g.is_null()) {
        let items = arr.as_array().ok_or_else(|| {
            invalid("ghosts must be an array of atom indices or ghost atom specifications")
        })?;
        for item in items {
            if let Some(idx) = item.as_u64().and_then(|u| usize::try_from(u).ok()) {
                if idx >= atoms.len() {
                    return Err(invalid(format!(
                        "ghost atom index {idx} is out of range for {} atoms",
                        atoms.len()
                    )));
                }
            } else if item.is_object() {
                let species = match item.get("species") {
                    None => 0,
                    Some(value) => value
                        .as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| {
                            invalid("ghost species must be a nonnegative dataset index")
                        })?,
                };
                let symbol = match item.get("symbol") {
                    None => String::new(),
                    Some(value) => value
                        .as_str()
                        .ok_or_else(|| invalid("ghost symbol must be a string"))?
                        .to_string(),
                };
                let fractional = triple(&item["fractional"], "ghost fractional")?;
                atoms.push(AtomSpec {
                    species,
                    symbol,
                    fractional,
                    moment: 0.0,
                });
            } else {
                return Err(invalid(
                    "each ghosts entry must be a nonnegative atom index or a ghost atom object",
                ));
            }
        }
    }

    let mut kpoints_frac = Vec::new();
    let mut weights = Vec::new();
    let mesh = match v.get("mesh") {
        None => None,
        Some(value) => {
            if v.get("kpoints").is_some() {
                return Err(invalid("give either 'mesh' or 'kpoints', not both"));
            }
            let size = value["size"]
                .as_array()
                .filter(|a| a.len() == 3)
                .and_then(|a| {
                    a.iter()
                        .map(|x| {
                            x.as_u64()
                                .and_then(|n| usize::try_from(n).ok())
                                .filter(|n| *n > 0)
                        })
                        .collect::<Option<Vec<_>>>()
                })
                .ok_or_else(|| invalid("mesh size must be three positive integers"))?;
            let gamma = value["gamma"]
                .as_bool()
                .ok_or_else(|| invalid("mesh gamma must be a boolean"))?;
            Some(([size[0], size[1], size[2]], gamma))
        }
    };
    if mesh.is_some() {
    } else if let Some(value) = v.get("kpoints") {
        let k_arr = value
            .as_array()
            .filter(|a| !a.is_empty())
            .ok_or_else(|| invalid("kpoints must be a nonempty array"))?;
        for item in k_arr {
            let frac = triple(&item["fractional"], "kpoint fractional")?;
            let w = match item.get("weight") {
                None => 1.,
                Some(value) => value
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| invalid("k-point weight must be finite"))?,
            };
            kpoints_frac.push(frac);
            weights.push(w);
        }
    } else {
        kpoints_frac.push([0., 0., 0.]);
        weights.push(1.0);
    }

    let string_option = |name: &str, default: &str| -> Result<String> {
        match v.get(name) {
            None => Ok(default.to_string()),
            Some(value) => value
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| invalid(format!("{name} must be a string"))),
        }
    };
    let bool_option = |name: &str, default: bool| -> Result<bool> {
        match v.get(name) {
            None => Ok(default),
            Some(value) => value
                .as_bool()
                .ok_or_else(|| invalid(format!("{name} must be a boolean"))),
        }
    };
    let number_option = |name: &str| -> Result<Option<f64>> {
        match v.get(name) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => value
                .as_f64()
                .filter(|x| x.is_finite())
                .map(Some)
                .ok_or_else(|| invalid(format!("{name} must be a finite number"))),
        }
    };
    let functional = string_option("functional", "lda")?;
    let precision = string_option("precision", "float64")?;
    let basis_size = string_option("basis_size", "SZ")?;
    let spinor = bool_option("spinor", false)?;
    let spin = bool_option("spin", false)?;
    // `true` (the space group), `false` (none) or "time_reversal" (no operation, but `k` and `-k`
    // are paired on the mesh of a collinear magnet).
    let (symmetry, pair_time_reversal) = match v.get("symmetry") {
        None => (true, false),
        Some(Value::Bool(flag)) => (*flag, false),
        Some(Value::String(name)) if name == "time_reversal" => (false, true),
        Some(_) => return Err(invalid("symmetry must be True, False or 'time_reversal'")),
    };
    let filter_cutoff = number_option("filter_cutoff")?;
    let sigma = number_option("sigma")?;
    let charge = number_option("charge")?;
    let dataset_files = if let Some(arr) = v["dataset_files"]
        .as_array()
        .or_else(|| v["sites"]["datasets"].as_array())
    {
        let mut files = Vec::new();
        for item in arr {
            let file = item["file"].as_str().unwrap_or("").to_string();
            let sha = mandacaru_paw::digest::pinned_content(item)?.to_string();
            files.push((file, sha));
        }
        Some(files)
    } else {
        None
    };

    let recipes = match v.get("recipes") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_object()
                .ok_or_else(|| invalid("recipes must map element symbols to basis recipes"))?
                .iter()
                .map(|(symbol, recipe)| (symbol.clone(), recipe.clone()))
                .collect(),
        ),
    };
    let projector_basis = string_option("projector_basis", "raw")?;
    Ok(SetupInput {
        mesh,
        recipes,
        projector_basis,
        lattice,
        grid_shape,
        atoms,
        kpoints_frac,
        weights,
        functional,
        precision,
        basis_size,
        spinor,
        spin,
        symmetry,
        collinear: CollinearReduction {
            time_reversal: pair_time_reversal,
        },
        filter_cutoff,
        sigma,
        dataset_files,
        hubbard_u: v
            .get("hubbard_u")
            .filter(|v| !v.is_null())
            .map(|v| mandacaru_models::hubbard_request::Request::parse(&v.to_string()))
            .transpose()?,
        charge,
    })
}
