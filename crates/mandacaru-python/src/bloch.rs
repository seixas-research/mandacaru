//! Bindings of the Bloch methods: the Born-von Karman supercell Hamiltonian, its unfolded
//! mean-field bands, the Lehmann spectral function and the tetrahedron density of states.
//! Validated inputs are copied in, owned arrays come back; the numerics are in
//! `mandacaru_core::{molecular::periodic, molecular::spectral, periodic::tetrahedron}`.
use crate::arrays::{array, copy, error};
use crate::bloch_reference::{reference_of, PyBlochReference, ReferenceHeld};
use crate::context::PyContext;
use crate::geometry::PyGeometry;
use crate::molecular::{Native, PyIntegrals, PyModel, Source};
use crate::quantum::{input_state, Input, Problem, PyQuantumProblem};
use crate::request::{entries, raise};
use mandacaru_math::storage::Precision;
use mandacaru_math::units::HARTREE_TO_EV;
use mandacaru_molecular::bloch_path::bloch_path_spectral_on;
use mandacaru_molecular::periodic::{bloch_spectral_on, correlated_bands_on, BlochReference};
use mandacaru_molecular::spectral::Poles;
use mandacaru_molecular::transform::Model;
use mandacaru_molecular::MolecularIntegrals;
use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};
use mandacaru_periodic::tetrahedron::TetrahedronMesh;
use num_complex::Complex;
use numpy::{
    PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

/// The supercell integrals of the Gamma-centered `mesh` of `primitive`.
#[pyfunction]
#[pyo3(signature=(context, primitive, mesh, *, basis_spec, spacing_bohr, cholesky_tolerance=None, precision="float64"))]
pub fn supercell_integrals(
    py: Python<'_>,
    context: &PyContext,
    primitive: &PyGeometry,
    mesh: [usize; 3],
    basis_spec: &str,
    spacing_bohr: f64,
    cholesky_tolerance: Option<f64>,
    precision: &str,
) -> PyResult<PyIntegrals> {
    let precision = Precision::parse(precision).map_err(error)?;
    let geometry = primitive.inner.clone();
    // A float32 run's integrals are formed in float32: the image-summed orbital stack, the
    // one-body matrices, the Lowdin frame and every consumer.
    match precision {
        Precision::Float64 => Ok(PyIntegrals::wide(
            py.detach(crate::cancel::pooled(&context.inner, || {
                MolecularIntegrals::supercell(
                    &context.inner,
                    &geometry,
                    mesh,
                    basis_spec,
                    spacing_bohr,
                    cholesky_tolerance,
                )
            }))
            .map_err(error)?,
        )),
        Precision::Float32 => Ok(PyIntegrals::float32(
            py.detach(crate::cancel::pooled(&context.inner, || {
                MolecularIntegrals::<f32>::supercell_in(
                    &context.inner,
                    &geometry,
                    mesh,
                    basis_spec,
                    spacing_bohr,
                    cholesky_tolerance,
                )
            }))
            .map_err(error)?,
        )),
    }
}

/// The PAW-LCAO supercell integrals of the Gamma-centered `mesh` of the crystal of a setup request
/// (the request `Context.periodic_problem_from_request` takes, with its dataset files). The crystal
/// is only the source of the supercell's blocks: it is set up at Gamma, with one spin channel, no
/// mesh reduction and no charge (a charged supercell is refused by the Hamiltonian).
#[pyfunction]
#[pyo3(signature=(context, request_json, dataset_paths, mesh, *, cholesky_tolerance=None))]
pub fn paw_supercell_integrals(
    py: Python<'_>,
    context: &PyContext,
    request_json: &str,
    dataset_paths: Vec<String>,
    mesh: [usize; 3],
    cholesky_tolerance: Option<f64>,
) -> PyResult<PyIntegrals> {
    let mut request: serde_json::Value =
        serde_json::from_str(request_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let fields = request
        .as_object_mut()
        .ok_or_else(|| PyValueError::new_err("a setup request is a JSON object"))?;
    fields.insert(
        "mesh".into(),
        serde_json::json!({"size": [1, 1, 1], "gamma": true}),
    );
    fields.insert("spin".into(), serde_json::json!(false));
    fields.insert("symmetry".into(), serde_json::json!(false));
    fields.insert("charge".into(), serde_json::json!(0.0));
    let setup = Arc::new(crate::context::setup_from_request(
        &context.inner,
        &request,
        &dataset_paths,
    )?);
    // The supercell is formed in the scalar of its setup: a float32 setup gives float32 integrals.
    match setup.precision {
        Precision::Float64 => Ok(PyIntegrals::wide(
            py.detach(crate::cancel::pooled(&context.inner, || {
                MolecularIntegrals::paw_supercell(&context.inner, setup, mesh, cholesky_tolerance)
            }))
            .map_err(error)?,
        )),
        Precision::Float32 => Ok(PyIntegrals::float32(
            py.detach(crate::cancel::pooled(&context.inner, || {
                MolecularIntegrals::<f32>::paw_supercell_as(
                    &context.inner,
                    setup,
                    mesh,
                    cholesky_tolerance,
                )
            }))
            .map_err(error)?,
        )),
    }
}

/// The central-difference crystal force of a quantum method on a Gaussian supercell, run by the
/// engine from one request (`session::periodic_quantum`): every primitive atom of `geometry`
/// moves by plus and minus the engine's step along each axis, and each displaced energy per cell
/// is a full calculation (supercell integrals, Hartree-Fock reference, model, problem, ansatz,
/// solve) with the calculator's options. `scf_options`, `problem_options`, `hva` and
/// `solve_options` are the dictionaries the calculator passes to those stages. Returns
/// `{"energies_plus_ha", "energies_minus_ha"}` (`(N, 3)`, Hartree per cell),
/// `"forces_ha_per_bohr"` (`(N, 3)`), `"scheme"`, `"step_bohr"` and `"warnings"` (what the
/// displaced solves reported that a calculation warns about, each naming its displacement).
#[pyfunction]
#[pyo3(signature=(context, geometry, magnetic_moments, mesh, *, method, basis_spec, spacing_bohr, cholesky_tolerance, precision, charge, n_electrons, crystal_orbitals, active_space, representation, truncation, scf_options, problem_options, hva, solve_options))]
#[allow(clippy::too_many_arguments)]
pub fn periodic_quantum_finite_difference_forces<'py>(
    py: Python<'py>,
    context: &PyContext,
    geometry: &PyGeometry,
    magnetic_moments: Vec<f64>,
    mesh: [usize; 3],
    method: &str,
    basis_spec: String,
    spacing_bohr: f64,
    cholesky_tolerance: Option<f64>,
    precision: &str,
    charge: i32,
    n_electrons: Option<usize>,
    crystal_orbitals: &str,
    active_space: Option<String>,
    representation: &str,
    truncation: Option<f64>,
    scf_options: &Bound<'py, PyDict>,
    problem_options: &Bound<'py, PyDict>,
    hva: Option<Bound<'py, PyDict>>,
    solve_options: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_engine::session::periodic_quantum::{
        Electrons, PeriodicQuantum, Request, Supercell,
    };
    let (scf, problem, solve) = (
        entries(scf_options.as_any())?,
        entries(problem_options.as_any())?,
        entries(solve_options.as_any())?,
    );
    let hva = hva.map(|h| entries(h.as_any())).transpose()?;
    let request = PeriodicQuantum::parse(Request {
        method,
        supercell: Supercell {
            mesh,
            basis_spec,
            spacing_bohr,
            cholesky_tolerance,
            precision: Precision::parse(precision).map_err(error)?,
        },
        electrons: Electrons {
            charge,
            n_electrons,
        },
        crystal_orbitals,
        active_space,
        representation,
        truncation,
        scf: &scf,
        problem: &problem,
        hva: hva.as_ref(),
        solve: &solve,
    })
    .map_err(raise)?;
    let geometry = geometry.inner.clone();
    let result = py
        .detach(crate::cancel::pooled(&context.inner, || {
            request.finite_difference_forces(&context.inner, &geometry, &magnetic_moments)
        }))
        .map_err(error)?;
    let n = result.forces.len();
    let rows = |values: Vec<[f64; 3]>| array(py, &[n, 3], values.into_iter().flatten().collect());
    let out = PyDict::new(py);
    out.set_item("energies_plus_ha", rows(result.energies_plus)?)?;
    out.set_item("energies_minus_ha", rows(result.energies_minus)?)?;
    out.set_item("forces_ha_per_bohr", rows(result.forces)?)?;
    out.set_item("scheme", result.scheme)?;
    out.set_item("step_bohr", result.step_bohr)?;
    out.set_item("warnings", result.warnings)?;
    Ok(out)
}

/// `{"mesh", "n_cells", "kpoints", "madelung_ha", "n_primitive", "orbital_cell",
/// "primitive_orbital", "primitive_atom", "primitive_l"}` of a supercell calculation.
#[pyfunction]
pub fn bloch_supercell<'py>(
    py: Python<'py>,
    integrals: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    if let Ok(crystal) = integrals.cast::<PyBlochReference>() {
        return match &crystal.get().held {
            ReferenceHeld::Float64(r) => reference_dict(py, r),
            ReferenceHeld::Float32(r) => reference_dict(py, r),
        };
    }
    let integrals = integrals.cast::<PyIntegrals>()?.borrow();
    crate::molecular::with_molecule!(&integrals.inner, (R, inner) => supercell_dict(py, inner))
}

/// The calculator options a periodic supercell cannot take: an explicit grid, and a kinetic
/// operator other than the spectral one.
#[pyfunction]
pub fn bloch_check_options(explicit_grid: bool, kinetic: &str) -> PyResult<()> {
    if explicit_grid {
        return Err(PyValueError::new_err(
            "the periodic supercell builds its own grid, commensurate with the primitive cell: set grid_spacing instead of grid",
        ));
    }
    if kinetic != "spectral" {
        return Err(PyValueError::new_err(
            "the periodic supercell Hamiltonian uses the spectral kinetic operator, which is periodic on the cell: use kinetic='spectral'",
        ));
    }
    Ok(())
}

/// [`bloch_supercell`] of the reference of a `NAO-AE` crystal.
fn reference_dict<'py, R: Native>(
    py: Python<'py>,
    reference: &BlochReference<R>,
) -> PyResult<Bound<'py, PyDict>> {
    let (supercell, cells) = (&reference.supercell, &reference.cells);
    let k = supercell.kpoints();
    let out = PyDict::new(py);
    out.set_item("mesh", supercell.mesh.to_vec())?;
    out.set_item("n_cells", supercell.n_cells())?;
    out.set_item("kpoints", array(py, &[k.len(), 3], k.concat())?)?;
    out.set_item("madelung_ha", reference.madelung)?;
    out.set_item("n_primitive", cells.n_primitive)?;
    out.set_item("orbital_cell", cells.cell.clone())?;
    out.set_item("primitive_orbital", cells.orbital.clone())?;
    out.set_item("primitive_atom", reference.primitive_atom.clone())?;
    out.set_item("primitive_l", reference.primitive_l.clone())?;
    Ok(out)
}

/// [`bloch_supercell`] of the integrals at their scalar.
fn supercell_dict<'py, R: Native>(
    py: Python<'py>,
    inner: &MolecularIntegrals<R>,
) -> PyResult<Bound<'py, PyDict>> {
    let supercell = inner
        .supercell
        .as_ref()
        .ok_or_else(|| PyValueError::new_err("these integrals are not a periodic supercell"))?;
    let cells = supercell.orbital_cells(&inner.basis).map_err(error)?;
    let k = supercell.kpoints();
    let out = PyDict::new(py);
    out.set_item("mesh", supercell.mesh.to_vec())?;
    out.set_item("n_cells", supercell.n_cells())?;
    out.set_item("kpoints", array(py, &[k.len(), 3], k.concat())?)?;
    out.set_item("madelung_ha", inner.madelung)?;
    out.set_item("n_primitive", cells.n_primitive)?;
    let mut primitive_atom = vec![0usize; cells.n_primitive];
    let mut primitive_l = vec![0usize; cells.n_primitive];
    for (index, orbital) in inner.basis.orbitals.iter().enumerate() {
        primitive_atom[cells.orbital[index]] = supercell.atoms[orbital.atom];
        primitive_l[cells.orbital[index]] = orbital.l;
    }
    out.set_item("orbital_cell", cells.cell)?;
    out.set_item("primitive_orbital", cells.orbital)?;
    out.set_item("primitive_atom", primitive_atom)?;
    out.set_item("primitive_l", primitive_l)?;
    Ok(out)
}

/// Mean-field bands of a supercell reference unfolded onto the primitive cell at `kpoints`
/// (fractional, primitive reciprocal lattice): `{"eigenvalues": (spins, nk, bands),
/// "weights": (spins, nk, bands, n orbitals)}`, Hartree; `bands` is `n`, or `2n` in the one
/// channel of a spinor reference (each band's weight summed over its two spin components).
#[pyfunction]
pub fn bloch_bands<'py>(
    py: Python<'py>,
    mean_field: &Bound<'py, PyAny>,
    kpoints: Vec<[f64; 3]>,
) -> PyResult<Bound<'py, PyDict>> {
    if kpoints.is_empty() {
        return Err(PyValueError::new_err("kpoints cannot be empty"));
    }
    match reference_of(mean_field)? {
        ReferenceHeld::Float64(r) => bands_dict(py, &r, &kpoints),
        ReferenceHeld::Float32(r) => bands_dict(py, &r, &kpoints),
    }
}

/// [`bloch_bands`] at the precision of the reference.
fn bands_dict<'py, R: Native + numpy::Element>(
    py: Python<'py>,
    reference: &BlochReference<R>,
    kpoints: &[[f64; 3]],
) -> PyResult<Bound<'py, PyDict>> {
    let bands = py
        .detach(crate::cancel::pooled(&reference.context, || {
            reference.bands(kpoints)
        }))
        .map_err(error)?;
    let (s, nk, b, n) = (bands.spins, kpoints.len(), bands.bands, bands.n_primitive);
    let out = PyDict::new(py);
    out.set_item("eigenvalues", array(py, &[s, nk, b], bands.eigenvalues)?)?;
    out.set_item("weights", array(py, &[s, nk, b, n], bands.weights)?)?;
    let uniform: Vec<R> = mandacaru_math::derived::uniform_weights(nk)
        .map_err(error)?
        .into_iter()
        .map(R::constant)
        .collect();
    out.set_item("uniform_weights", array(py, &[nk], uniform)?)?;
    Ok(out)
}

/// Correlated quasiparticle bands interpolated from the commensurate mesh onto `kpoints`
/// (fractional, primitive reciprocal lattice) by Fourier-interpolating the quasiparticle shift
/// over the minimum-image Wigner-Seitz supercell vectors and adding it to the unfolded mean-field
/// bands (Decision 2: no clipping, no gap floor): `{"eigenvalues": (spins, nk, bands),
/// "chemical_potential_ha", "removal_edge_ha", "addition_edge_ha"}`, Hartree.
#[pyfunction]
#[pyo3(signature=(mean_field, model, problem, state, kpoints, *, krylov=200))]
pub fn bloch_correlated_bands<'py>(
    py: Python<'py>,
    mean_field: &Bound<'py, PyAny>,
    model: &PyModel,
    problem: &PyQuantumProblem,
    state: Bound<'py, PyAny>,
    kpoints: Vec<[f64; 3]>,
    krylov: usize,
) -> PyResult<Bound<'py, PyDict>> {
    if kpoints.is_empty() {
        return Err(PyValueError::new_err("kpoints cannot be empty"));
    }
    let held = reference_of(mean_field)?;
    let occupations = occupation_state(held.context(), problem, &state)?;
    let nk = kpoints.len();
    match pieces(&held, model, &occupations)? {
        Pieces::Float64(reference, source, o) => correlated_dict(
            py,
            py.detach(crate::cancel::pooled(&reference.context, || {
                correlated_bands_on(&reference.context, reference, source, o, &kpoints, krylov)
            }))
            .map_err(error)?,
            nk,
        ),
        Pieces::Float32(reference, source, o) => correlated_dict(
            py,
            py.detach(crate::cancel::pooled(&reference.context, || {
                correlated_bands_on(&reference.context, reference, source, o, &kpoints, krylov)
            }))
            .map_err(error)?,
            nk,
        ),
    }
}

/// The reference, the model and the state vector of a run at one scalar: the three are of one
/// precision, and a mix of two raises (nothing is rounded between them).
enum Pieces<'a> {
    Float64(
        &'a BlochReference<f64>,
        &'a Model<f64>,
        &'a [(u64, Complex<f64>)],
    ),
    Float32(
        &'a BlochReference<f32>,
        &'a Model<f32>,
        &'a [(u64, Complex<f32>)],
    ),
}

/// The pieces of a run, at the scalar they share.
fn pieces<'a>(
    held: &'a ReferenceHeld,
    model: &'a PyModel,
    occupations: &'a Occupations,
) -> PyResult<Pieces<'a>> {
    match (held, &model.source, occupations) {
        (ReferenceHeld::Float64(r), Source::Float64(m), Occupations::Float64(o)) => {
            Ok(Pieces::Float64(r, m, o))
        }
        (ReferenceHeld::Float32(r), Source::Float32(m), Occupations::Float32(o)) => {
            Ok(Pieces::Float32(r, m, o))
        }
        _ => Err(crate::molecular::precisions_differ()),
    }
}

/// The interpolated bands of the precision of the run (an array of that precision; the chemical
/// potential and the edges are Python floats).
fn correlated_dict<'py, T: mandacaru_algebra::Scalar + numpy::Element>(
    py: Python<'py>,
    bands: mandacaru_molecular::periodic::CorrelatedBands<T>,
    nk: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item(
        "eigenvalues",
        array(py, &[bands.spins, nk, bands.bands], bands.eigenvalues)?,
    )?;
    out.set_item("chemical_potential_ha", bands.chemical_potential.report())?;
    out.set_item("removal_edge_ha", bands.removal_edge.report())?;
    out.set_item("addition_edge_ha", bands.addition_edge.report())?;
    Ok(out)
}

/// The state of a problem in occupation form at the precision of the problem it lives in.
enum Occupations {
    Float64(Vec<(u64, Complex<f64>)>),
    Float32(Vec<(u64, Complex<f32>)>),
}

/// The state of `problem` in occupation form, for the Lehmann representation. The Lehmann sum
/// runs in the precision of the problem: the state must be a complex array of that precision (a
/// complex64 state of a float32 problem, a complex128 one of a float64 problem; the other dtype is
/// the `TypeError` of `input_state`), and only the register it lives on (the basis and the
/// encoding, which hold no floating-point number) is read from the problem.
fn occupation_state(
    ctx: &mandacaru_math::Context,
    problem: &PyQuantumProblem,
    state: &Bound<'_, PyAny>,
) -> PyResult<Occupations> {
    fn occupied<T: mandacaru_algebra::Scalar>(
        cached: &mandacaru_quantum::QuantumProblem<T>,
        values: &[Complex<T>],
    ) -> PyResult<Vec<(u64, Complex<T>)>> {
        if cached.taper.is_some() {
            return Err(PyValueError::new_err(
                "the spectral function needs the untapered register: use taper=False",
            ));
        }
        let basis = cached.basis.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "the spectral function needs a state vector; a register-free (shot-based) problem has none",
            )
        })?;
        if values.len() != basis.len() {
            return Err(PyValueError::new_err(
                "the state does not match the problem's simulation basis",
            ));
        }
        Ok(basis
            .indices
            .as_slice()
            .iter()
            .zip(values)
            .filter(|(_, v)| v.norm_sqr() > T::ZERO)
            .map(|(&ket, &v)| (cached.encoding.decode(ket), v))
            .collect())
    }
    let input = input_state(ctx, problem.inner.precision(), state)?;
    match (&problem.inner, &input) {
        (Problem::Float64(p), Input::Float64(values, _)) => {
            Ok(Occupations::Float64(occupied(p, values)?))
        }
        (Problem::Float32(p), Input::Float32(values, _)) => {
            Ok(Occupations::Float32(occupied(p, values)?))
        }
        _ => Err(PyValueError::new_err(
            "a state must have the precision of the problem",
        )),
    }
}

/// The Lehmann spectral function of the correlated state `state` (in the problem's register)
/// at mesh `kpoints`. Every pole is one entry of the flat arrays `energies`, `weights`,
/// `k`, `orbital`, `spin`, `addition`; energies are excitation energies in Hartree (removal
/// poles at `E0 - E_n`).
#[pyfunction]
#[pyo3(signature=(mean_field, model, problem, state, kpoints, *, eta_ha, axis_ha=None, points=2001, krylov=200))]
#[allow(clippy::too_many_arguments)]
pub fn bloch_spectral_function<'py>(
    py: Python<'py>,
    mean_field: &Bound<'py, PyAny>,
    model: &PyModel,
    problem: &PyQuantumProblem,
    state: Bound<'py, PyAny>,
    kpoints: Vec<[f64; 3]>,
    eta_ha: f64,
    axis_ha: Option<PyReadonlyArray1<'py, f64>>,
    points: usize,
    krylov: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let held = reference_of(mean_field)?;
    let ctx = held.context();
    let occupations = occupation_state(ctx, problem, &state)?;
    let given = match &axis_ha {
        Some(a) => Some(copy(ctx, a)?),
        None => None,
    };
    let axis = given.as_ref().map(|(a, _)| a.as_slice());
    let run = Run {
        kpoints: &kpoints,
        eta_ha,
        axis_ha: axis,
        points,
        krylov,
    };
    match pieces(&held, model, &occupations)? {
        Pieces::Float64(r, m, o) => run.spectral(py, (r, m), o),
        Pieces::Float32(r, m, o) => run.spectral(py, (r, m), o),
    }
}

/// The arguments of a Bloch spectral function, shared by the two precisions it runs in.
struct Run<'a> {
    kpoints: &'a [[f64; 3]],
    eta_ha: f64,
    axis_ha: Option<&'a [f64]>,
    points: usize,
    krylov: usize,
}
impl Run<'_> {
    /// The spectral function at the mesh `kpoints`, in the precision of the state.
    fn spectral<'py, T: Native + numpy::Element>(
        &self,
        py: Python<'py>,
        (reference, source): (&BlochReference<T>, &Model<T>),
        occupations: &[(u64, Complex<T>)],
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = &reference.context;
        let eta = T::constant(self.eta_ha);
        let given: Option<Vec<T>> = self.axis_ha.map(crate::quantum::entered::<T>);
        let (spectral, axis, values) = py
            .detach(crate::cancel::pooled(
                ctx,
                || -> mandacaru_math::Result<_> {
                    let spectral = bloch_spectral_on(
                        ctx,
                        reference,
                        source,
                        occupations,
                        self.kpoints,
                        self.krylov,
                    )?;
                    let axis = match &given {
                        Some(a) => a.clone(),
                        None => spectral.default_axis(eta, self.points)?,
                    };
                    let values = spectral.broadened(&axis, eta)?;
                    Ok((spectral, axis, values))
                },
            ))
            .map_err(error)?;
        spectral_dict(py, &spectral, axis, values)
    }
}

/// The Lehmann spectral function along a band path: the mesh points of the calculation's
/// `kpts` that lie on the path (named points, or explicit `path_points`), one row each, in path
/// order. With `irreducible` every row is resolved at the irreducible representative of its
/// star and the symmetry of the state is audited. The result is the dictionary of
/// `bloch_spectral_function` over the path's k-points, plus `kpath` (the selection) and `audit`.
#[pyfunction]
#[pyo3(signature=(mean_field, model, problem, state, cell, pbc, *, eta_ha, path=None, path_points=None, irreducible=false, axis_ha=None, points=2001, krylov=200))]
#[allow(clippy::too_many_arguments)]
pub fn bloch_path_spectral_function<'py>(
    py: Python<'py>,
    mean_field: &Bound<'py, PyAny>,
    model: &PyModel,
    problem: &PyQuantumProblem,
    state: Bound<'py, PyAny>,
    cell: PyReadonlyArray2<'py, f64>,
    pbc: [bool; 3],
    eta_ha: f64,
    path: Option<&str>,
    path_points: Option<Vec<(String, [f64; 3])>>,
    irreducible: bool,
    axis_ha: Option<PyReadonlyArray1<'py, f64>>,
    points: usize,
    krylov: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let held = reference_of(mean_field)?;
    let ctx = held.context();
    let occupations = occupation_state(ctx, problem, &state)?;
    let lattice = crate::kpath::lattice(&cell)?;
    let (band, metric) = crate::kpath::band_path_of(&lattice, pbc, path, path_points)?;
    let given = match &axis_ha {
        Some(a) => Some(copy(ctx, a)?),
        None => None,
    };
    let run = Run {
        kpoints: &[],
        eta_ha,
        axis_ha: given.as_ref().map(|(a, _)| a.as_slice()),
        points,
        krylov,
    };
    match pieces(&held, model, &occupations)? {
        Pieces::Float64(r, m, o) => run.path(py, (r, m), o, (&band, &metric), irreducible),
        Pieces::Float32(r, m, o) => run.path(py, (r, m), o, (&band, &metric), irreducible),
    }
}

impl Run<'_> {
    /// The spectral function along a band path, in the precision of the state: the audit's
    /// residual is a report and reaches Python as a float.
    fn path<'py, T: Native + numpy::Element>(
        &self,
        py: Python<'py>,
        (reference, source): (&BlochReference<T>, &Model<T>),
        occupations: &[(u64, Complex<T>)],
        (band, metric): (
            &mandacaru_periodic::kpath::BandPath,
            &mandacaru_periodic::kpath::Metric,
        ),
        irreducible: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = &reference.context;
        let supercell = &reference.supercell;
        let eta = T::constant(self.eta_ha);
        let given: Option<Vec<T>> = self.axis_ha.map(crate::quantum::entered::<T>);
        let (selected, spectral, axis, values, audit) = py
            .detach(crate::cancel::pooled(
                ctx,
                || -> mandacaru_math::Result<_> {
                    let mesh = supercell.kpoints();
                    let selected = mandacaru_periodic::kpath::select(band, metric, &mesh)?;
                    // The reduction reads the primitive structure the supercell was built from
                    // (Bohr), by the one detection (`space_group::detect`); the Bloch state carries
                    // no moments.
                    let zone = if irreducible {
                        let primitive = &supercell.primitive;
                        let species: Vec<u32> =
                            primitive.numbers().iter().map(|&z| u32::from(z)).collect();
                        let structure = Structure::from_positions(
                            *primitive.cell(),
                            primitive.positions(),
                            &species,
                        )?;
                        let detection =
                            detect(ctx, &structure, &Magnetism::None, Tolerances::DEFAULT)?;
                        Some(mandacaru_periodic::kpath::irreducible_zone(
                            ctx,
                            &detection,
                            supercell.mesh,
                            true,
                        )?)
                    } else {
                        None
                    };
                    let result = bloch_path_spectral_on(
                        ctx,
                        reference,
                        source,
                        occupations,
                        (&selected, zone.as_ref()),
                        mandacaru_molecular::bloch_path::PathSpectralOptions {
                            eta,
                            axis: given.as_deref(),
                            n_axis: self.points,
                            krylov: self.krylov,
                        },
                    )?;
                    let values = result.spectral.broadened(&result.axis, eta)?;
                    Ok((selected, result.spectral, result.axis, values, result.audit))
                },
            ))
            .map_err(error)?;
        let out = spectral_dict(py, &spectral, axis, values)?;
        out.set_item("kpath", crate::kpath::path_dict(py, &selected)?)?;
        match audit {
            Some(audit) => {
                let item = PyDict::new(py);
                item.set_item("representative", audit.representative.to_vec())?;
                item.set_item("image", audit.image.to_vec())?;
                item.set_item("star_size", audit.star_size)?;
                item.set_item("residual", audit.residual)?;
                item.set_item("symmetric", audit.symmetric)?;
                out.set_item("audit", item)?;
            }
            None => out.set_item("audit", py.None())?,
        }
        Ok(out)
    }
}

/// The arrays of a Lehmann spectral function at `spectral.kpoints`, of the precision of the run
/// (the scalars, a ground energy and the edges, are Python floats).
fn spectral_dict<'py, T: mandacaru_algebra::Scalar + numpy::Element>(
    py: Python<'py>,
    spectral: &mandacaru_molecular::periodic::BlochSpectral<T>,
    axis: Vec<T>,
    values: Vec<T>,
) -> PyResult<Bound<'py, PyDict>> {
    let n = spectral.n_primitive;
    let nk = spectral.kpoints.len();
    let (dominant_energy, dominant_weight, sum_rule) = spectral.summary();
    let (mut energies, mut weights) = (Vec::new(), Vec::new());
    let (mut k_index, mut orbital, mut spin, mut addition) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut push = |poles: &Poles<T>, row: usize, s: usize, add: bool| {
        for (e, w) in poles.energies.iter().zip(&poles.weights) {
            energies.push(*e);
            weights.push(*w);
            k_index.push(row / n);
            orbital.push(row % n);
            spin.push(s);
            addition.push(add);
        }
    };
    for (row, (add, remove)) in spectral
        .parts
        .addition
        .iter()
        .zip(&spectral.parts.removal)
        .enumerate()
    {
        for s in 0..2 {
            push(&add[s], row, s, true);
            push(&remove[s], row, s, false);
        }
    }
    let p = energies.len();
    let out = PyDict::new(py);
    out.set_item("ground_energy_ha", spectral.parts.ground_energy.report())?;
    out.set_item("axis_ha", array(py, &[axis.len()], axis.clone())?)?;
    out.set_item("values", array(py, &[nk, axis.len()], values)?)?;
    out.set_item("kpoints", array(py, &[nk, 3], spectral.kpoints.concat())?)?;
    out.set_item("n_primitive", n)?;
    out.set_item("energies", array(py, &[p], energies)?)?;
    out.set_item("weights", array(py, &[p], weights)?)?;
    out.set_item("k", array(py, &[p], k_index)?)?;
    out.set_item("orbital", array(py, &[p], orbital)?)?;
    out.set_item("spin", array(py, &[p], spin)?)?;
    out.set_item("addition", array(py, &[p], addition)?)?;
    out.set_item("dominant_energy", array(py, &[nk, n, 2], dominant_energy)?)?;
    out.set_item("dominant_weight", array(py, &[nk, n, 2], dominant_weight)?)?;
    out.set_item("sum_rule", array(py, &[nk, n, 2], sum_rule)?)?;
    let (removal_edge, addition_edge) = spectral.edges(1e-8);
    out.set_item("removal_edge_ha", removal_edge.report())?;
    out.set_item("addition_edge_ha", addition_edge.report())?;
    out.set_item(
        "chemical_potential_ha",
        spectral.chemical_potential(1e-8).report(),
    )?;
    out.set_item("gap_ha", spectral.gap(1e-8).report())?;
    Ok(out)
}

/// Linear-tetrahedron density of states on the full Gamma-centered `shape` mesh of the crystal
/// whose lattice vectors are the rows of `cell` (any length unit; the mesh needs the reciprocal
/// vectors, `inverse(cell)` as columns, without `2 pi`).
/// `eigenvalues`: `(spins, nk, bands)` (Hartree) at `kpoints` (any order); `projections`:
/// optional `(spins, nk, bands, channels)`. The energy axis is `axis` (eV) as given or, without
/// it, `npoints` over the bands widened by `margin_ev`. Returns `{"axis", "dos", "integrated"}` and,
/// with projections, `"projected"` `(axis, channels)`: the densities in states per eV, each summed
/// over spins and times the electrons a level holds (`derived::level_degeneracy` of the `spins`
/// channels and `spinor`).
#[pyfunction]
#[pyo3(signature=(context, shape, cell, kpoints, eigenvalues, axis=None, *, npoints=2001, margin_ev=0.5, projections=None, spinor=false))]
#[allow(clippy::too_many_arguments)]
pub fn tetrahedron_dos<'py>(
    py: Python<'py>,
    context: &PyContext,
    shape: [usize; 3],
    cell: PyReadonlyArray2<'py, f64>,
    kpoints: Vec<[f64; 3]>,
    eigenvalues: PyReadonlyArray3<'py, f64>,
    axis: Option<PyReadonlyArray1<'py, f64>>,
    npoints: usize,
    margin_ev: f64,
    projections: Option<PyReadonlyArray4<'py, f64>>,
    spinor: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if cell.shape() != [3, 3] {
        return Err(PyValueError::new_err(
            "cell must be 3 x 3 (lattice vectors as rows)",
        ));
    }
    let [spins, nk, bands]: [usize; 3] = eigenvalues
        .shape()
        .try_into()
        .map_err(|_| PyValueError::new_err("eigenvalues must be 3-dimensional"))?;
    let degeneracy = mandacaru_math::derived::level_degeneracy(spins, spinor);
    let ctx = &context.inner;
    let (rows, _rows) = copy(ctx, &cell)?;
    let (levels, _levels) = copy(ctx, &eigenvalues)?;
    let given = match &axis {
        Some(values) => Some(copy(ctx, values)?),
        None => None,
    };
    let projected = match &projections {
        Some(p) => {
            let s = p.shape();
            if s[0] != spins || s[1] != nk || s[2] != bands {
                return Err(PyValueError::new_err(
                    "projections must be (spins, nk, bands, channels) like the eigenvalues",
                ));
            }
            Some((copy(ctx, p)?, s[3]))
        }
        None => None,
    };
    let rows: [f64; 9] = rows[..]
        .try_into()
        .map_err(|_| PyValueError::new_err("cell must be 3 x 3 (lattice vectors as rows)"))?;
    let (axis_ev, result) = py
        .detach(crate::cancel::pooled(ctx, || {
            let axis_ev = match &given {
                Some((energies, _)) => energies.clone(),
                None => mandacaru_math::derived::energy_axis(&levels, npoints, margin_ev, 1.)?,
            };
            let axis_ha: Vec<f64> = axis_ev.iter().map(|e| e / HARTREE_TO_EV).collect();
            let result = TetrahedronMesh::from_cell_rows(shape, &rows)?.spin_summed(
                &kpoints,
                &levels,
                spins,
                bands,
                projected
                    .as_ref()
                    .map(|((weights, _), channels)| (&weights[..], *channels)),
                degeneracy,
                &axis_ha,
            )?;
            Ok::<_, mandacaru_math::Error>((axis_ev, result))
        }))
        .map_err(error)?;
    // States per Hartree to states per eV: the same division by the factor.
    let per_ev =
        |values: Vec<f64>| -> Vec<f64> { values.into_iter().map(|v| v / HARTREE_TO_EV).collect() };
    let points = axis_ev.len();
    let out = PyDict::new(py);
    out.set_item("axis", array(py, &[points], axis_ev)?)?;
    out.set_item("dos", array(py, &[points], per_ev(result.0))?)?;
    out.set_item("integrated", array(py, &[points], result.1)?)?;
    if let (Some(p), Some((_, c))) = (result.2, projected) {
        out.set_item("projected", array(py, &[points, c], per_ev(p))?)?;
    }
    Ok(out)
}
