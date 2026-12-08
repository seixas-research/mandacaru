//! Python bindings for crystal symmetry detection and space group identification.
use crate::arrays::{array, error, layout};
use crate::context::{context_or, PyContext};
use mandacaru_math::LengthUnit;
use mandacaru_molecular::symmetry::{ATOM_MATCH_TOLERANCE, MOLECULE_TOLERANCE};
use mandacaru_periodic::kpath::{detect_used, SpinFlipRequest};
use mandacaru_periodic::point_group::PointGroup;
use mandacaru_periodic::space_group::{detect, Magnetism, Structure, Tolerances};
use nalgebra::Matrix3;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PySlice};
use std::sync::Mutex;

/// The space group of `geometry` (the native geometry, Bohr) for the initial moments and the
/// spinor kind: the one detection (`space_group::detect`) the calculation's setup runs, with the
/// operations that exchange the spin channels where the setup would keep them (`detect_used`: the
/// model can average with the exchange and they reduce the `mesh`, `(size, gamma)`; without a
/// mesh none can), or as the calculation's `crystal` says once it has one. The real-space grid,
/// unknown before a run, filters nothing. A `mesh` with more than one point along an axis the
/// geometry is not periodic along (a `kpts` the run would refuse) counts as no mesh: the view
/// does not raise, and shows the group of the operations that keep every moment.
#[pyfunction]
#[pyo3(signature = (
    geometry,
    *,
    moments=None,
    moment_vectors=None,
    spinor=false,
    functional="lda",
    hubbard_u=None,
    mesh=None,
    crystal=None,
    context=None,
))]
#[allow(clippy::too_many_arguments)]
pub fn crystal_symmetry<'py>(
    py: Python<'py>,
    geometry: PyRef<'py, crate::geometry::PyGeometry>,
    moments: Option<Bound<'py, PyAny>>,
    moment_vectors: Option<Bound<'py, PyAny>>,
    spinor: bool,
    functional: &str,
    hubbard_u: Option<&str>,
    mesh: Option<([usize; 3], bool)>,
    crystal: Option<PyRef<'py, crate::periodic::PyCrystal>>,
    context: Option<&Bound<'py, PyContext>>,
) -> PyResult<Bound<'py, PyDict>> {
    let geometry = &geometry.inner;
    let n_atoms = geometry.positions().len();
    let vectors = parse_moments(moments.as_ref(), moment_vectors.as_ref(), n_atoms)?;
    let species: Vec<u32> = geometry.numbers().iter().map(|&z| u32::from(z)).collect();
    // One thread and the binding crate's default budget when the call gives no context: the
    // detections here hold a few atom maps and nothing else.
    let ctx = context_or(context, Some(1))?;
    let tolerances = Tolerances::DEFAULT;
    let used = used_by(crystal.as_deref());
    let mesh = mesh.filter(|(size, _)| {
        mandacaru_periodic::kpath::require_periodic_axes(geometry.pbc(), *size).is_ok()
    });
    let (detection, id) = py
        .detach(|| {
            let structure =
                Structure::from_positions(*geometry.cell(), geometry.positions(), &species)?;
            let magnetism = Magnetism::of(spinor, vectors.as_deref().unwrap_or(&[]), &tolerances)?;
            let request = SpinFlipRequest {
                functional,
                hubbard: hubbard_u.is_some(),
                mesh,
                used,
            };
            let detection = detect_used(&ctx, &structure, magnetism, tolerances, &request)?;
            let id = detection.identify(&structure)?;
            Ok::<_, mandacaru_math::Error>((detection, id))
        })
        .map_err(error)?;
    let ops = &detection.operations;
    let (n_unitary, n_anti_unitary) = detection.counts();

    let n_ops = ops.rotations.len();
    let mut rot_flat = Vec::with_capacity(n_ops * 9);
    for r in &ops.rotations {
        rot_flat.push(r[(0, 0)]);
        rot_flat.push(r[(0, 1)]);
        rot_flat.push(r[(0, 2)]);
        rot_flat.push(r[(1, 0)]);
        rot_flat.push(r[(1, 1)]);
        rot_flat.push(r[(1, 2)]);
        rot_flat.push(r[(2, 0)]);
        rot_flat.push(r[(2, 1)]);
        rot_flat.push(r[(2, 2)]);
    }

    let mut trans_flat = Vec::with_capacity(n_ops * 3);
    for t in &ops.translations {
        trans_flat.extend_from_slice(t);
    }

    let py_rotations = array(py, &[n_ops, 3, 3], rot_flat)?;
    let py_translations = array(py, &[n_ops, 3], trans_flat)?;

    let pg_symbol = mandacaru_periodic::space_group::catalog::lookup(id.number)
        .map(|g| g.point_group)
        .unwrap_or(ops.point_group.symbol);
    let dict = PyDict::new(py);
    dict.set_item("number", id.number)?;
    dict.set_item("international", id.symbol)?;
    dict.set_item("point_group", pg_symbol)?;
    dict.set_item("rotations", py_rotations)?;
    dict.set_item("translations", py_translations)?;
    dict.set_item("n_operations", n_ops)?;
    dict.set_item("n_pure_translations", ops.n_pure_translations)?;
    dict.set_item("tolerance", tolerances.position)?;
    dict.set_item("moment_tolerance", tolerances.moment)?;
    dict.set_item("magnetism", detection.magnetism.name())?;
    dict.set_item("n_unitary", n_unitary)?;
    dict.set_item("n_anti_unitary", n_anti_unitary)?;

    Ok(dict)
}

/// What the calculation's `crystal` says about the operations that exchange the spin channels:
/// whether it averages with them, `None` when it has no operation at all (a `symmetry=False` run
/// reduces nothing, so it says nothing of the group `symmetry=True` would keep) or there is no
/// crystal yet.
pub(crate) fn used_by(crystal: Option<&crate::periodic::PyCrystal>) -> Option<bool> {
    crystal
        .filter(|crystal| !crystal.inner.permutations.is_empty())
        .map(|crystal| crystal.inner.flipped_operations() > 0)
}

pub(crate) fn parse_moments<'py>(
    moments: Option<&Bound<'py, PyAny>>,
    vectors: Option<&Bound<'py, PyAny>>,
    n_atoms: usize,
) -> PyResult<Option<Vec<[f64; 3]>>> {
    if let Some(obj) = vectors {
        if !obj.is_none() {
            let arr2 = obj.extract::<PyReadonlyArray2<'py, f64>>()?;
            layout(&arr2)?;
            if arr2.shape() != [n_atoms, 3] {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "moment_vectors array must have shape (N, 3)",
                ));
            }
            let s = arr2.as_slice()?;
            let vecs: Vec<[f64; 3]> = (0..n_atoms)
                .map(|i| [s[3 * i], s[3 * i + 1], s[3 * i + 2]])
                .collect();
            return Ok(Some(vecs));
        }
    }
    let Some(obj) = moments else {
        return Ok(None);
    };
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(arr2) = obj.extract::<PyReadonlyArray2<'py, f64>>() {
        layout(&arr2)?;
        if arr2.shape() != [n_atoms, 3] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "moments array must have shape (N, 3)",
            ));
        }
        let s = arr2.as_slice()?;
        let vecs: Vec<[f64; 3]> = (0..n_atoms)
            .map(|i| [s[3 * i], s[3 * i + 1], s[3 * i + 2]])
            .collect();
        return Ok(Some(vecs));
    }
    if let Ok(arr1) = obj.extract::<PyReadonlyArray1<'py, f64>>() {
        layout(&arr1)?;
        if arr1.shape() != [n_atoms] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "collinear moments array must have shape (N,)",
            ));
        }
        let s = arr1.as_slice()?;
        let vecs: Vec<[f64; 3]> = s.iter().map(|&mz| [0.0, 0.0, mz]).collect();
        return Ok(Some(vecs));
    }
    Err(pyo3::exceptions::PyValueError::new_err(
        "moments must be a 1D (N,) or 2D (N, 3) float64 array",
    ))
}

/// The `[SYMMETRY]` block of a run on `geometry` (the native geometry, Bohr): delegates the
/// magnetic/spin-orbit/time-reversal decision and field building to `mandacaru_engine::run_log`.
#[pyfunction]
#[pyo3(signature = (
    geometry,
    raw,
    problem,
    crystal,
    *,
    method,
    moments = None,
    moment_vectors = None,
    unrestricted = false,
    spin_orbit = false,
    context = None,
))]
#[allow(clippy::too_many_arguments)]
pub fn symmetry_log_fields<'py>(
    py: Python<'py>,
    geometry: PyRef<'py, crate::geometry::PyGeometry>,
    raw: &Bound<'py, PyDict>,
    problem: Option<PyRef<'py, crate::quantum::PyQuantumProblem>>,
    crystal: Option<Bound<'py, PyAny>>,
    method: &str,
    moments: Option<Bound<'py, PyAny>>,
    moment_vectors: Option<Bound<'py, PyAny>>,
    unrestricted: bool,
    spin_orbit: bool,
    context: Option<&Bound<'py, PyContext>>,
) -> PyResult<Bound<'py, PyDict>> {
    let geometry = &geometry.inner;
    let positions_bohr = geometry.positions().to_vec();
    let n_atoms = positions_bohr.len();
    let numbers_u8 = geometry.numbers().to_vec();
    let item = |key: &str| -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(raw.get_item(key)?.filter(|value| !value.is_none()))
    };
    let spins: usize = match item("n_spins")? {
        Some(spins) => spins.extract()?,
        None => 1,
    };
    let num_particles: Option<[usize; 2]> = match &problem {
        Some(problem) => {
            Some(crate::quantum::with_problem!(&problem.inner, p => p.encoding.particles))
        }
        None => item("num_particles")?.map(|n| n.extract()).transpose()?,
    };
    let magnetization: Option<f64> = item("magnetization")?.map(|m| m.extract()).transpose()?;
    let has_noncollinear = moment_vectors.as_ref().is_some_and(|v| !v.is_none());
    let moment_vecs = parse_moments(moments.as_ref(), moment_vectors.as_ref(), n_atoms)?;
    let pbc = geometry.pbc();
    let lattice_rows = *geometry.cell();
    let ctx = context_or(context, Some(1))?;
    let crystal = crystal
        .as_ref()
        .map(crate::periodic_group::CrystalView::of)
        .transpose()?;
    let kmesh = match crystal.as_ref().and_then(|c| c.setup()) {
        Some(setup) => py.detach(|| setup.kmesh_report(&ctx)).map_err(error)?,
        None => None,
    };
    let flipped_operations = crystal.as_ref().map_or(0, |c| c.flipped_operations());

    let pairs = py
        .detach(|| {
            let input = mandacaru_engine::run_log::SymmetryLogInput {
                lattice_rows,
                positions_bohr: &positions_bohr,
                numbers: &numbers_u8,
                pbc,
                method,
                spins,
                num_particles,
                magnetization,
                moments: moment_vecs.as_deref(),
                has_noncollinear,
                unrestricted,
                spin_orbit,
                kmesh,
                flipped_operations,
            };
            mandacaru_engine::run_log::symmetry_fields(&ctx, &input)
        })
        .map_err(error)?;

    let dict = PyDict::new(py);
    for (k, v) in pairs {
        dict.set_item(k, v)?;
    }
    Ok(dict)
}

/// The ASE constraint that keeps a structure in its symmetry group: a molecule's point group or a
/// crystal's (magnetic) space group, found once at construction and held. ASE calls the `adjust_*`
/// hooks with the `Atoms` and the array to adjust, and its protocol is an in-place effect on the
/// caller's array: this is the one binding that deviates from "return an owned array". It still
/// never writes caller memory from Rust: a hook computes an owned array in Rust (nothing but that
/// array is returned from the numerics) and assigns it through NumPy's own `__setitem__` on the
/// caller's array (`array[:] = owned`, `assign`), so NumPy performs the write, with its own
/// aliasing, dtype and writability checks. Each hook first checks that the atoms still hold the
/// group. Positions and the vectors are in Angstrom (the projection is linear and orthogonal, so
/// the vectors may be in any unit); the lattice and the tolerance the positions are checked
/// against are in bohr, converted here. It is a duck-typed ASE constraint: ASE only calls the
/// methods, and a hook it cannot serve raises by name. It has no `todict`, so a trajectory (which
/// writes constraints only when all have one) is written without it.
///
/// `discarded_force` reports the norm of the force part the projection removed at the last
/// `adjust_forces` (the largest over the atoms, in the force's unit, eV/Angstrom for ASE): near
/// zero when the raw force already holds the group, and the size of the symmetry-breaking part
/// (the state's, or a grid that does not carry the group) that the constrained run leaves out.
///
/// It sees the geometry, never the grid. The projection is the orthogonal projector onto the
/// symmetric displacements, so a projected force is the exact gradient of the energy restricted
/// to them, whatever the grid carries; a Cartesian grid carries only the operations that
/// permute and flip its axes, and what it does not carry leaves a symmetry-breaking part in the
/// raw force (as does a state that breaks the group), which the constraint discards.
#[pyclass(name = "SymmetryConstraint", module = "mandacaru._native", frozen)]
pub struct PySymmetryConstraint {
    group: PointGroup,
    /// The lattice the group was found for (columns, bohr) when the geometry is periodic.
    lattice: Option<Matrix3<f64>>,
    /// Bohr: how far the current positions may miss the group (ten times the detection tolerance).
    tolerance: f64,
    label: String,
    /// The largest per-atom norm of the force part the last `adjust_forces` discarded; `None`
    /// before the first one. (The class is frozen, so the state sits behind a lock.)
    discarded: Mutex<Option<f64>>,
}

fn rows(input: &PyReadonlyArray2<'_, f64>, atoms: usize, what: &str) -> PyResult<Vec<[f64; 3]>> {
    layout(input)?;
    if input.shape() != [atoms, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{what} must have shape ({atoms}, 3), one row per atom"
        )));
    }
    let flat = input.as_slice()?;
    Ok(flat.chunks_exact(3).map(|r| [r[0], r[1], r[2]]).collect())
}

/// Assigns `rows` to the caller's `(n, 3)` array `target` as `target[:] = owned`, with `owned` a
/// new NumPy array: the write is NumPy's own `__setitem__`, so no raw write into caller memory
/// happens in Rust (ASE's constraint protocol needs the in-place effect; see the class).
fn assign(target: &Bound<'_, PyArray2<f64>>, rows: &[[f64; 3]]) -> PyResult<()> {
    let py = target.py();
    let flat: Vec<f64> = rows.iter().flatten().copied().collect();
    let owned = array(py, &[rows.len(), 3], flat)?;
    target.as_any().set_item(PySlice::full(py), owned)
}

/// A refusal ASE cannot swallow: `ValueError` names what the constraint cannot do.
fn cannot(what: &str) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(format!(
        "a symmetry constraint cannot {what}: remove it with `atoms.set_constraint()` first"
    ))
}

impl PySymmetryConstraint {
    /// Refuses positions (Angstrom) that no longer hold the group.
    fn check(&self, positions: &[[f64; 3]]) -> PyResult<()> {
        let bohr: Vec<[f64; 3]> = positions
            .iter()
            .map(|p| p.map(|x| LengthUnit::Angstrom.to_bohr(x)))
            .collect();
        self.group
            .check_geometry(&bohr, self.lattice.as_ref(), self.tolerance)
            .map_err(error)
    }

    /// The positions of `atoms` (an ASE `Atoms`), Angstrom, checked against the group.
    fn positions_of(&self, atoms: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 3]>> {
        let positions = atoms.getattr("positions")?;
        let positions = rows(
            &positions.extract::<PyReadonlyArray2<'_, f64>>()?,
            self.group.atoms(),
            "positions",
        )?;
        self.check(&positions)?;
        Ok(positions)
    }

    /// Projects the `(n, 3)` array `vectors` of `atoms` onto the symmetric subspace and assigns
    /// the result to it; returns the largest per-atom norm of the part the projection discarded.
    fn project(
        &self,
        atoms: &Bound<'_, PyAny>,
        vectors: &Bound<'_, PyArray2<f64>>,
    ) -> PyResult<f64> {
        self.positions_of(atoms)?;
        let mut projected = rows(&vectors.try_readonly()?, self.group.atoms(), "vectors")?;
        let discarded = self.group.project(&mut projected);
        assign(vectors, &projected)?;
        Ok(discarded)
    }
}

#[pymethods]
impl PySymmetryConstraint {
    /// The constraint of the group of `geometry` (the native geometry, Bohr): a molecule's point
    /// group when no axis is periodic (found at the label's tolerance), a crystal's detected
    /// space group otherwise (the same detection, tolerances and moment filter the setup runs).
    /// Raises `NotImplementedError` when the group is the identity alone ("no symmetry to keep"),
    /// when a molecule has an initial moment (the group of its nuclei is not what a moment
    /// pattern keeps, and a molecule's operations are not filtered by its moments), and when a
    /// crystal has an initial moment and `spinor` was not given (the collinear and the axial
    /// groups differ, and the calculation knows which one the setup keeps).
    #[new]
    #[pyo3(signature = (
        geometry,
        *,
        moments = None,
        moment_vectors = None,
        spinor = None,
        context = None,
    ))]
    fn new<'py>(
        py: Python<'py>,
        geometry: PyRef<'py, crate::geometry::PyGeometry>,
        moments: Option<Bound<'py, PyAny>>,
        moment_vectors: Option<Bound<'py, PyAny>>,
        spinor: Option<bool>,
        context: Option<&Bound<'py, PyContext>>,
    ) -> PyResult<Self> {
        let geometry = &geometry.inner;
        let n_atoms = geometry.positions().len();
        let periodic = geometry.pbc().iter().any(|&p| p);
        let vectors = parse_moments(moments.as_ref(), moment_vectors.as_ref(), n_atoms)?;
        let ctx = context_or(context, Some(1))?;
        let tolerances = Tolerances::DEFAULT;
        let moments_given = PointGroup::moments_given(vectors.as_deref(), tolerances.moment);
        py.detach(|| {
            if !periodic {
                if moments_given {
                    return Err(mandacaru_math::Error::Unsupported(
                        "a symmetry constraint on a molecule with initial magnetic moments is \
                         refused: the point group of the nuclei is not what a moment pattern \
                         keeps, and a molecule's operations are not filtered by its moments"
                            .into(),
                    ));
                }
                let group = mandacaru_molecular::point_group::PointGroup::of(
                    geometry.positions(),
                    geometry.numbers(),
                    MOLECULE_TOLERANCE,
                    mandacaru_models::atom::MAX_L,
                )?;
                let projector = group.projector(geometry.positions(), geometry.numbers())?;
                return Ok(Self {
                    label: format!("{} (order {})", group.label, projector.len()),
                    group: projector,
                    lattice: None,
                    tolerance: ATOM_MATCH_TOLERANCE,
                    discarded: Mutex::new(None),
                });
            }
            let spinor = match (spinor, moments_given) {
                (Some(spinor), _) => spinor,
                (None, false) => false,
                (None, true) => {
                    return Err(mandacaru_math::Error::Unsupported(
                        "a symmetry constraint on a crystal with initial magnetic moments needs \
                         `spinor=` (whether the calculation has spin-orbit coupling): the \
                         collinear and the axial magnetic groups differ"
                            .into(),
                    ));
                }
            };
            let species: Vec<u32> = geometry.numbers().iter().map(|&z| u32::from(z)).collect();
            let structure =
                Structure::from_positions(*geometry.cell(), geometry.positions(), &species)?;
            let magnetism = Magnetism::of(spinor, vectors.as_deref().unwrap_or(&[]), &tolerances)?;
            let detection = detect(&ctx, &structure, &magnetism, tolerances)?;
            let lattice = *structure.lattice();
            let group = PointGroup::of_detection(&detection, &lattice, n_atoms)?;
            let identity = detection.identify(&structure)?;
            Ok::<_, mandacaru_math::Error>(Self {
                label: format!("{} ({} operations)", identity.symbol, group.len()),
                group,
                lattice: Some(lattice),
                tolerance: 10. * tolerances.position,
                discarded: Mutex::new(None),
            })
        })
        .map_err(error)
    }

    /// The number of operations the projection averages over.
    #[getter]
    fn order(&self) -> usize {
        self.group.len()
    }

    /// The group, named: a molecule's point group or a crystal's space group, with its order.
    #[getter]
    fn label(&self) -> String {
        self.label.clone()
    }

    /// The largest per-atom norm of the force part the last `adjust_forces` discarded (the
    /// force's unit, eV/Angstrom for ASE), or `None` before the first one: near zero when the
    /// raw force holds the group, the size of the symmetry-breaking part otherwise.
    #[getter]
    fn discarded_force(&self) -> Option<f64> {
        *self.discarded.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn __repr__(&self) -> String {
        format!("SymmetryConstraint({})", self.label)
    }

    /// ASE: the step to `new` that keeps the group, `positions + P (new - positions)`, written
    /// over `new`.
    fn adjust_positions(
        &self,
        atoms: &Bound<'_, PyAny>,
        new: &Bound<'_, PyArray2<f64>>,
    ) -> PyResult<()> {
        let positions = self.positions_of(atoms)?;
        let mut moved = rows(&new.try_readonly()?, self.group.atoms(), "new positions")?;
        self.group.step(&positions, &mut moved).map_err(error)?;
        assign(new, &moved)
    }

    /// ASE: `(1/|G|) sum_R R^T F_{g_R(A)}` of the forces, assigned over them; the norm of what
    /// the projection discarded is kept (`discarded_force`).
    fn adjust_forces(
        &self,
        atoms: &Bound<'_, PyAny>,
        forces: &Bound<'_, PyArray2<f64>>,
    ) -> PyResult<()> {
        let discarded = self.project(atoms, forces)?;
        *self.discarded.lock().unwrap_or_else(|e| e.into_inner()) = Some(discarded);
        Ok(())
    }

    /// ASE: the momenta are polar vectors like the forces, and dynamics adjusts only these.
    fn adjust_momenta(
        &self,
        atoms: &Bound<'_, PyAny>,
        momenta: &Bound<'_, PyArray2<f64>>,
    ) -> PyResult<()> {
        self.project(atoms, momenta).map(drop)
    }

    /// ASE: refuses a cell (an ASE `Cell`) other than the one the group was found for: a
    /// crystal's operations are those of its cell, and a molecule has no cell to keep.
    fn adjust_cell(&self, _atoms: &Bound<'_, PyAny>, cell: &Bound<'_, PyAny>) -> PyResult<()> {
        let Some(lattice) = &self.lattice else {
            return Ok(());
        };
        let cell = cell.getattr("array")?;
        let cell = cell.extract::<PyReadonlyArray2<'_, f64>>()?;
        layout(&cell)?;
        if cell.shape() != [3, 3] {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "cell must have shape (3, 3)",
            ));
        }
        PointGroup::check_cell(lattice, cell.as_slice()?, self.tolerance).map_err(error)
    }

    /// ASE: the degrees of freedom the group removes, `3 n` less the dimension of the symmetric
    /// displacements (what a thermostat counts).
    fn get_removed_dof(&self, _atoms: &Bound<'_, PyAny>) -> usize {
        3 * self.group.atoms() - self.group.dimension()
    }

    /// ASE: the group and the tolerances never change, so a copy is the constraint itself; the
    /// one thing that changes, `discarded_force`, is therefore shared by the copies (it reports
    /// the last force any of them adjusted).
    fn copy(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __deepcopy__(slf: Py<Self>, _memo: &Bound<'_, PyAny>) -> Py<Self> {
        slf
    }

    /// ASE calls this when atoms are selected or reordered, and drops a constraint that raises
    /// `NotImplementedError` or `IndexError`: it raises `ValueError` instead, so that a
    /// selection is refused and the constraint is never dropped silently.
    fn index_shuffle(
        &self,
        _atoms: &Bound<'_, PyAny>,
        _indices: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        Err(cannot("follow a selection or a reordering of the atoms"))
    }

    fn repeat(&self, _m: &Bound<'_, PyAny>, _n: usize) -> PyResult<()> {
        Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "a symmetry constraint cannot be repeated into a supercell: remove it with \
             `atoms.set_constraint()` first",
        ))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(crystal_symmetry, m)?)?;
    m.add_function(wrap_pyfunction!(symmetry_log_fields, m)?)?;
    m.add_class::<PySymmetryConstraint>()?;
    Ok(())
}
