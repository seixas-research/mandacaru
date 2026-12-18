use super::*;

enum PeriodicOperator<'py> {
    Real(PyReadonlyArray2<'py, f64>),
    Complex(PyReadonlyArray2<'py, Complex64>),
}
enum PeriodicOperatorView<'a> {
    Real(&'a [f64]),
    Complex(&'a [Complex64]),
}
impl PeriodicOperatorView<'_> {
    fn get(&self, i: usize) -> Complex64 {
        match self {
            Self::Real(values) => Complex64::new(values[i], 0.),
            Self::Complex(values) => values[i],
        }
    }
}
impl<'py> PeriodicOperator<'py> {
    fn extract(value: &Bound<'py, PyAny>, p: usize) -> PyResult<Self> {
        let result = if let Ok(a) = value.extract::<PyReadonlyArray2<'py, f64>>() {
            crate::layout(&a)?;
            if a.shape() != [p, p] {
                return Err(PyValueError::new_err(
                    "operator shape must be (projectors, projectors)",
                ));
            }
            Self::Real(a)
        } else {
            let a = value.extract::<PyReadonlyArray2<'py, Complex64>>()?;
            crate::layout(&a)?;
            if a.shape() != [p, p] {
                return Err(PyValueError::new_err(
                    "operator shape must be (projectors, projectors)",
                ));
            }
            Self::Complex(a)
        };
        Ok(result)
    }
    fn view(&self) -> PyResult<PeriodicOperatorView<'_>> {
        Ok(match self {
            Self::Real(a) => PeriodicOperatorView::Real(a.as_slice()?),
            Self::Complex(a) => PeriodicOperatorView::Complex(a.as_slice()?),
        })
    }
}

impl PyContext {
    pub(super) fn periodic_paw_matrices_impl<'py>(
        &self,
        py: Python<'py>,
        projections: PyReadonlyArray2<'py, Complex64>,
        overlap: Bound<'py, PyAny>,
        ionic: Bound<'py, PyAny>,
        grid_overlap: PyReadonlyArray2<'py, Complex64>,
        kinetic: PyReadonlyArray2<'py, Complex64>,
        local: PyReadonlyArray2<'py, Complex64>,
    ) -> PyResult<(Array<'py, Complex64>, Array<'py, Complex64>)> {
        for a in [&projections, &grid_overlap, &kinetic, &local] {
            crate::layout(a)?;
        }
        let (m, p) = (projections.shape()[0], projections.shape()[1]);
        if [grid_overlap.shape(), kinetic.shape(), local.shape()]
            .iter()
            .any(|shape| *shape != [m, m])
        {
            return Err(PyValueError::new_err(
                "grid, kinetic and local matrices must have shape (functions, functions)",
            ));
        }
        let q = PeriodicOperator::extract(&overlap, p)?;
        let d = PeriodicOperator::extract(&ionic, p)?;
        let (q, d, c) = (q.view()?, d.view()?, projections.as_slice()?);
        let (s, h) = mandacaru_periodic::setup::matrices::assemble_paw_matrices(
            &self.inner,
            m,
            p,
            grid_overlap.as_slice()?,
            kinetic.as_slice()?,
            local.as_slice()?,
            |i, j| c[i * p + j],
            |i, j| q.get(i * p + j),
            |i, j| d.get(i * p + j),
        )
        .map_err(error)?;
        let rows = |matrix: &nalgebra::DMatrix<Complex64>| {
            (0..m)
                .flat_map(|i| (0..m).map(move |j| (i, j)))
                .map(|(i, j)| matrix[(i, j)])
                .collect()
        };
        Ok((array(py, &[m, m], rows(&s))?, array(py, &[m, m], rows(&h))?))
    }

    pub(super) fn periodic_overlap_impl<'py>(
        &self,
        py: Python<'py>,
        orbitals: PyReadonlyArray2<'py, Complex64>,
        dv: f64,
    ) -> PyResult<Array<'py, Complex64>> {
        crate::layout(&orbitals)?;
        let (m, n) = (orbitals.shape()[0], orbitals.shape()[1]);
        let matrix =
            mandacaru_periodic::setup::matrices::grid_overlap(orbitals.as_slice()?, m, n, dv)
                .map_err(error)?;
        let rows = (0..m)
            .flat_map(|i| (0..m).map(move |j| (i, j)))
            .map(|(i, j)| matrix[(i, j)])
            .collect();
        array(py, &[m, m], rows)
    }

    pub(super) fn periodic_compensation_couplings_impl<'py>(
        &self,
        py: Python<'py>,
        lattice: [[f64; 3]; 3],
        centers: Vec<[f64; 3]>,
        charges: Vec<f64>,
        radii: Vec<f64>,
        channels: Vec<(usize, usize, i32)>,
        tables: Option<
            Vec<(
                f64,
                usize,
                PyReadonlyArray1<'py, f64>,
                PyReadonlyArray1<'py, f64>,
            )>,
        >,
        sigma: f64,
        cutoff: f64,
    ) -> PyResult<(Array<'py, Complex64>, Array<'py, Complex64>, f64)> {
        use mandacaru_periodic::{setup::electrostatics, setup::shapes};
        if centers.len() != charges.len() || centers.len() != radii.len() {
            return Err(PyValueError::new_err(
                "centers, charges and radii must have equal lengths",
            ));
        }
        let atoms: Vec<_> = centers
            .into_iter()
            .zip(charges)
            .zip(radii)
            .map(|((center, charge), compensation_radius)| shapes::Atom {
                center,
                charge,
                compensation_radius,
            })
            .collect();
        let cell = nalgebra::Matrix3::from_fn(|i, j| lattice[i][j]);
        let count = channels.len();
        let owned_tables = if let Some(tables) = tables {
            let mut table_bytes = 0usize;
            for (_, _, q, f) in &tables {
                let elements = q
                    .len()
                    .checked_add(f.len())
                    .ok_or_else(|| error(Error::Overflow))?;
                table_bytes = table_bytes
                    .checked_add(product(&[elements, 8]).map_err(error)?)
                    .ok_or_else(|| error(Error::Overflow))?;
            }
            let table_reservation = self.inner.reserve(table_bytes).map_err(error)?;
            let mut owned = Vec::with_capacity(tables.len());
            for (radius, l, q, f) in &tables {
                crate::layout(q)?;
                crate::layout(f)?;
                owned.push((*radius, *l, q.as_slice()?.to_vec(), f.as_slice()?.to_vec()));
            }
            drop(table_reservation);
            Some(owned)
        } else {
            None
        };
        let result = py
            .detach(|| {
                let sites = shapes::Sites {
                    atoms: &atoms,
                    channels: &channels,
                    lattice: cell,
                    sigma,
                };
                let shapes = match owned_tables {
                    Some(tbls) => {
                        let shapes = shapes::Shapes::from_tables(&self.inner, &sites, tbls)?;
                        if shapes.top() < cutoff {
                            return Err(mandacaru_math::Error::Invalid(
                                "compensation table does not reach the cutoff".into(),
                            ));
                        }
                        shapes
                    }
                    None => shapes::Shapes::new(&self.inner, &sites, cutoff)?,
                };
                electrostatics::couplings(&self.inner, &shapes, &sites, cutoff)
            })
            .map_err(error)?;
        Ok((
            array(py, &[count, count], result.u.as_slice().to_vec())?,
            array(py, &[count], result.u_ion.as_slice().to_vec())?,
            result.e_ion,
        ))
    }

    pub(super) fn spin_orbit_angular_impl<'py>(
        &self,
        py: Python<'py>,
        l: usize,
        real: bool,
    ) -> PyResult<Array<'py, Complex64>> {
        let out = py
            .detach(|| mandacaru_models::spin_orbit::angular(&self.inner, l, real))
            .map_err(error)?;
        let size = 2 * (2 * l + 1);
        array(py, &[size, size], out.as_slice().to_vec())
    }

    pub(super) fn spin_orbit_pair_impl<'py>(
        &self,
        py: Python<'py>,
        left: PyReadonlyArray2<'py, Complex64>,
        right: PyReadonlyArray2<'py, Complex64>,
        channels: Vec<(usize, bool, Vec<usize>, PyReadonlyArray2<'py, Complex64>)>,
        hermitian: bool,
    ) -> PyResult<Array<'py, Complex64>> {
        use mandacaru_models::{spin_orbit, spin_orbit::Channel, spin_orbit::Projectors};
        let rows = left.shape()[0];
        let columns = right.shape()[0];
        let count = left.shape()[1];
        if right.shape()[1] != count {
            return Err(PyValueError::new_err(
                "left and right spin-orbit projections need matching projector counts",
            ));
        }
        let (left, _left) = copy(&self.inner, &left)?;
        let (right, _right) = copy(&self.inner, &right)?;
        let mut owned = Vec::with_capacity(channels.len());
        let _channels = self
            .inner
            .reserve(product(&[channels.len(), 128]).map_err(error)?)
            .map_err(error)?;
        for (l, real, indices, coupling) in channels {
            crate::layout(&coupling)?;
            if coupling.shape()[0] != coupling.shape()[1] {
                return Err(PyValueError::new_err(
                    "spin-orbit radial coupling must be square",
                ));
            }
            owned.push(Channel {
                l,
                real,
                indices: self.inner.copy_slice(&indices).map_err(error)?,
                radial: coupling.shape()[0],
                coupling: self.inner.copy_slice(coupling.as_slice()?).map_err(error)?,
            });
        }
        let out = py
            .detach(|| {
                spin_orbit::pair(
                    &self.inner,
                    Projectors {
                        left: &left,
                        right: &right,
                        rows,
                        columns,
                        count,
                    },
                    &owned,
                    hermitian,
                )
            })
            .map_err(error)?;
        array(py, &[2 * rows, 2 * columns], out.as_slice().to_vec())
    }

    pub(super) fn wilson_loop_impl<'py>(
        &self,
        py: Python<'py>,
        links: PyReadonlyArrayDyn<'py, Complex64>,
        tolerance: f64,
    ) -> PyResult<(f64, f64)> {
        let shape = links.shape();
        if shape.len() != 3 || shape[1] != shape[2] {
            return Err(PyValueError::new_err(
                "Wilson links need shape (n_links,n_occupied,n_occupied)",
            ));
        }
        let count = shape[0];
        let occupied = shape[1];
        if count == 0 || occupied == 0 {
            return Err(PyValueError::new_err(
                "Wilson links need at least one nonempty link",
            ));
        }
        let (values, _memory) = copy(&self.inner, &links)?;
        py.detach(|| {
            let _work = self.inner.reserve(mandacaru_math::product(&[
                count, occupied, occupied, 16, 2,
            ])?)?;
            let matrices: Vec<_> = values
                .chunks(occupied * occupied)
                .map(|block| nalgebra::DMatrix::from_row_slice(occupied, occupied, block))
                .collect();
            mandacaru_periodic::berry::links::string_phase(&matrices, tolerance)
        })
        .map_err(error)
    }

    pub(super) fn kmesh_impl<'py>(
        &self,
        py: Python<'py>,
        size: [usize; 3],
        gamma: bool,
        rotations: Vec<[i32; 9]>,
        time_reversal: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mesh = py
            .detach(|| spectrum::mesh(&self.inner, size, gamma, &rotations, time_reversal))
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item(
            "full",
            array(
                py,
                &[mesh.full.len(), 3],
                mesh.full.iter().flatten().copied().collect(),
            )?,
        )?;
        out.set_item(
            "points",
            array(
                py,
                &[mesh.points.len(), 3],
                mesh.points.iter().flatten().copied().collect(),
            )?,
        )?;
        out.set_item("weights", mesh.weights.clone())?;
        out.set_item("mapping", mesh.mapping.clone())?;
        Ok(out)
    }

    pub(super) fn fermi_distribution_impl<'py>(
        &self,
        py: Python<'py>,
        eigenvalues: Vec<Vec<f64>>,
        weights: Vec<f64>,
        electrons: f64,
        method: &str,
        width_ha: f64,
        degeneracy: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let method = Smearing::parse(method).map_err(error)?;
        let (mu, occupations, entropy) = py
            .detach(|| {
                let mu = spectrum::fermi(
                    &eigenvalues,
                    &weights,
                    electrons,
                    method,
                    width_ha,
                    degeneracy,
                )?;
                let (occupations, entropy) = spectrum::occupations_and_entropy(
                    &eigenvalues,
                    &weights,
                    mu,
                    method,
                    width_ha,
                    degeneracy,
                );
                Ok::<_, mandacaru_math::Error>((mu, occupations, entropy))
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("fermi_level", mu)?;
        out.set_item("occupations", occupations)?;
        out.set_item("entropy", entropy)?;
        Ok(out)
    }

    pub(super) fn ewald_impl<'py>(
        &self,
        py: Python<'py>,
        positions_bohr: PyReadonlyArray2<'py, f64>,
        charges: PyReadonlyArray1<'py, f64>,
        cell_bohr: PyReadonlyArray2<'py, f64>,
        accuracy: f64,
        eta: Option<f64>,
        points_bohr: Option<PyReadonlyArray2<'py, f64>>,
        softening_bohr: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        if positions_bohr.shape()[1] != 3
            || positions_bohr.shape()[0] != charges.len()
            || cell_bohr.shape() != [3, 3]
            || points_bohr.as_ref().is_some_and(|p| p.shape()[1] != 3)
        {
            return Err(PyValueError::new_err(
                "Ewald positions/points need (N,3), charges (N,) and cell (3,3)",
            ));
        }
        let (positions, _p) = copy(&self.inner, &positions_bohr)?;
        let (charges, _q) = copy(&self.inner, &charges)?;
        let (cell, _c) = copy(&self.inner, &cell_bohr)?;
        let points = points_bohr
            .as_ref()
            .map(|p| copy(&self.inner, p))
            .transpose()?;
        let (result, potential) = py
            .detach(|| {
                let _coordinates = self.inner.reserve(product(&[
                    positions
                        .len()
                        .checked_add(points.as_ref().map_or(0, |v| v.0.len()))
                        .ok_or(mandacaru_math::Error::Overflow)?,
                    8,
                ])?)?;
                let positions: Vec<[f64; 3]> = positions
                    .chunks_exact(3)
                    .map(|r| [r[0], r[1], r[2]])
                    .collect();
                let cell: [f64; 9] = cell
                    .as_slice()
                    .try_into()
                    .map_err(|_| mandacaru_math::Error::Invalid("cell must be 3x3".into()))?;
                let system = Ewald::new(&self.inner, &positions, &charges, cell, accuracy, eta)?;
                let result = system.evaluate(&self.inner)?;
                let potential = points
                    .as_ref()
                    .map(|(v, _)| {
                        let points: Vec<[f64; 3]> =
                            v.chunks_exact(3).map(|r| [r[0], r[1], r[2]]).collect();
                        system.potential(&self.inner, &points, softening_bohr)
                    })
                    .transpose()?;
                Ok::<_, mandacaru_math::Error>((result, potential))
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energy", result.energy)?;
        out.set_item(
            "forces",
            array(py, &[charges.len(), 3], result.forces.as_slice().to_vec())?,
        )?;
        out.set_item("stress", array(py, &[3, 3], result.stress.to_vec())?)?;
        if let Some(potential) = potential {
            out.set_item(
                "potential",
                array(
                    py,
                    &[potential.as_slice().len()],
                    potential.as_slice().to_vec(),
                )?,
            )?;
        }
        Ok(out)
    }

    pub(super) fn periodic_reciprocal_vectors_impl<'py>(
        &self,
        py: Python<'py>,
        lattice_columns: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Array<'py, f64>> {
        let cell_slice = lattice_columns.as_slice()?;
        if cell_slice.len() != 9 {
            return Err(PyValueError::new_err("lattice_columns must be 3x3"));
        }
        let a: [f64; 9] = cell_slice
            .try_into()
            .map_err(|_| PyValueError::new_err("lattice_columns must be 3x3"))?;
        let b = mandacaru_math::grid::reciprocal_matrix(&a).map_err(error)?;
        array(py, &[3, 3], b.to_vec())
    }
}

/// The crystal setup of a request (`Context.periodic_problem_from_request`): the parsed input with
/// the dataset files (and their content digests) of `dataset_paths`, indexed by species.
pub(crate) fn setup_from_request(
    ctx: &Context,
    v: &serde_json::Value,
    dataset_paths: &[String],
) -> PyResult<mandacaru_periodic::setup::PeriodicSetup> {
    let (input, datasets) = input_from_request(ctx, v, dataset_paths)?;
    let directions = mandacaru_periodic::setup::parse_directions_json(v).map_err(error)?;
    let ghosts = mandacaru_periodic::setup::parse_ghosts_json(v).map_err(error)?;
    let solvent = mandacaru_periodic::setup::parse::parse_solvent_json(v).map_err(error)?;
    let electric_field =
        mandacaru_periodic::setup::parse::parse_electric_field_json(v).map_err(error)?;
    mandacaru_periodic::setup::create_setup_with_ghosts(ctx, input, directions, ghosts, datasets)
        .map(|s| s.with_solvent(solvent).with_electric_field(electric_field))
        .map_err(error)
}

/// The setup of a request for a crystal without an orbital basis (`create_medium_setup`), the
/// medium of the plane-wave ground state: the same input and dataset files, no ghosts, solvent or
/// field (the setup refuses what it does not build).
pub(crate) fn medium_setup_from_request(
    ctx: &Context,
    v: &serde_json::Value,
    dataset_paths: &[String],
) -> PyResult<mandacaru_periodic::setup::PeriodicSetup> {
    let (input, datasets) = input_from_request(ctx, v, dataset_paths)?;
    let directions = mandacaru_periodic::setup::parse_directions_json(v).map_err(error)?;
    mandacaru_periodic::setup::create_medium_setup_directed(ctx, input, directions, datasets)
        .map_err(error)
}

/// The parsed input of a request with the dataset files (and digests) and the loaded datasets.
fn input_from_request(
    ctx: &Context,
    v: &serde_json::Value,
    dataset_paths: &[String],
) -> PyResult<(
    mandacaru_periodic::setup::SetupInput,
    Vec<std::sync::Arc<mandacaru_paw::record::PawDataset>>,
)> {
    let mut input = mandacaru_periodic::setup::parse_input_json(v).map_err(error)?;
    if input.dataset_files.is_none() && !dataset_paths.is_empty() {
        let mut files = Vec::with_capacity(dataset_paths.len());
        for p in dataset_paths {
            let digest =
                mandacaru_paw::digest::dataset_content_sha256(ctx, std::path::Path::new(p))
                    .map_err(error)?;
            files.push((p.clone(), digest));
        }
        // The supplied paths are indexed by species. Store them in atom
        // order, including when the species and atom counts happen to match.
        input.dataset_files = Some(
            input
                .atoms
                .iter()
                .map(|atom| {
                    files.get(atom.species).cloned().ok_or_else(|| {
                        pyo3::exceptions::PyValueError::new_err(
                            "atom dataset index is out of range",
                        )
                    })
                })
                .collect::<PyResult<Vec<_>>>()?,
        );
    }
    let mut datasets = Vec::with_capacity(dataset_paths.len());
    for p in dataset_paths {
        datasets.push(std::sync::Arc::new(
            mandacaru_paw::record::PawDataset::read(ctx, std::path::Path::new(p)).map_err(error)?,
        ));
    }
    Ok((input, datasets))
}
