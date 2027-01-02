use super::*;
use numpy::PyArrayMethods;

impl PyContext {
    pub(super) fn solve_atom_impl<'py>(
        &self,
        py: Python<'py>,
        atomic_number: u8,
        points: usize,
        r_max: f64,
        max_iterations: usize,
        tolerance: f64,
        mixing: f64,
        configuration: Option<Vec<(usize, usize, f64)>>,
        confinement: Option<PyReadonlyArray1<'py, f64>>,
        functional: &str,
        relativity: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let model = mandacaru_models::atom::AtomModel {
            functional: functional.to_string(),
            relativity: mandacaru_models::relativity::Treatment::parse(relativity)
                .map_err(error)?,
            j_shares: mandacaru_models::configuration::JShares::LowerFirst,
        };
        let options = mandacaru_models::atom::AtomOptions {
            points,
            r_max,
            max_iterations,
            tolerance,
            mixing,
        };
        atom::solve(
            self,
            py,
            atomic_number,
            options,
            model,
            configuration,
            confinement,
        )
    }

    pub(super) fn solve_radial_impl<'py>(
        &self,
        py: Python<'py>,
        r: PyReadonlyArray1<'py, f64>,
        potential: PyReadonlyArray1<'py, f64>,
        l: usize,
        n_nodes: usize,
        relativity: &str,
        kappa: Option<i32>,
        atomic_number: f64,
        energy_guess: Option<f64>,
    ) -> PyResult<(Array<'py, f64>, f64)> {
        atom::solve_radial(
            self,
            py,
            r,
            potential,
            l,
            n_nodes,
            relativity,
            kappa,
            atomic_number,
            energy_guess,
        )
    }

    pub(super) fn exchange_correlation_impl<'py>(
        &self,
        py: Python<'py>,
        grid: &PySpatialGrid,
        densities: PyReadonlyArray2<'py, f64>,
        functional: &str,
        kinetic_densities: Option<PyReadonlyArray2<'py, f64>>,
        gradient_densities: Option<PyReadonlyArray2<'py, f64>>,
        relativistic: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        if densities.shape() != [2, grid.inner.index.points()] {
            return Err(PyValueError::new_err("densities must have shape (2,ngrid)"));
        }
        let (rho, _memory) = copy(&self.inner, &densities)?;
        if kinetic_densities
            .as_ref()
            .is_some_and(|v| v.shape() != densities.shape())
        {
            return Err(PyValueError::new_err(
                "kinetic densities must match spin densities",
            ));
        }
        let kinetic = kinetic_densities
            .as_ref()
            .map(|v| copy(&self.inner, v))
            .transpose()?;
        if gradient_densities
            .as_ref()
            .is_some_and(|v| v.shape() != [6, grid.inner.index.points()])
        {
            return Err(PyValueError::new_err(
                "gradient densities must have shape (6,ngrid)",
            ));
        }
        let grad = gradient_densities
            .as_ref()
            .map(|v| copy(&self.inner, v))
            .transpose()?;
        let value = py
            .detach(|| {
                mandacaru_models::xc::evaluate_fields_relativistic(
                    &self.inner,
                    &grid.inner,
                    &rho,
                    kinetic.as_ref().map(|v| v.0.as_slice()),
                    grad.as_ref().map(|v| v.0.as_slice()),
                    functional,
                    relativistic,
                )
            })
            .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("energy", value.energy)?;
        if let Some(tau) = value.tau_potentials {
            out.set_item(
                "tau_potentials",
                array(py, &[2, grid.inner.index.points()], tau.as_slice().to_vec())?,
            )?;
        }
        if let Some(gp) = value.gradient_potentials {
            out.set_item(
                "gradient_potentials",
                array(py, &[6, grid.inner.index.points()], gp.as_slice().to_vec())?,
            )?;
        }
        out.set_item(
            "potentials",
            array(
                py,
                &[2, grid.inner.index.points()],
                value.potentials.as_slice().to_vec(),
            )?,
        )?;
        Ok(out)
    }

    pub(super) fn sample_basis_impl<'py>(
        &self,
        py: Python<'py>,
        geometry: &PyGeometry,
        coordinates: PyReadonlyArray2<'py, f64>,
        basis_spec: &str,
    ) -> PyResult<Array<'py, f64>> {
        if coordinates.shape()[1] != 3 {
            return Err(PyValueError::new_err(
                "coordinates must have shape (N,3) in Bohr",
            ));
        }
        let (points, _memory) = copy(&self.inner, &coordinates)?;
        let (m, out) = py
            .detach(|| {
                mandacaru_math::finite(&points, "basis coordinates")?;
                let basis =
                    mandacaru_basis::Basis::build(&self.inner, &geometry.inner, basis_spec)?;
                let out = basis.evaluate_points(&self.inner, &points)?;
                Ok::<_, Error>((basis.orbitals.len(), out))
            })
            .map_err(error)?;
        array(py, &[m, points.len() / 3], out.as_slice().to_vec())
    }

    pub(super) fn molecular_integrals_impl(
        &self,
        py: Python<'_>,
        geometry: &PyGeometry,
        basis_spec: &str,
        spacing_bohr: f64,
        grid: Option<&PySpatialGrid>,
        kinetic: &str,
        cholesky_tolerance: Option<f64>,
        precision: &str,
    ) -> PyResult<molecular::PyIntegrals> {
        let precision = mandacaru_math::storage::Precision::parse(precision).map_err(error)?;
        let geometry = geometry.inner.clone();
        let is_nao = crate::molecular::is_all_electron(basis_spec);
        let grid = match grid {
            Some(grid) => grid.inner.clone(),
            // The default grid of an all-electron molecule's sampled output: its integrals are
            // atom-centered, so the requested spacing is ignored.
            None if is_nao => mandacaru_molecular::integrals::output_grid_of(
                &geometry,
                mandacaru_molecular::integrals::OUTPUT_GRID_SPACING
                    * mandacaru_math::units::ANGSTROM_TO_BOHR,
            )
            .map_err(error)?,
            None => mandacaru_math::SpatialGrid::from_geometry(
                &geometry,
                [spacing_bohr; 3],
                false,
                false,
            )
            .map_err(error)?,
        };
        let build = move || -> mandacaru_math::Result<_> {
            // A `"hubbard"` key of the recipe is the `hubbard_u` request of an all-electron basis
            // (the shells are formed from the built basis); the recipe reader never sees it.
            let (basis_spec, request) = split_hubbard(basis_spec)?;
            let basis_spec = basis_spec.as_str();
            match precision {
                mandacaru_math::storage::Precision::Float32 => {
                    let basis = mandacaru_basis::Basis::build(&self.inner, &geometry, basis_spec)?;
                    let samples = mandacaru_molecular::integrals::orbital_samples(
                        &self.inner,
                        &basis,
                        &grid,
                        precision,
                    )?;
                    let built = mandacaru_molecular::MolecularIntegrals::<f32>::build(
                        &self.inner,
                        (geometry, grid, basis),
                        samples,
                        (kinetic, cholesky_tolerance),
                    )?;
                    let built = match &request {
                        Some(request) => built.with_atomic_hubbard(request)?,
                        None => built,
                    };
                    Ok(molecular::PyIntegrals::float32(built))
                }
                mandacaru_math::storage::Precision::Float64 => {
                    let built = mandacaru_molecular::MolecularIntegrals::new(
                        &self.inner,
                        geometry,
                        grid,
                        basis_spec,
                        kinetic,
                        cholesky_tolerance,
                    )?;
                    let built = match &request {
                        Some(request) => built.with_atomic_hubbard(request)?,
                        None => built,
                    };
                    Ok(molecular::PyIntegrals::wide(built))
                }
            }
        };
        py.detach(|| crate::cancel::on_pool(&self.inner, build))
            .map_err(error)
    }

    pub(super) fn paw_molecular_integrals_impl(
        &self,
        py: Python<'_>,
        geometry: &PyGeometry,
        grid: Option<&PySpatialGrid>,
        metadata: &str,
        arrays: &Bound<'_, PyDict>,
        kinetic: &str,
        cholesky_tolerance: f64,
        precision: &str,
        consume: bool,
        integration_level: Option<u8>,
    ) -> PyResult<molecular::PyIntegrals> {
        let precision = mandacaru_math::storage::Precision::parse(precision).map_err(error)?;
        if let Some(level) = integration_level {
            if level > 2 {
                return Err(PyValueError::new_err(
                    "PAW-NAO integration_level must be 0, 1 or 2",
                ));
            }
            if precision != mandacaru_math::storage::Precision::Float64 {
                return Err(PyValueError::new_err(
                    "PAW-NAO runs at precision=\"float64\" only",
                ));
            }
        }
        let grid_inner = match grid {
            Some(grid) => grid.inner.clone(),
            None if integration_level.is_some() => mandacaru_molecular::integrals::output_grid_of(
                &geometry.inner,
                mandacaru_molecular::integrals::OUTPUT_GRID_SPACING
                    * mandacaru_math::units::ANGSTROM_TO_BOHR,
            )
            .map_err(error)?,
            None => {
                return Err(PyValueError::new_err(
                    "PAW-LCAO molecular integrals require a SpatialGrid",
                ))
            }
        };
        let mut tables = mandacaru_molecular::paw::Arrays::new();
        for py_key in arrays.keys().iter() {
            let key: String = py_key.extract()?;
            let value = arrays.get_item(&py_key)?.ok_or_else(|| {
                pyo3::exceptions::PyKeyError::new_err("molecular array disappeared during transfer")
            })?;
            let values: PyReadonlyArrayDyn<'_, f64> = value.extract()?;
            crate::layout(&values)?;
            tables.insert(
                key,
                self.inner.copy_slice(values.as_slice()?).map_err(error)?,
            );
            if consume {
                arrays.del_item(&py_key)?;
            }
        }
        let _metadata = self.inner.reserve(metadata.len()).map_err(error)?;
        py.detach(crate::cancel::pooled(&self.inner, || match precision {
            mandacaru_math::storage::Precision::Float64 if integration_level.is_some() => Ok(
                molecular::PyIntegrals::wide(mandacaru_molecular::paw::build_atomic(
                    &self.inner,
                    geometry.inner.clone(),
                    grid_inner.clone(),
                    metadata,
                    tables,
                    integration_level.unwrap_or(1),
                    kinetic,
                    cholesky_tolerance,
                )?),
            ),
            mandacaru_math::storage::Precision::Float32 => Ok(molecular::PyIntegrals::float32(
                mandacaru_molecular::paw::build_float32(
                    &self.inner,
                    geometry.inner.clone(),
                    grid_inner.clone(),
                    metadata,
                    tables,
                    kinetic,
                    cholesky_tolerance,
                )?,
            )),
            mandacaru_math::storage::Precision::Float64 => Ok(molecular::PyIntegrals::wide(
                mandacaru_molecular::paw::build(
                    &self.inner,
                    geometry.inner.clone(),
                    grid_inner.clone(),
                    metadata,
                    tables,
                    kinetic,
                    cholesky_tolerance,
                )?,
            )),
        }))
        .map_err(error)
    }

    pub(super) fn mp2_from_block_impl<'py>(
        &self,
        py: Python<'py>,
        oovv: &Bound<'py, PyAny>,
        energies: &Bound<'py, PyAny>,
        occupied: usize,
        canonical: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        fn real_vec(input: &Bound<'_, PyAny>, what: &str) -> PyResult<(Vec<usize>, Vec<f64>)> {
            const IMAGINARY_TOLERANCE: f64 = 1e-8;
            if let Ok(arr) = input.extract::<PyReadonlyArrayDyn<'_, f64>>() {
                let shape = arr.shape().to_vec();
                let data: Vec<f64> = arr.as_array().iter().copied().collect();
                return Ok((shape, data));
            }
            let arr = input.extract::<PyReadonlyArrayDyn<'_, Complex64>>()?;
            let shape = arr.shape().to_vec();
            let mut real = Vec::with_capacity(arr.len());
            let mut max_imag = 0.0_f64;
            for &z in arr.as_array().iter() {
                let im = z.im.abs();
                if im > max_imag {
                    max_imag = im;
                }
                real.push(z.re);
            }
            if max_imag > IMAGINARY_TOLERANCE {
                return Err(PyValueError::new_err(format!(
                    "the {what} has an imaginary part of {max_imag:.2e} Ha: the orbitals are genuinely complex, and the MP2 natural orbitals are built as a real rotation.  Use the 'energy' active_space method for a complex basis."
                )));
            }
            Ok((shape, real))
        }
        let (oovv_shape, oovv) = real_vec(oovv, "MP2 block")?;
        let (energies_shape, energies) = real_vec(energies, "orbital energies")?;
        let (canonical_shape, canonical) = real_vec(canonical, "canonical rotation")?;
        let m = energies.len();
        if energies_shape.len() != 1
            || occupied == 0
            || occupied >= m
            || canonical_shape != [m, m]
            || oovv_shape != [occupied, occupied, m - occupied, m - occupied]
        {
            return Err(PyValueError::new_err("MP2 block dimensions disagree"));
        }
        let out = py
            .detach(|| {
                mandacaru_molecular::correlation::from_block(
                    &self.inner,
                    &oovv,
                    &energies,
                    occupied,
                    &canonical,
                )
            })
            .map_err(error)?;
        advanced::mp2_result(py, out)
    }

    pub(super) fn paw_eigenpair_impl<'py>(
        &self,
        py: Python<'py>,
        radii: PyReadonlyArray1<'py, f64>,
        potential: PyReadonlyArray1<'py, f64>,
        projectors: PyReadonlyArray2<'py, f64>,
        coupling: PyReadonlyArray2<'py, f64>,
        overlap: PyReadonlyArray2<'py, f64>,
        state: usize,
        vectors: bool,
    ) -> PyResult<(f64, Option<Array<'py, f64>>)> {
        let n = radii.len();
        let rank = projectors.shape()[0];
        if projectors.shape()[1] != n
            || coupling.shape() != [rank, rank]
            || overlap.shape() != [rank, rank]
        {
            return Err(PyValueError::new_err(
                "PAW projectors must be (rank,nodes) and coupling/overlap (rank,rank)",
            ));
        }
        let (radii, _r) = copy(&self.inner, &radii)?;
        let (potential, _v) = copy(&self.inner, &potential)?;
        let (projectors, _p) = copy(&self.inner, &projectors)?;
        let (coupling, _d) = copy(&self.inner, &coupling)?;
        let (overlap, _q) = copy(&self.inner, &overlap)?;
        let result = py
            .detach(|| {
                mandacaru_paw::spectrum::eigenpair(
                    &self.inner,
                    mandacaru_paw::spectrum::Channel {
                        radii: &radii,
                        potential: &potential,
                        projectors: &projectors,
                        coupling: &coupling,
                        overlap: &overlap,
                        rank,
                    },
                    state,
                    vectors,
                )
            })
            .map_err(error)?;
        let vector = result
            .vector
            .as_ref()
            .map(|v| array(py, &[n], v.as_slice().to_vec()))
            .transpose()?;
        Ok((result.energy, vector))
    }

    pub(super) fn real_shell_impl<'py>(
        &self,
        py: Python<'py>,
        coordinates: PyReadonlyArray2<'py, f64>,
        center: [f64; 3],
        support: f64,
        knots: PyReadonlyArray1<'py, f64>,
        coefficients: PyReadonlyArray1<'py, f64>,
        cutoff: f64,
        l: i32,
        ms: PyReadonlyArray1<'py, i32>,
        derivative: i32,
    ) -> PyResult<Array<'py, f64>> {
        if coordinates.shape()[0] != 3 {
            return Err(PyValueError::new_err("coordinates must have shape (3,G)"));
        }
        let points = coordinates.shape()[1];
        let (xyz, _xyz) = copy(&self.inner, &coordinates)?;
        let (b, _b) = copy(&self.inner, &knots)?;
        let (c, _c) = copy(&self.inner, &coefficients)?;
        let (ms, _ms) = copy(&self.inner, &ms)?;
        let spline = kernels::Spline::new(&b, &c, cutoff, l).map_err(error)?;
        let result = py
            .detach(|| {
                kernels::real_shell(
                    &self.inner,
                    [&xyz[..points], &xyz[points..2 * points], &xyz[2 * points..]],
                    center,
                    support,
                    &spline,
                    &ms,
                    derivative,
                )
            })
            .map_err(error)?;
        array(py, &[ms.len(), points], result.as_slice().to_vec())
    }

    pub(super) fn tkatchenko_scheffler_impl<'py>(
        &self,
        py: Python<'py>,
        geometry: &PyGeometry,
        functional: &str,
        volume_ratios: Option<PyReadonlyArray1<'py, f64>>,
        s_r: Option<f64>,
        r_max_angstrom: Option<f64>,
        l_decay_angstrom: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ratios = match volume_ratios {
            Some(ref v) => Some(copy(&self.inner, v)?),
            None => None,
        };
        let ratios_slice = ratios.as_ref().map(|(vec, _res)| vec.as_slice());
        let out = py
            .detach(|| {
                mandacaru_models::ts::tkatchenko_scheffler(
                    &geometry.inner,
                    functional,
                    ratios_slice,
                    s_r,
                    r_max_angstrom,
                    l_decay_angstrom,
                )
            })
            .map_err(error)?;
        let n = geometry.inner.numbers().len();
        let dict = PyDict::new(py);
        dict.set_item("energy_ha", out.energy_ha)?;
        dict.set_item("energy_ev", out.energy_ev)?;
        let mut forces_ha_flat = Vec::with_capacity(n * 3);
        let mut forces_ev_flat = Vec::with_capacity(n * 3);
        for i in 0..n {
            for a in 0..3 {
                forces_ha_flat.push(out.forces_ha_bohr[i][a]);
                forces_ev_flat.push(out.forces_ev_angstrom[i][a]);
            }
        }
        dict.set_item("forces_ha_bohr", array(py, &[n, 3], forces_ha_flat)?)?;
        dict.set_item("forces_ev_angstrom", array(py, &[n, 3], forces_ev_flat)?)?;
        if let Some(stress) = out.stress_ha_bohr3 {
            let flat: Vec<f64> = stress.iter().flatten().copied().collect();
            dict.set_item("stress_ha_bohr3", array(py, &[3, 3], flat)?)?;
        }
        Ok(dict)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mbd_impl<'py>(
        &self,
        py: Python<'py>,
        geometry: &PyGeometry,
        functional: &str,
        options: &Bound<'py, PyDict>,
        periodic: Option<&crate::periodic::PyPeriodicResult>,
        reference: Option<&crate::molecular::PyMeanField>,
        crystal: Option<&crate::periodic::PyCrystal>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let opt = |key: &str| -> PyResult<Option<Bound<'py, PyAny>>> {
            Ok(options.get_item(key)?.filter(|v| !v.is_none()))
        };
        let beta: Option<f64> = opt("beta")?.map(|v| v.extract()).transpose()?;
        let gradients: bool = opt("gradients")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(true);
        let expansion: Option<usize> = opt("expansion")?.map(|v| v.extract()).transpose()?;
        let eigenvalue_remapping: bool = opt("eigenvalue_remapping")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(true);
        let kpts: Option<[usize; 3]> = opt("kpts")?.map(|v| v.extract()).transpose()?;
        let r_sr_cut: Option<f64> = opt("r_sr_cut")?.map(|v| v.extract()).transpose()?;
        let n_freq: usize = opt("n_freq")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or(15);

        let method: String = opt("method")?
            .map(|v| v.extract())
            .transpose()?
            .unwrap_or_else(|| "mbd".to_string());
        let is_nl = method == "mbd-nl";
        let resolved_beta = match beta {
            Some(b) => Some(b),
            None if is_nl => {
                Some(mandacaru_models::mbd::functional_mbd_nl_beta(functional).map_err(error)?)
            }
            None => None,
        };

        let explicit_vr: Option<Vec<f64>> =
            opt("volume_ratios")?.map(|v| v.extract()).transpose()?;
        let aim_params = if is_nl && explicit_vr.is_none() {
            match periodic {
                Some(per) => Some(per.mbd_nl_aim_parameters_rust(py, n_freq)?),
                None => match reference {
                    Some(mf) => Some(mf.mbd_nl_aim_parameters_rust(py, n_freq)?),
                    None => None,
                },
            }
        } else {
            None
        };
        let volume_ratios: Option<Vec<f64>> = if aim_params.is_some() {
            None
        } else {
            match explicit_vr {
                Some(v) => Some(v),
                None => match periodic {
                    Some(per) => Some(
                        per.hirshfeld_volume_ratios(py, None, None, None)?
                            .to_vec()?,
                    ),
                    None => match reference {
                        Some(mf) => Some(
                            mf.hirshfeld_volume_ratios(py, None, None, Vec::new(), None, None)?
                                .to_vec()?,
                        ),
                        None => None,
                    },
                },
            }
        };
        let k_points = if geometry.inner.pbc().iter().any(|&p| p) && kpts.is_none() {
            crystal.and_then(|c| {
                let kp = c.kpoints()?;
                let wt = c.weights()?;
                Some(
                    kp.into_iter()
                        .zip(wt)
                        .map(|(k_cart, weight)| mandacaru_models::mbd::MbdKPoint { k_cart, weight })
                        .collect(),
                )
            })
        } else {
            None
        };
        let mbd_opts = mandacaru_models::mbd::MbdOptions {
            beta: resolved_beta,
            volume_ratios: volume_ratios.clone(),
            gradients,
            expansion,
            eigenvalue_remapping,
            n_freq,
            kpts,
            k_points,
            r_sr_cut_angstrom: r_sr_cut,
            aim_params,
        };
        let n = geometry.inner.numbers().len();
        let out = py
            .detach(|| mandacaru_models::mbd::mbd_rsscs(&geometry.inner, functional, &mbd_opts))
            .map_err(error)?;
        crate::models::mbd_result_to_pydict(
            py,
            out,
            n,
            expansion,
            volume_ratios.as_deref(),
            &method,
        )
    }
}

impl PyContext {
    /// `remove_force_translation` of an `(atoms, 3)` array in its own precision `T`.
    pub(super) fn force_translation_removed<'py, T>(
        &self,
        py: Python<'py>,
        values: PyReadonlyArray2<'py, T>,
    ) -> PyResult<Array<'py, T>>
    where
        T: mandacaru_math::Real + numpy::Element + std::iter::Sum,
    {
        let atoms = values.shape()[0];
        if values.shape()[1] != 3 {
            return Err(PyValueError::new_err("forces must have shape (atoms,3)"));
        }
        let (values, _memory) = copy(&self.inner, &values)?;
        let projected = py
            .detach(|| mandacaru_math::rigid::remove_translation(&self.inner, &values))
            .map_err(error)?;
        array(py, &[atoms, 3], projected.as_slice().to_vec())
    }
}

/// The recipe `spec` without its `"hubbard"` key and that key's `hubbard_u` request, if any.
fn split_hubbard(
    spec: &str,
) -> Result<(String, Option<mandacaru_models::hubbard_request::Request>), Error> {
    let mut value: serde_json::Value = serde_json::from_str(spec)
        .map_err(|e| Error::Invalid(format!("the basis recipe is not JSON: {e}")))?;
    let Some(text) = value.as_object_mut().and_then(|o| o.remove("hubbard")) else {
        return Ok((spec.to_string(), None));
    };
    let text = text.as_str().ok_or_else(|| {
        Error::Invalid("the recipe's hubbard key is the request's JSON text".into())
    })?;
    Ok((
        value.to_string(),
        Some(mandacaru_models::hubbard_request::Request::parse(text)?),
    ))
}
