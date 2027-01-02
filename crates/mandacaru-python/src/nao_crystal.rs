//! Binding of the all-electron numerical-orbital crystal (`mandacaru_molecular::atom_centered::
//! periodic`): the request's arrays in, the converged energy, levels and derivatives out. No
//! numerics here.
use super::{error, PyContext};
use crate::bloch_reference::{PyBlochReference, ReferenceHeld};
use mandacaru_molecular::atom_centered::periodic::{
    driver::{
        hubbard_response, quantum_model_with_finite_size, solve_bands, solve_density, solve_filed,
        Held, Problem,
    },
    Options,
};
use std::sync::Arc;

/// The problem of a crystal request: the geometry, the basis recipe and the state options (spin,
/// smearing, spin-orbit, `+U` shells), shared by the SCF and the linear response of `U`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn problem_of(
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    functional: &str,
    mesh: [usize; 3],
    smearing_ha: Option<f64>,
    smearing: &str,
    exxdiv_treatment: &str,
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    moments: Option<Vec<f64>>,
    ghosts: Vec<usize>,
    unrestricted: bool,
    gamma: bool,
    symmetry: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
) -> PyResult<(Problem, usize, f64, bool)> {
    // A collinear start of a spin-orbit crystal is along z: its moments become the start vectors.
    let moment_vectors = match moment_vectors {
        None if (spin_orbit || ghf) && moments.iter().flatten().any(|v| *v != 0.) => {
            Some(moments.iter().flatten().map(|m| [0., 0., *m]).collect())
        }
        other => other,
    };
    // Start vectors replace the collinear start moments.
    let moments = if moment_vectors.is_some() {
        Some(Vec::new())
    } else {
        moments
    };
    // The spin-orbit term of the scalar-relativistic basis, or a start moment turned in space,
    // asks for the spinor (noncollinear) crystal: always a free moment, semilocal functional.
    let spinor = spin_orbit || ghf || moment_vectors.is_some();
    let mut flags = vec![false; numbers.len()];
    for &atom in &ghosts {
        *flags.get_mut(atom).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "ghost atom {atom} is not an atom of the cell"
            ))
        })? = true;
    }
    let (spins, moment) = match &moments {
        _ if free_moment => (2, 0.),
        Some(m) if m.iter().any(|v| *v != 0.) => (2, m.iter().sum()),
        _ => (if unrestricted || free_moment { 2 } else { 1 }, 0.),
    };
    let problem = Problem {
        ghosts: if ghosts.is_empty() { vec![] } else { flags },
        numbers,
        positions,
        cell,
        spec: spec_json.to_string(),
        options: Options {
            functional: functional.to_string(),
            mesh,
            // Fermi-Dirac at 0.1 eV unless given, as the other crystals; a hybrid fills whole bands
            // (every occupied band costs a pair of Poisson solves).
            smearing: match smearing_ha {
                Some(width) if width < 0. => {
                    return Err(PyValueError::new_err(format!(
                        "the smearing width must not be negative, got {width}"
                    )))
                }
                Some(width) => width,
                None if mandacaru_models::functional(functional)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
                    .screened_exchange
                    .is_some() =>
                {
                    0.
                }
                None => 0.003_674_932_217_565_499,
            },
            scheme: match smearing {
                "fermi-dirac" | "gaussian" | "methfessel-paxton" => {
                    mandacaru_math::smearing::Smearing::parse(smearing)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?
                }
                other => {
                    return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
                        "a NAO crystal fills with smearing 'fermi-dirac', 'gaussian' or 'methfessel-paxton', not {other:?} (no tetrahedron weights on the atom-centered grid)"
                    )))
                }
            },
            gygi_baldereschi: {
                let func_def = mandacaru_models::functional(functional)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                let is_screened = func_def
                    .screened_exchange
                    .is_some_and(|(range, _)| range > 0.);
                let is_hybrid =
                    functional.eq_ignore_ascii_case("hf") || func_def.screened_exchange.is_some();
                match exxdiv_treatment {
                    "auto" => is_screened,
                    "none" => false,
                    "gygi-baldereschi" if is_hybrid => is_screened,
                    "gygi-baldereschi" => {
                        return Err(PyValueError::new_err(format!(
                            "exxdiv_treatment='gygi-baldereschi' applies to a hybrid or Hartree-Fock functional, not {functional:?}"
                        )))
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown exxdiv_treatment {other}; use 'auto', 'none' or 'gygi-baldereschi'"
                        )))
                    }
                }
            },
            tolerance,
            max_iterations,
            charge,
            moment: match &moments {
                _ if free_moment => None,
                Some(m) if m.iter().any(|v| *v != 0.) => Some(m.iter().sum()),
                _ => unrestricted.then_some(0.),
            },
            // The grid is made invariant under the space group of the crystal and the density is
            // averaged over it: a spin-polarized state is the symmetric one (the start moments
            // that differ inside an orbit run on the full grid).
            symmetry,
            starts: moments.unwrap_or_default(),
            spinor,
            spinor_starts: moment_vectors.unwrap_or_default(),
            hubbard: hubbard_u
                .as_deref()
                .map(mandacaru_models::hubbard_request::Request::parse)
                .transpose()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            free_moment,
            shifted: mesh.map(|n| !gamma && n % 2 == 0),
            ..Options::default()
        },
    };
    Ok((problem, spins, moment, spinor))
}
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyDict, PyTuple},
};

/// The converged state of a crystal solved for its energy only, at either precision.
enum Kept {
    F64(Held<f64>),
    F32(Held<f32>),
    Paw(
        Arc<(
            mandacaru_molecular::atom_centered::periodic::paw::PawCrystal,
            mandacaru_molecular::atom_centered::periodic::paw::PawCrystalState,
        )>,
    ),
}

/// Cached RI-V RPA screening shared between `get_gw()` and subsequent `get_excitations(kernel='bse')`
/// / `get_dielectric_function(kernel='bse')` calls on the same converged crystal state.
enum CachedScreening {
    None,
    F64(std::sync::Arc<mandacaru_molecular::atom_centered::periodic::gw::RiScreening<f64>>),
    F32(std::sync::Arc<mandacaru_molecular::atom_centered::periodic::gw::RiScreening<f32>>),
}

/// Lightweight warm-start guess (only the converged Fock matrix blocks, with no `Solid`,
/// integration grid, electrostatics, or real-space tables retained across geometry steps).
#[pyclass(name = "CrystalGuess", module = "mandacaru._native", frozen)]
pub struct PyCrystalGuess {
    fock: mandacaru_molecular::atom_centered::periodic::solid::StateBlocks,
}

#[derive(FromPyObject)]
enum CrystalGuessInput<'py> {
    Guess(PyRef<'py, PyCrystalGuess>),
    State(PyRef<'py, PyCrystalState>),
}

/// The state of an energy-only crystal solve, kept so its forces, stress, LDOS/STM, G0W0, BSE,
/// and SHG run directly on that state without another SCF.
#[pyclass(name = "CrystalState", module = "mandacaru._native", frozen)]
pub struct PyCrystalState {
    ctx: mandacaru_math::Context,
    problem: Problem,
    kept: Kept,
    fock: mandacaru_molecular::atom_centered::periodic::solid::StateBlocks,
    project_translation: bool,
    screening: std::sync::Mutex<CachedScreening>,
    /// The excited state the run asked for: the derivatives are then those of its energy.
    excited: Option<ExcitedRoot>,
}

/// One root of the response: Tamm-Dancoff, spin triplet and its index.
type ExcitedRoot = (bool, bool, usize);

#[pymethods]
impl PyCrystalState {
    /// Returns a lightweight [`PyCrystalGuess`] holding only the converged Fock blocks so
    /// geometry relaxations can warm-start the next step without retaining the full `Solid`.
    fn warm_start(&self) -> PyCrystalGuess {
        PyCrystalGuess {
            fock: self.fock.clone(),
        }
    }

    /// The forces (Hartree/Bohr, `forces_hartree_bohr`) and, when `stress` is asked, the stress
    /// (Hartree/Bohr^3, `stress_hartree_bohr3`) of the kept state.
    #[pyo3(signature = (*, stress = false))]
    fn derivatives<'py>(&self, py: Python<'py>, stress: bool) -> PyResult<Bound<'py, PyDict>> {
        if !matches!(self.kept, Kept::Paw(_)) {
            self.problem.require_analytic_derivatives().map_err(error)?;
        }
        if let Some(root) = self.excited {
            let out = PyDict::new(py);
            let narrow = matches!(self.kept, Kept::F32(_));
            put_excited(
                &out,
                &self.ctx,
                &self.problem,
                root,
                narrow,
                self.project_translation,
                Some(stress),
            )?;
            return Ok(out);
        }
        let mut d = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => held.derivatives(stress),
            Kept::F32(held) => held.derivatives(stress),
            Kept::Paw(held) => {
                let (forces, s) = held.0.derivatives(&held.1, stress)?;
                Ok(
                    mandacaru_molecular::atom_centered::periodic::driver::Derivatives {
                        forces,
                        stress: s.unwrap_or([[0.0; 3]; 3]),
                    },
                )
            }
        })?;
        if self.project_translation && !d.forces.is_empty() {
            let n = d.forces.len() as f64;
            let mean: [f64; 3] =
                std::array::from_fn(|x| d.forces.iter().map(|f| f[x]).sum::<f64>() / n);
            for f in &mut d.forces {
                for x in 0..3 {
                    f[x] -= mean[x];
                }
            }
        }
        let out = PyDict::new(py);
        out.set_item("forces_hartree_bohr", d.forces)?;
        if stress {
            out.set_item("stress_hartree_bohr3", d.stress)?;
        }
        Ok(out)
    }

    /// Evaluate 3D energy-windowed real-space LDOS directly on this converged crystal state.
    #[pyo3(signature = (fermi_ha, e_min_ha, e_max_ha, shape, *, fermi_referenced = true, smearing = "step", smearing_width_ha = 0.005))]
    fn ldos<'py>(
        &self,
        py: Python<'py>,
        fermi_ha: f64,
        e_min_ha: f64,
        e_max_ha: f64,
        shape: [usize; 3],
        fermi_referenced: bool,
        smearing: &str,
        smearing_width_ha: f64,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_molecular::ldos::{periodic_ldos_grid, LdosWindow};
        let sm = super::properties_ext::parse_smearing(smearing, smearing_width_ha)?;
        let window = LdosWindow {
            e_min_ha,
            e_max_ha,
            fermi_referenced,
            smearing: sm,
        };
        let res = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => periodic_ldos_grid(held, fermi_ha, &window, shape),
            Kept::F32(held) => periodic_ldos_grid(held, fermi_ha, &window, shape),
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "LDOS is not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;
        super::properties_ext::ldos_dict(py, &res)
    }

    /// Simulate a Tersoff-Hamann STM image (constant-height or constant-current) directly on this
    /// converged crystal state.
    #[pyo3(signature = (fermi_ha, bias_v, grid_xy, *, mode = "constant_height", z_bohr = 3.0, isovalue = 1e-4, z_min_bohr = 0.5, z_max_bohr = 6.0, nz = 16, relative_to_top_atom = true, smearing = "fermi-dirac", smearing_width_ha = 0.005, spin = None))]
    #[allow(clippy::too_many_arguments)]
    fn stm<'py>(
        &self,
        py: Python<'py>,
        fermi_ha: f64,
        bias_v: f64,
        grid_xy: [usize; 2],
        mode: &str,
        z_bohr: f64,
        isovalue: f64,
        z_min_bohr: f64,
        z_max_bohr: f64,
        nz: usize,
        relative_to_top_atom: bool,
        smearing: &str,
        smearing_width_ha: f64,
        spin: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_molecular::ldos::{simulate_stm_periodic, StmMode, StmRequest};
        let sm = super::properties_ext::parse_smearing(smearing, smearing_width_ha)?;
        let stm_mode = match mode.to_ascii_lowercase().as_str() {
            "constant_height" | "constant-height" => StmMode::ConstantHeight {
                z_bohr,
                relative_to_top_atom,
            },
            "constant_current" | "constant-current" => StmMode::ConstantCurrent {
                isovalue,
                z_min_bohr,
                z_max_bohr,
                nz,
                relative_to_top_atom,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "STM mode must be 'constant_height' or 'constant_current', got {other:?}"
                )))
            }
        };
        let req = StmRequest {
            bias_v,
            smearing: sm,
            grid_xy,
            mode: stm_mode,
            spin,
        };
        let res = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => simulate_stm_periodic(held, fermi_ha, &req),
            Kept::F32(held) => simulate_stm_periodic(held, fermi_ha, &req),
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "STM is not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;
        super::properties_ext::stm_dict(py, &res)
    }

    /// Evaluate `"density"` or `"spin_density"` on a regular unit-cell grid directly on this
    /// converged crystal state (column-stored `SpatialGrid` voxel vectors, respecting ghost atoms).
    #[pyo3(signature = (quantity = "density", shape = None, *, charge = 0.0, grid_spacing = None))]
    fn volumetric_field<'py>(
        &self,
        py: Python<'py>,
        quantity: &str,
        shape: Option<[usize; 3]>,
        charge: f64,
        grid_spacing: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let shape = match grid_spacing {
            None => shape,
            Some(_) if shape.is_some() => {
                return Err(PyValueError::new_err(
                    "specify grid or grid_spacing, not both",
                ))
            }
            Some(spacing) => {
                let spacing = spacing * mandacaru_math::units::ANGSTROM_TO_BOHR;
                Some(
                    match &self.kept {
                        Kept::F64(held) => held.volumetric_shape(spacing),
                        Kept::F32(held) => held.volumetric_shape(spacing),
                        Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                            "volumetric fields are not implemented for PAW-NAO crystals yet".into(),
                        )),
                    }
                    .map_err(error)?,
                )
            }
        };
        let field = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => held.volumetric_field(quantity, shape, charge),
            Kept::F32(held) => held.volumetric_field(quantity, shape, charge),
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "volumetric fields are not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;
        let grid =
            mandacaru_math::SpatialGrid::new(field.shape, field.origin_bohr, field.step_bohr, true)
                .map_err(error)?;
        let out = PyDict::new(py);
        out.set_item("data", crate::arrays::array(py, &field.shape, field.data)?)?;
        out.set_item(
            "grid",
            Py::new(py, crate::geometry::PySpatialGrid { inner: grid })?,
        )?;
        out.set_item(
            "numbers",
            crate::arrays::array(
                py,
                &[field.numbers.len()],
                field.numbers.iter().map(|&z| i64::from(z)).collect(),
            )?,
        )?;
        out.set_item(
            "positions",
            crate::arrays::array(
                py,
                &[field.positions_bohr.len(), 3],
                field.positions_bohr.iter().flatten().copied().collect(),
            )?,
        )?;
        out.set_item(
            "charges",
            crate::arrays::array(py, &[field.charges.len()], field.charges)?,
        )?;
        out.set_item("integral", field.integral)?;
        out.set_item("norm", field.norm)?;
        out.set_item("n_electrons", field.n_electrons)?;
        Ok(out)
    }

    /// One-shot RI-V $G_0W_0$ quasiparticle energies directly on this converged crystal state.
    #[pyo3(signature = (*, functional = "lda", bands = None, omega_p = None, damping = None, self_consistent_omega = false, symmetry = true, atomic_units = false, cutoff = None, exchange_cutoff = None))]
    #[allow(clippy::too_many_arguments)]
    fn gw<'py>(
        &self,
        py: Python<'py>,
        functional: &str,
        bands: Option<(usize, usize)>,
        omega_p: Option<f64>,
        damping: Option<f64>,
        self_consistent_omega: bool,
        symmetry: bool,
        atomic_units: bool,
        cutoff: Option<f64>,
        exchange_cutoff: Option<f64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_math::units::{from_user, to_user, Quantity};
        use mandacaru_molecular::atom_centered::periodic::gw::g0w0_cached;
        use mandacaru_periodic::gw::GwRequest;

        let energy = |v: f64| from_user(v, Quantity::Energy, atomic_units);
        let mut req = GwRequest::default();
        if let Some(c) = cutoff {
            req.cutoff = from_user(c, Quantity::Wavenumber, atomic_units);
        }
        req.exchange_cutoff =
            exchange_cutoff.map(|c| from_user(c, Quantity::Wavenumber, atomic_units));
        req.bands = bands;
        req.omega_p = omega_p.map_or(1.0, energy);
        req.damping = damping.map_or(0.005, energy);
        req.self_consistent_omega = self_consistent_omega;
        req.symmetry = symmetry;

        let out = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => {
                let prev = match &*self.screening.lock().unwrap_or_else(|e| e.into_inner()) {
                    CachedScreening::F64(s) => Some(s.clone()),
                    _ => None,
                };
                let (res, scr) = g0w0_cached(held, &req, prev.as_ref())?;
                *self.screening.lock().unwrap_or_else(|e| e.into_inner()) =
                    CachedScreening::F64(scr);
                Ok(res)
            }
            Kept::F32(held) => {
                let prev = match &*self.screening.lock().unwrap_or_else(|e| e.into_inner()) {
                    CachedScreening::F32(s) => Some(s.clone()),
                    _ => None,
                };
                let (res, scr) = g0w0_cached(held, &req, prev.as_ref())?;
                *self.screening.lock().unwrap_or_else(|e| e.into_inner()) =
                    CachedScreening::F32(scr);
                Ok(res)
            }
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "G0W0 is not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;

        let user = |values: &[f64], q| to_user(values, q, atomic_units, 1).map_err(error);
        let dict = PyDict::new(py);
        dict.set_item(
            "ks_direct_gap",
            user(&[out.ks_direct_gap], Quantity::Energy)?[0],
        )?;
        dict.set_item(
            "ks_indirect_gap",
            user(&[out.ks_indirect_gap], Quantity::Energy)?[0],
        )?;
        dict.set_item(
            "qp_direct_gap",
            user(&[out.qp_direct_gap], Quantity::Energy)?[0],
        )?;
        dict.set_item(
            "qp_indirect_gap",
            user(&[out.qp_indirect_gap], Quantity::Energy)?[0],
        )?;
        let tables = out.qp_eigenvalues.len();
        let width = out.qp_eigenvalues.first().map_or(0, Vec::len);
        dict.set_item(
            "qp_eigenvalues",
            crate::arrays::array(
                py,
                &[tables, width],
                user(
                    &out.qp_eigenvalues
                        .iter()
                        .flatten()
                        .copied()
                        .collect::<Vec<_>>(),
                    Quantity::Energy,
                )?,
            )?,
        )?;
        dict.set_item(
            "exchange_cutoff",
            user(&[out.exchange_cutoff], Quantity::Wavenumber)?[0],
        )?;
        dict.set_item("cutoff", user(&[out.cutoff], Quantity::Wavenumber)?[0])?;
        dict.set_item("omega_p", user(&[out.omega_p], Quantity::Energy)?[0])?;
        dict.set_item("damping", user(&[out.damping], Quantity::Energy)?[0])?;
        dict.set_item("symmetry", out.symmetry)?;
        dict.set_item("ibz_kpoints", out.ibz_kpoints)?;
        dict.set_item("ibz_qpoints", out.ibz_qpoints)?;
        dict.set_item("full_kpoints", out.full_kpoints)?;
        dict.set_item("wall_time_s", out.wall_time_s)?;
        dict.set_item("functional", functional)?;
        dict.set_item("energy_unit", if atomic_units { "Ha" } else { "eV" })?;
        let gap = |v: f64| {
            format!(
                "{:.6}",
                user(&[v], Quantity::Energy).map_or(f64::NAN, |x| x[0])
            )
        };
        let record: Vec<(String, String)> = vec![
            (
                "reference".into(),
                format!("kohn-sham {functional} (NAO RI-V)"),
            ),
            (
                "symmetry".into(),
                format!(
                    "{} (ibz k {} of {}, q {} of {})",
                    out.symmetry,
                    out.ibz_kpoints,
                    out.full_kpoints,
                    out.ibz_qpoints,
                    out.full_kpoints
                ),
            ),
            ("ks_direct_gap".into(), gap(out.ks_direct_gap)),
            ("ks_indirect_gap".into(), gap(out.ks_indirect_gap)),
            ("qp_direct_gap".into(), gap(out.qp_direct_gap)),
            ("qp_indirect_gap".into(), gap(out.qp_indirect_gap)),
            ("wall_time_s".into(), format!("{:.2}", out.wall_time_s)),
        ];
        dict.set_item("record", record)?;
        dict.set_item("txt", out.to_txt())?;
        dict.set_item("json", out.to_json().map_err(error)?)?;
        Ok(dict)
    }

    /// Fourier-interpolated $G_0W_0$ band structure along `k_points_frac` on this converged crystal.
    #[pyo3(signature = (qp_eigenvalues, k_points_frac, *, atomic_units = false))]
    fn gw_bands<'py>(
        &self,
        py: Python<'py>,
        qp_eigenvalues: Vec<Vec<f64>>,
        k_points_frac: Vec<[f64; 3]>,
        atomic_units: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_math::units::{from_user, to_user, Quantity};
        use mandacaru_molecular::atom_centered::periodic::gw::gw_band_structure;

        let gw_stub = mandacaru_periodic::gw::GwResult {
            states: Vec::new(),
            qp_eigenvalues: qp_eigenvalues
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&e| from_user(e, Quantity::Energy, atomic_units))
                        .collect()
                })
                .collect(),
            ks_direct_gap: 0.0,
            ks_indirect_gap: 0.0,
            qp_direct_gap: 0.0,
            qp_indirect_gap: 0.0,
            cutoff: 0.0,
            exchange_cutoff: 0.0,
            omega_p: 0.0,
            damping: 0.0,
            symmetry: false,
            ibz_kpoints: 0,
            ibz_qpoints: 0,
            full_kpoints: 0,
            wall_time_s: 0.0,
            precision: mandacaru_math::storage::Precision::Float64,
        };
        let out = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => gw_band_structure(held, &gw_stub, &k_points_frac),
            Kept::F32(held) => gw_band_structure(held, &gw_stub, &k_points_frac),
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "GW band structure is not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;
        let user = |values: &[f64], q| to_user(values, q, atomic_units, 1).map_err(error);
        let dict = PyDict::new(py);
        dict.set_item("vbm", user(&[out.vbm_ha], Quantity::Energy)?[0])?;
        dict.set_item("cbm", user(&[out.cbm_ha], Quantity::Energy)?[0])?;
        dict.set_item(
            "direct_gap",
            user(&[out.direct_gap_ha], Quantity::Energy)?[0],
        )?;
        dict.set_item(
            "indirect_gap",
            user(&[out.indirect_gap_ha], Quantity::Energy)?[0],
        )?;
        let spins = out.ks_eigenvalues.len();
        let points = out.k_points_frac.len();
        let flat_ks: Vec<f64> = out
            .ks_eigenvalues
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect();
        let flat_qp: Vec<f64> = out
            .qp_eigenvalues
            .iter()
            .flatten()
            .flatten()
            .copied()
            .collect();
        dict.set_item(
            "ks_eigenvalues",
            crate::arrays::array(
                py,
                &[spins, points, out.bands],
                user(&flat_ks, Quantity::Energy)?,
            )?,
        )?;
        dict.set_item(
            "qp_eigenvalues",
            crate::arrays::array(
                py,
                &[spins, points, out.bands],
                user(&flat_qp, Quantity::Energy)?,
            )?,
        )?;
        dict.set_item(
            "kpoints",
            crate::arrays::array(
                py,
                &[points, 3],
                out.k_points_frac.iter().flatten().copied().collect(),
            )?,
        )?;
        dict.set_item("csv", out.to_csv())?;
        dict.set_item("txt", out.to_txt())?;
        dict.set_item("json", out.to_json().map_err(error)?)?;
        Ok(dict)
    }

    /// $G_0W_0$ Total DOS and atom-projected Mulliken PDOS on `energies`.
    #[pyo3(signature = (qp_eigenvalues, energies, *, width = 0.1, atomic_units = false))]
    fn gw_dos<'py>(
        &self,
        py: Python<'py>,
        qp_eigenvalues: Vec<Vec<f64>>,
        energies: Vec<f64>,
        width: f64,
        atomic_units: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_math::units::{from_user, to_user, Quantity};
        use mandacaru_molecular::atom_centered::periodic::gw::gw_dos;

        let energies_ha: Vec<f64> = energies
            .iter()
            .map(|&e| from_user(e, Quantity::Energy, atomic_units))
            .collect();
        let width_ha = from_user(width, Quantity::Energy, atomic_units);
        let gw_stub = mandacaru_periodic::gw::GwResult {
            states: Vec::new(),
            qp_eigenvalues: qp_eigenvalues
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&e| from_user(e, Quantity::Energy, atomic_units))
                        .collect()
                })
                .collect(),
            ks_direct_gap: 0.0,
            ks_indirect_gap: 0.0,
            qp_direct_gap: 0.0,
            qp_indirect_gap: 0.0,
            cutoff: 0.0,
            exchange_cutoff: 0.0,
            omega_p: 0.0,
            damping: 0.0,
            symmetry: false,
            ibz_kpoints: 0,
            ibz_qpoints: 0,
            full_kpoints: 0,
            wall_time_s: 0.0,
            precision: mandacaru_math::storage::Precision::Float64,
        };
        let out = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => gw_dos(held, &gw_stub, &energies_ha, width_ha),
            Kept::F32(held) => gw_dos(held, &gw_stub, &energies_ha, width_ha),
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "GW DOS is not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;
        let user = |values: &[f64], q| to_user(values, q, atomic_units, 1).map_err(error);
        let n = out.energies_ha.len();
        let dict = PyDict::new(py);
        dict.set_item("vbm", user(&[out.vbm_ha], Quantity::Energy)?[0])?;
        dict.set_item("spins", out.spins)?;
        dict.set_item(
            "energies",
            crate::arrays::array(py, &[n], user(&out.energies_ha, Quantity::Energy)?)?,
        )?;
        dict.set_item(
            "total_dos",
            crate::arrays::array(
                py,
                &[out.spins, n],
                user(&out.total_dos, Quantity::InverseEnergy)?,
            )?,
        )?;
        let channels_atoms = out.pdos.len().checked_div(n).unwrap_or(0);
        dict.set_item(
            "pdos",
            crate::arrays::array(
                py,
                &[n, channels_atoms],
                user(&out.pdos, Quantity::InverseEnergy)?,
            )?,
        )?;
        dict.set_item("csv", out.to_csv())?;
        dict.set_item("json", out.to_json().map_err(error)?)?;
        Ok(dict)
    }

    /// Periodic `NAO` Bethe–Salpeter Equation (BSE) excitons and optical dielectric function
    /// directly on this converged crystal state (no redundant SCF).
    #[pyo3(signature = (*, num_states = 5, approximation = "tda", spin = None, bands = None, scissor = 0.0, qp_eigenvalues = None, dielectric = false, energies = None, damping = 0.1, direction = None, energy_scale = 1.0, unit = "Ha", krylov = 300))]
    #[allow(clippy::too_many_arguments)]
    fn bse<'py>(
        &self,
        py: Python<'py>,
        num_states: usize,
        approximation: &str,
        spin: Option<&str>,
        bands: Option<(usize, usize)>,
        scissor: f64,
        qp_eigenvalues: Option<Vec<Vec<f64>>>,
        dielectric: bool,
        energies: Option<Vec<f64>>,
        damping: f64,
        direction: Option<&Bound<'py, PyAny>>,
        energy_scale: f64,
        unit: &str,
        krylov: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_molecular::atom_centered::periodic::{
            bse::{bse_cached, BseRequest},
            response::Response,
        };
        let tda = match approximation {
            "tda" => true,
            "casida" => false,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown approximation {other:?}: use 'tda' or 'casida'"
                )))
            }
        };
        let triplet = match spin {
            None | Some("singlet") => false,
            Some("triplet") => true,
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "unknown spin {other:?}: use 'singlet' or 'triplet'"
                )))
            }
        };
        let dir_vec: Option<[f64; 3]> = match direction {
            None => None,
            Some(d) => {
                if let Ok(name) = d.extract::<String>() {
                    match name.as_str() {
                        "x" => Some([1.0, 0.0, 0.0]),
                        "y" => Some([0.0, 1.0, 0.0]),
                        "z" => Some([0.0, 0.0, 1.0]),
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "direction must be 'x', 'y', 'z' or a 3-vector, not {name:?}"
                            )))
                        }
                    }
                } else {
                    Some(d.extract::<[f64; 3]>()?)
                }
            }
        };
        let qp_ha = qp_eigenvalues.map(|rows| {
            rows.into_iter()
                .map(|r| r.into_iter().map(|v| v / energy_scale).collect())
                .collect()
        });
        let req = BseRequest {
            tda,
            triplet,
            roots: num_states,
            window: bands,
            scissor: scissor / energy_scale,
            qp_eigenvalues: qp_ha,
            krylov,
        };
        let sol = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => {
                let prev = match &*self.screening.lock().unwrap_or_else(|e| e.into_inner()) {
                    CachedScreening::F64(s) => Some(s.clone()),
                    _ => None,
                };
                let (res, scr) = bse_cached(held, &req, prev.as_ref())?;
                let mut guard = self.screening.lock().unwrap_or_else(|e| e.into_inner());
                if matches!(*guard, CachedScreening::None) {
                    *guard = CachedScreening::F64(scr);
                }
                Ok(res)
            }
            Kept::F32(held) => {
                let prev = match &*self.screening.lock().unwrap_or_else(|e| e.into_inner()) {
                    CachedScreening::F32(s) => Some(s.clone()),
                    _ => None,
                };
                let (res, scr) = bse_cached(held, &req, prev.as_ref())?;
                let mut guard = self.screening.lock().unwrap_or_else(|e| e.into_inner());
                if matches!(*guard, CachedScreening::None) {
                    *guard = CachedScreening::F32(scr);
                }
                Ok(res)
            }
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "BSE is not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;
        let response = &sol.response;
        let shown = response.roots.len().min(num_states.max(1));
        let roots = &response.roots[..shown];
        let user = |v: f64| v * energy_scale;
        let n = roots.len();

        let out = PyDict::new(py);
        let view = PyDict::new(py);
        view.set_item(
            "energies",
            crate::arrays::array(py, &[n], roots.iter().map(|r| user(r.energy)).collect())?,
        )?;
        view.set_item(
            "binding",
            crate::arrays::array(
                py,
                &[n],
                roots
                    .iter()
                    .map(|r| user(response.onset - r.energy))
                    .collect(),
            )?,
        )?;
        view.set_item("onset", user(response.onset))?;
        let weights: Vec<f64> = roots
            .iter()
            .flat_map(|r| {
                (0..3).map(move |a| {
                    user(
                        4.0 * std::f64::consts::PI.powi(2) * r.moment[a].norm_sqr()
                            / (response.volume * r.energy * r.energy),
                    )
                })
            })
            .collect();
        view.set_item("weights", crate::arrays::array(py, &[n, 3], weights)?)?;
        view.set_item(
            "participation",
            crate::arrays::array(py, &[n], roots.iter().map(|r| r.participation).collect())?,
        )?;
        view.set_item(
            "kpoint_weights",
            crate::arrays::array(
                py,
                &[n, response.blocks],
                roots
                    .iter()
                    .flat_map(|r| r.k_weights.iter().copied())
                    .collect(),
            )?,
        )?;
        view.set_item(
            "dominant",
            roots
                .iter()
                .map(|r| (r.dominant.0, r.dominant.1, r.dominant.2, r.dominant.3))
                .collect::<Vec<_>>(),
        )?;
        view.set_item(
            "dominant_channels",
            roots.iter().map(|r| r.channel).collect::<Vec<_>>(),
        )?;
        view.set_item("spin", if triplet { "triplet" } else { "singlet" })?;
        view.set_item("kernel", "bse")?;
        view.set_item("approximation", approximation)?;
        view.set_item(
            "static_tensor",
            crate::arrays::array(
                py,
                &[3, 3],
                response.static_tensor().iter().flatten().copied().collect(),
            )?,
        )?;
        view.set_item("kpoints", response.kpoints)?;
        view.set_item("bands", response.bands.to_vec())?;
        view.set_item("transitions", response.transitions)?;
        view.set_item("hermiticity", response.hermiticity)?;
        view.set_item("residuals", vec![0.0f64; n])?;
        view.set_item("converged", true)?;
        view.set_item(
            "solver",
            if response.transitions <= 2000 {
                "dense"
            } else {
                "davidson"
            },
        )?;
        view.set_item("f_sum", response.f_sum().to_vec())?;
        view.set_item("electrons", response.electrons)?;
        view.set_item("energy_unit", unit)?;
        view.set_item(
            "record",
            vec![
                ("approximation".to_string(), approximation.to_string()),
                ("kernel".to_string(), "bse".to_string()),
                (
                    "spin".to_string(),
                    if triplet { "triplet" } else { "singlet" }.to_string(),
                ),
                ("transitions".to_string(), response.transitions.to_string()),
                ("kpoints".to_string(), response.kpoints.to_string()),
                (
                    format!("onset_{unit}"),
                    format!("{:.6}", user(response.onset)),
                ),
                (
                    format!("first_root_{unit}"),
                    roots
                        .first()
                        .map_or("none".to_string(), |r| format!("{:.6}", user(r.energy))),
                ),
                (
                    "hermiticity".to_string(),
                    format!("{:.3e}", response.hermiticity),
                ),
            ],
        )?;
        out.set_item("excitations", view)?;

        let grid = match (dielectric, energies) {
            (_, Some(g)) => Some(g),
            (true, None) => Some(
                mandacaru_periodic::optics::dielectric::default_frequencies()
                    .iter()
                    .map(|e| e * energy_scale)
                    .collect(),
            ),
            (false, None) => None,
        };
        if let Some(grid) = grid {
            let dict = PyDict::new(py);
            let m = grid.len();
            let freqs_ha: Vec<f64> = grid.iter().map(|e| e / energy_scale).collect();
            let tensors = sol
                .dielectric_tensor(&freqs_ha, damping / energy_scale)
                .map_err(error)?;
            let along: Vec<_> = tensors
                .iter()
                .map(|t| Response::along(t, dir_vec))
                .collect();
            let flat: Vec<numpy::Complex64> = tensors
                .iter()
                .flat_map(|t| {
                    t.iter()
                        .flatten()
                        .map(|v| numpy::Complex64::new(v.re, v.im))
                })
                .collect();
            dict.set_item("energies", crate::arrays::array(py, &[m], grid.clone())?)?;
            dict.set_item("tensor", crate::arrays::array(py, &[m, 3, 3], flat)?)?;
            dict.set_item(
                "epsilon",
                crate::arrays::array(
                    py,
                    &[m],
                    along
                        .iter()
                        .map(|v| numpy::Complex64::new(v.re, v.im))
                        .collect(),
                )?,
            )?;
            dict.set_item(
                "loss",
                crate::arrays::array(
                    py,
                    &[m],
                    along
                        .iter()
                        .map(|e| {
                            -(numpy::Complex64::new(1., 0.) / numpy::Complex64::new(e.re, e.im)).im
                        })
                        .collect(),
                )?,
            )?;
            let eps_c64: Vec<mandacaru_math::C64> = along
                .iter()
                .map(|v| mandacaru_math::C64::new(v.re, v.im))
                .collect();
            dict.set_item(
                "absorption",
                crate::arrays::array(
                    py,
                    &[m],
                    mandacaru_math::units::to_user(
                        &mandacaru_periodic::optics::dielectric::absorption(&freqs_ha, &eps_c64),
                        mandacaru_math::units::Quantity::Wavenumber,
                        unit == "Ha",
                        1,
                    )
                    .map_err(error)?,
                )?,
            )?;
            dict.set_item(
                "static_tensor",
                crate::arrays::array(
                    py,
                    &[3, 3],
                    response.static_tensor().iter().flatten().copied().collect(),
                )?,
            )?;
            dict.set_item("sum_rule", response.f_sum().to_vec())?;
            dict.set_item("damping", damping)?;
            dict.set_item("onset", user(response.onset))?;
            dict.set_item("kernel", "bse")?;
            dict.set_item("direction", dir_vec.map(|d| d.to_vec()))?;
            dict.set_item("kpoints", response.kpoints)?;
            dict.set_item("kpoints_diagonalized", response.kpoints)?;
            dict.set_item("momentum_residual", response.hermiticity)?;
            dict.set_item("scissor", scissor)?;
            dict.set_item("cutoff", py.None())?;
            dict.set_item("bands", response.bands.to_vec())?;
            dict.set_item("energy_unit", unit)?;
            dict.set_item(
                "record",
                vec![
                    ("kernel".to_string(), "bse".to_string()),
                    ("approximation".to_string(), approximation.to_string()),
                    ("transitions".to_string(), response.transitions.to_string()),
                    (
                        format!("onset_{unit}"),
                        format!("{:.6}", user(response.onset)),
                    ),
                ],
            )?;
            out.set_item("dielectric", dict)?;
        }
        Ok(out)
    }

    /// Second-Harmonic Generation $\chi^{(2)}_{abc}(-2\omega; \omega, \omega)$ directly on this
    /// converged crystal state (zero redundant SCF).
    #[pyo3(signature = (*, functional = "lda", energies = None, damping = 0.1, atomic_units = false, bands = None, scissor = 0.0, symmetry = true, kpts = None))]
    #[allow(clippy::too_many_arguments)]
    fn shg<'py>(
        &self,
        py: Python<'py>,
        functional: &str,
        energies: Option<Vec<f64>>,
        damping: f64,
        atomic_units: bool,
        bands: Option<(usize, usize)>,
        scissor: f64,
        symmetry: bool,
        kpts: Option<[usize; 3]>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_math::units::{from_user, to_user, Quantity};
        use mandacaru_molecular::atom_centered::periodic::nlo::shg as run_shg;
        use mandacaru_periodic::optics::{dielectric as optics, nlo::NloRequest};

        let energy = |v: f64| from_user(v, Quantity::Energy, atomic_units);
        let freqs = match energies {
            Some(v) => v.iter().map(|&x| energy(x)).collect(),
            None => optics::default_frequencies(),
        };
        let mut req = NloRequest::new(freqs, energy(damping));
        req.window = bands;
        req.scissor = energy(scissor);
        req.reduce = symmetry;

        let started = std::time::Instant::now();
        let out = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => run_shg(held, &req, kpts),
            Kept::F32(held) => run_shg(held, &req, kpts),
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "SHG is not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;

        let n = out.frequencies.len();
        let user = |values: &[f64], q| to_user(values, q, atomic_units, 1).map_err(error);
        let flatten_c = |tensors: &[[[[mandacaru_math::C64; 3]; 3]; 3]]| -> Vec<numpy::Complex64> {
            tensors
                .iter()
                .flat_map(|t| t.iter().flat_map(|a| a.iter().flatten()))
                .map(|v| numpy::Complex64::new(v.re, v.im))
                .collect()
        };
        let flatten_r = |t: &[[[f64; 3]; 3]; 3]| -> Vec<f64> {
            t.iter().flat_map(|a| a.iter().flatten()).copied().collect()
        };
        let labels: Vec<String> = out
            .independent_components
            .iter()
            .map(|c| c.label())
            .collect();
        let dict = PyDict::new(py);
        dict.set_item(
            "energies",
            crate::arrays::array(py, &[n], user(&out.frequencies, Quantity::Energy)?)?,
        )?;
        dict.set_item("damping", user(&[out.damping], Quantity::Energy)?[0])?;
        dict.set_item("scissor", user(&[out.scissor], Quantity::Energy)?[0])?;
        dict.set_item("centrosymmetric", out.centrosymmetric)?;
        dict.set_item("point_group_order", out.point_group_order)?;
        dict.set_item("independent_components", &labels)?;
        dict.set_item(
            "tensor_au",
            crate::arrays::array(py, &[n, 3, 3, 3], flatten_c(&out.tensor))?,
        )?;
        dict.set_item(
            "tensor_pm_per_v",
            crate::arrays::array(py, &[n, 3, 3, 3], flatten_c(&out.tensor_pm_per_v))?,
        )?;
        dict.set_item(
            "static_au",
            crate::arrays::array(py, &[3, 3, 3], flatten_r(&out.static_tensor))?,
        )?;
        dict.set_item(
            "static_pm_per_v",
            crate::arrays::array(py, &[3, 3, 3], flatten_r(&out.static_tensor_pm_per_v))?,
        )?;
        dict.set_item("csv", out.to_csv())?;
        dict.set_item("json", out.to_json().map_err(error)?)?;
        let static_summary = if out.centrosymmetric {
            "0.0 (centrosymmetric)".to_string()
        } else if labels.is_empty() {
            "0.0".to_string()
        } else {
            out.independent_components
                .iter()
                .map(|c| {
                    format!(
                        "{}={:.4} pm/V",
                        c.label(),
                        out.static_tensor_pm_per_v[c.a][c.b][c.c]
                    )
                })
                .collect::<Vec<_>>()
                .join(", ")
        };
        dict.set_item(
            "record",
            vec![
                (
                    "reference".to_string(),
                    format!("kohn-sham {functional} (NAO)"),
                ),
                (
                    "mesh".to_string(),
                    format!("{} {} {}", out.mesh[0], out.mesh[1], out.mesh[2]),
                ),
                (
                    "point_group_order".to_string(),
                    out.point_group_order.to_string(),
                ),
                (
                    "centrosymmetric".to_string(),
                    out.centrosymmetric.to_string(),
                ),
                (
                    "independent_components".to_string(),
                    if labels.is_empty() {
                        "none".into()
                    } else {
                        labels.join(" ")
                    },
                ),
                ("static_chi2".to_string(), static_summary),
                (
                    "wall_time_s".to_string(),
                    format!("{:.2}", started.elapsed().as_secs_f64()),
                ),
            ],
        )?;
        Ok(dict)
    }

    /// All-electron periodic `NAO` XAS / XANES spectrum on this converged crystal state.
    #[pyo3(signature = (*, absorbing_atom = 0, core_hole = "hch1s", energies, broadening = "gaussian", fwhm = 0.5, fwhm_max = None, e_onset = None, e_ramp_end = None, dscf_onset = None, polarization = None, kpts = None, atomic_units = false))]
    #[allow(clippy::too_many_arguments)]
    fn xas<'py>(
        &self,
        py: Python<'py>,
        absorbing_atom: usize,
        core_hole: &str,
        energies: Vec<f64>,
        broadening: &str,
        fwhm: f64,
        fwhm_max: Option<f64>,
        e_onset: Option<f64>,
        e_ramp_end: Option<f64>,
        dscf_onset: Option<f64>,
        polarization: Option<[f64; 3]>,
        kpts: Option<[usize; 3]>,
        atomic_units: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        use mandacaru_molecular::atom_centered::periodic::xas::periodic_xas;
        let req = crate::real_time::parse_xas_request(
            absorbing_atom,
            core_hole,
            energies,
            broadening,
            fwhm,
            fwhm_max,
            e_onset,
            e_ramp_end,
            dscf_onset,
            polarization,
            atomic_units,
        )?;
        let out = crate::cancel::detach_cancellable(py, &self.ctx, || match &self.kept {
            Kept::F64(held) => periodic_xas(&self.ctx, &self.problem, held, &req, kpts),
            Kept::F32(held) => periodic_xas(&self.ctx, &self.problem, held, &req, kpts),
            Kept::Paw(_) => Err(mandacaru_math::Error::Unsupported(
                "XAS is not implemented for PAW-NAO crystals yet".into(),
            )),
        })?;
        let functional = self.problem.options.functional.clone();
        crate::real_time::xas_result_to_pydict(
            py,
            &out,
            format!("kohn-sham {functional} (NAO)"),
            functional,
            atomic_units,
        )
    }
}

/// The SCF of an all-electron crystal on the atom-centered grid. Positions and cell (one lattice
/// vector per row) are in Bohr; `spec_json` is the `NAO` recipe. `forces` and `stress` ask for
/// the derivatives (Hartree/Bohr and Hartree/Bohr^3, tensile positive).
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, functional = "lda", mesh = [1, 1, 1], smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "auto", tolerance = 1e-8, max_iterations = 60, charge = 0.0, moments = None, ghosts = Vec::new(), forces = false, stress = false, prepare_derivatives = false, precision = "float64", unrestricted = false, gamma = true, project_translation = false, symmetry = false, free_moment = false, path_kpoints = None, field_shape = None, spin_orbit = false, moment_vectors = None, hubbard_u = None, ghf = false, save_state = None, load_state = None, guess_state = None, solvent_json = None, multigrid_scf = "auto", atomic_units = true, pbc = [true; 3], excited_state = None, mixing = None, spin_mixing = None, history = None, algorithm = None, kerker_q0 = None, eigensolver = None, level_shift = None, initial_guess = None, preconditioner = None, resta_eps0 = None))]
#[allow(clippy::too_many_arguments)]
fn nao_crystal<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    functional: &str,
    mesh: [usize; 3],
    smearing_ha: Option<f64>,
    smearing: &str,
    exxdiv_treatment: &str,
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    moments: Option<Vec<f64>>,
    ghosts: Vec<usize>,
    forces: bool,
    stress: bool,
    prepare_derivatives: bool,
    precision: &str,
    unrestricted: bool,
    gamma: bool,
    project_translation: bool,
    symmetry: bool,
    free_moment: bool,
    path_kpoints: Option<Vec<[f64; 3]>>,
    field_shape: Option<[usize; 3]>,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    hubbard_u: Option<String>,
    ghf: bool,
    save_state: Option<std::path::PathBuf>,
    load_state: Option<std::path::PathBuf>,
    guess_state: Option<CrystalGuessInput<'_>>,
    solvent_json: Option<&str>,
    multigrid_scf: &str,
    atomic_units: bool,
    pbc: [bool; 3],
    excited_state: Option<PyRef<'_, crate::excitations::PyExcitedStateTarget>>,
    mixing: Option<f64>,
    spin_mixing: Option<f64>,
    history: Option<usize>,
    algorithm: Option<String>,
    kerker_q0: Option<f64>,
    eigensolver: Option<String>,
    level_shift: Option<f64>,
    initial_guess: Option<String>,
    preconditioner: Option<String>,
    resta_eps0: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = &context.inner;
    let mg_mode = mandacaru_molecular::MultigridScf::parse(multigrid_scf).map_err(error)?;
    let solvent_model = match solvent_json {
        Some(text) => {
            let v: serde_json::Value =
                serde_json::from_str(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
            mandacaru_periodic::setup::parse::parse_solvent_json(&v).map_err(error)?
        }
        None => None,
    };
    let effective_symmetry = symmetry && solvent_model.is_none();
    let (mut problem, spins, moment, spinor) = problem_of(
        numbers,
        positions,
        cell,
        spec_json,
        functional,
        mesh,
        smearing_ha,
        smearing,
        exxdiv_treatment,
        tolerance,
        max_iterations,
        charge,
        moments,
        ghosts,
        unrestricted,
        gamma,
        effective_symmetry,
        free_moment,
        spin_orbit,
        moment_vectors,
        hubbard_u,
        ghf,
    )?;
    problem.options.isolated = pbc.map(|p| !p);
    if exxdiv_treatment == "auto" && problem.options.isolated.iter().any(|&i| i) {
        problem.options.gygi_baldereschi = false;
    }
    problem.options.solvent = solvent_model.clone();
    problem.options.multigrid_scf = mg_mode;
    problem.options.mixing = mixing;
    problem.options.spin_mixing = spin_mixing;
    problem.options.history = history;
    problem.options.algorithm = algorithm;
    problem.options.kerker_q0 = kerker_q0;
    problem.options.eigensolver = eigensolver;
    problem.options.level_shift = level_shift;
    problem.options.initial_guess = initial_guess;
    problem.options.preconditioner = preconditioner;
    problem.options.resta_eps0 = resta_eps0;
    problem.options.save_state = save_state;
    problem.options.load_state = load_state;
    if problem.options.load_state.is_none() {
        if let Some(guess) = guess_state {
            problem.options.guess = match guess {
                CrystalGuessInput::Guess(g) => g.fock.clone(),
                CrystalGuessInput::State(s) => s.fock.clone(),
            };
        }
    }
    let excited = excited_state
        .as_ref()
        .map(|target| target.crystal_root())
        .transpose()?;
    let mut bands = None;
    let mut fields = None;
    let mut kept = None;
    let points: Vec<[f64; 3]> = field_shape.map_or_else(Vec::new, |shape| {
        let n = shape.map(|v| v.max(1));
        let mut points = Vec::with_capacity(n[0] * n[1] * n[2]);
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    let f = [
                        i as f64 / n[0] as f64,
                        j as f64 / n[1] as f64,
                        k as f64 / n[2] as f64,
                    ];
                    points.push(std::array::from_fn(|x| {
                        (0..3).map(|a| f[a] * cell[a][x]).sum::<f64>()
                    }));
                }
            }
        }
        points
    });
    let (output, derivatives) = match (precision, &path_kpoints) {
        _ if field_shape.is_some() && (forces || stress || path_kpoints.is_some()) => {
            return Err(PyValueError::new_err(
                "the density on a grid and the derivatives or bands are separate requests",
            ))
        }
        ("float64", None) if field_shape.is_some() => {
            let (o, d) = py
                .detach(crate::cancel::pooled(ctx, || {
                    solve_density::<f64>(ctx, &problem, &points)
                }))
                .map_err(error)?;
            fields = Some(d);
            (o, None)
        }
        ("float32", None) if field_shape.is_some() => {
            let (o, d) = py
                .detach(crate::cancel::pooled(ctx, || {
                    solve_density::<f32>(ctx, &problem, &points)
                }))
                .map_err(error)?;
            fields = Some(d);
            (o, None)
        }
        (_, Some(_)) if forces || stress => {
            return Err(PyValueError::new_err(
                "the bands along a path and the derivatives are separate requests",
            ))
        }
        ("float64", Some(path)) => {
            let (o, b) = py
                .detach(crate::cancel::pooled(ctx, || {
                    solve_bands::<f64>(ctx, &problem, path)
                }))
                .map_err(error)?;
            bands = Some(b);
            (o, None)
        }
        ("float32", Some(path)) => {
            let (o, b) = py
                .detach(crate::cancel::pooled(ctx, || {
                    solve_bands::<f32>(ctx, &problem, path)
                }))
                .map_err(error)?;
            bands = Some(b);
            (o, None)
        }
        ("float64", None) => {
            let need_derivs = (forces || stress) && excited.is_none();
            let (o, held, d) = crate::cancel::detach_cancellable(py, ctx, || {
                let (o, held) =
                    solve_filed::<f64>(ctx, &problem, need_derivs || prepare_derivatives)?;
                let d = if need_derivs {
                    Some(held.derivatives(stress)?)
                } else {
                    None
                };
                Ok((o, held, d))
            })?;
            kept = Some(Kept::F64(held));
            (o, d)
        }
        ("float32", None) => {
            let need_derivs = (forces || stress) && excited.is_none();
            let (o, held, d) = crate::cancel::detach_cancellable(py, ctx, || {
                let (o, held) =
                    solve_filed::<f32>(ctx, &problem, need_derivs || prepare_derivatives)?;
                let d = if need_derivs {
                    Some(held.derivatives(stress)?)
                } else {
                    None
                };
                Ok((o, held, d))
            })?;
            kept = Some(Kept::F32(held));
            (o, d)
        }
        (other, _) => {
            return Err(PyValueError::new_err(format!(
                "precision must be \"float32\" or \"float64\", not {other:?}"
            )))
        }
    };
    let out = PyDict::new(py);
    out.set_item("energy_hartree", output.energy)?;
    out.set_item(
        "magnetic_moment",
        if free_moment || spinor {
            output.magnetic_moment
        } else {
            moment
        },
    )?;
    out.set_item("spins", spins)?;
    out.set_item("converged", output.converged)?;
    out.set_item("n_iterations", output.iterations)?;
    out.set_item("n_points", output.grid_points)?;
    out.set_item("m_orbitals", output.orbitals)?;
    out.set_item("symmetry_operations", output.symmetry_operations)?;
    out.set_item("bloch_memory_mib", output.bloch_memory_mib)?;
    let unit = if atomic_units { "Ha" } else { "eV" };
    let scf_rows = pyo3::types::PyList::empty(py);
    for row in &output.scf_iterations {
        let item = PyDict::new(py);
        item.set_item("iter", row.iteration)?;
        item.set_item(
            "energy",
            mandacaru_engine::run_log::from_hartree(row.energy, unit).map_err(error)?,
        )?;
        item.set_item(
            "dE",
            row.delta
                .map(|d| mandacaru_engine::run_log::from_hartree(d, unit))
                .transpose()
                .map_err(error)?,
        )?;
        item.set_item("residual", row.residual)?;
        if let Some(m) = row.moment {
            item.set_item("moment", m)?;
        }
        scf_rows.append(item)?;
    }
    out.set_item("scf_iterations", scf_rows)?;
    if let Some(note) = output.multigrid {
        out.set_item("multigrid_scf", note.line())?;
    }
    // Resolved [BASIS] and [SCF SETUP] metadata directly from Rust's canonical policy so Python
    // never re-derives defaults or hardcoded hybrid lists.
    {
        let spec_val = serde_json::from_str::<serde_json::Value>(spec_json).unwrap_or_default();
        let n_zeta = spec_val["n_zeta"].as_u64().unwrap_or(2) as usize;
        let n_pol = spec_val["n_polarization"].as_u64().unwrap_or(1) as usize;
        let size_label = mandacaru_basis::nao::zeta_size_label(n_zeta, n_pol);
        let grid_opts = mandacaru_basis::GridOptions::parse(&spec_val).unwrap_or_default();
        let bmeta = PyDict::new(py);
        bmeta.set_item("name", "NAO")?;
        bmeta.set_item("size", size_label)?;
        bmeta.set_item(
            "integration_level",
            spec_val["integration_level"].as_u64().unwrap_or(1),
        )?;
        bmeta.set_item("radial_grid", grid_opts.radial_grid.as_str())?;
        bmeta.set_item("angular_pruning", grid_opts.angular_pruning.as_str())?;
        bmeta.set_item("partition", grid_opts.partition.as_str())?;
        if let Some(rp) = grid_opts.radial_points {
            bmeta.set_item("radial_points", rp)?;
        }
        if let Some(ad) = grid_opts.angular_degree {
            bmeta.set_item("angular_degree", ad)?;
        }
        bmeta.set_item("m_orbitals", output.orbitals)?;
        bmeta.set_item("n_points", output.grid_points)?;
        bmeta.set_item("precision", precision)?;
        bmeta.set_item(
            "integration_grid",
            "atom-centered (grid_spacing ignored for integration)",
        )?;
        out.set_item("basis_meta", bmeta)?;

        let has_exact = problem.options.functional.eq_ignore_ascii_case("hf")
            || mandacaru_models::functional(&problem.options.functional)
                .map(|f| f.screened_exchange.is_some())
                .unwrap_or(false);
        let is_f64 = precision != "float32";
        let spin_pol = problem.options.moment.is_some() || problem.options.free_moment;
        let warm_started = !problem.options.guess.is_empty();
        let scf_setup = PyDict::new(py);
        scf_setup.set_item("functional", &problem.options.functional)?;
        if spinor {
            scf_setup.set_item("scf_eigensolver", "direct")?;
            scf_setup.set_item("scf_mixer", "pulay-diis")?;
            scf_setup.set_item(
                "scf_initial_guess",
                if warm_started { "warm-start" } else { "hcore" },
            )?;
            scf_setup.set_item("scf_preconditioner", "none")?;
        } else {
            let pol_in = mandacaru_models::scf_policy::CrystalScfPolicyInput {
                algorithm: problem.options.algorithm.as_deref(),
                eigensolver: problem.options.eigensolver.as_deref(),
                initial_guess: problem.options.initial_guess.as_deref(),
                preconditioner: problem.options.preconditioner.as_deref(),
                kerker_q0: problem.options.kerker_q0,
                resta_eps0: problem.options.resta_eps0,
                mixing: problem.options.mixing,
                spin_mixing: problem.options.spin_mixing,
                history: problem.options.history,
                level_shift: problem.options.level_shift,
            };
            if let Ok(p) = mandacaru_models::scf_policy::ResolvedCrystalScfPolicy::resolve(
                &pol_in,
                is_f64,
                has_exact,
                is_f64,
                warm_started,
                spin_pol,
            ) {
                scf_setup.set_item("scf_eigensolver", p.eigensolver.as_str())?;
                scf_setup.set_item("scf_mixer", p.algorithm.log_label())?;
                scf_setup.set_item("scf_initial_guess", p.initial_guess_label())?;
                scf_setup.set_item("scf_preconditioner", p.preconditioner.describe())?;
                if let Some(b) = p.reported_mixing {
                    scf_setup.set_item("scf_mixing", format!("{b:.3}"))?;
                }
                if let Some(sb) = p.reported_spin_mixing {
                    scf_setup.set_item("scf_spin_mixing", format!("{sb:.3}"))?;
                }
                if let Some(sh) = p.level_shift {
                    scf_setup.set_item("scf_level_shift_Ha", format!("{sh:.3}"))?;
                }
            }
        }
        let m_arr = problem.options.mesh;
        scf_setup.set_item(
            "mesh",
            format!("({}, {}, {})", m_arr[0], m_arr[1], m_arr[2]),
        )?;
        scf_setup.set_item("nk_full", output.kpoints.len())?;
        scf_setup.set_item("nk_ibz", output.irreducible_kpoints.len())?;
        scf_setup.set_item("symmetry_operations", output.symmetry_operations)?;
        scf_setup.set_item("n_points", output.grid_points)?;
        scf_setup.set_item("m_orbitals", output.orbitals)?;
        scf_setup.set_item(
            "bloch_memory_mib",
            format!("{:.3}", output.bloch_memory_mib),
        )?;
        scf_setup.set_item(
            "compute_device",
            match ctx.device() {
                Some(dev) => format!("GPU ({}, {})", dev.name(), dev.backend()),
                None => ctx.device_report(),
            },
        )?;
        out.set_item("scf_setup", scf_setup)?;
    }
    out.set_item("kinetic_hartree", output.kinetic)?;
    out.set_item("electron_nuclear_hartree", output.electron_nuclear)?;
    out.set_item("hartree_hartree", output.hartree)?;
    out.set_item("exchange_correlation_hartree", output.exchange_correlation)?;
    out.set_item("nuclear_repulsion_hartree", output.nuclear_repulsion)?;
    out.set_item("entropy_term_hartree", output.entropy_term)?;
    out.set_item("second_order_hartree", output.second_order)?;
    out.set_item("exact_exchange_hartree", output.exact_exchange)?;
    out.set_item("hubbard_energy_hartree", output.hubbard_energy)?;
    if !output.hubbard.is_empty() {
        // The occupation matrices of the correlated shells (real harmonics, row-major, one per
        // spin channel).
        let shells = pyo3::types::PyList::empty(py);
        for shell in &output.hubbard {
            let item = PyDict::new(py);
            item.set_item("atom", shell.atom)?;
            item.set_item("symbol", shell.symbol.clone())?;
            item.set_item("l", shell.l)?;
            item.set_item("u_hartree", shell.u)?;
            item.set_item("j_hartree", shell.j)?;
            item.set_item("u_eff_hartree", shell.u - shell.j)?;
            item.set_item("occupations", shell.occupations.clone())?;
            shells.append(item)?;
        }
        out.set_item("hubbard", shells)?;
    }
    out.set_item("grid_electrons", output.grid_electrons)?;
    out.set_item("atomic_charges", output.atomic_charges.clone())?;
    out.set_item("mulliken_charges", output.mulliken_charges.clone())?;
    out.set_item("mulliken_spin", output.mulliken_spin.clone())?;
    out.set_item("fermi_hartree", output.fermi)?;
    out.set_item("eigenvalues_hartree", output.eigenvalues)?;
    if let Some(bands) = bands {
        out.set_item("bands_hartree", bands)?;
    }
    if let Some(fields) = fields {
        // The spin-summed density and (two channels) the up-minus-down density, C order.
        let total: Vec<f64> = (0..points.len())
            .map(|g| fields.iter().map(|c| c[g]).sum())
            .collect();
        out.set_item("field_density", total)?;
        if fields.len() == 2 {
            let spin: Vec<f64> = (0..points.len())
                .map(|g| fields[0][g] - fields[1][g])
                .collect();
            out.set_item("field_spin_density", spin)?;
        }
    }
    if let Some(scaled) = &output.scaled_zora {
        let z = PyDict::new(py);
        z.set_item("eigenvalues_hartree", scaled.eigenvalues.clone())?;
        z.set_item("energy_correction_hartree", scaled.correction)?;
        out.set_item("scaled_zora", z)?;
    }
    out.set_item(
        "kpoints_fractional",
        output.kpoints.iter().map(|k| k.0).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "weights",
        output.kpoints.iter().map(|k| k.1).collect::<Vec<_>>(),
    )?;
    // The k-points the orbitals were solved at (the space group's irreducible ones) with the
    // weight of their stars; the levels above are those of the whole list.
    out.set_item(
        "ibz_kpoints_fractional",
        output
            .irreducible_kpoints
            .iter()
            .map(|k| k.0)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "ibz_weights",
        output
            .irreducible_kpoints
            .iter()
            .map(|k| k.1)
            .collect::<Vec<_>>(),
    )?;
    if let (Some(model), Some(solv)) = (&solvent_model, &output.solvation) {
        out.set_item(
            "solvation",
            crate::periodic::solvation_dict(
                py,
                model,
                solv,
                &mandacaru_molecular::atom_centered::periodic::solvation::crystal_box_txt(&cell),
                atomic_units,
            )?,
        )?;
    }
    if let Some(kept) = kept {
        // The converged state, for forces/stress/LDOS/STM/GW/BSE/SHG/XAS and warm-starting.
        let state = PyCrystalState {
            ctx: ctx.clone(),
            problem: problem.clone(),
            kept,
            fock: output.fock,
            project_translation,
            screening: std::sync::Mutex::new(CachedScreening::None),
            excited,
        };
        out.set_item("crystal_state", Py::new(py, state)?)?;
    }
    if let Some(mut d) = derivatives {
        // `held.derivatives(stress)` always computes nuclear forces alongside stress, so retain
        // them even when `stress=True, forces=False` to avoid ever repeating the SCF or gradient.
        if forces || stress {
            if project_translation && !d.forces.is_empty() {
                let n = d.forces.len() as f64;
                let mean: [f64; 3] =
                    std::array::from_fn(|x| d.forces.iter().map(|f| f[x]).sum::<f64>() / n);
                for f in &mut d.forces {
                    for x in 0..3 {
                        f[x] -= mean[x];
                    }
                }
            }
            out.set_item("forces_hartree_bohr", d.forces)?;
        }
        if stress {
            out.set_item("stress_hartree_bohr3", d.stress)?;
        }
    }
    if let Some(root) = excited {
        put_excited(
            &out,
            ctx,
            &problem,
            root,
            precision == "float32",
            project_translation,
            (forces || stress).then_some(stress),
        )?;
    }
    Ok(out)
}

/// The energy of `out` becomes that of one excited state `E_0 + omega` of `problem` (the
/// self-consistency is run again on every point of the mesh, with no group) and `excitation`
/// holds the root. With `derivatives` (whether the stress is wanted too) its forces, and stress,
/// are formed as well; an energy-only request pays for the root alone.
#[allow(clippy::too_many_arguments)]
fn put_excited(
    out: &Bound<'_, PyDict>,
    ctx: &mandacaru_math::Context,
    problem: &Problem,
    (tda, triplet, root): ExcitedRoot,
    narrow: bool,
    project_translation: bool,
    derivatives: Option<bool>,
) -> PyResult<()> {
    use mandacaru_molecular::atom_centered::periodic::{
        driver::excited_forces, response::gradient::Request,
    };
    let request = Request {
        tda,
        triplet,
        root,
        bands: 0,
        derivatives: derivatives.is_some(),
        stress: derivatives == Some(true),
        mesh_points: 1,
    };
    let (output, mut found) = crate::cancel::detach_cancellable(out.py(), ctx, || {
        if narrow {
            excited_forces::<f32>(ctx, problem, &request)
        } else {
            excited_forces::<f64>(ctx, problem, &request)
        }
    })?;
    out.set_item("energy_hartree", output.energy + found.omega)?;
    out.set_item("excitation", found.omega)?;
    if derivatives.is_none() {
        return Ok(());
    }
    if project_translation && !found.forces.is_empty() {
        let n = found.forces.len() as f64;
        let mean: [f64; 3] =
            std::array::from_fn(|x| found.forces.iter().map(|f| f[x]).sum::<f64>() / n);
        for f in &mut found.forces {
            for x in 0..3 {
                f[x] -= mean[x];
            }
        }
    }
    out.set_item("forces_hartree_bohr", found.forces)?;
    if derivatives == Some(true) {
        out.set_item("stress_hartree_bohr3", found.stress)?;
    }
    Ok(())
}

/// The Hartree-Fock problem of the crystal a quantum method runs on (a k mesh folds into a
/// supercell at Gamma). `pbc`: the periodic directions.
#[allow(clippy::too_many_arguments)]
fn hf_problem(
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    mesh: [usize; 3],
    (tolerance, max_iterations, charge): (f64, usize, f64),
    ghosts: &[usize],
    gamma: bool,
    pbc: [bool; 3],
    spin_orbit: bool,
) -> PyResult<Problem> {
    let mut flags = vec![false; numbers.len()];
    for &atom in ghosts {
        *flags.get_mut(atom).ok_or_else(|| {
            PyValueError::new_err(format!("ghost atom {atom} is not an atom of the cell"))
        })? = true;
    }
    Ok(Problem {
        ghosts: if ghosts.is_empty() { vec![] } else { flags },
        numbers,
        positions,
        cell,
        spec: spec_json.to_string(),
        options: Options {
            functional: "hf".to_string(),
            isolated: pbc.map(|p| !p),
            mesh,
            shifted: mesh.map(|n| !gamma && n % 2 == 0),
            tolerance,
            max_iterations,
            charge,
            // The spin-orbit term asks for the spinor (noncollinear) Hartree-Fock reference.
            spinor: spin_orbit,
            ..Options::default()
        },
    })
}

/// The implicit solvent of the `solvent_json` options.
fn solvent_model(
    solvent_json: Option<&str>,
) -> PyResult<Option<mandacaru_periodic::solvation::SolventModel>> {
    let Some(s) = solvent_json else {
        return Ok(None);
    };
    let v = serde_json::from_str(s).map_err(|e| PyValueError::new_err(e.to_string()))?;
    mandacaru_periodic::setup::parse::parse_solvent_json(&v).map_err(error)
}

/// The `+U` shells of the `hubbard_u` option.
fn hubbard_request(
    hubbard_u: Option<&str>,
) -> PyResult<Option<mandacaru_models::hubbard_request::Request>> {
    hubbard_u
        .map(mandacaru_models::hubbard_request::Request::parse)
        .transpose()
        .map_err(error)
}

/// The analytic force on the atoms of the cell (Hartree/Bohr) of a variational state of the
/// crystal's Hartree-Fock model at Gamma: the densities of `state` relaxed for the response of the
/// orbitals and differentiated on the atom-centered grid.
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, model, problem, state, *, mesh = [1, 1, 1], tolerance = 1e-8, max_iterations = 60, charge = 0.0, ghosts = Vec::new(), gamma = true, indices = None, parameters = None, product_form = false, gradient_floor = None, stress = false, pbc = [true; 3], embedding = None, spin_orbit = false, hubbard_u = None, solvent_json = None))]
#[allow(clippy::too_many_arguments)]
fn nao_crystal_quantum_gradient<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    model: &crate::molecular::PyModel,
    problem: &crate::quantum::PyQuantumProblem,
    state: Bound<'py, PyAny>,
    mesh: [usize; 3],
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    ghosts: Vec<usize>,
    gamma: bool,
    indices: Option<Vec<usize>>,
    parameters: Option<numpy::PyReadonlyArray1<'py, f64>>,
    product_form: bool,
    gradient_floor: Option<f64>,
    stress: bool,
    pbc: [bool; 3],
    embedding: Option<Bound<'py, PyAny>>,
    spin_orbit: bool,
    hubbard_u: Option<&str>,
    solvent_json: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::molecular::{prepare_variational_inputs, write_stationarity, Native};
    use crate::quantum::Problem as Quantum;
    let ctx = &context.inner;
    let embedding = embedding
        .map(|option| {
            mandacaru_molecular::embedding::EmbeddingSpec::parse(&crate::request::json_text(
                &option,
            )?)
            .map_err(error)
        })
        .transpose()?;
    let mut crystal = hf_problem(
        numbers,
        positions,
        cell,
        spec_json,
        mesh,
        (tolerance, max_iterations, charge),
        &ghosts,
        gamma,
        pbc,
        spin_orbit,
    )?;
    // The environment of an embedding is the Kohn-Sham crystal of its options.
    if embedding.is_some() {
        crystal.options.hubbard = hubbard_request(hubbard_u)?;
    }
    crystal.options.solvent = solvent_model(solvent_json)?;
    macro_rules! run {
        ($r:ty, $p:expr) => {{
            let (values, _memory, ansatz_inputs, lagrangian) =
                prepare_variational_inputs(ctx, $p, &state, &indices, &parameters, gradient_floor)?;
            let ansatz = ansatz_inputs.as_ref().map(|(idx, theta, _)| {
                mandacaru_quantum::lagrangian::Ansatz {
                    indices: idx,
                    parameters: theta.as_slice(),
                    product_form,
                }
            });
            let held = <$r as Native>::model_at(&model.source, ctx)?;
            let response = crate::cancel::detach_cancellable(py, ctx, || {
                mandacaru_quantum::response::crystal_gradient::<$r>(
                    ctx,
                    &crystal,
                    &held,
                    $p,
                    values.as_slice(),
                    &mandacaru_quantum::response::Options {
                        ansatz,
                        lagrangian,
                        internal: false,
                    },
                    stress,
                    embedding.as_ref(),
                )
            })?;
            (
                response.forces,
                response.stress,
                response.energy,
                response.stationarity,
                response.reference_stationarity,
            )
        }};
    }
    let (forces, sigma, energy, stationarity, reference) = match &problem.inner {
        Quantum::Float64(p) => run!(f64, p),
        Quantum::Float32(p) => run!(f32, p),
    };
    let out = PyDict::new(py);
    out.set_item("forces_hartree_bohr", forces)?;
    if let Some(sigma) = sigma {
        out.set_item("stress_hartree_bohr3", sigma)?;
    }
    out.set_item("energy_ha", energy)?;
    out.set_item("reference_stationarity", reference)?;
    out.set_item("scheme", "analytic")?;
    write_stationarity(&out, &stationarity)?;
    Ok(out)
}

/// The second-quantized model of the crystal's Hartree-Fock orbitals at Gamma (a k mesh is folded
/// into its supercell), for `native_model=` of a quantum method, with the Hartree-Fock energy of
/// that supercell (Hartree).
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, *, mesh = [1, 1, 1], tolerance = 1e-8, max_iterations = 60, charge = 0.0, ghosts = Vec::new(), precision = "float64", gamma = true, pbc = [true; 3], spin_orbit = false, factorization = None, solvent_json = None))]
#[allow(clippy::too_many_arguments)]
fn nao_crystal_model(
    context: PyRef<'_, PyContext>,
    py: Python<'_>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    mesh: [usize; 3],
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    ghosts: Vec<usize>,
    precision: &str,
    gamma: bool,
    pbc: [bool; 3],
    spin_orbit: bool,
    factorization: Option<(Option<String>, f64)>,
    solvent_json: Option<&str>,
) -> PyResult<(
    crate::molecular::PyModel,
    f64,
    usize,
    Option<PyBlochReference>,
    Option<crate::finite_size_state::PyFiniteSizeData>,
)> {
    use crate::finite_size_state::{FiniteSizeHeld, PyFiniteSizeData};
    let ctx = &context.inner;
    let mut problem = hf_problem(
        numbers,
        positions,
        cell,
        spec_json,
        mesh,
        (tolerance, max_iterations, charge),
        &ghosts,
        gamma,
        pbc,
        spin_orbit,
    )?;
    problem.options.solvent = solvent_model(solvent_json)?;
    let copies: usize = mesh.iter().product();
    let factorization = factorization
        .as_ref()
        .map(|(active, truncation)| (active.as_deref(), *truncation));
    match precision {
        "float64" => {
            let (model, energy, reference, finite) =
                crate::cancel::detach_cancellable(py, ctx, || {
                    quantum_model_with_finite_size::<f64>(ctx, &problem, factorization)
                })?;
            Ok((
                crate::molecular::PyModel::from_native(ctx.clone(), model),
                energy,
                copies,
                reference.map(|r| PyBlochReference {
                    held: ReferenceHeld::Float64(Arc::new(r)),
                }),
                finite.map(|finite| PyFiniteSizeData {
                    held: FiniteSizeHeld::Float64(Arc::new(finite)),
                }),
            ))
        }
        "float32" => {
            let (model, energy, reference, finite) =
                crate::cancel::detach_cancellable(py, ctx, || {
                    quantum_model_with_finite_size::<f32>(ctx, &problem, factorization)
                })?;
            Ok((
                crate::molecular::PyModel::from_native(ctx.clone(), model),
                energy,
                copies,
                reference.map(|r| PyBlochReference {
                    held: ReferenceHeld::Float32(Arc::new(r)),
                }),
                finite.map(|finite| PyFiniteSizeData {
                    held: FiniteSizeHeld::Float32(Arc::new(finite)),
                }),
            ))
        }
        other => Err(PyValueError::new_err(format!(
            "precision must be \"float32\" or \"float64\", not {other:?}"
        ))),
    }
}

/// The active subsystem of a projection-based embedding in the Kohn-Sham crystal at Gamma (a k
/// mesh is folded into its supercell): the model of the atoms `active` (every copy of them), the
/// Kohn-Sham energy of that supercell (Hartree), the number of copies and the partition report.
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, embedding, *, mesh = [1, 1, 1], tolerance = 1e-8, max_iterations = 60, charge = 0.0, ghosts = Vec::new(), precision = "float64", gamma = true, pbc = [true; 3], spin_orbit = false, hubbard_u = None, solvent_json = None, factorization = None))]
#[allow(clippy::too_many_arguments)]
fn nao_crystal_embedded_model<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    embedding: &Bound<'py, PyAny>,
    mesh: [usize; 3],
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    ghosts: Vec<usize>,
    precision: &str,
    gamma: bool,
    pbc: [bool; 3],
    spin_orbit: bool,
    hubbard_u: Option<&str>,
    solvent_json: Option<&str>,
    factorization: Option<(Option<String>, f64)>,
) -> PyResult<(crate::molecular::PyModel, f64, usize, Bound<'py, PyDict>)> {
    use mandacaru_molecular::atom_centered::periodic::driver::{
        embedded_model_with_spec, embedded_spinor_model_factorized,
    };
    use mandacaru_molecular::embedding::{EmbeddingSpec, ReferenceKind, Region};
    let ctx = &context.inner;
    let spec = EmbeddingSpec::parse(&crate::request::json_text(embedding)?).map_err(error)?;
    let active = match &spec.options.region {
        Region::Atoms(atoms) => atoms.clone(),
        Region::BasisFunctions(_) => return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "embedding active_basis_functions on a NAO crystal is not built: name the active_atoms",
        )),
    };
    let unbuilt = [
        (
            "localization",
            !matches!(spec.options.localizer.as_str(), "pipek-mezey" | "spade"),
        ),
        (
            "reference",
            !matches!(spec.reference, ReferenceKind::Auto | ReferenceKind::Rks),
        ),
        ("wannier", spec.wannier.is_some()),
        ("buffer", spec.active.buffer.is_some()),
    ];
    if let Some((name, _)) = unbuilt.iter().find(|(_, unbuilt)| *unbuilt) {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "the embedding option {name} is not built for a NAO crystal (it embeds restricted closed-shell Kohn-Sham states with Pipek-Mezey or SPADE localization)"
        )));
    }
    let mut flags = vec![false; numbers.len()];
    for &atom in &ghosts {
        *flags.get_mut(atom).ok_or_else(|| {
            PyValueError::new_err(format!("ghost atom {atom} is not an atom of the cell"))
        })? = true;
    }
    let problem = Problem {
        ghosts: if ghosts.is_empty() { vec![] } else { flags },
        numbers,
        positions,
        cell,
        spec: spec_json.to_string(),
        options: Options {
            functional: spec.xc.clone(),
            isolated: pbc.map(|p| !p),
            mesh,
            shifted: mesh.map(|n| !gamma && n % 2 == 0),
            tolerance,
            max_iterations,
            charge,
            hubbard: hubbard_request(hubbard_u)?,
            solvent: solvent_model(solvent_json)?,
            spinor: spin_orbit,
            ..Options::default()
        },
    };
    let copies: usize = mesh.iter().product();
    let ((model, energy), report) = match precision {
        "float64" => {
            let ((model, energy), report) =
                crate::cancel::detach_cancellable(py, ctx, || match &factorization {
                    Some((space, truncation)) if spin_orbit => {
                        embedded_spinor_model_factorized::<f64>(
                            ctx,
                            &problem,
                            &active,
                            &spec,
                            (space.as_deref(), *truncation),
                        )
                    }
                    _ => embedded_model_with_spec::<f64>(ctx, &problem, &active, &spec),
                })?;
            (
                (
                    crate::molecular::PyModel::from_native(ctx.clone(), model),
                    energy,
                ),
                report,
            )
        }
        "float32" => {
            let ((model, energy), report) =
                crate::cancel::detach_cancellable(py, ctx, || match &factorization {
                    Some((space, truncation)) if spin_orbit => {
                        embedded_spinor_model_factorized::<f32>(
                            ctx,
                            &problem,
                            &active,
                            &spec,
                            (space.as_deref(), *truncation),
                        )
                    }
                    _ => embedded_model_with_spec::<f32>(ctx, &problem, &active, &spec),
                })?;
            (
                (
                    crate::molecular::PyModel::from_native(ctx.clone(), model),
                    energy,
                ),
                report,
            )
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "precision must be \"float32\" or \"float64\", not {other:?}"
            )))
        }
    };
    let out_any = crate::request::json_value(py, &report.diagnostics.to_string())?;
    let out = out_any.cast::<PyDict>()?.clone();
    Ok((model, energy, copies, out))
}

/// The linear-response `U` (Cococcioni) of the shells of the `hubbard_u` request of an
/// all-electron crystal: per element `symbol`, `l`, `shells`, the bare and screened responses
/// (`chi0`, `chi`, 1/Hartree per shell), `u_hartree` and `analytic`. `alpha_hartree` is the uniform
/// shift of the element's shells (used by the difference of two shifted runs only). The state is
/// the one `nao_crystal` solves with the same options (smearing, spin, spin-orbit); a
/// restricted or collinear semilocal state takes the coupled-perturbed response (`analytic`
/// true), a hybrid or a spinor state the central difference. A smeared state carries the
/// Fermi-surface term (a metal).
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, spec_json, hubbard_u, alpha_hartree, *, functional = "lda", mesh = [1, 1, 1], smearing_ha = None, smearing = "fermi-dirac", exxdiv_treatment = "auto", tolerance = 1e-8, max_iterations = 60, charge = 0.0, moments = None, unrestricted = false, free_moment = false, spin_orbit = false, moment_vectors = None, precision = "float64", gamma = true, symmetry = false, energy_scale = 1.0, unit = "Ha", self_consistent = false, pbc = [true; 3]))]
#[allow(clippy::too_many_arguments)]
fn nao_crystal_hubbard_response<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    spec_json: &str,
    hubbard_u: &str,
    alpha_hartree: f64,
    functional: &str,
    mesh: [usize; 3],
    smearing_ha: Option<f64>,
    smearing: &str,
    exxdiv_treatment: &str,
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    moments: Option<Vec<f64>>,
    unrestricted: bool,
    free_moment: bool,
    spin_orbit: bool,
    moment_vectors: Option<Vec<[f64; 3]>>,
    precision: &str,
    gamma: bool,
    symmetry: bool,
    energy_scale: f64,
    unit: &str,
    self_consistent: bool,
    pbc: [bool; 3],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if self_consistent {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "self_consistent hubbard_response is only implemented for PAW-LCAO crystals",
        ));
    }
    if smearing != "fermi-dirac" {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "the linear response of U of a NAO crystal is built for Fermi-Dirac smearing (its Fermi-surface term is the Fermi-Dirac slope)",
        ));
    }
    let ctx = &context.inner;
    let (mut problem, ..) = problem_of(
        numbers,
        positions,
        cell,
        spec_json,
        functional,
        mesh,
        smearing_ha,
        smearing,
        exxdiv_treatment,
        tolerance,
        max_iterations,
        charge,
        moments,
        Vec::new(),
        unrestricted,
        gamma,
        symmetry,
        free_moment,
        spin_orbit,
        moment_vectors,
        Some(hubbard_u.to_string()),
        false,
    )?;
    problem.options.isolated = pbc.map(|p| !p);
    if exxdiv_treatment == "auto" && problem.options.isolated.iter().any(|&i| i) {
        problem.options.gygi_baldereschi = false;
    }
    if precision == "float32" {
        // the unperturbed state must converge: 1e-8 is below what float32 reaches, so the floor is set per type
        problem.options.tolerance = problem.options.tolerance.max(1e-5);
    }
    let rows = match precision {
        "float64" => py
            .detach(crate::cancel::pooled(ctx, || {
                hubbard_response::<f64>(ctx, &problem, alpha_hartree)
            }))
            .map_err(error)?,
        "float32" => py
            .detach(crate::cancel::pooled(ctx, || {
                hubbard_response::<f32>(ctx, &problem, alpha_hartree)
            }))
            .map_err(error)?,
        other => {
            return Err(PyValueError::new_err(format!(
                "precision must be \"float32\" or \"float64\", not {other:?}"
            )))
        }
    };
    rows.into_iter()
        .map(|row| {
            let out = PyDict::new(py);
            out.set_item("symbol", row.symbol)?;
            out.set_item("l", row.l)?;
            out.set_item("shells", row.shells)?;
            out.set_item("chi0", row.bare)?;
            out.set_item("chi", row.screened)?;
            out.set_item("u_hartree", row.u)?;
            out.set_item("analytic", row.analytic)?;
            out.set_item("u", row.u * energy_scale)?;
            out.set_item("unit", unit)?;
            Ok(out)
        })
        .collect()
}

/// The options of the calculator a `NAO` crystal does not build: given (not their default)
/// they raise `NotImplementedError`, each named, never ignored. `options` is the constructor's
/// option dict, `smearing` the resolved smearing kind.
#[pyfunction]
#[pyo3(signature = (options, method, smearing, pbc, moments, noncollinear))]
fn nao_crystal_refusals(
    options: &Bound<'_, PyDict>,
    method: &str,
    smearing: &str,
    pbc: [bool; 3],
    moments: Vec<f64>,
    noncollinear: bool,
) -> PyResult<()> {
    const REFUSED: [&str; 20] = [
        "load_crystal",
        "save_crystal",
        "checkpoint",
        "checkpoint_every",
        "resume",
        "save_hamiltonian",
        "load_hamiltonian",
        "hamiltonian",
        "electric_field",
        "dipole_correction",
        "sawtooth_center",
        "n_electrons",
        "eigensolver",
        "kinetic",
        "scf_options",
        "mbd_kpts",
        "mbd_params",
        "mbd_expansion",
        "mbd_volume_ratios",
        "mbd_r_sr_cut",
    ];
    let mut refused: Vec<String> = vec![];
    // The Tkatchenko-Scheffler correction depends on the geometry and the functional only; the
    // many-body one needs the Hirshfeld volumes of the state, which the atom-centered grid does
    // not give.
    if let Some(vdw) = options.get_item("vdw")? {
        if !vdw.is_none() && !vdw.eq(false)? && !vdw.eq("ts")? {
            refused.push(format!(
                "vdw={vdw} (a NAO crystal takes vdw='ts', which needs the geometry and the functional only)"
            ));
        }
    }
    for key in REFUSED {
        if let Some(value) = options.get_item(key)? {
            let same = match key {
                "eigensolver" => {
                    value.is_instance_of::<pyo3::types::PyString>()
                        && (value.eq("auto")?
                            || value.eq("davidson")?
                            || value.eq("direct")?
                            || value.eq("rmm-diis")?
                            || value.eq("mixed")?
                            || value.eq("pexsi")?)
                }
                "kinetic" => {
                    value.is_instance_of::<pyo3::types::PyString>() && value.eq("spectral")?
                }
                _ => {
                    value.is_none()
                        || (value.is_instance_of::<pyo3::types::PyBool>() && value.eq(false)?)
                }
            };
            if !same {
                refused.push(key.to_string());
            }
        }
    }
    if let Some(scf) = options.get_item("periodic_scf_options")? {
        if let Ok(scf) = scf.cast::<PyDict>() {
            for key in scf.keys() {
                let key: String = key.extract()?;
                if ![
                    "tolerance",
                    "max_iterations",
                    "smearing",
                    "width_ha",
                    "free_moment",
                    "multigrid_scf",
                    "mixing",
                    "spin_mixing",
                    "history",
                    "algorithm",
                    "kerker_q0",
                    "level_shift",
                    "initial_guess",
                    "eigensolver",
                    "preconditioner",
                    "resta_eps0",
                ]
                .contains(&key.as_str())
                {
                    refused.push(format!("periodic_scf_options[{key:?}]"));
                }
            }
        }
    }
    // A chain or a layer (periodic along some axes only) truncates the Coulomb interaction across
    // its vacuum; what is built with the three-dimensional kernel alone is refused by name.
    if pbc.contains(&false) {
        for key in ["solvent", "exxdiv_treatment"] {
            let set = options.get_item(key)?.is_some_and(|v| {
                !v.is_none() && !v.eq("none").unwrap_or(false) && !v.eq(false).unwrap_or(false)
            });
            if set {
                refused.push(format!(
                    "{key} on a chain or a layer (three periodic directions only)"
                ));
            }
        }
    }
    // `+U` corrects Kohn-Sham shells: those of `method="dft"`, or of an embedding's environment.
    let environment = !["dft", "rhf", "uhf", "ghf"].contains(&method)
        && options.get_item("embedding")?.is_some_and(|e| !e.is_none());
    if method != "dft"
        && !environment
        && options.get_item("hubbard_u")?.is_some_and(|u| !u.is_none())
    {
        refused.push("hubbard_u on a quantum or Hartree-Fock method without an embedding (a correction of the Kohn-Sham shells: method='dft', or an embedding's environment)".to_string());
    }
    if !["dft", "rhf", "uhf"].contains(&method)
        && options.get_item("embedding")?.is_none_or(|e| e.is_none())
        && method == "ghf"
        && options.get_item("solvent")?.is_some_and(|s| !s.is_none())
    {
        refused.push("solvent on a generalized Hartree-Fock method of a crystal".to_string());
    }
    if !["dft", "rhf", "uhf", "ghf"].contains(&method) && moments.iter().any(|m| *m != 0.) {
        refused.push("initial magnetic moments on a quantum method (its model is the closed-shell Hartree-Fock one)".to_string());
    }
    if !["dft", "rhf", "uhf", "ghf"].contains(&method) {
        if let Some(tb) = options.get_item("two_body")? {
            // The integrals of a crystal's model are the exact pair integrals or a density fit
            // (`"ri-v"`, `"ri-lvl"`), held dense or double factorized.
            let text = |v: &Bound<'_, PyAny>| v.extract::<String>().ok();
            let is_dense = tb.is_none() || text(&tb).as_deref() == Some("dense");
            let taken = match tb.cast::<PyDict>() {
                Ok(spec) => match spec.get_item("method")?.as_ref().and_then(text) {
                    Some(m) => m == "ri-v" || m == "ri-lvl",
                    None => spec.get_item("representation")?.is_some(),
                },
                Err(_) => matches!(text(&tb).as_deref(), Some("ri-v" | "ri-lvl")),
            };
            if !is_dense && !taken {
                refused.push(format!(
                    "two_body={tb} on a periodic NAO quantum method (its model takes exact pair integrals or a density fit, \"ri-v\" or \"ri-lvl\", held dense or double factorized)"
                ));
            }
        }
    }
    if smearing == "tetrahedron" {
        refused.push(
            "smearing=\"tetrahedron\" (no tetrahedron weights on the atom-centered grid)"
                .to_string(),
        );
    }
    if method == "dft"
        && options
            .get_item("active_space")?
            .is_some_and(|a| !a.is_none())
    {
        refused.push("active_space (a quantum method's option)".to_string());
    }
    if refused.is_empty() {
        // `noncollinear`: start moment vectors (a quantum method's model is the closed-shell
        // Hartree-Fock one; a spin-orbit basis gives its spinor form).
        if noncollinear && !["dft", "ghf"].contains(&method) {
            return Err(pyo3::exceptions::PyNotImplementedError::new_err(
                "a quantum method on a NAO crystal starts from the time-reversal symmetric Hartree-Fock reference: initial moment vectors are a method='dft' start",
            ));
        }
        return Ok(());
    }
    Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
        "a NAO crystal does not build: {}; remove the option(s)",
        refused.join(", ")
    )))
}

/// The `NAO` recipe `spec_json` with `reference_functional` filled in from the functional `xc`
/// (`mandacaru_basis::nao::with_reference_functional`), as JSON text.
#[pyfunction]
fn nao_reference_functional(spec_json: &str, xc: &str) -> PyResult<String> {
    let spec: serde_json::Value =
        serde_json::from_str(spec_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(mandacaru_basis::nao::with_reference_functional(&spec, xc).to_string())
}

/// The crystal request without its boundary flags `pbc`, for the bindings that take three
/// periodic directions only; a chain or a layer raises naming `what`.
#[pyfunction]
fn nao_three_periodic<'py>(
    request: &Bound<'py, PyDict>,
    what: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let pbc: [bool; 3] = request
        .get_item("pbc")?
        .ok_or_else(|| PyValueError::new_err("a crystal request names its pbc"))?
        .extract()?;
    if pbc.contains(&false) {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "{what} of a NAO crystal is built for three periodic directions, not for a chain or a layer"
        )));
    }
    let out = request.copy()?;
    out.del_item("pbc")?;
    Ok(out)
}

/// What must agree for the state of one crystal run to start the next one: the entries of the
/// request that fix the orbital space and the Hamiltonian (a missing entry is `None`).
#[pyfunction]
fn nao_warm_start_key<'py>(
    py: Python<'py>,
    request: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyTuple>> {
    let values = [
        "numbers",
        "mesh",
        "functional",
        "spec_json",
        "unrestricted",
        "gamma",
        "symmetry",
        "precision",
        "spin_orbit",
        "ghf",
        "solvent_json",
    ]
    .iter()
    .map(|key| request.get_item(key))
    .collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(py, values)
}

/// The keyword arguments of [`nao_crystal_quantum_gradient`] out of the request of the
/// crystal: the structure and the basis, and, for an embedded model, the embedding options and the
/// convergence settings the environment was solved with.
#[pyfunction]
#[pyo3(signature = (request, embedding = None))]
fn nao_gradient_request<'py>(
    py: Python<'py>,
    request: &Bound<'py, PyDict>,
    embedding: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let embedding = embedding.filter(|e| !e.is_none());
    let mut keys = vec![
        "numbers",
        "positions",
        "cell",
        "spec_json",
        "mesh",
        "charge",
        "ghosts",
        "gamma",
        "pbc",
        "solvent_json",
    ];
    if embedding.is_some() {
        keys.extend(["tolerance", "max_iterations", "hubbard_u"]);
    }
    let out = PyDict::new(py);
    for key in keys {
        if let Some(value) = request.get_item(key)? {
            out.set_item(key, value)?;
        }
    }
    if let Some(embedding) = embedding {
        out.set_item("embedding", embedding)?;
    }
    Ok(out)
}

/// Refuse calculator options that periodic `PAW-NAO` does not build yet, by name.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn paw_nao_crystal_refusals(
    precision: &str,
    method: &str,
    smearing: &str,
    spin_orbit: bool,
    has_moment_vectors: bool,
    has_solvent: bool,
    has_electric_field: bool,
    has_hubbard: bool,
    has_excited_state: bool,
    has_embedding: bool,
    has_state_io: bool,
) -> PyResult<()> {
    let prec = mandacaru_math::storage::Precision::parse(precision)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    mandacaru_molecular::atom_centered::periodic::paw::check_precision(prec)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if method != "dft" {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "periodic PAW-NAO currently supports method='dft' only, not {method:?}"
        )));
    }
    if !matches!(smearing, "fermi-dirac" | "gaussian" | "methfessel-paxton") {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "periodic PAW-NAO fills with smearing 'fermi-dirac', 'gaussian' or 'methfessel-paxton', not {smearing:?}"
        )));
    }
    if spin_orbit || has_moment_vectors {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "noncollinear/spin-orbit periodic PAW-NAO is not implemented yet",
        ));
    }
    if has_solvent {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "implicit solvation for periodic PAW-NAO is not implemented yet",
        ));
    }
    if has_electric_field {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "external electric field for periodic PAW-NAO is not implemented yet",
        ));
    }
    if has_hubbard {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "DFT+U for periodic PAW-NAO is not implemented yet",
        ));
    }
    if has_excited_state {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "excited-state forces for periodic PAW-NAO are not implemented yet",
        ));
    }
    if has_embedding {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "projection-based embedding for periodic PAW-NAO is not implemented yet",
        ));
    }
    if has_state_io {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            "save_state/load_state for periodic PAW-NAO is not implemented yet",
        ));
    }
    Ok(())
}

/// The SCF of a periodic `PAW-NAO` crystal on the atom-centered grid (float64 only).
#[pyfunction]
#[pyo3(signature = (context, numbers, positions, cell, dataset_paths, atoms_species, recipes_json, integration_level, *, functional = "lda", mesh = [1, 1, 1], smearing_ha = None, smearing = "fermi-dirac", tolerance = 1e-8, max_iterations = 60, charge = 0.0, moments = None, forces = false, stress = false, prepare_derivatives = false, precision = "float64", unrestricted = false, gamma = true, project_translation = false, free_moment = false, atomic_units = true, pbc = [true; 3], mixing = None, spin_mixing = None, history = None, algorithm = None, kerker_q0 = None, eigensolver = None, level_shift = None, initial_guess = None, preconditioner = None, resta_eps0 = None))]
#[allow(clippy::too_many_arguments)]
fn paw_nao_crystal<'py>(
    context: PyRef<'_, PyContext>,
    py: Python<'py>,
    numbers: Vec<u8>,
    positions: Vec<[f64; 3]>,
    cell: [[f64; 3]; 3],
    dataset_paths: Vec<String>,
    atoms_species: Vec<usize>,
    recipes_json: Vec<String>,
    integration_level: u8,
    functional: &str,
    mesh: [usize; 3],
    smearing_ha: Option<f64>,
    smearing: &str,
    tolerance: f64,
    max_iterations: usize,
    charge: f64,
    moments: Option<Vec<f64>>,
    forces: bool,
    stress: bool,
    prepare_derivatives: bool,
    precision: &str,
    unrestricted: bool,
    gamma: bool,
    project_translation: bool,
    free_moment: bool,
    atomic_units: bool,
    pbc: [bool; 3],
    mixing: Option<f64>,
    spin_mixing: Option<f64>,
    history: Option<usize>,
    algorithm: Option<String>,
    kerker_q0: Option<f64>,
    eigensolver: Option<String>,
    level_shift: Option<f64>,
    initial_guess: Option<String>,
    preconditioner: Option<String>,
    resta_eps0: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    use mandacaru_molecular::atom_centered::periodic::paw::{
        check_precision, PawCrystal, PawCrystalProblem,
    };
    use mandacaru_paw::{basis_recipe::Recipe, record::PawDataset};
    let _ = prepare_derivatives;
    let prec = mandacaru_math::storage::Precision::parse(precision)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    check_precision(prec).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ctx = &context.inner;
    let datasets: Vec<Arc<PawDataset>> = dataset_paths
        .iter()
        .map(|p| PawDataset::read(ctx, std::path::Path::new(p)).map(Arc::new))
        .collect::<mandacaru_math::Result<_>>()
        .map_err(error)?;
    let recipes: Vec<Recipe> = recipes_json
        .iter()
        .map(|text| {
            let v: serde_json::Value =
                serde_json::from_str(text).map_err(|e| PyValueError::new_err(e.to_string()))?;
            Recipe::from_json(&v, None).map_err(error)
        })
        .collect::<PyResult<_>>()?;
    let (spins, moment) = match &moments {
        _ if free_moment => (2, 0.),
        Some(m) if m.iter().any(|v| *v != 0.) => (2, m.iter().sum()),
        _ => (if unrestricted || free_moment { 2 } else { 1 }, 0.),
    };
    let smearing_width = match smearing_ha {
        Some(width) if width < 0. => {
            return Err(PyValueError::new_err(format!(
                "the smearing width must not be negative, got {width}"
            )))
        }
        Some(width) => width,
        None => 0.003_674_932_217_565_499,
    };
    let scheme = mandacaru_math::smearing::Smearing::parse(smearing)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let options = Options {
        functional: functional.to_string(),
        mesh,
        shifted: mesh.map(|n| !gamma && n % 2 == 0),
        isolated: pbc.map(|p| !p),
        smearing: smearing_width,
        scheme,
        tolerance,
        max_iterations,
        charge,
        moment: match &moments {
            _ if free_moment => None,
            Some(m) if m.iter().any(|v| *v != 0.) => Some(m.iter().sum()),
            _ => unrestricted.then_some(0.),
        },
        starts: moments.unwrap_or_default(),
        free_moment,
        mixing,
        spin_mixing,
        history,
        algorithm,
        kerker_q0,
        eigensolver,
        level_shift,
        initial_guess,
        preconditioner,
        resta_eps0,
        ..Options::default()
    };
    let problem = PawCrystalProblem {
        numbers: numbers.clone(),
        positions: positions.clone(),
        cell,
        datasets,
        atoms_species,
        recipes,
        integration_level,
        options: options.clone(),
    };
    let need_derivs = forces || stress;
    let (output, crystal, state, derivs) = crate::cancel::detach_cancellable(py, ctx, || {
        let crystal = PawCrystal::build(ctx, &problem)?;
        let (output, state) = crystal.solve(&options)?;
        let derivs = if need_derivs {
            Some(crystal.derivatives(&state, stress)?)
        } else {
            None
        };
        Ok((output, crystal, state, derivs))
    })?;

    let out = PyDict::new(py);
    out.set_item("energy_hartree", output.energy)?;
    out.set_item(
        "magnetic_moment",
        if free_moment {
            output.magnetic_moment
        } else {
            moment
        },
    )?;
    out.set_item("spins", spins)?;
    out.set_item("converged", output.converged)?;
    out.set_item("n_iterations", output.iterations)?;
    out.set_item("n_points", output.grid_points)?;
    out.set_item("m_orbitals", output.orbitals)?;
    out.set_item("symmetry_operations", output.symmetry_operations)?;
    out.set_item("bloch_memory_mib", output.bloch_memory_mib)?;
    let unit = if atomic_units { "Ha" } else { "eV" };
    let scf_rows = pyo3::types::PyList::empty(py);
    for row in &output.scf_iterations {
        let item = PyDict::new(py);
        item.set_item("iter", row.iteration)?;
        item.set_item(
            "energy",
            mandacaru_engine::run_log::from_hartree(row.energy, unit).map_err(error)?,
        )?;
        item.set_item(
            "dE",
            row.delta
                .map(|d| mandacaru_engine::run_log::from_hartree(d, unit))
                .transpose()
                .map_err(error)?,
        )?;
        item.set_item("residual", row.residual)?;
        if let Some(m) = row.moment {
            item.set_item("moment", m)?;
        }
        scf_rows.append(item)?;
    }
    out.set_item("scf_iterations", scf_rows)?;
    // Resolved [BASIS] and [SCF SETUP] metadata from Rust's canonical policy.
    {
        let bmeta = PyDict::new(py);
        bmeta.set_item("name", "PAW-NAO")?;
        bmeta.set_item("integration_level", usize::from(integration_level))?;
        bmeta.set_item("m_orbitals", output.orbitals)?;
        bmeta.set_item("n_points", output.grid_points)?;
        bmeta.set_item("precision", precision)?;
        bmeta.set_item(
            "integration_grid",
            "atom-centered (grid_spacing ignored for integration)",
        )?;
        out.set_item("basis_meta", bmeta)?;

        let pol_in = mandacaru_models::scf_policy::CrystalScfPolicyInput {
            algorithm: options.algorithm.as_deref(),
            eigensolver: options.eigensolver.as_deref(),
            initial_guess: options.initial_guess.as_deref(),
            preconditioner: options.preconditioner.as_deref(),
            kerker_q0: options.kerker_q0,
            resta_eps0: options.resta_eps0,
            mixing: options.mixing,
            spin_mixing: options.spin_mixing,
            history: options.history,
            level_shift: options.level_shift,
        };
        let scf_setup = PyDict::new(py);
        scf_setup.set_item("functional", &options.functional)?;
        if let Ok(p) = mandacaru_models::scf_policy::ResolvedCrystalScfPolicy::resolve(
            &pol_in,
            true,
            false,
            false,
            false,
            spins == 2,
        ) {
            scf_setup.set_item("scf_eigensolver", p.eigensolver.as_str())?;
            scf_setup.set_item("scf_mixer", p.algorithm.log_label())?;
            scf_setup.set_item("scf_initial_guess", "superposed-density")?;
            scf_setup.set_item("scf_preconditioner", p.preconditioner.describe())?;
            if let Some(b) = p.reported_mixing {
                scf_setup.set_item("scf_mixing", format!("{b:.3}"))?;
            }
            if let Some(sb) = p.reported_spin_mixing {
                scf_setup.set_item("scf_spin_mixing", format!("{sb:.3}"))?;
            }
            if let Some(sh) = p.level_shift {
                scf_setup.set_item("scf_level_shift_Ha", format!("{sh:.3}"))?;
            }
        }
        scf_setup.set_item("mesh", format!("({}, {}, {})", mesh[0], mesh[1], mesh[2]))?;
        scf_setup.set_item("nk_full", output.kpoints.len())?;
        scf_setup.set_item("nk_ibz", output.irreducible_kpoints.len())?;
        scf_setup.set_item("symmetry_operations", output.symmetry_operations)?;
        scf_setup.set_item("n_points", output.grid_points)?;
        scf_setup.set_item("m_orbitals", output.orbitals)?;
        scf_setup.set_item(
            "compute_device",
            match ctx.device() {
                Some(dev) => format!("GPU ({}, {})", dev.name(), dev.backend()),
                None => ctx.device_report(),
            },
        )?;
        out.set_item("scf_setup", scf_setup)?;
    }
    out.set_item("kinetic_hartree", output.kinetic)?;
    out.set_item("electron_nuclear_hartree", output.electron_nuclear)?;
    out.set_item("hartree_hartree", output.hartree)?;
    out.set_item("exchange_correlation_hartree", output.exchange_correlation)?;
    out.set_item("nuclear_repulsion_hartree", output.nuclear_repulsion)?;
    out.set_item("entropy_term_hartree", output.entropy_term)?;
    out.set_item("second_order_hartree", 0.0_f64)?;
    out.set_item("exact_exchange_hartree", 0.0_f64)?;
    out.set_item("hubbard_energy_hartree", 0.0_f64)?;
    out.set_item("grid_electrons", output.grid_electrons)?;
    out.set_item("atomic_charges", output.atomic_charges)?;
    out.set_item("mulliken_charges", output.mulliken_charges)?;
    out.set_item("mulliken_spin", output.mulliken_spin)?;
    out.set_item("fermi_hartree", output.fermi)?;
    out.set_item("eigenvalues_hartree", output.eigenvalues)?;
    out.set_item(
        "kpoints_fractional",
        output.kpoints.iter().map(|k| k.0).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "weights",
        output.kpoints.iter().map(|k| k.1).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "ibz_kpoints_fractional",
        output
            .irreducible_kpoints
            .iter()
            .map(|k| k.0)
            .collect::<Vec<_>>(),
    )?;
    out.set_item(
        "ibz_weights",
        output
            .irreducible_kpoints
            .iter()
            .map(|k| k.1)
            .collect::<Vec<_>>(),
    )?;
    let dummy_problem = Problem {
        ghosts: vec![],
        numbers,
        positions,
        cell,
        spec: String::new(),
        options,
    };
    let held_state = PyCrystalState {
        ctx: ctx.clone(),
        problem: dummy_problem,
        kept: Kept::Paw(Arc::new((crystal, state))),
        fock: mandacaru_molecular::atom_centered::periodic::solid::StateBlocks::Empty,
        project_translation,
        screening: std::sync::Mutex::new(CachedScreening::None),
        excited: None,
    };
    out.set_item("crystal_state", Py::new(py, held_state)?)?;
    if let Some((mut f, s)) = derivs {
        if project_translation && !f.is_empty() {
            let n = f.len() as f64;
            let mean: [f64; 3] = std::array::from_fn(|x| f.iter().map(|v| v[x]).sum::<f64>() / n);
            for v in &mut f {
                for x in 0..3 {
                    v[x] -= mean[x];
                }
            }
        }
        out.set_item("forces_hartree_bohr", f)?;
        if let Some(sigma) = s {
            out.set_item("stress_hartree_bohr3", sigma)?;
        }
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCrystalGuess>()?;
    m.add_class::<PyCrystalState>()?;
    m.add_function(wrap_pyfunction!(nao_reference_functional, m)?)?;
    m.add_function(wrap_pyfunction!(nao_crystal_refusals, m)?)?;
    m.add_function(wrap_pyfunction!(paw_nao_crystal_refusals, m)?)?;
    m.add_function(wrap_pyfunction!(nao_three_periodic, m)?)?;
    m.add_function(wrap_pyfunction!(nao_warm_start_key, m)?)?;
    m.add_function(wrap_pyfunction!(nao_gradient_request, m)?)?;
    m.add_function(wrap_pyfunction!(nao_crystal, m)?)?;
    m.add_function(wrap_pyfunction!(paw_nao_crystal, m)?)?;
    m.add_function(wrap_pyfunction!(nao_crystal_hubbard_response, m)?)?;
    m.add_function(wrap_pyfunction!(nao_crystal_model, m)?)?;
    m.add_function(wrap_pyfunction!(nao_crystal_embedded_model, m)?)?;
    m.add_function(wrap_pyfunction!(nao_crystal_quantum_gradient, m)?)?;
    Ok(())
}
