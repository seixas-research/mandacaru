//! Berry-phase bindings of a converged crystal: owned arrays out, Python detached for the work.
//! No numerics here; `mandacaru_periodic::berry` computes every value (atomic units).
use super::{array, error, periodic::PyPeriodicResult, periodic_held::with_solved};
use mandacaru_math::{units::from_user, units::Quantity};
use mandacaru_periodic::{
    berry::curvature, berry::flow, berry::hall, berry::parity, berry::perturbation,
    berry::polarization, berry::strings, berry::Bands, bloch_mesh::Sampler,
};
use pyo3::{prelude::*, types::PyDict};

fn bands(range: Option<(usize, usize)>) -> Bands {
    range.map_or(Bands::Occupied, |(lo, hi)| Bands::Range(lo, hi))
}

pub(crate) fn berry_phase<'py>(
    result: &PyPeriodicResult,
    py: Python<'py>,
    direction: usize,
    size: [usize; 3],
    range: Option<(usize, usize)>,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = result.resolve_setup(py)?;
    let set = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            with_solved!(&result.inner, (R, crystal, state) => {
 let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(&**crystal, &**state, &setup)?;
 {
                strings::berry_phase(&sampler, direction, size, bands(range))
            }
 })
        }))
        .map_err(error)?;
    let [t0, t1] = mandacaru_periodic::berry::transverse_axes(direction).map_err(error)?;
    let (n0, n1) = (size[t0], size[t1]);
    let channels = set.phases.len();
    let out = PyDict::new(py);
    out.set_item("direction", direction)?;
    out.set_item("size", size.to_vec())?;
    out.set_item("transverse_axes", vec![t0, t1])?;
    out.set_item("bands", set.ranges.clone())?;
    out.set_item(
        "starts",
        array(
            py,
            &[n0, n1, 3],
            set.starts.iter().flatten().copied().collect(),
        )?,
    )?;
    out.set_item(
        "phases",
        array(
            py,
            &[channels, n0, n1],
            set.phases.iter().flatten().copied().collect(),
        )?,
    )?;
    out.set_item("mean", set.mean.clone())?;
    out.set_item("spread", set.spread.clone())?;
    let mut centers = Vec::with_capacity(channels);
    let mut connection = Vec::with_capacity(channels);
    for s in 0..channels {
        let width = set.centers[s].first().map_or(0, |c| c.len());
        centers.push(array(
            py,
            &[n0, n1, width],
            set.centers[s].iter().flatten().copied().collect(),
        )?);
        connection.push(array(
            py,
            &[n0, n1, width],
            set.connection[s].iter().flatten().copied().collect(),
        )?);
    }
    out.set_item("centers", centers)?;
    out.set_item("connection", connection)?;
    out.set_item("minimum_singular_value", set.minimum)?;
    Ok(out)
}

pub(crate) fn berry_curvature<'py>(
    result: &PyPeriodicResult,
    py: Python<'py>,
    normal: usize,
    size: [usize; 3],
    offset: f64,
    range: Option<(usize, usize)>,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = result.resolve_setup(py)?;
    let [a, b] = mandacaru_periodic::berry::plane_axes(normal).map_err(error)?;
    let plane = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            with_solved!(&result.inner, (R, crystal, state) => {
 let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(&**crystal, &**state, &setup)?;
 {
                curvature::berry_curvature(
                    &sampler,
                    normal,
                    [size[a], size[b]],
                    offset,
                    bands(range),
                )
            }
 })
        }))
        .map_err(error)?;
    let [na, nb] = plane.size;
    let channels = plane.flux.len();
    let out = PyDict::new(py);
    out.set_item("normal", plane.normal)?;
    out.set_item("axes", plane.axes.to_vec())?;
    out.set_item("size", plane.size.to_vec())?;
    out.set_item("offset", plane.offset)?;
    out.set_item("orientation", plane.orientation.to_vec())?;
    out.set_item(
        "flux",
        array(
            py,
            &[channels, na, nb],
            plane.flux.iter().flatten().copied().collect(),
        )?,
    )?;
    out.set_item(
        "curvature",
        array(
            py,
            &[channels, na, nb],
            plane.curvature.iter().flatten().copied().collect(),
        )?,
    )?;
    out.set_item(
        "centers",
        array(
            py,
            &[na, nb, 3],
            plane.centers.iter().flatten().copied().collect(),
        )?,
    )?;
    out.set_item("bands", plane.ranges.clone())?;
    out.set_item("chern", plane.chern.clone())?;
    out.set_item("chern_total", plane.total_chern())?;
    out.set_item("max_flux", plane.max_flux)?;
    out.set_item("minimum_singular_value", plane.minimum)?;
    Ok(out)
}

pub(crate) fn polarization<'py>(
    result: &PyPeriodicResult,
    py: Python<'py>,
    size: [usize; 3],
) -> PyResult<Bound<'py, PyDict>> {
    let setup = result.resolve_setup(py)?;
    let p = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            with_solved!(&result.inner, (R, crystal, state) => {
 let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(&**crystal, &**state, &setup)?;
 {
                polarization::polarization(&sampler, size)
            }
 })
        }))
        .map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("size", p.size.to_vec())?;
    out.set_item("degeneracy", p.degeneracy)?;
    out.set_item("quantum", p.quantum)?;
    out.set_item(
        "phases",
        array(
            py,
            &[p.phases.len(), 3],
            p.phases.iter().flatten().copied().collect(),
        )?,
    )?;
    out.set_item("spread", p.spread.to_vec())?;
    for (name, values) in [
        ("electronic", p.electronic),
        ("ionic", p.ionic),
        ("raw", p.raw),
        ("fractional", p.fractional),
        ("vector", p.vector),
        ("electronic_vector", p.cartesian(p.electronic)),
        ("ionic_vector", p.cartesian(p.ionic)),
    ] {
        out.set_item(name, array(py, &[3], values.to_vec())?)?;
    }
    out.set_item(
        "quanta",
        array(py, &[3, 3], p.quanta.iter().flatten().copied().collect())?,
    )?;
    out.set_item("volume", p.volume)?;
    out.set_item("warnings", p.warnings.clone())?;
    out.set_item("minimum_singular_value", p.minimum)?;
    Ok(out)
}

pub(crate) fn anomalous_hall<'py>(
    result: &PyPeriodicResult,
    py: Python<'py>,
    size: [usize; 3],
) -> PyResult<Bound<'py, PyDict>> {
    let setup = result.resolve_setup(py)?;
    let h = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            with_solved!(&result.inner, (R, crystal, state) => {
 let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(&**crystal, &**state, &setup)?;
 {
                hall::anomalous_hall(&sampler, size)
            }
 })
        }))
        .map_err(error)?;
    hall_dict(py, &h, "direct")
}

pub(crate) fn hall_dict<'py>(
    py: Python<'py>,
    h: &mandacaru_periodic::berry::hall::Hall,
    method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("method", method)?;
    out.set_item("size", h.size.to_vec())?;
    out.set_item("chern", h.chern.to_vec())?;
    out.set_item("total", h.total.to_vec())?;
    out.set_item("vector", array(py, &[3], h.vector.to_vec())?)?;
    out.set_item(
        "sigma",
        array(py, &[3, 3], h.sigma.iter().flatten().copied().collect())?,
    )?;
    out.set_item("max_flux", h.max_flux)?;
    out.set_item("minimum_singular_value", h.minimum)?;
    out.set_item("metallic", h.metallic)?;
    out.set_item("numbers", h.numbers.to_vec())?;
    out.set_item("layers", h.layers.to_vec())?;
    out.set_item(
        "sigma_coarse",
        h.sigma_coarse
            .map(|sigma| array(py, &[3, 3], sigma.iter().flatten().copied().collect()))
            .transpose()?,
    )?;
    out.set_item("cap", h.cap)?;
    out.set_item("merged", h.merged)?;
    out.set_item("plaquettes", h.plaquettes)?;
    out.set_item("fermi", h.fermi)?;
    out.set_item("scf_electron_error", h.scf_electron_error)?;
    out.set_item("warnings", h.warnings.clone())?;
    Ok(out)
}

fn flow_dict<'py>(py: Python<'py>, f: &flow::PlaneFlow) -> PyResult<Bound<'py, PyDict>> {
    let samples = f.flow.k.len();
    let width = f.flow.centers.first().map_or(0, Vec::len);
    let out = PyDict::new(py);
    out.set_item("normal", f.normal)?;
    out.set_item("direction", f.direction)?;
    out.set_item("transverse", f.transverse)?;
    out.set_item("offset", f.offset)?;
    out.set_item("length", f.length)?;
    out.set_item("k_perp", array(py, &[samples], f.flow.k.clone())?)?;
    out.set_item(
        "centers",
        array(
            py,
            &[samples, width],
            f.flow.centers.iter().flatten().copied().collect(),
        )?,
    )?;
    out.set_item("half", f.half)?;
    out.set_item("winding", f.winding)?;
    out.set_item("z2", f.z2.as_ref().map(|z| z.parity))?;
    out.set_item("crossings", f.z2.as_ref().map(|z| z.crossings))?;
    out.set_item(
        "lines",
        f.z2.as_ref()
            .map(|z| array(py, &[samples], z.lines.clone()))
            .transpose()?,
    )?;
    out.set_item(
        "gaps",
        f.z2.as_ref()
            .map(|z| array(py, &[samples], z.gaps.clone()))
            .transpose()?,
    )?;
    out.set_item("spin_degenerate", f.spin_degenerate)?;
    out.set_item("bands", f.bands)?;
    out.set_item("minimum_singular_value", f.minimum)?;
    out.set_item("strings", f.strings)?;
    let mut channels = Vec::with_capacity(f.channels.len());
    for ch in &f.channels {
        let ch_samples = ch.flow.k.len();
        let ch_width = ch.flow.centers.first().map_or(0, Vec::len);
        let ch_dict = PyDict::new(py);
        ch_dict.set_item("k_perp", array(py, &[ch_samples], ch.flow.k.clone())?)?;
        ch_dict.set_item(
            "centers",
            array(
                py,
                &[ch_samples, ch_width],
                ch.flow.centers.iter().flatten().copied().collect(),
            )?,
        )?;
        ch_dict.set_item("winding", ch.winding)?;
        ch_dict.set_item("bands", ch.bands)?;
        ch_dict.set_item("minimum_singular_value", ch.minimum)?;
        ch_dict.set_item("strings", ch.strings)?;
        channels.push(ch_dict);
    }
    out.set_item("channels", channels)?;
    Ok(out)
}

pub(crate) fn wannier_flow<'py>(
    result: &PyPeriodicResult,
    py: Python<'py>,
    normal: usize,
    direction: Option<usize>,
    size: [usize; 3],
    offset: f64,
    range: Option<(usize, usize)>,
) -> PyResult<Bound<'py, PyDict>> {
    let direction = match direction {
        Some(d) => d,
        None => mandacaru_periodic::berry::plane_axes(normal).map_err(error)?[0],
    };
    let setup = result.resolve_setup(py)?;
    let plane = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            with_solved!(&result.inner, (R, crystal, state) => {
 let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(&**crystal, &**state, &setup)?;
 {
                flow::plane_flow(&sampler, normal, direction, size, offset, bands(range))
            }
 })
        }))
        .map_err(error)?;
    flow_dict(py, &plane)
}

pub(crate) fn z2_invariant<'py>(
    result: &PyPeriodicResult,
    py: Python<'py>,
    size: [usize; 3],
    method: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = result.resolve_setup(py)?;
    let out = PyDict::new(py);
    out.set_item("size", size.to_vec())?;
    out.set_item("method", method)?;
    match method {
        "flow" => {
            let found = py
                .detach(crate::cancel::pooled(result.inner.context(), || {
                    with_solved!(&result.inner, (R, crystal, state) => {
 let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(&**crystal, &**state, &setup)?;
 {
                        flow::indices(&sampler, size)
                    }
 })
                }))
                .map_err(error)?;
            out.set_item("strong", found.strong)?;
            out.set_item("weak", found.weak.to_vec())?;
            let planes = PyDict::new(py);
            let mut table = Vec::with_capacity(6);
            for (c, pair) in found.planes.iter().enumerate() {
                for (half, plane) in pair.iter().enumerate() {
                    planes.set_item((c, half), plane.z2.as_ref().map_or(0, |z| z.parity))?;
                    table.push(flow_dict(py, plane)?);
                }
            }
            out.set_item("planes", planes)?;
            out.set_item("flows", table)?;
            out.set_item("parity", py.None())?;
        }
        "parity" => {
            let found = py
                .detach(crate::cancel::pooled(result.inner.context(), || {
                    with_solved!(&result.inner, (R, crystal, state) => {
 let sampler = mandacaru_periodic::bloch_mesh::Sampler::new(&**crystal, &**state, &setup)?;
 {
                        parity::parity(&sampler)
                    }
 })
                }))
                .map_err(error)?;
            out.set_item("strong", found.strong)?;
            out.set_item("weak", found.weak.to_vec())?;
            let planes = PyDict::new(py);
            for (c, pair) in found.planes.iter().enumerate() {
                for (half, z) in pair.iter().enumerate() {
                    planes.set_item((c, half), *z)?;
                }
            }
            out.set_item("planes", planes)?;
            out.set_item("flows", Vec::<Bound<'py, PyDict>>::new())?;
            let detail = PyDict::new(py);
            detail.set_item("center", found.inversion.center.to_vec())?;
            detail.set_item("spin_degenerate", found.spin_degenerate)?;
            let mut trims = Vec::with_capacity(found.trims.len());
            for t in &found.trims {
                let row = PyDict::new(py);
                row.set_item("index", t.index.to_vec())?;
                row.set_item("occupied", t.occupied)?;
                row.set_item("minus", t.minus)?;
                row.set_item("delta", t.delta)?;
                row.set_item("residual", t.residual)?;
                row.set_item(
                    "energies",
                    array(
                        py,
                        &[t.levels.len()],
                        t.levels.iter().map(|l| l.energy).collect(),
                    )?,
                )?;
                row.set_item(
                    "parities",
                    t.levels.iter().map(|l| l.parity).collect::<Vec<i8>>(),
                )?;
                trims.push(row);
            }
            detail.set_item("trims", trims)?;
            out.set_item("parity", detail)?;
        }
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "a Z2 method is 'flow' or 'parity'; got {other:?}"
            )))
        }
    }
    Ok(out)
}

fn born_charges_dict<'py>(
    py: Python<'py>,
    z: &perturbation::BornCharges,
) -> PyResult<Bound<'py, PyDict>> {
    let atoms = z.charges.len();
    let channels = z.channels.len();
    let out = PyDict::new(py);
    out.set_item(
        "charges",
        array(
            py,
            &[atoms, 3, 3],
            z.charges.iter().flatten().flatten().copied().collect(),
        )?,
    )?;
    out.set_item(
        "channels",
        array(
            py,
            &[channels, atoms, 3, 3],
            z.channels
                .iter()
                .flatten()
                .flatten()
                .flatten()
                .copied()
                .collect(),
        )?,
    )?;
    out.set_item("asr_residual", z.sum_rule.residual)?;
    out.set_item(
        "asr_mean",
        array(
            py,
            &[3, 3],
            z.sum_rule.mean.iter().flatten().copied().collect(),
        )?,
    )?;
    out.set_item(
        "warnings",
        z.sum_rule.warning.iter().cloned().collect::<Vec<_>>(),
    )?;
    out.set_item(
        "corrected",
        z.corrected
            .as_ref()
            .map(|c| {
                array(
                    py,
                    &[atoms, 3, 3],
                    c.iter().flatten().flatten().copied().collect(),
                )
            })
            .transpose()?,
    )?;
    out.set_item(
        "steps",
        array(
            py,
            &[atoms, 3, 3],
            z.steps.iter().flatten().flatten().copied().collect(),
        )?,
    )?;
    out.set_item("delta", z.delta)?;
    out.set_item("iterations", z.iterations.clone())?;
    Ok(out)
}

pub(crate) fn born_charges<'py>(
    result: &PyPeriodicResult,
    py: Python<'py>,
    size: [usize; 3],
    displacement: f64,
    richardson: bool,
    impose_rule: bool,
    atomic_units: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = result.resolve_setup(py)?;
    let delta = from_user(displacement, Quantity::Length, atomic_units);
    let z = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            with_solved!(&result.inner, (R, crystal, state) => {
            let ctx = &crystal.context;
            let sampler = Sampler::new(&**crystal, &**state, &setup)?;
            let perturber = perturbation::SetupPerturber { setup: &setup };
            perturbation::born_effective_charges(
                ctx,
                &sampler,
                &perturber,
                size,
                delta,
                richardson,
                impose_rule,
            )
            })
        }))
        .map_err(error)?;
    born_charges_dict(py, &z)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn piezoelectric<'py>(
    result: &PyPeriodicResult,
    py: Python<'py>,
    size: [usize; 3],
    strain: f64,
    displacement: f64,
    richardson: bool,
    impose_rule: bool,
    relaxed_ions: bool,
    atomic_units: bool,
    dispersion_xc: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let setup = result.resolve_setup(py)?;
    let disp_bohr = from_user(displacement, Quantity::Length, atomic_units);
    let p = py
        .detach(crate::cancel::pooled(result.inner.context(), || {
            with_solved!(&result.inner, (R, crystal, state) => {
            let ctx = &crystal.context;
            let sampler = Sampler::new(&**crystal, &**state, &setup)?;
            let perturber = perturbation::SetupPerturber { setup: &setup };
            perturbation::piezoelectric_tensor(
                ctx,
                &sampler,
                &perturber,
                size,
                strain,
                disp_bohr,
                richardson,
                impose_rule,
                relaxed_ions,
                true,
                dispersion_xc.as_deref(),
            )
            })
        }))
        .map_err(error)?;
    let out = PyDict::new(py);
    out.set_item(
        "tensor",
        array(py, &[3, 6], p.tensor.iter().flatten().copied().collect())?,
    )?;
    out.set_item(
        "clamped",
        array(py, &[3, 6], p.clamped.iter().flatten().copied().collect())?,
    )?;
    out.set_item(
        "relaxed",
        p.relaxed
            .map(|r| array(py, &[3, 6], r.iter().flatten().copied().collect()))
            .transpose()?,
    )?;
    out.set_item(
        "born_charges",
        p.born_charges
            .as_ref()
            .map(|z| born_charges_dict(py, z))
            .transpose()?,
    )?;
    out.set_item(
        "internal_strain",
        p.internal_strain
            .as_ref()
            .map(|g| array(py, &[g.len(), 6], g.iter().flatten().copied().collect()))
            .transpose()?,
    )?;
    out.set_item(
        "force_constants",
        p.force_constants
            .as_ref()
            .map(|k| {
                let dim = k.len();
                array(py, &[dim, dim], k.iter().flatten().copied().collect())
            })
            .transpose()?,
    )?;
    out.set_item(
        "acoustic_eigenvalues",
        p.acoustic_eigenvalues
            .map(|e| array(py, &[3], e.to_vec()))
            .transpose()?,
    )?;
    out.set_item(
        "steps",
        array(py, &[6, 3], p.steps.iter().flatten().copied().collect())?,
    )?;
    out.set_item("delta", p.delta)?;
    out.set_item("iterations", p.iterations)?;
    Ok(out)
}
