//! The real scalar a crystal is solved in: `f64` or `f32`, one type for its grid fields, its
//! tables, its matrices and its sums, so that a float32 calculation never holds a float64 beside
//! it (a stray float64 is a type error). It is [`GridReal`] (the functionals on the grid and the
//! chunked sums) and adds how a stored table of the crystal is read as the scalar.
use mandacaru_math::{
    projection::{hermitian_density_tiles_accumulate_range, ComplexProjectorWorkspace},
    smearing::Erfc,
    storage::ComplexSamples,
    Context, Result,
};
use mandacaru_models::grid_xc::GridReal;
use mandacaru_paw::screened_polarization::{
    vector::{VectorKernel, VectorTerms},
    Kernel, Polarization, PolarizationTerms,
};
use nalgebra::{DMatrix, DMatrixView};
use num_complex::Complex;

/// A real type a [`crate::Crystal`] can be solved in.
pub trait PeriodicReal:
    GridReal
    + Erfc
    + std::iter::Sum
    + crate::setup::strain_grid::Mean
    + mandacaru_communications::Wire
    + mandacaru_math::kernels::Kernel
{
    /// The exact exchange-correlation sphere of a PAW species in this scalar
    /// ([`mandacaru_paw::onecenter_xc::SphereXc`]; the generic evaluator is reached only here so
    /// that the point functionals' own scalar trait stays out of this crate's bounds).
    fn sphere_xc(
        species: &mandacaru_paw::data::Species,
        functional: &str,
        degree: usize,
        rule: Option<&mandacaru_paw::onecenter_xc::AngularRule>,
    ) -> Result<mandacaru_paw::onecenter_xc::SphereXc<Self>>;

    /// The radial exchange-correlation of a density on a radial mesh in this scalar
    /// ([`mandacaru_models::spherical::exchange_correlation_in`]; reached only here, as
    /// [`Self::sphere_xc`] is).
    fn radial_xc(
        ctx: &Context,
        r: &[Self],
        rho: &[Self],
        functional: &str,
        relativistic: bool,
    ) -> Result<mandacaru_models::spherical::RadialXc<Self>>;

    /// The reference atom's one-center exchange-correlation and frozen-core exchange blocks of a
    /// dataset in this scalar ([`mandacaru_paw::reference_blocks::reference_blocks`]).
    fn reference_blocks(
        ctx: &Context,
        dataset: &mandacaru_paw::record::PawDataset,
    ) -> Result<Vec<mandacaru_paw::reference_blocks::ReferenceBlocks<Self>>>;

    /// The records a calculation with `functional` reads, a meta-GGA's sphere shift formed in this
    /// scalar ([`mandacaru_paw::meta_sphere::spheres_for_in`]).
    fn spheres_for(
        ctx: &Context,
        records: Vec<std::sync::Arc<mandacaru_paw::record::PawDataset>>,
        functional: &str,
    ) -> Result<Vec<std::sync::Arc<mandacaru_paw::record::PawDataset>>>;

    /// The species of a dataset with its reference atom's one-center terms formed in this scalar
    /// ([`mandacaru_paw::data::Species::from_dataset_in`]; the scalar trait of the point
    /// functionals stays out of this crate's bounds, as for [`Self::sphere_xc`]).
    fn species(
        ctx: &Context,
        dataset: &mandacaru_paw::record::PawDataset,
        raw: bool,
    ) -> Result<mandacaru_paw::data::Species>;

    /// The screened-hybrid one-center terms of a species in this scalar
    /// ([`mandacaru_paw::screened_atom::screened_hybrid_in`]; reached only here, as
    /// [`Self::sphere_xc`] is).
    fn screened_hybrid_atom(
        ctx: &Context,
        species: &mandacaru_paw::pair_tables::SpeciesView<'_>,
        projectors: &[mandacaru_paw::pair_tables::Projector],
        omega: f64,
        fraction: f64,
    ) -> Result<mandacaru_paw::screened_atom::ScreenedAtom>;

    /// The energy and per-spin potentials of [`Self::sphere_xc`] at the density matrices `d`.
    fn sphere_xc_evaluate(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<Self>,
        ctx: &Context,
        d: &[DMatrix<Self>],
    ) -> Result<mandacaru_paw::onecenter_xc::Evaluation<Self>>;

    /// The second derivative of [`Self::sphere_xc`]'s energy at the density matrices `d`
    /// ([`mandacaru_paw::onecenter_xc::SphereXc::hessian`]), in this scalar throughout.
    fn sphere_xc_hessian(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<Self>,
        ctx: &Context,
        d: &[DMatrix<Self>],
    ) -> Result<mandacaru_paw::onecenter_xc::Hessian<Self>>;

    /// The energy and the four Pauli-channel potentials of [`Self::sphere_xc`] at the channel
    /// matrices `d = [D_n, D_x, D_y, D_z]`
    /// ([`mandacaru_paw::onecenter_xc::SphereXc::evaluate_pauli`]).
    fn sphere_xc_pauli(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<Self>,
        ctx: &Context,
        d: &[DMatrix<Self>; 4],
    ) -> Result<mandacaru_paw::onecenter_xc::PauliEvaluation<Self>>;

    /// The first and second change of [`Self::sphere_xc`]'s potentials of the two spin densities
    /// `d` along `delta` ([`mandacaru_paw::onecenter_xc::SphereXc::operator_series`]).
    fn sphere_xc_series(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<Self>,
        ctx: &Context,
        d: &[DMatrix<Self>; 2],
        delta: &[DMatrix<Self>; 2],
        second: bool,
    ) -> Result<mandacaru_paw::onecenter_xc::OperatorSeries<Self>>;

    /// The first and second change of the four Pauli-channel potentials of [`Self::sphere_xc`]
    /// along `delta` ([`mandacaru_paw::onecenter_xc::SphereXc::pauli_series`]).
    fn sphere_xc_pauli_series(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<Self>,
        ctx: &Context,
        d: &[DMatrix<Self>; 4],
        delta: &[DMatrix<Self>; 4],
        second: bool,
    ) -> Result<mandacaru_paw::onecenter_xc::PauliSeries<Self>>;

    /// The first change of the four Pauli-channel potentials along `delta` with the Hessian tapes
    /// of `d` kept in `tapes` ([`mandacaru_paw::onecenter_xc::SphereXc::pauli_first_with`]).
    fn sphere_xc_pauli_first(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<Self>,
        ctx: &Context,
        d: &[DMatrix<Self>; 4],
        delta: &[DMatrix<Self>; 4],
        tapes: &mut Option<mandacaru_paw::onecenter_xc::PauliTapes<Self>>,
    ) -> Result<[DMatrix<Self>; 4]>;

    /// `out += weight * diag(phi^T D conj(phi))` on the grid points `first..first + out.len()`
    /// (whole tiles), `phi` the stored Bloch samples read as this scalar
    /// ([`hermitian_density_tiles_accumulate_range`]).
    fn density_range(
        ctx: &Context,
        samples: &ComplexSamples,
        matrix: &DMatrix<Complex<Self>>,
        points: usize,
        weight: Self,
        first: usize,
        out: &mut [Self],
    ) -> Result<()>;

    /// The column-major matrix `sum_k conj(phi[a,k]) field[k] phi[b,k]` of the stored Bloch
    /// samples and a local field, in this scalar ([`ComplexProjectorWorkspace::project`]).
    fn project<'a>(
        workspace: &'a mut ComplexProjectorWorkspace<Self>,
        samples: &ComplexSamples,
        field: &[Self],
    ) -> Result<&'a [Complex<Self>]>;

    /// `scratch.len()` complex values of a stored table starting at `start`, in this scalar: the
    /// stored rows when the table is held in it, otherwise the rows read into `scratch`.
    fn rows<'a>(
        samples: &'a ComplexSamples,
        start: usize,
        scratch: &'a mut [Complex<Self>],
    ) -> Result<&'a [Complex<Self>]>;

    /// The whole stored table when it is resident in this scalar (no copy to make), else `None`.
    fn resident(samples: &ComplexSamples) -> Option<&[Complex<Self>]>;

    /// A table of this scalar already in memory as stored samples (no copy).
    fn stored(values: mandacaru_math::Buffer<Complex<Self>>) -> ComplexSamples;

    /// `values` written to the scratch folder as a stack of samples in this scalar (the Bloch
    /// states of a frame, which a pass reads back tile by tile).
    fn archived(ctx: &Context, values: &[Complex<Self>]) -> Result<ComplexSamples>;

    /// A float64 geometry table (basis samples, Bloch gradients) as this scalar: the table itself at
    /// float64 (nothing is copied), otherwise each value rounded once into `scratch`.
    fn geometry<'a>(
        from: &'a [Complex<f64>],
        scratch: &'a mut Vec<Complex<Self>>,
    ) -> &'a [Complex<Self>];

    /// A float64 geometry matrix as this scalar, rounded once; at float64 the matrix itself (moved,
    /// not copied).
    fn from_geometry(m: DMatrix<Complex<f64>>) -> DMatrix<Complex<Self>>;

    #[doc(hidden)]
    /// The k-point blocks of `assembly` formed in this scalar (the setup's precision is this
    /// scalar's: [`crate::setup::PeriodicSetup`] picks the route of the other).
    fn kpoint_matrices(
        ctx: &Context,
        assembly: &crate::setup::matrices::MatrixAssembly<'_, Self>,
        share: &crate::ranks::Share,
    ) -> Result<Vec<crate::KPoint<Self>>>;

    /// The fields of the output density the force engine reads ([`crate::gradient::scf`]), on a grid
    /// transform of this scalar. The float64 view of a float32 crystal refuses: it is never
    /// differentiated.
    fn output_fields_on(
        c: &crate::Crystal<Self>,
        ranks: mandacaru_communications::Ranks<'_>,
        densities: &[mandacaru_math::storage::StoredMatrix<Self>],
        q: &[Complex<Self>],
    ) -> Result<crate::gradient::scf::OutputFields<Self>>
    where
        Complex<Self>: mandacaru_math::archive::Scalar;

    /// The explicit derivative of the screened exact exchange at the density of `state`, from the
    /// geometry provider ([`crate::hybrid_gradient`]), in this scalar.
    fn exchange_gradient(
        provider: &crate::setup::provider::SetupDerivatives<'_, Self>,
        state: &crate::gradient::State<Self>,
    ) -> Result<crate::hybrid_gradient::Gradient<Self>>
    where
        Complex<Self>: mandacaru_math::archive::Scalar;

    /// The output-density data the strain terms read beyond the force fields
    /// ([`crate::stress_terms::crystal`]), on a grid transform of this scalar; the float64 view of
    /// a float32 crystal refuses.
    fn stress_output_data(
        c: &crate::Crystal<Self>,
        ranks: mandacaru_communications::Ranks<'_>,
        state: &crate::gradient::State<Self>,
    ) -> Result<crate::stress_terms::crystal::OutputData<Self>>
    where
        Complex<Self>: mandacaru_math::archive::Scalar;

    /// Rows `rows` of a float64 geometry matrix as this scalar: a view of it at float64, otherwise
    /// the rounded block held in `scratch`.
    fn geometry_rows<'a>(
        from: &'a DMatrix<Complex<f64>>,
        rows: std::ops::Range<usize>,
        scratch: &'a mut DMatrix<Complex<Self>>,
    ) -> DMatrixView<'a, Complex<Self>>;

    /// The spin polarization of one PAW sphere's short-range exchange for the spin densities `up`
    /// and `down`, in this scalar ([`Polarization::evaluate`]: the hole model's scalar bound lives
    /// on the concrete types, so the hook is where it is named).
    fn polarization(
        sphere: &Polarization,
        ctx: &Context,
        up: &DMatrix<Self>,
        down: &DMatrix<Self>,
    ) -> Result<PolarizationTerms<Self>>;

    /// The kernel of one sphere's polarization at the spin densities `up`, `down`
    /// ([`Polarization::kernel`]), in this scalar.
    fn polarization_kernel(
        sphere: &Polarization,
        ctx: &Context,
        up: &DMatrix<Self>,
        down: &DMatrix<Self>,
    ) -> Result<Kernel<Self>>;

    /// The first-order change of one sphere's polarization derivatives along `d_up`, `d_down`
    /// ([`Polarization::linear_response`]), in this scalar.
    fn polarization_linear_response(
        sphere: &Polarization,
        kernel: &Kernel<Self>,
        d_up: &DMatrix<Self>,
        d_down: &DMatrix<Self>,
    ) -> Result<[DMatrix<Self>; 2]>;

    /// The second change of one sphere's polarization derivatives ([`Polarization::second_change`]),
    /// in this scalar.
    fn polarization_second_change(
        sphere: &Polarization,
        up: &DMatrix<Self>,
        down: &DMatrix<Self>,
        d_up: &DMatrix<Self>,
        d_down: &DMatrix<Self>,
    ) -> Result<[DMatrix<Self>; 2]>;

    /// The non-collinear remainder of one sphere ([`Polarization::evaluate_vector_gradient`]) for
    /// the four Pauli components of its projected density, in this scalar.
    fn polarization_vector(
        sphere: &Polarization,
        ctx: &Context,
        components: &[DMatrix<Self>; 4],
    ) -> Result<VectorTerms<Self>>;

    /// The kernel of one sphere's non-collinear remainder at the Pauli components `q`
    /// ([`Polarization::vector_kernel`]), in this scalar.
    fn polarization_vector_kernel(
        sphere: &Polarization,
        ctx: &Context,
        q: &[DMatrix<Self>; 4],
    ) -> Result<VectorKernel<Self>>;

    /// The first-order change of one sphere's Pauli operators along `dq`
    /// ([`Polarization::vector_linear_response`]), in this scalar.
    fn polarization_vector_linear_response(
        sphere: &Polarization,
        ctx: &Context,
        kernel: &VectorKernel<Self>,
        dq: &[DMatrix<Self>; 4],
    ) -> Result<[DMatrix<Self>; 4]>;

    /// Half the second change of one sphere's Pauli operators
    /// ([`Polarization::vector_second_change`]), in this scalar.
    fn polarization_vector_second_change(
        sphere: &Polarization,
        ctx: &Context,
        q: &[DMatrix<Self>; 4],
        dq: &[DMatrix<Self>; 4],
    ) -> Result<[DMatrix<Self>; 4]>;

    /// The spherical-average magnetization of a sphere relative to its charge
    /// ([`Polarization::magnetization_ratio`]), as the float64 number the gate compares.
    fn magnetization_ratio(sphere: &Polarization, components: &[DMatrix<Self>; 4]) -> Result<f64>;
}

/// `length` stored samples as the scalar `R`: borrowed when the table is resident in `R`, else
/// read into a buffer of the context (so that the read is accounted) and rounded once.
pub enum SampleRead<'a, R: PeriodicReal> {
    Borrowed(&'a [Complex<R>]),
    Read(mandacaru_math::Buffer<Complex<R>>),
}

impl<R: PeriodicReal> std::ops::Deref for SampleRead<'_, R> {
    type Target = [Complex<R>];
    fn deref(&self) -> &[Complex<R>] {
        match self {
            Self::Borrowed(values) => values,
            Self::Read(buffer) => buffer.as_slice(),
        }
    }
}

/// The samples `start..start + length` of `samples` as `R` ([`SampleRead`]).
pub fn read_samples<'a, R: PeriodicReal>(
    ctx: &Context,
    samples: &'a ComplexSamples,
    start: usize,
    length: usize,
) -> Result<SampleRead<'a, R>> {
    let end = start
        .checked_add(length)
        .filter(|end| *end <= samples.len())
        .ok_or_else(|| {
            mandacaru_math::Error::Invalid("sample read range is out of bounds".into())
        })?;
    if let Some(values) = R::resident(samples) {
        return Ok(SampleRead::Borrowed(&values[start..end]));
    }
    let mut buffer = ctx.allocate::<Complex<R>>(length)?;
    R::rows(samples, start, buffer.as_mut_slice())?;
    Ok(SampleRead::Read(buffer))
}

impl PeriodicReal for f64 {
    fn reference_blocks(
        ctx: &Context,
        dataset: &mandacaru_paw::record::PawDataset,
    ) -> Result<Vec<mandacaru_paw::reference_blocks::ReferenceBlocks<f64>>> {
        mandacaru_paw::reference_blocks::reference_blocks(ctx, dataset)
    }

    fn spheres_for(
        ctx: &Context,
        records: Vec<std::sync::Arc<mandacaru_paw::record::PawDataset>>,
        functional: &str,
    ) -> Result<Vec<std::sync::Arc<mandacaru_paw::record::PawDataset>>> {
        mandacaru_paw::meta_sphere::spheres_for_in::<f64>(ctx, records, functional)
    }

    fn species(
        ctx: &Context,
        dataset: &mandacaru_paw::record::PawDataset,
        raw: bool,
    ) -> Result<mandacaru_paw::data::Species> {
        mandacaru_paw::data::Species::from_dataset_in::<f64>(ctx, dataset, raw, None)
    }

    fn screened_hybrid_atom(
        ctx: &Context,
        species: &mandacaru_paw::pair_tables::SpeciesView<'_>,
        projectors: &[mandacaru_paw::pair_tables::Projector],
        omega: f64,
        fraction: f64,
    ) -> Result<mandacaru_paw::screened_atom::ScreenedAtom> {
        mandacaru_paw::screened_atom::screened_hybrid_in::<f64>(
            ctx, species, projectors, omega, fraction,
        )
    }

    fn radial_xc(
        ctx: &Context,
        r: &[f64],
        rho: &[f64],
        functional: &str,
        relativistic: bool,
    ) -> Result<mandacaru_models::spherical::RadialXc<f64>> {
        mandacaru_models::spherical::exchange_correlation_in::<f64>(
            ctx,
            r,
            rho,
            functional,
            relativistic,
        )
    }

    fn sphere_xc(
        species: &mandacaru_paw::data::Species,
        functional: &str,
        degree: usize,
        rule: Option<&mandacaru_paw::onecenter_xc::AngularRule>,
    ) -> Result<mandacaru_paw::onecenter_xc::SphereXc<f64>> {
        mandacaru_paw::onecenter_xc::SphereXc::with_rule(species, functional, degree, None, rule)
    }

    fn sphere_xc_evaluate(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f64>,
        ctx: &Context,
        d: &[DMatrix<f64>],
    ) -> Result<mandacaru_paw::onecenter_xc::Evaluation<f64>> {
        sphere.evaluate(ctx, d)
    }

    fn sphere_xc_hessian(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f64>,
        ctx: &Context,
        d: &[DMatrix<f64>],
    ) -> Result<mandacaru_paw::onecenter_xc::Hessian<f64>> {
        sphere.hessian(ctx, d)
    }

    fn sphere_xc_pauli(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f64>,
        ctx: &Context,
        d: &[DMatrix<f64>; 4],
    ) -> Result<mandacaru_paw::onecenter_xc::PauliEvaluation<f64>> {
        sphere.evaluate_pauli(ctx, d)
    }

    fn sphere_xc_series(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f64>,
        ctx: &Context,
        d: &[DMatrix<f64>; 2],
        delta: &[DMatrix<f64>; 2],
        second: bool,
    ) -> Result<mandacaru_paw::onecenter_xc::OperatorSeries<f64>> {
        sphere.operator_series(ctx, d, delta, second)
    }

    fn sphere_xc_pauli_series(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f64>,
        ctx: &Context,
        d: &[DMatrix<f64>; 4],
        delta: &[DMatrix<f64>; 4],
        second: bool,
    ) -> Result<mandacaru_paw::onecenter_xc::PauliSeries<f64>> {
        sphere.pauli_series(ctx, d, delta, second)
    }

    fn sphere_xc_pauli_first(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f64>,
        ctx: &Context,
        d: &[DMatrix<f64>; 4],
        delta: &[DMatrix<f64>; 4],
        tapes: &mut Option<mandacaru_paw::onecenter_xc::PauliTapes<f64>>,
    ) -> Result<[DMatrix<f64>; 4]> {
        sphere.pauli_first_with(ctx, d, delta, tapes)
    }

    fn density_range(
        ctx: &Context,
        samples: &ComplexSamples,
        matrix: &DMatrix<Complex<f64>>,
        points: usize,
        weight: f64,
        first: usize,
        out: &mut [f64],
    ) -> Result<()> {
        hermitian_density_tiles_accumulate_range(ctx, samples, matrix, points, weight, first, out)
    }

    fn project<'a>(
        workspace: &'a mut ComplexProjectorWorkspace<f64>,
        samples: &ComplexSamples,
        field: &[f64],
    ) -> Result<&'a [Complex<f64>]> {
        workspace.project(samples, field)
    }

    fn rows<'a>(
        samples: &'a ComplexSamples,
        start: usize,
        scratch: &'a mut [Complex<f64>],
    ) -> Result<&'a [Complex<f64>]> {
        samples.slice(start, scratch)
    }

    fn resident(samples: &ComplexSamples) -> Option<&[Complex<f64>]> {
        match samples {
            ComplexSamples::Float64(values) => Some(values.as_slice()),
            _ => None,
        }
    }

    fn stored(values: mandacaru_math::Buffer<Complex<f64>>) -> ComplexSamples {
        ComplexSamples::Float64(values)
    }

    fn archived(ctx: &Context, values: &[Complex<f64>]) -> Result<ComplexSamples> {
        ComplexSamples::archived_copy(ctx, values, mandacaru_math::storage::Precision::Float64)
    }

    fn kpoint_matrices(
        ctx: &Context,
        assembly: &crate::setup::matrices::MatrixAssembly<'_, Self>,
        share: &crate::ranks::Share,
    ) -> Result<Vec<crate::KPoint<f64>>> {
        crate::setup::matrices::kpoint_matrices_for::<f64>(ctx, assembly, share)
    }

    fn from_geometry(m: DMatrix<Complex<f64>>) -> DMatrix<Complex<f64>> {
        m
    }

    fn output_fields_on(
        c: &crate::Crystal<f64>,
        ranks: mandacaru_communications::Ranks<'_>,
        densities: &[mandacaru_math::storage::StoredMatrix<f64>],
        q: &[Complex<f64>],
    ) -> Result<crate::gradient::scf::OutputFields<f64>> {
        float64_view_only(c)?;
        crate::gradient::scf::output_fields_in(c, ranks, densities, q)
    }

    fn stress_output_data(
        c: &crate::Crystal<f64>,
        ranks: mandacaru_communications::Ranks<'_>,
        state: &crate::gradient::State<f64>,
    ) -> Result<crate::stress_terms::crystal::OutputData<f64>> {
        float64_view_only(c)?;
        crate::stress_terms::crystal::output_data_in(c, ranks, state)
    }

    fn exchange_gradient(
        provider: &crate::setup::provider::SetupDerivatives<'_, f64>,
        state: &crate::gradient::State<f64>,
    ) -> Result<crate::hybrid_gradient::Gradient<f64>> {
        provider.exchange_terms(state)
    }

    fn geometry<'a>(
        from: &'a [Complex<f64>],
        _scratch: &'a mut Vec<Complex<f64>>,
    ) -> &'a [Complex<f64>] {
        from
    }

    fn geometry_rows<'a>(
        from: &'a DMatrix<Complex<f64>>,
        rows: std::ops::Range<usize>,
        _scratch: &'a mut DMatrix<Complex<f64>>,
    ) -> DMatrixView<'a, Complex<f64>> {
        from.view((rows.start, 0), (rows.len(), from.ncols()))
    }

    fn polarization(
        sphere: &Polarization,
        ctx: &Context,
        up: &DMatrix<f64>,
        down: &DMatrix<f64>,
    ) -> Result<PolarizationTerms<f64>> {
        sphere.evaluate(ctx, up, down)
    }

    fn polarization_kernel(
        sphere: &Polarization,
        ctx: &Context,
        up: &DMatrix<f64>,
        down: &DMatrix<f64>,
    ) -> Result<Kernel<f64>> {
        sphere.kernel(ctx, up, down)
    }

    fn polarization_linear_response(
        sphere: &Polarization,
        kernel: &Kernel<f64>,
        d_up: &DMatrix<f64>,
        d_down: &DMatrix<f64>,
    ) -> Result<[DMatrix<f64>; 2]> {
        sphere.linear_response(kernel, d_up, d_down)
    }

    fn polarization_second_change(
        sphere: &Polarization,
        up: &DMatrix<f64>,
        down: &DMatrix<f64>,
        d_up: &DMatrix<f64>,
        d_down: &DMatrix<f64>,
    ) -> Result<[DMatrix<f64>; 2]> {
        sphere.second_change(up, down, d_up, d_down)
    }

    fn polarization_vector(
        sphere: &Polarization,
        ctx: &Context,
        components: &[DMatrix<f64>; 4],
    ) -> Result<VectorTerms<f64>> {
        sphere.evaluate_vector_gradient(ctx, components)
    }

    fn polarization_vector_kernel(
        sphere: &Polarization,
        ctx: &Context,
        q: &[DMatrix<f64>; 4],
    ) -> Result<VectorKernel<f64>> {
        sphere.vector_kernel(ctx, q)
    }

    fn polarization_vector_linear_response(
        sphere: &Polarization,
        ctx: &Context,
        kernel: &VectorKernel<f64>,
        dq: &[DMatrix<f64>; 4],
    ) -> Result<[DMatrix<f64>; 4]> {
        sphere.vector_linear_response(ctx, kernel, dq)
    }

    fn polarization_vector_second_change(
        sphere: &Polarization,
        ctx: &Context,
        q: &[DMatrix<f64>; 4],
        dq: &[DMatrix<f64>; 4],
    ) -> Result<[DMatrix<f64>; 4]> {
        sphere.vector_second_change(ctx, q, dq)
    }

    fn magnetization_ratio(sphere: &Polarization, components: &[DMatrix<f64>; 4]) -> Result<f64> {
        sphere.magnetization_ratio(components)
    }
}

impl PeriodicReal for f32 {
    fn reference_blocks(
        ctx: &Context,
        dataset: &mandacaru_paw::record::PawDataset,
    ) -> Result<Vec<mandacaru_paw::reference_blocks::ReferenceBlocks<f32>>> {
        mandacaru_paw::reference_blocks::reference_blocks(ctx, dataset)
    }

    fn spheres_for(
        ctx: &Context,
        records: Vec<std::sync::Arc<mandacaru_paw::record::PawDataset>>,
        functional: &str,
    ) -> Result<Vec<std::sync::Arc<mandacaru_paw::record::PawDataset>>> {
        mandacaru_paw::meta_sphere::spheres_for_in::<f32>(ctx, records, functional)
    }

    fn species(
        ctx: &Context,
        dataset: &mandacaru_paw::record::PawDataset,
        raw: bool,
    ) -> Result<mandacaru_paw::data::Species> {
        mandacaru_paw::data::Species::from_dataset_in::<f32>(ctx, dataset, raw, None)
    }

    fn screened_hybrid_atom(
        ctx: &Context,
        species: &mandacaru_paw::pair_tables::SpeciesView<'_>,
        projectors: &[mandacaru_paw::pair_tables::Projector],
        omega: f64,
        fraction: f64,
    ) -> Result<mandacaru_paw::screened_atom::ScreenedAtom> {
        mandacaru_paw::screened_atom::screened_hybrid_in::<f32>(
            ctx, species, projectors, omega, fraction,
        )
    }

    fn radial_xc(
        ctx: &Context,
        r: &[f32],
        rho: &[f32],
        functional: &str,
        relativistic: bool,
    ) -> Result<mandacaru_models::spherical::RadialXc<f32>> {
        mandacaru_models::spherical::exchange_correlation_in::<f32>(
            ctx,
            r,
            rho,
            functional,
            relativistic,
        )
    }

    fn sphere_xc(
        species: &mandacaru_paw::data::Species,
        functional: &str,
        degree: usize,
        rule: Option<&mandacaru_paw::onecenter_xc::AngularRule>,
    ) -> Result<mandacaru_paw::onecenter_xc::SphereXc<f32>> {
        mandacaru_paw::onecenter_xc::SphereXc::with_rule(species, functional, degree, None, rule)
    }

    fn sphere_xc_evaluate(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f32>,
        ctx: &Context,
        d: &[DMatrix<f32>],
    ) -> Result<mandacaru_paw::onecenter_xc::Evaluation<f32>> {
        sphere.evaluate(ctx, d)
    }

    fn sphere_xc_hessian(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f32>,
        ctx: &Context,
        d: &[DMatrix<f32>],
    ) -> Result<mandacaru_paw::onecenter_xc::Hessian<f32>> {
        sphere.hessian(ctx, d)
    }

    fn sphere_xc_pauli(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f32>,
        ctx: &Context,
        d: &[DMatrix<f32>; 4],
    ) -> Result<mandacaru_paw::onecenter_xc::PauliEvaluation<f32>> {
        sphere.evaluate_pauli(ctx, d)
    }

    fn sphere_xc_series(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f32>,
        ctx: &Context,
        d: &[DMatrix<f32>; 2],
        delta: &[DMatrix<f32>; 2],
        second: bool,
    ) -> Result<mandacaru_paw::onecenter_xc::OperatorSeries<f32>> {
        sphere.operator_series(ctx, d, delta, second)
    }

    fn sphere_xc_pauli_series(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f32>,
        ctx: &Context,
        d: &[DMatrix<f32>; 4],
        delta: &[DMatrix<f32>; 4],
        second: bool,
    ) -> Result<mandacaru_paw::onecenter_xc::PauliSeries<f32>> {
        sphere.pauli_series(ctx, d, delta, second)
    }

    fn sphere_xc_pauli_first(
        sphere: &mandacaru_paw::onecenter_xc::SphereXc<f32>,
        ctx: &Context,
        d: &[DMatrix<f32>; 4],
        delta: &[DMatrix<f32>; 4],
        tapes: &mut Option<mandacaru_paw::onecenter_xc::PauliTapes<f32>>,
    ) -> Result<[DMatrix<f32>; 4]> {
        sphere.pauli_first_with(ctx, d, delta, tapes)
    }

    fn density_range(
        ctx: &Context,
        samples: &ComplexSamples,
        matrix: &DMatrix<Complex<f32>>,
        points: usize,
        weight: f32,
        first: usize,
        out: &mut [f32],
    ) -> Result<()> {
        hermitian_density_tiles_accumulate_range(ctx, samples, matrix, points, weight, first, out)
    }

    fn project<'a>(
        workspace: &'a mut ComplexProjectorWorkspace<f32>,
        samples: &ComplexSamples,
        field: &[f32],
    ) -> Result<&'a [Complex<f32>]> {
        workspace.project(samples, field)
    }

    fn rows<'a>(
        samples: &'a ComplexSamples,
        start: usize,
        scratch: &'a mut [Complex<f32>],
    ) -> Result<&'a [Complex<f32>]> {
        samples.slice_c32(start, scratch)
    }

    fn resident(samples: &ComplexSamples) -> Option<&[Complex<f32>]> {
        match samples {
            ComplexSamples::Float32(values) => Some(values.as_slice()),
            _ => None,
        }
    }

    fn stored(values: mandacaru_math::Buffer<Complex<f32>>) -> ComplexSamples {
        ComplexSamples::Float32(values)
    }

    fn archived(ctx: &Context, values: &[Complex<f32>]) -> Result<ComplexSamples> {
        ComplexSamples::copy_float32(
            ctx,
            values,
            mandacaru_math::storage::Precision::Float32,
            true,
        )
    }

    fn kpoint_matrices(
        ctx: &Context,
        assembly: &crate::setup::matrices::MatrixAssembly<'_, Self>,
        share: &crate::ranks::Share,
    ) -> Result<Vec<crate::KPoint<f32>>> {
        crate::setup::matrices::kpoint_matrices_for::<f32>(ctx, assembly, share)
    }

    fn from_geometry(m: DMatrix<Complex<f64>>) -> DMatrix<Complex<f32>> {
        m.map(|z| Complex::new(z.re as f32, z.im as f32))
    }

    fn output_fields_on(
        c: &crate::Crystal<f32>,
        ranks: mandacaru_communications::Ranks<'_>,
        densities: &[mandacaru_math::storage::StoredMatrix<f32>],
        q: &[Complex<f32>],
    ) -> Result<crate::gradient::scf::OutputFields<f32>> {
        crate::gradient::scf::output_fields_in(c, ranks, densities, q)
    }

    fn stress_output_data(
        c: &crate::Crystal<f32>,
        ranks: mandacaru_communications::Ranks<'_>,
        state: &crate::gradient::State<f32>,
    ) -> Result<crate::stress_terms::crystal::OutputData<f32>> {
        crate::stress_terms::crystal::output_data_in(c, ranks, state)
    }

    fn exchange_gradient(
        provider: &crate::setup::provider::SetupDerivatives<'_, f32>,
        state: &crate::gradient::State<f32>,
    ) -> Result<crate::hybrid_gradient::Gradient<f32>> {
        provider.exchange_terms(state)
    }

    fn geometry<'a>(
        from: &'a [Complex<f64>],
        scratch: &'a mut Vec<Complex<f32>>,
    ) -> &'a [Complex<f32>] {
        scratch.clear();
        scratch.extend(from.iter().map(|z| Complex::new(z.re as f32, z.im as f32)));
        scratch
    }

    fn geometry_rows<'a>(
        from: &'a DMatrix<Complex<f64>>,
        rows: std::ops::Range<usize>,
        scratch: &'a mut DMatrix<Complex<f32>>,
    ) -> DMatrixView<'a, Complex<f32>> {
        *scratch = DMatrix::from_fn(rows.len(), from.ncols(), |i, j| {
            let z = from[(rows.start + i, j)];
            Complex::new(z.re as f32, z.im as f32)
        });
        scratch.as_view()
    }

    fn polarization(
        sphere: &Polarization,
        ctx: &Context,
        up: &DMatrix<f32>,
        down: &DMatrix<f32>,
    ) -> Result<PolarizationTerms<f32>> {
        sphere.evaluate(ctx, up, down)
    }

    fn polarization_kernel(
        sphere: &Polarization,
        ctx: &Context,
        up: &DMatrix<f32>,
        down: &DMatrix<f32>,
    ) -> Result<Kernel<f32>> {
        sphere.kernel(ctx, up, down)
    }

    fn polarization_linear_response(
        sphere: &Polarization,
        kernel: &Kernel<f32>,
        d_up: &DMatrix<f32>,
        d_down: &DMatrix<f32>,
    ) -> Result<[DMatrix<f32>; 2]> {
        sphere.linear_response(kernel, d_up, d_down)
    }

    fn polarization_second_change(
        sphere: &Polarization,
        up: &DMatrix<f32>,
        down: &DMatrix<f32>,
        d_up: &DMatrix<f32>,
        d_down: &DMatrix<f32>,
    ) -> Result<[DMatrix<f32>; 2]> {
        sphere.second_change(up, down, d_up, d_down)
    }

    fn polarization_vector(
        sphere: &Polarization,
        ctx: &Context,
        components: &[DMatrix<f32>; 4],
    ) -> Result<VectorTerms<f32>> {
        sphere.evaluate_vector_gradient(ctx, components)
    }

    fn polarization_vector_kernel(
        sphere: &Polarization,
        ctx: &Context,
        q: &[DMatrix<f32>; 4],
    ) -> Result<VectorKernel<f32>> {
        sphere.vector_kernel(ctx, q)
    }

    fn polarization_vector_linear_response(
        sphere: &Polarization,
        ctx: &Context,
        kernel: &VectorKernel<f32>,
        dq: &[DMatrix<f32>; 4],
    ) -> Result<[DMatrix<f32>; 4]> {
        sphere.vector_linear_response(ctx, kernel, dq)
    }

    fn polarization_vector_second_change(
        sphere: &Polarization,
        ctx: &Context,
        q: &[DMatrix<f32>; 4],
        dq: &[DMatrix<f32>; 4],
    ) -> Result<[DMatrix<f32>; 4]> {
        sphere.vector_second_change(ctx, q, dq)
    }

    fn magnetization_ratio(sphere: &Polarization, components: &[DMatrix<f32>; 4]) -> Result<f64> {
        sphere.magnetization_ratio(components)
    }
}

/// A crystal of the float32 precision is differentiated on its float32 form
/// ([`crate::response::Response`] narrows it once): its float64 view carries no derivative fields.
fn float64_view_only(c: &crate::Crystal<f64>) -> Result<()> {
    if c.precision == mandacaru_math::storage::Precision::Float32 {
        return Err(mandacaru_math::Error::Unsupported(
            "a float32 crystal is differentiated on its float32 form, never on its float64 view"
                .into(),
        ));
    }
    Ok(())
}
