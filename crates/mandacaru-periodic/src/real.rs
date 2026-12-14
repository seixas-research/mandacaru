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
use mandacaru_paw::screened_polarization::{vector::VectorTerms, Polarization, PolarizationTerms};
use nalgebra::{DMatrix, DMatrixView};
use num_complex::Complex;

/// A real type a [`crate::Crystal`] can be solved in.
pub trait PeriodicReal: GridReal + Erfc + std::iter::Sum + crate::setup::strain_grid::Mean {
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

    /// The non-collinear remainder of one sphere ([`Polarization::evaluate_vector_gradient`]) for
    /// the four Pauli components of its projected density, in this scalar.
    fn polarization_vector(
        sphere: &Polarization,
        ctx: &Context,
        components: &[DMatrix<Self>; 4],
    ) -> Result<VectorTerms<Self>>;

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

    fn archived(ctx: &Context, values: &[Complex<f64>]) -> Result<ComplexSamples> {
        ComplexSamples::archived_copy(ctx, values, mandacaru_math::storage::Precision::Float64)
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

    fn polarization_vector(
        sphere: &Polarization,
        ctx: &Context,
        components: &[DMatrix<f64>; 4],
    ) -> Result<VectorTerms<f64>> {
        sphere.evaluate_vector_gradient(ctx, components)
    }

    fn magnetization_ratio(sphere: &Polarization, components: &[DMatrix<f64>; 4]) -> Result<f64> {
        sphere.magnetization_ratio(components)
    }
}

impl PeriodicReal for f32 {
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

    fn archived(ctx: &Context, values: &[Complex<f32>]) -> Result<ComplexSamples> {
        ComplexSamples::copy_float32(
            ctx,
            values,
            mandacaru_math::storage::Precision::Float32,
            true,
        )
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

    fn polarization_vector(
        sphere: &Polarization,
        ctx: &Context,
        components: &[DMatrix<f32>; 4],
    ) -> Result<VectorTerms<f32>> {
        sphere.evaluate_vector_gradient(ctx, components)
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
