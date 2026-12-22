//! What the self-consistent loop needs of its scalar beyond [`PeriodicReal`]: the FFT it holds,
//! the local potential and energy built on it, and the Kerker smoothing of the mixer. `f64` holds
//! the float64 transform (a float32 crystal is solved on its float32 form, never on its float64
//! view); `f32` holds the float32 transform.
//!
//! Nothing of the loop is float64 only: the scalar of the crystal is the scalar of every step.
use super::*;
use mandacaru_math::storage::StoredMatrix;
use num_complex::Complex32 as C32;

/// How the eigensolve of a `k`-point is configured: the solver and its switch, the last
/// residual, the previous iteration's eigenvectors and, at float64 only, the irrep blocks.
pub(crate) struct DiagOptions<'a, R: PeriodicReal> {
    pub(crate) eigensolver: Eigensolver,
    pub(crate) switch_tolerance: f64,
    pub(crate) current_residual: f64,
    pub(crate) previous_y: Option<&'a DMatrix<Complex<R>>>,
    pub(crate) irrep_projectors: Option<&'a super::super::irreps::IrrepProjectors<R>>,
}

/// The eigenvalues, the AO coefficients, the Lowdin eigenvectors and the coupling between irrep
/// blocks of a point solved whole.
pub(crate) type Diagonalized<R> = (
    Vec<R>,
    DMatrix<Complex<R>>,
    DMatrix<Complex<R>>,
    Option<f64>,
);

pub(crate) trait Scf: PeriodicReal {
    /// The grid transform the loop holds.
    type Fft;

    /// The transform of the crystal `c`.
    fn fft_for(c: &Crystal<Self>) -> Result<Self::Fft>;

    /// The potentials of the density `rho`, the moments `q` and a meta-GGA's `tau`.
    fn local_potential(
        c: &Crystal<Self>,
        fft: &mut Self::Fft,
        rho: &[Self],
        q: &[Complex<Self>],
        tau: Option<&[Self]>,
    ) -> Result<LocalPotential<Self>>;

    /// The energy slots of the density matrices `matrices` and the state `(rho, q, tau)`
    /// ([`energy_on`]).
    fn energy_on(
        c: &Crystal<Self>,
        ranks: Ranks<'_>,
        fft: &mut Self::Fft,
        matrices: &[StoredMatrix<Self>],
        rho: &[Self],
        q: &[Complex<Self>],
        tau: Option<&[Self]>,
    ) -> Result<Energies<Self>>;

    /// `r` (the density part, `c.grid.index.points()` values) multiplied by the Kerker factor in
    /// reciprocal space; `spec` is the mixer's scratch table.
    fn kerker(
        c: &Crystal<Self>,
        fft: &mut Self::Fft,
        spec: &mut Option<Buffer<Complex<Self>>>,
        r: &mut [Complex<Self>],
    ) -> Result<()>;
}

impl Scf for f64 {
    type Fft = Fft3<f64>;

    fn fft_for(c: &Crystal) -> Result<Fft3<f64>> {
        if c.precision == mandacaru_math::storage::Precision::Float32 {
            return Err(mandacaru_math::Error::Unsupported(
                "a float32 crystal is solved on its float32 form (`Crystal::converted::<f32>`), \
                 never on its float64 view"
                    .into(),
            ));
        }
        Fft3::new(&c.context, c.grid.index.shape())
    }

    fn local_potential(
        c: &Crystal,
        fft: &mut Fft3<f64>,
        rho: &[f64],
        q: &[C64],
        tau: Option<&[f64]>,
    ) -> Result<LocalPotential> {
        let terms = fields::exchange_correlation_in(c, fft, rho, tau)?;
        fields::local_potential_in(c, fft, rho, q, terms.potential, terms.kinetic_potential)
    }

    fn energy_on(
        c: &Crystal,
        ranks: Ranks<'_>,
        fft: &mut Fft3<f64>,
        matrices: &[StoredMatrix],
        rho: &[f64],
        q: &[C64],
        tau: Option<&[f64]>,
    ) -> Result<Energies> {
        energy_in(c, ranks, fft, matrices, rho, q, tau)
    }

    fn kerker(
        c: &Crystal,
        fft: &mut Fft3<f64>,
        spec: &mut Option<Buffer<C64>>,
        r: &mut [C64],
    ) -> Result<()> {
        let n = c.grid.index.points();
        let spec = match spec.as_mut() {
            Some(b) if b.as_slice().len() == n => b,
            _ => spec.insert(c.context.allocate::<C64>(n)?),
        };
        spec.as_mut_slice().copy_from_slice(&r[..n]);
        fft.transform(spec.as_mut_slice(), false)?;
        for k in 0..n {
            spec.as_mut_slice()[k] *= c.kerker.as_slice()[k];
        }
        fft.transform(spec.as_mut_slice(), true)?;
        for (k, r) in r.iter_mut().enumerate().take(n) {
            *r = C64::new(spec.as_slice()[k].re, 0.);
        }
        Ok(())
    }
}

impl Scf for f32 {
    type Fft = Fft3<f32>;

    fn fft_for(c: &Crystal<f32>) -> Result<Fft3<f32>> {
        Fft3::<f32>::new(&c.context, c.grid.index.shape())
    }

    fn local_potential(
        c: &Crystal<f32>,
        fft: &mut Fft3<f32>,
        rho: &[f32],
        q: &[C32],
        tau: Option<&[f32]>,
    ) -> Result<LocalPotential<f32>> {
        let terms = fields::exchange_correlation_in(c, fft, rho, tau)?;
        fields::local_potential_in(c, fft, rho, q, terms.potential, terms.kinetic_potential)
    }

    fn energy_on(
        c: &Crystal<f32>,
        ranks: Ranks<'_>,
        fft: &mut Fft3<f32>,
        matrices: &[StoredMatrix<f32>],
        rho: &[f32],
        q: &[C32],
        tau: Option<&[f32]>,
    ) -> Result<Energies<f32>> {
        energy_in(c, ranks, fft, matrices, rho, q, tau)
    }

    fn kerker(
        c: &Crystal<f32>,
        fft: &mut Fft3<f32>,
        spec: &mut Option<Buffer<C32>>,
        r: &mut [C32],
    ) -> Result<()> {
        let n = c.grid.index.points();
        let spec = match spec.as_mut() {
            Some(b) if b.as_slice().len() == n => b,
            _ => spec.insert(c.context.allocate::<C32>(n)?),
        };
        spec.as_mut_slice().copy_from_slice(&r[..n]);
        fft.transform(spec.as_mut_slice(), false)?;
        for k in 0..n {
            spec.as_mut_slice()[k] *= c.kerker.as_slice()[k];
        }
        fft.transform(spec.as_mut_slice(), true)?;
        for (k, r) in r.iter_mut().enumerate().take(n) {
            *r = C32::new(spec.as_slice()[k].re, 0.);
        }
        Ok(())
    }
}
