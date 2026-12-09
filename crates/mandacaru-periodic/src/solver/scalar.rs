//! What the self-consistent loop needs of its scalar beyond [`PeriodicReal`]: the FFT it holds,
//! the local potential and energy built on it, and the Kerker smoothing of the mixer. `f64` keeps
//! the [`GridFft`] it has always held (a float32 request on a float64 crystal runs the grid
//! transforms in the float32 twin, until the entry switch removes that route); `f32` holds the
//! float32 transform itself.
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
    /// reciprocal space; `spec` and `spec32` are the mixer's scratch tables.
    fn kerker(
        c: &Crystal<Self>,
        fft: &mut Self::Fft,
        spec: &mut Option<Buffer<Complex<Self>>>,
        spec32: &mut Option<Buffer<C32>>,
        r: &mut [Complex<Self>],
    ) -> Result<()>;
}

impl Scf for f64 {
    type Fft = GridFft;

    fn fft_for(c: &Crystal) -> Result<GridFft> {
        GridFft::for_crystal(c)
    }

    fn local_potential(
        c: &Crystal,
        fft: &mut GridFft,
        rho: &[f64],
        q: &[C64],
        tau: Option<&[f64]>,
    ) -> Result<LocalPotential> {
        local_potential(c, fft, rho, q, tau)
    }

    fn energy_on(
        c: &Crystal,
        ranks: Ranks<'_>,
        fft: &mut GridFft,
        matrices: &[StoredMatrix],
        rho: &[f64],
        q: &[C64],
        tau: Option<&[f64]>,
    ) -> Result<Energies> {
        energy_on(c, ranks, fft, matrices, rho, q, tau)
    }

    fn kerker(
        c: &Crystal,
        fft: &mut GridFft,
        spec: &mut Option<Buffer<C64>>,
        spec32: &mut Option<Buffer<C32>>,
        r: &mut [C64],
    ) -> Result<()> {
        let n = c.grid.index.points();
        match fft {
            GridFft::Float64(fft) => {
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
            }
            GridFft::Float32(fft) => {
                let spec = match spec32.as_mut() {
                    Some(b) if b.as_slice().len() == n => b,
                    _ => spec32.insert(c.context.allocate::<C32>(n)?),
                };
                for (dst, &src) in spec.as_mut_slice().iter_mut().zip(&r[..n]) {
                    *dst = C32::new(src.re as f32, src.im as f32);
                }
                fft.transform(spec.as_mut_slice(), false)?;
                for k in 0..n {
                    spec.as_mut_slice()[k] *= c.kerker.as_slice()[k] as f32;
                }
                fft.transform(spec.as_mut_slice(), true)?;
                for (k, r) in r.iter_mut().enumerate().take(n) {
                    *r = C64::new(f64::from(spec.as_slice()[k].re), 0.);
                }
            }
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
        _spec32: &mut Option<Buffer<C32>>,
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
