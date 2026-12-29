//! PAW shell weights for the DFT+U occupation matrix `n = W^T R W`.
//!
//! A state `psi` has the one-center expansion `sum_i phi_i <p_i|psi>` inside the
//! sphere, so its amplitude on the bound all-electron partial wave `chi` of a
//! channel is `sum_i w_i <p_i|psi>` with `w_i = <chi|phi_i>` over the sphere,
//! `chi` normalized to one inside the channel's cutoff radius. With
//! `R = <p|psi><psi|p>` over the shell's projectors, ordered `m` then radial
//! index, the occupation matrix is `n_{mm'} = sum_ij w_i R_{(m,i),(m',j)} w_j`.
//!
//! This is the partial-wave projection of the deleted Python route, kept with its
//! normalization on purpose: the projector basis is not orthonormal and the part
//! of the orbital outside the sphere is not counted, so a filled shell has
//! `n < 1` (Ni 3d 0.951, Gd 4f 0.458). `n` is a sphere-truncated projection, not
//! an electron count. The weights are taken in the basis the projections were
//! built in: `n` does not depend on that choice (`w_raw = B^-1 w_dual` and the
//! raw projections are `B^T` times the dual ones).
use super::{
    invalid,
    onecenter::{Basis, Channel},
};
use crate::pseudize_tables::weighted_overlap;
use mandacaru_math::{spline::simpson, Buffer, Context, Real, Result};
use nalgebra::DMatrix;
use num_complex::Complex;

/// Largest number of partial waves per channel the weights accept.
const MAX_WAVES: usize = 8;

/// Sphere-fraction threshold below which a DFT+U shell emits a warning (`U8-a`).
pub const LOW_SPHERE_FRACTION: f64 = 0.70;

/// Warning message when a Hubbard shell's reference orbital has less than
/// [`LOW_SPHERE_FRACTION`] of its norm inside the PAW augmentation sphere; `None` otherwise.
pub fn low_sphere_fraction_warning(
    symbol: &str,
    shell: char,
    sphere_fraction: Option<f64>,
) -> Option<String> {
    let frac = sphere_fraction?;
    (frac < LOW_SPHERE_FRACTION).then(|| {
        format!(
            "DFT+U shell {symbol} '{shell}' has a low PAW sphere fraction ({frac:.3} < {LOW_SPHERE_FRACTION:.2}): \
             the reference orbital extends significantly beyond the augmentation sphere, so the \
             projected occupation matrix undercounts the shell"
        )
    })
}

/// The geometry a channel's integrals share: the grid points inside the sphere and
/// the reference wave.
struct Reference<'a> {
    inside: usize,
    chi: &'a [f64],
}

/// The reference orbital of a channel: its first partial wave with a positive occupation, or
/// `None` for a channel whose reference atom holds no electron there. The one rule behind
/// [`weights`] and the geometry check of the DFT+U table.
pub fn reference_wave(occupations: &[f64]) -> Option<usize> {
    occupations.iter().position(|f| *f > 0.)
}

fn reference<'a>(
    channel: &'a Channel<'_>,
    r: &[f64],
    occupations: &[f64],
) -> Result<Reference<'a>> {
    let grid = r.len();
    if channel.ae.len() != channel.waves.saturating_mul(grid) {
        return Err(invalid(
            "PAW shell: partial waves, Vanderbilt matrix or occupations do not match the grid \
             (occupations hold one number per partial wave; a library entry that stores only the \
             scalar channel occupation means [occupation, 0, ...])",
        ));
    }
    reference_parts(channel, r, occupations, |i| {
        &channel.ae[i * grid..(i + 1) * grid]
    })
}

fn reference_parts<'a>(
    channel: &Channel<'_>,
    r: &[f64],
    occupations: &[f64],
    wave: impl Fn(usize) -> &'a [f64],
) -> Result<Reference<'a>> {
    let grid = r.len();
    let waves = channel.waves;
    if waves == 0 || waves > MAX_WAVES {
        return Err(invalid(format!(
            "PAW shell: a channel has one to {MAX_WAVES} partial waves, not {waves}"
        )));
    }
    if grid < 2 || r.iter().any(|x| !x.is_finite()) || r.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid(
            "PAW shell: the radial grid must be finite and strictly increasing",
        ));
    }
    if channel.vanderbilt.len() != waves.saturating_mul(waves)
        || occupations.len() != waves
        || (0..waves).any(|i| wave(i).len() != grid)
    {
        return Err(invalid(
            "PAW shell: partial waves, Vanderbilt matrix or occupations do not match the grid \
             (occupations hold one number per partial wave; a library entry that stores only the \
             scalar channel occupation means [occupation, 0, ...])",
        ));
    }
    if occupations.iter().any(|f| !f.is_finite() || *f < 0.) {
        return Err(invalid("PAW shell: occupations must be finite and >= 0"));
    }
    if !channel.r_cut.is_finite() || channel.r_cut <= r[0] {
        return Err(invalid(
            "PAW shell: the cutoff radius must be finite and beyond the first grid point",
        ));
    }
    let inside = r.partition_point(|x| *x <= channel.r_cut);
    if inside < 2 {
        return Err(invalid(
            "PAW shell: fewer than two grid points inside the sphere",
        ));
    }
    // The first occupied wave is the reference orbital. A channel with none has no
    // bound orbital to project on: raise, never substitute wave 0.
    let occupied = reference_wave(occupations).ok_or_else(|| {
        invalid("PAW shell: the channel has no occupied reference wave to project on")
    })?;
    Ok(Reference {
        inside,
        chi: wave(occupied),
    })
}

/// `int chi^2 r^2` over the first `count` grid points, through `scratch`.
fn square_norm(r: &[f64], chi: &[f64], count: usize, scratch: &mut Buffer<f64>) -> Result<f64> {
    let work = &mut scratch.as_mut_slice()[..count];
    for p in 0..count {
        work[p] = chi[p] * chi[p] * (r[p] * r[p]);
    }
    simpson(&r[..count], work)
}

/// The sphere share of the reference orbital, `int_0^{r_c} chi^2 r^2 / int chi^2 r^2`
/// (the second over the whole grid): the largest `n` a filled shell can reach in
/// this projection when the orbital is the dataset's own reference.
pub fn sphere_fraction(
    ctx: &Context,
    channel: &Channel<'_>,
    r: &[f64],
    occupations: &[f64],
) -> Result<f64> {
    let reference = reference(channel, r, occupations)?;
    sphere_fraction_ref(ctx, r, reference)
}

/// Sphere share of the reference orbital directly from a PAW record's channel.
pub fn dataset_sphere_fraction(
    ctx: &Context,
    channel: &super::record::Channel,
    r: &[f64],
) -> Result<f64> {
    let view = Channel {
        l: 0,
        waves: channel.ae_waves.len(),
        ae: &[],
        ps: &[],
        vanderbilt: channel.vanderbilt.data(),
        r_cut: channel.r_cut,
    };
    let reference = reference_parts(&view, r, channel.occupations.data(), |i| {
        channel.ae_waves[i].as_slice()
    })?;
    sphere_fraction_ref(ctx, r, reference)
}

/// Sphere share of the reference orbital from separate wave vectors, vanderbilt matrix and occupations.
pub fn channel_sphere_fraction(
    ctx: &Context,
    waves: &[impl AsRef<[f64]>],
    vanderbilt: &[f64],
    r_cut: f64,
    r: &[f64],
    occupations: &[f64],
) -> Result<f64> {
    channel_sphere_fraction_in::<f64>(ctx, waves, vanderbilt, r_cut, r, occupations)
}

/// [`channel_sphere_fraction`] with the integrals formed in the scalar `R` from the record's
/// numbers, each rounded once (float64: the same operations as before).
pub fn channel_sphere_fraction_in<R: Real>(
    ctx: &Context,
    waves: &[impl AsRef<[f64]>],
    vanderbilt: &[f64],
    r_cut: f64,
    r: &[f64],
    occupations: &[f64],
) -> Result<f64> {
    let view = Channel {
        l: 0,
        waves: waves.len(),
        ae: &[],
        ps: &[],
        vanderbilt,
        r_cut,
    };
    let reference = reference_parts(&view, r, occupations, |i| waves[i].as_ref())?;
    let _ = ctx;
    let (nodes, chi) = (narrow::<R>(r), narrow::<R>(reference.chi));
    let inner = square_norm_in(&nodes, &chi, reference.inside)?;
    let full = square_norm_in(&nodes, &chi, r.len())?;
    if !(inner > R::ZERO && full > R::ZERO) {
        return Err(invalid(
            "PAW shell: the reference wave has no norm inside the sphere",
        ));
    }
    Ok((inner / full).report())
}

fn narrow<R: Real>(values: &[f64]) -> Vec<R> {
    values.iter().map(|v| R::constant(*v)).collect()
}

/// [`square_norm`] in the scalar `R`.
fn square_norm_in<R: Real>(r: &[R], chi: &[R], count: usize) -> Result<R> {
    let work: Vec<R> = (0..count)
        .map(|p| chi[p] * chi[p] * (r[p] * r[p]))
        .collect();
    simpson(&r[..count], &work)
}

fn sphere_fraction_ref(ctx: &Context, r: &[f64], reference: Reference<'_>) -> Result<f64> {
    let mut scratch = ctx.allocate::<f64>(r.len())?;
    let inner = square_norm(r, reference.chi, reference.inside, &mut scratch)?;
    let full = square_norm(r, reference.chi, r.len(), &mut scratch)?;
    if !(inner > 0. && full > 0.) {
        return Err(invalid(
            "PAW shell: the reference wave has no norm inside the sphere",
        ));
    }
    Ok(inner / full)
}

/// Electrons of the reference atom in the channel, the sum of its occupations: the shell's
/// starting electron count in the DFT+U seed.
pub fn reference_electrons(occupations: &[f64]) -> Result<f64> {
    if occupations.iter().any(|f| !f.is_finite() || *f < 0.) {
        return Err(invalid("PAW shell: occupations must be finite and >= 0"));
    }
    Ok(occupations.iter().sum())
}

/// `w_i = <chi|phi_i>` over the augmentation sphere, one weight per projector `i` of
/// the channel in the projector `basis`, with `chi` the first occupied all-electron
/// partial wave normalized to one inside `r_cut`.
///
/// `occupations` are the channel's reference occupations (one per partial wave); the
/// first positive one marks the reference orbital. A library entry that stores only the
/// scalar channel occupation (lda-sr Nd and Eu 4f and 6s, seven lda-fr channels) has the list
/// `[occupation, 0, ...]`: the library reader pads it so, the caller passes the padded list, and the reference is wave 0 as it was
/// in the old Python. A channel with no occupied wave at all (27 d and f channels of lda-sr and 10 of
/// lda-fr, the unoccupied shells, for example Ba 5d) raises; the old Python took wave 0
/// silently there, which is a scattering wave and would define a different shell.
///
/// `channel.ps` is not read. The raw-basis waves `phi^raw_i = sum_k (B^-1)_{ik} phi_k`
/// are formed one at a time in a single grid-sized buffer from `ctx`.
pub fn weights(
    ctx: &Context,
    channel: &Channel<'_>,
    r: &[f64],
    occupations: &[f64],
    basis: Basis,
) -> Result<Vec<f64>> {
    let reference = reference(channel, r, occupations)?;
    let grid = r.len();
    weights_parts(ctx, channel, r, reference, basis, |i| {
        &channel.ae[i * grid..(i + 1) * grid]
    })
}

/// Shell weights directly from a PAW record's separately owned radial waves.
/// This borrows the dataset tables and does not flatten or duplicate them.
pub fn dataset_weights(
    ctx: &Context,
    channel: &super::record::Channel,
    r: &[f64],
    basis: Basis,
) -> Result<Vec<f64>> {
    let view = Channel {
        l: 0,
        waves: channel.ae_waves.len(),
        ae: &[],
        ps: &[],
        vanderbilt: channel.vanderbilt.data(),
        r_cut: channel.r_cut,
    };
    let wave = |i: usize| channel.ae_waves[i].as_slice();
    let reference = reference_parts(&view, r, channel.occupations.data(), wave)?;
    weights_parts(ctx, &view, r, reference, basis, wave)
}

/// `G_ij = int_0^{r_c} R_i R_j r^2 dr`: the all-electron radial overlap of the partial waves of a
/// channel inside its augmentation sphere (`r_c` the channel's cutoff radius, the same sphere
/// `sphere_fraction` and `dataset_weights` integrate over). With the projections `c_i = <p_i|psi>`
/// of a state on one `m` of the channel, `sum_ij conj(c_i) G_ij c_j` is the charge of the state
/// inside the sphere in that channel. Borrows the dataset tables; the result is `waves x waves`.
pub fn dataset_sphere_overlap(channel: &super::record::Channel, r: &[f64]) -> Result<DMatrix<f64>> {
    let waves = channel.ae_waves.len();
    let inside = r.partition_point(|x| *x <= channel.r_cut);
    if waves == 0
        || inside < 2
        || channel
            .ae_waves
            .iter()
            .any(|w| w.as_slice().len() != r.len())
    {
        return Err(invalid(
            "PAW shell: the partial waves and the radial grid do not describe a sphere",
        ));
    }
    let mut out = DMatrix::zeros(waves, waves);
    for i in 0..waves {
        for j in i..waves {
            let value = weighted_overlap(
                &r[..inside],
                &channel.ae_waves[i].as_slice()[..inside],
                &channel.ae_waves[j].as_slice()[..inside],
            )?;
            out[(i, j)] = value;
            out[(j, i)] = value;
        }
    }
    Ok(out)
}

/// Shell weights from separate wave vectors, vanderbilt matrix and occupations.
pub fn channel_weights(
    ctx: &Context,
    waves: &[impl AsRef<[f64]>],
    vanderbilt: &[f64],
    r_cut: f64,
    r: &[f64],
    occupations: &[f64],
    basis: Basis,
) -> Result<Vec<f64>> {
    channel_weights_in::<f64>(ctx, waves, vanderbilt, r_cut, r, occupations, basis)
}

/// [`channel_weights`] with the quadratures and the projector basis change formed in the scalar
/// `R` from the record's numbers, each rounded once, and the weights stored widened (float64:
/// the same operations as before).
pub fn channel_weights_in<R: Real>(
    ctx: &Context,
    waves: &[impl AsRef<[f64]>],
    vanderbilt: &[f64],
    r_cut: f64,
    r: &[f64],
    occupations: &[f64],
    basis: Basis,
) -> Result<Vec<f64>> {
    let view = Channel {
        l: 0,
        waves: waves.len(),
        ae: &[],
        ps: &[],
        vanderbilt,
        r_cut,
    };
    let reference = reference_parts(&view, r, occupations, |i| waves[i].as_ref())?;
    let _ = ctx;
    let count = reference.inside;
    if vanderbilt.iter().any(|x| !x.is_finite()) {
        return Err(invalid("PAW shell: the Vanderbilt matrix is not finite"));
    }
    let transform = match basis {
        Basis::Dual => None,
        Basis::Raw => Some(
            DMatrix::from_row_slice(view.waves, view.waves, &narrow::<R>(vanderbilt))
                .try_inverse()
                .ok_or_else(|| invalid("the Vanderbilt matrix is singular"))?,
        ),
    };
    if transform
        .as_ref()
        .is_some_and(|t| t.iter().any(|x| !x.is_finite_value()))
    {
        return Err(invalid(
            "PAW shell: the projector basis change is not finite",
        ));
    }
    let nodes = narrow::<R>(&r[..count]);
    let chi = narrow::<R>(&reference.chi[..count]);
    let stored: Vec<Vec<R>> = waves
        .iter()
        .map(|w| narrow::<R>(&w.as_ref()[..count]))
        .collect();
    let norm = square_norm_in(&nodes, &chi, count)?;
    if !(norm > R::ZERO) {
        return Err(invalid(format!(
            "PAW shell: the channel has no bound partial wave to project on (norm {:e})",
            norm.report()
        )));
    }
    let root = norm.root();
    let mut out = Vec::new();
    out.try_reserve_exact(view.waves)
        .map_err(|_| mandacaru_math::Error::Allocation)?;
    for i in 0..view.waves {
        let work: Vec<R> = (0..count)
            .map(|p| {
                let wave = match &transform {
                    None => stored[i][p],
                    Some(t) => (0..view.waves).fold(R::ZERO, |s, k| s + t[(i, k)] * stored[k][p]),
                };
                chi[p] * wave * (nodes[p] * nodes[p])
            })
            .collect();
        out.push((simpson(&nodes, &work)? / root).report());
    }
    Ok(out)
}

fn weights_parts<'a>(
    ctx: &Context,
    channel: &Channel<'_>,
    r: &[f64],
    reference: Reference<'a>,
    basis: Basis,
    wave: impl Fn(usize) -> &'a [f64],
) -> Result<Vec<f64>> {
    let count = reference.inside;
    if channel.vanderbilt.iter().any(|x| !x.is_finite()) {
        return Err(invalid("PAW shell: the Vanderbilt matrix is not finite"));
    }
    let transform = channel.transform(basis)?;
    if transform
        .as_ref()
        .is_some_and(|t| t.iter().any(|x| !x.is_finite()))
    {
        return Err(invalid(
            "PAW shell: the projector basis change is not finite",
        ));
    }
    let mut scratch = ctx.allocate::<f64>(count)?;
    let norm = square_norm(r, reference.chi, count, &mut scratch)?;
    if !(norm > 0.) {
        return Err(invalid(format!(
            "PAW shell: the channel has no bound partial wave to project on (norm {norm:e})"
        )));
    }
    let root = norm.sqrt();
    let mut out = Vec::new();
    out.try_reserve_exact(channel.waves)
        .map_err(|_| mandacaru_math::Error::Allocation)?;
    for i in 0..channel.waves {
        let work = scratch.as_mut_slice();
        for p in 0..count {
            let wave = match &transform {
                None => wave(i)[p],
                Some(t) => (0..channel.waves).fold(0., |s, k| s + t[(i, k)] * wave(k)[p]),
            };
            work[p] = reference.chi[p] * wave * (r[p] * r[p]);
        }
        out.push(simpson(&r[..count], &work[..count])? / root);
    }
    Ok(out)
}

/// `n = W^T R W` of one shell. `projected` is the `(2l+1)p x (2l+1)p` matrix
/// `R = <p|psi><psi|p>` over the shell's projectors ordered `m` (from `-l` to `l`)
/// and then radial index, `p = weights.len()`; the result is the `(2l+1) x (2l+1)`
/// Hermitian occupation matrix (the caller halves `R` for a restricted run). The output
/// is `(2l+1)^2` complex numbers, at most `17^2 * 16` bytes = 4.6 KB for `l <= MAX_L = 8`; it is
/// small, bounded and returned to the caller, so it is not charged to a `Context`.
pub fn occupation<R: Real>(
    l: usize,
    weights: &[f64],
    projected: &DMatrix<Complex<R>>,
) -> Result<DMatrix<Complex<R>>> {
    let p = weights.len();
    let m = 2 * l + 1;
    let max_l = mandacaru_models::atom::MAX_L;
    if p == 0 || p > MAX_WAVES || l > max_l || weights.iter().any(|w| !w.is_finite()) {
        return Err(invalid(format!(
            "PAW shell: the weights must be one to eight finite numbers and l <= {max_l}"
        )));
    }
    if projected.nrows() != m * p || projected.ncols() != m * p {
        return Err(invalid(format!(
            "PAW shell: R is {} x {}, expected {} x {} for l = {l} with {p} radial projectors",
            projected.nrows(),
            projected.ncols(),
            m * p,
            m * p
        )));
    }
    if projected
        .iter()
        .any(|x| !x.re.is_finite_value() || !x.im.is_finite_value())
    {
        return Err(invalid("PAW shell: R is not finite"));
    }
    // The weights are a table of the dataset (float64): the product of two is rounded once.
    Ok(DMatrix::from_fn(m, m, |a, b| {
        let mut sum = Complex::new(R::ZERO, R::ZERO);
        for i in 0..p {
            for j in 0..p {
                sum += projected[(a * p + i, b * p + j)] * R::constant(weights[i] * weights[j]);
            }
        }
        sum
    }))
}

/// Minimum eigenvalue of a Hubbard shell's overlap Gram matrix `M = q_raw^dagger S^-1 q_raw`.
const METRIC_FLOOR: f64 = 1e-10;

/// Eigendecomposition and Löwdin factors of a real symmetric Hubbard shell Gram matrix
/// `M = q_raw^T S^-1 q_raw` (`(2l+1) x (2l+1)`), together with the exact Fréchet derivative of
/// `M^{-1/2}`.
#[derive(Clone, Debug)]
pub struct RealOrthonormalMetric {
    pub sqrt: DMatrix<f64>,
    pub inv_sqrt: DMatrix<f64>,
    pub eigenvectors: DMatrix<f64>,
    pub eigenvalues: Vec<f64>,
}

impl RealOrthonormalMetric {
    /// Builds `M^{1/2}` and `M^{-1/2}` from the `(2l+1) x (2l+1)` real symmetric Gram matrix `gram`.
    pub fn from_gram(gram: &DMatrix<f64>) -> Result<Self> {
        Self::from_gram_in::<f64>(gram)
    }

    /// [`Self::from_gram`] of a Gram matrix of the scalar `R`: the symmetrization, the
    /// eigenproblem, the square roots and the products are `R`'s, the singularity floor is
    /// [`METRIC_FLOOR`] as entered at float64 and sixteen roundings of the Gram matrix at float32,
    /// and the factors are kept as the exact float64 widenings of the `R` values (the derivative
    /// engine that reads them is float64). At `f64` the same operations as `from_gram`.
    pub fn from_gram_in<R: Real>(gram: &DMatrix<R>) -> Result<Self> {
        let p = gram.nrows();
        if p == 0 || gram.ncols() != p || gram.iter().any(|x| !x.is_finite_value()) {
            return Err(invalid(
                "PAW shell: Hubbard Gram matrix must be square and finite",
            ));
        }
        let sym = (gram + gram.transpose()) * R::constant(0.5);
        let (values, vectors) = mandacaru_math::linalg::real_eigen(sym)?;
        let floor = mandacaru_math::raised_tolerance::<R>(METRIC_FLOOR, 16);
        if values.iter().any(|&v| !v.is_finite_value() || v <= floor) {
            return Err(invalid(format!(
                "PAW shell: Hubbard orthonormal projector Gram matrix is singular \
                 (min eigenvalue {:e})",
                values.first().map_or(0.0, |v| v.report())
            )));
        }
        let sqrt_diag = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            p,
            values.iter().map(|v| v.root()),
        ));
        let inv_sqrt_diag = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            p,
            values.iter().map(|v| R::ONE / v.root()),
        ));
        let sqrt = &vectors * sqrt_diag * vectors.transpose();
        let inv_sqrt = &vectors * inv_sqrt_diag * vectors.transpose();
        let widen = |m: &DMatrix<R>| m.map(|v| v.report());
        Ok(Self {
            sqrt: widen(&sqrt),
            inv_sqrt: widen(&inv_sqrt),
            eigenvectors: widen(&vectors),
            eigenvalues: values.iter().map(|v| v.report()).collect(),
        })
    }

    /// Exact self-adjoint Fréchet derivative kernel `K = L_M(B)` such that for any symmetric
    /// perturbation `dM`, `tr[B d(M^{-1/2})] = -tr[K dM]`:
    /// `K = U [ (U^T B U)_{ab} / (sqrt(lam_a) sqrt(lam_b) (sqrt(lam_a) + sqrt(lam_b))) ] U^T`.
    pub fn frechet_inv_sqrt(&self, b: &DMatrix<f64>) -> DMatrix<f64> {
        self.frechet_inv_sqrt_in::<f64>(b)
    }

    /// [`Self::frechet_inv_sqrt`] in the scalar `R` (the stored factors, rounded once); at `f64`
    /// it is that function.
    pub fn frechet_inv_sqrt_in<R: Real>(&self, b: &DMatrix<R>) -> DMatrix<R> {
        let p = self.eigenvalues.len();
        let u = self.eigenvectors.map(R::constant);
        let rot = u.transpose() * b * &u;
        let s: Vec<R> = self
            .eigenvalues
            .iter()
            .map(|&v| R::constant(v).root())
            .collect();
        let scaled = DMatrix::from_fn(p, p, |a, b_idx| {
            rot[(a, b_idx)] / (s[a] * s[b_idx] * (s[a] + s[b_idx]))
        });
        let k = &u * scaled * u.transpose();
        (&k + k.transpose()) * R::constant(0.5)
    }
}

/// Eigendecomposition and Löwdin factors of a complex Hermitian Hubbard shell Gram matrix
/// `M = q_raw^dagger S^-1 q_raw` (`(2l+1) x (2l+1)`), together with the exact Fréchet derivative
/// of `M^{-1/2}`.
#[derive(Clone, Debug)]
pub struct OrthonormalMetric<R: Real = f64> {
    pub sqrt: DMatrix<Complex<R>>,
    pub inv_sqrt: DMatrix<Complex<R>>,
    pub eigenvectors: DMatrix<Complex<R>>,
    pub eigenvalues: Vec<R>,
}

impl<R: Real> OrthonormalMetric<R> {
    /// Builds `M^{1/2}` and `M^{-1/2}` from the `(2l+1) x (2l+1)` Hermitian Gram matrix `gram`.
    /// The singularity floor is [`METRIC_FLOOR`] as entered at float64 and sixteen roundings of
    /// the Gram matrix at float32.
    pub fn from_gram(gram: &DMatrix<Complex<R>>) -> Result<Self> {
        let p = gram.nrows();
        if p == 0
            || gram.ncols() != p
            || gram
                .iter()
                .any(|x| !x.re.is_finite_value() || !x.im.is_finite_value())
        {
            return Err(invalid(
                "PAW shell: Hubbard Gram matrix must be square and finite",
            ));
        }
        let herm = (gram + gram.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
        let (values, vectors) = mandacaru_math::linalg::eigen(herm)?;
        let floor = mandacaru_math::raised_tolerance::<R>(METRIC_FLOOR, 16);
        if values.iter().any(|&v| !v.is_finite_value() || v <= floor) {
            return Err(invalid(format!(
                "PAW shell: Hubbard orthonormal projector Gram matrix is singular \
                 (min eigenvalue {:e})",
                values.first().map_or(0.0, |v| v.report())
            )));
        }
        let sqrt_diag = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            p,
            values
                .iter()
                .map(|v| Complex::new(nalgebra::ComplexField::sqrt(*v), R::ZERO)),
        ));
        let inv_sqrt_diag = DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
            p,
            values
                .iter()
                .map(|v| Complex::new(R::ONE / nalgebra::ComplexField::sqrt(*v), R::ZERO)),
        ));
        let sqrt = &vectors * sqrt_diag * vectors.adjoint();
        let inv_sqrt = &vectors * inv_sqrt_diag * vectors.adjoint();
        Ok(Self {
            sqrt,
            inv_sqrt,
            eigenvectors: vectors,
            eigenvalues: values,
        })
    }

    /// Exact self-adjoint Fréchet derivative kernel `K = L_M(B)` such that for any Hermitian
    /// perturbation `dM`, `tr[B d(M^{-1/2})] = -tr[K dM]`:
    /// `K = U [ (U^dagger B U)_{ab} / (sqrt(lam_a) sqrt(lam_b) (sqrt(lam_a) + sqrt(lam_b))) ] U^dagger`.
    pub fn frechet_inv_sqrt(&self, b: &DMatrix<Complex<R>>) -> DMatrix<Complex<R>> {
        let p = self.eigenvalues.len();
        let u = &self.eigenvectors;
        let rot = u.adjoint() * b * u;
        let s: Vec<R> = self
            .eigenvalues
            .iter()
            .map(|v| nalgebra::ComplexField::sqrt(*v))
            .collect();
        let scaled = DMatrix::from_fn(p, p, |a, b_idx| {
            let denominator = s[a] * s[b_idx] * (s[a] + s[b_idx]);
            Complex::new(
                rot[(a, b_idx)].re / denominator,
                rot[(a, b_idx)].im / denominator,
            )
        });
        let k = u * scaled * u.adjoint();
        (&k + k.adjoint()) * Complex::new(R::constant(0.5), R::ZERO)
    }
}

#[cfg(test)]
mod metric_tests {
    use super::*;
    use num_complex::Complex64;

    #[test]
    fn real_and_complex_frechet_inv_sqrt_match_finite_difference() {
        let m = DMatrix::from_row_slice(3, 3, &[1.4, 0.25, -0.1, 0.25, 0.9, 0.15, -0.1, 0.15, 1.2]);
        let dm = DMatrix::from_row_slice(
            3,
            3,
            &[0.12, -0.08, 0.05, -0.08, -0.07, 0.11, 0.05, 0.11, 0.09],
        );
        let b = DMatrix::from_row_slice(3, 3, &[0.7, 0.2, -0.3, 0.2, -0.4, 0.5, -0.3, 0.5, 0.8]);
        let metric = RealOrthonormalMetric::from_gram(&m).unwrap();
        let prod = &metric.inv_sqrt * &m * &metric.inv_sqrt;
        assert!((&prod - DMatrix::identity(3, 3)).amax() < 1e-13);

        let k = metric.frechet_inv_sqrt(&b);
        let analytic = -(&k * &dm).trace();
        let h = 5e-6;
        let mp = RealOrthonormalMetric::from_gram(&(&m + &dm * h)).unwrap();
        let mm = RealOrthonormalMetric::from_gram(&(&m - &dm * h)).unwrap();
        let fd = ((&b * (&mp.inv_sqrt - &mm.inv_sqrt)) / (2.0 * h)).trace();
        assert!(
            (analytic - fd).abs() < 1e-9,
            "real frechet_inv_sqrt: analytic {analytic:.12e} vs fd {fd:.12e}"
        );

        let mc = DMatrix::from_row_slice(
            3,
            3,
            &[
                Complex64::new(1.4, 0.0),
                Complex64::new(0.25, 0.12),
                Complex64::new(-0.1, -0.07),
                Complex64::new(0.25, -0.12),
                Complex64::new(0.9, 0.0),
                Complex64::new(0.15, 0.09),
                Complex64::new(-0.1, 0.07),
                Complex64::new(0.15, -0.09),
                Complex64::new(1.2, 0.0),
            ],
        );
        let dmc = DMatrix::from_row_slice(
            3,
            3,
            &[
                Complex64::new(0.12, 0.0),
                Complex64::new(-0.08, 0.04),
                Complex64::new(0.05, -0.03),
                Complex64::new(-0.08, -0.04),
                Complex64::new(-0.07, 0.0),
                Complex64::new(0.11, 0.06),
                Complex64::new(0.05, 0.03),
                Complex64::new(0.11, -0.06),
                Complex64::new(0.09, 0.0),
            ],
        );
        let bc = DMatrix::from_row_slice(
            3,
            3,
            &[
                Complex64::new(0.7, 0.0),
                Complex64::new(0.2, -0.15),
                Complex64::new(-0.3, 0.1),
                Complex64::new(0.2, 0.15),
                Complex64::new(-0.4, 0.0),
                Complex64::new(0.5, -0.2),
                Complex64::new(-0.3, -0.1),
                Complex64::new(0.5, 0.2),
                Complex64::new(0.8, 0.0),
            ],
        );
        let cm = OrthonormalMetric::from_gram(&mc).unwrap();
        let cprod = &cm.inv_sqrt * &mc * &cm.inv_sqrt;
        assert!((&cprod - DMatrix::identity(3, 3)).camax() < 1e-13);
        let ck = cm.frechet_inv_sqrt(&bc);
        let canalytic = -(&ck * &dmc).trace().re;
        let cmp = OrthonormalMetric::from_gram(&(&mc + &dmc * Complex64::new(h, 0.0))).unwrap();
        let cmm = OrthonormalMetric::from_gram(&(&mc - &dmc * Complex64::new(h, 0.0))).unwrap();
        let cfd = ((&bc * (&cmp.inv_sqrt - &cmm.inv_sqrt)) / Complex64::new(2.0 * h, 0.0))
            .trace()
            .re;
        assert!(
            (canalytic - cfd).abs() < 1e-9,
            "complex frechet_inv_sqrt: analytic {canalytic:.12e} vs fd {cfd:.12e}"
        );
    }
}
