//! Model-free algebra of Bloch-state links `M(k, k') = <u_k|u_k'>` between band groups.
//!
//! Nothing here knows where a link came from: a crystal's PAW overlaps and a lattice model's
//! eigenvectors go through the same functions, which is how the tests pin the conventions.
//!
//! Conventions (`A = i <u|grad_k u>`, so `arg det M(k, k + dk) = -A.dk` to first order):
//! - Berry phase of a closed string: `gamma = -sum_s arg det U(k_s, k_{s+1})`, in (-pi, pi].
//! - Wilson loop `W = prod_s U(k_s, k_{s+1})` in string order; its eigenvalues `e^{i theta_n}`
//!   ([`unitary_spectrum`])
//!   give the Wannier charge centers `x_n = -theta_n / 2 pi` in [0, 1), summing to
//!   `gamma / 2 pi` modulo 1.
//! - Plaquette flux `phi = -arg[u_a(k) u_b(k + a) conj(u_a(k + b)) conj(u_b(k))]` of the link
//!   determinants, in (-pi, pi]: the lattice field strength of Fukui, Hatsugai and Suzuki, whose
//!   sum over a closed plane is `2 pi C`.
//!
//! `U` is the polar (unitary) part of a link, `U V^+` of its SVD `M = U S V^+`: it has the phase of
//! `det M` and unit modulus, so a long product neither underflows nor overflows.
use crate::invalid;
use mandacaru_math::linalg::eigen;
use mandacaru_math::{raised_tolerance, running_sum, Real, Result};
use nalgebra::{ComplexField, DMatrix};
use num_complex::Complex;
use std::f64::consts::PI;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// The tolerances of this algebra, entered at float64 and raised to the rounding of the
/// arithmetic at another precision ([`raised_tolerance`]): a unitarity of a product of links, a
/// unit modulus, the agreement of a spectrum with its trace and determinant, an integer flux.
struct Gates<R: Real> {
    /// The most `|W^+ W - 1|` of a Wilson loop (per band).
    unitary: R,
    /// The most a eigenvalue of the unitary spectrum is from unit modulus, a trace from the sum of
    /// its spectrum (per band) and a phase from the phase of the determinant.
    spectrum: R,
    /// Two eigenvalues of `H + alpha K` this close are one cluster.
    cluster: R,
    /// A block of a cluster this far from a scalar is split.
    anisotropic: R,
    /// A link determinant this far from unit modulus is not one.
    modulus: R,
    /// The sum of the fluxes of a closed plane this far from an integer is not a Chern number.
    integer: R,
}

impl<R: Real> Gates<R> {
    fn new() -> Self {
        Self {
            unitary: raised_tolerance::<R>(1e-8, UNITS),
            spectrum: raised_tolerance::<R>(1e-8, UNITS),
            cluster: raised_tolerance::<R>(1e-9, UNITS),
            anisotropic: raised_tolerance::<R>(1e-10, UNITS),
            modulus: raised_tolerance::<R>(1e-8, UNITS),
            integer: raised_tolerance::<R>(1e-6, 8 * UNITS),
        }
    }
}

/// Rounding units a gate of these checks allows at a precision whose rounding exceeds the float64
/// value entered (a product of a few dozen links, a sum over a plane).
const UNITS: u32 = 64;

fn pi<R: Real>() -> R {
    R::constant(PI)
}

/// `angle` on (-pi, pi].
pub fn wrap<R: Real>(angle: R) -> R {
    pi::<R>() - (pi::<R>() - angle).rem_euclid(R::constant(2. * PI))
}

fn check<R: Real>(link: &Matrix<R>) -> Result<()> {
    if link.nrows() == 0
        || link.nrows() != link.ncols()
        || link
            .iter()
            .any(|v| !v.re.is_finite_value() || !v.im.is_finite_value())
    {
        return Err(invalid(
            "a Berry link must be a nonempty square matrix of finite values",
        ));
    }
    Ok(())
}

fn tolerance_ok<R: Real>(tolerance: R) -> Result<()> {
    if !tolerance.is_finite_value() || tolerance <= R::ZERO || tolerance >= R::ONE {
        return Err(invalid("a link tolerance must lie in (0, 1)"));
    }
    Ok(())
}

/// The polar part `U V^+` of `link` and its smallest singular value.
pub fn unitarize<R: Real>(link: &Matrix<R>) -> Result<(Matrix<R>, R)> {
    check(link)?;
    let svd = link.clone().svd(true, true);
    let smallest = svd.singular_values.min();
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return Err(invalid("the singular value decomposition of a link failed"));
    };
    Ok((u * v_t, smallest))
}

/// `det U` of the polar part of `link` (unit modulus) and the smallest singular value of `link`;
/// a link below `tolerance` raises: the overlap of the two band spaces is (nearly) singular, so its
/// phase is undefined.
pub fn link_phase<R: Real>(link: &Matrix<R>, tolerance: R) -> Result<(Complex<R>, R)> {
    tolerance_ok(tolerance)?;
    let (unitary, smallest) = unitarize(link)?;
    if !smallest.is_finite_value() || smallest < tolerance {
        return Err(invalid(format!(
            "singular occupied-space link (smallest singular value {:.3e}): the Berry \
             phase is undefined; refine the k mesh or check that the bands are isolated",
            smallest.report()
        )));
    }
    let det = unitary.lu().determinant();
    Ok((det.unscale(det.modulus()), smallest))
}

fn same_size<R: Real>(links: &[Matrix<R>]) -> Result<usize> {
    let n = links
        .first()
        .ok_or_else(|| invalid("a closed string needs at least one link"))?
        .nrows();
    for link in links {
        check(link)?;
        if link.nrows() != n {
            return Err(invalid(
                "the links of one string must share their band count",
            ));
        }
    }
    Ok(n)
}

/// Berry phase `-sum arg det U` of a closed string of links, on (-pi, pi], and the smallest
/// singular value of its links.
pub fn string_phase<R: Real>(links: &[Matrix<R>], tolerance: R) -> Result<(R, R)> {
    same_size(links)?;
    let mut phase = R::ZERO;
    let mut smallest = R::constant(f64::INFINITY);
    for link in links {
        let (det, s) = link_phase(link, tolerance)?;
        phase -= det.argument();
        smallest = if s < smallest { s } else { smallest };
    }
    Ok((wrap(phase), smallest))
}

/// The Wannier charge centers `-theta_n / 2 pi` in [0, 1), ascending, of the Wilson loop of a
/// closed string: the eigenphases of the product of the unitarized links, in string order.
pub fn wannier_centers<R: Real>(links: &[Matrix<R>], tolerance: R) -> Result<Vec<R>> {
    let n = same_size(links)?;
    let mut loop_matrix = Matrix::<R>::identity(n, n);
    for link in links {
        link_phase(link, tolerance)?;
        loop_matrix *= unitarize(link)?.0;
    }
    let values = unitary_spectrum(&loop_matrix)?;
    let one = R::ONE;
    let mut centers: Vec<R> = values
        .iter()
        .map(|v| (-v.argument() / R::constant(2. * PI)).rem_euclid(one))
        .map(|x| if x >= one { R::ZERO } else { x })
        .collect();
    centers.sort_by(|a, b| a.total_order(*b));
    Ok(centers)
}

/// The eigenvalues of a unitary matrix by Hermitian eigensolves only: `W` is normal, so
/// `H = (W + W^+)/2` and `K = (W - W^+)/(2i)` commute. The eigenvectors of `H + alpha K` (alpha
/// irrational) are eigenvectors of `W` except inside a cluster of equal `H + alpha K` eigenvalues,
/// which the `K` block of that cluster splits. Each value is `v^+ W v`, checked for unit modulus,
/// and the spectrum against `tr W` and `det W`. (A complex Schur form need not converge on the
/// exactly degenerate spectra of flat bands.)
pub fn unitary_spectrum<R: Real>(w: &Matrix<R>) -> Result<Vec<Complex<R>>> {
    check(w)?;
    let gates = Gates::<R>::new();
    let n = w.nrows();
    let nb = R::constant(n as f64);
    let c = |re: f64, im: f64| Complex::new(R::constant(re), R::constant(im));
    if (w.adjoint() * w - Matrix::<R>::identity(n, n)).norm() > gates.unitary * nb {
        return Err(invalid("a Wilson loop must be unitary"));
    }
    let h = (w + w.adjoint()) * c(0.5, 0.);
    let k = (w - w.adjoint()) * c(0., -0.5);
    let alpha = c(0.577_215_664_901_532_9, 0.);
    let (values, vectors) = eigen(&h + &k * alpha)?;
    let mut basis = Matrix::<R>::zeros(n, n);
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && values[end] - values[end - 1] < gates.cluster {
            end += 1;
        }
        let block = vectors.columns(start, end - start).into_owned();
        let m = end - start;
        let projected = block.adjoint() * &k * &block;
        let mean = projected.trace() / c(m as f64, 0.);
        // A scalar block is a degenerate eigenvalue of W: every vector of the cluster is an
        // eigenvector, and a split would only diagonalize rounding noise.
        let anisotropic = (&projected - Matrix::<R>::identity(m, m) * mean).norm();
        let split = if m > 1 && anisotropic > gates.anisotropic {
            let (_, rotation) = eigen(projected)?;
            &block * rotation
        } else {
            block
        };
        basis.columns_mut(start, end - start).copy_from(&split);
        start = end;
    }
    let spectrum: Vec<Complex<R>> = (0..n)
        .map(|i| (basis.column(i).adjoint() * w * basis.column(i))[(0, 0)])
        .collect();
    let sum = spectrum
        .iter()
        .fold(Complex::new(R::ZERO, R::ZERO), |p, v| p + v);
    let product = spectrum.iter().fold(c(1., 0.), |p, v| p * v);
    let det = w.clone().lu().determinant();
    if spectrum
        .iter()
        .any(|v| (v.modulus() - R::ONE).mag() > gates.spectrum)
        || (sum - w.trace()).modulus() > gates.spectrum * nb
        || wrap(product.argument() - det.argument()).mag() > gates.spectrum
    {
        return Err(invalid(
            "the Wilson-loop eigenvalues are not a unit-modulus spectrum of its trace and \
             determinant",
        ));
    }
    Ok(spectrum)
}

/// The flux `-arg[u_a(k) u_b(k + a) conj(u_a(k + b)) conj(u_b(k))]` of one plaquette, on
/// (-pi, pi], from the unit-modulus link determinants around it.
pub fn plaquette_flux<R: Real>(
    a: Complex<R>,
    b_shifted: Complex<R>,
    a_shifted: Complex<R>,
    b: Complex<R>,
) -> R {
    -(a * b_shifted * a_shifted.conjugate() * b.conjugate()).argument()
}

/// A plaquette flux above this (radians) raises: near pi the lattice aliases and the Chern
/// number would be a wrong integer without any sign of it.
pub const ALIASING: f64 = 0.75 * PI;

/// The lattice field strength of a periodic plane of link determinants.
pub struct Field<R: Real = f64> {
    /// `flux[i * n_b + j]` of the plaquette at `(i, j)`, radians.
    pub flux: Vec<R>,
    /// `(1/2 pi) sum flux`.
    pub chern: i64,
    /// The largest `|flux|`.
    pub max_flux: R,
}

/// The plaquette fluxes and the Chern number of the periodic `n_a x n_b` plane whose unit-modulus
/// link determinants along its two directions are `along_a[i * n_b + j]` and `along_b[...]`.
/// A flux beyond [`ALIASING`] raises.
pub fn lattice_field<R: Real>(
    along_a: &[Complex<R>],
    along_b: &[Complex<R>],
    size: [usize; 2],
) -> Result<Field<R>> {
    let [na, nb] = size;
    let gates = Gates::<R>::new();
    let count = na
        .checked_mul(nb)
        .ok_or_else(|| invalid("the k plane is too large"))?;
    if na < 2
        || nb < 2
        || along_a.len() != count
        || along_b.len() != count
        || along_a.iter().chain(along_b).any(|v| {
            !v.re.is_finite_value()
                || !v.im.is_finite_value()
                || (v.modulus() - R::ONE).mag() > gates.modulus
        })
    {
        return Err(invalid(
            "a lattice field needs unit-modulus link determinants on at least a 2 x 2 plane",
        ));
    }
    let u = |along: &[Complex<R>], i: usize, j: usize| along[(i % na) * nb + j % nb];
    let mut flux = Vec::with_capacity(count);
    let mut total = R::ZERO;
    let mut max_flux = R::ZERO;
    for i in 0..na {
        for j in 0..nb {
            let phi = plaquette_flux(
                u(along_a, i, j),
                u(along_b, i + 1, j),
                u(along_a, i, j + 1),
                u(along_b, i, j),
            );
            max_flux = if phi.mag() > max_flux {
                phi.mag()
            } else {
                max_flux
            };
            total += phi;
            flux.push(phi);
        }
    }
    if max_flux > R::constant(ALIASING) {
        return Err(invalid(format!(
            "a Berry plaquette carries a flux of {:.3} rad, near pi, where the lattice \
             field aliases: refine the k mesh of the plane",
            max_flux.report()
        )));
    }
    let chern = total / R::constant(2. * PI);
    if (chern - chern.round()).mag() > gates.integer {
        return Err(invalid(format!(
            "the plaquette fluxes sum to {} flux quanta, not an integer",
            chern.report()
        )));
    }
    Ok(Field {
        flux,
        chern: chern.round().report() as i64,
        max_flux,
    })
}

/// The mean of `phases` on the branch of their circular mean, and the largest distance of an
/// aligned phase from it. The mean is returned on (-pi, pi].
pub fn circular_average<R: Real>(phases: &[R]) -> Result<(R, R)> {
    if phases.is_empty() || phases.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("a phase average needs finite phases"));
    }
    let sum = phases.iter().fold(Complex::new(R::ZERO, R::ZERO), |s, v| {
        s + Complex::new(v.cos(), v.sin())
    });
    let reference =
        if sum.modulus() > raised_tolerance::<R>(1e-12, UNITS) * R::constant(phases.len() as f64) {
            sum.argument()
        } else {
            phases[0]
        };
    let aligned: Vec<R> = phases
        .iter()
        .map(|v| reference + wrap(*v - reference))
        .collect();
    let mean = running_sum(aligned.iter().copied()) / R::constant(aligned.len() as f64);
    let spread = aligned
        .iter()
        .map(|v| (*v - mean).mag())
        .fold(R::ZERO, |m, v| if v > m { v } else { m });
    Ok((wrap(mean), spread))
}
