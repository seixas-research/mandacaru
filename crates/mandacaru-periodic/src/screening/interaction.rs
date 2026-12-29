//! The statically screened interaction of a crystal's whole mesh, full RPA (no target subspace):
//!
//! ```text
//! W_{GG'}(q) = v^1/2(q + G) eps^-1_{GG'}(q) v^1/2(q + G'),   eps = 1 - v^1/2 chi v^1/2
//! ```
//!
//! on the vectors `|q + G| <= cutoff` of every mesh vector `q`, each represented in the
//! Gamma-centered cell of the mesh (`q = B (i - N round(i / N)) / N`), with `chi` the static
//! polarizability of [`super::medium`] over the pairs `(k, k + q)` of every channel, every state
//! a frame holds. At `q = 0` the Coulomb interaction has no `G = 0` term: the head and wings of
//! that block are zero here, and the caller adds the long-wavelength head (its average over the
//! mesh's mini-zone, [`head_average`]); the body there is the inverse of the body alone. Every
//! diagonal element is `eps^-1_GG(q)` times the mean of `4 pi / |q + G|^2` over the mini-zone
//! cell around `q + G` ([`cell_average`]), so that a mesh sum integrates the Coulomb singularity
//! cell by cell; the off-diagonal elements keep the point values.
//! Atomic units: `W` in Hartree Bohr^3, before the `1 / (N_k Omega)` of a mesh sum.
//!
//! The Wannier downfold builds the same blocks for a fragment (`wannier::downfold::screened`,
//! with the constrained-RPA weights); this one needs no fragment. Both walk their mesh vectors
//! through `over_mesh`, the one loop over wave vectors, on the lanes of the context; `solve` adds
//! to each vector its polarizability and Dyson solve.
use super::{
    bloch::Bloch,
    dyson_with_kernel,
    medium::{frames_bytes, within, Held, Medium},
    ScreenedInteraction,
};
use crate::{bloch_mesh::MeshIndex, invalid, real::PeriodicReal};
use mandacaru_math::{Real, Result};
use nalgebra::{DMatrix, Matrix3, Vector3};
use num_complex::Complex;
use std::f64::consts::PI;

/// Coulomb kernel truncation geometry for low-dimensional systems.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CoulombTruncation {
    /// Standard 3D periodic bare Coulomb `4 pi / |q|^2`.
    None,
    /// 2D slab truncation along Cartesian `axis` (`0..3`) with vacuum box length `thickness` (Bohr):
    /// `4 pi / q^2 * [1 - exp(-q_par L/2) cos(q_z L/2)]` (Ismail-Beigi 2006).
    Slab2D { axis: usize, thickness: f64 },
    /// 0D spherical cutoff at `radius` (Bohr): `4 pi / q^2 * [1 - cos(q R_c)]`.
    Spherical0D { radius: f64 },
}

/// `max(x, 0)`.
fn nonnegative<R: Real>(x: R) -> R {
    if x > R::ZERO {
        x
    } else {
        R::ZERO
    }
}

/// Evaluate the (possibly truncated) Coulomb kernel `v(q)` in Hartree Bohr^3, in the scalar of
/// the wave vector `q`.
pub fn coulomb_kernel<R: Real>(q: [R; 3], truncation: CoulombTruncation) -> R {
    let q2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    let (zero, one) = (R::ZERO, R::ONE);
    let (small, four_pi) = (R::constant(1e-14), R::constant(4.0) * R::constant(PI));
    match truncation {
        CoulombTruncation::None => {
            if q2 < small {
                zero
            } else {
                four_pi / q2
            }
        }
        CoulombTruncation::Slab2D { axis, thickness } => {
            if q2 < small {
                zero
            } else {
                let qz = q[axis];
                let q_par = nonnegative(q2 - qz * qz).root();
                let half_l = R::constant(0.5) * R::constant(thickness);
                let factor = nonnegative(one - (-q_par * half_l).exp() * (qz * half_l).cos());
                (four_pi / q2) * factor
            }
        }
        CoulombTruncation::Spherical0D { radius } => {
            let radius = R::constant(radius);
            if q2 < small {
                R::constant(2.0) * R::constant(PI) * radius * radius
            } else {
                let q_norm = q2.root();
                (four_pi / q2) * nonnegative(one - (q_norm * radius).cos())
            }
        }
    }
}

/// `v^{1/2}(q)` of [`coulomb_kernel`], the square root of its non-negative part.
pub(crate) fn coulomb_root<R: Real>(q: [R; 3], truncation: CoulombTruncation) -> R {
    nonnegative(coulomb_kernel(q, truncation)).root()
}

/// `W(q)` on the vectors of one mesh vector.
pub struct Block<R: PeriodicReal = f64> {
    /// The mesh vector in integer mesh steps, folded to the Gamma-centered cell.
    pub steps: [i32; 3],
    /// `q` (Cartesian, Bohr^-1).
    pub q: [R; 3],
    /// Integer reciprocal-lattice coordinates `G` of the vectors.
    pub g: Vec<[i64; 3]>,
    /// `q + G` (Cartesian, Bohr^-1), in the scalar of the calculation.
    pub vectors: Vec<[R; 3]>,
    /// `W_{GG'}(q)` (Hartree Bohr^3).
    pub screened: DMatrix<Complex<R>>,
}

/// The mesh steps of point `index` folded to the Gamma-centered cell (`-N/2 < i <= N/2`).
pub fn folded(mesh: &MeshIndex, index: usize) -> [i32; 3] {
    let at = mesh.indices(index);
    std::array::from_fn(|a| {
        let (i, n) = (at[a] as i64, mesh.size[a] as i64);
        (if 2 * i > n { i - n } else { i }) as i32
    })
}

/// The Cartesian vector of integer mesh steps `steps` (`reciprocal` the columns `B`).
pub fn vector<R: Real>(reciprocal: &Matrix3<R>, mesh: &MeshIndex, steps: [i32; 3]) -> [R; 3] {
    let fractional =
        Vector3::from_fn(|a, _| R::constant(steps[a] as f64) / R::constant(mesh.size[a] as f64));
    (reciprocal * fractional).into()
}

/// `task(t)` for the mesh vectors `0..count`, the results in mesh order: each vector is one
/// serial computation (a polarizability and its Dyson solve) on a lane of the context, at most
/// as many lanes at once as the medium's workers allow and as `lane_bytes` each fit in half the
/// memory the budget has free. A lane runs its kernels on its own thread (a region opened inside
/// a lane never reaches the pool, so the pool is not nested), and the results are read in mesh
/// order, so they depend neither on the lane count nor on the lane that ran a vector.
///
/// A single lane (one vector, one worker, a cap of one, or a budget that holds one) runs on the
/// calling thread, outside `Context::run`, as the loop over one polarizability always did: the
/// polarizability opens regions of the pool itself, whose workers call back into the context,
/// and a region that holds the calculation while they wait for it never ends.
pub(crate) fn over_mesh<T: Send, R: PeriodicReal>(
    medium: &Medium<'_, R>,
    count: usize,
    lane_bytes: usize,
    task: impl Fn(usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let ctx = medium.ctx;
    let _stage = ctx.stage("screened interaction q loop");
    let lanes = ctx.independent_lanes(count, lane_bytes, medium.lane_cap());
    if lanes <= 1 {
        return (0..count).map(task).collect();
    }
    ctx.map_independent_lanes(lanes, count, task)
}

/// The Dyson solution of the mesh vectors `0..count`, in mesh order, on the lanes of
/// [`over_mesh`]: `polarizability(t)` is the vector's response, reserved until the vector is
/// done, and `finish(t, solution, q + G, G)` keeps what the caller needs of its solution.
/// `vectors` is the most plane waves any vector has and `frames` the bytes of the frames a
/// transition reads ([`frames_bytes`]), for the memory each lane holds.
pub(crate) fn solve<T: Send, R: PeriodicReal>(
    medium: &Medium<'_, R>,
    count: usize,
    vectors: usize,
    frames: usize,
    polarizability: impl Fn(usize) -> Result<Held<R>> + Sync,
    finish: impl Fn(usize, ScreenedInteraction<R>, Vec<[R; 3]>, Vec<[i64; 3]>) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    solve_with_truncation(
        medium,
        count,
        vectors,
        frames,
        CoulombTruncation::None,
        polarizability,
        finish,
    )
}

pub(crate) fn solve_with_truncation<T: Send, R: PeriodicReal>(
    medium: &Medium<'_, R>,
    count: usize,
    vectors: usize,
    frames: usize,
    truncation: CoulombTruncation,
    polarizability: impl Fn(usize) -> Result<Held<R>> + Sync,
    finish: impl Fn(usize, ScreenedInteraction<R>, Vec<[R; 3]>, Vec<[i64; 3]>) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    over_mesh(medium, count, medium.lane_bytes(vectors, frames), |t| {
        let held = polarizability(t)?;
        let root: Vec<R> = held
            .vectors
            .iter()
            .map(|&v| coulomb_root(v, truncation))
            .collect();
        let solved = dyson_with_kernel(medium.ctx, &held.chi, &held.vectors, &root)?;
        finish(t, solved, held.vectors, held.g)
    })
}

/// Reindex `chi(-q)` to `chi(q)` using time-reversal symmetry `chi_{GG'}(q) = chi_{-G,-G'}(-q)^*`
/// where `G' = -G - g_shift` accounts for reciprocal-lattice folding between `-q` and `q(-t)`.
/// Returns `None` if the reciprocal sets do not match bijectively.
pub(crate) fn conjugate_polarizability<R: PeriodicReal>(
    chi: &DMatrix<Complex<R>>,
    from_g: &[[i64; 3]],
    to_g: &[[i64; 3]],
    g_shift: [i64; 3],
) -> Option<DMatrix<Complex<R>>> {
    if from_g.len() != to_g.len() {
        return None;
    }
    let map: std::collections::HashMap<[i64; 3], usize> =
        from_g.iter().enumerate().map(|(i, &g)| (g, i)).collect();
    let idx: Vec<usize> = to_g
        .iter()
        .map(|g| {
            map.get(&[-g[0] - g_shift[0], -g[1] - g_shift[1], -g[2] - g_shift[2]])
                .copied()
        })
        .collect::<Option<Vec<_>>>()?;
    Some(DMatrix::from_fn(to_g.len(), to_g.len(), |i, j| {
        chi[(idx[i], idx[j])].conj()
    }))
}

/// `W(q)` of every mesh vector, in mesh order, from `states[s][k]` (channel `s`, mesh point `k`
/// of `mesh`, Gamma-anchored), the cell `lattice` (columns, Bohr) and its `reciprocal`.
pub fn screened<R: PeriodicReal>(
    medium: &Medium<'_, R>,
    states: &[Vec<Bloch<'_, R>>],
    mesh: &MeshIndex,
    lattice: &Matrix3<f64>,
    reciprocal: &Matrix3<f64>,
    cutoff: f64,
) -> Result<Vec<Block<R>>> {
    screened_with(
        medium,
        states,
        mesh,
        lattice,
        reciprocal,
        cutoff,
        0.0,
        CoulombTruncation::None,
    )
}

/// Screened interaction `W(q, i * omega_imag)` with optional Coulomb truncation.
#[allow(clippy::too_many_arguments)]
pub fn screened_with<R: PeriodicReal>(
    medium: &Medium<'_, R>,
    states: &[Vec<Bloch<'_, R>>],
    mesh: &MeshIndex,
    lattice: &Matrix3<f64>,
    reciprocal: &Matrix3<f64>,
    cutoff: f64,
    omega_imag: f64,
    truncation: CoulombTruncation,
) -> Result<Vec<Block<R>>> {
    if !(cutoff.is_finite() && cutoff > 0.) {
        return Err(invalid("the screening cutoff must be finite and positive"));
    }
    if mesh.origin.iter().any(|x| *x != 0.) {
        return Err(invalid(
            "the screened interaction needs a Gamma-anchored mesh",
        ));
    }
    let n = mesh.points();
    if states.is_empty() || states.iter().any(|c| c.len() != n) {
        return Err(invalid(
            "the screened interaction needs the states of every mesh point",
        ));
    }
    // The geometry rounded once into the scalar of the run; the mesh vectors and the plane-wave
    // sets are formed from it in `R`.
    let (lattice_r, reciprocal_r, cutoff_r) = (
        lattice.map(R::constant),
        reciprocal.map(R::constant),
        R::constant(cutoff),
    );
    let response = |t: usize| -> Result<Held<R>> {
        let steps = folded(mesh, t);
        let q = vector(&reciprocal_r, mesh, steps);
        let g = within(&lattice_r, q, cutoff_r);
        let mut pairs: Vec<(&Bloch<'_, R>, &Bloch<'_, R>)> = Vec::with_capacity(states.len() * n);
        for channel in states {
            for k in 0..n {
                pairs.push((&channel[k], &channel[mesh.shift(k, steps)]));
            }
        }
        medium.polarizability_held_at(q, g, &pairs, n, omega_imag)
    };
    let block = |t: usize,
                 solved: ScreenedInteraction<R>,
                 vectors: Vec<[R; 3]>,
                 g: Vec<[i64; 3]>|
     -> Result<Block<R>> {
        let steps = folded(mesh, t);
        let q = vector(&reciprocal_r, mesh, steps);
        let inverse = solved.inverse_dielectric;
        let root: Vec<R> = vectors
            .iter()
            .map(|&v| coulomb_root(v, truncation))
            .collect();
        let mut screened =
            DMatrix::from_fn(g.len(), g.len(), |i, j| inverse[(i, j)] * root[i] * root[j]);
        if truncation == CoulombTruncation::None {
            for (i, v) in g.iter().enumerate() {
                let centre: [i32; 3] =
                    std::array::from_fn(|a| steps[a] + mesh.size[a] as i32 * v[a] as i32);
                if centre == [0; 3] {
                    continue;
                }
                let average = cell_average(&reciprocal_r, mesh, centre, &Matrix3::identity(), 8)?;
                screened[(i, i)] = inverse[(i, i)] * average;
            }
        }
        Ok(Block {
            steps,
            q,
            g,
            vectors,
            screened,
        })
    };
    let widest = (0..n)
        .map(|t| {
            within(
                &lattice_r,
                vector(&reciprocal_r, mesh, folded(mesh, t)),
                cutoff_r,
            )
            .len()
        })
        .max()
        .unwrap_or(0);
    let frames = frames_bytes(states.iter().flatten());
    solve_with_truncation(medium, n, widest, frames, truncation, response, block)
}

/// The mean of `4 pi / (q . eps . q)` over the mesh's mini-zone, the parallelepiped
/// `sum_a x_a B_a / N_a`, `|x_a| <= 1/2`, around `q = 0`, with `eps` the macroscopic static
/// dielectric tensor (the identity for the bare interaction): the `G = G' = 0` element the
/// `q = 0` term of a mesh sum stands for. [`cell_average`] at the origin.
pub fn head_average<R: Real>(
    reciprocal: &Matrix3<R>,
    mesh: &MeshIndex,
    dielectric: &Matrix3<R>,
    order: usize,
) -> Result<R> {
    cell_average(reciprocal, mesh, [0; 3], dielectric, order)
}

/// The `G = G' = 0` elements the `q = 0` term of a mesh sum stands for under the slab truncation
/// [`CoulombTruncation::Slab2D`]: the means of the screened `v / (1 + v q . (eps - 1) . q / 4 pi)`
/// and of the bare `v` over the in-plane mini-zone `sum_a x_a B_a / N_a`, `|x_a| <= 1/2`, where
/// `v(q) = 4 pi / q^2 (1 - exp(-q L / 2))` is the slab kernel at `q_z = 0` and `eps` the
/// macroscopic static tensor of the cell (the identity gives the bare mean twice).
///
/// In two dimensions the kernel diverges as `2 pi L / q`, an integrable singularity a point
/// value at `q = 0` cannot stand for (the point value is set to zero, which drops the term), and
/// the screening vanishes with `q`: `eps_2D = 1 + v q . (eps - 1) . q / 4 pi -> 1 + (L / 2) q
/// (eps - 1)`, the linear rise of a sheet's polarizability `alpha_2D = L (eps - 1) / 4 pi`.
/// The zone is cut into the four triangles its corners make with the origin, and each is
/// integrated by `order` Gauss-Legendre points per direction in the polar map
/// `q = u (P_i + t (P_{i+1} - P_i))`, whose Jacobian `u` cancels the `1 / q`.
///
/// The mesh must have one point along the axis (the out-of-plane direction is not sampled) and
/// the in-plane reciprocal vectors must have no component along it.
pub fn slab_head_average<R: Real>(
    reciprocal: &Matrix3<R>,
    mesh: &MeshIndex,
    axis: usize,
    thickness: R,
    dielectric: &Matrix3<R>,
    order: usize,
) -> Result<(R, R)> {
    if axis > 2 {
        return Err(invalid("the slab truncation axis must be 0, 1 or 2"));
    }
    if !(thickness.is_finite_value() && thickness > R::ZERO) {
        return Err(invalid(
            "the slab truncation thickness must be finite and positive",
        ));
    }
    let along = |a: usize| reciprocal[(axis, a)].abs() / reciprocal.column(a).norm();
    let normal = (0..3)
        .max_by(|&a, &b| {
            along(a)
                .partial_cmp(&along(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(axis);
    if mesh.size[normal] != 1 {
        return Err(invalid(format!(
            "the slab truncation along axis {axis} needs one mesh point out of the plane, not {}",
            mesh.size[normal]
        )));
    }
    let plane: Vec<usize> = (0..3).filter(|&a| a != normal).collect();
    if plane.iter().any(|&a| along(a) > R::constant(1e-8)) {
        return Err(invalid(format!(
            "the slab truncation along axis {axis} needs the in-plane lattice vectors \
             perpendicular to it"
        )));
    }
    let half_one = R::constant(0.5);
    let eps = (dielectric + dielectric.transpose()) * half_one - Matrix3::identity();
    if eps.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("the slab head needs a finite dielectric tensor"));
    }
    let edge = |a: usize| reciprocal.column(a).into_owned() / R::constant(mesh.size[a] as f64);
    let (e1, e2) = (edge(plane[0]), edge(plane[1]));
    let area = e1.cross(&e2).norm();
    let corners = [
        (e1 + e2) * R::constant(-0.5),
        (e1 - e2) * half_one,
        (e1 + e2) * half_one,
        (e2 - e1) * half_one,
    ];
    let nodes = gauss_nodes::<R>(order)?;
    let half = half_one * thickness;
    let four_pi = R::constant(4.) * R::constant(PI);
    let (mut screened, mut bare) = (R::ZERO, R::ZERO);
    for i in 0..4 {
        let (p, d) = (corners[i], corners[(i + 1) % 4] - corners[i]);
        let jacobian = p.cross(&d).norm();
        for &(x, wx) in &nodes {
            let u = half_one * (x + R::ONE);
            for &(y, wy) in &nodes {
                let t = half_one * (y + R::ONE);
                let q = (p + d * t) * u;
                let q2 = q.norm_squared();
                let v = four_pi / q2 * -(-q2.sqrt() * half).exp_m1();
                let polarization = (q.transpose() * eps * q)[0] / four_pi;
                let denominator = R::ONE + v * polarization;
                if !(denominator > R::ZERO) {
                    return Err(invalid(
                        "the slab head's dielectric function is not positive in the plane",
                    ));
                }
                let w = R::constant(0.25) * wx * wy * u * jacobian;
                screened += w * v / denominator;
                bare += w * v;
            }
        }
    }
    Ok((screened / area, bare / area))
}

/// The Gauss-Legendre nodes and weights of `order` points in the scalar `R`: float64 reads the
/// reference table (`radial::gauss_legendre`), another scalar runs the Newton iteration in itself.
fn gauss_nodes<R: Real>(order: usize) -> Result<Vec<(R, R)>> {
    if R::PRECISION == mandacaru_math::storage::Precision::Float64 {
        Ok(mandacaru_math::radial::gauss_legendre(order)?
            .into_iter()
            .map(|(x, w)| (R::constant(x), R::constant(w)))
            .collect())
    } else {
        mandacaru_math::radial::gauss_legendre_in::<R>(order)
    }
}

/// The mean of `4 pi / (q . eps . q)` over the mini-zone cell of the mesh vector `steps` (the
/// parallelepiped of [`head_average`] moved to `q = B steps / N`): the `G = G' = 0` element a
/// mesh sum's term at `q` stands for, so that the sum integrates the `1 / q^2` singularity cell
/// by cell instead of sampling it.
///
/// Away from the origin the integrand is smooth on the cell (the nearest singularity lies half a
/// cell outside it) and a tensor Gauss-Legendre rule of `order` points per direction integrates
/// it. At the origin it is homogeneous of degree `-2`, so the integral over the zone scaled by
/// `1/3` is a third of the integral over the zone: `I = S / (1 - 1/3)` with `S` the integral over
/// the 26 outer cells of the zone's `3 x 3 x 3` division, each by the same rule.
pub fn cell_average<R: Real>(
    reciprocal: &Matrix3<R>,
    mesh: &MeshIndex,
    steps: [i32; 3],
    dielectric: &Matrix3<R>,
    order: usize,
) -> Result<R> {
    let eps = (dielectric + dielectric.transpose()) * R::constant(0.5);
    if eps.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid(
            "the head average needs a finite positive-definite dielectric tensor",
        ));
    }
    let (eigenvalues, _) = mandacaru_math::linalg::checked_lower_symmetric(
        DMatrix::from_column_slice(3, 3, eps.as_slice()),
    )?;
    let smallest = eigenvalues
        .iter()
        .fold(None, |m: Option<R>, v| match m {
            Some(m) if m <= *v => Some(m),
            _ => Some(*v),
        })
        .unwrap_or(R::ZERO);
    if smallest <= R::ZERO {
        return Err(invalid(
            "the head average needs a finite positive-definite dielectric tensor",
        ));
    }
    let nodes = gauss_nodes::<R>(order)?;
    let edges = Matrix3::from_fn(|i, a| reciprocal[(i, a)] / R::constant(mesh.size[a] as f64));
    let centre = Vector3::from_fn(|a, _| R::constant(steps[a] as f64));
    let (one, two, eight) = (R::ONE, R::constant(2.), R::constant(8.));
    let (four, pi) = (R::constant(4.), R::constant(PI));
    // The mean over the fractional box `[low, low + width]^3` (cell units around `centre`).
    let mean = |low: [R; 3], width: R| -> R {
        let mut sum = R::ZERO;
        for &(x0, w0) in &nodes {
            for &(x1, w1) in &nodes {
                for &(x2, w2) in &nodes {
                    let x = [x0, x1, x2];
                    let f = Vector3::from_fn(|a, _| low[a] + width * (x[a] + one) / two);
                    let q = edges * (centre + f);
                    sum += w0 * w1 * w2 / eight * four * pi / (q.transpose() * eps * q)[0];
                }
            }
        }
        sum
    };
    if steps != [0; 3] {
        return Ok(mean([R::constant(-0.5); 3], one));
    }
    let third = one / R::constant(3.);
    let mut outer = R::ZERO;
    for cell in 0..27usize {
        let at = [cell / 9, (cell / 3) % 3, cell % 3];
        if at == [1, 1, 1] {
            continue;
        }
        let low = at.map(|i| (R::constant(i as f64) - R::constant(1.5)) / R::constant(3.));
        outer += mean(low, third) / R::constant(27.);
    }
    Ok(outer / (one - third))
}
