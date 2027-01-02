//! The compensation multipoles in the gradient: their moments in the occupied
//! orbitals, the field of their potential on the grid, the pair quadratures
//! `u` (Coulomb coupling of two multipoles) and `ionic` (the local potentials
//! of the other atoms in a compensation sphere), and the derivatives of all of
//! them with respect to the atom positions.
//!
//! The energy is the bilinear form `1/2 q.u.q + q.w` of the moments `q` of the
//! projections and `w` of the grid density with the multipole potentials, plus
//! the same form in the occupied pairs for exchange. The eigen-decomposition
//! of the coupled matrix that the setup uses to build its pair factors is a
//! rewriting of this form and is never differentiated.
use super::{
    super::{atom_terms::Multipole, distance, harmonic, sphere, Setup, ELECTROSTATIC, IONIC},
    radial::{local_slope_in, potential_slope, radial_gradient},
    Occupied,
};
use crate::{real::MolecularReal, MolecularIntegrals};
use mandacaru_math::{product, spline::Cubic, storage::SampleBlocks, Result};
use mandacaru_models::grid_xc::{chunked_sum, RunningSum};
use mandacaru_paw::{
    multipole::shape_at, multipole::shape_potential_at_in,
    onecenter_radial::long_range_shape_spline_in,
};
use nalgebra::{DMatrix, DMatrixView, DMatrixViewMut, DVector};
use std::sync::Arc;

/// One compensation multipole `(l, m)` of an atom and its `p x p` block. A
/// screened channel carries the spline of the potential's long-range part and
/// has the short-range potential (bare minus long range) of a screened hybrid.
///
/// The setup's tables (the block, the radius, the potential spline) are stored as float64 numbers;
/// `lifted` is the block as the calculation's scalar reads it, rounded once. The field and the
/// gradient of a channel are evaluated in `R`: the offset from the atom (geometry, float64) and
/// every table entry are rounded once where they are read.
pub(super) struct Channel<'a, R: MolecularReal = f64> {
    pub atom: usize,
    pub l: usize,
    pub m: i32,
    pub radius: f64,
    pub block: &'a DMatrix<f64>,
    pub lifted: DMatrix<R>,
    pub long_range: Option<Arc<Cubic>>,
}
/// The channels in the order the setup assembles its multipoles.
pub(super) fn channels<R: MolecularReal>(setup: &Setup) -> Vec<Channel<'_, R>> {
    let mut out = Vec::new();
    for (atom, &s) in setup.atoms.iter().enumerate() {
        for Multipole { l, m, block } in &setup.species_terms[s].multipoles {
            out.push(Channel {
                atom,
                l: *l,
                m: *m,
                radius: setup.species[s].compensation_radius,
                block,
                lifted: block.map(R::constant),
                long_range: None,
            });
        }
    }
    out
}
/// The channels of a screened hybrid: the shape potentials under `erfc(omega r) / r`
/// (at `omega == 0`, the bare Coulomb channels).
pub(super) fn screened_channels<'a, R: MolecularReal>(
    setup: &'a Setup,
    integrals: &MolecularIntegrals<R>,
    omega: f64,
) -> Result<Vec<Channel<'a, R>>> {
    let mut out = channels(setup);
    if omega == 0.0 {
        return Ok(out);
    }
    let positions = integrals.geometry.positions();
    // The table reaches the farthest grid point (or sphere quadrature node) of any atom;
    // one spline per distinct shape.
    let mut largest = R::ZERO;
    if let Some(engine) = integrals.atomic.as_ref() {
        for &point in &engine.grid.points {
            for center in positions {
                let far = distance(
                    std::array::from_fn(|i| R::constant(point[i] - center[i])),
                    [R::ZERO; 3],
                );
                largest = nalgebra::RealField::max(largest, far);
            }
        }
        let max_rc = setup
            .species
            .iter()
            .map(|s| s.compensation_radius)
            .fold(0.0_f64, f64::max);
        for a in positions {
            for b in positions {
                let far = distance(
                    std::array::from_fn(|i| R::constant(a[i] - b[i])),
                    [R::ZERO; 3],
                ) + R::constant(max_rc + 0.5);
                largest = nalgebra::RealField::max(largest, far);
            }
        }
    } else {
        // Convexity of Euclidean distance guarantees the maximum occurs at one of the eight grid corners.
        let [nx, ny, nz] = integrals.grid.index.shape();
        for ix in [0, nx.saturating_sub(1)] {
            for iy in [0, ny.saturating_sub(1)] {
                for iz in [0, nz.saturating_sub(1)] {
                    let k = (ix * ny + iy) * nz + iz;
                    let point = integrals.grid.point(k);
                    for center in positions {
                        let far = distance(
                            std::array::from_fn(|i| R::constant(point[i] - center[i])),
                            [R::ZERO; 3],
                        );
                        largest = nalgebra::RealField::max(largest, far);
                    }
                }
            }
        }
    }
    let mut cache: Vec<((u64, usize), Arc<Cubic>)> = Vec::new();
    for channel in &mut out {
        let key = (channel.radius.to_bits(), channel.l);
        let spline = match cache.iter().find(|(k, _)| *k == key) {
            Some((_, spline)) => spline.clone(),
            None => {
                // The table and its curvature are formed in the scalar of the calculation.
                let spline = Arc::new(long_range_shape_spline_in::<R>(
                    &integrals.context,
                    largest.report(),
                    channel.radius,
                    channel.l,
                    omega,
                )?);
                cache.push((key, spline.clone()));
                spline
            }
        };
        channel.long_range = Some(spline);
    }
    Ok(out)
}
impl<R: MolecularReal> Channel<'_, R> {
    /// `(value, slope)` of the radial potential at `r`.
    fn radial(&self, r: R) -> (R, R) {
        let (value, slope) = potential_slope(r, R::constant(self.radius), self.l);
        match &self.long_range {
            Some(long) => {
                let (lv, ls) = long.value_slope_in::<R>(r);
                (value - lv, slope - ls)
            }
            None => (value, slope),
        }
    }
    /// The potential of the multipole at the offset `delta` from its atom.
    pub fn field(&self, delta: [f64; 3]) -> R {
        let delta = delta.map(R::constant);
        let r = distance(delta, [R::ZERO; 3]);
        let radius = R::constant(self.radius);
        let value = match &self.long_range {
            Some(long) => shape_potential_at_in(r, radius, self.l) - long.value_slope_in::<R>(r).0,
            None => shape_potential_at_in(r, radius, self.l),
        };
        value * harmonic(self.l, self.m, delta)
    }
    /// Its gradient with respect to `delta`.
    pub fn gradient(&self, delta: [f64; 3]) -> [R; 3] {
        let delta = delta.map(R::constant);
        let (value, slope) = self.radial(distance(delta, [R::ZERO; 3]));
        radial_gradient(value, slope, self.l, self.m, delta)
    }
}

/// The shape of multipole `(l, m)` at a quadrature point of its own sphere, weighted:
/// `g_l(r) Y_lm(offset) weight`, formed in `R` (the quadrature node, its offset and weight are
/// geometry, each rounded once as it enters).
fn weighted_shape<R: MolecularReal>(
    (r, radius, weight): (f64, f64, f64),
    (l, m): (usize, i32),
    offset: [f64; 3],
) -> R {
    shape_at(R::constant(r), R::constant(radius), l)
        * harmonic(l, m, offset.map(R::constant))
        * R::constant(weight)
}

/// Moments and pair quadratures of the occupied orbitals.
pub(super) struct Moments<R: MolecularReal = f64> {
    /// `q[A]`: the moment of multipole `A` in the projections of all orbitals.
    pub q: Vec<R>,
    /// `w[A]`: the moment of the grid density with the potential of `A`.
    pub w: Vec<R>,
    /// `xq[(A * n + i) * n + j]`: the matrix element of `A` between the
    /// projections of orbitals `i` and `j`.
    pub xq: Vec<R>,
    /// The same element of the grid pair density (exchange only, else empty).
    pub xw: Vec<R>,
    /// The symmetrized Coulomb coupling of two multipoles.
    pub usym: DMatrix<R>,
    pub ionic: Vec<R>,
}
impl<R: MolecularReal> Moments<R> {
    pub fn n(&self) -> usize {
        self.q.len()
    }
}

/// Orbital `i`'s projection onto the projectors of the atom of multipole `A`.
pub(super) fn matrix_element<R: MolecularReal>(
    channel: &Channel<'_, R>,
    left: &DVector<R>,
    right: &DVector<R>,
) -> R {
    left.dot(&(&channel.lifted * right))
}

/// The field of multipole `A` on the grid, without the volume element.
pub(super) fn grid_field<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    channel: &Channel<'_, R>,
    out: &mut [R],
) {
    let center = integrals.geometry.positions()[channel.atom];
    for (k, value) in out.iter_mut().enumerate() {
        let point = integrals.grid.point(k);
        *value = channel.field(std::array::from_fn(|i| point[i] - center[i]));
    }
}

/// The Coulomb coupling `U` of two multipoles (the setup's electrostatic matrix) and the local
/// potentials `ionic` of the other atoms in a compensation sphere: `electrostatics` when the
/// caller has them (see [`moments`]), else evaluated on the compensation spheres. Both are the
/// setup's geometry (tables and quadrature, float64), rounded once to the calculation's scalar.
pub(super) fn coupling<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
    electrostatics: Option<(&DMatrix<f64>, &[f64])>,
) -> Result<(DMatrix<R>, Vec<R>)> {
    if let Some((u, ionic)) = electrostatics {
        return Ok((
            u.map(R::constant),
            ionic.iter().map(|&v| R::constant(v)).collect(),
        ));
    }
    let nch = channels.len();
    let positions = integrals.geometry.positions();
    let mut u = DMatrix::<R>::zeros(nch, nch);
    let mut ionic = vec![R::ZERO; nch];
    for (b, &s) in setup.atoms.iter().enumerate() {
        let radius = setup.species[s].compensation_radius;
        sphere(
            radius,
            0.,
            ELECTROSTATIC[0],
            ELECTROSTATIC[1],
            ELECTROSTATIC[2],
            |offset, r, weight| {
                let point: [f64; 3] = std::array::from_fn(|i| positions[b][i] + offset[i]);
                for (j, cj) in channels.iter().enumerate().filter(|(_, c)| c.atom == b) {
                    let density = weighted_shape::<R>((r, radius, weight), (cj.l, cj.m), offset);
                    for (i, ci) in channels.iter().enumerate() {
                        let delta = std::array::from_fn(|k| point[k] - positions[ci.atom][k]);
                        u[(i, j)] += ci.field(delta) * density;
                    }
                }
                Ok(())
            },
        )?;
        sphere(
            radius,
            0.,
            IONIC[0],
            IONIC[1],
            IONIC[2],
            |offset, r, weight| {
                let point: [f64; 3] = std::array::from_fn(|i| positions[b][i] + offset[i]);
                let value = setup
                    .atoms
                    .iter()
                    .enumerate()
                    .filter(|(a, _)| *a != b)
                    .map(|(a, &sa)| {
                        let delta: [f64; 3] = std::array::from_fn(|k| point[k] - positions[a][k]);
                        setup.species[sa].local_in(distance(delta.map(R::constant), [R::ZERO; 3]))
                    })
                    .fold(R::ZERO, |sum, v| sum + v);
                let offset_in = offset.map(R::constant);
                for (i, ch) in channels.iter().enumerate().filter(|(_, c)| c.atom == b) {
                    ionic[i] += R::constant(weight)
                        * value
                        * shape_at(R::constant(r), R::constant(radius), ch.l)
                        * harmonic(ch.l, ch.m, offset_in);
                }
                Ok(())
            },
        )?;
    }
    Ok((u, ionic))
}

/// `electrostatics` is the setup's own `(U, ionic)` for these `channels`, when the caller has it:
/// the bare channels may pass the calculation's cached matrices, while screened channels
/// (`screened_channels`) pass `None`, because a cached matrix holds the bare `1/r` coupling,
/// not the `erfc(omega r)/r` one.
pub(super) fn moments<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
    electrostatics: Option<(&DMatrix<f64>, &[f64])>,
    (occupied, projected): (&[Occupied<R>], &[Vec<DVector<R>>]),
    (psi, rho, hf): (&[R], &[R], bool),
) -> Result<Moments<R>> {
    let ctx = &integrals.context;
    let n = integrals.grid.index.points();
    let dv = R::constant(integrals.grid.index.dv());
    let nocc = occupied.len();
    let nch = channels.len();
    let _memory = ctx.reserve(product(&[
        nch.max(1),
        nocc.max(1),
        nocc.max(1),
        std::mem::size_of::<R>(),
        2,
    ])?)?;
    let mut q = vec![R::ZERO; nch];
    let mut w = vec![R::ZERO; nch];
    let mut xq = vec![R::ZERO; nch * nocc * nocc];
    let mut xw = if hf {
        vec![R::ZERO; nch * nocc * nocc]
    } else {
        Vec::new()
    };
    let mut field = ctx.allocate::<R>(n)?;
    for (a, channel) in channels.iter().enumerate() {
        for i in 0..nocc {
            for j in 0..nocc {
                xq[(a * nocc + i) * nocc + j] = matrix_element(
                    channel,
                    &projected[channel.atom][i],
                    &projected[channel.atom][j],
                );
            }
            q[a] += occupied[i].weight * xq[(a * nocc + i) * nocc + i];
        }
        grid_field(integrals, channel, field.as_mut_slice());
        w[a] = dv * chunked_sum(rho.iter().zip(field.as_slice()).map(|(r, f)| *r * *f));
        if hf {
            for i in 0..nocc {
                for j in 0..=i {
                    if occupied[i].spin != occupied[j].spin {
                        continue;
                    }
                    let value = dv
                        * chunked_sum(
                            (0..n).map(|k| psi[i * n + k] * psi[j * n + k] * field.as_slice()[k]),
                        );
                    xw[(a * nocc + i) * nocc + j] = value;
                    xw[(a * nocc + j) * nocc + i] = value;
                }
            }
        }
    }
    let (u, ionic) = coupling(setup, integrals, channels, electrostatics)?;
    let usym = (&u + u.transpose()) * R::constant(0.5);
    Ok(Moments {
        q,
        w,
        xq,
        xw,
        usym,
        ionic,
    })
}

/// Weights of the pair quadratures in the gradient: `energy[A][B] =
/// d E / d u_AB` of the Coulomb form (`coulomb`) and of the exchange form.
pub(super) struct PairWeights<R: MolecularReal = f64> {
    pub coulomb: DMatrix<R>,
    pub exchange: DMatrix<R>,
}
pub(super) fn pair_weights<R: MolecularReal>(
    moments: &Moments<R>,
    occupied: &[Occupied<R>],
    hf: bool,
) -> PairWeights<R> {
    let nch = moments.n();
    let nocc = occupied.len();
    let half = R::constant(0.5);
    let coulomb = DMatrix::from_fn(nch, nch, |a, b| half * moments.q[a] * moments.q[b]);
    let exchange = if hf {
        DMatrix::from_fn(nch, nch, |a, b| {
            let mut sum = R::ZERO;
            for i in 0..nocc {
                for j in 0..nocc {
                    if occupied[i].spin == occupied[j].spin {
                        sum += occupied[i].weight
                            * moments.xq[(a * nocc + i) * nocc + j]
                            * moments.xq[(b * nocc + i) * nocc + j];
                    }
                }
            }
            -half * sum
        })
    } else {
        DMatrix::zeros(nch, nch)
    };
    PairWeights { coulomb, exchange }
}

/// `d E / d u` contracted with the derivative of the quadrature: the force on
/// every atom from one weight matrix. Points of the sphere of atom `b` move
/// with `b`, so a multipole on `b` does not move relative to its own sphere.
pub(super) fn electrostatic_force<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
    weights: &DMatrix<R>,
) -> Result<Vec<R>> {
    let positions = integrals.geometry.positions();
    let n_atoms = setup.atoms.len();

    let compute_atom = |b: usize| -> Result<Vec<R>> {
        let s = setup.atoms[b];
        let radius = setup.species[s].compensation_radius;
        let mut force = vec![R::ZERO; 3 * positions.len()];
        let b_channels: Vec<(usize, usize, i32)> = channels
            .iter()
            .enumerate()
            .filter(|(_, c)| c.atom == b)
            .map(|(j, c)| (j, c.l, c.m))
            .collect();
        if b_channels.is_empty() {
            return Ok(force);
        }
        let other_channels: Vec<usize> = channels
            .iter()
            .enumerate()
            .filter(|(_, c)| c.atom != b)
            .map(|(i, _)| i)
            .collect();
        if other_channels.is_empty() {
            return Ok(force);
        }
        let mut a_j = vec![R::ZERO; b_channels.len()];
        let mut source = vec![R::ZERO; channels.len()];

        sphere(
            radius,
            0.,
            ELECTROSTATIC[0],
            ELECTROSTATIC[1],
            ELECTROSTATIC[2],
            |offset, r, weight| {
                let mut any_non_zero = false;
                for (idx, &(_, l, m)) in b_channels.iter().enumerate() {
                    let val = weighted_shape::<R>((r, radius, weight), (l, m), offset);
                    a_j[idx] = val;
                    if val != R::ZERO {
                        any_non_zero = true;
                    }
                }
                if !any_non_zero {
                    return Ok(());
                }
                let point: [f64; 3] = std::array::from_fn(|i| positions[b][i] + offset[i]);
                for &i in &other_channels {
                    let mut s = R::ZERO;
                    for (idx, &(j, _, _)) in b_channels.iter().enumerate() {
                        let w = weights[(i, j)];
                        if w != R::ZERO {
                            s += w * a_j[idx];
                        }
                    }
                    source[i] = s;
                }
                for &i in &other_channels {
                    let src = source[i];
                    if src == R::ZERO {
                        continue;
                    }
                    let ci = &channels[i];
                    let delta = std::array::from_fn(|k| point[k] - positions[ci.atom][k]);
                    let gradient = ci.gradient(delta);
                    for axis in 0..3 {
                        let value = gradient[axis] * src;
                        force[3 * ci.atom + axis] -= value;
                        force[3 * b + axis] += value;
                    }
                }
                Ok(())
            },
        )?;
        Ok(force)
    };

    let mut total_force = vec![R::ZERO; 3 * positions.len()];
    // One task per atom on the context's workers, the parts added in atom order.
    let parts = integrals.context.run(|| {
        mandacaru_kernels::runtime::run_tasks((0..n_atoms).map(|b| move || compute_atom(b)))
            .into_iter()
            .collect::<Result<Vec<_>>>()
    })?;
    for part in parts {
        for (tot, val) in total_force.iter_mut().zip(part) {
            *tot += val;
        }
    }
    Ok(total_force)
}

/// The force on the atoms from `sum_A coefficient[A] ionic[A]`.
pub(super) fn ionic_force<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
    coefficient: &[R],
) -> Result<Vec<R>> {
    let positions = integrals.geometry.positions();
    let mut force = vec![R::ZERO; 3 * positions.len()];
    for (b, &s) in setup.atoms.iter().enumerate() {
        let radius = setup.species[s].compensation_radius;
        sphere(
            radius,
            0.,
            IONIC[0],
            IONIC[1],
            IONIC[2],
            |offset, r, weight| {
                let point: [f64; 3] = std::array::from_fn(|i| positions[b][i] + offset[i]);
                let offset_in = offset.map(R::constant);
                let source: R = chunked_sum(
                    channels
                        .iter()
                        .enumerate()
                        .filter(|(_, c)| c.atom == b)
                        .map(|(i, c)| {
                            coefficient[i]
                                * shape_at(R::constant(r), R::constant(radius), c.l)
                                * harmonic(c.l, c.m, offset_in)
                                * R::constant(weight)
                        }),
                );
                if source == R::ZERO {
                    return Ok(());
                }
                for (a, &sa) in setup.atoms.iter().enumerate().filter(|(a, _)| *a != b) {
                    let delta: [f64; 3] = std::array::from_fn(|k| point[k] - positions[a][k]);
                    let delta = delta.map(R::constant);
                    let d = distance(delta, [R::ZERO; 3]);
                    let slope = local_slope_in(&setup.species[sa], d);
                    for axis in 0..3 {
                        let value = source * slope * delta[axis] / d;
                        force[3 * a + axis] -= value;
                        force[3 * b + axis] += value;
                    }
                }
                Ok(())
            },
        )?;
    }
    Ok(force)
}

/// The force on the multipole atoms from `sum_k weight[A][k] dphi_A(k)/dR`, the
/// field of multipole `A` summed against a grid weight per multipole.
pub(super) fn field_force<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
    weight: impl Fn(usize, usize) -> R + Sync,
) -> Result<Vec<R>> {
    let positions = integrals.geometry.positions();
    let n = integrals.grid.index.points();
    let dv = R::constant(integrals.grid.index.dv());
    let nch = channels.len();

    let compute_channel = |a: usize| -> [R; 3] {
        let channel = &channels[a];
        let center = positions[channel.atom];
        let mut sum = [(); 3].map(|_| RunningSum::<R>::new());
        for k in 0..n {
            let w = weight(a, k);
            if w == R::ZERO {
                continue;
            }
            let point = integrals.grid.point(k);
            let delta = std::array::from_fn(|i| point[i] - center[i]);
            let gradient = channel.gradient(delta);
            for axis in 0..3 {
                sum[axis].add(-(w * gradient[axis]));
            }
        }
        sum.map(|s| s.value())
    };

    let mut force = vec![R::ZERO; 3 * positions.len()];
    // One task per multipole channel on the context's workers, the sums added in channel order.
    let sums: Vec<[R; 3]> = integrals.context.run(|| {
        mandacaru_kernels::runtime::run_tasks((0..nch).map(|a| move || compute_channel(a)))
    });
    for (channel, sum) in channels.iter().zip(sums) {
        for axis in 0..3 {
            force[3 * channel.atom + axis] += dv * sum[axis];
        }
    }
    Ok(force)
}

/// The quadrature points of a compensation sphere whose gradients are formed at once.
const ELECTROSTATIC_BLOCK: usize = 256;

/// [`electrostatic_force`] split at its weights: with `P_ij[axis] = sum_p a_j(p) d c_i(p) / d axis`
/// over the quadrature of the compensation sphere of the atom of multipole `j`, for every multipole
/// `i` of another atom, the entry of the pair `i < j` is `P_ij - P_ji`. It depends on the model and
/// the geometry alone; [`electrostatic_apply`] contracts it with a symmetric weight matrix.
pub(super) fn electrostatic_pairs<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
) -> Result<Vec<R>> {
    let positions = integrals.geometry.positions();
    let n_atoms = setup.atoms.len();
    let nch = channels.len();
    let compute_atom = |b: usize| -> Result<Vec<R>> {
        let radius = setup.species[setup.atoms[b]].compensation_radius;
        let mut pairs = vec![R::ZERO; nch * nch * 3];
        let own: Vec<(usize, usize, i32)> = channels
            .iter()
            .enumerate()
            .filter(|(_, c)| c.atom == b)
            .map(|(j, c)| (j, c.l, c.m))
            .collect();
        let other: Vec<usize> = (0..nch).filter(|&i| channels[i].atom != b).collect();
        if own.is_empty() || other.is_empty() {
            return Ok(pairs);
        }
        // The quadrature points come in blocks: `slopes` holds, per point, the three gradient
        // components of every multipole of another atom and `shapes` the weighted shapes of the
        // sphere's own multipoles; one product per block adds their outer sums to `sums`.
        let rows = 3 * other.len();
        let mut slopes = vec![R::ZERO; rows * ELECTROSTATIC_BLOCK];
        let mut shapes = vec![R::ZERO; own.len() * ELECTROSTATIC_BLOCK];
        let mut sums = DMatrix::<R>::zeros(rows, own.len());
        let mut held = 0;
        let flush = |held: usize, slopes: &[R], shapes: &[R], sums: &mut DMatrix<R>| {
            if held > 0 {
                let slopes = DMatrixView::from_slice(&slopes[..rows * held], rows, held);
                let shapes = DMatrixView::from_slice(&shapes[..own.len() * held], own.len(), held);
                sums.gemm(R::ONE, &slopes, &shapes.transpose(), R::ONE);
            }
        };
        sphere(
            radius,
            0.,
            ELECTROSTATIC[0],
            ELECTROSTATIC[1],
            ELECTROSTATIC[2],
            |offset, r, weight| {
                let column = &mut shapes[held * own.len()..(held + 1) * own.len()];
                let mut any_non_zero = false;
                for (value, &(_, l, m)) in column.iter_mut().zip(&own) {
                    *value = weighted_shape::<R>((r, radius, weight), (l, m), offset);
                    any_non_zero |= *value != R::ZERO;
                }
                if !any_non_zero {
                    return Ok(());
                }
                let point: [f64; 3] = std::array::from_fn(|i| positions[b][i] + offset[i]);
                let column = &mut slopes[held * rows..(held + 1) * rows];
                for (slot, &i) in other.iter().enumerate() {
                    let delta = std::array::from_fn(|k| point[k] - positions[channels[i].atom][k]);
                    let gradient = channels[i].gradient(delta);
                    column[3 * slot..3 * slot + 3].copy_from_slice(&gradient);
                }
                held += 1;
                if held == ELECTROSTATIC_BLOCK {
                    flush(held, &slopes, &shapes, &mut sums);
                    held = 0;
                }
                Ok(())
            },
        )?;
        flush(held, &slopes, &shapes, &mut sums);
        for (slot, &i) in other.iter().enumerate() {
            for (column, &(j, _, _)) in own.iter().enumerate() {
                for axis in 0..3 {
                    pairs[(i * nch + j) * 3 + axis] = sums[(3 * slot + axis, column)];
                }
            }
        }
        Ok(pairs)
    };
    let mut total = vec![R::ZERO; nch * nch * 3];
    integrals
        .context
        .run(|| {
            mandacaru_kernels::runtime::run_tasks((0..n_atoms).map(|b| move || compute_atom(b)))
                .into_iter()
                .collect::<Result<Vec<_>>>()
        })?
        .into_iter()
        .for_each(|part| total.iter_mut().zip(part).for_each(|(t, v)| *t += v));
    // The weights of the Coulomb form are symmetric, so the pair `(i, j)` and `(j, i)` act through
    // `P_ij - P_ji` alone: one antisymmetric entry per pair of multipoles of different atoms.
    let mut packed = Vec::with_capacity(3 * nch * nch.saturating_sub(1) / 2);
    for i in 0..nch {
        for j in i + 1..nch {
            for axis in 0..3 {
                packed.push(total[(i * nch + j) * 3 + axis] - total[(j * nch + i) * 3 + axis]);
            }
        }
    }
    Ok(packed)
}

/// The force of [`electrostatic_force`] for the symmetric `weights`, from the `pairs` of
/// [`electrostatic_pairs`].
pub(super) fn electrostatic_apply<R: MolecularReal>(
    channels: &[Channel<'_, R>],
    pairs: &[R],
    weights: &DMatrix<R>,
    atoms: usize,
) -> Vec<R> {
    let mut force = vec![R::ZERO; 3 * atoms];
    let mut entries = pairs.chunks_exact(3);
    for (i, ci) in channels.iter().enumerate() {
        for (j, cj) in channels.iter().enumerate().skip(i + 1) {
            let Some(entry) = entries.next() else {
                return force;
            };
            let w = weights[(i, j)];
            if w == R::ZERO || ci.atom == cj.atom {
                continue;
            }
            for (axis, e) in entry.iter().enumerate() {
                let value = w * *e;
                force[3 * ci.atom + axis] -= value;
                force[3 * cj.atom + axis] += value;
            }
        }
    }
    force
}

/// [`ionic_force`] split at its coefficients: `pairs[(i * atoms + a) * 3 + axis]` is the quadrature
/// sum of `shape_i harmonic_i weight` against the slope of the local potential of atom `a` (not
/// the atom of multipole `i`) along `axis`. It depends on the model and the geometry alone;
/// [`ionic_apply`] contracts it with the coefficient of every multipole.
pub(super) fn ionic_pairs<R: MolecularReal>(
    setup: &Setup,
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
) -> Result<Vec<R>> {
    let positions = integrals.geometry.positions();
    let atoms = setup.atoms.len();
    let mut pairs = vec![R::ZERO; channels.len() * atoms * 3];
    for (b, &s) in setup.atoms.iter().enumerate() {
        let radius = setup.species[s].compensation_radius;
        let own: Vec<usize> = (0..channels.len())
            .filter(|&i| channels[i].atom == b)
            .collect();
        if own.is_empty() {
            continue;
        }
        sphere(
            radius,
            0.,
            IONIC[0],
            IONIC[1],
            IONIC[2],
            |offset, r, weight| {
                let point: [f64; 3] = std::array::from_fn(|i| positions[b][i] + offset[i]);
                let sources: Vec<R> = own
                    .iter()
                    .map(|&i| {
                        let c = &channels[i];
                        weighted_shape::<R>((r, radius, weight), (c.l, c.m), offset)
                    })
                    .collect();
                for (a, &sa) in setup.atoms.iter().enumerate().filter(|(a, _)| *a != b) {
                    let delta: [f64; 3] = std::array::from_fn(|k| point[k] - positions[a][k]);
                    let delta = delta.map(R::constant);
                    let d = distance(delta, [R::ZERO; 3]);
                    let slope = local_slope_in(&setup.species[sa], d);
                    for (&i, &source) in own.iter().zip(&sources) {
                        if source == R::ZERO {
                            continue;
                        }
                        for axis in 0..3 {
                            pairs[(i * atoms + a) * 3 + axis] += source * slope * delta[axis] / d;
                        }
                    }
                }
                Ok(())
            },
        )?;
    }
    Ok(pairs)
}

/// The force of [`ionic_force`] for `coefficient`, from the `pairs` of [`ionic_pairs`].
pub(super) fn ionic_apply<R: MolecularReal>(
    channels: &[Channel<'_, R>],
    pairs: &[R],
    coefficient: &[R],
    atoms: usize,
) -> Vec<R> {
    let mut force = vec![R::ZERO; 3 * atoms];
    for (i, c) in channels.iter().enumerate() {
        if coefficient[i] == R::ZERO {
            continue;
        }
        for a in (0..atoms).filter(|&a| a != c.atom) {
            for axis in 0..3 {
                let value = coefficient[i] * pairs[(i * atoms + a) * 3 + axis];
                force[3 * a + axis] -= value;
                force[3 * c.atom + axis] += value;
            }
        }
    }
    force
}

/// The force on the multipole atoms from `sum_k weight[A](k) dphi_A(k)/dR` for a weight that is a
/// pair density of the basis, `weight[A](k) = sum_bc pairs[A][b, c] chi_b(k) chi_c(k)`, split at the
/// pair matrices: `pairs[a][axis][(b, c)] = sum_k d phi_a(k) / d axis chi_b(k) chi_c(k)`, the
/// gradient of the field of multipole `a` against the pair density of the basis, from the stored
/// basis samples one block of points at a time, the multipoles shared out over the context's
/// workers (each with a `block x m` scratch). The matrices are symmetric, so each is kept as its
/// upper triangle, column by column, with the off-diagonal entries doubled. It depends on the
/// model and the geometry alone; [`field_apply`] contracts it with symmetric pair matrices.
pub(super) fn field_pairs<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
) -> Result<Vec<[Vec<R>; 3]>> {
    let ctx = &integrals.context;
    let positions = integrals.geometry.positions();
    let (n, m, nch) = (integrals.grid.index.points(), integrals.m(), channels.len());
    let mut pairs: Vec<[Vec<R>; 3]> = (0..nch)
        .map(|_| [(); 3].map(|_| vec![R::ZERO; m * (m + 1) / 2]))
        .collect();
    let mut samples = SampleBlocks::<R>::new_in(ctx, &integrals.samples, m, n)?;
    let stride = samples.block();
    let workers = ctx.width().max(1).min(nch.max(1));
    let share = nch.div_ceil(workers).max(1);
    let mut scratch = Vec::with_capacity(workers);
    for _ in 0..workers {
        scratch.push(ctx.allocate::<R>(product(&[stride, m])?)?);
    }
    for start in (0..n).step_by(stride) {
        let width = samples.load(start)?;
        let chi = DMatrixView::from_slice(samples.values(), stride, m);
        let chi = chi.rows(0, width);
        let chi_t = chi.transpose();
        let advance = |first: usize, group: &mut [[Vec<R>; 3]], scratch: &mut [R]| {
            let mut block = DMatrix::<R>::zeros(m, m);
            for (offset, trio) in group.iter_mut().enumerate() {
                let a = first + offset;
                let center = positions[channels[a].atom];
                let mut gradient = [(); 3].map(|_| vec![R::ZERO; width]);
                for k in 0..width {
                    let point = integrals.grid.point(start + k);
                    let delta = std::array::from_fn(|i| point[i] - center[i]);
                    let g = channels[a].gradient(delta);
                    for axis in 0..3 {
                        gradient[axis][k] = g[axis];
                    }
                }
                for (axis, weights) in gradient.iter().enumerate() {
                    let mut y = DMatrixViewMut::from_slice(scratch, stride, m);
                    let mut y = y.rows_mut(0, width);
                    for b in 0..m {
                        for ((v, c), w) in y
                            .column_mut(b)
                            .iter_mut()
                            .zip(chi.column(b).iter())
                            .zip(weights)
                        {
                            *v = *c * *w;
                        }
                    }
                    block.gemm(R::ONE, &chi_t, &y, R::ZERO);
                    let mut packed = trio[axis].iter_mut();
                    for c in 0..m {
                        for b in 0..=c {
                            if let Some(entry) = packed.next() {
                                *entry +=
                                    block[(b, c)] * if b == c { R::ONE } else { R::constant(2.) };
                            }
                        }
                    }
                }
            }
        };
        ctx.run(|| {
            mandacaru_kernels::runtime::region(|scope| {
                for (g, (group, buffer)) in
                    pairs.chunks_mut(share).zip(scratch.iter_mut()).enumerate()
                {
                    let advance = &advance;
                    scope.spawn(move || advance(g * share, group, buffer.as_mut_slice()));
                }
            });
        });
    }
    Ok(pairs)
}

/// The force of the field gradient for the pair matrices `centers` (one per multipole), from the
/// `pairs` of [`field_pairs`].
pub(super) fn field_apply<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
    pairs: &[[Vec<R>; 3]],
    centers: &[DMatrix<R>],
) -> Vec<R> {
    let dv = R::constant(integrals.grid.index.dv());
    let mut force = vec![R::ZERO; 3 * integrals.geometry.positions().len()];
    for ((channel, trio), center) in channels.iter().zip(pairs).zip(centers) {
        for (axis, pair) in trio.iter().enumerate() {
            let mut packed = pair.iter();
            let mut sum = R::ZERO;
            for c in 0..center.ncols() {
                for b in 0..=c {
                    if let Some(entry) = packed.next() {
                        sum += center[(b, c)] * *entry;
                    }
                }
            }
            force[3 * channel.atom + axis] -= dv * sum;
        }
    }
    force
}

/// Fill `out` (`n` values per row) with `-sum_A phi_A(k) sum_j xq[A][i][j] psi_j(k)`,
/// the compensation part of the exchange action on every occupied orbital, and
/// the Coulomb potential `sum_A q[A] phi_A(k)` of the compensation charges.
pub(super) fn grid_actions<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    channels: &[Channel<'_, R>],
    moments: &Moments<R>,
    occupied: &[Occupied<R>],
    psi: &[R],
    exchange: Option<&mut [R]>,
    coulomb: &mut [R],
) -> Result<()> {
    let n = integrals.grid.index.points();
    let nocc = occupied.len();
    let mut field = integrals.context.allocate::<R>(n)?;
    let mut exchange = exchange;
    for (a, channel) in channels.iter().enumerate() {
        grid_field(integrals, channel, field.as_mut_slice());
        for (c, f) in coulomb.iter_mut().zip(field.as_slice()) {
            *c += moments.q[a] * *f;
        }
        if let Some(action) = exchange.as_deref_mut() {
            for i in 0..nocc {
                for j in 0..nocc {
                    if occupied[i].spin != occupied[j].spin {
                        continue;
                    }
                    let element = moments.xq[(a * nocc + i) * nocc + j];
                    if element == R::ZERO {
                        continue;
                    }
                    for k in 0..n {
                        action[i * n + k] -= element * field.as_slice()[k] * psi[j * n + k];
                    }
                }
            }
        }
    }
    Ok(())
}
