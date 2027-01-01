//! Two-component plane-wave states: the ground state of a crystal with a spinor Hamiltonian
//! (noncollinear magnetization, the spin-orbit term of the fully relativistic datasets).
//!
//! A band is `psi = (c_alpha, c_beta)`, `2 n_G` coefficients, alpha block first. With the local
//! potential in its Pauli channels `(v_0, v_x, v_y, v_z)` and the spin-orbit term of the dataset
//! (`sum |p_i> W_ij <p_j|` over the j-resolved projectors, the angular algebra of
//! [`mandacaru_models::spin_orbit::pair`] with identity projections)
//!
//! ```text
//! S = 1 x (1 + P dS P^H)
//! H = 1 x (T + P (D_ion + sum_a w_a B_a) P^H) + (v_0 + sigma . v) + P_so W P_so^H
//! ```
//!
//! the scalar parts of the collinear route acting on each spin block. The density is the four
//! Pauli fields `n = |psi_a|^2 + |psi_b|^2`, `m_x = 2 Re(psi_a psi_b^*)`, `m_y = -2 Im(psi_a
//! psi_b^*)`, `m_z = |psi_a|^2 - |psi_b|^2` (the orbital crystal's `component`); the compensation
//! moments are those of the charge. A time-reversal-symmetric crystal has the charge channel
//! alone, as in the orbital route.

use super::{
    basis::Basis,
    gather::{self, Layout},
    projectors::{species_tables, Projections},
    scf::{
        coupling, grid_integral, is_converged, short_range_grid, solve_bands, uses_rmm,
        with_occupations, Mixer, EIGEN_RESIDUAL_FACTOR,
    },
    PlaneWaveResult, Request, Start,
};
use crate::{
    input::Crystal,
    invalid,
    real::PeriodicReal,
    setup::{spin_orbit::labels, PeriodicSetup},
    solver::{
        fields::{
            electrostatic_energy_in, exchange_correlation_in, local_potential_in, sym_pauli_fields,
            sym_spin_fields,
        },
        smeared_occupations_in, Options,
    },
};
use mandacaru_communications::Ranks;
use mandacaru_math::{
    block_eigen::{HermitianPair, Options as EigenOptions, Stop},
    fft::Fft3,
    random::Rng,
    running_sum,
    wave_sphere::WaveSphere,
    Buffer, Context, Real, Result,
};
use mandacaru_models::spin_orbit::{channels, pair, Projectors};
use nalgebra::DMatrix;
use num_complex::Complex;

/// How many bands one pass of the local term transforms together.
const CHUNK: usize = 2;

type Block<R> = DMatrix<Complex<R>>;

/// `[[v0 + vz, vx - i vy], [vx + i vy, v0 - vz]]` applied to the two components `(a, b)` on the
/// grid, in place: one channel is the same scalar potential on both.
fn pauli_product<R: Real>(
    potential: &[R],
    channels: usize,
    points: usize,
    a: &mut [Complex<R>],
    b: &mut [Complex<R>],
) {
    for r in 0..points {
        let (ua, ub) = (a[r], b[r]);
        let v0 = potential[r];
        if channels == 1 {
            a[r] = ua.scale(v0);
            b[r] = ub.scale(v0);
        } else {
            let (vx, vy, vz) = (
                potential[points + r],
                potential[2 * points + r],
                potential[3 * points + r],
            );
            let off = Complex::new(vx, -vy);
            a[r] = ua.scale(v0 + vz) + off * ub;
            b[r] = ub.scale(v0 - vz) + off.conj() * ua;
        }
    }
}

/// The spin-orbit term in projector space: the projections of the plane waves on the j-resolved
/// projectors and `W` as its four spin blocks (`c x c` each, `W_st`, `s` the row spin).
pub struct SpinOrbit<R: Real> {
    pub projections: Projections<R>,
    pub blocks: [[Block<R>; 2]; 2],
}

impl<R: Real> SpinOrbit<R> {
    /// The term of `setup`, or `None` for a dataset without one (a scalar-relativistic set run as
    /// a spinor).
    pub fn new(
        ctx: &Context,
        setup: &PeriodicSetup,
        basis: &Basis<R>,
        tables: &[mandacaru_paw::reciprocal_tables::SpeciesTables],
    ) -> Result<Option<Self>> {
        let count = setup.spin_orbit_projectors.len();
        if count == 0 || setup.spin_orbit_couplings.is_empty() {
            return Ok(None);
        }
        let found = channels(
            ctx,
            &labels(&setup.spin_orbit_projectors),
            &setup.spin_orbit_couplings,
            false,
        )?;
        if found.is_empty() {
            return Ok(None);
        }
        let zero = Complex::new(R::ZERO, R::ZERO);
        let mut identity = vec![zero; count * count];
        for i in 0..count {
            identity[i * count + i] = Complex::new(R::ONE, R::ZERO);
        }
        // `(2, count, 2, count)` row-major: the `2 count x 2 count` matrix, spin-major.
        let w = pair(
            ctx,
            Projectors {
                left: &identity,
                right: &identity,
                rows: count,
                columns: count,
                count,
            },
            &found,
            true,
        )?;
        let width = 2 * count;
        let block = |s: usize, t: usize| {
            DMatrix::from_fn(count, count, |i, j| {
                w.as_slice()[(s * count + i) * width + t * count + j]
            })
        };
        Ok(Some(Self {
            projections: Projections::spin_orbit(ctx, setup, basis, tables)?,
            blocks: [[block(0, 0), block(0, 1)], [block(1, 0), block(1, 1)]],
        }))
    }

    /// `W (P^H x)` of the two spin blocks of `x`: the spin-orbit term in projector space.
    fn apply(&self, k: usize, a: &Block<R>, b: &Block<R>) -> (Block<R>, Block<R>) {
        let p = self.projections.matrix(k);
        let (sa, sb) = (p.adjoint() * a, p.adjoint() * b);
        let ta = &self.blocks[0][0] * &sa + &self.blocks[0][1] * &sb;
        let tb = &self.blocks[1][0] * &sa + &self.blocks[1][1] * &sb;
        (p * ta, p * tb)
    }

    /// `sum_b f_b <c_b| h_so |c_b>` of the weighted bands.
    fn energy(&self, k: usize, vectors: &Block<R>, occupations: &[R], weight: R) -> R {
        let n = vectors.nrows() / 2;
        let p = self.projections.matrix(k);
        let (a, b) = (
            vectors.rows(0, n).into_owned(),
            vectors.rows(n, n).into_owned(),
        );
        let (sa, sb) = (p.adjoint() * a, p.adjoint() * b);
        let ta = &self.blocks[0][0] * &sa + &self.blocks[0][1] * &sb;
        let tb = &self.blocks[1][0] * &sa + &self.blocks[1][1] * &sb;
        let mut total = R::ZERO;
        for (band, &f) in occupations.iter().enumerate() {
            let value: Complex<R> = sa
                .column(band)
                .iter()
                .zip(ta.column(band).iter())
                .map(|(x, y)| x.conj() * *y)
                .chain(
                    sb.column(band)
                        .iter()
                        .zip(tb.column(band).iter())
                        .map(|(x, y)| x.conj() * *y),
                )
                .fold(Complex::new(R::ZERO, R::ZERO), |s, t| s + t);
            total += weight * f * value.re;
        }
        total
    }
}

/// The Hamiltonian and overlap of one k-point of a spinor crystal.
pub struct SpinorOperator<'a, R: Real> {
    sphere: &'a WaveSphere,
    kinetic: &'a [R],
    projections: &'a Block<R>,
    coupling: &'a Block<R>,
    overlap: &'a Block<R>,
    spin_orbit: Option<(&'a SpinOrbit<R>, usize)>,
    /// The DFT+U operator in projector space as its four spin blocks (`p x p` each, the row spin
    /// first), when the correction is on.
    hubbard: Option<&'a [[Block<R>; 2]; 2]>,
    /// The Pauli channels of the local potential on the grid, one block of `n` per channel (one
    /// channel: the same charge potential on both spins; four: `v_0, v_x, v_y, v_z`).
    potential: &'a [R],
    channels: usize,
    /// The compressed exact exchange of a hybrid, `sqrt(fraction) xi` (`2 n_G x bands`): `H`
    /// takes `-xi xi^+`.
    exchange: Option<&'a Block<R>>,
    /// A meta-GGA's `v_tau` in the same Pauli channels as the local potential, and the `k + G` of
    /// the plane waves (three per wave).
    kinetic_potential: Option<(&'a [R], &'a [R])>,
    fft: &'a mut Fft3<R>,
    boxes: Buffer<Complex<R>>,
}

impl<'a, R: Real> SpinorOperator<'a, R> {
    /// The operator with the compressed exchange `-xi xi^+` of a hybrid functional.
    pub fn with_exchange(mut self, xi: &'a Block<R>) -> Self {
        self.exchange = Some(xi);
        self
    }

    /// The operator with a meta-GGA's `v_tau` (`channels * n` values on the grid) and the `k + G`
    /// of the plane waves.
    pub fn with_kinetic_potential(mut self, v_tau: &'a [R], momenta: &'a [R]) -> Self {
        self.kinetic_potential = Some((v_tau, momenta));
        self
    }

    /// `out += -1/2 sum_a i q_a [v_tau (i q_a x)]` on the two spin blocks of `x`, `v_tau` acting as
    /// the local potential does: the Pauli channels combine the components.
    fn kinetic_term(&mut self, x: &Block<R>, out: &mut Block<R>) -> Result<()> {
        let Some((v_tau, momenta)) = self.kinetic_potential else {
            return Ok(());
        };
        let n = self.sphere.len();
        let volume = self.sphere.box_len();
        let bands = x.ncols();
        let points = v_tau.len() / self.channels;
        let half = R::constant(0.5);
        let zero = Complex::new(R::ZERO, R::ZERO);
        let mut source = vec![zero; CHUNK * n];
        let mut gathered = vec![zero; CHUNK * n];
        let mut start = 0;
        while start < bands {
            let count = CHUNK.min(bands - start);
            for axis in 0..3 {
                for spin in 0..2 {
                    for band in 0..count {
                        let at = (start + band) * 2 * n + spin * n;
                        let column = &x.as_slice()[at..at + n];
                        for ((to, from), q) in source[band * n..(band + 1) * n]
                            .iter_mut()
                            .zip(column)
                            .zip(momenta.chunks_exact(3))
                        {
                            *to = Complex::new(-q[axis] * from.im, q[axis] * from.re);
                        }
                    }
                    let boxes = &mut self.boxes.as_mut_slice()
                        [spin * count * volume..(spin + 1) * count * volume];
                    self.sphere.scatter(count, &source[..count * n], boxes)?;
                    for one in boxes.chunks_exact_mut(volume) {
                        self.fft.transform(one, true)?;
                    }
                }
                let (alpha, beta) =
                    self.boxes.as_mut_slice()[..2 * count * volume].split_at_mut(count * volume);
                for (a, b) in alpha
                    .chunks_exact_mut(volume)
                    .zip(beta.chunks_exact_mut(volume))
                {
                    pauli_product(v_tau, self.channels, points, a, b);
                }
                for spin in 0..2 {
                    let boxes = &mut self.boxes.as_mut_slice()
                        [spin * count * volume..(spin + 1) * count * volume];
                    for one in boxes.chunks_exact_mut(volume) {
                        self.fft.transform(one, false)?;
                    }
                    self.sphere
                        .gather(count, boxes, &mut gathered[..count * n])?;
                    for band in 0..count {
                        let at = (start + band) * 2 * n + spin * n;
                        let target = &mut out.as_mut_slice()[at..at + n];
                        for ((to, from), q) in target
                            .iter_mut()
                            .zip(&gathered[band * n..(band + 1) * n])
                            .zip(momenta.chunks_exact(3))
                        {
                            // -1/2 i q_axis F
                            *to +=
                                Complex::new(half * q[axis] * from.im, -half * q[axis] * from.re);
                        }
                    }
                }
            }
            start += count;
        }
        Ok(())
    }

    /// The operator of k-point `k`, whose plane waves are `sphere`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: &Context,
        sphere: &'a WaveSphere,
        kinetic: &'a [R],
        projections: &'a Block<R>,
        coupling: &'a Block<R>,
        overlap: &'a Block<R>,
        spin_orbit: Option<(&'a SpinOrbit<R>, usize)>,
        hubbard: Option<&'a [[Block<R>; 2]; 2]>,
        potential: &'a [R],
        channels: usize,
        fft: &'a mut Fft3<R>,
    ) -> Result<Self> {
        if !matches!(channels, 1 | 4) {
            return Err(invalid("a spinor local potential has one or four channels"));
        }
        let boxes = ctx.allocate::<Complex<R>>(2 * CHUNK * sphere.box_len())?;
        Ok(Self {
            sphere,
            kinetic,
            projections,
            coupling,
            overlap,
            spin_orbit,
            hubbard,
            potential,
            channels,
            exchange: None,
            kinetic_potential: None,
            fft,
            boxes,
        })
    }

    /// `out += v x` of the two spin blocks of the bands of `x`.
    fn local(&mut self, x: &Block<R>, out: &mut Block<R>) -> Result<()> {
        let n = self.sphere.len();
        let volume = self.sphere.box_len();
        let bands = x.ncols();
        let points = self.potential.len() / self.channels;
        let zero = Complex::new(R::ZERO, R::ZERO);
        let mut half = vec![zero; CHUNK * n];
        let mut gathered = vec![zero; CHUNK * n];
        let mut start = 0;
        while start < bands {
            let count = CHUNK.min(bands - start);
            for spin in 0..2 {
                for band in 0..count {
                    let column = &x.as_slice()[(start + band) * 2 * n..(start + band + 1) * 2 * n];
                    half[band * n..(band + 1) * n]
                        .copy_from_slice(&column[spin * n..(spin + 1) * n]);
                }
                let boxes = &mut self.boxes.as_mut_slice()
                    [spin * count * volume..(spin + 1) * count * volume];
                self.sphere.scatter(count, &half[..count * n], boxes)?;
                for one in boxes.chunks_exact_mut(volume) {
                    self.fft.transform(one, true)?;
                }
            }
            let (alpha, beta) =
                self.boxes.as_mut_slice()[..2 * count * volume].split_at_mut(count * volume);
            for (a, b) in alpha
                .chunks_exact_mut(volume)
                .zip(beta.chunks_exact_mut(volume))
            {
                for r in 0..points {
                    let (ua, ub) = (a[r], b[r]);
                    let v0 = self.potential[r];
                    if self.channels == 1 {
                        a[r] = ua.scale(v0);
                        b[r] = ub.scale(v0);
                    } else {
                        let (vx, vy, vz) = (
                            self.potential[points + r],
                            self.potential[2 * points + r],
                            self.potential[3 * points + r],
                        );
                        // [[v0 + vz, vx - i vy], [vx + i vy, v0 - vz]]
                        let off = Complex::new(vx, -vy);
                        a[r] = ua.scale(v0 + vz) + off * ub;
                        b[r] = ub.scale(v0 - vz) + off.conj() * ua;
                    }
                }
            }
            for spin in 0..2 {
                let boxes = &mut self.boxes.as_mut_slice()
                    [spin * count * volume..(spin + 1) * count * volume];
                for one in boxes.chunks_exact_mut(volume) {
                    self.fft.transform(one, false)?;
                }
                self.sphere
                    .gather(count, boxes, &mut gathered[..count * n])?;
                for band in 0..count {
                    let target = &mut out.as_mut_slice()[(start + band) * 2 * n + spin * n
                        ..(start + band) * 2 * n + (spin + 1) * n];
                    for (to, from) in target.iter_mut().zip(&gathered[band * n..(band + 1) * n]) {
                        *to += *from;
                    }
                }
            }
            start += count;
        }
        Ok(())
    }
}

impl<R: Real> HermitianPair<R> for SpinorOperator<'_, R> {
    fn dimension(&self) -> usize {
        2 * self.sphere.len()
    }

    fn apply_h(&mut self, x: &Block<R>, out: &mut Block<R>) -> Result<()> {
        let n = self.sphere.len();
        let bands = x.ncols();
        let (a, b) = (x.rows(0, n).into_owned(), x.rows(n, n).into_owned());
        let (pa, pb) = (
            self.projections * (self.coupling * (self.projections.adjoint() * &a)),
            self.projections * (self.coupling * (self.projections.adjoint() * &b)),
        );
        let mut result = DMatrix::from_element(2 * n, bands, Complex::new(R::ZERO, R::ZERO));
        result.rows_mut(0, n).copy_from(&pa);
        result.rows_mut(n, n).copy_from(&pb);
        if let Some((term, k)) = self.spin_orbit {
            let (ta, tb) = term.apply(k, &a, &b);
            let mut upper = result.rows_mut(0, n);
            upper += ta;
            let mut lower = result.rows_mut(n, n);
            lower += tb;
        }
        if let Some(blocks) = self.hubbard {
            let p = self.projections;
            let (sa, sb) = (p.adjoint() * &a, p.adjoint() * &b);
            let ta = &blocks[0][0] * &sa + &blocks[0][1] * &sb;
            let tb = &blocks[1][0] * &sa + &blocks[1][1] * &sb;
            let mut upper = result.rows_mut(0, n);
            upper += p * ta;
            let mut lower = result.rows_mut(n, n);
            lower += p * tb;
        }
        for (mut column, source) in result.column_iter_mut().zip(x.column_iter()) {
            for g in 0..2 * n {
                column[g] += source[g].scale(self.kinetic[g % n]);
            }
        }
        self.local(x, &mut result)?;
        self.kinetic_term(x, &mut result)?;
        if let Some(xi) = self.exchange {
            result -= xi * (xi.adjoint() * x);
        }
        *out = result;
        Ok(())
    }

    fn apply_s(&mut self, x: &Block<R>, out: &mut Block<R>) -> Result<()> {
        let n = self.sphere.len();
        let (a, b) = (x.rows(0, n).into_owned(), x.rows(n, n).into_owned());
        let mut result = x.clone();
        let (ra, rb) = (
            self.projections * (self.overlap * (self.projections.adjoint() * &a)),
            self.projections * (self.overlap * (self.projections.adjoint() * &b)),
        );
        let mut upper = result.rows_mut(0, n);
        upper += ra;
        let mut lower = result.rows_mut(n, n);
        lower += rb;
        *out = result;
        Ok(())
    }

    /// The scalar preconditioner on the two spin blocks, with one kinetic reference energy for
    /// the whole spinor.
    fn precondition(&self, residual: &[Complex<R>], _value: R, out: &mut [Complex<R>]) {
        let n = self.sphere.len();
        let (mut weight, mut energy) = (R::ZERO, R::ZERO);
        for (g, r) in residual.iter().enumerate() {
            let norm = r.norm_sqr();
            weight += norm;
            energy += norm * self.kinetic[g % n];
        }
        let floor = R::constant(1e-3);
        let reference = if weight > R::ZERO {
            let mean = energy / weight;
            if mean > floor {
                mean
            } else {
                floor
            }
        } else {
            R::ONE
        };
        let scale = R::constant(1.5) * reference;
        for (g, (o, r)) in out.iter_mut().zip(residual).enumerate() {
            let x = self.kinetic[g % n] / scale;
            let (x2, x3) = (x * x, x * x * x);
            let numerator = R::constant(27.)
                + R::constant(18.) * x
                + R::constant(12.) * x2
                + R::constant(8.) * x3;
            let k = numerator / (numerator + R::constant(16.) * x3 * x);
            *o = r.scale(k / scale);
        }
    }
}

/// The four spin blocks (`p x p` each, the row spin first) of the DFT+U operator of the shell
/// occupations `occupations` of a spinor crystal.
pub(super) fn hubbard_blocks<R: PeriodicReal>(
    spec: &crate::hubbard::Spec,
    medium: &Crystal<R>,
    occupations: &[Vec<Complex<R>>],
) -> Result<[[Block<R>; 2]; 2]> {
    let p = medium.p;
    let operator = spec
        .operators(medium, occupations)?
        .into_iter()
        .next()
        .ok_or_else(|| invalid("a spinor DFT+U run holds one operator"))?;
    let block =
        |s: usize, t: usize| DMatrix::from_fn(p, p, |i, j| operator[(s * p + i, t * p + j)]);
    Ok([[block(0, 0), block(0, 1)], [block(1, 0), block(1, 1)]])
}

/// The four spin blocks (`p x p`, the row spin first) of a `2p x 2p` spin-blocked operator.
pub(super) fn split_blocks<R: PeriodicReal>(operator: &Block<R>) -> [[Block<R>; 2]; 2] {
    let p = operator.nrows() / 2;
    let block = |s: usize, t: usize| operator.view((s * p, t * p), (p, p)).into_owned();
    [[block(0, 0), block(0, 1)], [block(1, 0), block(1, 1)]]
}

/// The sum of two spin-blocked operators.
pub(super) fn add_blocks<R: PeriodicReal>(
    a: Option<[[Block<R>; 2]; 2]>,
    b: [[Block<R>; 2]; 2],
) -> [[Block<R>; 2]; 2] {
    match a {
        None => b,
        Some(a) => {
            let [[a00, a01], [a10, a11]] = a;
            let [[b00, b01], [b10, b11]] = b;
            [[a00 + b00, a01 + b01], [a10 + b10, a11 + b11]]
        }
    }
}

/// What the re-diagonalization of the forces and the stress holds fixed: the operator's scalar
/// parts, its spin-orbit and DFT+U terms and the local potential in its Pauli channels.
pub(super) struct Frame<'a, R: PeriodicReal> {
    pub basis: &'a Basis<R>,
    pub projections: &'a Projections<R>,
    pub spin_orbit: Option<&'a SpinOrbit<R>>,
    pub couple: &'a Block<R>,
    pub augmentation: &'a Block<R>,
    pub hubbard: Option<&'a [[Block<R>; 2]; 2]>,
    pub potential: &'a [R],
    pub channels: usize,
    /// The compressed exchange of every k-point, for a hybrid.
    pub exchange: Option<&'a [Block<R>]>,
    /// A meta-GGA's `v_tau` in its Pauli channels.
    pub kinetic: Option<&'a [R]>,
}

/// The lowest levels of every k-point of `vectors` (two-component states, overwritten) at the
/// fixed `frame`: the unshifted levels, k-point by k-point.
pub(super) fn diagonalize_frozen<R: PeriodicReal>(
    ctx: &Context,
    frame: &Frame<'_, R>,
    fft: &mut Fft3<R>,
    vectors: &mut [Block<R>],
    options: &EigenOptions<R>,
    when: &str,
) -> Result<Vec<Vec<R>>> {
    let mut levels = Vec::with_capacity(vectors.len());
    for (k, start) in vectors.iter_mut().enumerate() {
        let mut operator = SpinorOperator::new(
            ctx,
            frame.basis.sphere(k),
            frame.basis.kinetic(k),
            frame.projections.matrix(k),
            frame.couple,
            frame.augmentation,
            frame.spin_orbit.map(|term| (term, k)),
            frame.hubbard,
            frame.potential,
            frame.channels,
            fft,
        )?;
        if let Some(xi) = frame.exchange {
            operator = operator.with_exchange(&xi[k]);
        }
        if let Some(v_tau) = frame.kinetic {
            let momenta = frame
                .basis
                .momenta(k)
                .ok_or_else(|| invalid("the basis holds no k + G for the meta-GGA operator"))?;
            operator = operator.with_kinetic_potential(v_tau, momenta);
        }
        let solution = solve_bands(ctx, &mut operator, start, options, false)?;
        if solution.stop == Stop::Stagnated {
            return Err(invalid(format!(
                "the eigensolver stagnated at k-point {k} in {when}"
            )));
        }
        levels.push(solution.values.clone());
        *start = solution.vectors;
    }
    Ok(levels)
}

/// How far past a fully polarized point (`|m| = n`) the functional is allowed to see a mixed
/// density, relative to the charge. Cutting exactly to `|m| = n` makes the minority frame density
/// exactly zero at every point of a polarized tail (35 to 55 percent of the grid of an H-He magnet),
/// where the functional's potential is singular and the iteration stalls at a residual of 1e-3;
/// a margin leaves those points to the clamp of the noncollinear lift. Measured on the H atom and
/// the H-He magnet: 1e-4 and 1e-3 cost 30 iterations, 1e-2 and 1e-1 about 21. A meta-GGA keeps the
/// exact cut (margin zero): its kinetic-energy density is bounded below by the cut density.
const POLARIZATION_MARGIN: f64 = 1e-2;

/// The Pauli fields `rho` (`[n | m]`, valence, with the partial `core` in the charge) as the
/// functional must see them: a mixed input density can hold a magnetization larger than its
/// charge (a negative minority frame density) or a negative charge in the tails, which no state
/// holds. There `|m|` is scaled to `n (1 + margin)` (a nearly fully polarized point)
/// or to zero where `n` is not positive, so the gradient terms of the functional never see the
/// sign noise of a tail (the collinear route's potential vanishes below zero for the same reason).
/// A density of states satisfies `|m| <= n`, so a converged state is returned as it is.
fn physical_pauli<R: PeriodicReal>(rho: &[R], core: &[R], n: usize, margin: f64) -> Vec<R> {
    let mut out = rho.to_vec();
    for k in 0..n {
        let total = rho[k] + core[k];
        let (mx, my, mz) = (rho[n + k], rho[2 * n + k], rho[3 * n + k]);
        let magnitude = (mx * mx + my * my + mz * mz).root();
        if magnitude <= R::ZERO {
            continue;
        }
        let allowed = total * R::constant(1. + margin);
        let scale = if total <= R::ZERO {
            R::ZERO
        } else if magnitude > allowed {
            allowed / magnitude
        } else {
            continue;
        };
        out[n + k] = mx * scale;
        out[2 * n + k] = my * scale;
        out[3 * n + k] = mz * scale;
    }
    out
}

/// The smooth charge `|psi_up|^2 + |psi_down|^2` of one band (`column`, the two components stacked)
/// of k-point `kpoint` on the grid, for the orbital density of a spinor state.
pub(super) fn band_charge<R: PeriodicReal>(
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    request: &Request,
    kpoint: usize,
    column: &Block<R>,
) -> Result<Vec<R>> {
    let ctx = &medium.context;
    let basis = Basis::<R>::new(ctx, setup, request.cutoff)?;
    let tables = species_tables(ctx, setup, &basis)?;
    let projections = Projections::new(ctx, setup, &basis, &tables)?;
    let mut fft = Fft3::<R>::new(ctx, medium.grid.index.shape())?;
    let n = medium.grid.index.points();
    let mut sums = Sums::<R>::new(ctx, 1, n, medium.p, n)?;
    sums.add(
        &mut fft,
        basis.sphere(kpoint),
        basis.kinetic(kpoint),
        projections.matrix(kpoint),
        None,
        column,
        &[R::ONE],
        R::ONE,
        R::constant(setup.lattice.determinant().abs()),
        1,
    )?;
    Ok(sums.rho)
}

/// The length of the total spin moment `sum_k w_k sum_i f_i <psi_i| sigma S |psi_i>` of the occupied
/// states, `S` the PAW overlap: the grid part and the compensation (sphere) part together, so a
/// one-electron atom reads one Bohr magneton. A grid integral of the Pauli field alone misses the
/// sphere part.
fn spin_moment<R: PeriodicReal>(
    vectors: &[Block<R>],
    occupations: &[Vec<R>],
    projections: &Projections<R>,
    overlap: &Block<R>,
    medium: &Crystal<R>,
) -> R {
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut total = [R::ZERO; 3];
    for (k, x) in vectors.iter().enumerate() {
        let waves = x.nrows() / 2;
        let (up, down) = (
            x.rows(0, waves).into_owned(),
            x.rows(waves, waves).into_owned(),
        );
        let p = projections.matrix(k);
        let (gu, gd) = (p.adjoint() * &up, p.adjoint() * &down);
        // <u|S|d> per band, and the diagonal <u|S|u>, <d|S|d>.
        let (ou, od) = (overlap * &gu, overlap * &gd);
        for (j, &f) in occupations[k].iter().enumerate() {
            let inner = |a: &DMatrix<Complex<R>>,
                         b: &DMatrix<Complex<R>>,
                         ga: &DMatrix<Complex<R>>,
                         ob: &DMatrix<Complex<R>>| {
                let mut sum = zero;
                for g in 0..waves {
                    sum += a[(g, j)].conj() * b[(g, j)];
                }
                for i in 0..ga.nrows() {
                    sum += ga[(i, j)].conj() * ob[(i, j)];
                }
                sum
            };
            let cross = inner(&up, &down, &gu, &od);
            let uu = inner(&up, &up, &gu, &ou).re;
            let dd = inner(&down, &down, &gd, &od).re;
            let w = medium.points[k].weight * f;
            total[0] += w * R::constant(2.) * cross.re;
            total[1] += w * R::constant(2.) * cross.im;
            total[2] += w * (uu - dd);
        }
    }
    (total[0] * total[0] + total[1] * total[1] + total[2] * total[2]).root()
}

/// The start block of a spinor k-point: bands alternate the spin of the lowest plane waves, so a
/// Kramers pair starts as a pair, with a small deterministic perturbation.
pub(super) fn start_block<R: Real>(n: usize, bands: usize, seed: u64) -> Block<R> {
    let mut rng = Rng(0x5eed_0000 + seed);
    let amplitude = 0.07 / ((2 * n) as f64).sqrt();
    DMatrix::from_fn(2 * n, bands, |i, j| {
        let base = if i == j / 2 + (j % 2) * n { 1. } else { 0. };
        Complex::new(
            R::constant(base + amplitude * rng.normal()),
            R::constant(amplitude * rng.normal()),
        )
    })
}

/// The running sums of the Pauli densities and the projector occupation of the states.
struct Sums<R: Real> {
    rho: Vec<R>,
    /// A meta-GGA's kinetic-energy density in the Pauli channels (empty without one).
    tau: Vec<R>,
    projected: Block<R>,
    /// The occupation matrix of the projectors with the spin: `2p x 2p`, spin-major, the rows of
    /// the first spin first (the DFT+U shells' `R_st`).
    projected_spin: Block<R>,
    kinetic: R,
    so: R,
    boxes: Buffer<Complex<R>>,
}

impl<R: Real> Sums<R> {
    fn new(
        ctx: &Context,
        channels: usize,
        points: usize,
        p: usize,
        box_len: usize,
    ) -> Result<Self> {
        Ok(Self {
            rho: vec![R::ZERO; channels * points],
            tau: Vec::new(),
            projected: DMatrix::from_element(p, p, Complex::new(R::ZERO, R::ZERO)),
            projected_spin: DMatrix::from_element(2 * p, 2 * p, Complex::new(R::ZERO, R::ZERO)),
            kinetic: R::ZERO,
            so: R::ZERO,
            boxes: ctx.allocate::<Complex<R>>(2 * CHUNK * box_len)?,
        })
    }

    /// The numbers of the sums, as the scalar travels between ranks.
    fn wire_len(&self) -> usize {
        self.rho.len()
            + self.tau.len()
            + 2 * self.projected.len()
            + 2 * self.projected_spin.len()
            + 2
    }

    /// The sums written into `out` (`wire_len()` numbers), in the order [`Sums::unpack`] reads
    /// them. A copy, no arithmetic.
    fn pack(&self, out: &mut [R]) {
        let mut at = 0;
        for part in [&self.rho, &self.tau] {
            out[at..at + part.len()].copy_from_slice(part);
            at += part.len();
        }
        for z in self.projected.iter().chain(self.projected_spin.iter()) {
            out[at] = z.re;
            out[at + 1] = z.im;
            at += 2;
        }
        out[at] = self.kinetic;
        out[at + 1] = self.so;
    }

    /// The sums read back from `from` (as written by [`Sums::pack`]), so that the next k-points
    /// are added to them in the order of the serial loop.
    fn unpack(&mut self, from: &[R]) {
        let mut at = 0;
        for part in [&mut self.rho, &mut self.tau] {
            let len = part.len();
            part.copy_from_slice(&from[at..at + len]);
            at += len;
        }
        for z in self
            .projected
            .iter_mut()
            .chain(self.projected_spin.iter_mut())
        {
            *z = Complex::new(from[at], from[at + 1]);
            at += 2;
        }
        self.kinetic = from[at];
        self.so = from[at + 1];
    }

    /// The kinetic-energy density `1/2 sum_a (d_a psi)^+ sigma_c (d_a psi)` of the weighted bands
    /// in the Pauli channels, added to `tau` (sized on the first call).
    #[allow(clippy::too_many_arguments)]
    fn add_tau(
        &mut self,
        fft: &mut Fft3<R>,
        sphere: &WaveSphere,
        momenta: &[R],
        vectors: &Block<R>,
        occupations: &[R],
        weight: R,
        volume: R,
        channels: usize,
    ) -> Result<()> {
        let n = sphere.len();
        let bands = vectors.ncols();
        let box_len = sphere.box_len();
        let points = self.rho.len() / channels;
        if self.tau.is_empty() {
            self.tau = vec![R::ZERO; channels * points];
        }
        let scale = R::constant(box_len as f64);
        let factor = R::constant(0.5) * scale * scale / volume;
        let zero = Complex::new(R::ZERO, R::ZERO);
        let mut half = vec![zero; CHUNK * n];
        let mut start = 0;
        while start < bands {
            let count = CHUNK.min(bands - start);
            for axis in 0..3 {
                for spin in 0..2 {
                    for band in 0..count {
                        let at = (start + band) * 2 * n + spin * n;
                        let column = &vectors.as_slice()[at..at + n];
                        for ((to, from), q) in half[band * n..(band + 1) * n]
                            .iter_mut()
                            .zip(column)
                            .zip(momenta.chunks_exact(3))
                        {
                            *to = Complex::new(-q[axis] * from.im, q[axis] * from.re);
                        }
                    }
                    let boxes = &mut self.boxes.as_mut_slice()
                        [spin * count * box_len..(spin + 1) * count * box_len];
                    sphere.scatter(count, &half[..count * n], boxes)?;
                    for one in boxes.chunks_exact_mut(box_len) {
                        fft.transform(one, true)?;
                    }
                }
                let (alpha, beta) =
                    self.boxes.as_slice()[..2 * count * box_len].split_at(count * box_len);
                for (band, (a, b)) in alpha
                    .chunks_exact(box_len)
                    .zip(beta.chunks_exact(box_len))
                    .enumerate()
                {
                    let f = occupations[start + band];
                    if f == R::ZERO {
                        continue;
                    }
                    let w = weight * f * factor;
                    for r in 0..points {
                        let (ua, ub) = (a[r], b[r]);
                        self.tau[r] += w * (ua.norm_sqr() + ub.norm_sqr());
                        if channels == 4 {
                            let cross = ua * ub.conj();
                            self.tau[points + r] += w * R::constant(2.) * cross.re;
                            self.tau[2 * points + r] -= w * R::constant(2.) * cross.im;
                            self.tau[3 * points + r] += w * (ua.norm_sqr() - ub.norm_sqr());
                        }
                    }
                }
            }
            start += count;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        fft: &mut Fft3<R>,
        sphere: &WaveSphere,
        kinetic: &[R],
        projections: &Block<R>,
        spin_orbit: Option<(&SpinOrbit<R>, usize)>,
        vectors: &Block<R>,
        occupations: &[R],
        weight: R,
        volume: R,
        channels: usize,
    ) -> Result<()> {
        let n = sphere.len();
        let bands = vectors.ncols();
        let box_len = sphere.box_len();
        let points = self.rho.len() / channels;
        let scale = R::constant(box_len as f64);
        let factor = scale * scale / volume;
        let zero = Complex::new(R::ZERO, R::ZERO);
        let mut half = vec![zero; CHUNK * n];
        let mut start = 0;
        while start < bands {
            let count = CHUNK.min(bands - start);
            for spin in 0..2 {
                for band in 0..count {
                    let column =
                        &vectors.as_slice()[(start + band) * 2 * n..(start + band + 1) * 2 * n];
                    half[band * n..(band + 1) * n]
                        .copy_from_slice(&column[spin * n..(spin + 1) * n]);
                }
                let boxes = &mut self.boxes.as_mut_slice()
                    [spin * count * box_len..(spin + 1) * count * box_len];
                sphere.scatter(count, &half[..count * n], boxes)?;
                for one in boxes.chunks_exact_mut(box_len) {
                    fft.transform(one, true)?;
                }
            }
            let (alpha, beta) =
                self.boxes.as_slice()[..2 * count * box_len].split_at(count * box_len);
            for (band, (a, b)) in alpha
                .chunks_exact(box_len)
                .zip(beta.chunks_exact(box_len))
                .enumerate()
            {
                let f = occupations[start + band];
                if f == R::ZERO {
                    continue;
                }
                let w = weight * f * factor;
                for r in 0..points {
                    let (ua, ub) = (a[r], b[r]);
                    self.rho[r] += w * (ua.norm_sqr() + ub.norm_sqr());
                    if channels == 4 {
                        let cross = ua * ub.conj();
                        self.rho[points + r] += w * R::constant(2.) * cross.re;
                        self.rho[2 * points + r] -= w * R::constant(2.) * cross.im;
                        self.rho[3 * points + r] += w * (ua.norm_sqr() - ub.norm_sqr());
                    }
                }
            }
            start += count;
        }
        for (band, column) in vectors.column_iter().enumerate() {
            let f = occupations[band];
            let t: R = column
                .iter()
                .enumerate()
                .map(|(g, c)| c.norm_sqr() * kinetic[g % n])
                .fold(R::ZERO, |a, b| a + b);
            self.kinetic += weight * f * t;
        }
        let (a, b) = (
            vectors.rows(0, n).into_owned(),
            vectors.rows(n, n).into_owned(),
        );
        let p = projections.ncols();
        let parts: Vec<Block<R>> = [&a, &b]
            .iter()
            .map(|part| projections.adjoint() * *part)
            .collect();
        for projected in &parts {
            let weighted = DMatrix::from_fn(projected.nrows(), projected.ncols(), |i, band| {
                projected[(i, band)].scale(weight * occupations[band])
            });
            self.projected += weighted * projected.adjoint();
        }
        for (s, left) in parts.iter().enumerate() {
            let weighted = DMatrix::from_fn(left.nrows(), left.ncols(), |i, band| {
                left[(i, band)].scale(weight * occupations[band])
            });
            for (t, right) in parts.iter().enumerate() {
                let block = &weighted * right.adjoint();
                let mut target = self.projected_spin.view_mut((s * p, t * p), (p, p));
                target += block;
            }
        }
        if let Some((term, k)) = spin_orbit {
            self.so += term.energy(k, vectors, occupations, weight);
        }
        Ok(())
    }
}

/// The solution of the plane-wave ground state of a spinor crystal, with its forces and stress
/// when asked (at the re-diagonalized output state, as the collinear route).
pub(super) fn solve<R: PeriodicReal>(
    ranks: Ranks<'_>,
    setup: &PeriodicSetup,
    medium: &Crystal<R>,
    request: &Request,
    options: &Options,
    start: Option<Start<R>>,
) -> Result<PlaneWaveResult<R>>
where
    Complex<R>: mandacaru_math::archive::Scalar,
{
    let ctx = &medium.context;
    let n = medium.grid.index.points();
    let nk = medium.points.len();
    let p = medium.p;
    let fc = medium.field_channels();
    let volume = R::constant(setup.lattice.determinant().abs());
    let dv = R::constant(medium.grid.index.dv());
    let mut basis = Basis::<R>::new(ctx, setup, request.cutoff)?;
    if mandacaru_models::functional(&medium.functional)?.requires_tau {
        basis = basis.with_momenta(ctx)?;
    }
    let counts = basis.counts();
    let degeneracy = medium.degeneracy();
    let occupied = (medium.electrons.report() / degeneracy).ceil() as usize;
    let bands = request
        .bands
        .unwrap_or(occupied + 4.max(occupied.div_ceil(5)));
    let smallest = counts.iter().copied().min().unwrap_or(0);
    if bands < occupied || bands > 2 * smallest {
        return Err(invalid(format!(
            "{bands} bands cannot hold {occupied} occupied ones in the {} spinor components of the \
             smallest k-point",
            2 * smallest
        )));
    }
    let tables = species_tables(ctx, setup, &basis)?;
    let _projection_memory = ctx.reserve(Projections::<R>::bytes(&counts, p))?;
    let projections = Projections::new(ctx, setup, &basis, &tables)?;
    let spin_orbit = SpinOrbit::new(ctx, setup, &basis, &tables)?;
    let owned = ranks.block(0..nk);
    let layout = Layout {
        spins: 1,
        nk,
        rows: &counts.iter().map(|&c| 2 * c).collect::<Vec<_>>(),
        bands,
    };
    let _state_memory = ctx.reserve(
        counts[owned.clone()]
            .iter()
            .map(|&c| {
                c.saturating_mul(2)
                    .saturating_mul(bands)
                    .saturating_mul(2 * std::mem::size_of::<Complex<R>>())
            })
            .fold(0usize, usize::saturating_add),
    )?;

    let operators = setup.operators_in::<R>()?;
    let mut fft = Fft3::<R>::new(ctx, medium.grid.index.shape())?;
    let v_sr = short_range_grid(ctx, setup, &tables, &mut fft)?;

    let mut rho_in: Vec<R> = vec![R::ZERO; fc * n];
    rho_in[..n].copy_from_slice(&medium.initial.as_slice()[..n]);
    if fc == 4 {
        rho_in[n..].copy_from_slice(&medium.initial_m.as_slice()[..3 * n]);
    }
    let mut q_in: Vec<Complex<R>> = medium.initial_q.as_slice().to_vec();
    // A rank holds the states of its own points; the others' are empty placeholders.
    let mut vectors: Vec<Block<R>> = (0..nk)
        .map(|k| {
            if owned.contains(&k) {
                start_block::<R>(counts[k], bands, k as u64)
            } else {
                DMatrix::zeros(0, 0)
            }
        })
        .collect();
    let mut saved_occupations = Vec::new();
    // The band occupations the exchange of a hybrid is built from: those of the iteration before, or
    // of the saved state at the first.
    let mut last_occupations: Vec<Vec<R>> = Vec::new();
    if let Some(start) = start {
        let fits = start.states.len() == nk
            && start
                .states
                .iter()
                .enumerate()
                .all(|(k, block)| block.shape() == (2 * counts[k], bands))
            && start.density.len() == rho_in.len()
            && start.moments.len() == q_in.len();
        if !fits {
            return Err(invalid(
                "the saved state does not fit this crystal, cutoff and number of bands",
            ));
        }
        vectors = start.states;
        // A rank keeps the blocks of its own points; a hybrid's steps bring the others' back.
        gather::release_foreign(ranks, nk, &mut vectors);
        rho_in = start.density;
        q_in = start.moments;
        saved_occupations = start.hubbard_occupations;
        if mandacaru_models::functional(&medium.functional)?
            .screened_exchange
            .is_some()
            && start.occupations.len() == nk
        {
            last_occupations = start.occupations;
        }
    }
    let definition = mandacaru_models::functional(&medium.functional)?;
    let meta = definition.requires_tau;
    // A meta-GGA's kinetic-energy density starts from the Thomas-Fermi value of the charge (in its
    // charge channel) and is replaced by that of the first states; from then on it is mixed with
    // the density.
    let mut tau_in: Option<Vec<R>> = meta.then(|| {
        let mut tau = vec![R::ZERO; fc * n];
        tau[..n].copy_from_slice(&super::scf::thomas_fermi(&rho_in, 1, n));
        tau
    });
    let mut mixer = Mixer::<R>::new(fc * n * if meta { 2 } else { 1 }, fc * n);
    let hubbard = medium.hubbard.as_ref().filter(|h| h.is_active());
    let mut n_in: Vec<Vec<Complex<R>>> = match hubbard {
        Some(spec) if !saved_occupations.is_empty() => {
            let shape: Vec<usize> = spec.start(medium)?.iter().map(Vec::len).collect();
            if saved_occupations.iter().map(Vec::len).ne(shape) {
                return Err(invalid(
                    "the saved DFT+U occupations do not fit this crystal's correlated shells",
                ));
            }
            saved_occupations
        }
        Some(spec) => spec.start(medium)?,
        None => Vec::new(),
    };
    let mut history: Vec<(R, R)> = Vec::new();
    let mut residual = R::ONE;
    let mut previous = R::ZERO;
    // The transverse magnetization of a magnet is the product of the two spin components of a
    // state, so it carries the eigenvector error itself: a floor of 1e-8 on the eigen residual
    // leaves a density residual of that size times the cell, above the density tolerance. A
    // magnetic float64 spinor is solved to 1e-10; the non-magnetic and float32 floors stay.
    // The same reason tightens the factor: the transverse magnetization answers an eigenvector
    // error with a residual of the same size, which would otherwise hold the iteration at a floor.
    let eigen_factor = if fc == 4 {
        0.1 * EIGEN_RESIDUAL_FACTOR
    } else {
        EIGEN_RESIDUAL_FACTOR
    };
    let tolerance_floor = if fc == 4 && std::mem::size_of::<R>() == 8 {
        R::constant(1e-10)
    } else {
        R::constant(1e-8)
    };
    // The exact exchange of a hybrid, rebuilt every iteration from the states and occupations of the
    // one before (the first iteration has none), as the collinear route does.
    let hybrid = definition.screened_exchange.is_some();
    let mut fock: Option<super::exchange::Fock<R>> = None;

    for iteration in 1..=options.max_iterations {
        let seen = if fc == 4 {
            physical_pauli(
                &rho_in,
                medium.core.as_slice(),
                n,
                if meta { 0. } else { POLARIZATION_MARGIN },
            )
        } else {
            rho_in.clone()
        };
        let terms = exchange_correlation_in(medium, &mut fft, &seen, tau_in.as_deref())?;
        // The first iteration diagonalizes without `v_tau`: its states give the kinetic-energy
        // density the guess stands for.
        let kinetic: Option<&[R]> = match (&terms.kinetic_potential, iteration) {
            (Some(v), 2..) => Some(v.as_slice()),
            _ => None,
        };
        let local = local_potential_in(medium, &mut fft, &rho_in, &q_in, terms.potential, None)?;
        let mut potential = local.local.as_slice().to_vec();
        for (to, &v) in potential[..n].iter_mut().zip(&v_sr) {
            *to += v;
        }
        let couple = coupling(medium, &operators.ion_operator, local.moments.as_slice());
        // The DFT+U operator of the input occupations, in its four spin blocks.
        let mut correction: Option<[[Block<R>; 2]; 2]> = match hubbard {
            Some(spec) => Some(hubbard_blocks(spec, medium, &n_in)?),
            None => None,
        };
        if hybrid && !last_occupations.is_empty() {
            // Every point's states are the sources of the exchange of a rank's own targets.
            let brought = gather::fill_foreign(ranks, ctx, &layout, &mut vectors)?;
            let built = super::exchange::build_on(
                ranks,
                medium,
                &basis,
                &projections,
                &mut fft,
                &vectors,
                &last_occupations,
                super::exchange::Divergence::of(options.exxdiv_treatment, setup.pins.truncation),
            );
            gather::release_foreign(ranks, nk, &mut vectors);
            drop(brought);
            let built = built?;
            // The spheres of the exchange act on the projections like the DFT+U operator.
            correction = Some(add_blocks(correction, split_blocks(&built.one_center[0])));
            fock = Some(built);
        }

        let cap = if iteration == 1 {
            1e-3
        } else {
            1e-3f64.min(eigen_factor * residual.report())
        };
        let eigen_tolerance = {
            let t = R::constant(cap);
            if t > tolerance_floor {
                t
            } else {
                tolerance_floor
            }
        };
        let mut eigen_options = EigenOptions::with_tolerance(eigen_tolerance);
        eigen_options.max_iterations = if iteration == 1 {
            80
        } else if fc == 4 {
            120
        } else {
            30
        };
        let rmm = uses_rmm(options, iteration, residual.report())?;
        let owned_ks: Vec<usize> = owned.clone().collect();
        let lanes = ctx.lanes(mandacaru_math::Level::Kpts, owned_ks.len());
        let mut own_levels: Vec<Vec<R>> = Vec::with_capacity(owned_ks.len());
        let mut worst = R::ZERO;
        let solved: Result<()> = if lanes <= 1 {
            (|| {
                for &k in &owned_ks {
                    let start = &mut vectors[k];
                    let mut operator = SpinorOperator::new(
                        ctx,
                        basis.sphere(k),
                        basis.kinetic(k),
                        projections.matrix(k),
                        &couple,
                        &operators.augmentation,
                        spin_orbit.as_ref().map(|term| (term, k)),
                        correction.as_ref(),
                        &potential,
                        fc,
                        &mut fft,
                    )?;
                    if let Some(built) = &fock {
                        operator = operator.with_exchange(&built.compressed[k]);
                    }
                    if let Some(v_tau) = kinetic {
                        let momenta = basis.momenta(k).ok_or_else(|| {
                            invalid("the basis holds no k + G for the meta-GGA operator")
                        })?;
                        operator = operator.with_kinetic_potential(v_tau, momenta);
                    }
                    let solution = solve_bands(ctx, &mut operator, start, &eigen_options, rmm)?;
                    if solution.stop == Stop::Stagnated {
                        return Err(invalid(format!(
                            "the eigensolver stagnated at k-point {k} in iteration {iteration}"
                        )));
                    }
                    for &r in &solution.residuals {
                        if r > worst {
                            worst = r;
                        }
                    }
                    own_levels.push(solution.values.clone());
                    *start = solution.vectors;
                }
                Ok(())
            })()
        } else {
            (|| {
                struct Lane<'a, R: PeriodicReal> {
                    fft: Fft3<R>,
                    points: Vec<(usize, &'a mut DMatrix<Complex<R>>)>,
                    done: Vec<(usize, Vec<R>, R)>,
                }
                let shape = medium.grid.index.shape();
                let mut work: Vec<Lane<'_, R>> = Vec::with_capacity(lanes);
                for _ in 0..lanes {
                    work.push(Lane {
                        fft: Fft3::<R>::new(ctx, shape)?,
                        points: Vec::new(),
                        done: Vec::new(),
                    });
                }
                for (k, start) in vectors.iter_mut().enumerate() {
                    if owned.contains(&k) {
                        work[(k - owned.start) % lanes].points.push((k, start));
                    }
                }
                ctx.run_lanes(mandacaru_math::Level::Kpts, &mut work, |_, lane| {
                    let Lane { fft, points, done } = lane;
                    for (k, start) in points.iter_mut() {
                        let k = *k;
                        let mut operator = SpinorOperator::new(
                            ctx,
                            basis.sphere(k),
                            basis.kinetic(k),
                            projections.matrix(k),
                            &couple,
                            &operators.augmentation,
                            spin_orbit.as_ref().map(|term| (term, k)),
                            correction.as_ref(),
                            &potential,
                            fc,
                            fft,
                        )?;
                        if let Some(built) = &fock {
                            operator = operator.with_exchange(&built.compressed[k]);
                        }
                        if let Some(v_tau) = kinetic {
                            let momenta = basis.momenta(k).ok_or_else(|| {
                                invalid("the basis holds no k + G for the meta-GGA operator")
                            })?;
                            operator = operator.with_kinetic_potential(v_tau, momenta);
                        }
                        let solution = solve_bands(ctx, &mut operator, start, &eigen_options, rmm)?;
                        if solution.stop == Stop::Stagnated {
                            return Err(invalid(format!(
                                "the eigensolver stagnated at k-point {k} in iteration {iteration}"
                            )));
                        }
                        let k_worst = solution.residuals.iter().copied().fold(R::ZERO, |a, b| {
                            if b > a {
                                b
                            } else {
                                a
                            }
                        });
                        done.push((k, solution.values, k_worst));
                        **start = solution.vectors;
                    }
                    Ok(())
                })?;
                let mut found: Vec<Option<Vec<R>>> = vec![None; owned.len()];
                for lane in work {
                    for (k, vals, k_worst) in lane.done {
                        if k_worst > worst {
                            worst = k_worst;
                        }
                        found[k - owned.start] = Some(vals);
                    }
                }
                for row in found {
                    own_levels.push(row.ok_or_else(|| invalid("a k-point was not solved"))?);
                }
                Ok(())
            })()
        };
        // A rank that failed must not leave the others waiting in the gather.
        ranks.together(solved)?;
        let flat: Vec<R> = own_levels.iter().flatten().copied().collect();
        let eigenvalues: Vec<Vec<R>> = ranks
            .gather(nk, bands, &flat)?
            .chunks_exact(bands.max(1))
            .map(<[R]>::to_vec)
            .collect();
        let worst = ranks.largest(worst)?;

        let (mu, occupations, entropy) =
            smeared_occupations_in(medium, &eigenvalues, options, R::constant(degeneracy))?;
        if hybrid {
            last_occupations = occupations.clone();
        }

        let mut sums = Sums::<R>::new(ctx, fc, n, p, medium.grid.index.points())?;
        if meta {
            sums.tau = vec![R::ZERO; fc * n];
        }
        // The points are added in their order: the accumulator passes from rank to rank, each
        // adding its block to what the lower ranks left (a single process adds all of them).
        let mut wire = ctx.allocate::<R>(sums.wire_len())?;
        sums.pack(wire.as_mut_slice());
        ranks.fold(wire.as_mut_slice(), &mut |wire| {
            sums.unpack(wire);
            for k in owned.clone() {
                sums.add(
                    &mut fft,
                    basis.sphere(k),
                    basis.kinetic(k),
                    projections.matrix(k),
                    spin_orbit.as_ref().map(|term| (term, k)),
                    &vectors[k],
                    &occupations[k],
                    medium.points[k].weight,
                    volume,
                    fc,
                )?;
                if meta {
                    let momenta = basis.momenta(k).ok_or_else(|| {
                        invalid("the basis holds no k + G for the meta-GGA density")
                    })?;
                    sums.add_tau(
                        &mut fft,
                        basis.sphere(k),
                        momenta,
                        &vectors[k],
                        &occupations[k],
                        medium.points[k].weight,
                        volume,
                        fc,
                    )?;
                }
            }
            sums.pack(wire);
            Ok(())
        })?;
        sums.unpack(wire.as_slice());
        let q_out = super::density::moments(
            &sums.projected,
            medium.blocks.as_slice(),
            medium.qsym.as_slice(),
            medium.channels,
        );
        let mut rho_out = vec![R::ZERO; fc * n];
        if fc == 4 {
            sym_pauli_fields(medium, &sums.rho, &mut rho_out)?;
        } else {
            sym_spin_fields(medium, &sums.rho, &mut rho_out)?;
        }
        let tau_out: Option<Vec<R>> = if meta {
            let mut tau = vec![R::ZERO; fc * n];
            if fc == 4 {
                sym_pauli_fields(medium, &sums.tau, &mut tau)?;
            } else {
                sym_spin_fields(medium, &sums.tau, &mut tau)?;
            }
            Some(tau)
        } else {
            None
        };
        let charge = &rho_out[..n];

        let mut ion_term = R::ZERO;
        for i in 0..p {
            for j in 0..p {
                ion_term += (sums.projected[(i, j)] * operators.ion_operator[(j, i)]).re;
            }
        }
        let short = grid_integral(charge, &v_sr) * dv;
        let one_body = sums.kinetic + ion_term + sums.so + short;
        let hartree = electrostatic_energy_in(medium, &mut fft, charge, &q_out)?;
        let xc = exchange_correlation_in(medium, &mut fft, &rho_out, tau_out.as_deref())?.energy;
        let constant = medium.constant;
        let (n_out, hubbard_energy) = match hubbard {
            Some(spec) => {
                let occupations = spec
                    .occupations_of_projected(medium, std::slice::from_ref(&sums.projected_spin))?;
                let energy = spec.energy(medium, &occupations)?;
                (occupations, energy)
            }
            None => (Vec::new(), R::ZERO),
        };
        let exchange = fock.as_ref().map_or(R::ZERO, super::exchange::Fock::energy);
        let energy = one_body + hartree + xc + constant + hubbard_energy + exchange;
        let free = energy + entropy;

        let mut input_state: Vec<Complex<R>> =
            rho_in.iter().map(|&r| Complex::new(r, R::ZERO)).collect();
        if let Some(tau) = &tau_in {
            input_state.extend(tau.iter().map(|&t| Complex::new(t, R::ZERO)));
        }
        input_state.extend(with_occupations(&q_in, &n_in));
        let mut output_state: Vec<Complex<R>> =
            rho_out.iter().map(|&r| Complex::new(r, R::ZERO)).collect();
        if let Some(tau) = &tau_out {
            output_state.extend(tau.iter().map(|&t| Complex::new(t, R::ZERO)));
        }
        output_state.extend(with_occupations(&q_out, &n_out));
        residual = running_sum(
            input_state
                .iter()
                .zip(&output_state)
                .enumerate()
                .map(|(k, (a, b))| (*b - *a).norm_sqr() * mixer.weight(k, dv)),
        )
        .root();
        history.push((energy, residual));
        let delta = if iteration > 1 {
            Some((energy - previous).report())
        } else {
            None
        };
        let change = (energy - previous).mag();
        previous = energy;
        ctx.report(|| {
            let mut p = mandacaru_math::progress::Progress::new("scf")
                .count("iter", iteration)
                .energy("energy", energy.report())
                .number("residual", residual.report());
            if let Some(d) = delta {
                p = p.energy("dE", d);
            }
            p
        });
        let converged = iteration > 1 && is_converged(options, residual, change, energy);
        if converged || iteration == options.max_iterations {
            let reference = medium.reference;
            let shifted: Vec<Vec<R>> = eigenvalues
                .iter()
                .map(|row| row.iter().map(|&e| e + reference).collect())
                .collect();
            // The moment and the derivatives read the states of every point: each rank forms them on
            // the whole mesh from the same numbers.
            let brought = if fc == 4 || request.forces || request.stress {
                gather::fill_foreign(ranks, ctx, &layout, &mut vectors)?
            } else {
                None
            };
            let magnetization = if fc == 4 {
                spin_moment(
                    &vectors,
                    &occupations,
                    &projections,
                    &operators.augmentation,
                    medium,
                )
            } else {
                R::ZERO
            };
            let (forces, stress) = if request.forces || request.stress {
                let converged = super::forces::Converged {
                    setup,
                    medium,
                    basis: &basis,
                    projections: &projections,
                    spin_orbit: spin_orbit.as_ref(),
                    tables: &tables,
                    v_sr: &v_sr,
                    density: &rho_out,
                    tau: tau_out.as_deref(),
                    moments: &q_out,
                    hubbard: hubbard.map(|spec| (spec, n_out.as_slice())),
                    sphere: &[],
                    dual_projections: None,
                    vectors: &vectors,
                    occupations: &occupations,
                    options,
                    tolerance: eigen_tolerance,
                };
                let frozen = super::forces::freeze(&converged, &mut fft)?;
                let geometry = super::forces::Geometry::new(setup, medium)?;
                let forces = if request.forces {
                    Some(super::forces::forces(
                        &converged, &frozen, &geometry, &mut fft,
                    )?)
                } else {
                    None
                };
                let stress = if request.stress {
                    Some(super::stress::stress(
                        &converged, &frozen, &geometry, &mut fft,
                    )?)
                } else {
                    None
                };
                (forces, stress)
            } else {
                (None, None)
            };
            gather::release_foreign(ranks, nk, &mut vectors);
            drop(brought);
            return Ok(PlaneWaveResult {
                energy,
                free_energy: free,
                extrapolated_energy: R::constant(0.5) * (energy + free),
                fermi: mu + reference,
                converged,
                iterations: iteration,
                eigenvalues: shifted,
                occupations,
                plane_waves: counts,
                density: rho_out,
                moments: q_out,
                terms: [one_body, hartree, xc, constant],
                history,
                worst_residual: worst,
                forces,
                spins: 1,
                magnetization,
                stress,
                hubbard_energy,
                exchange_energy: exchange,
                hubbard_occupations: n_out,
                sphere_state: Vec::new(),
                sphere_linearization: Some(
                    "the plane-wave spinor route keeps the dataset's linearized sphere terms"
                        .into(),
                ),
                states: vectors,
                kinetic_density: tau_out,
            });
        }
        let next = mixer.next(
            medium,
            &mut fft,
            options,
            input_state,
            output_state,
            iteration == 1,
        )?;
        for (to, from) in rho_in.iter_mut().zip(&next) {
            *to = from.re;
        }
        let mut rest = fc * n;
        if let Some(tau) = tau_in.as_mut() {
            for (to, from) in tau.iter_mut().zip(&next[rest..]) {
                *to = from.re;
            }
            rest += fc * n;
        }
        let (moments, occupations) = next[rest..].split_at(q_in.len());
        q_in.copy_from_slice(moments);
        crate::hubbard::restore(&mut n_in, occupations);
        if let (1, Some(tau_in), Some(tau_out)) = (iteration, &mut tau_in, &tau_out) {
            tau_in.copy_from_slice(tau_out);
        }
    }
    Err(invalid("the plane-wave SCF ran no iteration"))
}
