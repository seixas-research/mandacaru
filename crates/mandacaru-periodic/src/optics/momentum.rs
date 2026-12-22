//! The momentum matrix of a crystal's Bloch states in its static LCAO basis, and the
//! diamagnetic band sum it gives.
//!
//! The velocity-gauge Hamiltonian at fixed basis is `H(k) + A . P(k) + (A^2 / 2) S(k)`, so `P` is
//! the exact derivative of the SCF's own Hamiltonian along a uniform vector potential:
//!
//! - **grid part:** the SCF kinetic matrix is spectral, `T = sum_G conj(u(G)) <q^2>/2 u(G)` with
//!   the alias means of `reciprocal::bloch`; its derivative is
//!   `P_grid = sum_G conj(u(G)) <q> u(G)`, with the same transform and normalization
//!   (`setup::pulay::periodic_parts`);
//! - **one-center part:** `T^dagger p T = p~ + sum |p~_i> Delta p_ij <p~_j|`,
//!   `Delta p = -i (<phi_i|grad|phi_j> - <phi~_i|grad|phi~_j>)`, from the radial-angular routine
//!   the molecule uses (`paw::momentum`), rotated from real to the crystal's complex harmonics
//!   and moved to the SCF's own projector basis (`setup::blocks::to_raw_basis` for raw
//!   projectors). No projector gauge phase appears: the projectors are fixed functions.
//! - **spin-orbit part** (a spinor crystal with the term): the separable `h^SO` is not local, so
//!   the velocity gains `i [h^SO, r]` (`setup::spin_orbit::velocity`), from the projections on
//!   the spin-orbit projectors and on their first moments about the atom. It is the derivative
//!   of `exp(-i A.r) h^SO exp(i A.r)` along `A`; it couples the spins, so it is added in the
//!   basis, `P_ab += c_a^dagger v^SO c_b`, over the `(spin, function)` coefficients.
//!
//! `P` is Hermitian by construction up to the quadrature; it is Hermitized and the anti-Hermitian
//! residual reported. In the band basis the diamagnetic sum of one spin channel is
//! `N_dia,s = sum_k w_k sum_{v occupied, c empty} 2 abs(e . P_cv)^2 / (e_c - e_v)`; the crystal's
//! is the band degeneracy times the sum over channels. For a frozen-core PAW dataset it exceeds
//! the valence count even in a complete basis, so the basis measure is the distance from the
//! converged-basis `N_dia` of the same dataset, never from `N`.
use super::super::{
    berry::{Bands, Metal},
    bloch_mesh::{MeshIndex, Sampler},
    input::KPoint,
    invalid,
    setup::{
        blocks::to_raw_basis,
        pulay::{periodic_parts, Mesh},
        spheres::{moment_projections, projections, second_moment_projections},
        spin_orbit, PeriodicSetup,
    },
    wannier::sampling::Frame,
    Crystal, PeriodicResult,
};
use crate::real::PeriodicReal;
use mandacaru_math::{
    angular::cartesian, angular::complex, archive::Scalar, fft::Fft3, raised_tolerance, reciprocal,
    storage::ComplexSamples, storage::StoredMatrix, Context, Real, Result,
};
use mandacaru_paw::{
    momentum::one_center_gradient, momentum::SphereWaves, pair_tables::angular_rule_in,
    pair_tables::Projector as Wave,
};
use nalgebra::DMatrix;
use num_complex::Complex;

type Matrix<R = f64> = DMatrix<Complex<R>>;

/// A float64 table of the geometry (a projection, a one-center momentum, a spin-orbit velocity)
/// rounded once into the scalar of the calculation.
fn rounded<R: Real>(table: &Matrix) -> Matrix<R> {
    table.map(|z| Complex::new(R::constant(z.re), R::constant(z.im)))
}

/// The first `length` orbital samples of `samples` as `R`: borrowed when they are stored as `R`,
/// read (and rounded once, if stored wider) otherwise.
fn read_rows<R: PeriodicReal>(
    samples: &ComplexSamples,
    length: usize,
) -> Result<std::borrow::Cow<'_, [Complex<R>]>> {
    if let Some(values) = R::resident(samples) {
        return Ok(std::borrow::Cow::Borrowed(&values[..length]));
    }
    let mut out = vec![Complex::new(R::ZERO, R::ZERO); length];
    R::rows(samples, 0, &mut out)?;
    Ok(std::borrow::Cow::Owned(out))
}

/// The largest anti-Hermitian part of `P` (relative to its largest element) a crystal accepts, as
/// entered; a float32 `P` is held to `TOLERANCE_UNITS` rounding units when that is larger
/// ([`raised_tolerance`]).
pub const HERMITIAN_TOLERANCE: f64 = 1e-6;
const TOLERANCE_UNITS: u32 = 128;
/// The scale (Bohr^-1) below which a frame's `P` vanishes, by symmetry (bands of one parity at a
/// k invariant under inversion: rock-salt LiH in SZ, largest element about 4e-16), so its
/// anti-Hermitian part is rounding: the residual is measured against this floor, not against
/// rounding itself (the refusal of LiH SZ, 5.6e-2 of a 4e-16 element, grid part 2e-17).
pub const MOMENTUM_FLOOR: f64 = 1e-8;
/// The rounding units a float32 `P` must exceed to count as nonzero (the floor above is raised to
/// this many, [`raised_tolerance`]): a `P` that vanishes by symmetry holds rounding of the grid
/// products, measured at 6e-10 absolute for rock-salt LiH (a relative bound of 8e-6 holds it above 8e-5).
const FLOOR_UNITS: u32 = 8192;

/// The least size of a rotation coefficient between the complex and the real harmonics that
/// counts as nonzero, as it was entered (`1e-14`); a float32 sum of the quadrature's points holds
/// rounding of [`ROTATION_UNITS`] rounding units ([`raised_tolerance`]).
const ROTATION_FLOOR: f64 = 1e-14;
const ROTATION_UNITS: u32 = 1024;

/// `Delta p` (three `P x P` matrices, Hermitian) in the order and the projector basis of the
/// crystal's projectors, formed in the scalar `R` of the calculation: the radial tables, the
/// quadrature and the rotation of the harmonics are all `R` ([`one_center_gradient`]).
pub fn one_center_momentum<R: Real>(
    ctx: &Context,
    setup: &PeriodicSetup,
) -> Result<[Matrix<R>; 3]> {
    let p = setup.projectors.len();
    let zero = Complex::new(R::ZERO, R::ZERO);
    let mut out = [
        Matrix::<R>::zeros(p, p),
        Matrix::<R>::zeros(p, p),
        Matrix::<R>::zeros(p, p),
    ];
    let rule = angular_rule_in::<R>(24, 48)?;
    let floor = raised_tolerance::<R>(ROTATION_FLOOR, ROTATION_UNITS);
    let atoms = setup.atoms_species.len();
    let mut datasets = Vec::with_capacity(atoms);
    for atom in 0..atoms {
        let dataset = setup.datasets[setup.atoms_species[atom]].clone();
        let columns: Vec<usize> = (0..p)
            .filter(|&i| setup.projectors[i].atom == atom)
            .collect();
        // The atom's channels in order of l, each with its partial waves on the dataset grid.
        let table = |w: &[f64]| -> Vec<R> { w.iter().map(|&v| R::constant(v)).collect() };
        let knots: Vec<R> = table(dataset.r.as_slice());
        let ls: Vec<u32> = dataset.channels.keys().copied().collect();
        let mut tables = Vec::with_capacity(ls.len());
        for l in &ls {
            let channel = &dataset.channels[l];
            let ae: Vec<Vec<R>> = channel
                .ae_waves
                .iter()
                .map(|w| table(w.as_slice()))
                .collect();
            let ps: Vec<Vec<R>> = channel
                .pseudo_waves
                .iter()
                .map(|w| table(w.as_slice()))
                .collect();
            if ae.len() != ps.len() {
                return Err(invalid("a PAW channel has unequal partial-wave counts"));
            }
            tables.push((*l as usize, R::constant(channel.r_cut), ae, ps));
        }
        let spheres: Vec<SphereWaves<'_, R>> = tables
            .iter()
            .map(|(_, radius, ae, ps)| SphereWaves {
                radius: *radius,
                ae,
                ps,
            })
            .collect();
        // The real-harmonic projector list: channel, then m, then the radial index.
        let mut waves = Vec::new();
        for (channel, (l, _, ae, _)) in tables.iter().enumerate() {
            for m in -(*l as i32)..=*l as i32 {
                for radial in 0..ae.len() {
                    waves.push(Wave {
                        channel,
                        radial,
                        l: *l,
                        m,
                    });
                }
            }
        }
        let real = one_center_gradient(ctx, &knots, &spheres, &waves)?;
        let position = |l: usize, m: i32, radial: usize| -> Result<usize> {
            waves
                .iter()
                .position(|w| w.l == l && w.m == m && w.radial == radial)
                .ok_or_else(|| invalid("a crystal projector has no partial wave"))
        };
        // <Y^c_a|O|Y^c_b> = sum_rs conj(U_ar) U_bs <S_r|O|S_s>, U_ar = int Y^c_a S_r dOmega (the
        // complex harmonics in the real ones, by the quadrature that is exact at these degrees).
        let rotation = |l: usize, mc: i32, mr: i32| -> Complex<R> {
            rule.iter()
                .map(|(direction, weight)| {
                    complex(l, mc, *direction) * (cartesian(l, mr, *direction) * *weight)
                })
                .sum()
        };
        for &a in &columns {
            let pa = &setup.projectors[a];
            for &b in &columns {
                let pb = &setup.projectors[b];
                if pa.l.abs_diff(pb.l) != 1 {
                    continue;
                }
                for (axis, block) in out.iter_mut().enumerate() {
                    let mut value = zero;
                    for r in -(pa.l as i32)..=pa.l as i32 {
                        let ua = rotation(pa.l, pa.m, r);
                        if ua.re.hyp(ua.im) < floor {
                            continue;
                        }
                        let i = position(pa.l, r, pa.index)?;
                        for s in -(pb.l as i32)..=pb.l as i32 {
                            let ub = rotation(pb.l, pb.m, s);
                            if ub.re.hyp(ub.im) < floor {
                                continue;
                            }
                            let j = position(pb.l, s, pb.index)?;
                            value += ua.conj() * ub * real[axis][(i, j)];
                        }
                    }
                    // Delta p = -i G.
                    block[(a, b)] = value * Complex::new(R::ZERO, -R::ONE);
                }
            }
        }
        datasets.push(dataset);
    }
    if !setup.dual {
        to_raw_basis(out.iter_mut(), &setup.projectors, &datasets)?;
    }
    Ok(out)
}

/// The momentum of the bands of one frame: `bands x bands` matrices along the three Cartesian
/// axes, Hermitized, and the anti-Hermitian residual before (relative to the largest element).
pub struct BandMomenta<R: Real = f64> {
    pub matrices: [Matrix<R>; 3],
    pub residual: R,
}

/// The converged DFT+U operator for spin channel `channel` (or the `2p x 2p` spinor operator),
/// together with `crystal.spinor`.
pub fn hubbard_operator<'a, R: PeriodicReal>(
    crystal: &Crystal<R>,
    state: &'a PeriodicResult<R>,
    channel: usize,
) -> Option<(&'a Matrix<R>, bool)> {
    state
        .projector_operator(channel)
        .map(|operator| (operator, crystal.spinor))
}

/// The converged meta-GGA kinetic potential `v_tau` for spin channel `channel` (collinear: `n`
/// grid points; spinor: `crystal.field_channels() * n` Pauli channels). `Ok(None)` is a state
/// without one (a functional that is no meta-GGA); a potential of any other length than
/// `field_channels() * n` raises, so a mis-sized one is never read as absent.
pub fn kinetic_potential<'a, R: PeriodicReal>(
    crystal: &Crystal<R>,
    state: &'a PeriodicResult<R>,
    channel: usize,
) -> Result<Option<&'a [R]>> {
    let Some(v) = state.kinetic_potential.as_ref().map(|v| v.as_slice()) else {
        return Ok(None);
    };
    let n = crystal.grid.index.points();
    let expected = crystal.field_channels() * n;
    if v.len() != expected {
        return Err(invalid(format!(
            "the kinetic potential of the state has {} values, not the {expected} of {} field \
             channel(s) on {n} grid points",
            v.len(),
            crystal.field_channels()
        )));
    }
    if crystal.spinor {
        Ok(Some(v))
    } else if channel < crystal.field_channels() {
        Ok(Some(&v[channel * n..(channel + 1) * n]))
    } else {
        Err(invalid(format!(
            "spin channel {channel} is out of range for a kinetic potential of {} channel(s)",
            crystal.field_channels()
        )))
    }
}

/// Optional nonlocal / semilocal velocity-commutator operators carried into `band_momenta_with`.
#[derive(Clone, Copy, Default)]
pub struct VelocityOperators<'a, R: Real = f64> {
    pub hubbard: Option<(&'a Matrix<R>, bool)>,
    pub kinetic: Option<&'a [R]>,
    pub exchange: Option<(&'a Crystal<R>, &'a [StoredMatrix<R>], usize)>,
}

/// The DFT+U, meta-GGA, and screened-exchange velocity operators of `state` for spin channel `channel`.
pub fn velocity_operators<'a, R: PeriodicReal>(
    crystal: &'a Crystal<R>,
    state: &'a PeriodicResult<R>,
    channel: usize,
) -> Result<VelocityOperators<'a, R>> {
    let exchange = if crystal.screened_exchange()?.is_some() {
        Some((crystal, state.matrices.as_slice(), channel))
    } else {
        None
    };
    Ok(VelocityOperators {
        hubbard: hubbard_operator(crystal, state, channel),
        kinetic: kinetic_potential(crystal, state, channel)?,
        exchange,
    })
}

/// Exact-exchange velocity commutator `i [V_x, r]` (grid + compensation + PAW one-center) at
/// `point` in the Bloch LCAO basis (`m x m` or `2m x 2m` for spinor).
fn exchange_velocity_at<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    crystal: &Crystal<R>,
    matrices: &[StoredMatrix<R>],
    point: &KPoint<R>,
    spin: usize,
) -> Result<[Matrix<R>; 3]>
where
    Complex<R>: Scalar,
{
    let (mut velocity, one_center_op) =
        crystal.hybrid_exchange_velocity_at_k(matrices, point, spin)?;
    if let Some(op) = one_center_op {
        let one_center_vel = hubbard_velocity(ctx, setup, point.k, &op, crystal.spinor)?;
        for (to, v) in velocity.iter_mut().zip(&one_center_vel) {
            *to += v;
        }
    }
    Ok(velocity)
}

/// The meta-GGA velocity commutator `i [V_tau, r] = 1/2 (v_tau p + p v_tau)` in the band basis
/// of `frame`, where `V_tau = 1/2 p . (v_tau p)` and `p = -i grad`:
/// `<psi_n | 1/2 (v_tau p_a + p_a v_tau) | psi_m> = (-i/2) int v_tau [psi_n^* d_a psi_m - (d_a psi_n)^* psi_m] dr`.
/// Supports collinear (`frame.components == 1`, `v_tau.len() == n`) and spinor (`frame.components == 2`,
/// `v_tau.len() == n` for time-reversal or `4 * n` for magnetic Pauli channels).
pub fn meta_band_velocity<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    frame: &Frame<R>,
    k: [f64; 3],
    v_tau: &[R],
) -> Result<[Matrix<R>; 3]> {
    let n = setup.grid.index.points();
    let dv = R::constant(setup.grid.index.dv());
    let (zero, half_i) = (R::ZERO, Complex::new(R::ZERO, R::constant(-0.5)));
    let components = frame.components;
    if components != 1 && components != 2 {
        return Err(invalid("a frame has one or two components"));
    }
    let channels = if components == 1 {
        if v_tau.len() != n {
            return Err(invalid(
                "collinear kinetic potential must match the periodic grid",
            ));
        }
        1
    } else if v_tau.len() == n {
        1
    } else if v_tau.len() == 4 * n {
        4
    } else {
        return Err(invalid(
            "spinor kinetic potential must match 1 or 4 grid channels",
        ));
    };
    let total_rows = frame.projections.nrows();
    let bands = total_rows / components;
    let samples = read_rows::<R>(&frame.samples, mandacaru_math::product(&[total_rows, n])?)?;
    let gradients = crate::fields::bloch_gradients(ctx, &setup.grid, k, &samples, total_rows)?;
    let grad_slice = gradients.as_slice();
    let scale_cols = |g: &Matrix<R>, v: &[R]| -> Matrix<R> {
        let mut out = g.clone();
        for mut col in out.column_iter_mut() {
            for (r, val) in col.iter_mut().enumerate() {
                *val *= v[r] * dv;
            }
        }
        out
    };
    let mut out = [
        Matrix::<R>::zeros(bands, bands),
        Matrix::<R>::zeros(bands, bands),
        Matrix::<R>::zeros(bands, bands),
    ];
    if components == 1 {
        let phi = Matrix::<R>::from_column_slice(n, bands, &samples);
        for (axis, dst) in out.iter_mut().enumerate() {
            let g = Matrix::<R>::from_column_slice(
                n,
                bands,
                &grad_slice[axis * bands * n..(axis + 1) * bands * n],
            );
            let scaled = scale_cols(&g, v_tau);
            let y = mandacaru_math::gemm::complex_product(phi.as_view(), true, scaled.as_view())?;
            *dst = (&y - y.adjoint()) * half_i;
        }
        return Ok(out);
    }
    let phi_up = Matrix::<R>::from_column_slice(n, bands, &samples[..bands * n]);
    let phi_dn = Matrix::<R>::from_column_slice(n, bands, &samples[bands * n..]);
    for (axis, dst) in out.iter_mut().enumerate() {
        let base = axis * total_rows * n;
        let g_up = Matrix::from_column_slice(n, bands, &grad_slice[base..base + bands * n]);
        let g_dn = Matrix::from_column_slice(
            n,
            bands,
            &grad_slice[base + bands * n..base + 2 * bands * n],
        );
        // a = 0: sigma_0 = I
        let v0 = &v_tau[..n];
        let s_up = scale_cols(&g_up, v0);
        let s_dn = scale_cols(&g_dn, v0);
        let w0 = mandacaru_math::gemm::complex_product(phi_up.as_view(), true, s_up.as_view())?
            + mandacaru_math::gemm::complex_product(phi_dn.as_view(), true, s_dn.as_view())?;
        *dst += (&w0 - w0.adjoint()) * half_i;
        if channels == 4 {
            // a = 1: sigma_x
            let v1 = &v_tau[n..2 * n];
            let s_up = scale_cols(&g_up, v1);
            let s_dn = scale_cols(&g_dn, v1);
            let w1 = mandacaru_math::gemm::complex_product(phi_up.as_view(), true, s_dn.as_view())?
                + mandacaru_math::gemm::complex_product(phi_dn.as_view(), true, s_up.as_view())?;
            *dst += (&w1 - w1.adjoint()) * half_i;
            // a = 2: sigma_y = [[0, -i], [i, 0]]
            let v2 = &v_tau[2 * n..3 * n];
            let s_up = scale_cols(&g_up, v2);
            let s_dn = scale_cols(&g_dn, v2);
            let w2 = mandacaru_math::gemm::complex_product(phi_up.as_view(), true, s_dn.as_view())?
                * Complex::new(zero, -R::ONE)
                + mandacaru_math::gemm::complex_product(phi_dn.as_view(), true, s_up.as_view())?
                    * Complex::new(zero, R::ONE);
            *dst += (&w2 - w2.adjoint()) * half_i;
            // a = 3: sigma_z = [[1, 0], [0, -1]]
            let v3 = &v_tau[3 * n..4 * n];
            let s_up = scale_cols(&g_up, v3);
            let s_dn = scale_cols(&g_dn, v3);
            let w3 = mandacaru_math::gemm::complex_product(phi_up.as_view(), true, s_up.as_view())?
                - mandacaru_math::gemm::complex_product(phi_dn.as_view(), true, s_dn.as_view())?;
            *dst += (&w3 - w3.adjoint()) * half_i;
        }
    }
    Ok(out)
}

/// The meta-GGA velocity commutator `i [V_tau, r] = 1/2 (v_tau p + p v_tau)` in the Bloch LCAO
/// basis of `point` (`m x m` for collinear, `2m x 2m` spin-major for spinor).
pub fn meta_basis_velocity<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    point: &KPoint<R>,
    v_tau: &[R],
    spinor: bool,
) -> Result<[Matrix<R>; 3]> {
    let m = setup.shells.functions();
    let n = setup.grid.index.points();
    let dv = R::constant(setup.grid.index.dv());
    let channels = if !spinor {
        if v_tau.len() != n {
            return Err(invalid(
                "collinear kinetic potential must match the periodic grid",
            ));
        }
        1
    } else if v_tau.len() == n {
        1
    } else if v_tau.len() == 4 * n {
        4
    } else {
        return Err(invalid(
            "spinor kinetic potential must match 1 or 4 grid channels",
        ));
    };
    let samples = read_rows::<R>(&point.psi, mandacaru_math::product(&[m, n])?)?;
    let gradients = crate::fields::bloch_gradients(ctx, &setup.grid, point.k, &samples, m)?;
    let grad_slice = gradients.as_slice();
    let phi = Matrix::<R>::from_column_slice(n, m, &samples);
    let dim = if spinor { 2 * m } else { m };
    let mut out = [
        Matrix::<R>::zeros(dim, dim),
        Matrix::<R>::zeros(dim, dim),
        Matrix::<R>::zeros(dim, dim),
    ];
    let half_i = Complex::new(R::ZERO, R::constant(-0.5));
    for (axis, dst) in out.iter_mut().enumerate() {
        let g = Matrix::<R>::from_column_slice(n, m, &grad_slice[axis * m * n..(axis + 1) * m * n]);
        let spatial = |v: &[R]| -> Result<Matrix<R>> {
            let mut scaled = g.clone();
            for mut col in scaled.column_iter_mut() {
                for (r, val) in col.iter_mut().enumerate() {
                    *val *= v[r] * dv;
                }
            }
            let y = mandacaru_math::gemm::complex_product(phi.as_view(), true, scaled.as_view())?;
            Ok((&y - y.adjoint()) * half_i)
        };
        if !spinor {
            *dst = spatial(v_tau)?;
        } else {
            let mut ops = Vec::with_capacity(channels);
            for a in 0..channels {
                ops.push(spatial(&v_tau[a * n..(a + 1) * n])?);
            }
            mandacaru_models::noncollinear::assemble_into(dst, &ops, m);
        }
    }
    Ok(out)
}

/// The one-center Hubbard velocity `i [V_U, r]` at the Cartesian `k`, in the Bloch LCAO basis:
/// three Hermitian `m x m` matrices (for collinear) or `2m x 2m` spin-major matrices (for spinor).
///
/// Since `V_U = sum_{i,j} |p_i> O_{ij} <p_j|` acts strictly intra-atomically, the atomic center
/// shifts `R_I` cancel identically inside the commutator `i (|p_i> O_{ij} <(r - R)_c p_j| -
/// |(r - R)_c p_i> O_{ij} <p_j|)` = `d/dA (exp(-i A.r) V_U exp(i A.r))|_{A=0}`.
pub fn hubbard_velocity<R: Real>(
    ctx: &Context,
    setup: &PeriodicSetup,
    k: [f64; 3],
    operator: &Matrix<R>,
    spinor: bool,
) -> Result<[Matrix<R>; 3]> {
    let m = setup.shells.functions();
    let p = setup.projectors.len();
    let expected = if spinor { 2 * p } else { p };
    if operator.shape() != (expected, expected) {
        return Err(invalid(
            "Hubbard operator shape does not match crystal projectors",
        ));
    }
    // The projections on the projectors and on their moments are tables of the geometry (the
    // basis and the projectors, no state): float64, rounded once into `R`.
    let p0_buf = projections(ctx, &setup.shells, &setup.lattice, &[k], &setup.projectors)?;
    let p0 = rounded::<R>(&Matrix::from_row_slice(m, p, p0_buf.as_slice()));
    let dim = if spinor { 2 * m } else { m };
    let mut out = [
        Matrix::<R>::zeros(dim, dim),
        Matrix::<R>::zeros(dim, dim),
        Matrix::<R>::zeros(dim, dim),
    ];
    let i = Complex::new(R::ZERO, R::ONE);
    for (axis, dst) in out.iter_mut().enumerate() {
        let mc_buf = moment_projections(
            ctx,
            &setup.shells,
            &setup.lattice,
            &[k],
            &setup.projectors,
            axis,
        )?;
        let mc = rounded::<R>(&Matrix::from_row_slice(m, p, mc_buf.as_slice()));
        if !spinor {
            let prod = &p0 * operator * mc.adjoint();
            *dst = (&prod - prod.adjoint()) * i;
        } else {
            let p0_adj = p0.adjoint();
            let mc_adj = mc.adjoint();
            for s in 0..2 {
                for t in 0..2 {
                    let op_st = operator.view((s * p, t * p), (p, p));
                    let v_st = (&p0 * op_st * &mc_adj - &mc * op_st * &p0_adj) * i;
                    dst.view_mut((s * m, t * m), (m, m)).copy_from(&v_st);
                }
            }
        }
    }
    Ok(out)
}

/// The one-center Hubbard second-moment commutator `-[r_a, [r_b, V_U]] = d^2 / (dA_a dA_b)
/// (exp(-i A.r) V_U exp(i A.r))|_{A=0}` at Cartesian `k` in the Bloch LCAO basis: a symmetric
/// 3x3 array of Hermitian `m x m` (collinear) or `2m x 2m` (spinor) matrices.
///
/// Since `V_U = sum_{i,j} |p_i> O_{ij} <p_j|` is strictly intra-atomic, atomic center shifts
/// `R_I` cancel identically, yielding
/// `M^a O (M^b)^+ + M^b O (M^a)^+ - Q^{ab} O P0^+ - P0 O (Q^{ab})^+`,
/// where `M^a = <chi | (r - R)_a p>` and `Q^{ab} = <chi | (r - R)_a (r - R)_b p>`.
pub fn hubbard_second_moment<R: Real>(
    ctx: &Context,
    setup: &PeriodicSetup,
    k: [f64; 3],
    operator: &Matrix<R>,
    spinor: bool,
) -> Result<[[Matrix<R>; 3]; 3]> {
    let m = setup.shells.functions();
    let p = setup.projectors.len();
    let expected = if spinor { 2 * p } else { p };
    if operator.shape() != (expected, expected) {
        return Err(invalid(
            "Hubbard operator shape does not match crystal projectors",
        ));
    }
    let dim = if spinor { 2 * m } else { m };
    let p0_buf = projections(ctx, &setup.shells, &setup.lattice, &[k], &setup.projectors)?;
    let p0 = rounded::<R>(&Matrix::from_row_slice(m, p, p0_buf.as_slice()));
    let p0_adj = p0.adjoint();
    let mut mc = Vec::with_capacity(3);
    let mut mc_adj = Vec::with_capacity(3);
    for axis in 0..3 {
        let buf = moment_projections(
            ctx,
            &setup.shells,
            &setup.lattice,
            &[k],
            &setup.projectors,
            axis,
        )?;
        let mat = rounded::<R>(&Matrix::from_row_slice(m, p, buf.as_slice()));
        mc_adj.push(mat.adjoint());
        mc.push(mat);
    }
    let mut out: [[Matrix<R>; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| Matrix::<R>::zeros(dim, dim)));
    for a in 0..3 {
        for b in a..3 {
            let q_buf = second_moment_projections(
                ctx,
                &setup.shells,
                &setup.lattice,
                &[k],
                &setup.projectors,
                a,
                b,
            )?;
            let q = rounded::<R>(&Matrix::from_row_slice(m, p, q_buf.as_slice()));
            let q_adj = q.adjoint();
            let mut mat = Matrix::<R>::zeros(dim, dim);
            if !spinor {
                let m_term = &mc[a] * operator * &mc_adj[b] + &mc[b] * operator * &mc_adj[a];
                let q_term = &q * operator * &p0_adj;
                mat = m_term - &q_term - q_term.adjoint();
            } else {
                for s in 0..2 {
                    for t in 0..2 {
                        let op_st = operator.view((s * p, t * p), (p, p));
                        let block = &mc[a] * op_st * &mc_adj[b] + &mc[b] * op_st * &mc_adj[a]
                            - &q * op_st * &p0_adj
                            - &p0 * op_st * &q_adj;
                        mat.view_mut((s * m, t * m), (m, m)).copy_from(&block);
                    }
                }
            }
            if a != b {
                out[b][a] = mat.clone();
            }
            out[a][b] = mat;
        }
    }
    Ok(out)
}

/// The Hubbard second-moment contribution to the Thomas-Reiche-Kuhn diamagnetic sum rule on
/// `mesh`: `Delta N_U^{ab} = (g / N_k) sum_{s, k, v occ} <v k | -[r_a, [r_b, V_U]] | v k>`.
/// Returns zeros when the crystal has no active DFT+U operator.
pub fn hubbard_diamagnetic_correction<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    mesh: &MeshIndex,
) -> Result<[[R; 3]; 3]>
where
    Complex<R>: Scalar,
{
    check_inversion_closed(mesh)?;
    let crystal = sampler.crystal;
    if hubbard_operator(crystal, sampler.state, 0).is_none() {
        return Ok([[R::ZERO; 3]; 3]);
    }
    let ctx = &crystal.context;
    let manifold = sampler.manifold(Bands::Occupied, Metal::Undefined)?;
    let all: Vec<Vec<usize>> = (0..sampler.channels())
        .map(|s| (manifold.ranges[s].0..manifold.ranges[s].1).collect())
        .collect();
    let weight = R::constant(sampler.degeneracy() / mesh.points() as f64);
    let mut point = vec![0usize; sampler.channels()];
    let mut total = [[R::ZERO; 3]; 3];
    sampler.visit(mesh, &all, |s, frame| {
        let fractional = mesh.point(point[s]);
        point[s] += 1;
        let k: [f64; 3] = (sampler.reciprocal * nalgebra::Vector3::from(fractional)).into();
        if let Some((op, spinor)) = hubbard_operator(crystal, sampler.state, s) {
            let second = hubbard_second_moment(ctx, sampler.setup, k, op, spinor)?;
            let c = &frame.coefficients;
            for a in 0..3 {
                for b in 0..3 {
                    let expect = (c.adjoint() * &second[a][b] * c).trace().re;
                    total[a][b] += weight * expect;
                }
            }
        }
        Ok(())
    })?;
    Ok(total)
}

/// [`BandMomenta`] of `frame` (every band it holds) at the Cartesian `k`; a spinor frame's
/// carries the spin-orbit part when the crystal has the term (module documentation).
pub fn band_momenta<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: &Mesh,
    frame: &Frame<R>,
    k: [f64; 3],
    one_center: &[Matrix<R>; 3],
) -> Result<BandMomenta<R>>
where
    Complex<R>: Scalar,
{
    band_momenta_with_hubbard(ctx, setup, mesh, frame, k, one_center, None)
}

/// [`band_momenta`] with the one-center DFT+U commutator `i [V_U, r]` from `hubbard`.
pub fn band_momenta_with_hubbard<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: &Mesh,
    frame: &Frame<R>,
    k: [f64; 3],
    one_center: &[Matrix<R>; 3],
    hubbard: Option<(&Matrix<R>, bool)>,
) -> Result<BandMomenta<R>>
where
    Complex<R>: Scalar,
{
    band_momenta_with(
        ctx,
        setup,
        mesh,
        frame,
        k,
        one_center,
        VelocityOperators {
            hubbard,
            kinetic: None,
            exchange: None,
        },
    )
}

/// [`band_momenta`] with the optional DFT+U (`i [V_U, r]`) and meta-GGA (`i [V_tau, r]`)
/// velocity commutators in `operators`.
pub fn band_momenta_with<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: &Mesh,
    frame: &Frame<R>,
    k: [f64; 3],
    one_center: &[Matrix<R>; 3],
    operators: VelocityOperators<'_, R>,
) -> Result<BandMomenta<R>>
where
    Complex<R>: Scalar,
{
    let whole = momenta(
        ctx,
        setup,
        mesh,
        &frame.samples,
        &frame.projections,
        k,
        one_center,
    )?;
    let add_basis_term = |matrices: &mut [Matrix<R>; 3], v: &[Matrix<R>; 3], c: &Matrix<R>| {
        for (to, mat) in matrices.iter_mut().zip(v) {
            let proj = c.adjoint() * mat * c;
            *to += (&proj + proj.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
        }
    };
    let mut matrices = match frame.components {
        1 => {
            let mut matrices = whole.matrices;
            if let Some((op, _)) = operators.hubbard {
                let velocity = hubbard_velocity(ctx, setup, k, op, false)?;
                add_basis_term(&mut matrices, &velocity, &frame.coefficients);
            }
            matrices
        }
        // A spinor's rows are `(component, band)`, and `p` is diagonal in the spin: `P_ab` is the
        // sum of the two components' blocks.
        2 => {
            let bands = frame.projections.nrows() / 2;
            let mut matrices = whole
                .matrices
                .map(|m| m.view((0, 0), (bands, bands)) + m.view((bands, bands), (bands, bands)));
            if !setup.spin_orbit_couplings.is_empty() {
                let velocity = spin_orbit::velocity(
                    ctx,
                    &setup.shells,
                    &setup.lattice,
                    k,
                    &setup.spin_orbit_projectors,
                    &setup.spin_orbit_couplings,
                )?;
                let c = &frame.coefficients;
                let size = c.nrows();
                for (to, v) in matrices.iter_mut().zip(&velocity) {
                    if v.as_slice().len() != size * size {
                        return Err(invalid(
                            "the spin-orbit velocity does not match the frame's coefficients",
                        ));
                    }
                    let v = rounded::<R>(&Matrix::<f64>::from_row_slice(size, size, v.as_slice()));
                    *to += c.adjoint() * v * c;
                }
            }
            if let Some((op, _)) = operators.hubbard {
                let velocity = hubbard_velocity(ctx, setup, k, op, true)?;
                add_basis_term(&mut matrices, &velocity, &frame.coefficients);
            }
            matrices
        }
        _ => return Err(invalid("a frame has one or two components")),
    };
    if let Some(v_tau) = operators.kinetic {
        let velocity = meta_band_velocity(ctx, setup, frame, k, v_tau)?;
        for (to, v) in matrices.iter_mut().zip(&velocity) {
            *to += v;
        }
    }
    if let Some((crystal, density_matrices, spin)) = operators.exchange {
        let point = crystal
            .points
            .iter()
            .find(|p| {
                (p.k[0] - k[0]).abs() < 1e-12
                    && (p.k[1] - k[1]).abs() < 1e-12
                    && (p.k[2] - k[2]).abs() < 1e-12
            })
            .ok_or_else(|| {
                invalid("hybrid exchange velocity commutator requires a crystal mesh k-point")
            })?;
        let velocity = exchange_velocity_at(ctx, setup, crystal, density_matrices, point, spin)?;
        add_basis_term(&mut matrices, &velocity, &frame.coefficients);
    }
    Ok(BandMomenta {
        matrices,
        residual: whole.residual,
    })
}

/// [`BandMomenta`] of the Bloch basis functions of `point` (`m x m`, the frame the SCF's `H(k)`
/// is assembled in, before the Loewdin transform).
pub fn basis_momenta<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: &Mesh,
    point: &KPoint<R>,
    one_center: &[Matrix<R>; 3],
) -> Result<BandMomenta<R>> {
    basis_momenta_with_hubbard(ctx, setup, mesh, point, one_center, false, None)
}

/// [`basis_momenta`] generalized for spinor (`2m x 2m`, carrying `i [h^SO, r]`) and DFT+U
/// (`i [V_U, r]`) crystals.
pub fn basis_momenta_with_hubbard<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: &Mesh,
    point: &KPoint<R>,
    one_center: &[Matrix<R>; 3],
    spinor: bool,
    hubbard: Option<&Matrix<R>>,
) -> Result<BandMomenta<R>> {
    basis_momenta_with(ctx, setup, mesh, point, one_center, spinor, hubbard, None)
}

/// [`basis_momenta_with_hubbard`] with an optional meta-GGA velocity commutator `i [V_tau, r]`.
#[allow(clippy::too_many_arguments)]
pub fn basis_momenta_with<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: &Mesh,
    point: &KPoint<R>,
    one_center: &[Matrix<R>; 3],
    spinor: bool,
    hubbard: Option<&Matrix<R>>,
    kinetic: Option<&[R]>,
) -> Result<BandMomenta<R>> {
    let whole = momenta(
        ctx,
        setup,
        mesh,
        &point.psi,
        &point.projections,
        point.k,
        one_center,
    )?;
    let mut matrices = if !spinor {
        let mut matrices = whole.matrices;
        if let Some(op) = hubbard {
            let velocity = hubbard_velocity(ctx, setup, point.k, op, false)?;
            for (to, v) in matrices.iter_mut().zip(&velocity) {
                *to += v;
            }
        }
        matrices
    } else {
        let m = setup.shells.functions();
        let mut matrices: [Matrix<R>; 3] = whole.matrices.map(|spatial| {
            let mut big = Matrix::<R>::zeros(2 * m, 2 * m);
            big.view_mut((0, 0), (m, m)).copy_from(&spatial);
            big.view_mut((m, m), (m, m)).copy_from(&spatial);
            big
        });
        if !setup.spin_orbit_couplings.is_empty() {
            let velocity = spin_orbit::velocity(
                ctx,
                &setup.shells,
                &setup.lattice,
                point.k,
                &setup.spin_orbit_projectors,
                &setup.spin_orbit_couplings,
            )?;
            for (to, v) in matrices.iter_mut().zip(&velocity) {
                if v.as_slice().len() != 4 * m * m {
                    return Err(invalid(
                        "the spin-orbit velocity does not match the basis size",
                    ));
                }
                *to += rounded::<R>(&Matrix::from_row_slice(2 * m, 2 * m, v.as_slice()));
            }
        }
        if let Some(op) = hubbard {
            let velocity = hubbard_velocity(ctx, setup, point.k, op, true)?;
            for (to, v) in matrices.iter_mut().zip(&velocity) {
                *to += v;
            }
        }
        matrices
    };
    if let Some(v_tau) = kinetic {
        let velocity = meta_basis_velocity(ctx, setup, point, v_tau, spinor)?;
        for (to, v) in matrices.iter_mut().zip(&velocity) {
            *to += v;
        }
    }
    Ok(BandMomenta {
        matrices,
        residual: whole.residual,
    })
}

/// [`basis_momenta_with`] with optional exact-exchange velocity commutator `i [V_x, r]`.
#[allow(clippy::too_many_arguments)]
pub fn basis_momenta_with_operators<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: &Mesh,
    point: &KPoint<R>,
    one_center: &[Matrix<R>; 3],
    spinor: bool,
    operators: VelocityOperators<'_, R>,
) -> Result<BandMomenta<R>>
where
    Complex<R>: Scalar,
{
    let hubbard = operators.hubbard.map(|(op, _)| op);
    let mut out = basis_momenta_with(
        ctx,
        setup,
        mesh,
        point,
        one_center,
        spinor,
        hubbard,
        operators.kinetic,
    )?;
    if let Some((crystal, density_matrices, spin)) = operators.exchange {
        let velocity = exchange_velocity_at(ctx, setup, crystal, density_matrices, point, spin)?;
        for (to, v) in out.matrices.iter_mut().zip(&velocity) {
            *to += v;
        }
    }
    Ok(out)
}

/// `P = P_grid + proj Delta p proj^dagger` of the functions whose grid samples are the rows of
/// `samples` and whose projector overlaps are the rows of `projections`, Hermitized.
fn momenta<R: PeriodicReal>(
    ctx: &Context,
    setup: &PeriodicSetup,
    mesh: &Mesh,
    samples: &ComplexSamples,
    projections: &Matrix<R>,
    k: [f64; 3],
    one_center: &[Matrix<R>; 3],
) -> Result<BandMomenta<R>> {
    let n = mesh.len();
    let bands = projections.nrows();
    let samples = read_rows::<R>(samples, mandacaru_math::product(&[bands, n])?)?;
    let mut fft = Fft3::<R>::new(ctx, setup.grid.index.shape())?;
    let (parts, _held) = periodic_parts(ctx, &mut fft, mesh, k, &samples, bands)?;
    let symbols = reciprocal::bloch(ctx, &setup.grid, k)?;
    let mut matrices = [
        Matrix::<R>::zeros(bands, bands),
        Matrix::<R>::zeros(bands, bands),
        Matrix::<R>::zeros(bands, bands),
    ];
    let mut largest = R::ZERO;
    let mut defect = R::ZERO;
    // The anti-Hermitian parts of the grid and sphere terms apart, for the refusal's message.
    let mut parts_defect = [R::ZERO; 2];
    let larger = |a: R, b: R| if b > a { b } else { a };
    let largest_of = |m: &Matrix<R>| {
        m.iter()
            .map(|v| nalgebra::ComplexField::modulus(*v))
            .fold(R::ZERO, larger)
    };
    let anti = |m: &Matrix<R>| largest_of(&(m - m.adjoint()));
    for (axis, out) in matrices.iter_mut().enumerate() {
        let weights = &symbols.vectors.as_slice()[axis * n..(axis + 1) * n];
        let mut weighted = parts.clone();
        for mut column in weighted.column_iter_mut() {
            for (value, w) in column.iter_mut().zip(weights) {
                *value *= R::constant(*w / mesh.volume);
            }
        }
        let grid = parts.adjoint() * weighted;
        // The one-center tensor is a table of the geometry (float64), rounded once.
        let sphere = projections * &one_center[axis] * projections.adjoint();
        parts_defect = [
            larger(parts_defect[0], anti(&grid)),
            larger(parts_defect[1], anti(&sphere)),
        ];
        let total = grid + sphere;
        largest = larger(largest, largest_of(&total));
        defect = larger(defect, largest_of(&(&total - total.adjoint())));
        *out = (&total + total.adjoint()) * Complex::new(R::constant(0.5), R::ZERO);
    }
    let residual = defect / larger(largest, raised_tolerance::<R>(MOMENTUM_FLOOR, FLOOR_UNITS));
    let bound = raised_tolerance::<R>(HERMITIAN_TOLERANCE, TOLERANCE_UNITS);
    if residual > bound {
        return Err(mandacaru_math::Error::Kernel(format!(
            "the momentum matrix is not Hermitian: anti-Hermitian part {:.3e} of its \
             largest element (bound {bound:.0e}; grid part {:.3e}, sphere part \
             {:.3e}, absolute)",
            residual.report(),
            parts_defect[0].report(),
            parts_defect[1].report(),
            bound = bound.report()
        )));
    }
    Ok(BandMomenta { matrices, residual })
}

/// The diamagnetic band sum of a crystal along a direction (module documentation).
#[derive(Clone, Debug)]
pub struct Diamagnetic<R: Real = f64> {
    /// `N_dia,s` of each spin channel.
    pub channels: Vec<R>,
    /// The band degeneracy times the sum over channels.
    pub total: R,
    /// The column `N_dia e` of the band-sum tensor (Cartesian; `e . vector = total`): the static
    /// paramagnetic current along every axis of a field along `e`.
    pub vector: [R; 3],
    /// The valence electrons of the cell.
    pub electrons: f64,
    /// The largest anti-Hermitian residual of `P` over the mesh.
    pub residual: R,
}

/// Refuses a mesh that is not closed under `k -> -k` (to 1e-10 in fractional coordinates): its
/// ground state would carry a current.
pub fn check_inversion_closed(mesh: &MeshIndex) -> Result<()> {
    let wrap = |x: f64| x - x.round();
    for i in 0..mesh.points() {
        let k = mesh.point(i);
        let closed = (0..mesh.points()).any(|j| {
            let q = mesh.point(j);
            (0..3).all(|a| wrap(k[a] + q[a]).abs() < 1e-10)
        });
        if !closed {
            return Err(invalid(format!(
                "the k mesh is not closed under k -> -k (no partner of {k:?}); its ground state \
                 would carry a current"
            )));
        }
    }
    Ok(())
}

/// The k-points a band sum visits, each with the share of the mesh it stands for (weights add to
/// one): the whole Gamma-anchored mesh in mesh order on uniform weights, or one representative of
/// every star of a group that the sum's vector is completed over (the propagation's own stars,
/// [`super::realtime`]).
#[derive(Clone, Debug)]
pub struct Stars {
    points: Vec<[f64; 3]>,
    weights: Vec<f64>,
}

impl Stars {
    /// Every point of `mesh`, which must be closed under `k -> -k`.
    pub fn whole(mesh: &MeshIndex) -> Result<Self> {
        check_inversion_closed(mesh)?;
        let count = mesh.points();
        Ok(Self {
            points: (0..count).map(|i| mesh.point(i)).collect(),
            weights: vec![1. / count as f64; count],
        })
    }

    /// The listed fractional `points` at `weights` (one each, summing to one): a mesh reduced to
    /// the stars of a group, whose closure under `-k` was checked on the whole mesh it came from.
    pub fn listed(points: Vec<[f64; 3]>, weights: Vec<f64>) -> Result<Self> {
        let total: f64 = weights.iter().sum();
        if points.is_empty() || points.len() != weights.len() || (total - 1.).abs() > 1e-9 {
            return Err(invalid(
                "a band sum needs one weight per k-point, adding to one",
            ));
        }
        Ok(Self { points, weights })
    }
}

/// Every occupied-to-empty transition of the insulator `sampler` holds, on `stars` (a whole mesh
/// closed under `-k`, or one point per star of a group), along the unit `direction`: per
/// transition its spin channel, its gap `e_c - e_v` and its weight `w_k abs(e . P_cv)^2` (no band
/// degeneracy). The weights are the share of the whole mesh each point stands for, so the sums of
/// scalars (`total`, the per-line weights) are the whole mesh's when the group carries the field
/// and `e`; `cross`, a vector, is the whole mesh's only after the group's average
/// (`solver::sym_vector`).
#[derive(Clone, Debug)]
pub struct Transitions<R: Real = f64> {
    pub channels: Vec<usize>,
    pub gaps: Vec<R>,
    pub weights: Vec<R>,
    /// `w_k Re[conj(e . P_cv) P_cv]` along the three axes (`e .` of it is the weight).
    pub cross: Vec<[R; 3]>,
    /// Electrons one band of a channel holds (2 unpolarized, 1 otherwise).
    pub degeneracy: f64,
    pub electrons: f64,
    /// The cell volume, Bohr^3.
    pub volume: f64,
    /// The largest anti-Hermitian residual of `P` over the mesh.
    pub residual: R,
}

/// [`Transitions`] of `sampler` on `stars` along `direction`.
pub fn transitions<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    stars: &Stars,
    direction: [f64; 3],
) -> Result<Transitions<R>>
where
    Complex<R>: Scalar,
{
    transitions_via(sampler, stars, direction, |bands, visit| {
        sampler.visit_listed(&stars.points, bands, visit)
    })
}

/// [`transitions`] for a caller that holds the matrices of the points of `stars` already, formed
/// as one call of the setup (`formed`: a propagation's crystal, built on them): the result is
/// [`transitions`]'s to the bit, and the points are formed again only when the sampler would not
/// form them as one call itself ([`Sampler::visit_listed_formed`]).
pub fn transitions_formed<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    stars: &Stars,
    direction: [f64; 3],
    formed: &[KPoint<R>],
) -> Result<Transitions<R>>
where
    Complex<R>: Scalar,
{
    transitions_via(sampler, stars, direction, |bands, visit| {
        sampler.visit_listed_formed(&stars.points, formed, bands, visit)
    })
}

/// [`transitions`] over the frames `frames` hands to the visitor it is given, for the band lists
/// of every channel.
fn transitions_via<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    stars: &Stars,
    direction: [f64; 3],
    frames: impl FnOnce(&[Vec<usize>], &mut dyn FnMut(usize, Frame<R>) -> Result<()>) -> Result<()>,
) -> Result<Transitions<R>>
where
    Complex<R>: Scalar,
{
    let norm = direction.iter().map(|v| v * v).sum::<f64>().sqrt();
    if !norm.is_finite() || norm == 0. {
        return Err(invalid("the direction must be a finite nonzero vector"));
    }
    let e = direction.map(|v| v / norm);
    let crystal = sampler.crystal;
    let ctx = &crystal.context;
    let manifold = sampler.manifold(Bands::Occupied, Metal::Undefined).ok();
    let one_center = one_center_momentum(ctx, sampler.setup)?;
    let grid_mesh = Mesh::new(ctx, &sampler.setup.grid)?;
    let all: Vec<Vec<usize>> = (0..sampler.channels())
        .map(|_| (0..crystal.bands()).collect())
        .collect();
    let mut out = Transitions {
        channels: vec![],
        gaps: vec![],
        weights: vec![],
        cross: vec![],
        degeneracy: sampler.degeneracy(),
        electrons: crystal.electrons.report(),
        volume: sampler.lattice.determinant().abs(),
        residual: R::ZERO,
    };
    let e = e.map(R::constant);
    let mut point = vec![0usize; sampler.channels()];
    // Streamed: each frame is dropped after its transitions are read, so the mesh costs one
    // chunk of frames (`Sampler::visit_listed`), never the whole mesh of orbital samples.
    frames(&all, &mut |s, frame| {
        let fractional = stars.points[point[s]];
        let weight = R::constant(stars.weights[point[s]]);
        point[s] += 1;
        let k: [f64; 3] = (sampler.reciprocal * nalgebra::Vector3::from(fractional)).into();
        let momenta = band_momenta_with(
            ctx,
            sampler.setup,
            &grid_mesh,
            &frame,
            k,
            &one_center,
            velocity_operators(sampler.crystal, sampler.state, s)?,
        )?;
        if momenta.residual > out.residual {
            out.residual = momenta.residual;
        }
        let along = &momenta.matrices[0] * Complex::new(e[0], R::ZERO)
            + &momenta.matrices[1] * Complex::new(e[1], R::ZERO)
            + &momenta.matrices[2] * Complex::new(e[2], R::ZERO);
        let energies = frame.energies.as_slice();
        if let Some(ref manifold) = manifold {
            let (lo, hi) = manifold.ranges[s];
            for v in lo..hi {
                for c in hi..energies.len() {
                    let gap = energies[c] - energies[v];
                    if gap <= R::ZERO {
                        return Err(invalid("an empty band lies below an occupied one"));
                    }
                    out.channels.push(s);
                    out.gaps.push(gap);
                    out.weights.push(weight * along[(c, v)].norm_sqr());
                    out.cross.push(std::array::from_fn(|axis| {
                        weight * (along[(c, v)].conj() * momenta.matrices[axis][(c, v)]).re
                    }));
                }
            }
        } else {
            // Metal / fractional-occupation branch: sum over all (v, c) pairs with f_v > f_c,
            // weighting each interband transition by (f_v - f_c) / degeneracy.
            let fermi = sampler.state.fermi.report();
            let width_smear = sampler.state.options.width.report().max(1e-6);
            let smearing = sampler.state.options.smearing;
            let deg = sampler.degeneracy();
            let occ: Vec<f64> = energies
                .iter()
                .map(|e_n| deg * smearing.occupation((e_n.report() - fermi) / width_smear))
                .collect();
            for v in 0..energies.len() {
                for c in (v + 1)..energies.len() {
                    let gap = energies[c] - energies[v];
                    if gap <= R::constant(1e-5) {
                        continue;
                    }
                    let occ_diff = (occ[v] - occ[c]) / deg;
                    if occ_diff <= 1e-6 {
                        continue;
                    }
                    let w_occ = weight * R::constant(occ_diff);
                    out.channels.push(s);
                    out.gaps.push(gap);
                    out.weights.push(w_occ * along[(c, v)].norm_sqr());
                    out.cross.push(std::array::from_fn(|axis| {
                        w_occ * (along[(c, v)].conj() * momenta.matrices[axis][(c, v)]).re
                    }));
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

impl<R: Real> Transitions<R> {
    /// The diamagnetic band sum (module documentation).
    pub fn diamagnetic(&self, channels: usize) -> Diamagnetic<R> {
        let mut per = vec![R::ZERO; channels];
        let mut vector = [R::ZERO; 3];
        let (two, degeneracy) = (R::constant(2.), R::constant(self.degeneracy));
        for (((s, gap), w), cross) in self
            .channels
            .iter()
            .zip(&self.gaps)
            .zip(&self.weights)
            .zip(&self.cross)
        {
            per[*s] += two * *w / *gap;
            for (to, x) in vector.iter_mut().zip(cross) {
                *to += two * degeneracy * *x / *gap;
            }
        }
        Diamagnetic {
            total: degeneracy * per.iter().fold(-R::ZERO, |sum, x| sum + *x),
            vector,
            channels: per,
            electrons: self.electrons,
            residual: self.residual,
        }
    }

    /// The independent-particle `epsilon_2(omega) = (4 pi^2 / (Omega omega^2)) g sum w
    /// delta(omega - gap)` on `frequencies` (Hartree, positive), each line a unit-area Gaussian of
    /// standard deviation `width` (`models::spectrum::line_spectrum`). Its first moment is the
    /// band sum: `int omega epsilon_2 d omega = 2 pi^2 N_dia / Omega`.
    pub fn independent_epsilon2(
        &self,
        ctx: &Context,
        frequencies: &[R],
        width: R,
    ) -> Result<Vec<R>> {
        if frequencies
            .iter()
            .any(|w| !(w.is_finite_value() && *w > R::ZERO))
        {
            return Err(invalid("epsilon_2 needs positive finite frequencies"));
        }
        let degeneracy = R::constant(self.degeneracy);
        let strengths: Vec<R> = self.weights.iter().map(|w| degeneracy * *w).collect();
        let lines = mandacaru_models::spectrum::line_spectrum(
            ctx,
            &self.gaps,
            &strengths,
            frequencies,
            width,
            mandacaru_models::spectrum::LineShape::Gaussian,
        )?;
        let prefactor = R::constant(4. * std::f64::consts::PI.powi(2) / self.volume);
        Ok(lines
            .as_slice()
            .iter()
            .zip(frequencies)
            .map(|(s, w)| prefactor * *s / (*w * *w))
            .collect())
    }
}

/// The diamagnetic band sum of the insulator `sampler` holds, along the unit `direction`, on
/// `stars` ([`transitions`]).
pub fn diamagnetic_sum<R: PeriodicReal>(
    sampler: &Sampler<'_, R>,
    stars: &Stars,
    direction: [f64; 3],
) -> Result<Diamagnetic<R>>
where
    Complex<R>: Scalar,
{
    Ok(transitions(sampler, stars, direction)?.diamagnetic(sampler.channels()))
}
