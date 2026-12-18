//! Two-component Bloch states with a vector magnetization and separable SOC.
//! Spin-major ordering: alpha orbitals followed by beta orbitals.
use super::{invalid, solver, Crystal, KPoint};
use crate::real::PeriodicReal;
use mandacaru_math::{running_sum, storage::MatrixSource, Buffer, Real, Result, C64};
use mandacaru_models::noncollinear::component;
use nalgebra::{DMatrix, Matrix3, Rotation3, UnitQuaternion, SVD};
use num_complex::Complex;
type Matrix = DMatrix<C64>;

/// The spinor XC. LDA, PBE, their rVV10 forms and the semilocal part of HSE06 take the
/// noncollinear gradient reduction on the four Pauli channels (`models::noncollinear_xc`), the
/// crystal's spectral derivative for the gradients and the divergence: exact for a
/// collinear state and smooth at every node of `m`, with no frame or axis. The partial core sits in
/// the charge channel, so the charge potential is `dE / d core` itself. `Terms::gradients` and
/// `flux` are the Pauli channels' (and, with rVV10, the total density's, a fifth channel): a strain
/// moves each as `-delta_cb d_a`, the contraction of the stress's spectral-gradient term.
///
/// A meta-GGA takes the four-branch extension of the same reduction
/// ([`meta_exchange_correlation`]).
pub fn exchange_correlation(
    c: &Crystal,
    fft: &mut mandacaru_math::fft::Fft3,
    fields: &[f64],
    tau: Option<&[f64]>,
) -> Result<super::fields::Terms> {
    exchange_correlation_with(c, solver::GridFftRef::Float64(fft), fields, tau)
}

pub(crate) fn exchange_correlation_with(
    c: &Crystal,
    fft: solver::GridFftRef<'_>,
    fields: &[f64],
    tau: Option<&[f64]>,
) -> Result<super::fields::Terms> {
    let fft = match fft {
        solver::GridFftRef::Float64(fft) => return exchange_correlation_in(c, fft, fields, tau),
        fft => fft,
    };
    if c.time_reversal {
        return super::fields::evaluate_with(c, fft, fields, tau, 1);
    }
    if let Some(tau) = tau {
        return meta_exchange_correlation(c, fft, fields, tau);
    }
    let n = c.grid.index.points();
    let kind = mandacaru_models::functional(&c.functional)?.semilocal;
    let mut pauli = c.context.copy_slice(fields)?;
    for k in 0..n {
        pauli.as_mut_slice()[k] += c.core.as_slice()[k];
    }
    let lifted = mandacaru_models::noncollinear_xc::evaluate_on(
        &c.context,
        &c.grid,
        &mut solver::Spectral::new(c, fft)?,
        pauli.as_slice(),
        &c.functional,
        c.relativistic && kind.relativistic_exchange(),
        true,
    )?;
    Ok(super::fields::Terms {
        energy: lifted.energy,
        potential: lifted.potentials,
        kinetic_potential: None,
        gradients: lifted.gradients,
        flux: lifted.flux,
        nonlocal_source: lifted.nonlocal_source,
    })
}

/// [`exchange_correlation`] in the scalar `R` of the crystal.
pub(crate) fn exchange_correlation_in<R: PeriodicReal>(
    c: &Crystal<R>,
    fft: &mut mandacaru_math::fft::Fft3<R>,
    fields: &[R],
    tau: Option<&[R]>,
) -> Result<super::fields::Terms<R>> {
    if c.time_reversal {
        return super::fields::evaluate_in(c, fft, fields, tau, 1);
    }
    let n = c.grid.index.points();
    let kind = mandacaru_models::functional(&c.functional)?.semilocal;
    let mut pauli = c.context.copy_slice(fields)?;
    for k in 0..n {
        pauli.as_mut_slice()[k] += c.core.as_slice()[k];
    }
    if let Some(tau) = tau {
        let mut kinetic = c.context.copy_slice(tau)?;
        for k in 0..n {
            kinetic.as_mut_slice()[k] += c.core_tau.as_ref().map_or(R::ZERO, |t| t.as_slice()[k]);
        }
        let lifted = mandacaru_models::noncollinear_xc::evaluate_meta_on(
            &c.context,
            &c.grid,
            &mut solver::SpectralIn::new(c, fft)?,
            (pauli.as_slice(), kinetic.as_slice(), None),
            &c.functional,
            (c.relativistic, true),
        )?;
        return Ok(super::fields::Terms {
            energy: lifted.energy,
            potential: lifted.potentials,
            kinetic_potential: Some(lifted.kinetic),
            gradients: Some(lifted.gradients),
            flux: Some(lifted.flux),
            nonlocal_source: lifted.nonlocal_source,
        });
    }
    let lifted = mandacaru_models::noncollinear_xc::evaluate_on(
        &c.context,
        &c.grid,
        &mut solver::SpectralIn::new(c, fft)?,
        pauli.as_slice(),
        &c.functional,
        c.relativistic && kind.relativistic_exchange(),
        true,
    )?;
    Ok(super::fields::Terms {
        energy: lifted.energy,
        potential: lifted.potentials,
        kinetic_potential: None,
        gradients: lifted.gradients,
        flux: lifted.flux,
        nonlocal_source: lifted.nonlocal_source,
    })
}

/// The spinor meta-GGA (r2SCAN, r2SCAN+rVV10): the four-branch lift of the Pauli fields and
/// kinetic densities (`models::noncollinear_xc::evaluate_meta_on`) with the crystal's
/// spectral gradients and divergence, the partial core in the charge and its kinetic density in
/// `tau_0`: so the charge and `tau_0` potentials are `dE / d core` and `dE / d core_tau` themselves.
fn meta_exchange_correlation(
    c: &Crystal,
    fft: solver::GridFftRef<'_>,
    fields: &[f64],
    tau: &[f64],
) -> Result<super::fields::Terms> {
    let n = c.grid.index.points();
    let mut pauli = c.context.copy_slice(fields)?;
    let mut kinetic = c.context.copy_slice(tau)?;
    for k in 0..n {
        pauli.as_mut_slice()[k] += c.core.as_slice()[k];
        kinetic.as_mut_slice()[k] += c.core_tau.as_ref().map_or(0., |t| t.as_slice()[k]);
    }
    let lifted = mandacaru_models::noncollinear_xc::evaluate_meta_on(
        &c.context,
        &c.grid,
        &mut solver::Spectral::new(c, fft)?,
        (pauli.as_slice(), kinetic.as_slice(), None),
        &c.functional,
        (c.relativistic, true),
    )?;
    Ok(super::fields::Terms {
        energy: lifted.energy,
        potential: lifted.potentials,
        kinetic_potential: Some(lifted.kinetic),
        gradients: Some(lifted.gradients),
        flux: Some(lifted.flux),
        nonlocal_source: lifted.nonlocal_source,
    })
}

/// The Lowdin transformation of one k-point, block diagonal in spin for a spinor.
pub(super) fn lowdin_block<R: PeriodicReal>(
    point: &KPoint<R>,
    m: usize,
    spinor: bool,
) -> DMatrix<Complex<R>> {
    if !spinor {
        return point.lowdin.clone();
    }
    DMatrix::<Complex<R>>::from_fn(2 * m, 2 * m, |i, j| {
        if i / m == j / m {
            point.lowdin[(i % m, j % m)]
        } else {
            Complex::new(R::ZERO, R::ZERO)
        }
    })
}

pub fn diagonalize(
    c: &Crystal,
    point: &KPoint,
    fields: &[f64],
    moments: &[C64],
) -> Result<(Vec<f64>, Matrix, Matrix)> {
    // The exact exchange K(k) of a hybrid is not part of (fields, moments): refuse, never drop it.
    if c.screened_exchange()?.is_some() {
        return Err(invalid(
            "spinor diagonalize without the exact exchange of a hybrid crystal; \
             use diagonalize_with_exchange",
        ));
    }
    // Nor is a meta-GGA's kinetic potential: refuse rather than drop its operator.
    if mandacaru_models::functional(&c.functional)?.requires_tau {
        return Err(invalid(
            "spinor diagonalize without the kinetic potential of a meta-GGA crystal; \
             use solver::diagonalize_with_exchange",
        ));
    }
    diagonalize_with_exchange(c, point, fields, moments, None, None)
}

pub fn diagonalize_with_exchange(
    c: &Crystal,
    point: &KPoint,
    fields: &[f64],
    moments: &[C64],
    hubbard: Option<&Matrix>,
    exchange: Option<&Matrix>,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
    diagonalize_with_solver(
        c,
        point,
        fields,
        moments,
        None,
        hubbard,
        exchange,
        solver::Eigensolver::Direct,
        1e-2,
        0.0,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn diagonalize_with_solver<R: PeriodicReal>(
    c: &Crystal<R>,
    point: &KPoint<R>,
    fields: &[R],
    moments: &[Complex<R>],
    kinetic: Option<&[R]>,
    hubbard: Option<&DMatrix<Complex<R>>>,
    exchange: Option<&DMatrix<Complex<R>>>,
    eigensolver: solver::Eigensolver,
    switch_tolerance: f64,
    current_residual: f64,
    previous_y: Option<&DMatrix<Complex<R>>>,
) -> Result<(Vec<R>, DMatrix<Complex<R>>, DMatrix<Complex<R>>)> {
    if !c.spinor {
        return Err(invalid(
            "the spinor diagonalization takes a spinor crystal: a collinear one is solved by \
             solver::diagonalize_with_solver",
        ));
    }
    solver::diagonalize_with_solver_ws(
        c,
        point,
        fields,
        moments,
        kinetic,
        hubbard,
        exchange,
        eigensolver,
        switch_tolerance,
        current_residual,
        previous_y,
        None,
    )
}

/// Spatial Hermitian matrices for (n, mx, my, mz); public for the spinor force. This retains transverse
/// coherences; dropping the off-diagonal spin blocks would discard SOC.
pub fn density<R: PeriodicReal, M: MatrixSource<R> + Sync>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<(Buffer<R>, Buffer<Complex<R>>)> {
    if matrices.len() != c.points.len() {
        return Err(invalid(
            "spinor density matrices must match the Bloch basis and k-point mesh",
        ));
    }
    let n = c.grid.index.points();
    let p = c.p;
    let mut rho = c.context.allocate::<R>(c.field_channels() * n)?;
    let mut projected = DMatrix::<Complex<R>>::zeros(p, p);
    for (point, d) in c.points.iter().zip(matrices) {
        let d = d.matrix(&c.context)?;
        if d.shape() != (2 * c.m, 2 * c.m) {
            return Err(invalid("spinor matrix dimensions disagree with the basis"));
        }
        let d = component(&d, c.m, 0);
        projected += point.projections.adjoint()
            * &d
            * &point.projections
            * Complex::new(point.weight, R::ZERO);
    }
    // Term `k * channels + a`: component `a` of point `k`, into field `a` (the grid split by
    // range, `solver::accumulate_densities`).
    let channels = c.field_channels();
    solver::accumulate_densities(
        c,
        c.points.len() * channels,
        |t| {
            let (k, a) = (t / channels, t % channels);
            let point = &c.points[k];
            let d = matrices[k].matrix(&c.context)?;
            Ok((point, component(&d, c.m, a), point.weight, a))
        },
        rho.as_mut_slice(),
    )?;
    let mut q = c.context.allocate::<Complex<R>>(c.channels)?;
    for a in 0..c.channels {
        q.as_mut_slice()[a] = (0..p)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| projected[(i, j)] * c.blocks.as_slice()[(a * p + j) * p + i])
            .sum();
    }
    if c.time_reversal || !c.permutations.is_empty() {
        if c.time_reversal {
            let mut charge = c.context.allocate::<R>(n)?;
            solver::sym_field(c, rho.as_slice(), charge.as_mut_slice());
            rho = charge;
        } else {
            let mut sym = c.context.allocate::<R>(4 * n)?;
            solver::sym_pauli_fields(c, rho.as_slice(), sym.as_mut_slice())?;
            rho = sym;
        }
        let mut moments = c.context.allocate::<Complex<R>>(c.channels)?;
        for a in 0..c.channels {
            moments.as_mut_slice()[a] = (0..c.channels)
                .map(|b| c.qsym.as_slice()[a * c.channels + b] * q.as_slice()[b])
                .sum();
        }
        q = moments;
    }
    Ok((rho, q))
}
pub fn fixed_energy<R: PeriodicReal>(point: &KPoint<R>, d: &DMatrix<Complex<R>>, m: usize) -> R {
    (component(d, m, 0) * &point.fixed).trace().re
        + point
            .spin_orbit
            .as_ref()
            .map_or(R::ZERO, |soc| (d * soc).trace().re)
}
pub fn spin_orbit_energy<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<R> {
    let terms = c
        .points
        .iter()
        .zip(matrices)
        .map(|(point, d)| {
            let d = d.matrix(&c.context)?;
            Ok(point.weight
                * point
                    .spin_orbit
                    .as_ref()
                    .map_or(R::ZERO, |soc| (&*d * soc).trace().re))
        })
        .collect::<Result<Vec<R>>>()?;
    Ok(running_sum(terms))
}
/// The stiffness (Hartree per radian squared) below which the orientation of a magnetic state is
/// left to the SCF. Measured on N next to Ne (`nne_ldafr`, anisotropy tensor `diag(-6.8e-7, -6.9e-7,
/// -5e-9)` Ha): a state `0.026` rad off its optimum, with a smallest stiffness of `6.9e-7` Ha/rad^2,
/// left a transverse density residual of `4.0e-7` (L1), i.e. about `0.02 * stiffness * angle`. A
/// stiffness of `1e-10` leaves under `2e-12` per radian of angle error, three decades below the
/// density tolerance `1e-9`, so a softer mode cannot hold up the stopping rule and its orientation
/// (which would be fixed by noise) is not touched.
pub const ORIENTATION_STIFFNESS_FLOOR: f64 = 1e-10;

/// The anisotropy tensor of the spin-orbit energy of the density matrices `matrices` under a RIGID
/// spin rotation `D -> (1 x U) D (1 x U^+)`: with `D = 1/2 sum_a sigma_a x d_a` (`d_a =
/// component(D, a)`) and `h^SO = 1/2 sum_a sigma_a x h_a`, a rotation `d_a -> sum_b R_ab d_b` makes
/// `E_SO(R) = const + sum_ab R_ab M_ab`, `M_ab = 1/2 sum_k w_k tr(d_b h_a)`.
fn anisotropy<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<Matrix3<R>> {
    let mut tensor = Matrix3::<R>::zeros();
    for (point, d) in c.points.iter().zip(matrices) {
        let Some(soc) = &point.spin_orbit else {
            continue;
        };
        let d = d.matrix(&c.context)?;
        let h: Vec<DMatrix<Complex<R>>> = (1..4).map(|a| component(soc, c.m, a)).collect();
        for b in 0..3 {
            let db = component(&d, c.m, b + 1);
            for (a, ha) in h.iter().enumerate() {
                // tr(d_b h_a) for two Hermitian matrices is real: sum_ij d_b[i, j] h_a[j, i].
                let trace: R = running_sum(
                    (0..c.m)
                        .flat_map(|i| (0..c.m).map(move |j| (i, j)))
                        .map(|(i, j)| (db[(i, j)] * ha[(j, i)]).re),
                );
                tensor[(a, b)] += R::constant(0.5) * point.weight * trace;
            }
        }
    }
    if !c.permutations.is_empty() {
        // The rotations are the group's, found on the geometry in float64: rounded once.
        let axials = solver::magnetic_axial_rotations(c)?;
        let mut averaged = Matrix3::<R>::zeros();
        for m in &axials {
            let m = m.map(R::constant);
            averaged += m * tensor * m.transpose();
        }
        tensor = averaged / R::constant(axials.len() as f64);
    }
    Ok(tensor)
}

/// The rigid spin rotation `U` (an SU(2) matrix, `[[u00, u01], [u10, u11]]`) that minimizes the
/// spin-orbit energy of `matrices` at their fixed spatial structure, or `None` when the state needs
/// none: a time-reversal-symmetric crystal, a crystal without a spin-orbit matrix, an orientation
/// already optimal, or an orientation whose stiffness is below
/// [`ORIENTATION_STIFFNESS_FLOOR`].
///
/// Every other term of the energy (kinetic, Hartree, the semilocal and the screened exchange, the
/// spheres, the entropy) is invariant under a global spin rotation, so the optimum over the
/// rotation is the Procrustes problem `min tr(R^T M)`, solved in closed form by the SVD of `-M`.
/// The orientation of a state is a nearly neutral mode of the SCF map: on `nne_ldafr` the transverse
/// density residual stayed at `4.0e-7` (L1) for 1000 iterations of plain linear mixing (weights
/// `0.25` and `0.8`) and under Pulay mixing of 2 to 10 vectors, with the energy converged to
/// `1e-13`, and the Pulay coefficients reached `|alpha|` of 142. Mixing cannot resolve the mode
/// from the noise of the others, so the output state is put at the optimum orientation instead,
/// which turns the mode into one the mixer contracts at once (205, 98 and 131 iterations from
/// `z`, `x` and `y`). At a fixed point the optimum is the identity, so the fixed points of the SCF
/// are those it had; the SCF now relaxes the orientation to the nearest optimum of the SOC
/// energy at fixed spatial structure, and a state with its direction constrained is not available.
/// The coefficients and the density matrices are rotated, not the eigenvalues or the potentials:
/// at convergence the rotation is the identity, a result that stopped at the iteration limit is not
/// internally consistent in this one respect.
pub fn optimal_rotation<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<Option<[[Complex<R>; 2]; 2]>> {
    if c.time_reversal || !c.spinor || c.points.iter().all(|p| p.spin_orbit.is_none()) {
        return Ok(None);
    }
    let tensor = anisotropy(c, matrices)?;
    let svd = SVD::new(-tensor, true, true);
    let (Some(u), Some(vt)) = (svd.u, svd.v_t) else {
        return Ok(None);
    };
    let mut singular = svd.singular_values.as_slice().to_vec();
    let sign = if (u * vt).determinant() < R::ZERO {
        -R::ONE
    } else {
        R::ONE
    };
    // The proper rotation flips the sign of the smallest singular value when `det(U V^T) < 0`.
    let smallest = (0..3)
        .min_by(|&i, &j| singular[i].total_order(singular[j]))
        .unwrap_or(0);
    singular[smallest] *= sign;
    let mut stiffness = singular[1] + singular[2];
    for i in 1..3 {
        let candidate = singular[(i + 1) % 3] + singular[(i + 2) % 3];
        if candidate < stiffness {
            stiffness = candidate;
        }
    }
    // A stiffness below what the rounding of the tensor resolves leaves the orientation to the
    // SCF, as one below the floor does (the floor as entered at float64).
    let floor = mandacaru_math::raised_tolerance::<R>(ORIENTATION_STIFFNESS_FLOOR, 1);
    if !(stiffness.is_finite_value() && stiffness > floor) {
        return Ok(None);
    }
    let flip = Matrix3::from_diagonal(&nalgebra::Vector3::new(R::ONE, R::ONE, sign));
    let rotation = Rotation3::from_matrix_unchecked(u * flip * vt);
    let q = UnitQuaternion::from_rotation_matrix(&rotation);
    let (w, x, y, z) = (q.w, q.i, q.j, q.k);
    // The turn is none below sixteen roundings of the quaternion (at float64 the entered
    // `1e-30` of the squared norm).
    let least = R::TOLERANCE_UNIT * R::constant(16.);
    let least = least * least;
    let none = if least > R::constant(1e-30) {
        least
    } else {
        R::constant(1e-30)
    };
    if x * x + y * y + z * z < none {
        return Ok(None);
    }
    let i = Complex::<R>::i();
    let real = |v: R| Complex::new(v, R::ZERO);
    Ok(Some([
        [real(w) - i * z, -i * x - real(y)],
        [-i * x + real(y), real(w) + i * z],
    ]))
}

/// `(U x 1) A` for a matrix with spin-major rows (`A_s = sum_t U_st A_t`).
pub fn rotate_rows<R: Real>(
    a: &DMatrix<Complex<R>>,
    m: usize,
    u: &[[Complex<R>; 2]; 2],
) -> DMatrix<Complex<R>> {
    let mut out = DMatrix::<Complex<R>>::zeros(a.nrows(), a.ncols());
    for s in 0..2 {
        for t in 0..2 {
            let block = a.view((t * m, 0), (m, a.ncols())).into_owned() * u[s][t];
            let mut target = out.view_mut((s * m, 0), (m, a.ncols()));
            target += block;
        }
    }
    out
}

/// `(1 x U) D (1 x U^+)`: the density matrix of the rigidly rotated state.
pub fn rotate_density<R: Real>(
    d: &DMatrix<Complex<R>>,
    m: usize,
    u: &[[Complex<R>; 2]; 2],
) -> DMatrix<Complex<R>> {
    let left = rotate_rows(d, m, u);
    rotate_rows(&left.adjoint(), m, u).adjoint()
}

/// Total moment uses the PAW overlap metric, including augmentation charge.
pub fn magnetic_moment<R: PeriodicReal, M: MatrixSource<R>>(
    c: &Crystal<R>,
    matrices: &[M],
) -> Result<R> {
    if c.time_reversal {
        return Ok(R::ZERO);
    }
    let mut squares = Vec::with_capacity(3);
    for a in 1..4 {
        let terms = c
            .points
            .iter()
            .zip(matrices)
            .map(|(point, d)| {
                let d = d.matrix(&c.context)?;
                Ok(point.weight * (component(&d, c.m, a) * &point.overlap).trace().re)
            })
            .collect::<Result<Vec<R>>>()?;
        let v = running_sum(terms);
        squares.push(v * v);
    }
    Ok(nalgebra::ComplexField::sqrt(running_sum(squares)))
}
