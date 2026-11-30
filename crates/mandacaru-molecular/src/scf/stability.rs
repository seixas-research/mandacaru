use super::*;

/// Orbital-Hessian sizes (real rotation parameters) up to which the lowest root is found by a
/// dense diagonalization of the operator (every symmetry block seen). Each column is one J/K
/// build, the cost of one SCF iteration, so the dense build costs at most this many SCF
/// iterations (measured, benzene PAW-LCAO SZ in an 8 A box, 225 rotations: 1.23 s, 5.5 ms a
/// column, against 3.5 s for the SCF; seeded Davidson 0.25 s, 45 applications, the same root);
/// above it, seeded Davidson ([`mandacaru_math::davidson::lowest_root`]).
pub const DENSE_HESSIAN_LIMIT: usize = 256;
/// The residual norm a Davidson root of the orbital Hessian must reach.
pub(super) const HESSIAN_TOLERANCE: f64 = 1e-7;

/// The orbital Hessian of a Hartree-Fock determinant (RHF, UHF or GHF) on its occupied-virtual
/// rotations, at the semicanonical orbitals of its density (the occupied and the empty space of
/// each channel's density, each diagonalizing the Fock there). A rotation `x_ai` of channel `s`
/// acts as `(eps_a - eps_i) x_ai + (c_a^+ G_s[D1] c_i)`, `D1_s = c_v x c_o^+ + h.c.`, `G` the
/// method's two-electron response (`2 J - K` for RHF, `J[D1_a + D1_b] - K[D1_s]` for UHF, the
/// spinor `J - K` for GHF). Real orbitals rotate by real `x` (real to real); complex orbitals and
/// GHF by complex `x`, whose real and imaginary parts are separate coordinates. A GHF determinant
/// is invariant under global spin rotations: those exact zero modes are projected out, so they
/// can be neither followed nor mistaken for a saddle. The energy's curvature along a unit mode is
/// `4 root` (RHF) or `2 root` (UHF, GHF).
pub struct OrbitalHessian {
    eri: Arc<crate::integrals::Eri>,
    method: SpinRep,
    /// Semicanonical orbitals (occupied first), their levels, the occupied count, per channel.
    channels: Vec<(Matrix, Vec<f64>, usize)>,
    complex: bool,
    /// Orthonormal columns projected out of the operator.
    zero_modes: DMatrix<f64>,
    /// The occupied-virtual Fock blocks `c_a^+ F c_i` in rotation coordinates: the orbital
    /// gradient (zero at a stationary point); the energy's change along a rotation `x` is
    /// `4 g . x` (RHF) or `2 g . x` (UHF, GHF), so `H x = -g` is the Newton step.
    gradient: DVector<f64>,
    /// The point group of a symmetrized SCF ([`DensityProjector`]): the operator acts on the
    /// totally symmetric rotations only (a restricted real state), so its roots are those of the
    /// subspace the projected SCF lives in, and a mirror-breaking mode is not one of them.
    symmetry: Option<Arc<DensityProjector>>,
}

impl OrbitalHessian {
    /// The Hessian of the determinant of `densities` (one per channel of `method`, orthonormal
    /// frame) under the core operator `h`; `None` when it has no rotation.
    pub(super) fn new(
        eri: Arc<crate::integrals::Eri>,
        h: &Matrix,
        method: SpinRep,
        densities: &[Matrix],
        particles: [usize; 2],
    ) -> Result<Option<Self>> {
        let filled: Vec<usize> = match method {
            SpinRep::Restricted => vec![particles[0]],
            SpinRep::Unrestricted => particles.to_vec(),
            SpinRep::Spinor => vec![particles.iter().sum()],
        };
        if densities.len() != filled.len() {
            return Err(invalid("an orbital Hessian needs one density per channel"));
        }
        let f = fock(eri.as_ref(), h, densities, method);
        let complex = method == SpinRep::Spinor
            || f.iter()
                .chain(densities)
                .any(|m| m.iter().any(|v| v.im != 0.));
        let eigenpairs = |m: &Matrix| -> Result<(Vec<f64>, Matrix)> {
            if m.nrows() == 0 {
                // A channel with no occupied or no empty orbital has nothing to diagonalize there.
                return Ok((Vec::new(), m.clone()));
            }
            if complex {
                eigen(hermitian(m.clone()))
            } else {
                let (values, vectors) = mandacaru_math::linalg::real_eigen(m.map(|v| v.re))?;
                Ok((values, vectors.map(|v| C64::new(v, 0.))))
            }
        };
        let mut channels = Vec::with_capacity(filled.len());
        let mut blocks = Vec::with_capacity(filled.len());
        for ((d, f), &n) in densities.iter().zip(&f).zip(&filled) {
            let size = d.nrows();
            // The density's occupied space: its eigenvectors of the n largest occupations.
            let (_, natural) = eigenpairs(d)?;
            let occupied = Matrix::from_fn(size, n, |p, i| natural[(p, size - 1 - i)]);
            let empty = Matrix::from_fn(size, size - n, |p, a| natural[(p, size - 1 - n - a)]);
            let (eps_o, u_o) = eigenpairs(&(occupied.adjoint() * f * &occupied))?;
            let (eps_v, u_v) = eigenpairs(&(empty.adjoint() * f * &empty))?;
            let (occupied, empty) = (occupied * u_o, empty * u_v);
            let c = Matrix::from_fn(size, size, |p, q| {
                if q < n {
                    occupied[(p, q)]
                } else {
                    empty[(p, q - n)]
                }
            });
            blocks.push(c.columns(n, size - n).adjoint() * f * c.columns(0, n));
            channels.push((c, eps_o.into_iter().chain(eps_v).collect(), n));
        }
        let mut hessian = Self {
            eri,
            method,
            channels,
            complex,
            zero_modes: DMatrix::zeros(0, 0),
            gradient: DVector::zeros(0),
            symmetry: None,
        };
        hessian.gradient = hessian.pack(&blocks);
        let dimension = hessian.size();
        if dimension == 0 {
            return Ok(None);
        }
        hessian.zero_modes = DMatrix::zeros(dimension, 0);
        let spin_conserving = method == SpinRep::Spinor && {
            let m = h.nrows() / 2;
            (0..m).all(|p| {
                (0..m).all(|q| {
                    (h[(p, q)] - h[(m + p, m + q)]).norm() <= 1e-12
                        && h[(p, m + q)].norm() <= 1e-12
                        && h[(m + p, q)].norm() <= 1e-12
                })
            })
        };
        if spin_conserving {
            // The generators -i/2 Sigma_k of the global spin rotations, in the rotation coordinates.
            let (c, _, n) = &hessian.channels[0];
            let m = c.nrows() / 2;
            let one = C64::new(1., 0.);
            let i = C64::new(0., 1.);
            let sigma = |k: usize| {
                Matrix::from_fn(2 * m, 2 * m, |p, q| {
                    let (sp, sq, same) = (p / m, q / m, p % m == q % m);
                    if !same {
                        return C64::default();
                    }
                    match (k, sp, sq) {
                        (0, 0, 1) | (0, 1, 0) => one,
                        (1, 0, 1) => -i,
                        (1, 1, 0) => i,
                        (2, 0, 0) => one,
                        (2, 1, 1) => -one,
                        _ => C64::default(),
                    }
                })
            };
            let candidates: Vec<DVector<f64>> = (0..3)
                .map(|k| {
                    let block = c.columns(*n, 2 * m - n).adjoint()
                        * sigma(k)
                        * c.columns(0, *n)
                        * C64::new(0., -0.5);
                    hessian.pack(&[block])
                })
                .collect();
            let mut columns: Vec<DVector<f64>> = Vec::new();
            for mut t in candidates {
                for _ in 0..2 {
                    for z in &columns {
                        let overlap = z.dot(&t);
                        t -= z * overlap;
                    }
                }
                let norm = t.norm();
                if norm > 1e-8 {
                    columns.push(t / norm);
                }
            }
            if !columns.is_empty() {
                hessian.zero_modes = DMatrix::from_columns(&columns);
            }
        }
        Ok(Some(hessian))
    }
    /// The number of real rotation coordinates.
    fn size(&self) -> usize {
        let factor = if self.complex { 2 } else { 1 };
        self.channels
            .iter()
            .map(|(c, _, n)| factor * n * (c.ncols() - n))
            .sum()
    }
    /// The occupied-virtual blocks `(m - n) x n` of each channel as rotation coordinates: per
    /// channel the real parts row-major (`a * n + i`), then (complex) the imaginary parts.
    fn pack(&self, blocks: &[Matrix]) -> DVector<f64> {
        let mut out = Vec::with_capacity(self.size());
        for block in blocks {
            let rows = (0..block.nrows()).flat_map(|a| (0..block.ncols()).map(move |i| (a, i)));
            out.extend(rows.clone().map(|(a, i)| block[(a, i)].re));
            if self.complex {
                out.extend(rows.map(|(a, i)| block[(a, i)].im));
            }
        }
        DVector::from_vec(out)
    }
    fn unpack(&self, x: &[f64]) -> Vec<Matrix> {
        let mut offset = 0;
        self.channels
            .iter()
            .map(|(c, _, n)| {
                let (n, v) = (*n, c.ncols() - n);
                let block = Matrix::from_fn(v, n, |a, i| {
                    let re = x[offset + a * n + i];
                    let im = if self.complex {
                        x[offset + v * n + a * n + i]
                    } else {
                        0.
                    };
                    C64::new(re, im)
                });
                offset += if self.complex { 2 * v * n } else { v * n };
                block
            })
            .collect()
    }
    /// The Hessian restricted to the totally symmetric rotations of `projector`, when there is one.
    /// The gradient is projected with the operator: its part off the subspace is the two-body
    /// integrals' symmetry noise, which the constrained problem has no coordinate for.
    pub(super) fn constrained(mut self, projector: Option<&Arc<DensityProjector>>) -> Self {
        self.symmetry = projector.cloned();
        if self.symmetry.is_some() {
            let column =
                DMatrix::from_column_slice(self.gradient.len(), 1, self.gradient.as_slice());
            let projected = self.project(column);
            self.gradient = projected.column(0).into_owned();
        }
        self
    }
    fn project(&self, block: DMatrix<f64>) -> DMatrix<f64> {
        let mut block = if self.zero_modes.ncols() == 0 {
            block
        } else {
            let overlap = self.zero_modes.transpose() * &block;
            block - &self.zero_modes * overlap
        };
        if let Some(group) = &self.symmetry {
            for column in 0..block.ncols() {
                let x = self.unpack(block.column(column).as_slice());
                let symmetric: Vec<Matrix> = x
                    .iter()
                    .zip(&self.channels)
                    .map(|(x, (c, _, n))| group.symmetric_rotation(c, *n, x))
                    .collect();
                block.set_column(column, &self.pack(&symmetric));
            }
        }
        block
    }
    /// The spin representation of the determinant.
    pub fn method(&self) -> SpinRep {
        self.method
    }
    /// Whether the rotations carry imaginary parts (complex orbitals or GHF).
    pub fn is_complex(&self) -> bool {
        self.complex
    }
    /// The number of exact zero modes projected out (GHF global spin rotations).
    pub fn zero_modes(&self) -> usize {
        self.zero_modes.ncols()
    }
    /// The orbitals of each channel rotated by `exp(angle K)`, `K` the anti-Hermitian generator
    /// whose occupied-virtual block is the rotation `mode` (coordinates of this operator).
    pub fn rotated(&self, mode: &DVector<f64>, angle: f64) -> Result<Vec<Matrix>> {
        if mode.len() != self.size() || !angle.is_finite() {
            return Err(invalid(
                "a rotation needs a mode of the Hessian's size and a finite angle",
            ));
        }
        self.unpack(mode.as_slice())
            .into_iter()
            .zip(&self.channels)
            .map(|(x, (c, _, n))| {
                let (m, n) = (c.ncols(), *n);
                let mut k = Matrix::zeros(m, m);
                for a in n..m {
                    for i in 0..n {
                        k[(a, i)] = x[(a - n, i)];
                        k[(i, a)] = -x[(a - n, i)].conj();
                    }
                }
                Ok(c * exponential(&k, angle, self.complex)?)
            })
            .collect()
    }
    /// The densities of [`Self::rotated`].
    pub fn rotated_densities(&self, mode: &DVector<f64>, angle: f64) -> Result<Vec<Matrix>> {
        Ok(self
            .rotated(mode, angle)?
            .iter()
            .zip(&self.channels)
            .map(|(c, (_, _, n))| density(c, *n))
            .collect())
    }
}

/// `exp(angle K)` of an anti-Hermitian `K`: real `K` from the eigenpairs `w^2, W` of `-K^2`,
/// `W cos(angle w) W^T + K W (sin(angle w) / w) W^T` (real to rounding, no imaginary part made);
/// complex `K` from the eigenpairs `w, V` of the Hermitian `i K`, `V exp(-i angle w) V^+`.
pub(super) fn exponential(k: &Matrix, angle: f64, complex: bool) -> Result<Matrix> {
    let m = k.nrows();
    if complex {
        let (w, v) = eigen(hermitian(k * C64::new(0., 1.)))?;
        let phases = DVector::from_iterator(m, w.iter().map(|w| C64::from_polar(1., -angle * w)));
        return Ok(&v * Matrix::from_diagonal(&phases) * v.adjoint());
    }
    let k = k.map(|v| v.re);
    let (squares, w) = mandacaru_math::linalg::real_eigen(-(&k * &k))?;
    let frequencies: Vec<f64> = squares.iter().map(|s| s.max(0.).sqrt()).collect();
    let cos = DVector::from_iterator(m, frequencies.iter().map(|w| (angle * w).cos()));
    let sinc = DVector::from_iterator(
        m,
        frequencies.iter().map(|&w| {
            if w < 1e-12 {
                angle
            } else {
                (angle * w).sin() / w
            }
        }),
    );
    let u = &w * DMatrix::from_diagonal(&cos) * w.transpose()
        + &k * &w * DMatrix::from_diagonal(&sinc) * w.transpose();
    Ok(u.map(|v| C64::new(v, 0.)))
}

impl mandacaru_math::davidson::Symmetric for OrbitalHessian {
    fn dimension(&self) -> usize {
        self.size()
    }
    fn diagonal(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.size());
        for (_, eps, n) in &self.channels {
            let n = *n;
            let gaps = (n..eps.len()).flat_map(|a| (0..n).map(move |i| eps[a] - eps[i]));
            out.extend(gaps.clone());
            if self.complex {
                out.extend(gaps);
            }
        }
        out
    }
    fn apply(&self, block: &DMatrix<f64>) -> Result<DMatrix<f64>> {
        let block = self.project(block.clone());
        let mut out = DMatrix::<f64>::zeros(block.nrows(), block.ncols());
        let size = self.channels[0].0.nrows();
        let zero = Matrix::zeros(size, size);
        for column in 0..block.ncols() {
            let x = self.unpack(block.column(column).as_slice());
            let d1: Vec<Matrix> = x
                .iter()
                .zip(&self.channels)
                .map(|(x, (c, _, n))| {
                    let half = c.columns(*n, c.ncols() - n) * x * c.columns(0, *n).adjoint();
                    &half + half.adjoint()
                })
                .collect();
            let response = fock(self.eri.as_ref(), &zero, &d1, self.method);
            let y: Vec<Matrix> = x
                .iter()
                .zip(&self.channels)
                .zip(&response)
                .map(|((x, (c, eps, n)), g)| {
                    let n = *n;
                    let coupled = c.columns(n, c.ncols() - n).adjoint() * g * c.columns(0, n);
                    Matrix::from_fn(x.nrows(), n, |a, i| {
                        x[(a, i)] * C64::new(eps[n + a] - eps[i], 0.) + coupled[(a, i)]
                    })
                })
                .collect();
            out.set_column(column, &self.pack(&y));
        }
        Ok(self.project(out))
    }
}

/// The lowest root of the orbital Hessian of `densities`: `Ok(None)` without a rotation;
/// `converged` false when the root solve is not shown converged (the state is then not shown
/// stable).
pub(super) fn lowest_mode(
    eri: Arc<crate::integrals::Eri>,
    h: &Matrix,
    method: SpinRep,
    densities: &[Matrix],
    particles: [usize; 2],
    projector: Option<&Arc<DensityProjector>>,
) -> Result<Option<(OrbitalHessian, mandacaru_math::davidson::LowestRoot)>> {
    let Some(hessian) = OrbitalHessian::new(eri, h, method, densities, particles)? else {
        return Ok(None);
    };
    let hessian = hessian.constrained(projector);
    let root =
        mandacaru_math::davidson::lowest_root(&hessian, DENSE_HESSIAN_LIMIT, HESSIAN_TOLERANCE)?;
    Ok(root.map(|root| (hessian, root)))
}

/// A converged Hartree-Fock determinant whose orbital Hessian has a root below minus this
/// (Hartree) is a saddle. Degenerate shells held in one determinant keep rotational modes the
/// grid pins at 1e-5 to 3e-4 Ha of either sign; one below minus this is followed.
pub const STABILITY_TOLERANCE: f64 = 1e-5;
/// How many saddles one SCF follows downhill before it reports the state as not converged.
const STABILITY_FOLLOWS: usize = 4;
/// The rotation angles (radians, along the unit mode) of the line search off a saddle.
const STABILITY_ANGLES: [f64; 6] = [0.05, 0.1, 0.2, 0.4, 0.8, 1.2];
/// The first SCF iterations from a rotated determinant take the undamped Fock with the level
/// shift on and no DIIS, so the restart descends from the line search's point instead of
/// extrapolating back to the saddle; DIIS then starts with an empty history.
pub(super) const SETTLE_ITERATIONS: usize = 12;
/// The level shift (Hartree) of those iterations.
pub(super) const SETTLE_SHIFT: f64 = 0.5;
/// The most second-order steps of [`second_order_descent`].
const NEWTON_STEPS: usize = 200;
/// The longest second-order step (radians).
const NEWTON_RADIUS: f64 = 0.2;
/// The lowest eigenvalue (Hartree) of the shifted Hessian of a second-order step.
const NEWTON_MARGIN: f64 = 0.02;

/// Stability following of a converged Hartree-Fock candidate (RHF, UHF, GHF): an aufbau
/// determinant can still be a saddle, which the SCF holds once it reaches it (N2 PAW-LCAO SZ in a
/// box, root -0.32 Ha, 0.67 Ha above the minimum). While the lowest root of the orbital Hessian
/// is below `-STABILITY_TOLERANCE`, the determinant is rotated along that mode to the lowest of
/// [`STABILITY_ANGLES`] and the SCF restarts from it as a descent ([`SETTLE_ITERATIONS`]); if
/// that restart does not end converged and lower, it restarts from the same point by
/// [`second_order_descent`]. A lower restart is kept, converged or not as it is (an
/// unconverged one ends the following, reported as not converged); a restart that is not lower,
/// a root solve not shown converged, or a saddle left after [`STABILITY_FOLLOWS`] restarts makes
/// the state not converged: a saddle is never returned as a converged state.
pub(super) fn follow_instabilities(
    integrals: &MolecularIntegrals,
    method: SpinRep,
    h: &Matrix,
    particles: [usize; 2],
    options: &ScfOptions,
    projector: Option<&Arc<DensityProjector>>,
    mut best: Candidate,
) -> Result<Candidate> {
    for follow in 0..=STABILITY_FOLLOWS {
        if !best.converged {
            break;
        }
        let eri = integrals.eri()?;
        let Some((hessian, root)) = lowest_mode(
            eri.clone(),
            h,
            method,
            &best.densities,
            particles,
            projector,
        )?
        else {
            break;
        };
        if !root.converged {
            best.converged = false;
            break;
        }
        if root.value >= -STABILITY_TOLERANCE {
            break;
        }
        if follow == STABILITY_FOLLOWS {
            best.converged = false;
            break;
        }
        let start = descent(eri.as_ref(), h, method, &hessian, &root.vector)?;
        let below = |c: &Candidate| c.energy < best.energy - 1e-10;
        let mut candidate = iterate(
            integrals,
            method,
            h,
            particles,
            start.clone(),
            options,
            projector,
            SETTLE_ITERATIONS,
        )?;
        if !(candidate.converged && below(&candidate)) {
            let second =
                second_order_descent(integrals, method, h, particles, options, projector, start)?;
            if (second.converged && below(&second)) || second.energy < candidate.energy - 1e-10 {
                candidate = second;
            }
        }
        if below(&candidate) {
            best = candidate;
        } else {
            best.converged = false;
            break;
        }
    }
    Ok(best)
}

/// Second-order steps of a restart off a saddle or out of a soft/oscillating valley:
/// at the semicanonical orbitals of each point, the step `x = -(H + mu)^-1 g` with `mu` holding
/// the shifted Hessian [`NEWTON_MARGIN`] above zero (or zero on a strictly positive Hessian so
/// soft atomic/shell valleys move at full Newton step), at most [`NEWTON_RADIUS`] long, accepted
/// when the energy falls (or, at the float rounding floor of a positive Hessian, when `[F, D]`
/// falls strictly); then the SCF from the last point.
pub(super) fn second_order_descent(
    integrals: &MolecularIntegrals,
    method: SpinRep,
    h: &Matrix,
    particles: [usize; 2],
    options: &ScfOptions,
    projector: Option<&Arc<DensityProjector>>,
    start: Vec<Matrix>,
) -> Result<Candidate> {
    let eri = integrals.eri()?;
    let filled: Vec<usize> = match method {
        SpinRep::Restricted => vec![particles[0]],
        SpinRep::Unrestricted => particles.to_vec(),
        SpinRep::Spinor => vec![particles.iter().sum()],
    };
    let densities = |c: &[Matrix]| -> Vec<Matrix> {
        let d: Vec<Matrix> = c.iter().zip(&filled).map(|(c, &n)| density(c, n)).collect();
        match projector {
            Some(projector) => d.iter().map(|d| projector.project(d)).collect(),
            None => d,
        }
    };
    let mut c = start;
    let mut d = densities(&c);
    let mut f_now = fock(eri.as_ref(), h, &d, method);
    let mut value = energy(&d, &f_now, h, method);
    let mut stat_now = stationarity_in(projector, &f_now, &d);
    let mut radius = NEWTON_RADIUS;
    let mut missed = false;
    for _ in 0..NEWTON_STEPS {
        let Some(hessian) = OrbitalHessian::new(eri.clone(), h, method, &d, particles)? else {
            break;
        };
        let hessian = hessian.constrained(projector);
        let target = (options.tolerance * 1e-2).max(1e-13);
        if hessian.gradient.amax() < target && stat_now < target {
            break;
        }
        let Some(root) = mandacaru_math::davidson::lowest_root(
            &hessian,
            DENSE_HESSIAN_LIMIT,
            HESSIAN_TOLERANCE,
        )?
        else {
            break;
        };
        if !root.converged {
            break;
        }
        let cg_tol = 1e-8;
        let cg_iters = hessian.size().max(200);
        let shift = if root.value > 1e-6 {
            0.
        } else if root.value >= -STABILITY_TOLERANCE {
            (2. * (-root.value).max(0.)).max(1e-7)
        } else {
            (NEWTON_MARGIN - root.value).max(0.)
        };
        let mut solve = mandacaru_math::davidson::solve_shifted(
            &hessian,
            shift,
            &-&hessian.gradient,
            cg_tol,
            cg_iters,
        )?;
        if !solve.positive && shift < NEWTON_MARGIN - root.value {
            let safe_shift = (NEWTON_MARGIN - root.value).max(NEWTON_MARGIN);
            solve = mandacaru_math::davidson::solve_shifted(
                &hessian,
                safe_shift,
                &-&hessian.gradient,
                cg_tol,
                cg_iters,
            )?;
        }
        if !solve.positive {
            // The shifted Hessian has a direction of non-positive curvature: the root search
            // missed a lower root, so no point reached from here is shown to be a minimum.
            missed = true;
            break;
        }
        let mut x = solve.x;
        if x.norm() > radius {
            x *= radius / x.norm();
        }
        if root.value < -STABILITY_TOLERANCE {
            // Negative curvature: the trust region's step reaches its boundary along the mode,
            // downhill to first order.
            let sign = if root.vector.dot(&hessian.gradient) > 0. {
                -1.
            } else {
                1.
            };
            let along = (radius * radius - x.norm_squared()).max(0.).sqrt();
            x += &root.vector * (sign * along);
        }
        let mut accepted = false;
        let step_floor = (options.tolerance * 1e-3).min(1e-12);
        while x.norm() > step_floor {
            let trial = hessian.rotated(&x, 1.)?;
            let td = densities(&trial);
            let tf = fock(eri.as_ref(), h, &td, method);
            let trial_value = energy(&td, &tf, h, method);
            let trial_stat = stationarity_in(projector, &tf, &td);
            let floor_tol = 1e-12 * (1. + value.abs());
            if trial_value < value
                || (root.value >= -STABILITY_TOLERANCE
                    && trial_value <= value + floor_tol
                    && trial_stat < 0.9 * stat_now)
            {
                (c, d, f_now, value, stat_now) = (trial, td, tf, trial_value, trial_stat);
                radius = (2. * radius).min(NEWTON_RADIUS);
                accepted = true;
                break;
            }
            x *= 0.5;
            radius *= 0.5;
        }
        if !accepted {
            break;
        }
    }
    let _ = f_now;
    let mut out = iterate(integrals, method, h, particles, c, options, projector, 0)?;
    out.converged &= !missed;
    Ok(out)
}

/// The orbitals of `hessian` rotated along the unit `mode` to the angle of [`STABILITY_ANGLES`]
/// with the lowest energy.
pub(super) fn descent(
    eri: &crate::integrals::Eri,
    h: &Matrix,
    method: SpinRep,
    hessian: &OrbitalHessian,
    mode: &DVector<f64>,
) -> Result<Vec<Matrix>> {
    let mut lowest = (f64::INFINITY, STABILITY_ANGLES[0]);
    for angle in STABILITY_ANGLES {
        let d = hessian.rotated_densities(mode, angle)?;
        let value = energy(&d, &fock(eri, h, &d, method), h, method);
        if value < lowest.0 {
            lowest = (value, angle);
        }
    }
    hessian.rotated(mode, lowest.1)
}
