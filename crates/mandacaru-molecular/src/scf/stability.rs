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
pub struct OrbitalHessian<'a, R: MolecularReal = f64> {
    eri: Arc<dyn TwoBody<R> + 'a>,
    method: SpinRep,
    /// Semicanonical orbitals (occupied first), their levels, the occupied count, per channel.
    channels: Vec<(Matrix<R>, Vec<R>, usize)>,
    complex: bool,
    /// Orthonormal columns projected out of the operator.
    zero_modes: DMatrix<R>,
    /// The occupied-virtual Fock blocks `c_a^+ F c_i` in rotation coordinates: the orbital
    /// gradient (zero at a stationary point); the energy's change along a rotation `x` is
    /// `4 g . x` (RHF) or `2 g . x` (UHF, GHF), so `H x = -g` is the Newton step.
    gradient: DVector<R>,
    /// The point group of a symmetrized SCF ([`DensityProjector`]): the operator acts on the
    /// totally symmetric rotations only (a restricted real state), so its roots are those of the
    /// subspace the projected SCF lives in, and a mirror-breaking mode is not one of them.
    symmetry: Option<Arc<DensityProjector<R>>>,
}

impl<'a, R: MolecularReal> OrbitalHessian<'a, R> {
    /// The Hessian of the determinant of `densities` (one per channel of `method`, orthonormal
    /// frame) under the core operator `h`; `None` when it has no rotation.
    pub(super) fn new(
        eri: Arc<dyn TwoBody<R> + 'a>,
        h: &Matrix<R>,
        method: SpinRep,
        densities: &[Matrix<R>],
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
        let f = fock(eri.as_ref(), h, densities, method)?;
        let complex = method == SpinRep::Spinor
            || f.iter()
                .chain(densities)
                .any(|m| m.iter().any(|v| v.im != R::ZERO));
        let eigenpairs = |m: &Matrix<R>| -> Result<(Vec<R>, Matrix<R>)> {
            if m.nrows() == 0 {
                // A channel with no occupied or no empty orbital has nothing to diagonalize there.
                return Ok((Vec::new(), m.clone()));
            }
            if complex {
                eigen(hermitian(m.clone()))
            } else {
                let (values, vectors) = mandacaru_math::linalg::real_eigen(m.map(|v| v.re))?;
                Ok((values, vectors.map(|v| Complex::new(v, R::ZERO))))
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
            // The spin blocks are copies of one operator unless a spin-orbit term is added.
            let tolerance = R::constant(1e-12).larger(R::EPS);
            let size = |v: Complex<R>| v.re.hyp(v.im);
            (0..m).all(|p| {
                (0..m).all(|q| {
                    size(h[(p, q)] - h[(m + p, m + q)]) <= tolerance
                        && size(h[(p, m + q)]) <= tolerance
                        && size(h[(m + p, q)]) <= tolerance
                })
            })
        };
        if spin_conserving {
            // The generators -i/2 Sigma_k of the global spin rotations, in the rotation coordinates.
            let (c, _, n) = &hessian.channels[0];
            let m = c.nrows() / 2;
            let one = Complex::new(R::ONE, R::ZERO);
            let i = Complex::new(R::ZERO, R::ONE);
            let sigma = |k: usize| {
                Matrix::<R>::from_fn(2 * m, 2 * m, |p, q| {
                    let (sp, sq, same) = (p / m, q / m, p % m == q % m);
                    if !same {
                        return Complex::default();
                    }
                    match (k, sp, sq) {
                        (0, 0, 1) | (0, 1, 0) => one,
                        (1, 0, 1) => -i,
                        (1, 1, 0) => i,
                        (2, 0, 0) => one,
                        (2, 1, 1) => -one,
                        _ => Complex::default(),
                    }
                })
            };
            let candidates: Vec<DVector<R>> = (0..3)
                .map(|k| {
                    let block = c.columns(*n, 2 * m - n).adjoint()
                        * sigma(k)
                        * c.columns(0, *n)
                        * Complex::new(R::ZERO, R::constant(-0.5));
                    hessian.pack(&[block])
                })
                .collect();
            let mut columns: Vec<DVector<R>> = Vec::new();
            for mut t in candidates {
                for _ in 0..2 {
                    for z in &columns {
                        let overlap = z.dot(&t);
                        t -= z * overlap;
                    }
                }
                let norm = t.norm();
                if norm > R::constant(1e-8).larger(R::EPS * R::constant(100.)) {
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
    fn pack(&self, blocks: &[Matrix<R>]) -> DVector<R> {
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
    fn unpack(&self, x: &[R]) -> Vec<Matrix<R>> {
        let mut offset = 0;
        self.channels
            .iter()
            .map(|(c, _, n)| {
                let (n, v) = (*n, c.ncols() - n);
                let block = Matrix::<R>::from_fn(v, n, |a, i| {
                    let re = x[offset + a * n + i];
                    let im = if self.complex {
                        x[offset + v * n + a * n + i]
                    } else {
                        R::ZERO
                    };
                    Complex::new(re, im)
                });
                offset += if self.complex { 2 * v * n } else { v * n };
                block
            })
            .collect()
    }
    /// The Hessian restricted to the totally symmetric rotations of `projector`, when there is one.
    /// The gradient is projected with the operator: its part off the subspace is the two-body
    /// integrals' symmetry noise, which the constrained problem has no coordinate for.
    pub(super) fn constrained(mut self, projector: Option<&Arc<DensityProjector<R>>>) -> Self {
        self.symmetry = projector.cloned();
        if self.symmetry.is_some() {
            let column =
                DMatrix::from_column_slice(self.gradient.len(), 1, self.gradient.as_slice());
            let projected = self.project(column);
            self.gradient = projected.column(0).into_owned();
        }
        self
    }
    fn project(&self, block: DMatrix<R>) -> DMatrix<R> {
        let mut block = if self.zero_modes.ncols() == 0 {
            block
        } else {
            let overlap = self.zero_modes.transpose() * &block;
            block - &self.zero_modes * overlap
        };
        if let Some(group) = &self.symmetry {
            for column in 0..block.ncols() {
                let x = self.unpack(block.column(column).as_slice());
                let symmetric: Vec<Matrix<R>> = x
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
    pub fn rotated(&self, mode: &DVector<R>, angle: R) -> Result<Vec<Matrix<R>>> {
        if mode.len() != self.size() || !angle.is_finite_value() {
            return Err(invalid(
                "a rotation needs a mode of the Hessian's size and a finite angle",
            ));
        }
        self.unpack(mode.as_slice())
            .into_iter()
            .zip(&self.channels)
            .map(|(x, (c, _, n))| {
                let (m, n) = (c.ncols(), *n);
                let mut k = Matrix::<R>::zeros(m, m);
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
    pub fn rotated_densities(&self, mode: &DVector<R>, angle: R) -> Result<Vec<Matrix<R>>> {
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
pub(super) fn exponential<R: MolecularReal>(
    k: &Matrix<R>,
    angle: R,
    complex: bool,
) -> Result<Matrix<R>> {
    let m = k.nrows();
    if complex {
        let (w, v) = eigen(hermitian(k * Complex::new(R::ZERO, R::ONE)))?;
        let phases = DVector::from_iterator(
            m,
            w.iter().map(|&w| {
                let phase = -angle * w;
                Complex::new(phase.cos(), phase.sin())
            }),
        );
        return Ok(&v * Matrix::from_diagonal(&phases) * v.adjoint());
    }
    let k = k.map(|v| v.re);
    let (squares, w) = mandacaru_math::linalg::real_eigen(-(&k * &k))?;
    let frequencies: Vec<R> = squares.iter().map(|s| s.larger(R::ZERO).root()).collect();
    let cos = DVector::from_iterator(m, frequencies.iter().map(|&w| (angle * w).cos()));
    let sinc = DVector::from_iterator(
        m,
        frequencies.iter().map(|&w| {
            if w < R::constant(1e-12) {
                angle
            } else {
                (angle * w).sin() / w
            }
        }),
    );
    let u = &w * DMatrix::from_diagonal(&cos) * w.transpose()
        + &k * &w * DMatrix::from_diagonal(&sinc) * w.transpose();
    Ok(u.map(|v| Complex::new(v, R::ZERO)))
}

impl<R: MolecularReal> mandacaru_math::davidson::Symmetric<R> for OrbitalHessian<'_, R> {
    fn dimension(&self) -> usize {
        self.size()
    }
    fn diagonal(&self) -> Vec<R> {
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
    fn apply(&self, block: &DMatrix<R>) -> Result<DMatrix<R>> {
        let block = self.project(block.clone());
        let mut out = DMatrix::<R>::zeros(block.nrows(), block.ncols());
        let size = self.channels[0].0.nrows();
        let zero = Matrix::<R>::zeros(size, size);
        for column in 0..block.ncols() {
            let x = self.unpack(block.column(column).as_slice());
            let d1: Vec<Matrix<R>> = x
                .iter()
                .zip(&self.channels)
                .map(|(x, (c, _, n))| {
                    let half = c.columns(*n, c.ncols() - n) * x * c.columns(0, *n).adjoint();
                    &half + half.adjoint()
                })
                .collect();
            let response = fock(self.eri.as_ref(), &zero, &d1, self.method)?;
            let y: Vec<Matrix<R>> = x
                .iter()
                .zip(&self.channels)
                .zip(&response)
                .map(|((x, (c, eps, n)), g)| {
                    let n = *n;
                    let coupled = c.columns(n, c.ncols() - n).adjoint() * g * c.columns(0, n);
                    Matrix::<R>::from_fn(x.nrows(), n, |a, i| {
                        x[(a, i)] * Complex::new(eps[n + a] - eps[i], R::ZERO) + coupled[(a, i)]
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
pub(super) fn lowest_mode<'a, R: MolecularReal>(
    eri: Arc<dyn TwoBody<R> + 'a>,
    h: &Matrix<R>,
    method: SpinRep,
    densities: &[Matrix<R>],
    particles: [usize; 2],
    projector: Option<&Arc<DensityProjector<R>>>,
) -> Result<
    Option<(
        OrbitalHessian<'a, R>,
        mandacaru_math::davidson::LowestRoot<R>,
    )>,
> {
    let Some(hessian) = OrbitalHessian::new(eri, h, method, densities, particles)? else {
        return Ok(None);
    };
    let hessian = hessian.constrained(projector);
    let root =
        mandacaru_math::davidson::lowest_root(&hessian, DENSE_HESSIAN_LIMIT, hessian_tolerance())?;
    Ok(root.map(|root| (hessian, root)))
}

/// A converged Hartree-Fock determinant whose orbital Hessian has a root below minus this
/// (Hartree) is a saddle. Degenerate shells held in one determinant keep rotational modes the
/// grid pins at 1e-5 to 3e-4 Ha of either sign; one below minus this is followed.
pub const STABILITY_TOLERANCE: f64 = 1e-5;
/// [`HESSIAN_TOLERANCE`], met at what the scalar resolves of an orbital gradient when that is
/// larger (never, in float64).
pub(super) fn hessian_tolerance<R: MolecularReal>() -> R {
    R::constant(HESSIAN_TOLERANCE).larger(R::SCF_RESIDUAL_FLOOR)
}
/// [`STABILITY_TOLERANCE`], met at what the scalar resolves of an orbital gradient when that is
/// larger (never, in float64).
pub(super) fn stability_tolerance<R: MolecularReal>() -> R {
    R::constant(STABILITY_TOLERANCE).larger(R::SCF_RESIDUAL_FLOOR)
}
/// The energy a descent must lower a state by to count as lower: 1e-10 Hartree, or the energy the
/// scalar cannot resolve at `energy` when that is larger (never, in float64).
fn lowering<R: MolecularReal>(energy: R) -> R {
    R::constant(1e-10).larger(R::SCF_ENERGY_ULPS * R::EPS * energy.mag())
}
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

/// The descent from `start` for a small gap above a partly filled degenerate level (a charged
/// supercell), where DIIS stalls above the minimum or walks off it: the level shift on and no
/// extrapolation for every iteration, which reaches the minimum's energy but crawls along a flat
/// rotation, then second-order steps to close it, with the shift kept in the SCF that ends them.
pub(super) fn shifted_descent<R: MolecularReal>(
    source: &FockSource<'_, R>,
    method: SpinRep,
    h: &Matrix<R>,
    particles: [usize; 2],
    options: &ScfOptions,
    projector: Option<&Arc<DensityProjector<R>>>,
    start: Vec<Matrix<R>>,
) -> Result<Candidate<R>> {
    let settle = options.max_iterations;
    let shifted = iterate(
        source, method, h, particles, start, options, projector, settle,
    )?;
    if shifted.converged {
        return Ok(shifted);
    }
    let second = second_order_descent(
        source,
        method,
        h,
        particles,
        options,
        projector,
        shifted.coefficients.clone(),
        settle,
    )?;
    Ok(if second.beats(&shifted, options.tolerance) {
        second
    } else {
        shifted
    })
}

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
pub(super) fn follow_instabilities<R: MolecularReal>(
    source: &FockSource<'_, R>,
    method: SpinRep,
    h: &Matrix<R>,
    particles: [usize; 2],
    options: &ScfOptions,
    projector: Option<&Arc<DensityProjector<R>>>,
    mut best: Candidate<R>,
) -> Result<Candidate<R>> {
    for follow in 0..=STABILITY_FOLLOWS {
        if !best.converged {
            break;
        }
        let eri = &source.two_body;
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
        if root.value >= -stability_tolerance::<R>() {
            break;
        }
        if follow == STABILITY_FOLLOWS {
            best.converged = false;
            break;
        }
        let start = descent(eri.as_ref(), h, method, &hessian, &root.vector)?;
        let below = |c: &Candidate<R>| c.energy < best.energy - lowering(best.energy);
        let mut candidate = iterate(
            source,
            method,
            h,
            particles,
            start.clone(),
            options,
            projector,
            SETTLE_ITERATIONS,
        )?;
        if !(candidate.converged && below(&candidate)) {
            let second = second_order_descent(
                source,
                method,
                h,
                particles,
                options,
                projector,
                start.clone(),
                0,
            )?;
            if (second.converged && below(&second))
                || second.energy < candidate.energy - lowering(candidate.energy)
            {
                candidate = second;
            }
        }
        // Both restarts above end in an unshifted SCF, which can walk off a minimum under a
        // small gap (a charged supercell): the same descent with the shift kept on.
        if !(candidate.converged && below(&candidate)) {
            let shifted = shifted_descent(source, method, h, particles, options, projector, start)?;
            if shifted.converged && below(&shifted) {
                candidate = shifted;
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
/// falls strictly); then the SCF from the last point, its first `settle` iterations level shifted
/// (`iterate`).
#[allow(clippy::too_many_arguments)]
pub(super) fn second_order_descent<R: MolecularReal>(
    source: &FockSource<'_, R>,
    method: SpinRep,
    h: &Matrix<R>,
    particles: [usize; 2],
    options: &ScfOptions,
    projector: Option<&Arc<DensityProjector<R>>>,
    start: Vec<Matrix<R>>,
    settle: usize,
) -> Result<Candidate<R>> {
    let eri = source.two_body.clone();
    let filled: Vec<usize> = match method {
        SpinRep::Restricted => vec![particles[0]],
        SpinRep::Unrestricted => particles.to_vec(),
        SpinRep::Spinor => vec![particles.iter().sum()],
    };
    let densities = |c: &[Matrix<R>]| -> Vec<Matrix<R>> {
        let d: Vec<Matrix<R>> = c.iter().zip(&filled).map(|(c, &n)| density(c, n)).collect();
        match projector {
            Some(projector) => d.iter().map(|d| projector.project(d)).collect(),
            None => d,
        }
    };
    let mut c = start;
    let mut d = densities(&c);
    let mut f_now = fock(eri.as_ref(), h, &d, method)?;
    let mut value = energy(&d, &f_now, h, method);
    let mut stat_now = stationarity_in(projector, &f_now, &d);
    let mut radius = R::constant(NEWTON_RADIUS);
    let mut missed = false;
    for _ in 0..NEWTON_STEPS {
        let Some(hessian) = OrbitalHessian::new(eri.clone(), h, method, &d, particles)? else {
            break;
        };
        let hessian = hessian.constrained(projector);
        // Thresholds the scalar cannot resolve are met at what it resolves of a gradient.
        let resolved = R::SCF_RESIDUAL_FLOOR;
        let target = R::constant(options.tolerance * 1e-2)
            .larger(R::constant(1e-13))
            .larger(resolved);
        if hessian.gradient.amax() < target && stat_now < target {
            break;
        }
        let Some(root) = mandacaru_math::davidson::lowest_root(
            &hessian,
            DENSE_HESSIAN_LIMIT,
            hessian_tolerance(),
        )?
        else {
            break;
        };
        if !root.converged {
            break;
        }
        let cg_tol = R::constant(1e-8).larger(R::constant(100.) * R::EPS);
        let cg_iters = hessian.size().max(200);
        let stability = stability_tolerance::<R>();
        let margin = R::constant(NEWTON_MARGIN);
        let shift = if root.value > R::constant(1e-6).larger(resolved) {
            R::ZERO
        } else if root.value >= -stability {
            (R::constant(2.) * (-root.value).larger(R::ZERO))
                .larger(R::constant(1e-7).larger(resolved))
        } else {
            (margin - root.value).larger(R::ZERO)
        };
        let mut solve = mandacaru_math::davidson::solve_shifted(
            &hessian,
            shift,
            &-&hessian.gradient,
            cg_tol,
            cg_iters,
        )?;
        if !solve.positive && shift < margin - root.value {
            let safe_shift = (margin - root.value).larger(margin);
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
        if root.value < -stability {
            // Negative curvature: the trust region's step reaches its boundary along the mode,
            // downhill to first order.
            let sign = if root.vector.dot(&hessian.gradient) > R::ZERO {
                -R::ONE
            } else {
                R::ONE
            };
            let along = (radius * radius - x.norm_squared()).larger(R::ZERO).root();
            x += &root.vector * (sign * along);
        }
        let mut accepted = false;
        let step_floor = R::constant((options.tolerance * 1e-3).min(1e-12)).larger(R::EPS);
        while x.norm() > step_floor {
            let trial = hessian.rotated(&x, R::ONE)?;
            let td = densities(&trial);
            let tf = fock(eri.as_ref(), h, &td, method)?;
            let trial_value = energy(&td, &tf, h, method);
            let trial_stat = stationarity_in(projector, &tf, &td);
            let floor_tol = (R::constant(1e-12) * (R::ONE + value.mag()))
                .larger(R::SCF_ENERGY_ULPS * R::EPS * value.mag());
            if trial_value < value
                || (root.value >= -stability
                    && trial_value <= value + floor_tol
                    && trial_stat < R::constant(0.9) * stat_now)
            {
                (c, d, f_now, value, stat_now) = (trial, td, tf, trial_value, trial_stat);
                radius = (R::constant(2.) * radius).smaller(R::constant(NEWTON_RADIUS));
                accepted = true;
                break;
            }
            x *= R::constant(0.5);
            radius *= R::constant(0.5);
        }
        if !accepted {
            break;
        }
    }
    let _ = f_now;
    let mut out = iterate(source, method, h, particles, c, options, projector, settle)?;
    out.converged &= !missed;
    Ok(out)
}

/// The orbitals of `hessian` rotated along the unit `mode` to the angle of [`STABILITY_ANGLES`]
/// with the lowest energy.
pub(super) fn descent<R: MolecularReal>(
    eri: &dyn TwoBody<R>,
    h: &Matrix<R>,
    method: SpinRep,
    hessian: &OrbitalHessian<'_, R>,
    mode: &DVector<R>,
) -> Result<Vec<Matrix<R>>> {
    let mut lowest = (R::constant(f64::INFINITY), STABILITY_ANGLES[0]);
    for angle in STABILITY_ANGLES {
        let d = hessian.rotated_densities(mode, R::constant(angle))?;
        let value = energy(&d, &fock(eri, h, &d, method)?, h, method);
        if value < lowest.0 {
            lowest = (value, angle);
        }
    }
    hessian.rotated(mode, R::constant(lowest.1))
}
