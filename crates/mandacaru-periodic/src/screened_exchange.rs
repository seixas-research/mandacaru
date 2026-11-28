//! Periodic screened exact exchange operator for hybrid functionals (HSE06).
//! Evaluates the non-singular reciprocal Fock exchange matrix K(k)
//! contracted with the self-consistent density matrices over the k-mesh.
//! Fully supports restricted, unrestricted collinear, and 2-component spinor calculations.
//!
//! The pair densities are the smooth pair on the FFT grid and, when an
//! [`Augmentation`] is given, the PAW compensation charges added in reciprocal space before the
//! kernel weight (so the Gygi-Baldereschi head acts on the unit-charge pair). The `*_with`
//! entries take the range separation explicitly and the augmentation, with the one-center model
//! attached; the SCF, the bands and the Wannier frames reach them through `Crystal::hybrid_exchange`
//! and `Crystal::hybrid_exchange_at_k` (`hybrid_setup.rs`), which hold the crystal's spheres.

use super::{
    input::has_partner,
    invalid,
    screened_augmentation::{add_compensation, Augmentation, OneCenter, OneCenterTerms},
    star::{self, Image, Reduction},
    Crystal, KPoint,
};
use mandacaru_math::{
    fft::Fft3, product, reciprocal, storage::MatrixSource, Buffer, Level, Result, C64,
};
use nalgebra::DMatrix;
use std::f64::consts::PI;

type Matrix = DMatrix<C64>;

/// Divergence treatment scheme for periodic exact exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ExxDivTreatment {
    /// Standard non-singular point evaluation at Q = 0: lim_{Q->0} v^omega(Q) = pi / omega^2.
    #[default]
    None,
    /// Gygi-Baldereschi spherical Brillouin-zone integration:
    /// analytical spherical average of v^omega(Q) over the equivalent k-point Voronoi sphere.
    GygiBaldereschi,
}

impl ExxDivTreatment {
    pub fn parse(s: &str) -> Result<Self> {
        // The two canonical spellings only: a shorthand would be an alias.
        match s {
            "none" => Ok(Self::None),
            "gygi-baldereschi" => Ok(Self::GygiBaldereschi),
            other => Err(mandacaru_math::Error::Invalid(format!(
                "unknown exxdiv_treatment: '{other}', expected 'none' or 'gygi-baldereschi'"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GygiBaldereschi => "gygi-baldereschi",
        }
    }
}

/// Reciprocal screened Coulomb kernel v^omega(Q) = 4 pi / Q^2 * (1 - exp(-Q^2 / (4 omega^2))).
/// Strictly finite as Q -> 0: lim_{Q -> 0} v^omega(Q) = pi / omega^2.
#[inline]
pub fn screened_kernel(q2: f64, omega: f64) -> f64 {
    if q2 > 1e-12 {
        4.0 * PI * (1.0 - (-q2 / (4.0 * omega * omega)).exp()) / q2
    } else {
        PI / (omega * omega)
    }
}

/// Gygi-Baldereschi divergence treatment for the screened Coulomb interaction.
/// Evaluates the analytic spherical average of v^omega(Q) over the k-point Voronoi sphere
/// of radius q_c = (6 pi^2 w_q / Omega_cell)^{1/3}:
///
///   v_bar^omega = 12 pi / q_c^2 * [ 1 - omega sqrt(pi) / q_c * erf(q_c / (2 omega)) ]
#[inline]
pub fn gygi_baldereschi_screened_kernel(qc: f64, omega: f64) -> f64 {
    if qc <= 1e-12 {
        return if omega > 1e-12 {
            PI / (omega * omega)
        } else {
            0.0
        };
    }
    if omega <= 1e-12 {
        // Bare Coulomb limit: integral of 4 pi / Q^2 over sphere of radius qc
        return 12.0 * PI / (qc * qc);
    }
    let u = qc / (2.0 * omega);
    if u < 1e-3 {
        // High-order Taylor series for small u = q_c / (2 omega) to avoid cancellation:
        // 1 - sqrt(pi)/(2u) erf(u) = u^2/3 - u^4/10 + u^6/42 - u^8/216 + u^10/1320
        // Multiplying by 12 pi / q_c^2 = 3 pi / (omega^2 u^2):
        // v_bar = pi / omega^2 * (1 - 3/10 u^2 + 9/70 u^4 - 1/24 u^6 + 9/440 u^8)
        let u2 = u * u;
        let u4 = u2 * u2;
        let u6 = u4 * u2;
        let u8 = u4 * u4;
        let w2 = omega * omega;
        (PI / w2) * (1.0 - 0.3 * u2 + (9.0 / 70.0) * u4 - (1.0 / 24.0) * u6 + (9.0 / 440.0) * u8)
    } else {
        let erf_val = libm::erf(u);
        let pref = 12.0 * PI / (qc * qc);
        pref * (1.0 - (omega * PI.sqrt() / qc) * erf_val)
    }
}

/// Range separation and exact-exchange fraction of a hybrid. The public entries without an
/// explicit one read them from the functional registry ([`Screening::of`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Screening {
    pub omega: f64,
    pub fraction: f64,
}

impl Screening {
    pub fn of(c: &Crystal) -> Result<Self> {
        let (omega, fraction) = c.require_screened_exchange()?;
        Ok(Self { omega, fraction })
    }
}

/// The exchange matrices of every (spin channel, k-point) of the mesh and the exact exchange
/// energy `E_x = -1/2 fraction sum_k w_k tr(D_k K_k)`.
pub struct Exchange {
    pub operators: Vec<Matrix>,
    pub energy: f64,
}

/// The pieces of the exchange energy of an augmented pair density `rho = rho_grid + rho_comp`:
/// the quadratic form of `|rho|^2` splits into the grid pair alone, the cross term and the
/// compensation charges alone. `augmentation()` is what the compensation adds to the grid.
#[derive(Clone, Copy, Debug)]
pub struct EnergyParts {
    pub pseudo: f64,
    pub cross: f64,
    pub compensation: f64,
}

impl EnergyParts {
    pub fn total(&self) -> f64 {
        self.pseudo + self.cross + self.compensation
    }
    pub fn augmentation(&self) -> f64 {
        self.cross + self.compensation
    }
}

/// Which part of the augmented pair density a build keeps.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    Pseudo,
    Compensation,
    Both,
}

pub(super) type Stage<'a> = Option<(&'a Augmentation<'a>, Part)>;

/// Occupied Bloch states at a given q-point for one spin channel or spinor.
pub(super) struct OccupiedStates {
    pub(super) weight: f64,
    /// The wave vector of the source point (a time-reversal partner's is `-k` of the listed one).
    pub(super) k: [f64; 3],
    /// The listed point the states come from, and whether they are its time-reversal partner's
    /// (at `-k`, built from the listed point's states).
    pub(super) point: usize,
    pub(super) partner: bool,
    /// On a mesh reduced by space-group operations: the operation (and time reversal) that took the
    /// listed point's states here ([`star`]). Its `coefficients` stay those of the listed point.
    pub(super) rotation: Option<Image>,
    // For each occupied state: [up] for collinear, [up, down] for spinor
    pub(super) wavefunctions: Vec<Vec<Buffer<C64>>>,
    // For each occupied state: its coefficients over the basis, the square root of the
    // occupation folded in (`components * m`).
    pub(super) coefficients: Vec<Vec<C64>>,
    // For each occupied state: `<p_j | psi>` per component, filled only for an augmented build.
    pub(super) projected: Vec<Vec<C64>>,
}

/// Extracts occupied Bloch wavefunctions on the real-space grid for a k-point q.
fn extract_occupied(
    c: &Crystal,
    q_idx: usize,
    d_mat: &Matrix,
    spin_scale: f64,
) -> Result<OccupiedStates> {
    let m = c.m;
    let n = c.grid.index.points();
    let point = &c.points[q_idx];
    let spinor = c.spinor;

    // Scale density matrix by spin_scale (0.5 for closed shell, 1.0 for unrestricted or spinor)
    let d_spin = d_mat * C64::new(spin_scale, 0.);
    let (eigenvals, eigenvecs) = mandacaru_math::linalg::eigen(d_spin)?;

    // Read basis samples at point q
    let q_samples = point.psi.read(&c.context)?;

    // Precompute phase array: exp(-i q . r)
    let mut phase = c.context.allocate::<C64>(n)?;
    for (k, val) in phase.as_mut_slice().iter_mut().enumerate() {
        let r = c.grid.point(k);
        let phase_arg = -(0..3).map(|a| point.k[a] * r[a]).sum::<f64>();
        *val = C64::from_polar(1.0, phase_arg);
    }

    let mut wavefunctions = Vec::new();
    let mut coefficients = Vec::new();
    let n_spin_components = if spinor { 2 } else { 1 };

    for (j, &val) in eigenvals.iter().enumerate() {
        if val <= 1e-10 {
            continue;
        }
        let occ_sqrt = val.sqrt();
        let mut components = Vec::with_capacity(n_spin_components);
        let mut folded = Vec::with_capacity(n_spin_components * m);

        for comp in 0..n_spin_components {
            let mut psi = c.context.allocate::<C64>(n)?;
            for mu in 0..m {
                let coeff = eigenvecs[(comp * m + mu, j)] * C64::new(occ_sqrt, 0.);
                folded.push(coeff);
                if coeff.norm_sqr() < 1e-24 {
                    continue;
                }
                let row = &q_samples[mu * n..(mu + 1) * n];
                for k in 0..n {
                    psi.as_mut_slice()[k] += coeff * row[k] * phase.as_slice()[k];
                }
            }
            components.push(psi);
        }
        wavefunctions.push(components);
        coefficients.push(folded);
    }

    Ok(OccupiedStates {
        weight: point.weight,
        k: point.k,
        point: q_idx,
        partner: false,
        rotation: None,
        wavefunctions,
        coefficients,
        projected: Vec::new(),
    })
}

/// The occupied states of every k-point of one spin channel, with their projections when the
/// build is augmented.
pub(super) fn occupied_states<M: MatrixSource>(
    c: &Crystal,
    matrices: &[M],
    spin: usize,
    spin_scale: f64,
    stage: Stage,
) -> Result<Vec<OccupiedStates>> {
    let nk = c.points.len();
    let mut all = Vec::with_capacity(nk);
    // A mesh reduced by space-group operations lists one point per star: the states of its other
    // points are rotated from the listed one (`star`).
    let reduction = star::reduced(c).then(|| Reduction::new(c)).transpose()?;
    for q in 0..nk {
        let d = matrices[spin * nk + q].matrix(&c.context)?;
        let mut occ = extract_occupied(c, q, &d, spin_scale)?;
        if let Some((augmentation, _)) = stage {
            occ.projected = occ
                .coefficients
                .iter()
                .map(|coefficients| augmentation.project(c, &c.points[q], coefficients))
                .collect();
        }
        if let Some(reduction) = &reduction {
            for image in &reduction.stars[q] {
                all.push(image_states(c, reduction, &occ, image, stage)?);
            }
            continue;
        }
        // A time-reversal-halved mesh lists `q` without `-q`: its states stand for both, at half
        // the listed weight each.
        if has_partner(&c.points, q) {
            all.push(occ);
        } else {
            occ.weight *= 0.5;
            let partner = reversed_states(c, &occ, stage)?;
            all.push(occ);
            all.push(partner);
        }
    }
    Ok(all)
}

/// The states of the image `image` of the listed point whose states are `occ`: the periodic parts
/// rotated on the grid (and conjugated when time reversed), the projections through the rotation of
/// the projectors ([`Reduction`]), the weight of one whole-mesh point. The coefficients stay the
/// listed point's: the derivative passes differentiate through the rotation.
fn image_states(
    c: &Crystal,
    reduction: &Reduction,
    occ: &OccupiedStates,
    image: &Image,
    stage: Stage,
) -> Result<OccupiedStates> {
    let mut wavefunctions = Vec::with_capacity(occ.wavefunctions.len());
    for components in &occ.wavefunctions {
        let input: Vec<&[C64]> = components.iter().map(|psi| psi.as_slice()).collect();
        wavefunctions.push(reduction.grid_states(c, occ.k, image, &input)?);
    }
    let projected = match stage {
        Some((augmentation, _)) => occ
            .projected
            .iter()
            .map(|a| reduction.project(c, augmentation, occ.k, image, a))
            .collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
    };
    Ok(OccupiedStates {
        weight: reduction.weight(c, occ.point),
        k: image.k,
        point: occ.point,
        partner: false,
        rotation: Some(*image),
        wavefunctions,
        coefficients: occ.coefficients.clone(),
        projected,
    })
}

/// The states at `-q` of the states at `q`, by time reversal: the complex conjugates on the grid
/// (collinear) or the Kramers partners `i sigma_y psi^*` (a time-reversal-symmetric spinor,
/// `(up, down) -> (down^*, -up^*)`), their projections through [`Augmentation::reversed`] (the
/// projectors are complex harmonics), the same weight. `coefficients` are those over the
/// conjugated Bloch sums of `q` (the derivative passes, which would read them, refuse a partner).
fn reversed_states(c: &Crystal, occ: &OccupiedStates, stage: Stage) -> Result<OccupiedStates> {
    if c.spinor && !c.time_reversal {
        return Err(mandacaru_math::Error::Unsupported(
            "a magnetic spinor crystal has no time-reversal partner states: its hybrid exchange \
             needs the whole k mesh"
                .into(),
        ));
    }
    // Component `i` of the partner is `sign` times the reversed component `source`.
    let order: &[(usize, f64)] = if c.spinor {
        &[(1, 1.), (0, -1.)]
    } else {
        &[(0, 1.)]
    };
    let mut wavefunctions = Vec::with_capacity(occ.wavefunctions.len());
    for components in &occ.wavefunctions {
        let mut parts = Vec::with_capacity(order.len());
        for &(source, sign) in order {
            let psi = components[source].as_slice();
            let mut out = c.context.allocate::<C64>(psi.len())?;
            for (o, v) in out.as_mut_slice().iter_mut().zip(psi) {
                *o = v.conj() * sign;
            }
            parts.push(out);
        }
        wavefunctions.push(parts);
    }
    // The same on a vector of `order.len()` components of `size` entries, `reverse` per component.
    let reorder = |v: &[C64], size: usize, reverse: &dyn Fn(&[C64]) -> Result<Vec<C64>>| {
        let mut out = Vec::with_capacity(v.len());
        for &(source, sign) in order {
            out.extend(
                reverse(&v[source * size..(source + 1) * size])?
                    .into_iter()
                    .map(|x| x * sign),
            );
        }
        Ok::<_, mandacaru_math::Error>(out)
    };
    let coefficients = occ
        .coefficients
        .iter()
        .map(|v| {
            reorder(v, c.m, &|chunk| {
                Ok(chunk.iter().map(|x| x.conj()).collect())
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let projected = match stage {
        Some((augmentation, _)) => occ
            .projected
            .iter()
            .map(|a| reorder(a, c.p, &|chunk| augmentation.reversed(c, chunk)))
            .collect::<Result<Vec<_>>>()?,
        None => Vec::new(),
    };
    Ok(OccupiedStates {
        weight: occ.weight,
        k: occ.k.map(|v| -v),
        point: occ.point,
        partner: true,
        rotation: None,
        wavefunctions,
        coefficients,
        projected,
    })
}

/// Whether the listed mesh is a time-reversal-halved one (some point lacks its `-k` partner).
pub(super) fn halved(c: &Crystal) -> bool {
    (0..c.points.len()).any(|q| !has_partner(&c.points, q))
}

/// The Coulomb weight of one (k, q) pair on the grid: `sqrt(w_q dv / N v^omega(Q))`.
pub(super) fn kernel_weights(
    c: &Crystal,
    k_diff: [f64; 3],
    w_q: f64,
    omega: f64,
    exxdiv: ExxDivTreatment,
) -> Result<Buffer<f64>> {
    let n = c.grid.index.points();
    let dv = c.grid.index.dv();
    let cell_volume = dv * n as f64;
    let symbols = reciprocal::bloch(&c.context, &c.grid, k_diff)?;
    let mut sqrt_kernel_weight = c.context.allocate::<f64>(n)?;
    for at in 0..n {
        let q2 = symbols.squares.as_slice()[at];
        let v = if q2 > 1e-12 {
            screened_kernel(q2, omega)
        } else {
            match exxdiv {
                ExxDivTreatment::GygiBaldereschi => {
                    let qc = (6.0 * PI * PI * w_q / cell_volume).cbrt();
                    gygi_baldereschi_screened_kernel(qc, omega)
                }
                ExxDivTreatment::None => screened_kernel(0.0, omega),
            }
        };
        let factor = (w_q * dv / n as f64) * v;
        sqrt_kernel_weight.as_mut_slice()[at] = factor.max(0.0).sqrt();
    }
    Ok(sqrt_kernel_weight)
}

/// The periodic parts `u_mu(r) = chi_mu(r) exp(-i k.r)` of Bloch sums `samples` (`m * n`,
/// function-major) at wave vector `k`, written to `out`.
pub(super) fn periodic_part(c: &Crystal, k: [f64; 3], samples: &[C64], out: &mut [C64]) {
    let n = c.grid.index.points();
    for r_idx in 0..n {
        let r = c.grid.point(r_idx);
        let phase_arg = -(0..3).map(|a| k[a] * r[a]).sum::<f64>();
        let phase = C64::from_polar(1.0, phase_arg);
        for mu in 0..out.len() / n {
            out[mu * n + r_idx] = samples[mu * n + r_idx] * phase;
        }
    }
}

/// What one occupied state contributes to the pair densities of every basis function of a target
/// point: the periodic parts `u` of the target basis, the state's wave function `psi` per
/// spin component and, for an augmented build, its `moments` (`n_basis x channels`) against the
/// pair `shapes` (`channels x n`).
pub(super) struct PairInputs<'a> {
    pub u_k: &'a [C64],
    pub psi: &'a [Buffer<C64>],
    pub moments: Option<&'a DMatrix<C64>>,
    pub shapes: Option<&'a [C64]>,
    pub kernel: &'a [f64],
    pub part: Part,
}

/// `W_i = sqrt(kernel) (FFT[conj(u_i) psi] + sum_a moments[i, a] shapes[a])` for every basis
/// function `i` of the target (`n_basis * n`, row-major), the one assembly of the exchange
/// matrix and of its derivatives (the gradient calls it with tangent inputs).
pub(super) fn weighted_pairs(
    c: &Crystal,
    fft: &mut Fft3,
    pair_buf: &mut Buffer<C64>,
    input: &PairInputs,
    out: &mut [C64],
) -> Result<()> {
    let (m, n) = (c.m, c.grid.index.points());
    for i in 0..out.len() / n {
        let (comp, mu) = (i / m, i % m);
        if input.part == Part::Compensation {
            pair_buf.as_mut_slice().fill(C64::default());
        } else {
            let u_mu = &input.u_k[mu * n..(mu + 1) * n];
            let psi_comp = input.psi[comp].as_slice();
            for r_idx in 0..n {
                pair_buf.as_mut_slice()[r_idx] = u_mu[r_idx].conj() * psi_comp[r_idx];
            }
            fft.transform(pair_buf.as_mut_slice(), false)?;
        }
        if let (Some(moments), Some(shapes)) = (input.moments, input.shapes) {
            if input.part != Part::Pseudo {
                let row: Vec<C64> = moments.row(i).iter().copied().collect();
                add_compensation(pair_buf.as_mut_slice(), &row, shapes);
            }
        }
        for at in 0..n {
            out[i * n + at] = pair_buf.as_slice()[at] * input.kernel[at];
        }
    }
    Ok(())
}

/// What one band lane of the exchange keeps from one state to the next: its transform and its
/// pair row, made on the lane's own thread the first time it is needed (so the transform takes
/// the lane's share of the workers).
#[derive(Default)]
pub(super) struct BandLane {
    fft: Option<Fft3>,
    pair: Option<Buffer<C64>>,
}

/// The band lanes one target task of the exchange runs its occupied states on.
pub(super) struct TargetLane {
    bands: Vec<BandLane>,
}

impl TargetLane {
    pub(super) fn new(c: &Crystal) -> Self {
        let lanes = c.context.lanes(Level::Bands, usize::MAX);
        Self {
            bands: (0..lanes).map(|_| BandLane::default()).collect(),
        }
    }
}

/// The bytes one band lane holds while it assembles the pairs of one state: the weighted pairs
/// of the target basis, the pair row, the transform (plans, lines and scratch of its share of the
/// workers) and the state's lower-triangle Gram matrix.
fn band_lane_bytes(c: &Crystal, workers: usize) -> Result<usize> {
    let n = c.grid.index.points();
    let n_basis = c.bands();
    let line = *c.grid.index.shape().iter().max().unwrap_or(&1);
    [
        product(&[n_basis, n, 16])?,
        product(&[n, 16])?,
        product(&[line, 4096])?,
        product(&[workers.max(1), line, 96])?,
        product(&[n_basis, n_basis, 16])?,
    ]
    .into_iter()
    .try_fold(0usize, |total, bytes| {
        total
            .checked_add(bytes)
            .ok_or(mandacaru_math::Error::Overflow)
    })
}

/// The lower triangle `G_ij = sum_Q W_i(Q) W_j(Q)^*` (`j <= i`, row by row) of one occupied
/// state `psi_j` at a source point against the target basis: the work one band lane does.
fn state_gram(
    c: &Crystal,
    lane: &mut BandLane,
    (target_point, u_k): (&KPoint, &[C64]),
    (occ_q, state): (&OccupiedStates, usize),
    (kernel, shapes): (&[f64], Option<&[C64]>),
    stage: Stage,
) -> Result<Vec<C64>> {
    let n = c.grid.index.points();
    let n_basis = c.bands();
    let part = stage.map_or(Part::Pseudo, |(_, part)| part);
    if lane.fft.is_none() {
        lane.fft = Some(Fft3::new(&c.context, c.grid.index.shape())?);
    }
    if lane.pair.is_none() {
        lane.pair = Some(c.context.allocate::<C64>(n)?);
    }
    let (Some(fft), Some(pair_buf)) = (lane.fft.as_mut(), lane.pair.as_mut()) else {
        unreachable!()
    };
    let mut transformed_pairs = c.context.allocate::<C64>(n_basis * n)?;
    let moments = stage
        .map(|(augmentation, _)| augmentation.moments(c, target_point, &occ_q.projected[state]));
    let input = PairInputs {
        u_k,
        psi: &occ_q.wavefunctions[state],
        moments: moments.as_ref(),
        shapes,
        kernel,
        part,
    };
    weighted_pairs(c, fft, pair_buf, &input, transformed_pairs.as_mut_slice())?;
    let mut gram = Vec::with_capacity(n_basis * (n_basis + 1) / 2);
    for i in 0..n_basis {
        let w_i = &transformed_pairs.as_slice()[i * n..(i + 1) * n];
        for j in 0..=i {
            let w_j = &transformed_pairs.as_slice()[j * n..(j + 1) * n];
            gram.push((0..n).map(|at| w_i[at] * w_j[at].conj()).sum::<C64>());
        }
    }
    Ok(gram)
}

/// `K(k)` of one target point against the occupied states of every point of the mesh (one spin
/// channel): `K_ij = sum_{q, n} sum_Q v(Q) rho_{i n}(Q) rho_{j n}(Q)^*`.
///
/// The occupied states of a source point run on the target lane's band lanes (`bands` of the
/// layout), a window of one state per lane at a time, each its own serial Gram matrix; the
/// matrices are added to `K` in the order of the points and states, the additions of the
/// serial sum. So `K` is the same, bit for bit, on every number of band lanes and threads.
fn target_matrix(
    c: &Crystal,
    occupied: &[OccupiedStates],
    target_point: &KPoint,
    omega: f64,
    exxdiv: ExxDivTreatment,
    lane: &mut TargetLane,
    stage: Stage,
) -> Result<Matrix> {
    let m = c.m;
    let n = c.grid.index.points();
    let spinor = c.spinor;
    let n_basis = if spinor { 2 * m } else { m };
    let part = stage.map_or(Part::Pseudo, |(_, part)| part);

    // Periodic basis functions u_{mu, k}(r) = psi_{mu, k}(r) * exp(-i k . r)
    let mut u_k = c.context.allocate::<C64>(m * n)?;
    if part != Part::Compensation {
        let k_samples = target_point.psi.read(&c.context)?;
        periodic_part(c, target_point.k, &k_samples, u_k.as_mut_slice());
    }

    let mut k_mat = Matrix::zeros(n_basis, n_basis);
    let lanes = lane.bands.len().max(1);

    // Loop over source q-points
    for occ_q in occupied {
        if occ_q.wavefunctions.is_empty() {
            continue;
        }
        let k_diff = [
            occ_q.k[0] - target_point.k[0],
            occ_q.k[1] - target_point.k[1],
            occ_q.k[2] - target_point.k[2],
        ];
        let sqrt_kernel_weight = kernel_weights(c, k_diff, occ_q.weight, omega, exxdiv)?;
        let shapes = match stage {
            Some((augmentation, _)) => Some(augmentation.pair_shapes(c, k_diff)?),
            None => None,
        };
        let states = occ_q.wavefunctions.len();
        for first in (0..states).step_by(lanes) {
            let window = lanes.min(states - first);
            let grams = c.context.map_tasks(
                Level::Bands,
                &mut lane.bands[..window],
                window,
                |band, offset| {
                    state_gram(
                        c,
                        band,
                        (target_point, u_k.as_slice()),
                        (occ_q, first + offset),
                        (
                            sqrt_kernel_weight.as_slice(),
                            shapes.as_ref().map(|s| s.as_slice()),
                        ),
                        stage,
                    )
                },
            )?;
            // Accumulate into K in state order: K_{i, j} += sum_{at} W_i[at] * W_j[at]^*
            for gram in grams {
                let mut dots = gram.into_iter();
                for i in 0..n_basis {
                    for j in 0..=i {
                        let dot = dots
                            .next()
                            .ok_or_else(|| invalid("short Gram matrix in screened exchange"))?;
                        k_mat[(i, j)] += dot;
                        if j != i {
                            k_mat[(j, i)] += dot.conj();
                        }
                    }
                }
            }
        }
    }

    // Symmetrize K to ensure strict hermiticity
    Ok((&k_mat + k_mat.adjoint()) * C64::new(0.5, 0.0))
}

/// The lanes of the exchange of one spin channel: `kpts` target lanes (at most the `nk` targets),
/// each with `bands` band lanes. Refused when they do not fit in the free budget, naming the
/// largest `bands`, then the largest `kpts`, that does.
fn exchange_lanes(c: &Crystal, nk: usize) -> Result<Vec<TargetLane>> {
    let ctx = &c.context;
    let k_lanes = ctx.lanes(Level::Kpts, nk);
    let b_lanes = ctx.lanes(Level::Bands, usize::MAX);
    let layout = ctx.layout();
    let band_bytes = band_lane_bytes(c, layout.threads)?;
    ctx.check_lanes(Level::Bands, b_lanes, band_bytes)?;
    let target_bytes = product(&[c.m, c.grid.index.points(), 16])?
        .checked_add(product(&[b_lanes, band_bytes])?)
        .ok_or(mandacaru_math::Error::Overflow)?;
    let k_lanes = ctx.fit_lanes(Level::Kpts, k_lanes, target_bytes)?;
    Ok((0..k_lanes).map(|_| TargetLane::new(c)).collect())
}

/// The mesh loop: `K_s(k)` for every spin channel and point, and the exchange energy. The target
/// points run on the `kpts` lanes of the layout (one task per point), each target's states on
/// its `bands` lanes; the matrices come back in point order and the energy is summed in that
/// order, so both are the same on every layout.
fn build<M: MatrixSource>(
    c: &Crystal,
    matrices: &[M],
    screening: Screening,
    exxdiv: ExxDivTreatment,
    stage: Stage,
) -> Result<Exchange> {
    let nk = c.points.len();
    let spinor = c.spinor;
    let n_spin_channels = if spinor { 1 } else { c.spins };
    let spin_scale = if !spinor && c.spins == 1 { 0.5 } else { 1.0 };
    let mut lanes = exchange_lanes(c, nk)?;

    let mut operators = Vec::with_capacity(n_spin_channels * nk);
    let mut total_exchange_energy = 0.0;

    for s in 0..n_spin_channels {
        // 1. Extract occupied wavefunctions for all q-points
        let all_occupied = occupied_states(c, matrices, s, spin_scale, stage)?;

        // 2. The target k-points, one task each
        let targets = c
            .context
            .map_tasks(Level::Kpts, &mut lanes, nk, |lane, k| {
                target_matrix(
                    c,
                    &all_occupied,
                    &c.points[k],
                    screening.omega,
                    exxdiv,
                    lane,
                    stage,
                )
            })?;

        for (k, k_herm) in targets.into_iter().enumerate() {
            let target_point = &c.points[k];
            // Exact exchange energy contribution
            let d_mat = matrices[s * nk + k].matrix(&c.context)?;
            let d_spin = &*d_mat * C64::new(spin_scale, 0.);
            let tr = (d_spin * &k_herm).trace().re;
            let mult = if !spinor && c.spins == 1 { 2.0 } else { 1.0 };
            total_exchange_energy -= 0.5 * screening.fraction * target_point.weight * tr * mult;

            operators.push(k_herm);
        }
    }

    Ok(Exchange {
        operators,
        energy: total_exchange_energy,
    })
}

/// The one-center model's terms for the density `matrices`: the projected density
/// `P_s = sum_k w_k C(k)^+ D_s(k) C(k)` (the four spin blocks for a spinor) handed to the model.
pub(super) fn one_center<M: MatrixSource>(
    c: &Crystal,
    matrices: &[M],
    model: &dyn OneCenter,
    reversal: Option<&[(usize, usize, f64)]>,
) -> Result<OneCenterTerms> {
    let (nk, p, m) = (c.points.len(), c.p, c.m);
    if star::reduced(c) {
        // The projected density of the whole mesh: every listed point's, moved to each point of its
        // star (`M P M^+`, `Pi conj(M P M^+) Pi^T` when time reversed), at the weight of a point.
        let reduction = Reduction::new(c)?;
        if c.spinor {
            let mut projected = Matrix::zeros(2 * p, 2 * p);
            for (k, point) in c.points.iter().enumerate() {
                let d = matrices[k].matrix(&c.context)?;
                let mut own = Matrix::zeros(2 * p, 2 * p);
                for s in 0..2 {
                    for t in 0..2 {
                        let block = point.projections.adjoint()
                            * d.view((s * m, t * m), (m, m))
                            * &point.projections;
                        own.view_mut((s * p, t * p), (p, p)).copy_from(&block);
                    }
                }
                for image in &reduction.stars[k] {
                    projected += reduction.density(c, reversal, point.k, image, &own)?
                        * C64::new(reduction.weight(c, k), 0.);
                }
            }
            return model.spinor(&c.context, &projected);
        }
        let mut projected = vec![Matrix::zeros(p, p); c.spins];
        for (s, total) in projected.iter_mut().enumerate() {
            for (k, point) in c.points.iter().enumerate() {
                let d = matrices[s * nk + k].matrix(&c.context)?;
                let own = point.projections.adjoint() * &*d * &point.projections;
                for image in &reduction.stars[k] {
                    *total += reduction.density(c, reversal, point.k, image, &own)?
                        * C64::new(reduction.weight(c, k), 0.);
                }
            }
        }
        return model.collinear(&c.context, &projected);
    }
    if c.spinor {
        let mut projected = Matrix::zeros(2 * p, 2 * p);
        for (k, point) in c.points.iter().enumerate() {
            let d = matrices[k].matrix(&c.context)?;
            for s in 0..2 {
                for t in 0..2 {
                    let block = point.projections.adjoint()
                        * d.view((s * m, t * m), (m, m))
                        * &point.projections
                        * C64::new(point.weight, 0.);
                    let mut view = projected.view_mut((s * p, t * p), (p, p));
                    view += block;
                }
            }
        }
        // The partner of a listed point of a time-reversal-halved mesh: `U P^* U^T` with
        // `U = i sigma_y (x) Pi`, blocks `(s, t) <- (sign) Pi P_{1-s, 1-t}^* Pi^T`.
        if halved(c) {
            let map = reversal.ok_or_else(|| {
                invalid("a time-reversal-halved mesh needs the time reversal of the projectors")
            })?;
            let mut mirrored = Matrix::zeros(2 * p, 2 * p);
            for s in 0..2 {
                for t in 0..2 {
                    let sign = if s == t { 1. } else { -1. };
                    for &(i, a, si) in map {
                        for &(j, b, sj) in map {
                            mirrored[(s * p + i, t * p + j)] =
                                projected[((1 - s) * p + a, (1 - t) * p + b)].conj()
                                    * (sign * si * sj);
                        }
                    }
                }
            }
            projected = (&projected + mirrored) * C64::new(0.5, 0.);
        }
        return model.spinor(&c.context, &projected);
    }
    let mut projected = vec![Matrix::zeros(p, p); c.spins];
    for (s, total) in projected.iter_mut().enumerate() {
        for (k, point) in c.points.iter().enumerate() {
            let d = matrices[s * nk + k].matrix(&c.context)?;
            *total +=
                point.projections.adjoint() * &*d * &point.projections * C64::new(point.weight, 0.);
        }
    }
    // On a time-reversal-halved mesh each listed point stands for itself and its partner at
    // `-k`, whose projected density is `Pi P^* Pi^T` (`Pi` the time reversal of the projectors):
    // the sum over the whole mesh is the average of the listed sum and its reversal.
    if halved(c) {
        let map = reversal.ok_or_else(|| {
            invalid("a time-reversal-halved mesh needs the time reversal of the projectors")
        })?;
        for total in &mut projected {
            let mut mirrored = Matrix::zeros(p, p);
            for &(i, a, si) in map {
                for &(j, b, sj) in map {
                    mirrored[(i, j)] = total[(a, b)].conj() * (si * sj);
                }
            }
            *total = (&*total + mirrored) * C64::new(0.5, 0.);
        }
    }
    model.collinear(&c.context, &projected)
}

/// `C(k) O C(k)^+`, with `O` of a spin channel (`p x p`) or of a spinor (`2p x 2p`, block by block).
pub(super) fn lift(c: &Crystal, point: &KPoint, operator: &Matrix) -> Matrix {
    if !c.spinor {
        return &point.projections * operator * point.projections.adjoint();
    }
    let (m, p) = (c.m, c.p);
    let mut out = Matrix::zeros(2 * m, 2 * m);
    for s in 0..2 {
        for t in 0..2 {
            let block = &point.projections
                * operator.view((s * p, t * p), (p, p))
                * point.projections.adjoint();
            out.view_mut((s * m, t * m), (m, m)).copy_from(&block);
        }
    }
    out
}

/// The screened exact exchange matrices `K_s(k)` of every point of the mesh and the exchange
/// energy, with the compensation charges of `augmentation` in the pair densities. `None` keeps
/// the smooth pair densities alone (the operator before the augmentation existed). An attached
/// [`OneCenter`] model adds `C(k) O C(k)^+` to each matrix and its energy to the total.
pub fn exchange_operators_with<M: MatrixSource>(
    c: &Crystal,
    matrices: &[M],
    screening: Screening,
    exxdiv: ExxDivTreatment,
    augmentation: Option<&Augmentation>,
) -> Result<Exchange> {
    let mut out = build(
        c,
        matrices,
        screening,
        exxdiv,
        augmentation.map(|a| (a, Part::Both)),
    )?;
    if let Some(model) = augmentation.and_then(|a| a.one_center()) {
        let nk = c.points.len();
        let terms = one_center(c, matrices, model, augmentation.and_then(|a| a.reversal()))?;
        if terms.operators.len() != if c.spinor { 1 } else { c.spins } {
            return Err(invalid(
                "the one-center model returned the wrong number of operators",
            ));
        }
        for (s, operator) in terms.operators.iter().enumerate() {
            for (k, point) in c.points.iter().enumerate() {
                out.operators[s * nk + k] += lift(c, point, operator);
            }
        }
        out.energy += terms.energy;
    }
    Ok(out)
}

/// The energy of the grid pair alone, the cross term and the compensation charges alone.
pub fn energy_parts<M: MatrixSource>(
    c: &Crystal,
    matrices: &[M],
    screening: Screening,
    exxdiv: ExxDivTreatment,
    augmentation: &Augmentation,
) -> Result<EnergyParts> {
    let energy =
        |part| build(c, matrices, screening, exxdiv, Some((augmentation, part))).map(|e| e.energy);
    let (pseudo, compensation, both) = (
        energy(Part::Pseudo)?,
        energy(Part::Compensation)?,
        energy(Part::Both)?,
    );
    Ok(EnergyParts {
        pseudo,
        cross: both - pseudo - compensation,
        compensation,
    })
}

/// Evaluates the screened exact exchange matrix K(k_path) at an arbitrary off-mesh k-point
/// using converged SCF density matrices, with the compensation charges of `augmentation`.
pub fn exchange_operator_at_k_with<M: MatrixSource>(
    c: &Crystal,
    matrices: &[M],
    target_point: &KPoint,
    spin: usize,
    screening: Screening,
    exxdiv: ExxDivTreatment,
    augmentation: Option<&Augmentation>,
) -> Result<Matrix> {
    let spin_scale = if !c.spinor && c.spins == 1 { 0.5 } else { 1.0 };
    let stage = augmentation.map(|a| (a, Part::Both));
    let all_occupied = occupied_states(c, matrices, spin, spin_scale, stage)?;
    let mut lane = TargetLane::new(c);
    c.context.check_lanes(
        Level::Bands,
        lane.bands.len(),
        band_lane_bytes(c, c.context.layout().threads)?,
    )?;
    let mut k_mat = target_matrix(
        c,
        &all_occupied,
        target_point,
        screening.omega,
        exxdiv,
        &mut lane,
        stage,
    )?;
    if let Some(model) = augmentation.and_then(|a| a.one_center()) {
        let terms = one_center(c, matrices, model, augmentation.and_then(|a| a.reversal()))?;
        let operator = terms
            .operators
            .get(spin)
            .ok_or_else(|| invalid("the spin channel has no one-center operator"))?;
        k_mat += lift(c, target_point, operator);
    }
    Ok(k_mat)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gygi_baldereschi_limits_and_consistency() {
        let omega = 0.11;
        // As qc -> 0, it must converge to pi / omega^2
        let at_origin = PI / (omega * omega);
        let val_small = gygi_baldereschi_screened_kernel(1e-6, omega);
        assert!((val_small - at_origin).abs() < 1e-8);

        // Bare Coulomb limit (omega -> 0): 12 pi / qc^2
        let qc = 0.35;
        let bare = gygi_baldereschi_screened_kernel(qc, 0.0);
        let expected_bare = 12.0 * PI / (qc * qc);
        assert!((bare - expected_bare).abs() < 1e-12);

        // Consistency at Taylor transition boundary u = 1e-3
        let u_trans = 1e-3;
        let qc_trans = 2.0 * omega * u_trans;
        let val_below = gygi_baldereschi_screened_kernel(qc_trans * 0.999, omega);
        let val_above = gygi_baldereschi_screened_kernel(qc_trans * 1.001, omega);
        assert!((val_below - val_above).abs() < 1e-6);

        // Parsing tests
        assert_eq!(
            ExxDivTreatment::parse("none").unwrap(),
            ExxDivTreatment::None
        );
        assert_eq!(
            ExxDivTreatment::parse("gygi-baldereschi").unwrap(),
            ExxDivTreatment::GygiBaldereschi
        );
        // No aliases: every other spelling raises.
        for spelling in [
            "gb",
            "gygi_baldereschi",
            "off",
            "on",
            "true",
            "false",
            "",
            " none",
            "None",
            "unknown_mode",
        ] {
            assert!(ExxDivTreatment::parse(spelling).is_err(), "{spelling:?}");
        }
    }
}
