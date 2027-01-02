//! A deterministic frame for exactly degenerate orbital clusters.
//!
//! The SCF fixes an orbital only up to the freedom its eigenproblem leaves: inside a cluster of
//! orbitals whose labels (orbital energies of a canonical frame, natural occupations of a
//! natural-orbital frame) agree within [`DEGENERACY_TOLERANCE`], any orthogonal rotation is as
//! good an answer as the one the eigensolver returned, and which one it returns changes with
//! the roundoff of the matrix. A truncated ansatz (a short operator sequence, an active space
//! that cuts the cluster) is not invariant under that rotation, so its energy would jump
//! between nearly identical geometries.
//!
//! [`fix_cluster_gauge`] removes the freedom: inside each cluster it diagonalizes fixed
//! lab-frame operators (quadrupole-type moments about the nuclear charge centroid, with
//! distinct axis weights), orders the orbitals by the eigenvalues and fixes each sign by a
//! fixed linear functional of the orbital function itself. Nothing in the result depends on
//! the incoming rotation of the cluster. The helper is pure over the orbitals, labels,
//! occupation domains and a moment provider; [`lab_moments`] is the provider that integrates
//! the operators on the molecular grid.
use super::irreps::OrbitalIrreps;
use super::real::MolecularReal;
use super::{invalid, MeanField, MolecularIntegrals};
use mandacaru_models::grid_xc::{chunked_sum, RunningSum};

/// Two orbitals whose labels (orbital energies, or natural occupations) differ by less than this
/// are one exactly degenerate cluster, inside which the SCF fixes no frame.
pub const DEGENERACY_TOLERANCE: f64 = 1e-8;
use mandacaru_math::{
    gemm::real_product, linalg::real_eigen, storage::Precision, storage::SampleBlocks,
};
use mandacaru_math::{product, Result};
use mandacaru_models::spin::SpinRep;
use nalgebra::{ComplexField, DMatrix, DVector, Matrix3};
use num_complex::Complex;
use rayon::prelude::*;

/// [`DEGENERACY_TOLERANCE`] in the scalar of the calculation, or the label difference its
/// eigensolver resolves ([`MolecularReal::FRAME_NOISE`]) when that is larger.
pub(crate) fn degeneracy_tolerance<R: MolecularReal>() -> R {
    R::constant(DEGENERACY_TOLERANCE).larger(R::FRAME_NOISE)
}

/// The operator matrices and orbital functionals of a block of orbitals, in the block's own
/// basis (the `k` columns handed to the provider).
pub struct Moments<R: MolecularReal = f64> {
    /// Real symmetric `k x k` operators in the order they are tried; the first resolves what it
    /// can, each next one only the eigenspaces still degenerate. Empty when the provider was
    /// asked for the functionals only.
    pub operators: Vec<DMatrix<R>>,
    /// Linear functionals `<f|psi_c>` of the orbital functions (a `k` vector each) with the
    /// norm of `f`; the first one that is not negligible fixes each orbital's sign.
    pub functionals: Vec<(DVector<R>, R)>,
    /// The relative separation of two operator eigenvalues below which they count as one.
    pub resolution: R,
}

/// An exactly degenerate orbital group (labels within [`DEGENERACY_TOLERANCE`]) that a model
/// splits between frozen, active and deleted orbitals ([`MeanField::split_groups`]). The indices
/// are columns of the frame the selection read.
#[derive(Clone, Debug, PartialEq)]
pub struct SplitGroup {
    /// What labels the group: `"orbital energy"` (Hartree), `"natural occupation"` or
    /// `"MP2 natural occupation"`.
    pub label: &'static str,
    /// The label of the group's first orbital.
    pub value: f64,
    pub frozen: Vec<usize>,
    pub active: Vec<usize>,
    pub deleted: Vec<usize>,
}
impl std::fmt::Display for SplitGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let unit = if self.label == "orbital energy" {
            " Ha"
        } else {
            ""
        };
        write!(f, "{} {:.8}{unit}:", self.label, self.value)?;
        for (role, orbitals) in [
            ("frozen", &self.frozen),
            ("active", &self.active),
            ("deleted", &self.deleted),
        ] {
            if !orbitals.is_empty() {
                write!(f, " {role} {orbitals:?}")?;
            }
        }
        Ok(())
    }
}

/// Which of two orbitals' functionals counts as nonzero, relative to the norm of the functional.
const SIGN_THRESHOLD: f64 = 1e-6;

/// The largest amount a point-group generator may move a degenerate cluster out of itself for the
/// cluster to count as invariant under it ([`MeanField::adapted_orbitals`]): the representation
/// matrices are exact to roundoff for a molecule symmetric to roundoff, and a molecule symmetric
/// only to a tolerance (the quadrature error of a grid it is not aligned with, about 1e-5) leaks
/// by about that much, so the bound sits well above it and well below a real asymmetry.
const CLUSTER_INVARIANCE: f64 = 1e-4;

/// The clusters of `labels`: inside each occupation domain (a range of orbital indices that
/// the model keeps apart), the orbitals whose labels all lie within [`DEGENERACY_TOLERANCE`]
/// of the lowest one, each cluster of two or more as its ascending indices. A cluster the
/// domains split is two clusters (mixing an occupied orbital with an empty one changes the
/// state, not the frame).
pub fn clusters<R: MolecularReal>(labels: &[R], domains: &[Vec<usize>]) -> Result<Vec<Vec<usize>>> {
    if labels.iter().any(|v| !v.is_finite_value()) {
        return Err(invalid("orbital labels must be finite"));
    }
    let tolerance = degeneracy_tolerance::<R>();
    let mut out = Vec::new();
    for domain in domains {
        if domain.iter().any(|&i| i >= labels.len()) {
            return Err(invalid("an occupation domain reaches past the orbitals"));
        }
        let mut order: Vec<usize> = domain.clone();
        order.sort_by(|&a, &b| labels[a].total_order(labels[b]).then(a.cmp(&b)));
        let mut current: Vec<usize> = Vec::new();
        for &i in &order {
            if current
                .first()
                .is_some_and(|&f| (labels[i] - labels[f]).mag() >= tolerance)
            {
                out.push(std::mem::take(&mut current));
            }
            current.push(i);
        }
        out.push(current);
    }
    out.retain(|c| c.len() >= 2);
    for cluster in &mut out {
        cluster.sort_unstable();
    }
    Ok(out)
}

/// Flip each column of `u` (orbitals as combinations of the block's columns) whose first
/// non-negligible functional is negative: the sign of an orbital is then a property of its
/// function, not of the frame it was handed in.
fn orient<R: MolecularReal>(functionals: &[(DVector<R>, R)], u: &mut DMatrix<R>) -> Result<()> {
    let threshold = R::constant(SIGN_THRESHOLD).larger(R::FRAME_NOISE);
    for c in 0..u.ncols() {
        let sign = functionals
            .iter()
            .map(|(f, scale)| (u.column(c).dot(f), *scale))
            .find(|(value, scale)| value.mag() > threshold * *scale)
            .map(|(value, _)| value);
        match sign {
            Some(value) if value < R::ZERO => u.column_mut(c).scale_mut(-R::ONE),
            Some(_) => {}
            None => {
                return Err(mandacaru_math::Error::Unsupported(
                    "an orbital has no lab-frame moment that fixes its sign".into(),
                ))
            }
        }
    }
    Ok(())
}

/// The orthogonal `k x k` matrix that takes the cluster's orbitals to the deterministic frame.
fn resolve<R: MolecularReal>(moments: &Moments<R>) -> Result<DMatrix<R>> {
    let k = moments.operators.first().map_or(0, |q| q.nrows());
    if k == 0
        || moments
            .operators
            .iter()
            .any(|q| q.shape() != (k, k) || q.iter().any(|v| !v.is_finite_value()))
        || moments.functionals.iter().any(|(f, s)| {
            f.len() != k
                || !s.is_finite_value()
                || *s <= R::ZERO
                || f.iter().any(|v| !v.is_finite_value())
        })
    {
        return Err(invalid(
            "cluster moments must be finite and match the cluster",
        ));
    }
    let mut u = DMatrix::<R>::identity(k, k);
    // Groups of column positions of `u` that no operator has separated yet, in frame order.
    let mut groups: Vec<Vec<usize>> = vec![(0..k).collect()];
    for q in &moments.operators {
        let scale = q.iter().fold(R::ONE, |a, v| a.larger(v.mag()));
        let gap = moments.resolution * scale;
        let mut next = Vec::with_capacity(groups.len());
        for group in groups {
            if group.len() == 1 {
                next.push(group);
                continue;
            }
            let sub = DMatrix::from_fn(k, group.len(), |r, c| u[(r, group[c])]);
            let projected = sub.transpose() * q * &sub;
            let (values, vectors) =
                real_eigen((&projected + projected.transpose()) * R::constant(0.5))?;
            let rotated = &sub * &vectors;
            for (j, &c) in group.iter().enumerate() {
                u.set_column(c, &rotated.column(j));
            }
            let mut start = 0;
            for j in 1..=group.len() {
                if j == group.len() || values[j] - values[j - 1] >= gap {
                    next.push(group[start..j].to_vec());
                    start = j;
                }
            }
        }
        groups = next;
    }
    if let Some(group) = groups.iter().find(|g| g.len() > 1) {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "{} orbitals of an exactly degenerate cluster stay degenerate under every lab-frame \
             operator tried (quadrupole, cubic), so no deterministic frame exists for them",
            group.len()
        )));
    }
    orient(&moments.functionals, &mut u)?;
    Ok(u)
}

/// Put every cluster of `orbitals` (columns over the orthonormal frame, labeled by `labels`,
/// kept apart by `domains`) into its deterministic frame and give every other orbital of the
/// domains its deterministic sign, in place; return the number of clusters changed. `moments`
/// is asked for operators only when a cluster exists (`operators` true), and once for the
/// functionals of the orbitals outside every cluster (`operators` false), whose columns are
/// otherwise untouched but for a sign.
pub fn fix_cluster_gauge<R: MolecularReal>(
    orbitals: &mut DMatrix<Complex<R>>,
    labels: &[R],
    domains: &[Vec<usize>],
    moments: &mut dyn FnMut(&DMatrix<R>, bool) -> Result<Moments<R>>,
) -> Result<usize> {
    let imaginary = R::constant(1e-10).larger(R::FRAME_NOISE);
    if labels.len() != orbitals.ncols() {
        return Err(invalid("a cluster frame needs one label per orbital"));
    }
    let found = clusters(labels, domains)?;
    for cluster in &found {
        let scale = cluster
            .iter()
            .flat_map(|&c| {
                orbitals
                    .column(c)
                    .iter()
                    .map(|v| v.re.hyp(v.im))
                    .collect::<Vec<_>>()
            })
            .fold(R::ONE, R::larger);
        if cluster.iter().any(|&c| {
            orbitals
                .column(c)
                .iter()
                .any(|v| v.im.mag() > imaginary * scale)
        }) {
            return Err(invalid(
                "the cluster frame of degenerate orbitals needs real orbitals",
            ));
        }
        let block = DMatrix::from_fn(orbitals.nrows(), cluster.len(), |r, c| {
            orbitals[(r, cluster[c])].re
        });
        let u = resolve(&moments(&block, true)?)?;
        let rotated = &block * u;
        for (c, &target) in cluster.iter().enumerate() {
            for r in 0..orbitals.nrows() {
                orbitals[(r, target)] = Complex::new(rotated[(r, c)], R::ZERO);
            }
        }
    }
    // Every other orbital of the domains: only its sign.
    let single: Vec<usize> = domains
        .iter()
        .flatten()
        .copied()
        .filter(|c| !found.iter().any(|f| f.contains(c)))
        .collect();
    if !single.is_empty() {
        let block = DMatrix::from_fn(orbitals.nrows(), single.len(), |r, c| {
            orbitals[(r, single[c])]
        });
        if block
            .iter()
            .any(|v| v.im.mag() > imaginary * v.re.hyp(v.im).larger(R::ONE))
        {
            return Err(invalid(
                "the sign frame of the orbitals needs real orbitals",
            ));
        }
        let real = block.map(|v| v.re);
        let mut flips = DMatrix::<R>::identity(single.len(), single.len());
        orient(&moments(&real, false)?.functionals, &mut flips)?;
        for (c, &target) in single.iter().enumerate() {
            if flips[(c, c)] < R::ZERO {
                orbitals.column_mut(target).scale_mut(-R::ONE);
            }
        }
    }
    Ok(found.len())
}

/// The lab-frame operators, as functions of the position `u` from the nuclear charge centroid
/// (Bohr): a quadrupole with distinct axis weights, the off-diagonal quadrupole, two cubic
/// moments. Each is tried only on what the one before left degenerate.
fn operators<R: MolecularReal>(u: [R; 3]) -> [R; 4] {
    let [x, y, z] = u;
    let k = R::constant;
    [
        x * x + k(1.7) * y * y + k(2.9) * z * z,
        x * y + k(1.3) * y * z + k(1.9) * z * x,
        x * x * x + k(1.4) * y * y * y + k(2.1) * z * z * z,
        x * x * y + k(1.3) * y * y * z + k(1.7) * z * z * x,
    ]
}

/// `grad_u` of operator `level` of [`operators`].
fn operator_gradient(level: usize, u: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = u;
    match level {
        0 => [2. * x, 3.4 * y, 5.8 * z],
        1 => [y + 1.9 * z, x + 1.3 * z, 1.3 * y + 1.9 * x],
        2 => [3. * x * x, 4.2 * y * y, 6.3 * z * z],
        _ => [
            2. * x * y + 1.7 * z * z,
            x * x + 2.6 * y * z,
            1.3 * y * y + 3.4 * z * x,
        ],
    }
}

/// The nuclear charge centroid of the molecule and the weight `Z_A / Z` with which it moves with
/// each atom.
fn charge_centroid<R: MolecularReal>(integrals: &MolecularIntegrals<R>) -> ([f64; 3], Vec<f64>) {
    let numbers = integrals.geometry.numbers();
    let charge: f64 = numbers.iter().map(|&z| f64::from(z)).sum();
    let mut center = [0.; 3];
    for (&z, r) in numbers.iter().zip(integrals.geometry.positions()) {
        for axis in 0..3 {
            center[axis] += f64::from(z) * r[axis] / charge;
        }
    }
    (
        center,
        numbers.iter().map(|&z| f64::from(z) / charge).collect(),
    )
}

/// `sum D_ab d W_ab / dR` (Hartree-free units of the operator, per Bohr, three per atom) of the
/// raw atomic-orbital matrix `W_ab = sum_g chi_a chi_b w_level(r_g - c) dv` of a lab-frame
/// operator: the basis functions moving through the fixed field, and the field moving with the
/// nuclear charge centroid `c`. The operator and its gradient are float64 tables of the
/// position, rounded where they meet the density; the contractions are `R`.
pub(super) fn moment_gradient<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    level: usize,
    d: &DMatrix<R>,
) -> Result<Vec<R>> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let points = integrals.quadrature_points();
    let dv = integrals.quadrature_measure();
    let (center, shares) = charge_centroid(integrals);
    let offset = |g: usize| {
        let p = integrals.quadrature_point(g);
        [p[0] - center[0], p[1] - center[1], p[2] - center[2]]
    };
    let field: Vec<f64> = (0..points).map(|g| operators(offset(g))[level]).collect();
    let mut out = match integrals.atomic.as_deref() {
        Some(engine) => {
            // `d tr(D W) / dR_A = -2 sum_{a in A, b} D_ab int (grad chi_a) chi_b w`, the
            // operator fixed (streamed in small chunks with zero dense cache).
            let n_atoms = integrals.geometry.numbers().len();
            let chunk_size = crate::atom_centered::engine::STREAM_CHUNK;
            let atom_of: Vec<usize> = integrals.basis.orbitals.iter().map(|o| o.atom).collect();
            (0..points.div_ceil(chunk_size))
                .into_par_iter()
                .map(|block| {
                    let start = block * chunk_size;
                    let end = (start + chunk_size).min(points);
                    let pts: Vec<usize> = (start..end).collect();
                    let ch = engine.eval_active_chunk(&pts, true);
                    let mut local = vec![R::ZERO; 3 * n_atoms];
                    let ma = ch.active.len();
                    if ma == 0 {
                        return local;
                    }
                    let dphi = ch.dphi.as_ref().expect("gradients requested");
                    let d_sub = DMatrix::from_fn(ma, ma, |i, j| d[(ch.active[i], ch.active[j])]);
                    let mut w_phi = ch.phi;
                    for (j, &g) in pts.iter().enumerate() {
                        let wf = R::constant(field[g]) * engine.grid.weight[g];
                        for r in 0..ma {
                            w_phi[(r, j)] *= wf;
                        }
                    }
                    let c = real_product(&d_sub, &w_phi);
                    for (r, &orb_idx) in ch.active.iter().enumerate() {
                        let atom = atom_of[orb_idx];
                        for axis in 0..3 {
                            let mut acc = R::ZERO;
                            for j in 0..pts.len() {
                                acc += dphi[axis][(r, j)] * c[(r, j)];
                            }
                            local[3 * atom + axis] -= R::constant(2.) * acc;
                        }
                    }
                    local
                })
                .reduce(
                    || vec![R::ZERO; 3 * n_atoms],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                )
        }
        None => integrals.grid_operator_gradient(d, &field)?,
    };
    // The centroid: d w(r - c) / dR_A = -grad w . Z_A / Z, against rho_D = sum D_ab chi_a chi_b.
    let mut pull = [R::ZERO; 3];
    let mut add = |i: usize, rho: R| {
        let grad = operator_gradient(level, offset(i));
        for axis in 0..3 {
            pull[axis] += rho * R::constant(grad[axis]) * dv * integrals.quadrature_weight(i);
        }
    };
    if let Some(engine) = integrals.atomic.as_deref() {
        for (i, rho) in engine.density(d).into_iter().enumerate() {
            add(i, rho);
        }
    } else {
        let mut blocks = SampleBlocks::<R>::new_in(ctx, &integrals.samples, m, points)?;
        let stride = blocks.stride();
        let _work = ctx.reserve(product(&[stride, m + 4, std::mem::size_of::<R>()])?)?;
        for start in (0..points).step_by(stride) {
            let count = blocks.load(start)?;
            let samples = nalgebra::DMatrixView::from_slice_with_strides_generic(
                blocks.values(),
                nalgebra::Dyn(count),
                nalgebra::Dyn(m),
                nalgebra::Const::<1>,
                nalgebra::Dyn(stride),
            );
            let weighted: DMatrix<R> = samples * d;
            for i in 0..count {
                add(
                    start + i,
                    (0..m).map(|a| weighted[(i, a)] * samples[(i, a)]).sum(),
                );
            }
        }
    }
    for (atom, share) in shares.iter().enumerate() {
        for axis in 0..3 {
            out[3 * atom + axis] -= R::constant(*share) * pull[axis];
        }
    }
    Ok(out)
}

/// The part of an analytic derivative that the motion of the frame's operators themselves adds.
pub enum ClusterFrame<R: MolecularReal = f64> {
    /// A molecule: three per atom, Hartree per Bohr.
    Molecule(Vec<R>),
    /// A PAW-LCAO supercell: `(level, d)` with `tr(d dW_level)` the contribution (raw basis,
    /// symmetric), contracted with the supercell's periodic operators by the derivative that reads
    /// it (`periodic::frame`), for forces and for stress.
    Supercell(Vec<(usize, DMatrix<R>)>),
}

impl<R: MolecularReal> ClusterFrame<R> {
    /// The molecule's gradient; a supercell's terms raise.
    pub fn molecule(&self) -> Result<&[R]> {
        match self {
            Self::Molecule(values) => Ok(values),
            Self::Supercell(_) => Err(invalid("a supercell's frame response on a molecule")),
        }
    }
}

/// What the deterministic frame of the exactly degenerate clusters adds to an analytic force.
pub struct FrameResponse<R: MolecularReal = f64> {
    /// Added to the antisymmetric generalized-Fock matrix `A = G - G^T` of the frame `V` on the
    /// pairs (outside a cluster, inside it): the cluster orbitals' rotation through the off-cluster
    /// rotations.
    pub antisymmetric: DMatrix<R>,
    /// `M` of a contribution `sum M_mn dS_mn` (raw atomic-orbital basis): the Lowdin frame's motion
    /// inside the operators.
    pub overlap: DMatrix<R>,
    /// The operators' own motion.
    pub explicit: ClusterFrame<R>,
}

/// The response of the deterministic cluster frame ([`fix_cluster_gauge`]) of `reference` to a
/// geometry step, for a model whose antisymmetric generalized Fock in the frame `v` (columns over
/// the orthonormal frame) is `antisymmetric`. Inside a cluster the frame orbitals are eigenvectors
/// of the lab-frame operator `Q = V^T W V` that separated them (`W` in the orthonormal frame), so a
/// pair `(j, i)` of a cluster rotates by `kappa_ji = [dW_ji + sum_x (kappa_xj Q_xi + Q_jx kappa_xi)]
/// / (w_i - w_j)`, `x` outside the cluster. Its energy `1/2 sum A_ji kappa_ji` is returned as
/// three pieces: through the off-cluster rotations (`antisymmetric`), through the Lowdin frame of
/// `W = X W_ao X` (`overlap`), and through `W_ao` itself (`explicit`). The parallel-transport
/// part (a cluster's rotation at fixed orthonormal coefficients) is the caller's.
pub fn frame_response<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    v: &DMatrix<R>,
    antisymmetric: &DMatrix<R>,
) -> Result<Option<FrameResponse<R>>> {
    let m = v.nrows();
    // A supercell cluster that no operator separated was left as the eigensolver returned it: it
    // keeps the parallel-transport response alone (and `split_groups` still refuses to cut it).
    // A Gaussian supercell has no analytic force (its forces are finite differences).
    if !reference.frame_covered(integrals)
        || (integrals.supercell.is_some() && integrals.paw_supercell.is_none())
        || reference.frame_unresolved
        || v.ncols() != m
        || antisymmetric.shape() != (m, m)
    {
        return Ok(None);
    }
    let (labels, domains) = reference.frame_labels()?;
    let found = clusters(&labels, &domains)?;
    if found.is_empty() {
        return Ok(None);
    }
    let moments = lab_moments(integrals)(v, true)?;
    let mut response = FrameResponse {
        antisymmetric: DMatrix::zeros(m, m),
        overlap: DMatrix::zeros(m, m),
        explicit: if integrals.paw_supercell.is_some() {
            ClusterFrame::Supercell(Vec::new())
        } else {
            ClusterFrame::Molecule(vec![R::ZERO; 3 * integrals.geometry.numbers().len()])
        },
    };
    // B_l: 1/2 A_ji / (w_i - w_j) on the pairs operator l separated (symmetric).
    let mut b = vec![DMatrix::<R>::zeros(m, m); moments.operators.len()];
    let mut separated = false;
    for cluster in &found {
        let mut groups: Vec<Vec<usize>> = vec![cluster.clone()];
        for (level, q) in moments.operators.iter().enumerate() {
            let scale = cluster
                .iter()
                .flat_map(|&i| cluster.iter().map(move |&j| (i, j)))
                .fold(R::ONE, |a, (i, j)| a.larger(q[(i, j)].mag()));
            let gap = moments.resolution * scale;
            let mut next = Vec::new();
            for group in groups {
                if group.len() == 1 {
                    next.push(group);
                    continue;
                }
                let mut order = group.clone();
                order.sort_by(|&i, &j| q[(i, i)].total_order(q[(j, j)]));
                let mut parts: Vec<Vec<usize>> = vec![vec![order[0]]];
                for w in order.windows(2) {
                    if q[(w[1], w[1])] - q[(w[0], w[0])] >= gap {
                        parts.push(vec![w[1]]);
                    } else if let Some(last) = parts.last_mut() {
                        last.push(w[1]);
                    }
                }
                for (pa, a) in parts.iter().enumerate() {
                    for c in &parts[pa + 1..] {
                        for &i in a {
                            for &j in c {
                                let value = R::constant(0.5) * antisymmetric[(j, i)]
                                    / (q[(i, i)] - q[(j, j)]);
                                b[level][(j, i)] = value;
                                b[level][(i, j)] = value;
                                separated |= value != R::ZERO;
                            }
                        }
                    }
                }
                next.extend(parts);
            }
            groups = next;
        }
        if groups.iter().any(|g| g.len() > 1) {
            return Err(mandacaru_math::Error::Unsupported(
                "an exactly degenerate cluster no lab-frame operator separates has no analytic frame response".into(),
            ));
        }
    }
    if !separated {
        return Ok(None);
    }
    let in_cluster = |i: usize| found.iter().position(|c| c.contains(&i));
    let lowdin_frame = LowdinFrame::new(integrals)?;
    for (level, q) in moments.operators.iter().enumerate() {
        let bl = &b[level];
        if bl.iter().all(|x| *x == R::ZERO) {
            continue;
        }
        // Through the off-cluster rotations: 2 sum_{x,i} kappa_xi C_xi, C_xi = sum_j B_ij Q_xj.
        for i in 0..m {
            let Some(ci) = in_cluster(i) else { continue };
            for x in 0..m {
                if in_cluster(x) == Some(ci) {
                    continue;
                }
                let c: R = (0..m).map(|j| bl[(i, j)] * q[(x, j)]).sum();
                response.antisymmetric[(x, i)] += R::constant(2.) * c;
                response.antisymmetric[(i, x)] -= R::constant(2.) * c;
            }
        }
        // sum B_ji dW_ji = tr(B' dW), B' = V B V^T, W = X W_ao X (orthonormal frame).
        let bp = v * bl * v.transpose();
        let w = v * q * v.transpose();
        let (overlap, d) = lowdin_frame.operator_motion(integrals, &bp, &w);
        response.overlap += overlap;
        match &mut response.explicit {
            ClusterFrame::Molecule(total) => {
                for (t, g) in total.iter_mut().zip(moment_gradient(integrals, level, &d)?) {
                    *t += g;
                }
            }
            ClusterFrame::Supercell(terms) => terms.push((level, d)),
        }
    }
    Ok(Some(response))
}

/// The eigendecomposition of the overlap behind the Lowdin frame `X = S^{-1/2}`.
struct LowdinFrame<R: MolecularReal> {
    u: DMatrix<R>,
    root: Vec<R>,
    half: DMatrix<R>,
}

impl<R: MolecularReal> LowdinFrame<R> {
    fn new(integrals: &MolecularIntegrals<R>) -> Result<Self> {
        let m = integrals.m();
        let s = DMatrix::from_row_slice(m, m, integrals.overlap.as_slice());
        let (values, u) = real_eigen((&s + s.transpose()) * R::constant(0.5))?;
        let root: Vec<R> = values.iter().map(|x| x.root()).collect();
        let half = &u * DMatrix::from_diagonal(&DVector::from_vec(root.clone())) * u.transpose();
        Ok(Self { u, root, half })
    }

    /// The pieces of a contribution `tr(bp dW)` of an operator `W = X W_ao X` (orthonormal
    /// frame, `w` its matrix there, `bp` symmetric): `(M, d)` with `sum M_mn dS_mn` the Lowdin
    /// frame's motion and `tr(d dW_ao)` the operator's own, raw atomic-orbital basis.
    fn operator_motion(
        &self,
        integrals: &MolecularIntegrals<R>,
        bp: &DMatrix<R>,
        w: &DMatrix<R>,
    ) -> (DMatrix<R>, DMatrix<R>) {
        let (u, root) = (&self.u, &self.root);
        let m = root.len();
        // The Lowdin frame: 2 tr(B' W S^{1/2} dX), dX = d S^{-1/2}.
        let f = u.transpose() * (bp * w * &self.half) * u;
        let mut prime = DMatrix::<R>::zeros(m, m);
        for i in 0..m {
            for j in 0..m {
                prime[(i, j)] =
                    -R::constant(2.) * f[(j, i)] / (root[i] * root[j] * (root[i] + root[j]));
            }
        }
        let overlap = u * ((&prime + prime.transpose()) * R::constant(0.5)) * u.transpose();
        // The operator itself: tr(X B' X dW_ao).
        let d = &integrals.lowdin * bp * integrals.lowdin.transpose();
        let d = (&d + d.transpose()) * R::constant(0.5);
        (overlap, d)
    }
}

/// The degenerate clusters of more than two spinors of a PAW-LCAO supercell, each split into the
/// pairs (model columns) the supercell's operators tell apart, and the operators over the
/// orthonormal frame.
pub(crate) struct SpinorClusters<R: MolecularReal> {
    /// Per cluster, the pairs or single spinors as model columns.
    pub(crate) clusters: Vec<Vec<Vec<usize>>>,
    /// Per cluster and pair, the level of the operator that told it from the others and its value.
    levels: Vec<Vec<Vec<R>>>,
}

/// What the motion of the frame of a supercell spinor's clusters adds to a force: the Lowdin
/// matrix `M` of `sum M_mn dS_mn` and the operators' terms (raw basis, charge channel).
pub(crate) struct SpinorResponse<R: MolecularReal> {
    pub(crate) overlap: DMatrix<R>,
    pub(crate) explicit: Vec<(usize, DMatrix<R>)>,
}

/// `C^+ (I_2 x W) C` of spin-blocked columns `c` over the orthonormal functions.
fn spin_blocked<R: MolecularReal>(c: &DMatrix<Complex<R>>, w: &DMatrix<R>) -> DMatrix<Complex<R>> {
    let m = w.nrows();
    let w = w.map(|x| Complex::new(x, R::ZERO));
    let k = c.ncols();
    let mut out = DMatrix::zeros(k, k);
    for spin in 0..2 {
        let block = c.rows(spin * m, m);
        out += block.adjoint() * &w * block;
    }
    out
}

/// Whether the time reversal of spinor `first` lies in the span of `first` and `second` (a Kramers
/// pair; a pair that is not one, e.g. of a magnetized crystal, keeps what the operators gave).
fn spans_time_reversal<R: MolecularReal>(
    orbitals: &DMatrix<Complex<R>>,
    first: usize,
    second: usize,
) -> bool {
    let m = orbitals.nrows() / 2;
    let mut overlap = Complex::new(R::ZERO, R::ZERO);
    for a in 0..m {
        overlap -= orbitals[(a, second)].conj() * orbitals[(m + a, first)].conj();
        overlap += orbitals[(m + a, second)].conj() * orbitals[(a, first)].conj();
    }
    overlap.re.hyp(overlap.im) > R::constant(0.999)
}

/// The supercell's operators over the orthonormal frame (`m x m` each).
fn supercell_operators<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> Result<(Vec<DMatrix<R>>, R)> {
    let m = integrals.m();
    let moments = lab_moments(integrals)(&DMatrix::identity(m, m), true)?;
    Ok((moments.operators, moments.resolution))
}

/// The charge (spin-traced, real) part of `V M V^+` of a matrix over the model's spinors.
fn charge_of<R: MolecularReal>(
    v: &DMatrix<Complex<R>>,
    matrix: &DMatrix<Complex<R>>,
) -> DMatrix<R> {
    let m = v.nrows() / 2;
    let full = v * matrix * v.adjoint();
    DMatrix::from_fn(m, m, |p, q| full[(p, q)].re + full[(m + p, m + q)].re)
}

impl<R: MolecularReal> MeanField<R> {
    /// The degenerate clusters of more than two spinors (energies within the degeneracy
    /// tolerance, per occupation domain), as spinor positions.
    fn large_spinor_clusters(&self) -> Result<Vec<Vec<usize>>> {
        let n = self.model_orbitals.ncols();
        let electrons = self.particles[0] + self.particles[1];
        if self.is_ensemble()
            || self.aufbau_inversion.is_some()
            || n % 2 != 0
            || electrons > n
            || self.energies.first().is_none_or(|e| e.len() != n)
        {
            return Ok(Vec::new());
        }
        let domains = vec![(0..electrons).collect(), (electrons..n).collect()];
        Ok(clusters(&self.energies[0], &domains)?
            .into_iter()
            .filter(|c| c.len() > 2)
            .collect())
    }

    /// The model column of reference spinor `s`: even spinors first, odd ones after.
    fn spinor_column(&self, s: usize) -> usize {
        let half = self.model_orbitals.ncols() / 2;
        if s % 2 == 0 {
            s / 2
        } else {
            half + s / 2
        }
    }

    /// Put every cluster of more than two spinors of a PAW-LCAO supercell into the frame of the
    /// supercell's operators: each operator in turn splits the space into its eigenspaces, the
    /// Kramers pairs that remain are fixed by the spin projection ([`crate::kramers_frame::fix_pair`])
    /// and placed on consecutive spinor positions in ascending operator order. A cluster that no
    /// operator splits down to pairs stays as the SCF returned it (`frame_unresolved`).
    pub(super) fn fix_supercell_spinor_frame(
        &mut self,
        integrals: &MolecularIntegrals<R>,
    ) -> Result<()> {
        let found = self.large_spinor_clusters()?;
        if found.is_empty() {
            return Ok(());
        }
        let (operators, resolution) = supercell_operators(integrals)?;
        for cluster in found {
            let columns: Vec<usize> = cluster.iter().map(|&s| self.spinor_column(s)).collect();
            let k = columns.len();
            let mut c = DMatrix::from_fn(self.model_orbitals.nrows(), k, |i, j| {
                self.model_orbitals[(i, columns[j])]
            });
            let mut groups: Vec<Vec<usize>> = vec![(0..k).collect()];
            for w in &operators {
                let mut next = Vec::new();
                for group in groups {
                    if group.len() <= 2 {
                        next.push(group);
                        continue;
                    }
                    let block = DMatrix::from_fn(c.nrows(), group.len(), |i, j| c[(i, group[j])]);
                    let q = spin_blocked(&block, w);
                    let scale = q.iter().fold(R::ONE, |a, v| a.larger(v.re.hyp(v.im)));
                    let gap = resolution * scale;
                    let (values, u) = mandacaru_math::linalg::eigen(q)?;
                    let rotated = &block * u;
                    for (j, &slot) in group.iter().enumerate() {
                        c.set_column(slot, &rotated.column(j));
                    }
                    let mut part = vec![group[0]];
                    for j in 1..group.len() {
                        if values[j] - values[j - 1] >= gap {
                            next.push(std::mem::take(&mut part));
                        }
                        part.push(group[j]);
                    }
                    next.push(part);
                }
                groups = next;
            }
            if groups.iter().any(|g| g.len() > 2) {
                self.frame_unresolved = true;
                continue;
            }
            // Consecutive spinor positions, pair by pair.
            let mut position = 0;
            for group in &groups {
                for (j, &slot) in group.iter().enumerate() {
                    self.model_orbitals
                        .set_column(columns[position + j], &c.column(slot));
                }
                if group.len() == 2
                    && spans_time_reversal(
                        &self.model_orbitals,
                        columns[position],
                        columns[position + 1],
                    )
                {
                    let mut pair = [columns[position], columns[position + 1]];
                    pair.sort_unstable();
                    crate::kramers_frame::fix_pair(&mut self.model_orbitals, pair);
                }
                position += group.len();
            }
        }
        Ok(())
    }

    /// The pairs of each large cluster of this spinor reference's frame and the operator values
    /// that separate them, `None` where the frame was not resolved.
    pub(crate) fn supercell_spinor_clusters(
        &self,
        integrals: &MolecularIntegrals<R>,
    ) -> Result<Option<SpinorClusters<R>>> {
        if integrals.paw_supercell.is_none() || self.frame_unresolved {
            return Ok(None);
        }
        let found = self.large_spinor_clusters()?;
        if found.is_empty() {
            return Ok(None);
        }
        let (operators, resolution) = supercell_operators(integrals)?;
        let q: Vec<DMatrix<Complex<R>>> = operators
            .iter()
            .map(|w| spin_blocked(&self.model_orbitals, w))
            .collect();
        let mut out = SpinorClusters {
            clusters: Vec::new(),
            levels: Vec::new(),
        };
        for cluster in found {
            let columns: Vec<usize> = cluster.iter().map(|&s| self.spinor_column(s)).collect();
            let mut groups: Vec<(Vec<usize>, Vec<R>)> = vec![(columns, Vec::new())];
            for q in &q {
                let scale = groups.iter().fold(R::ONE, |a, (g, _)| {
                    g.iter()
                        .flat_map(|&i| g.iter().map(move |&j| (i, j)))
                        .fold(a, |a, (i, j)| a.larger(q[(i, j)].re.hyp(q[(i, j)].im)))
                });
                let gap = resolution * scale;
                let mut next = Vec::new();
                for (group, values) in groups {
                    if group.len() <= 2 {
                        next.push((group, values));
                        continue;
                    }
                    let mut order = group.clone();
                    order.sort_by(|&i, &j| q[(i, i)].re.total_order(q[(j, j)].re));
                    let mut parts: Vec<Vec<usize>> = vec![vec![order[0]]];
                    for w in order.windows(2) {
                        if q[(w[1], w[1])].re - q[(w[0], w[0])].re >= gap {
                            parts.push(vec![w[1]]);
                        } else if let Some(last) = parts.last_mut() {
                            last.push(w[1]);
                        }
                    }
                    for part in parts {
                        let mut values = values.clone();
                        values.push(q[(part[0], part[0])].re);
                        next.push((part, values));
                    }
                }
                groups = next;
            }
            if groups.iter().any(|(g, _)| g.len() > 2) {
                return Ok(None);
            }
            out.clusters
                .push(groups.iter().map(|(g, _)| g.clone()).collect());
            out.levels
                .push(groups.into_iter().map(|(_, v)| v).collect());
        }
        Ok(Some(out))
    }
}

/// The response of the frame of [`MeanField::supercell_spinor_clusters`] for a variational state
/// whose anti-Hermitian generalized Fock over the model's spinors was `original` and is now `g`
/// (after the Kramers pairs' own frame condition): the rotations between the pairs of a cluster,
/// fixed by the operators, are eliminated into `g`'s off-cluster elements, and the returned
/// Lowdin matrix and operator terms carry what depends on the geometry.
pub(crate) fn spinor_frame_response<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    v: &DMatrix<Complex<R>>,
    found: &SpinorClusters<R>,
    original: &DMatrix<Complex<R>>,
    g: &mut DMatrix<Complex<R>>,
) -> Result<SpinorResponse<R>> {
    let n = v.ncols();
    let m = v.nrows() / 2;
    let (operators, _) = supercell_operators(integrals)?;
    let lowdin_frame = LowdinFrame::new(integrals)?;
    let cluster_of = |p: usize| {
        found
            .clusters
            .iter()
            .position(|c| c.iter().any(|pair| pair.contains(&p)))
    };
    // The level at which two pairs of a cluster were told apart, and their operator values.
    let mut b: Vec<DMatrix<Complex<R>>> = vec![DMatrix::zeros(n, n); operators.len()];
    let mut between = DMatrix::<Complex<R>>::zeros(n, n);
    for (pairs, levels) in found.clusters.iter().zip(&found.levels) {
        for (a, first) in pairs.iter().enumerate() {
            for (c, second) in pairs.iter().enumerate() {
                if a == c {
                    continue;
                }
                let level = (0..levels[a].len().min(levels[c].len()))
                    .find(|&l| levels[a][l] != levels[c][l])
                    .ok_or_else(|| invalid("two pairs of a cluster share every operator value"))?;
                let difference = levels[a][level] - levels[c][level];
                for &p in first {
                    for &q in second {
                        b[level][(p, q)] = -g[(p, q)] / difference;
                        between[(p, q)] = original[(p, q)];
                    }
                }
            }
        }
    }
    let mut overlap = DMatrix::<R>::zeros(m, m);
    let mut explicit = Vec::new();
    for (level, bl) in b.iter().enumerate() {
        if bl.iter().all(|x| x.re == R::ZERO && x.im == R::ZERO) {
            continue;
        }
        let q = spin_blocked(v, &operators[level]);
        for i in 0..n {
            let Some(ci) = cluster_of(i) else { continue };
            for x in 0..n {
                if cluster_of(x) == Some(ci) {
                    continue;
                }
                let mut up = Complex::<R>::new(R::ZERO, R::ZERO);
                let mut down = Complex::<R>::new(R::ZERO, R::ZERO);
                for j in 0..n {
                    up += q[(x, j)] * bl[(j, i)];
                    down += bl[(i, j)] * q[(j, x)];
                }
                g[(x, i)] += up;
                g[(i, x)] -= down;
            }
        }
        let bp = charge_of(v, bl);
        let bp = (&bp + bp.transpose()) * R::constant(0.5);
        let (m_overlap, d) = lowdin_frame.operator_motion(integrals, &bp, &operators[level]);
        overlap += m_overlap;
        explicit.push((level, d));
    }
    // The Lowdin connection: between the pairs of a cluster it moves the frame by the gradient
    // the state has there; the off-cluster rotations added above are orthonormal-frame ones.
    let extra = DMatrix::from_fn(n, n, |p, q| {
        let (a, c) = (cluster_of(p), cluster_of(q));
        if a != c && (a.is_some() || c.is_some()) {
            g[(p, q)] - original[(p, q)]
        } else {
            Complex::new(R::ZERO, R::ZERO)
        }
    });
    let identity = DMatrix::<R>::identity(m, m);
    let gauge = |matrix: &DMatrix<Complex<R>>| {
        let charge = charge_of(v, matrix) * R::constant(2.);
        crate::variational_gradient::lowdin_gauge(integrals, &identity, &charge)
    };
    overlap += gauge(&between)?;
    overlap -= gauge(&extra)?;
    Ok(SpinorResponse { overlap, explicit })
}

/// Three fixed generic polynomials under a Gaussian envelope: linear functionals of an orbital
/// function whose sign is the orbital's own (unlike the sign of a coefficient in some other
/// frame). The next takes over when the one before vanishes by symmetry.
fn functionals<R: MolecularReal>(u: [R; 3]) -> [R; 3] {
    let [x, y, z] = u;
    let k = R::constant;
    let envelope = ComplexField::exp(-(x * x + y * y + z * z) / k(18.));
    [
        (k(1.)
            + k(0.9) * x
            + k(1.3) * y
            + k(1.7) * z
            + k(0.31) * x * y
            + k(0.47) * y * z
            + k(0.59) * z * x
            + k(0.23) * x * x
            + k(0.37) * y * y
            + k(0.53) * z * z)
            * envelope,
        (k(0.7) - k(1.1) * x + k(0.6) * y - k(0.8) * z + k(0.43) * x * y - k(0.29) * y * z
            + k(0.17) * z * x
            + k(0.13) * x * x * x
            + k(0.19) * y * y * y
            + k(0.11) * z * z * z)
            * envelope,
        (-k(0.4) + k(0.5) * x + k(1.2) * y - k(1.5) * z - k(0.61) * x * y + k(0.37) * y * z
            - k(0.23) * z * x
            + k(0.29) * x * x
            - k(0.41) * y * y
            + k(0.17) * z * z
            + k(0.07) * x * y * z)
            * envelope,
    ]
}

/// The moment provider of a molecule in the lab frame: [`frame_moments`] with the identity axes,
/// the provider of [`MeanField::fix_frame`] and of the analytic frame response.
pub fn lab_moments<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
) -> impl FnMut(&DMatrix<R>, bool) -> Result<Moments<R>> + '_ {
    frame_moments(integrals, &Matrix3::identity())
}

/// The moment provider of a molecule: [`operators`] and [`functionals`] of the position about the
/// nuclear charge centroid expressed in the frame of `axes` (its columns, orthonormal: the
/// coordinates are `axes^T (r - c)`), integrated on the grid of `integrals` over the cluster's
/// functions (the orthonormal samples times the cluster's coefficients, streamed in point
/// blocks). With the identity axes the coordinates are untouched (no arithmetic is applied to
/// them), so this is bit for bit the lab-frame provider; the axes of a point-group subgroup
/// ([`super::point_group::AbelianSubgroup::axes`]) make every operator invariant under the
/// subgroup, so that its eigenvectors inside a degenerate cluster can be signature eigenvectors.
pub fn frame_moments<'a, R: MolecularReal>(
    integrals: &'a MolecularIntegrals<R>,
    axes: &Matrix3<f64>,
) -> impl FnMut(&DMatrix<R>, bool) -> Result<Moments<R>> + 'a {
    let rotated = *axes != Matrix3::identity();
    let axes: Matrix3<R> = axes.map(R::narrow);
    let charge: f64 = integrals
        .geometry
        .numbers()
        .iter()
        .map(|&z| f64::from(z))
        .sum();
    let mut center = [0.; 3];
    for (&z, r) in integrals
        .geometry
        .numbers()
        .iter()
        .zip(integrals.geometry.positions())
    {
        for axis in 0..3 {
            center[axis] += f64::from(z) * r[axis] / charge;
        }
    }
    let center = center.map(R::narrow);
    // Cached orthonormal-frame operators and linear functionals for atom-centered grids: built
    // once in a single parallel streaming pass and reused across all degenerate clusters instead
    // of re-sweeping the full 3D grid once per cluster.
    let mut cached_ops: Option<[DMatrix<R>; 4]> = None;
    let mut cached_funcs: Option<([DVector<R>; 3], [R; 3])> = None;
    move |orbitals, with_operators| {
        let m = integrals.m();
        let k = orbitals.ncols();
        if orbitals.nrows() != m {
            return Err(invalid(
                "cluster orbitals must be columns over the molecular basis",
            ));
        }
        if let Some(engine) = integrals.atomic.as_deref() {
            if !integrals.is_supercell() {
                let need_ops = with_operators && cached_ops.is_none();
                let need_funcs = cached_funcs.is_none();
                if need_ops || need_funcs {
                    let points = engine.grid.len();
                    let chunk_size = crate::atom_centered::engine::STREAM_CHUNK;
                    let half = R::constant(0.5);
                    let n_blocks = points.div_ceil(chunk_size);
                    let n_workers = rayon::current_num_threads().clamp(1, n_blocks.max(1));
                    let per_worker = n_blocks.div_ceil(n_workers);
                    let (ops_ao, funcs_ao, norm2) = (0..n_workers)
                        .into_par_iter()
                        .map(|worker| {
                            let b_start = worker * per_worker;
                            let b_end = (b_start + per_worker).min(n_blocks);
                            let mut local_ops = need_ops.then(|| {
                                std::array::from_fn::<_, 4, _>(|_| DMatrix::<R>::zeros(m, m))
                            });
                            let mut local_funcs = need_funcs.then(|| {
                                std::array::from_fn::<_, 3, _>(|_| DVector::<R>::zeros(m))
                            });
                            let mut local_norm2 = [R::ZERO; 3];
                            let mut scaled = DMatrix::<R>::zeros(0, 0);
                            for block in b_start..b_end {
                                let start = block * chunk_size;
                                let end = (start + chunk_size).min(points);
                                let pts: Vec<usize> = (start..end).collect();
                                let count = pts.len();
                                let ch = engine.eval_active_chunk(&pts, false);
                                let ma = ch.active.len();
                                let mut op_w = need_ops.then(|| {
                                    std::array::from_fn::<_, 4, _>(|_| vec![R::ZERO; count])
                                });
                                let mut fn_w = need_funcs.then(|| {
                                    std::array::from_fn::<_, 3, _>(|_| vec![R::ZERO; count])
                                });
                                for (i, &g) in pts.iter().enumerate() {
                                    let p = engine.grid.points[g];
                                    let mut u = [
                                        R::narrow(p[0]) - center[0],
                                        R::narrow(p[1]) - center[1],
                                        R::narrow(p[2]) - center[2],
                                    ];
                                    if rotated {
                                        let v = axes.transpose() * nalgebra::Vector3::from(u);
                                        u = [v[0], v[1], v[2]];
                                    }
                                    let w = engine.grid.weight[g];
                                    if let Some(ow) = op_w.as_mut() {
                                        let o = operators(u);
                                        for a in 0..4 {
                                            ow[a][i] = o[a] * w;
                                        }
                                    }
                                    if let Some(fw) = fn_w.as_mut() {
                                        let f = functionals(u);
                                        for a in 0..3 {
                                            fw[a][i] = f[a] * w;
                                            local_norm2[a] += f[a] * f[a] * w;
                                        }
                                    }
                                }
                                if ma > 0 {
                                    if let (Some(l_ops), Some(ow)) =
                                        (local_ops.as_mut(), op_w.as_ref())
                                    {
                                        let phi_t = ch.phi.transpose();
                                        if scaled.nrows() != ma || scaled.ncols() != count {
                                            scaled = DMatrix::<R>::zeros(ma, count);
                                        }
                                        for a in 0..4 {
                                            for j in 0..count {
                                                let wj = ow[a][j];
                                                for r in 0..ma {
                                                    scaled[(r, j)] = ch.phi[(r, j)] * wj;
                                                }
                                            }
                                            let prod = real_product(&scaled, &phi_t);
                                            for (ri, &row) in ch.active.iter().enumerate() {
                                                for (ci, &col) in ch.active.iter().enumerate() {
                                                    l_ops[a][(row, col)] += prod[(ri, ci)];
                                                }
                                            }
                                        }
                                    }
                                    if let (Some(l_fn), Some(fw)) =
                                        (local_funcs.as_mut(), fn_w.as_ref())
                                    {
                                        for a in 0..3 {
                                            for (ri, &row) in ch.active.iter().enumerate() {
                                                let mut acc = R::ZERO;
                                                for j in 0..count {
                                                    acc += ch.phi[(ri, j)] * fw[a][j];
                                                }
                                                l_fn[a][row] += acc;
                                            }
                                        }
                                    }
                                }
                            }
                            (local_ops, local_funcs, local_norm2)
                        })
                        .reduce(
                            || {
                                (
                                    need_ops.then(|| {
                                        std::array::from_fn::<_, 4, _>(|_| {
                                            DMatrix::<R>::zeros(m, m)
                                        })
                                    }),
                                    need_funcs.then(|| {
                                        std::array::from_fn::<_, 3, _>(|_| DVector::<R>::zeros(m))
                                    }),
                                    [R::ZERO; 3],
                                )
                            },
                            |(mut o1, mut f1, mut n1), (o2, f2, n2)| {
                                if let (Some(a), Some(b)) = (o1.as_mut(), o2.as_ref()) {
                                    for i in 0..4 {
                                        a[i] += &b[i];
                                    }
                                }
                                if let (Some(a), Some(b)) = (f1.as_mut(), f2.as_ref()) {
                                    for i in 0..3 {
                                        a[i] += &b[i];
                                    }
                                }
                                for i in 0..3 {
                                    n1[i] += n2[i];
                                }
                                (o1, f1, n1)
                            },
                        );
                    let lowdin_t = integrals.lowdin.transpose();
                    if let Some(ops) = ops_ao {
                        cached_ops = Some(std::array::from_fn(|a| {
                            let q =
                                real_product(&lowdin_t, &real_product(&ops[a], &integrals.lowdin));
                            (&q + q.transpose()) * half
                        }));
                    }
                    if let Some(funcs) = funcs_ao {
                        let f_orth: [DVector<R>; 3] =
                            std::array::from_fn(|a| &lowdin_t * &funcs[a]);
                        let norms: [R; 3] = std::array::from_fn(|a| norm2[a].root());
                        cached_funcs = Some((f_orth, norms));
                    }
                }
                let half = R::constant(0.5);
                let ops_out = if with_operators {
                    let w_orth = cached_ops.as_ref().expect("operators cached");
                    w_orth
                        .iter()
                        .map(|w| {
                            let q = real_product(&orbitals.transpose(), &real_product(w, orbitals));
                            (&q + q.transpose()) * half
                        })
                        .collect()
                } else {
                    vec![]
                };
                let (f_orth, norms) = cached_funcs.as_ref().expect("functionals cached");
                let funcs_out = f_orth
                    .iter()
                    .zip(norms.iter())
                    .map(|(f, &n)| (orbitals.transpose() * f, n))
                    .collect();
                return Ok(Moments {
                    operators: ops_out,
                    functionals: funcs_out,
                    resolution: match integrals.samples.precision() {
                        Precision::Float64 => R::constant(1e-6),
                        Precision::Float32 => R::constant(1e-3),
                    },
                });
            }
        }
        // A supercell has no position operator: the lattice-periodic operators of its frame.
        let periodic = if integrals.is_supercell() {
            Some(crate::periodic::frame::CellFrame::new(integrals)?)
        } else {
            None
        };
        let ctx = &integrals.context;
        let points = integrals.quadrature_points();
        let dv = integrals.quadrature_measure();
        // The rows as the calculation's scalar where they are stored so; float32 rows under a
        // float64 calculation (the stored precision of the float32 entry route) are read in
        // blocks, widened as they are loaded.
        let atomic = integrals.atomic.is_some();
        let stack = R::view(&integrals.orthonormal_samples).filter(|_| !atomic);
        let mut widened = match stack {
            _ if atomic => None,
            Some(_) => None,
            None => Some(SampleBlocks::new(
                ctx,
                &integrals.orthonormal_samples,
                m,
                points,
            )?),
        };
        let stride = widened
            .as_ref()
            .map_or(points.min(SampleBlocks::BLOCK), SampleBlocks::stride);
        let _work = ctx.reserve(product(&[stride, k + 16, std::mem::size_of::<R>()])?)?;
        let mut operator_sums = vec![DMatrix::<R>::zeros(k, k); 4 * usize::from(with_operators)];
        let mut functional_sums = vec![DVector::<R>::zeros(k); 3];
        let mut functional_norms: [RunningSum<R>; 3] = Default::default();
        let mut weights = [
            vec![R::ZERO; stride],
            vec![R::ZERO; stride],
            vec![R::ZERO; stride],
            vec![R::ZERO; stride],
        ];
        let mut linear = [
            vec![R::ZERO; stride],
            vec![R::ZERO; stride],
            vec![R::ZERO; stride],
        ];
        for start in (0..points).step_by(stride) {
            let count = stride.min(points - start);
            let psi: DMatrix<R> = match (&stack, widened.as_mut()) {
                (Some(rows), _) => {
                    let samples = nalgebra::DMatrixView::from_slice_with_strides_generic(
                        &rows[start..],
                        nalgebra::Dyn(count),
                        nalgebra::Dyn(m),
                        nalgebra::Const::<1>,
                        nalgebra::Dyn(points),
                    );
                    samples * orbitals
                }
                (None, Some(blocks)) => {
                    let count = blocks.load(start)?;
                    let samples = nalgebra::DMatrixView::from_slice_with_strides_generic(
                        blocks.values(),
                        nalgebra::Dyn(count),
                        nalgebra::Dyn(m),
                        nalgebra::Const::<1>,
                        nalgebra::Dyn(stride),
                    );
                    samples.map(R::narrow) * orbitals
                }
                (None, None) => integrals.orthonormal_values(start, count) * orbitals,
            };
            for i in 0..count {
                let p = integrals.quadrature_point(start + i);
                let (o, f) = match &periodic {
                    Some(cell) => (
                        if with_operators {
                            cell.operators(p)
                        } else {
                            [R::ZERO; 4]
                        },
                        cell.functionals(p),
                    ),
                    None => {
                        let mut u = [
                            R::narrow(p[0]) - center[0],
                            R::narrow(p[1]) - center[1],
                            R::narrow(p[2]) - center[2],
                        ];
                        if rotated {
                            let v = axes.transpose() * nalgebra::Vector3::from(u);
                            u = [v[0], v[1], v[2]];
                        }
                        (
                            if with_operators {
                                operators(u)
                            } else {
                                [R::ZERO; 4]
                            },
                            functionals(u),
                        )
                    }
                };
                let w = integrals.quadrature_weight(start + i);
                for a in 0..4 {
                    weights[a][i] = o[a] * w;
                }
                for a in 0..3 {
                    linear[a][i] = f[a] * w;
                    functional_norms[a].add(f[a] * f[a] * w);
                }
            }
            for (sum, w) in operator_sums.iter_mut().zip(&weights) {
                let weighted = DMatrix::from_fn(count, k, |i, c| psi[(i, c)] * w[i]);
                *sum += psi.transpose() * weighted;
            }
            for (sum, f) in functional_sums.iter_mut().zip(&linear) {
                for c in 0..k {
                    sum[c] += chunked_sum((0..count).map(|i| psi[(i, c)] * f[i]));
                }
            }
        }
        Ok(Moments {
            operators: operator_sums
                .into_iter()
                .map(|q| (&q + q.transpose()) * (R::constant(0.5) * dv))
                .collect(),
            functionals: functional_sums
                .into_iter()
                .zip(functional_norms)
                .map(|(f, n)| (f * dv, (n.value() * dv).root()))
                .collect(),
            resolution: match integrals.samples.precision() {
                Precision::Float64 => R::constant(1e-6),
                Precision::Float32 => R::constant(1e-3),
            },
        })
    }
}

impl<R: MolecularReal> MeanField<R> {
    /// Whether the frame of this reference can be put into the deterministic frame of
    /// [`fix_cluster_gauge`]: a collinear determinant of real orbitals on an isolated grid (the
    /// lab-frame moments) or on a PAW-LCAO or Gaussian supercell (the lattice-periodic operators of
    /// `periodic::frame`, a position operator being undefined there). Spinors (a Kramers pair is
    /// fixed by the spin projection, [`MeanField::fix_frame`]; a supercell's larger clusters by
    /// the same operators), any other periodic grid and a state that is not a determinant
    /// (fractional or non-aufbau occupations) are not covered: their clusters stay as the SCF
    /// returned them.
    pub(super) fn frame_covered(&self, integrals: &MolecularIntegrals<R>) -> bool {
        self.method != SpinRep::Spinor
            && (integrals.is_supercell() || !integrals.grid.periodic)
            && !self.is_ensemble()
            && self.aufbau_inversion.is_none()
            && self
                .model_orbitals
                .iter()
                .all(|v| v.im.mag() <= R::constant(1e-10).larger(R::FRAME_NOISE))
    }
    /// Put the canonical orbitals' exactly degenerate clusters into the deterministic frame of
    /// [`fix_cluster_gauge`]. The labels are the orbital energies of a restricted frame, with
    /// the doubly occupied and the empty orbitals as domains, and the natural occupations of an
    /// unrestricted frame, with the doubly occupied, singly occupied and empty natural orbitals
    /// as domains. Every model, active-space selection, force and ansatz handover reads
    /// `model_orbitals`, so they all see the one frame. A frame with no cluster is not touched,
    /// and costs no grid pass. Not covered: a frame [`Self::frame_covered`] excludes.
    ///
    /// An unrestricted frame has clusters that no symmetry protects: `P_a + P_b` has rank at
    /// most `n_a + n_b`, so the empty natural orbitals are one exact zero-occupation cluster (and
    /// the doubly occupied ones, of a spin-symmetric state, one cluster at two). Their frame is
    /// deterministic here. An active space that cuts such a cluster sees the frame orbitals
    /// rotate with the geometry (they follow the lab-frame operators); the analytic force carries
    /// that rotation ([`frame_response`]), gated on linear H3 UHF against the production finite
    /// difference (`tests/frame_force_gap.rs`, under 0.1 meV/A; 20.1 meV/A without it).
    pub(super) fn fix_frame(&mut self, integrals: &MolecularIntegrals<R>) -> Result<()> {
        if self.method == SpinRep::Spinor {
            self.fix_kramers_frame()?;
            let n = self.model_orbitals.ncols();
            let electrons = self.particles[0] + self.particles[1];
            if !integrals.grid.periodic
                && integrals.supercell.is_none()
                && !self.is_ensemble()
                && self.aufbau_inversion.is_none()
                && n % 2 == 0
                && electrons <= n
                && self.energies.first().is_some_and(|e| e.len() == n)
            {
                let domains = vec![(0..electrons).collect(), (electrons..n).collect()];
                let has_large_cluster = clusters(&self.energies[0], &domains)?
                    .iter()
                    .any(|c| c.len() > 2);
                if has_large_cluster {
                    if let Ok((irreps, Some(adapted))) = self.spinor_irreps(integrals) {
                        if irreps.reason.is_none() {
                            self.model_orbitals = adapted;
                        }
                    }
                }
            }
            if integrals.paw_supercell.is_some() {
                self.fix_supercell_spinor_frame(integrals)?;
            }
            return Ok(());
        }
        if !self.frame_covered(integrals) {
            return Ok(());
        }
        let (labels, domains) = self.frame_labels()?;
        if integrals.is_supercell() {
            // One cluster at a time, and nothing outside a cluster is touched (not even a sign). A
            // cluster no operator separates stays the eigensolver's: the run goes on as before.
            for cluster in clusters(&labels, &domains)? {
                match fix_cluster_gauge(
                    &mut self.model_orbitals,
                    &labels,
                    &[cluster],
                    &mut lab_moments(integrals),
                ) {
                    Ok(_) => {}
                    Err(mandacaru_math::Error::Unsupported(_)) => self.frame_unresolved = true,
                    Err(error) => return Err(error),
                }
            }
            return Ok(());
        }
        // A cluster no operator resolves is not an error of the SCF, whose energy does not
        // depend on the frame: try the point-group-adapted frame first, and record the error only
        // if that also leaves the cluster unresolved. Any other failure is the SCF's.
        match fix_cluster_gauge(
            &mut self.model_orbitals,
            &labels,
            &domains,
            &mut lab_moments(integrals),
        ) {
            Ok(_) => {}
            Err(mandacaru_math::Error::Unsupported(reason)) => {
                let real_orbitals = self.model_orbitals.map(|v| v.re);
                let adapted = OrbitalIrreps::of_frames(integrals, &[&real_orbitals])
                    .ok()
                    .flatten()
                    .and_then(|mut list| list.pop())
                    .filter(|irreps| irreps.reason.is_none())
                    .and_then(|irreps| self.adapted_orbitals(integrals, &irreps).ok());
                if let Some(orbitals) = adapted {
                    self.model_orbitals = orbitals;
                    self.frame_adapted = true;
                } else {
                    self.frame_error = Some(reason);
                }
            }
            Err(error) => return Err(error),
        }
        Ok(())
    }
    /// The labels of the model orbitals and their occupation domains, as [`Self::fix_frame`]
    /// clusters them: the orbital energies of a restricted frame (doubly occupied, empty), the
    /// natural occupations of an unrestricted one (doubly occupied, singly occupied, empty).
    pub(super) fn frame_labels(&self) -> Result<(Vec<R>, Vec<Vec<usize>>)> {
        let m = self.model_orbitals.ncols();
        let (labels, domains): (Vec<R>, Vec<Vec<usize>>) = if self.method == SpinRep::Restricted {
            let n = self.particles[0].min(m);
            (
                self.energies[0].clone(),
                vec![(0..n).collect(), (n..m).collect()],
            )
        } else {
            let low = self.particles[0].min(self.particles[1]).min(m);
            let high = self.particles[0].max(self.particles[1]).min(m);
            (
                self.natural_occupations.clone(),
                vec![
                    (0..low).collect(),
                    (low..high).collect(),
                    (high..m).collect(),
                ],
            )
        };
        if labels.len() != m {
            return Err(invalid("the model orbitals and their labels disagree"));
        }
        Ok((labels, domains))
    }
    /// An error when the degenerate clusters of the model orbitals have no deterministic frame
    /// (a truncated ansatz built on them would depend on the eigensolver's roundoff).
    pub fn require_frame(&self) -> Result<()> {
        match &self.frame_error {
            Some(reason) => Err(invalid(format!(
                "the model orbitals have a degenerate cluster without a deterministic frame, so a \
                 truncated ansatz on them would depend on the eigensolver's roundoff: {reason}"
            ))),
            None => Ok(()),
        }
    }
}
impl<R: MolecularReal> MeanField<R> {
    /// The model orbitals in the frame adapted to the point group of `irreps`, returned and
    /// never stored: no model, selection or force reads it yet (`fix_frame` is untouched).
    ///
    /// Each exactly degenerate cluster ([`Self::frame_labels`], [`clusters`]) is put into the
    /// frame of [`fix_cluster_gauge`] with the operators of [`frame_moments`] in the axes of the
    /// subgroup, and with the signature operator of the subgroup's generators tried right after the
    /// first moment, so that every orbital of a cluster that the subgroup can resolve is an
    /// eigenvector of the generators (a signature) and the order and signs follow the group
    /// frame. A frame that already is the group frame (the lab frame of an aligned molecule,
    /// where the subgroup's axes are the lab axes) is returned unchanged to the accuracy of the
    /// grid integrals, because the same operators, order and sign functionals decide it.
    ///
    /// Raises [`mandacaru_math::Error::Unsupported`], naming the cluster and the subgroup, when a
    /// frame this does not cover (see [`Self::frame_covered`]) is asked for, when `irreps` is
    /// unavailable, when a cluster is not invariant under the subgroup, or when orbitals of a
    /// cluster stay degenerate under every operator tried (a tie the group frame does not break).
    pub fn adapted_orbitals(
        &self,
        integrals: &MolecularIntegrals<R>,
        irreps: &OrbitalIrreps,
    ) -> Result<DMatrix<Complex<R>>> {
        let unsupported = |reason: String| mandacaru_math::Error::Unsupported(reason);
        if let Some(reason) = &irreps.reason {
            return Err(unsupported(format!(
                "an adapted frame needs the point-group irreps, which are unavailable: {reason}"
            )));
        }
        if !self.frame_covered(integrals) || integrals.is_supercell() {
            return Err(unsupported(
                "an adapted frame is defined only where the deterministic cluster frame is: a \
                 collinear determinant of real orbitals on an isolated grid"
                    .into(),
            ));
        }
        let (labels, domains) = self.frame_labels()?;
        let mut orbitals = self.model_orbitals.clone();
        let m = orbitals.ncols();
        let sampler = super::symmetry::ao_representations(
            integrals,
            self,
            &DMatrix::<Complex<R>>::identity(m, m),
        )?;
        // The generators in the basis of the model orbitals, and the axes weights that make the
        // signature operator tell every sign pattern apart.
        let center = irreps.center.map(R::constant);
        let generators: Vec<DMatrix<Complex<R>>> = irreps
            .generator_operations
            .iter()
            .map(|operation| sampler.representation(&center, &operation.map(R::constant)))
            .collect();
        drop(sampler);
        let basis = self.model_orbitals.clone();
        let mut base = frame_moments(integrals, &irreps.axes);
        let mut provider = |block: &DMatrix<R>, with_operators: bool| -> Result<Moments<R>> {
            let mut moments = base(block, with_operators)?;
            if with_operators {
                // Square roots of primes: two sign patterns of three generators never share a sum.
                let weights = [2f64.sqrt(), 3f64.sqrt(), 5f64.sqrt()];
                let k = block.ncols();
                let w = basis.adjoint() * block.map(|v| Complex::new(v, R::ZERO));
                let mut signature = DMatrix::<R>::zeros(k, k);
                for (j, u) in generators.iter().enumerate() {
                    let u_block = w.adjoint() * u * &w;
                    let leak = (u * &w - &w * &u_block)
                        .iter()
                        .map(|v| v.re.hyp(v.im))
                        .fold(R::ZERO, R::larger);
                    if leak > R::constant(CLUSTER_INVARIANCE) {
                        return Err(mandacaru_math::Error::Unsupported(format!(
                            "a degenerate cluster of {k} orbitals is not invariant under the \
                             generator {} of the subgroup {} of {} (it leaks {leak:.1e}): the \
                             molecule is symmetric only to a tolerance, and no adapted frame is \
                             built",
                            irreps.generators[j], irreps.subgroup, irreps.group
                        )));
                    }
                    let real = u_block.map(|v| v.re);
                    signature +=
                        (&real + real.transpose()) * R::constant(0.5 * weights[j % weights.len()]);
                }
                moments.operators.insert(1, signature);
            }
            Ok(moments)
        };
        match fix_cluster_gauge(&mut orbitals, &labels, &domains, &mut provider) {
            Ok(_) => Ok(orbitals),
            Err(mandacaru_math::Error::Unsupported(reason)) => Err(unsupported(format!(
                "{reason}; the operators were taken in the axes of the subgroup {} of {}",
                irreps.subgroup, irreps.group
            ))),
            Err(error) => Err(error),
        }
    }
    /// Refuse `what` (a force) on a model whose orbitals are in the point-group frame
    /// ([`super::transform::Model::frame_adapted`]): the analytic frame response
    /// ([`frame_response`]) differentiates the lab-frame operators only, so the force of the
    /// adapted frame would miss its own frame term.
    pub fn require_lab_frame(&self, model: &super::transform::Model<R>, what: &str) -> Result<()> {
        if model.frame_adapted {
            return Err(mandacaru_math::Error::Unsupported(format!(
                "{what} is refused: the model's orbitals are in the point-group frame, and the \
                 analytic frame response differentiates the lab-frame operators only"
            )));
        }
        Ok(())
    }
    /// The exactly degenerate orbital groups that `model`'s partition of the selection frame
    /// into frozen, active and deleted orbitals splits, where no deterministic frame fixes the
    /// orbitals inside a group (a periodic grid, a non-aufbau or complex reference:
    /// [`Self::frame_covered`]). Inside such a group the orbitals are whatever the eigensolver
    /// returned, so a model that keeps some of them and not the others, and every energy and
    /// force built on it, depends on that choice. A covered frame returns none: its cut is
    /// deterministic ([`Self::fix_frame`]).
    ///
    /// The groups are those of the frame the selection read: the occupied orbitals (frozen or
    /// active) in the reference's own labels; the virtual orbitals in the natural occupations of
    /// an MP2 selection, or in the reference's labels for an energy selection.
    pub fn split_groups(
        &self,
        integrals: &MolecularIntegrals<R>,
        model: &super::transform::Model<R>,
    ) -> Result<Vec<SplitGroup>> {
        // A supercell's frame makes a cut through a cluster deterministic for its own canonical
        // orbitals; a model in Bloch orbitals or in MP2 natural orbitals keeps the report (the
        // force does not differentiate the motion of those frames).
        let own_frame = !integrals.is_supercell()
            || (!self.frame_unresolved
                && model.bloch_orbitals.is_none()
                && model.orbital_rotation.is_none());
        if (self.frame_covered(integrals) && own_frame) || self.method == SpinRep::Spinor {
            return Ok(Vec::new());
        }
        let m = self.model_orbitals.ncols();
        if model
            .orbital_indices
            .iter()
            .chain(&model.frozen_indices)
            .any(|&i| i >= m)
        {
            return Err(invalid(
                "the model's orbitals reach past the reference frame",
            ));
        }
        let (labels, domains) = self.frame_labels()?;
        let occupied = self.particles[0].max(self.particles[1]).min(m);
        let kind = if self.method == SpinRep::Restricted {
            "orbital energy"
        } else {
            "natural occupation"
        };
        let mut groups: Vec<(&'static str, f64, Vec<usize>)> = Vec::new();
        match &model.orbital_rotation {
            Some(rotation) => {
                if rotation.occupations.len() != m {
                    return Err(invalid(
                        "the natural-orbital rotation and the frame disagree",
                    ));
                }
                let occupied_domains: Vec<Vec<usize>> = domains
                    .iter()
                    .map(|d| d.iter().copied().filter(|&i| i < occupied).collect())
                    .collect();
                for group in clusters(&labels, &occupied_domains)? {
                    groups.push((kind, labels[group[0]].report(), group));
                }
                let virtuals: Vec<usize> = (occupied..m).collect();
                for group in clusters(&rotation.occupations, &[virtuals])? {
                    groups.push((
                        "MP2 natural occupation",
                        rotation.occupations[group[0]].report(),
                        group,
                    ));
                }
            }
            None => {
                for group in clusters(&labels, &domains)? {
                    groups.push((kind, labels[group[0]].report(), group));
                }
            }
        }
        Ok(groups
            .into_iter()
            .filter_map(|(label, value, group)| {
                let (mut frozen, mut active, mut deleted) = (Vec::new(), Vec::new(), Vec::new());
                for i in group {
                    if model.frozen_indices.contains(&i) {
                        frozen.push(i);
                    } else if model.orbital_indices.contains(&i) {
                        active.push(i);
                    } else {
                        deleted.push(i);
                    }
                }
                let roles = [&frozen, &active, &deleted]
                    .iter()
                    .filter(|r| !r.is_empty())
                    .count();
                (roles > 1).then_some(SplitGroup {
                    label,
                    value,
                    frozen,
                    active,
                    deleted,
                })
            })
            .collect())
    }
    /// Refuse `what` (a force) when `model` splits an exactly degenerate orbital group
    /// ([`Self::split_groups`]): the result would depend on the eigensolver's choice of orbitals
    /// inside the group (on a crystal, the finite-difference force of such a model does not even
    /// sum to zero).
    pub fn require_unsplit(
        &self,
        integrals: &MolecularIntegrals<R>,
        model: &super::transform::Model<R>,
        what: &str,
    ) -> Result<()> {
        let groups = self.split_groups(integrals, model)?;
        match groups.first() {
            None => Ok(()),
            Some(group) => Err(mandacaru_math::Error::Unsupported(format!(
                "{what} is refused: the active space splits {} exactly degenerate orbital \
                 group{} ({group}); no deterministic frame fixes the orbitals inside a group \
                 here, so the result would depend on the eigensolver's choice among them; \
                 choose an active space that keeps each group whole",
                groups.len(),
                if groups.len() == 1 { "" } else { "s" },
            ))),
        }
    }
}
