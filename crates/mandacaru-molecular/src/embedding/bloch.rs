//! Projection-based embedding on a k mesh of a periodic crystal.
//!
//! The matrices are those of the crystal at each k of its (unreduced) mesh, in the atomic-orbital
//! basis of the point, complex Hermitian, with the metric `S(k)`; every formula of the molecular
//! embedding holds per k with the weights `w_k` of the mesh in the densities and the energies:
//!
//! ```text
//! v_emb(k) = F(k)[gamma_A + gamma_B] - F(k)[gamma_A]
//! P_B(k)   = -(F(k) gamma_B(k) S(k) + S(k) gamma_B(k) F(k))
//! E        = E[gamma_A^emb] + E[gamma_A + gamma_B] - E[gamma_A] + sum_k w_k Tr[(gamma_A^emb - gamma_A) v_emb]
//! ```
//!
//! The partition is translation invariant, the same A in every cell (an array of active sites in
//! the periodic host), by one of two localizations of the occupied Bloch states: periodic SPADE
//! (the singular-value decomposition of the occupied states of each k on the rows of the active
//! atoms in the Lowdin frame of that k, one cut shared by every k) and maximally localized
//! Wannier functions (the crystal's own localization, [`mandacaru_periodic::wannier`]; a function
//! belongs to A when its center is nearest to an active atom). `fock_mesh` composes the matrices
//! of a density at every k.
//!
//! A k mesh is the Born-von Karman supercell: an `n x 1 x 1` mesh and the `n`-cell Gamma
//! supercell are one Kohn-Sham problem, and the Gamma-supercell embedding of the supercell with A
//! in every cell is the real-space image of this one (the energies agree; the supercell's exchange
//! image terms are those of the Born-von Karman cell, the kernel a mesh sums).
use super::operators::{
    build_projector, hermitian_part, hermiticity_error, huzinaga, scaled, trace_product, Matrix,
    ProjectorKind,
};
use super::partition::Selection;
use crate::invalid;
use crate::real::MolecularReal;
use mandacaru_math::archive::Scalar;
use mandacaru_math::storage::MatrixSource;
use mandacaru_math::{linalg::eigen, raised_tolerance, Result};
use mandacaru_periodic::fock_at::fock_mesh;
use mandacaru_periodic::real::PeriodicReal;
use mandacaru_periodic::{Crystal, PeriodicResult};
use nalgebra::DMatrix;
use num_complex::Complex;

/// One k point of a mesh: its crystal momentum (fractions of the reciprocal vectors) and weight.
#[derive(Clone, Debug, PartialEq)]
pub struct KPoint {
    pub k: [f64; 3],
    pub weight: f64,
}

/// A mesh: the weights sum to one.
pub fn check_mesh(points: &[KPoint]) -> Result<()> {
    if points.is_empty() {
        return Err(invalid("a k mesh needs at least one point"));
    }
    let sum: f64 = points.iter().map(|p| p.weight).sum();
    if points.iter().any(|p| !(p.weight > 0.)) || (sum - 1.).abs() > 1e-10 {
        return Err(invalid(format!(
            "the k-point weights must be positive and sum to 1 (they sum to {sum})"
        )));
    }
    Ok(())
}

/// The Huzinaga projector at each k of a mesh: matrices indexed by the k point (the
/// molecular [`huzinaga`] mapped over k, not a second implementation).
pub fn huzinaga_per_k<R: MolecularReal>(
    fock: &[Matrix<R>],
    gamma_b: &[Matrix<R>],
    metric: &[Matrix<R>],
) -> Result<Vec<Matrix<R>>> {
    if fock.len() != gamma_b.len() || fock.len() != metric.len() {
        return Err(invalid(
            "the Fock, environment-density and overlap matrices must be given at the same k points",
        ));
    }
    Ok((0..fock.len())
        .map(|k| huzinaga(&fock[k], &gamma_b[k], &metric[k]))
        .collect())
}

/// The occupied Bloch states of a converged crystal on its mesh: per spin channel and k the
/// `S(k)`-orthonormal atomic-orbital coefficients of the occupied bands. A metal, or a state with
/// fractional occupations, is refused: the partition splits whole bands.
#[derive(Clone, Debug)]
pub struct KReference<R: PeriodicReal> {
    /// 1 for a closed-shell crystal (one density matrix holds both spins), 2 for a collinear one.
    pub channels: usize,
    pub points: usize,
    /// Occupied bands per spin channel.
    pub counts: Vec<usize>,
    /// `occupied[channel][k]`: `m x counts[channel]`.
    pub occupied: Vec<Vec<Matrix<R>>>,
    pub functional: String,
}

/// The factor between a density matrix of the crystal and the density of one spin: 2 for a
/// closed-shell crystal (its matrix holds both spins), 1 for a collinear one.
fn spin_weight<R: PeriodicReal>(channels: usize) -> R {
    R::constant(if channels == 1 { 2. } else { 1. })
}

impl<R: PeriodicReal> KReference<R>
where
    Complex<R>: Scalar,
{
    pub fn new(crystal: &Crystal<R>, result: &PeriodicResult<R>) -> Result<Self> {
        if crystal.spinor {
            return Err(mandacaru_math::Error::Unsupported(
                "embedding a spinor crystal is not available: the partition is collinear".into(),
            ));
        }
        if !result.converged {
            return Err(invalid("embedding needs a converged Kohn-Sham crystal"));
        }
        let nk = crystal.points.len();
        let channels = crystal.spins;
        let full = if channels == 1 { 2. } else { 1. };
        let mut counts = Vec::new();
        let mut occupied = Vec::new();
        for s in 0..channels {
            let mut count = None;
            let mut per_k = Vec::with_capacity(nk);
            for k in 0..nk {
                let index = s * nk + k;
                let f = &result.occupations[index];
                let occupied_bands = f.iter().filter(|v| v.report() > 0.5 * full).count();
                let stray = f
                    .iter()
                    .map(|v| {
                        let x = v.report();
                        x.min((full - x).abs())
                    })
                    .fold(0f64, f64::max);
                if stray > 1e-4 {
                    return Err(mandacaru_math::Error::Unsupported(format!(
                        "the crystal has fractional occupations (off an integer by {stray:e}) at \
                         k-point {k}: a metal or an ensemble is not embedded; the partition \
                         splits whole bands"
                    )));
                }
                if *count.get_or_insert(occupied_bands) != occupied_bands {
                    return Err(mandacaru_math::Error::Unsupported(
                        "the number of occupied bands changes over the mesh: a metal is not \
                         embedded"
                            .into(),
                    ));
                }
                let coefficients = result.coefficients[index].matrix(&crystal.context)?;
                per_k.push(Matrix::<R>::from_fn(
                    coefficients.nrows(),
                    occupied_bands,
                    |i, j| coefficients[(i, j)],
                ));
            }
            counts.push(count.unwrap_or(0));
            occupied.push(per_k);
        }
        Ok(Self {
            channels,
            points: nk,
            counts,
            occupied,
            functional: crystal.functional.clone(),
        })
    }

    /// `gamma^s(k) = C C^+` of the occupied bands (one spin).
    pub fn density(&self, channel: usize, k: usize) -> Matrix<R> {
        &self.occupied[channel][k] * self.occupied[channel][k].adjoint()
    }
}

/// How the occupied states were cut into A and B on the mesh.
#[derive(Clone, Debug)]
pub struct KPartitionReport {
    /// `"spade"` or `"mlwf"`.
    pub method: &'static str,
    /// Occupied bands of A and of B per spin channel and cell.
    pub n_a: Vec<usize>,
    pub n_b: Vec<usize>,
    /// `max_k max |gamma_A(k) S(k) gamma_B(k)|` per spin channel.
    pub overlap_residual: Vec<f64>,
    /// `max_k max |gamma_A + gamma_B - gamma|`: the partition adds up to the whole density.
    pub sum_residual: f64,
    /// SPADE: the singular values per channel and k (descending), the cut and its gap.
    pub singular_values: Vec<Vec<Vec<f64>>>,
    pub gap: Vec<f64>,
    /// MLWF: the center (Bohr), spread (Bohr^2), distance to the nearest atom (Bohr), nearest atom
    /// and the flag A of every function, per spin channel.
    pub functions: Vec<Vec<WannierRecord>>,
}

#[derive(Clone, Debug)]
pub struct WannierRecord {
    pub center: [f64; 3],
    pub spread: f64,
    pub distance: f64,
    pub atom: usize,
    pub active: bool,
}

/// The partition on the mesh: `gamma_A^s(k)` and `gamma_B^s(k)` per spin channel and k.
#[derive(Clone, Debug)]
pub struct KPartition<R: PeriodicReal> {
    pub gamma_a: Vec<Vec<Matrix<R>>>,
    pub gamma_b: Vec<Vec<Matrix<R>>>,
    pub report: KPartitionReport,
}

fn sum_and_orthogonality<R: PeriodicReal>(
    crystal: &Crystal<R>,
    reference: &KReference<R>,
    gamma_a: &[Vec<Matrix<R>>],
    gamma_b: &[Vec<Matrix<R>>],
) -> (Vec<f64>, f64)
where
    Complex<R>: Scalar,
{
    let mut overlap = vec![0f64; reference.channels];
    let mut sum = 0f64;
    for s in 0..reference.channels {
        for k in 0..reference.points {
            let metric = &crystal.points[k].overlap;
            let product = &gamma_a[s][k] * metric * &gamma_b[s][k];
            overlap[s] = product
                .iter()
                .fold(overlap[s], |x, v| x.max(v.re.hyp(v.im).report()));
            let error = &gamma_a[s][k] + &gamma_b[s][k] - reference.density(s, k);
            sum = error
                .iter()
                .fold(sum, |x, v| x.max(v.re.hyp(v.im).report()));
        }
    }
    (overlap, sum)
}

/// `S^(1/2)` of a Hermitian positive-definite matrix, from its `S^(-1/2)` (`point.lowdin`).
fn inverse_of<R: PeriodicReal>(lowdin: &Matrix<R>) -> Result<Matrix<R>>
where
    Complex<R>: Scalar,
{
    let (values, vectors) = eigen(hermitian_matrix(lowdin))?;
    let diagonal = Matrix::<R>::from_fn(values.len(), values.len(), |i, j| {
        if i == j {
            Complex::new(R::ONE / values[i], R::ZERO)
        } else {
            Complex::default()
        }
    });
    Ok(&vectors * diagonal * vectors.adjoint())
}

fn hermitian_matrix<R: PeriodicReal>(m: &Matrix<R>) -> Matrix<R> {
    (m + m.adjoint()) * Complex::new(R::constant(0.5), R::ZERO)
}

impl<R: PeriodicReal + MolecularReal> KPartition<R>
where
    Complex<R>: Scalar,
{
    /// Periodic SPADE: at every k the occupied states, in the Lowdin frame of the point
    /// (`S^(1/2) C`), are restricted to the rows `rows` of the active atoms' functions and
    /// rotated by the right singular vectors of that block; the `n` of largest singular value are
    /// A's. The cut is the largest gap of the singular values, the same count at every k and
    /// spin channel (a mesh whose points disagree is refused by name), or `selection`: one orbital
    /// count per spin channel, or the electrons of A per cell.
    pub fn spade(
        crystal: &Crystal<R>,
        reference: &KReference<R>,
        rows: &[bool],
        selection: &Selection,
        threshold: f64,
    ) -> Result<Self> {
        let (channels, nk) = (reference.channels, reference.points);
        let mut rotated: Vec<Vec<(Matrix<R>, Vec<R>)>> = Vec::new();
        let mut sigma_report = Vec::new();
        for s in 0..channels {
            let mut per_k = Vec::with_capacity(nk);
            let mut per_k_report = Vec::with_capacity(nk);
            for k in 0..nk {
                let point = &crystal.points[k];
                let root = inverse_of(&point.lowdin)?;
                let ortho = &root * &reference.occupied[s][k];
                let n = ortho.ncols();
                let mut gram = Matrix::<R>::zeros(n, n);
                for mu in (0..ortho.nrows()).filter(|&mu| rows[mu]) {
                    for i in 0..n {
                        for j in 0..n {
                            gram[(i, j)] += ortho[(mu, i)].conj() * ortho[(mu, j)];
                        }
                    }
                }
                let (values, vectors) = eigen(hermitian_matrix(&gram))?;
                let order: Vec<usize> = (0..n).rev().collect();
                let rotation = Matrix::<R>::from_fn(n, n, |i, j| vectors[(i, order[j])]);
                let sigma: Vec<R> = order
                    .iter()
                    .map(|&i| {
                        if values[i] > R::ZERO {
                            values[i].root()
                        } else {
                            R::ZERO
                        }
                    })
                    .collect();
                per_k_report.push(sigma.iter().map(|v| v.report()).collect::<Vec<_>>());
                // Back to the AO basis: C = S^(-1/2) (S^(1/2) C V).
                per_k.push((&reference.occupied[s][k] * rotation, sigma));
            }
            rotated.push(per_k);
            sigma_report.push(per_k_report);
        }
        let weights = |sigma: &[R]| sigma.iter().map(|v| v.report()).collect::<Vec<f64>>();
        // The cut per channel.
        let cut_of = |sigma: &[f64]| -> usize {
            match sigma.len() {
                0 => 0,
                1 => usize::from(sigma[0] * sigma[0] >= threshold),
                n => {
                    let gap = |c: usize| sigma[c - 1] - sigma.get(c).copied().unwrap_or(0.);
                    let tail = sigma[n - 1] * sigma[n - 1] >= threshold;
                    let last = if tail { n } else { n - 1 };
                    (1..=last).fold(1, |best, c| if gap(c) > gap(best) { c } else { best })
                }
            }
        };
        let mut counts = Vec::with_capacity(channels);
        for s in 0..channels {
            let per_k: Vec<usize> = (0..nk)
                .map(|k| match selection {
                    Selection::Auto => cut_of(&weights(&rotated[s][k].1)),
                    Selection::Orbitals(list) => list[s.min(list.len() - 1)],
                    Selection::Electrons(_) => 0,
                })
                .collect();
            counts.push(per_k);
        }
        if let Selection::Electrons(target) = selection {
            let per_spin = if channels == 1 { 2 } else { 1 };
            if target % per_spin != 0 && channels == 1 {
                return Err(invalid(format!(
                    "the electron count {target} of the active region cannot be met by whole \
                     orbitals of a closed-shell crystal"
                )));
            }
            if channels == 2 {
                return Err(invalid(
                    "a k-mesh electron count of A needs a closed-shell crystal: give \
                     spade_orbitals per spin channel for a collinear one",
                ));
            }
            for k in 0..nk {
                counts[0][k] = target / per_spin;
            }
        }
        if let Selection::Orbitals(list) = selection {
            if list.len() != channels && list.len() != 1 {
                return Err(invalid(format!(
                    "the orbital count of the active region needs one number per spin channel \
                     ({channels}), got {}",
                    list.len()
                )));
            }
        }
        let mut n_a = Vec::new();
        for (s, per_k) in counts.iter().enumerate() {
            if per_k.iter().any(|&c| c != per_k[0]) {
                return Err(mandacaru_math::Error::Unsupported(format!(
                    "the singular-value cut of the occupied states differs over the k mesh \
                     (orbitals of A per k point in spin channel {s}: {per_k:?}): a translation \
                     invariant partition needs one count; give spade_orbitals"
                )));
            }
            if per_k[0] > reference.counts[s] {
                return Err(invalid(format!(
                    "the orbital count {} of the active region exceeds the {} occupied bands",
                    per_k[0], reference.counts[s]
                )));
            }
            n_a.push(per_k[0]);
        }
        let mut gamma_a = Vec::new();
        let mut gamma_b = Vec::new();
        let mut gap = Vec::new();
        for s in 0..channels {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for k in 0..nk {
                let (c, _) = &rotated[s][k];
                let na = n_a[s];
                let (ca, cb) = (
                    c.columns(0, na).into_owned(),
                    c.columns(na, c.ncols() - na).into_owned(),
                );
                a.push(&ca * ca.adjoint());
                b.push(&cb * cb.adjoint());
            }
            let sigma = &sigma_report[s][0];
            let na = n_a[s];
            gap.push(if na == 0 {
                0.
            } else {
                sigma[na - 1] - sigma.get(na).copied().unwrap_or(0.)
            });
            gamma_a.push(a);
            gamma_b.push(b);
        }
        let n_b = (0..channels)
            .map(|s| reference.counts[s] - n_a[s])
            .collect();
        let (overlap_residual, sum_residual) =
            sum_and_orthogonality(crystal, reference, &gamma_a, &gamma_b);
        if n_a.iter().all(|&n| n == 0) {
            return Err(invalid(
                "the active region holds no occupied band: enlarge the active atoms",
            ));
        }
        Ok(Self {
            gamma_a,
            gamma_b,
            report: KPartitionReport {
                method: "spade",
                n_a,
                n_b,
                overlap_residual,
                sum_residual,
                singular_values: sigma_report,
                gap,
                functions: Vec::new(),
            },
        })
    }

    /// A partition by the Wannier functions `functions[s][n]` of each spin channel: their
    /// Bloch-gauge coefficients (`m x n_w` at every k, `S(k)`-orthonormal), centers (Bohr),
    /// spreads (Bohr^2) and the flags of the functions that belong to A.
    pub fn from_functions(
        crystal: &Crystal<R>,
        reference: &KReference<R>,
        gauge: &[Vec<Matrix<R>>],
        records: Vec<Vec<WannierRecord>>,
    ) -> Result<Self> {
        let (channels, nk) = (reference.channels, reference.points);
        let mut gamma_a = Vec::new();
        let mut gamma_b = Vec::new();
        for s in 0..channels {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for k in 0..nk {
                let c = &gauge[s][k];
                let (mut da, mut db) = (
                    Matrix::<R>::zeros(c.nrows(), c.nrows()),
                    Matrix::<R>::zeros(c.nrows(), c.nrows()),
                );
                for (n, record) in records[s].iter().enumerate() {
                    let column = c.column(n);
                    let outer = column * column.adjoint();
                    if record.active {
                        da += outer;
                    } else {
                        db += outer;
                    }
                }
                a.push(da);
                b.push(db);
            }
            gamma_a.push(a);
            gamma_b.push(b);
        }
        let n_a: Vec<usize> = records
            .iter()
            .map(|r| r.iter().filter(|w| w.active).count())
            .collect();
        let n_b = (0..channels).map(|s| records[s].len() - n_a[s]).collect();
        let (overlap_residual, sum_residual) =
            sum_and_orthogonality(crystal, reference, &gamma_a, &gamma_b);
        if n_a.iter().all(|&n| n == 0) {
            return Err(invalid(
                "no Wannier function is nearest to an active atom: enlarge the active atoms",
            ));
        }
        Ok(Self {
            gamma_a,
            gamma_b,
            report: KPartitionReport {
                method: "mlwf",
                n_a,
                n_b,
                overlap_residual,
                sum_residual,
                singular_values: Vec::new(),
                gap: Vec::new(),
                functions: records,
            },
        })
    }
}

/// How far (Hartree) above the highest occupied level of the whole crystal the projector pushes
/// an orbital of the environment at least.
const PROJECTOR_GAP: f64 = 0.5;

/// The embedding potential and the projector on the mesh, at the partition of a converged
/// crystal, with the energies of the three densities.
#[derive(Clone, Debug)]
pub struct KEmbedding<R: PeriodicReal> {
    pub partition: KPartition<R>,
    /// `v_emb^s(k)`, `P_B^s(k)` and `F^s(k)[gamma_A + gamma_B]`, `[channel][k]`.
    pub v_emb: Vec<Vec<Matrix<R>>>,
    pub p_b: Vec<Vec<Matrix<R>>>,
    pub projector: ProjectorKind,
    pub fock_total: Vec<Vec<Matrix<R>>>,
    /// `E[gamma_A + gamma_B]` and `E[gamma_A]`: total energies per cell (Hartree).
    pub energy_total: R,
    pub energy_a: R,
    pub reference_level: R,
    /// `max_k max |P_B(k) - P_B(k)^+|` and `max_k max |Tr-free residual|`: the Hermiticity of
    /// the projector over the mesh.
    pub hermiticity: f64,
}

/// The state of the embedded Kohn-Sham problem of A on the mesh.
#[derive(Clone, Debug)]
pub struct KEmbeddedState<R: PeriodicReal> {
    /// `gamma_A^emb,s(k)`, `[channel][k]`.
    pub density: Vec<Vec<Matrix<R>>>,
    pub converged: bool,
    pub iterations: usize,
    /// `E[gamma_A^emb] + E[gamma_A + gamma_B] - E[gamma_A] + sum_k w_k Tr[(gamma_A^emb - gamma_A) v_emb]`:
    /// the total energy per cell the embedded problem gives.
    pub energy: R,
    /// `Tr[P_B gamma_A^emb]` summed over the mesh: zero when A stays orthogonal to B.
    pub projector_residual: R,
}

impl<R: PeriodicReal + MolecularReal> KEmbedding<R>
where
    Complex<R>: Scalar,
{
    pub fn new(
        crystal: &Crystal<R>,
        reference: &KReference<R>,
        partition: KPartition<R>,
    ) -> Result<Self> {
        Self::new_with_projector(crystal, reference, partition, ProjectorKind::Huzinaga)
    }

    pub fn new_with_projector(
        crystal: &Crystal<R>,
        reference: &KReference<R>,
        partition: KPartition<R>,
        projector: ProjectorKind,
    ) -> Result<Self> {
        let (channels, nk) = (reference.channels, reference.points);
        let weight = spin_weight::<R>(channels);
        let scale = |m: &Matrix<R>| scaled(m, weight);
        let a: Vec<Matrix<R>> = (0..channels)
            .flat_map(|s| (0..nk).map(move |k| (s, k)))
            .map(|(s, k)| scale(&partition.gamma_a[s][k]))
            .collect();
        let total: Vec<Matrix<R>> = (0..channels)
            .flat_map(|s| (0..nk).map(move |k| (s, k)))
            .map(|(s, k)| scale(&(&partition.gamma_a[s][k] + &partition.gamma_b[s][k])))
            .collect();
        let whole = fock_mesh(crystal, &total)?;
        let alone = fock_mesh(crystal, &a)?;
        let split = |matrices: Vec<Matrix<R>>| -> Vec<Vec<Matrix<R>>> {
            let mut it = matrices.into_iter();
            (0..channels)
                .map(|_| (0..nk).map(|_| it.next().unwrap()).collect())
                .collect()
        };
        let fock_total = split(whole.matrices);
        let fock_a = split(alone.matrices);
        let mut v_emb = Vec::new();
        for s in 0..channels {
            v_emb.push(
                (0..nk)
                    .map(|k| hermitian_part(&(&fock_total[s][k] - &fock_a[s][k])))
                    .collect::<Vec<_>>(),
            );
        }
        // The level the projector measures from: above the highest occupied level of the crystal.
        let mut highest = R::constant(f64::MIN);
        for s in 0..channels {
            for k in 0..nk {
                let c = &reference.occupied[s][k];
                if c.ncols() == 0 {
                    continue;
                }
                let block = hermitian_part(&(c.adjoint() * &fock_total[s][k] * c));
                let (levels, _) = eigen(block)?;
                highest = levels.into_iter().fold(highest, |h, l| h.larger(l));
            }
        }
        let level = highest + R::constant(PROJECTOR_GAP);
        let mut p_b = Vec::new();
        let mut hermiticity = 0f64;
        for s in 0..channels {
            let mut per_k = Vec::with_capacity(nk);
            for k in 0..nk {
                let metric = &crystal.points[k].overlap;
                let p = build_projector(
                    projector,
                    &fock_total[s][k],
                    &partition.gamma_b[s][k],
                    metric,
                    level,
                );
                hermiticity = hermiticity.max(hermiticity_error(&p).report());
                per_k.push(hermitian_part(&p));
            }
            p_b.push(per_k);
        }
        Ok(Self {
            partition,
            v_emb,
            p_b,
            projector,
            fock_total,
            energy_total: whole.energy,
            energy_a: alone.energy,
            reference_level: level,
            hermiticity,
        })
    }

    /// `sum_k w_k Tr[x(k) y(k)]` over the spin channels with the spin weight.
    fn mesh_trace(&self, crystal: &Crystal<R>, x: &[Vec<Matrix<R>>], y: &[Vec<Matrix<R>>]) -> R {
        let weight = spin_weight::<R>(x.len());
        let mut sum = R::ZERO;
        for s in 0..x.len() {
            for k in 0..x[s].len() {
                sum += crystal.points[k].weight * trace_product(&x[s][k], &y[s][k]);
            }
        }
        sum * weight
    }

    /// `Tr[P_B gamma]` over the mesh.
    pub fn projector_trace(&self, crystal: &Crystal<R>, density: &[Vec<Matrix<R>>]) -> R {
        self.mesh_trace(crystal, &self.p_b, density)
    }

    /// The embedded Kohn-Sham problem of A: the Fock matrix of its own density plus `v_emb` and
    /// `P_B`, solved at every k from the embedded core guess (zero density) with the occupations
    /// of A's bands fixed per spin channel, by Pulay DIIS on the Fock matrices of the Lowdin
    /// frames. Stops when the commutator of the Fock matrix and the density, at every k, is below
    /// `tolerance`.
    pub fn solve(
        &self,
        crystal: &Crystal<R>,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<KEmbeddedState<R>> {
        let channels = self.partition.gamma_a.len();
        let nk = self.partition.gamma_a[0].len();
        let counts = &self.partition.report.n_a;
        let weight = spin_weight::<R>(channels);
        let tolerance = R::constant(tolerance).larger(raised_tolerance::<R>(0., 64));
        let m = crystal.m;
        let lowdin: Vec<&Matrix<R>> = crystal.points.iter().map(|p| &p.lowdin).collect();
        let mut density: Vec<Vec<Matrix<R>>> = vec![vec![Matrix::<R>::zeros(m, m); nk]; channels];
        let mut history: Vec<(Vec<Matrix<R>>, Vec<Matrix<R>>)> = Vec::new();
        let mut energy = R::ZERO;
        let mut converged = false;
        let mut iterations = 0;
        let mut previous_energy = R::constant(f64::MAX);
        for iteration in 0..max_iterations {
            iterations = iteration + 1;
            let scaled_density: Vec<Matrix<R>> = (0..channels)
                .flat_map(|s| (0..nk).map(move |k| (s, k)))
                .map(|(s, k)| scaled(&density[s][k], weight))
                .collect();
            let fock = fock_mesh(crystal, &scaled_density)?;
            // The embedded matrix in the Lowdin frame of each point.
            let mut frames: Vec<Matrix<R>> = Vec::with_capacity(channels * nk);
            let mut errors: Vec<Matrix<R>> = Vec::with_capacity(channels * nk);
            for s in 0..channels {
                for k in 0..nk {
                    let h = &fock.matrices[s * nk + k] + &self.v_emb[s][k] + &self.p_b[s][k];
                    let frame = hermitian_part(&(lowdin[k].adjoint() * h * lowdin[k]));
                    // The density in the Lowdin frame: L^-1 gamma L^-+ = L^+ S gamma S L.
                    let metric = &crystal.points[k].overlap;
                    let ortho = lowdin[k].adjoint() * metric * &density[s][k] * metric * lowdin[k];
                    errors.push(&frame * &ortho - &ortho * &frame);
                    frames.push(frame);
                }
            }
            // The energy of the density that built these matrices.
            if iteration > 0 {
                let correction = {
                    let delta: Vec<Vec<Matrix<R>>> = (0..channels)
                        .map(|s| {
                            (0..nk)
                                .map(|k| &density[s][k] - &self.partition.gamma_a[s][k])
                                .collect()
                        })
                        .collect();
                    self.mesh_trace(crystal, &self.v_emb, &delta)
                };
                energy = fock.energy
                    + self.energy_total
                    - self.energy_a
                    + correction
                    + self.projector_trace(crystal, &density);
                let residual = errors
                    .iter()
                    .flat_map(|e| e.iter())
                    .fold(R::ZERO, |x, v| x.larger(v.re.hyp(v.im)));
                if residual < tolerance && (energy - previous_energy).mag() < tolerance {
                    converged = true;
                    break;
                }
                previous_energy = energy;
            }
            // Pulay extrapolation of the Fock matrices.
            let combined = if iteration == 0 {
                frames
            } else {
                history.push((frames, errors));
                if history.len() > 8 {
                    history.remove(0);
                }
                diis(&history)?
            };
            for s in 0..channels {
                for k in 0..nk {
                    let (_, vectors) = eigen(combined[s * nk + k].clone())?;
                    let occupied = vectors.columns(0, counts[s]).into_owned();
                    let c = lowdin[k] * occupied;
                    density[s][k] = &c * c.adjoint();
                }
            }
        }
        // The projector residual of the final density.
        let projector_residual = self.projector_trace(crystal, &density);
        Ok(KEmbeddedState {
            density,
            converged,
            iterations,
            energy,
            projector_residual,
        })
    }

    /// The residual `Tr[gamma ...]` helper for tests: the largest entry of `[F, gamma]` in the
    /// Lowdin frame for the whole system's Fock matrix and the whole partition density.
    pub fn whole_commutator(&self, crystal: &Crystal<R>) -> f64 {
        let mut worst = 0f64;
        for s in 0..self.fock_total.len() {
            for k in 0..self.fock_total[s].len() {
                let metric = &crystal.points[k].overlap;
                let gamma = &self.partition.gamma_a[s][k] + &self.partition.gamma_b[s][k];
                let c = &self.fock_total[s][k] * &gamma * metric
                    - metric * &gamma * &self.fock_total[s][k];
                worst = c.iter().fold(worst, |x, v| x.max(v.re.hyp(v.im).report()));
            }
        }
        worst
    }
}

/// Pulay's extrapolation of the stored Fock matrices: the combination of the history that
/// minimizes the norm of the combined commutators, constrained to weights that sum to one.
fn diis<R: PeriodicReal + MolecularReal>(
    history: &[(Vec<Matrix<R>>, Vec<Matrix<R>>)],
) -> Result<Vec<Matrix<R>>>
where
    Complex<R>: Scalar,
{
    let n = history.len();
    let dot = |a: &[Matrix<R>], b: &[Matrix<R>]| -> R {
        a.iter()
            .zip(b)
            .fold(R::ZERO, |s, (x, y)| s + trace_product(&x.adjoint(), y))
    };
    let mut b = DMatrix::<R>::zeros(n + 1, n + 1);
    for i in 0..n {
        for j in 0..n {
            b[(i, j)] = dot(&history[i].1, &history[j].1);
        }
        b[(i, n)] = -R::ONE;
        b[(n, i)] = -R::ONE;
    }
    let mut rhs = nalgebra::DVector::<R>::zeros(n + 1);
    rhs[n] = -R::ONE;
    let weights = match b.clone().lu().solve(&rhs) {
        Some(w) if w.iter().all(|v| v.is_finite_value()) => w,
        // A singular system (the history has converged): the last matrices alone.
        _ => {
            let mut w = nalgebra::DVector::<R>::zeros(n + 1);
            w[n - 1] = R::ONE;
            w
        }
    };
    let size = history[0].0.len();
    let mut out: Vec<Matrix<R>> = history[0]
        .0
        .iter()
        .map(|m| Matrix::<R>::zeros(m.nrows(), m.ncols()))
        .collect();
    for (i, (frames, _)) in history.iter().enumerate() {
        for index in 0..size {
            out[index] += &frames[index] * Complex::new(weights[i], R::ZERO);
        }
    }
    Ok(out)
}

impl<R: MolecularReal> crate::MolecularIntegrals<R> {
    /// The orthonormal-frame orbitals of the supercell of a PAW-LCAO k mesh that are the
    /// functions of cell `origin` of the Bloch-gauge functions `gauge[i]` (atomic-orbital
    /// coefficients `m x n` of the crystal at the fractional point `points[i]`, in the crystal's
    /// complex harmonics): `a_(R mu) = N^(-1) sum_k e^(2 pi i k.(R - origin)) [U^H c(k)]_mu`,
    /// the inverse of the folding that carries a supercell matrix to the mesh
    /// ([`crate::periodic::paw`]), `U` the real harmonics. The functions are real up to one phase
    /// each (the system is time-reversal invariant); a residual imaginary part above `1e-6` is
    /// refused. The mesh must hold every point of the supercell's mesh.
    pub fn bloch_functions(
        &self,
        points: &[[f64; 3]],
        gauge: &[DMatrix<mandacaru_math::C64>],
        origin: [usize; 3],
    ) -> Result<DMatrix<R>> {
        use mandacaru_math::C64;
        let source = self.paw_supercell.as_ref().ok_or_else(|| {
            invalid("Bloch-gauge functions are placed in the supercell of a PAW-LCAO k mesh")
        })?;
        let mesh = source.mesh;
        let cells: usize = mesh.iter().product();
        if points.len() != gauge.len() || points.len() != cells {
            return Err(invalid(
                "one Bloch-gauge block per point of the supercell's mesh is needed",
            ));
        }
        let size = self.m();
        let m = size / cells;
        let description = source.setup.description.as_ref().ok_or_else(|| {
            invalid("the PAW-LCAO supercell needs the description of the crystal's basis")
        })?;
        let harmonics = crate::periodic::paw::real_harmonics(description, m)?;
        let n = gauge[0].ncols();
        let mut a = DMatrix::<C64>::zeros(size, n);
        let mut index = 0;
        for i in 0..mesh[0] {
            for j in 0..mesh[1] {
                for l in 0..mesh[2] {
                    let cell = [i, j, l];
                    for (point, block) in points.iter().zip(gauge) {
                        if block.shape() != (m, n) {
                            return Err(invalid("the Bloch-gauge blocks must all be m x n"));
                        }
                        let shift: f64 = (0..3)
                            .map(|x| point[x] * (cell[x] as f64 - origin[x] as f64))
                            .sum();
                        let phase =
                            C64::from_polar(1. / cells as f64, 2. * std::f64::consts::PI * shift);
                        let real_rows = harmonics.adjoint() * block;
                        for mu in 0..m {
                            for f in 0..n {
                                a[(index * m + mu, f)] += phase * real_rows[(mu, f)];
                            }
                        }
                    }
                    index += 1;
                }
            }
        }
        // One phase per function makes it real.
        let mut real = DMatrix::<R>::zeros(size, n);
        for f in 0..n {
            let square: C64 = (0..size).map(|r| a[(r, f)] * a[(r, f)]).sum();
            let turn = C64::from_polar(1., -0.5 * square.arg());
            let norm: f64 = (0..size).map(|r| a[(r, f)].norm_sqr()).sum::<f64>().sqrt();
            let imaginary = (0..size)
                .map(|r| (a[(r, f)] * turn).im.abs())
                .fold(0f64, f64::max);
            if imaginary > 1e-6 * norm.max(1.) {
                return Err(invalid(format!(
                    "the Wannier function {f} is not real after a global phase (imaginary part \
                     {imaginary:e}): the mesh functions do not carry the supercell's time-reversal \
                     symmetry"
                )));
            }
            for r in 0..size {
                real[(r, f)] = R::constant((a[(r, f)] * turn).re);
            }
        }
        // To the orthonormal frame, S^(1/2) a.
        let overlap = DMatrix::<R>::from_row_slice(size, size, self.overlap.as_slice());
        let (values, vectors) = mandacaru_math::linalg::real_eigen(overlap)?;
        let root = &vectors
            * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                size,
                values.iter().map(|v| v.root()),
            ))
            * vectors.transpose();
        Ok(root * real)
    }
}

/// The Wannier functions of channel `channel` with their center, spread and the atom they sit
/// nearest to (the images of the cell within two translations included); a function is active
/// when that atom is one of `active_atoms`.
pub fn classify_wannier<Q: PeriodicReal>(
    wannier: &mandacaru_periodic::wannier::setup::Wannier<Q>,
    channel: usize,
    active_atoms: &[usize],
) -> Result<Vec<WannierRecord>> {
    let atoms = &wannier.setup.centers;
    if active_atoms.is_empty() || active_atoms.iter().any(|&a| a >= atoms.len()) {
        return Err(invalid(format!(
            "the active atoms must be a nonempty list of indices below {}",
            atoms.len()
        )));
    }
    let lattice = mandacaru_periodic::wannier::sampling::lattice(&wannier.crystal.grid);
    let channel = wannier
        .channels
        .get(channel)
        .ok_or_else(|| invalid("the Wannier localization has no such spin channel"))?;
    let centers: Vec<[f64; 3]> = channel
        .localized
        .spread
        .centers
        .as_slice()
        .iter()
        .map(|c| c.map(|v| v.report()))
        .collect();
    let spreads: Vec<f64> = channel
        .localized
        .spread
        .spreads()
        .iter()
        .map(|v| v.report())
        .collect();
    let mut list = Vec::new();
    for (n, center) in centers.iter().enumerate() {
        let mut best = (f64::INFINITY, 0usize);
        for (atom, position) in atoms.iter().enumerate() {
            for i in -2i32..=2 {
                for j in -2i32..=2 {
                    for l in -2i32..=2 {
                        let shift = lattice
                            * nalgebra::Vector3::new(f64::from(i), f64::from(j), f64::from(l));
                        let d = (nalgebra::Vector3::from(*center)
                            - nalgebra::Vector3::from(*position)
                            - shift)
                            .norm();
                        if d < best.0 {
                            best = (d, atom);
                        }
                    }
                }
            }
        }
        list.push(WannierRecord {
            center: *center,
            spread: spreads[n],
            distance: best.0,
            atom: best.1,
            active: active_atoms.contains(&best.1),
        });
    }
    Ok(list)
}

/// The crystal's own band-by-function gauge of channel `channel` in the atomic-orbital basis,
/// `C(k) U(k)`, per k point: the product is formed in the scalar `Q` of the Wannier calculation
/// and each value is widened exactly to float64 (the interface of the embedding's gauge).
fn atomic_gauge<Q: PeriodicReal>(
    wannier: &mandacaru_periodic::wannier::setup::Wannier<Q>,
    channel: usize,
) -> Vec<Matrix<f64>> {
    let c = &wannier.channels[channel];
    c.frames
        .iter()
        .zip(&c.localized.gauge)
        .map(|(frame, gauge)| {
            (&frame.coefficients * gauge).map(|z| Complex::new(z.re.report(), z.im.report()))
        })
        .collect()
}

/// The functions of `records` marked active, in the Bloch gauge at each k point of `crystal`:
/// the fractional points and, at each, the atomic-orbital coefficients of those functions.
pub fn active_gauge<Q: PeriodicReal>(
    crystal: &Crystal<Q>,
    wannier: &mandacaru_periodic::wannier::setup::Wannier<Q>,
    channel: usize,
    records: &[WannierRecord],
) -> (Vec<[f64; 3]>, Vec<DMatrix<mandacaru_math::C64>>) {
    let kept: Vec<usize> = records
        .iter()
        .enumerate()
        .filter(|(_, f)| f.active)
        .map(|(n, _)| n)
        .collect();
    let mut points = Vec::new();
    let mut gauge = Vec::new();
    for (k, all) in atomic_gauge(wannier, channel).iter().enumerate() {
        points.push(crystal.points[k].fractional);
        gauge.push(DMatrix::from_fn(all.nrows(), kept.len(), |i, j| {
            all[(i, kept[j])]
        }));
    }
    (points, gauge)
}

/// The `alpha.ncols() - beta.ncols()` directions of the alpha functions that the beta functions
/// do not span, as orthonormal columns: the singly occupied functions of A in a restricted
/// open-shell reference, whose doubly occupied ones are the beta functions. Refused when the
/// beta functions are not (nearly) a part of the alpha ones.
fn singly_candidates<R: MolecularReal>(
    alpha: &DMatrix<R>,
    beta: &DMatrix<R>,
) -> Result<DMatrix<R>> {
    let extra = alpha.ncols().checked_sub(beta.ncols()).ok_or_else(|| {
        invalid("A holds more beta than alpha functions: not a restricted open-shell partition")
    })?;
    if extra == 0 {
        return Ok(DMatrix::zeros(alpha.nrows(), 0));
    }
    let residual = alpha - beta * (beta.transpose() * alpha);
    let (values, vectors) = mandacaru_math::linalg::real_eigen(residual.transpose() * &residual)?;
    let n = alpha.ncols();
    let floor = R::constant(0.25);
    if values[n - extra] < floor {
        return Err(invalid(format!(
            "the alpha functions of A contain the beta ones only partly (the weakest singly \
             occupied direction keeps {:.3} of its norm): the spin channels localize differently",
            values[n - extra].report()
        )));
    }
    let top = DMatrix::from_fn(n, extra, |i, j| {
        vectors[(i, n - extra + j)] / values[n - extra + j].root()
    });
    Ok(residual * top)
}

impl<R: PeriodicReal + MolecularReal> KPartition<R>
where
    Complex<R>: Scalar,
{
    /// Maximally localized Wannier functions as the partition: `wannier` localized the occupied
    /// bands (one function per occupied band and spin channel, all of them: the group is
    /// isolated, no disentanglement) on the full mesh of `crystal`; a function belongs to A when
    /// its center is nearer to an atom of `active_atoms` than to any other atom of the lattice
    /// (the images of the cell included). The Bloch-gauge functions `C(k) U(k)` rebuild
    /// `gamma_A(k)` and `gamma_B(k)`; the centers and spreads are in the report. The periodic
    /// engine reports a Wannier localization in float64 also when it ran in float32; the gauge is
    /// narrowed to `R` once here.
    pub fn mlwf<Q: PeriodicReal>(
        crystal: &Crystal<R>,
        reference: &KReference<R>,
        wannier: &mandacaru_periodic::wannier::setup::Wannier<Q>,
        active_atoms: &[usize],
    ) -> Result<Self> {
        let (channels, nk) = (reference.channels, reference.points);
        if wannier.channels.len() != channels {
            return Err(invalid(
                "the Wannier localization and the crystal disagree on the spin channels",
            ));
        }
        let mut gauge = Vec::new();
        let mut records = Vec::new();
        for (s, channel) in wannier.channels.iter().enumerate() {
            if channel.frames.len() != nk || channel.localized.gauge.len() != nk {
                return Err(invalid(
                    "the Wannier localization is not on the full mesh of the crystal",
                ));
            }
            if channel.localized.gauge[0].ncols() != reference.counts[s]
                || channel.localized.gauge[0].nrows() != reference.counts[s]
            {
                return Err(invalid(format!(
                    "the embedding takes one Wannier function per occupied band: {} occupied \
                     bands, {} functions on {} bands",
                    reference.counts[s],
                    channel.localized.gauge[0].ncols(),
                    channel.localized.gauge[0].nrows()
                )));
            }
            let mut per_k = Vec::with_capacity(nk);
            for (k, wide) in atomic_gauge(wannier, s).iter().enumerate() {
                let frame = &channel.frames[k];
                let mismatch = (0..3)
                    .map(|x| (frame.fractional[x] - crystal.points[k].fractional[x]).abs())
                    .fold(0f64, f64::max);
                if mismatch > 1e-9 {
                    return Err(invalid(
                        "the Wannier frames are not at the k points of the crystal, in order",
                    ));
                }
                per_k.push(Matrix::<R>::from_fn(wide.nrows(), wide.ncols(), |i, j| {
                    Complex::new(R::constant(wide[(i, j)].re), R::constant(wide[(i, j)].im))
                }));
            }
            gauge.push(per_k);
            records.push(classify_wannier(wannier, s, active_atoms)?);
        }
        Self::from_functions(crystal, reference, &gauge, records)
    }
}

impl<R: MolecularReal + mandacaru_periodic::solver::Solvable> crate::MolecularIntegrals<R>
where
    Complex<R>: Scalar,
{
    /// The embedding of the PAW-LCAO supercell of a Gamma-centered k mesh whose A is the
    /// maximally localized Wannier functions of `spec.wannier` that sit on the active atoms (home
    /// cell). The crystal of the mesh is solved in the precision of the calculation (spin
    /// polarized from the moments of the supercell's own state for an unrestricted or restricted
    /// open-shell reference), each spin channel is localized with its own gauge (starting
    /// functions per channel, and the energy windows of the request disentangle a channel whose
    /// outer window holds more than its occupied bands), the functions are partitioned by the
    /// center-to-atom distance, and the home cell's functions of A are placed in the supercell
    /// ([`Self::bloch_functions`]). Functions that do not lie exactly in the occupied space of
    /// the reference (a disentangled subspace, a restricted open shell whose shells are not a
    /// spin channel's occupied space) are projected onto it and orthonormalized; the smallest
    /// singular value of that projection is reported. Returns the embedding and the record of the
    /// Wannier functions as JSON.
    pub fn embed_mlwf(
        &self,
        state: &crate::MeanField<R>,
        reference: &super::Reference<R>,
        spec: &super::EmbeddingSpec,
        _scf: &crate::ScfOptions,
    ) -> Result<(super::Embedding<R>, serde_json::Value)> {
        use mandacaru_math::Error::Unsupported;
        use mandacaru_periodic::wannier::{setup::Wannier, Options as WannierOptions};
        use serde_json::{json, Value};
        use std::sync::Arc;
        let _ = state;
        let source = self.paw_supercell.as_ref().ok_or_else(|| {
            Unsupported(
                "the embedding localizer \"mlwf\" localizes the Bloch states of a PAW-LCAO k \
                 mesh: it needs a periodic calculation with kpts (the supercell of the mesh)"
                    .into(),
            )
        })?;
        let super::Region::Atoms(atoms) = &spec.options.region else {
            return Err(invalid(
                "the embedding localizer \"mlwf\" takes active_atoms (the atoms of the home cell)",
            ));
        };
        let in_cell = source.setup.centers.len();
        if atoms.iter().any(|&a| a >= in_cell) {
            return Err(invalid(format!(
                "with \"mlwf\" the active atoms are those of the home cell, indices below {in_cell}"
            )));
        }
        let mesh = source.mesh;
        let cells: usize = mesh.iter().product();
        let polarized = reference.kind != super::SpinKind::Restricted;
        let channels = if polarized { 2 } else { 1 };
        let names: Vec<&str> = if polarized {
            vec!["alpha", "beta"]
        } else {
            vec!["both"]
        };
        let counts: Vec<usize> = (0..channels)
            .map(|s| {
                let n = reference.particles[s];
                if n % cells != 0 {
                    Err(invalid(format!(
                        "the {n} {} electrons of the supercell are not a whole number per cell \
                         of its {cells}-cell mesh",
                        names[s]
                    )))
                } else {
                    Ok(n / cells)
                }
            })
            .collect::<Result<_>>()?;
        let request = spec
            .wannier
            .as_ref()
            .ok_or_else(|| invalid("the wannier request is missing"))?;
        let centers: Vec<Value> = if polarized {
            ["alpha", "beta"]
                .iter()
                .map(|key| {
                    request.get(key).cloned().ok_or_else(|| {
                        invalid(
                            "an unrestricted or restricted open-shell reference takes \
                             \"wannier\": {\"alpha\": {\"centers\": ...}, \"beta\": {\"centers\": ...}}",
                        )
                    })
                })
                .collect::<Result<_>>()?
        } else {
            vec![request
                .get("centers")
                .map(|c| json!({"centers": c}))
                .ok_or_else(|| {
                    invalid(
                        "a restricted reference takes \"wannier\": {\"centers\": [[x, y, z], ...]}",
                    )
                })?]
        };
        // The moments the crystal starts from: the spin populations of the supercell's own state
        // on the atoms of the home cell.
        let moments = if polarized {
            let frame = super::LocalizationFrame::from_integrals(self);
            let mut moment = vec![R::ZERO; in_cell];
            for shell in &reference.shells {
                for (spin, sign) in [(0usize, R::ONE), (1, -R::ONE)] {
                    if !shell.spins[spin] {
                        continue;
                    }
                    for mu in 0..shell.orbitals.nrows() {
                        let atom = frame.atoms[mu];
                        if atom < in_cell {
                            let weight = (0..shell.orbitals.ncols()).fold(R::ZERO, |sum, i| {
                                sum + shell.orbitals[(mu, i)] * shell.orbitals[(mu, i)]
                            });
                            moment[atom] += sign * weight;
                        }
                    }
                }
            }
            Some(moment.iter().map(|m| m.report()).collect::<Vec<f64>>())
        } else {
            None
        };
        let narrow = std::mem::size_of::<R>() == 4;
        let mut setup = mandacaru_periodic::fock_at::mesh_setup(
            &self.context,
            &source.setup,
            mesh,
            &spec.xc,
            moments.as_deref(),
        )?;
        if narrow {
            setup.precision = mandacaru_math::storage::Precision::Float32;
        }
        let crystal = Arc::new(setup.build_in::<R>(&self.context)?);
        if crystal.spins != channels {
            return Err(invalid(format!(
                "the crystal of the mesh has {} spin channels, the reference {channels}",
                crystal.spins
            )));
        }
        let setup = Arc::new(setup);
        let solver = if narrow {
            mandacaru_periodic::solver::Options {
                width: 1e-3,
                ..Default::default()
            }
        } else {
            mandacaru_periodic::solver::Options {
                tolerance: 1e-10,
                density_tolerance: 1e-8,
                width: 1e-3,
                ..Default::default()
            }
        };
        let result = Arc::new(crystal.solve(&solver)?);
        if !result.converged {
            return Err(invalid(
                "the Kohn-Sham crystal of the k mesh did not converge",
            ));
        }
        let nk = crystal.points.len();
        let windows = request.get("windows").filter(|w| w.is_object());
        let window = |key: &str| -> Option<[f64; 2]> {
            let pair = windows?.get(key)?.as_array()?;
            Some([
                pair.first()?.as_f64()? * mandacaru_math::units::EV_TO_HARTREE,
                pair.get(1)?.as_f64()? * mandacaru_math::units::EV_TO_HARTREE,
            ])
        };
        let (outer, frozen) = (window("outer"), window("frozen"));
        let mut skipped: Vec<Option<&str>> = vec![None; channels];
        let mut requests = Vec::new();
        for s in 0..channels {
            let list = centers[s]["centers"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            if list.len() != counts[s] {
                return Err(invalid(format!(
                    "the {} channel has {} occupied bands per cell but {} starting centers",
                    names[s],
                    counts[s],
                    list.len()
                )));
            }
            let mut one = json!({"guess": {"centers": list}});
            if let Some([lo, hi]) = outer {
                // A window that holds exactly the occupied bands at every k has nothing to
                // disentangle: the route is the one without windows.
                let occupied = counts[s];
                let exact = (0..nk).all(|k| {
                    let e = &result.eigenvalues[s * nk + k];
                    e.len() > occupied
                        && e[0].report() >= lo
                        && e[occupied - 1].report() <= hi
                        && e[occupied].report() > hi
                });
                if exact {
                    skipped[s] = Some("none: the outer window holds exactly the occupied bands");
                } else {
                    one["windows"] = json!({"outer": [lo, hi], "frozen": frozen});
                }
            }
            requests.push(one);
        }
        let disentangled = requests.iter().any(|r| r.get("windows").is_some());
        let localized = Wannier::<R>::build(
            Arc::clone(&crystal),
            Arc::clone(&result),
            setup,
            &json!({"size": mesh, "spin_channels": requests}).to_string(),
            &WannierOptions::default(),
        )?;
        let mut records = Vec::new();
        let mut candidates = Vec::new();
        for s in 0..channels {
            let list = classify_wannier(&localized, s, atoms)?;
            let (points, gauge) = active_gauge(&crystal, &localized, s, &list);
            let active = list.iter().filter(|f| f.active).count();
            candidates.push(if active == 0 {
                DMatrix::zeros(self.m(), 0)
            } else {
                self.bloch_functions(&points, &gauge, [0, 0, 0])?
            });
            records.push(list);
        }
        let shell_candidates: Vec<DMatrix<R>> = match reference.kind {
            super::SpinKind::Restricted => vec![candidates[0].clone()],
            super::SpinKind::Unrestricted => candidates.clone(),
            super::SpinKind::RestrictedOpenShell => {
                let mut shells = vec![candidates[1].clone()];
                if reference.shells.len() > 1 {
                    shells.push(singly_candidates(&candidates[0], &candidates[1])?);
                }
                shells
            }
        };
        let (projected, sigma) = super::Partition::project_active(reference, &shell_candidates)?;
        let project = disentangled || reference.kind == super::SpinKind::RestrictedOpenShell;
        let active_orbitals = if project {
            &projected
        } else {
            &shell_candidates
        };
        let embedding = self.embed_active_with_projector(
            reference,
            super::Region::Atoms(atoms.clone()),
            active_orbitals,
            "mlwf",
            spec.options.projector,
        )?;
        let spin_channels: Vec<Value> = (0..channels)
            .map(|s| {
                let functions: Vec<Value> = records[s]
                    .iter()
                    .map(|f| {
                        json!({
                            "center_bohr": f.center, "spread_bohr2": f.spread,
                            "distance_to_atom_bohr": f.distance, "nearest_atom": f.atom,
                            "active": f.active,
                        })
                    })
                    .collect();
                let channel = &localized.channels[s];
                let windowed = requests[s].get("windows").is_some();
                json!({
                    "spin": names[s],
                    "bands_per_cell": counts[s],
                    "functions": functions,
                    "electrons_active_per_cell": records[s].iter().filter(|f| f.active).count()
                        * if polarized { 1 } else { 2 },
                    "disentanglement": if windowed {
                        json!({"omega_i": channel.disentanglement,
                               "converged": channel.disentanglement_converged})
                    } else {
                        json!({"omega_i": [], "skipped": skipped[s].unwrap_or("none: no windows requested")})
                    },
                })
            })
            .collect();
        let record = json!({
            "mesh": mesh,
            "spin_channels": spin_channels,
            "projection_min_singular_value": sigma,
            "projected": project,
        });
        Ok((embedding, record))
    }
}
