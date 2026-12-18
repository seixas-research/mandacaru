//! The partition of a converged Kohn-Sham state into the active subsystem A and the
//! environment B.
//!
//! The occupied orbitals of the state are grouped into [`Shell`]s (a set of orbitals and the
//! spins that hold them): one shell for a restricted state, one per spin for an unrestricted one,
//! the doubly and the singly occupied manifolds for a restricted open-shell one. Each shell is
//! localized apart, so a doubly occupied orbital has one assignment for both spins. A localized
//! orbital belongs to A when its population on the active region reaches the threshold, and
//! `gamma_A^s`, `gamma_B^s` are the sums of the projectors of the orbitals of each side.
use super::localize::{LocalizationFrame, Localizer};
use super::operators::{trace_product, Matrix};
use crate::real::MolecularReal;
use crate::{invalid, MeanField};
use mandacaru_math::{raised_tolerance, Result};
use mandacaru_models::spin::SpinRep;
use nalgebra::DMatrix;
use num_complex::Complex;

/// A set of occupied orbitals that are localized together: orthonormal columns over the rows of
/// the orthonormal frame, and the spins (alpha, beta) that hold every one of them.
#[derive(Clone, Debug)]
pub struct Shell<R: MolecularReal> {
    pub name: &'static str,
    pub orbitals: DMatrix<R>,
    pub spins: [bool; 2],
}

/// How the spin of a state is represented: what the embedded problem of A must be solved with
/// for the embedding to return the whole system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinKind {
    /// One orbital set, every matrix per spin (`channels` 1).
    Restricted,
    /// An alpha and a beta orbital set.
    Unrestricted,
    /// One orbital set with doubly and singly occupied orbitals (`channels` 2).
    RestrictedOpenShell,
}

/// The occupied manifolds of a converged state, ready to partition.
#[derive(Clone, Debug)]
pub struct Reference<R: MolecularReal> {
    pub kind: SpinKind,
    /// The functional of the state: the environment's, and the one the embedded density is
    /// evaluated with.
    pub functional: String,
    /// 1 for a spin-restricted state (every matrix is per spin, alpha equal to beta), 2 for a
    /// collinear one (alpha, then beta).
    pub channels: usize,
    pub particles: [usize; 2],
    pub shells: Vec<Shell<R>>,
}

/// The real part of the first `n` columns of `c`, refusing a complex orbital.
pub(crate) fn real_columns<R: MolecularReal>(
    c: &Matrix<R>,
    n: usize,
    what: &str,
) -> Result<DMatrix<R>> {
    let tolerance = raised_tolerance::<R>(1e-8, 4096);
    let mut out = DMatrix::zeros(c.nrows(), n);
    for j in 0..n {
        for i in 0..c.nrows() {
            let v = c[(i, j)];
            if v.im.mag() > tolerance {
                return Err(mandacaru_math::Error::Unsupported(format!(
                    "{what} has complex orbitals (imaginary part {:e}): the embedding localizes \
                     real orbitals; the complex (Bloch, k-point) localization is the periodic \
                     stage 2 of the embedding and is not written",
                    v.im.report()
                )));
            }
            out[(i, j)] = v.re;
        }
    }
    Ok(out)
}

impl<R: MolecularReal> Reference<R> {
    /// The manifolds of a converged restricted or unrestricted Kohn-Sham state. A state with
    /// fractional occupations (an ensemble), a Hartree-Fock state and a spinor state are refused.
    pub fn from_mean_field(state: &MeanField<R>) -> Result<Self> {
        let functional = state.functional.clone().ok_or_else(|| {
            mandacaru_math::Error::Unsupported(
                "embedding needs a Kohn-Sham state: the environment is described by a density \
                 functional"
                    .into(),
            )
        })?;
        if !state.converged {
            return Err(invalid("embedding needs a converged Kohn-Sham state"));
        }
        state.require_determinant("projection-based embedding")?;
        let [na, nb] = state.particles;
        match state.method {
            SpinRep::Restricted => Ok(Self {
                kind: SpinKind::Restricted,
                functional,
                channels: 1,
                particles: state.particles,
                shells: vec![Shell {
                    name: "doubly occupied",
                    orbitals: real_columns(&state.coefficients[0], na, "the Kohn-Sham state")?,
                    spins: [true, true],
                }],
            }),
            SpinRep::Unrestricted => Ok(Self {
                kind: SpinKind::Unrestricted,
                functional,
                channels: 2,
                particles: state.particles,
                shells: vec![
                    Shell {
                        name: "alpha",
                        orbitals: real_columns(&state.coefficients[0], na, "the Kohn-Sham state")?,
                        spins: [true, false],
                    },
                    Shell {
                        name: "beta",
                        orbitals: real_columns(&state.coefficients[1], nb, "the Kohn-Sham state")?,
                        spins: [false, true],
                    },
                ],
            }),
            SpinRep::Spinor => Err(mandacaru_math::Error::Unsupported(
                "embedding a spinor (generalized) Kohn-Sham state is not available: the partition \
                 is collinear"
                    .into(),
            )),
        }
    }
}

impl<R: MolecularReal> Reference<R> {
    /// The manifolds of a converged restricted open-shell Kohn-Sham state: the doubly occupied
    /// orbitals (both spins) and the singly occupied ones (alpha).
    pub fn from_roks(state: &crate::roks::RoksState<R>) -> Result<Self> {
        if !state.converged {
            return Err(invalid("embedding needs a converged Kohn-Sham state"));
        }
        let [nd, ns] = state.counts;
        let mut shells = vec![Shell {
            name: "doubly occupied",
            orbitals: real_columns(&state.coefficients, nd, "the Kohn-Sham state")?,
            spins: [true, true],
        }];
        if ns > 0 {
            let all = real_columns(&state.coefficients, nd + ns, "the Kohn-Sham state")?;
            shells.push(Shell {
                name: "singly occupied",
                orbitals: all.columns(nd, ns).into_owned(),
                spins: [true, false],
            });
        }
        Ok(Self {
            kind: SpinKind::RestrictedOpenShell,
            functional: state.functional.clone(),
            channels: 2,
            particles: state.particles(),
            shells,
        })
    }
}

/// Where the active subsystem sits.
#[derive(Clone, Debug)]
pub enum Region {
    /// Atoms by index in the geometry of the integrals.
    Atoms(Vec<usize>),
    /// Basis functions by index (rows of the orthonormal frame): the Lowdin weight of an orbital
    /// on them decides.
    BasisFunctions(Vec<usize>),
}

impl Region {
    /// The rows of the orthonormal frame that belong to the region.
    pub fn rows<R: MolecularReal>(&self, frame: &LocalizationFrame<R>) -> Result<Vec<bool>> {
        let m = frame.atoms.len();
        match self {
            Region::Atoms(atoms) => {
                check_indices(atoms, frame.n_atoms, "active atom")?;
                Ok((0..m).map(|mu| atoms.contains(&frame.atoms[mu])).collect())
            }
            Region::BasisFunctions(rows) => {
                check_indices(rows, m, "active basis function")?;
                Ok((0..m).map(|mu| rows.contains(&mu)).collect())
            }
        }
    }
}

/// How the localized orbitals of a shell are cut into A and B.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Selection {
    /// The localizer's own rule: a population threshold for Pipek-Mezey, the largest gap of the
    /// singular values for SPADE.
    Auto,
    /// SPADE: the `n` orbitals of the largest singular values of each shell (one count per
    /// shell, in the order of the shells) are A's.
    Orbitals(Vec<usize>),
    /// SPADE: the orbitals of the largest singular values over all the shells, until A holds `n`
    /// electrons (a doubly occupied orbital counts two, an orbital of one spin one).
    Electrons(usize),
}

/// How one shell was cut: the singular values, the rule and the gap at the cut.
#[derive(Clone, Debug)]
pub struct SelectionRecord {
    pub shell: &'static str,
    /// `"gap"`, `"orbitals"`, `"electrons"` or `"threshold"` (a shell of one orbital has no gap).
    pub rule: &'static str,
    pub singular_values: Vec<f64>,
    /// Orbitals of A in this shell.
    pub active: usize,
    /// `sigma_active - sigma_(active+1)` (the last one against zero); zero when no orbital is A's.
    pub gap: f64,
}

/// The gap `sigma[count - 1] - sigma[count]` (the last orbital against zero) at a cut.
fn gap_at(sigma: &[f64], count: usize) -> f64 {
    if count == 0 {
        return 0.;
    }
    sigma[count - 1] - sigma.get(count).copied().unwrap_or(0.)
}

/// The number of orbitals of the largest gap of the descending `sigma` (the first one on a tie).
/// The cuts are the interior ones, between two orbitals; the cut after the last orbital (no
/// orbital left to B) is a candidate only when that orbital has at least `threshold` of its
/// weight on the region (`sigma^2 >= threshold`): otherwise a small smallest singular value
/// would outrank every real gap and hand the whole shell to A.
fn largest_gap(sigma: &[f64], threshold: f64) -> usize {
    let last = sigma.len();
    let tail_allowed = sigma[last - 1] * sigma[last - 1] >= threshold;
    let mut best = 1;
    for count in 2..=(if tail_allowed { last } else { last - 1 }) {
        if gap_at(sigma, count) > gap_at(sigma, best) {
            best = count;
        }
    }
    best
}

/// One shell after localization.
#[derive(Clone, Debug)]
pub struct LocalizedShell<R: MolecularReal> {
    pub name: &'static str,
    pub spins: [bool; 2],
    pub orbitals: DMatrix<R>,
    /// Population of each localized orbital on each atom (`n x n_atoms`).
    pub populations: DMatrix<R>,
    /// The weight of each localized orbital on the active region.
    pub active_weight: Vec<R>,
    pub active: Vec<bool>,
    pub sweeps: usize,
    pub converged: bool,
}

/// One row of the table of assigned orbitals.
#[derive(Clone, Debug)]
pub struct OrbitalRecord {
    pub shell: &'static str,
    pub index: usize,
    pub active_weight: f64,
    pub active: bool,
    /// The atom carrying most of the orbital.
    pub dominant_atom: usize,
}

/// What the partition reports.
#[derive(Clone, Debug)]
pub struct PartitionReport {
    pub localizer: &'static str,
    pub threshold: f64,
    /// Electrons of A per spin `[alpha, beta]`.
    pub n_a: [usize; 2],
    /// Electrons of B per spin.
    pub n_b: [usize; 2],
    /// `S_z` of A, of B and of the whole system: half the alpha minus beta count.
    pub sz_a: f64,
    pub sz_b: f64,
    pub sz_total: f64,
    /// The largest entry of `gamma_A^s S gamma_B^s` per spin channel (zero: A and B are
    /// orthogonal).
    pub overlap_residual: Vec<f64>,
    /// Orbitals whose active weight lies within 0.2 of the threshold: a partition that cuts a
    /// bond is worth a second look.
    pub ambiguous: usize,
    pub orbitals: Vec<OrbitalRecord>,
    pub all_converged: bool,
    /// How each shell was cut, for a localizer that ranks its orbitals by singular value.
    pub selections: Vec<SelectionRecord>,
}

/// The partition: localized shells, the two densities per channel and the report.
#[derive(Clone, Debug)]
pub struct Partition<R: MolecularReal> {
    pub channels: usize,
    pub shells: Vec<LocalizedShell<R>>,
    pub gamma_a: Vec<Matrix<R>>,
    pub gamma_b: Vec<Matrix<R>>,
    /// The rows of the orthonormal frame that belong to the active region.
    pub region_rows: Vec<bool>,
    pub report: PartitionReport,
}

impl<R: MolecularReal> Partition<R> {
    /// Localize every shell of `reference` with `localizer`, assign the orbitals to A or B by
    /// their weight on `region` (A: weight at least `threshold`), and form the densities.
    /// `metric` is the overlap of the frame the orbitals are in (the identity for the
    /// orthonormal frame): it only enters the orthogonality residual of the report.
    pub fn new(
        frame: &LocalizationFrame<R>,
        reference: &Reference<R>,
        region: &Region,
        localizer: &dyn Localizer<R>,
        selection: &Selection,
        threshold: f64,
        metric: &Matrix<R>,
    ) -> Result<Self> {
        if !threshold.is_finite() || threshold <= 0. || threshold >= 1. {
            return Err(invalid(
                "the embedding population threshold must lie in (0, 1)",
            ));
        }
        let m = frame.atoms.len();
        let mask = region.rows(frame)?;
        let atoms_region = match region {
            Region::Atoms(atoms) => Some(atoms.as_slice()),
            Region::BasisFunctions(_) => None,
        };
        let cutoff = R::constant(threshold);
        let mut localized_all = Vec::with_capacity(reference.shells.len());
        for shell in &reference.shells {
            localized_all.push(localizer.localize(frame, &shell.orbitals)?);
        }
        let (cuts, selections) = cut_shells(
            &reference.shells,
            &localized_all,
            selection,
            localizer.name(),
            cutoff,
            |i, localized: &super::localize::Localized<R>| match atoms_region {
                Some(atoms) => atoms
                    .iter()
                    .fold(R::ZERO, |sum, &atom| sum + localized.populations[(i, atom)]),
                None => (0..m).filter(|&mu| mask[mu]).fold(R::ZERO, |sum, mu| {
                    sum + localized.orbitals[(mu, i)] * localized.orbitals[(mu, i)]
                }),
            },
        )?;
        let mut shells = Vec::with_capacity(reference.shells.len());
        for ((shell, localized), (weights, active)) in
            reference.shells.iter().zip(localized_all).zip(cuts)
        {
            shells.push(LocalizedShell {
                name: shell.name,
                spins: shell.spins,
                orbitals: localized.orbitals,
                populations: localized.populations,
                active_weight: weights,
                active,
                sweeps: localized.sweeps,
                converged: localized.converged,
            });
        }
        let (gamma_a, gamma_b) = densities(&shells, reference.channels, m);
        let mut report = build_report(
            &shells,
            &gamma_a,
            &gamma_b,
            metric,
            localizer.name(),
            threshold,
        );
        report.selections = selections;
        if report.n_a == [0, 0] {
            return Err(invalid(
                "the active region holds no occupied orbital at this threshold: lower the \
                 threshold or enlarge the active atoms",
            ));
        }
        Ok(Self {
            channels: reference.channels,
            shells,
            gamma_a,
            gamma_b,
            region_rows: mask,
            report,
        })
    }

    /// The candidate orbitals of A projected onto the occupied space of their shells and
    /// orthonormalized: `candidates[i]` (orthonormal columns of the orthonormal frame) for shell
    /// `i` of `reference` becomes `O (O^T a) (a^T O O^T a)^(-1/2)` with `O` the shell's orbitals,
    /// whose columns lie in the shell and span the projection of the candidates. The smallest
    /// singular value of `O^T a` of each shell is returned with them (1 when the candidates lie
    /// in the shell; a candidate set below 0.5 is refused: it is not recognizably part of the
    /// shell). The localized functions of a k mesh whose subspace differs from the occupied
    /// space (a disentangled window, a restricted open shell built from spin channels) enter the
    /// partition through this.
    pub fn project_active(
        reference: &Reference<R>,
        candidates: &[DMatrix<R>],
    ) -> Result<(Vec<DMatrix<R>>, Vec<f64>)> {
        if candidates.len() != reference.shells.len() {
            return Err(invalid(
                "one set of candidate orbitals per shell of the reference is needed",
            ));
        }
        let floor = R::constant(0.25);
        let mut out = Vec::with_capacity(candidates.len());
        let mut sigma = Vec::with_capacity(candidates.len());
        for (shell, a) in reference.shells.iter().zip(candidates) {
            let occupied = &shell.orbitals;
            if a.nrows() != occupied.nrows() {
                return Err(invalid(
                    "the candidate orbitals do not fit the shell they belong to",
                ));
            }
            let na = a.ncols();
            if na == 0 {
                out.push(a.clone());
                sigma.push(1.0);
                continue;
            }
            let overlap = occupied.transpose() * a;
            let (values, vectors) =
                mandacaru_math::linalg::real_eigen(overlap.transpose() * &overlap)?;
            if values[0] < floor {
                return Err(invalid(format!(
                    "the localized functions of A keep only {:.3} of their norm in the occupied \
                     space of the shell {:?}: they are not part of it",
                    values[0].root().report(),
                    shell.name
                )));
            }
            let inverse_root = &vectors
                * DMatrix::from_diagonal(&nalgebra::DVector::from_iterator(
                    na,
                    values.iter().map(|v| R::ONE / v.root()),
                ))
                * vectors.transpose();
            out.push(occupied * (overlap * inverse_root));
            sigma.push(values[0].root().report());
        }
        Ok((out, sigma))
    }

    /// The partition whose A is given: `active[i]` holds the orthonormal orbitals (columns of the
    /// orthonormal frame) of A in shell `i` of `reference`, which must lie in that shell's occupied
    /// space (a residual above the tolerance of the scalar is refused); B is the rest of the shell.
    /// The orbitals come from outside the molecular localizers (Wannier functions of a k mesh
    /// rebuilt in the supercell frame, [`super::bloch`]); `name` labels the partition.
    pub fn from_active(
        frame: &LocalizationFrame<R>,
        reference: &Reference<R>,
        region: &Region,
        active: &[DMatrix<R>],
        name: &'static str,
        metric: &Matrix<R>,
    ) -> Result<Self> {
        if active.len() != reference.shells.len() {
            return Err(invalid(
                "one set of active orbitals per shell of the reference is needed",
            ));
        }
        let m = frame.atoms.len();
        let mask = region.rows(frame)?;
        let tolerance = raised_tolerance::<R>(1e-6, 4096);
        let mut localized_all = Vec::new();
        for (shell, a) in reference.shells.iter().zip(active) {
            let occupied = &shell.orbitals;
            let (n, na) = (occupied.ncols(), a.ncols());
            if a.nrows() != m || na > n {
                return Err(invalid(
                    "the active orbitals do not fit the shell they belong to",
                ));
            }
            // A must lie in the occupied space: (1 - O O^T) A = 0.
            let outside = a - occupied * (occupied.transpose() * a);
            let miss = outside.iter().fold(R::ZERO, |x, v| x.larger(v.mag()));
            if miss > tolerance {
                return Err(invalid(format!(
                    "the active orbitals leave the occupied space of their shell by {:e}",
                    miss.report()
                )));
            }
            // B: the eigenvalue-one eigenvectors of O O^T - A A^T.
            let difference = occupied * occupied.transpose() - a * a.transpose();
            let (values, vectors) = mandacaru_math::linalg::real_eigen(difference)?;
            let half = R::constant(0.5);
            let kept: Vec<usize> = (0..values.len()).filter(|&i| values[i] > half).collect();
            if kept.len() != n - na {
                return Err(invalid(format!(
                    "the environment of a shell holds {} orbitals, not {} (the active orbitals \
                     are not orthonormal or leave the shell)",
                    kept.len(),
                    n - na
                )));
            }
            let orbitals = DMatrix::from_fn(m, n, |i, j| {
                if j < na {
                    a[(i, j)]
                } else {
                    vectors[(i, kept[j - na])]
                }
            });
            let populations = DMatrix::from_fn(n, frame.n_atoms, |i, atom| {
                (0..m)
                    .filter(|&mu| frame.atoms[mu] == atom)
                    .fold(R::ZERO, |sum, mu| {
                        sum + orbitals[(mu, i)] * orbitals[(mu, i)]
                    })
            });
            localized_all.push(super::localize::Localized {
                orbitals,
                populations,
                sweeps: 0,
                converged: true,
                objective: R::ZERO,
                singular_values: None,
            });
        }
        let mut shells = Vec::new();
        for ((shell, localized), a) in reference.shells.iter().zip(localized_all).zip(active) {
            let n = localized.orbitals.ncols();
            let weights: Vec<R> = (0..n)
                .map(|i| {
                    (0..m).filter(|&mu| mask[mu]).fold(R::ZERO, |sum, mu| {
                        sum + localized.orbitals[(mu, i)] * localized.orbitals[(mu, i)]
                    })
                })
                .collect();
            shells.push(LocalizedShell {
                name: shell.name,
                spins: shell.spins,
                orbitals: localized.orbitals,
                populations: localized.populations,
                active_weight: weights,
                active: (0..n).map(|i| i < a.ncols()).collect(),
                sweeps: 0,
                converged: true,
            });
        }
        let (gamma_a, gamma_b) = densities(&shells, reference.channels, m);
        let report = build_report(&shells, &gamma_a, &gamma_b, metric, name, 0.5);
        if report.n_a == [0, 0] {
            return Err(invalid("the active orbitals hold no electron"));
        }
        Ok(Self {
            channels: reference.channels,
            shells,
            gamma_a,
            gamma_b,
            region_rows: mask,
            report,
        })
    }

    /// Electrons of A in channel `channel`.
    pub fn electrons_a(&self, channel: usize) -> usize {
        self.report.n_a[channel]
    }
}

/// The weight on the region and the A/B flag of every orbital of every shell, and how each
/// shell was cut. Without singular values the rule is the population threshold; with them
/// ([`Selection`]) it is the largest gap, an orbital count per shell or an electron count.
#[allow(clippy::type_complexity)]
fn cut_shells<R: MolecularReal>(
    shells: &[Shell<R>],
    localized: &[super::localize::Localized<R>],
    selection: &Selection,
    localizer: &str,
    cutoff: R,
    weight: impl Fn(usize, &super::localize::Localized<R>) -> R,
) -> Result<(Vec<(Vec<R>, Vec<bool>)>, Vec<SelectionRecord>)> {
    let ranked = localized.iter().all(|l| l.singular_values.is_some());
    if !ranked && *selection != Selection::Auto {
        return Err(mandacaru_math::Error::Unsupported(format!(
            "the {localizer:?} localizer does not rank its orbitals by singular value: an \
             orbital or electron count for the active region needs the \"spade\" localizer"
        )));
    }
    let weights: Vec<Vec<R>> = localized
        .iter()
        .map(|l| (0..l.orbitals.ncols()).map(|i| weight(i, l)).collect())
        .collect();
    if !ranked {
        let cuts = weights
            .into_iter()
            .map(|w| {
                let active = w.iter().map(|x| *x >= cutoff).collect();
                (w, active)
            })
            .collect();
        return Ok((cuts, Vec::new()));
    }
    let sigma: Vec<Vec<f64>> = localized
        .iter()
        .map(|l| {
            l.singular_values
                .as_ref()
                .map(|s| s.iter().map(|v| v.report()).collect())
                .unwrap_or_default()
        })
        .collect();
    let spins = |shell: &Shell<R>| shell.spins.iter().filter(|&&s| s).count();
    let (counts, rule): (Vec<usize>, &'static str) = match selection {
        Selection::Auto => (
            sigma
                .iter()
                .zip(&weights)
                .map(|(s, w)| match s.len() {
                    0 => 0,
                    1 => usize::from(w[0] >= cutoff),
                    _ => largest_gap(s, cutoff.report()),
                })
                .collect(),
            "gap",
        ),
        Selection::Orbitals(per_shell) => {
            if per_shell.len() != shells.len() {
                return Err(invalid(format!(
                    "the orbital count of the active region needs one number per shell \
                     ({} shells: {:?}), got {}",
                    shells.len(),
                    shells.iter().map(|s| s.name).collect::<Vec<_>>(),
                    per_shell.len()
                )));
            }
            for (count, s) in per_shell.iter().zip(&sigma) {
                if *count > s.len() {
                    return Err(invalid(format!(
                        "the orbital count {count} of the active region exceeds the {} orbitals \
                         of the shell",
                        s.len()
                    )));
                }
            }
            (per_shell.clone(), "orbitals")
        }
        Selection::Electrons(target) => {
            let mut pool: Vec<(f64, usize, usize)> = Vec::new();
            for (shell, s) in sigma.iter().enumerate() {
                for (i, v) in s.iter().enumerate() {
                    pool.push((*v, shell, i));
                }
            }
            pool.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut counts = vec![0usize; shells.len()];
            let mut electrons = 0;
            for (_, shell, _) in pool {
                if electrons >= *target {
                    break;
                }
                electrons += spins(&shells[shell]);
                counts[shell] += 1;
            }
            if electrons != *target {
                return Err(invalid(format!(
                    "the electron count {target} of the active region cannot be met by whole \
                     orbitals (the nearest cut holds {electrons})"
                )));
            }
            (counts, "electrons")
        }
    };
    let mut records = Vec::new();
    let mut cuts = Vec::new();
    for (index, shell) in shells.iter().enumerate() {
        let count = counts[index];
        let rule = if sigma[index].len() == 1 && *selection == Selection::Auto {
            "threshold"
        } else {
            rule
        };
        records.push(SelectionRecord {
            shell: shell.name,
            rule,
            singular_values: sigma[index].clone(),
            active: count,
            gap: gap_at(&sigma[index], count),
        });
        let active = (0..sigma[index].len()).map(|i| i < count).collect();
        cuts.push((weights[index].clone(), active));
    }
    Ok((cuts, records))
}

fn check_indices(indices: &[usize], bound: usize, what: &str) -> Result<()> {
    if indices.is_empty() {
        return Err(invalid(format!("the embedding needs at least one {what}")));
    }
    let mut seen = vec![false; bound];
    for &i in indices {
        if i >= bound || std::mem::replace(&mut seen[i], true) {
            return Err(invalid(format!(
                "{what} index {i} is out of range or repeated (there are {bound})"
            )));
        }
    }
    Ok(())
}

/// `gamma_A^s` and `gamma_B^s` of the localized shells, one matrix per channel.
fn densities<R: MolecularReal>(
    shells: &[LocalizedShell<R>],
    channels: usize,
    m: usize,
) -> (Vec<Matrix<R>>, Vec<Matrix<R>>) {
    let mut a = vec![Matrix::<R>::zeros(m, m); channels];
    let mut b = vec![Matrix::<R>::zeros(m, m); channels];
    for shell in shells {
        for channel in 0..channels {
            if !shell.spins[channel] {
                continue;
            }
            for (i, &active) in shell.active.iter().enumerate() {
                let column = shell.orbitals.column(i);
                let target = if active {
                    &mut a[channel]
                } else {
                    &mut b[channel]
                };
                for p in 0..m {
                    for q in 0..m {
                        target[(p, q)] += Complex::new(column[p] * column[q], R::ZERO);
                    }
                }
            }
        }
    }
    (a, b)
}

fn build_report<R: MolecularReal>(
    shells: &[LocalizedShell<R>],
    gamma_a: &[Matrix<R>],
    gamma_b: &[Matrix<R>],
    metric: &Matrix<R>,
    localizer: &'static str,
    threshold: f64,
) -> PartitionReport {
    let mut n_a = [0usize; 2];
    let mut n_b = [0usize; 2];
    let mut orbitals = Vec::new();
    let mut ambiguous = 0;
    for shell in shells {
        let active = shell.active.iter().filter(|&&a| a).count();
        let inactive = shell.active.len() - active;
        for spin in 0..2 {
            if shell.spins[spin] {
                n_a[spin] += active;
                n_b[spin] += inactive;
            }
        }
        for (i, &flag) in shell.active.iter().enumerate() {
            let weight = shell.active_weight[i].report();
            if (weight - threshold).abs() < 0.2 {
                ambiguous += 1;
            }
            let dominant_atom = (0..shell.populations.ncols())
                .max_by(|&x, &y| {
                    shell.populations[(i, x)]
                        .report()
                        .total_cmp(&shell.populations[(i, y)].report())
                })
                .unwrap_or(0);
            orbitals.push(OrbitalRecord {
                shell: shell.name,
                index: i,
                active_weight: weight,
                active: flag,
                dominant_atom,
            });
        }
    }
    let half = |a: usize, b: usize| 0.5 * (a as f64 - b as f64);
    let overlap_residual = gamma_a
        .iter()
        .zip(gamma_b)
        .map(|(a, b)| {
            let product = a * metric * b;
            product
                .iter()
                .fold(0f64, |x, v| x.max(v.re.hyp(v.im).report()))
        })
        .collect();
    PartitionReport {
        localizer,
        threshold,
        n_a,
        n_b,
        sz_a: half(n_a[0], n_a[1]),
        sz_b: half(n_b[0], n_b[1]),
        sz_total: half(n_a[0] + n_b[0], n_a[1] + n_b[1]),
        overlap_residual,
        ambiguous,
        orbitals,
        all_converged: shells.iter().all(|s| s.converged),
        selections: Vec::new(),
    }
}

/// `Tr[gamma P]` summed over the channels with the spin weight (2 for a restricted channel).
pub(crate) fn weighted_trace<R: MolecularReal>(operator: &[Matrix<R>], density: &[Matrix<R>]) -> R {
    let weight = if operator.len() == 1 { 2. } else { 1. };
    operator
        .iter()
        .zip(density)
        .fold(R::ZERO, |sum, (o, d)| sum + trace_product(o, d))
        * R::constant(weight)
}
