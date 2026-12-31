//! Local MP2 in Boys-localized occupied orbitals and pair-natural domains, every state in the
//! scalar `R` of the calculation (the thresholds that read the rounding of a quantity are
//! raised per type: the entered value at float64).
use super::{correlation::Mp2Result, invalid, scf::Diis, transform, MeanField, MolecularIntegrals};
use crate::real::MolecularReal;
use mandacaru_math::{
    gemm::real_product, linalg::real_eigen, product, raised_tolerance, Reservation, Result,
};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;

/// The multiples of the rounding unit of the scalar that the tolerances of this module are never
/// under (float64: the values as entered, whose unit is zero).
const TOLERANCE_UNITS: u32 = 16;
/// The amplitude residual cannot fall under the rounding of the pair integrals it is formed
/// from: its stopping value is never under this many units.
const AMPLITUDE_UNITS: u32 = 8;

/// The largest `amplitude_tolerance` at which the natural orbitals of a local selection are those
/// of canonical MP2 closely enough for the analytic force (`pno_cutoff` 0 and full domains are
/// the other two conditions of [`Selection::force_shortfalls`]).
pub const FORCE_AMPLITUDE_TOLERANCE: f64 = 1e-12;
#[derive(Clone, Debug)]
pub struct Options {
    pub full_domains: bool,
    pub pno_cutoff: f64,
    pub doi_cutoff: f64,
    pub domain_population: f64,
    /// Distant-pair prescreening energy threshold `T_CutPairs` in Hartree (`0.0` disables pair dropping).
    pub pair_cutoff: f64,
    /// Occupied orbital localization method: `"boys"` (default) or `"pipek-mezey"`.
    pub localization: String,
    /// Use semi-canonical PNO amplitudes directly (`SC-DLPNO-MP2`), skipping iterative `F_ij` sweeps.
    pub semicanonical: bool,
    /// The coupled-amplitude iteration stops when the largest residual element is below this.
    pub amplitude_tolerance: f64,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            full_domains: false,
            pno_cutoff: 1e-8,
            doi_cutoff: 1e-2,
            domain_population: 0.02,
            pair_cutoff: 0.0,
            localization: "boys".to_string(),
            semicanonical: false,
            amplitude_tolerance: 1e-8,
        }
    }
}
/// How a local selection was made: what the analytic force reads to decide how its
/// natural orbitals were built.
#[derive(Clone, Debug)]
pub struct Selection {
    pub options: Options,
    /// The frozen orbitals the local MP2 left out of its correlation (not the orbitals a
    /// threshold or an occupied count froze afterwards).
    pub frozen_core: usize,
    /// The exact occupied orbital indices left out of the local MP2 correlation.
    pub frozen: Vec<usize>,
}
impl Selection {
    /// The settings that keep a force from being available, each with its value; empty at
    /// force-grade settings (`pno_cutoff` 0, full domains, `amplitude_tolerance` at most
    /// [`FORCE_AMPLITUDE_TOLERANCE`]).
    pub fn force_shortfalls(&self) -> Vec<String> {
        let o = &self.options;
        let mut out = vec![];
        if !o.full_domains {
            out.push("full_domains is false".to_string());
        }
        if o.pno_cutoff != 0. {
            out.push(format!("pno_cutoff is {:e}", o.pno_cutoff));
        }
        if o.pair_cutoff != 0. {
            out.push(format!("pair_cutoff is {:e}", o.pair_cutoff));
        }
        if o.semicanonical {
            out.push("semicanonical is true".to_string());
        }
        if o.localization != "boys" {
            out.push(format!("localization is {:?}", o.localization));
        }
        if o.amplitude_tolerance > FORCE_AMPLITUDE_TOLERANCE {
            out.push(format!(
                "amplitude_tolerance is {:e}",
                o.amplitude_tolerance
            ));
        }
        out
    }
}
pub struct LocalResult<R: MolecularReal = f64> {
    pub mp2: Mp2Result<R>,
    pub pno_counts: Vec<usize>,
    pub iterations: usize,
    pub domains: Vec<Vec<usize>>,
    _memory: Reservation,
}
pub(crate) struct SpinPno<R: MolecularReal = f64> {
    pub q: DMatrix<R>,
    pub eps_q: Vec<R>,
    pub v_keep: DMatrix<R>,
    pub v_drop: DMatrix<R>,
    pub occ_keep: Vec<R>,
    pub occ_drop: Vec<R>,
    pub w: DMatrix<R>,
}

pub(crate) struct PairPnoResponse<R: MolecularReal = f64> {
    pub spin: SpinPno<R>,
    pub k_q: DMatrix<R>,
    pub t0_q: DMatrix<R>,
}

pub(crate) struct AbPnoResponse<R: MolecularReal = f64> {
    pub a: Option<SpinPno<R>>,
    pub b: Option<SpinPno<R>>,
    pub qa: DMatrix<R>,
    pub qb: DMatrix<R>,
    pub eps_a: Vec<R>,
    pub eps_b: Vec<R>,
    pub k_q: DMatrix<R>,
    pub t0_q: DMatrix<R>,
}

pub(crate) struct Pair<R: MolecularReal = f64> {
    pub i: usize,
    pub j: usize,
    pub c: DMatrix<R>,
    pub eps: Vec<R>,
    pub k: DMatrix<R>,
    pub t: DMatrix<R>,
    /// Smallest gap `|kept - dropped| / max(|kept|, 1e-12)` at PNO truncation (`f64::INFINITY` if none dropped).
    pub pno_gap: f64,
    pub pno_resp: Option<PairPnoResponse<R>>,
}
/// The largest magnitude of the entries of `matrix` (`amax`).
fn largest_entry<R: MolecularReal>(matrix: &DMatrix<R>) -> R {
    matrix
        .iter()
        .fold(R::ZERO, |largest, value| R::larger(largest, value.mag()))
}
/// Plain sweeps of the coupled amplitude equations before the Pulay acceleration. The sweep is a
/// Jacobi step: it diverges where the occupied Fock matrix of the localized orbitals couples
/// pairs more strongly than the energy denominators separate them (localized core and valence
/// orbitals that mix), although the linear equations have their one solution all the same.
pub(crate) const PLAIN_SWEEPS: usize = 200;
/// Replace the amplitudes `next` of a sweep from `old` by their Pulay combination with those of
/// the last sweeps, the change of each sweep as its error.
pub(crate) fn extrapolate_amplitudes<R: MolecularReal>(
    diis: &mut Diis<R>,
    old: &[&DMatrix<R>],
    next: Vec<&mut DMatrix<R>>,
) {
    let complex = |m: &DMatrix<R>| m.map(|x| Complex::new(x, R::ZERO));
    let values: Vec<_> = next.iter().map(|t| complex(t)).collect();
    let errors = next
        .iter()
        .zip(old)
        .map(|(new, old)| complex(&(&**new - *old)))
        .collect();
    for (t, mixed) in next.into_iter().zip(diis.mix(&values, errors)) {
        *t = mixed.map(|x| x.re);
    }
}
fn canonical_domain_with_transform<R: MolecularReal>(
    p: &DMatrix<R>,
) -> Result<(DMatrix<R>, DMatrix<R>)> {
    let (values, vectors) = real_eigen(p.transpose() * p)?;
    let cutoff = raised_tolerance::<R>(1e-7, 64) * values.iter().copied().fold(R::ONE, R::larger);
    let keep: Vec<_> = values
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > cutoff)
        .map(|(i, _)| i)
        .collect();
    if keep.is_empty() {
        return Err(invalid(
            "a local MP2 domain has no independent virtual orbitals",
        ));
    }
    let x = DMatrix::from_fn(p.ncols(), keep.len(), |i, j| {
        vectors[(i, keep[j])] / values[keep[j]].root()
    });
    Ok((p * &x, x))
}
pub(crate) fn amplitude<R: MolecularReal>(pair: &Pair<R>, i: usize, j: usize) -> DMatrix<R> {
    if i <= j {
        pair.t.clone()
    } else {
        pair.t.transpose()
    }
}

pub(crate) fn same_spin_amplitude<R: MolecularReal>(
    pair: &Pair<R>,
    i: usize,
    j: usize,
) -> DMatrix<R> {
    if i < j {
        pair.t.clone()
    } else {
        -pair.t.clone()
    }
}

pub(crate) struct ClosedShellLocalState<R: MolecularReal = f64> {
    pub lmo: DMatrix<R>,
    pub boys_rotation: DMatrix<R>,
    pub boys_centers: Vec<DMatrix<R>>,
    pub position: [DMatrix<R>; 3],
    pub occupied_fock: DMatrix<R>,
    pub pairs: Vec<Pair<R>>,
    pub lookup: Vec<usize>,
    pub correlation_energy: R,
    pub virtual_density: DMatrix<R>,
    pub pno_gap: f64,
    #[allow(dead_code)]
    _memory: Reservation,
}

pub(crate) struct SinglesBlock<R: MolecularReal = f64> {
    pub occ_s: DMatrix<R>,
    pub vir_s: DMatrix<R>,
    pub e_occ: Vec<R>,
    pub e_vir: Vec<R>,
    pub t1: DMatrix<R>,
}

pub(crate) struct OpenShellLocalState<R: MolecularReal = f64> {
    pub correlated: [Vec<usize>; 2],
    pub lmos: [DMatrix<R>; 2],
    pub boys_rotations: [DMatrix<R>; 2],
    pub boys_centers: [Vec<DMatrix<R>>; 2],
    pub position: [DMatrix<R>; 3],
    pub focks: [DMatrix<R>; 2],
    pub occupied_focks: [DMatrix<R>; 2],
    pub singles: [Option<SinglesBlock<R>>; 2],
    pub same_pairs: [Vec<Pair<R>>; 2],
    pub same_lookup: [Vec<usize>; 2],
    pub ab_pairs: Vec<AbPair<R>>,
    pub ab_lookup: Vec<usize>,
    pub correlation_energy: R,
    pub virtual_density: DMatrix<R>,
    pub pno_gap: f64,
    #[allow(dead_code)]
    _memory: Reservation,
}

fn validate_options(options: &Options) -> Result<()> {
    if [
        options.pno_cutoff,
        options.doi_cutoff,
        options.domain_population,
        options.pair_cutoff,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v < 0.)
    {
        return Err(invalid(
            "local-correlation cutoffs must be nonnegative and finite",
        ));
    }
    if !options.amplitude_tolerance.is_finite() || options.amplitude_tolerance <= 0. {
        return Err(invalid(
            "the local-correlation amplitude_tolerance must be positive and finite",
        ));
    }
    if options.localization != "boys" && options.localization != "pipek-mezey" {
        return Err(invalid(format!(
            "local-correlation localization must be 'boys' or 'pipek-mezey', got {:?}",
            options.localization
        )));
    }
    Ok(())
}

/// Use 3-index `RI-LVL` / `RI-V` pair integrals on float64 `NAO` whenever an auxiliary fit is
/// configured or Phase-2 local screening/localization options are active (never building a dense
/// 4-index ERI tensor).
fn use_ri_local<R: MolecularReal>(integrals: &MolecularIntegrals<R>, options: &Options) -> bool {
    if std::mem::size_of::<R>() != 8 || integrals.atomic.is_none() {
        return false;
    }
    integrals.basis.fit.is_some()
        || options.pair_cutoff > 0.0
        || options.semicanonical
        || options.localization == "pipek-mezey"
}

/// Slice rows `i * n_alive + domain[d]` from precomputed `(n_lmo * n_alive) x rank` 3-center RI
/// factor `b_lmo_pao` into a compact `n_dom x rank` block for one LMO `i` on pair domain `domain`.
fn slice_lmo_domain<R: MolecularReal>(
    b_lmo_pao: &DMatrix<R>,
    i: usize,
    n_alive: usize,
    domain: &[usize],
) -> DMatrix<R> {
    let rank = b_lmo_pao.ncols();
    let row0 = i * n_alive;
    DMatrix::from_fn(domain.len(), rank, |d, q| b_lmo_pao[(row0 + domain[d], q)])
}

/// Fast Stage-1 distant-pair prescreening using LMO-LMO differential overlap integral `doi_ij`
/// and centroid separation `R_ij`: safely skips negligible non-overlapping long-range pairs
/// before forming pair PAO domains or exchange integrals.
fn distant_pair_skip<R: MolecularReal>(
    centers: &[DMatrix<R>],
    lmo_doi: &DMatrix<R>,
    i: usize,
    j: usize,
    pair_cutoff: f64,
) -> bool {
    if pair_cutoff <= 0.0 || i == j || lmo_doi.nrows() <= i.max(j) || centers.len() < 3 {
        return false;
    }
    let doi_ij = lmo_doi[(i, j)].report();
    if doi_ij >= 1e-5 {
        return false;
    }
    let dx = (centers[0][(i, i)] - centers[0][(j, j)]).report();
    let dy = (centers[1][(i, i)] - centers[1][(j, j)]).report();
    let dz = (centers[2][(i, i)] - centers[2][(j, j)]).report();
    let r2 = dx * dx + dy * dy + dz * dz;
    // Conservative London-type dipole-dipole upper bound ~ 1 / R^6 (Ha) for distant localized pairs.
    r2 > 25.0 && (1.0 / (r2 * r2 * r2)) < 0.01 * pair_cutoff
}

fn position_matrices<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    c: &DMatrix<R>,
) -> Result<[DMatrix<R>; 3]> {
    let m = integrals.m();
    let g = integrals.quadrature_points();
    let dv = integrals.quadrature_measure();
    let mut position: [DMatrix<R>; 3] = std::array::from_fn(|_| DMatrix::zeros(m, m));
    for start in (0..g).step_by(4096) {
        let size = (g - start).min(4096);
        let samples = integrals.orthonormal_values(start, size);
        for (axis, r) in position.iter_mut().enumerate() {
            let weighted = DMatrix::from_fn(size, m, |i, j| {
                samples[(i, j)]
                    * R::constant(integrals.quadrature_point(start + i)[axis])
                    * dv
                    * integrals.quadrature_weight(start + i)
            });
            *r += samples.transpose() * weighted;
        }
    }
    for r in &mut position {
        *r = c.transpose() * r.clone() * c;
    }
    Ok(position)
}

type Boys<R> = (DMatrix<R>, Vec<DMatrix<R>>, DMatrix<R>, DMatrix<R>);

fn localize_orbitals<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    position: &[DMatrix<R>; 3],
    c: &DMatrix<R>,
    correlated: &[usize],
    localization: &str,
) -> Result<Boys<R>> {
    let m = c.nrows();
    let n = correlated.len();
    if n == 0 {
        return Ok((
            DMatrix::zeros(0, 0),
            vec![DMatrix::zeros(0, 0); 3],
            DMatrix::zeros(m, 0),
            DMatrix::zeros(m, 0),
        ));
    }
    let mut centers: Vec<_> = position
        .iter()
        .map(|r| DMatrix::from_fn(n, n, |i, j| r[(correlated[i], correlated[j])]))
        .collect();
    let rotation = if n == 1 {
        DMatrix::identity(1, 1)
    } else if localization == "pipek-mezey" {
        let atoms = integrals.geometry.numbers().len();
        let mut q_atoms: Vec<DMatrix<R>> = Vec::with_capacity(atoms);
        for atom in 0..atoms {
            let mut q = DMatrix::<R>::zeros(n, n);
            for mu in 0..m {
                if integrals.basis.orbitals[mu].atom != atom {
                    continue;
                }
                for i in 0..n {
                    let ci = c[(mu, correlated[i])];
                    for j in i..n {
                        let prod = ci * c[(mu, correlated[j])];
                        q[(i, j)] += prod;
                        if i != j {
                            q[(j, i)] += prod;
                        }
                    }
                }
            }
            q_atoms.push(q);
        }
        let pm = mandacaru_math::localization::pipek_mezey(
            &mut q_atoms,
            2,
            200,
            raised_tolerance::<R>(1e-10, 64),
        )?;
        if !pm.converged {
            return Err(invalid("Pipek-Mezey localization did not converge"));
        }
        for mat in &mut centers {
            *mat = pm.rotation.transpose() * mat.clone() * &pm.rotation;
        }
        pm.rotation
    } else {
        let boys = mandacaru_math::localization::boys(
            &mut centers,
            200,
            raised_tolerance::<R>(1e-10, 64),
        )?;
        if !boys.converged {
            return Err(invalid("Boys localization did not converge"));
        }
        boys.rotation
    };
    let lmo = DMatrix::from_fn(m, n, |i, j| {
        correlated
            .iter()
            .position(|&p| p == i)
            .map_or(R::ZERO, |k| rotation[(k, j)])
    });
    let lmo_ao = c * &lmo;
    Ok((rotation, centers, lmo, lmo_ao))
}

struct SpinDomains<R: MolecularReal> {
    paos: DMatrix<R>,
    alive: Vec<usize>,
    owners: Vec<usize>,
    domains: Vec<Vec<usize>>,
    lmo_doi: DMatrix<R>,
}

fn build_spin_domains<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    c: &DMatrix<R>,
    lmo: &DMatrix<R>,
    lmo_ao: &DMatrix<R>,
    occupied: usize,
    options: &Options,
) -> SpinDomains<R> {
    let m = integrals.m();
    let n = lmo.ncols();
    let mut paos = c.transpose();
    for i in 0..occupied {
        paos.row_mut(i).fill(R::ZERO);
    }
    let alive_norm = R::constant(1e-8);
    let alive: Vec<_> = (0..m)
        .filter(|&j| paos.column(j).norm() > alive_norm)
        .collect();
    let paos = DMatrix::from_fn(m, alive.len(), |i, j| {
        paos[(i, alive[j])] / paos.column(alive[j]).norm()
    });
    let owners: Vec<_> = alive
        .iter()
        .map(|&mu| integrals.basis.orbitals[mu].atom)
        .collect();
    let atoms = integrals.geometry.numbers().len();
    if options.full_domains && options.pair_cutoff == 0.0 {
        let domains = (0..n).map(|_| (0..atoms).collect()).collect();
        return SpinDomains {
            paos,
            alive,
            owners,
            domains,
            lmo_doi: DMatrix::zeros(0, 0),
        };
    }
    let g = integrals.quadrature_points();
    let dv = integrals.quadrature_measure();
    let need_pao_doi = !options.full_domains;
    let need_lmo_doi = options.pair_cutoff > 0.0;
    let mut doi = DMatrix::<R>::zeros(n, m);
    let mut lmo_doi = if need_lmo_doi {
        DMatrix::<R>::zeros(n, n)
    } else {
        DMatrix::<R>::zeros(0, 0)
    };
    if n > 0 {
        for start in (0..g).step_by(4096) {
            let size = (g - start).min(4096);
            let samples = integrals.orthonormal_values(start, size);
            let local = (&samples * lmo_ao).map(|x| x * x);
            if need_pao_doi {
                let square = DMatrix::from_fn(size, m, |i, j| {
                    samples[(i, j)] * samples[(i, j)] * integrals.quadrature_weight(start + i)
                });
                doi += local.transpose() * square * dv;
            }
            if need_lmo_doi {
                let weighted = DMatrix::from_fn(size, n, |p, j| {
                    local[(p, j)] * integrals.quadrature_weight(start + p)
                });
                lmo_doi += local.transpose() * weighted * dv;
            }
        }
        if need_pao_doi {
            doi = doi.map(|x| R::larger(x, R::ZERO).root());
        }
        if need_lmo_doi {
            lmo_doi = lmo_doi.map(|x| R::larger(x, R::ZERO).root());
        }
    }
    if options.full_domains {
        let domains = (0..n).map(|_| (0..atoms).collect()).collect();
        return SpinDomains {
            paos,
            alive,
            owners,
            domains,
            lmo_doi,
        };
    }
    let populations = c * lmo;
    let (domain_population, doi_cutoff) = (
        R::constant(options.domain_population),
        R::constant(options.doi_cutoff),
    );
    let domains = (0..n)
        .map(|i| {
            let population: Vec<_> = (0..atoms)
                .map(|atom| {
                    (0..m)
                        .filter(|&mu| integrals.basis.orbitals[mu].atom == atom)
                        .map(|mu| populations[(mu, i)] * populations[(mu, i)])
                        .sum::<R>()
                })
                .collect();
            let largest = (0..atoms)
                .max_by(|&a, &b| population[a].total_order(population[b]))
                .unwrap_or(0);
            (0..atoms)
                .filter(|&atom| {
                    atom == largest
                        || population[atom] >= domain_population
                        || alive
                            .iter()
                            .enumerate()
                            .any(|(j, &mu)| owners[j] == atom && doi[(i, mu)] >= doi_cutoff)
                })
                .collect()
        })
        .collect();
    SpinDomains {
        paos,
        alive,
        owners,
        domains,
        lmo_doi,
    }
}

type Pnos<R> = (DMatrix<R>, Vec<R>, DMatrix<R>, f64, Option<SpinPno<R>>);

fn select_pnos<R: MolecularReal>(
    q: &DMatrix<R>,
    eps_q: Vec<R>,
    fock: &DMatrix<R>,
    density: &DMatrix<R>,
    pno_cutoff: f64,
) -> Result<Pnos<R>> {
    let size = q.ncols();
    let half = R::constant(0.5);
    let cutoff = R::constant(pno_cutoff);
    let (occupations, vectors) = real_eigen((density + density.transpose()) * half)?;
    let mut keep: Vec<_> = occupations
        .iter()
        .enumerate()
        .filter(|(_, v)| pno_cutoff == 0. || **v >= cutoff)
        .map(|(a, _)| a)
        .collect();
    if keep.is_empty() {
        keep.push(size - 1);
    }
    let drop_idx: Vec<_> = (0..size).filter(|a| !keep.contains(a)).collect();
    let pno_gap = if !drop_idx.is_empty() {
        let min_kept = keep
            .iter()
            .map(|&a| occupations[a])
            .fold(R::constant(f64::INFINITY), R::smaller);
        let max_dropped = drop_idx
            .iter()
            .map(|&a| occupations[a])
            .fold(R::constant(f64::NEG_INFINITY), R::larger);
        ((min_kept - max_dropped).mag() / R::larger(min_kept.mag(), R::constant(1e-12))).report()
    } else {
        f64::INFINITY
    };
    let v_keep = DMatrix::from_fn(size, keep.len(), |a, b| vectors[(a, keep[b])]);
    let pno = q * &v_keep;
    let (ep, w) = real_eigen(pno.transpose() * fock * &pno)?;
    let pno = pno * &w;
    let transform = q.transpose() * &pno;
    let spin_pno = if !drop_idx.is_empty() {
        let v_drop = DMatrix::from_fn(size, drop_idx.len(), |a, b| vectors[(a, drop_idx[b])]);
        let occ_keep = keep.iter().map(|&a| occupations[a]).collect();
        let occ_drop = drop_idx.iter().map(|&a| occupations[a]).collect();
        Some(SpinPno {
            q: q.clone(),
            eps_q,
            v_keep,
            v_drop,
            occ_keep,
            occ_drop,
            w,
        })
    } else {
        None
    };
    Ok((pno, ep, transform, pno_gap, spin_pno))
}

type ClosedShellState<R> = (
    ClosedShellLocalState<R>,
    DMatrix<R>,
    usize,
    Vec<Vec<usize>>,
    Reservation,
);

pub(crate) fn closed_shell_state<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    c: &DMatrix<R>,
    energies: &[R],
    o: usize,
    frozen: &[usize],
    options: &Options,
) -> Result<ClosedShellState<R>> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let v = m - o;
    if o == 0 || v == 0 || frozen.iter().any(|&i| i >= o) {
        return Err(invalid(
            "local MP2 needs occupied/virtual orbitals and valid frozen indices",
        ));
    }
    let width = std::mem::size_of::<R>();
    let correlated: Vec<_> = (0..o).filter(|i| !frozen.contains(i)).collect();
    let n = correlated.len();
    let np = n * (n + 1) / 2;
    let memory = ctx.reserve(product(&[np.max(1), m, m, width, 12])?)?;
    let _work = ctx.reserve(
        product(&[4096, m, width, 4])?
            .checked_add(product(&[m, m, width, 24])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let (two, half) = (R::constant(2.), R::constant(0.5));
    let coupling = R::constant(1e-6);
    let guard = raised_tolerance::<R>(1e-6, TOLERANCE_UNITS);
    let position = position_matrices(integrals, c)?;
    let (rotation, boys_centers, lmo, lmo_ao) =
        localize_orbitals(integrals, &position, c, &correlated, &options.localization)?;
    // The levels of the MP-type denominators: the occupied ones take `v_M` (a supercell).
    let levels = super::correlation::denominator_levels(
        energies,
        o,
        R::constant(integrals.exchange_madelung()?),
    );
    let fock = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(levels));
    let occupied_fock = lmo.transpose() * &fock * &lmo;
    let SpinDomains {
        paos,
        alive,
        owners,
        domains,
        lmo_doi,
    } = build_spin_domains(integrals, c, &lmo, &lmo_ao, o, options);
    let ri_local = use_ri_local(integrals, options);
    let b_lmo_pao = if ri_local && n > 0 && !alive.is_empty() {
        let pao_ortho = real_product(c, &paos);
        Some(super::ri_mp2::ov_three_center(
            integrals, &lmo_ao, &pao_ortho,
        )?)
    } else {
        None
    };
    let eri = if b_lmo_pao.is_none() {
        Some(R::whole_eri(integrals)?)
    } else {
        None
    };
    let pair_indices: Vec<(usize, usize)> =
        (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
    let pair_cutoff_r = R::constant(options.pair_cutoff);
    let built: Result<Vec<Option<Pair<R>>>> = pair_indices
        .into_par_iter()
        .map(|(i, j)| {
            if distant_pair_skip(&boys_centers, &lmo_doi, i, j, options.pair_cutoff) {
                return Ok(None);
            }
            let domain: Vec<_> = (0..alive.len())
                .filter(|&mu| domains[i].contains(&owners[mu]) || domains[j].contains(&owners[mu]))
                .collect();
            let p = DMatrix::from_fn(m, domain.len(), |a, b| paos[(a, domain[b])]);
            let (q, x_can) = canonical_domain_with_transform(&p)?;
            let (eps, vectors) = real_eigen(q.transpose() * &fock * &q)?;
            let q = q * &vectors;
            let k = if let Some(b_mat) = b_lmo_pao.as_ref() {
                let x_full = real_product(&x_can, &vectors);
                let b_i_dom = slice_lmo_domain(b_mat, i, alive.len(), &domain);
                let b_j_dom = slice_lmo_domain(b_mat, j, alive.len(), &domain);
                let x_t = x_full.transpose();
                let b_i_q = real_product(&x_t, &b_i_dom);
                let b_j_q = real_product(&x_t, &b_j_dom);
                real_product(&b_i_q, &b_j_q.transpose())
            } else {
                let ci = lmo_ao.columns(i, 1).map(|x| Complex::new(x, R::ZERO));
                let cj = lmo_ao.columns(j, 1).map(|x| Complex::new(x, R::ZERO));
                let cv = (c * &q).map(|x| Complex::new(x, R::ZERO));
                let block = transform::four(ctx, eri.as_ref().unwrap(), [&ci, &cj, &cv, &cv])?;
                let size = q.ncols();
                DMatrix::from_fn(size, size, |a, b| block.as_slice()[a * size + b].re)
            };
            let size = q.ncols();
            let denominator = |a: usize, b: usize| {
                eps[a] + eps[b] - occupied_fock[(i, i)] - occupied_fock[(j, j)]
            };
            if (0..size).any(|a| (0..size).any(|b| denominator(a, b).mag() < guard)) {
                return Err(invalid("local MP2 denominator is below 1e-6 Ha"));
            }
            let t0_q = DMatrix::from_fn(size, size, |a, b| -k[(a, b)] / denominator(a, b));
            let tt = &t0_q * two - t0_q.transpose();
            if options.pair_cutoff > 0.0 && i != j {
                let e_pair = (two * k.component_mul(&tt).sum()).mag();
                if e_pair < pair_cutoff_r {
                    return Ok(None);
                }
            }
            let density = (tt.transpose() * &t0_q + &tt * t0_q.transpose())
                * (two / if i == j { two } else { R::ONE });
            let (pno, ep, transform, pno_gap, spin_pno) =
                select_pnos(&q, eps, &fock, &density, options.pno_cutoff)?;
            let k_pno = transform.transpose() * &k * &transform;
            let size = pno.ncols();
            let t = DMatrix::from_fn(size, size, |a, b| {
                -k_pno[(a, b)] / (ep[a] + ep[b] - occupied_fock[(i, i)] - occupied_fock[(j, j)])
            });
            let pno_resp = spin_pno.map(|spin| PairPnoResponse { spin, k_q: k, t0_q });
            Ok(Some(Pair {
                i,
                j,
                c: pno,
                eps: ep,
                k: k_pno,
                t,
                pno_gap,
                pno_resp,
            }))
        })
        .collect();
    let mut pairs = Vec::new();
    let mut lookup = vec![usize::MAX; n * n];
    for pair in built?.into_iter().flatten() {
        let idx = pairs.len();
        lookup[pair.i * n + pair.j] = idx;
        lookup[pair.j * n + pair.i] = idx;
        pairs.push(pair);
    }
    let tolerance = raised_tolerance::<R>(options.amplitude_tolerance, AMPLITUDE_UNITS);
    let mut iterations = 0;
    let mut converged = pairs.is_empty() || options.semicanonical;
    let guess: Vec<_> = pairs.iter().map(|pair| pair.t.clone()).collect();
    let mut diis = Diis::new();
    if !options.semicanonical {
        for iteration in 0..2 * PLAIN_SWEEPS {
            if iteration == PLAIN_SWEEPS {
                for (pair, t) in pairs.iter_mut().zip(&guess) {
                    pair.t.copy_from(t);
                }
            }
            let mut next = Vec::new();
            let mut largest = R::ZERO;
            for pair in &pairs {
                let size = pair.eps.len();
                let mut residual = &pair.k
                    + DMatrix::from_fn(size, size, |a, b| {
                        (pair.eps[a] + pair.eps[b]) * pair.t[(a, b)]
                    });
                for k in 0..n {
                    let ik_idx = lookup[k * n + pair.j];
                    if ik_idx != usize::MAX && occupied_fock[(pair.i, k)].mag() > coupling {
                        let other = &pairs[ik_idx];
                        let s = pair.c.transpose() * &other.c;
                        residual -= (&s * amplitude(other, k, pair.j) * s.transpose())
                            * occupied_fock[(pair.i, k)];
                    }
                    let kj_idx = lookup[pair.i * n + k];
                    if kj_idx != usize::MAX && occupied_fock[(k, pair.j)].mag() > coupling {
                        let other = &pairs[kj_idx];
                        let s = pair.c.transpose() * &other.c;
                        residual -= (&s * amplitude(other, pair.i, k) * s.transpose())
                            * occupied_fock[(k, pair.j)];
                    }
                }
                largest = R::larger(largest, largest_entry(&residual));
                next.push(
                    &pair.t
                        - DMatrix::from_fn(size, size, |a, b| {
                            residual[(a, b)]
                                / (pair.eps[a] + pair.eps[b]
                                    - occupied_fock[(pair.i, pair.i)]
                                    - occupied_fock[(pair.j, pair.j)])
                        }),
                );
            }
            if iteration >= PLAIN_SWEEPS {
                let old: Vec<_> = pairs.iter().map(|pair| &pair.t).collect();
                extrapolate_amplitudes(&mut diis, &old, next.iter_mut().collect());
            }
            for (pair, t) in pairs.iter_mut().zip(next) {
                pair.t = t;
            }
            iterations = iteration + 1;
            if largest < tolerance {
                converged = true;
                break;
            }
        }
    }
    if !converged {
        return Err(invalid("coupled local MP2 amplitudes did not converge"));
    }
    let mut energy = R::ZERO;
    let mut virtual_density = DMatrix::<R>::zeros(m, m);
    for pair in &pairs {
        energy += (if pair.i == pair.j { R::ONE } else { two })
            * pair
                .k
                .component_mul(&(&pair.t * two - pair.t.transpose()))
                .sum();
        for t in [
            Some(pair.t.clone()),
            if pair.i != pair.j {
                Some(pair.t.transpose())
            } else {
                None
            },
        ]
        .into_iter()
        .flatten()
        {
            virtual_density +=
                (&pair.c * ((&t * two - t.transpose()) * t.transpose()) * pair.c.transpose()) * two;
        }
    }
    let mut occupied_density = DMatrix::<R>::identity(o, o) * two;
    let local_density = DMatrix::from_fn(n, n, |i, j| {
        let mut value = R::ZERO;
        for k in 0..n {
            let ik_idx = lookup[i * n + k];
            let jk_idx = lookup[j * n + k];
            if ik_idx == usize::MAX || jk_idx == usize::MAX {
                continue;
            }
            let ik = &pairs[ik_idx];
            let jk = &pairs[jk_idx];
            let a = amplitude(ik, i, k);
            let b = amplitude(jk, j, k);
            let s = ik.c.transpose() * &jk.c;
            value -= two
                * (&a * two - a.transpose())
                    .component_mul(&(&s * b * s.transpose()))
                    .sum();
        }
        value
    });
    let correction =
        &rotation * ((&local_density + local_density.transpose()) * half) * rotation.transpose();
    for i in 0..n {
        for j in 0..n {
            occupied_density[(correlated[i], correlated[j])] += correction[(i, j)];
        }
    }
    let virtual_density = virtual_density.view((o, o), (v, v)).into_owned();
    let virtual_density = (&virtual_density + virtual_density.transpose()) * half;
    let pno_gap = pairs
        .iter()
        .map(|p| p.pno_gap)
        .fold(f64::INFINITY, f64::min);
    let mem_state = ctx.reserve(0)?;
    Ok((
        ClosedShellLocalState {
            lmo,
            boys_rotation: rotation,
            boys_centers,
            position,
            occupied_fock,
            pairs,
            lookup,
            correlation_energy: energy,
            virtual_density,
            pno_gap,
            _memory: mem_state,
        },
        occupied_density,
        iterations,
        domains,
        memory,
    ))
}

/// The natural orbitals a local MP2 reports: the occupied density as is, the virtual block
/// diagonalized with its largest occupation first.
fn natural_orbitals<R: MolecularReal>(
    ctx: &mandacaru_math::Context,
    m: usize,
    occupied: usize,
    virtual_block: DMatrix<R>,
    occupied_density: &DMatrix<R>,
    correlation_energy: R,
) -> Result<Mp2Result<R>> {
    let v = m - occupied;
    let (values, vectors) = real_eigen(virtual_block)?;
    let mut transform = ctx.allocate::<R>(product(&[m, m])?)?;
    for i in 0..m {
        for j in 0..m {
            transform.as_mut_slice()[i * m + j] = if i < occupied && j < occupied {
                if i == j {
                    R::ONE
                } else {
                    R::ZERO
                }
            } else if i >= occupied && j >= occupied {
                vectors[(i - occupied, v - 1 - (j - occupied))]
            } else {
                R::ZERO
            };
        }
    }
    let mut density = ctx.allocate::<R>(product(&[occupied, occupied])?)?;
    for i in 0..occupied {
        for j in 0..occupied {
            density.as_mut_slice()[i * occupied + j] = occupied_density[(i, j)];
        }
    }
    let occupations: Vec<_> = (0..occupied).map(|i| occupied_density[(i, i)]).collect();
    let values: Vec<_> = values.into_iter().rev().collect();
    Ok(Mp2Result {
        correlation_energy,
        occupied_occupations: ctx.copy_slice(&occupations)?,
        virtual_occupations: ctx.copy_slice(&values)?,
        rotation: transform,
        occupied_density: density,
    })
}

pub fn calculate<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    frozen: &[usize],
    options: &Options,
) -> Result<LocalResult<R>> {
    integrals.require_hartree_fock_core()?;
    validate_options(options)?;
    let real_tolerance = raised_tolerance::<R>(1e-10, 64);
    if reference
        .model_orbitals
        .iter()
        .any(|x| x.im.mag() > real_tolerance)
    {
        return Err(invalid("local MP2 requires real orbitals"));
    }
    if reference.method == mandacaru_models::spin::SpinRep::Unrestricted {
        return calculate_open_shell(integrals, reference, frozen, options);
    }
    if reference.method != mandacaru_models::spin::SpinRep::Restricted
        || reference.particles[0] != reference.particles[1]
    {
        return Err(invalid(
            "local MP2 needs closed-shell restricted or unrestricted orbitals",
        ));
    }
    let ctx = &integrals.context;
    let m = integrals.m();
    let o = reference.particles[0];
    let c = reference.model_orbitals.map(|x| x.re);
    let (state, occupied_density, iterations, domains, memory) =
        closed_shell_state(integrals, &c, &reference.energies[0], o, frozen, options)?;
    let pno_counts = state.pairs.iter().map(|p| p.eps.len()).collect();
    let mp2 = natural_orbitals(
        ctx,
        m,
        o,
        state.virtual_density,
        &occupied_density,
        state.correlation_energy,
    )?;
    Ok(LocalResult {
        mp2,
        pno_counts,
        iterations,
        domains,
        _memory: memory,
    })
}

pub(crate) struct AbPair<R: MolecularReal = f64> {
    pub i: usize,
    pub j: usize,
    pub ca: DMatrix<R>,
    pub cb: DMatrix<R>,
    pub eps_a: Vec<R>,
    pub eps_b: Vec<R>,
    pub k: DMatrix<R>,
    pub t: DMatrix<R>,
    pub pno_gap: f64,
    pub pno_resp: Option<AbPnoResponse<R>>,
}

type OpenShellState<R> = (
    OpenShellLocalState<R>,
    DMatrix<R>,
    usize,
    Vec<Vec<usize>>,
    Reservation,
);

pub(crate) fn open_shell_state<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    v_mat: &DMatrix<R>,
    nocc: [usize; 2],
    frozen: &[usize],
    options: &Options,
) -> Result<OpenShellState<R>> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let (na, nb) = (nocc[0], nocc[1]);
    let (high, low) = (na.max(nb), na.min(nb));
    if high == 0 || high >= m || frozen.iter().any(|&i| i >= low) {
        return Err(invalid(
            "open-shell local MP2 needs occupied/virtual orbitals and valid frozen indices",
        ));
    }
    let width = std::mem::size_of::<R>();
    let correlated: [Vec<usize>; 2] = [
        (0..na).filter(|i| !frozen.contains(i)).collect(),
        (0..nb).filter(|i| !frozen.contains(i)).collect(),
    ];
    let (n0, n1) = (correlated[0].len(), correlated[1].len());
    let np = n0 * n0.saturating_sub(1) / 2 + n1 * n1.saturating_sub(1) / 2 + n0 * n1;
    let memory = ctx.reserve(product(&[np.max(1), m, m, width, 12])?)?;
    let _work = ctx.reserve(
        product(&[4096, m, width, 4])?
            .checked_add(product(&[m, m, width, 32])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let half = R::constant(0.5);
    let coupling = R::constant(1e-6);
    let guard = raised_tolerance::<R>(1e-6, TOLERANCE_UNITS);
    let singles_guard = raised_tolerance::<R>(1e-10, 64);
    let h = DMatrix::from_row_slice(m, m, integrals.one.as_slice());
    let eri = R::whole_eri(integrals)?;
    let density = |n: usize| {
        let cols = v_mat.columns(0, n);
        cols * cols.transpose()
    };
    let (d_a, d_b) = (density(na), density(nb));
    let (coulomb, _) = super::scf::real_jk(&eri, m, &(&d_a + &d_b));
    let shift = R::constant(integrals.exchange_madelung()?);
    let position = position_matrices(integrals, v_mat)?;

    let mut focks = Vec::with_capacity(2);
    let mut occupied_focks = Vec::with_capacity(2);
    let mut rotations = Vec::with_capacity(2);
    let mut boys_centers = Vec::with_capacity(2);
    let mut lmos = Vec::with_capacity(2);
    let mut lmo_aos = Vec::with_capacity(2);
    let mut spin_domains = Vec::with_capacity(2);
    let mut singles: [Option<SinglesBlock<R>>; 2] = [None, None];
    let mut singles_energy = R::ZERO;
    let mut virtual_density = DMatrix::<R>::zeros(m, m);
    let mut occ_singles = [DMatrix::<R>::zeros(m, m), DMatrix::<R>::zeros(m, m)];

    for (s, &o_s) in nocc.iter().enumerate() {
        let d_s = if s == 0 { &d_a } else { &d_b };
        let (_, exchange) = super::scf::real_jk(&eri, m, d_s);
        let fock = v_mat.tr_mul(&(&h + &coulomb - exchange)) * v_mat;
        let fock = (&fock + fock.transpose()) * half;
        let mut fock_shifted = fock.clone();
        for i in 0..o_s {
            fock_shifted[(i, i)] += shift;
        }
        let corr = &correlated[s];
        let n_s = corr.len();
        if n_s > 0 {
            let f_oo = DMatrix::from_fn(n_s, n_s, |i, j| fock[(corr[i], corr[j])]);
            let (e_occ, u_occ) = real_eigen((&f_oo + f_oo.transpose()) * half)?;
            let occ_s = DMatrix::from_fn(m, n_s, |p, i| {
                corr.iter()
                    .position(|&idx| idx == p)
                    .map_or(R::ZERO, |k| u_occ[(k, i)])
            });
            let v_s = m - o_s;
            let f_vv = fock.view((o_s, o_s), (v_s, v_s)).into_owned();
            let (e_vir, u_vir) = real_eigen((&f_vv + f_vv.transpose()) * half)?;
            let vir_s = DMatrix::from_fn(m, v_s, |p, a| {
                if p >= o_s {
                    u_vir[(p - o_s, a)]
                } else {
                    R::ZERO
                }
            });
            let f_ov = occ_s.transpose() * &fock * &vir_s;
            let mut t1 = DMatrix::<R>::zeros(n_s, v_s);
            for i in 0..n_s {
                for a in 0..v_s {
                    let denom = e_occ[i] + shift - e_vir[a];
                    if denom.mag() < singles_guard {
                        return Err(invalid(
                            "open-shell local MP2 singles denominator is below 1e-10 Ha",
                        ));
                    }
                    t1[(i, a)] = f_ov[(i, a)] / denom;
                }
            }
            singles_energy += f_ov.component_mul(&t1).sum();
            virtual_density += &vir_s * (t1.transpose() * &t1) * vir_s.transpose();
            occ_singles[s] = -(&occ_s * (&t1 * t1.transpose()) * occ_s.transpose());
            singles[s] = Some(SinglesBlock {
                occ_s,
                vir_s,
                e_occ: e_occ.into_iter().map(|e| e + shift).collect(),
                e_vir,
                t1,
            });
        }
        let (rot, centers, lmo, lmo_ao) =
            localize_orbitals(integrals, &position, v_mat, corr, &options.localization)?;
        occupied_focks.push(lmo.transpose() * &fock_shifted * &lmo);
        spin_domains.push(build_spin_domains(
            integrals, v_mat, &lmo, &lmo_ao, o_s, options,
        ));
        focks.push(fock);
        rotations.push(rot);
        boys_centers.push(centers);
        lmos.push(lmo);
        lmo_aos.push(lmo_ao);
    }

    let ri_local = use_ri_local(integrals, options);
    let b_lmo_pao_spins: [Option<DMatrix<R>>; 2] = if ri_local {
        let mut out: [Option<DMatrix<R>>; 2] = [None, None];
        for s in 0..2 {
            if !correlated[s].is_empty() && !spin_domains[s].alive.is_empty() {
                let pao_ortho = real_product(v_mat, &spin_domains[s].paos);
                out[s] = Some(super::ri_mp2::ov_three_center(
                    integrals,
                    &lmo_aos[s],
                    &pao_ortho,
                )?);
            }
        }
        out
    } else {
        [None, None]
    };
    let pair_cutoff_r = R::constant(options.pair_cutoff);

    let mut same_pairs: [Vec<Pair<R>>; 2] = [Vec::new(), Vec::new()];
    let mut same_lookup: [Vec<usize>; 2] = [vec![usize::MAX; n0 * n0], vec![usize::MAX; n1 * n1]];
    for s in 0..2 {
        let n_s = correlated[s].len();
        let sd = &spin_domains[s];
        let fock = &focks[s];
        let occ_f = &occupied_focks[s];
        for i in 0..n_s {
            for j in (i + 1)..n_s {
                if distant_pair_skip(&boys_centers[s], &sd.lmo_doi, i, j, options.pair_cutoff) {
                    continue;
                }
                let domain: Vec<_> = (0..sd.alive.len())
                    .filter(|&mu| {
                        sd.domains[i].contains(&sd.owners[mu])
                            || sd.domains[j].contains(&sd.owners[mu])
                    })
                    .collect();
                let p = DMatrix::from_fn(m, domain.len(), |a, b| sd.paos[(a, domain[b])]);
                let (q, x_can) = canonical_domain_with_transform(&p)?;
                let (eps, vectors) = real_eigen(q.transpose() * fock * &q)?;
                let q = q * &vectors;
                let k = if let Some(b_mat) = b_lmo_pao_spins[s].as_ref() {
                    let x_full = real_product(&x_can, &vectors);
                    let b_i_dom = slice_lmo_domain(b_mat, i, sd.alive.len(), &domain);
                    let b_j_dom = slice_lmo_domain(b_mat, j, sd.alive.len(), &domain);
                    let x_t = x_full.transpose();
                    let b_i_q = real_product(&x_t, &b_i_dom);
                    let b_j_q = real_product(&x_t, &b_j_dom);
                    real_product(&b_i_q, &b_j_q.transpose())
                } else {
                    let ci = lmo_aos[s].columns(i, 1).map(|x| Complex::new(x, R::ZERO));
                    let cj = lmo_aos[s].columns(j, 1).map(|x| Complex::new(x, R::ZERO));
                    let cv = (v_mat * &q).map(|x| Complex::new(x, R::ZERO));
                    let block = transform::four(ctx, &eri, [&ci, &cj, &cv, &cv])?;
                    let size = q.ncols();
                    DMatrix::from_fn(size, size, |a, b| block.as_slice()[a * size + b].re)
                };
                let size = q.ncols();
                let k_anti = &k - k.transpose();
                let denominator =
                    |a: usize, b: usize| eps[a] + eps[b] - occ_f[(i, i)] - occ_f[(j, j)];
                if (0..size).any(|a| (0..size).any(|b| denominator(a, b).mag() < guard)) {
                    return Err(invalid("local MP2 denominator is below 1e-6 Ha"));
                }
                let t0_q = DMatrix::from_fn(size, size, |a, b| -k_anti[(a, b)] / denominator(a, b));
                if options.pair_cutoff > 0.0
                    && (half * k_anti.component_mul(&t0_q).sum()).mag() < pair_cutoff_r
                {
                    continue;
                }
                let density = &t0_q * t0_q.transpose();
                let (pno, ep, transform, pno_gap, spin_pno) =
                    select_pnos(&q, eps, fock, &density, options.pno_cutoff)?;
                let k_pno = transform.transpose() * &k_anti * &transform;
                let k_pno = (&k_pno - k_pno.transpose()) * half;
                let size = pno.ncols();
                let t = DMatrix::from_fn(size, size, |a, b| {
                    -k_pno[(a, b)] / (ep[a] + ep[b] - occ_f[(i, i)] - occ_f[(j, j)])
                });
                let pno_resp = spin_pno.map(|spin| PairPnoResponse {
                    spin,
                    k_q: k_anti,
                    t0_q,
                });
                same_lookup[s][i * n_s + j] = same_pairs[s].len();
                same_lookup[s][j * n_s + i] = same_pairs[s].len();
                same_pairs[s].push(Pair {
                    i,
                    j,
                    c: pno,
                    eps: ep,
                    k: k_pno,
                    t,
                    pno_gap,
                    pno_resp,
                });
            }
        }
    }

    let mut ab_pairs = Vec::with_capacity(n0 * n1);
    let mut ab_lookup = vec![usize::MAX; n0 * n1];
    for i in 0..n0 {
        for j in 0..n1 {
            let da = &spin_domains[0];
            let db = &spin_domains[1];
            let dom_a: Vec<_> = (0..da.alive.len())
                .filter(|&mu| {
                    da.domains[i].contains(&da.owners[mu]) || db.domains[j].contains(&da.owners[mu])
                })
                .collect();
            let dom_b: Vec<_> = (0..db.alive.len())
                .filter(|&mu| {
                    da.domains[i].contains(&db.owners[mu]) || db.domains[j].contains(&db.owners[mu])
                })
                .collect();
            let pa = DMatrix::from_fn(m, dom_a.len(), |a, b| da.paos[(a, dom_a[b])]);
            let pb = DMatrix::from_fn(m, dom_b.len(), |a, b| db.paos[(a, dom_b[b])]);
            let (qa, xa_can) = canonical_domain_with_transform(&pa)?;
            let (qb, xb_can) = canonical_domain_with_transform(&pb)?;
            let (eps_a, va) = real_eigen(qa.transpose() * &focks[0] * &qa)?;
            let (eps_b, vb) = real_eigen(qb.transpose() * &focks[1] * &qb)?;
            let qa = qa * &va;
            let qb = qb * &vb;
            let k = if let (Some(ba_mat), Some(bb_mat)) =
                (b_lmo_pao_spins[0].as_ref(), b_lmo_pao_spins[1].as_ref())
            {
                let xa = real_product(&xa_can, &va);
                let xb = real_product(&xb_can, &vb);
                let b_i_dom = slice_lmo_domain(ba_mat, i, da.alive.len(), &dom_a);
                let b_j_dom = slice_lmo_domain(bb_mat, j, db.alive.len(), &dom_b);
                let b_i_q = real_product(&xa.transpose(), &b_i_dom);
                let b_j_q = real_product(&xb.transpose(), &b_j_dom);
                real_product(&b_i_q, &b_j_q.transpose())
            } else {
                let ci = lmo_aos[0].columns(i, 1).map(|x| Complex::new(x, R::ZERO));
                let cj = lmo_aos[1].columns(j, 1).map(|x| Complex::new(x, R::ZERO));
                let cva = (v_mat * &qa).map(|x| Complex::new(x, R::ZERO));
                let cvb = (v_mat * &qb).map(|x| Complex::new(x, R::ZERO));
                let block = transform::four(ctx, &eri, [&ci, &cj, &cva, &cvb])?;
                let (sa, sb) = (qa.ncols(), qb.ncols());
                DMatrix::from_fn(sa, sb, |a, b| block.as_slice()[a * sb + b].re)
            };
            let (sa, sb) = (qa.ncols(), qb.ncols());
            let denom = |a: usize, b: usize| {
                eps_a[a] + eps_b[b] - occupied_focks[0][(i, i)] - occupied_focks[1][(j, j)]
            };
            if (0..sa).any(|a| (0..sb).any(|b| denom(a, b).mag() < guard)) {
                return Err(invalid("local MP2 denominator is below 1e-6 Ha"));
            }
            let t0_q = DMatrix::from_fn(sa, sb, |a, b| -k[(a, b)] / denom(a, b));
            if options.pair_cutoff > 0.0 && k.component_mul(&t0_q).sum().mag() < pair_cutoff_r {
                continue;
            }
            let density_a = &t0_q * t0_q.transpose();
            let density_b = t0_q.transpose() * &t0_q;
            let (pno_a, ep_a, ta, gap_a, spin_a) = select_pnos(
                &qa,
                eps_a.clone(),
                &focks[0],
                &density_a,
                options.pno_cutoff,
            )?;
            let (pno_b, ep_b, tb, gap_b, spin_b) = select_pnos(
                &qb,
                eps_b.clone(),
                &focks[1],
                &density_b,
                options.pno_cutoff,
            )?;
            let k_pno = ta.transpose() * &k * &tb;
            let (sa, sb) = (pno_a.ncols(), pno_b.ncols());
            let t = DMatrix::from_fn(sa, sb, |a, b| {
                -k_pno[(a, b)]
                    / (ep_a[a] + ep_b[b] - occupied_focks[0][(i, i)] - occupied_focks[1][(j, j)])
            });
            let pno_resp = if spin_a.is_some() || spin_b.is_some() {
                Some(AbPnoResponse {
                    a: spin_a,
                    b: spin_b,
                    qa,
                    qb,
                    eps_a,
                    eps_b,
                    k_q: k,
                    t0_q,
                })
            } else {
                None
            };
            ab_lookup[i * n1 + j] = ab_pairs.len();
            ab_pairs.push(AbPair {
                i,
                j,
                ca: pno_a,
                cb: pno_b,
                eps_a: ep_a,
                eps_b: ep_b,
                k: k_pno,
                t,
                pno_gap: gap_a.min(gap_b),
                pno_resp,
            });
        }
    }

    let tolerance = raised_tolerance::<R>(options.amplitude_tolerance, AMPLITUDE_UNITS);
    let mut iterations = 0;
    let mut converged =
        (same_pairs[0].is_empty() && same_pairs[1].is_empty() && ab_pairs.is_empty())
            || options.semicanonical;
    let guess: Vec<_> = (same_pairs.iter().flatten().map(|pair| pair.t.clone()))
        .chain(ab_pairs.iter().map(|pair| pair.t.clone()))
        .collect();
    let mut diis = Diis::new();
    if !options.semicanonical {
        for iteration in 0..2 * PLAIN_SWEEPS {
            if iteration == PLAIN_SWEEPS {
                let amplitudes = (same_pairs.iter_mut().flatten().map(|pair| &mut pair.t))
                    .chain(ab_pairs.iter_mut().map(|pair| &mut pair.t));
                for (t, start) in amplitudes.zip(&guess) {
                    t.copy_from(start);
                }
            }
            let mut largest = R::ZERO;
            let mut next_same: [Vec<DMatrix<R>>; 2] = [Vec::new(), Vec::new()];
            for s in 0..2 {
                let n_s = correlated[s].len();
                let occ_f = &occupied_focks[s];
                for pair in &same_pairs[s] {
                    let size = pair.eps.len();
                    let mut residual = &pair.k
                        + DMatrix::from_fn(size, size, |a, b| {
                            (pair.eps[a] + pair.eps[b]) * pair.t[(a, b)]
                        });
                    for k in 0..n_s {
                        let ik_idx = same_lookup[s][k * n_s + pair.j];
                        if k != pair.j
                            && ik_idx != usize::MAX
                            && occ_f[(pair.i, k)].mag() > coupling
                        {
                            let other = &same_pairs[s][ik_idx];
                            let s_ov = pair.c.transpose() * &other.c;
                            residual -=
                                (&s_ov * same_spin_amplitude(other, k, pair.j) * s_ov.transpose())
                                    * occ_f[(pair.i, k)];
                        }
                        let kj_idx = same_lookup[s][pair.i * n_s + k];
                        if k != pair.i
                            && kj_idx != usize::MAX
                            && occ_f[(k, pair.j)].mag() > coupling
                        {
                            let other = &same_pairs[s][kj_idx];
                            let s_ov = pair.c.transpose() * &other.c;
                            residual -=
                                (&s_ov * same_spin_amplitude(other, pair.i, k) * s_ov.transpose())
                                    * occ_f[(k, pair.j)];
                        }
                    }
                    largest = R::larger(largest, largest_entry(&residual));
                    next_same[s].push(
                        &pair.t
                            - DMatrix::from_fn(size, size, |a, b| {
                                residual[(a, b)]
                                    / (pair.eps[a] + pair.eps[b]
                                        - occ_f[(pair.i, pair.i)]
                                        - occ_f[(pair.j, pair.j)])
                            }),
                    );
                }
            }
            let mut next_ab = Vec::with_capacity(ab_pairs.len());
            for pair in &ab_pairs {
                let (sa, sb) = (pair.eps_a.len(), pair.eps_b.len());
                let mut residual = &pair.k
                    + DMatrix::from_fn(sa, sb, |a, b| {
                        (pair.eps_a[a] + pair.eps_b[b]) * pair.t[(a, b)]
                    });
                for k in 0..n0 {
                    let kj_idx = ab_lookup[k * n1 + pair.j];
                    if kj_idx != usize::MAX && occupied_focks[0][(pair.i, k)].mag() > coupling {
                        let other = &ab_pairs[kj_idx];
                        let s_a = pair.ca.transpose() * &other.ca;
                        let s_b = pair.cb.transpose() * &other.cb;
                        residual -=
                            (&s_a * &other.t * s_b.transpose()) * occupied_focks[0][(pair.i, k)];
                    }
                }
                for k in 0..n1 {
                    let ik_idx = ab_lookup[pair.i * n1 + k];
                    if ik_idx != usize::MAX && occupied_focks[1][(k, pair.j)].mag() > coupling {
                        let other = &ab_pairs[ik_idx];
                        let s_a = pair.ca.transpose() * &other.ca;
                        let s_b = pair.cb.transpose() * &other.cb;
                        residual -=
                            (&s_a * &other.t * s_b.transpose()) * occupied_focks[1][(k, pair.j)];
                    }
                }
                largest = R::larger(largest, largest_entry(&residual));
                next_ab.push(
                    &pair.t
                        - DMatrix::from_fn(sa, sb, |a, b| {
                            residual[(a, b)]
                                / (pair.eps_a[a] + pair.eps_b[b]
                                    - occupied_focks[0][(pair.i, pair.i)]
                                    - occupied_focks[1][(pair.j, pair.j)])
                        }),
                );
            }
            if iteration >= PLAIN_SWEEPS {
                let old: Vec<_> = (same_pairs.iter().flatten().map(|pair| &pair.t))
                    .chain(ab_pairs.iter().map(|pair| &pair.t))
                    .collect();
                let next = next_same.iter_mut().flatten().chain(&mut next_ab);
                extrapolate_amplitudes(&mut diis, &old, next.collect());
            }
            for s in 0..2 {
                for (pair, t) in same_pairs[s].iter_mut().zip(next_same[s].drain(..)) {
                    pair.t = (&t - t.transpose()) * half;
                }
            }
            for (pair, t) in ab_pairs.iter_mut().zip(next_ab) {
                pair.t = t;
            }
            iterations = iteration + 1;
            if largest < tolerance {
                converged = true;
                break;
            }
        }
    }
    if !converged {
        return Err(invalid(
            "coupled open-shell local MP2 amplitudes did not converge",
        ));
    }

    let mut energy = singles_energy;
    for s in 0..2 {
        for pair in &same_pairs[s] {
            energy += half * pair.k.component_mul(&pair.t).sum();
            virtual_density += &pair.c * (&pair.t * pair.t.transpose()) * pair.c.transpose();
        }
    }
    for pair in &ab_pairs {
        energy += pair.k.component_mul(&pair.t).sum();
        virtual_density += &pair.ca * (&pair.t * pair.t.transpose()) * pair.ca.transpose();
        virtual_density += &pair.cb * (pair.t.transpose() * &pair.t) * pair.cb.transpose();
    }

    let mut occupied_density = DMatrix::<R>::zeros(high, high);
    for p in 0..high {
        let ref_occ = if p < low { R::constant(2.) } else { R::ONE };
        occupied_density[(p, p)] = ref_occ;
    }
    for s in 0..2 {
        for p in 0..high {
            for q in 0..high {
                occupied_density[(p, q)] += occ_singles[s][(p, q)];
            }
        }
    }
    for s in 0..2 {
        let corr = &correlated[s];
        let n_s = corr.len();
        if n_s == 0 {
            continue;
        }
        let local_density = DMatrix::from_fn(n_s, n_s, |i, j| {
            let mut value = R::ZERO;
            for k in 0..n_s {
                if k != i && k != j {
                    let ik_idx = same_lookup[s][i * n_s + k];
                    let jk_idx = same_lookup[s][j * n_s + k];
                    if ik_idx == usize::MAX || jk_idx == usize::MAX {
                        continue;
                    }
                    let ik = &same_pairs[s][ik_idx];
                    let jk = &same_pairs[s][jk_idx];
                    let a = same_spin_amplitude(ik, i, k);
                    let b = same_spin_amplitude(jk, j, k);
                    let s_ov = ik.c.transpose() * &jk.c;
                    value -= half * a.component_mul(&(&s_ov * b * s_ov.transpose())).sum();
                }
            }
            if s == 0 {
                for k in 0..n1 {
                    let ik_idx = ab_lookup[i * n1 + k];
                    let jk_idx = ab_lookup[j * n1 + k];
                    if ik_idx == usize::MAX || jk_idx == usize::MAX {
                        continue;
                    }
                    let ik = &ab_pairs[ik_idx];
                    let jk = &ab_pairs[jk_idx];
                    let sa = ik.ca.transpose() * &jk.ca;
                    let sb = ik.cb.transpose() * &jk.cb;
                    value -= ik.t.component_mul(&(&sa * &jk.t * sb.transpose())).sum();
                }
            } else {
                for k in 0..n0 {
                    let ki_idx = ab_lookup[k * n1 + i];
                    let kj_idx = ab_lookup[k * n1 + j];
                    if ki_idx == usize::MAX || kj_idx == usize::MAX {
                        continue;
                    }
                    let ki = &ab_pairs[ki_idx];
                    let kj = &ab_pairs[kj_idx];
                    let sa = ki.ca.transpose() * &kj.ca;
                    let sb = ki.cb.transpose() * &kj.cb;
                    value -= ki.t.component_mul(&(&sa * &kj.t * sb.transpose())).sum();
                }
            }
            value
        });
        let correction = &rotations[s]
            * ((&local_density + local_density.transpose()) * half)
            * rotations[s].transpose();
        for i in 0..n_s {
            for j in 0..n_s {
                occupied_density[(corr[i], corr[j])] += correction[(i, j)];
            }
        }
    }

    let virtual_density = (&virtual_density + virtual_density.transpose()) * half;
    let pno_gap = same_pairs[0]
        .iter()
        .chain(&same_pairs[1])
        .map(|p| p.pno_gap)
        .chain(ab_pairs.iter().map(|p| p.pno_gap))
        .fold(f64::INFINITY, f64::min);
    let mut domains = spin_domains[0].domains.clone();
    domains.extend(spin_domains[1].domains.clone());
    let mem_state = ctx.reserve(0)?;
    Ok((
        OpenShellLocalState {
            correlated,
            lmos: [lmos.remove(0), lmos.remove(0)],
            boys_rotations: [rotations.remove(0), rotations.remove(0)],
            boys_centers: [boys_centers.remove(0), boys_centers.remove(0)],
            position,
            focks: [focks.remove(0), focks.remove(0)],
            occupied_focks: [occupied_focks.remove(0), occupied_focks.remove(0)],
            singles,
            same_pairs,
            same_lookup,
            ab_pairs,
            ab_lookup,
            correlation_energy: energy,
            virtual_density,
            pno_gap,
            _memory: mem_state,
        },
        occupied_density,
        iterations,
        domains,
        memory,
    ))
}

fn calculate_open_shell<R: MolecularReal>(
    integrals: &MolecularIntegrals<R>,
    reference: &MeanField<R>,
    frozen: &[usize],
    options: &Options,
) -> Result<LocalResult<R>> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let nocc = reference.particles;
    let high = nocc[0].max(nocc[1]);
    let v = m - high;
    let half = R::constant(0.5);
    let v_mat = reference.model_orbitals.map(|x| x.re);
    let (state, occupied_density, iterations, domains, memory) =
        open_shell_state(integrals, &v_mat, nocc, frozen, options)?;
    let virtual_block = state
        .virtual_density
        .view((high, high), (v, v))
        .into_owned();
    let mut pno_counts: Vec<usize> = state.same_pairs[0]
        .iter()
        .chain(&state.same_pairs[1])
        .map(|p| p.eps.len())
        .collect();
    pno_counts.extend(
        state
            .ab_pairs
            .iter()
            .map(|p| p.eps_a.len().max(p.eps_b.len())),
    );
    let mp2 = natural_orbitals(
        ctx,
        m,
        high,
        (&virtual_block + virtual_block.transpose()) * half,
        &occupied_density,
        state.correlation_energy,
    )?;
    Ok(LocalResult {
        mp2,
        pno_counts,
        iterations,
        domains,
        _memory: memory,
    })
}
