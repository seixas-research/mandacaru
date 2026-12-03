//! Local MP2 in Boys-localized occupied orbitals and pair-natural domains.
use super::{correlation::Mp2Result, invalid, transform, MeanField, MolecularIntegrals};
use mandacaru_math::{linalg::real_eigen, product, Reservation, Result, C64};
use nalgebra::DMatrix;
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
        if o.amplitude_tolerance > FORCE_AMPLITUDE_TOLERANCE {
            out.push(format!(
                "amplitude_tolerance is {:e}",
                o.amplitude_tolerance
            ));
        }
        out
    }
}
pub struct LocalResult {
    pub mp2: Mp2Result,
    pub pno_counts: Vec<usize>,
    pub iterations: usize,
    pub domains: Vec<Vec<usize>>,
    _memory: Reservation,
}
pub(crate) struct SpinPno {
    pub q: DMatrix<f64>,
    pub eps_q: Vec<f64>,
    pub v_keep: DMatrix<f64>,
    pub v_drop: DMatrix<f64>,
    pub occ_keep: Vec<f64>,
    pub occ_drop: Vec<f64>,
    pub w: DMatrix<f64>,
}

pub(crate) struct PairPnoResponse {
    pub spin: SpinPno,
    pub k_q: DMatrix<f64>,
    pub t0_q: DMatrix<f64>,
}

pub(crate) struct AbPnoResponse {
    pub a: Option<SpinPno>,
    pub b: Option<SpinPno>,
    pub qa: DMatrix<f64>,
    pub qb: DMatrix<f64>,
    pub eps_a: Vec<f64>,
    pub eps_b: Vec<f64>,
    pub k_q: DMatrix<f64>,
    pub t0_q: DMatrix<f64>,
}

pub(crate) struct Pair {
    pub i: usize,
    pub j: usize,
    pub c: DMatrix<f64>,
    pub eps: Vec<f64>,
    pub k: DMatrix<f64>,
    pub t: DMatrix<f64>,
    /// Smallest gap `|kept - dropped| / max(|kept|, 1e-12)` at PNO truncation (`f64::INFINITY` if none dropped).
    pub pno_gap: f64,
    pub pno_resp: Option<PairPnoResponse>,
}
fn canonical_domain(p: &DMatrix<f64>) -> Result<DMatrix<f64>> {
    let (values, vectors) = real_eigen(p.transpose() * p)?;
    let cutoff = 1e-7 * values.iter().copied().fold(1_f64, f64::max);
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
    Ok(p * DMatrix::from_fn(p.ncols(), keep.len(), |i, j| {
        vectors[(i, keep[j])] / values[keep[j]].sqrt()
    }))
}
pub(crate) fn amplitude(pair: &Pair, i: usize, j: usize) -> DMatrix<f64> {
    if i <= j {
        pair.t.clone()
    } else {
        pair.t.transpose()
    }
}

pub(crate) fn same_spin_amplitude(pair: &Pair, i: usize, j: usize) -> DMatrix<f64> {
    if i < j {
        pair.t.clone()
    } else {
        -pair.t.transpose()
    }
}

pub(crate) struct ClosedShellLocalState {
    pub lmo: DMatrix<f64>,
    pub boys_rotation: DMatrix<f64>,
    pub boys_centers: Vec<DMatrix<f64>>,
    pub position: [DMatrix<f64>; 3],
    pub occupied_fock: DMatrix<f64>,
    pub pairs: Vec<Pair>,
    pub lookup: Vec<usize>,
    pub correlation_energy: f64,
    pub virtual_density: DMatrix<f64>,
    pub pno_gap: f64,
    #[allow(dead_code)]
    _memory: Reservation,
}

pub(crate) struct SinglesBlock {
    pub occ_s: DMatrix<f64>,
    pub vir_s: DMatrix<f64>,
    pub e_occ: Vec<f64>,
    pub e_vir: Vec<f64>,
    pub t1: DMatrix<f64>,
}

pub(crate) struct OpenShellLocalState {
    pub correlated: [Vec<usize>; 2],
    pub lmos: [DMatrix<f64>; 2],
    pub boys_rotations: [DMatrix<f64>; 2],
    pub boys_centers: [Vec<DMatrix<f64>>; 2],
    pub position: [DMatrix<f64>; 3],
    pub focks: [DMatrix<f64>; 2],
    pub occupied_focks: [DMatrix<f64>; 2],
    pub singles: [Option<SinglesBlock>; 2],
    pub same_pairs: [Vec<Pair>; 2],
    pub same_lookup: [Vec<usize>; 2],
    pub ab_pairs: Vec<AbPair>,
    pub ab_lookup: Vec<usize>,
    pub correlation_energy: f64,
    pub virtual_density: DMatrix<f64>,
    pub pno_gap: f64,
    #[allow(dead_code)]
    _memory: Reservation,
}

fn validate_options(options: &Options) -> Result<()> {
    if [
        options.pno_cutoff,
        options.doi_cutoff,
        options.domain_population,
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
    Ok(())
}

fn position_matrices(
    integrals: &MolecularIntegrals,
    c: &DMatrix<f64>,
) -> Result<[DMatrix<f64>; 3]> {
    let m = integrals.m();
    let g = integrals.grid.index.points();
    let dv = integrals.grid.index.dv();
    let mut position: [DMatrix<f64>; 3] = std::array::from_fn(|_| DMatrix::zeros(m, m));
    for start in (0..g).step_by(4096) {
        let size = (g - start).min(4096);
        let samples = DMatrix::from_fn(size, m, |i, j| {
            integrals.orthonormal_samples.value(j * g + start + i)
        });
        for (axis, r) in position.iter_mut().enumerate() {
            let weighted = DMatrix::from_fn(size, m, |i, j| {
                samples[(i, j)] * integrals.grid.point(start + i)[axis] * dv
            });
            *r += samples.transpose() * weighted;
        }
    }
    for r in &mut position {
        *r = c.transpose() * r.clone() * c;
    }
    Ok(position)
}

fn boys_orbitals(
    position: &[DMatrix<f64>; 3],
    c: &DMatrix<f64>,
    correlated: &[usize],
) -> Result<(DMatrix<f64>, Vec<DMatrix<f64>>, DMatrix<f64>, DMatrix<f64>)> {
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
    } else {
        let boys = mandacaru_math::localization::boys(&mut centers, 200, 1e-10)?;
        if !boys.converged {
            return Err(invalid("Boys localization did not converge"));
        }
        boys.rotation
    };
    let lmo = DMatrix::from_fn(m, n, |i, j| {
        correlated
            .iter()
            .position(|&p| p == i)
            .map_or(0., |k| rotation[(k, j)])
    });
    let lmo_ao = c * &lmo;
    Ok((rotation, centers, lmo, lmo_ao))
}

struct SpinDomains {
    paos: DMatrix<f64>,
    alive: Vec<usize>,
    owners: Vec<usize>,
    domains: Vec<Vec<usize>>,
}

fn build_spin_domains(
    integrals: &MolecularIntegrals,
    c: &DMatrix<f64>,
    lmo: &DMatrix<f64>,
    lmo_ao: &DMatrix<f64>,
    occupied: usize,
    options: &Options,
) -> SpinDomains {
    let m = integrals.m();
    let n = lmo.ncols();
    let mut paos = c.transpose();
    for i in 0..occupied {
        paos.row_mut(i).fill(0.);
    }
    let alive: Vec<_> = (0..m).filter(|&j| paos.column(j).norm() > 1e-8).collect();
    let paos = DMatrix::from_fn(m, alive.len(), |i, j| {
        paos[(i, alive[j])] / paos.column(alive[j]).norm()
    });
    let owners: Vec<_> = alive
        .iter()
        .map(|&mu| integrals.basis.orbitals[mu].atom)
        .collect();
    let atoms = integrals.geometry.numbers().len();
    if options.full_domains {
        let domains = (0..n).map(|_| (0..atoms).collect()).collect();
        return SpinDomains {
            paos,
            alive,
            owners,
            domains,
        };
    }
    let g = integrals.grid.index.points();
    let dv = integrals.grid.index.dv();
    let mut doi = DMatrix::<f64>::zeros(n, m);
    if n > 0 {
        for start in (0..g).step_by(4096) {
            let size = (g - start).min(4096);
            let samples = DMatrix::from_fn(size, m, |i, j| {
                integrals.orthonormal_samples.value(j * g + start + i)
            });
            let local = (&samples * lmo_ao).map(|x| x * x);
            doi += local.transpose() * samples.map(|x| x * x) * dv;
        }
        doi = doi.map(|x| x.max(0.).sqrt());
    }
    let populations = c * lmo;
    let domains = (0..n)
        .map(|i| {
            let population: Vec<_> = (0..atoms)
                .map(|atom| {
                    (0..m)
                        .filter(|&mu| integrals.basis.orbitals[mu].atom == atom)
                        .map(|mu| populations[(mu, i)].powi(2))
                        .sum::<f64>()
                })
                .collect();
            let largest = (0..atoms)
                .max_by(|&a, &b| population[a].total_cmp(&population[b]))
                .unwrap_or(0);
            (0..atoms)
                .filter(|&atom| {
                    atom == largest
                        || population[atom] >= options.domain_population
                        || alive
                            .iter()
                            .enumerate()
                            .any(|(j, &mu)| owners[j] == atom && doi[(i, mu)] >= options.doi_cutoff)
                })
                .collect()
        })
        .collect();
    SpinDomains {
        paos,
        alive,
        owners,
        domains,
    }
}

fn select_pnos(
    q: &DMatrix<f64>,
    eps_q: Vec<f64>,
    fock: &DMatrix<f64>,
    density: &DMatrix<f64>,
    pno_cutoff: f64,
) -> Result<(DMatrix<f64>, Vec<f64>, DMatrix<f64>, f64, Option<SpinPno>)> {
    let size = q.ncols();
    let (occupations, vectors) = real_eigen((density + density.transpose()) * 0.5)?;
    let mut keep: Vec<_> = occupations
        .iter()
        .enumerate()
        .filter(|(_, v)| pno_cutoff == 0. || **v >= pno_cutoff)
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
            .fold(f64::INFINITY, f64::min);
        let max_dropped = drop_idx
            .iter()
            .map(|&a| occupations[a])
            .fold(f64::NEG_INFINITY, f64::max);
        (min_kept - max_dropped).abs() / min_kept.abs().max(1e-12)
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

pub(crate) fn closed_shell_state(
    integrals: &MolecularIntegrals,
    c: &DMatrix<f64>,
    energies: &[f64],
    o: usize,
    frozen: &[usize],
    options: &Options,
) -> Result<(
    ClosedShellLocalState,
    DMatrix<f64>,
    usize,
    Vec<Vec<usize>>,
    Reservation,
)> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let v = m - o;
    if o == 0 || v == 0 || frozen.iter().any(|&i| i >= o) {
        return Err(invalid(
            "local MP2 needs occupied/virtual orbitals and valid frozen indices",
        ));
    }
    let correlated: Vec<_> = (0..o).filter(|i| !frozen.contains(i)).collect();
    let n = correlated.len();
    let np = n * (n + 1) / 2;
    let memory = ctx.reserve(product(&[np.max(1), m, m, 8, 12])?)?;
    let _work = ctx.reserve(
        product(&[4096, m, 8, 4])?
            .checked_add(product(&[m, m, 8, 24])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let position = position_matrices(integrals, c)?;
    let (rotation, boys_centers, lmo, lmo_ao) = boys_orbitals(&position, c, &correlated)?;
    // The levels of the MP-type denominators: the occupied ones take `v_M` (a supercell).
    let levels =
        super::correlation::denominator_levels(energies, o, integrals.exchange_madelung()?);
    let fock = DMatrix::from_diagonal(&nalgebra::DVector::from_vec(levels));
    let occupied_fock = lmo.transpose() * &fock * &lmo;
    let SpinDomains {
        paos,
        alive,
        owners,
        domains,
    } = build_spin_domains(integrals, c, &lmo, &lmo_ao, o, options);
    let eri = integrals.eri()?;
    let mut pairs = Vec::new();
    let mut lookup = vec![usize::MAX; n * n];
    for i in 0..n {
        for j in i..n {
            let domain: Vec<_> = (0..alive.len())
                .filter(|&mu| domains[i].contains(&owners[mu]) || domains[j].contains(&owners[mu]))
                .collect();
            let p = DMatrix::from_fn(m, domain.len(), |a, b| paos[(a, domain[b])]);
            let q = canonical_domain(&p)?;
            let (eps, vectors) = real_eigen(q.transpose() * &fock * &q)?;
            let q = q * vectors;
            let ci = lmo_ao.columns(i, 1).map(|x| C64::new(x, 0.));
            let cj = lmo_ao.columns(j, 1).map(|x| C64::new(x, 0.));
            let cv = (c * &q).map(|x| C64::new(x, 0.));
            let block = transform::four(ctx, &eri, [&ci, &cj, &cv, &cv])?;
            let size = q.ncols();
            let k = DMatrix::from_fn(size, size, |a, b| block.as_slice()[a * size + b].re);
            let denominator = |a: usize, b: usize| {
                eps[a] + eps[b] - occupied_fock[(i, i)] - occupied_fock[(j, j)]
            };
            if (0..size).any(|a| (0..size).any(|b| denominator(a, b).abs() < 1e-6)) {
                return Err(invalid("local MP2 denominator is below 1e-6 Ha"));
            }
            let t0_q = DMatrix::from_fn(size, size, |a, b| -k[(a, b)] / denominator(a, b));
            let tt = &t0_q * 2. - t0_q.transpose();
            let density = (tt.transpose() * &t0_q + &tt * t0_q.transpose())
                * (2. / if i == j { 2. } else { 1. });
            let (pno, ep, transform, pno_gap, spin_pno) =
                select_pnos(&q, eps, &fock, &density, options.pno_cutoff)?;
            let k_pno = transform.transpose() * &k * &transform;
            let size = pno.ncols();
            let t = DMatrix::from_fn(size, size, |a, b| {
                -k_pno[(a, b)] / (ep[a] + ep[b] - occupied_fock[(i, i)] - occupied_fock[(j, j)])
            });
            let pno_resp = spin_pno.map(|spin| PairPnoResponse { spin, k_q: k, t0_q });
            lookup[i * n + j] = pairs.len();
            lookup[j * n + i] = pairs.len();
            pairs.push(Pair {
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
    let mut iterations = 0;
    let mut converged = pairs.is_empty();
    for iteration in 0..200 {
        let mut next = Vec::new();
        let mut largest = 0_f64;
        for pair in &pairs {
            let size = pair.eps.len();
            let mut residual = &pair.k
                + DMatrix::from_fn(size, size, |a, b| {
                    (pair.eps[a] + pair.eps[b]) * pair.t[(a, b)]
                });
            for k in 0..n {
                if occupied_fock[(pair.i, k)].abs() > 1e-6 {
                    let other = &pairs[lookup[k * n + pair.j]];
                    let s = pair.c.transpose() * &other.c;
                    residual -= (&s * amplitude(other, k, pair.j) * s.transpose())
                        * occupied_fock[(pair.i, k)];
                }
                if occupied_fock[(k, pair.j)].abs() > 1e-6 {
                    let other = &pairs[lookup[pair.i * n + k]];
                    let s = pair.c.transpose() * &other.c;
                    residual -= (&s * amplitude(other, pair.i, k) * s.transpose())
                        * occupied_fock[(k, pair.j)];
                }
            }
            largest = largest.max(residual.amax());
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
        for (pair, t) in pairs.iter_mut().zip(next) {
            pair.t = t;
        }
        iterations = iteration + 1;
        if largest < options.amplitude_tolerance {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(invalid("coupled local MP2 amplitudes did not converge"));
    }
    let mut energy = 0.;
    let mut virtual_density = DMatrix::<f64>::zeros(m, m);
    for pair in &pairs {
        energy += (if pair.i == pair.j { 1. } else { 2. })
            * pair
                .k
                .component_mul(&(&pair.t * 2. - pair.t.transpose()))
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
                (&pair.c * ((&t * 2. - t.transpose()) * t.transpose()) * pair.c.transpose()) * 2.;
        }
    }
    let mut occupied_density = DMatrix::<f64>::identity(o, o) * 2.;
    let local_density = DMatrix::from_fn(n, n, |i, j| {
        let mut value = 0.;
        for k in 0..n {
            let ik = &pairs[lookup[i * n + k]];
            let jk = &pairs[lookup[j * n + k]];
            let a = amplitude(ik, i, k);
            let b = amplitude(jk, j, k);
            let s = ik.c.transpose() * &jk.c;
            value -= 2.
                * (&a * 2. - a.transpose())
                    .component_mul(&(&s * b * s.transpose()))
                    .sum();
        }
        value
    });
    let correction =
        &rotation * ((&local_density + local_density.transpose()) * 0.5) * rotation.transpose();
    for i in 0..n {
        for j in 0..n {
            occupied_density[(correlated[i], correlated[j])] += correction[(i, j)];
        }
    }
    let virtual_density = virtual_density.view((o, o), (v, v)).into_owned();
    let virtual_density = (&virtual_density + virtual_density.transpose()) * 0.5;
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

pub fn calculate(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    frozen: &[usize],
    options: &Options,
) -> Result<LocalResult> {
    integrals.require_hartree_fock_core()?;
    validate_options(options)?;
    if reference.model_orbitals.iter().any(|x| x.im.abs() > 1e-10) {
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
    let v = m - o;
    let c = reference.model_orbitals.map(|x| x.re);
    let (state, occupied_density, iterations, domains, memory) =
        closed_shell_state(integrals, &c, &reference.energies[0], o, frozen, options)?;
    let (values, vectors) = real_eigen(state.virtual_density)?;
    let mut transform = ctx.allocate::<f64>(product(&[m, m])?)?;
    for i in 0..m {
        for j in 0..m {
            transform.as_mut_slice()[i * m + j] = if i < o && j < o {
                f64::from(i == j)
            } else if i >= o && j >= o {
                vectors[(i - o, v - 1 - (j - o))]
            } else {
                0.
            };
        }
    }
    let mut density = ctx.allocate::<f64>(product(&[o, o])?)?;
    for i in 0..o {
        for j in 0..o {
            density.as_mut_slice()[i * o + j] = occupied_density[(i, j)];
        }
    }
    let occupations: Vec<_> = (0..o).map(|i| occupied_density[(i, i)]).collect();
    let values: Vec<_> = values.into_iter().rev().collect();
    Ok(LocalResult {
        mp2: Mp2Result {
            correlation_energy: state.correlation_energy,
            occupied_occupations: ctx.copy_slice(&occupations)?,
            virtual_occupations: ctx.copy_slice(&values)?,
            rotation: transform,
            occupied_density: density,
        },
        pno_counts: state.pairs.iter().map(|p| p.eps.len()).collect(),
        iterations,
        domains,
        _memory: memory,
    })
}

pub(crate) struct AbPair {
    pub i: usize,
    pub j: usize,
    pub ca: DMatrix<f64>,
    pub cb: DMatrix<f64>,
    pub eps_a: Vec<f64>,
    pub eps_b: Vec<f64>,
    pub k: DMatrix<f64>,
    pub t: DMatrix<f64>,
    pub pno_gap: f64,
    pub pno_resp: Option<AbPnoResponse>,
}

pub(crate) fn open_shell_state(
    integrals: &MolecularIntegrals,
    v_mat: &DMatrix<f64>,
    nocc: [usize; 2],
    frozen: &[usize],
    options: &Options,
) -> Result<(
    OpenShellLocalState,
    DMatrix<f64>,
    usize,
    Vec<Vec<usize>>,
    Reservation,
)> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let (na, nb) = (nocc[0], nocc[1]);
    let (high, low) = (na.max(nb), na.min(nb));
    if high == 0 || high >= m || frozen.iter().any(|&i| i >= low) {
        return Err(invalid(
            "open-shell local MP2 needs occupied/virtual orbitals and valid frozen indices",
        ));
    }
    let correlated: [Vec<usize>; 2] = [
        (0..na).filter(|i| !frozen.contains(i)).collect(),
        (0..nb).filter(|i| !frozen.contains(i)).collect(),
    ];
    let (n0, n1) = (correlated[0].len(), correlated[1].len());
    let np = n0 * n0.saturating_sub(1) / 2 + n1 * n1.saturating_sub(1) / 2 + n0 * n1;
    let memory = ctx.reserve(product(&[np.max(1), m, m, 8, 12])?)?;
    let _work = ctx.reserve(
        product(&[4096, m, 8, 4])?
            .checked_add(product(&[m, m, 8, 32])?)
            .ok_or(mandacaru_math::Error::Overflow)?,
    )?;
    let h = DMatrix::from_row_slice(m, m, integrals.one.as_slice());
    let eri = integrals.eri()?;
    let density = |n: usize| {
        let cols = v_mat.columns(0, n);
        cols * cols.transpose()
    };
    let (d_a, d_b) = (density(na), density(nb));
    let (coulomb, _) = super::scf::real_jk(&eri, m, &(&d_a + &d_b));
    let shift = integrals.exchange_madelung()?;
    let position = position_matrices(integrals, v_mat)?;

    let mut focks = Vec::with_capacity(2);
    let mut occupied_focks = Vec::with_capacity(2);
    let mut rotations = Vec::with_capacity(2);
    let mut boys_centers = Vec::with_capacity(2);
    let mut lmos = Vec::with_capacity(2);
    let mut lmo_aos = Vec::with_capacity(2);
    let mut spin_domains = Vec::with_capacity(2);
    let mut singles: [Option<SinglesBlock>; 2] = [None, None];
    let mut singles_energy = 0.;
    let mut virtual_density = DMatrix::<f64>::zeros(m, m);
    let mut occ_singles = [DMatrix::<f64>::zeros(m, m), DMatrix::<f64>::zeros(m, m)];

    for (s, &o_s) in nocc.iter().enumerate() {
        let d_s = if s == 0 { &d_a } else { &d_b };
        let (_, exchange) = super::scf::real_jk(&eri, m, d_s);
        let fock = v_mat.tr_mul(&(&h + &coulomb - exchange)) * v_mat;
        let fock = (&fock + fock.transpose()) * 0.5;
        let mut fock_shifted = fock.clone();
        for i in 0..o_s {
            fock_shifted[(i, i)] += shift;
        }
        let corr = &correlated[s];
        let n_s = corr.len();
        if n_s > 0 {
            let f_oo = DMatrix::from_fn(n_s, n_s, |i, j| fock[(corr[i], corr[j])]);
            let (e_occ, u_occ) = real_eigen((&f_oo + f_oo.transpose()) * 0.5)?;
            let occ_s = DMatrix::from_fn(m, n_s, |p, i| {
                corr.iter()
                    .position(|&idx| idx == p)
                    .map_or(0., |k| u_occ[(k, i)])
            });
            let v_s = m - o_s;
            let f_vv = fock.view((o_s, o_s), (v_s, v_s)).into_owned();
            let (e_vir, u_vir) = real_eigen((&f_vv + f_vv.transpose()) * 0.5)?;
            let vir_s = DMatrix::from_fn(
                m,
                v_s,
                |p, a| {
                    if p >= o_s {
                        u_vir[(p - o_s, a)]
                    } else {
                        0.
                    }
                },
            );
            let f_ov = occ_s.transpose() * &fock * &vir_s;
            let mut t1 = DMatrix::<f64>::zeros(n_s, v_s);
            for i in 0..n_s {
                for a in 0..v_s {
                    let denom = e_occ[i] + shift - e_vir[a];
                    if denom.abs() < 1e-10 {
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
        let (rot, centers, lmo, lmo_ao) = boys_orbitals(&position, v_mat, corr)?;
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

    let mut same_pairs: [Vec<Pair>; 2] = [Vec::new(), Vec::new()];
    let mut same_lookup: [Vec<usize>; 2] = [vec![usize::MAX; n0 * n0], vec![usize::MAX; n1 * n1]];
    for s in 0..2 {
        let n_s = correlated[s].len();
        let sd = &spin_domains[s];
        let fock = &focks[s];
        let occ_f = &occupied_focks[s];
        for i in 0..n_s {
            for j in (i + 1)..n_s {
                let domain: Vec<_> = (0..sd.alive.len())
                    .filter(|&mu| {
                        sd.domains[i].contains(&sd.owners[mu])
                            || sd.domains[j].contains(&sd.owners[mu])
                    })
                    .collect();
                let p = DMatrix::from_fn(m, domain.len(), |a, b| sd.paos[(a, domain[b])]);
                let q = canonical_domain(&p)?;
                let (eps, vectors) = real_eigen(q.transpose() * fock * &q)?;
                let q = q * vectors;
                let ci = lmo_aos[s].columns(i, 1).map(|x| C64::new(x, 0.));
                let cj = lmo_aos[s].columns(j, 1).map(|x| C64::new(x, 0.));
                let cv = (v_mat * &q).map(|x| C64::new(x, 0.));
                let block = transform::four(ctx, &eri, [&ci, &cj, &cv, &cv])?;
                let size = q.ncols();
                let k = DMatrix::from_fn(size, size, |a, b| block.as_slice()[a * size + b].re);
                let k_anti = &k - k.transpose();
                let denominator =
                    |a: usize, b: usize| eps[a] + eps[b] - occ_f[(i, i)] - occ_f[(j, j)];
                if (0..size).any(|a| (0..size).any(|b| denominator(a, b).abs() < 1e-6)) {
                    return Err(invalid("local MP2 denominator is below 1e-6 Ha"));
                }
                let t0_q = DMatrix::from_fn(size, size, |a, b| -k_anti[(a, b)] / denominator(a, b));
                let density = &t0_q * t0_q.transpose();
                let (pno, ep, transform, pno_gap, spin_pno) =
                    select_pnos(&q, eps, fock, &density, options.pno_cutoff)?;
                let k_pno = transform.transpose() * &k_anti * &transform;
                let k_pno = (&k_pno - k_pno.transpose()) * 0.5;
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
            let qa = canonical_domain(&pa)?;
            let qb = canonical_domain(&pb)?;
            let (eps_a, va) = real_eigen(qa.transpose() * &focks[0] * &qa)?;
            let (eps_b, vb) = real_eigen(qb.transpose() * &focks[1] * &qb)?;
            let qa = qa * va;
            let qb = qb * vb;
            let ci = lmo_aos[0].columns(i, 1).map(|x| C64::new(x, 0.));
            let cj = lmo_aos[1].columns(j, 1).map(|x| C64::new(x, 0.));
            let cva = (v_mat * &qa).map(|x| C64::new(x, 0.));
            let cvb = (v_mat * &qb).map(|x| C64::new(x, 0.));
            let block = transform::four(ctx, &eri, [&ci, &cj, &cva, &cvb])?;
            let (sa, sb) = (qa.ncols(), qb.ncols());
            let k = DMatrix::from_fn(sa, sb, |a, b| block.as_slice()[a * sb + b].re);
            let denom = |a: usize, b: usize| {
                eps_a[a] + eps_b[b] - occupied_focks[0][(i, i)] - occupied_focks[1][(j, j)]
            };
            if (0..sa).any(|a| (0..sb).any(|b| denom(a, b).abs() < 1e-6)) {
                return Err(invalid("local MP2 denominator is below 1e-6 Ha"));
            }
            let t0_q = DMatrix::from_fn(sa, sb, |a, b| -k[(a, b)] / denom(a, b));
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

    let mut iterations = 0;
    let mut converged = same_pairs[0].is_empty() && same_pairs[1].is_empty() && ab_pairs.is_empty();
    for iteration in 0..200 {
        let mut largest = 0_f64;
        let mut next_same: [Vec<DMatrix<f64>>; 2] = [Vec::new(), Vec::new()];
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
                    if k != pair.j && occ_f[(pair.i, k)].abs() > 1e-6 {
                        let other = &same_pairs[s][same_lookup[s][k * n_s + pair.j]];
                        let s_ov = pair.c.transpose() * &other.c;
                        residual -=
                            (&s_ov * same_spin_amplitude(other, k, pair.j) * s_ov.transpose())
                                * occ_f[(pair.i, k)];
                    }
                    if k != pair.i && occ_f[(k, pair.j)].abs() > 1e-6 {
                        let other = &same_pairs[s][same_lookup[s][pair.i * n_s + k]];
                        let s_ov = pair.c.transpose() * &other.c;
                        residual -=
                            (&s_ov * same_spin_amplitude(other, pair.i, k) * s_ov.transpose())
                                * occ_f[(k, pair.j)];
                    }
                }
                largest = largest.max(residual.amax());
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
                if occupied_focks[0][(pair.i, k)].abs() > 1e-6 {
                    let other = &ab_pairs[ab_lookup[k * n1 + pair.j]];
                    let s_a = pair.ca.transpose() * &other.ca;
                    let s_b = pair.cb.transpose() * &other.cb;
                    residual -=
                        (&s_a * &other.t * s_b.transpose()) * occupied_focks[0][(pair.i, k)];
                }
            }
            for k in 0..n1 {
                if occupied_focks[1][(k, pair.j)].abs() > 1e-6 {
                    let other = &ab_pairs[ab_lookup[pair.i * n1 + k]];
                    let s_a = pair.ca.transpose() * &other.ca;
                    let s_b = pair.cb.transpose() * &other.cb;
                    residual -=
                        (&s_a * &other.t * s_b.transpose()) * occupied_focks[1][(k, pair.j)];
                }
            }
            largest = largest.max(residual.amax());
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
        for s in 0..2 {
            for (pair, t) in same_pairs[s].iter_mut().zip(next_same[s].drain(..)) {
                pair.t = (&t - t.transpose()) * 0.5;
            }
        }
        for (pair, t) in ab_pairs.iter_mut().zip(next_ab) {
            pair.t = t;
        }
        iterations = iteration + 1;
        if largest < options.amplitude_tolerance {
            converged = true;
            break;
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
            energy += 0.5 * pair.k.component_mul(&pair.t).sum();
            virtual_density += &pair.c * (&pair.t * pair.t.transpose()) * pair.c.transpose();
        }
    }
    for pair in &ab_pairs {
        energy += pair.k.component_mul(&pair.t).sum();
        virtual_density += &pair.ca * (&pair.t * pair.t.transpose()) * pair.ca.transpose();
        virtual_density += &pair.cb * (pair.t.transpose() * &pair.t) * pair.cb.transpose();
    }

    let mut occupied_density = DMatrix::<f64>::zeros(high, high);
    for p in 0..high {
        let ref_occ = if p < low { 2. } else { 1. };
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
            let mut value = 0.;
            for k in 0..n_s {
                if k != i && k != j {
                    let ik = &same_pairs[s][same_lookup[s][i * n_s + k]];
                    let jk = &same_pairs[s][same_lookup[s][j * n_s + k]];
                    let a = same_spin_amplitude(ik, i, k);
                    let b = same_spin_amplitude(jk, j, k);
                    let s_ov = ik.c.transpose() * &jk.c;
                    value -= 0.5 * a.component_mul(&(&s_ov * b * s_ov.transpose())).sum();
                }
            }
            if s == 0 {
                for k in 0..n1 {
                    let ik = &ab_pairs[ab_lookup[i * n1 + k]];
                    let jk = &ab_pairs[ab_lookup[j * n1 + k]];
                    let sa = ik.ca.transpose() * &jk.ca;
                    let sb = ik.cb.transpose() * &jk.cb;
                    value -= ik.t.component_mul(&(&sa * &jk.t * sb.transpose())).sum();
                }
            } else {
                for k in 0..n0 {
                    let ki = &ab_pairs[ab_lookup[k * n1 + i]];
                    let kj = &ab_pairs[ab_lookup[k * n1 + j]];
                    let sa = ki.ca.transpose() * &kj.ca;
                    let sb = ki.cb.transpose() * &kj.cb;
                    value -= ki.t.component_mul(&(&sa * &kj.t * sb.transpose())).sum();
                }
            }
            value
        });
        let correction = &rotations[s]
            * ((&local_density + local_density.transpose()) * 0.5)
            * rotations[s].transpose();
        for i in 0..n_s {
            for j in 0..n_s {
                occupied_density[(corr[i], corr[j])] += correction[(i, j)];
            }
        }
    }

    let virtual_density = (&virtual_density + virtual_density.transpose()) * 0.5;
    let pno_gap = same_pairs[0]
        .iter()
        .chain(&same_pairs[1])
        .map(|p| p.pno_gap)
        .chain(ab_pairs.iter().map(|p| p.pno_gap))
        .fold(f64::INFINITY, f64::min);
    let mut pno_counts: Vec<usize> = same_pairs[0]
        .iter()
        .chain(&same_pairs[1])
        .map(|p| p.eps.len())
        .collect();
    pno_counts.extend(ab_pairs.iter().map(|p| p.eps_a.len().max(p.eps_b.len())));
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

fn calculate_open_shell(
    integrals: &MolecularIntegrals,
    reference: &MeanField,
    frozen: &[usize],
    options: &Options,
) -> Result<LocalResult> {
    let ctx = &integrals.context;
    let m = integrals.m();
    let nocc = reference.particles;
    let high = nocc[0].max(nocc[1]);
    let v = m - high;
    let v_mat = reference.model_orbitals.map(|x| x.re);
    let (state, occupied_density, iterations, domains, memory) =
        open_shell_state(integrals, &v_mat, nocc, frozen, options)?;
    let virtual_block = state
        .virtual_density
        .view((high, high), (v, v))
        .into_owned();
    let (values, vectors) = real_eigen((&virtual_block + virtual_block.transpose()) * 0.5)?;
    let mut transform = ctx.allocate::<f64>(product(&[m, m])?)?;
    for i in 0..m {
        for j in 0..m {
            transform.as_mut_slice()[i * m + j] = if i < high && j < high {
                f64::from(i == j)
            } else if i >= high && j >= high {
                vectors[(i - high, v - 1 - (j - high))]
            } else {
                0.
            };
        }
    }
    let mut density = ctx.allocate::<f64>(product(&[high, high])?)?;
    for i in 0..high {
        for j in 0..high {
            density.as_mut_slice()[i * high + j] = occupied_density[(i, j)];
        }
    }
    let occupations: Vec<_> = (0..high).map(|i| occupied_density[(i, i)]).collect();
    let values: Vec<_> = values.into_iter().rev().collect();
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
    Ok(LocalResult {
        mp2: Mp2Result {
            correlation_energy: state.correlation_energy,
            occupied_occupations: ctx.copy_slice(&occupations)?,
            virtual_occupations: ctx.copy_slice(&values)?,
            rotation: transform,
            occupied_density: density,
        },
        pno_counts,
        iterations,
        domains,
        _memory: memory,
    })
}
