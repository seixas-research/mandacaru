//! The analytic forces of a crystal on the atom-centered grid: the lattice version of the
//! molecular gradient. At the converged orbitals the derivative of the total energy with respect
//! to an atom is the derivative of the energy functional at fixed orbital coefficients with the
//! orthonormality constraint (the energy-weighted overlap term). Every term is a sum over the grid
//! points: the basis images moving (value, gradient and Hessian of each Bloch image, with its
//! phase), the points moving with their owner, the nuclear and Hartree fields of the atoms, the
//! partition weights among the lattice images, and the Ewald repulsion of the nuclei.
use super::{
    ewald::{ALPHA, NUCLEAR_REACH},
    grid::PeriodicGrid,
    solid::{Solid, State},
};
use crate::{
    atom_centered::partition::step, atom_centered::partition::step_slope, real::MolecularReal,
};
use mandacaru_basis::Basis;
use mandacaru_math::Result;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

const SKIP: f64 = 4.56;

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The derivative of the normalized weight of the owner (a cell atom, image `own`) at `point`
/// carried by that atom, with respect to every image it depends on: `(image, d/dx)`.
pub(super) fn weight_derivatives(
    images: &[[f64; 3]],
    point: [f64; 3],
    own: usize,
) -> Vec<(usize, [f64; 3])> {
    let ni = images.len();
    let r: Vec<f64> = images.iter().map(|x| distance(point, *x)).collect();
    let unit = |j: usize| -> [f64; 3] {
        std::array::from_fn(|k| (point[k] - images[j][k]) / r[j].max(1e-300))
    };
    let rmin = r.iter().cloned().fold(f64::INFINITY, f64::min);
    // Only the images within SKIP times the farthest image in play can enter a cell function.
    let rfar = r
        .iter()
        .cloned()
        .filter(|&x| x < SKIP * rmin)
        .fold(0., f64::max);
    let candidates: Vec<usize> = (0..ni).filter(|&c| r[c] < SKIP * rfar).collect();
    let mut slope: std::collections::HashMap<usize, [f64; 3]> = std::collections::HashMap::new();
    // The cell function of image j and its derivative into `out` (sparse).
    let cell = |j: usize, out: &mut std::collections::HashMap<usize, [f64; 3]>| -> f64 {
        let mut factors = vec![];
        for &c in &candidates {
            if c == j || r[c] >= SKIP * r[j] {
                continue;
            }
            let d = distance(images[j], images[c]);
            let u = (r[j] - r[c]) / d;
            if step(u) == 0. {
                // One vanishing factor zeroes the cell function and its derivative.
                return 0.;
            }
            factors.push((c, u, d));
        }
        let steps: Vec<f64> = factors.iter().map(|&(_, u, _)| step(u)).collect();
        let value: f64 = steps.iter().product();
        if value == 0. {
            return 0.;
        }
        for (index, &(c, u, d)) in factors.iter().enumerate() {
            let slope_u = step_slope(u);
            if slope_u == 0. {
                continue;
            }
            let others: f64 = steps
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != index)
                .map(|(_, v)| *v)
                .product();
            let ds = slope_u * others;
            if ds == 0. {
                continue;
            }
            let e: [f64; 3] =
                std::array::from_fn(|k| (images[j][k] - images[c][k]) / d.max(1e-300));
            let (rj, rc) = (unit(j), unit(c));
            let mut targets = vec![own];
            if j != own {
                targets.push(j);
            }
            if c != own && c != j {
                targets.push(c);
            }
            for b in targets {
                let mut du = [0.; 3];
                for k in 0..3 {
                    let (mut dra, mut drc, mut dist) = (0., 0., 0.);
                    if b == own {
                        dra += rj[k];
                        drc += rc[k];
                    }
                    if b == j {
                        dra -= rj[k];
                        dist += e[k];
                    }
                    if b == c {
                        drc -= rc[k];
                        dist -= e[k];
                    }
                    du[k] = (dra - drc) / d - u * dist / d;
                }
                let entry = out.entry(b).or_insert([0.; 3]);
                for k in 0..3 {
                    entry[k] += ds * du[k];
                }
            }
        }
        value
    };
    let mut total = 0.;
    let mut dtotal: std::collections::HashMap<usize, [f64; 3]> = std::collections::HashMap::new();
    let mut own_value = 0.;
    for j in 0..ni {
        if r[j] >= SKIP * rmin {
            continue;
        }
        let mut local = std::collections::HashMap::new();
        let v = cell(j, &mut local);
        total += v;
        for (b, d) in &local {
            let e = dtotal.entry(*b).or_insert([0.; 3]);
            for k in 0..3 {
                e[k] += d[k];
            }
        }
        if j == own {
            own_value = v;
            slope = local;
        }
    }
    let mut keys: Vec<usize> = dtotal.keys().cloned().collect();
    for k in slope.keys() {
        if !dtotal.contains_key(k) {
            keys.push(*k);
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys.into_iter()
        .map(|b| {
            let s = slope.get(&b).cloned().unwrap_or([0.; 3]);
            let t = dtotal.get(&b).cloned().unwrap_or([0.; 3]);
            (
                b,
                std::array::from_fn(|k| s[k] / total - own_value * t[k] / (total * total)),
            )
        })
        .collect()
}

/// The force on each nucleus from the Ewald repulsion `E_nn` (Hartree/Bohr, minus its gradient).
pub(super) fn nuclear_repulsion_forces(
    solid: &Solid<impl MolecularReal>,
    grid: &PeriodicGrid,
) -> Vec<[f64; 3]> {
    let z: Vec<f64> = solid.charges.clone();
    let sa = ALPHA.sqrt();
    let mut force = vec![[0.; 3]; z.len()];
    for (a, rule) in grid.rules.iter().enumerate() {
        for (j, image) in grid.images.iter().enumerate() {
            let r: [f64; 3] = std::array::from_fn(|k| rule.center[k] - image[k]);
            let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            if d < 1e-9 || d >= NUCLEAR_REACH {
                continue;
            }
            let f = z[a]
                * z[grid.image_of[j] as usize]
                * (libm::erfc(sa * d) / (d * d)
                    + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d);
            for k in 0..3 {
                force[a][k] += f * r[k] / d;
            }
        }
    }
    let volume = grid.cell.volume;
    for (_, g) in &solid.es.gvectors {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let (mut re, mut im) = (0., 0.);
        let phases: Vec<f64> = grid
            .rules
            .iter()
            .map(|r| g[0] * r.center[0] + g[1] * r.center[1] + g[2] * r.center[2])
            .collect();
        for (a, ph) in phases.iter().enumerate() {
            re += z[a] * ph.cos();
            im += z[a] * ph.sin();
        }
        let prefactor = 4. * PI / volume * (-g2 / (4. * ALPHA)).exp() / g2;
        for (a, ph) in phases.iter().enumerate() {
            // -dE/dR_a = -prefactor 2 Re[conj(S) i G z_a e^{i ph}] = 2 prefactor z_a G Im[conj(S) e^{i ph}]
            let imag = re * ph.sin() - im * ph.cos();
            for k in 0..3 {
                force[a][k] += 2. * prefactor * z[a] * g[k] * imag;
            }
        }
    }
    force
}

type Cx<R> = Complex<R>;

/// The derivative `dE_nn/d eps` of the Ewald repulsion with respect to a homogeneous strain.
fn nuclear_repulsion_virial(
    solid: &Solid<impl MolecularReal>,
    grid: &PeriodicGrid,
) -> [[f64; 3]; 3] {
    let z: Vec<f64> = solid.charges.clone();
    let sa = ALPHA.sqrt();
    let mut vir = [[0.; 3]; 3];
    for (a, rule) in grid.rules.iter().enumerate() {
        for (j, image) in grid.images.iter().enumerate() {
            let r: [f64; 3] = std::array::from_fn(|k| rule.center[k] - image[k]);
            let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
            if d < 1e-9 || d >= NUCLEAR_REACH {
                continue;
            }
            let f = z[a]
                * z[grid.image_of[j] as usize]
                * (libm::erfc(sa * d) / (d * d)
                    + 2. * (ALPHA / PI).sqrt() * (-ALPHA * d * d).exp() / d);
            for i in 0..3 {
                for k in 0..3 {
                    vir[i][k] -= 0.5 * f * r[i] * r[k] / d;
                }
            }
        }
    }
    let volume = grid.cell.volume;
    for (_, g) in &solid.es.gvectors {
        let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
        let (mut re, mut im) = (0., 0.);
        for (a, rule) in grid.rules.iter().enumerate() {
            let ph = g[0] * rule.center[0] + g[1] * rule.center[1] + g[2] * rule.center[2];
            re += z[a] * ph.cos();
            im += z[a] * ph.sin();
        }
        let e = 4. * PI / volume * (-g2 / (4. * ALPHA)).exp() / g2 * (re * re + im * im);
        for i in 0..3 {
            for k in 0..3 {
                let delta = if i == k { 1. } else { 0. };
                vir[i][k] += e * (-delta + 2. * g[i] * g[k] / g2 + g[i] * g[k] / (2. * ALPHA));
            }
        }
    }
    let total: f64 = z.iter().sum();
    for (i, row) in vir.iter_mut().enumerate() {
        row[i] += PI * total * total / (2. * ALPHA * volume);
    }
    vir
}

/// The analytic forces (Hartree/Bohr) of the converged `state`.
pub fn forces<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    basis: &Basis,
) -> Result<Vec<[f64; 3]>> {
    Ok(derivatives(solid, state, basis, false)?.0)
}

/// Which terms of the energy functional [`derivatives_of`] differentiates at fixed orbital
/// coefficients: the whole functional of a converged state, or one piece of the energy of a
/// generalized (variational) density, each pass fed by a pseudo-state whose bands are the
/// eigenvectors of one symmetric matrix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    /// Every term, the Ewald repulsion of the nuclei included.
    All,
    /// The kinetic energy (with its scalar-relativistic kernel) and the nuclear attraction.
    OneBody,
    /// The overlap term alone: the bands carry minus the energy-weighted density.
    Overlap,
    /// The Hartree energy of the state's density (potential `hartree`, density `adjoint_density`).
    Hartree,
}

impl Part {
    fn kernel(self) -> bool {
        matches!(self, Part::All | Part::OneBody)
    }
    fn nuclear(self) -> bool {
        matches!(self, Part::All | Part::OneBody)
    }
    fn hartree(self) -> bool {
        matches!(self, Part::All | Part::Hartree)
    }
}

/// The analytic forces (Hartree/Bohr) and, when asked, the stress `(1/V) dE/d eps` (Hartree/Bohr^3)
/// of the converged `state`.
pub fn derivatives<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    basis: &Basis,
    stress: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    derivatives_of(solid, state, basis, stress, Part::All)
}

/// [`derivatives`] of one [`Part`] of the energy functional (a part other than `All` has no
/// stress and leaves the Ewald repulsion out).
pub fn derivatives_of<R: MolecularReal>(
    solid: &Solid<R>,
    state: &State<R>,
    basis: &Basis,
    stress: bool,
    part: Part,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    let (forces, sigma) = derivatives_core(solid, &[(state, part)], basis, stress)?;
    Ok((forces, sigma))
}

/// The forces (and, for a single pass of the whole functional, the stress) of one or several
/// passes in one sweep of the grid. Each pass is a state and the [`Part`] of the energy it
/// differentiates; the image loop (the Hessian of every basis function in reach, the dominant cost)
/// is linear in the per-point vectors of the passes, so it runs once on their sum, and the
/// partition-weight derivative runs once on the sum of their integrands.
pub(super) fn derivatives_core<R: MolecularReal>(
    solid: &Solid<R>,
    passes: &[(&State<R>, Part)],
    basis: &Basis,
    stress: bool,
) -> Result<(Vec<[f64; 3]>, Option<[[f64; 3]; 3]>)> {
    if stress && (passes.len() != 1 || passes[0].1 != Part::All) {
        return Err(crate::invalid(
            "the stress of a part of the energy is not built",
        ));
    }
    let grid = &solid.grid;
    let n = grid.len();
    let atoms = grid.rules.len();
    let m = basis.orbitals.len();
    let nk = solid.kpoints.len();
    let two = R::constant(2.);
    let half = R::constant(0.5);
    let ctx_radius: Vec<f64> = basis
        .orbitals
        .iter()
        .map(|o| match &o.radial {
            mandacaru_basis::Radial::Numerical(t) => t.radius(),
            _ => f64::INFINITY,
        })
        .collect();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (o, orbital) in basis.orbitals.iter().enumerate() {
        by_atom[orbital.atom].push(o);
    }
    let largest: Vec<f64> = by_atom
        .iter()
        .map(|orbs| orbs.iter().map(|&o| ctx_radius[o]).fold(0., f64::max))
        .collect();
    // The reach of an atom's functions and (scalar-relativistic) of its potential.
    let largest: Vec<f64> = largest
        .iter()
        .enumerate()
        .map(|(a, &r)| match basis.zora.get(a) {
            Some(Some(v)) => r.max(v.radius()),
            _ => r,
        })
        .collect();
    let any_kernel = passes.iter().any(|(_, part)| part.kernel());
    // What each pass needs before the sweep: the fields, the exact-exchange terms, the bands in
    // use of each block with their weights and coefficient matrices.
    struct Prep<R: MolecularReal> {
        nuclear_fields: Vec<Vec<[R; 3]>>,
        hartree_fields: Vec<Vec<[R; 3]>>,
        exact: Option<super::exchange::Terms<R>>,
        used: Vec<Vec<usize>>,
        wf: Vec<Vec<R>>,
        cmat: Vec<nalgebra::DMatrix<Cx<R>>>,
        blocks: usize,
    }
    let preps: Vec<Prep<R>> = passes
        .iter()
        .map(|&(state, part)| {
            let blocks = state.channels * nk;
            let nuclear_fields = if part.nuclear() {
                solid.es.nuclear_fields(grid, &solid.charges)
            } else {
                vec![vec![[R::ZERO; 3]; n]; atoms]
            };
            let hartree_fields = if part.hartree() {
                solid.es.hartree_fields(grid, &state.adjoint_density)
            } else {
                vec![vec![[R::ZERO; 3]; n]; atoms]
            };
            let exact = if state.exchange_fraction > 0. {
                Some(solid.exchange_terms(state)?)
            } else {
                None
            };
            let used: Vec<Vec<usize>> = (0..blocks)
                .map(|b| {
                    (0..m)
                        .filter(|&i| state.occupations[b][i].mag() > R::constant(1e-14))
                        .collect()
                })
                .collect();
            let wf: Vec<Vec<R>> = (0..blocks)
                .map(|b| {
                    let k = b % nk;
                    used[b]
                        .iter()
                        .map(|&i| R::constant(solid.kpoints[k].weight) * state.occupations[b][i])
                        .collect()
                })
                .collect();
            let cmat: Vec<nalgebra::DMatrix<Cx<R>>> = (0..blocks)
                .map(|b| {
                    nalgebra::DMatrix::from_fn(m, used[b].len(), |a, i| {
                        state.coefficients[b][(a, used[b][i])]
                    })
                })
                .collect();
            Ok(Prep {
                nuclear_fields,
                hartree_fields,
                exact,
                used,
                wf,
                cmat,
                blocks,
            })
        })
        .collect::<Result<_>>()?;
    let blocks_max = preps.iter().map(|p| p.blocks).max().unwrap_or(0);
    let chunk = 256;
    type Out<R> = (Vec<[R; 3]>, [[R; 3]; 3]);
    let parts: Vec<Result<Out<R>>> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|block_index| {
            let first = block_index * chunk;
            let count = chunk.min(n - first);
            let mut dedr = vec![[R::ZERO; 3]; atoms];
            let mut dedr_other = vec![[R::ZERO; 3]; atoms];
            let mut vir = [[R::ZERO; 3]; 3];
            // Band values at the chunk, per pass and block.
            let sub = |c: &super::bloch::Cx<R>| super::bloch::Cx {
                re: c.re.columns(first, count).into_owned(),
                im: c.im.as_ref().map(|i| i.columns(first, count).into_owned()),
            };
            type Bands<R> = (nalgebra::DMatrix<R>, nalgebra::DMatrix<R>);
            let mut psi: Vec<Vec<Bands<R>>> = vec![];
            let mut dpsi: Vec<Vec<[Bands<R>; 3]>> = vec![];
            for prep in &preps {
                let mut p_psi = vec![];
                let mut p_dpsi = vec![];
                for b in 0..prep.blocks {
                    let bl = &solid.bloch[b % nk];
                    p_psi.push(sub(&bl.value).bands(&prep.cmat[b]));
                    p_dpsi.push(std::array::from_fn(|i| {
                        sub(&bl.gradient[i]).bands(&prep.cmat[b])
                    }));
                }
                psi.push(p_psi);
                dpsi.push(p_dpsi);
            }
            for g in 0..count {
                let point = first + g;
                let owner = grid.owner[point] as usize;
                let p = grid.points[point];
                let w = R::constant(grid.weight[point]);
                let kernel_g = if !any_kernel {
                    R::ZERO
                } else if solid.kernel.is_empty() {
                    R::ONE
                } else {
                    solid.kernel[point]
                };
                // The per-block vectors of every pass, summed into one set: the image loop is
                // linear in them.
                let mut xs: Vec<Vec<Cx<R>>> =
                    vec![vec![Cx::new(R::ZERO, R::ZERO); m]; blocks_max];
                let mut ys: Vec<[Vec<Cx<R>>; 3]> = (0..blocks_max)
                    .map(|_| std::array::from_fn(|_| vec![Cx::new(R::ZERO, R::ZERO); m]))
                    .collect();
                let mut per_pass: Vec<(R, R, R, R)> = Vec::with_capacity(passes.len());
                for (ip, &(state, part)) in passes.iter().enumerate() {
                    let prep = &preps[ip];
                    let pass_kernel = if part.kernel() { kernel_g } else { R::ZERO };
                    let nuclear_g = if part.nuclear() {
                        solid.es.nuclear[point]
                    } else {
                        R::ZERO
                    };
                    let mut rho_g = R::ZERO;
                    let mut kin = R::ZERO;
                    let mut ovl = R::ZERO;
                    for b in 0..prep.blocks {
                        let ch = b / nk;
                        let s = state.scalar[ch][point] + state.hartree[point] + nuclear_g;
                        let u: [R; 3] = if state.vector.get(ch).is_none_or(|v| v[0].is_empty()) {
                            [R::ZERO; 3]
                        } else {
                            std::array::from_fn(|i| state.vector[ch][i][point])
                        };
                        let tau = if state.tau_slope.is_empty() {
                            R::ZERO
                        } else {
                            state.tau_slope[ch][point]
                        };
                        let mut a0 = vec![Cx::new(R::ZERO, R::ZERO); m];
                        let mut a1: [Vec<Cx<R>>; 3] =
                            std::array::from_fn(|_| vec![Cx::new(R::ZERO, R::ZERO); m]);
                        let mut b0 = vec![Cx::new(R::ZERO, R::ZERO); m];
                        let mut ax = vec![Cx::new(R::ZERO, R::ZERO); m];
                        for (i, &band) in prep.used[b].iter().enumerate() {
                            let f = prep.wf[b][i];
                            let fe = f * state.eigenvalues[b][band];
                            let v = Cx::new(psi[ip][b].0[(g, i)], psi[ip][b].1[(g, i)]);
                            rho_g += f * v.norm_sqr();
                            ovl += fe * v.norm_sqr();
                            let dv: [Cx<R>; 3] = std::array::from_fn(|c| {
                                Cx::new(dpsi[ip][b][c].0[(g, i)], dpsi[ip][b][c].1[(g, i)])
                            });
                            for c in 0..3 {
                                kin += half * f * dv[c].norm_sqr();
                            }
                            if let Some(ex) = &prep.exact {
                                // The exchange operator acting on the band, conjugated like `s psi`.
                                let action =
                                    Cx::new(ex.action[b].0[(point, i)], ex.action[b].1[(point, i)]);
                                for mu in 0..m {
                                    ax[mu] +=
                                        prep.cmat[b][(mu, i)] * action.conj() * Cx::new(f, R::ZERO);
                                }
                            }
                            for mu in 0..m {
                                let coefficient = prep.cmat[b][(mu, i)];
                                a0[mu] += coefficient * v.conj() * Cx::new(f, R::ZERO);
                                b0[mu] += coefficient * v.conj() * Cx::new(fe, R::ZERO);
                                for c in 0..3 {
                                    a1[c][mu] += coefficient * dv[c].conj() * Cx::new(f, R::ZERO);
                                }
                            }
                        }
                        for mu in 0..m {
                            let mut t = a0[mu] * Cx::new(s, R::ZERO) - b0[mu] + ax[mu];
                            for c in 0..3 {
                                t += a1[c][mu] * Cx::new(u[c], R::ZERO);
                                ys[b][c][mu] += a0[mu] * Cx::new(two * u[c], R::ZERO)
                                    + a1[c][mu] * Cx::new(pass_kernel + tau, R::ZERO);
                            }
                            xs[b][mu] += t;
                        }
                    }
                    per_pass.push((rho_g, kin, ovl, nuclear_g));
                }
                let kin_kernel: R = passes
                    .iter()
                    .zip(&per_pass)
                    .filter(|((_, part), _)| part.kernel())
                    .map(|(_, v)| v.1)
                    .sum();
                // The images: phase, gradient and Hessian of every function in reach.
                for at in 0..atoms {
                    let c = &grid.rules[at].center;
                    let delta: [f64; 3] =
                        std::array::from_fn(|k| grid.rules[owner].center[k] - c[k]);
                    for t in grid
                        .cell
                        .translations_around(delta, grid.rules[owner].reach + largest[at])
                    {
                        let q: [f64; 3] = std::array::from_fn(|k| p[k] - t.vector[k]);
                        if let (true, Some(Some(potential))) = (any_kernel, basis.zora.get(at)) {
                            // The kernel follows the atom image: dk/dR = -k^2/(2c^2) grad V.
                            let image: [f64; 3] =
                                std::array::from_fn(|k| grid.rules[at].center[k] + t.vector[k]);
                            let (_, dv) = mandacaru_basis::zora_source(potential, p, image);
                            let slope = mandacaru_basis::zora_kernel_slope(kernel_g.report());
                            for j in 0..3 {
                                let term = w * kin_kernel * R::constant(-slope * dv[j]);
                                dedr[at][j] += term;
                                dedr_other[owner][j] -= term;
                                if stress {
                                    for l in 0..3 {
                                        let sep = image[l] - grid.rules[owner].center[l];
                                        vir[j][l] += term * R::constant(sep);
                                    }
                                }
                            }
                        }
                        for &o in &by_atom[at] {
                            let orbital = &basis.orbitals[o];
                            let d2: f64 = (0..3).map(|k| (q[k] - orbital.center[k]).powi(2)).sum();
                            if d2 > ctx_radius[o] * ctx_radius[o] {
                                continue;
                            }
                            let qr = q.map(R::constant);
                            let Some((gr, hs)) = orbital.derivatives_in(qr) else {
                                return Err(crate::invalid(
                                    "the second derivatives of this basis function are not available",
                                ));
                            };
                            for b in 0..blocks_max {
                                let k = &solid.kpoints[b % nk];
                                let angle = 2.
                                    * PI
                                    * (0..3).map(|i| k.fraction[i] * t.n[i] as f64).sum::<f64>();
                                let e = Cx::new(R::constant(angle.cos()), R::constant(angle.sin()));
                                let xe = xs[b][o] * e;
                                let ye: [Cx<R>; 3] = std::array::from_fn(|i| ys[b][i][o] * e);
                                for j in 0..3 {
                                    let mut term = -two * (xe.re * gr[j]);
                                    for i in 0..3 {
                                        term -= ye[i].re * hs[i][j];
                                    }
                                    dedr[orbital.atom][j] += w * term;
                                    dedr_other[owner][j] -= w * term;
                                    if stress {
                                        for l in 0..3 {
                                            let sep = grid.rules[at].center[l] + t.vector[l]
                                                - grid.rules[owner].center[l];
                                            vir[j][l] += w * term * R::constant(sep);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Explicit fields (nuclei, Hartree, exact exchange) and the integrand of the
                // partition weights, pass by pass.
                let mut f_g = R::ZERO;
                for (ip, &(state, part)) in passes.iter().enumerate() {
                    let prep = &preps[ip];
                    let (rho_g, kin, ovl, nuclear_g) = per_pass[ip];
                    let pass_kernel = if part.kernel() { kernel_g } else { R::ZERO };
                    let wr = w * rho_g;
                    for j in 0..3 {
                        let (mut nuc_total, mut hart_total) = (R::ZERO, R::ZERO);
                        for a in 0..atoms {
                            nuc_total += prep.nuclear_fields[a][point][j];
                            hart_total += prep.hartree_fields[a][point][j];
                            dedr[a][j] -= wr * prep.nuclear_fields[a][point][j]
                                + half * wr * prep.hartree_fields[a][point][j];
                        }
                        dedr_other[owner][j] += wr * nuc_total + half * wr * hart_total;
                    }
                    if let Some(ex) = &prep.exact {
                        for j in 0..3 {
                            let mut total = R::ZERO;
                            for a in 0..atoms {
                                total += ex.field[a][point][j];
                                dedr[a][j] -= half * w * ex.field[a][point][j];
                            }
                            dedr_other[owner][j] += half * w * total;
                        }
                    }
                    f_g += state.energy_density[point]
                        + pass_kernel * kin
                        + (nuclear_g + state.hartree[point]) * rho_g
                        + prep.exact.as_ref().map_or(R::ZERO, |ex| ex.density[point])
                        - ovl;
                }
                // The partition weights: the integrand against the derivative of the weight.
                let factor = R::constant(grid.weight[point] / grid.share[point]) * f_g;
                for (j, d) in weight_derivatives(&grid.images, p, owner) {
                    let a = grid.image_of[j] as usize;
                    for k in 0..3 {
                        dedr[a][k] += factor * R::constant(d[k]);
                        if stress {
                            for l in 0..3 {
                                let sep = grid.images[j][l] - grid.rules[owner].center[l];
                                vir[k][l] += factor * R::constant(d[k] * sep);
                            }
                        }
                    }
                }
            }
            for a in 0..atoms {
                for k in 0..3 {
                    dedr[a][k] += dedr_other[a][k];
                }
            }
            Ok((dedr, vir))
        })
        .collect();
    let mut total = vec![[R::ZERO; 3]; atoms];
    let mut vir = [[R::ZERO; 3]; 3];
    for part in parts {
        let (d, v) = part?;
        for a in 0..atoms {
            for k in 0..3 {
                total[a][k] += d[a][k];
            }
        }
        for i in 0..3 {
            for j in 0..3 {
                vir[i][j] += v[i][j];
            }
        }
    }
    let mut enn = vec![[0.; 3]; atoms];
    for &(state, part) in passes {
        if let Some(b) = state.nonlocal_b {
            let sigma: Vec<R> = (0..n)
                .map(|g| {
                    (0..3)
                        .map(|a| state.total_gradient[a][g] * state.total_gradient[a][g])
                        .sum()
                })
                .collect();
            let owner: Vec<usize> = grid.owner.iter().map(|&o| o as usize).collect();
            let centers: Vec<[f64; 3]> = grid.rules.iter().map(|r| r.center).collect();
            let (pair, pair_virial) = super::nonlocal::pair_derivatives(
                &grid.points,
                &solid.weight,
                (&state.adjoint_density, &sigma),
                (b, R::WEIGHT_CUTOFF),
                (&grid.cell, state.nonlocal_reach),
                (&owner, &centers),
            );
            for a in 0..atoms {
                for k in 0..3 {
                    total[a][k] += pair[3 * a + k];
                }
            }
            for i in 0..3 {
                for j in 0..3 {
                    vir[i][j] += pair_virial[i][j];
                }
            }
        }
        if part == Part::All {
            for (e, v) in enn.iter_mut().zip(nuclear_repulsion_forces(solid, grid)) {
                for k in 0..3 {
                    e[k] += v[k];
                }
            }
        }
    }
    let forces = (0..atoms)
        .map(|a| std::array::from_fn(|k| -total[a][k].report() + enn[a][k]))
        .collect();
    if !stress {
        return Ok((forces, None));
    }
    let state = passes[0].0;
    let mut explicit = solid
        .es
        .virial(grid, &state.adjoint_density, &solid.charges);
    if let Some(ex) = &preps[0].exact {
        for i in 0..3 {
            for j in 0..3 {
                explicit[i][j] += ex.virial[i][j];
            }
        }
    }
    let enn = nuclear_repulsion_virial(solid, grid);
    let volume = grid.cell.volume;
    let raw: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (vir[i][j] + explicit[i][j]).report() + enn[i][j])
    });
    let sigma =
        std::array::from_fn(|i| std::array::from_fn(|j| 0.5 * (raw[i][j] + raw[j][i]) / volume));
    Ok((forces, Some(sigma)))
}
