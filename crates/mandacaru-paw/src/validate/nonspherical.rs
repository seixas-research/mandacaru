//! The nonspherical check of the one-center terms of a dataset, on frozen orbitals and with no SCF:
//! the energy functional of a density built from the dataset's own partial waves, evaluated by
//! the engine's one-center code and again by a direct numerical integration that shares none of
//! its angular or radial machinery.
//!
//! A state is a set of orbitals `psi = sum_a c_a phi_a Y_a` of the first reference of each
//! channel (an orbital may mix `l`: a hybrid, or `p` with `d`), so the density matrix `D` of the
//! dual partial waves is `sum_k f_k c^k c^k^T` and the all-electron and smooth densities are
//! exact sums of products of partial waves. The identity
//! `E_AE[n] = E~[n~ + n^] + E1[n1] - E~1[n~1 + n^]` then holds to quadrature accuracy for every
//! `L` of the densities, and the one-center pieces of the engine are:
//!
//! * **Hartree.** The engine's `1/2 dX . Delta W . dX` ([`onsite_remainder`], the tensor the
//!   crystal contracts) against `E_H[dn_AE] - E_H[dn~ + dn^]`, with `dn = n(D) - n(D0)`, computed
//!   by projecting both densities on the real harmonics (angular rule of degree 47), forming the
//!   compensation `dn^_LM = q_LM g_L` from the moments of `dn_AE - dn~` and solving the radial
//!   Poisson equation of every `L` on the dataset table.
//! * **Exchange-correlation.** The engine's [`SphereXc`] energy `E_xc[n1 + n_c] - E_xc[n~1 + n~_c]`
//!   (the production rule, and the rule of degree 47 on every node) against the same energy on the
//!   degree-47 rule with the gradient formed by finite differences: the radial derivative of the
//!   partial waves by a sixth-order stencil and the tangential one by displacing the direction.
//!
//! The energy of the compensated smooth density in all space (the grid's part of the crystal) is
//! the same single-center integral in both columns, so the check is of what the crystal adds to
//! it: the tensor and the sphere evaluator.
use crate::{
    atom_terms::view,
    data::Species,
    invalid,
    multipole::shape_at,
    onecenter::{Basis, Projector},
    onecenter_dataset::{onsite_remainder, partials},
    onecenter_xc::{real_from_complex, SphereXc, SPHERE_DEGREE},
    pair_tables::layout,
    record::PawDataset,
};
use mandacaru_math::{angular, Context, Result};
use mandacaru_models::{functional, xc::point_batch_as};
use nalgebra::{DMatrix, Matrix3};
use num_complex::Complex64;
use std::f64::consts::PI;

/// The angular function of an orbital for each `l` it holds.
pub type Angular = Box<dyn Fn([f64; 3]) -> f64>;

/// One orbital: its electrons and, for each `l`, the angular function multiplying the first
/// reference's radial partial wave of that channel.
pub struct Orbital {
    pub electrons: f64,
    pub parts: Vec<(usize, Angular)>,
}

/// A frozen state of the sphere.
pub struct State {
    pub label: String,
    pub orbitals: Vec<Orbital>,
}

fn s_orbital(u: [f64; 3]) -> f64 {
    let _ = u;
    1. / (4. * PI).sqrt()
}
fn p_orbital(axis: usize) -> Angular {
    Box::new(move |u| (3. / (4. * PI)).sqrt() * u[axis])
}
fn hybrid(signs: [f64; 3]) -> Vec<(usize, Angular)> {
    vec![
        (0, Box::new(|u: [f64; 3]| 0.5 * s_orbital(u))),
        (
            1,
            Box::new(move |u: [f64; 3]| {
                0.5 * (3. / (4. * PI)).sqrt()
                    * (signs[0] * u[0] + signs[1] * u[1] + signs[2] * u[2])
            }),
        ),
    ]
}

/// The states of the check: occupations of `s` and `p` a bond or a p shell makes (`L` up to 2),
/// and a mixed `p`-`d` orbital that carries `L` up to 4.
pub fn states() -> Vec<State> {
    let s = |electrons: f64| Orbital {
        electrons,
        parts: vec![(0, Box::new(s_orbital) as Angular)],
    };
    let p = |electrons: f64, axis: usize| Orbital {
        electrons,
        parts: vec![(1, p_orbital(axis))],
    };
    let h = |electrons: f64, signs: [f64; 3]| Orbital {
        electrons,
        parts: hybrid(signs),
    };
    vec![
        State {
            label: "2s1 2px1 2py1 2pz1 (spherical, L = 0)".into(),
            orbitals: vec![s(1.), p(1., 0), p(1., 1), p(1., 2)],
        },
        State {
            label: "2s2 2px2 (L = 0, 2)".into(),
            orbitals: vec![s(2.), p(2., 0)],
        },
        State {
            label: "2s2 2px1 2py1 (L = 0, 2)".into(),
            orbitals: vec![s(2.), p(1., 0), p(1., 1)],
        },
        State {
            label: "bond hybrids h1^2 h2 h3 (L = 0, 1, 2)".into(),
            orbitals: vec![
                h(2., [1., 1., 1.]),
                h(1., [1., -1., -1.]),
                h(1., [-1., 1., -1.]),
            ],
        },
        State {
            label: "2s2 + (0.8 pz + 0.6 d_xz)^2 (L = 0 .. 4)".into(),
            orbitals: vec![
                s(2.),
                Orbital {
                    electrons: 2.,
                    parts: vec![
                        (
                            1,
                            Box::new(|u: [f64; 3]| 0.8 * (3. / (4. * PI)).sqrt() * u[2]) as Angular,
                        ),
                        (
                            2,
                            Box::new(|u: [f64; 3]| 0.6 * (15. / (4. * PI)).sqrt() * u[0] * u[2])
                                as Angular,
                        ),
                    ],
                },
            ],
        },
    ]
}

/// The terms of one state, in Hartree.
#[derive(Clone, Debug)]
pub struct Report {
    pub label: String,
    /// `E_H[dn_AE] - E_H[dn~ + dn^]` by direct integration, for each `L`.
    pub hartree_numeric_by_l: Vec<(usize, f64)>,
    /// The size of the extrapolation of the trapezoid rule in the numeric Hartree: its error bar.
    pub hartree_extrapolation: f64,
    /// The engine's `1/2 dX . Delta W . dX`.
    pub hartree_engine: f64,
    /// `E_xc[n1 + n_c]` and `E_xc[n~1 + n~_c]` by direct integration, `D` minus the reference.
    pub xc_ae: f64,
    pub xc_smooth: f64,
    /// The engine at the production rule and at degree 47 on every node, `D` minus the reference.
    pub xc_engine: f64,
    pub xc_engine_fine: f64,
}

impl Report {
    pub fn hartree_numeric(&self) -> f64 {
        self.hartree_numeric_by_l.iter().map(|x| x.1).sum()
    }
    pub fn hartree_residue(&self) -> f64 {
        self.hartree_engine - self.hartree_numeric()
    }
    pub fn xc_numeric(&self) -> f64 {
        self.xc_ae - self.xc_smooth
    }
    /// Engine at degree 47 minus the direct integration: an implementation difference.
    pub fn xc_implementation(&self) -> f64 {
        self.xc_engine_fine - self.xc_numeric()
    }
    /// Production rule minus the degree-47 rule of the same code: a quadrature difference.
    pub fn xc_quadrature(&self) -> f64 {
        self.xc_engine - self.xc_engine_fine
    }
}

fn lebedev47() -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
    let (u, w) = crate::lebedev::octahedral_rule(47, &Matrix3::identity())
        .ok_or_else(|| invalid("no angular rule of degree 47"))?;
    let scale = 4. * PI / w.iter().sum::<f64>();
    Ok((
        (0..w.len()).map(|j| [u[0][j], u[1][j], u[2][j]]).collect(),
        w.iter().map(|x| x * scale).collect(),
    ))
}

/// The real-layout density matrix of `state` and the reference's.
fn density_matrices(species: &Species, state: &State) -> Result<(DMatrix<f64>, DMatrix<f64>)> {
    let (directions, weights) = lebedev47()?;
    let projectors = layout(&view(species));
    let n = projectors.len();
    let mut d = DMatrix::<f64>::zeros(n, n);
    for orbital in &state.orbitals {
        let mut c = vec![0.; n];
        for (a, q) in projectors.iter().enumerate() {
            if q.radial != 0 {
                continue;
            }
            if let Some((_, f)) = orbital.parts.iter().find(|(l, _)| *l == q.l) {
                c[a] = directions
                    .iter()
                    .zip(&weights)
                    .map(|(u, w)| w * f(*u) * angular::cartesian(q.l, q.m, *u))
                    .sum();
            }
        }
        for a in 0..n {
            for b in 0..n {
                d[(a, b)] += orbital.electrons * c[a] * c[b];
            }
        }
    }
    let mut d0 = DMatrix::<f64>::zeros(n, n);
    for (a, qa) in projectors.iter().enumerate() {
        for (b, qb) in projectors.iter().enumerate() {
            if qa.channel == qb.channel && qa.m == qb.m {
                d0[(a, b)] = species.channels[qa.channel].reference[(qa.radial, qb.radial)];
            }
        }
    }
    Ok((d, d0))
}

/// `integral f_a f_b f_c dOmega` of three real harmonics.
fn triple(
    a: (usize, i32),
    b: (usize, i32),
    c: (usize, i32),
    rule: &(Vec<[f64; 3]>, Vec<f64>),
) -> f64 {
    rule.0
        .iter()
        .zip(&rule.1)
        .map(|(u, w)| {
            w * angular::cartesian(a.0, a.1, *u)
                * angular::cartesian(b.0, b.1, *u)
                * angular::cartesian(c.0, c.1, *u)
        })
        .sum()
}

/// `1/2 integral f v[g] r^2 dr` of the multipole `l`: `v[g]` the radial Poisson solution of the
/// density `g Y_LM` (`4 pi / (2L + 1)` over `r_<^L / r_>^{L+1}`), trapezoid rule on the nodes `r`.
fn poisson_energy(r: &[f64], f: &[f64], g: &[f64], l: usize) -> f64 {
    let n = r.len();
    let (lf, two) = (l as f64, 2.);
    // The piece inside the first node: the density taken constant there (it is finite at the
    // nucleus for `L = 0`), integrated exactly.
    let mut inner = vec![0.; n];
    inner[0] = g[0] * r[0].powf(lf + 3.) / (lf + 3.);
    let mut outer = vec![0.; n];
    for k in 1..n {
        let h = r[k] - r[k - 1];
        inner[k] = inner[k - 1]
            + 0.5 * h * (g[k] * r[k].powf(lf + two) + g[k - 1] * r[k - 1].powf(lf + two));
    }
    for k in (0..n - 1).rev() {
        let h = r[k + 1] - r[k];
        outer[k] = outer[k + 1]
            + 0.5 * h * (g[k] * r[k].powf(1. - lf) + g[k + 1] * r[k + 1].powf(1. - lf));
    }
    let mut sum = 0.;
    for k in 0..n {
        let v =
            4. * PI / (2. * lf + 1.) * (inner[k] * r[k].powf(-lf - 1.) + outer[k] * r[k].powf(lf));
        let weight = if k == 0 || k == n - 1 {
            0.5 * (if k == 0 {
                r[1] - r[0]
            } else {
                r[n - 1] - r[n - 2]
            })
        } else {
            0.5 * (r[k + 1] - r[k - 1])
        };
        sum += weight * f[k] * v * r[k] * r[k];
    }
    let v0 = 4. * PI / (2. * lf + 1.) * (inner[0] * r[0].powf(-lf - 1.) + outer[0] * r[0].powf(lf));
    sum += f[0] * v0 * r[0].powi(3) / 3.;
    0.5 * sum
}

/// The Hartree of the density difference: `[(L, E_H[dn_AE] - E_H[dn~ + dn^])]` by direct
/// integration at the node spacing and at twice it, extrapolated for the second-order error of
/// the trapezoid rule.
fn hartree_numeric(
    ds: &PawDataset,
    projectors: &[crate::pair_tables::Projector],
    delta: &DMatrix<f64>,
) -> Result<(Vec<(usize, f64)>, f64)> {
    let waves = partials(ds)?;
    // The box ends where the difference of the all-electron and the compensated smooth densities
    // is zero for good (every `r_cut` and the compensation radius, with a margin): both are
    // neutral in every multipole there, so what lies beyond cancels exactly in their energy, and a
    // reference wave that does not decay (a scattering one at zero energy) is left out.
    let reach = waves
        .iter()
        .map(|p| p.r_cut)
        .fold(ds.compensation_radius, f64::max)
        + 0.5;
    let all = ds.r.as_slice();
    let grid = all.partition_point(|&x| x <= reach).max(16);
    let r_all = &all[..grid];
    let rule = lebedev47()?;
    let lmax = 2 * projectors.iter().map(|p| p.l).max().unwrap_or(0);
    let wave = |q: &crate::pair_tables::Projector, ae: bool| -> Result<&[f64]> {
        let p = waves
            .iter()
            .find(|p| p.l == q.l)
            .ok_or_else(|| invalid("a projector's channel is not in the dataset"))?;
        let all = if ae { &p.ae } else { &p.ps };
        let full = ds.r.as_slice().len();
        Ok(&all[q.radial * full..q.radial * full + grid])
    };
    let mut out = Vec::new();
    let mut correction = 0f64;
    for l in 0..=lmax {
        let mut ae = vec![0.; grid];
        let mut ps = vec![0.; grid];
        let mut total = 0.;
        for m in -(l as i32)..=l as i32 {
            ae.iter_mut().for_each(|x| *x = 0.);
            ps.iter_mut().for_each(|x| *x = 0.);
            for (a, qa) in projectors.iter().enumerate() {
                for (b, qb) in projectors.iter().enumerate() {
                    let d = delta[(a, b)];
                    if d == 0. {
                        continue;
                    }
                    let g = triple((qa.l, qa.m), (qb.l, qb.m), (l, m), &rule);
                    if g.abs() < 1e-14 {
                        continue;
                    }
                    let (wa, wb) = (wave(qa, true)?, wave(qb, true)?);
                    let (pa, pb) = (wave(qa, false)?, wave(qb, false)?);
                    for k in 0..grid {
                        ae[k] += d * g * wa[k] * wb[k];
                        ps[k] += d * g * pa[k] * pb[k];
                    }
                }
            }
            // The compensation: moments of the difference, spread on the shape of this `L`.
            let moment: f64 = (1..grid)
                .map(|k| {
                    let h = r_all[k] - r_all[k - 1];
                    let f = |i: usize| (ae[i] - ps[i]) * r_all[i].powi(l as i32 + 2);
                    0.5 * h * (f(k) + f(k - 1))
                })
                .sum();
            let smooth: Vec<f64> = (0..grid)
                .map(|k| ps[k] + moment * shape_at(r_all[k], ds.compensation_radius, l))
                .collect();
            let sum: Vec<f64> = (0..grid).map(|k| ae[k] + smooth[k]).collect();
            let diff: Vec<f64> = (0..grid).map(|k| ae[k] - smooth[k]).collect();
            let at = |stride: usize| -> f64 {
                let idx: Vec<usize> = (0..grid).step_by(stride).collect();
                let r: Vec<f64> = idx.iter().map(|&k| r_all[k]).collect();
                let pick = |v: &[f64]| -> Vec<f64> { idx.iter().map(|&k| v[k]).collect() };
                poisson_energy(&r[1..], &pick(&diff)[1..], &pick(&sum)[1..], l)
            };
            let (e1, e2, e4) = (at(1), at(2), at(4));
            let (r1, r2) = (e1 + (e1 - e2) / 3., e2 + (e2 - e4) / 3.);
            let value = r1 + (r1 - r2) / 15.;
            correction += ((r1 - r2) / 15.).abs();
            total += value;
        }
        out.push((l, total));
    }
    Ok((out, correction))
}

/// The engine's `1/2 dX . Delta W . dX` of the real-layout difference `delta`.
fn hartree_engine(
    ctx: &Context,
    ds: &PawDataset,
    projectors: &[crate::pair_tables::Projector],
    delta: &DMatrix<f64>,
) -> Result<f64> {
    let n = projectors.len();
    let complex: Vec<Projector> = projectors
        .iter()
        .map(|q| Projector {
            l: q.l,
            m: q.m,
            index: q.radial,
            real: false,
        })
        .collect();
    let tensor = onsite_remainder(ctx, ds, Basis::Dual, &complex)?.exchange_symmetrized();
    let lmax = projectors.iter().map(|p| p.l).max().unwrap_or(0);
    let tables: Vec<DMatrix<Complex64>> =
        (0..=lmax).map(real_from_complex).collect::<Result<_>>()?;
    // `U[x, a]` between the real-harmonic projector `x` and the complex one `a`.
    let mut unitary = DMatrix::<Complex64>::zeros(n, n);
    for (x, qx) in projectors.iter().enumerate() {
        for (a, qa) in projectors.iter().enumerate() {
            if qx.l == qa.l && qx.radial == qa.radial {
                let l = qx.l as i32;
                unitary[(x, a)] = tables[qx.l][((qx.m + l) as usize, (qa.m + l) as usize)];
            }
        }
    }
    let d = delta.map(|v| Complex64::new(v, 0.));
    let dx = unitary.adjoint() * d * &unitary;
    let mut energy = 0.;
    for ab in 0..n * n {
        let (a, b) = (ab / n, ab % n);
        let row = &tensor.data[ab * n * n..(ab + 1) * n * n];
        let mut y = Complex64::new(0., 0.);
        for (cd, w) in row.iter().enumerate() {
            y += *w * dx[(cd / n, cd % n)];
        }
        energy += 0.5 * (dx[(a, b)] * y).re;
    }
    Ok(energy)
}

/// A sixth-order central first derivative on a uniform table, lower orders at the ends.
fn derivative(values: &[f64], h: f64) -> Vec<f64> {
    let n = values.len();
    (0..n)
        .map(|k| {
            if k >= 3 && k + 3 < n {
                (45. * (values[k + 1] - values[k - 1]) - 9. * (values[k + 2] - values[k - 2])
                    + (values[k + 3] - values[k - 3]))
                    / (60. * h)
            } else if k >= 1 && k + 1 < n {
                (values[k + 1] - values[k - 1]) / (2. * h)
            } else if k == 0 {
                (values[1] - values[0]) / h
            } else {
                (values[n - 1] - values[n - 2]) / h
            }
        })
        .collect()
}

/// `E_xc` of one side (all-electron or smooth) over the sphere's nodes, by direct integration.
fn xc_numeric_side(
    ctx: &Context,
    species: &Species,
    name: &str,
    d: &DMatrix<f64>,
    all_electron: bool,
) -> Result<f64> {
    let kind = functional(name)?.semilocal;
    let projectors = layout(&view(species));
    let p = projectors.len();
    let r = species.ionic.knots.as_slice();
    let h = r[1] - r[0];
    let inside = species.xc_reference.inside;
    let zeros = vec![0.; r.len()];
    let core: &[f64] = if all_electron {
        species.core_density.as_deref().unwrap_or(&zeros)
    } else {
        species.xc_core.values.as_slice()
    };
    let core_slope = derivative(core, h);
    let waves: Vec<&[f64]> = projectors
        .iter()
        .map(|q| {
            let c = &species.channels[q.channel];
            if all_electron {
                &c.ae[q.radial]
            } else {
                &c.ps[q.radial]
            }
            .as_slice()
        })
        .collect();
    let slopes: Vec<Vec<f64>> = waves.iter().map(|w| derivative(w, h)).collect();
    let (directions, weights) = lebedev47()?;
    // The harmonics at the directions and at the four displaced ones.
    const DELTA: f64 = 1e-4;
    let tangents = |u: [f64; 3]| -> ([f64; 3], [f64; 3]) {
        let pick = if u[0].abs() < 0.9 {
            [1., 0., 0.]
        } else {
            [0., 1., 0.]
        };
        let dot = pick[0] * u[0] + pick[1] * u[1] + pick[2] * u[2];
        let mut t1 = [
            pick[0] - dot * u[0],
            pick[1] - dot * u[1],
            pick[2] - dot * u[2],
        ];
        let norm = (t1[0] * t1[0] + t1[1] * t1[1] + t1[2] * t1[2]).sqrt();
        t1 = t1.map(|x| x / norm);
        let t2 = [
            u[1] * t1[2] - u[2] * t1[1],
            u[2] * t1[0] - u[0] * t1[2],
            u[0] * t1[1] - u[1] * t1[0],
        ];
        (t1, t2)
    };
    let displaced = |u: [f64; 3], t: [f64; 3], s: f64| -> [f64; 3] {
        let v = [
            u[0] + s * DELTA * t[0],
            u[1] + s * DELTA * t[1],
            u[2] + s * DELTA * t[2],
        ];
        let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        v.map(|x| x / norm)
    };
    let harmonics = |u: [f64; 3]| -> Vec<f64> {
        projectors
            .iter()
            .map(|q| angular::cartesian(q.l, q.m, u))
            .collect()
    };
    let y0: Vec<Vec<f64>> = directions.iter().map(|u| harmonics(*u)).collect();
    let y_shift: Vec<[Vec<f64>; 4]> = directions
        .iter()
        .map(|u| {
            let (t1, t2) = tangents(*u);
            [
                harmonics(displaced(*u, t1, 1.)),
                harmonics(displaced(*u, t1, -1.)),
                harmonics(displaced(*u, t2, 1.)),
                harmonics(displaced(*u, t2, -1.)),
            ]
        })
        .collect();
    let form = |phi: &[f64], y: &[f64]| -> f64 {
        let mut value = 0.;
        for a in 0..p {
            for b in 0..p {
                let x = d[(a, b)];
                if x != 0. {
                    value += x * phi[a] * y[a] * phi[b] * y[b];
                }
            }
        }
        value
    };
    let mut energy = 0.;
    let n = directions.len();
    for k in 0..inside {
        let radius = r[k];
        let w_r = {
            let lo = if k == 0 { 0. } else { r[k] - r[k - 1] };
            let hi = if k + 1 < inside { r[k + 1] - r[k] } else { 0. };
            0.5 * (lo + hi) * radius * radius
        };
        if w_r == 0. {
            continue;
        }
        let phi: Vec<f64> = (0..p).map(|a| waves[a][k]).collect();
        // The radial derivative of the density from the partial waves' own: `2 sum D phi' phi Y Y`.
        let slope: Vec<f64> = (0..p).map(|a| slopes[a][k]).collect();
        let mut values = Vec::with_capacity(7 * n);
        for j in 0..n {
            let rho = form(&phi, &y0[j]);
            let mut d_radial = 0.;
            for a in 0..p {
                for b in 0..p {
                    let x = d[(a, b)];
                    if x != 0. {
                        d_radial +=
                            x * (slope[a] * phi[b] + phi[a] * slope[b]) * y0[j][a] * y0[j][b];
                    }
                }
            }
            let t1 = (form(&phi, &y_shift[j][0]) - form(&phi, &y_shift[j][1])) / (2. * DELTA);
            let t2 = (form(&phi, &y_shift[j][2]) - form(&phi, &y_shift[j][3])) / (2. * DELTA);
            let total = rho + core[k];
            let radial = d_radial + core_slope[k];
            let sigma = 0.25 * (radial * radial + (t1 * t1 + t2 * t2) / (radius * radius));
            let up = (0.5 * total).max(0.);
            values.extend_from_slice(&[up, up, sigma, sigma, sigma, 0., 0.]);
        }
        let out = point_batch_as::<f64>(ctx, kind, &values, species.relativistic_exchange)?;
        for j in 0..n {
            energy += weights[j] * w_r * out.as_slice()[8 * j];
        }
    }
    Ok(energy)
}

/// Every term of every state of [`states`] for `ds`.
pub fn check(ctx: &Context, ds: &PawDataset) -> Result<Vec<Report>> {
    let species = Species::from_dataset(ctx, ds, false, true)?;
    let projectors = layout(&view(&species));
    let production = SphereXc::<f64>::new(&species, &ds.xc, SPHERE_DEGREE)?;
    let fine = SphereXc::<f64>::with_radial_stride(&species, &ds.xc, 47, Some(1))?;
    let mut out = Vec::new();
    let mut reference = None;
    for state in states() {
        let (d, d0) = density_matrices(&species, &state)?;
        let delta = &d - &d0;
        let (numeric, extrapolation) = hartree_numeric(ds, &projectors, &delta)?;
        let engine = hartree_engine(ctx, ds, &projectors, &delta)?;
        let sides = |matrix: &DMatrix<f64>| -> Result<(f64, f64)> {
            Ok((
                xc_numeric_side(ctx, &species, &ds.xc, matrix, true)?,
                xc_numeric_side(ctx, &species, &ds.xc, matrix, false)?,
            ))
        };
        let (ref_ae, ref_ps, ref_prod, ref_fine) = match reference {
            Some(r) => r,
            None => {
                let (a, s) = sides(&d0)?;
                let r = (
                    a,
                    s,
                    production.evaluate(ctx, std::slice::from_ref(&d0))?.energy,
                    fine.evaluate(ctx, std::slice::from_ref(&d0))?.energy,
                );
                reference = Some(r);
                r
            }
        };
        let (ae, ps) = sides(&d)?;
        out.push(Report {
            label: state.label,
            hartree_numeric_by_l: numeric,
            hartree_extrapolation: extrapolation,
            hartree_engine: engine,
            xc_ae: ae - ref_ae,
            xc_smooth: ps - ref_ps,
            xc_engine: production.evaluate(ctx, std::slice::from_ref(&d))?.energy - ref_prod,
            xc_engine_fine: fine.evaluate(ctx, std::slice::from_ref(&d))?.energy - ref_fine,
        });
    }
    Ok(out)
}
