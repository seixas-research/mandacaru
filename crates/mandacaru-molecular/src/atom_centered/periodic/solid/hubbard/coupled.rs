//! The coupled-perturbed linear response of a crystal's Loewdin shells to their uniform shift:
//! the first-order density matrix of every block under a perturbation `V` of the Fock matrix,
//! `dD_pq = (f_p - f_q) / (e_p - e_q) F1_pq` in the band basis with the Fermi-surface term of a
//! smeared state (`-df/de` on the diagonal and on nearly degenerate pairs) and the shift of the
//! chemical potential that keeps the particle number, and the self-consistency of the first-order
//! potential: `F1 = V + K[dD]`, the exact second derivative of the energy along a change of the
//! density matrix, formed on the points of the SCF itself (the Hartree map and the
//! exchange-correlation point kernel applied to the change of the density and of its gradient,
//! the Loewdin shell kernel of the `+U` model). Nothing is a difference of SCFs.
//!
//! With `W = sqrt(w)` the pair weights, `Pi` the projector that removes the chemical-potential
//! direction (the diagonal `sqrt(g)` of each set of blocks sharing one particle number), `dD =
//! -W Pi v` and `Op v = v + Pi W K[W v]`, the solve `Op v = Pi W V` is a symmetric positive
//! problem in the k-weighted inner product (conjugate gradient); the shell populations then follow
//! from `dD`. A restricted or collinear state with the plain grid or the space group is covered, a
//! hybrid functional too (its kernel is the exchange operator of the density change, applied
//! through the eigenvectors of that change, spinor states too) and a meta-GGA (the kinetic energy
//! density is a variable of the point kernel); the pair term of rVV10 is linearized exactly
//! (`periodic::nonlocal::Kernel`, the second derivative of the pair-sum energy), and a magnetized
//! spinor state has the noncollinear kernel of the four Pauli densities
//! (`noncollinear_gga::directional_replayed`; a meta-GGA: the Hessian of
//! `noncollinear_meta::hessian` on the change of the twenty fields, the Pauli kinetic densities
//! included). What none of these covers keeps the finite
//! difference of two shifted runs (`hubbard_coupled_refusal`).
use super::super::fock::{average_scalar, average_vector};
use super::super::spinor::{assemble, average_axial, SpinorState};
use super::super::{Matrix, Options, Solid, State};
use super::response::{constraint_blocks, pair_weights, PairWeights};
use super::spinor::SpinorOccupations;
use crate::atom_centered::periodic::bloch::Cx;
use crate::atom_centered::periodic::nonlocal::Kernel;
use crate::{invalid, real::MolecularReal};
use mandacaru_math::{gemm::real_product, linalg::eigen, raised_tolerance, Result};
use mandacaru_models::noncollinear_gga::{Fields, Semilocal as Noncollinear};
use mandacaru_models::noncollinear_meta::{self, MetaFields, R2scanRelativistic};
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;

/// The relative residual of the conjugate-gradient solve and the multiple of the rounding unit it
/// is never under.
const RESIDUAL: f64 = 1e-9;
const RESIDUAL_UNITS: u32 = 64;
/// The most iterations of the solve.
const ITERATIONS: usize = 200;

/// The packed upper triangle of a symmetric 7 x 7 matrix (`up, down, uu, ud, dd, tau_up, tau_down`;
/// the kinetic rows are zero for a functional without them).
const PACKED: usize = 28;
fn packed(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 7 - a * (a + 1) / 2 + b
}

/// The band values at the points: real and imaginary planes (`points x bands`).
type Plane<R> = (DMatrix<R>, DMatrix<R>);

/// `A B` of two complex matrices held as planes.
fn complex_product<R: MolecularReal>(a: &Plane<R>, b: &Plane<R>) -> Plane<R> {
    let re = real_product(&a.0, &b.0) - real_product(&a.1, &b.1);
    let im = real_product(&a.0, &b.1) + real_product(&a.1, &b.0);
    (re, im)
}

fn planes<R: MolecularReal>(a: &Matrix<R>) -> Plane<R> {
    (a.map(|z| z.re), a.map(|z| z.im))
}

/// The converged state a coupled-perturbed operator is built on: the bands of a collinear state
/// (one or two channels) or of a spinor state (`2m` components, one electron per band, no
/// magnetization).
struct Ground<'a, R: MolecularReal> {
    coefficients: &'a [Matrix<R>],
    occupations: &'a [Vec<R>],
    eigenvalues: &'a [Vec<R>],
    channels: usize,
    degeneracy: f64,
    exchange: Option<(f64, f64)>,
    spinor: bool,
    /// A spinor state with a magnetization: the kernel is the noncollinear one of the four Pauli
    /// densities.
    magnetic: bool,
}

/// The ground state of the rVV10 pair term: its linearization and the gradient of the total
/// ground density.
struct NonlocalPart<R: MolecularReal> {
    kernel: Kernel<R>,
    gradient: [Vec<R>; 3],
}

/// The noncollinear point function of a magnetized spinor state and its reference at every point
/// (the 16 Pauli fields and the tape of the point function's Hessians; `None` below the density
/// cutoff).
struct Magnetization<R: MolecularReal> {
    point: Option<Noncollinear>,
    entries: Vec<Option<(Fields<R>, Vec<R>)>>,
    /// A meta-GGA: the packed upper triangle (`KINETIC_PACKED` numbers) of the 20 x 20 Hessian of
    /// the noncollinear point function at every point (`None` below the density cutoff).
    kinetic: Vec<Option<Vec<R>>>,
}

/// The number of quantities of the noncollinear meta-GGA point (charge, magnetization, their
/// gradients, kinetic density and spin kinetic density).
const KINETIC_FIELDS: usize = noncollinear_meta::K;
/// The packed upper triangle of its symmetric Hessian.
const KINETIC_PACKED: usize = KINETIC_FIELDS * (KINETIC_FIELDS + 1) / 2;

/// `sum_p conj(a_p) t_p` at every point (real and imaginary parts).
fn pair_sum<R: MolecularReal>(a: &Plane<R>, t: &Plane<R>) -> (Vec<R>, Vec<R>) {
    let (n, m) = (a.0.nrows(), a.0.ncols());
    let mut re = vec![R::ZERO; n];
    let mut im = vec![R::ZERO; n];
    for p in 0..m {
        for g in 0..n {
            re[g] += a.0[(g, p)] * t.0[(g, p)] + a.1[(g, p)] * t.1[(g, p)];
            im[g] += a.0[(g, p)] * t.1[(g, p)] - a.1[(g, p)] * t.0[(g, p)];
        }
    }
    (re, im)
}

/// The four Pauli components of the spinor pair sums `uu = conj(up) t_up`, `dd`, `ud = conj(up)
/// t_down`, `du = conj(down) t_up` (the real part of `conj(psi) sigma_c t`), scaled by `scale`
/// and added to `target`.
fn add_pauli<R: MolecularReal>(
    target: &mut [Vec<R>],
    scale: R,
    uu: &(Vec<R>, Vec<R>),
    dd: &(Vec<R>, Vec<R>),
    ud: &(Vec<R>, Vec<R>),
    du: &(Vec<R>, Vec<R>),
) {
    for g in 0..uu.0.len() {
        target[0][g] += scale * (uu.0[g] + dd.0[g]);
        target[1][g] += scale * (ud.0[g] + du.0[g]);
        target[2][g] += scale * (ud.1[g] - du.1[g]);
        target[3][g] += scale * (uu.0[g] - dd.0[g]);
    }
}

/// The coupled-perturbed operator of one converged state.
struct Coupled<'a, R: MolecularReal> {
    solid: &'a Solid<R>,
    ground: Ground<'a, R>,
    channels: usize,
    nk: usize,
    m: usize,
    n: usize,
    gradient: bool,
    /// `sqrt(w_pq)` and `sqrt(g_p)` of every block.
    root_w: Vec<DMatrix<R>>,
    root_g: Vec<Vec<R>>,
    constraints: Vec<Vec<usize>>,
    /// The squared norm `sum_b w_k sum_p g_p` of each set's chemical-potential direction.
    constraint_norm: Vec<R>,
    /// The band values and gradients at the points of every block, per spinor component (one for
    /// a collinear state).
    values: Vec<Vec<Plane<R>>>,
    slopes: Vec<Vec<[Plane<R>; 3]>>,
    /// The point kernel of the exchange-correlation functional (`[point][15]` second partials,
    /// `[point][3]` first partials of the gradient invariants, the ground-state gradients).
    second: Vec<R>,
    first: Vec<R>,
    gradients: Vec<Vec<R>>,
    symmetry: Option<&'a super::super::super::grid::Symmetric>,
    shell_kernel: bool,
    /// A meta-GGA: the kinetic energy density is a variable of the kernel.
    meta: bool,
    /// The exact-exchange fraction and range of a hybrid functional (its kernel is the exchange
    /// operator of the density change).
    exchange: Option<(f64, f64)>,
    /// The rVV10 pair term (a gradient functional with nonlocal correlation).
    nonlocal: Option<NonlocalPart<R>>,
    /// The noncollinear kernel of a magnetized spinor state.
    magnetization: Option<Magnetization<R>>,
}

impl<'a, R: MolecularReal> Coupled<'a, R> {
    fn new(solid: &'a Solid<R>, ground: Ground<'a, R>, options: &Options) -> Result<Self> {
        let definition = mandacaru_models::functional(&options.functional)?;
        let kind = definition.semilocal;
        let gradient = kind.gradient();
        let ao = solid.m();
        let (m, n, nk) = (
            ground.coefficients[0].ncols(),
            solid.grid.len(),
            solid.kpoints.len(),
        );
        let channels = ground.channels;
        let blocks = channels * nk;
        let mut root_w = Vec::with_capacity(blocks);
        let mut root_g: Vec<Vec<R>> = Vec::with_capacity(blocks);
        for b in 0..blocks {
            let PairWeights { w, g } = pair_weights(
                &ground.eigenvalues[b],
                &ground.occupations[b],
                options.smearing,
                ground.degeneracy,
            );
            root_w.push(w.map(|v| if v > R::ZERO { v.root() } else { R::ZERO }));
            root_g.push(g.iter().map(|v| v.root()).collect());
        }
        let constraints = constraint_blocks(options, channels, nk);
        let constraint_norm = constraints
            .iter()
            .map(|set| {
                set.iter()
                    .map(|&b| {
                        R::constant(solid.kpoints[b % nk].weight)
                            * root_g[b].iter().map(|v| *v * *v).sum::<R>()
                    })
                    .sum::<R>()
            })
            .collect();
        // The band values and gradients at the points, and the ground-state spin densities.
        let mut values = Vec::with_capacity(blocks);
        let mut slopes = Vec::with_capacity(blocks);
        let mut rho: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; n]).collect();
        let mut grho: Vec<[Vec<R>; 3]> = (0..channels)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
            .collect();
        let meta = kind.meta();
        let mut tau: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; n]).collect();
        for b in 0..blocks {
            let (k, ch) = (b % nk, b / nk);
            let wk = R::constant(solid.kpoints[k].weight);
            let c = &ground.coefficients[b];
            let bloch = solid.bloch_k(k);
            let components: Vec<Matrix<R>> = if ground.spinor {
                vec![c.rows(0, ao).into_owned(), c.rows(ao, ao).into_owned()]
            } else {
                vec![c.clone()]
            };
            let mut block_values = Vec::with_capacity(components.len());
            let mut block_slopes = Vec::with_capacity(components.len());
            for part_c in &components {
                let value = bloch.value.bands(part_c);
                for p in 0..m {
                    let f = wk * ground.occupations[b][p];
                    if f <= R::constant(1e-14) {
                        continue;
                    }
                    for g in 0..n {
                        rho[ch][g] += f
                            * (value.0[(g, p)] * value.0[(g, p)]
                                + value.1[(g, p)] * value.1[(g, p)]);
                    }
                }
                if gradient {
                    let parts: [Plane<R>; 3] =
                        std::array::from_fn(|a| bloch.gradient[a].bands(part_c));
                    for (a, part) in parts.iter().enumerate() {
                        for p in 0..m {
                            let f = wk * ground.occupations[b][p] * R::constant(2.);
                            if f <= R::constant(1e-14) {
                                continue;
                            }
                            for g in 0..n {
                                grho[ch][a][g] += f
                                    * (value.0[(g, p)] * part.0[(g, p)]
                                        + value.1[(g, p)] * part.1[(g, p)]);
                                if meta {
                                    tau[ch][g] += f
                                        * R::constant(0.25)
                                        * (part.0[(g, p)] * part.0[(g, p)]
                                            + part.1[(g, p)] * part.1[(g, p)]);
                                }
                            }
                        }
                    }
                    block_slopes.push(parts);
                }
                block_values.push(value);
            }
            if gradient {
                slopes.push(block_slopes);
            }
            values.push(block_values);
        }
        // A magnetized spinor state averages over the (magnetic) space group the way its
        // self-consistent solution does, whatever its functional.
        let symmetry = if ground.magnetic {
            solid.sym.as_ref()
        } else {
            solid.active_symmetry(ground.exchange.map_or(0., |e| e.0))
        };
        if let Some(sym) = symmetry {
            for c in 0..channels {
                average_scalar(sym, &mut rho[c]);
                if gradient {
                    average_vector(sym, &mut grho[c]);
                }
                if meta {
                    average_scalar(sym, &mut tau[c]);
                }
            }
        }
        // Per-spin densities: a restricted channel is two equal half densities.
        let half = R::constant(0.5);
        let spin = |s: usize| if channels == 1 { 0 } else { s };
        let scale = if channels == 1 { half } else { R::ONE };
        let density = |s: usize, g: usize| rho[spin(s)][g] * scale;
        let slope = |s: usize, a: usize, g: usize| grho[spin(s)][a][g] * scale;
        let mut second = vec![R::ZERO; n * PACKED];
        let mut first = vec![R::ZERO; if gradient { 3 * n } else { 0 }];
        let mut gradients: Vec<Vec<R>> = if gradient {
            (0..6).map(|_| vec![R::ZERO; n]).collect()
        } else {
            vec![]
        };
        // A magnetized spinor state has the noncollinear kernel instead of this scalar one.
        for g in 0..(if ground.magnetic { 0 } else { n }) {
            let (up, dn) = (density(0, g), density(1, g));
            if gradient {
                for k in 0..6 {
                    gradients[k][g] = slope(k / 3, k % 3, g);
                }
            }
            if up + dn <= R::WEIGHT_CUTOFF {
                continue;
            }
            let sigma = if gradient {
                let dot = |s: usize, t: usize| -> R {
                    (0..3).map(|a| slope(s, a, g) * slope(t, a, g)).sum()
                };
                [dot(0, 0), dot(0, 1), dot(1, 1)]
            } else {
                [R::ZERO; 3]
            };
            let row = &mut second[g * PACKED..(g + 1) * PACKED];
            let partials: [R; 7] = if meta {
                let (tu, td) = (tau[spin(0)][g] * scale, tau[spin(1)][g] * scale);
                let (_, first_partials, hessian) =
                    R::point_hessian_meta([up, dn, sigma[0], sigma[1], sigma[2], tu, td], false)?;
                for i in 0..7 {
                    for j in i..7 {
                        row[packed(i, j)] = hessian[i][j];
                    }
                }
                first_partials
            } else {
                let (_, first_partials, hessian) =
                    R::point_hessian(kind, [up, dn, sigma[0], sigma[1], sigma[2]], false)?;
                for i in 0..5 {
                    for j in i..5 {
                        if (i < 2 && j < 2) || gradient {
                            row[packed(i, j)] = hessian[i][j];
                        }
                    }
                }
                std::array::from_fn(|i| if i < 5 { first_partials[i] } else { R::ZERO })
            };
            if gradient {
                first[g * 3..g * 3 + 3].copy_from_slice(&partials[2..5]);
            }
        }
        let shell_kernel = solid
            .hubbard
            .as_ref()
            .is_some_and(|h| h.model.shells.iter().any(|s| s.u != 0. || s.j != 0.));
        // The rVV10 pair term: the total density and its gradient (a restricted channel holds the
        // whole density).
        let nonlocal = match definition.nonlocal_b {
            Some(b) => {
                let total: [Vec<R>; 3] = std::array::from_fn(|a| {
                    (0..n)
                        .map(|g| grho.iter().map(|c| c[a][g]).sum::<R>())
                        .collect()
                });
                let density: Vec<R> = (0..n)
                    .map(|g| rho.iter().map(|c| c[g]).sum::<R>())
                    .collect();
                let sigma: Vec<R> = (0..n)
                    .map(|g| (0..3).map(|a| total[a][g] * total[a][g]).sum::<R>())
                    .collect();
                let kernel = Kernel::new(
                    &solid.grid.points,
                    &solid.weight,
                    (&density, &sigma),
                    (b, R::WEIGHT_CUTOFF),
                    (&solid.grid.cell, options.nonlocal_reach),
                );
                Some(NonlocalPart {
                    kernel,
                    gradient: total,
                })
            }
            None => None,
        };
        let magnetization = if ground.magnetic {
            let (mut rho_c, mut slope_c, mut tau_c) =
                solid.spinor_density(ground.coefficients, ground.occupations, gradient, meta);
            if let Some(sym) = symmetry {
                average_scalar(sym, &mut rho_c[0]);
                if gradient {
                    average_vector(sym, &mut slope_c[0]);
                }
                average_axial(sym, &mut rho_c, &mut slope_c, gradient);
                if meta {
                    average_scalar(sym, &mut tau_c[0]);
                    let mut none: Vec<[Vec<R>; 3]> = (0..4)
                        .map(|_| std::array::from_fn(|_| Vec::new()))
                        .collect();
                    average_axial(sym, &mut tau_c, &mut none, false);
                }
            }
            if meta {
                let kinetic = (0..n)
                    .into_par_iter()
                    .map(|g| {
                        if rho_c[0][g] <= R::WEIGHT_CUTOFF {
                            return Ok(None);
                        }
                        let mut fields = MetaFields {
                            n: rho_c[0][g],
                            m: [rho_c[1][g], rho_c[2][g], rho_c[3][g]],
                            tau: tau_c[0][g],
                            t: [tau_c[1][g], tau_c[2][g], tau_c[3][g]],
                            ..MetaFields::default()
                        };
                        for i in 0..3 {
                            fields.grad_n[i] = slope_c[0][i][g];
                            for a in 0..3 {
                                fields.grad_m[i][a] = slope_c[a + 1][i][g];
                            }
                        }
                        let h = noncollinear_meta::hessian(&R2scanRelativistic(false), &fields)?;
                        let mut packed_h = Vec::with_capacity(KINETIC_PACKED);
                        for i in 0..KINETIC_FIELDS {
                            for j in i..KINETIC_FIELDS {
                                packed_h.push(h[i][j]);
                            }
                        }
                        Ok(Some(packed_h))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(Magnetization {
                    point: None,
                    entries: vec![],
                    kinetic,
                })
            } else {
                let point = Noncollinear::new(&options.functional, false)?;
                let entries = (0..n)
                    .into_par_iter()
                    .map(|g| {
                        if rho_c[0][g] <= R::WEIGHT_CUTOFF {
                            return Ok(None);
                        }
                        let mut fields = Fields {
                            n: rho_c[0][g],
                            m: [rho_c[1][g], rho_c[2][g], rho_c[3][g]],
                            grad_n: [R::ZERO; 3],
                            grad_m: [[R::ZERO; 3]; 3],
                        };
                        if gradient {
                            for i in 0..3 {
                                fields.grad_n[i] = slope_c[0][i][g];
                                for a in 0..3 {
                                    fields.grad_m[i][a] = slope_c[a + 1][i][g];
                                }
                            }
                        }
                        let tape = R::noncollinear_record(&point, &fields)?;
                        Ok(Some((fields, tape)))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Some(Magnetization {
                    point: Some(point),
                    entries,
                    kinetic: vec![],
                })
            }
        } else {
            None
        };
        Ok(Self {
            nonlocal,
            magnetization,
            solid,
            channels,
            nk,
            m,
            n,
            gradient,
            root_w,
            root_g,
            constraints,
            constraint_norm,
            values,
            slopes,
            second,
            first,
            gradients,
            symmetry,
            shell_kernel,
            meta,
            exchange: ground.exchange,
            ground,
        })
    }

    fn weight(&self, b: usize) -> R {
        R::constant(self.solid.kpoints[b % self.nk].weight)
    }

    /// The k-weighted inner product `sum_b w_b Re sum_pq conj(x_pq) y_pq`.
    fn dot(&self, x: &[Matrix<R>], y: &[Matrix<R>]) -> R {
        let mut total = R::ZERO;
        for (b, (a, c)) in x.iter().zip(y).enumerate() {
            let sum: R = a
                .iter()
                .zip(c.iter())
                .map(|(p, q)| p.re * q.re + p.im * q.im)
                .sum();
            total += self.weight(b) * sum;
        }
        total
    }

    /// Removes the chemical-potential direction from the diagonals of every set of blocks.
    fn project(&self, u: &[Matrix<R>]) -> Vec<Matrix<R>> {
        let mut out = u.to_vec();
        for (set, &norm) in self.constraints.iter().zip(&self.constraint_norm) {
            if !(norm > R::ZERO) {
                continue;
            }
            let overlap: R = set
                .iter()
                .map(|&b| {
                    self.weight(b)
                        * (0..self.m)
                            .map(|p| self.root_g[b][p] * u[b][(p, p)].re)
                            .sum::<R>()
                })
                .sum();
            let factor = overlap / norm;
            for &b in set {
                for p in 0..self.m {
                    out[b][(p, p)].re -= self.root_g[b][p] * factor;
                }
            }
        }
        out
    }

    /// The elementwise product with the real `W` of every block.
    fn scaled(&self, u: &[Matrix<R>]) -> Vec<Matrix<R>> {
        u.iter()
            .zip(&self.root_w)
            .map(|(a, w)| Matrix::<R>::from_fn(self.m, self.m, |i, j| a[(i, j)] * w[(i, j)]))
            .collect()
    }

    /// The first-order Fock matrices (band basis) of the density change `d` (band basis):
    /// the Hartree, exchange-correlation and `+U` kernels.
    fn kernel(&self, d: &[Matrix<R>]) -> Result<Vec<Matrix<R>>> {
        if self.magnetization.is_some() {
            return self.kernel_magnetic(d);
        }
        let solid = self.solid;
        let (m, n, nk, channels) = (self.m, self.n, self.nk, self.channels);
        let blocks = channels * nk;
        let mut d_rho: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; n]).collect();
        let mut d_grad: Vec<[Vec<R>; 3]> = (0..channels)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
            .collect();
        let mut d_tau: Vec<Vec<R>> = (0..channels).map(|_| vec![R::ZERO; n]).collect();
        // sum_p Re(conj(a_p) t_p) at every point.
        let overlap = |a: &Plane<R>, t: &Plane<R>| -> Vec<R> {
            let mut out = vec![R::ZERO; n];
            for p in 0..m {
                for g in 0..n {
                    out[g] += a.0[(g, p)] * t.0[(g, p)] + a.1[(g, p)] * t.1[(g, p)];
                }
            }
            out
        };
        for b in 0..blocks {
            let ch = b / nk;
            let wk = self.weight(b);
            let delta = planes(&d[b]);
            for (component, values) in self.values[b].iter().enumerate() {
                let t = complex_product(values, &delta);
                let rho = overlap(values, &t);
                for g in 0..n {
                    d_rho[ch][g] += wk * rho[g];
                }
                if self.gradient {
                    for a in 0..3 {
                        let t = complex_product(&self.slopes[b][component][a], &delta);
                        let part = overlap(values, &t);
                        for g in 0..n {
                            d_grad[ch][a][g] += R::constant(2.) * wk * part[g];
                        }
                    }
                }
                if self.meta {
                    for a in 0..3 {
                        let slope = &self.slopes[b][component][a];
                        let t = complex_product(slope, &delta);
                        let part = overlap(slope, &t);
                        for g in 0..n {
                            d_tau[ch][g] += R::constant(0.5) * wk * part[g];
                        }
                    }
                }
            }
        }
        if let Some(sym) = self.symmetry {
            for c in 0..channels {
                average_scalar(sym, &mut d_rho[c]);
                if self.gradient {
                    average_vector(sym, &mut d_grad[c]);
                }
                if self.meta {
                    average_scalar(sym, &mut d_tau[c]);
                }
            }
        }
        // The Hartree potential of the total change.
        let total: Vec<R> = (0..n)
            .map(|g| d_rho.iter().map(|r| r[g]).fold(R::ZERO, |a, b| a + b))
            .collect();
        let (map, adjoint) = match self.symmetry {
            Some(sym) => (
                solid.es.hartree_sym(&solid.grid, sym, &total)?,
                solid.es.hartree_adjoint_sym(&solid.grid, sym, &total)?,
            ),
            None => (
                solid.es.hartree(&solid.grid, &total)?,
                solid.es.hartree_adjoint(&solid.grid, &total)?,
            ),
        };
        let half = R::constant(0.5);
        let v_h: Vec<R> = map
            .iter()
            .zip(&adjoint)
            .map(|(a, b)| (*a + *b) * half)
            .collect();
        let (mut scalar, mut vector, kinetic) = self.xc_response(&d_rho, &d_grad, &d_tau);
        // The rVV10 pair term acts on the total density change; both spin channels feel it alike.
        if self.nonlocal.is_some() {
            let d_total: [Vec<R>; 3] = std::array::from_fn(|a| {
                (0..n)
                    .map(|g| d_grad.iter().map(|c| c[a][g]).sum::<R>())
                    .collect()
            });
            if let Some((potential, flux)) = self.nonlocal_change(&total, &d_total) {
                for c in 0..channels {
                    for g in 0..n {
                        scalar[c][g] += potential[g];
                        for a in 0..3 {
                            vector[c][a][g] += flux[a][g];
                        }
                    }
                }
            }
        }
        // The shell kernel: the occupation change of the density change, the potential change.
        let mut shell_v: Vec<Vec<DMatrix<R>>> = vec![];
        let mut spinor_v: Vec<Matrix<R>> = vec![];
        if self.shell_kernel && self.ground.spinor {
            spinor_v = self.spinor_shell_fock(d)?;
        } else if self.shell_kernel {
            let ao: Vec<Matrix<R>> = (0..blocks)
                .map(|b| {
                    let c = &self.ground.coefficients[b];
                    c * &d[b] * c.adjoint()
                })
                .collect();
            let dn = solid.hubbard_occupations_of(&ao, channels, 0.);
            let Some(h) = solid.hubbard.as_ref() else {
                return Err(invalid("the shell kernel needs the +U shells"));
            };
            shell_v = vec![vec![]; channels];
            for (s, shell) in h.model.shells.iter().enumerate() {
                let changes: Vec<Matrix<R>> = (0..channels)
                    .map(|c| dn[c][s].map(|x| Complex::new(x, R::ZERO)))
                    .collect();
                let potentials = h.model.shell_linear(&solid.ctx, shell, &changes)?;
                for (c, p) in potentials.into_iter().enumerate() {
                    shell_v[c].push(p.map(|z| z.re));
                }
            }
        }
        let exchange = match self.exchange {
            Some(terms) => self.exchange_change(d, terms)?,
            None => vec![],
        };
        let one = vec![R::ONE; n];
        let mut out = Vec::with_capacity(blocks);
        for b in 0..blocks {
            let (k, ch) = (b % nk, b / nk);
            let bloch = solid.bloch_k(k);
            let v_eff: Vec<R> = (0..n)
                .map(|g| (v_h[g] + scalar[ch][g]) * solid.weight[g])
                .collect();
            let mut f = Cx::cross(&bloch.value, &bloch.value, &v_eff);
            if self.gradient {
                let u: [Vec<R>; 3] = std::array::from_fn(|a| {
                    (0..n).map(|g| vector[ch][a][g] * solid.weight[g]).collect()
                });
                let grad = Cx::combine(&bloch.gradient, &u);
                f += Cx::cross(&bloch.value, &grad, &one);
                f += Cx::cross(&grad, &bloch.value, &one);
            }
            if !shell_v.is_empty() {
                f += solid.hubbard_fock(k, &shell_v[ch]);
            }
            if self.meta {
                let w: Vec<R> = (0..n)
                    .map(|g| half * kinetic[ch][g] * solid.weight[g])
                    .collect();
                for ax in 0..3 {
                    f += Cx::cross(&bloch.gradient[ax], &bloch.gradient[ax], &w);
                }
            }
            if !exchange.is_empty() && !self.ground.spinor {
                f += exchange[b].clone();
            }
            let f = (&f + f.adjoint()).map(|z| z * Complex::new(half, R::ZERO));
            let c = &self.ground.coefficients[b];
            if self.ground.spinor {
                // The scalar kernel acts on both components alike; the spinor shell kernel is
                // the full `2m x 2m` matrix.
                let ao = solid.m();
                let mut full = Matrix::<R>::zeros(2 * ao, 2 * ao);
                full.view_mut((0, 0), (ao, ao)).copy_from(&f);
                full.view_mut((ao, ao), (ao, ao)).copy_from(&f);
                if !spinor_v.is_empty() {
                    full += &spinor_v[b];
                }
                if !exchange.is_empty() {
                    full += &exchange[b];
                }
                let full = (&full + full.adjoint()).map(|z| z * Complex::new(half, R::ZERO));
                out.push(c.adjoint() * full * c);
            } else {
                out.push(c.adjoint() * f * c);
            }
        }
        Ok(out)
    }

    /// The exact-exchange operator (basis representation) of the band-basis density change `d`: the
    /// exchange is linear in the density matrix, so `d = V diag(l) V^dagger` is applied as the
    /// exchange of the orbitals `C V` with the occupations of its positive part minus those of its
    /// negative part.
    fn exchange_change(&self, d: &[Matrix<R>], terms: (f64, f64)) -> Result<Vec<Matrix<R>>> {
        let zero = R::constant(1e-14);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut orbitals = Vec::with_capacity(d.len());
        let mut positive = Vec::with_capacity(d.len());
        let mut negative = Vec::with_capacity(d.len());
        for (b, x) in d.iter().enumerate() {
            let hermitian = (x + x.adjoint()).map(|z| z * half);
            let (values, vectors) = eigen(hermitian)?;
            orbitals.push(self.ground.coefficients[b].clone() * vectors);
            positive.push(
                values
                    .iter()
                    .map(|v| if *v > zero { *v } else { R::ZERO })
                    .collect::<Vec<_>>(),
            );
            negative.push(
                values
                    .iter()
                    .map(|v| if *v < -zero { -*v } else { R::ZERO })
                    .collect::<Vec<_>>(),
            );
        }
        let degeneracy = self.ground.degeneracy;
        // A spinor band holds one electron: its exchange operator is the `2m x 2m` one.
        let (plus, minus) = if self.ground.spinor {
            (
                self.solid
                    .spinor_exchange_matrices(&orbitals, &positive, terms)?
                    .0,
                self.solid
                    .spinor_exchange_matrices(&orbitals, &negative, terms)?
                    .0,
            )
        } else {
            (
                self.solid
                    .exchange_matrices(&orbitals, &positive, terms, degeneracy)?
                    .0,
                self.solid
                    .exchange_matrices(&orbitals, &negative, terms, degeneracy)?
                    .0,
            )
        };
        Ok(plus.iter().zip(&minus).map(|(a, b)| a - b).collect())
    }

    /// The change `(dV, flux)` of the rVV10 potential (charge channel) and of its gradient flux
    /// for the change `d_total` of the total density and `d_gradient` of its gradient.
    #[allow(clippy::type_complexity)]
    fn nonlocal_change(
        &self,
        d_total: &[R],
        d_gradient: &[Vec<R>; 3],
    ) -> Option<(Vec<R>, [Vec<R>; 3])> {
        let part = self.nonlocal.as_ref()?;
        let n = self.n;
        let two = R::constant(2.);
        let d_sigma: Vec<R> = (0..n)
            .map(|g| {
                two * (0..3)
                    .map(|a| part.gradient[a][g] * d_gradient[a][g])
                    .sum::<R>()
            })
            .collect();
        let (d_v, d_s) = part.kernel.apply(d_total, &d_sigma);
        let flux: [Vec<R>; 3] = std::array::from_fn(|a| {
            (0..n)
                .map(|g| {
                    two * (d_s[g] * part.gradient[a][g]
                        + part.kernel.sigma_potential[g] * d_gradient[a][g])
                })
                .collect()
        });
        Some((d_v, flux))
    }

    /// The first-order Fock matrices (band basis) of a magnetized spinor state: the four Pauli
    /// density changes (charge and magnetization vector, and their gradients) through the
    /// noncollinear point kernel, the Hartree potential of the charge change, the rVV10 pair term,
    /// the exchange operator and the shell kernel.
    fn kernel_magnetic(&self, d: &[Matrix<R>]) -> Result<Vec<Matrix<R>>> {
        let solid = self.solid;
        let (n, nk) = (self.n, self.nk);
        let Some(mag) = self.magnetization.as_ref() else {
            return Err(invalid("the magnetized kernel needs the Pauli fields"));
        };
        let mut d_rho: Vec<Vec<R>> = (0..4).map(|_| vec![R::ZERO; n]).collect();
        let mut d_grad: Vec<[Vec<R>; 3]> = (0..4)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; if self.gradient { n } else { 0 }]))
            .collect();
        let mut d_tau: Vec<Vec<R>> = (0..4)
            .map(|_| vec![R::ZERO; if self.meta { n } else { 0 }])
            .collect();
        for b in 0..nk {
            let wk = self.weight(b);
            let delta = planes(&d[b]);
            let (up, dn) = (&self.values[b][0], &self.values[b][1]);
            let (t_up, t_dn) = (complex_product(up, &delta), complex_product(dn, &delta));
            add_pauli(
                &mut d_rho,
                wk,
                &pair_sum(up, &t_up),
                &pair_sum(dn, &t_dn),
                &pair_sum(up, &t_dn),
                &pair_sum(dn, &t_up),
            );
            if self.gradient {
                for a in 0..3 {
                    let (su, sd) = (&self.slopes[b][0][a], &self.slopes[b][1][a]);
                    let (tu, td) = (complex_product(su, &delta), complex_product(sd, &delta));
                    let mut part: Vec<Vec<R>> = (0..4).map(|_| vec![R::ZERO; n]).collect();
                    add_pauli(
                        &mut part,
                        R::constant(2.) * wk,
                        &pair_sum(up, &tu),
                        &pair_sum(dn, &td),
                        &pair_sum(up, &td),
                        &pair_sum(dn, &tu),
                    );
                    for c in 0..4 {
                        d_grad[c][a]
                            .iter_mut()
                            .zip(&part[c])
                            .for_each(|(x, y)| *x += *y);
                    }
                    if self.meta {
                        // The Pauli kinetic densities tau_c = 1/2 sum_i grad psi^+ sigma_c grad psi.
                        add_pauli(
                            &mut d_tau,
                            R::constant(0.5) * wk,
                            &pair_sum(su, &tu),
                            &pair_sum(sd, &td),
                            &pair_sum(su, &td),
                            &pair_sum(sd, &tu),
                        );
                    }
                }
            }
        }
        if let Some(sym) = self.symmetry {
            average_scalar(sym, &mut d_rho[0]);
            if self.gradient {
                average_vector(sym, &mut d_grad[0]);
            }
            average_axial(sym, &mut d_rho, &mut d_grad, self.gradient);
            if self.meta {
                average_scalar(sym, &mut d_tau[0]);
                let mut none: Vec<[Vec<R>; 3]> = (0..4)
                    .map(|_| std::array::from_fn(|_| Vec::new()))
                    .collect();
                average_axial(sym, &mut d_tau, &mut none, false);
            }
        }
        // The Hartree potential of the charge change.
        let (map, adjoint) = match self.symmetry {
            Some(sym) => (
                solid.es.hartree_sym(&solid.grid, sym, &d_rho[0])?,
                solid.es.hartree_adjoint_sym(&solid.grid, sym, &d_rho[0])?,
            ),
            None => (
                solid.es.hartree(&solid.grid, &d_rho[0])?,
                solid.es.hartree_adjoint(&solid.grid, &d_rho[0])?,
            ),
        };
        let half = R::constant(0.5);
        let v_h: Vec<R> = map
            .iter()
            .zip(&adjoint)
            .map(|(a, b)| (*a + *b) * half)
            .collect();
        // The noncollinear point kernel on the change of the 16 fields (20 with the kinetic
        // densities of a meta-GGA).
        let responses = (0..n)
            .into_par_iter()
            .map(|g| {
                let mut change = Fields {
                    n: d_rho[0][g],
                    m: [d_rho[1][g], d_rho[2][g], d_rho[3][g]],
                    grad_n: [R::ZERO; 3],
                    grad_m: [[R::ZERO; 3]; 3],
                };
                if self.gradient {
                    for i in 0..3 {
                        change.grad_n[i] = d_grad[0][i][g];
                        for a in 0..3 {
                            change.grad_m[i][a] = d_grad[a + 1][i][g];
                        }
                    }
                }
                if self.meta {
                    let Some(h) = &mag.kinetic[g] else {
                        return Ok(None);
                    };
                    let mut x = [R::ZERO; KINETIC_FIELDS];
                    x[..16].copy_from_slice(&change.to_array());
                    for c in 0..4 {
                        x[16 + c] = d_tau[c][g];
                    }
                    let mut y = [R::ZERO; KINETIC_FIELDS];
                    let mut at = 0;
                    for i in 0..KINETIC_FIELDS {
                        for j in i..KINETIC_FIELDS {
                            y[i] += h[at] * x[j];
                            if j != i {
                                y[j] += h[at] * x[i];
                            }
                            at += 1;
                        }
                    }
                    let first: [R; 16] = std::array::from_fn(|i| y[i]);
                    return Ok(Some((
                        Fields::from_array(first),
                        [y[16], y[17], y[18], y[19]],
                    )));
                }
                let (Some((fields, tape)), Some(point)) = (&mag.entries[g], &mag.point) else {
                    return Ok(None);
                };
                let p = R::noncollinear_slope(point, tape, fields, &change)?;
                Ok(Some((
                    Fields {
                        n: p.n,
                        m: p.m,
                        grad_n: p.flux_n,
                        grad_m: p.flux_m,
                    },
                    [R::ZERO; 4],
                )))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut scalar: Vec<Vec<R>> = (0..4).map(|_| vec![R::ZERO; n]).collect();
        let mut flux: Vec<[Vec<R>; 3]> = (0..4)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; if self.gradient { n } else { 0 }]))
            .collect();
        let mut kinetic: Vec<Vec<R>> = (0..4)
            .map(|_| vec![R::ZERO; if self.meta { n } else { 0 }])
            .collect();
        for (g, response) in responses.iter().enumerate() {
            let Some((p, tau)) = response else { continue };
            scalar[0][g] = p.n;
            for a in 0..3 {
                scalar[a + 1][g] = p.m[a];
            }
            if self.gradient {
                for i in 0..3 {
                    flux[0][i][g] = p.grad_n[i];
                    for a in 0..3 {
                        flux[a + 1][i][g] = p.grad_m[i][a];
                    }
                }
            }
            if self.meta {
                for c in 0..4 {
                    kinetic[c][g] = tau[c];
                }
            }
        }
        if let Some((potential, charge_flux)) = self.nonlocal_change(&d_rho[0], &d_grad[0]) {
            for g in 0..n {
                scalar[0][g] += potential[g];
                for a in 0..3 {
                    flux[0][a][g] += charge_flux[a][g];
                }
            }
        }
        let spinor_v = if self.shell_kernel {
            self.spinor_shell_fock(d)?
        } else {
            vec![]
        };
        let exchange = match self.exchange {
            Some(terms) => self.exchange_change(d, terms)?,
            None => vec![],
        };
        let one = vec![R::ONE; n];
        let mut out = Vec::with_capacity(nk);
        for b in 0..nk {
            let bloch = solid.bloch_k(b);
            let mut parts: Vec<Matrix<R>> = Vec::with_capacity(4);
            for c in 0..4 {
                let potential: Vec<R> = (0..n)
                    .map(|g| {
                        (scalar[c][g] + if c == 0 { v_h[g] } else { R::ZERO }) * solid.weight[g]
                    })
                    .collect();
                let mut f = Cx::cross(&bloch.value, &bloch.value, &potential);
                if self.gradient {
                    let u: [Vec<R>; 3] = std::array::from_fn(|a| {
                        (0..n).map(|g| flux[c][a][g] * solid.weight[g]).collect()
                    });
                    let grad = Cx::combine(&bloch.gradient, &u);
                    f += Cx::cross(&bloch.value, &grad, &one);
                    f += Cx::cross(&grad, &bloch.value, &one);
                }
                if self.meta {
                    let factor: Vec<R> = (0..n)
                        .map(|g| kinetic[c][g] * half * solid.weight[g])
                        .collect();
                    for a in 0..3 {
                        f += Cx::cross(&bloch.gradient[a], &bloch.gradient[a], &factor);
                    }
                }
                parts.push((&f + f.adjoint()).map(|z| z * Complex::new(half, R::ZERO)));
            }
            let blocks: [Matrix<R>; 4] = [
                parts[0].clone(),
                parts[1].clone(),
                parts[2].clone(),
                parts[3].clone(),
            ];
            let mut full = assemble(&blocks);
            if !spinor_v.is_empty() {
                full += &spinor_v[b];
            }
            if !exchange.is_empty() {
                full += &exchange[b];
            }
            let full = (&full + full.adjoint()).map(|z| z * Complex::new(half, R::ZERO));
            let c = &self.ground.coefficients[b];
            out.push(c.adjoint() * full * c);
        }
        Ok(out)
    }

    /// The change of the exchange-correlation point fields (per channel: the scalar potential and
    /// the gradient flux) under the changes of the channel densities and their gradients.
    #[allow(clippy::type_complexity)]
    fn xc_response(
        &self,
        d_rho: &[Vec<R>],
        d_grad: &[[Vec<R>; 3]],
        d_tau: &[Vec<R>],
    ) -> (Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>) {
        let (n, channels) = (self.n, self.channels);
        let two = R::constant(2.);
        let half = R::constant(0.5);
        let spin = |s: usize| if channels == 1 { 0 } else { s };
        let scale = if channels == 1 { half } else { R::ONE };
        let mut scalar = vec![vec![R::ZERO; n]; 2];
        let mut vector: Vec<[Vec<R>; 3]> = (0..2)
            .map(|_| std::array::from_fn(|_| vec![R::ZERO; n]))
            .collect();
        let mut kinetic = vec![vec![R::ZERO; n]; 2];
        for g in 0..n {
            let h = &self.second[g * PACKED..(g + 1) * PACKED];
            let dn = |s: usize| d_rho[spin(s)][g] * scale;
            let mut dx = [dn(0), dn(1), R::ZERO, R::ZERO, R::ZERO, R::ZERO, R::ZERO];
            if self.meta {
                dx[5] = d_tau[spin(0)][g] * scale;
                dx[6] = d_tau[spin(1)][g] * scale;
            }
            if self.gradient {
                for a in 0..3 {
                    let (u, d) = (self.gradients[a][g], self.gradients[3 + a][g]);
                    let (du, dd) = (d_grad[spin(0)][a][g] * scale, d_grad[spin(1)][a][g] * scale);
                    dx[2] += two * u * du;
                    dx[3] += u * dd + d * du;
                    dx[4] += two * d * dd;
                }
            }
            let response: [R; 7] =
                std::array::from_fn(|i| (0..7).map(|j| h[packed(i, j)] * dx[j]).sum());
            scalar[0][g] = response[0];
            scalar[1][g] = response[1];
            kinetic[0][g] = response[5];
            kinetic[1][g] = response[6];
            if self.gradient {
                let f = &self.first[g * 3..g * 3 + 3];
                for a in 0..3 {
                    let (u, d) = (self.gradients[a][g], self.gradients[3 + a][g]);
                    let (du, dd) = (d_grad[spin(0)][a][g] * scale, d_grad[spin(1)][a][g] * scale);
                    vector[0][a][g] =
                        two * response[2] * u + two * f[0] * du + response[3] * d + f[1] * dd;
                    vector[1][a][g] =
                        two * response[4] * d + two * f[2] * dd + response[3] * u + f[1] * du;
                }
            }
        }
        (scalar, vector, kinetic)
    }

    /// `Op v = v + Pi W K[W v]`.
    fn operator(&self, v: &[Matrix<R>]) -> Result<Vec<Matrix<R>>> {
        let d = self.scaled(v);
        let k = self.kernel(&d)?;
        let y = self.project(&self.scaled(&k));
        Ok(v.iter().zip(&y).map(|(a, b)| a + b).collect())
    }

    /// Solves `Op v = rhs` by conjugate gradient.
    fn solve(&self, rhs: &[Matrix<R>]) -> Result<Vec<Matrix<R>>> {
        let tolerance = raised_tolerance::<R>(RESIDUAL, RESIDUAL_UNITS);
        let norm = self.dot(rhs, rhs).root();
        let mut x: Vec<Matrix<R>> = rhs
            .iter()
            .map(|a| Matrix::<R>::zeros(a.nrows(), a.ncols()))
            .collect();
        if !(norm > R::ZERO) {
            return Ok(x);
        }
        let mut r = rhs.to_vec();
        let mut p = rhs.to_vec();
        let mut rs = self.dot(&r, &r);
        for _ in 0..ITERATIONS {
            let ap = self.operator(&p)?;
            let curvature = self.dot(&p, &ap);
            let step = rs / curvature;
            let a = Complex::new(step, R::ZERO);
            for b in 0..x.len() {
                x[b] += &p[b] * a;
                r[b] -= &ap[b] * a;
            }
            let next = self.dot(&r, &r);
            if next.root() <= tolerance * norm {
                return Ok(x);
            }
            let beta = Complex::new(next / rs, R::ZERO);
            for b in 0..p.len() {
                p[b] = &r[b] + &p[b] * beta;
            }
            rs = next;
        }
        Err(invalid(
            "the coupled-perturbed response of the Hubbard shells did not converge",
        ))
    }

    /// The population change of the shells `shells` under the band-basis density change `d`
    /// (spin degeneracy included).
    fn population(&self, d: &[Matrix<R>], shells: &[usize]) -> Result<R> {
        if self.ground.spinor {
            return self.spinor_population(d, shells);
        }
        let ao: Vec<Matrix<R>> = d
            .iter()
            .enumerate()
            .map(|(b, x)| {
                let c = &self.ground.coefficients[b];
                c * x * c.adjoint()
            })
            .collect();
        let dn = self.solid.hubbard_occupations_of(&ao, self.channels, 0.);
        let spins = R::constant(if self.channels == 1 { 2. } else { 1. });
        let mut total = R::ZERO;
        for c in 0..self.channels {
            for &s in shells {
                total += spins * dn[c][s].trace();
            }
        }
        Ok(total)
    }

    /// The occupation matrices (spin blocks) of the shells for the band-basis density change `d` of
    /// a spinor state. The change is Hermitian: `d = V diag(l) V^dagger`, and the occupations are
    /// linear in the density matrix, so they are those of the orbitals `C V` filled with the
    /// positive part of `l` minus those filled with its negative part.
    fn spinor_occupations(&self, d: &[Matrix<R>]) -> Result<SpinorOccupations<R>> {
        let zero = R::constant(1e-14);
        let half = Complex::new(R::constant(0.5), R::ZERO);
        let mut orbitals = Vec::with_capacity(d.len());
        let mut positive = Vec::with_capacity(d.len());
        let mut negative = Vec::with_capacity(d.len());
        for (b, x) in d.iter().enumerate() {
            let hermitian = (x + x.adjoint()).map(|z| z * half);
            let (values, vectors) = eigen(hermitian)?;
            orbitals.push(self.ground.coefficients[b].clone() * vectors);
            positive.push(
                values
                    .iter()
                    .map(|v| if *v > zero { *v } else { R::ZERO })
                    .collect::<Vec<_>>(),
            );
            negative.push(
                values
                    .iter()
                    .map(|v| if *v < -zero { -*v } else { R::ZERO })
                    .collect::<Vec<_>>(),
            );
        }
        let magnetic = self.ground.magnetic;
        let plus = self
            .solid
            .hubbard_spinor_occupations(&orbitals, &positive, 0., magnetic);
        let minus = self
            .solid
            .hubbard_spinor_occupations(&orbitals, &negative, 0., magnetic);
        Ok(plus
            .iter()
            .zip(&minus)
            .map(|(a, b)| std::array::from_fn(|i| &a[i] - &b[i]))
            .collect())
    }

    /// The population change of the shells `shells` of a spinor state (the traces of the two
    /// spin-diagonal blocks).
    fn spinor_population(&self, d: &[Matrix<R>], shells: &[usize]) -> Result<R> {
        let dn = self.spinor_occupations(d)?;
        let mut total = R::ZERO;
        for &s in shells {
            total += dn[s][0].trace().re + dn[s][3].trace().re;
        }
        Ok(total)
    }

    /// The first-order spinor Fock matrices (`2m x 2m`, per block) of the shell potentials for the
    /// density change `d`: `V(dn) - V(0)`, exact because the energy is quadratic in the
    /// occupations.
    fn spinor_shell_fock(&self, d: &[Matrix<R>]) -> Result<Vec<Matrix<R>>> {
        let solid = self.solid;
        let Some(h) = solid.hubbard.as_ref() else {
            return Err(invalid("the shell kernel needs the +U shells"));
        };
        let change = self.spinor_occupations(d)?;
        let origin: SpinorOccupations<R> = h
            .indices
            .iter()
            .map(|i| {
                std::array::from_fn(|_| {
                    DMatrix::from_element(i.len(), i.len(), Complex::new(R::ZERO, R::ZERO))
                })
            })
            .collect();
        let (_, moved) = solid.hubbard_spinor_potentials(&change, &[])?;
        let (_, base) = solid.hubbard_spinor_potentials(&origin, &[])?;
        let difference: SpinorOccupations<R> = moved
            .iter()
            .zip(&base)
            .map(|(a, b)| std::array::from_fn(|i| &a[i] - &b[i]))
            .collect();
        Ok((0..d.len())
            .map(|b| solid.hubbard_spinor_fock(b % self.nk, &difference))
            .collect())
    }
}

impl<R: MolecularReal> Solid<R> {
    /// Why the coupled-perturbed response does not cover this state (it then keeps the finite
    /// difference of two shifted runs), or `None` when it does.
    pub fn hubbard_coupled_refusal(
        &self,
        _state: &State<R>,
        options: &Options,
    ) -> Option<&'static str> {
        let definition = mandacaru_models::functional(&options.functional).ok()?;
        if definition.screened_exchange.is_some() && self.kpoints.len() != 1 {
            return Some("the exact exchange of a hybrid functional is built at Gamma only");
        }
        if !self.has_hubbard() {
            return Some("no +U shells");
        }
        None
    }

    /// The self-consistent response `chi` of the shell occupations of every group to its uniform
    /// shift (summed over the shells of the group, like [`Self::hubbard_bare_response`]): the
    /// coupled-perturbed solve at the converged `state`. Call
    /// [`Self::hubbard_coupled_refusal`] first.
    pub fn hubbard_coupled_response(&self, state: &State<R>, options: &Options) -> Result<Vec<R>> {
        let ground = Ground {
            coefficients: &state.coefficients,
            occupations: &state.occupations,
            eigenvalues: &state.eigenvalues,
            channels: state.channels,
            degeneracy: state.degeneracy,
            exchange: (state.exchange_fraction > 0.)
                .then_some((state.exchange_fraction, state.exchange_omega)),
            spinor: false,
            magnetic: false,
        };
        self.coupled_groups(ground, options, &|b, shells| {
            self.hubbard_shell_matrix(&state.coefficients[b], b, shells)
        })
    }

    /// Whether the spinor state started from `starts` has a magnetization (a nonzero start moment).
    fn magnetic_start(starts: &[[f64; 3]]) -> bool {
        starts.iter().any(|v| v.iter().any(|c| c.abs() > 1e-12))
    }

    /// Why the coupled-perturbed response does not cover this spinor state, or `None` when it does.
    /// A state without magnetization (no start moment) keeps time reversal: the scalar shift keeps
    /// the magnetization at zero, so the kernel is the scalar one of the unpolarized functional
    /// (a meta-GGA included: its kinetic energy density is scalar too). A magnetized state has the
    /// noncollinear kernel of the Pauli densities (a gradient functional, or a meta-GGA with the four
    /// Pauli kinetic densities). A hybrid functional is at Gamma (the exchange operator of the density
    /// change).
    pub fn hubbard_spinor_coupled_refusal(&self, options: &Options) -> Option<&'static str> {
        let definition = mandacaru_models::functional(&options.functional).ok()?;
        if definition.screened_exchange.is_some() && self.kpoints.len() != 1 {
            return Some("the exact exchange of a hybrid functional is built at Gamma only");
        }
        if !self.has_hubbard() {
            return Some("no +U shells");
        }
        None
    }

    /// [`Self::hubbard_coupled_response`] of a spinor state (see
    /// [`Self::hubbard_spinor_coupled_refusal`]); `starts` are the start moments of the solution.
    pub fn hubbard_spinor_coupled_response(
        &self,
        state: &SpinorState<R>,
        options: &Options,
        starts: &[[f64; 3]],
    ) -> Result<Vec<R>> {
        let ground = Ground {
            coefficients: &state.coefficients,
            occupations: &state.occupations,
            eigenvalues: &state.eigenvalues,
            channels: 1,
            degeneracy: 1.,
            exchange: (state.exchange_fraction > 0.)
                .then_some((state.exchange_fraction, state.exchange_omega)),
            spinor: true,
            magnetic: Self::magnetic_start(starts),
        };
        self.coupled_groups(ground, options, &|b, shells| {
            self.hubbard_spinor_shell_matrix(&state.coefficients[b], b, shells)
        })
    }

    /// The solve of every group of shells: `shell_matrix(block, shells)` is the projector of the
    /// shells in the band basis of a block.
    fn coupled_groups(
        &self,
        ground: Ground<'_, R>,
        options: &Options,
        shell_matrix: &dyn Fn(usize, &[usize]) -> Matrix<R>,
    ) -> Result<Vec<R>> {
        let blocks = ground.coefficients.len();
        let operator = Coupled::new(self, ground, options)?;
        let groups = self.hubbard_groups();
        let mut out = Vec::with_capacity(groups.len());
        for group in &groups {
            let rhs: Vec<Matrix<R>> = operator.project(
                &operator.scaled(
                    &(0..blocks)
                        .map(|b| shell_matrix(b, &group.shells))
                        .collect::<Vec<_>>(),
                ),
            );
            let v = operator.solve(&rhs)?;
            let d: Vec<Matrix<R>> = operator
                .scaled(&operator.project(&v))
                .into_iter()
                .map(|x| x.map(|z| -z))
                .collect();
            out.push(operator.population(&d, &group.shells)?);
        }
        Ok(out)
    }
}
