//! Analytic forces and stress of one excited state of a collinear crystal, `E = E_0 + omega`, with
//! `omega` a `q = 0` root of the response of [`super`] (Tamm-Dancoff or Casida), on the whole k
//! mesh (both `k` and `-k` listed: the densities of one excited state are not invariant under the
//! space group). With the group asked for, the rows of the response are formed on its irreducible
//! points ([`super::folded`]) and the derivative sweeps run on the operations that keep the
//! densities.
//!
//! The excitation is a stationary value of the matrices of the response,
//! `omega = sum_k tr[Delta_k F_k] + Omega_K[tau; D]`, with `Delta` the change of the density matrix
//! by the amplitudes, `tau` the (complex) transition density `sum X rho_ia + Y conj(rho_ia)` and
//! `Omega_K` the second derivative of the Hartree and semilocal energy of the ground density `D`
//! along the real and imaginary parts of `tau`. The orbitals are made stationary by a Z-vector
//! `(A + B) z = -g` (the ground state's orbital Hessian, the singlet or unrestricted response
//! matrices themselves) and orthonormal by the energy-weighted density `W`. The explicit
//! derivative at fixed orbital coefficients is a set of passes of the force sweep of the crystal
//! ([`force::derivatives_sweep`]), each a density matrix with the point fields it couples to:
//! the relaxed density `P = Delta + z` in the one-body, Hartree and exchange-correlation terms, the
//! transition densities in the Hartree and kernel terms, the ground density in the fields the
//! kernel and the third derivative of the functional put on it, and `W` in the overlap term. The
//! densities of a k-point are stored times the number of points (`Delta`, `W`, `P`) or its root
//! (`tau`), so that the sweep's k weights `1/N` give the sums above.
use super::{Kept, Kernel, Matrix, Request as Response, Solid, State};
use crate::atom_centered::periodic::{
    bloch::Cx, gradient as force, gradient::Part, nonlocal, symmetry::Operation,
};
use crate::{invalid, real::MolecularReal};
use mandacaru_basis::Basis;
use mandacaru_math::{linalg::eigen, Result};
use mandacaru_models::Semilocal;
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;

/// Two roots closer than this (Hartree) form a multiplet without a single gradient.
pub(super) const DEGENERATE: f64 = 1e-6;

/// The solid of the operations that keep the given density matrices, if there are any.
pub(crate) type Reduction<'a, R> = dyn Fn(&[&[Matrix<R>]]) -> Result<Option<Solid<R>>> + 'a;

impl<R: MolecularReal> Solid<R> {
    /// The operations of the space group of `group` under which every one of the density matrices
    /// `densities` (channel x k-point of this whole, unreduced mesh) is unchanged. The test is on
    /// `rho(p, q) = sum_k phi_k(p) X_k phi_k(q)^+` against `rho(g p, g q)` at pairs of grid
    /// points, which sees every representation the diagonal alone would miss.
    pub(crate) fn invariant_operations(
        &self,
        group: &Solid<R>,
        densities: &[&[Matrix<R>]],
    ) -> Result<Vec<Operation>> {
        let n = self.grid.len();
        // The operations act on the points of the symmetrized grid; `here` takes them to the
        // points of this one, where the Bloch sums of the whole mesh are.
        let (Some(table), Some(here)) = (group.symmetry_table(), self.point_map(group)) else {
            return Ok(vec![]);
        };
        let nk = self.kpoints.len();
        let m = self.m();
        let cell = &self.grid.cell;
        // Points near the atoms, where the functions are large, paired with points spread over
        // the grid.
        let count = 48.min(n);
        let mut order: Vec<usize> = (0..n).collect();
        let near = |p: usize| {
            let c = group.grid.rules[group.grid.owner[p] as usize].center;
            (0..3)
                .map(|i| (group.grid.points[p][i] - c[i]).powi(2))
                .sum::<f64>()
        };
        order.retain(|&p| near(p) < 4.);
        let step = (order.len() / count).max(1);
        let first: Vec<usize> = order.iter().copied().step_by(step).take(count).collect();
        let second: Vec<usize> = order
            .iter()
            .copied()
            .skip(step / 2 + 7)
            .step_by(step)
            .take(count)
            .collect();
        let pairs: Vec<(usize, usize)> = first.into_iter().zip(second.into_iter().rev()).collect();
        let value = |k: usize, p: usize| -> Vec<Complex<R>> {
            let v = &self.bloch_k(k).value;
            let p = here[p];
            (0..m)
                .map(|mu| {
                    Complex::new(
                        v.re[(mu, p)],
                        v.im.as_ref().map_or(R::ZERO, |im| im[(mu, p)]),
                    )
                })
                .collect()
        };
        // `rho(p + shift_p, q + shift_q)` with lattice shifts given as integers.
        let element = |x: &[Matrix<R>], p: (usize, [f64; 3]), q: (usize, [f64; 3])| {
            let mut out = Complex::new(R::ZERO, R::ZERO);
            for k in 0..nk {
                let fraction = self.kpoints[k].fraction;
                let angle: f64 = 2.
                    * std::f64::consts::PI
                    * (0..3).map(|i| fraction[i] * (p.1[i] - q.1[i])).sum::<f64>();
                let phase = Complex::new(R::constant(angle.cos()), R::constant(angle.sin()));
                let (a, b) = (value(k, p.0), value(k, q.0));
                let mut sum = Complex::new(R::ZERO, R::ZERO);
                for mu in 0..m {
                    for nu in 0..m {
                        sum += a[mu] * x[k][(mu, nu)] * b[nu].conj();
                    }
                }
                out += sum * phase;
            }
            out
        };
        let none = [0.; 3];
        let channels: Vec<&[Matrix<R>]> = densities.iter().flat_map(|d| d.chunks(nk)).collect();
        let reference: Vec<Vec<Complex<R>>> = channels
            .iter()
            .map(|x| {
                pairs
                    .iter()
                    .map(|&(p, q)| element(x, (p, none), (q, none)))
                    .collect()
            })
            .collect();
        let limit = R::constant(1e-6).larger(R::constant(1e4) * R::EPS).report();
        let mut keep = vec![];
        for (g, op) in group.operations.iter().enumerate() {
            // The lattice vector (in cell units) from the grid's `g p` to `S p + t`.
            let image = |p: usize| -> (usize, [f64; 3]) {
                let to = table.perm[g][p] as usize;
                let r = group.grid.points[p];
                let moved: [f64; 3] = std::array::from_fn(|i| {
                    (0..3).map(|j| op.rotation[i][j] * r[j]).sum::<f64>() + op.translation[i]
                        - group.grid.points[to][i]
                });
                let f: [f64; 3] = std::array::from_fn(|i| {
                    (0..3).map(|k| moved[k] * cell.b[i][k]).sum::<f64>()
                        / (2. * std::f64::consts::PI)
                });
                (to, f.map(f64::round))
            };
            let same = channels.iter().zip(&reference).all(|(x, values)| {
                let size = values
                    .iter()
                    .fold(0f64, |a, v| a.max(v.re.hyp(v.im).report()));
                pairs.iter().zip(values).all(|(&(p, q), v)| {
                    let d = element(x, image(p), image(q)) - *v;
                    d.re.hyp(d.im).report() <= limit * size
                })
            });
            if same {
                keep.push(op.clone());
            }
        }
        Ok(keep)
    }

    /// For every point of `other` the point of this grid at the same node of the same atom's rule,
    /// when the two grids hold the same points and weights in any order.
    fn point_map(&self, other: &Solid<R>) -> Option<Vec<usize>> {
        let (a, b) = (&self.grid, &other.grid);
        if a.len() != b.len() {
            return None;
        }
        // The points of one radial shell of one atom, among which a symmetrized grid orders its
        // directions differently.
        let mut shells = std::collections::HashMap::<_, Vec<usize>>::new();
        for p in 0..a.len() {
            shells.entry((a.owner[p], a.node[p])).or_default().push(p);
        }
        (0..b.len())
            .map(|p| {
                shells
                    .get(&(b.owner[p], b.node[p]))?
                    .iter()
                    .copied()
                    .find(|&q| {
                        (0..3).all(|i| (a.points[q][i] - b.points[p][i]).abs() < 1e-8)
                            // Absolute below one: a vanishing partition share is round-off.
                            && (a.weight[q] - b.weight[p]).mag()
                                <= R::constant(64.) * R::EPS * a.weight[q].mag().larger(R::ONE)
                    })
            })
            .collect()
    }

    /// The blocks of `state` at the k-points of `sub`, a solid on a subgroup, with its point
    /// fields in the order of that solid's grid.
    pub(super) fn restricted(&self, sub: &Solid<R>, state: &State<R>) -> Result<State<R>> {
        let here = self
            .point_map(sub)
            .ok_or_else(|| invalid("the grid of the subgroup does not hold the same points"))?;
        if state.solvation.is_some() {
            return Err(invalid(
                "the excited-state force of a solvated crystal is formed without its space group",
            ));
        }
        let field = |x: &Vec<R>| -> Vec<R> {
            if x.is_empty() {
                vec![]
            } else {
                here.iter().map(|&p| x[p]).collect()
            }
        };
        let nk = self.kpoints.len();
        let index: Vec<usize> = sub
            .kpoints
            .iter()
            .map(|k| {
                self.kpoints
                    .iter()
                    .position(|f| {
                        (0..3).all(|i| {
                            let d = f.fraction[i] - k.fraction[i];
                            (d - d.round()).abs() < 1e-8
                        })
                    })
                    .ok_or_else(|| invalid("an irreducible k-point is not on the mesh"))
            })
            .collect::<Result<_>>()?;
        fn pick<T: Clone>(x: &[T], nk: usize, index: &[usize], channels: usize) -> Vec<T> {
            (0..channels)
                .flat_map(|c| index.iter().map(move |&k| x[c * nk + k].clone()))
                .collect()
        }
        let channels = state.channels;
        Ok(State {
            coefficients: pick(&state.coefficients, nk, &index, channels),
            occupations: pick(&state.occupations, nk, &index, channels),
            eigenvalues: pick(&state.eigenvalues, nk, &index, channels),
            hartree: field(&state.hartree),
            scalar: state.scalar.iter().map(field).collect(),
            vector: state
                .vector
                .iter()
                .map(|v| std::array::from_fn(|a| field(&v[a])))
                .collect(),
            tau_slope: state.tau_slope.iter().map(field).collect(),
            energy_density: field(&state.energy_density),
            adjoint_density: field(&state.adjoint_density),
            total_gradient: state.total_gradient.iter().map(field).collect(),
            ..state.clone()
        })
    }
}

/// The rVV10 pair sum about the ground density.
pub(in crate::atom_centered::periodic) struct NonlocalGround<'a, R: MolecularReal> {
    solid: &'a Solid<R>,
    b: f64,
    reach: f64,
    density: Vec<R>,
    gradient: [Vec<R>; 3],
    /// Its ground potentials `dE/dn` and `dE/d(grad n)` per unit weight.
    pub(in crate::atom_centered::periodic) potential: (Vec<R>, [Vec<R>; 3]),
    owner: Vec<usize>,
    centers: Vec<[f64; 3]>,
}

impl<'a, R: MolecularReal> NonlocalGround<'a, R> {
    pub(in crate::atom_centered::periodic) fn new(
        solid: &'a Solid<R>,
        b: f64,
        reach: f64,
        base: &Density<R>,
    ) -> Self {
        let density: Vec<R> = base.n[0]
            .iter()
            .zip(&base.n[1])
            .map(|(a, b)| *a + *b)
            .collect();
        let gradient: [Vec<R>; 3] = std::array::from_fn(|a| {
            base.grad[0][a]
                .iter()
                .zip(&base.grad[1][a])
                .map(|(a, b)| *a + *b)
                .collect()
        });
        Self::total(solid, b, reach, density, gradient)
    }

    /// The pair sum about the total density `density` of gradient `gradient`.
    pub(super) fn total(
        solid: &'a Solid<R>,
        b: f64,
        reach: f64,
        density: Vec<R>,
        gradient: [Vec<R>; 3],
    ) -> Self {
        let grid = &solid.grid;
        let sigma: Vec<R> = (0..density.len())
            .map(|g| (0..3).map(|a| gradient[a][g] * gradient[a][g]).sum())
            .collect();
        let found = nonlocal::evaluate(
            &grid.points,
            &solid.weight,
            (&density, &sigma),
            (b, R::WEIGHT_CUTOFF),
            (&grid.cell, reach),
        );
        let two = R::constant(2.);
        let vector = std::array::from_fn(|a| {
            found
                .sigma
                .iter()
                .zip(&gradient[a])
                .map(|(s, g)| two * *s * *g)
                .collect()
        });
        Self {
            solid,
            b,
            reach,
            owner: grid.owner.iter().map(|&o| o as usize).collect(),
            centers: grid.rules.iter().map(|r| r.center).collect(),
            potential: (found.density, vector),
            density,
            gradient,
        }
    }

    /// The explicit pair derivative of the sum at its own density: `dE/dR` per atom and the
    /// strain derivative.
    pub(in crate::atom_centered::periodic) fn pair(&self) -> (Vec<R>, [[R; 3]; 3]) {
        let grid = &self.solid.grid;
        let sigma: Vec<R> = (0..self.density.len())
            .map(|g| {
                (0..3)
                    .map(|a| self.gradient[a][g] * self.gradient[a][g])
                    .sum()
            })
            .collect();
        nonlocal::pair_derivatives(
            &grid.points,
            &self.solid.weight,
            (&self.density, &sigma),
            (self.b, R::WEIGHT_CUTOFF),
            (&grid.cell, self.reach),
            (&self.owner, &self.centers),
        )
    }

    /// The first and second derivatives along the change `delta` of the spin densities.
    pub(in crate::atom_centered::periodic) fn along(
        &self,
        delta: &Density<R>,
    ) -> [nonlocal::Curve<R>; 2] {
        let dn: Vec<R> = delta.n[0]
            .iter()
            .zip(&delta.n[1])
            .map(|(a, b)| *a + *b)
            .collect();
        let dgradient: [Vec<R>; 3] = std::array::from_fn(|a| {
            delta.grad[0][a]
                .iter()
                .zip(&delta.grad[1][a])
                .map(|(a, b)| *a + *b)
                .collect()
        });
        self.along_total(&dn, &dgradient)
    }

    /// The first and second derivatives along the change `dn` of the total density.
    pub(super) fn along_total(&self, dn: &[R], dgradient: &[Vec<R>; 3]) -> [nonlocal::Curve<R>; 2] {
        let grid = &self.solid.grid;
        nonlocal::curve(
            &grid.points,
            &self.solid.weight,
            (&self.density, &self.gradient),
            (dn, dgradient),
            (self.b, R::WEIGHT_CUTOFF),
            (&grid.cell, self.reach),
            (&self.owner, &self.centers),
        )
    }
}

/// Which root of which response.
#[derive(Clone, Debug)]
pub struct Request {
    pub tda: bool,
    /// A spin-restricted state's spin-adapted triplet; ignored for two spin channels.
    pub triplet: bool,
    /// The index among the roots, ascending.
    pub root: usize,
    /// The virtual bands kept per k-point (0: all).
    pub bands: usize,
    /// The gradient at all: without it only `omega`, `gap` and `transitions` are formed.
    pub derivatives: bool,
    /// The stress too.
    pub stress: bool,
    /// The points of the full mesh.
    pub mesh_points: usize,
}

/// The excitation energy, the forces and stress of the excited state and what the construction
/// checks.
#[derive(Clone, Debug)]
pub struct Forces {
    /// Hartree.
    pub omega: f64,
    /// `-d(E_0 + omega)/dR` (Hartree/Bohr) per atom.
    pub forces: Vec<[f64; 3]>,
    /// The ground state's forces.
    pub ground_forces: Vec<[f64; 3]>,
    /// `(1/V) d(E_0 + omega)/d eps` (Hartree/Bohr^3), when asked.
    pub stress: Option<[[f64; 3]; 3]>,
    pub ground_stress: Option<[[f64; 3]; 3]>,
    /// The dimension of the response.
    pub transitions: usize,
    /// The distance (Hartree) to the nearest other root.
    pub gap: f64,
    /// The largest antisymmetric part of the Lagrangian's orbital derivative in the
    /// occupied-occupied and virtual-virtual blocks (zero at a root) and in the occupied-virtual
    /// block (zero at the solution of the Z-vector).
    pub asymmetry: (f64, f64),
    /// The operations and k-points the gradient sweeps used (1 and the whole mesh without the
    /// space group).
    pub operations: usize,
    pub swept_kpoints: usize,
    /// The k-points the response rows were formed on (the whole mesh without the space group,
    /// or where it reduces none).
    pub response_kpoints: usize,
}

/// The point fields a density matrix makes: `[spin]`.
pub(in crate::atom_centered::periodic) struct Density<R> {
    pub(in crate::atom_centered::periodic) n: [Vec<R>; 2],
    pub(in crate::atom_centered::periodic) grad: [[Vec<R>; 3]; 2],
    pub(in crate::atom_centered::periodic) tau: [Vec<R>; 2],
}

/// The point potentials of a functional: `[spin]`.
#[derive(Clone)]
pub(in crate::atom_centered::periodic) struct Potential<R> {
    pub(in crate::atom_centered::periodic) s: [Vec<R>; 2],
    pub(in crate::atom_centered::periodic) v: [[Vec<R>; 3]; 2],
    pub(in crate::atom_centered::periodic) t: [Vec<R>; 2],
}

impl<R: MolecularReal> Potential<R> {
    fn zero(n: usize) -> Self {
        Self {
            s: std::array::from_fn(|_| vec![R::ZERO; n]),
            v: std::array::from_fn(|_| std::array::from_fn(|_| vec![R::ZERO; n])),
            t: std::array::from_fn(|_| vec![R::ZERO; n]),
        }
    }

    /// `self += factor * other`.
    fn add(&mut self, factor: R, other: &Self) {
        let add = |x: &mut Vec<R>, y: &Vec<R>| {
            for (a, b) in x.iter_mut().zip(y) {
                *a += factor * *b;
            }
        };
        for s in 0..2 {
            add(&mut self.s[s], &other.s[s]);
            add(&mut self.t[s], &other.t[s]);
            for a in 0..3 {
                add(&mut self.v[s][a], &other.v[s][a]);
            }
        }
    }

    /// Add the potential and flux of a pair-sum curve (spin independent) to spin `s`.
    pub(in crate::atom_centered::periodic) fn add_curve(
        &mut self,
        s: usize,
        weight: R,
        curve: &nonlocal::Curve<R>,
    ) {
        for (a, b) in self.s[s].iter_mut().zip(&curve.scalar) {
            *a += weight * *b;
        }
        for (x, y) in self.v[s].iter_mut().zip(&curve.vector) {
            for (a, b) in x.iter_mut().zip(y) {
                *a += weight * *b;
            }
        }
    }

    /// The mean of the two spins, in both.
    fn averaged(&self) -> Self {
        let half = R::constant(0.5);
        let n = self.s[0].len();
        let mean =
            |x: &[Vec<R>; 2]| -> Vec<R> { (0..n).map(|g| half * (x[0][g] + x[1][g])).collect() };
        let s = mean(&self.s);
        let t = mean(&self.t);
        let v: [Vec<R>; 3] = std::array::from_fn(|a| {
            (0..n)
                .map(|g| half * (self.v[0][a][g] + self.v[1][a][g]))
                .collect()
        });
        Self {
            s: [s.clone(), s],
            v: [v.clone(), v],
            t: [t.clone(), t],
        }
    }
}

/// The derivatives of the semilocal energy density along `ground + lambda delta` at every point:
/// the potentials of `lambda^1` and `lambda^2` (the second derivative of the energy along `delta`
/// applied, and half its third) and the `lambda^2` coefficient of the energy density.
pub(in crate::atom_centered::periodic) struct Series<R> {
    pub(in crate::atom_centered::periodic) first: Potential<R>,
    second: Potential<R>,
    energy: Vec<R>,
}

pub(in crate::atom_centered::periodic) fn series<R: MolecularReal>(
    kind: Semilocal,
    ground: &Density<R>,
    delta: &Density<R>,
) -> Result<Series<R>> {
    let n = ground.n[0].len();
    let (gradient, meta) = (kind.gradient(), kind.meta());
    let zero = R::ZERO;
    let half = R::constant(0.5);
    let two = R::constant(2.);
    // Per point: the energy, and `[order][spin]` of the potential, flux and kinetic potential.
    type Point<R> = (R, [[(R, [R; 3], R); 2]; 2]);
    let points: Vec<Point<R>> = (0..n)
        .into_par_iter()
        .map(|g| -> Result<Point<R>> {
            let none = (zero, [zero; 3], zero);
            if ground.n[0][g] + ground.n[1][g] <= R::WEIGHT_CUTOFF {
                return Ok((zero, [[none; 2]; 2]));
            }
            let mut x = [[zero; 3]; 7];
            for s in 0..2 {
                x[s] = [ground.n[s][g], delta.n[s][g], zero];
                if meta {
                    x[5 + s] = [ground.tau[s][g], delta.tau[s][g], zero];
                }
            }
            if gradient {
                for (at, (p, q)) in [(0, 0), (0, 1), (1, 1)].into_iter().enumerate() {
                    let c = &mut x[2 + at];
                    for a in 0..3 {
                        let (u, du) = (ground.grad[p][a][g], delta.grad[p][a][g]);
                        let (v, dv) = (ground.grad[q][a][g], delta.grad[q][a][g]);
                        c[0] += u * v;
                        c[1] += u * dv + du * v;
                        c[2] += du * dv;
                    }
                }
            }
            let mut partials = [[zero; 3]; 7];
            if meta {
                partials = R::point_curve_meta(x, false)?;
            } else {
                let (_, p) = R::point_curve(kind, [x[0], x[1], x[2], x[3], x[4]], false)?;
                partials[..5].copy_from_slice(&p);
            }
            let mut energy = zero;
            for i in 0..7 {
                energy += half * partials[i][1] * x[i][1] + partials[i][0] * x[i][2];
            }
            let mut out = [[none; 2]; 2];
            for (order, row) in out.iter_mut().enumerate() {
                let k = order + 1;
                for (s, slot) in row.iter_mut().enumerate() {
                    let own = 2 + 2 * s;
                    let mut flux = [zero; 3];
                    if gradient {
                        for (a, value) in flux.iter_mut().enumerate() {
                            let g_own = [ground.grad[s][a][g], delta.grad[s][a][g]];
                            let g_other = [ground.grad[1 - s][a][g], delta.grad[1 - s][a][g]];
                            for j in (k - 1)..=k {
                                *value += two * partials[own][j] * g_own[k - j]
                                    + partials[3][j] * g_other[k - j];
                            }
                        }
                    }
                    *slot = (
                        partials[s][k],
                        flux,
                        if meta { partials[5 + s][k] } else { zero },
                    );
                }
            }
            Ok((energy, out))
        })
        .collect::<Result<_>>()?;
    let potential = |order: usize| Potential {
        s: std::array::from_fn(|s| points.iter().map(|p| p.1[order][s].0).collect()),
        v: std::array::from_fn(|s| {
            std::array::from_fn(|a| points.iter().map(|p| p.1[order][s].1[a]).collect())
        }),
        t: std::array::from_fn(|s| points.iter().map(|p| p.1[order][s].2).collect()),
    };
    Ok(Series {
        first: potential(0),
        second: potential(1),
        energy: points.iter().map(|p| p.0).collect(),
    })
}

/// Density matrices `[block]` (channel-major over the k-points), Hermitian, per spin channel of
/// the state (restricted: the total density).
pub(super) type Blocks<R> = Vec<Matrix<R>>;

/// Orbitals and occupations per block.
type Bands<R> = Vec<(Matrix<R>, Vec<R>)>;

pub(super) fn hermitian<R: MolecularReal>(a: &Matrix<R>) -> Matrix<R> {
    (a + a.adjoint()) * Complex::new(R::constant(0.5), R::ZERO)
}

impl<R: MolecularReal> Solid<R> {
    /// The bands (`points x m`) and occupations of each block of the Hermitian matrices `x`.
    fn pseudo_bands(&self, x: &Blocks<R>) -> Result<Bands<R>> {
        x.iter()
            .map(|block| {
                let (values, vectors) = eigen(hermitian(block))?;
                Ok((vectors, values.to_vec()))
            })
            .collect()
    }

    /// The pseudo-state whose density matrices are `x`, with no fields.
    fn gradient_state(&self, x: &Blocks<R>, channels: usize) -> Result<State<R>> {
        Ok(self.state_of(self.pseudo_bands(x)?, channels))
    }

    /// The pseudo-state of the bands (orbitals and occupations per block), with no fields.
    fn state_of(&self, bands: Vec<(Matrix<R>, Vec<R>)>, channels: usize) -> State<R> {
        let n = self.grid.len();
        State {
            eigenvalues: bands.iter().map(|b| vec![R::ZERO; b.1.len()]).collect(),
            occupations: bands.iter().map(|b| b.1.clone()).collect(),
            coefficients: bands.into_iter().map(|b| b.0).collect(),
            hartree: vec![R::ZERO; n],
            scalar: vec![vec![R::ZERO; n]; channels],
            vector: vec![],
            tau_slope: vec![],
            energy_density: vec![R::ZERO; n],
            channels,
            adjoint_density: vec![R::ZERO; n],
            total_gradient: vec![],
            nonlocal_b: None,
            nonlocal_reach: 0.,
            exchange_fraction: 0.,
            exchange_omega: 0.,
            degeneracy: if channels == 1 { 2. } else { 1. },
            solvation: None,
        }
    }

    /// The natural orbitals of the Hermitian matrices `t` given in the orbital basis `c` (`c`
    /// times the eigenvectors, so as S-orthonormal as `c`) with their eigenvalues, of either
    /// sign, as occupations: exact-exchange terms of them run under `Self::signed_weights`.
    fn natural_bands(&self, t: &[Matrix<R>], c: &[Matrix<R>]) -> Result<Bands<R>> {
        let mut out = Bands::<R>::default();
        for (t, c) in t.iter().zip(c) {
            let (values, vectors) = eigen(hermitian(t))?;
            let largest = values.iter().fold(R::ZERO, |m, v| m.larger(v.mag()));
            let floor = largest * R::constant(1e-12);
            let kept = values
                .iter()
                .map(|&v| if v.mag() > floor { v } else { R::ZERO })
                .collect();
            out.push((c * vectors, kept));
        }
        Ok(out)
    }

    /// The exact-exchange operator of the Hermitian density change `t` (orbital basis), `factor`
    /// times the state's fraction, in the orbital basis.
    fn exchange_fock(
        &self,
        state: &State<R>,
        t: &[Matrix<R>],
        factor: f64,
    ) -> Result<Vec<Matrix<R>>> {
        let c = &state.coefficients;
        let (coefficients, occupations): (Vec<_>, Vec<_>) =
            self.natural_bands(t, c)?.into_iter().unzip();
        let k = self
            .signed_weights(|| {
                self.exchange_matrices(
                    &coefficients,
                    &occupations,
                    (factor * state.exchange_fraction, state.exchange_omega),
                    state.degeneracy,
                )
            })?
            .0;
        Ok(k.iter().zip(c).map(|(k, c)| c.adjoint() * k * c).collect())
    }

    /// The pseudo-state of the bands `part` with `factor` times the state's exact exchange.
    fn exchange_state(
        &self,
        state: &State<R>,
        part: Vec<(Matrix<R>, Vec<R>)>,
        factor: f64,
    ) -> Result<State<R>> {
        let mut s = self.state_of(part, state.channels);
        s.exchange_fraction = factor * state.exchange_fraction;
        s.exchange_omega = state.exchange_omega;
        Ok(s)
    }

    /// The point densities of the blocks of one spin channel.
    pub(in crate::atom_centered::periodic) fn channel_density(
        &self,
        x: &[Matrix<R>],
        gradient: bool,
    ) -> Result<(Vec<R>, [Vec<R>; 3], Vec<R>)> {
        let n = self.grid.len();
        let half = R::constant(0.5);
        let two = R::constant(2.);
        let mut rho = vec![R::ZERO; n];
        let mut grad: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
        let mut tau = vec![R::ZERO; n];
        for (k, block) in x.iter().enumerate() {
            let (values, vectors) = eigen(hermitian(block))?;
            let bloch = self.bloch_k(k);
            let (vr, vi) = bloch.value.bands(&vectors);
            let grads: Vec<(DMatrix<R>, DMatrix<R>)> = if gradient {
                (0..3).map(|a| bloch.gradient[a].bands(&vectors)).collect()
            } else {
                vec![]
            };
            let weight = R::constant(self.kpoints[k].weight);
            for (i, &value) in values.iter().enumerate() {
                let f = weight * value;
                for g in 0..n {
                    let (r, m) = (vr[(g, i)], vi[(g, i)]);
                    rho[g] += f * (r * r + m * m);
                    for (a, (dr, di)) in grads.iter().enumerate() {
                        let (p, q) = (dr[(g, i)], di[(g, i)]);
                        grad[a][g] += two * f * (r * p + m * q);
                        tau[g] += half * f * (p * p + q * q);
                    }
                }
            }
        }
        Ok((rho, grad, tau))
    }

    /// The symmetrized Hartree potential of a density.
    pub(in crate::atom_centered::periodic) fn gradient_hartree(&self, rho: &[R]) -> Result<Vec<R>> {
        let half = R::constant(0.5);
        let map = self.es.hartree(&self.grid, rho)?;
        let adjoint = self.es.hartree_adjoint(&self.grid, rho)?;
        Ok(map
            .iter()
            .zip(&adjoint)
            .map(|(a, b)| (*a + *b) * half)
            .collect())
    }

    /// The matrix of a potential between the Bloch sums of k-point `k`.
    pub(in crate::atom_centered::periodic) fn potential_matrix(
        &self,
        k: usize,
        s: &[R],
        v: &[Vec<R>; 3],
        t: &[R],
    ) -> Matrix<R> {
        let bloch = self.bloch_k(k);
        let weighted = |field: &[R]| -> Vec<R> {
            field
                .iter()
                .zip(&self.weight)
                .map(|(f, w)| *f * *w)
                .collect()
        };
        let mut out = Cx::cross(&bloch.value, &bloch.value, &weighted(s));
        let half = R::constant(0.5);
        for a in 0..3 {
            let flux = Cx::cross(&bloch.value, &bloch.gradient[a], &weighted(&v[a]));
            out += &flux + flux.adjoint();
            let wt: Vec<R> = weighted(t).iter().map(|x| half * *x).collect();
            out += Cx::cross(&bloch.gradient[a], &bloch.gradient[a], &wt);
        }
        out
    }

    /// The analytic forces (and stress) of one excited state of the collinear crystal whose
    /// converged `state` is given, on a solid with every k-point listed and no space group.
    pub fn excited_forces(
        &self,
        basis: &Basis,
        state: &State<R>,
        functional: &str,
        request: &Request,
        group: Option<&Solid<R>>,
        reduce: &Reduction<'_, R>,
    ) -> Result<Forces> {
        let definition = mandacaru_models::functional(functional)?;
        let kind = definition.semilocal;
        let exact = state.exchange_fraction;
        if self.sym.is_some() || self.flip.is_some() || self.time_reversal {
            return Err(invalid(
                "the excited-state force is formed on the whole mesh, without a space group",
            ));
        }
        let channels = state.channels;
        let restricted = channels == 1;
        let (nk, n, m) = (self.kpoints.len(), self.grid.len(), self.m());
        let total = request.mesh_points.max(1);
        if nk != total {
            return Err(invalid(
                "the excited-state force needs every point of the mesh",
            ));
        }
        let gradient = kind.gradient() || kind.meta();
        let meta = kind.meta();
        // The response of the class asked, and the singlet (or unrestricted) response of every
        // band, whose sum `A + B` is the orbital Hessian of the ground state.
        // The points the response rows were formed on.
        let response_kpoints = std::cell::Cell::new(nk);
        let solve = |triplet: bool, tda: bool, bands: usize| -> Result<Kept<R>> {
            let asked = Response {
                tda,
                kernel: Kernel::Adiabatic,
                triplet,
                roots: 1,
                bands,
                mesh_points: total,
            };
            if let Some(sub) = group {
                if let Some(kept) = self.response_on_group(sub, state, functional, &asked)? {
                    response_kpoints.set(sub.kpoints.len());
                    return Ok(kept);
                }
            }
            let mut kept = None;
            self.response_keeping(state, functional, &asked, Some(&mut kept))?;
            kept.ok_or_else(|| invalid("the response kept no solution"))
        };
        let triplet = restricted && request.triplet;
        let excitation = solve(triplet, request.tda, request.bands)?;
        let dimension = excitation.energies.len();
        if request.root >= dimension {
            return Err(invalid(format!(
                "root {} requested but the response has {dimension} roots",
                request.root
            )));
        }
        let root = request.root;
        let omega = excitation.energies[root];
        let gap = excitation
            .energies
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != root)
            .map(|(_, e)| (*e - omega).mag().report())
            .fold(f64::INFINITY, f64::min);
        if !request.derivatives {
            return Ok(Forces {
                omega: omega.report(),
                forces: vec![],
                ground_forces: vec![],
                stress: None,
                ground_stress: None,
                transitions: dimension,
                gap,
                asymmetry: (0., 0.),
                operations: 1,
                swept_kpoints: nk,
                response_kpoints: response_kpoints.get(),
            });
        }
        if gap < DEGENERATE {
            return Err(invalid(format!(
                "the root {root} of the crystal is degenerate (gap {gap:e} Ha): a multiplet has no single gradient"
            )));
        }
        let ground = solve(false, false, 0)?;
        let blocks = channels * nk;
        let occupied: Vec<usize> = (0..blocks)
            .map(|b| {
                state.occupations[b]
                    .iter()
                    .filter(|f| **f > R::constant(0.5 * state.degeneracy))
                    .count()
            })
            .collect();
        let c = &state.coefficients;
        let real = |v: R| Complex::new(v, R::ZERO);
        let number = R::constant(total as f64);
        // The amplitudes as orbital matrices: `K` with `K_ai = sqrt N X_ia` and `K_ia = sqrt N
        // Y_ia`, and the change `Q` of the orbital occupation.
        let mut kmat = vec![Matrix::<R>::zeros(m, m); blocks];
        let mut q = vec![Matrix::<R>::zeros(m, m); blocks];
        for b in 0..blocks {
            let o = occupied[b];
            let mut xb = Matrix::<R>::zeros(o, m - o);
            let mut yb = Matrix::<R>::zeros(o, m - o);
            for (e, el) in excitation.elements.iter().enumerate() {
                if el.block == b {
                    xb[(el.i, el.a - o)] = excitation.x[(e, root)];
                    yb[(el.i, el.a - o)] = excitation.y[(e, root)];
                }
            }
            let qvv = (xb.adjoint() * &xb).transpose() + yb.adjoint() * &yb;
            let qoo = (&xb * xb.adjoint()).transpose() + &yb * yb.adjoint();
            let scale = number.root();
            for i in 0..o {
                for a in o..m {
                    kmat[b][(a, i)] = xb[(i, a - o)] * real(scale);
                    kmat[b][(i, a)] = yb[(i, a - o)] * real(scale);
                }
                for j in 0..o {
                    q[b][(i, j)] = -qoo[(i, j)] * real(number);
                }
            }
            for a in 0..m - o {
                for bb in 0..m - o {
                    q[b][(o + a, o + bb)] = qvv[(a, bb)] * real(number);
                }
            }
        }
        // The densities: `Delta`, the two Hermitian parts of `tau`, the ground state.
        let back = |x: &[Matrix<R>]| -> Blocks<R> {
            (0..blocks)
                .map(|b| &c[b] * &x[b] * c[b].adjoint())
                .collect()
        };
        let delta = back(&q);
        let transition = back(&kmat);
        let imaginary = Complex::new(R::ZERO, R::ONE);
        let parts: [Blocks<R>; 2] = [
            transition.iter().map(hermitian).collect(),
            transition
                .iter()
                .map(|t| hermitian(&(t * (-imaginary))))
                .collect(),
        ];
        let ground_density: Blocks<R> = (0..blocks)
            .map(|b| {
                let mut x = c[b].clone();
                for (j, mut column) in x.column_iter_mut().enumerate() {
                    column *= real(state.occupations[b][j]);
                }
                x * c[b].adjoint()
            })
            .collect();
        let half = R::constant(0.5);
        // Per spin: the densities `scale[s] * matrices(channel)`.
        let spin_density = |x: &Blocks<R>, pattern: [R; 2]| -> Result<Density<R>> {
            let mut out = Density {
                n: std::array::from_fn(|_| vec![R::ZERO; n]),
                grad: std::array::from_fn(|_| std::array::from_fn(|_| vec![R::ZERO; n])),
                tau: std::array::from_fn(|_| vec![R::ZERO; n]),
            };
            for s in 0..2 {
                let channel = if restricted { 0 } else { s };
                let (rho, grad, tau) =
                    self.channel_density(&x[channel * nk..(channel + 1) * nk], gradient)?;
                let p = pattern[s];
                out.n[s] = rho.iter().map(|v| p * *v).collect();
                out.grad[s] = grad.map(|g| g.into_iter().map(|v| p * v).collect());
                out.tau[s] = tau.iter().map(|v| p * *v).collect();
            }
            Ok(out)
        };
        // A restricted total density is half in each spin.
        let ground_pattern = if restricted {
            [half, half]
        } else {
            [R::ONE, R::ONE]
        };
        let base = spin_density(&ground_density, ground_pattern)?;
        let nonlocal = definition
            .nonlocal_b
            .map(|b| NonlocalGround::new(self, b, state.nonlocal_reach, &base));
        let pattern = if restricted {
            let s = R::constant(std::f64::consts::FRAC_1_SQRT_2);
            [s, if triplet { -s } else { s }]
        } else {
            [R::ONE, R::ONE]
        };
        // The kernel along the two Hermitian parts of the transition density.
        let mut tau_potential = vec![];
        let mut third = Potential::<R>::zero(n);
        let mut kernel_energy = vec![vec![R::ZERO; n]; 2];
        let mut tau_total = vec![];
        // The curves whose explicit pair derivatives belong to the excited state.
        let mut nonlocal_pairs = vec![];
        for (part, matrices) in parts.iter().enumerate() {
            let delta_t = spin_density(matrices, pattern)?;
            let s = series(kind, &base, &delta_t)?;
            // The total transition density of the Hartree term.
            let channel_sum: Vec<R> = {
                let first = self.channel_density(&matrices[..nk], false)?.0;
                if restricted {
                    first
                } else {
                    let second = self.channel_density(&matrices[nk..2 * nk], false)?.0;
                    first.iter().zip(&second).map(|(a, b)| *a + *b).collect()
                }
            };
            tau_total.push(channel_sum);
            // The pair sum acts on the total density, which a triplet does not change.
            let along = nonlocal
                .as_ref()
                .filter(|_| !triplet)
                .map(|nl| nl.along(&delta_t));
            // The energy density of `Omega_K`: twice the `lambda^2` coefficient.
            let two = R::constant(2.);
            for g in 0..n {
                kernel_energy[part][g] = two * s.energy[g];
            }
            if let Some([_, second]) = &along {
                for g in 0..n {
                    kernel_energy[part][g] += second.energy[g];
                }
            }
            // The first-order Fock of the transition density, per channel.
            let mut potential = Potential::<R>::zero(n);
            if restricted {
                // `sum_s p_s V_s / 2` with `p_s = sqrt 2 * pattern`.
                let factor = R::constant(std::f64::consts::FRAC_1_SQRT_2);
                for sp in 0..2 {
                    let sign = pattern[sp] * R::constant(std::f64::consts::SQRT_2);
                    let weight = factor * sign;
                    for g in 0..n {
                        potential.s[0][g] += weight * s.first.s[sp][g];
                        potential.t[0][g] += weight * s.first.t[sp][g];
                        for a in 0..3 {
                            potential.v[0][a][g] += weight * s.first.v[sp][a][g];
                        }
                    }
                }
                // `dOmega_K / dD = 2 V^(2)[delta]` per spin, averaged over the two spins of `D`.
                third.add(two, &s.second.averaged());
                if !triplet {
                    let v = self.gradient_hartree(&tau_total[part])?;
                    let two = R::constant(2.);
                    for g in 0..n {
                        potential.s[0][g] += two * v[g];
                    }
                }
            } else {
                potential = s.first.clone();
                third.add(two, &s.second);
                let v = self.gradient_hartree(&tau_total[part])?;
                for sp in 0..2 {
                    for g in 0..n {
                        potential.s[sp][g] += v[g];
                    }
                }
            }
            if let Some([first, second]) = along {
                let (weight, spins) = if restricted {
                    (pattern[0] + pattern[1], 1)
                } else {
                    (R::ONE, 2)
                };
                for sp in 0..spins {
                    potential.add_curve(sp, weight, &first);
                    third.add_curve(sp, R::ONE, &second);
                }
                nonlocal_pairs.push(second);
            }
            tau_potential.push(potential);
        }
        // The `+U` shells. Their energy is quadratic in the shell occupations, so the potential
        // change of an occupation change is linear (no third derivative), and each term
        // `tr[V n(density)]` of the Lagrangian moves with the overlap alone.
        let hubbard = if self.has_hubbard() {
            let ground_n = self.hubbard_occupations(c, &state.occupations, channels, exact);
            let v0 = self.hubbard_potentials(&ground_n, &[])?.1;
            // `V^s(dn) - V^s(0)` of per-spin occupation changes.
            let linear = |dn: [Vec<DMatrix<R>>; 2]| -> Result<Vec<Vec<DMatrix<R>>>> {
                let zero: [Vec<DMatrix<R>>; 2] = std::array::from_fn(|s| {
                    dn[s]
                        .iter()
                        .map(|x| DMatrix::zeros(x.nrows(), x.ncols()))
                        .collect()
                });
                let with = self.hubbard_potentials(&dn.into(), &[])?.1;
                let without = self.hubbard_potentials(&zero.into(), &[])?.1;
                Ok(with
                    .iter()
                    .zip(&without)
                    .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a - b).collect())
                    .collect())
            };
            // The two spins of a density change in the run's matrices.
            let spins = |x: &Blocks<R>| -> [Vec<DMatrix<R>>; 2] {
                let n = self.hubbard_occupations_of(x, channels, exact);
                std::array::from_fn(|s| n[if restricted { 0 } else { s }].clone())
            };
            // Per channel, the potential of the transition density's Hermitian parts.
            let mut transition = vec![];
            for matrices in &parts {
                let dn = if restricted {
                    // `occupations_of` halves a restricted channel; each spin holds
                    // `pattern[s]` of the whole matrices.
                    let n = self.hubbard_occupations_of(matrices, channels, exact);
                    std::array::from_fn(|s| {
                        n[0].iter()
                            .map(|x| x * (R::constant(2.) * pattern[s]))
                            .collect()
                    })
                } else {
                    spins(matrices)
                };
                let v = linear(dn)?;
                transition.push(if restricted {
                    vec![v[0]
                        .iter()
                        .zip(&v[1])
                        .map(|(a, b)| a * pattern[0] + b * pattern[1])
                        .collect::<Vec<_>>()]
                } else {
                    v
                });
            }
            // The potential of a density change `P` (per channel).
            let response = move |x: &Blocks<R>| -> Result<Vec<Vec<DMatrix<R>>>> {
                let mut v = linear(spins(x))?;
                v.truncate(channels);
                Ok(v)
            };
            Some((v0, transition, response))
        } else {
            None
        };
        // Add the `+U` Fock of the potentials `v` to the orbital-basis matrices `f`.
        let add_shells = |f: &mut [Matrix<R>], v: &[Vec<DMatrix<R>>], factor: Complex<R>| {
            for (b, f) in f.iter_mut().enumerate() {
                let fock = self.hubbard_fock(b % nk, &v[b / nk]);
                *f += c[b].adjoint() * fock * &c[b] * factor;
            }
        };
        // `G_c = G(tau_1) + i G(tau_2)` between the Bloch sums, in the orbital basis.
        let channel_of = |b: usize| b / nk;
        let mut g_mo: Vec<Matrix<R>> = (0..blocks)
            .map(|b| {
                let (k, ch) = (b % nk, channel_of(b));
                let mut sum = Matrix::<R>::zeros(m, m);
                for (part, p) in tau_potential.iter().enumerate() {
                    let f = self.potential_matrix(k, &p.s[ch], &p.v[ch], &p.t[ch]);
                    sum += if part == 0 { f } else { f * imaginary };
                }
                c[b].adjoint() * sum * &c[b]
            })
            .collect();
        // The two Hermitian parts of the transition density in the orbital basis, and their exact
        // exchange in `G` (per spin: a restricted total density carries half of it in each).
        let parts_mo: [Vec<Matrix<R>>; 2] = [
            kmat.iter().map(hermitian).collect(),
            kmat.iter()
                .map(|k| hermitian(&(k * (-imaginary))))
                .collect(),
        ];
        if exact > 0. {
            let factor = if restricted { 2. } else { 1. };
            for (part, t) in parts_mo.iter().enumerate() {
                for (g, f) in g_mo.iter_mut().zip(self.exchange_fock(state, t, factor)?) {
                    *g += if part == 0 { f } else { f * imaginary };
                }
            }
        }
        if let Some((_, transition, _)) = &hubbard {
            add_shells(&mut g_mo, &transition[0], real(R::ONE));
            add_shells(&mut g_mo, &transition[1], imaginary);
        }
        // The first-order Fock of a density change `P`, per channel: spin densities, its
        // exchange-correlation potential and the Hartree potential of its total.
        let fock1 = |x: &Blocks<R>| -> Result<Potential<R>> {
            let delta = spin_density(x, ground_pattern)?;
            let s = series(kind, &base, &delta)?;
            let mut out = if restricted {
                s.first.averaged()
            } else {
                s.first
            };
            let total: Vec<R> = if restricted {
                self.channel_density(&x[..nk], false)?.0
            } else {
                let a = self.channel_density(&x[..nk], false)?.0;
                let b = self.channel_density(&x[nk..2 * nk], false)?.0;
                a.iter().zip(&b).map(|(a, b)| *a + *b).collect()
            };
            let v = self.gradient_hartree(&total)?;
            for sp in 0..2 {
                for g in 0..n {
                    out.s[sp][g] += v[g];
                }
            }
            if let Some(nl) = &nonlocal {
                let [first, _] = nl.along(&delta);
                for sp in 0..2 {
                    out.add_curve(sp, R::ONE, &first);
                }
            }
            Ok(out)
        };
        let matrices_of = |p: &Potential<R>| -> Vec<Matrix<R>> {
            (0..blocks)
                .map(|b| {
                    let (k, ch) = (b % nk, channel_of(b));
                    c[b].adjoint() * self.potential_matrix(k, &p.s[ch], &p.v[ch], &p.t[ch]) * &c[b]
                })
                .collect()
        };
        let third_mo = matrices_of(&third);
        // `Gamma = eps (Q + Y) + g C^+ (F1[Delta + P_z] + F2) C n + G K^+ + G^+ K`.
        let gamma3: Vec<Matrix<R>> = (0..blocks)
            .map(|b| &g_mo[b] * kmat[b].adjoint() + g_mo[b].adjoint() * &kmat[b])
            .collect();
        let degeneracy = R::constant(state.degeneracy);
        // The virtual bands outside a window stay canonical by their own multipliers.
        let mut outside = vec![Matrix::<R>::zeros(m, m); blocks];
        for b in 0..blocks {
            let o = occupied[b];
            let top = if request.bands == 0 {
                m
            } else {
                (o + request.bands).min(m)
            };
            let e = &state.eigenvalues[b];
            for out in top..m {
                for inside in o..top {
                    let gap = e[out] - e[inside];
                    if gap.mag() < R::constant(DEGENERATE) {
                        return Err(invalid(
                            "the band window of the response cuts a degenerate level",
                        ));
                    }
                    let value = -gamma3[b][(out, inside)] / real(gap);
                    outside[b][(out, inside)] = value;
                    outside[b][(inside, out)] = value.conj();
                }
            }
        }
        let gamma_of = |y: &[Matrix<R>], fock: &[Matrix<R>]| -> Vec<Matrix<R>> {
            (0..blocks)
                .map(|b| {
                    let o = occupied[b];
                    let mut g = gamma3[b].clone();
                    for p in 0..m {
                        let e = real(state.eigenvalues[b][p]);
                        for r in 0..m {
                            g[(p, r)] += e * (q[b][(p, r)] + y[b][(p, r)]);
                        }
                        for r in 0..o {
                            g[(p, r)] += real(degeneracy) * (fock[b][(p, r)] + third_mo[b][(p, r)]);
                        }
                    }
                    g
                })
                .collect()
        };
        // The right-hand side of the Z-vector.
        let mut with_delta = delta.clone();
        for b in 0..blocks {
            with_delta[b] += &c[b] * &outside[b] * c[b].adjoint();
        }
        let mut f_delta = matrices_of(&fock1(&with_delta)?);
        // The same densities in the orbital basis, for the exact exchange of the first-order Fock.
        let add_exchange = |f: &mut [Matrix<R>], y: &[Matrix<R>]| -> Result<()> {
            if exact > 0. {
                let t: Vec<Matrix<R>> = q.iter().zip(y).map(|(a, b)| a + b).collect();
                for (f, x) in f.iter_mut().zip(self.exchange_fock(state, &t, 1.)?) {
                    *f += x;
                }
            }
            Ok(())
        };
        add_exchange(&mut f_delta, &outside)?;
        if let Some((_, _, response)) = &hubbard {
            add_shells(&mut f_delta, &response(&with_delta)?, real(R::ONE));
        }
        // A solvated reference: the reaction field moves with the density (see [`super::solvent`]).
        let solvated = state.solvation.clone();
        if solvated.is_some() {
            let change = self.solvent_change(&ground_density, &with_delta)?;
            self.add_solvent_fock(&mut f_delta, c, &change)?;
        }
        let gamma0 = gamma_of(&outside, &f_delta);
        let nu = ground.elements.len();
        let mut rhs = Matrix::<R>::zeros(2 * nu, 1);
        for (e, el) in ground.elements.iter().enumerate() {
            let g = gamma0[el.block][(el.a, el.i)] - gamma0[el.block][(el.i, el.a)].conj();
            rhs[(e, 0)] = -g;
            rhs[(nu + e, 0)] = -g.conj();
        }
        let mut big = Matrix::<R>::zeros(2 * nu, 2 * nu);
        for i in 0..nu {
            for j in 0..nu {
                big[(i, j)] = ground.a[(i, j)];
                big[(i, nu + j)] = ground.b[(i, j)];
                big[(nu + i, j)] = ground.b[(i, j)].conj();
                big[(nu + i, nu + j)] = ground.a[(i, j)].conj();
            }
        }
        let hessian = big.clone();
        let factor = big.cholesky().ok_or_else(|| {
            invalid("the orbital Hessian of the ground state is not positive definite (the Z-vector has no solution)")
        })?;
        let z = if solvated.is_some() {
            super::solvent::coupled_solve(&hessian, &factor, &rhs, |z| {
                let mut y: Vec<_> = outside.iter().map(|o| o.clone() * real(R::ZERO)).collect();
                for (e, el) in ground.elements.iter().enumerate() {
                    y[el.block][(el.a, el.i)] = z[(e, 0)];
                    y[el.block][(el.i, el.a)] = z[(e, 0)].conj();
                }
                let change = self.solvent_change(&ground_density, &back(&y))?;
                let mut f: Vec<_> = y.iter().map(|y| y.clone() * real(R::ZERO)).collect();
                self.add_solvent_fock(&mut f, c, &change)?;
                let mut out = z.clone() * real(R::ZERO);
                for (e, el) in ground.elements.iter().enumerate() {
                    let v = f[el.block][(el.a, el.i)] * real(degeneracy);
                    out[(e, 0)] = v;
                    out[(nu + e, 0)] = v.conj();
                }
                Ok(out)
            })?
        } else {
            factor.solve(&rhs)
        };
        let mut y = outside.clone();
        for (e, el) in ground.elements.iter().enumerate() {
            y[el.block][(el.a, el.i)] = z[(e, 0)];
            y[el.block][(el.i, el.a)] = z[(e, 0)].conj();
        }
        // The relaxed density and the energy-weighted density.
        let y_ao = back(&y);
        let relaxed: Blocks<R> = delta.iter().zip(&y_ao).map(|(a, b)| a + b).collect();
        let p_potential = fock1(&relaxed)?;
        let mut f_relaxed = matrices_of(&p_potential);
        add_exchange(&mut f_relaxed, &y)?;
        let shells_relaxed = match &hubbard {
            Some((_, _, response)) => {
                let v = response(&relaxed)?;
                add_shells(&mut f_relaxed, &v, real(R::ONE));
                Some(v)
            }
            None => None,
        };
        let reaction = match &solvated {
            Some(own) => {
                let change = self.solvent_change(&ground_density, &relaxed)?;
                self.add_solvent_fock(&mut f_relaxed, c, &change)?;
                // The potential of the ground field is that of the state's own scalar field.
                let mut own = own.clone();
                own.v_solv_atom.iter_mut().for_each(|v| *v = 0.);
                Some((own, change))
            }
            None => None,
        };
        let gamma = gamma_of(&y, &f_relaxed);
        let (mut same, mut mixed) = (0f64, 0f64);
        for b in 0..blocks {
            let o = occupied[b];
            for p in 0..m {
                for r in 0..p {
                    let d = (gamma[b][(p, r)] - gamma[b][(r, p)].conj()) * real(half);
                    let size = d.re.mag().larger(d.im.mag()).report();
                    if (p < o) == (r < o) {
                        same = same.max(size);
                    } else {
                        mixed = mixed.max(size);
                    }
                }
            }
        }
        let mut weighted: Blocks<R> = (0..blocks)
            .map(|b| &c[b] * hermitian(&gamma[b]) * c[b].adjoint())
            .collect();
        // The overlap derivative of the `+U` terms joins the energy-weighted density with the
        // opposite sign: `tr[V(ground) n(P)]`, `tr[V(P) n(ground)]` and `Omega_U` of the
        // transition density.
        if let (Some((v0, transition, _)), Some(v_p)) = (&hubbard, &shells_relaxed) {
            for (b, w) in weighted.iter_mut().enumerate() {
                let (k, ch) = (b % nk, b / nk);
                *w -= self.hubbard_overlap_response(k, &relaxed[b], &v0[ch]);
                *w -= self.hubbard_overlap_response(k, &ground_density[b], &v_p[ch]);
                for (matrices, v) in parts.iter().zip(transition) {
                    *w -= self.hubbard_overlap_response(k, &matrices[b], &v[ch])
                        * real(R::constant(2.));
                }
            }
        }
        // The passes.
        let mut states: Vec<(State<R>, Part)> =
            vec![(self.gradient_state(&relaxed, channels)?, Part::OneBody)];
        // Coulomb forms `lambda/2 (rho|rho)`, and what the stress needs of them.
        // Summed in the run's arithmetic; the sweep's interface takes it in f64.
        let mut explicit = [[R::ZERO; 3]; 3];
        let no_charges = vec![0.; self.charges.len()];
        let add_virial = |explicit: &mut [[R; 3]; 3], rho: &[R], charges: &[f64], scale: R| {
            let v = self.es.virial_at(&self.grid, rho, charges, None);
            for i in 0..3 {
                for j in 0..3 {
                    explicit[i][j] += scale * v[i][j];
                }
            }
        };
        let total_density = |x: &Blocks<R>| -> Result<Vec<R>> {
            let mut out = vec![R::ZERO; n];
            for ch in 0..channels {
                let (rho, _, _) = self.channel_density(&x[ch * nk..(ch + 1) * nk], false)?;
                for (o, r) in out.iter_mut().zip(&rho) {
                    *o += *r;
                }
            }
            Ok(out)
        };
        let form = |x: &Blocks<R>, lambda: R, explicit: &mut [[R; 3]; 3]| -> Result<State<R>> {
            let mut s = self.gradient_state(x, channels)?;
            let rho = total_density(x)?;
            let v = self.gradient_hartree(&rho)?;
            s.hartree = v.iter().map(|v| *v * lambda).collect();
            s.adjoint_density = rho.iter().map(|r| *r * lambda).collect();
            if request.stress {
                add_virial(explicit, &rho, &no_charges, lambda);
            }
            Ok(s)
        };
        let plus: Blocks<R> = ground_density
            .iter()
            .zip(&relaxed)
            .map(|(a, b)| a + b)
            .collect();
        states.push((form(&plus, R::ONE, &mut explicit)?, Part::Hartree));
        states.push((
            form(&ground_density, -R::ONE, &mut explicit)?,
            Part::Hartree,
        ));
        states.push((form(&relaxed, -R::ONE, &mut explicit)?, Part::Hartree));
        if !triplet {
            let lambda = R::constant(if restricted { 4. } else { 2. });
            for matrices in &parts {
                states.push((form(matrices, lambda, &mut explicit)?, Part::Hartree));
            }
        }
        if request.stress {
            let rho = total_density(&relaxed)?;
            add_virial(&mut explicit, &rho, &self.charges, R::ONE);
            add_virial(&mut explicit, &rho, &no_charges, -R::ONE);
        }
        let field = |x: &Blocks<R>, p: &Potential<R>, energy: Vec<R>| -> Result<State<R>> {
            let mut s = self.gradient_state(x, channels)?;
            s.scalar = (0..channels).map(|ch| p.s[ch].clone()).collect();
            if gradient && kind.gradient() {
                s.vector = (0..channels).map(|ch| p.v[ch].clone()).collect();
            }
            if meta {
                s.tau_slope = (0..channels).map(|ch| p.t[ch].clone()).collect();
            }
            s.energy_density = energy;
            Ok(s)
        };
        // The exchange-correlation potential of the ground state along `P` ...
        let mut own = Potential::<R>::zero(n);
        for ch in 0..channels {
            own.s[ch] = state.scalar[ch].clone();
            if !state.vector.is_empty() && !state.vector[ch][0].is_empty() {
                own.v[ch] = state.vector[ch].clone();
            }
            if !state.tau_slope.is_empty() {
                own.t[ch] = state.tau_slope[ch].clone();
            }
        }
        let mut energy_p = vec![R::ZERO; n];
        for ch in 0..channels {
            let (rho, grad, tau) =
                self.channel_density(&relaxed[ch * nk..(ch + 1) * nk], gradient)?;
            for g in 0..n {
                energy_p[g] += own.s[ch][g] * rho[g] + own.t[ch][g] * tau[g];
                for a in 0..3 {
                    energy_p[g] += own.v[ch][a][g] * grad[a][g];
                }
            }
        }
        if let Some(nl) = &nonlocal {
            // The weight derivative of the pair sum is not the potential against the density.
            let delta = spin_density(&relaxed, ground_pattern)?;
            let [first, _] = nl.along(&delta);
            for g in 0..n {
                let mut potential = nl.potential.0[g] * (delta.n[0][g] + delta.n[1][g]);
                for a in 0..3 {
                    potential += nl.potential.1[a][g] * (delta.grad[0][a][g] + delta.grad[1][a][g]);
                }
                energy_p[g] += first.energy[g] - potential;
            }
            nonlocal_pairs.push(first);
        }
        let mut along = field(&relaxed, &own, energy_p)?;
        along.solvation = reaction.as_ref().map(|(own, _)| own.clone());
        states.push((along, Part::Field));
        // ... the kernel along `P` and the third derivative along `tau` on the ground density,
        // whose Hartree parts are in the forms above ...
        let mut on_ground = {
            let delta = spin_density(&relaxed, ground_pattern)?;
            let s = series(kind, &base, &delta)?;
            let mut out = if restricted {
                s.first.averaged()
            } else {
                s.first
            };
            if let Some(first) = nonlocal_pairs.last() {
                for sp in 0..channels {
                    out.add_curve(sp, R::ONE, first);
                }
            }
            out
        };
        on_ground.add(R::ONE, &third);
        if let Some((_, change)) = &reaction {
            for scalar in on_ground.s.iter_mut().take(channels) {
                for (s, v) in scalar.iter_mut().zip(&change.v_solv_atom) {
                    *s += R::constant(*v);
                }
            }
        }
        let mut ground_field = field(&ground_density, &on_ground, vec![R::ZERO; n])?;
        ground_field.solvation = reaction.as_ref().map(|(_, change)| change.clone());
        states.push((ground_field, Part::Field));
        // ... and the kernel itself along the transition densities: `Omega_K = tr[G tau]`, whose
        // derivative at fixed ground density is twice `G` on them.
        let two = R::constant(2.);
        for (part, matrices) in parts.iter().enumerate() {
            // The semilocal part of `G` (the Hartree part is in the forms).
            let mut xc = tau_potential[part].clone();
            if !triplet {
                let v = self.gradient_hartree(&tau_total[part])?;
                let lambda = if restricted { two } else { R::ONE };
                for ch in 0..channels {
                    for g in 0..n {
                        xc.s[ch][g] -= lambda * v[g];
                    }
                }
            }
            let mut scaled = Potential::<R>::zero(n);
            scaled.add(two, &xc);
            states.push((
                field(matrices, &scaled, kernel_energy[part].clone())?,
                Part::Field,
            ));
        }
        let mut overlap = self.gradient_state(&weighted, channels)?;
        overlap.eigenvalues = overlap.occupations.clone();
        for occupations in &mut overlap.occupations {
            occupations.iter_mut().for_each(|v| *v = R::ONE);
        }
        states.push((overlap, Part::Overlap));
        // The exact exchange: the cross term of the ground and relaxed densities,
        // `E_x(D + P+) - E_x(P+) - E_x(D + P-) + E_x(P-)`, and `Omega_x = 4 E_x` (restricted) or
        // `2 E_x` of each Hermitian part of the transition density.
        if exact > 0. {
            let p_mo: Vec<Matrix<R>> = q.iter().zip(&y).map(|(a, b)| a + b).collect();
            // The cross term is `(E_x(D + P) - E_x(D - P)) / 2`, in two passes.
            let mut exchange = vec![];
            for sign in [1., -1.] {
                let sum: Vec<Matrix<R>> = p_mo
                    .iter()
                    .enumerate()
                    .map(|(b, p)| {
                        let mut t = p * real(R::constant(sign));
                        for i in 0..m {
                            t[(i, i)] += real(state.occupations[b][i]);
                        }
                        t
                    })
                    .collect();
                let total = self.natural_bands(&sum, c)?;
                exchange.push(self.exchange_state(state, total, 0.5 * sign)?);
            }
            let factor = if restricted { 4. } else { 2. };
            for t in &parts_mo {
                let bands = self.natural_bands(t, c)?;
                exchange.push(self.exchange_state(state, bands, factor)?);
            }
            // Their strain derivatives come from the sweep's own exchange terms.
            states.extend(exchange.into_iter().map(|s| (s, Part::Field)));
        }
        if request.stress {
            for curve in &nonlocal_pairs {
                for i in 0..3 {
                    for j in 0..3 {
                        explicit[i][j] += curve.virial[i][j];
                    }
                }
            }
        }
        // On the subgroup that keeps the densities, the sweeps visit its irreducible k-points
        // and grid points and average the result over it.
        // The continuum's sums run over the whole mesh.
        let reduced = if solvated.is_some() {
            None
        } else {
            reduce(&[&delta, &parts[0], &parts[1], &ground_density])?
        };
        if request.stress {
            if let Some((_, change)) = &reaction {
                for i in 0..3 {
                    for j in 0..3 {
                        explicit[i][j] += R::constant(change.continuum_virial[i][j]);
                    }
                }
            }
        }
        let swept = reduced.as_ref().unwrap_or(self);
        let (operations, swept_kpoints) = (
            swept.symmetry_table().map_or(1, |s| s.len()),
            swept.kpoints.len(),
        );
        let ground_state = match &reduced {
            Some(sub) => Some(self.restricted(sub, state)?),
            None => None,
        };
        if let Some(sub) = &reduced {
            for (s, _) in &mut states {
                *s = self.restricted(sub, s)?;
            }
        }
        let passes: Vec<(&State<R>, Part)> = states.iter().map(|(s, p)| (s, *p)).collect();
        // The exact exchange of these passes reads band weights of either sign.
        let (excited, excited_sigma) = swept.signed_weights(|| {
            // The exchange passes of the whole grid share one set of pair solves.
            let mut given = vec![];
            if swept.symmetry_table().is_none() {
                let exchange: Vec<&State<R>> = passes
                    .iter()
                    .map(|(s, _)| *s)
                    .filter(|s| s.exchange_fraction != 0.)
                    .collect();
                if let Some(terms) = swept.shared_exchange_terms(&exchange, request.stress)? {
                    let mut terms = terms.into_iter();
                    given = passes
                        .iter()
                        .map(|(s, _)| (s.exchange_fraction != 0.).then(|| terms.next()).flatten())
                        .collect();
                }
            }
            force::derivatives_sweep_given(
                swept,
                &passes,
                basis,
                request.stress,
                request
                    .stress
                    .then(|| explicit.map(|row| row.map(|v| v.report()))),
                reduced.is_some(),
                given,
            )
        })?;
        let (ground_forces, ground_stress) = force::derivatives_sweep(
            swept,
            &[(ground_state.as_ref().unwrap_or(state), Part::All)],
            basis,
            request.stress,
            None,
            reduced.is_some(),
        )?;
        let forces = ground_forces
            .iter()
            .zip(&excited)
            .enumerate()
            .map(|(atom, (g, e))| {
                std::array::from_fn(|k| {
                    let pairs: R = nonlocal_pairs.iter().map(|c| c.force[3 * atom + k]).sum();
                    let solvent = reaction
                        .as_ref()
                        .map_or(0., |(_, change)| change.nuclear_forces[atom][k]);
                    g[k] + e[k] - pairs.report() + solvent
                })
            })
            .collect();
        let stress = ground_stress
            .zip(excited_sigma)
            .map(|(g, e)| std::array::from_fn(|i| std::array::from_fn(|j| g[i][j] + e[i][j])));
        Ok(Forces {
            omega: omega.report(),
            forces,
            ground_forces,
            stress,
            ground_stress,
            transitions: dimension,
            gap,
            asymmetry: (same, mixed),
            operations,
            swept_kpoints,
            response_kpoints: response_kpoints.get(),
        })
    }
}
