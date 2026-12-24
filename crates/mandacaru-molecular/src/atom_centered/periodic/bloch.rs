//! The Bloch sums of the basis at the grid points: `chi_a^k(r) = sum_T e^{i k.T} phi_a(r - R_a - T)`
//! and their gradients, one `m x points` complex matrix per k-point and component, held as a real
//! plane and (away from Gamma) an imaginary one so every product is a real matrix product.
use super::{
    grid::PeriodicGrid,
    lattice::{KPoint, Translation},
};
use crate::atom_centered::engine::column_scaled;
use mandacaru_basis::{Basis, Orbital, RadialMemo};
use mandacaru_math::{gemm::real_product, Context, Result};
use mandacaru_models::grid_xc::GridReal;
use nalgebra::DMatrix;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

/// A complex matrix as real and (when nonzero) imaginary planes.
#[derive(Clone)]
pub struct Cx<R: GridReal> {
    pub re: DMatrix<R>,
    pub im: Option<DMatrix<R>>,
}

impl<R: GridReal> Cx<R> {
    /// `conj(a) diag(f) b^T`: the Gram matrix of two Bloch sums under the weights `f`.
    pub fn cross(a: &Cx<R>, b: &Cx<R>, f: &[R]) -> DMatrix<Complex<R>> {
        let m = a.re.nrows();
        let ar = column_scaled(&a.re, f);
        let mut re = real_product(&ar, &b.re.transpose());
        let mut im = DMatrix::<R>::zeros(m, m);
        if let Some(bi) = &b.im {
            im += real_product(&ar, &bi.transpose());
        }
        if let Some(ai) = &a.im {
            let ai = column_scaled(ai, f);
            if let Some(bi) = &b.im {
                re += real_product(&ai, &bi.transpose());
            }
            im -= real_product(&ai, &b.re.transpose());
        }
        DMatrix::from_fn(m, m, |i, j| Complex::new(re[(i, j)], im[(i, j)]))
    }
    /// `sum_c f_c x_c` of three components under real point fields.
    pub fn combine(parts: &[Cx<R>; 3], f: &[Vec<R>; 3]) -> Cx<R> {
        let scale = |c: &Cx<R>, field: &[R]| Cx {
            re: column_scaled(&c.re, field),
            im: c.im.as_ref().map(|i| column_scaled(i, field)),
        };
        let mut out = scale(&parts[0], &f[0]);
        for k in 1..3 {
            let t = scale(&parts[k], &f[k]);
            out.re += &t.re;
            match (&mut out.im, t.im) {
                (Some(o), Some(i)) => *o += i,
                (None, Some(i)) => out.im = Some(i),
                _ => {}
            }
        }
        out
    }
    /// `X^T C` for the columns `C` (`m x bands`, complex): the band values at the points
    /// (`points x bands`).
    pub fn bands(&self, c: &DMatrix<Complex<R>>) -> (DMatrix<R>, DMatrix<R>) {
        let cr = c.map(|z| z.re);
        let ci = c.map(|z| z.im);
        let xr = self.re.transpose();
        let mut re = real_product(&xr, &cr);
        let mut im = real_product(&xr, &ci);
        if let Some(xi) = &self.im {
            let xi = xi.transpose();
            re -= real_product(&xi, &ci);
            im += real_product(&xi, &cr);
        }
        (re, im)
    }
}

pub struct Bloch<R: GridReal> {
    pub fraction: [f64; 3],
    pub value: Cx<R>,
    pub gradient: [Cx<R>; 3],
}

/// The Bloch sums at every point for every k-point.
pub fn build<R: GridReal>(
    ctx: &Context,
    basis: &Basis,
    grid: &PeriodicGrid,
    kpoints: &[KPoint],
) -> Result<Vec<Bloch<R>>> {
    build_orbitals(ctx, &basis.orbitals, grid, kpoints)
}

/// [`build`] of a list of orbitals (the auxiliary densities of a density fit have no basis).
pub fn build_orbitals<R: GridReal>(
    ctx: &Context,
    orbitals: &[Orbital],
    grid: &PeriodicGrid,
    kpoints: &[KPoint],
) -> Result<Vec<Bloch<R>>> {
    let m = orbitals.len();
    let n = grid.len();
    let nk = kpoints.len();
    let _memory = ctx.reserve(nk * 8 * m * n * std::mem::size_of::<R>())?;
    let atoms = grid.rules.len();
    let mut by_atom: Vec<Vec<usize>> = vec![vec![]; atoms];
    for (o, orbital) in orbitals.iter().enumerate() {
        by_atom[orbital.atom].push(o);
    }
    let radius: Vec<f64> = orbitals
        .iter()
        .map(|o| match &o.radial {
            mandacaru_basis::Radial::Numerical(t) => t.radius(),
            mandacaru_basis::Radial::Tabulated(t) => {
                t.knots.as_slice().last().copied().unwrap_or(0.)
            }
            _ => f64::INFINITY,
        })
        .collect();
    let largest: Vec<f64> = by_atom
        .iter()
        .map(|orbs| orbs.iter().map(|&o| radius[o]).fold(0., f64::max))
        .collect();
    type List = Vec<(Translation, Vec<(f64, f64)>)>;
    let lists: Vec<Vec<List>> = grid
        .rules
        .iter()
        .map(|owner| {
            (0..atoms)
                .map(|at| {
                    let c = &grid.rules[at].center;
                    let delta: [f64; 3] = std::array::from_fn(|k| owner.center[k] - c[k]);
                    grid.cell
                        .translations_around(delta, owner.reach + largest[at])
                        .into_iter()
                        .map(|t| {
                            let phases = kpoints
                                .iter()
                                .map(|k| {
                                    let angle = 2.
                                        * PI
                                        * (0..3)
                                            .map(|i| k.fraction[i] * t.n[i] as f64)
                                            .sum::<f64>();
                                    (angle.cos(), angle.sin())
                                })
                                .collect();
                            (t, phases)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let complex: Vec<bool> = kpoints
        .iter()
        .map(|k| k.fraction.iter().any(|v| v.abs() > 1e-12))
        .collect();
    let stride = nk * 2 * 4 * m;
    let index =
        |ik: usize, part: usize, comp: usize, o: usize| ((ik * 2 + part) * 4 + comp) * m + o;
    let columns: Vec<Vec<R>> = (0..n)
        .into_par_iter()
        .map(|g| {
            let owner = grid.owner[g] as usize;
            let p = grid.points[g];
            let mut out = vec![R::ZERO; stride];
            let mut memo = RadialMemo::<R>::default();
            for (at, orbs) in by_atom.iter().enumerate() {
                for (t, phases) in &lists[owner][at] {
                    let q: [f64; 3] = std::array::from_fn(|k| p[k] - t.vector[k]);
                    for &o in orbs {
                        let orbital = &orbitals[o];
                        let d: f64 = (0..3).map(|k| (q[k] - orbital.center[k]).powi(2)).sum();
                        if d > radius[o] * radius[o] {
                            continue;
                        }
                        let qr = q.map(R::constant);
                        let v = orbital.evaluate_with_in(qr, &mut memo);
                        let gr = orbital.gradient_with_in(qr, &mut memo);
                        let comps = [v, gr[0], gr[1], gr[2]];
                        for (ik, &(c, s)) in phases.iter().enumerate() {
                            let (c, s) = (R::constant(c), R::constant(s));
                            for (comp, x) in comps.iter().enumerate() {
                                out[index(ik, 0, comp, o)] += c * *x;
                                if complex[ik] {
                                    out[index(ik, 1, comp, o)] += s * *x;
                                }
                            }
                        }
                    }
                }
            }
            out
        })
        .collect();
    let mut result = vec![];
    for (ik, k) in kpoints.iter().enumerate() {
        let plane = |part: usize, comp: usize| -> DMatrix<R> {
            let mut matrix = DMatrix::<R>::zeros(m, n);
            for (g, column) in columns.iter().enumerate() {
                let base = index(ik, part, comp, 0);
                matrix
                    .column_mut(g)
                    .copy_from_slice(&column[base..base + m]);
            }
            matrix
        };
        let cx = |comp: usize| Cx {
            re: plane(0, comp),
            im: complex[ik].then(|| plane(1, comp)),
        };
        result.push(Bloch {
            fraction: k.fraction,
            value: cx(0),
            gradient: [cx(1), cx(2), cx(3)],
        });
    }
    Ok(result)
}

/// The atomic ZORA kernel `1 / (1 - V / 2c^2)` at every point, `V` the superposed free-atom
/// potentials of the atoms and their lattice images (empty for a nonrelativistic basis).
pub fn zora_kernel(basis: &Basis, grid: &PeriodicGrid) -> Vec<f64> {
    if basis.zora.is_empty() {
        return vec![];
    }
    let atoms = grid.rules.len();
    let lists: Vec<Vec<Vec<Translation>>> = grid
        .rules
        .iter()
        .map(|owner| {
            (0..atoms)
                .map(|at| match &basis.zora[at] {
                    None => vec![],
                    Some(potential) => {
                        let c = &grid.rules[at].center;
                        let delta: [f64; 3] = std::array::from_fn(|k| owner.center[k] - c[k]);
                        grid.cell
                            .translations_around(delta, owner.reach + potential.radius())
                    }
                })
                .collect()
        })
        .collect();
    (0..grid.len())
        .into_par_iter()
        .map(|g| {
            let owner = grid.owner[g] as usize;
            let p = grid.points[g];
            let mut v = 0.;
            for (at, potential) in basis.zora.iter().enumerate() {
                let Some(potential) = potential else { continue };
                for t in &lists[owner][at] {
                    let c: [f64; 3] =
                        std::array::from_fn(|k| grid.rules[at].center[k] + t.vector[k]);
                    v += mandacaru_basis::zora_source(potential, p, c).0;
                }
            }
            mandacaru_basis::zora_kernel(v)
        })
        .collect()
}

/// The gradient of the superposed free-atom potential (atoms and lattice images) at every point
/// (empty for a nonrelativistic basis): the field the spin-orbit operator `sigma . (grad K x p)`
/// reads through `grad K = k^2 grad V / (4 c^2)`.
pub fn zora_gradient(basis: &Basis, grid: &PeriodicGrid) -> Vec<[f64; 3]> {
    if basis.zora.is_empty() {
        return vec![];
    }
    let atoms = grid.rules.len();
    let lists: Vec<Vec<Vec<Translation>>> = grid
        .rules
        .iter()
        .map(|owner| {
            (0..atoms)
                .map(|at| match &basis.zora[at] {
                    None => vec![],
                    Some(potential) => {
                        let c = &grid.rules[at].center;
                        let delta: [f64; 3] = std::array::from_fn(|k| owner.center[k] - c[k]);
                        grid.cell
                            .translations_around(delta, owner.reach + potential.radius())
                    }
                })
                .collect()
        })
        .collect();
    (0..grid.len())
        .into_par_iter()
        .map(|g| {
            let owner = grid.owner[g] as usize;
            let p = grid.points[g];
            let mut v = [0.; 3];
            for (at, potential) in basis.zora.iter().enumerate() {
                let Some(potential) = potential else { continue };
                for t in &lists[owner][at] {
                    let c: [f64; 3] =
                        std::array::from_fn(|k| grid.rules[at].center[k] + t.vector[k]);
                    let d = mandacaru_basis::zora_source(potential, p, c).1;
                    for k in 0..3 {
                        v[k] += d[k];
                    }
                }
            }
            v
        })
        .collect()
}
