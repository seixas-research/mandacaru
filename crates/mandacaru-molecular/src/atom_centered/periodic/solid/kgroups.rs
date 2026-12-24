//! The little groups of the k-points on the point sweeps of a crystal solve. The operations of the
//! space group that keep a k-point (modulo a reciprocal vector; the antiunitary ones of a
//! magnetic group too) leave that block's density matrix invariant when the state keeps the
//! group, so the bands, the density and the matrix elements of the block need only the points
//! irreducible under that little group: the matrix is completed as `sum_g U_g F_w U_g^dagger`
//! (`U_g` the lift of the operation on the Bloch sums at `k`) and the density is carried to the
//! orbit of each point by the operation itself. The block of a k-point in general position has a
//! trivial little group and sweeps the whole grid.
use super::super::bloch::Cx;
use super::super::flip::{cart, fraction};
use super::super::grid::Symmetric;
use super::super::spinor_exchange::time_reversal_spin;
use super::blocks::rotation;
use super::fock::{add_density, average_scalar, expand_scalar, expand_vector};
use super::spinor::spinor_arrays;
use super::{Matrix, Solid, State};
use nalgebra::DMatrix;
use crate::atom_centered::double_group::spinor_lift;
use crate::real::MolecularReal;
use num_complex::Complex;

/// The little group of one k-point with its irreducible points and the tables there.
pub(in crate::atom_centered::periodic) struct KGroup<R: MolecularReal> {
    /// The operations (rows of the space group, the identity first) of the little group.
    pub ops: Vec<usize>,
    /// The little group as a grid group (orbits of the points under its operations).
    pub sub: Symmetric,
    /// The irreducible points of `sub`.
    pub points: Vec<usize>,
    /// `w mult / |little group|` at those points: the share a point carries into a matrix
    /// element (the completion over the group restores its orbit).
    pub share: Vec<R>,
    pub value: Cx<R>,
    pub gradient: [Cx<R>; 3],
    /// The orbital lift of each operation on the Bloch sums at this k-point.
    pub orbital: Vec<Matrix<R>>,
}

/// The columns `points` of a Bloch-sum table.
fn pick<R: MolecularReal>(c: &Cx<R>, points: &[usize]) -> Cx<R> {
    Cx {
        re: c.re.select_columns(points.iter()),
        im: c.im.as_ref().map(|i| i.select_columns(points.iter())),
    }
}

fn biggest<R: MolecularReal>(a: &Matrix<R>) -> R {
    a.iter()
        .map(|z| z.re.hyp(z.im))
        .fold(R::ZERO, |x, y| if y > x { y } else { x })
}

impl<R: MolecularReal> Solid<R> {
    /// The little groups of the k-points (None where the little group is the identity, or the
    /// solid has no group or no shell layout), built at first use.
    pub(in crate::atom_centered::periodic) fn k_groups(&self) -> &[Option<KGroup<R>>] {
        self.k_groups.get_or_init(|| self.build_k_groups())
    }

    fn build_k_groups(&self) -> Vec<Option<KGroup<R>>> {
        let nk = self.kpoints.len();
        let none = || (0..nk).map(|_| None).collect();
        let (Some(sym), Some(shells)) = (self.sym.as_ref(), self.lift_shells.as_ref()) else {
            return none();
        };
        if sym.len() < 2 || self.operations.len() != sym.len() {
            return none();
        }
        let cell = &self.grid.cell;
        let integer = |f: [f64; 3]| f.iter().all(|v| (v - v.round()).abs() < 1e-8);
        (0..nk)
            .map(|k| {
                let point = &self.kpoints[k];
                let kc = cart(cell, point.fraction);
                let ops: Vec<usize> = (0..sym.len())
                    .filter(|&g| {
                        if g == 0 {
                            return true;
                        }
                        let s = &self.operations[g].rotation;
                        // A unitary operation keeps k when `S k = k + G`; an antiunitary one
                        // (the operation with time reversal) when `-S k = k + G`.
                        let sign = if sym.reversal[g] { 1. } else { -1. };
                        let d: [f64; 3] = std::array::from_fn(|i| {
                            (0..3).map(|j| s[i][j] * kc[j]).sum::<f64>() + sign * kc[i]
                        });
                        integer(fraction(cell, d))
                    })
                    .collect();
                if ops.len() < 2 {
                    return None;
                }
                let sub = sym.restrict(&ops);
                let points: Vec<usize> = sub.irr.iter().map(|&p| p as usize).collect();
                let order = sub.len() as f64;
                let share: Vec<R> = points
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| self.weight[p] * R::constant(sub.mult[i] / order))
                    .collect();
                let b = &self.bloch[k];
                Some(KGroup {
                    orbital: ops
                        .iter()
                        .map(|&g| self.orbital_lift(shells, k, g))
                        .collect(),
                    value: pick(&b.value, &points),
                    gradient: std::array::from_fn(|a| pick(&b.gradient[a], &points)),
                    ops,
                    sub,
                    points,
                    share,
                })
            })
            .collect()
    }

    /// The little groups a collinear state may sweep on: those whose every block's density
    /// matrix is invariant under the lifts (a partly filled degenerate shell that breaks the
    /// group fails it and that k-point sweeps the whole grid). `blocks[k]` is channel-major
    /// `(coefficients, occupations)` of k-point `k`.
    pub(in crate::atom_centered::periodic) fn active_k_groups_collinear(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        channels: usize,
    ) -> Vec<Option<&KGroup<R>>> {
        let nk = self.kpoints.len();
        let m = self.m();
        self.k_groups()
            .iter()
            .enumerate()
            .map(|(k, kg)| {
                let kg = kg.as_ref()?;
                if kg
                    .ops
                    .iter()
                    .any(|&g| self.sym.as_ref().is_some_and(|s| s.reversal[g]))
                {
                    return None;
                }
                for ch in 0..channels {
                    let b = ch * nk + k;
                    let (c, occ) = (&coefficients[b], &occupations[b]);
                    let mut p = Matrix::<R>::zeros(m, m);
                    for i in Self::used_bands(occ) {
                        p += c.column(i) * c.column(i).adjoint() * Complex::new(occ[i], R::ZERO);
                    }
                    let limit = R::constant(1e-9).larger(R::constant(1e3) * R::EPS) * biggest(&p);
                    for u in &kg.orbital {
                        if biggest(&(u * &p * u.adjoint() - &p)) > limit {
                            return None;
                        }
                    }
                }
                Some(kg)
            })
            .collect()
    }

    /// The lifts of a spinor state on the little groups: per k-point the `2m x 2m` operator of
    /// each operation (and whether it is antiunitary, completing with the conjugate) when the
    /// density matrix of the k-point's spinors is invariant under all of them.
    pub(in crate::atom_centered::periodic) fn active_k_groups_spinor(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
    ) -> Vec<Option<(&KGroup<R>, Vec<(Matrix<R>, bool)>)>> {
        let m2 = 2 * self.m();
        let m = self.m();
        let Some(sym) = self.sym.as_ref() else {
            return (0..coefficients.len()).map(|_| None).collect();
        };
        self.k_groups()
            .iter()
            .enumerate()
            .map(|(k, kg)| {
                let kg = kg.as_ref()?;
                let (c, occ) = (&coefficients[k], &occupations[k]);
                let mut p = Matrix::<R>::zeros(m2, m2);
                for i in Self::used_bands(occ) {
                    p += c.column(i) * c.column(i).adjoint() * Complex::new(occ[i], R::ZERO);
                }
                let limit = R::constant(1e-9).larger(R::constant(1e3) * R::EPS) * biggest(&p);
                let conjugate = p.map(|z| z.conj());
                let mut lifts = Vec::with_capacity(kg.ops.len());
                for (i, &g) in kg.ops.iter().enumerate() {
                    let anti = sym.reversal[g];
                    let mut found = None;
                    for adjoint in [false, true] {
                        // An antiunitary operation acts on the coefficients as
                        // `c -> u conj(c)` with the conjugated orbital lift (the Bloch phase
                        // of `S k` conjugated by time reversal; real at Gamma).
                        let orbital = if anti {
                            kg.orbital[i].map(|z| z.conj())
                        } else {
                            kg.orbital[i].clone()
                        };
                        let mut u =
                            spinor_lift(&rotation(&self.operations[g].rotation), &orbital, adjoint);
                        if anti {
                            u *= time_reversal_spin::<R>(m);
                        }
                        let moved = if anti {
                            &u * &conjugate * u.adjoint()
                        } else {
                            &u * &p * u.adjoint()
                        };
                        if biggest(&(&moved - &p)) <= limit {
                            found = Some(u);
                            break;
                        }
                    }
                    lifts.push((found?, anti));
                }
                Some((kg, lifts))
            })
            .collect()
    }

    /// The density of the bands of a collinear state on the whole grid, spin channels summed: the
    /// k-points of an active little group swept on its irreducible points and carried to the
    /// orbits, the others on the whole grid, then averaged over the space group (the density the
    /// solve built its fields from).
    pub(in crate::atom_centered::periodic) fn bands_density(
        &self,
        state: &State<R>,
        active: &[Option<&KGroup<R>>],
    ) -> Vec<R> {
        let (n, nk, m) = (self.grid.len(), self.kpoints.len(), self.m());
        let mut rho = vec![R::ZERO; n];
        let mut no_gradient: [Vec<R>; 3] = std::array::from_fn(|_| vec![]);
        for b in 0..state.channels * nk {
            let k = b % nk;
            let used: Vec<usize> = (0..m)
                .filter(|&i| state.occupations[b][i] > R::constant(1e-14))
                .collect();
            if used.is_empty() {
                continue;
            }
            let c = DMatrix::from_fn(m, used.len(), |a, i| state.coefficients[b][(a, used[i])]);
            let wk = R::constant(self.kpoints[k].weight);
            let bands = (&c, used.as_slice(), state.occupations[b].as_slice(), wk);
            match active[k] {
                Some(kg) => {
                    let mut part = vec![R::ZERO; kg.points.len()];
                    add_density(
                        (&kg.value, &kg.gradient),
                        bands,
                        (false, false),
                        (&mut part, &mut no_gradient, &mut []),
                    );
                    add(&mut rho, &expand_scalar(&kg.sub, &part));
                }
                None => add_density(
                    (&self.bloch[k].value, &self.bloch[k].gradient),
                    bands,
                    (false, false),
                    (&mut rho, &mut no_gradient, &mut []),
                ),
            }
        }
        if let Some(sym) = self.sym.as_ref() {
            average_scalar(sym, &mut rho);
        }
        rho
    }

    /// [`Self::bands_density`] of a spinor state (the charge density).
    pub(in crate::atom_centered::periodic) fn spinor_bands_density(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        active: &[Option<(&KGroup<R>, Vec<(Matrix<R>, bool)>)>],
    ) -> Vec<R> {
        let (mut rho, _, _) = self.spinor_density_groups(
            coefficients,
            occupations,
            active,
            (false, false, false),
        );
        let mut charge = rho.swap_remove(0);
        if let Some(sym) = self.sym.as_ref() {
            average_scalar(sym, &mut charge);
        }
        charge
    }

    /// The four-component density, its gradients and the kinetic densities on the whole grid
    /// with the k-points that have an active little group swept on its irreducible points and
    /// carried to the orbits (`magnetic`: the magnetization channels are kept, else only the
    /// charge).
    pub(in crate::atom_centered::periodic) fn spinor_density_groups(
        &self,
        coefficients: &[Matrix<R>],
        occupations: &[Vec<R>],
        active: &[Option<(&KGroup<R>, Vec<(Matrix<R>, bool)>)>],
        (gradient, meta, magnetic): (bool, bool, bool),
    ) -> (Vec<Vec<R>>, Vec<[Vec<R>; 3]>, Vec<Vec<R>>) {
        let n = self.grid.len();
        let (mut rho, mut slope, mut tau) = spinor_arrays::<R>(n, gradient, meta);
        for (k, c) in coefficients.iter().enumerate() {
            match &active[k] {
                None => {
                    let b = &self.bloch[k];
                    self.accumulate_spinor_density(
                        k,
                        c,
                        &occupations[k],
                        (&b.value, &b.gradient),
                        (&mut rho, &mut slope, &mut tau),
                        (gradient, meta),
                    );
                }
                Some((kg, _)) => {
                    let np = kg.points.len();
                    let (mut r, mut s, mut t) = spinor_arrays::<R>(np, gradient, meta);
                    self.accumulate_spinor_density(
                        k,
                        c,
                        &occupations[k],
                        (&kg.value, &kg.gradient),
                        (&mut r, &mut s, &mut t),
                        (gradient, meta),
                    );
                    let sub = &kg.sub;
                    add(&mut rho[0], &expand_scalar(sub, &r[0]));
                    if gradient {
                        let e = expand_vector(sub, &s[0]);
                        for a in 0..3 {
                            add(&mut slope[0][a], &e[a]);
                        }
                    }
                    if meta {
                        add(&mut tau[0], &expand_scalar(sub, &t[0]));
                    }
                    if magnetic {
                        let e = expand_axial(sub, &[r[1].clone(), r[2].clone(), r[3].clone()]);
                        for a in 0..3 {
                            add(&mut rho[a + 1], &e[a]);
                        }
                        if gradient {
                            let e = expand_axial_tensor(
                                sub,
                                &[s[1].clone(), s[2].clone(), s[3].clone()],
                            );
                            for a in 0..3 {
                                for i in 0..3 {
                                    add(&mut slope[a + 1][i], &e[a][i]);
                                }
                            }
                        }
                        if meta {
                            let e = expand_axial(sub, &[t[1].clone(), t[2].clone(), t[3].clone()]);
                            for a in 0..3 {
                                add(&mut tau[a + 1], &e[a]);
                            }
                        }
                    }
                }
            }
        }
        (rho, slope, tau)
    }
}

fn add<R: MolecularReal>(total: &mut [R], part: &[R]) {
    total.iter_mut().zip(part).for_each(|(t, p)| *t += *p);
}

fn determinant(s: &[[f64; 3]; 3]) -> f64 {
    s[0][0] * (s[1][1] * s[2][2] - s[1][2] * s[2][1])
        - s[0][1] * (s[1][0] * s[2][2] - s[1][2] * s[2][0])
        + s[0][2] * (s[1][0] * s[2][1] - s[1][1] * s[2][0])
}

/// The sign an axial vector picks up under operation `g`: `det(S)`, reversed by time reversal.
fn axial_sign(sym: &Symmetric, g: usize) -> f64 {
    let d = if determinant(&sym.rotations[g]) < 0. {
        -1.
    } else {
        1.
    };
    if sym.reversal[g] {
        -d
    } else {
        d
    }
}

/// An axial vector field of a state of the group from its values at the irreducible points to
/// the grid: `m(g p) = det(S) S m(p)` (reversed for an antiunitary operation).
fn expand_axial<R: MolecularReal>(sym: &Symmetric, f: &[Vec<R>; 3]) -> [Vec<R>; 3] {
    let n = sym.perm[0].len();
    let mut out: [Vec<R>; 3] = std::array::from_fn(|_| vec![R::ZERO; n]);
    for (g, (perm, s)) in sym.perm.iter().zip(&sym.rotations).enumerate() {
        let d = axial_sign(sym, g);
        for (i, &p) in sym.irr.iter().enumerate() {
            let q = perm[p as usize] as usize;
            for a in 0..3 {
                out[a][q] = (0..3).map(|b| R::constant(d * s[a][b]) * f[b][i]).sum();
            }
        }
    }
    out
}

/// The gradient tensor `d_i m_a` of an axial field: rotated on both indices,
/// `t[b][j](g p) = det(S) sum S[b][a] S[j][i] t[a][i](p)`.
fn expand_axial_tensor<R: MolecularReal>(
    sym: &Symmetric,
    t: &[[Vec<R>; 3]; 3],
) -> [[Vec<R>; 3]; 3] {
    let n = sym.perm[0].len();
    let mut out: [[Vec<R>; 3]; 3] =
        std::array::from_fn(|_| std::array::from_fn(|_| vec![R::ZERO; n]));
    for (g, (perm, s)) in sym.perm.iter().zip(&sym.rotations).enumerate() {
        let d = axial_sign(sym, g);
        for (i, &p) in sym.irr.iter().enumerate() {
            let q = perm[p as usize] as usize;
            for b in 0..3 {
                for j in 0..3 {
                    let mut total = R::ZERO;
                    for a in 0..3 {
                        for l in 0..3 {
                            total += R::constant(d * s[b][a] * s[j][l]) * t[a][l][i];
                        }
                    }
                    out[b][j][q] = total;
                }
            }
        }
    }
    out
}
